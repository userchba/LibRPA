#include <cassert>
#include <cstdio>
#include <fstream>
#include <unistd.h>
#include "../../driver/reader/distributed_sinvs.h"
#include <iostream>
#include <valarray>

#include "../core/chi0_q_batch.h"
#include "../core/abf_projection.h"
#ifdef LIBRPA_USE_LIBRI
#include "../core/abf_pack.h"
#include "../core/direct_2d_bridge.h"
#endif

using namespace librpa_int;
using namespace librpa_int::chi0_q_batch;

namespace
{
double sample(int i, int j, int r, int a, int b)
{
    return (3 * i - 7 * j + r + 0.1 * a - 0.17 * b + 1.2) / (4 + a + b);
}

#ifdef LIBRPA_USE_LIBRI
// Non-Hermitian diagonal atom blocks expose accidental reflection of the
// scalar triangle. Small BLACS blocks also split atoms across ranks.
void check_abf_pack(const BlacsCtxtHandler &grid, int block)
{
    const std::vector<std::size_t> sizes{7, 3, 5};
    const AtomicBasis basis(sizes);
    ArrayDesc desc(grid);
    desc.init(15, 15, block, block, 0, 0);
    using Key = std::array<double, 3>;
    const Key q{0, .25, -.125};
    std::map<int, std::map<std::pair<int, Key>, RI::Tensor<Z>>> blocks;
    for (int a = 0; a < 3; ++a)
        for (int b = a; b < 3; ++b)
        {
            RI::Tensor<Z> tile({sizes[a], sizes[b]});
            for (std::size_t k = 0; k < sizes[a] * sizes[b]; ++k)
                tile.ptr()[k] = Z(1000 * a + 100 * b + k, 0.5 * k - a - b);
            blocks[a][{b, q}] = std::move(tile);
        }
    auto out = init_local_mat<Z>(desc, MAJOR::COL);
    pack_upper_abf(out, desc, basis, q, blocks);
    for (int i = 0; i < desc.m_loc(); ++i)
        for (int j = 0; j < desc.n_loc(); ++j)
        {
            int a, b, r, c;
            basis.get_local_index(desc.indx_l2g_r(i), a, r);
            basis.get_local_index(desc.indx_l2g_c(j), b, c);
            const auto expected = a <= b ? blocks.at(a).at({b, q})(r, c)
                                          : std::conj(blocks.at(b).at({a, q})(c, r));
            assert(out(i, j) == expected);
        }
}
#endif

// The file rectangles cross process boundaries. Check values and the
// projected result independently, including non-owning ranks and a bad
// imaginary element that only one owner must reject.
void check_gamma_reader(const BlacsCtxtHandler &grid, bool gpu, int m, int n)
{
    char name[] = "/tmp/librpa-sinvs-XXXXXX";
    const int fd = mkstemp(name);
    if (fd < 0) throw std::runtime_error("cannot create sinvS test input");
    close(fd);
    const auto write = [&](bool imaginary, bool missing, bool overlap) {
        std::ofstream file(name, std::ios::binary | std::ios::trunc);
        const auto put = [&](auto v) { file.write(reinterpret_cast<const char *>(&v), sizeof(v)); };
        put(std::int32_t(-30241621));
        put(std::int32_t(2));
        std::int64_t offset = 8 + 2 * 44;
        const int split = n / 2;
        const int first[] = {1, split + 1 - int(overlap)};
        const int last[] = {split, n - int(missing)};
        for (int k = 0; k < 2; ++k)
        {
            for (int v : {1, m, n, 1, m, first[k], last[k]}) put(std::int32_t(v));
            put(1.0);
            put(offset);
            offset += std::int64_t(m) * (last[k] - first[k] + 1) * sizeof(Z);
        }
        for (int k = 0; k < 2; ++k)
            for (int i = 0; i < m; ++i)
                for (int j = first[k] - 1; j < last[k]; ++j)
                    put(Z(i == j ? i + 1 : 0, imaginary && i == 0 && j == 0 ? 1.e-16 : 0.0));
    };
    GammaTransform::Map key, other;
    GammaTransform u(key, grid, m, n);
    for (int bad = 0; bad < 3; ++bad)
    {
        write(bad == 0, bad == 1, bad == 2);
        int failed = 0;
        try { librpa::reader::read_real_sinvs({name}, u); }
        catch (const std::runtime_error &) { failed = 1; }
        MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_SUM, grid.comm());
        assert(failed > 0 && (bad != 0 || failed == 1));
    }
    write(false, false, false);
    librpa::reader::read_real_sinvs({name}, u);
    std::remove(name);
    for (int j = 0; j < u.rect.n_loc(); ++j)
        for (int i = 0; i < u.rect.m_loc(); ++i)
        {
            const int r = u.rect.indx_l2g_r(i), c = u.rect.indx_l2g_c(j);
            assert(u.values[i + j * u.rect.lld()] == (r == c ? r + 1 : 0));
        }
    {
        GammaTransform::Scope bind(u);
        assert(GammaTransform::active(&key) == &u && !GammaTransform::active(&other));
        DistributedAbfProjection projection(grid, n, m, gpu);
        projection.configure_direct_workspace();
        projection.bind_real(u);
        assert(projection.u_is_real() && projection.on_device() == gpu);
        for (bool unfold : {false, true})
        {
            const auto &a = unfold ? projection.small() : projection.large();
            const auto &b = unfold ? projection.large() : projection.small();
            std::vector<double> in(a.lld() * std::max(1, a.n_loc()), 1.);
            std::vector<double> out(b.lld() * std::max(1, b.n_loc()));
            projection.apply_real_cached(in.data(), out.data(), unfold);
            for (int j = 0; j < b.n_loc(); ++j)
                for (int i = 0; i < b.m_loc(); ++i)
                {
                    const int r = b.indx_l2g_r(i), c = b.indx_l2g_c(j);
                    assert(out[i + j * b.lld()] == (r < m && c < m ? (r + 1) * (c + 1) : 0));
                }
        }
    }
    assert(!GammaTransform::active());
}

// Compare both distributed products with direct complex sums, including
// incomplete edge blocks and ranks that own no compressed columns.
void check_distributed(const BlacsCtxtHandler &grid, bool device, int n = 11, int m = 5)
{
    ComplexMatrix u(m, n);
    DistributedAbfProjection projection(grid, n, m, true, &u);
    projection.configure_direct_workspace();
    assert(projection.on_device() == device);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j)
            u(i, j) = Z(0.07 * i - 0.09 * j, 0.2 + 0.02 * i * j);
    ComplexMatrix real_u(m, n);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j) real_u(i, j) = i == j ? 1.0 : 0.0;
    projection.set_U(real_u, true);
    assert(projection.u_is_real());
    const auto &large = projection.large();
    const auto &small = projection.small();
    std::vector<double> ones(large.lld() * std::max(1, large.n_loc()), 1.0);
    std::vector<double> result(small.lld() * std::max(1, small.n_loc()));
    projection.apply_real_cached(ones.data(), result.data(), false);
    for (int j = 0; j < small.n_loc(); ++j)
        for (int i = 0; i < small.m_loc(); ++i) assert(result[i + j * small.lld()] == 1.0);
    projection.set_U(u, true);
    assert(!projection.u_is_real());
    auto x = [](int i, int j) { return Z(0.31 + 0.02 * i, 0.05 * j - 0.2); };
    for (bool unfold : {false, true, false})
    {
        const auto &a = unfold ? projection.small() : projection.large();
        const auto &b = unfold ? projection.large() : projection.small();
        std::vector<Z> in(a.lld() * std::max(1, a.n_loc()));
        std::vector<Z> out(b.lld() * std::max(1, b.n_loc()));
        for (int j = 0; j < a.n_loc(); ++j)
            for (int i = 0; i < a.m_loc(); ++i)
                in[i + j * a.lld()] = x(a.indx_l2g_r(i), a.indx_l2g_c(j));
        projection.apply(u, in.data(), out.data(), unfold);
        auto left = [&](int i, int k) { return unfold ? std::conj(u(k, i)) : u(i, k); };
        for (int j = 0; j < b.n_loc(); ++j)
            for (int i = 0; i < b.m_loc(); ++i)
            {
                Z ref{};
                for (int k = 0; k < a.m(); ++k)
                    for (int l = 0; l < a.n(); ++l)
                        ref += left(b.indx_l2g_r(i), k) * x(k, l) * std::conj(left(b.indx_l2g_c(j), l));
                assert(std::abs(out[i + j * b.lld()] - ref) < 2.e-12);
            }
    }
}

#ifdef LIBRPA_USE_LIBRI
void check_direct_storage(const BlacsCtxtHandler &grid)
{
    const Q q{0, 0, 0};
    ArrayDesc desc(grid);
    desc.init(5, 5, 2, 2, 0, 0);
    direct_2d::Chi0Blocks tiles;
    auto &r = tiles[1.0][q].emplace<Matd>(desc.m_loc(), desc.n_loc(), MAJOR::COL);
    auto &z = tiles[2.0][q].emplace<Matz>(desc.m_loc(), desc.n_loc(), MAJOR::COL);
    for (std::size_t i = 0; i < r.size(); ++i)
    {
        r.ptr()[i] = double(i) + 0.25;
        z.ptr()[i] = Z(double(i), -0.75);
    }
    direct_2d::store_blacs_chi0(nullptr, desc, std::move(tiles));
    auto real = direct_2d::take_blacs_chi0(nullptr, 1.0, q);
    assert(!direct_2d::has_blacs_chi0(nullptr, 1.0, q));
    assert(direct_2d::has_blacs_chi0(nullptr, 2.0, q));
    auto promoted = std::get<Matd>(real).to_complex();
    auto complex_tile = direct_2d::take_blacs_chi0(nullptr, 2.0, q);
    assert(!direct_2d::blacs_chi0_registry().count(nullptr));
    for (std::size_t i = 0; i < promoted.size(); ++i)
    {
        assert(promoted.ptr()[i] == Z(double(i) + 0.25, 0));
        assert(std::get<Matz>(complex_tile).ptr()[i] == Z(double(i), -0.75));
    }
}
#endif

void check_fft()
{
    const std::array<int, 3> period{8, 8, 8};
    const Matrix3 lat(1, 1, 0, 1, 0, 1, 0, 1, 1);
    std::vector<Q> q;
    std::vector<Vector3_Order<int>> cells;
    constexpr int n = 512, ne = 37;
    std::vector<std::array<double, ne>> field(n);
    std::vector<double *> planes;
    for (int i = 0; i < n; ++i)
    {
        const int v = (311 * i + 85) % n;
        const double x = (v / 64 - 4) / 8., y = (v / 8 % 8 - 4) / 8., z = (v % 8 - 4) / 8.;
        q.emplace_back((x + y - z) / 2, (x + z - y) / 2, (y + z - x) / 2);
        cells.emplace_back(i % 8 - 4, i / 64 - 4, i / 8 % 8 - 4);
        for (int k = 0; k < ne; ++k) field[i][k] = std::sin(0.11 * i + 0.21 * k);
        planes.push_back(field[i].data());
    }
    const auto saved = field;
    RealFFTGrid plan(period, lat, q);
    assert(plan.available());
#ifdef LIBRPA_USE_FFTW
    assert(plan.uses_fftw());
#endif
    std::vector<double> scratch(2 * 2 * 32 * n);
    auto bad = cells;
    bad[0] = cells[1];
    assert(!plan.execute(bad, planes, ne, 2, 2., scratch.data()));
    assert(plan.execute(cells, planes, ne, 2, 2., scratch.data()));
    std::vector<Z> out(n * ne);
    plan.unpack(planes, ne, 0, n, ne, 2, out.data());
    for (int k = 0; k < n; ++k)
    {
        std::array<Z, ne> ref{};
        for (int i = 0; i < n; ++i)
        {
            const auto phase = std::polar(2., TWO_PI * (q[k] * (cells[i] * lat)));
            for (int e = 0; e < ne; ++e) ref[e] += saved[i][e] * phase;
        }
        for (int e = 0; e < ne; ++e) assert(std::abs(out[k * ne + e] - ref[e]) < 3.e-12);
    }
    q[1] = q[0];
    assert(!RealFFTGrid(period, lat, q).available());
    q[1].x += 0.00001;
    assert(!RealFFTGrid(period, lat, q).available());
}

void check(const BlacsCtxtHandler &grid, int spins, bool regular = false, bool device = false)
{
    AtomicBasis large(std::vector<std::size_t>{3, 2}), small(std::vector<std::size_t>{1, 2});
    const Matrix3 lat(1, 0.23, 0, 0.32, 1.2, 0, -0.1, 0.4, 1);
    std::vector<Q> qs{{.25, .13, .32}, {0, 0, 0},   {-.25, -.13, -.32}, {.4, .03, 0}, {.5, 0, 0},
                      {0, .3, .17},    {0, 0, .23}, {.13, -.11, .19},   {0, 0, -.23}};
    std::array<std::array<int, 3>, 3> cells{{{0, -2, 1}, {0, 0, 0}, {1, 0, 1}}};
    // One complete block and one sparse block in the same projection.
    // FFTW handles the odd-sized mesh, with a direct reference below.
    std::array<int, 3> period{};
    if (regular)
    {
        qs = {{0., 0., 1. / 3}, {0., 0., -1. / 3}, {0., 0., 0.}};
        cells = {{{0, 0, -1}, {0, 0, 0}, {0, 0, 1}}};
        period = {1, 1, 3};
#ifdef LIBRPA_USE_FFTW
        assert(RealFFTGrid(period, lat, qs).uses_fftw());
#endif
    }
    std::map<Q, ComplexMatrix> u;
    for (const auto &q : qs)
    {
        auto &x = u[q];
        x.create(3, 5);
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 5; ++b)
                x(a, b) = Z(.06 * a - .14 * b + q.x, .13 * a + .12 * b - q.z);
    }
    RealBlocks input;
    std::vector<atpair_t> pairs;
    for (const auto &[i, j] : dispatch_upper_triangular_tasks(
             2, grid.myid, grid.nprows, grid.npcols, grid.myprow, grid.mypcol))
    {
        pairs.emplace_back(i, j);
        for (int r = 0; r < 3; ++r)
        {
            if (i == 1 || (j == 1 && r == 0)) continue;
            auto data = std::make_shared<std::valarray<double>>(large[i] * large[j]);
            for (int a = 0; a < int(large[i]); ++a)
                for (int b = 0; b < int(large[j]); ++b)
                    (*data)[a * large[j] + b] = sample(i, j, r, a, b);
            input[i][{j, cells[r]}] = RI::Tensor<double>({large[i], large[j]}, data);
        }
    }
    QBlocks out;
    // An insufficient workspace on just one rank must cause a collective fallback.
    assert(!transform(input, qs, pairs, lat, spins, u, large, small, grid, grid.myid == 0 ? 1 : 0,
                      out, period));
    assert(out.empty());
    {
        auto shared = input;
        assert(!transform(input, qs, pairs, lat, spins, u, large, small, grid, 0, out, period));
        assert(out.empty());
    }
    assert(transform(input, qs, pairs, lat, spins, u, large, small, grid, 0, out, period, device));
    assert(out.size() == (pairs.empty() ? 0 : qs.size()));
    for (const auto &q : qs)
    {
        Z full[5][5]{};
        for (int j = 0; j < 2; ++j)
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < int(large[j]); ++b)
                {
                    auto &z = full[a][3 * j + b];
                    for (int r = j; r < 3; ++r)
                    {
                        const auto &v = cells[r];
                        const double phase = q.x * (v[0] + .32 * v[1] - .1 * v[2]) +
                                             q.y * (.23 * v[0] + 1.2 * v[1] + .4 * v[2]) +
                                             q.z * v[2];
                        z += 2. / spins * std::polar(1., TWO_PI * phase) * sample(0, j, r, a, b);
                    }
                    if (j) full[3 + b][a] = std::conj(z);
                }
        const auto &x = u.at(q);
        for (auto [i, j] : pairs)
        {
            const auto &got = out.at(q).at(i).at(j);
            assert(got.nr == int(small[i]) && got.nc == int(small[j]));
            for (int a = 0; a < got.nr; ++a)
                for (int b = 0; b < got.nc; ++b)
                {
                    Z expected{};
                    for (int k = 0; k < 5; ++k)
                        for (int h = 0; h < 5; ++h)
                            expected += x(i + a, k) * full[k][h] * std::conj(x(j + b, h));
                    assert(std::abs(got(a, b) - expected) < 2.e-12);
                }
        }
    }
    // Independent complex W blocks. The diagonal atom blocks deliberately
    // contain two different triangles and the off-diagonal has a missing partner.
    WBlocks wc;
    auto w = [](int i, int j, const Q &q) {
        return Z(0.7 * i + j - q.y, .13 * j - .04 * i + q.x);
    };
    for (const auto &[i, j] : pairs)
        for (const auto &q : qs)
        {
            Matz v(small[i], small[j]);
            for (int a = 0; a < v.nr(); ++a)
                for (int b = 0; b < v.nc(); ++b) v(a, b) = w(i + a, j + b, q);
            wc[i][j][q] = std::move(v);
        }
    // If a single owner is missing a q, even empty peers must fall back.
    if (wc.count(0) && wc.at(0).count(0)) wc.at(0).at(0).erase(qs.back());
    assert(!unfold(wc, qs, u, large, small, grid, 0, device));
    if (wc.count(0) && wc.at(0).count(0))
    {
        Matz v(1, 1);
        v(0, 0) = w(0, 0, qs.back());
        wc.at(0).at(0)[qs.back()] = std::move(v);
    }
    assert(!unfold(wc, qs, u, large, small, grid, grid.myid == 0 ? 1 : 0, device));
    assert(unfold(wc, qs, u, large, small, grid, 0, device));
    for (const auto &[i, j] : pairs)
        for (const auto &q : qs)
        {
            const auto &x = u.at(q);
            const auto &v = wc.at(i).at(j).at(q);
            assert(v.nr() == int(large[i]) && v.nc() == int(large[j]));
            for (int a = 0; a < v.nr(); ++a)
                for (int b = 0; b < v.nc(); ++b)
                {
                    Z ref{};
                    for (int k = 0; k < 3; ++k)
                        for (int h = 0; h < 3; ++h)
                        {
                            const Z wh = h == 0 && k > 0 ? std::conj(w(h, k, q)) : w(k, h, q);
                            ref += std::conj(x(k, 3 * i + a)) * wh * x(h, 3 * j + b);
                        }
                    assert(std::abs(v(a, b) - ref) < 2.e-12);
                }
        }
}
}  // namespace
int main(int argc, char **argv)
{
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    {
        BlacsCtxtHandler grid(MPI_COMM_WORLD);
        grid.init();
        check_fft();
        grid.set_square_grid();
#ifdef LIBRPA_USE_LIBRI
        check_direct_storage(grid);
        check_abf_pack(grid, 2);
        check_abf_pack(grid, 15);
#endif
        check(grid, 1);
        check(grid, 1, true);
        check_gamma_reader(grid, false, 5, 11);
        check_gamma_reader(grid, false, 1, 7);
        check_distributed(grid, false);
        // Before initialization even GPU builds must collectively use the CPU.
        check(grid, 2, false, true);
#if defined(LIBRPA_USE_DDLA) && (defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA))
        if (argc == 2 && std::string(argv[1]) == "--gpu")
        {
            grid.init_ddla_handle(ddla::DdlaBackend::GPU);
            check_gamma_reader(grid, true, 5, 11);
            check_gamma_reader(grid, true, 1, 7);
            check_distributed(grid, true);
            check_distributed(grid, true, 7, 1);
            assert(DeviceProjection::create(grid, 5, 3, 2, true));
            check(grid, 1, false, true);
            check(grid, 2, true, true);
            if (grid.myid == 0) std::cout << "GPU projection checks passed\n";
        }
#endif
        grid.set_horizontal_grid();
#ifdef LIBRPA_USE_LIBRI
        check_abf_pack(grid, 3);
#endif
        check_distributed(grid, false);
        check(grid, 2);
        check(grid, 2, true);
        if (grid.myid == 0) std::cout << "test_chi0_q_batch passed\n";
    }
    MPI_Finalize();
}
