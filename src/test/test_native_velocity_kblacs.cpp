// The distributed native velocity must reproduce the replicated root route on
// split k-point BLACS blocks, for each projection backend and k-group count.
#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "../core/headwing_velocity.h"
#include "../core/meanfield_mpi.h"
#include "../core/native_velocity.h"
#include "../math/localized_operator.h"
#include "../math/lapack_connector.h"
#include "../mpi/base_mpi.h"
#include "../mpi/kpoint_blacs_parallel_context.h"

using namespace librpa_int;
using Z = std::complex<double>;

namespace
{
constexpr int n = 22, nk = 3, ns = 2;
constexpr double lattice = 6.5;

// One real-space operator as interleaved complex blocks at R = -1, 0, +1 along x.
struct Operator
{
    std::array<std::vector<double>, 3> values;
    std::array<LibrpaLocalizedBlock, 3> blocks{};
    LibrpaLocalizedOperator view() const { return {n, 3, blocks.data()}; }
};

Operator make_operator(std::mt19937_64 &rng, double diagonal, double scale, bool hermitian_k)
{
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    std::array<std::vector<Z>, 3> m;
    for (auto &block : m) block.assign(n * n, Z{});
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
        {
            m[1][i * n + j] = scale * Z(u(rng), i == j ? 0.0 : u(rng));
            m[2][i * n + j] = 0.3 * scale * Z(u(rng), u(rng));
        }
    for (int i = 0; i < n; ++i)
    {
        m[1][i * n + i] += diagonal + 0.37 * i;
        for (int j = 0; j < n; ++j)
        {
            if (hermitian_k && j > i) m[1][j * n + i] = std::conj(m[1][i * n + j]);
            // H(-R) = H(R)^H keeps H(k) Hermitian; arbitrary otherwise.
            m[0][i * n + j] =
                hermitian_k ? std::conj(m[2][j * n + i]) : 0.3 * scale * Z(u(rng), u(rng));
        }
    }
    Operator op;
    for (int b = 0; b < 3; ++b)
    {
        op.values[b].resize(2 * n * n);
        for (int x = 0; x < n * n; ++x)
        {
            op.values[b][2 * x] = m[b][x].real();
            op.values[b][2 * x + 1] = m[b][x].imag();
        }
        op.blocks[b] = {{b - 1, 0, 0}, op.values[b].data(), 1};
    }
    return op;
}

double max_abs(const std::vector<Z> &a)
{
    double r = 0.0;
    for (const auto &x : a) r = std::max(r, std::abs(x));
    return r;
}
}  // namespace

int main(int argc, char **argv)
{
    int level;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &level);
    int status = 0;
    try
    {
        const std::string mode = argc > 1 ? argv[1] : "scalapack";
        const int groups = argc > 2 ? std::stoi(argv[2]) : 1;
        MpiCommHandler comm(MPI_COMM_WORLD, true);
        if (comm.nprocs % groups != 0) throw std::runtime_error("groups must divide nprocs");

        PeriodicBoundaryData pbc;
        pbc.set_latvec({lattice, 0, 0, 0, lattice, 0, 0, 0, lattice});
        std::vector<double> kv;
        for (int ik = 0; ik < nk; ++ik)
        {
            kv.push_back(6.283185307179586 / lattice * ik / nk);
            kv.push_back(0.0);
            kv.push_back(0.0);
        }
        pbc.set_kgrids_kvec(nk, 1, 1, kv);

        std::mt19937_64 rng(20261220);
        std::array<Operator, 2> h{make_operator(rng, -0.4, 0.05, true),
                                  make_operator(rng, -0.3, 0.05, true)};
        const Operator s = make_operator(rng, 1.0, 0.01, true);
        std::array<Operator, 3> r{make_operator(rng, 0.1, 0.2, false),
                                  make_operator(rng, -0.2, 0.2, false),
                                  make_operator(rng, 0.3, 0.2, false)};
        std::array<LibrpaLocalizedOperator, 2> h_views{h[0].view(), h[1].view()};
        LibrpaNativeVelocityInput input{};
        input.n_spins = ns;
        input.hamiltonian = h_views.data();
        input.overlap = s.view();
        for (int a = 0; a < 3; ++a) input.position[a] = r[a].view();

        // Reference eigenframe: H(k) C = S(k) C E with C^H S C = I, on every rank.
        HeadwingAoOperators operators;
        operators.dimension = n;
        const auto decode = [&](const Operator &op)
        {
            LocalizedMatrix result;
            for (int b = 0; b < 3; ++b)
            {
                Matz m(n, n, MAJOR::ROW);
                for (int x = 0; x < n * n; ++x)
                    m.ptr()[x] = {op.values[b][2 * x], op.values[b][2 * x + 1]};
                result.emplace(Vector3_Order<int>{b - 1, 0, 0}, std::move(m));
            }
            return result;
        };
        operators.overlap = decode(s);
        for (int a = 0; a < 3; ++a) operators.position[a] = decode(r[a]);
        MeanField replicated(ns, nk, n, n);
        for (int spin = 0; spin < ns; ++spin)
            for (int ik = 0; ik < nk; ++ik)
            {
                const auto model = build_localized_velocity_model(decode(h[spin]), operators,
                                                                  pbc.kfrac_list[ik], pbc.latvec);
                // The one-pass model must equal the per-operator Fourier formula bit for bit.
                {
                    namespace lo = localized_operator;
                    const auto &kf = pbc.kfrac_list[ik];
                    const auto &lat = pbc.latvec;
                    const auto same = [&](const Matz &a, const Matz &b, const char *what)
                    {
                        for (int i = 0; i < n; ++i)
                            for (int j = 0; j < n; ++j)
                                if (a(i, j) != b(i, j))
                                    throw std::runtime_error(std::string("Bloch model differs: ") +
                                                             what);
                    };
                    const auto hk = decode(h[spin]);
                    same(model.hamiltonian, lo::fourier(hk, kf, n, lat), "H");
                    same(model.overlap,
                         lo::complete_hermitian_upper(lo::fourier(operators.overlap, kf, n, lat)),
                         "S");
                    for (int a = 0; a < 3; ++a)
                    {
                        same(model.hamiltonian_derivative[a], lo::fourier(hk, kf, n, lat, a), "dH");
                        const Matz ds = lo::complete_hermitian_upper(
                            lo::fourier(operators.overlap, kf, n, lat, a));
                        same(model.overlap_derivative[a], ds, "dS");
                        Matz r = lo::fourier(operators.position[a], kf, n, lat);
                        const Matz raw = r.copy();
                        for (int i = 0; i < n; ++i)
                            for (int j = 0; j <= i; ++j)
                                r(i, j) = std::conj(raw(j, i) + Z(0.0, 1.0) * ds(j, i));
                        same(model.position[a], r, "r");
                    }
                }
                ComplexMatrix a(n, n), b(n, n);
                for (int i = 0; i < n; ++i)
                    for (int j = 0; j < n; ++j)
                    {
                        a(i, j) = model.hamiltonian(i, j);
                        b(i, j) = model.overlap(i, j);
                    }
                std::vector<double> w(n), rwork(3 * n);
                std::vector<Z> work(4 * n);
                LapackConnector::zhegv(1, 'V', 'U', n, a, n, b, n, w.data(), work.data(), 4 * n,
                                       rwork.data(), 0);
                auto &wfc = replicated.get_eigenvectors()[spin][0][ik];
                wfc.create(n, n);
                for (int band = 0; band < n; ++band)
                {
                    replicated.get_eigenvals()[spin](ik, band) = w[band];
                    replicated.get_weight()[spin](ik, band) = band < n / 2 ? 1.0 / nk : 0.0;
                    for (int ao = 0; ao < n; ++ao) wfc(band, ao) = a(ao, band);
                }
            }
        const auto *root_input = comm.is_root() ? &input : nullptr;
        const auto reference = build_native_velocity(replicated, pbc, comm, root_input, nullptr);

        KPointBlacsParallelContext kblacs;
        kblacs.init(KPointBlacsProcessShape(groups, comm.nprocs / groups, true), MPI_COMM_WORLD,
                    nk);
        const auto desc_full = kblacs.create_array_desc(n, n, n, n);
        const auto desc = kblacs.create_array_desc(n, n, 4, 4);
        MeanField split = replicated;
        split.get_eigenvectors().clear();
        for (int spin = 0; spin < ns; ++spin)
            for (const int ik : kblacs.kpoints_local())
                if (kblacs.blacs_rank() == 0)
                    split.get_eigenvectors()[spin][0][ik] =
                        replicated.get_eigenvectors()[spin][0][ik];
        redistribute_meanfield_eigvecs_kblacs(split, kblacs, desc_full, desc, "test");
        NativeVelocityBackend backend;
        backend.use_gpu = mode == "gpu" || mode == "gpu-shared";
        backend.use_ddla_cpu = mode == "ddla-cpu";
        // gpu-shared offers a world grid with its own GPU handle: borrowed when it
        // matches the single k group's grid, ignored when there are two groups.
        BlacsCtxtHandler shared(MPI_COMM_WORLD);
#ifdef LIBRPA_USE_DDLA
        if (mode == "gpu-shared")
        {
            shared.init();
            if (groups == 1)
                shared.set_grid(kblacs.blacs_nprows(), kblacs.blacs_npcols());
            else
                shared.set_square_grid();
            shared.init_ddla_handle(ddla::DdlaBackend::GPU);
            backend.shared_grid = &shared;
        }
#endif
        const auto result =
            build_native_velocity_kblacs(split, pbc, comm, kblacs, desc, root_input, backend);

#ifdef LIBRPA_USE_DDLA
        if (kblacs.blacs_h.ddla_handle != nullptr || kblacs.blacs_h.ddla_cpu_handle != nullptr)
            throw std::runtime_error("distributed native velocity kept a handle it created");
        if (mode == "gpu-shared" && shared.ddla_handle == nullptr)
            throw std::runtime_error("distributed native velocity released a borrowed handle");
#endif
        double error = 0.0;
        if (result.velocity.size() != reference.velocity.size())
            throw std::runtime_error("velocity size differs");
        for (std::size_t x = 0; x < result.velocity.size(); ++x)
            error = std::max(error, std::abs(result.velocity[x] - reference.velocity[x]));
        const double scale = max_abs(reference.velocity);
        double residual_error = 0.0;
        for (int c = 0; c < 4; ++c)
            residual_error =
                std::max(residual_error, std::abs(result.residuals[c] - reference.residuals[c]));
        if (comm.is_root())
            std::cout << "mode=" << mode << " np=" << comm.nprocs << " groups=" << groups
                      << " max|v|=" << scale << " max|dv|=" << error
                      << " metric=" << result.residuals[0] << " frame=" << result.residuals[1]
                      << " herm=" << result.residuals[2] << " diag_imag=" << result.residuals[3]
                      << " residual_diff=" << residual_error << std::endl;
        if (!(scale > 1e-3) || !(error <= 1e-12 * scale) || !(residual_error <= 1e-12))
            throw std::runtime_error("distributed native velocity differs from the root route");
        if (comm.is_root()) std::cout << "NATIVE_VELOCITY_OK" << std::endl;
        kblacs.finalize();
    }
    catch (const std::exception &e)
    {
        std::cerr << e.what() << std::endl;
        status = 1;
        MPI_Abort(MPI_COMM_WORLD, 2);
    }
    MPI_Finalize();
    return status;
}
