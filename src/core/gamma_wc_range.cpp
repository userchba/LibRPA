#include "gamma_wc_range.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

#include "../io/global_io.h"
#include "../math/la_connector.h"
#include "../math/utils_matrix_m_mpi.h"
#include "../utils/dev_options.h"
#include "../utils/error.h"
#include "../utils/profiler.h"
#include "direct_2d_bridge.h"
#include "wc_direct_solver.h"

namespace librpa_int
{
#ifdef LIBRPA_USE_LIBRI
namespace
{
using Buffer = LaConnector::Buffer<double>;

std::size_t tile_size(const ArrayDesc &desc)
{
    return desc.m_loc() == 0 ? 0 : std::size_t(desc.lld()) * desc.n_loc();
}

void upload(Buffer &to, const double *from, const ArrayDesc &desc)
{
    LaConnector::copy_local(to.data(), from, tile_size(desc), desc);
    LaConnector::synchronize(desc);
}

std::vector<double> download(Buffer &from, const ArrayDesc &desc)
{
    std::vector<double> to(from.count());
    LaConnector::copy_local(to.data(), from.data(), tile_size(desc), desc);
    LaConnector::synchronize(desc);
    return to;
}

// C = op(A) B for complete matrices.
void multiply(char transa, char transb, double alpha, Buffer &a, const ArrayDesc &da, Buffer &b,
              const ArrayDesc &db, double beta, Buffer &c, const ArrayDesc &dc)
{
    LaConnector::pgemm(transa, transb, dc.m(), dc.n(), transa == 'N' ? da.n() : da.m(), alpha,
                       a.data(), 1, 1, da, b.data(), 1, 1, db, beta, c.data(), 1, 1, dc);
}

bool cholesky(Buffer &a, const ArrayDesc &desc)
{
    int info = 0;
    LaConnector::ppotrf('L', desc.m(), a.data(), 1, 1, desc, info);
    int failed = info != 0;
    MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, desc.comm());
    return failed == 0;
}

// log det(A + shift), or NaN if A + shift is not positive definite.
double log_det(Buffer &a, double shift, Buffer &work, const ArrayDesc &desc)
{
    LaConnector::copy_local(work.data(), a.data(), tile_size(desc), desc);
    LaConnector::pdam(shift, work.data(), desc);
    if (!cholesky(work, desc)) return std::numeric_limits<double>::quiet_NaN();
    const auto factor = download(work, desc);
    double sum = 0.0;
    for (int j = 0; j < desc.n_loc(); ++j)
    {
        const int i = desc.indx_g2l_r(desc.indx_l2g_c(j));
        if (i >= 0) sum += 2.0 * std::log(factor[i + std::size_t(desc.lld()) * j]);
    }
    MPI_Allreduce(MPI_IN_PLACE, &sum, 1, MPI_DOUBLE, MPI_SUM, desc.comm());
    return sum;
}

// Rank of U (m x n), or 0 if it is not clear. mean is the mean eigenvalue of U U^T.
// Every zero eigenvalue of U U^T adds log(shift) to log det(U U^T + shift). The other ones do not
// depend on the shift, so two shifts count the zeros.
int transformation_rank(Buffer &u, const ArrayDesc &desc_u, const ArrayDesc &desc_m, double mean)
{
    Buffer gram(desc_m), work(desc_m);
    multiply('N', 'T', 1.0, u, desc_u, u, desc_u, 0.0, gram, desc_m);
    const double shift = 1e-7 * mean;
    const double zeros = (log_det(gram, shift, work, desc_m) -
                          log_det(gram, 0.01 * shift, work, desc_m)) / std::log(100.0);
    if (!(std::abs(zeros - std::round(zeros)) < 0.1)) return 0;
    return desc_m.m() - int(std::lround(zeros));
}

// The tile of the Coulomb matrix at q in the layout of desc, from the atom pairs of all ranks.
std::unique_ptr<double[]> scatter_coulomb(const atpair_k_cplx_mat_t &coulomb,
                                          const Vector3_Order<double> &q, const AtomicBasis &basis,
                                          const ArrayDesc &desc, const BlacsCtxtHandler &grid)
{
    std::map<int, std::map<std::pair<int, std::array<int, 3>>, RI::Tensor<double>>> blocks;
    for (const auto &[I, rights] : coulomb)
        for (const auto &[J, points] : rights)
        {
            const auto &block = *points.at(q);
            if (block.nr != as_int(basis[I]) || block.nc != as_int(basis[J]))
                throw LIBRPA_RUNTIME_ERROR("Coulomb block does not fit the compressed basis");
            auto data = std::make_shared<std::valarray<double>>(block.size);
            for (int k = 0; k < block.size; ++k) (*data)[k] = block.c[k].real();
            blocks[as_int(I)][{as_int(J), {0, 0, 0}}] =
                RI::Tensor<double>({std::size_t(block.nr), std::size_t(block.nc)}, data);
        }
    direct_2d::BlacsAtomScatterPlan plan;
    plan.init(grid, desc, basis);
    return plan.scatter_gamma_upper_to_blacs<double, double>(std::move(blocks), 1.0, desc.m_loc(),
                                                             grid.comm());
}

// Uniform in [-1, 1], a function of the global index only.
double random_element(std::uint64_t index)
{
    std::uint64_t z = (index + 1) * 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return double(std::int64_t(z ^ (z >> 31))) / 9223372036854775808.0;
}
}  // namespace

std::unique_ptr<GammaWcRange> make_gamma_wc_range(
    const AbfTransform &transform, const Vector3_Order<double> &q,
    const atpair_k_cplx_mat_t &coulomb, const AtomicBasis &compressed, const diele_func &headwing,
    const BlacsCtxtHandler &grid)
{
    const auto reject = [](const char *reason) {
        global::lib_printf_root("Gamma Wc uses the complete compressed basis: %s\n", reason);
        return std::unique_ptr<GammaWcRange>();
    };
    const int nb = transform.desc.mb();
    const auto descriptor = [&](int m, int n) {
        ArrayDesc desc(grid);
        desc.init(m, n, nb, nb, 0, 0);
        LaConnector::select_backend(desc, grid, grid);
        return desc;
    };
    const MPI_Comm comm = grid.comm();
    const int m = transform.desc.m(), n = transform.desc.n();
    const auto desc_u = descriptor(m, n), desc_m = descriptor(m, m);
    const auto &wing = headwing.get_wing_auxiliary();
    if (wing.empty() || wing[0].nr() != m) return reject("the wings are missing");
    if (transform.has_sparse_real(q))
    {
        const char *force = std::getenv("LIBRPA_GAMMA_WC_RANGE_FORCE_SPARSE");
        if (!force || std::atoi(force) == 0)
            return reject("the sparse local transformation is full rank");
    }

    auto u = std::make_unique<Buffer>(desc_u);
    double norm = 0.0;
    if (transform.has_real(q))
    {
        const Matd tile = transform.on_real(desc_u, q);
        const std::size_t size = tile.size();
#pragma omp parallel for schedule(static) reduction(+ : norm)
        for (std::size_t k = 0; k < size; ++k) norm += tile.ptr()[k] * tile.ptr()[k];
        MPI_Allreduce(MPI_IN_PLACE, &norm, 1, MPI_DOUBLE, MPI_SUM, comm);
        upload(*u, tile.ptr(), desc_u);
    }
    else
    {
        const Matz &tile = transform.tiles.at(q);
        const std::size_t size = tile.size();
        std::vector<double> real(u->count());
        double imag = 0.0;
#pragma omp parallel for schedule(static) reduction(+ : norm) reduction(max : imag)
        for (std::size_t k = 0; k < size; ++k)
        {
            real[k] = tile.ptr()[k].real();
            norm += real[k] * real[k];
            imag = std::max(imag, std::abs(tile.ptr()[k].imag()));
        }
        MPI_Allreduce(MPI_IN_PLACE, &norm, 1, MPI_DOUBLE, MPI_SUM, comm);
        MPI_Allreduce(MPI_IN_PLACE, &imag, 1, MPI_DOUBLE, MPI_MAX, comm);
        if (imag > 1e-14) return reject("the transformation is complex");
        upload(*u, real.data(), desc_u);
    }

    const int rank = transformation_rank(*u, desc_u, desc_m, norm / m);
    if (rank < 1) return reject("the rank of the transformation is not clear");
    if (rank > 0.95 * m) return reject("the transformation has (almost) full rank");

    auto range = std::make_unique<GammaWcRange>(grid);
    range->u = AbfTransform(grid, rank, n);
    if (range->u.desc.mb() != nb) return reject("it is small for this process grid");
    range->desc = descriptor(rank, rank);
    const auto desc_q = descriptor(m, rank);

    // Q: random combinations of the columns of U, orthonormalized by two Cholesky steps.
    Buffer basis(desc_q);
    {
        const auto desc_x = descriptor(n, rank);
        Buffer x(desc_x);
        std::vector<double> values(x.count());
#pragma omp parallel for schedule(static)
        for (int j = 0; j < desc_x.n_loc(); ++j)
            for (int i = 0; i < desc_x.m_loc(); ++i)
                values[i + std::size_t(desc_x.lld()) * j] = random_element(
                    std::uint64_t(desc_x.indx_l2g_c(j)) * n + desc_x.indx_l2g_r(i));
        upload(x, values.data(), desc_x);
        multiply('N', 'N', 1.0, *u, desc_u, x, desc_x, 0.0, basis, desc_q);
    }
    for (int step = 0; step < 2; ++step)
    {
        Buffer gram(range->desc);
        multiply('T', 'N', 1.0, basis, desc_q, basis, desc_q, 0.0, gram, range->desc);
        if (!cholesky(gram, range->desc))
            return reject("the basis of the range is ill-conditioned");
        LaConnector::ptrsm('R', 'L', 'T', 'N', m, rank, gram.data(), range->desc, basis.data(),
                           desc_q);
    }

    {
        const auto desc_r = descriptor(rank, n);
        Buffer reduced(desc_r);
        multiply('T', 'N', 1.0, basis, desc_q, *u, desc_u, 0.0, reduced, desc_r);
        auto tile = init_local_mat<double>(range->u.desc, MAJOR::COL);
        LaConnector::copy_local(tile.ptr(), reduced.data(), tile_size(desc_r), desc_r);
        LaConnector::synchronize(desc_r);
        double kept = 0.0;
#pragma omp parallel for schedule(static) reduction(+ : kept)
        for (std::size_t k = 0; k < tile.size(); ++k) kept += tile.ptr()[k] * tile.ptr()[k];
        MPI_Allreduce(MPI_IN_PLACE, &kept, 1, MPI_DOUBLE, MPI_SUM, comm);
        if (!(std::abs(norm - kept) <= 1e-10 * norm))
            return reject("the basis does not span the range of the transformation");
        range->u.real_tiles.emplace(q, std::move(tile));
    }
    // Release U from GPU/host before allocating the m x m Coulomb buffers.
    u.reset();
    LaConnector::synchronize(desc_m);

    // V' = V - lambda0 e e^T
    Buffer v(desc_m);
    const auto desc_e = descriptor(m, 1);
    Buffer e(desc_e);
    {
        Buffer work(desc_m);
        {
            const auto tile = scatter_coulomb(coulomb, q, compressed, desc_m, grid);
            std::vector<double> scratch(v.count());
            if (!gamma_wc_symmetric(tile.get(), scratch.data(), desc_m))
                return reject("the Coulomb matrix is not symmetric");
            upload(v, tile.get(), desc_m);
        }
        LaConnector::copy_local(work.data(), v.data(), tile_size(desc_m), desc_m);
        if (!cholesky(work, desc_m)) return reject("the Coulomb matrix is not positive definite");
        find_largest_coulomb_mode(v.data(), work.data(), desc_m, range->lambda0, e.data(), desc_e);
        LaConnector::synchronize(desc_m);
    }
    multiply('N', 'T', -range->lambda0, e, desc_e, e, desc_e, 1.0, v, desc_m);

    // The products with the wings, before anything is projected.
    const int nfreq = as_int(wing.size());
    const auto desc_w = descriptor(m, 6 * nfreq);
    range->desc_wings = descriptor(rank, 6 * nfreq);
    {
        const auto desc_ww = descriptor(6 * nfreq, 6 * nfreq);
        Buffer w(desc_w), vw(desc_w), ww(desc_ww), reduced(range->desc_wings);
        std::vector<double> values(w.count());
        for (int j = 0; j < desc_w.n_loc(); ++j)
        {
            const int column = desc_w.indx_l2g_c(j), axis = column % 6;
            for (int i = 0; i < desc_w.m_loc(); ++i)
            {
                const auto value = wing[column / 6](desc_w.indx_l2g_r(i), axis % 3);
                values[i + std::size_t(desc_w.lld()) * j] = axis < 3 ? value.real() : value.imag();
            }
        }
        upload(w, values.data(), desc_w);
        multiply('N', 'N', 1.0, v, desc_m, w, desc_w, 0.0, vw, desc_w);
        multiply('T', 'N', 1.0, w, desc_w, vw, desc_w, 0.0, ww, desc_ww);
        multiply('T', 'N', 1.0, basis, desc_q, vw, desc_w, 0.0, reduced, range->desc_wings);
        range->wings = download(reduced, range->desc_wings);

        const auto products = download(ww, desc_ww);
        range->wing_wing.assign(nfreq, {});
        for (int j = 0; j < desc_ww.n_loc(); ++j)
            for (int i = 0; i < desc_ww.m_loc(); ++i)
            {
                const int row = desc_ww.indx_l2g_r(i), column = desc_ww.indx_l2g_c(j);
                if (row / 6 == column / 6)
                    range->wing_wing[row / 6][row % 6 + 6 * (column % 6)] =
                        products[i + std::size_t(desc_ww.lld()) * j];
            }
        MPI_Allreduce(MPI_IN_PLACE, range->wing_wing.data(), 36 * nfreq, MPI_DOUBLE, MPI_SUM, comm);
    }

    const auto desc_er = descriptor(rank, 1);
    Buffer er(desc_er), half(desc_q), reduced(range->desc);
    multiply('T', 'N', 1.0, basis, desc_q, e, desc_e, 0.0, er, desc_er);
    range->e = download(er, desc_er);
    multiply('N', 'N', 1.0, v, desc_m, basis, desc_q, 0.0, half, desc_q);
    multiply('T', 'N', 1.0, basis, desc_q, half, desc_q, 0.0, reduced, range->desc);
    range->v_perp = download(reduced, range->desc);
    global::lib_printf_root(
        "Gamma chi0 and Wc use the range of the auxiliary transformation: %d of %d functions\n",
        rank, m);
    return range;
}

WcFreqQResult compute_Wc_gamma_range(const Chi0 &chi0, const Vector3_Order<double> &q,
                                     GammaWcRange &range, diele_func &headwing, bool strict_2d)
{
    using global::profiler;
    const ArrayDesc &desc = range.desc;
    ArrayDesc desc_e(range.desc);
    desc_e.init(desc.m(), 1, desc.mb(), desc.nb(), 0, 0);
    Buffer v(desc), wc(desc), lu(desc), e(desc_e);
    LaConnector::Buffer<int> pivots(desc, std::size_t(desc.m_loc()) + desc.mb());
    upload(v, range.v_perp.data(), desc);
    upload(e, range.e.data(), desc_e);
    std::vector<double>().swap(range.v_perp);

    WcFreqQResult result;
    direct_2d::SymPackedLayout sym_layout;
    sym_layout.init(desc);
    auto tile = init_local_mat<double>(desc, MAJOR::COL);
    const auto &frequencies = chi0.tfg.get_freq_nodes();
    for (std::size_t ifreq = 0; ifreq < frequencies.size(); ++ifreq)
    {
        profiler.start("epsilon_wc_work_q_omega");
        const double freq = frequencies[ifreq];
        std::vector<double> packed_buf;
        if (direct_2d::has_blacs_chi0_sym(&chi0, freq, q))
        {
            packed_buf = direct_2d::take_blacs_chi0_sym(&chi0, freq, q);
            sym_layout.unpack_upper_half_diag(packed_buf.data(), tile.ptr());
            upload(lu, tile.ptr(), desc);
            LaConnector::symmetrize_from_upper_half_diag(desc.m(), lu.data(), wc.data(), desc);
            LaConnector::synchronize(desc);
        }
        else
        {
            const auto response = direct_2d::take_blacs_chi0_real(&chi0, freq, q);
            upload(wc, response.ptr(), desc);
        }
        headwing.compute_gamma_headwing_wc_direct_real(
            as_int(ifreq), range.lambda0, e.data(), desc_e, v.data(), wc.data(), lu.data(), desc,
            global::dev_opts.wc_direct_solver, pivots.data(), strict_2d, true, &range);
        LaConnector::copy_local(tile.ptr(), wc.data(), tile_size(desc), desc);
        LaConnector::synchronize(desc);
        if (packed_buf.size() != sym_layout.packed_size)
            packed_buf.resize(sym_layout.packed_size);
        sym_layout.pack(tile.ptr(), packed_buf.data());
        result.real_sym_q[freq].emplace(q, std::move(packed_buf));
        profiler.stop("epsilon_wc_work_q_omega");
        global::lib_printf_root("Time for Wc(i_q=1, i_omega=%zu) (seconds, Wall/CPU): %f %f\n",
                                ifreq + 1, profiler.get_wall_time_last("epsilon_wc_work_q_omega"),
                                profiler.get_cpu_time_last("epsilon_wc_work_q_omega"));
    }
    std::vector<double>().swap(range.wings);
    return result;
}
#else
std::unique_ptr<GammaWcRange> make_gamma_wc_range(
    const AbfTransform &, const Vector3_Order<double> &, const atpair_k_cplx_mat_t &,
    const AtomicBasis &, const diele_func &, const BlacsCtxtHandler &)
{
    return nullptr;
}

WcFreqQResult compute_Wc_gamma_range(const Chi0 &, const Vector3_Order<double> &, GammaWcRange &,
                                     diele_func &, bool)
{
    throw LIBRPA_RUNTIME_ERROR("Wc in the range of the auxiliary transformation requires LibRI");
}
#endif
}  // namespace librpa_int
