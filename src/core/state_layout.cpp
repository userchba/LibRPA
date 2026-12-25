#include "state_layout.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../math/la_connector.h"
#include "meanfield_mpi.h"

namespace librpa_int
{
namespace
{

using Descriptor = std::array<int, 9>;

Descriptor descriptor(const ArrayDesc *desc, const int m, const int n)
{
    Descriptor result{1, -1, m, n, m, n, 0, 0, std::max(m, 1)};
    if (desc != nullptr) std::copy_n(desc->desc, 9, result.begin());
    return result;
}

// The complete matrix on one rank of the world grid.
Descriptor complete_descriptor(const BlacsCtxtHandler &world, const int rank, const int m,
                               const int n)
{
    const auto [prow, pcol] = world.get_pcoord(rank);
    return {1, world.ictxt, m, n, m, n, prow, pcol, std::max(m, 1)};
}

void move_matrix(const int m, const int n, const cplxdb *a, const Descriptor &desc_a, cplxdb *b,
                 const Descriptor &desc_b, const int ictxt)
{
    // pgemr2d has buffers of the size of its local parts and can count their bytes in an int.
    // Move at most 1 GiB of the global matrix at a time.
    constexpr int max_elements = 1 << 26;
    const int max_columns = std::max(1, max_elements / std::max(m, 1));
    cplxdb unused_a{}, unused_b{};
    for (int column = 0; column < n; column += max_columns)
        ScalapackConnector::pgemr2d_f(m, std::min(max_columns, n - column),
                                      a != nullptr ? a : &unused_a, 1, column + 1, desc_a.data(),
                                      b != nullptr ? b : &unused_b, 1, column + 1, desc_b.data(),
                                      ictxt);
}

bool finite(const cplxdb &value)
{
    return std::isfinite(value.real()) && std::isfinite(value.imag());
}

bool all_finite(const cplxdb *values, const std::size_t size)
{
    return size == 0 || std::all_of(values, values + size, finite);
}

const cplxdb *data(const ComplexMatrix &matrix)
{
    static const cplxdb empty{};
    return matrix.c != nullptr ? matrix.c : &empty;
}

}  // namespace

void redistribute_matrix(const int m, const int n, const cplxdb *a, const ArrayDesc *desc_a,
                         cplxdb *b, const ArrayDesc *desc_b, const int world_ictxt)
{
    move_matrix(m, n, a, descriptor(desc_a, m, n), b, descriptor(desc_b, m, n), world_ictxt);
}

StateLayout::StateLayout(const BlacsCtxtHandler &world_in, const KPointBlacsParallelContext &grid_in,
                         const ArrayDesc &wfc_in)
    : world(world_in), grid(grid_in), wfc(wfc_in), states(grid_in.blacs_h)
{
    if (!world.is_initialized() || !grid.is_initialized() || !wfc.is_initialized() ||
        wfc.ictxt() != grid.blacs_h.ictxt)
        throw LIBRPA_RUNTIME_ERROR("The state layout needs matching k-point and BLACS grids");
    states.init(wfc.n(), wfc.n(), wfc.nb(), wfc.nb(), 0, 0);
    LaConnector::select_backend(wfc, grid.blacs_h, world);
    LaConnector::select_backend(states, grid.blacs_h, world);
}

void StateLayout::check(const SpinKMatrixMap &matrices, const int n_spins,
                        const std::string &label) const
{
    for (int spin = 0; spin < n_spins; ++spin)
        for (const int k : grid.kpoints_local())
        {
            const auto by_k = matrices.find(spin);
            if (by_k == matrices.end() || by_k->second.count(k) == 0)
                throw std::invalid_argument(label + " is incomplete");
            const Matz &matrix = by_k->second.at(k);
            if (!matrix.is_col_major() || matrix.nr() != states.m_loc() ||
                matrix.nc() != states.n_loc())
                throw std::invalid_argument(label + " has an invalid shape");
            if (!all_finite(matrix.ptr(), matrix.size()))
                throw std::invalid_argument(label + " contains non-finite data");
        }
}

void StateLayout::check(const MeanField &mf, const std::string &label) const
{
    if (!mf.initialized() || mf.get_n_kpoints() != n_kpoints() || mf.get_n_aos() != wfc.m() ||
        mf.get_n_states() != wfc.n())
        throw std::invalid_argument(label + " mean field differs from its state layout");
    for (int spin = 0; spin < mf.get_n_spins(); ++spin)
        for (int spinor = 0; spinor < mf.get_n_spinor(); ++spinor)
            for (const int k : grid.kpoints_local())
            {
                const ComplexMatrix *block = mf.find_wfc(spin, spinor, k);
                if (block == nullptr || block->nr != wfc.n_loc() || block->nc != wfc.m_loc())
                    throw std::invalid_argument(
                        label + " wavefunction map is incomplete or has an invalid shape");
                if (!all_finite(block->c, block->size))
                    throw std::invalid_argument(label + " wavefunction contains non-finite data");
            }
}

Matz StateLayout::adjoint(const Matz &a) const
{
    Matz result(states.m_loc(), states.n_loc(), MAJOR::COL);
    ScalapackConnector::ptranc_f(n_states(), n_states(), 1.0, a.ptr(), 1, 1, states.desc, 0.0,
                                 result.ptr(), 1, 1, states.desc);
    return result;
}

Matz StateLayout::multiply(const char op_a, const Matz &a, const char op_b, const Matz &b) const
{
    const int n = n_states();
    Matz result(states.m_loc(), states.n_loc(), MAJOR::COL);
    LaConnector::pgemm_host<cplxdb>(op_a, op_b, n, n, n, 1.0, a.ptr(), states, b.ptr(), states, 0.0,
                                    result.ptr(), states);
    return result;
}

std::vector<cplxdb> StateLayout::rotated_diagonal(const Matz &u, const Matz &m) const
{
    const Matz product = multiply('N', m, 'N', u);
    std::vector<cplxdb> local(n_states()), result(local.size());
    for (int j = 0; j < u.nc(); ++j)
        for (int i = 0; i < u.nr(); ++i)
            local[states.indx_l2g_c(j)] += std::conj(u(i, j)) * product(i, j);
    grid.comm_blacs_h.allreduce(local.data(), result.data(), n_states(), MPI_SUM);
    return result;
}

ArrayDesc StateLayout::aos() const
{
    // The backend of wfc, not of world, which can get a handle after this layout.
    ArrayDesc result = wfc;
    result.reset_handler(grid.blacs_h);
    result.init(wfc.m(), wfc.m(), wfc.mb(), wfc.mb(), 0, 0);
    return result;
}

void StateLayout::add_projection(const cplxdb *bra, const Matz &o, const cplxdb *ket,
                                 Matz &sum) const
{
    const ArrayDesc ao = aos();
    const int nao = wfc.m(), n = n_states();
    Matz o_ket(wfc.m_loc(), wfc.n_loc(), MAJOR::COL);
    LaConnector::pgemm_host<cplxdb>('N', 'N', nao, n, nao, 1.0, o.ptr(), ao, ket, wfc, 0.0,
                                    o_ket.ptr(), wfc);
    LaConnector::pgemm_host<cplxdb>('C', 'N', n, n, nao, 1.0, bra, wfc, o_ket.ptr(), wfc, 1.0,
                                    sum.ptr(), states);
}

Matz StateLayout::gather(const cplxdb *local, const ArrayDesc &desc, const int kpoint) const
{
    const int m = desc.m(), n = desc.n();
    Matz full = comm().is_root() ? Matz(m, n, MAJOR::COL) : Matz(0, 0, MAJOR::COL);
    move_matrix(m, n, local, descriptor(grid.owns_kpoint(kpoint) ? &desc : nullptr, m, n),
                full.ptr(), complete_descriptor(world, 0, m, n), world.ictxt);
    return full;
}

Matz StateLayout::gather(const SpinKMatrixMap &matrices, const int spin, const int kpoint) const
{
    return gather(grid.owns_kpoint(kpoint) ? matrices.at(spin).at(kpoint).ptr() : nullptr, states,
                  kpoint);
}

Matz StateLayout::gather(const MeanField &mf, const int spin, const int spinor,
                         const int kpoint) const
{
    return gather(grid.owns_kpoint(kpoint) ? mf.find_wfc(spin, spinor, kpoint)->c : nullptr, wfc,
                  kpoint);
}

SpinKMatrixMap StateLayout::gather(const SpinKMatrixMap &matrices, const int n_spins) const
{
    SpinKMatrixMap result;
    for (int spin = 0; spin < n_spins; ++spin)
        for (int k = 0; k < n_kpoints(); ++k)
        {
            Matz full = gather(matrices, spin, k);
            if (comm().is_root()) result[spin][k] = std::move(full);
        }
    return result;
}

void StateLayout::scatter(const cplxdb *full, const int source, cplxdb *local,
                          const ArrayDesc &desc, const int kpoint) const
{
    const int m = desc.m(), n = desc.n();
    move_matrix(m, n, full, complete_descriptor(world, source, m, n), local,
                descriptor(grid.owns_kpoint(kpoint) ? &desc : nullptr, m, n), world.ictxt);
}

std::vector<matrix> StateLayout::real_diagonals(const SpinKMatrixMap &matrices,
                                                const int n_spins) const
{
    const int nk = n_kpoints(), n = n_states();
    std::vector<matrix> result;
    for (int spin = 0; spin < n_spins; ++spin)
    {
        matrix local(nk, n);
        for (const int k : grid.kpoints_local())
        {
            const Matz &block = matrices.at(spin).at(k);
            for (int j = 0; j < block.nc(); ++j)
            {
                const int i = states.indx_g2l_r(states.indx_l2g_c(j));
                if (i >= 0) local(k, states.indx_l2g_c(j)) = block(i, j).real();
            }
        }
        result.emplace_back(nk, n);
        comm().allreduce(local.c, result.back().c, nk * n, MPI_SUM);
    }
    return result;
}

double StateLayout::maximum(const double local) const
{
    double result = 0.0;
    comm().allreduce(&local, &result, 1, MPI_MAX);
    return result;
}

double StateLayout::hermiticity_error(const SpinKMatrixMap &matrices) const
{
    double error = 0.0;
    for (const auto &[spin, by_k] : matrices)
        for (const auto &[k, matrix] : by_k)
        {
            const Matz transposed = adjoint(matrix);
            for (std::size_t i = 0; i < matrix.size(); ++i)
            {
                const double difference = std::abs(matrix.ptr()[i] - transposed.ptr()[i]);
                error = std::isfinite(difference) ? std::max(error, difference)
                                                  : std::numeric_limits<double>::infinity();
                if (!std::isfinite(error)) break;
            }
        }
    return maximum(error);
}

StateGrids::StateGrids(const MPI_Comm comm, const int n_kpoints, const int n_aos,
                       const int n_states)
    : world(comm)
{
    world.init();
    world.set_square_grid();
    KPointBlacsProcessShape shape;
    shape.favor_square_blacs_grid = true;
    grid.init(shape, comm, n_kpoints);
    wfc = grid.create_array_desc(
        n_aos, n_states, get_capped_blacs_block_size(n_aos, wfc_gemm_block_size_opt, grid.blacs_h),
        get_capped_blacs_block_size(n_states, wfc_gemm_block_size_opt, grid.blacs_h));
}

FrameRotation rotation_between_frames(const StateLayout &layout, const MeanField &basis,
                                      const MeanField &frame, const int spin, const int kpoint)
{
    const auto &wfc = layout.wfc;
    const auto &states = layout.states;
    const int ictxt = wfc.ictxt(), nao = wfc.m(), n = wfc.n(), n_spinor = basis.get_n_spinor();
    const int rows = nao * n_spinor;
    // The triangular solve inside p?gels needs square blocks.
    const int block = std::min(wfc.mb(), wfc.nb());
    ArrayDesc stacked(layout.grid.blacs_h);
    stacked.init(rows, n, block, block, 0, 0);
    const auto stack = [&](const MeanField &source)
    {
        Matz result(stacked.m_loc(), stacked.n_loc(), MAJOR::COL);
        for (int spinor = 0; spinor < n_spinor; ++spinor)
            ScalapackConnector::pgemr2d_f(nao, n, data(*source.find_wfc(spin, spinor, kpoint)), 1, 1,
                                          wfc.desc, result.ptr(), 1 + spinor * nao, 1, stacked.desc,
                                          ictxt);
        return result;
    };
    const Matz a = stack(basis), b = stack(frame);

    // C need not be Euclidean-orthonormal, and it may have fewer states than AO
    // components, so solve the least-squares problem.
    Matz factors = a.copy(), solution = b.copy();
    cplxdb query{};
    int info = 0;
    ScalapackConnector::pgels_f('N', rows, n, n, factors.ptr(), 1, 1, stacked.desc, solution.ptr(),
                                1, 1, stacked.desc, &query, -1, info);
    if (info == 0)
    {
        std::vector<cplxdb> work(std::max(1, static_cast<int>(query.real())));
        ScalapackConnector::pgels_f('N', rows, n, n, factors.ptr(), 1, 1, stacked.desc,
                                    solution.ptr(), 1, 1, stacked.desc, work.data(),
                                    static_cast<int>(work.size()), info);
    }
    if (info != 0) throw std::runtime_error("The states of a k point are linearly dependent");
    FrameRotation result;
    result.unitary = Matz(states.m_loc(), states.n_loc(), MAJOR::COL);
    ScalapackConnector::pgemr2d_f(n, n, solution.ptr(), 1, 1, stacked.desc, result.unitary.ptr(), 1,
                                  1, states.desc, ictxt);

    // The square blocks of p?gels can differ from the blocks of the states.
    Matz residual = b.copy();
    ScalapackConnector::pgemm_f('N', 'N', rows, n, n, -1.0, a.ptr(), 1, 1, stacked.desc,
                                result.unitary.ptr(), 1, 1, states.desc, 1.0, residual.ptr(), 1, 1,
                                stacked.desc);
    double squares[2]{}, maxima[3]{};
    for (std::size_t i = 0; i < b.size(); ++i)
    {
        squares[0] += std::norm(residual.ptr()[i]);
        squares[1] += std::norm(b.ptr()[i]);
        maxima[0] = std::max(maxima[0], std::abs(residual.ptr()[i]));
        maxima[1] = std::max(maxima[1], std::abs(b.ptr()[i]));
    }
    const Matz metric = layout.multiply('C', result.unitary, 'N', result.unitary);
    for (int j = 0; j < metric.nc(); ++j)
        for (int i = 0; i < metric.nr(); ++i)
        {
            const double identity = states.indx_l2g_r(i) == states.indx_l2g_c(j) ? 1.0 : 0.0;
            maxima[2] = std::max(maxima[2], std::abs(metric(i, j) - identity));
        }
    const auto &group = layout.grid.comm_blacs_h;
    double sums[2]{}, largest[3]{};
    group.allreduce(squares, sums, 2, MPI_SUM);
    group.allreduce(maxima, largest, 3, MPI_MAX);
    // The sums keep a NaN, which std::max drops.
    if (std::isfinite(sums[0]) && largest[1] > 0.0)
    {
        result.reconstruction_error =
            std::max(std::sqrt(sums[0] / sums[1]), largest[0] / largest[1]);
        result.unitarity_error = largest[2];
    }
    else
        result.reconstruction_error = std::numeric_limits<double>::infinity();
    return result;
}

}  // namespace librpa_int
