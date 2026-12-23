#include "native_velocity.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <vector>

#include "../io/global_io.h"
#include "../math/scalapack_connector.h"
#include "../math/utils_matrix_m_mpi.h"
#include "../mpi/collective_stage.h"
#include "../utils/constants.h"
#include "../utils/error.h"
#include "bloch_operator.h"
#include "meanfield_mpi.h"

namespace
{
using namespace librpa_int;

// Products in one complete eigenframe on one process grid.
class FrameProjector
{
public:
    FrameProjector(const BlacsCtxtHandler &grid, const int n, const int n_lower,
                   const ArrayDesc &pairs)
        : n_(n),
          n_lower_(n_lower),
          grid_(grid),
          operators(grid),
          bands_(grid),
          lower_bands_(grid),
          lower_orbitals_(grid),
          lower_pairs_(grid)
    {
        const int block = get_capped_blacs_block_size(n, wfc_gemm_block_size_opt, grid);
        operators.init(n, n, block, block, 0, 0);
        bands_.init(n, n, block, block, 0, 0);
        lower_bands_.init(n_lower, n, block, block, 0, 0);
        lower_orbitals_.init(n_lower, n, block, block, 0, 0);
        lower_pairs_.init(n_lower, n, pairs.mb(), pairs.nb(), 0, 0);
    }

    // Largest element of U^H X U - diagonal.
    double frame_residual(const Matz &x, const Matz &u, const std::vector<double> &diagonal) const
    {
        const auto xu = multiply(x, u);
        auto product = init_local_mat<cplxdb>(bands_, MAJOR::COL);
        ScalapackConnector::pgemm_f('C', 'N', n_, n_, n_, 1.0, u.ptr(), 1, 1, operators.desc,
                                    xu.ptr(), 1, 1, operators.desc, 0.0, product.ptr(), 1, 1,
                                    bands_.desc);
        for (int column = 0; column != bands_.n_loc(); ++column)
        {
            const int band = bands_.indx_l2g_c(column);
            const int row = bands_.indx_g2l_r(band);
            if (row >= 0) product(row, column) -= diagonal[band];
        }
        return maximum(product);
    }

    // Largest element of X - X^H.
    double hermiticity_residual(const Matz &x) const
    {
        auto difference = x.copy();
        ScalapackConnector::ptranc_f(n_, n_, 1.0, x.ptr(), 1, 1, operators.desc, -1.0,
                                     difference.ptr(), 1, 1, operators.desc);
        return maximum(difference);
    }

    // Rows [0, n_lower) of U^H X U.
    Matz lower_rows(const Matz &x, const Matz &u) const
    {
        auto left = init_local_mat<cplxdb>(lower_orbitals_, MAJOR::COL);
        ScalapackConnector::pgemm_f('C', 'N', n_lower_, n_, n_, 1.0, u.ptr(), 1, 1, operators.desc,
                                    x.ptr(), 1, 1, operators.desc, 0.0, left.ptr(), 1, 1,
                                    lower_orbitals_.desc);
        auto result = init_local_mat<cplxdb>(lower_bands_, MAJOR::COL);
        ScalapackConnector::pgemm_f('N', 'N', n_lower_, n_, n_, 1.0, left.ptr(), 1, 1,
                                    lower_orbitals_.desc, u.ptr(), 1, 1, operators.desc, 0.0,
                                    result.ptr(), 1, 1, lower_bands_.desc);
        return result;
    }

    // As above, and the largest imaginary part on the complete diagonal.
    Matz lower_rows(const Matz &x, const Matz &u, double &imaginary_diagonal) const
    {
        const auto xu = multiply(x, u);
        std::vector<double> diagonal(n_, 0.0);
        for (int column = 0; column != operators.n_loc(); ++column)
            for (int row = 0; row != operators.m_loc(); ++row)
                diagonal[operators.indx_l2g_c(column)] +=
                    (std::conj(u(row, column)) * xu(row, column)).imag();
        MPI_Allreduce(MPI_IN_PLACE, diagonal.data(), n_, MPI_DOUBLE, MPI_SUM, grid_.comm());
        imaginary_diagonal = 0.0;
        for (const double value : diagonal)
            imaginary_diagonal = std::max(imaginary_diagonal, finite_magnitude(value));
        auto result = init_local_mat<cplxdb>(lower_bands_, MAJOR::COL);
        ScalapackConnector::pgemm_f('C', 'N', n_lower_, n_, n_, 1.0, u.ptr(), 1, 1, operators.desc,
                                    xu.ptr(), 1, 1, operators.desc, 0.0, result.ptr(), 1, 1,
                                    lower_bands_.desc);
        return result;
    }

    // Rows [0, n_lower) of -E_i dS_ij + i (E_i - E_j) r_ij in the band frame.
    Matz overlap_terms(const Matz &ds, const Matz &r, const Matz &u,
                       const std::vector<double> &energies) const
    {
        auto result = lower_rows(ds, u);
        const auto position = lower_rows(r, u);
        for (int column = 0; column != lower_bands_.n_loc(); ++column)
            for (int row = 0; row != lower_bands_.m_loc(); ++row)
            {
                const double lower = energies[lower_bands_.indx_l2g_r(row)];
                const double upper = energies[lower_bands_.indx_l2g_c(column)];
                result(row, column) = -lower * result(row, column) +
                                      cplxdb(0.0, lower - upper) * position(row, column);
            }
        return result;
    }

    // Move the lower rows to the pair layout and store v(upper, lower).
    ComplexMatrix store(const Matz &velocity) const
    {
        auto moved = init_local_mat<cplxdb>(lower_pairs_, MAJOR::COL);
        ScalapackConnector::pgemr2d_f(n_lower_, n_, velocity.ptr(), 1, 1, lower_bands_.desc,
                                      moved.ptr(), 1, 1, lower_pairs_.desc, grid_.ictxt);
        ComplexMatrix result(lower_pairs_.n_loc(), lower_pairs_.m_loc(), false);
        for (int upper = 0; upper != result.nr; ++upper)
            for (int lower = 0; lower != result.nc; ++lower)
                result(upper, lower) = std::conj(moved(lower, upper));
        return result;
    }

    static double maximum(const Matz &matrix)
    {
        double result = 0.0;
        for (std::size_t i = 0; i != matrix.size(); ++i)
            result = std::max(result, finite_magnitude(std::abs(matrix.ptr()[i])));
        return result;
    }

private:
    // MPI_MAX must see a failed value, and NaN has no order.
    static double finite_magnitude(const double value)
    {
        return std::isfinite(value) ? std::abs(value) : std::numeric_limits<double>::max();
    }

    Matz multiply(const Matz &x, const Matz &u) const
    {
        auto result = init_local_mat<cplxdb>(operators, MAJOR::COL);
        ScalapackConnector::pgemm_f('N', 'N', n_, n_, n_, 1.0, x.ptr(), 1, 1, operators.desc,
                                    u.ptr(), 1, 1, operators.desc, 0.0, result.ptr(), 1, 1,
                                    operators.desc);
        return result;
    }

    int n_, n_lower_;
    const BlacsCtxtHandler &grid_;

public:
    //! Layout of the AO operators and of the frame U (AO rows, band columns).
    ArrayDesc operators;

private:
    ArrayDesc bands_, lower_bands_, lower_orbitals_, lower_pairs_;
};

void check_input(const MeanField &mf, const PeriodicBoundaryData &pbc, const ArrayDesc *desc_wfc,
                 const std::vector<int> &kpoints, const LibrpaDistributedVelocityInput &input)
{
    const int n = mf.get_n_states(), nk = mf.get_n_kpoints(), ns = mf.get_n_spins();
    const int nao = mf.get_n_aos(), nspinor = mf.get_n_spinor();
    const bool collinear = nspinor == 1 && (ns == 1 || ns == 2);
    const bool spinor = nspinor == 2 && ns == 1;
    if ((!collinear && !spinor) || n <= 0 || nao * nspinor != n)
        throw LIBRPA_RUNTIME_ERROR(
            "Native velocity requires one/two collinear spins or one two-component "
            "spinor channel and complete AO-spinor/band frames");
    if (nk <= 0 || static_cast<int>(pbc.kfrac_list.size()) != nk ||
        static_cast<int>(pbc.weight_k.size()) != nk || nk != pbc.get_n_cells_bvk())
        throw LIBRPA_RUNTIME_ERROR("Native velocity requires the full SCF k mesh");
    for (const double weight : pbc.weight_k)
        if (!std::isfinite(weight) || std::abs(weight - 1.0 / nk) > 1e-8)
            throw LIBRPA_RUNTIME_ERROR(
                "Native velocity k weights disagree with the full mesh");
    for (int spin = 0; spin < ns; ++spin)
        for (int ik = 0; ik < nk; ++ik)
            for (int band = 0; band < n; ++band)
                if (!std::isfinite(mf.get_eigenvals()[spin](ik, band)))
                    throw LIBRPA_RUNTIME_ERROR(
                        "Native velocity found a non-finite eigenvalue");
    const int n_bands_local = desc_wfc ? desc_wfc->n_loc() : n;
    const int n_aos_local = desc_wfc ? desc_wfc->m_loc() : nao;
    for (int spin = 0; spin < ns; ++spin)
        for (int component = 0; component < nspinor; ++component)
            for (const int ik : kpoints)
            {
                const auto *wfc = mf.find_wfc(spin, component, ik);
                const bool present = wfc != nullptr && wfc->size != 0;
                const bool required = desc_wfc && n_bands_local > 0 && n_aos_local > 0;
                if (present ? wfc->nr != n_bands_local || wfc->nc != n_aos_local : required)
                    throw LIBRPA_RUNTIME_ERROR(
                        "Native velocity found a partial SCF spinor block");
            }
    if (input.dimension != n || input.n_spins != ns || !input.hamiltonian)
        throw LIBRPA_INVALID_ARGUMENT("Native operators do not match the complete SCF frame");
    for (int spin = 0; spin < ns; ++spin) check_entries(input.hamiltonian[spin], n);
    check_entries(input.overlap, n);
    for (const auto &position : input.position) check_entries(position, n);
}
}  // namespace

librpa_int::NativeVelocityResult librpa_int::build_native_velocity(
    const MeanField &mf, const PeriodicBoundaryData &pbc, const MpiCommHandler &comm,
    const BlacsCtxtHandler &world_grid, const KPointBlacsParallelContext *kpoint_groups,
    const ArrayDesc *desc_wfc, const LibrpaDistributedVelocityInput &local_input,
    const bool all_pairs, const HamiltonianCorrection &correction)
{
    const int n = mf.get_n_states(), nk = mf.get_n_kpoints(), ns = mf.get_n_spins();
    const KPointGrids grids(comm, world_grid, kpoint_groups, nk);
    const auto &local_kpoints = grids.kpoints[grids.group];
    collective_all_stage(comm, "Native velocity input",
                         [&] { check_input(mf, pbc, desc_wfc, local_kpoints, local_input); });

    NativeVelocityResult result;
    auto &velocity = result.velocity;
    velocity = make_headwing_velocity(mf, world_grid, kpoint_groups, all_pairs);
    velocity.native = true;

    const FrameProjector projector(grids.grid, n, velocity.n_lower, velocity.pairs);
    const auto &desc = projector.operators;
    const auto distribute = [&](const LibrpaLocalizedEntries &entries, const Completion completion)
    { return BlochOperator(comm, grids, desc, entries, completion, mf.get_n_spinor()); };
    const auto overlap = distribute(local_input.overlap, Completion::Hermitian);
    std::vector<BlochOperator> positions, hamiltonians;
    for (const auto &position : local_input.position)
        positions.push_back(distribute(position, Completion::Position));
    for (int spin = 0; spin < ns; ++spin)
        hamiltonians.push_back(distribute(local_input.hamiltonian[spin], Completion::None));

    const auto hamiltonian = [&](const int spin, const std::vector<int> &round, const int axis)
    {
        auto h = hamiltonians[spin].sum(round, pbc, axis);
        if (correction)
        {
            const auto added = correction(spin, round, axis);
            if (round[grids.group] >= 0) h += added;
        }
        return h;
    };

    // Input row of a local operator row, to find the completed triangle of r.
    const int nao = mf.get_n_aos(), nspinor = mf.get_n_spinor();
    const auto input_index = [&](const int index)
    { return index % nao * nspinor + index / nao; };

    std::vector<std::array<double, 4>> residuals(static_cast<std::size_t>(ns) * nk, {0, 0, 0, 0});
    for (int i = 0; i != grids.n_rounds(); ++i)
    {
        // Every group joins the operator sums; a group without a k point skips the rest.
        const auto round = grids.round(i);
        const int ik = round[grids.group];
        const bool active = ik >= 0;
        std::vector<Matz> frames(ns);
        std::vector<std::vector<double>> energies(ns);
        std::vector<std::array<Matz, 3>> overlap_terms(ns);
        {
            const auto s = overlap.sum(round, pbc);
            for (int spin = 0; active && spin < ns; ++spin)
            {
                frames[spin] = load_frame(mf, spin, ik, comm, grids.grid, desc_wfc, desc);
                for (int band = 0; band < n; ++band)
                    energies[spin].push_back(mf.get_eigenvals()[spin](ik, band));
                residuals[spin * nk + ik][0] =
                    projector.frame_residual(s, frames[spin], std::vector<double>(n, 1.0));
            }
        }
        for (int axis = 0; axis < 3; ++axis)
        {
            const auto ds = overlap.sum(round, pbc, axis);
            auto r = positions[axis].sum(round, pbc);
            if (!active) continue;
            for (int column = 0; column != desc.n_loc(); ++column)
                for (int row = 0; row != desc.m_loc(); ++row)
                    if (input_index(desc.indx_l2g_r(row)) >= input_index(desc.indx_l2g_c(column)))
                        r(row, column) -= cplxdb(0.0, 1.0) * ds(row, column);
            for (int spin = 0; spin < ns; ++spin)
                overlap_terms[spin][axis] =
                    projector.overlap_terms(ds, r, frames[spin], energies[spin]);
        }
        for (int spin = 0; spin < ns; ++spin)
        {
            const auto h = hamiltonian(spin, round, -1);
            if (active)
            {
                auto &residual = residuals[spin * nk + ik];
                residual[1] = projector.frame_residual(h, frames[spin], energies[spin]);
                residual[2] = projector.hermiticity_residual(h);
            }
            for (int axis = 0; axis < 3; ++axis)
            {
                const auto dh = hamiltonian(spin, round, axis);
                if (!active) continue;
                // dS is Hermitian by construction, so only dH can make the diagonal complex.
                double imaginary_diagonal = 0.0;
                auto v = projector.lower_rows(dh, frames[spin], imaginary_diagonal);
                v += overlap_terms[spin][axis];
                auto &residual = residuals[spin * nk + ik][3];
                residual = std::max(residual, imaginary_diagonal);
                if (FrameProjector::maximum(v) == std::numeric_limits<double>::max())
                    residual = std::numeric_limits<double>::max();
                velocity.blocks[spin][ik][axis] = projector.store(v);
            }
        }
    }

    comm.allreduce(MPI_IN_PLACE, residuals.front().data(), static_cast<int>(4 * residuals.size()),
                   MPI_MAX);
    for (const auto &residual : residuals)
        for (int i = 0; i < 4; ++i)
            result.residuals[i] = std::max(result.residuals[i], residual[i]);
    collective_all_stage(
        comm, "Native velocity frame",
        [&]
        {
            if (!comm.is_root()) return;
            for (int spin = 0; spin < ns; ++spin)
                for (int ik = 0; ik < nk; ++ik)
                {
                    const auto &residual = residuals[spin * nk + ik];
                    if (residual[0] <= 1e-6 && residual[1] <= 1e-4 / HA2EV &&
                        residual[2] <= 1e-4 / HA2EV && residual[3] <= 1e-8)
                        continue;
                    std::ostringstream message;
                    message << std::scientific << "spin=" << spin << " k=" << ik
                            << " metric=" << residual[0] << " frame_Ha=" << residual[1]
                            << " hermiticity_Ha=" << residual[2]
                            << " diagonal_imag_HaBohr=" << residual[3];
                    throw LIBRPA_RUNTIME_ERROR(message.str());
                }
        });
    return result;
}
