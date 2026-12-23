#include "fixed_basis.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../../math/la_connector.h"
#include "../../mpi/collective_stage.h"

namespace librpa_int
{
namespace qsgw
{
namespace
{

constexpr double HERMITIAN_TOLERANCE = 1.0e-10;

void require_same_meanfield_shape(const MeanField& live,
                                  const MeanField& reference)
{
    if (live.get_n_spins() != reference.get_n_spins() ||
        live.get_n_kpoints() != reference.get_n_kpoints() ||
        live.get_n_bands() != reference.get_n_bands() ||
        live.get_n_aos() != reference.get_n_aos() ||
        live.get_n_spinor() != reference.get_n_spinor())
    {
        throw std::invalid_argument(
            "QSGW live and reference mean fields have different shapes");
    }
}

void require_same_wfc_distribution(const MeanField& live,
                                   const MeanField& reference)
{
    const auto& live_wfc = live.get_eigenvectors();
    const auto& reference_wfc = reference.get_eigenvectors();
    if (live_wfc.size() != reference_wfc.size())
    {
        throw std::invalid_argument(
            "QSGW live and reference WFC distributions differ");
    }
    for (const auto& [spin, reference_spin] : reference_wfc)
    {
        const auto live_spin_it = live_wfc.find(spin);
        if (live_spin_it == live_wfc.end() ||
            live_spin_it->second.size() != reference_spin.size())
        {
            throw std::invalid_argument(
                "QSGW live and reference WFC distributions differ");
        }
        for (const auto& [spinor, reference_spinor] : reference_spin)
        {
            const auto live_spinor_it = live_spin_it->second.find(spinor);
            if (live_spinor_it == live_spin_it->second.end() ||
                live_spinor_it->second.size() != reference_spinor.size())
            {
                throw std::invalid_argument(
                    "QSGW live and reference WFC distributions differ");
            }
            for (const auto& [kpoint, reference_block] : reference_spinor)
            {
                const auto live_block_it =
                    live_spinor_it->second.find(kpoint);
                if (live_block_it == live_spinor_it->second.end() ||
                    live_block_it->second.nr != reference_block.nr ||
                    live_block_it->second.nc != reference_block.nc)
                {
                    throw std::invalid_argument(
                        "QSGW live and reference WFC distributions differ");
                }
            }
        }
    }
}

// Local storage of a wave function. Empty blocks have no allocation.
template <typename T>
T* data(T* pointer)
{
    static cplxdb empty{};
    return pointer != nullptr ? pointer : &empty;
}

// The velocity block (local upper, local lower) is the column-major v^T.
void require_state_blocks(const StateLayout& layout, const DistributedVelocity& velocity)
{
    const ArrayDesc& pairs = velocity.pairs;
    if (velocity.n_lower != layout.n_states() || pairs.m() != layout.n_states() ||
        pairs.ictxt() != layout.states.ictxt() || pairs.nb() != layout.states.nb() ||
        pairs.mb() != layout.states.mb() || velocity.kpoints != layout.grid.kpoints_local())
        throw std::invalid_argument("QSGW velocity is not distributed as its state matrices");
    for (const auto& by_k : velocity.blocks)
    {
        if (static_cast<int>(by_k.size()) != layout.n_kpoints())
            throw std::invalid_argument("QSGW velocity k-point map is incomplete");
        for (const int k : velocity.kpoints)
            for (const ComplexMatrix& block : by_k[k])
            {
                if (block.nr != pairs.n_loc() || block.nc != pairs.m_loc())
                    throw std::invalid_argument("QSGW velocity matrix has an invalid shape");
                for (int i = 0; i < block.size; ++i)
                    if (!std::isfinite(block.c[i].real()) || !std::isfinite(block.c[i].imag()))
                        throw std::invalid_argument("QSGW velocity contains non-finite data");
            }
    }
}

// C_frame = C_basis U for all states, with a unitary U.
SpinKMatrixMap frame_rotations(const StateLayout& layout, const MeanField& basis,
                               const MeanField& frame, const std::string& label)
{
    constexpr double tolerance = 1.0e-8;
    collective_all_stage(layout.comm(), "QSGW " + label,
                         [&]
                         {
                             require_same_meanfield_shape(frame, basis);
                             layout.check(basis, "QSGW " + label + " input");
                             layout.check(frame, "QSGW " + label + " output");
                         });
    SpinKMatrixMap result;
    collective_all_stage(
        layout.comm(), "QSGW " + label + " rotation",
        [&]
        {
            for (int spin = 0; spin < basis.get_n_spins(); ++spin)
            {
                result[spin];
                for (const int k : layout.grid.kpoints_local())
                {
                    FrameRotation rotation = rotation_between_frames(layout, basis, frame, spin, k);
                    if (!(rotation.reconstruction_error <= tolerance))
                        throw std::runtime_error("QSGW " + label +
                                                 " differs from the reference subspace");
                    if (!(rotation.unitarity_error <= tolerance))
                        throw std::runtime_error("QSGW " + label + " rotation is not unitary");
                    result[spin][k] = std::move(rotation.unitary);
                }
            }
        });
    return result;
}

} // namespace

ScopedReferenceEigenvectors::ScopedReferenceEigenvectors(
    MeanField& live,
    const MeanField& reference)
    : live_(live),
      live_eigenvectors_(reference.get_eigenvectors())
{
    if (&live == &reference)
    {
        throw std::invalid_argument(
            "QSGW live and reference mean fields must be distinct");
    }
    require_same_meanfield_shape(live, reference);
    require_same_wfc_distribution(live, reference);
    live_.get_eigenvectors().swap(live_eigenvectors_);
}

ScopedReferenceEigenvectors::~ScopedReferenceEigenvectors() noexcept
{
    live_.get_eigenvectors().swap(live_eigenvectors_);
}

void prepare_interband_velocity(const StateLayout& layout, DistributedVelocity& velocity)
{
    const ArrayDesc& states = layout.states;
    collective_all_stage(
        layout.comm(), "QSGW interband velocity",
        [&]
        {
            require_state_blocks(layout, velocity);
            for (auto& by_k : velocity.blocks)
                for (const int k : velocity.kpoints)
                    for (ComplexMatrix& block : by_k[k])
                        for (int row = 0; row < block.nr; ++row)
                        {
                            const int column = states.indx_g2l_r(states.indx_l2g_c(row));
                            if (column >= 0) block(row, column) = 0.0;
                        }
        });
    double error = 0.0;
    const int n = layout.n_states();
    Matz adjoint(states.m_loc(), states.n_loc(), MAJOR::COL);
    for (const auto& by_k : velocity.blocks)
        for (const int k : velocity.kpoints)
            for (const ComplexMatrix& block : by_k[k])
            {
                ScalapackConnector::ptranc_f(n, n, 1.0, data(block.c), 1, 1, states.desc, 0.0,
                                             adjoint.ptr(), 1, 1, states.desc);
                for (int i = 0; i < block.size; ++i)
                    error = std::max(error, std::abs(block.c[i] - adjoint.ptr()[i]));
            }
    if (layout.maximum(error) > HERMITIAN_TOLERANCE)
        throw std::invalid_argument("QSGW interband velocity is not Hermitian");
}

void rotate_velocity(const StateLayout& layout, const SpinKMatrixMap& unitary,
                     DistributedVelocity& velocity)
{
    collective_all_stage(layout.comm(), "QSGW velocity rotation",
                         [&]
                         {
                             require_state_blocks(layout, velocity);
                             layout.check(unitary, static_cast<int>(velocity.blocks.size()),
                                          "QSGW velocity rotation");
                         });
    const ArrayDesc& states = layout.states;
    const int n = layout.n_states();
    Matz half(states.m_loc(), states.n_loc(), MAJOR::COL);
    for (int spin = 0; spin < static_cast<int>(velocity.blocks.size()); ++spin)
        for (const int k : velocity.kpoints)
        {
            const Matz& u = unitary.at(spin).at(k);
            Matz conjugate = u.copy();
            for (std::size_t i = 0; i < conjugate.size(); ++i)
                conjugate.ptr()[i] = std::conj(conjugate.ptr()[i]);
            for (ComplexMatrix& block : velocity.blocks[spin][k])
            {
                // (U^dagger v U)^T = U^T v^T U^*.
                ScalapackConnector::pgemm_f('N', 'N', n, n, n, 1.0, data(block.c), 1, 1,
                                            states.desc, conjugate.ptr(), 1, 1, states.desc, 0.0,
                                            half.ptr(), 1, 1, states.desc);
                ScalapackConnector::pgemm_f('T', 'N', n, n, n, 1.0, u.ptr(), 1, 1, states.desc,
                                            half.ptr(), 1, 1, states.desc, 0.0, data(block.c), 1, 1,
                                            states.desc);
            }
        }
}

void align_velocity_to_reference(const StateLayout& layout, const MeanField& source,
                                 const MeanField& reference, DistributedVelocity& velocity)
{
    SpinKMatrixMap unitary = frame_rotations(layout, source, reference, "velocity basis");
    // The input coefficients have a finite number of digits. One Newton step,
    // U <- U (3 - U^dagger U) / 2, removes their deviation from unitarity.
    for (auto& [spin, by_k] : unitary)
        for (auto& [k, u] : by_k)
        {
            const Matz cubic = layout.multiply('N', u, 'N', layout.multiply('C', u, 'N', u));
            for (std::size_t i = 0; i < u.size(); ++i)
                u.ptr()[i] = 1.5 * u.ptr()[i] - 0.5 * cubic.ptr()[i];
        }
    rotate_velocity(layout, unitary, velocity);
}

SpinKMatrixMap reference_basis_rotation(const StateLayout& layout, const MeanField& live,
                                        const MeanField& reference)
{
    return frame_rotations(layout, reference, live, "saved eigenframe");
}

SpinKMatrixMap diagonalize_in_reference_basis(const StateLayout& layout, MeanField& live,
                                              const MeanField& reference,
                                              const SpinKMatrixMap& hamiltonian,
                                              const std::string& eigensolver)
{
    if (&live == &reference)
    {
        throw std::invalid_argument(
            "QSGW live and reference mean fields must be distinct objects");
    }
    require_same_meanfield_shape(live, reference);
    const int n_spins = reference.get_n_spins();
    collective_all_stage(layout.comm(), "QSGW diagonalization input",
                         [&]
                         {
                             layout.check(reference, "QSGW reference");
                             layout.check(live, "QSGW live");
                             if (static_cast<int>(hamiltonian.size()) != n_spins)
                                 throw std::invalid_argument(
                                     "QSGW Hamiltonian spin map is incomplete");
                             layout.check(hamiltonian, n_spins, "QSGW Hamiltonian");
                         });
    if (layout.hermiticity_error(hamiltonian) > HERMITIAN_TOLERANCE)
        throw std::invalid_argument("QSGW Hamiltonian is not Hermitian");

    ArrayDesc states = layout.states;
    // The k-group grids have no DDLA handle, and the matrices are in host memory.
    std::string solver = "scalapack";
#ifdef LIBRPA_USE_ELPA
    if (eigensolver == "elpa")
    {
        solver = eigensolver;
        states.set_elpa_handle(false);
    }
#endif
    const int n = layout.n_states(), nao = layout.wfc.m(), n_kpoints = layout.n_kpoints();
    SpinKMatrixMap result;
    std::vector<double> local(static_cast<std::size_t>(n_spins) * n_kpoints * n);
    collective_all_stage(
        layout.comm(), "QSGW diagonalization",
        [&]
        {
            std::vector<double> eigenvalues(n);
            for (int spin = 0; spin < n_spins; ++spin)
            {
                result[spin];
                for (const int k : layout.grid.kpoints_local())
                {
                    Matz matrix = hamiltonian.at(spin).at(k).copy();
                    Matz unitary(states.m_loc(), states.n_loc(), MAJOR::COL);
                    int info = 0;
                    LaConnector::pheev('V', 'U', n, matrix.ptr(), 1, 1, states, eigenvalues.data(),
                                       unitary.ptr(), 1, 1, states, info, solver);
                    if (info != 0)
                        throw std::runtime_error("QSGW Hamiltonian diagonalization failed");
                    if (layout.grid.comm_blacs_h.is_root())
                        std::copy(eigenvalues.begin(), eigenvalues.end(),
                                  local.begin() +
                                      (static_cast<std::size_t>(spin) * n_kpoints + k) * n);
                    result[spin][k] = std::move(unitary);
                }
            }
        });
    for (const auto& [spin, by_k] : result)
        for (const auto& [k, unitary] : by_k)
            for (int spinor = 0; spinor < reference.get_n_spinor(); ++spinor)
                ScalapackConnector::pgemm_f(
                    'N', 'N', nao, n, n, 1.0, data(reference.find_wfc(spin, spinor, k)->c), 1, 1,
                    layout.wfc.desc, unitary.ptr(), 1, 1, states.desc, 0.0,
                    data(live.find_wfc(spin, spinor, k)->c), 1, 1, layout.wfc.desc);
    std::vector<double> energies(local.size());
    layout.comm().allreduce(local.data(), energies.data(), static_cast<int>(local.size()), MPI_SUM);
    for (int spin = 0; spin < n_spins; ++spin)
        std::copy_n(energies.begin() + static_cast<std::size_t>(spin) * n_kpoints * n,
                    static_cast<std::size_t>(n_kpoints) * n, live.get_eigenvals()[spin].c);
    return result;
}

} // namespace qsgw
} // namespace librpa_int
