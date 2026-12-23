#include "effective_hamiltonian.h"

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../../mpi/collective_stage.h"

namespace librpa_int
{
namespace qsgw
{
namespace
{

void check_terms(const StateLayout& layout, const int n_spins,
                 const std::vector<std::pair<const SpinKMatrixMap*, std::string>>& terms)
{
    collective_all_stage(
        layout.comm(), "QSGW Hamiltonian terms",
        [&]
        {
            if (n_spins <= 0) throw std::invalid_argument("QSGW reference Hamiltonian is empty");
            for (const auto& [term, label] : terms)
            {
                if (term == nullptr) continue;
                if (static_cast<int>(term->size()) > n_spins)
                    throw std::invalid_argument("QSGW " + label + " spin layout differs");
                layout.check(*term, n_spins, "QSGW " + label + " Hamiltonian");
            }
        });
}

}  // namespace

SpinKMatrixMap build_reference_hamiltonian(const StateLayout& layout, const MeanField& reference)
{
    if (!reference.initialized() || reference.get_n_kpoints() != layout.n_kpoints() ||
        reference.get_n_bands() != layout.n_states())
    {
        throw std::invalid_argument(
            "QSGW reference mean field is not initialized");
    }
    const ArrayDesc& states = layout.states;
    SpinKMatrixMap result;
    for (int spin = 0; spin < reference.get_n_spins(); ++spin)
    {
        // Every rank has all eigenvalues, so all ranks see the same error.
        const auto& eigenvalues = reference.get_eigenvals()[spin];
        for (std::size_t i = 0; i < eigenvalues.size; ++i)
            if (!std::isfinite(eigenvalues.c[i]))
                throw std::invalid_argument("QSGW reference eigenvalue is non-finite");
        result[spin];
        for (const int kpoint : layout.grid.kpoints_local())
        {
            Matz hamiltonian(states.m_loc(), states.n_loc(), MAJOR::COL);
            for (int column = 0; column < hamiltonian.nc(); ++column)
            {
                const int band = states.indx_l2g_c(column);
                const int row = states.indx_g2l_r(band);
                if (row >= 0) hamiltonian(row, column) = eigenvalues(kpoint, band);
            }
            result[spin][kpoint] = std::move(hamiltonian);
        }
    }
    return result;
}

SpinKMatrixMap assemble_effective_hamiltonian(const StateLayout& layout,
                                              const SpinKMatrixMap& reference_hamiltonian,
                                              const SpinKMatrixMap& dft_vxc,
                                              const SpinKMatrixMap& exchange,
                                              const SpinKMatrixMap& correlation,
                                              const SpinKMatrixMap* delta_hartree)
{
    const int n_spins = static_cast<int>(reference_hamiltonian.size());
    check_terms(layout, n_spins,
                {{&reference_hamiltonian, "reference"},
                 {&dft_vxc, "DFT Vxc"},
                 {&exchange, "exchange"},
                 {&correlation, "correlation"},
                 {delta_hartree, "Delta Hartree"}});
    const ArrayDesc& states = layout.states;
    SpinKMatrixMap result;
    for (const auto& [spin, by_kpoint] : reference_hamiltonian)
    {
        result[spin];
        for (const auto& [kpoint, reference] : by_kpoint)
        {
            const Matz& vxc = dft_vxc.at(spin).at(kpoint);
            const Matz& exx = exchange.at(spin).at(kpoint);
            const Matz& vc = correlation.at(spin).at(kpoint);
            const Matz* hartree = delta_hartree ? &delta_hartree->at(spin).at(kpoint) : nullptr;
            // Legacy Scheme A diagonalizes with eigsh(UPLO='U'). Keep that upper
            // triangle authoritative while materializing the same operator as an
            // explicitly Hermitian matrix.
            Matz upper(states.m_loc(), states.n_loc(), MAJOR::COL);
            for (int column = 0; column < upper.nc(); ++column)
                for (int row = 0; row < upper.nr(); ++row)
                {
                    const int i = states.indx_l2g_r(row), j = states.indx_l2g_c(column);
                    if (i > j) break;
                    cplxdb value = reference(row, column) - vxc(row, column) + exx(row, column) +
                                   vc(row, column);
                    if (hartree) value += (*hartree)(row, column);
                    upper(row, column) = i == j ? cplxdb(0.5 * value.real(), 0.0) : value;
                }
            Matz assembled = layout.adjoint(upper);
            assembled += upper;
            result[spin][kpoint] = std::move(assembled);
        }
    }
    return result;
}

SpinKMatrixMap build_qp_static_subtraction(const StateLayout& layout,
                                           const SpinKMatrixMap& entering_hamiltonian,
                                           const SpinKMatrixMap& reference_hamiltonian,
                                           const SpinKMatrixMap& dft_vxc,
                                           const SpinKMatrixMap* delta_hartree)
{
    check_terms(layout, static_cast<int>(reference_hamiltonian.size()),
                {{&reference_hamiltonian, "reference"},
                 {&entering_hamiltonian, "entering"},
                 {&dft_vxc, "DFT Vxc"},
                 {delta_hartree, "Delta Hartree"}});
    SpinKMatrixMap result;
    for (const auto& [spin, by_k] : reference_hamiltonian)
    {
        result[spin];
        for (const auto& [k, reference] : by_k)
        {
            Matz value(reference.nr(), reference.nc(), MAJOR::COL);
            const Matz& entering = entering_hamiltonian.at(spin).at(k);
            const Matz& vxc = dft_vxc.at(spin).at(k);
            for (std::size_t i = 0; i < value.size(); ++i)
            {
                value.ptr()[i] = entering.ptr()[i] - reference.ptr()[i] + vxc.ptr()[i];
                if (delta_hartree) value.ptr()[i] -= delta_hartree->at(spin).at(k).ptr()[i];
            }
            result[spin][k] = std::move(value);
        }
    }
    return result;
}

} // namespace qsgw
} // namespace librpa_int
