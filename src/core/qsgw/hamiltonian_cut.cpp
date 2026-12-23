#include "hamiltonian_cut.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace librpa_int
{
namespace qsgw
{
namespace
{

void validate_options(const HamiltonianCutOptions& options)
{
    if (options.unoccupied_keep < 0)
        throw std::invalid_argument(
            "QSGW Hamiltonian cut requires non-negative unoccupied_keep");
    if (!std::isfinite(options.shift_ha))
        throw std::invalid_argument(
            "QSGW Hamiltonian cut shift must be finite");
    switch (options.mode)
    {
        case HamiltonianCutMode::Uncut:
        case HamiltonianCutMode::ShiftedReferenceDiagonal:
            return;
    }
    throw std::invalid_argument("Unsupported QSGW Hamiltonian cut mode");
}

} // namespace

HamiltonianCutMode hamiltonian_cut_mode_from_int(const int mode)
{
    switch (mode)
    {
        case 0: return HamiltonianCutMode::Uncut;
        case 1:
            return HamiltonianCutMode::ShiftedReferenceDiagonal;
        case 2:
            throw std::invalid_argument(
                "QSGW Hamiltonian cut mode 2 was removed; shifted cut is mode 1");
        default:
            throw std::invalid_argument("QSGW Hamiltonian cut mode must be 0 or 1");
    }
}

SpinKMatrixMap apply_hamiltonian_cut(
    const StateLayout& layout,
    const SpinKMatrixMap& hamiltonian,
    const SpinKMatrixMap& reference_hamiltonian,
    const MeanField& live_meanfield,
    const HamiltonianCutOptions& options)
{
    validate_options(options);
    if (!live_meanfield.initialized() ||
        live_meanfield.get_n_kpoints() != layout.n_kpoints() ||
        live_meanfield.get_n_bands() != layout.n_states())
        throw std::invalid_argument(
            "QSGW Hamiltonian cut mean field differs from its state layout");
    const bool uncut = options.mode == HamiltonianCutMode::Uncut;
    if (!uncut && !std::isfinite(live_meanfield.get_efermi()))
        throw std::invalid_argument(
            "QSGW Hamiltonian cut Fermi energy is non-finite");
    const int n_spins = live_meanfield.get_n_spins();
    if (static_cast<int>(hamiltonian.size()) != n_spins ||
        static_cast<int>(reference_hamiltonian.size()) != n_spins)
        throw std::invalid_argument("QSGW Hamiltonian cut spin layout differs");
    layout.check(hamiltonian, n_spins, "QSGW Hamiltonian cut input");
    layout.check(reference_hamiltonian, n_spins, "QSGW Hamiltonian cut reference");

    const ArrayDesc& states = layout.states;
    const int dimension = layout.n_states();
    SpinKMatrixMap result;
    for (const auto& [spin, by_kpoint] : hamiltonian)
    {
        result[spin];
        for (const auto& [kpoint, matrix] : by_kpoint)
        {
            Matz cut = matrix.copy();
            if (!uncut)
            {
                const Matz& reference = reference_hamiltonian.at(spin).at(kpoint);
                int occupied = 0;
                for (int band = 0; band < dimension; ++band)
                {
                    const double energy =
                        live_meanfield.get_eigenvals()[spin](kpoint, band);
                    if (!std::isfinite(energy))
                        throw std::invalid_argument(
                            "QSGW Hamiltonian cut eigenvalue is non-finite");
                    if (energy < live_meanfield.get_efermi()) ++occupied;
                }
                const int active_limit = std::min(
                    dimension, occupied + options.unoccupied_keep);
                for (int column = 0; column < cut.nc(); ++column)
                {
                    const int j = states.indx_l2g_c(column);
                    for (int row = 0; row < cut.nr(); ++row)
                    {
                        const int i = states.indx_l2g_r(row);
                        if (i < active_limit && j < active_limit) continue;
                        cut(row, column) = i == j ? reference(row, column) + options.shift_ha
                                                  : cplxdb(0.0, 0.0);
                    }
                }
            }
            result[spin][kpoint] = std::move(cut);
        }
    }
    return result;
}

} // namespace qsgw
} // namespace librpa_int
