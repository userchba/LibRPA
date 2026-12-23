#include "vxc_projection.h"

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../mpi/collective_stage.h"

namespace librpa_int
{
namespace qsgw
{
namespace
{

constexpr double HERMITIAN_TOLERANCE = 1.0e-10;

void validate_hermitian_matrix(const Matz& matrix, const int dimension, const std::string& label)
{
    if (matrix.nr() != dimension || matrix.nc() != dimension)
        throw std::invalid_argument(label + " has an invalid shape");
    for (int row = 0; row < dimension; ++row)
        for (int column = 0; column <= row; ++column)
        {
            const cplxdb upper = matrix(column, row), lower = matrix(row, column);
            if (!std::isfinite(std::abs(upper)) || !std::isfinite(std::abs(lower)))
                throw std::invalid_argument(label + " contains non-finite data");
            if (std::abs(lower - std::conj(upper)) > HERMITIAN_TOLERANCE)
                throw std::invalid_argument(label + " is not Hermitian");
        }
}

const cplxdb* coefficients(const MeanField& reference, const int spin, const int spinor,
                           const int kpoint)
{
    static const cplxdb empty{};
    const cplxdb* c = reference.find_wfc(spin, spinor, kpoint)->c;
    return c != nullptr ? c : &empty;
}

SpinKMatrixMap zero_states(const StateLayout& layout, const int n_spins)
{
    SpinKMatrixMap result;
    for (int spin = 0; spin < n_spins; ++spin)
    {
        result[spin];
        for (const int k : layout.grid.kpoints_local())
            result[spin][k] = Matz(layout.states.m_loc(), layout.states.n_loc(), MAJOR::COL);
    }
    return result;
}

void validate_projected(const StateLayout& layout, const SpinKMatrixMap& result)
{
    if (!(layout.hermiticity_error(result) <= HERMITIAN_TOLERANCE))
        throw std::invalid_argument("QSGW projected matrix is not Hermitian");
}

} // namespace

SpinKMatrixMap prepare_vxc_in_fixed_state_basis(const StateLayout& layout,
                                                const SpinKMatrixMap& input, const VxcBasis basis,
                                                const MeanField& reference)
{
    if (basis != VxcBasis::Nao && basis != VxcBasis::State)
        throw std::invalid_argument("QSGW Vxc basis is invalid");
    const int n_spins = reference.get_n_spins(), n_spinor = reference.get_n_spinor();
    const int nk = layout.n_kpoints(), nao = layout.wfc.m(), n = layout.n_states();
    const auto& comm = layout.comm();
    // owners holds one more than the rank of each matrix.
    std::vector<int> local(static_cast<std::size_t>(n_spins) * nk), owners(local.size());
    std::vector<int> copies(local.size());
    collective_all_stage(
        comm, "QSGW Vxc input",
        [&]
        {
            layout.check(reference, "QSGW Vxc projection reference");
            for (const auto& [spin, by_k] : input)
                for (const auto& [k, matrix] : by_k)
                {
                    if (spin < 0 || spin >= n_spins || k < 0 || k >= nk)
                        throw std::invalid_argument(
                            "QSGW Vxc projection received an invalid mean-field index");
                    if (basis == VxcBasis::Nao)
                        validate_hermitian_matrix(matrix, nao * n_spinor, "QSGW NAO Vxc matrix");
                    else
                        validate_hermitian_matrix(matrix, n, "QSGW state-basis Vxc matrix");
                    local[static_cast<std::size_t>(spin) * nk + k] = 1;
                }
        });
    comm.allreduce(local.data(), copies.data(), static_cast<int>(local.size()), MPI_SUM);
    for (const int count : copies)
        if (count != 1)
            throw std::invalid_argument("QSGW needs each Vxc matrix on exactly one rank");
    for (int& value : local) value *= comm.myid;
    comm.allreduce(local.data(), owners.data(), static_cast<int>(local.size()), MPI_SUM);

    SpinKMatrixMap result = zero_states(layout, n_spins);
    const ArrayDesc ao = layout.aos();
    for (int spin = 0; spin < n_spins; ++spin)
        for (int k = 0; k < nk; ++k)
        {
            const int owner = owners[static_cast<std::size_t>(spin) * nk + k];
            const Matz* full = comm.myid == owner ? &input.at(spin).at(k) : nullptr;
            const bool owns_k = layout.grid.owns_kpoint(k);
            if (basis == VxcBasis::State)
            {
                Matz complete;
                if (full != nullptr) complete = Matz(n, n, full->ptr(), full->major(), MAJOR::COL);
                layout.scatter(full != nullptr ? complete.ptr() : nullptr, owner,
                               owns_k ? result[spin][k].ptr() : nullptr, layout.states, k);
                continue;
            }
            for (int bra = 0; bra < n_spinor; ++bra)
                for (int ket = 0; ket < n_spinor; ++ket)
                {
                    Matz component, block;
                    if (full != nullptr)
                    {
                        component = Matz(nao, nao, MAJOR::COL);
                        for (int column = 0; column < nao; ++column)
                            for (int row = 0; row < nao; ++row)
                                component(row, column) =
                                    (*full)(row * n_spinor + bra, column * n_spinor + ket);
                    }
                    if (owns_k) block = Matz(ao.m_loc(), ao.n_loc(), MAJOR::COL);
                    layout.scatter(full != nullptr ? component.ptr() : nullptr, owner,
                                   owns_k ? block.ptr() : nullptr, ao, k);
                    if (owns_k)
                        layout.add_projection(coefficients(reference, spin, bra, k), block,
                                              coefficients(reference, spin, ket, k),
                                              result[spin][k]);
                }
        }
    validate_projected(layout, result);
    return result;
}

SpinKMatrixMap project_spatial_operator(const StateLayout& layout,
                                        const std::function<const Matz&(int)>& spatial,
                                        const MeanField& reference)
{
    const int n_spins = reference.get_n_spins(), nao = layout.wfc.m();
    const ArrayDesc ao = layout.aos();
    collective_all_stage(layout.comm(), "QSGW AO operator",
                         [&]
                         {
                             layout.check(reference, "QSGW AO projection reference");
                             for (const int k : layout.grid.kpoints_local())
                                 validate_hermitian_matrix(spatial(k), nao, "QSGW AO operator");
                         });
    SpinKMatrixMap result = zero_states(layout, n_spins);
    for (const int k : layout.grid.kpoints_local())
    {
        const Matz& full = spatial(k);
        Matz block(ao.m_loc(), ao.n_loc(), MAJOR::COL);
        for (int column = 0; column < block.nc(); ++column)
            for (int row = 0; row < block.nr(); ++row)
                block(row, column) = full(ao.indx_l2g_r(row), ao.indx_l2g_c(column));
        for (int spin = 0; spin < n_spins; ++spin)
            for (int spinor = 0; spinor < reference.get_n_spinor(); ++spinor)
            {
                const cplxdb* c = coefficients(reference, spin, spinor, k);
                layout.add_projection(c, block, c, result[spin][k]);
            }
    }
    validate_projected(layout, result);
    return result;
}

} // namespace qsgw
} // namespace librpa_int
