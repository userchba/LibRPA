#pragma once

#include <map>

#include "../meanfield.h"
#include "matrix_map.h"

namespace librpa_int
{
namespace qsgw
{

enum class VxcBasis
{
    Nao,
    State,
};

// All functions are collective in the world grid of layout and return Hermitian
// matrices between the states of reference.

// input has the complete matrix of each spin and k point on exactly one rank.
// The order of a covariant AO matrix is ao * n_spinor + spinor, and it includes
// every spinor block.
SpinKMatrixMap prepare_vxc_in_fixed_state_basis(const StateLayout& layout,
                                                const SpinKMatrixMap& input, VxcBasis basis,
                                                const MeanField& reference);

// spatial has the scalar, spin-diagonal and Hermitian AO operator of each local k point,
// distributed as layout.aos().
SpinKMatrixMap project_spatial_operator(const StateLayout& layout,
                                        const std::map<int, Matz>& spatial,
                                        const MeanField& reference);

} // namespace qsgw
} // namespace librpa_int
