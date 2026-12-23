#pragma once

#include <array>
#include <functional>
#include <vector>

#include "../mpi/base_mpi.h"
#include "../mpi/kpoint_blacs_parallel_context.h"
#include "dielecmodel.h"
#include "librpa_input.h"
#include "meanfield.h"
#include "pbc.h"

namespace librpa_int
{
struct NativeVelocityResult
{
    DistributedVelocity velocity;
    //! Maxima over spin and k of the metric (1), frame (Ha), H Hermiticity (Ha)
    //! and imaginary velocity diagonal (Ha Bohr) residuals.
    std::array<double, 4> residuals{};
};

//! Part of H that is not in the sparse input. Return it, or its derivative along one
//! Cartesian axis, for the k point of each group, as BlochOperator::sum does.
using HamiltonianCorrection =
    std::function<Matz(int spin, const std::vector<int> &kpoints, int derivative)>;

//! Differentiate H(R), S(R) and r(R) in the eigenframe of mf on the full mesh.
//!
//! Input nonzeros can be on any rank. The Bloch sums, the projection and the
//! result are block-cyclic, and the input stays sparse. kpoint_groups selects
//! the k-group grids; desc_wfc is then the layout of the wave functions. Without
//! it every k point uses world_grid, and one rank must hold each wave function.
//! all_pairs keeps the bands that cannot be a lower state, for diagnostics.
NativeVelocityResult build_native_velocity(const MeanField &mf, const PeriodicBoundaryData &pbc,
                                           const MpiCommHandler &comm,
                                           const BlacsCtxtHandler &world_grid,
                                           const KPointBlacsParallelContext *kpoint_groups,
                                           const ArrayDesc *desc_wfc,
                                           const LibrpaDistributedVelocityInput &local_input,
                                           bool all_pairs = false,
                                           const HamiltonianCorrection &correction = {});
}  // namespace librpa_int
