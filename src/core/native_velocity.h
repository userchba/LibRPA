#pragma once

#include <array>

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

//! Differentiate H(R), S(R) and r(R) in the loaded full-mesh SCF eigenframe.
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
                                           bool all_pairs = false);
}  // namespace librpa_int
