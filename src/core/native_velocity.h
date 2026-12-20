#pragma once

#include <array>
#include <vector>

#include "../mpi/base_mpi.h"
#include "../mpi/kpoint_blacs_parallel_context.h"
#include "librpa_input.h"
#include "meanfield.h"
#include "pbc.h"
#include "symmetry_context.h"

namespace librpa_int
{
struct NativeVelocityResult
{
    std::vector<cplxdb> velocity;
    std::array<double, 4> residuals{};
    // Root-owned normalization supplied alongside H/S/r. The API distributes
    // it only if analytic head/wing preparation is requested.
    std::array<double, 2> coulomb_normalization{};
};

NativeVelocityResult build_native_velocity(const MeanField &mf, const PeriodicBoundaryData &pbc,
                                           const MpiCommHandler &comm,
                                           const LibrpaNativeVelocityInput *root_input,
                                           const SymmetryContext *symmetry = nullptr);

//! Linear-algebra backend for the distributed band projections.
struct NativeVelocityBackend
{
    //! DDLA on the k-group's GPU handle (GPU builds only).
    bool use_gpu = false;
    //! DDLA on the k-group's CPU handle when the GPU is not used; ScaLAPACK otherwise.
    bool use_ddla_cpu = false;
    //! A grid whose GPU handle is borrowed when it spans the same ranks with the same
    //! shape and layout as the k-group grid, so no communicator is created.
    const BlacsCtxtHandler *shared_grid = nullptr;
};

/*!
 * @brief Native velocity from 2D block-cyclic eigenvectors on the SCF k-BLACS grids.
 *
 * Same result as build_native_velocity for one collinear spinor channel on the
 * full k mesh, without replicating any eigenvector. The root forms the Bloch
 * sums and sends each k point's AO operators to the root of the k group that
 * owns it; the group projects them with distributed GEMMs, U^H X U, and the
 * packed velocity is summed over all ranks.
 */
NativeVelocityResult build_native_velocity_kblacs(const MeanField &mf,
                                                  const PeriodicBoundaryData &pbc,
                                                  const MpiCommHandler &comm,
                                                  KPointBlacsParallelContext &kblacs,
                                                  const ArrayDesc &desc_wfc,
                                                  const LibrpaNativeVelocityInput *root_input,
                                                  const NativeVelocityBackend &backend);
}  // namespace librpa_int
