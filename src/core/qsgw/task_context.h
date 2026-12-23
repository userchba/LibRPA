#pragma once

#include <functional>
#include <memory>
#include <vector>

#include "../atom.h"
#include "../atomic_basis.h"
#include "../chi0.h"
#include "../dielecmodel.h"
#include "../exx.h"
#include "../geometry.h"
#include "../gw.h"
#include "../meanfield.h"
#include "../pbc.h"
#include "../symmetry_context.h"
#include "../timefreq.h"
#include "librpa_options.h"

namespace librpa_int::qsgw
{
using ResponseObserver = std::function<void(const Chi0QMap&)>;

//! Borrowed numerical state for the QSGW task. Its API owner retains the dataset.
//! Existing G0W0 API orchestration is supplied at this boundary and stays in place.
struct TaskContext
{
    Atoms& atoms;
    AtomicBasis& basis_wfc;
    BlacsCtxtHandler& blacs_h;
    MpiCommHandler& comm_h;
    bool& is_band_calc_done;
    std::vector<Vector3_Order<double>>& kfrac_band_list;
    MeanField& mf;
    MeanField& mf_band;
    std::unique_ptr<Exx>& p_exx;
    std::unique_ptr<G0W0>& p_g0w0;
    std::unique_ptr<diele_func>& p_headwing;
    PeriodicBoundaryData& pbc;
    SymmetryContext& symmetry_context;
    TFGrids& tfg;
    // k-point groups and AO x state layouts of mf and mf_band.
    KPointBlacsParallelContext& scfk_blacs_ctxt;
    ArrayDesc& desc_wfc_kb;
    KPointBlacsParallelContext& bandk_blacs_ctxt;
    ArrayDesc& desc_band_wfc_kb;
    DistributedVelocity& native_velocity;

    const AtomicBasis& basis_aux;
    const AtomicBasis& basis_aux_shrink;
    const BasisConvention& basis_convention;
    // The API owner handles dense or k-BLACS wavefunctions and MPI ownership.
    std::function<std::vector<Matz>()> build_hartree_density;

    std::function<void()> invalidate_compute_objects;
    // Move the wave functions of mf and mf_band to their k-point groups.
    std::function<void()> distribute_eigenvectors, distribute_band_eigenvectors;
    // Set the size of mf and its layout. The caller stores the local blocks.
    std::function<void(int, int, int, int, int)> initialize_scf_dimension;
    std::function<void(const LibrpaOptions&)> initialize_tfgrids;
    std::function<void(const LibrpaOptions&, bool)> initialize_headwing;
    std::function<void(bool)> initialize_symmetry;
    std::function<void(const LibrpaOptions&, const ResponseObserver&)> build_sigma;
};
}  // namespace librpa_int::qsgw
