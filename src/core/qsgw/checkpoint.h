#pragma once
#include <string>

#include "../bloch_operator.h"
#include "../dielecmodel.h"
#include "../hartree.h"
#include "../state_layout.h"
#include "iteration_trace.h"
namespace librpa_int::qsgw
{
//! The immutable input of a run. States, matrices, operators and velocity are distributed.
struct CheckpointContext
{
    const StateLayout& layout;
    const MeanField& reference;
    // Null together without a band path.
    const StateLayout* band_layout;
    const MeanField* band_reference;
    const std::vector<Vector3_Order<double>>& kpoints;
    const std::vector<Vector3_Order<double>>& band_kpoints;
    const std::vector<double>& k_weights;
    const SpinKMatrixMap& dft_vxc;
    const SpinKMatrixMap& dft_vxc_band;
    int cut_mode;
    int unoccupied_keep;
    double cut_shift_ha;
    double mixing_beta;
    int nfreq;
    int head_mode;
    std::string velocity_mode = "reference";
    const NativeOperators* native_operators = nullptr;
    const DistributedVelocity* reference_velocity = nullptr;
    const Vector3_Order<int>* velocity_period = nullptr;
    const Matrix3* velocity_lattice = nullptr;
    // Non-null enables fixed-DFT-density Hartree feedback and needs the two bases. Bind
    // the physical kernel and unwrapped fit, rather than input filenames.
    const HartreeInput* hartree = nullptr;
    const AtomicBasis* basis_wfc = nullptr;
    const AtomicBasis* basis_aux = nullptr;
    int hartree_bvk_remap = 0;
    const AtomPairBvKRemap<atom_t>* hartree_remap = nullptr;
};

// Collective in the world grid of the layout. Rank 0 does all file access and
// holds one complete matrix at a time. The live mean fields keep their layout.
IterationSummary read_qsgw_checkpoint(const std::string&, const CheckpointContext&, MeanField&,
                                      MeanField*, SpinKMatrixMap&, SpinKMatrixMap&);
void write_qsgw_checkpoint(const std::string&, const CheckpointContext&, const IterationSummary&,
                           const MeanField&, const MeanField*, const SpinKMatrixMap&,
                           const SpinKMatrixMap&);
}  // namespace librpa_int::qsgw
