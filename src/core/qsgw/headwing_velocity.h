#pragma once

#include <array>
#include <utility>
#include <vector>

#include "../bloch_operator.h"
#include "../native_velocity.h"
#include "../state_layout.h"

namespace librpa_int::qsgw
{

//! Real-space AO form of the current QSGW Hamiltonian h(k), which is given in the
//! fixed reference basis U:
//!
//!   H(R)     = H_DFT(R) + w(R) / N_k sum_k e^{-ik.R} delta(k)
//!   delta(k) = D h(k) D^dagger - H_DFT(k),  D = S U (U^dagger S U)^{-1}.
//!
//! The DFT part keeps its complete support. The correction is on the BvK cell, with
//! equal weights w for the images of an even-direction boundary. Only delta(k) is
//! stored, in the state layout.
class AoHamiltonian
{
public:
    //! Collective. Requires a complete unshifted mesh and a square reference frame.
    //! The caller keeps the arguments alive.
    AoHamiltonian(const StateLayout &layout, const MeanField &reference,
                  const NativeOperators &operators, const PeriodicBoundaryData &pbc);

    //! Collective. Throws when H_DFT does not match the reference frame.
    void set(const SpinKMatrixMap &current);

    //! Collective. Velocity of H(R) in the eigenframe of live, which has the layout
    //! of the reference.
    NativeVelocityResult velocity(const MeanField &live, bool all_pairs) const;

    //! Union of the R blocks of H_DFT and of the correction, in order.
    std::vector<Vector3_Order<int>> support(int spin) const;
    //! Collective. Complete H(R) in the input AO order on rank 0, empty elsewhere.
    Matz block(int spin, const Vector3_Order<int> &r) const;

    //! Residuals of the last set().
    double reference_metric = 0.0;
    double fourier_roundtrip_ha = 0.0;

private:
    //! delta(k) for the k point of each group, or its derivative, from the real-space form.
    Matz correction(int spin, const std::vector<int> &kpoints, int derivative) const;
    //! Sum weight(k) delta(k) over all k points on one group. Other groups get no matrix.
    template <typename Weight>
    Matz reduce(int spin, int target_group, const Weight &weight) const;

    const StateLayout &layout_;
    const MeanField &reference_;
    const NativeOperators &operators_;
    const PeriodicBoundaryData &pbc_;
    KPointGrids grids_;
    std::vector<BlockGather> native_blocks_;
    std::vector<std::array<int, 3>> mesh_;
    std::vector<std::pair<Vector3_Order<int>, double>> images_;
    //! 1/N_k sum_R w(R) e^{iq.R} and its three derivatives for each mesh point q.
    std::array<std::vector<cplxdb>, 4> kernel_;
    SpinKMatrixMap delta_;
};

}  // namespace librpa_int::qsgw
