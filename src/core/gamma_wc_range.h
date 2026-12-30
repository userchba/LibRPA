#pragma once

#include <array>
#include <memory>
#include <vector>

#include "../mpi/base_blacs.h"
#include "abf_transform.h"
#include "atomic_basis.h"
#include "chi0.h"
#include "dielecmodel.h"
#include "epsilon.h"

namespace librpa_int
{
//! Screening at Gamma in the range of the auxiliary transformation U (m x full).
//!
//! U contains a pseudo-inverse of the overlap that drops small eigenvalues, so its rank r is
//! smaller than m. With an orthonormal basis Q of its range,
//!     U = Q u,  u = Q^T U,
//!     U chi U^T = Q (u chi u^T) Q^T,  U^T Wc U = u^T (Q^T Wc Q) u.
//! chi0 and Wc are therefore needed only in the r-dimensional space of Q. This is no
//! approximation: the head and the wings, which can lie outside the space, are projected
//! after their product with the Coulomb matrix V.
struct GammaWcRange
{
    AbfTransform u;                   //!< r x full, takes the place of U
    ArrayDesc desc;                   //!< r x r, the layout of chi0 and Wc
    double lambda0 = 0.0;             //!< largest eigenvalue of V, with eigenvector e
    std::vector<double> e;            //!< Q^T e
    std::vector<double> v_perp;       //!< Q^T V' Q, V' = V - lambda0 e e^T
    //! Q^T V' w, w = [Re, Im] of the three Cartesian wings of every frequency (6 columns each)
    ArrayDesc desc_wings;
    std::vector<double> wings;
    std::vector<std::array<double, 36>> wing_wing;  //!< w^T V' w of every frequency

    explicit GammaWcRange(const BlacsCtxtHandler &grid) : desc(grid), desc_wings(grid) {}
};

//! Collective. Null if U or V does not qualify; then the compressed basis itself must be used.
std::unique_ptr<GammaWcRange> make_gamma_wc_range(
    const AbfTransform &transform, const Vector3_Order<double> &q,
    const atpair_k_cplx_mat_t &coulomb, const AtomicBasis &compressed, const diele_func &headwing,
    const BlacsCtxtHandler &grid);

//! Wc(i omega) from the chi0 tiles that Chi0::build stored with range.u. The matrices of range
//! are released, only range.u and range.desc stay.
WcFreqQResult compute_Wc_gamma_range(const Chi0 &chi0, const Vector3_Order<double> &q,
                                     GammaWcRange &range, diele_func &headwing, bool strict_2d);
}  // namespace librpa_int
