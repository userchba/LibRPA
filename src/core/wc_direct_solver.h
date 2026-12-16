#pragma once

#include <complex>
#include <string>

#include "../math/la_connector.h"
#include "../math/matrix_m.h"
#include "../mpi/base_blacs.h"

namespace librpa_int
{

/// Compute largest eigenpair (lambda0, u0) of Hermitian A via restarted Lanczos.
/// Falls back to full eigensolver if Krylov fails to reach tol.
template <typename T, typename Real = typename to_real<T>::type>
void find_largest_eigenpair_lanczos(
    const T* A, const ArrayDesc& desc_A, int n,
    Real& lambda0, T* u0, const ArrayDesc& desc_u0,
    Real tol = Real(1e-12));

#ifdef LIBRPA_USE_DDLA
// scratch has the same distribution as A and must not alias it.
template <typename T>
int find_largest_eigenpair_krylov(const T* A, T* scratch, const ArrayDesc& desc_A,
                                  double& lambda0, T* u0, const ArrayDesc& desc_u0,
                                  double& relative_residual);
#endif

/// Construct Householder vector w (||w||=1) and phase sigma (|sigma|=1) such that
/// H = I - 2 w w^H satisfies H u0 = sigma e0 and H e0 = conj(sigma) u0.
template <typename T>
void build_householder_vector(
    const T* u0, const ArrayDesc& desc_u0, int n,
    T* w, T& sigma);

/// Apply symmetric/Hermitian Householder similarity transform: A <- H A H (H = I - 2 w w^H).
template <typename T>
void apply_householder_similarity(
    int n, T* A, const ArrayDesc& desc_A,
    const T* w, const ArrayDesc& desc_u0);

/// Apply Householder reflection to left side of n x ncols distributed matrix: cols <- H cols.
template <typename T>
void apply_householder_left(
    int n, int ncols, T* cols, const ArrayDesc& desc_cols,
    const T* w, const ArrayDesc& desc_u0);

/// Solve linear system A * X = B in place (A holds LU factors, B holds X)
/// using selected solver: "bpiv", "nopiv", or "lu".
/// Allocates backend pivots matching A's descriptor and records them in ipiv_out if non-null.
template <typename T>
void solve_nonhermitian_direct(
    int n, int nrhs, T* A, const ArrayDesc& desc_A,
    T* B, const ArrayDesc& desc_B, const std::string& solver,
    int* ipiv_work = nullptr);

/// Factor A in place using selected LU solver ("bpiv", "nopiv", or "lu").
template <typename T>
void factor_nonhermitian_direct(
    int n, T* A, const ArrayDesc& desc_A,
    const std::string& solver, int* ipiv_work);

/// Reuse LU factors of A to solve op(A) * X = B in place (trans = 'N', 'T', 'C').
template <typename T>
void solve_factored_nonhermitian_direct(
    char trans, int n, int nrhs, T* A_lu, const ArrayDesc& desc_A,
    T* B, const ArrayDesc& desc_B, const std::string& solver,
    int* ipiv_work);

}  // namespace librpa_int
