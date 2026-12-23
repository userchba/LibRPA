#pragma once

#include <map>
#include <string>

#include "../dielecmodel.h"
#include "../meanfield.h"
#include "matrix_map.h"

namespace librpa_int
{
namespace qsgw
{

using MeanFieldEigenvectorMap =
    std::map<int, std::map<int, std::map<int, ComplexMatrix>>>;

// Temporarily expose the immutable reference WFC through a live MeanField so
// the unmodified upstream k-grid projection routines can be reused. All other
// live mean-field state remains untouched and the live WFC is restored on exit.
class ScopedReferenceEigenvectors
{
public:
    ScopedReferenceEigenvectors(MeanField& live,
                                const MeanField& reference);
    ~ScopedReferenceEigenvectors() noexcept;

    ScopedReferenceEigenvectors(const ScopedReferenceEigenvectors&) = delete;
    ScopedReferenceEigenvectors& operator=(
        const ScopedReferenceEigenvectors&) = delete;
    ScopedReferenceEigenvectors(ScopedReferenceEigenvectors&&) = delete;
    ScopedReferenceEigenvectors& operator=(
        ScopedReferenceEigenvectors&&) = delete;

private:
    MeanField& live_;
    MeanFieldEigenvectorMap live_eigenvectors_;
};

// The next functions are collective in the world grid of layout.

// Validate Hermitian off-diagonal entries and zero the intraband diagonal.
// The caller decides whether this preparation matches its input convention.
void prepare_interband_velocity(const StateLayout& layout, DistributedVelocity& velocity);

// Express the velocity of the states C in the states C U: v' = U^dagger v U.
void rotate_velocity(const StateLayout& layout, const SpinKMatrixMap& unitary,
                     DistributedVelocity& velocity);

// Express a velocity of the states of source in the states of reference.
void align_velocity_to_reference(const StateLayout& layout, const MeanField& source,
                                 const MeanField& reference, DistributedVelocity& velocity);

// Set the live eigenpairs C_live = C_reference U and return U. ScaLAPACK is used
// unless eigensolver is "elpa".
SpinKMatrixMap diagonalize_in_reference_basis(const StateLayout& layout, MeanField& live,
                                              const MeanField& reference,
                                              const SpinKMatrixMap& hamiltonian,
                                              const std::string& eigensolver = "scalapack");

// Recover C_live = C_reference U from saved eigenvectors, including the
// checkpoint's phases/degenerate-block gauge, without diagonalizing again.
SpinKMatrixMap reference_basis_rotation(const StateLayout& layout, const MeanField& live,
                                        const MeanField& reference);

} // namespace qsgw
} // namespace librpa_int
