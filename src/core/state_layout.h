#pragma once

#include <map>
#include <string>
#include <vector>

#include "../math/matrix_m.h"
#include "../mpi/kpoint_blacs_parallel_context.h"
#include "meanfield.h"

namespace librpa_int
{

using SpinKMatrixMap = std::map<int, std::map<int, Matz>>;

//! Distribution of the state matrices of one k mesh. The process group of a k
//! point holds its eigenvectors C (AO x state) and every state x state matrix as
//! block-cyclic, column-major blocks. A SpinKMatrixMap has the local k points only.
class StateLayout
{
public:
    //! Collective in each k-point group. world contains every rank of grid. The caller
    //! keeps both alive.
    StateLayout(const BlacsCtxtHandler &world, const KPointBlacsParallelContext &grid,
                const ArrayDesc &wfc);

    const BlacsCtxtHandler &world;
    const KPointBlacsParallelContext &grid;
    //! AO x state for one spinor component. A row-major ComplexMatrix
    //! [state, AO] has the same storage. The matrices are in host memory; the
    //! descriptors have the backend of world for their products.
    ArrayDesc wfc;
    //! state x state, with the band blocks of wfc.
    ArrayDesc states;

    const MpiCommHandler &comm() const { return world.comm_h(); }
    int n_kpoints() const { return grid.n_kpoints(); }
    int n_states() const { return wfc.n(); }

    //! Rank-local checks. They throw std::invalid_argument.
    void check(const SpinKMatrixMap &matrices, int n_spins, const std::string &label) const;
    void check(const MeanField &mf, const std::string &label) const;

    // The next calls are collective in one k-point group.
    Matz adjoint(const Matz &a) const;
    Matz multiply(char op_a, const Matz &a, char op_b, const Matz &b) const;
    //! Add C_bra^dagger O C_ket for an AO matrix distributed as aos().
    void add_projection(const cplxdb *bra, const Matz &o, const cplxdb *ket, Matz &sum) const;
    //! Diagonal of U^dagger M U, complete on every rank of the group.
    std::vector<cplxdb> rotated_diagonal(const Matz &u, const Matz &m) const;
    //! AO x AO, with the AO blocks of wfc.
    ArrayDesc aos() const;

    // The next calls are collective in the world grid.
    //! Complete column-major matrix on world rank 0, an empty one elsewhere.
    Matz gather(const cplxdb *local, const ArrayDesc &desc, int kpoint) const;
    Matz gather(const SpinKMatrixMap &matrices, int spin, int kpoint) const;
    Matz gather(const MeanField &mf, int spin, int spinor, int kpoint) const;
    SpinKMatrixMap gather(const SpinKMatrixMap &matrices, int n_spins) const;
    //! Store the complete column-major matrix of world rank source in the group of kpoint.
    void scatter(const cplxdb *full, int source, cplxdb *local, const ArrayDesc &desc,
                 int kpoint) const;

    //! Real diagonals [spin](k, state), complete on every rank.
    std::vector<matrix> real_diagonals(const SpinKMatrixMap &matrices, int n_spins) const;
    double maximum(double local) const;
    //! Largest |a - a^dagger| over all matrices, or infinity for a non-finite element.
    double hermiticity_error(const SpinKMatrixMap &matrices) const;
};

//! Move an m x n column-major matrix between two grids inside world. A rank
//! without a part of the source or the destination passes nullptr for that side.
void redistribute_matrix(int m, int n, const cplxdb *a, const ArrayDesc *desc_a, cplxdb *b,
                         const ArrayDesc *desc_b, const BlacsCtxtHandler &world);

//! Process grids of their own for one k mesh on the ranks of comm. On MPI_COMM_SELF
//! the local blocks are the complete wave functions.
struct StateGrids
{
    BlacsCtxtHandler world;
    KPointBlacsParallelContext grid;
    ArrayDesc wfc;

    StateGrids(MPI_Comm comm, int n_kpoints, int n_aos, int n_states);
    StateLayout layout() const { return {world, grid, wfc}; }
};

//! C_frame = C_basis U for the states of one spin and one local k point.
struct FrameRotation
{
    Matz unitary;
    //! Largest of the relative Frobenius and maximum norms of C_basis U - C_frame.
    double reconstruction_error = 0.0;
    double unitarity_error = 0.0;
};
//! Least-squares solution. Collective in the k-point group, for checked wave functions.
FrameRotation rotation_between_frames(const StateLayout &layout, const MeanField &basis,
                                      const MeanField &frame, int spin, int kpoint);

}  // namespace librpa_int
