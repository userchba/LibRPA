#pragma once

#include <array>
#include <map>
#include <vector>

#include "../math/matrix_m.h"
#include "../mpi/kpoint_blacs_parallel_context.h"
#include "librpa_input.h"
#include "meanfield.h"
#include "pbc.h"

namespace librpa_int
{

//! Rank-local. Throws for a wrong index or a non-finite value.
void check_entries(const LibrpaLocalizedEntries &list, int dimension);

//! Nonzeros of one real-space AO operator. Each rank has a part of them.
struct SparseOperator
{
    std::vector<LibrpaLocalizedEntry> entries;
    //! All R blocks in order, equal on every rank. A block can have only zeros.
    std::vector<Vector3_Order<int>> translations;

    SparseOperator() = default;
    //! Collective copy. An entry with value zero only declares its R block.
    SparseOperator(const LibrpaLocalizedEntries &input, const MpiCommHandler &comm);
    LibrpaLocalizedEntries view() const { return {entries.size(), entries.data()}; }
};

//! H(R) in Ha, S(R) and r(R) in Bohr of the DFT input. Index = AO * n_spinor + spinor.
struct NativeOperators
{
    int dimension = 0;
    SparseOperator overlap;
    std::array<SparseOperator, 3> position;
    std::vector<SparseOperator> hamiltonian;  // one for each spin channel
};

//! Gathers complete R blocks of an operator, one at a time.
class BlockGather
{
public:
    BlockGather(const SparseOperator &input, int dimension, const MpiCommHandler &comm);
    //! Collective. Row-major M(R) on rank 0, an empty matrix elsewhere.
    Matz operator()(const Vector3_Order<int> &r) const;

private:
    const MpiCommHandler &comm_;
    int dimension_;
    std::map<Vector3_Order<int>, std::vector<LibrpaLocalizedEntry>> blocks_;
};

//! How the raw entries of an operator define its complete matrix. S and r use
//! their upper triangle.
enum class Completion
{
    None,           // H: all entries
    Hermitian,      // S: conjugate lower triangle and real diagonal
    Position,       // r: conjugate for row >= column; the caller subtracts i dS there
    AntiHermitian,  // M(R) - M(-R)^dagger, to check H
    AddAdjoint,     // M(R) + M(-R)^dagger
};

//! Process grids that evaluate the k points. All groups have the same grid shape.
class KPointGrids
{
public:
    KPointGrids(const MpiCommHandler &comm, const BlacsCtxtHandler &world_grid,
                const KPointBlacsParallelContext *groups, int n_kpoints);

    int n_groups() const { return static_cast<int>(kpoints.size()); }
    int n_rounds() const;
    int rank(int in_group, int prow, int pcol) const
    {
        return ranks_[index(in_group, prow, pcol)];
    }
    //! The k point of every group in one round, or -1 for a group that is done.
    std::vector<int> round(std::size_t i) const;

    const BlacsCtxtHandler &grid;
    //! Ranks at the same grid position of all groups; null for a single grid.
    const MpiCommHandler *across;
    int group;
    std::vector<std::vector<int>> kpoints;

private:
    std::size_t index(const int in_group, const int prow, const int pcol) const
    {
        return (static_cast<std::size_t>(in_group) * grid.nprows + prow) * grid.npcols + pcol;
    }
    std::vector<int> ranks_;
};

//! Exchange of the operator entries between the input ranks and the element owners.
struct EntryRoute
{
    std::vector<int> send_size, send_begin, receive_size, receive_begin;
    //! Position of each input entry in the send buffer.
    std::vector<int> position;
};

//! Sparse real-space operator with its elements spread over all ranks. All
//! translations of an element are on one rank, at the grid position of the
//! element. A Bloch sum therefore only moves summed elements between k groups.
class BlochOperator
{
public:
    //! desc is the n x n layout on each k grid. Its index = spinor * n_AO + AO.
    BlochOperator(const MpiCommHandler &comm, const KPointGrids &grids, const ArrayDesc &desc,
                  const LibrpaLocalizedEntries &input, Completion completion, int n_spinor);

    //! Collective over the groups. Sum e^{ik.R} M(R), or its derivative along one
    //! Cartesian axis, for the k point of each group. An idle group gets no matrix.
    Matz sum(const std::vector<int> &kpoints, const PeriodicBoundaryData &pbc,
             int derivative = -1) const
    {
        return sum(kpoints, pbc.kfrac_list, pbc.latvec, derivative);
    }
    Matz sum(const std::vector<int> &kpoints, const std::vector<Vector3_Order<double>> &kfrac,
             const Matrix3 &lattice, int derivative = -1) const;
    //! Collective. sum_k e^{-ik.R} M_ij(k) for each input entry (i, j, R), in the input order.
    //! matrices has the local block of every k point of this group. Needs Completion::None.
    std::vector<cplxdb> at_entries(const std::map<int, Matz> &matrices,
                                   const std::vector<Vector3_Order<double>> &kfrac) const;
    //! Rank-local maximum of |M_ij(R)|, with the terms of one element and R added.
    double largest_element() const;

private:
    const MpiCommHandler &comm_;
    const KPointGrids &grids_;
    const ArrayDesc &desc_;
    EntryRoute route_;
    // The term of each received entry.
    std::vector<int> term_;
    std::vector<Vector3_Order<int>> cells_;
    // Terms of the i-th owned element: [first_[i], first_[i + 1]).
    std::vector<std::size_t> first_;
    std::vector<int> cell_;
    std::vector<cplxdb> value_;
    // Elements of the local block that each group sends.
    std::vector<int> counts_, displacements_;
    std::vector<long long> offsets_;
};

//! e^{ik.R}, or its derivative along one Cartesian axis.
cplxdb bloch_weight(const Vector3_Order<double> &k, const Vector3_Order<int> &r,
                    const Matrix3 &lattice, int derivative = -1);

//! Stack the spinor components of the band x AO blocks into one AO x band frame
//! with layout desc. Without desc_wfc one rank must hold each complete block.
Matz load_frame(const MeanField &mf, int spin, int ik, const MpiCommHandler &comm,
                const BlacsCtxtHandler &grid, const ArrayDesc *desc_wfc, const ArrayDesc &desc);

}  // namespace librpa_int
