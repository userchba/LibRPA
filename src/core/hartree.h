#pragma once

#include <array>
#include <map>
#include <utility>
#include <vector>

#include "../math/matrix.h"
#include "atomic_basis.h"
#include "pbc.h"
#include "ri.h"
#include "state_layout.h"

namespace librpa_int
{

//! RI input of the Hartree operator. Every rank has a part of the blocks.
struct HartreeInput
{
    //! Bare q=0 Coulomb matrix in Ha for atom pairs I <= J, {naux_I, naux_J}. It is real in
    //! the real auxiliary basis, and the caller chooses its zero mode. An absent pair is zero.
    std::map<std::pair<int, int>, matrix> coulomb_q0;
    //! Directed coefficients {naux_I, nao_I, nao_J} at unwrapped lattice vectors, in data_libri.
    Cs_LRI cs{};
};

//! Collective. Throws for wrong shapes, non-finite values, a block on two ranks or no input.
void check_hartree_input(const HartreeInput& input, const AtomicBasis& basis_wfc,
                         const AtomicBasis& basis_aux, const MpiCommHandler& comm);

//! {I, J, R, rank} of the RI blocks of all ranks in the order of {I, J, R}. Collective, for
//! rank 0 only.
std::vector<std::array<int, 6>> gather_hartree_blocks(const HartreeInput& input,
                                                      const MpiCommHandler& comm);

//! D(k) = sum_n f_n(k) C_n(k) C_n(k)^dagger, summed over spins and spinor components, for the
//! local k points and distributed as layout.aos(). The occupations f contain the k weights.
//! All of them count, small ones too. Collective.
std::map<int, Matz> hartree_density(const StateLayout& layout, const MeanField& mf);

struct HartreeTarget
{
    const StateLayout& layout;
    const std::vector<Vector3_Order<double>>& kpoints;
};

//! Spatial AO Hartree operator of a density on a complete regular k mesh, for the local k points
//! of each target and distributed as its aos(). Collective.
//! The density can be a difference of densities. Both LRI fitting centers are included, and no
//! EXX head correction is removed. Lattice vectors are folded into the BvK cell and then moved
//! to the images of bvk_remap, as in the EXX band projection. For a shifted mesh, phases are
//! measured from its first point.
std::vector<std::map<int, Matz>> compute_hartree_ao(
    const AtomicBasis& basis_wfc, const AtomicBasis& basis_aux, const HartreeInput& input,
    const PeriodicBoundaryData& pbc, const StateLayout& layout,
    const std::map<int, Matz>& density, const AtomPairBvKRemap<atom_t>& bvk_remap,
    const std::vector<HartreeTarget>& targets);

}  // namespace librpa_int
