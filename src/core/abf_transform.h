#pragma once

#include <map>

#include "../math/matrix_m.h"
#include "../math/vector3_order.h"
#include "../mpi/base_blacs.h"
#include "atomic_basis.h"
#include "pbc.h"
#include "qpoint_view.h"
#include "symmetry_context.h"

namespace librpa_int
{
//! U(q) from the full to the compressed auxiliary basis, distributed over one BLACS grid.
//! A rank stores its block-cyclic tile of every q point and never a complete matrix.
struct AbfTransform
{
    //! compressed x full with square blocks. All products with U use this layout.
    ArrayDesc desc;
    //! Column-major. Every rank of the grid has the same q points.
    std::map<Vector3_Order<double>, Matz> tiles;
    //! Optional real storage (half the host memory of tiles) when U(q) is purely real.
    std::map<Vector3_Order<double>, Matd> real_tiles;

    AbfTransform() = default;
    AbfTransform(const BlacsCtxtHandler &grid, int n_compressed, int n_full);

    bool empty() const { return tiles.empty() && real_tiles.empty(); }
    bool has_real(const Vector3_Order<double> &q) const { return real_tiles.count(q) > 0; }

    //! The tile of q in the layout of target, which has the same shape. It shares its memory
    //! with tiles if target is on the grid of desc. The other grids must split the grid of
    //! desc into parts. Then every part gets the matrix, and all ranks must make this call.
    Matz on(const ArrayDesc &target, const Vector3_Order<double> &q) const;
    Matd on_real(const ArrayDesc &target, const Vector3_Order<double> &q) const;
};

//! Collective. Extend U from the representative q points to the full mesh. The two bases have
//! their own shell rotations. A q point of the input is checked and kept without averaging.
AbfTransform restore_symmetry_rectangular_q_map(
    const AbfTransform &input, const PeriodicBoundaryData &pbc, const SymmetryQPointView &view,
    const SymmetryContext &context, const AtomicBasis &compressed, const AtomicBasis &full);
}  // namespace librpa_int
