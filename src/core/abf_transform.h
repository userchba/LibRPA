#pragma once

#include <algorithm>
#include <cstddef>
#include <map>
#include <vector>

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
    //! Local BLACS CSC storage for sparse real U(q) (e.g., local-cluster Gamma sinvS).
    struct SparseRealTile
    {
        int m_loc = 0;
        int n_loc = 0;
        std::vector<std::size_t> col_ptr;
        std::vector<int> row_idx;
        std::vector<double> values;

        std::size_t nnz() const { return values.size(); }
        std::size_t memory_bytes() const
        {
            return col_ptr.size() * sizeof(std::size_t) + row_idx.size() * sizeof(int) +
                   values.size() * sizeof(double);
        }

        void materialize_col_range(int lc_begin, int lc_end, double *dst, int lld) const
        {
            const int ncols = std::max(0, lc_end - lc_begin);
            if (ncols == 0 || m_loc == 0) return;
            const std::size_t total = std::size_t(lld) * ncols;
#pragma omp parallel for schedule(static) if(total >= 65536)
            for (int k = 0; k < ncols; ++k)
            {
                const int lc = lc_begin + k;
                double *col = dst + std::size_t(k) * lld;
                std::fill_n(col, m_loc, 0.0);
                const std::size_t p0 = col_ptr[static_cast<std::size_t>(lc)];
                const std::size_t p1 = col_ptr[static_cast<std::size_t>(lc + 1)];
                for (std::size_t p = p0; p < p1; ++p) col[row_idx[p]] = values[p];
            }
        }

        void materialize_full(double *dst, int lld) const
        {
            materialize_col_range(0, n_loc, dst, lld);
        }
    };

    //! compressed x full with square blocks. All products with U use this layout.
    ArrayDesc desc;
    //! Column-major. Every rank of the grid has the same q points.
    std::map<Vector3_Order<double>, Matz> tiles;
    //! Optional real storage (half the host memory of tiles) when U(q) is purely real.
    std::map<Vector3_Order<double>, Matd> real_tiles;
    //! Optional sparse real CSC storage when Gamma U(q) is block-sparse.
    std::map<Vector3_Order<double>, SparseRealTile> sparse_real_tiles;

    AbfTransform() = default;
    AbfTransform(const BlacsCtxtHandler &grid, int n_compressed, int n_full);

    bool empty() const
    {
        return tiles.empty() && real_tiles.empty() && sparse_real_tiles.empty();
    }
    std::size_t num_qpoints() const
    {
        return tiles.size() + real_tiles.size() + sparse_real_tiles.size();
    }
    bool has_real(const Vector3_Order<double> &q) const
    {
        return real_tiles.count(q) > 0 || sparse_real_tiles.count(q) > 0;
    }
    bool has_sparse_real(const Vector3_Order<double> &q) const
    {
        return sparse_real_tiles.count(q) > 0;
    }
    bool has_qpoint(const Vector3_Order<double> &q) const
    {
        return tiles.count(q) > 0 || real_tiles.count(q) > 0 || sparse_real_tiles.count(q) > 0;
    }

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
