#pragma once

#include <map>

#include "../core/abf_transform.h"
#include "../math/complexmatrix.h"

namespace librpa_int
{
//! The tiles of complete matrices that are known on every rank.
inline AbfTransform distribute_transform(
    const BlacsCtxtHandler &grid, const std::map<Vector3_Order<double>, ComplexMatrix> &matrices)
{
    const auto &shape = matrices.begin()->second;
    AbfTransform result(grid, shape.nr, shape.nc);
    for (const auto &[q, matrix] : matrices)
    {
        Matz tile(result.desc.m_loc(), result.desc.n_loc(), MAJOR::COL);
        for (int j = 0; j < tile.nc(); ++j)
            for (int i = 0; i < tile.nr(); ++i)
                tile(i, j) = matrix(result.desc.indx_l2g_r(i), result.desc.indx_l2g_c(j));
        result.tiles.emplace(q, std::move(tile));
    }
    return result;
}
}  // namespace librpa_int
