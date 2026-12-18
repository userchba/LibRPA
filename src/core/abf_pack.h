#pragma once

#include "../math/utils_matrix_m_mpi.h"
#include <algorithm>
#include <complex>
#include <stdexcept>
#include <vector>

namespace librpa_int {
// A run ends at an atom boundary or at a gap in this rank's block-cyclic indices.
struct AbfRun { int atom, offset, local, length; };

template<class GlobalIndex>
std::vector<AbfRun> abf_runs(int count, const AtomicBasis &basis, GlobalIndex global)
{
    std::vector<AbfRun> runs;
    for (int i = 0; i < count; ++i) {
        int atom, offset;
        basis.get_local_index(global(i), atom, offset);
        if (runs.empty() || atom != runs.back().atom ||
            offset != runs.back().offset + runs.back().length)
            runs.push_back({atom, offset, i, 1});
        else
            ++runs.back().length;
    }
    return runs;
}

// Only the upper atom triangle is stored. Diagonal atom blocks are full
// and must not be reflected about their scalar diagonal.
template<class Q, class Blocks>
void pack_upper_abf(matrix_m<std::complex<double>> &out, const ArrayDesc &desc,
                    const AtomicBasis &basis, const Q &q, const Blocks &blocks)
{
    if (!out.is_col_major() || out.nr() != desc.m_loc() || out.nc() != desc.n_loc())
        throw std::invalid_argument("ABF local matrix shape or layout");
    if (!out.nr() || !out.nc()) return;
    const auto rows = abf_runs(out.nr(), basis, [&](int i){ return desc.indx_l2g_r(i); });
    const auto cols = abf_runs(out.nc(), basis, [&](int i){ return desc.indx_l2g_c(i); });
    using Z = std::complex<double>;
    struct Tile { AbfRun row, col; const Z *src; int stride; };
    std::vector<Tile> tiles;
    tiles.reserve(rows.size() * cols.size());
    // Validate lookups before parallel work. The source tensors own the data.
    for (const auto &c : cols) for (const auto &r : rows) {
        const int a = std::min(r.atom, c.atom), b = std::max(r.atom, c.atom);
        const auto &t = blocks.at(a).at({b, q});
        if (t.shape.size() != 2 || t.shape[0] != basis[a] || t.shape[1] != basis[b])
            throw std::invalid_argument("ABF atom block shape");
        tiles.push_back({r, c, t.ptr(), static_cast<int>(t.shape[1])});
    }
    const int ld = out.nr();
    auto *dst = out.ptr();
#pragma omp parallel for schedule(static) if (std::size_t(ld) * out.nc() >= 65536)
    for (std::size_t k = 0; k < tiles.size(); ++k) {
        const auto &[r, c, src, stride] = tiles[k];
        for (int j = 0; j < c.length; ++j) {
            Z *p = dst + std::size_t(c.local + j) * ld + r.local;
            if (r.atom > c.atom) {
                auto s = src + std::size_t(c.offset + j)*stride + r.offset;
                for (int i = 0; i < r.length; ++i) p[i] = std::conj(s[i]);
            } else {
                auto s = src + std::size_t(r.offset)*stride + c.offset + j;
                for (int i = 0; i < r.length; ++i) p[i] = s[std::size_t(i)*stride];
            }
        }
    }
}
}
