#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../src/core/gamma_transform.h"

namespace librpa::reader
{
// v1 stores row-major rectangular records with one-based inclusive bounds.
// Read intersecting records in bounded stripes, transpose directly into the
// owning column-major BLACS tile. No gather, root payload, or global bitmap.
inline std::uint64_t read_real_sinvs(const std::vector<std::string> &files,
                                     librpa_int::GammaTransform &u)
{
    using Z = std::complex<double>;
    const auto &d = u.rect;
    const auto count = std::size_t(d.m_loc()) * d.n_loc();
    u.values.assign(std::max<std::size_t>(1, count), 0.);
    std::vector<bool> seen(count);
    std::size_t assigned = 0;
    std::uint64_t bytes_read = 0;
    constexpr std::size_t capacity = (4u << 20) / sizeof(Z);
    std::vector<Z> buf;
    for (const auto &path : files)
    {
        std::ifstream meta(path, std::ios::binary), data(path, std::ios::binary | std::ios::ate);
        if (!meta || !data) throw std::runtime_error("Cannot open " + path);
        const std::int64_t length = data.tellg();
        const auto read = [&](auto &value) {
            if (!meta.read(reinterpret_cast<char *>(&value), sizeof(value)))
                throw std::runtime_error("Truncated sinvS header in " + path);
        };
        std::int32_t marker, records;
        read(marker);
        read(records);
        const auto header = 8LL + 44LL * records;
        if (marker != -30241621 || records < 0 || header > length)
            throw std::runtime_error("Distributed sinvS requires a valid v1 file: " + path);
        for (int r = 0; r < records; ++r)
        {
            std::int32_t iq, m, n, row, end_row, col, end_col;
            double weight;
            std::int64_t offset;
            read(iq); read(m); read(n); read(row); read(end_row); read(col); read(end_col);
            read(weight); read(offset);
            if (iq != 1 || m != d.m() || n != d.n() ||
                row < 1 || row > end_row || end_row > m ||
                col < 1 || col > end_col || end_col > n || offset < header || offset > length)
                throw std::runtime_error("Inconsistent Gamma sinvS record in " + path);
            --row;
            --col;
            const std::size_t width = end_col - col;
            if (std::uint64_t(end_row - row) * width > std::uint64_t(length - offset) / sizeof(Z))
                throw std::runtime_error("Truncated sinvS payload in " + path);
            const auto intersects = [](const auto &owned, int lo, int hi) {
                const auto it = std::lower_bound(owned.begin(), owned.end(), lo);
                return it != owned.end() && *it < hi;
            };
            if (!intersects(d.l2g_r(), row, end_row) || !intersects(d.l2g_c(), col, end_col))
                continue;
            const auto rows = std::max<std::size_t>(1, capacity / width);
            for (int i = row; i < end_row; )
            {
                const int ni = static_cast<int>(std::min<std::size_t>(rows, end_row - i));
                for (int j = col; j < end_col; )
                {
                    const int nj = static_cast<int>(std::min<std::size_t>(capacity, end_col - j));
                    if (intersects(d.l2g_r(), i, i + ni) && intersects(d.l2g_c(), j, j + nj))
                    {
                        buf.resize(std::size_t(ni) * nj);
                        const auto bytes = buf.size() * sizeof(Z);
                        data.seekg(offset + (std::size_t(i - row) * width + (j - col)) * sizeof(Z));
                        if (!data.read(reinterpret_cast<char *>(buf.data()), bytes))
                            throw std::runtime_error("Failed to read distributed sinvS in " + path);
                        bytes_read += bytes;
                        for (int b = 0; b < nj; ++b)
                        {
                            const int jc = d.indx_g2l_c(j + b);
                            if (jc < 0) continue;
                            for (int a = 0; a < ni; ++a)
                            {
                                const int ir = d.indx_g2l_r(i + a);
                                if (ir < 0) continue;
                                const auto idx = std::size_t(jc) * d.lld() + ir;
                                const auto z = buf[std::size_t(a) * nj + b];
                                if (seen[idx] || z.imag() != 0. || !std::isfinite(z.real()))
                                    throw std::runtime_error("Overlapping, complex or nonfinite sinvS in " + path);
                                seen[idx] = true;
                                u.values[idx] = z.real();
                                ++assigned;
                            }
                        }
                    }
                    j += nj;
                }
                i += ni;
            }
        }
    }
    if (files.empty() || assigned != count)
        throw std::runtime_error("Incomplete distributed Gamma sinvS");
    return bytes_read;
}
} // namespace librpa::reader
