#include "reader_sinvs.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../../src/io/fs.h"
#include "../../src/io/global_io.h"
#include "../../src/mpi/collective_stage.h"
#include "../../src/utils/profiler.h"
#include "reader_coulomb.h"

namespace librpa::reader
{
namespace
{
using librpa_int::AbfTransform;
using librpa_int::ArrayDesc;
using librpa_int::Matz;
using librpa_int::Vector3_Order;
using cplx = std::complex<double>;

constexpr std::int32_t v1_marker = -30241621;
constexpr long long buffer_elements = (4LL << 20) / sizeof(cplx);

// The header of a rectangular block in all formats. The ranges start at 1 and are inclusive.
struct Block
{
    std::int32_t n_rows, n_cols, first_row, last_row, first_col, last_col, iq;
};

template <typename T>
T read_value(std::ifstream &input)
{
    T value{};
    if (!input.read(reinterpret_cast<char *>(&value), sizeof(value)))
        throw std::runtime_error("incomplete header");
    return value;
}

// The tile of the q point of a block. The first block creates it on every rank.
Matz &find_tile(const Block &b, const std::vector<Vector3_Order<double>> &qpoints,
                AbfTransform &sinvS)
{
    const ArrayDesc &desc = sinvS.desc;
    if (b.n_rows != desc.m() || b.n_cols != desc.n())
        throw std::runtime_error("dimensions are inconsistent with the auxiliary bases");
    if (b.iq < 1 || b.iq > static_cast<int>(qpoints.size()))
        throw std::runtime_error("invalid q-point index");
    if (b.first_row < 1 || b.last_row < b.first_row || b.last_row > b.n_rows || b.first_col < 1 ||
        b.last_col < b.first_col || b.last_col > b.n_cols)
        throw std::runtime_error("invalid block range");
    const auto [entry, created] = sinvS.tiles.try_emplace(qpoints[b.iq - 1]);
    if (created)
    {
        entry->second = Matz(desc.m_loc(), desc.n_loc(), librpa_int::MAJOR::COL);
        entry->second.zero_out();
    }
    return entry->second;
}

// Copy the local elements of the row-major payload at offset into tile.
void read_block(std::ifstream &input, const Block &b, const std::int64_t offset,
                const ArrayDesc &desc, std::vector<cplx> &buffer, Matz &tile)
{
    const long long width = b.last_col - b.first_col + 1;
    const long long max_rows = std::max(1LL, buffer_elements / width);
    std::vector<std::pair<int, int>> columns;  // position in the block, local index
    for (int j = b.first_col - 1; j < b.last_col; ++j)
        if (const int local = desc.indx_g2l_c(j); local >= 0)
            columns.emplace_back(j - b.first_col + 1, local);
    if (columns.empty()) return;

    for (int row = b.first_row - 1; row < b.last_row;)
    {
        if (desc.indx_g2l_r(row) < 0)
        {
            ++row;
            continue;
        }
        int end = row + 1;
        while (end < b.last_row && end - row < max_rows && desc.indx_g2l_r(end) >= 0) ++end;
        buffer.resize((end - row) * width);
        input.seekg(offset + (row - b.first_row + 1) * width * std::int64_t(sizeof(cplx)));
        if (!input.read(reinterpret_cast<char *>(buffer.data()), buffer.size() * sizeof(cplx)))
            throw std::runtime_error("incomplete matrix block");
        const cplx *values = buffer.data();
        for (; row < end; ++row, values += width)
            for (const auto &[position, local] : columns)
                tile(desc.indx_g2l_r(row), local) = values[position];
    }
}

void read_binary(const std::string &path, const bool v1,
                 const std::vector<Vector3_Order<double>> &qpoints, AbfTransform &sinvS)
{
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    const std::int64_t file_size = input.tellg();
    input.seekg(0);
    // v1: marker, number of blocks. Legacy: number of q points, number of blocks.
    read_value<std::int32_t>(input);
    const auto n_blocks = read_value<std::int32_t>(input);
    if (n_blocks < 0) throw std::runtime_error("invalid number of blocks");
    std::vector<cplx> buffer;
    std::int64_t header = input.tellg();
    for (int i = 0; i < n_blocks; ++i)
    {
        input.seekg(header);
        Block b{};
        if (v1) b.iq = read_value<std::int32_t>(input);
        for (auto *value : {&b.n_rows, &b.n_cols, &b.first_row, &b.last_row, &b.first_col,
                            &b.last_col})
            *value = read_value<std::int32_t>(input);
        if (!v1) b.iq = read_value<std::int32_t>(input);
        read_value<double>(input);  // weight of the q point
        // Legacy files store each payload after its header.
        const std::int64_t offset =
            v1 ? read_value<std::int64_t>(input) : static_cast<std::int64_t>(input.tellg());
        header = input.tellg();
        Matz &tile = find_tile(b, qpoints, sinvS);
        const std::int64_t elements = std::int64_t(b.last_row - b.first_row + 1) *
                                      (b.last_col - b.first_col + 1);
        if (offset < 0 || offset > file_size ||
            elements > (file_size - offset) / std::int64_t(sizeof(cplx)))
            throw std::runtime_error("incomplete matrix block");
        if (!v1) header += elements * std::int64_t(sizeof(cplx));
        read_block(input, b, offset, sinvS.desc, buffer, tile);
    }
}

void read_text(const std::string &path, const std::vector<Vector3_Order<double>> &qpoints,
               AbfTransform &sinvS)
{
    std::ifstream input(path);
    int n_qpoints = 0;
    if (!(input >> n_qpoints)) throw std::runtime_error("incomplete header");
    const ArrayDesc &desc = sinvS.desc;
    Block b{};
    while (input >> b.n_rows)
    {
        double weight = 0.0;
        if (!(input >> b.n_cols >> b.first_row >> b.last_row >> b.first_col >> b.last_col >>
              b.iq >> weight))
            throw std::runtime_error("incomplete header");
        Matz &tile = find_tile(b, qpoints, sinvS);
        for (int i = b.first_row - 1; i < b.last_row; ++i)
            for (int j = b.first_col - 1; j < b.last_col; ++j)
            {
                double real = 0.0, imag = 0.0;
                if (!(input >> real >> imag)) throw std::runtime_error("incomplete matrix block");
                const int row = desc.indx_g2l_r(i), col = desc.indx_g2l_c(j);
                if (row >= 0 && col >= 0) tile(row, col) = {real, imag};
            }
    }
    if (!input.eof()) throw std::runtime_error("invalid block header");
}
void validate_block(const Block &b, const std::vector<Vector3_Order<double>> &qpoints,
                    const ArrayDesc &desc)
{
    if (b.n_rows != desc.m() || b.n_cols != desc.n())
        throw std::runtime_error("dimensions are inconsistent with the auxiliary bases");
    if (b.iq < 1 || b.iq > static_cast<int>(qpoints.size()))
        throw std::runtime_error("invalid q-point index");
    if (b.first_row < 1 || b.last_row < b.first_row || b.last_row > b.n_rows || b.first_col < 1 ||
        b.last_col < b.first_col || b.last_col > b.n_cols)
        throw std::runtime_error("invalid block range");
}

// Read a single-q v1 binary file set directly into real_tiles (dense) or sparse_real_tiles (CSC).
// Returns true if loaded as real; returns false (with no tiles left behind) if any complex entry
// is encountered so the caller can fall back to the complex path.
bool try_read_v1_gamma_real(const librpa_int::MpiCommHandler &comm,
                            const std::vector<std::string> &files,
                            const std::vector<Vector3_Order<double>> &qpoints,
                            AbfTransform &sinvS)
{
    using librpa_int::global::lib_printf_root;
    const ArrayDesc &desc = sinvS.desc;
    const double total_elems = double(desc.m()) * double(desc.n());
    if (qpoints.size() != 1 || total_elems <= 0.0) return false;

    // 1. Validate headers and measure block coverage across all v1 files.
    std::uint64_t covered_elems = 0;
    std::uint64_t total_blocks = 0;
    for (const auto &path : files)
    {
        std::ifstream input(path, std::ios::binary | std::ios::ate);
        const std::int64_t file_size = input.tellg();
        input.seekg(0);
        const auto marker = read_value<std::int32_t>(input);
        if (marker != v1_marker) return false;
        const auto n_blocks = read_value<std::int32_t>(input);
        if (n_blocks < 0) throw std::runtime_error("invalid number of blocks");
        total_blocks += static_cast<std::uint64_t>(n_blocks);
        for (int i = 0; i < n_blocks; ++i)
        {
            Block b{};
            b.iq = read_value<std::int32_t>(input);
            for (auto *value : {&b.n_rows, &b.n_cols, &b.first_row, &b.last_row, &b.first_col,
                                &b.last_col})
                *value = read_value<std::int32_t>(input);
            read_value<double>(input);
            const std::int64_t offset = read_value<std::int64_t>(input);
            validate_block(b, qpoints, desc);
            const std::int64_t elements = std::int64_t(b.last_row - b.first_row + 1) *
                                          (b.last_col - b.first_col + 1);
            if (offset < 0 || offset > file_size ||
                elements > (file_size - offset) / std::int64_t(sizeof(cplx)))
                throw std::runtime_error("incomplete matrix block");
            covered_elems += static_cast<std::uint64_t>(elements);
        }
    }
    if (total_blocks == 0) return false;

    double sparse_thr = 0.40;
    if (const char *env = std::getenv("LIBRPA_SINVS_SPARSE_THR"))
        sparse_thr = std::atof(env);
    const double density = double(covered_elems) / total_elems;
    const bool use_sparse = (sparse_thr > 0.0) && (density < sparse_thr);

    const auto &q0 = qpoints[0];
    std::vector<cplx> buffer;
    int local_has_imag = 0;

    if (use_sparse)
    {
        std::vector<std::vector<std::pair<int, double>>> cols(static_cast<std::size_t>(desc.n_loc()));
        for (const auto &path : files)
        {
            std::ifstream input(path, std::ios::binary);
            read_value<std::int32_t>(input);
            const auto n_blocks = read_value<std::int32_t>(input);
            std::int64_t header = input.tellg();
            for (int ib = 0; ib < n_blocks; ++ib)
            {
                input.seekg(header);
                Block b{};
                b.iq = read_value<std::int32_t>(input);
                for (auto *value : {&b.n_rows, &b.n_cols, &b.first_row, &b.last_row, &b.first_col,
                                    &b.last_col})
                    *value = read_value<std::int32_t>(input);
                read_value<double>(input);
                const std::int64_t offset = read_value<std::int64_t>(input);
                header = input.tellg();

                const long long width = b.last_col - b.first_col + 1;
                const long long max_rows = std::max(1LL, buffer_elements / width);
                std::vector<std::pair<int, int>> local_cols;
                for (int j = b.first_col - 1; j < b.last_col; ++j)
                    if (const int local = desc.indx_g2l_c(j); local >= 0)
                        local_cols.emplace_back(j - b.first_col + 1, local);
                if (local_cols.empty()) continue;

                for (int row = b.first_row - 1; row < b.last_row;)
                {
                    if (desc.indx_g2l_r(row) < 0)
                    {
                        ++row;
                        continue;
                    }
                    int end = row + 1;
                    while (end < b.last_row && end - row < max_rows && desc.indx_g2l_r(end) >= 0)
                        ++end;
                    buffer.resize(static_cast<std::size_t>((end - row) * width));
                    input.seekg(offset +
                                (row - b.first_row + 1) * width * std::int64_t(sizeof(cplx)));
                    if (!input.read(reinterpret_cast<char *>(buffer.data()),
                                    static_cast<std::streamsize>(buffer.size() * sizeof(cplx))))
                        throw std::runtime_error("incomplete matrix block");
                    const cplx *values = buffer.data();
                    for (; row < end; ++row, values += width)
                    {
                        const int lr = desc.indx_g2l_r(row);
                        for (const auto &[pos, lc] : local_cols)
                        {
                            const cplx v = values[pos];
                            if (std::abs(v.imag()) > 1e-14) local_has_imag = 1;
                            if (v.real() != 0.0) cols[static_cast<std::size_t>(lc)].emplace_back(lr, v.real());
                        }
                    }
                }
            }
        }
        int global_has_imag = 0;
        MPI_Allreduce(&local_has_imag, &global_has_imag, 1, MPI_INT, MPI_MAX, comm.comm);
        if (global_has_imag != 0) return false;

        AbfTransform::SparseRealTile sparse;
        sparse.m_loc = desc.m_loc();
        sparse.n_loc = desc.n_loc();
        sparse.col_ptr.resize(static_cast<std::size_t>(desc.n_loc()) + 1, 0);
        std::size_t total_nnz = 0;
        for (int lc = 0; lc < desc.n_loc(); ++lc)
        {
            auto &col = cols[static_cast<std::size_t>(lc)];
            if (col.size() > 1)
            {
                std::stable_sort(col.begin(), col.end(),
                                 [](const auto &a, const auto &b) { return a.first < b.first; });
                // Keep the last entry for any duplicate row index, matching dense overwrite semantics.
                std::size_t w = 0;
                for (std::size_t r = 0; r < col.size(); ++r)
                {
                    if (w > 0 && col[w - 1].first == col[r].first)
                        col[w - 1].second = col[r].second;
                    else
                        col[w++] = col[r];
                }
                col.resize(w);
            }
            total_nnz += col.size();
            sparse.col_ptr[static_cast<std::size_t>(lc) + 1] = total_nnz;
        }
        sparse.row_idx.reserve(total_nnz);
        sparse.values.reserve(total_nnz);
        for (int lc = 0; lc < desc.n_loc(); ++lc)
        {
            for (const auto &[lr, val] : cols[static_cast<std::size_t>(lc)])
            {
                sparse.row_idx.push_back(lr);
                sparse.values.push_back(val);
            }
            std::vector<std::pair<int, double>>().swap(cols[static_cast<std::size_t>(lc)]);
        }
        unsigned long long local_stats[2] = {
            static_cast<unsigned long long>(sparse.nnz()),
            static_cast<unsigned long long>(sparse.memory_bytes())};
        unsigned long long global_stats[2] = {0, 0};
        MPI_Allreduce(local_stats, global_stats, 2, MPI_UNSIGNED_LONG_LONG, MPI_SUM, comm.comm);
        sinvS.sparse_real_tiles.emplace(q0, std::move(sparse));
        lib_printf_root("sinvS: loaded Gamma real sparse tile (coverage=%.2f%%, nnz=%llu, mem=%.2f MiB total)\n",
                        100.0 * density, global_stats[0], double(global_stats[1]) / (1024.0 * 1024.0));
        return true;
    }

    // Dense real path: allocate 8 B/entry Matd directly instead of 16 B/entry Matz.
    auto tile = librpa_int::Matd(desc.m_loc(), desc.n_loc(), librpa_int::MAJOR::COL);
    tile.zero_out();
    for (const auto &path : files)
    {
        std::ifstream input(path, std::ios::binary);
        read_value<std::int32_t>(input);
        const auto n_blocks = read_value<std::int32_t>(input);
        std::int64_t header = input.tellg();
        for (int ib = 0; ib < n_blocks; ++ib)
        {
            input.seekg(header);
            Block b{};
            b.iq = read_value<std::int32_t>(input);
            for (auto *value : {&b.n_rows, &b.n_cols, &b.first_row, &b.last_row, &b.first_col,
                                &b.last_col})
                *value = read_value<std::int32_t>(input);
            read_value<double>(input);
            const std::int64_t offset = read_value<std::int64_t>(input);
            header = input.tellg();

            const long long width = b.last_col - b.first_col + 1;
            const long long max_rows = std::max(1LL, buffer_elements / width);
            std::vector<std::pair<int, int>> local_cols;
            for (int j = b.first_col - 1; j < b.last_col; ++j)
                if (const int local = desc.indx_g2l_c(j); local >= 0)
                    local_cols.emplace_back(j - b.first_col + 1, local);
            if (local_cols.empty()) continue;

            for (int row = b.first_row - 1; row < b.last_row;)
            {
                if (desc.indx_g2l_r(row) < 0)
                {
                    ++row;
                    continue;
                }
                int end = row + 1;
                while (end < b.last_row && end - row < max_rows && desc.indx_g2l_r(end) >= 0) ++end;
                buffer.resize(static_cast<std::size_t>((end - row) * width));
                input.seekg(offset + (row - b.first_row + 1) * width * std::int64_t(sizeof(cplx)));
                if (!input.read(reinterpret_cast<char *>(buffer.data()),
                                static_cast<std::streamsize>(buffer.size() * sizeof(cplx))))
                    throw std::runtime_error("incomplete matrix block");
                const cplx *values = buffer.data();
                for (; row < end; ++row, values += width)
                {
                    const int lr = desc.indx_g2l_r(row);
                    for (const auto &[pos, lc] : local_cols)
                    {
                        const cplx v = values[pos];
                        if (std::abs(v.imag()) > 1e-14) local_has_imag = 1;
                        tile(lr, lc) = v.real();
                    }
                }
            }
        }
    }
    int global_has_imag = 0;
    MPI_Allreduce(&local_has_imag, &global_has_imag, 1, MPI_INT, MPI_MAX, comm.comm);
    if (global_has_imag != 0) return false;

    const unsigned long long local_bytes = static_cast<unsigned long long>(tile.size()) * sizeof(double);
    unsigned long long global_bytes = 0;
    MPI_Allreduce(&local_bytes, &global_bytes, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, comm.comm);
    sinvS.real_tiles.emplace(q0, std::move(tile));
    lib_printf_root("sinvS: loaded Gamma real dense tile (mem=%.2f MiB total)\n",
                    double(global_bytes) / (1024.0 * 1024.0));
    return true;
}
}  // namespace

void read_shrink_sinvS(const librpa_int::MpiCommHandler &comm, const std::string &dir_path,
                       const std::string &prefix,
                       const std::vector<librpa_int::Vector3_Order<double>> &qpoints,
                       AbfTransform &sinvS)
{
    using librpa_int::global::lib_printf_root;
    using librpa_int::global::profiler;

    profiler.start("handle_sinvS_file");
    librpa_int::collective_all_stage(
        comm, "Reading the shrink transformation",
        [&]
        {
            const auto files = librpa_int::discover_files_with_prefix(dir_path, prefix);
            if (files.empty())
                throw std::runtime_error("No shrink_sinvS files found with prefix " + prefix +
                                         " under: " + dir_path);
            bool all_v1 = (qpoints.size() == 1);
            if (all_v1)
            {
                for (const auto &path : files)
                {
                    librpa_int::require_readable_file(path);
                    std::int32_t marker = 0;
                    std::ifstream(path, std::ios::binary)
                        .read(reinterpret_cast<char *>(&marker), sizeof(marker));
                    if (marker != v1_marker)
                    {
                        all_v1 = false;
                        break;
                    }
                }
            }
            if (all_v1 && try_read_v1_gamma_real(comm, files, qpoints, sinvS))
            {
                return;
            }
            for (const auto &path : files)
            {
                librpa_int::require_readable_file(path);
                std::int32_t marker = 0;
                std::ifstream(path, std::ios::binary)
                    .read(reinterpret_cast<char *>(&marker), sizeof(marker));
                const bool v1 = marker == v1_marker;
                const bool binary = v1 || check_coulomb_file_binary(path);
                lib_printf_root("sinvS: %s files detected\n",
                                v1       ? "reader v1 binary"
                                : binary ? "Unformatted binary legacy"
                                         : "ASCII legacy");
                try
                {
                    if (binary)
                        read_binary(path, v1, qpoints, sinvS);
                    else
                        read_text(path, qpoints, sinvS);
                }
                catch (const std::exception &error)
                {
                    throw std::runtime_error("Failed to read shrink_sinvS file " + path + ": " +
                                             error.what());
                }
            }
        });
    profiler.stop("handle_sinvS_file");
}
}  // namespace librpa::reader
