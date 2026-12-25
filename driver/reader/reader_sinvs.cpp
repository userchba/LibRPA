#include "reader_sinvs.h"

#include <algorithm>
#include <complex>
#include <cstdint>
#include <fstream>
#include <stdexcept>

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
