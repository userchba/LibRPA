// Read U(q) in the reader-v1, legacy binary and legacy text layouts. The blocks split rows and
// columns at places that do not agree with the BLACS blocks.
#include <cassert>
#include <complex>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../src/io/global_io.h"
#include "../../src/mpi/global_mpi.h"
#include "../reader/reader_sinvs.h"

namespace
{
using librpa_int::AbfTransform;
using cplx = std::complex<double>;
enum class Format { v1, binary, text };

const std::vector<librpa_int::Vector3_Order<double>> qpoints{{0, 0, 0}, {0.5, 0, 0}, {0, 0.25, 0}};

cplx element(const int iq, const int i, const int j)
{
    return {1000.0 * iq + i + j / 1024.0, iq == 0 ? 0.0 : i - 0.5 * j};
}

struct Block
{
    int iq, row, end_row, col, end_col;
};

// Two files for each format, as from two ranks of the electronic-structure code.
void write_files(const std::string &prefix, const Format format, const int m, const int n)
{
    std::vector<Block> blocks;
    for (int iq = 0; iq < int(qpoints.size()); ++iq)
        for (const auto &[row, end_row] : {std::pair{0, m / 3}, {m / 3, m}})
            for (const auto &[col, end_col] : {std::pair{0, 1}, {1, n - 2}, {n - 2, n}})
                if (row < end_row) blocks.push_back({iq, row, end_row, col, end_col});
    for (int file = 0; file < 2; ++file)
    {
        const std::string suffix = format == Format::text ? ".txt" : ".dat";
        std::ofstream out(prefix + std::to_string(file) + suffix, std::ios::binary);
        out << std::setprecision(17);
        const auto put = [&](const auto value)
        { out.write(reinterpret_cast<const char *>(&value), sizeof(value)); };
        std::vector<Block> mine;
        for (std::size_t b = file; b < blocks.size(); b += 2) mine.push_back(blocks[b]);
        const std::int32_t count = mine.size(), nq = qpoints.size();
        std::int64_t offset = 8 + 44 * count;
        if (format == Format::text)
            out << nq << '\n';
        else
        {
            put(format == Format::v1 ? std::int32_t(-30241621) : nq);
            put(count);
        }
        const auto header = [&](const Block &b)
        {
            const std::vector<std::int32_t> range{m, n, b.row + 1, b.end_row, b.col + 1, b.end_col};
            if (format == Format::text)
            {
                for (const auto value : range) out << value << ' ';
                out << '\n' << b.iq + 1 << ' ' << 1.0 << '\n';
                return;
            }
            if (format == Format::v1) put(std::int32_t(b.iq + 1));
            for (const auto value : range) put(value);
            if (format == Format::binary) put(std::int32_t(b.iq + 1));
            put(1.0);
        };
        if (format == Format::v1)
            for (const auto &b : mine)
            {
                header(b);
                put(offset);
                offset += std::int64_t(sizeof(cplx)) * (b.end_row - b.row) * (b.end_col - b.col);
            }
        for (const auto &b : mine)
        {
            if (format != Format::v1) header(b);
            for (int i = b.row; i < b.end_row; ++i)
                for (int j = b.col; j < b.end_col; ++j)
                {
                    const auto value = element(b.iq, i, j);
                    if (format == Format::text)
                        out << value.real() << ' ' << value.imag() << '\n';
                    else
                        put(value);
                }
        }
    }
}

AbfTransform read(const librpa_int::BlacsCtxtHandler &grid, const std::filesystem::path &directory,
                  const std::string &prefix, const int m, const int n)
{
    AbfTransform sinvS(grid, m, n);
    librpa::reader::read_shrink_sinvS(librpa_int::global::mpi_comm_global_h, directory.string(),
                                      prefix, qpoints, sinvS);
    return sinvS;
}
}  // namespace

int main(int argc, char **argv)
{
    using namespace librpa_int::global;
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    init_global_mpi(MPI_COMM_WORLD);
    init_global_io();
    {
        const std::filesystem::path directory(argv[1]);
        const auto barrier = [] { MPI_Barrier(MPI_COMM_WORLD); };
        const auto on_root = [&](const auto &operation)
        {
            if (mpi_comm_global_h.is_root()) operation();
            barrier();
        };
        on_root([&] {
            std::filesystem::remove_all(directory);
            std::filesystem::create_directories(directory);
        });
        librpa_int::BlacsCtxtHandler grid(MPI_COMM_WORLD);
        grid.init();
        grid.set_square_grid();
        // The second shape needs several buffers for one block of rows. The third one leaves
        // ranks without rows.
        for (const auto &[m, n] : {std::pair{11, 23}, {900, 700}, {1, 9}})
            for (const auto format : {Format::v1, Format::binary, Format::text})
            {
                if (m > 100 && format == Format::text) continue;
                const auto prefix =
                    "sinvS_" + std::to_string(m) + "_" + std::to_string(int(format)) + "_";
                on_root([&, m = m, n = n]
                        { write_files((directory / prefix).string(), format, m, n); });
                const auto sinvS = read(grid, directory, prefix, m, n);
                assert(sinvS.tiles.size() == qpoints.size());
                for (int iq = 0; iq < int(qpoints.size()); ++iq)
                {
                    const auto &tile = sinvS.tiles.at(qpoints[iq]);
                    assert(tile.nr() == sinvS.desc.m_loc() && tile.nc() == sinvS.desc.n_loc());
                    for (int i = 0; i < tile.nr(); ++i)
                        for (int j = 0; j < tile.nc(); ++j)
                            assert(tile(i, j) == element(iq, sinvS.desc.indx_l2g_r(i),
                                                         sinvS.desc.indx_l2g_c(j)));
                }
            }

        const auto require_failure = [&](const std::string &prefix, const int m, const int n)
        {
            bool rejected = false;
            try
            {
                read(grid, directory, prefix, m, n);
            }
            catch (const std::runtime_error &)
            {
                rejected = true;
            }
            assert(rejected);
        };
        require_failure("absent_", 11, 23);
        require_failure("sinvS_11_0_", 11, 22);  // other auxiliary basis
        for (const auto format : {Format::v1, Format::binary, Format::text})
        {
            const auto prefix = "sinvS_11_" + std::to_string(int(format)) + "_";
            const auto path = directory / (prefix + (format == Format::text ? "1.txt" : "1.dat"));
            on_root([&] {
                std::filesystem::resize_file(path, std::filesystem::file_size(path) - 24);
            });
            require_failure(prefix, 11, 23);
        }
        on_root([&] { std::filesystem::remove_all(directory); });
        if (mpi_comm_global_h.is_root()) std::cout << "test_reader_sinvs passed\n";
    }
    finalize_global_io();
    finalize_global_mpi();
    MPI_Finalize();
    return 0;
}
