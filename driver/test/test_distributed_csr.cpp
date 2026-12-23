#include <mpi.h>

#include <algorithm>
#include <array>
#include <complex>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "../../src/io/global_io.h"
#include "../../src/mpi/global_mpi.h"
#include "../reader/distributed_csr.h"
#include "../reader/localized_operator_io.h"

namespace
{
using librpa::reader::CsrFormat;
using librpa::reader::read_distributed_csr;
// (component, cell, row, column) -> value
using Elements = std::map<std::tuple<int, int, int, int, int, int>, std::complex<double>>;

void require(const bool condition, const std::string &message)
{
    if (!condition) throw std::runtime_error(message);
}

// Write a file as ABACUS does, and return its nonzeros. A real file has plain numbers.
Elements write_file(const std::string &name, const CsrFormat format, const int n,
                const int n_components, const bool real, const int seed)
{
    Elements elements;
    std::mt19937 random(seed);
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);
    const int n_cells = 5;
    std::ofstream file(name);
    file << std::scientific << std::setprecision(17);
    if (format == CsrFormat::Modern)
        file << " --- Ionic Step 1 ---\n # print matrix in real space\n " << n
             << " # number of localized basis\n " << n_cells
             << " # number of Bravais lattice vector R\n\n # CSR Format\n";
    else if (format == CsrFormat::Legacy)
        file << "STEP: 0\nMatrix Dimension of S(R): " << n << "\nMatrix number of S(R): " << n_cells
             << '\n';
    else
        file << n << '\n' << n_cells << '\n';
    for (int cell = 0; cell < n_cells; ++cell)
    {
        file << cell - 2 << ' ' << (cell % 2) << ' ' << -cell;
        file << (n_components == 1 ? ' ' : '\n');
        for (int component = 0; component < n_components; ++component)
        {
            // Empty, sparse and full matrices, with explicit zeros and empty rows.
            const double density = (cell + component) % 4 / 3.0;
            std::vector<std::complex<double>> values;
            std::vector<int> columns, pointers{0};
            for (int row = 0; row < n; ++row)
            {
                for (int column = 0; column < n; ++column)
                {
                    if (0.5 * (uniform(random) + 1.0) >= density || (row == 1 && density < 1.0))
                        continue;
                    const bool zero = uniform(random) > 0.95;
                    values.emplace_back(zero ? 0.0 : uniform(random),
                                        zero || real ? 0.0 : uniform(random));
                    columns.push_back(column);
                    if (!zero)
                        elements[{component, cell - 2, cell % 2, -cell, row, column}] =
                            values.back();
                }
                pointers.push_back(static_cast<int>(values.size()));
            }
            file << values.size() << '\n';
            const bool modern = format == CsrFormat::Modern;
            if (values.empty() && !modern && !(n_components == 3 && format == CsrFormat::Compact))
                continue;
            if (modern) file << " # CSR values\n";
            for (const auto &value : values)
                if (real)
                    file << ' ' << value.real();
                else
                    file << ' ' << value;
            file << '\n';
            if (modern) file << " # CSR column indices\n";
            for (const int column : columns) file << ' ' << column;
            file << '\n';
            if (modern) file << " # CSR row pointers\n";
            for (const int pointer : pointers) file << ' ' << pointer;
            file << '\n';
        }
    }
    return elements;
}

Elements gather(const librpa_int::MpiCommHandler &comm, const librpa::reader::DistributedCsr &csr,
                std::vector<int> &entries_per_rank)
{
    Elements result;
    int n_local = 0;
    for (std::size_t component = 0; component < csr.components.size(); ++component)
    {
        const auto &entries = csr.components[component];
        n_local += static_cast<int>(entries.size());
        const int bytes = static_cast<int>(entries.size() * sizeof(LibrpaLocalizedEntry));
        std::vector<int> counts(comm.nprocs), begin(comm.nprocs + 1, 0);
        MPI_Allgather(&bytes, 1, MPI_INT, counts.data(), 1, MPI_INT, comm.comm);
        for (int i = 0; i < comm.nprocs; ++i) begin[i + 1] = begin[i] + counts[i];
        std::vector<LibrpaLocalizedEntry> all(begin.back() / sizeof(LibrpaLocalizedEntry));
        MPI_Allgatherv(entries.data(), bytes, MPI_BYTE, all.data(), counts.data(), begin.data(),
                       MPI_BYTE, comm.comm);
        for (const auto &entry : all)
            require(result
                        .emplace(std::make_tuple(static_cast<int>(component), entry.translation[0],
                                                 entry.translation[1], entry.translation[2],
                                                 entry.row, entry.column),
                                 std::complex<double>(entry.value_ri[0], entry.value_ri[1]))
                        .second,
                    "an element was read twice");
    }
    entries_per_rank.resize(comm.nprocs);
    MPI_Allgather(&n_local, 1, MPI_INT, entries_per_rank.data(), 1, MPI_INT, comm.comm);
    return result;
}

Elements scaled(const Elements &elements, const double scale, const bool upper_only)
{
    Elements result;
    for (const auto &[key, value] : elements)
        if (!upper_only || std::get<5>(key) >= std::get<4>(key))
            result[key] = {value.real() * scale, value.imag() * scale};
    return result;
}

void test_formats(const librpa_int::MpiCommHandler &comm, const std::string &directory)
{
    const int n = 23;
    for (const auto format : {CsrFormat::Compact, CsrFormat::Legacy, CsrFormat::Modern})
        for (const bool real : {false, true})
        {
            const std::string s = directory + "/s.csr", r = directory + "/r.csr";
            // The other ranks only need the elements.
            const auto name = [&](const std::string &file)
            { return comm.is_root() ? file : std::string("/dev/null"); };
            const auto elements_s = write_file(name(s), format, n, 1, real, 7);
            const auto elements_r = write_file(name(r), format, n, 3, real, 11);
            comm.barrier();
            const double scale = 1.7;
            const auto expected_s = scaled(elements_s, 1.0, true);
            const auto expected_h = scaled(elements_s, scale, false);
            const auto expected_r = scaled(elements_r, scale, true);
            require(expected_h.size() > expected_s.size() && !expected_r.empty(),
                    "test data are too simple");
            for (const long long chunk : {1LL, 7LL, 64LL, 1000LL, 1LL << 16})
            {
                std::vector<int> entries;
                const auto csr_s = read_distributed_csr(comm, s, 1, true, 1.0, chunk);
                const auto csr_h = read_distributed_csr(comm, s, 1, false, scale, chunk);
                const auto csr_r = read_distributed_csr(comm, r, 3, true, scale, chunk);
                require(csr_s.dimension == n && csr_r.dimension == n, "wrong dimension");
                // The first R block of S and the first component of that of r are empty.
                for (const auto *csr : {&csr_s, &csr_h, &csr_r})
                    require(csr->translations ==
                                std::vector<std::array<int, 3>>{
                                    {-2, 0, 0}, {-1, 1, -1}, {0, 0, -2}, {1, 1, -3}, {2, 0, -4}},
                            "wrong R blocks");
                require(gather(comm, csr_s, entries) == expected_s, "S(R) differs");
                require(gather(comm, csr_r, entries) == expected_r, "r(R) differs");
                require(gather(comm, csr_h, entries) == expected_h, "H(R) differs");
                // Ranks take equal shares; only dropped zeros can change the count.
                const auto [low, high] = std::minmax_element(entries.begin(), entries.end());
                require(*high - *low <= 0.15 * *high + 2, "nonzeros are not spread evenly");
            }
        }
}

void test_long_words_and_comments(const librpa_int::MpiCommHandler &comm,
                                  const std::string &directory)
{
    // Comments at any position, a word that ends at the end of the file, CRLF.
    const std::string name = directory + "/comment.csr";
    if (comm.is_root())
    {
        std::ofstream file(name, std::ios::binary);
        file << "2\r\n1\r\n# 9 9 9 (1,2)\r\n0 0 0 3 # nnz 17\r\n"
             << "(1.0000000000000000000000000000000000000000000000e+00,0)#5 6\r\n -2.5\t+3E-1\r\n"
             << "#" << std::string(900, '1') << " 2 3\n0 1 1\n0 2 3";
    }
    comm.barrier();
    for (const long long chunk : {1LL, 3LL, 50LL, 1LL << 16})
    {
        std::vector<int> entries;
        const auto elements =
            gather(comm, read_distributed_csr(comm, name, 1, false, 1.0, chunk), entries);
        const Elements expected{{{0, 0, 0, 0, 0, 0}, 1.0},
                                {{0, 0, 0, 0, 0, 1}, -2.5},
                                {{0, 0, 0, 0, 1, 1}, 0.3}};
        require(elements == expected, "comment file differs");
    }
}

void test_operator_files(const librpa_int::MpiCommHandler &comm, const std::string &directory)
{
    using librpa::reader::NativeOperatorFiles;
    const int n = 5;
    const std::string s = directory + "/s.csr", r = directory + "/r.csr", h = directory + "/h.csr";
    const std::string wrong = directory + "/wrong.csr";
    if (comm.is_root())
    {
        write_file(s, CsrFormat::Modern, n, 1, true, 1);
        write_file(r, CsrFormat::Compact, n, 3, true, 2);
        write_file(h, CsrFormat::Legacy, n, 1, false, 3);
        write_file(wrong, CsrFormat::Legacy, n + 1, 1, false, 3);
    }
    comm.barrier();
    const NativeOperatorFiles files(comm, s, r, 1.0, {h, s}, 0.5);
    const auto &input = files.input();
    require(input.dimension == n && input.n_spins == 2, "wrong operator dimensions");
    // Every operator has an entry for all five R blocks. In each file one of them is empty.
    for (const auto *list :
         {&input.overlap, &input.position[0], &input.position[1], &input.position[2],
          &input.hamiltonian[0], &input.hamiltonian[1]})
    {
        int found[5]{};
        for (std::size_t i = 0; i < list->n_entries; ++i)
            ++found[list->entries[i].translation[0] + 2];
        MPI_Allreduce(MPI_IN_PLACE, found, 5, MPI_INT, MPI_SUM, comm.comm);
        require(std::all_of(found, found + 5, [](int count) { return count > 0; }),
                "an R block is missing");
    }
    bool rejected = false;
    try
    {
        const NativeOperatorFiles other(comm, s, r, 1.0, {wrong}, 0.5);
    }
    catch (const std::exception &)
    {
        rejected = true;
    }
    require(rejected, "different dimensions are accepted");
}

void test_errors(const librpa_int::MpiCommHandler &comm, const std::string &directory)
{
    const std::string name = directory + "/bad.csr";
    const std::string block = "0 0 0 3 1 2 3 0 1 1 0 2 3";
    const std::vector<std::pair<std::string, std::string>> cases{
        {"incomplete block", "2 \n1\n0 0 0 3 1 2 3 0 1 1 0 2"},
        {"missing block", "2\n2\n" + block},
        {"trailing data", "2\n1\n" + block + " 4"},
        {"repeated R", "2\n2\n" + block + "\n" + block},
        {"negative count", "2\n1\n0 0 0 -1"},
        {"large count", "2\n1\n0 0 0 5 1 2 3 4 5 0 1 0 1 1 0 2 5"},
        {"column range", "2\n1\n0 0 0 3 1 2 3 0 2 1 0 2 3"},
        {"negative column", "2\n1\n0 0 0 3 1 2 3 -1 1 1 0 2 3"},
        {"column order", "2\n1\n0 0 0 3 1 2 3 1 0 1 0 2 3"},
        {"repeated column", "2\n1\n0 0 0 3 1 2 3 1 1 1 0 2 3"},
        {"first pointer", "2\n1\n0 0 0 3 1 2 3 0 1 1 1 2 3"},
        {"last pointer", "2\n1\n0 0 0 3 1 2 3 0 1 1 0 2 2"},
        {"pointer order", "2\n1\n0 0 0 3 1 2 3 0 1 1 0 4 3"},
        {"nan", "2\n1\n0 0 0 3 1 nan 3 0 1 1 0 2 3"},
        {"infinity", "2\n1\n0 0 0 3 1 2 (inf,0) 0 1 1 0 2 3"},
        {"overflow", "2\n1\n0 0 0 3 1 2 1e999 0 1 1 0 2 3"},
        {"hexadecimal", "2\n1\n0 0 0 3 1 2 0x1p3 0 1 1 0 2 3"},
        {"open complex", "2\n1\n0 0 0 3 1 2 (3,1 0 1 1 0 2 3"},
        {"no number", "2\n1\n0 0 0 3 1 2 (,1) 0 1 1 0 2 3"},
        {"real column", "2\n1\n0 0 0 3 1 2 3 0 1.0 1 0 2 3"},
        {"zero dimension", "0\n1\n" + block},
        {"empty file", ""},
    };
    const auto rejected = [&](const std::function<void()> &read, const std::string &label)
    {
        int thrown = 0, total = 0;
        try
        {
            read();
        }
        catch (const std::exception &)
        {
            thrown = 1;
        }
        MPI_Allreduce(&thrown, &total, 1, MPI_INT, MPI_SUM, comm.comm);
        require(total == comm.nprocs, "not rejected on every rank: " + label);
    };
    for (const auto &[label, text] : cases)
        for (const long long chunk : {1LL, 1LL << 16})
        {
            if (comm.is_root()) std::ofstream(name) << text;
            comm.barrier();
            rejected([&] { read_distributed_csr(comm, name, 1, false, 1.0, chunk); }, label);
        }
    rejected([&] { read_distributed_csr(comm, directory + "/absent.csr", 1, false, 1.0); },
             "missing file");
    if (comm.is_root()) std::ofstream(name) << "2\n1\n" << block;
    comm.barrier();
    rejected([&] { read_distributed_csr(comm, name, 1, false, 0.0); }, "zero scale");
    std::vector<int> entries;
    require(gather(comm, read_distributed_csr(comm, name, 1, false, 1.0), entries).size() == 3,
            "the valid file is rejected");
}
}  // namespace

int main(int argc, char **argv)
{
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    librpa_int::global::init_global_mpi(MPI_COMM_WORLD);
    librpa_int::global::init_global_io(false, "stdout", false);
    int status = 0;
    try
    {
        const auto &comm = librpa_int::global::mpi_comm_global_h;
        const std::string directory = argc > 1 ? argv[1] : ".";
        if (comm.is_root()) std::filesystem::create_directories(directory);
        comm.barrier();
        test_formats(comm, directory);
        test_long_words_and_comments(comm, directory);
        test_operator_files(comm, directory);
        test_errors(comm, directory);
        if (comm.is_root()) std::cout << "distributed CSR tests passed\n";
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
        status = 1;
    }
    librpa_int::global::finalize_global_io();
    librpa_int::global::finalize_global_mpi();
    MPI_Finalize();
    return status;
}
