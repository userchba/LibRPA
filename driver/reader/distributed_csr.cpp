#include "distributed_csr.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <type_traits>

#include "../../src/mpi/collective_stage.h"
#include "localized_operator_io.h"
#include "word_index.h"

namespace librpa::reader
{
namespace
{
using librpa_int::collective_all_stage;
using librpa_int::MpiCommHandler;
using namespace word_index;

constexpr long long nonzeros_per_task = 1 << 16;

// ABACUS writes a real number or (real,imaginary) without inner spaces.
std::array<double, 2> parse_value(const char* begin, const char* end)
{
    const char* stop = nullptr;
    if (*begin != '(')
    {
        const double real = parse_real(begin, end, stop);
        if (stop == end) return {real, 0.0};
    }
    else
    {
        const double real = parse_real(begin + 1, end, stop);
        double imaginary = 0.0;
        if (stop != end && *stop == ',') imaginary = parse_real(stop + 1, end, stop);
        if (stop != end && *stop == ')' && stop + 1 == end) return {real, imaginary};
    }
    throw std::runtime_error("Invalid AO CSR value: " + std::string(begin, end));
}

// One component of one R block, with the word numbers of its three arrays.
struct CsrBlock
{
    std::array<int, 3> translation;
    int component;
    long long nnz, values, columns, pointers;
};

std::vector<CsrBlock> find_blocks(std::ifstream& input, const WordIndex& index,
                                  const int dimension, const int n_translations,
                                  const int n_components, const CsrFormat format)
{
    std::vector<CsrBlock> blocks;
    std::set<std::array<long long, 3>> translations;
    long long word = 0;
    for (int i = 0; i < n_translations; ++i)
    {
        std::array<long long, 3> r{};
        index.visit(input, word, 3, [&](const long long j, const char* begin, const char* end)
                    { r[j] = parse_integer(begin, end); });
        word += 3;
        if (!translations.insert(r).second) throw std::runtime_error("Duplicate AO CSR R block");
        for (int component = 0; component < n_components; ++component)
        {
            long long nnz = 0;
            index.visit(input, word++, 1, [&](long long, const char* begin, const char* end)
                        { nnz = parse_integer(begin, end); });
            if (nnz < 0 || nnz > static_cast<long long>(dimension) * dimension)
                throw std::runtime_error("Invalid AO CSR nonzero count");
            // Only these layouts write row pointers for an empty matrix.
            const bool has_pointers = nnz > 0 || format == CsrFormat::Modern ||
                                      (n_components == 3 && format == CsrFormat::Compact);
            blocks.push_back({{static_cast<int>(r[0]), static_cast<int>(r[1]),
                               static_cast<int>(r[2])},
                              component, nnz, word, word + nnz, word + 2 * nnz});
            if (has_pointers) word += 2 * nnz + dimension + 1;
        }
    }
    if (word > index.size()) throw std::runtime_error("Incomplete AO CSR input");
    if (word < index.size()) throw std::runtime_error("Trailing AO CSR data");
    return blocks;
}

std::vector<long long> read_row_pointers(std::ifstream& input, const WordIndex& index,
                                         const CsrBlock& block, const int dimension)
{
    std::vector<long long> pointers(dimension + 1);
    index.visit(input, block.pointers, dimension + 1,
                [&](const long long i, const char* begin, const char* end)
                { pointers[i] = parse_integer(begin, end); });
    if (pointers.front() != 0 || pointers.back() != block.nnz ||
        !std::is_sorted(pointers.begin(), pointers.end()))
        throw std::runtime_error("Invalid AO CSR row range");
    return pointers;
}

// Nonzeros [first, last) of one block.
struct ReadTask
{
    std::size_t block;
    long long first, last;
};

std::vector<LibrpaLocalizedEntry> read_entries(std::ifstream& input, const WordIndex& index,
                                               const CsrBlock& block, const ReadTask& task,
                                               const std::vector<long long>& pointers,
                                               const bool upper_only, const double scale)
{
    const int dimension = static_cast<int>(pointers.size()) - 1;
    std::vector<LibrpaLocalizedEntry> entries(task.last - task.first);
    index.visit(input, block.values + task.first, task.last - task.first,
                [&](const long long i, const char* begin, const char* end)
                {
                    const auto value = parse_value(begin, end);
                    entries[i].value_ri[0] = value[0] * scale;
                    entries[i].value_ri[1] = value[1] * scale;
                });
    // Start one column early: the order inside a row is checked across tasks.
    const long long start = std::max(task.first - 1, 0LL);
    long long row =
        std::upper_bound(pointers.begin(), pointers.end(), start) - pointers.begin() - 1;
    long long previous = -1;
    index.visit(input, block.columns + start, task.last - start,
                [&](const long long i, const char* begin, const char* end)
                {
                    const long long nonzero = start + i;
                    while (pointers[row + 1] <= nonzero)
                    {
                        ++row;
                        previous = -1;
                    }
                    const long long column = parse_integer(begin, end);
                    if (column < 0 || column >= dimension)
                        throw std::runtime_error("Invalid AO CSR column");
                    if (column <= previous)
                        throw std::runtime_error("AO CSR columns are not unique and ordered");
                    previous = column;
                    if (nonzero < task.first) return;
                    auto& entry = entries[nonzero - task.first];
                    entry.row = static_cast<int>(row);
                    entry.column = static_cast<int>(column);
                    std::copy_n(block.translation.data(), 3, entry.translation);
                });
    entries.erase(std::remove_if(entries.begin(), entries.end(),
                                 [&](const LibrpaLocalizedEntry& entry)
                                 {
                                     return (upper_only && entry.column < entry.row) ||
                                            (entry.value_ri[0] == 0.0 && entry.value_ri[1] == 0.0);
                                 }),
                  entries.end());
    return entries;
}
}  // namespace

DistributedCsr read_distributed_csr(const MpiCommHandler& comm, const std::string& filename,
                                    const int n_components, const bool upper_only,
                                    const double scale, const long long chunk_bytes)
{
    // Dimension, number of R blocks, layout, start of the data, file size.
    std::array<long long, 5> header{};
    collective_all_stage(comm, "AO CSR header",
                         [&]
                         {
                             if (!(scale > 0.0) || !std::isfinite(scale))
                                 throw std::runtime_error("Invalid AO CSR unit conversion");
                             if (!comm.is_root()) return;
                             auto input = open_input(filename);
                             const auto [n, nr, format] = read_csr_header(input);
                             const long long size = std::filesystem::file_size(filename);
                             const long long data =
                                 input.good() ? static_cast<long long>(input.tellg()) : size;
                             header = {n, nr, static_cast<long long>(format), data, size};
                         });
    MPI_Bcast(header.data(), header.size(), MPI_LONG_LONG, 0, comm.comm);
    const int dimension = static_cast<int>(header[0]);
    const auto format = static_cast<CsrFormat>(header[2]);
    const WordIndex index(comm, filename, header[3], header[4], chunk_bytes);

    std::vector<CsrBlock> blocks;
    collective_all_stage(comm, "AO CSR block search",
                         [&]
                         {
                             if (!comm.is_root()) return;
                             auto input = open_input(filename);
                             blocks =
                                 find_blocks(input, index, dimension, static_cast<int>(header[1]),
                                             n_components, format);
                         });
    static_assert(std::is_trivially_copyable_v<CsrBlock>);
    blocks.resize(header[1] * n_components);
    MPI_Datatype block_type;
    MPI_Type_contiguous(sizeof(CsrBlock), MPI_BYTE, &block_type);
    MPI_Type_commit(&block_type);
    MPI_Bcast(blocks.data(), static_cast<int>(blocks.size()), block_type, 0, comm.comm);
    MPI_Type_free(&block_type);

    DistributedCsr result;
    result.dimension = dimension;
    result.components.resize(n_components);
    for (std::size_t i = 0; i < blocks.size(); i += n_components)
        result.translations.push_back(blocks[i].translation);
    collective_all_stage(
        comm, "AO CSR nonzeros",
        [&]
        {
            long long total = 0;
            for (const auto& block : blocks) total += block.nnz;
            const long long first = total / comm.nprocs * comm.myid +
                                    total % comm.nprocs * comm.myid / comm.nprocs;
            const long long last = total / comm.nprocs * (comm.myid + 1) +
                                   total % comm.nprocs * (comm.myid + 1) / comm.nprocs;
            std::vector<ReadTask> tasks;
            std::map<std::size_t, std::vector<long long>> pointers;
            auto input = open_input(filename);
            long long before = 0;
            for (std::size_t i = 0; i < blocks.size(); before += blocks[i++].nnz)
            {
                const long long begin = std::max(first - before, 0LL);
                const long long end = std::min(last - before, blocks[i].nnz);
                if (begin >= end) continue;
                pointers.emplace(i, read_row_pointers(input, index, blocks[i], dimension));
                for (long long start = begin; start < end; start += nonzeros_per_task)
                    tasks.push_back({i, start, std::min(start + nonzeros_per_task, end)});
            }
            std::vector<std::vector<LibrpaLocalizedEntry>> parts(tasks.size());
            parallel_over_file(filename, tasks.size(),
                               [&](std::ifstream& thread_input, const long long i)
                               {
                                   const auto& task = tasks[i];
                                   parts[i] = read_entries(thread_input, index, blocks[task.block],
                                                           task, pointers.at(task.block),
                                                           upper_only, scale);
                               });
            for (std::size_t i = 0; i < tasks.size(); ++i)
            {
                auto& entries = result.components[blocks[tasks[i].block].component];
                entries.insert(entries.end(), parts[i].begin(), parts[i].end());
                std::vector<LibrpaLocalizedEntry>().swap(parts[i]);
            }
        });
    return result;
}

NativeOperatorFiles::NativeOperatorFiles(const MpiCommHandler& comm, const std::string& overlap,
                                         const std::string& position,
                                         const double position_scale_bohr,
                                         const std::vector<std::string>& hamiltonians,
                                         const double energy_scale_ha)
{
    operators_.push_back(read_distributed_csr(comm, overlap, 1, true, 1.0));
    operators_.push_back(read_distributed_csr(comm, position, 3, true, position_scale_bohr));
    for (const auto& file : hamiltonians)
        operators_.push_back(read_distributed_csr(comm, file, 1, false, energy_scale_ha));
    collective_all_stage(comm, "Native operator input",
                         [&]
                         {
                             input_.dimension = operators_.front().dimension;
                             for (const auto& csr : operators_)
                                 if (csr.dimension != input_.dimension)
                                     throw std::runtime_error(
                                         "Native H(R), S(R) and r(R) dimensions differ");
                         });
    if (comm.is_root())
        for (auto& csr : operators_)
            for (auto& entries : csr.components)
                for (const auto& r : csr.translations)
                    entries.push_back({0, 0, {r[0], r[1], r[2]}, {0.0, 0.0}});
    const auto view = [](const std::vector<LibrpaLocalizedEntry>& entries)
    { return LibrpaLocalizedEntries{entries.size(), entries.data()}; };
    input_.overlap = view(operators_[0].components[0]);
    for (int axis = 0; axis < 3; ++axis) input_.position[axis] = view(operators_[1].components[axis]);
    for (std::size_t i = 2; i < operators_.size(); ++i)
        hamiltonians_.push_back(view(operators_[i].components[0]));
    input_.n_spins = static_cast<int>(hamiltonians_.size());
    input_.hamiltonian = hamiltonians_.data();
}
}  // namespace librpa::reader
