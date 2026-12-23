#include "distributed_csr.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <type_traits>

#include "../../src/mpi/collective_stage.h"
#include "localized_operator_io.h"

namespace librpa::reader
{
namespace
{
using librpa_int::collective_all_stage;
using librpa_int::MpiCommHandler;

constexpr long long read_bytes = 1 << 16;
// A comment line longer than this can only be recognized from its own start.
constexpr long long max_comment_bytes = 1024;
constexpr long long max_chunks = 1 << 16;
constexpr long long nonzeros_per_task = 1 << 16;

bool is_space(const char c) { return c == ' ' || (c >= '\t' && c <= '\r'); }

// Whitespace-separated words that start in [begin, end). '#' starts a comment
// that runs to the end of the line. A word may continue past end.
class WordStream
{
public:
    WordStream(std::ifstream& input, const long long data_begin, const long long begin,
               const long long end, const long long file_end)
        : input_(input), end_(end), file_end_(file_end)
    {
        const long long look_back = std::min(begin - data_begin, max_comment_bytes);
        offset_ = begin - look_back;
        input_.clear();
        input_.seekg(offset_);
        fill();
        cursor_ = word_ = look_back;
        bool comment = false;
        for (std::size_t i = cursor_; i-- > 0 && buffer_[i] != '\n' && !comment;)
            comment = buffer_[i] == '#';
        // The previous chunk owns a word or a comment that is already open here.
        if (comment)
            while (available() && buffer_[cursor_] != '\n') word_ = ++cursor_;
        else if (cursor_ > 0 && !is_space(buffer_[cursor_ - 1]))
            while (available() && !is_space(buffer_[cursor_]) && buffer_[cursor_] != '#')
                word_ = ++cursor_;
    }

    bool next()
    {
        word_ = cursor_;
        bool comment = false;
        for (; available(); word_ = ++cursor_)
        {
            const char c = buffer_[cursor_];
            if (comment)
                comment = c != '\n';
            else if (c == '#')
                comment = true;
            else if (!is_space(c))
                break;
        }
        if (cursor_ == size_ || offset_ + static_cast<long long>(cursor_) >= end_) return false;
        while (available() && !is_space(buffer_[cursor_]) && buffer_[cursor_] != '#') ++cursor_;
        return true;
    }

    const char* begin() const { return buffer_.data() + word_; }
    const char* end() const { return buffer_.data() + cursor_; }

private:
    bool available() { return cursor_ < size_ || fill(); }

    // Read on, keeping the unfinished word at the front of the buffer.
    bool fill()
    {
        const std::size_t kept = size_ - word_;
        if (kept > 0 && word_ > 0) std::memmove(buffer_.data(), buffer_.data() + word_, kept);
        offset_ += word_;
        cursor_ -= word_;
        word_ = 0;
        size_ = kept;
        const long long position = offset_ + static_cast<long long>(size_);
        const long long count =
            std::min(file_end_ - position, std::clamp(end_ - position, 64LL, read_bytes));
        buffer_.resize(size_ + std::max(count, 0LL) + 1);
        if (count > 0 && !input_.read(buffer_.data() + size_, count))
            throw std::runtime_error("Cannot read AO CSR input");
        size_ += std::max(count, 0LL);
        buffer_[size_] = '\0';
        return count > 0;
    }

    std::ifstream& input_;
    long long end_, file_end_;
    std::vector<char> buffer_;
    long long offset_ = 0;
    std::size_t word_ = 0, cursor_ = 0, size_ = 0;
};

std::ifstream open_input(const std::string& filename)
{
    std::ifstream input(filename, std::ios::binary);
    if (!input) throw std::runtime_error("Cannot open AO CSR input: " + filename);
    return input;
}

// Run body(input, i) for i in [0, n) on all threads and report the first error.
template <typename Body>
void parallel_over_file(const std::string& filename, const long long n, const Body& body)
{
    std::exception_ptr error;
    std::atomic<bool> failed{false};
#pragma omp parallel
    {
        std::ifstream input;
#pragma omp for schedule(dynamic)
        for (long long i = 0; i < n; ++i)
        {
            if (failed) continue;
            try
            {
                if (!input.is_open()) input = open_input(filename);
                body(input, i);
            }
            catch (...)
            {
                failed = true;
#pragma omp critical(librpa_distributed_csr_error)
                if (!error) error = std::current_exception();
            }
        }
    }
    if (error) std::rethrow_exception(error);
}

// Number of words before each chunk of the file, known to every rank.
class WordIndex
{
public:
    WordIndex(const MpiCommHandler& comm, const std::string& filename, const long long begin,
              const long long file_end, const long long chunk_bytes)
        : begin_(begin), file_end_(file_end)
    {
        chunk_ = std::max(chunk_bytes, (file_end - begin) / max_chunks + 1);
        const long long n_chunks = (file_end - begin + chunk_ - 1) / chunk_;
        words_before_.assign(n_chunks + 1, 0);
        collective_all_stage(
            comm, "AO CSR scan",
            [&]
            {
                const long long first = n_chunks * comm.myid / comm.nprocs;
                const long long last = n_chunks * (comm.myid + 1) / comm.nprocs;
                parallel_over_file(
                    filename, last - first,
                    [&](std::ifstream& input, const long long i)
                    {
                        const long long start = begin_ + (first + i) * chunk_;
                        WordStream words(input, begin_, start, std::min(start + chunk_, file_end_),
                                         file_end_);
                        long long count = 0;
                        while (words.next()) ++count;
                        words_before_[first + i + 1] = count;
                    });
            });
        MPI_Allreduce(MPI_IN_PLACE, words_before_.data(), static_cast<int>(words_before_.size()),
                      MPI_LONG_LONG, MPI_SUM, comm.comm);
        for (long long chunk = 0; chunk < n_chunks; ++chunk)
            words_before_[chunk + 1] += words_before_[chunk];
    }

    long long size() const { return words_before_.back(); }

    // Call action(i, begin, end) for the count words from word number first.
    template <typename Action>
    void visit(std::ifstream& input, const long long first, const long long count,
               const Action& action) const
    {
        if (count == 0) return;
        if (first + count > size()) throw std::runtime_error("Incomplete AO CSR input");
        const auto chunk =
            std::upper_bound(words_before_.begin(), words_before_.end(), first) -
            words_before_.begin() - 1;
        WordStream words(input, begin_, begin_ + chunk * chunk_, file_end_, file_end_);
        for (long long i = words_before_[chunk] - first; i < count; ++i)
        {
            if (!words.next()) throw std::runtime_error("Incomplete AO CSR input");
            if (i >= 0) action(i, words.begin(), words.end());
        }
    }

private:
    long long begin_, file_end_, chunk_;
    std::vector<long long> words_before_;
};

long long parse_integer(const char* begin, const char* end)
{
    long long value = 0;
    const auto [stop, error] = std::from_chars(begin, end, value);
    if (error != std::errc{} || stop != end)
        throw std::runtime_error("Invalid AO CSR integer: " + std::string(begin, end));
    return value;
}

double parse_real(const char* begin, const char* end, const char*& stop)
{
    // strtod also takes hexadecimal numbers, infinities and NaN.
    stop = begin;
    while (stop != end && (std::strchr("+-.eE", *stop) || (*stop >= '0' && *stop <= '9'))) ++stop;
    char* parsed = nullptr;
    const double value = std::strtod(begin, &parsed);
    if (parsed == begin || parsed != stop || !std::isfinite(value))
        throw std::runtime_error("Invalid AO CSR value: " + std::string(begin, end));
    return value;
}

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
    int translation[3];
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
                    std::copy_n(block.translation, 3, entry.translation);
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
}  // namespace librpa::reader
