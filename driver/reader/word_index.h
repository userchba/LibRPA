#pragma once

// Read whitespace-separated text by word number, so that every rank parses only
// the words it needs.

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../src/mpi/collective_stage.h"

namespace librpa::reader::word_index
{
using librpa_int::collective_all_stage;
using librpa_int::MpiCommHandler;

constexpr long long read_bytes = 1 << 16;
// A comment line longer than this can only be recognized from its own start.
constexpr long long max_comment_bytes = 1024;
constexpr long long max_chunks = 1 << 16;
inline bool is_space(const char c) { return c == ' ' || (c >= '\t' && c <= '\r'); }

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
            throw std::runtime_error("Cannot read text input");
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

inline std::ifstream open_input(const std::string& filename)
{
    std::ifstream input(filename, std::ios::binary);
    if (!input) throw std::runtime_error("Cannot open text input: " + filename);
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
#pragma omp critical(librpa_word_index_error)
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
            comm, "text input scan",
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
        if (first + count > size()) throw std::runtime_error("Incomplete text input");
        const auto chunk =
            std::upper_bound(words_before_.begin(), words_before_.end(), first) -
            words_before_.begin() - 1;
        WordStream words(input, begin_, begin_ + chunk * chunk_, file_end_, file_end_);
        for (long long i = words_before_[chunk] - first; i < count; ++i)
        {
            if (!words.next()) throw std::runtime_error("Incomplete text input");
            if (i >= 0) action(i, words.begin(), words.end());
        }
    }

private:
    long long begin_, file_end_, chunk_;
    std::vector<long long> words_before_;
};

inline long long parse_integer(const char* begin, const char* end)
{
    long long value = 0;
    const auto [stop, error] = std::from_chars(begin, end, value);
    if (error != std::errc{} || stop != end)
        throw std::runtime_error("Invalid integer in text input: " + std::string(begin, end));
    return value;
}

inline double parse_real(const char* begin, const char* end, const char*& stop)
{
    // strtod also takes hexadecimal numbers, infinities and NaN.
    stop = begin;
    while (stop != end && (std::strchr("+-.eE", *stop) || (*stop >= '0' && *stop <= '9'))) ++stop;
    char* parsed = nullptr;
    const double value = std::strtod(begin, &parsed);
    if (parsed == begin || parsed != stop || !std::isfinite(value))
        throw std::runtime_error("Invalid value in text input: " + std::string(begin, end));
    return value;
}
}  // namespace librpa::reader::word_index
