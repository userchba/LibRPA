#include "localized_operator_io.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "../../src/utils/constants.h"

namespace librpa::reader
{
namespace
{
using namespace librpa_int;

// A whole CSR file held in memory, NUL-terminated.
class TextFile
{
public:
    explicit TextFile(const std::string& filename)
    {
        std::ifstream file(filename, std::ios::binary);
        if (!file) return;
        file.seekg(0, std::ios::end);
        const auto size = file.tellg();
        if (size < 0) return;
        file.seekg(0, std::ios::beg);
        data_.resize(static_cast<std::size_t>(size) + 1, '\0');
        if (size > 0 && !file.read(data_.data(), size)) return;
        open_ = true;
    }
    explicit operator bool() const { return open_; }
    const char* data() const { return data_.data(); }
    std::size_t size() const { return open_ ? data_.size() - 1 : 0; }

private:
    std::vector<char> data_;
    bool open_ = false;
};

// Length of the floating-point token libstdc++'s num_get collects at p in the
// C locale: a sign, digits with one decimal point, then one exponent marker
// after a mantissa digit, with its own sign.
std::size_t float_token_length(const char* p)
{
    const char* q = p;
    if (*q == '+' || *q == '-') ++q;
    bool mantissa = false, point = false;
    for (;; ++q)
    {
        if (std::isdigit(static_cast<unsigned char>(*q)))
            mantissa = true;
        else if (*q == '.' && !point)
            point = true;
        else
            break;
    }
    if (mantissa && (*q == 'e' || *q == 'E'))
    {
        ++q;
        if (*q == '+' || *q == '-') ++q;
        while (std::isdigit(static_cast<unsigned char>(*q))) ++q;
    }
    return q - p;
}

// A read position in a TextFile; copies are independent positions. Reads follow
// the istream extractions this reader used before: getline, whitespace skipping,
// int and std::complex<double> tokens. Numbers go through strtol/strtod, which is
// what libstdc++'s numeric extraction calls in the C locale. The skip_* methods
// consume what the matching read_* consumes on valid input, without converting.
class TextCursor
{
public:
    explicit TextCursor(const TextFile& file) : data_(file.data()), size_(file.size()) {}
    std::size_t position() const { return pos_; }

    bool getline(std::string& text)
    {
        if (pos_ >= size_) return false;
        const char* begin = data_ + pos_;
        const void* newline = std::memchr(begin, '\n', size_ - pos_);
        const std::size_t length =
            newline ? static_cast<const char*>(newline) - begin : size_ - pos_;
        text.assign(begin, length);
        pos_ += length + (newline ? 1 : 0);
        return true;
    }
    void skip_ws()
    {
        while (pos_ < size_ && std::isspace(static_cast<unsigned char>(data_[pos_]))) ++pos_;
    }
    int peek() const { return pos_ < size_ ? static_cast<unsigned char>(data_[pos_]) : EOF; }

    bool read_int(int& value)
    {
        skip_ws();
        if (pos_ >= size_) return false;
        const char* begin = data_ + pos_;
        char* end = nullptr;
        errno = 0;
        const long parsed = std::strtol(begin, &end, 10);
        if (end == begin || errno == ERANGE || parsed < INT_MIN || parsed > INT_MAX)
            return false;
        value = static_cast<int>(parsed);
        pos_ += end - begin;
        return true;
    }
    // The stream extraction converts the collected token with strtod and fails
    // unless all of it converts.
    bool read_double(double& value)
    {
        skip_ws();
        if (pos_ >= size_) return false;
        const char* begin = data_ + pos_;
        const std::size_t length = float_token_length(begin);
        pos_ += length;
        if (length == 0) return false;
        char* end = nullptr;
        value = std::strtod(begin, &end);
        if (end != begin + length)
        {
            // strtod read past the token ("0x1p3", "1.5e" is shorter): convert it alone.
            const std::string token(begin, length);
            value = std::strtod(token.c_str(), &end);
            if (end != token.c_str() + length) return false;
        }
        return true;
    }
    bool read_char(char& c)
    {
        skip_ws();
        if (pos_ >= size_) return false;
        c = data_[pos_++];
        return true;
    }
    // "re", "(re)" or "(re,im)", as operator>> for std::complex<double>.
    bool read_value(cplxdb& value)
    {
        skip_ws();
        if (peek() != '(')
        {
            double re;
            if (!read_double(re)) return false;
            value = {re, 0.0};
            return true;
        }
        ++pos_;
        double re = 0.0, im = 0.0;
        char c;
        if (!read_double(re) || !read_char(c)) return false;
        if (c == ',')
        {
            if (!read_double(im) || !read_char(c) || c != ')') return false;
        }
        else if (c != ')')
            return false;
        value = {re, im};
        return true;
    }
    bool read_token(std::string& token)
    {
        skip_ws();
        if (pos_ >= size_) return false;
        const std::size_t begin = pos_;
        while (pos_ < size_ && !std::isspace(static_cast<unsigned char>(data_[pos_]))) ++pos_;
        token.assign(data_ + begin, pos_ - begin);
        return true;
    }

    bool skip_int()
    {
        skip_ws();
        std::size_t q = pos_;
        if (q < size_ && (data_[q] == '+' || data_[q] == '-')) ++q;
        const std::size_t digits = q;
        while (q < size_ && std::isdigit(static_cast<unsigned char>(data_[q]))) ++q;
        if (q == digits) return false;
        pos_ = q;
        return true;
    }
    bool skip_double()
    {
        skip_ws();
        if (pos_ >= size_) return false;
        const std::size_t length = float_token_length(data_ + pos_);
        pos_ += length;
        return length > 0;
    }
    bool skip_value()
    {
        skip_ws();
        if (peek() != '(') return skip_double();
        ++pos_;
        if (!skip_double()) return false;
        skip_ws();
        if (pos_ >= size_) return false;
        char c = data_[pos_++];
        if (c == ',')
        {
            if (!skip_double()) return false;
            skip_ws();
            if (pos_ >= size_) return false;
            c = data_[pos_++];
        }
        return c == ')';
    }

private:
    const char* data_;
    std::size_t size_, pos_ = 0;
};

bool next_line(TextCursor& input, std::string& text) { return input.getline(text); }
bool next_line(std::istream& input, std::string& text)
{
    return static_cast<bool>(std::getline(input, text));
}

template <typename Input>
std::string line(Input& input)
{
    std::string result;
    while (next_line(input, result))
    {
        const auto comment = result.find('#');
        if (comment != std::string::npos) result.erase(comment);
        if (result.find_first_not_of(" \t\r") != std::string::npos) return result;
    }
    throw std::runtime_error("Incomplete QSGW AO CSR input");
}

int last_integer(const std::string& text)
{
    std::istringstream input(text);
    std::string token;
    while (input >> token)
    {
    }
    std::size_t end = 0;
    const int value = std::stoi(token, &end);
    if (end != token.size()) throw std::runtime_error("Invalid QSGW AO CSR header");
    return value;
}

template <typename Input>
std::tuple<int, int, CsrFormat> header(Input& input)
{
    std::string first = line(input);
    if (first.find("--- Ionic Step") != std::string::npos)
    {
        int n = -1, nr = -1;
        std::string text;
        while (next_line(input, text))
        {
            if (text.find("--- Ionic Step") != std::string::npos)
                throw std::runtime_error("Multiple ionic steps in QSGW AO CSR input");
            if (text.find("number of localized basis") != std::string::npos)
            {
                if (!(std::istringstream(text) >> n))
                    throw std::runtime_error("Invalid QSGW AO CSR basis count");
            }
            if (text.find("number of Bravais lattice vector R") != std::string::npos)
            {
                if (!(std::istringstream(text) >> nr))
                    throw std::runtime_error("Invalid QSGW AO CSR R count");
            }
            if (text.find("CSR Format") != std::string::npos)
            {
                if (n <= 0 || nr < 0) throw std::runtime_error("Invalid QSGW AO CSR dimensions");
                return {n, nr, CsrFormat::Modern};
            }
        }
        throw std::runtime_error("Missing CSR Format section in QSGW AO input");
    }
    const bool native = first.find("STEP:") != std::string::npos ||
                        first.find("Matrix Dimension") != std::string::npos;
    if (first.find("STEP:") != std::string::npos) first = line(input);
    const int n = last_integer(first);
    const int nr = last_integer(line(input));
    if (n <= 0 || nr < 0) throw std::runtime_error("Invalid QSGW AO CSR dimensions");
    return {n, nr, native ? CsrFormat::Legacy : CsrFormat::Compact};
}

void skip_comment_lines(TextCursor& input)
{
    input.skip_ws();
    while (input.peek() == '#')
    {
        std::string ignored;
        input.getline(ignored);
        input.skip_ws();
    }
}

void csr_marker(TextCursor& input, const std::string& expected)
{
    std::string text;
    while (input.getline(text))
    {
        const auto first = text.find_first_not_of(" \t\r");
        if (first == std::string::npos) continue;
        const auto last = text.find_last_not_of(" \t\r");
        if (text.substr(first, last - first + 1) != expected)
            throw std::runtime_error("Expected " + expected + " in QSGW AO CSR input");
        return;
    }
    throw std::runtime_error("Missing " + expected + " in QSGW AO CSR input");
}

Matz matrix(TextCursor& input, const int n, const int nnz, const CsrFormat format,
            const double scale)
{
    if (nnz < 0 || static_cast<long long>(nnz) > static_cast<long long>(n) * n)
        throw std::runtime_error("Invalid QSGW AO CSR nonzero count");
    Matz result(n, n, MAJOR::ROW);  // zero-filled
    if (nnz == 0 && format != CsrFormat::Modern) return result;
    std::vector<cplxdb> values(nnz);
    std::vector<int> columns(nnz), pointers(n + 1);
    if (format == CsrFormat::Modern) csr_marker(input, "# CSR values");
    for (auto& x : values)
        if (!input.read_value(x) || !std::isfinite(x.real()) || !std::isfinite(x.imag()))
            throw std::runtime_error("Invalid QSGW AO CSR value");
    if (format == CsrFormat::Modern) csr_marker(input, "# CSR column indices");
    for (auto& x : columns)
        if (!input.read_int(x) || x < 0 || x >= n)
            throw std::runtime_error("Invalid QSGW AO CSR column");
    if (format == CsrFormat::Modern) csr_marker(input, "# CSR row pointers");
    for (auto& x : pointers)
        if (!input.read_int(x) || x < 0 || x > nnz)
            throw std::runtime_error("Invalid QSGW AO CSR row pointer");
    if (pointers.front() != 0 || pointers.back() != nnz ||
        !std::is_sorted(pointers.begin(), pointers.end()))
        throw std::runtime_error("Invalid QSGW AO CSR row range");
    // The scale is positive, so the unstored zeros need no scaling.
    if (scale != 1.0)
        for (auto& x : values) x *= scale;
    for (int row = 0; row < n; ++row)
    {
        int previous = -1;
        for (int j = pointers[row]; j < pointers[row + 1]; ++j)
        {
            if (columns[j] <= previous)
                throw std::runtime_error("QSGW AO CSR columns are not unique and ordered");
            previous = columns[j];
            result(row, columns[j]) = values[j];
        }
    }
    return result;
}

// One R block of a CSR file, located by a serial skim and parsed later.
struct CsrBlock
{
    TextCursor start;
    std::size_t end;
    int n, nnz;
    CsrFormat format;
    double scale;
    bool parsed = false;
    Matz value;
};

// Moves past a block body as matrix() would on valid input; false where the
// skim cannot follow it, leaving the error to matrix().
bool skip_body(TextCursor& input, const CsrBlock& block)
{
    try
    {
        if (block.nnz < 0 ||
            static_cast<long long>(block.nnz) > static_cast<long long>(block.n) * block.n)
            return false;
        const bool modern = block.format == CsrFormat::Modern;
        if (block.nnz == 0 && !modern) return true;
        if (modern) csr_marker(input, "# CSR values");
        for (int j = 0; j < block.nnz; ++j)
            if (!input.skip_value()) return false;
        if (modern) csr_marker(input, "# CSR column indices");
        for (int j = 0; j < block.nnz; ++j)
            if (!input.skip_int()) return false;
        if (modern) csr_marker(input, "# CSR row pointers");
        for (int j = 0; j <= block.n; ++j)
            if (!input.skip_int()) return false;
        return true;
    }
    catch (const std::exception&)
    {
        return false;
    }
}

// Parses the skimmed blocks in parallel; rethrows the first error in file order.
void parse_blocks(std::vector<CsrBlock>& blocks)
{
    std::vector<std::exception_ptr> errors(blocks.size());
#pragma omp parallel for schedule(dynamic, 1)
    for (std::size_t i = 0; i < blocks.size(); ++i)
    {
        auto& block = blocks[i];
        if (block.parsed) continue;
        try
        {
            TextCursor input = block.start;
            block.value = matrix(input, block.n, block.nnz, block.format, block.scale);
            if (input.position() != block.end)
                throw std::logic_error("QSGW AO CSR skim and parse disagree");
            block.parsed = true;
        }
        catch (...)
        {
            errors[i] = std::current_exception();
        }
    }
    for (const auto& error : errors)
        if (error) std::rethrow_exception(error);
}

// Adds the block at the cursor: skimmed for a later parallel parse, or parsed
// now (after the earlier blocks, to keep the first error first) if the skim
// cannot follow it.
void add_block(TextCursor& input, std::vector<CsrBlock>& blocks, CsrBlock block)
{
    if (skip_body(input, block))
    {
        block.end = input.position();
        blocks.push_back(std::move(block));
        return;
    }
    parse_blocks(blocks);
    input = block.start;
    block.value = matrix(input, block.n, block.nnz, block.format, block.scale);
    block.end = input.position();
    block.parsed = true;
    blocks.push_back(std::move(block));
}
}  // namespace

std::tuple<int, int, CsrFormat> read_csr_header(std::istream& input) { return header(input); }

librpa_int::LocalizedMatrix read_headwing_hamiltonian_csr(const std::string& filename,
                                                          const double energy_scale_ha)
{
    if (!(energy_scale_ha > 0.0) || !std::isfinite(energy_scale_ha))
        throw std::runtime_error("Invalid head/wing Hamiltonian-unit conversion");
    const TextFile file(filename);
    if (!file) throw std::runtime_error("Cannot open head/wing H(R) CSR input: " + filename);
    TextCursor input(file);
    const auto [n, nr, format] = header(input);
    std::vector<CsrBlock> blocks;
    std::vector<Vector3_Order<int>> cells;
    try
    {
        std::set<Vector3_Order<int>> seen;
        for (int i = 0; i < nr; ++i)
        {
            int x, y, z, nnz;
            skip_comment_lines(input);
            if (!input.read_int(x) || !input.read_int(y) || !input.read_int(z) ||
                !input.read_int(nnz))
                throw std::runtime_error("Incomplete head/wing Hamiltonian R block");
            add_block(input, blocks, {input, 0, n, nnz, format, energy_scale_ha});
            cells.emplace_back(x, y, z);
            if (!seen.insert(cells.back()).second)
                throw std::runtime_error("Duplicate head/wing Hamiltonian R block");
        }
        std::string trailing;
        skip_comment_lines(input);
        if (input.read_token(trailing))
            throw std::runtime_error("Trailing head/wing Hamiltonian CSR data");
    }
    catch (...)
    {
        parse_blocks(blocks);
        throw;
    }
    parse_blocks(blocks);
    librpa_int::LocalizedMatrix result;
    for (std::size_t i = 0; i < blocks.size(); ++i)
        result.emplace(cells[i], std::move(blocks[i].value));
    return result;
}

HamiltonianCsrWriter::HamiltonianCsrWriter(const std::string& filename, const CsrFormat format,
                                           const int dimension, const int n_blocks,
                                           const int iteration, const int spin_directions,
                                           const int spin_index)
    : filename_(filename),
      temporary_(filename + ".tmp"),
      modern_(format == CsrFormat::Modern),
      dimension_(dimension),
      remaining_(n_blocks),
      scale_(modern_ ? 2.0 : librpa_int::HA2EV)
{
    if (dimension <= 0 || dimension > std::numeric_limits<int>::max() / dimension ||
        n_blocks <= 0 || iteration < 0 || spin_index < 1 || spin_index > spin_directions)
        throw std::runtime_error("Invalid Hamiltonian for the CSR file " + filename);
    output_.open(temporary_);
    if (!output_) throw std::runtime_error("Cannot write Hamiltonian: " + temporary_);
    output_.imbue(std::locale::classic());
    if (modern_)
        output_ << " --- Ionic Step " << iteration << " ---\n"
                << " # print H matrix in real space H(R)\n"
                << ' ' << spin_directions << " # number of spin directions\n " << spin_index
                << " # spin index\n " << dimension << " # number of localized basis\n " << n_blocks
                << " # number of Bravais lattice vector R\n\n # CSR Format\n";
    else
        output_ << "STEP: " << iteration << "\nMatrix Dimension of H(R): " << dimension
                << "\nMatrix number of H(R): " << n_blocks << '\n';
    // Scientific precision 16 gives 17 significant decimal digits.
    output_ << std::setprecision(modern_ ? 16 : 17) << std::scientific;
}

HamiltonianCsrWriter::~HamiltonianCsrWriter()
{
    if (remaining_ == 0) return;
    output_.close();
    std::error_code ignored;
    std::filesystem::remove(temporary_, ignored);
}

void HamiltonianCsrWriter::write(const LibrpaLocalizedBlock& block)
{
    if (remaining_ == 0) throw std::runtime_error("Too many R blocks for " + filename_);
    const int n = dimension_;
    // Explicit full CSR also represents all-zero padded blocks, avoiding
    // the consumers' different zero-nnz payload conventions.
    output_ << block.translation[0] << ' ' << block.translation[1] << ' ' << block.translation[2]
            << ' ' << n * n << '\n';
    if (modern_) output_ << " # CSR values\n";
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
        {
            const std::size_t index =
                block.row_major ? static_cast<std::size_t>(i) * n + j
                                : static_cast<std::size_t>(j) * n + i;
            const cplxdb value(block.values_ri[2 * index] * scale_,
                               block.values_ri[2 * index + 1] * scale_);
            if (!std::isfinite(value.real()) || !std::isfinite(value.imag()))
                throw std::runtime_error("Non-finite Hamiltonian value for " + filename_);
            output_ << value << ' ';
        }
    output_ << '\n';
    if (modern_) output_ << " # CSR column indices\n";
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) output_ << j << ' ';
    output_ << '\n';
    if (modern_) output_ << " # CSR row pointers\n";
    for (int i = 0; i <= n; ++i) output_ << i * n << ' ';
    output_ << '\n';
    if (remaining_ == 1)
    {
        output_.close();
        if (output_) std::filesystem::rename(temporary_, filename_);
    }
    if (!output_) throw std::runtime_error("Cannot write Hamiltonian: " + temporary_);
    --remaining_;
}
}  // namespace librpa::reader
