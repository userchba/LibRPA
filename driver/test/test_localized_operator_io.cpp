// The native AO operator CSR reader must give the values the stream
// extraction gives for the same tokens, in every supported layout.
#include <cmath>
#include <complex>
#include <filesystem>
#include <fstream>
#include <array>
#include <functional>
#include <random>
#include <iostream>
#include <iterator>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../src/utils/constants.h"
#include "../reader/localized_operator_io.h"

namespace
{
using Z = std::complex<double>;
namespace fs = std::filesystem;
constexpr int n = 3;

struct Block
{
    std::vector<std::string> values;
    std::vector<int> columns, pointers;
};

// Value tokens that stress the number parser, including complex forms.
const std::vector<std::string> tokens{"1.0660465743997932e-05", "-2.2253566182485781e-05",
                                      "3",  "+4.5E+2", ".5",  "-0.", "(1.25e-3,-7.5e-1)",
                                      "(2.5)", "4.9e-324", "7.000000000000001"};

Block block(int shift)
{
    Block b;
    for (int row = 0; row < n; ++row)
    {
        b.pointers.push_back(static_cast<int>(b.columns.size()));
        for (int col = 0; col < n; ++col)
            if ((row + col + shift) % 3 != 1)
            {
                b.columns.push_back(col);
                b.values.push_back(tokens[(b.values.size() + shift) % tokens.size()]);
            }
    }
    b.pointers.push_back(static_cast<int>(b.columns.size()));
    return b;
}

void write_block(std::ostream &out, const Block &b, bool markers)
{
    if (markers) out << " # CSR values\n";
    for (const auto &v : b.values) out << ' ' << v;
    out << '\n';
    if (markers) out << " # CSR column indices\n";
    for (const int c : b.columns) out << ' ' << c;
    out << '\n';
    if (markers) out << " # CSR row pointers\n";
    for (const int p : b.pointers) out << ' ' << p;
    out << '\n';
}

// Reference: each token through operator>> for std::complex<double>.
Z expected(const Block &b, int row, int col, double scale)
{
    for (int j = b.pointers[row]; j < b.pointers[row + 1]; ++j)
        if (b.columns[j] == col)
        {
            Z value;
            std::istringstream(b.values[j]) >> value;
            return value * scale;
        }
    return {};
}

void check(const librpa_int::Matz &m, const Block &b, double scale, const std::string &what)
{
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            if (m(i, j) != expected(b, i, j, scale))
                throw std::runtime_error(what + " differs at (" + std::to_string(i) + "," +
                                         std::to_string(j) + ")");
}

void write(const fs::path &path, const std::function<void(std::ostream &)> &body)
{
    std::ofstream out(path);
    body(out);
}

// One-by-one Hamiltonian blocks "R value"; the reader must fail with `message`,
// the first error in file order.
void expect_failure(const fs::path &dir, const std::vector<std::string> &blocks,
                    const std::string &trailing, const std::string &message)
{
    const auto path = dir / "bad_h.csr";
    write(path, [&](std::ostream &out)
          {
              out << "STEP: 0\nMatrix Dimension of H(R): 1\nMatrix number of H(R): "
                  << blocks.size() << '\n';
              for (const auto &b : blocks)
              {
                  std::istringstream fields(b);
                  std::string r, value;
                  fields >> r >> value;
                  out << r << " 0 0 1\n" << value << "\n0\n0 1\n";
              }
              out << trailing;
          });
    try
    {
        librpa::reader::read_headwing_hamiltonian_csr(path.string(), 1.0);
    }
    catch (const std::exception &e)
    {
        if (std::string(e.what()).find(message) == std::string::npos)
            throw std::runtime_error("expected \"" + message + "\", got \"" + e.what() + "\"");
        return;
    }
    throw std::runtime_error("accepted bad input, expected " + message);
}
// Written blocks must be read back exactly, in either storage order. The file must
// not exist before its last block.
void check_writer(const fs::path &dir, const librpa_int::LocalizedMatrix &h)
{
    using librpa::reader::CsrFormat;
    using librpa::reader::HamiltonianCsrWriter;
    const auto path = dir / "written.csr";
    const auto view = [](const librpa_int::Vector3_Order<int> &r, const librpa_int::Matz &m)
    {
        return LibrpaLocalizedBlock{{r.x, r.y, r.z},
                                    reinterpret_cast<const double *>(m.ptr()),
                                    m.major() == librpa_int::MAJOR::ROW};
    };
    for (const auto format : {CsrFormat::Modern, CsrFormat::Legacy})
    {
        const bool modern = format == CsrFormat::Modern;
        const auto open = [&]
        {
            return std::make_unique<HamiltonianCsrWriter>(path.string(), format, n,
                                                          static_cast<int>(h.size()), 3, 2, 2);
        };
        auto writer = open();
        bool column_major = false;
        for (const auto &[r, block] : h)
        {
            if (fs::exists(path) || writer->complete())
                throw std::runtime_error("an incomplete Hamiltonian file is visible");
            auto stored = block.copy();
            if (column_major) stored.swap_to_col_major();
            column_major = !column_major;
            writer->write(view(r, stored));
        }
        if (!writer->complete()) throw std::runtime_error("the Hamiltonian file is incomplete");
        std::ifstream file(path);
        const std::string text((std::istreambuf_iterator<char>(file)), {});
        const std::string header =
            modern ? " --- Ionic Step 3 ---\n # print H matrix in real space H(R)\n"
                     " 2 # number of spin directions\n 2 # spin index\n"
                     " 3 # number of localized basis\n 5 # number of Bravais lattice vector R\n\n"
                     " # CSR Format\n"
                   : "STEP: 3\nMatrix Dimension of H(R): 3\nMatrix number of H(R): 5\n";
        if (text.rfind(header, 0) != 0) throw std::runtime_error("wrong Hamiltonian file header");
        const auto back = librpa::reader::read_headwing_hamiltonian_csr(path.string(), 1.0);
        const double scale = modern ? 2.0 : librpa_int::HA2EV;
        for (const auto &[r, block] : h)
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j)
                    if (back.at(r)(i, j) != block(i, j) * scale)
                        throw std::runtime_error("a written Hamiltonian block differs");
        fs::remove(path);

        writer = open();
        writer->write(view(h.begin()->first, h.begin()->second));
        writer.reset();
        if (fs::exists(path) || fs::exists(path.string() + ".tmp"))
            throw std::runtime_error("an incomplete Hamiltonian file remains");
    }
}
}  // namespace

int main()
{
    try
    {
        const auto dir = fs::temp_directory_path() /
                         ("librpa_csr_io_" + std::to_string(std::random_device{}()));
        fs::create_directories(dir);
        const std::vector<std::array<int, 3>> cells{
            {0, 0, 0}, {-1, 0, 2}, {1, 0, 0}, {0, -1, 0}, {2, 1, -1}};
        const int nc = static_cast<int>(cells.size());
        std::vector<Block> s_blocks, h_blocks;
        for (int c = 0; c < nc; ++c)
        {
            s_blocks.push_back(block(c));
            h_blocks.push_back(block(c + 3));
        }
        // Modern overlap with comments, legacy Hamiltonian.
        write(dir / "s.csr", [&](std::ostream &out)
              {
                  out << " --- Ionic Step 1 ---\n # print S matrix in real space S(R)\n"
                      << " 1 # number of spin directions\n 1 # spin index\n " << n
                      << " # number of localized basis\n " << nc
                      << " # number of Bravais lattice vector R\n"
                      << "\n user_defined_lattice\n 1\n 15 0 0\n\n # CSR Format\n";
                  for (int c = 0; c < nc; ++c)
                  {
                      out << "# block comment\n" << cells[c][0] << ' ' << cells[c][1] << ' '
                          << cells[c][2] << ' ' << s_blocks[c].values.size() << '\n';
                      write_block(out, s_blocks[c], true);
                  }
              });
        write(dir / "h.csr", [&](std::ostream &out)
              {
                  out << "STEP: 0\nMatrix Dimension of H(R): " << n
                      << "\nMatrix number of H(R): " << nc << '\n';
                  for (int c = 0; c < nc; ++c)
                  {
                      out << cells[c][0] << ' ' << cells[c][1] << ' ' << cells[c][2] << ' '
                          << h_blocks[c].values.size() << '\n';
                      write_block(out, h_blocks[c], false);
                  }
              });
        const auto overlap =
            librpa::reader::read_headwing_hamiltonian_csr((dir / "s.csr").string(), 1.0);
        const auto h =
            librpa::reader::read_headwing_hamiltonian_csr((dir / "h.csr").string(), 0.5);
        if (overlap.size() != cells.size() || h.size() != cells.size())
            throw std::runtime_error("block counts differ");
        for (int c = 0; c < nc; ++c)
        {
            const librpa_int::Vector3_Order<int> cell(cells[c][0], cells[c][1], cells[c][2]);
            check(overlap.at(cell), s_blocks[c], 1.0, "S");
            check(h.at(cell), h_blocks[c], 0.5, "H");
        }
        check_writer(dir, h);
        const std::string bad_value = "Invalid QSGW AO CSR value",
                          bad_column = "Invalid QSGW AO CSR column";
        // The reader must fail where the stream extraction of the same text fails.
        for (const std::string bad : {"nan", "inf", "(1.0,2.0", "1e999", "-.", "1e", "1.5e+",
                                      "1.0x", "0x1p3", "1.2.3", "+.e1", "( 1.0 , 2.0 x"})
        {
            std::istringstream stream(bad + "\n0\n0 1\n");
            Z value;
            int column = -1;
            const bool value_ok = static_cast<bool>(stream >> value) &&
                                  std::isfinite(value.real()) && std::isfinite(value.imag());
            if (value_ok && stream >> column && column == 0)
                throw std::runtime_error("test token is valid: " + bad);
            expect_failure(dir, {"0 " + bad}, "", value_ok ? bad_column : bad_value);
        }
        // A later block's duplicate R or trailing data must not hide an earlier
        // bad value, whether or not the block skim stops at it.
        expect_failure(dir, {"0 1.0", "1 1e999", "1 2.0"}, "", bad_value);
        expect_failure(dir, {"0 1.0", "1 0x1p3", "1 2.0"}, "", bad_column);
        expect_failure(dir, {"0 1e999", "1 2.0"}, "junk\n", bad_value);
        expect_failure(dir, {"0 1.0", "0 1e999"}, "", bad_value);
        expect_failure(dir, {"0 1.0", "1 2.0", "1 3.0"}, "", "Duplicate head/wing Hamiltonian");
        expect_failure(dir, {"0 1.0", "1 2.0"}, "junk\n", "Trailing head/wing Hamiltonian");
        fs::remove_all(dir);
        std::cout << "LOCALIZED_OPERATOR_IO_OK" << std::endl;
    }
    catch (const std::exception &e)
    {
        std::cerr << e.what() << std::endl;
        return 1;
    }
    return 0;
}
