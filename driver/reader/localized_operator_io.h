#pragma once

#include <fstream>
#include <istream>
#include <string>
#include <tuple>

#include "../../src/math/localized_operator.h"
#include "librpa_input.h"

namespace librpa::reader
{
enum class CsrFormat
{
    Compact,
    Legacy,
    Modern,
};
//! AO dimension, number of R blocks and layout. Leaves input at the first block.
std::tuple<int, int, CsrFormat> read_csr_header(std::istream& input);

// Original DFT H(R): retain all complex entries and independent R support.
// The driver supplies the explicit conversion from input energy to Hartree.
librpa_int::LocalizedMatrix read_headwing_hamiltonian_csr(const std::string& filename,
                                                          double energy_scale_ha);

//! Writes the complete complex H(R) of one spin, one R block at a time. The file
//! appears under its name after the last block. The input is in Hartree.
class HamiltonianCsrWriter
{
public:
    //! Modern: the HContainer layout of a QSGW Hamiltonian, in Ry, with 17
    //! significant digits. Collinear channels have spin_directions = 2, and
    //! scalar and SOC cases use 1. spin_index is one-based.
    //! Legacy: the model that a QSGW head/wing update differentiates, in eV.
    HamiltonianCsrWriter(const std::string& filename, CsrFormat format, int dimension,
                         int n_blocks, int iteration = 0, int spin_directions = 1,
                         int spin_index = 1);
    //! Remove an incomplete file.
    ~HamiltonianCsrWriter();
    HamiltonianCsrWriter(const HamiltonianCsrWriter&) = delete;
    HamiltonianCsrWriter& operator=(const HamiltonianCsrWriter&) = delete;

    void write(const LibrpaLocalizedBlock& block);
    bool complete() const { return remaining_ == 0; }

private:
    std::string filename_, temporary_;
    std::ofstream output_;
    bool modern_;
    int dimension_, remaining_;
    double scale_;
};
}  // namespace librpa::reader
