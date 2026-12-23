#pragma once

#include <string>
#include <vector>

#include "../../src/mpi/base_mpi.h"
#include "librpa_input.h"

namespace librpa::reader
{
//! One rank's share of the nonzeros of a real-space operator file.
struct DistributedCsr
{
    int dimension = 0;
    //! One list for H(R) or S(R), three Cartesian lists for r(R).
    std::vector<std::vector<LibrpaLocalizedEntry>> components;
};

//! Collective. Read an ABACUS H(R), S(R) (one component) or r(R) (three
//! components) CSR file in the compact, legacy or HContainer layout.
//!
//! Every rank scans an equal part of the file for word positions, then reads
//! and parses an equal share of the nonzeros. The split runs inside an R block,
//! so a supercell with few R vectors is distributed too. No rank holds a dense
//! matrix or the complete file. upper_only drops entries below the diagonal.
//! chunk_bytes is the unit of the word index and only changes the I/O pattern.
DistributedCsr read_distributed_csr(const librpa_int::MpiCommHandler& comm,
                                    const std::string& filename, int n_components, bool upper_only,
                                    double scale, long long chunk_bytes = 1 << 16);
}  // namespace librpa::reader
