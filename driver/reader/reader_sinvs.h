#pragma once

#include <string>
#include <vector>

#include "../../src/core/abf_transform.h"
#include "../../src/mpi/base_mpi.h"

namespace librpa::reader
{
//! Collective. Read the transformation to the compressed auxiliary basis from all files with
//! this prefix. qpoints gives the key of each q index in the files. A file has reader-v1
//! records, legacy binary records or legacy text.
//!
//! sinvS needs its layout on entry. A rank stores only its own tiles. From a binary file it
//! reads only records and rows that intersect them, with a buffer of a few MiB.
void read_shrink_sinvS(const librpa_int::MpiCommHandler &comm, const std::string &dir_path,
                       const std::string &prefix,
                       const std::vector<librpa_int::Vector3_Order<double>> &qpoints,
                       librpa_int::AbfTransform &sinvS);
}  // namespace librpa::reader
