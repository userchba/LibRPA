#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "../../src/core/ri.h"

#include "reader_context.h"
namespace librpa::reader
{

//! Real Gamma block of one atom pair in Hartree, row-major.
struct HartreeCoulombBlock
{
    int atom_i = 0, atom_j = 0;
    int n_aux_i = 0, n_aux_j = 0;
    std::vector<double> values;
};

//! Rank-local input of the given atom pairs I <= J. An omitted zero block of the v1 format
//! gives no block. Does not insert or replace the handler's GW V(q).
std::vector<HartreeCoulombBlock> read_hartree_coulomb_q0(
    ReaderContext &ctx, const std::string &dir_path, const std::string &prefix,
    int reader_version, bool use_shrink_basis,
    const std::vector<librpa_int::atpair_t> &local_atpair);

bool check_coulomb_file_binary(const std::string &file_path);

int detect_coulomb_reader_version(const std::string &dir_path,
                                  const std::string &vq_fprefix);

size_t read_Vq_full(ReaderContext &ctx, const std::string &dir_path, const std::string &vq_fprefix,
                    bool is_cut_coulomb, int reader_version = 0,
                    bool use_shrink_basis = false);

size_t read_Vq_row(ReaderContext &ctx, const std::string &dir_path, const std::string &vq_fprefix,
                   double threshold, const std::vector<librpa_int::atpair_t> &local_atpair,
                   bool is_cut_coulomb, int reader_version = 0,
                   bool use_shrink_basis = false);

}
