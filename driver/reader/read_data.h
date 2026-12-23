#pragma once
#include <string>
#include <vector>

#include "../../src/core/dielecmodel.h"
#include "../../src/core/meanfield.h"
#include "reader_context.h"
namespace librpa::reader
{
using librpa_int::DistributedVelocity;
using librpa_int::MeanField;
using std::string;
void read_scf_occ_eigenvalues(const string &file_path, MeanField &mf, bool use_spinor_wfc);
void read_scf_occ_eigenvalues(const string &file_path, MeanField &mf, bool use_spinor_wfc,
                              const std::vector<int> &source_ik_for_target, int source_n_kpoints);
//! The velocity readers are collective and fill the elements that velocity stores
//! (see make_headwing_velocity). Each rank reads only these.
//! source_to_target_ik maps the k points of the file; -1 skips one. Default: the same list.
void read_velocity(ReaderContext &ctx, const string &file_path, DistributedVelocity &velocity,
                   std::vector<int> source_to_target_ik = {});
void read_velocity_abacus(ReaderContext &ctx, const std::string &dir_path,
                          const std::string &file_prefix, DistributedVelocity &velocity);
void read_velocity_aims(ReaderContext &ctx, const std::string &file_path,
                        const std::string &file_prefix, DistributedVelocity &velocity);
void read_bz_sampling(ReaderContext &ctx, const std::string &file_path);
void read_bz_sampling_from_stru(ReaderContext &ctx, const std::string &file_path);
void read_basis_wfc_aux(ReaderContext &ctx, const std::string &input_dir,
                        const std::string &fn_basis, const std::string &fn_basis_wfc,
                        const std::string &fn_basis_aux);
void read_band_kpath_info(ReaderContext &ctx, const string &file_path);
void read_band_eigenvalues(ReaderContext &ctx, const string &dir_path);
void read_band_meanfield_data(ReaderContext &ctx, const string &dir_path);
}  // namespace librpa::reader
