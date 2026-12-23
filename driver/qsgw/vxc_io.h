#pragma once
#include <map>
#include <string>

#include "../../src/math/matrix_m.h"
namespace librpa::reader
{
using VxcMatrices = std::map<int, std::map<int, librpa_int::Matz>>;
// Parse producer Vxc matrices and convert energies to Hartree. The numerical
// task projects AO matrices and expands paired IBZ source states. The files are
// shared out over n_parts callers, and this call reads those of one part.
VxcMatrices read_qsgw_vxc(const std::string& input_directory, const std::string& prefix, int nspins,
                          int nkpoints, int nspinor, bool aims_input, bool band_path, int n_parts,
                          int part);
}  // namespace librpa::reader
