#pragma once

#include <map>

#include "../state_layout.h"

namespace librpa_int
{
namespace qsgw
{

using SpinKFrequencyMatrixMap = std::map<int, std::map<int, std::map<double, Matz>>>;

} // namespace qsgw
} // namespace librpa_int
