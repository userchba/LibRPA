#pragma once

#include <array>

#include "pbc.h"

namespace librpa_int
{

inline bool gdla_gamma_grid(const PeriodicBoundaryData &pbc)
{
    return pbc.period_array == std::array<int, 3>{1, 1, 1}
        && pbc.kfrac_list.size() == 1 && is_gamma_point(pbc.kfrac_list.front());
}

inline bool gdla_periodic_grid(const PeriodicBoundaryData &pbc)
{
    return pbc.get_n_cells_bvk() > 1;
}

inline const char *gdla_contraction_device(bool use_gpu)
{
#if defined(LIBRPA_USE_HIP)
    return use_gpu ? "HIP" : "CPU";
#elif defined(LIBRPA_USE_CUDA)
    return use_gpu ? "CUDA" : "CPU";
#else
    return use_gpu ? "GPU" : "CPU";
#endif
}

}  // namespace librpa_int
