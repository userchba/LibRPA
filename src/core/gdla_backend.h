#pragma once

#include <array>
#include <string_view>
#include <utility>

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

using GdlaChi0Dispatch = std::pair<std::string_view, std::string_view>;

template <typename Solver>
auto gdla_chi0_dispatch(const Solver &solver, int)
    -> decltype(solver.chi0_dispatch(), GdlaChi0Dispatch{})
{
    const auto dispatch = solver.chi0_dispatch();
    return {dispatch.layout, dispatch.transport};
}

// Older installed LibGDLA packages can still run the same contraction.
template <typename Solver>
GdlaChi0Dispatch gdla_chi0_dispatch(const Solver &, long)
{
    return {"unavailable", "unavailable"};
}

}  // namespace librpa_int
