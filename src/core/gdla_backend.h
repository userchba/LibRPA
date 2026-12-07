#pragma once

#include <array>

#include "../mpi/base_mpi.h"
#include "../utils/error.h"
#include "pbc.h"

namespace librpa_int
{

inline bool gdla_backend_requested(LibrpaParallelRouting routing)
{
    const bool enabled = routing == LIBRPA_ROUTING_LIBGDLA;
#ifndef LIBRPA_USE_LIBGDLA
    if (enabled)
        throw LIBRPA_RUNTIME_ERROR("parallel_routing=libgdla requires LIBRPA_USE_LIBGDLA=ON at build time");
#endif
    return enabled;
}

inline bool gdla_gamma_grid(const PeriodicBoundaryData &pbc)
{
    return pbc.period_array == std::array<int, 3>{1, 1, 1}
        && pbc.kfrac_list.size() == 1 && is_gamma_point(pbc.kfrac_list.front());
}

}  // namespace librpa_int
