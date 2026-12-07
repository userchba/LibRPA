#pragma once

#include <array>
#include <cstdlib>
#include <string_view>

#include "../mpi/base_mpi.h"
#include "pbc.h"

namespace librpa_int
{

inline bool gdla_backend_requested(const MpiCommHandler &comm, const char *variable)
{
    int enabled = 0;
    if (comm.is_root())
    {
        const char *value = std::getenv(variable);
        enabled = value && std::string_view(value) == "1";
    }
    MPI_Bcast(&enabled, 1, MPI_INT, 0, comm.comm);
    return enabled != 0;
}

inline bool gdla_gamma_grid(const PeriodicBoundaryData &pbc)
{
    return pbc.period_array == std::array<int, 3>{1, 1, 1}
        && pbc.kfrac_list.size() == 1 && is_gamma_point(pbc.kfrac_list.front());
}

}  // namespace librpa_int
