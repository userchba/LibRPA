#pragma once

#include <stdexcept>
#include <string>

#include "../mpi/base_blacs.h"

namespace librpa_test
{

//! Backend of the distributed products: --ddla (CPU) or --gpu, and ScaLAPACK by default.
inline std::string test_backend;

inline void read_test_backend(int argc, char **argv)
{
    if (argc > 1) test_backend = argv[1];
    if (!test_backend.empty() && test_backend != "--ddla" && test_backend != "--gpu")
        throw std::invalid_argument("unknown backend " + test_backend);
}

//! Collective in the world grid, which passes its backend to the other grids.
inline void init_test_backend(librpa_int::BlacsCtxtHandler &world)
{
    if (test_backend.empty()) return;
#ifdef LIBRPA_USE_DDLA
    world.init_ddla_handle(test_backend == "--gpu" ? ddla::DdlaBackend::GPU
                                                   : ddla::DdlaBackend::CPU);
#else
    (void)world;
    throw std::invalid_argument("this build has no DDLA");
#endif
}

}  // namespace librpa_test
