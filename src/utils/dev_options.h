/*!
 * @file      dev_options.h
 * @brief     Internal options for development and prototype in C++.
 * @date      2026-06-24
 */

#pragma once

#include <string>

namespace librpa_int {

struct DevOptions
{
    bool use_chi0_q_uhap_split;
    bool use_delayed_ft_shrink;
    bool use_chi0_q_batch;
    bool use_wc_q_batch;
    bool use_gpu_q_batch;
    bool use_real_dense_gw_wc;
    // Experimental FP64 real/complex products; no public C/Fortran ABI field.
    bool use_mixed_type_ddla;
    // Standalone driver only. Both backends use the LibRI coefficient layout.
    std::string libri_option = "libri";

    DevOptions();
};

namespace global {

extern DevOptions dev_opts;

}  // namespace global

}  // namespace librpa_int
