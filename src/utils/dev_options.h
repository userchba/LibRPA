/*!
 * @file      dev_options.h
 * @brief     Internal options for development and prototype in C++.
 * @date      2026-06-24
 */

#pragma once

#include <optional>
#include <string>

namespace librpa_int {

struct DevOptions
{
    bool use_chi0_q_uhap_split;
    bool use_delayed_ft_shrink;
    bool use_chi0_q_batch;
    bool use_wc_q_batch;
    // Unset selects by the SCF distribution. Explicit false disables automatic batching.
    std::optional<bool> use_gpu_q_batch;
    bool use_real_dense_gw_wc;
    // Experimental FP64 real/complex products; no public C/Fortran ABI field.
    bool use_mixed_type_ddla;
    // Standalone driver only. Both backends use the LibRI coefficient layout.
    std::string libri_option = "libri";
    // Solve (I - V chi0) Wc = V chi0 V directly with Lanczos+Householder (lambda0, u0) head/wing.
    bool use_direct_wc;
    // Keep chi0 and Wc at Gamma in the range of the auxiliary transformation (gamma_wc_range.h).
    bool use_gamma_wc_range;
    // Release consumed large input containers (sinvS, vq, cs_data_shrink, velocity) during single-shot G0W0.
    bool release_consumed_g0w0_inputs;
    // Gamma chi0 frequency storage mode: auto (switch when sparse full-ABF < dense range), on, or off.
    std::string gamma_sparse_freq_stream;
    // Direct Wc linear solver variant: bpiv, nopiv, lu, or cholesky_v.
    std::string wc_direct_solver;

    DevOptions();
};

namespace global {

extern DevOptions dev_opts;

}  // namespace global

}  // namespace librpa_int
