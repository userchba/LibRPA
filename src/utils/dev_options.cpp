#include "dev_options.h"

namespace librpa_int
{

DevOptions::DevOptions() :
    use_chi0_q_uhap_split(false),
    use_delayed_ft_shrink(false),
    use_chi0_q_batch(false),
    use_wc_q_batch(false),
    use_gpu_q_batch(std::nullopt),
    use_real_dense_gw_wc(false),
    use_mixed_type_ddla(false),
    use_direct_wc(true),
    use_gamma_wc_range(true),
    release_consumed_g0w0_inputs(false),
    gamma_sparse_freq_stream("auto"),
    wc_direct_solver("bpiv")
{}

namespace global
{

DevOptions dev_opts;

}  // namespace global

}  // namespace librpa_int
