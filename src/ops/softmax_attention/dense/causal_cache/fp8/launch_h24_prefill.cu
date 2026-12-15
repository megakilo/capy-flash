// CausalD256H24Kv4: prefill entry of the FP8 attention dispatch (launch_impl.cuh).
#include "ops/softmax_attention/dense/causal_cache/fp8/launch_impl.cuh"

namespace ninfer::ops::detail::fp8_kv_launch {

template void parallel_grouped<CausalD256H24Kv4>(const CausalAttentionOperands&, Fp8KvReadView,
                                                 CausalKvPartition, CausalPartialView,
                                                 cudaStream_t);

} // namespace ninfer::ops::detail::fp8_kv_launch
