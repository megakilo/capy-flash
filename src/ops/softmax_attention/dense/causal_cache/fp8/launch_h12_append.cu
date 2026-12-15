// CausalD256H12Kv2: append entry of the FP8 attention dispatch (launch_impl.cuh).
#include "ops/softmax_attention/dense/causal_cache/fp8/launch_impl.cuh"

namespace ninfer::ops::detail::fp8_kv_launch {

template void grouped_instance<CausalD256H12Kv2, CausalAppendInput, true>(
    const CausalAttentionOperands&, Fp8KvCacheView<true>, CausalAppendInput, CausalKvPartition,
    CausalPartialView, cudaStream_t);

} // namespace ninfer::ops::detail::fp8_kv_launch
