#include "ops/softmax_attention/dense/causal_cache/fp8/plan.h"
#include "ops/softmax_attention/dense/causal_cache/fp8/instances.h"
#include "ops/softmax_attention/dense/causal_cache/fp8/operands.h"
#include "ops/softmax_attention/common/mxfp8_tiled_plan.h"
#include <algorithm>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {
constexpr int kGroupedPrefillMaxWidth = 80;

struct GroupedShape {
    int resident_ctas; // CTAs per SM guaranteed by the schedule's launch bound
    int key_shift;     // log2 of the schedule's key tile, the smallest split
};

template <class G>
GroupedShape grouped_shape(int tokens) {
    const auto of = []<int Tokens>() {
        using S = typename Fp8KvGroupedInstance<G, Tokens>::Schedule;
        static_assert(S::kKeyRows == 32 || S::kKeyRows == 64);
        return GroupedShape{S::kMinBlocks, S::kKeyRows == 32 ? 5 : 6};
    };
    switch (tokens) {
    case 1:
        return of.template operator()<1>();
    case 2:
        return of.template operator()<2>();
    case 3:
        return of.template operator()<3>();
    case 4:
        return of.template operator()<4>();
    case 5:
        return of.template operator()<5>();
    case 6:
        return of.template operator()<6>();
    case 7:
        return of.template operator()<7>();
    default:
        return of.template operator()<8>();
    }
}

GroupedShape grouped_shape(int heads, int tokens) {
    if (heads == 24) return grouped_shape<CausalD256H24Kv4>(tokens);
    return grouped_shape<CausalD256H12Kv2>(tokens);
}
} // namespace

Fp8KvCausalPlan make_fp8_kv_causal_plan(int heads, int width, int batch,
                                        CausalAttentionExecutionEnvelope envelope, int sms) {
    if ((heads != 24 && heads != 12) || width < 1 || batch < 1 || batch > 8 || sms < 1 ||
        (batch > 1 && width > 16) || envelope.min_visible_keys == 0 ||
        envelope.min_visible_keys > envelope.max_visible_keys ||
        envelope.max_visible_keys > kCausalAttentionMaximumVisibleKeys)
        throw std::invalid_argument("FP8 attention: invalid plan inputs");
    constexpr int grouped_limit = Fp8KvCausalPlan::kTokenTile;
    const auto family           = width <= grouped_limit             ? Fp8KvFamily::Grouped
                                  : width <= kGroupedPrefillMaxWidth ? Fp8KvFamily::ParallelGrouped
                                                                     : Fp8KvFamily::Tiled;
    if (family == Fp8KvFamily::Tiled)
        return {family,
                heads,
                width,
                batch,
                envelope,
                mxfp8_tiled_partition(heads, width, envelope.max_visible_keys, sms)};
    const int tiles =
        family == Fp8KvFamily::ParallelGrouped ? (width + grouped_limit - 1) / grouped_limit : 1;
    const int independent_tiles = batch * (heads == 24 ? 4 : 2) * tiles;
    const auto shape =
        grouped_shape(heads, family == Fp8KvFamily::Grouped ? width : grouped_limit);
    // Split rule (matching INT8): a row takes as many splits as it has key tiles, up to one wave
    // of the launching device; past one wave the partition is balanced so the longest split stays
    // as short as a full wave without launching extra waves.
    CausalKvPartition partition{1, std::clamp(shape.resident_ctas * sms / independent_tiles, 1,
                                              CausalKvPartition::kMaxSplits)};
    partition.key_shift = shape.key_shift;
    partition.balanced  = true;
    partition.capacity  = partition.bound(envelope.max_visible_keys);
    return {family, heads, width, batch, envelope, partition};
}

std::size_t fp8_kv_workspace_bytes(int heads, int batch, int min_width, int max_width,
                                   CausalAttentionExecutionEnvelope envelope) {
    std::size_t maximum = 0;
    for (const int sms : causal_attention_device_sm_counts()) {
        for (int width = min_width; width <= std::min(max_width, kGroupedPrefillMaxWidth);
             ++width) {
            const auto plan = make_fp8_kv_causal_plan(heads, width, batch, envelope, sms);
            if (plan.family == Fp8KvFamily::Tiled) continue;
            const int splits = plan.partition.capacity;
            WorkspaceLayoutBuilder layout;
            (void)allocate_causal_partials(layout, heads, width, splits, batch);
            maximum = std::max(maximum, layout.peak_bytes(1));
        }
        maximum = std::max(maximum, mxfp8_tiled_workspace_bytes(
                                        heads, std::max(min_width, kGroupedPrefillMaxWidth + 1),
                                        max_width, envelope.max_visible_keys, sms));
    }
    return maximum;
}

} // namespace ninfer::ops::detail
