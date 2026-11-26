// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "gathermatmul_t1_gen.hpp"

#include <algorithm>
#include <cstdlib>

#include "gather_matmul_gen_micro.hpp"
#include "intel_gpu/graph/kernel_impl_params.hpp"
#include "intel_gpu/primitives/gather_matmul.hpp"
#include "ocl_v2/utils/jitter.hpp"

using namespace cldnn;  // TODO: Remove once namespaces are aligned
namespace ov::intel_gpu::ocl {

namespace {
size_t t1_groups(const RuntimeParams& params) {
    const auto& weight_shape = params.get_input_layout(gather_matmul::BGMInputIdx::WEIGHT).get_shape();
    const auto& scale_layout = params.get_input_layout(gather_matmul::BGMInputIdx::WEIGHT_SCALE);
    return scale_layout.count() / (weight_shape[0] * weight_shape[1]);
}

// dp4a variant (int8 activations in SLM, SWAR digit/bit extraction): needs 64- or 128-value weight groups and, for
// t1, K a multiple of 256 (4-block units). OV_GPU_GATHERMATMUL_T1_LEGACY=1 forces the per-value reference kernel.
constexpr size_t kDp4aSubgroups = 8;
constexpr size_t kDp4aRowIters = 4;

bool use_dp4a(const RuntimeParams& params) {
    static const bool legacy = [] {
        const char* v = std::getenv("OV_GPU_GATHERMATMUL_T1_LEGACY");
        return v != nullptr && v[0] == '1';
    }();
    if (legacy) {
        return false;
    }
    const auto desc = params.typed_desc<gather_matmul>();
    const auto k = static_cast<size_t>(desc->t1_k);
    const size_t group = k / t1_groups(params);
    if (group != 64 && group != 128) {
        return false;
    }
    if (desc->weights_u1 ? (k % group != 0) : (k % 256 != 0)) {
        return false;
    }
    // fewer than 16 units per row are spread over a power-of-two number of lanes (shuffle-xor reduction)
    const size_t units = desc->weights_u1 ? k / group : k / 256;
    return units >= 16 || (units & (units - 1)) == 0;
}

// output columns covered by one workgroup of the dp4a variant
size_t dp4a_rows_per_wg(const RuntimeParams& params) {
    const auto desc = params.typed_desc<gather_matmul>();
    const auto k = static_cast<size_t>(desc->t1_k);
    const size_t group = k / t1_groups(params);
    const size_t units = desc->weights_u1 ? k / group : k / 256;
    const size_t lanes_per_row = std::min<size_t>(units, 16);
    return kDp4aSubgroups * (16 / lanes_per_row) * kDp4aRowIters;
}
}  // namespace

JitConstants GatherMatmulT1Generator::get_jit_constants(const RuntimeParams& params) const {
    auto jit = make_base_jit_constants(params);
    const auto desc = params.typed_desc<gather_matmul>();
    const auto& weight_shape = params.get_input_layout(gather_matmul::BGMInputIdx::WEIGHT).get_shape();
    const auto k = static_cast<size_t>(desc->t1_k);
    const size_t groups = t1_groups(params);
    OPENVINO_ASSERT(k % 64 == 0 && groups > 0 && k % groups == 0 && (k / groups) % 64 == 0,
                    "GatherMatmul t1: unsupported K ", k, " or scale groups ", groups);
    jit.make("K_SIZE", k);
    jit.make("N_SIZE", weight_shape[1]);
    jit.make("WEI_GROUP_SIZE", k / groups);
    if (use_dp4a(params)) {
        jit.make("T1_DP4A", 1);
        jit.make("WG_SG", kDp4aSubgroups);
        jit.make("ROW_ITERS", kDp4aRowIters);
    }
    if (desc->scales_fp8) {
        jit.make("SCALES_FP8", 1);
    }
    if (desc->weights_u1) {
        jit.make("WEIGHTS_U1", 1);
        jit.make("U1_ZP", std::to_string(desc->u1_zp) + "f");
    }
    return jit;
}

Arguments GatherMatmulT1Generator::get_arguments_desc(const RuntimeParams& params) const {
    Arguments args;
    if (params.is_dynamic()) {
        args.push_back({ArgumentDescriptor::Types::SHAPE_INFO, 0});
    }
    args.push_back({ArgumentDescriptor::Types::INPUT, gather_matmul::BGMInputIdx::INPUT});
    args.push_back({ArgumentDescriptor::Types::INPUT, gather_matmul::BGMInputIdx::WEIGHT});
    args.push_back({ArgumentDescriptor::Types::OUTPUT, 0});
    args.push_back({ArgumentDescriptor::Types::INPUT, gather_matmul::BGMInputIdx::INDICES});
    args.push_back({ArgumentDescriptor::Types::INPUT, gather_matmul::BGMInputIdx::WEIGHT_SCALE});
    args.push_back({ArgumentDescriptor::Types::SCALAR, 0});  // n_tokens
    args.push_back({ArgumentDescriptor::Types::SCALAR, 1});  // n_act
    args.push_back({ArgumentDescriptor::Types::SCALAR, 2});  // top_k
    return args;
}

DispatchDataFunc GatherMatmulT1Generator::get_dispatch_data_func() const {
    return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {
        auto* rtp = static_cast<GatherMatmulRuntimeParams*>(rt_params);
        auto& wgs = kd.params.workGroups;
        auto& scalars = kd.params.scalars;
        scalars.clear();

        const auto& weight_shape = params.get_input_layout(gather_matmul::BGMInputIdx::WEIGHT).get_shape();
        const size_t n = weight_shape[1];
        const size_t n_tokens = static_cast<size_t>(rtp->n_tokens);
        const size_t top_k = static_cast<size_t>(rtp->top_k);

        if (use_dp4a(params)) {
            const size_t rows = dp4a_rows_per_wg(params);
            wgs.global = {kDp4aSubgroups * 16, (n + rows - 1) / rows, n_tokens * top_k};
            wgs.local = {kDp4aSubgroups * 16, 1, 1};
        } else {
            wgs.global = {16, n, n_tokens * top_k};
            wgs.local = {16, 1, 1};
        }

        for (int32_t v : {rtp->n_tokens, rtp->n_activated_experts, rtp->top_k}) {
            ScalarDescriptor s{ScalarDescriptor::Types::INT32};
            s.v.s32 = v;
            scalars.push_back(s);
        }
    }};
}

}  // namespace ov::intel_gpu::ocl
