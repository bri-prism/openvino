// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "../utils/kernel_generator.hpp"
#include "intel_gpu/graph/kernel_impl_params.hpp"

namespace ov::intel_gpu::ocl {

// GatherMatmul over base-3 ternary (t1) expert weights: one subgroup per output column, token and expert slot.
class GatherMatmulT1Generator : public KernelGenerator {
public:
    explicit GatherMatmulT1Generator() : KernelGenerator("gathermatmul_t1", "_t1") {}

    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override;
    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override;
    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override;
};

// Raw GGUF expert blocks (PTQ1_0, Q1_0): true when the dp4a decode kernel can serve them (few tokens); otherwise only the
// DPAS stages run. OV_GPU_GATHERMATMUL_RAW_GEMV=0 turns it off.
bool gathermatmul_t1_raw_gemv_supported(const RuntimeParams& params);

}  // namespace ov::intel_gpu::ocl
