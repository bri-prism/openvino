// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>

namespace ov::intel_gpu::ocl::detail {

// Internal to the DPAS path; callers use tile_rows 8, 16 or 32.
inline size_t max_expert_tiles(size_t rows, size_t n_experts, size_t tile_rows) {
    // Keep empty-shape capacity unchanged. Every nonempty tile consumes at least one row;
    // padding adds at most tile_rows - 1 rows per expert.
    if (rows == 0 || n_experts == 0) {
        return rows / tile_rows + (rows % tile_rows == 0 ? 0 : 1) + n_experts;
    }
    if (n_experts >= rows) {
        return rows;
    }
    // floor((rows + (tile_rows - 1) * n_experts) / tile_rows), without overflow.
    return rows / tile_rows + (tile_rows - 1) * (n_experts / tile_rows) + (rows % tile_rows + (tile_rows - 1) * (n_experts % tile_rows)) / tile_rows;
}

}  // namespace ov::intel_gpu::ocl::detail
