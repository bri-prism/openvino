// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <limits>
#include <utility>
#include <vector>

#include "../../../src/graph/impls/ocl_v2/gather_matmul/gathermatmul_tile_capacity.hpp"

using ov::intel_gpu::ocl::detail::max_expert_tiles;

TEST(gather_matmul_tile_capacity, capacity_and_output_tiles) {
    EXPECT_EQ(max_expert_tiles(128, 256, 8), 128u);
    EXPECT_EQ(max_expert_tiles(4096, 128, 8), 624u);
    EXPECT_EQ(max_expert_tiles(4096, 128, 16), 376u);
    EXPECT_EQ(max_expert_tiles(4096, 128, 32), 252u);
    // Two experts with one row each need two tiles, even though both rows fit in one tile.
    EXPECT_EQ(max_expert_tiles(2, 2, 8), 2u);
}

TEST(gather_matmul_tile_capacity, matches_all_small_count_distributions) {
    // Dynamic programming enumerates every distribution of each total over the experts.
    constexpr size_t max_rows = 128;
    for (const size_t width : {8u, 16u, 32u}) {
        std::vector<int> previous(max_rows + 1, -1000000);
        previous[0] = 0;
        for (size_t experts = 1; experts <= 16; ++experts) {
            std::vector<int> next(max_rows + 1, -1000000);
            for (size_t rows = 0; rows <= max_rows; ++rows) {
                for (size_t count = 0; count <= rows; ++count) {
                    next[rows] = std::max(next[rows], previous[rows - count] + static_cast<int>((count + width - 1) / width));
                }
                if (rows != 0) {
                    EXPECT_EQ(max_expert_tiles(rows, experts, width), static_cast<size_t>(next[rows]))
                        << "rows=" << rows << " experts=" << experts << " width=" << width;
                }
            }
            previous = std::move(next);
        }
    }
}

TEST(gather_matmul_tile_capacity, preserves_empty_shape_capacity) {
    for (const size_t width : {8u, 16u, 32u}) {
        EXPECT_EQ(max_expert_tiles(0, 0, width), 0u);
        EXPECT_EQ(max_expert_tiles(0, 128, width), 128u);
        EXPECT_EQ(max_expert_tiles(1, 0, width), 1u);
        EXPECT_EQ(max_expert_tiles(33, 0, width), (33 + width - 1) / width);
    }
}

TEST(gather_matmul_tile_capacity, machine_word_boundaries) {
    const auto largest = std::numeric_limits<size_t>::max();
    for (const size_t width : {8u, 16u, 32u}) {
        EXPECT_EQ(max_expert_tiles(largest, largest, width), largest);
        // All supported widths divide SIZE_MAX+1; no overflowing addition is needed here.
        EXPECT_EQ(max_expert_tiles(largest, largest - 1, width), largest - 1);
        EXPECT_EQ(max_expert_tiles(largest, 1, width), largest / width + 1);
        EXPECT_EQ(max_expert_tiles(largest, 0, width), largest / width + 1);
    }
}
