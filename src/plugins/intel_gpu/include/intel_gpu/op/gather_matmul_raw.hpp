// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/op/op.hpp"

namespace ov::intel_gpu::op {

// GatherMatmul over GGUF expert blocks read as stored: input 1 is u8 [n_experts, N, K / 128 * block_bytes], each 128
// values of a row one block. block_bytes 28: PTQ1_0 (26 bytes of base-3 digits, then the f16 scale); 18: Q1_0 (the f16
// scale, then 128 bits, least significant first, value (2b - 1) * d). K cannot come from the shape and is an attribute. Inserted by ConvertGatherMatmulRawPTQ1 in place of GatherMatmul <- Convert <- GGUFBlockDequant;
// lowered to cldnn::gather_matmul with weights_ptq1 by ops/gather_matmul.cpp.
// Inputs: A [n_act, T, K], blocks, indices [T, top_k] (, bias). Output [top_k, T, N], A's type.
class GatherMatmulRaw : public ov::op::Op {
public:
    OPENVINO_OP("GatherMatmulRaw", "ie_internal_opset");

    GatherMatmulRaw() = default;
    GatherMatmulRaw(const ov::OutputVector& args, int64_t k, int64_t block_bytes = 28)
        : ov::op::Op(args),
          m_k(k),
          m_block_bytes(block_bytes) {
        validate_and_infer_types();
    }

    void validate_and_infer_types() override {
        NODE_VALIDATION_CHECK(this, get_input_size() == 3 || get_input_size() == 4, "GatherMatmulRaw: 3 or 4 inputs");
        NODE_VALIDATION_CHECK(this, get_input_element_type(1) == ov::element::u8, "GatherMatmulRaw: blocks must be u8");
        const auto& a = get_input_partial_shape(0);
        const auto& b = get_input_partial_shape(1);
        const auto& idx = get_input_partial_shape(2);
        NODE_VALIDATION_CHECK(this, a.rank().is_static() && a.size() == 3, "GatherMatmulRaw: A must be 3D");
        NODE_VALIDATION_CHECK(this, b.rank().is_static() && b.size() == 3, "GatherMatmulRaw: blocks must be 3D");
        NODE_VALIDATION_CHECK(this, idx.rank().is_static() && idx.size() == 2, "GatherMatmulRaw: indices must be 2D");
        NODE_VALIDATION_CHECK(this, m_k > 0 && m_k % 128 == 0, "GatherMatmulRaw: K must be a multiple of 128");
        NODE_VALIDATION_CHECK(this, a[2].compatible(m_k), "GatherMatmulRaw: A's K ", a[2], " vs ", m_k);
        NODE_VALIDATION_CHECK(this, m_block_bytes == 28 || m_block_bytes == 18, "GatherMatmulRaw: block_bytes must be 28 or 18");
        NODE_VALIDATION_CHECK(this, b[2].compatible(m_k / 128 * m_block_bytes), "GatherMatmulRaw: block bytes ", b[2], " vs K ", m_k);
        set_output_type(0, get_input_element_type(0), ov::PartialShape{idx[1], a[1], b[1]});
    }

    std::shared_ptr<Node> clone_with_new_inputs(const ov::OutputVector& new_args) const override {
        check_new_args_count(this, new_args);
        return std::make_shared<GatherMatmulRaw>(new_args, m_k, m_block_bytes);
    }

    bool visit_attributes(ov::AttributeVisitor& visitor) override {
        visitor.on_attribute("k", m_k);
        visitor.on_attribute("block_bytes", m_block_bytes);
        return true;
    }

    int64_t get_k() const {
        return m_k;
    }

    int64_t get_block_bytes() const {
        return m_block_bytes;
    }

private:
    int64_t m_k = 0;
    int64_t m_block_bytes = 28;
};

}  // namespace ov::intel_gpu::op
