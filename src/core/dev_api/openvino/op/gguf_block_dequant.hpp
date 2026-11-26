// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#pragma once

#include <string>

#include "openvino/op/op.hpp"

namespace ov::op::internal {
/// \note GGUFBlockDequant op class is under development and subject to change
///
/// \brief Dequantizes GGUF quantized blocks kept as their raw bytes, so a plugin can read the original
///   block layout directly (no unpacked copy of the weights).
/// Input: u8 [..., rows, (k / block_values) * block_bytes], the GGUF rows as stored.
/// Output: f16 [..., rows, k].
/// block_type "ptq1_0": 28-byte blocks of 128 values; bytes 0..25 hold base-3 digits (5 per byte for bytes
///   0..23, 4 per byte for bytes 24..25), bytes 26..27 the f16 scale d. Value = (code - 1) * d, code in {0, 1, 2}.
/// block_type "q1_0": 18-byte blocks of 128 values; bytes 0..1 the f16 scale d, then one bit per value, least
///   significant bit first. Value = (2b - 1) * d.
/// Not constant-folded: the point of the op is to keep the raw bytes as the constant.
class OPENVINO_API GGUFBlockDequant : public ov::op::Op {
public:
    OPENVINO_OP("GGUFBlockDequant");

    GGUFBlockDequant() = default;
    GGUFBlockDequant(const Output<Node>& blocks, std::string block_type, int64_t block_values, int64_t k);

    void validate_and_infer_types() override;
    bool visit_attributes(AttributeVisitor& visitor) override;
    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& new_args) const override;
    bool evaluate(ov::TensorVector& outputs, const ov::TensorVector& inputs) const override;
    bool has_evaluate() const override;
    bool can_constant_fold(const OutputVector& inputs_values) const override {
        return false;
    }

    const std::string& get_block_type() const {
        return m_block_type;
    }
    int64_t get_block_values() const {
        return m_block_values;
    }
    int64_t get_k() const {
        return m_k;
    }
    /// Bytes per block for the given type, 0 if unknown.
    static size_t block_bytes(const std::string& block_type);

private:
    std::string m_block_type;
    int64_t m_block_values = 0;
    int64_t m_k = 0;
};

}  // namespace ov::op::internal
