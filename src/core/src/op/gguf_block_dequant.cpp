// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/gguf_block_dequant.hpp"

#include <cstring>

#include "itt.hpp"
#include "openvino/core/parallel.hpp"
#include "openvino/core/type/float16.hpp"

namespace ov::op::internal {

GGUFBlockDequant::GGUFBlockDequant(const Output<Node>& blocks, std::string block_type, int64_t block_values, int64_t k)
    : Op({blocks}),
      m_block_type(std::move(block_type)),
      m_block_values(block_values),
      m_k(k) {
    constructor_validate_and_infer_types();
}

size_t GGUFBlockDequant::block_bytes(const std::string& block_type) {
    return block_type == "ptq1_0" ? 28 : block_type == "q1_0" ? 18 : 0;
}

void GGUFBlockDequant::validate_and_infer_types() {
    OV_OP_SCOPE(internal_GGUFBlockDequant_validate_and_infer_types);
    NODE_VALIDATION_CHECK(this, get_input_size() == 1, "GGUFBlockDequant expects 1 input");
    const auto bytes = block_bytes(m_block_type);
    NODE_VALIDATION_CHECK(this, bytes != 0, "unsupported block_type ", m_block_type);
    NODE_VALIDATION_CHECK(this, m_block_values == 128, "ptq1_0 and q1_0 blocks hold 128 values");
    NODE_VALIDATION_CHECK(this, m_k > 0 && m_k % m_block_values == 0, "k must be a positive multiple of block_values");
    const auto et = get_input_element_type(0);
    NODE_VALIDATION_CHECK(this, et.is_dynamic() || et == ov::element::u8, "blocks must be u8");
    auto shape = get_input_partial_shape(0);
    if (shape.rank().is_static()) {
        NODE_VALIDATION_CHECK(this, shape.rank().get_length() >= 2, "blocks must be [..., rows, bytes]");
        auto& last = shape[shape.rank().get_length() - 1];
        NODE_VALIDATION_CHECK(this,
                              last.compatible(static_cast<int64_t>(m_k / m_block_values * bytes)),
                              "last dim must be k / block_values * block_bytes");
        last = m_k;
    }
    set_output_type(0, ov::element::f16, shape);
}

bool GGUFBlockDequant::visit_attributes(AttributeVisitor& visitor) {
    OV_OP_SCOPE(internal_GGUFBlockDequant_visit_attributes);
    visitor.on_attribute("block_type", m_block_type);
    visitor.on_attribute("block_values", m_block_values);
    visitor.on_attribute("k", m_k);
    return true;
}

std::shared_ptr<ov::Node> GGUFBlockDequant::clone_with_new_inputs(const ov::OutputVector& new_args) const {
    OV_OP_SCOPE(internal_GGUFBlockDequant_clone_with_new_inputs);
    check_new_args_count(this, new_args);
    return std::make_shared<GGUFBlockDequant>(new_args.at(0), m_block_type, m_block_values, m_k);
}

bool GGUFBlockDequant::has_evaluate() const {
    return get_input_element_type(0) == ov::element::u8 && block_bytes(m_block_type) != 0;
}

bool GGUFBlockDequant::evaluate(ov::TensorVector& outputs, const ov::TensorVector& inputs) const {
    OV_OP_SCOPE(internal_GGUFBlockDequant_evaluate);
    const auto& in = inputs[0];
    auto out_shape = in.get_shape();
    out_shape.back() = static_cast<size_t>(m_k);
    outputs[0].set_shape(out_shape);
    const auto* src = static_cast<const uint8_t*>(in.data());
    auto* dst = outputs[0].data<ov::float16>();
    const size_t blocks = ov::shape_size(out_shape) / 128;
    if (m_block_type == "q1_0") {
        // 18-byte blocks: f16 scale d, then 128 sign bits, value j = bit (j % 8) of byte j / 8 (LSB first);
        // value = (2b - 1) * d.
        ov::parallel_for(blocks, [&](size_t b) {
            const uint8_t* block = src + b * 18;
            uint16_t d_bits;
            std::memcpy(&d_bits, block, sizeof(d_bits));
            const ov::float16 d = ov::float16::from_bits(d_bits);
            const ov::float16 neg_d = ov::float16(-static_cast<float>(d));
            ov::float16* o = dst + b * 128;
            for (size_t j = 0; j < 128; ++j)
                o[j] = (block[2 + j / 8] >> (j % 8)) & 1 ? d : neg_d;
        });
        return true;
    }
    constexpr uint8_t powers[] = {1, 3, 9, 27, 81};
    ov::parallel_for(blocks, [&](size_t b) {
        const uint8_t* block = src + b * 28;
        uint16_t d_bits;
        std::memcpy(&d_bits, block + 26, sizeof(d_bits));
        const float d = static_cast<float>(ov::float16::from_bits(d_bits));
        ov::float16* o = dst + b * 128;
        size_t index = 0;
        // Value order within a block: bytes [start, start + count) contribute digit n of every byte for
        // n = 0, 1, ...; digit n of byte m is the value at index n * count + m of that segment.
        const auto unpack = [&](size_t start, size_t count, size_t digits) {
            for (size_t n = 0; n < digits; ++n) {
                for (size_t m = 0; m < count; ++m) {
                    const uint8_t q = static_cast<uint8_t>(block[start + m] * powers[n]);
                    const int code = (static_cast<uint16_t>(q) * 3) >> 8;
                    o[index++] = ov::float16(static_cast<float>(code - 1) * d);
                }
            }
        };
        unpack(0, 16, 5);
        unpack(16, 8, 5);
        unpack(24, 2, 4);
    });
    return true;
}

}  // namespace ov::op::internal
