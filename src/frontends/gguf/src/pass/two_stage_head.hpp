#pragma once

#include <memory>

#include "openvino/core/model.hpp"

namespace ov::frontend::gguf::pass {

// Experiment, OV_GGUF_HEAD_TWO_STAGE=k: replaces the output-head MatMul by an INT4 coarse pass over the full
// vocabulary, TopK(k), and an exact rescoring of the k candidate rows from the original head (see the .cpp).
// Returns true if the head was rewritten.
bool apply_two_stage_head(const std::shared_ptr<ov::Model>& model);

}  // namespace ov::frontend::gguf::pass
