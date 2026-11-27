// Experiment (OV_GGUF_HEAD_TWO_STAGE=k): a two-stage output head.
//   coarse = hidden x W4^T          INT4 copy of the head (symmetric, f16 scale per 128 weights), full vocabulary
//   idx    = TopK(coarse, k)        candidate tokens per row
//   exact  = <hidden, W[idx]>       the k candidate rows of the original head, gathered and dotted exactly
//   logits = coarse with the k candidate positions overwritten by their exact values
// The k best candidates carry exact logits, so greedy decoding and top-k sampling are unchanged whenever the true
// top tokens are among the coarse top-k; the other positions keep their (cheaper, approximate) coarse values.
//
// Integration limit: GenAI's apply_gather_before_matmul_transformation finds the MatMul feeding "logits" to slice the
// hidden states to the sampled positions first; the final ScatterElementsUpdate hides it, so under GenAI every prompt
// row would gather k head rows. Use the rewrite on graphs that compute only sampled rows (decode), or apply it after
// that GenAI slicing.

#include "two_stage_head.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "openvino/core/graph_util.hpp"
#include "openvino/core/parallel.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/decompositions/low_precision_dequantize.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/scatter_elements_update.hpp"
#include "openvino/op/topk.hpp"
#include "openvino/op/unsqueeze.hpp"

namespace ov::frontend::gguf::pass {

namespace {
// INT4 g128 copy of a [rows, cols] bf16 / f16 constant as an f32 dequantized subgraph.
std::shared_ptr<ov::Node> int4_g128_copy(const std::shared_ptr<ov::op::v0::Constant>& w) {
    const auto shape = w->get_shape();
    const size_t rows = shape[0], cols = shape[1], gsz = 128, groups = cols / gsz;
    const bool is_bf16 = w->get_element_type() == ov::element::bf16;
    const auto* wb = static_cast<const ov::bfloat16*>(w->get_data_ptr());
    const auto* wh = static_cast<const ov::float16*>(w->get_data_ptr());
    ov::Tensor q(ov::element::i4, {rows, groups, gsz});
    ov::Tensor sc(ov::element::f16, {rows, groups, 1});
    auto* qd = static_cast<uint8_t*>(q.data());
    auto* sd = sc.data<ov::float16>();
    ov::parallel_for(rows, [&](size_t r) {
        auto at = [&](size_t c) {
            return is_bf16 ? static_cast<float>(wb[r * cols + c]) : static_cast<float>(wh[r * cols + c]);
        };
        for (size_t g = 0; g < groups; ++g) {
            const size_t c0 = g * gsz;
            float mx = 0.f;
            for (size_t c = c0; c < c0 + gsz; ++c)
                mx = std::max(mx, std::fabs(at(c)));
            const ov::float16 s16 = ov::float16(mx > 0.f ? mx / 7.f : 1.f);
            const float inv = 1.f / static_cast<float>(s16);
            auto code = [&](size_t c) {
                return static_cast<uint8_t>(static_cast<int>(std::max(-7.f, std::min(7.f, std::nearbyint(at(c) * inv)))) & 0xF);
            };
            for (size_t c = c0; c < c0 + gsz; c += 2)
                qd[(r * cols + c) / 2] = static_cast<uint8_t>(code(c) | (code(c + 1) << 4));
            sd[r * groups + g] = s16;
        }
    });
    auto qn = std::make_shared<ov::op::v0::Constant>(q);
    auto sn = std::make_shared<ov::op::v0::Constant>(sc);
    auto out_shape = ov::op::v0::Constant::create(ov::element::i64,
                                                  ov::Shape{2},
                                                  std::vector<int64_t>{static_cast<int64_t>(rows), static_cast<int64_t>(cols)});
    auto dq = ov::decomposition::low_precision_dequantize(qn->output(0), sn->output(0), {}, out_shape->output(0));
    return std::make_shared<ov::op::v0::Convert>(dq, ov::element::f32);
}
}  // namespace

bool apply_two_stage_head(const std::shared_ptr<ov::Model>& model) {
    const char* env = std::getenv("OV_GGUF_HEAD_TWO_STAGE");
    const int64_t k = env != nullptr ? std::atoll(env) : 0;
    if (k <= 0)
        return false;
    for (const auto& node : model->get_ordered_ops()) {
        auto mm = ov::as_type_ptr<ov::op::v0::MatMul>(node);
        if (!mm || mm->get_transpose_a() || !mm->get_transpose_b())
            continue;
        auto conv = ov::as_type_ptr<ov::op::v0::Convert>(mm->get_input_node_shared_ptr(1));
        if (!conv || conv->get_friendly_name().rfind("output.weight", 0) != 0)
            continue;
        auto w = ov::as_type_ptr<ov::op::v0::Constant>(conv->get_input_node_shared_ptr(0));
        if (!w || w->get_shape().size() != 2 || w->get_shape()[1] % 128 != 0 ||
            (w->get_element_type() != ov::element::bf16 && w->get_element_type() != ov::element::f16)) {
            std::fprintf(stderr, "[two-stage head] output.weight is not a plain bf16/f16 [V, E] constant; skipped%c", 10);
            return false;
        }
        const auto hidden = mm->input_value(0);
        const auto w_hi = mm->input_value(1);  // f32 [V, E]
        auto w_lo = int4_g128_copy(w);
        auto coarse = std::make_shared<ov::op::v0::MatMul>(hidden, w_lo, false, true);
        auto k_node = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {k});
        auto topk = std::make_shared<ov::op::v11::TopK>(coarse,
                                                        k_node,
                                                        -1,
                                                        ov::op::TopKMode::MAX,
                                                        ov::op::TopKSortType::NONE,
                                                        ov::element::i32);
        auto axis0 = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0});
        auto rows = std::make_shared<ov::op::v8::Gather>(w_hi, topk->output(1), axis0);  // [..., k, E]
        auto axis_m2 = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-2});
        auto h_u = std::make_shared<ov::op::v0::Unsqueeze>(hidden, axis_m2);  // [..., 1, E]
        auto prod = std::make_shared<ov::op::v1::Multiply>(h_u, rows);
        auto axis_m1 = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
        auto exact = std::make_shared<ov::op::v1::ReduceSum>(prod, axis_m1, false);  // [..., k]
        auto axis_last = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {-1});
        auto out = std::make_shared<ov::op::v12::ScatterElementsUpdate>(coarse, topk->output(1), exact, axis_last);
        out->set_friendly_name(mm->get_friendly_name());
        ov::copy_runtime_info(mm, {coarse, topk, rows, h_u, prod, exact, out});
        ov::replace_node(mm, out);
        std::fprintf(stderr, "[two-stage head] %s: [%zu x %zu] head, coarse INT4 g128, top-%lld rescored exactly%c",
                     out->get_friendly_name().c_str(), w->get_shape()[0], w->get_shape()[1], static_cast<long long>(k), 10);
        return true;
    }
    std::fprintf(stderr, "[two-stage head] no output.weight MatMul found%c", 10);
    return false;
}

}  // namespace ov::frontend::gguf::pass
