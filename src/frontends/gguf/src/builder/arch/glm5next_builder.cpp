// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// GLM5-Next (GLM-5.3-Flash) decoder. Reference: the public GLM-5.3-Flash architecture (zai-org/GLM-5.3-Flash config):
//   embeddings repeated into hc = 4 residual streams (mHC)
//   per layer:  hc_pre -> RMSNorm -> KDA (linear) or nope MLA with k-pool DSA selection -> hc_post
//               hc_pre -> RMSNorm -> dense SwiGLU (lead layers) or sigmoid MoE + shared expert -> hc_post
//   head:       mean over streams -> RMSNorm -> lm_head
// The NextN (MTP) block is not built. Weight matmuls, norms, the short convs, the delta-rule scan and the FFN
// blocks go through the shared GGML-op translators; the stream mixing, the KDA gate algebra, MLA attention and
// the DSA selection mask are emitted as OpenVINO ops directly.

#include "glm5next_builder.hpp"

#include <cmath>
#include <limits>
#include <cstdlib>

#include "builder/api/metadata_store.hpp"
#include "builder/blocks/common.hpp"
#include "builder/blocks/ffn.hpp"
#include "builder/decoder_config.hpp"
#include "builder/decoder_metadata.hpp"
#include "builder/graph_emitter.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/sparse_attention_indexer.hpp"
#include "openvino/op/sparse_attention.hpp"
#include "openvino/op/qsa_prepare.hpp"
#include "openvino/op/util/op_types.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/greater.hpp"
#include "openvino/op/greater_eq.hpp"
#include "openvino/op/less_eq.hpp"
#include "openvino/op/logical_and.hpp"
#include "openvino/op/logical_or.hpp"
#include "helper_ops/gguf_constant.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/hyper_connection_post.hpp"
#include "openvino/op/hyper_connection_pre.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/one_hot.hpp"
#include "openvino/op/pad.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reduce_max.hpp"
#include "openvino/op/reduce_mean.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/sigmoid.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/softmax.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/tile.hpp"
#include "openvino/op/topk.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"

namespace ov::frontend::gguf {
namespace {

using ov::element::f32;
using ov::element::i32;
using ov::element::i64;
using Out = ov::Output<ov::Node>;
constexpr int64_t D = -1;

Out ci64(const std::vector<int64_t>& v) {
    return ov::op::v0::Constant::create(i64, {v.size()}, v);
}
Out ci64s(int64_t v) {
    return ov::op::v0::Constant::create(i64, {}, {v});
}
Out cf32(float v) {
    return ov::op::v0::Constant::create(f32, {}, {v});
}
Out reshape(const Out& x, const std::vector<int64_t>& shape) {
    return std::make_shared<ov::op::v1::Reshape>(x, ci64(shape), true);
}
Out transpose(const Out& x, const std::vector<int64_t>& order) {
    return std::make_shared<ov::op::v1::Transpose>(x, ci64(order));
}
Out slice_last(const Out& x, int64_t begin, int64_t end) {
    return std::make_shared<ov::op::v8::Slice>(x, ci64({begin}), ci64({end}), ci64({1}), ci64({-1}));
}
Out to_f32(const Out& x) {
    return x.get_element_type() == f32 ? x : Out(std::make_shared<ov::op::v0::Convert>(x, f32));
}

class Glm5NextBuilder : public ModelBuilder {
public:
    Glm5NextBuilder(const BuildContext& context, const DecoderParameters& parameters)
        : m_meta(context.metadata),
          m_arch(context.arch),
          m_options(context.options),
          m_cfg(parameters, context.weights->weights),
          m_emit(context.weights->weights, context.arch, context.weights->translators) {
        m_cfg.configure_graph(m_emit, context.metadata);
        read_hparams();
        // every SwiGLU (routed, shared, dense lead) is clamped; llama.cpp reads one limit per layer
        auto exp = m_meta.get_float_array(m_arch + ".swiglu_clamp_exp");
        auto shexp = m_meta.get_float_array(m_arch + ".swiglu_clamp_shexp");
        if (shexp.empty())
            shexp = exp;
        float limit = 0.0f;
        for (const auto* arr : {&exp, &shexp})
            for (size_t il = 0; il < arr->size() && il < static_cast<size_t>(m_cfg.n_layer); ++il) {
                const auto v = static_cast<float>((*arr)[il]);
                OPENVINO_ASSERT(limit == 0.0f || v == limit,
                                "[GGUF] glm5next: per-layer or per-kind SwiGLU clamp limits are not supported");
                limit = v;
            }
        m_cfg.swiglu_clamp = limit > 1e-6f ? limit : 0.0f;
    }

    std::shared_ptr<GgufGraph> build() override {
        if (option_str("gguf_model_part") == "mtp" || env_flag("GLM5NEXT_MTP"))
            return build_mtp();
        build_inputs();
        m_emit.add_weight("token_embd.weight");
        auto embd = m_emit.add_op("GGML_OP_GET_ROWS", "embd", {"token_embd.weight", "inp_tokens"});
        m_emit.value(embd).get_node_shared_ptr()->get_rt_info()["gguf.token_embedding"] = true;

        // streams h [1, T, hc, E]
        Out h = std::make_shared<ov::op::v0::Tile>(reshape(val(embd), {1, -1, 1, m_cfg.n_embd}), ci64({1, 1, m_hc, 1}));

        for (int il = 0; il < m_cfg.n_layer; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            Mix mix = hc_pre(h, p, "attn");
            auto x = blocks::rms_norm(m_emit, mix.y, p + "attn_norm.weight", p + "attn_norm", m_cfg.rms_eps);
            const auto sub = m_is_mla[il] ? mla(il, x) : kda(il, x);
            h = hc_post(val(sub), h, mix);

            mix = hc_pre(h, p, "ffn");
            x = blocks::rms_norm(m_emit, mix.y, p + "ffn_norm.weight", p + "ffn_norm", m_cfg.rms_eps);
            const auto ffn =
                m_cfg.layer_is_moe(il) ? blocks::moe_ffn(m_emit, m_cfg, p, x) : blocks::dense_ffn(m_emit, m_cfg, p, x);
            h = hc_post(val(ffn), h, mix);
        }

        auto mean = std::make_shared<ov::op::v1::ReduceMean>(h, ci64({2}), false);  // [1, T, E]
        auto cur = reg("hc_head", reshape(mean, {1, 1, -1, m_cfg.n_embd}));
        cur = m_emit.add_op("GGML_OP_GET_ROWS", "hc_head_rows", {cur, "inp_out_ids"});
        cur = blocks::rms_norm(m_emit, cur, "output_norm.weight", "result_norm", m_cfg.rms_eps);
        m_emit.add_weight("output.weight");
        const auto logits = m_emit.add_op("GGML_OP_MUL_MAT", "result_output", {"output.weight", cur});
        // every prism.hadamard weight of the trunk must have been rotated (a silent miss would skew logits); the
        // NextN blocks (blk.n_layer ..) belong to the draft build
        m_emit.validate_hadamard([this](const std::string& name) {
            return !in_nextn_block(name);
        });

        auto graph = m_emit.graph();
        graph->model_output_names.insert(graph->model_output_names.begin(), logits);
        // GLM5NEXT_HIDDEN_OUT=1: also expose the post-norm hidden state, the MTP block's h input
        if (option_bool("gguf_hidden_states_output") || env_flag("GLM5NEXT_HIDDEN_OUT"))
            graph->model_output_names.push_back(cur);
        return graph;
    }

    // NextN (MTP) draft block, as llama.cpp graph_mtp: tokens paired row-wise with the target's post-norm hidden
    // states (input "hidden_states"); eh_proj on [enorm(emb), hnorm(h)], one MLA + DSA layer with its own caches,
    // MoE + shared expert, shared_head_norm, the base LM head. No mHC. Outputs logits and the block's own
    // post-norm hidden state (for chaining drafts).
    std::shared_ptr<GgufGraph> build_mtp() {
        build_inputs();
        const int il = m_cfg.n_layer;  // the first NextN block follows the trunk
        const std::string p = "blk." + std::to_string(il) + ".";
        // mla_latent rotates trunk latents only. A NextN block trained with the rotation (its weights listed as
        // Hadamard sites) would also need its own latent rotated, which this build does not do: refuse it.
        OPENVINO_ASSERT(!m_emit.hadamard_mla_latent() || !m_emit.has_hadamard_weight_with_prefix(p),
                        "[GGUF] glm5next: prism.hadamard.mla_latent with a rotated NextN block is not supported");
        m_emit.add_input("hidden_states", f32, ps({1, 1, D, m_cfg.n_embd}));
        m_emit.add_weight("token_embd.weight");
        auto embd = m_emit.add_op("GGML_OP_GET_ROWS", "embd", {"token_embd.weight", "inp_tokens"});
        // Tag the lookup like the main graph does: adapt_to_genai (EMBEDS_TO_LOGITS) finds the embedding boundary
        // by this tag, and its legacy structural fallback does not recognise every lookup form (u2 packed rows).
        m_emit.value(embd).get_node_shared_ptr()->get_rt_info()["gguf.token_embedding"] = true;
        auto e = blocks::rms_norm(m_emit, embd, p + "nextn.enorm.weight", p + "mtp_enorm", m_cfg.rms_eps);
        auto hn = blocks::rms_norm(m_emit, "hidden_states", p + "nextn.hnorm.weight", p + "mtp_hnorm", m_cfg.rms_eps);
        auto cat = reg(p + "mtp_cat", std::make_shared<ov::op::v0::Concat>(ov::OutputVector{val(e), val(hn)}, -1));
        const auto cur0 = mm(p + "nextn.eh_proj.weight", cat, p + "mtp_eh_proj");
        auto x = blocks::rms_norm(m_emit, cur0, p + "attn_norm.weight", p + "attn_norm", m_cfg.rms_eps);
        // The attention output comes back as [1, 1, T, D]; the eh_proj residual keeps the inputs' layout, [T, 1, 1, D]
        // after SDPAToPagedAttention. Take the residual's live shape, or the Add broadcasts to [T, 1, T, D] when paged.
        const auto sub = reg(p + "mtp_attn_out",
                             std::make_shared<ov::op::v1::Reshape>(val(mla(il, x)),
                                                                   std::make_shared<ov::op::v3::ShapeOf>(val(cur0), ov::element::i64),
                                                                   false));
        auto ffn_inp = m_emit.add_op("GGML_OP_ADD", p + "mtp_ffn_inp", {sub, cur0});
        x = blocks::rms_norm(m_emit, ffn_inp, p + "ffn_norm.weight", p + "ffn_norm", m_cfg.rms_eps);
        const auto ffn = blocks::moe_ffn(m_emit, m_cfg, p, x);
        auto out = m_emit.add_op("GGML_OP_ADD", p + "mtp_post_ffn", {ffn, ffn_inp});
        out = m_emit.add_op("GGML_OP_GET_ROWS", p + "mtp_rows", {out, "inp_out_ids"});
        const std::string head_norm = m_emit.has_weight(p + "nextn.shared_head_norm.weight") ? p + "nextn.shared_head_norm.weight"
                                                                                              : std::string("output_norm.weight");
        // GenAI's MTP contract: the draft model outputs last_hidden_state and GenAI grafts the target's lm_head onto
        // it. GLM5NEXT_MTP_HEAD=1 keeps the draft's own head (logits first) for checks against llama.cpp.
        auto hnext = blocks::rms_norm(m_emit, out, head_norm, "last_hidden_state", m_cfg.rms_eps);
        auto graph = m_emit.graph();
        if (option_bool("gguf_mtp_lm_head") || env_flag("GLM5NEXT_MTP_HEAD")) {
            m_emit.add_weight("output.weight");
            const auto logits = m_emit.add_op("GGML_OP_MUL_MAT", "result_output", {"output.weight", hnext});
            graph->model_output_names.insert(graph->model_output_names.begin(), logits);
        }
        graph->model_output_names.push_back(hnext);
        return graph;
    }

    // Load-time options (FrontEnd::load(path, ov::AnyMap)): gguf_model_part = "mtp" builds the NextN draft model,
    // gguf_hidden_states_output adds the target's post-norm hidden state output, gguf_mtp_lm_head keeps the draft's
    // own head. Per load, so one process can build the target and its draft from the same file; the GLM5NEXT_*
    // env flags remain a process-wide fallback.
    std::string option_str(const std::string& key) const {
        const auto it = m_options.find(key);
        return it == m_options.end() ? std::string{} : it->second.as<std::string>();
    }
    bool option_bool(const std::string& key) const {
        const auto it = m_options.find(key);
        if (it == m_options.end())
            return false;
        if (it->second.is<bool>())
            return it->second.as<bool>();
        const auto v = it->second.as<std::string>();
        return v == "1" || v == "true" || v == "YES" || v == "yes";
    }

    // Default-on switches: on unless the variable is set to "0" (OV_GGUF_HC_PRE_FUSED / _POST_FUSED, measured on
    // the B390 real 45-layer model at -1.67 ms/token together).
    static bool env_off(const char* name) {
        const char* v = std::getenv(name);
        return v != nullptr && std::string(v) == "0";
    }

    static bool env_flag(const char* name) {
        const char* v = std::getenv(name);
        return v != nullptr && *v != '\0' && std::string(v) != "0";
    }

private:
    struct Mix {
        std::string y;  // [1, 1, T, E] pre-weighted sum of the streams
        Out post;       // [1, T, hc, 1]
        Out comb;       // [1, T, hc(dst), hc(src)]
        Out post_v;     // [1, T, hc]
        Out comb_sd;    // [1, T, hc(src), hc(dst)], HyperConnectionPost's layout
    };

    void read_hparams() {
        const auto key = [&](const std::string& k) {
            return m_arch + "." + k;
        };
        const auto get_int = [&](const std::string& k) {
            const auto v = m_meta.get_int(key(k));
            OPENVINO_ASSERT(v, "[GGUF] glm5next: missing ", key(k));
            return static_cast<int64_t>(*v);
        };
        const auto get_float = [&](const std::string& k, float dflt) {
            const auto v = m_meta.get_float(key(k));
            return v ? static_cast<float>(*v) : dflt;
        };
        m_hc = get_int("hyper_connection.count");
        OPENVINO_ASSERT(m_hc == 4, "[GGUF] glm5next: mHC with hc != 4 is not supported");
        m_sk_iters = get_int("hyper_connection.sinkhorn_iterations");
        m_hc_eps = get_float("hyper_connection.epsilon", 1e-6f);
        m_n_head = get_int("attention.head_count");
        m_kda_hd = get_int("kda.head_dim");
        m_kda_lb = get_float("kda.gate_lower_bound", -std::numeric_limits<float>::infinity());
        m_d_conv = get_int("ssm.conv_kernel");
        m_q_lora = get_int("attention.q_lora_rank");
        m_kv_lora = get_int("attention.kv_lora_rank");
        m_hd_mla = get_int("attention.key_length_mla");
        m_hd_v_mla = get_int("attention.value_length_mla");
        m_idx_h = get_int("attention.indexer.head_count");
        m_idx_d = get_int("attention.indexer.key_length");
        m_idx_topk = get_int("attention.indexer.top_k");
        m_kpool = get_int("attention.indexer.kpool");
        if (const auto t = m_meta.get_bool(key("attention.indexer.kpool_select_tail")))
            m_tail = *t;
        m_ln_eps = get_float("attention.layer_norm_epsilon", 1e-6f);
        // per-layer attention kind: head_count_kv == 0 marks a KDA layer
        const auto kv = m_meta.get_int_array(key("attention.head_count_kv"));
        m_is_mla.resize(m_cfg.n_layer);
        for (int il = 0; il < m_cfg.n_layer; ++il)
            m_is_mla[il] = static_cast<size_t>(il) < kv.size() ? kv[il] != 0 : true;
    }

    // x -> x D H D per Hadamard block on the last axis (L = latent width), with the GGUF's sign vector for width L.
    // R is symmetric and self-inverse, so the cached latent c R pairs with the rotated k_b / v_b (R W) exactly:
    // (q W_kb^T R)(c R)^T = q W_kb^T c^T and (attn c R)(R W_vb) = attn c W_vb.
    std::string rotate_latent(const std::string& lat, int64_t L, const std::string& name) {
        const int64_t b = m_emit.hadamard_block();
        const auto signs = m_emit.hadamard_signs(L);
        OPENVINO_ASSERT(b > 0 && L % b == 0 && signs && static_cast<int64_t>(signs.get_size()) == L,
                        "[GGUF] glm5next mla_latent: need Hadamard signs for the latent width ", L);
        std::vector<float> h(static_cast<size_t>(b * b));
        const float s = 1.f / std::sqrt(static_cast<float>(b));
        for (int64_t r = 0; r < b; ++r)
            for (int64_t c = 0; c < b; ++c)
            {
                int parity = 0;  // parity of popcount(r & c), portable (no __builtin_popcountll on MSVC)
                for (uint64_t v = static_cast<uint64_t>(r & c); v; v &= v - 1)
                    parity ^= 1;
                h[r * b + c] = parity ? -s : s;
            }
        auto x = val(lat);
        auto sg = std::make_shared<ov::op::v1::ConvertLike>(std::make_shared<ov::op::v0::Constant>(signs), x);
        auto shape = std::make_shared<ov::op::v3::ShapeOf>(x, ov::element::i64);
        Out y = std::make_shared<ov::op::v1::Multiply>(x, sg);
        y = std::make_shared<ov::op::v1::Reshape>(
            y, ov::op::v0::Constant::create(ov::element::i64, {2}, std::vector<int64_t>{-1, b}), false);
        auto hm = std::make_shared<ov::op::v1::ConvertLike>(
            ov::op::v0::Constant::create(ov::element::f32, {static_cast<size_t>(b), static_cast<size_t>(b)}, h), x);
        y = std::make_shared<ov::op::v0::MatMul>(y, hm, false, false);
        y = std::make_shared<ov::op::v1::Reshape>(y, shape, false);
        y = std::make_shared<ov::op::v1::Multiply>(y, sg);
        return reg(name, y);
    }

    bool in_nextn_block(const std::string& name) const {
        if (name.compare(0, 4, "blk.") != 0)
            return false;
        const auto dot = name.find('.', 4);
        return dot != std::string::npos && std::stoi(name.substr(4, dot - 4)) >= m_cfg.n_layer;
    }

    // Per-head matmul out[h] = act[h] W[h]^T (act [H, T, K], W [H, rows, K]) as ONE MUL_MAT_ID with every head
    // selected for every token (heads as "experts", GatherMatmul's per-slot [K, T, cols] layout in and out), so a
    // compressed per-head weight (the MLA k_b / v_b) runs in the compressed expert kernel instead of being expanded
    // for a batched MatMul. OV_GGUF_MLA_HEAD_GATHER=1 does this for compressed weights only; =all for any storage.
    Out head_gemm(const std::string& w, const Out& act, int64_t H, int64_t rows, int64_t cols, const std::string& name) {
        const char* f = std::getenv("OV_GGUF_MLA_HEAD_GATHER");
        const std::string mode = f ? f : "";
        bool use = mode == "all";
        if (mode == "1") {
            m_emit.add_weight(w);
            auto node = m_emit.value(w).get_node_shared_ptr();
            if (ov::is_type<ov::op::v0::Convert>(node))
                node = node->input_value(0).get_node_shared_ptr();
            if (auto gc = ov::as_type_ptr<GGUFConstant>(node)) {
                const auto t = gc->qtype();
                use = !(t == GGUF_TYPE_F32 || t == GGUF_TYPE_F16 || t == GGUF_TYPE_BF16);
            }
        }
        if (!use)
            return std::make_shared<ov::op::v0::MatMul>(act, reshape(weight(w), {H, rows, cols}), false, true);
        m_emit.add_weight(w);
        // ids [T, H] = 0..H-1 on every row
        auto tdim = std::make_shared<ov::op::v8::Gather>(std::make_shared<ov::op::v3::ShapeOf>(act, ov::element::i64),
                                                         ov::op::v0::Constant::create(ov::element::i64, {1}, {1}),
                                                         ov::op::v0::Constant::create(ov::element::i64, {}, {0}));
        std::vector<int32_t> hv(static_cast<size_t>(H));
        for (int64_t i = 0; i < H; ++i)
            hv[static_cast<size_t>(i)] = static_cast<int32_t>(i);
        auto heads = ov::op::v0::Constant::create(ov::element::i32, {static_cast<size_t>(H)}, hv);
        auto ids = std::make_shared<ov::op::v3::Broadcast>(
            heads,
            std::make_shared<ov::op::v0::Concat>(
                ov::OutputVector{tdim, ov::op::v0::Constant::create(ov::element::i64, {1}, {H})}, 0));
        reg(name + "_act", act);
        reg(name + "_ids", reshape(ids, {1, 1, -1, H}));
        auto out = m_emit.add_op("GGML_OP_MUL_MAT_ID",
                                 name,
                                 {w, name + "_act", name + "_ids"},
                                 0,
                                 {{"moe_kt_in", true}, {"moe_kt_out", true}});
        return val(out);  // [H, T, rows]
    }

    std::string reg(const std::string& name, const Out& v) {
        OPENVINO_ASSERT(!m_emit.graph()->values->count(name), "[GGUF] glm5next: duplicate value ", name);
        (*m_emit.graph()->values)[name] = v;
        return name;
    }
    Out val(const std::string& name) {
        return m_emit.value(name);
    }
    Out weight(const std::string& name) {
        m_emit.add_weight(name);
        return to_f32(m_emit.value(name));
    }
    std::string mm(const std::string& w, const std::string& x, const std::string& name) {
        m_emit.add_weight(w);
        return m_emit.add_op("GGML_OP_MUL_MAT", name, {w, x});
    }

    // Several small projections of the same input. With OV_GGUF_FUSE_SMALL_PROJ=1, and when every weight is a plain
    // float constant of one element type (no Hadamard site, no compressed format) with the same K, they become ONE
    // MatMul over the row-concatenated weights + one VariadicSplit on the last axis: at decode (all outer dims 1)
    // the split can be a buffer view, so the group costs one launch instead of one per projection. Each output is
    // registered under its name either way, so callers read it with val(name).
    void mm_group(const std::vector<std::string>& ws, const std::string& x, const std::vector<std::string>& names) {
        OPENVINO_ASSERT(ws.size() == names.size(), "[GGUF] glm5next mm_group: weights/names size mismatch");
        auto plain = [&](const std::string& w) -> Out {
            m_emit.add_weight(w);
            Out v = m_emit.value(w);
            auto node = v.get_node_shared_ptr();
            if (ov::is_type<ov::op::v0::Convert>(node))
                v = node->input_value(0);
            // weights are lazy GGUFConstant nodes until materialization; only plain float storage is fused
            if (auto gc = ov::as_type_ptr<GGUFConstant>(v.get_node_shared_ptr())) {
                const auto t = gc->qtype();
                return (t == GGUF_TYPE_F32 || t == GGUF_TYPE_F16 || t == GGUF_TYPE_BF16) ? v : Out{};
            }
            if (!ov::is_type<ov::op::v0::Constant>(v.get_node_shared_ptr()) || !v.get_element_type().is_real())
                return {};
            return v;
        };
        bool fuse = env_flag("OV_GGUF_FUSE_SMALL_PROJ");
        std::vector<Out> wv;
        for (size_t i = 0; fuse && i < ws.size(); ++i) {
            if (m_emit.is_hadamard_weight(ws[i])) {
                fuse = false;
                break;
            }
            auto v = plain(ws[i]);
            const auto& ps = v.get_node() ? v.get_partial_shape() : ov::PartialShape::dynamic();
            if (!v.get_node() || ps.rank().get_length() != 2 || ps[0].is_dynamic() || ps[1].is_dynamic() ||
                (!wv.empty() && (v.get_element_type() != wv[0].get_element_type() ||
                                 ps[1] != wv[0].get_partial_shape()[1]))) {
                fuse = false;
                break;
            }
            wv.push_back(v);
        }
        if (!fuse) {
            for (size_t i = 0; i < ws.size(); ++i)
                mm(ws[i], x, names[i]);
            return;
        }
        // Fuse only the members whose output width equals the group's widest (G >= 2 of them): reshape the joint
        // output to [..., T, G, W] and split on the G axis, which the GPU plugin can keep as buffer views (a
        // last-axis split would need padded views most consumers can't read). Narrower members stay separate.
        int64_t W = 0;
        for (const auto& v : wv)
            W = std::max<int64_t>(W, v.get_partial_shape()[0].get_length());
        std::vector<size_t> grp, rest;
        for (size_t i = 0; i < wv.size(); ++i)
            (wv[i].get_partial_shape()[0].get_length() == W ? grp : rest).push_back(i);
        if (grp.size() < 2) {
            for (size_t i = 0; i < ws.size(); ++i)
                mm(ws[i], x, names[i]);
            return;
        }
        for (size_t i : rest)
            mm(ws[i], x, names[i]);
        ov::OutputVector parts;
        for (size_t i : grp)
            parts.push_back(wv[i]);
        const int64_t G = static_cast<int64_t>(grp.size());
        Out cat = to_f32(std::make_shared<ov::op::v0::Concat>(parts, 0));       // [G * W, K]
        Out y = std::make_shared<ov::op::v0::MatMul>(val(x), cat, false, true);  // [..., G * W]
        // [..., G * W] -> [..., G, W]: keep the leading dims, split the last
        auto shp = std::make_shared<ov::op::v3::ShapeOf>(y, ov::element::i64);
        auto lead = std::make_shared<ov::op::v8::Slice>(shp,
                                                        ov::op::v0::Constant::create(ov::element::i64, {1}, {0}),
                                                        ov::op::v0::Constant::create(ov::element::i64, {1}, {-1}),
                                                        ov::op::v0::Constant::create(ov::element::i64, {1}, {1}));
        auto gw = std::make_shared<ov::op::v0::Concat>(
            ov::OutputVector{lead, ov::op::v0::Constant::create(ov::element::i64, {2}, std::vector<int64_t>{G, W})}, 0);
        auto y3 = std::make_shared<ov::op::v1::Reshape>(y, gw, false);
        auto split = std::make_shared<ov::op::v1::Split>(y3, ov::op::v0::Constant::create(ov::element::i64, {}, {-2}), G);
        for (size_t j = 0; j < grp.size(); ++j)
            reg(names[grp[j]], std::make_shared<ov::op::v0::Squeeze>(split->output(j),
                                                                      ov::op::v0::Constant::create(ov::element::i64, {1}, {-2})));
    }

    void build_inputs() {
        m_emit.add_input("inp_tokens", i32, ps({1, 1, 1, D}));
        m_emit.add_input("inp_pos", i32, ps({1, 1, 1, D}));
        m_emit.add_input("inp_out_ids", i32, ps({1, 1, 1, D}));
        m_emit.add_input("self_kq_mask", f32, ps({1, 1, D, D}));
        m_emit.add_input("inp_kv_idx", i32, ps({1, 1, 1, D}));
        auto p = std::make_shared<ov::op::v0::Parameter>(i64, ps({1}));
        p->set_friendly_name("token_len_per_seq");
        p->output(0).set_names({"token_len_per_seq"});
        m_emit.add_extra_input_node("token_len_per_seq", p);
    }

    // ---- mHC ------------------------------------------------------------------------------------------------
    Mix hc_pre(const Out& h, const std::string& p, const std::string& kind) {
        const auto tag = p + "hc_" + kind;
        // OV_GGUF_HC_PRE_FUSED=1: the whole pre side (RMS, hc_fn projection, mix, pre-weighted sum) as one
        // HyperConnectionPre op, so a plugin can run each mHC site as one launch instead of 7-9 tiny ones.
        if (!env_off("OV_GGUF_HC_PRE_FUSED")) {
            const int64_t M = (2 + m_hc) * m_hc;
            auto op = std::make_shared<ov::op::internal::HyperConnectionPre>(
                h,
                weight(p + "hc_" + kind + "_fn.weight"),
                reshape(weight(p + "hc_" + kind + "_scale.weight"), {3}),
                reshape(weight(p + "hc_" + kind + "_base.weight"), {M}),
                m_hc,
                m_sk_iters,
                m_hc_eps,
                m_cfg.rms_eps);
            Mix mix;
            mix.y = reg(tag + "_pre", reshape(op->output(0), {1, 1, -1, m_cfg.n_embd}));
            mix.post = reshape(op->output(1), {1, -1, m_hc, 1});
            mix.post_v = reshape(op->output(1), {1, -1, m_hc});
            mix.comb_sd = op->output(2);
            // comb [src][dst] -> [dst][src] for the post MatMul over src
            mix.comb = transpose(op->output(2), {0, 1, 3, 2});
            return mix;
        }
        auto flat = reg(tag + "_flat", reshape(h, {1, 1, -1, m_hc * m_cfg.n_embd}));
        flat = m_emit.add_op("GGML_OP_RMS_NORM", tag + "_flat_norm", {flat}, 0, {{"eps", m_cfg.rms_eps}});
        const auto mixes = mm(p + "hc_" + kind + "_fn.weight", flat, tag + "_mixes");  // [1, 1, T, (2+hc)*hc]
        reg(tag + "_scale", reshape(weight(p + "hc_" + kind + "_scale.weight"), {3}));
        reg(tag + "_base", reshape(weight(p + "hc_" + kind + "_base.weight"), {(2 + m_hc) * m_hc}));
        const auto coef = m_emit.add_op("GGML_OP_HC_MIX",
                                        tag + "_coef",
                                        {mixes, tag + "_scale", tag + "_base"},
                                        0,
                                        {{"n_streams", static_cast<int>(m_hc)},
                                         {"sinkhorn_iterations", static_cast<int>(m_sk_iters)},
                                         {"eps", m_hc_eps}});
        const auto c = reshape(val(coef), {1, -1, (2 + m_hc) * m_hc});  // [1, T, 24]
        auto pre = reshape(slice_last(c, 0, m_hc), {1, -1, m_hc, 1});
        Mix mix;
        mix.post = reshape(slice_last(c, m_hc, 2 * m_hc), {1, -1, m_hc, 1});
        mix.post_v = reshape(slice_last(c, m_hc, 2 * m_hc), {1, -1, m_hc});
        mix.comb_sd = reshape(slice_last(c, 2 * m_hc, (2 + m_hc) * m_hc), {1, -1, m_hc, m_hc});
        // comb is [src][dst]; transpose to [dst][src] so the post mix is a plain MatMul over src.
        mix.comb = transpose(reshape(slice_last(c, 2 * m_hc, (2 + m_hc) * m_hc), {1, -1, m_hc, m_hc}), {0, 1, 3, 2});
        auto y = std::make_shared<ov::op::v1::ReduceSum>(std::make_shared<ov::op::v1::Multiply>(h, pre), ci64({2}), false);
        mix.y = reg(tag + "_pre", reshape(y, {1, 1, -1, m_cfg.n_embd}));
        return mix;
    }

    // out[dst] = y * post[dst] + sum_src comb[src][dst] * h[src]
    Out hc_post(const Out& y, const Out& h, const Mix& mix) {
        // OV_GGUF_HC_POST_FUSED=1: the post side as one HyperConnectionPost op (out[d] = y post[d] +
        // sum_s comb[s][d] h[s]) instead of MatMul + Multiply + Add per site
        if (!env_off("OV_GGUF_HC_POST_FUSED"))
            return std::make_shared<ov::op::internal::HyperConnectionPost>(reshape(y, {1, -1, m_cfg.n_embd}),
                                                                           h,
                                                                           mix.post_v,
                                                                           mix.comb_sd);
        auto y4 = reshape(y, {1, -1, 1, m_cfg.n_embd});
        auto mixed = std::make_shared<ov::op::v0::MatMul>(mix.comb, h);  // [1, T, dst, E]
        return std::make_shared<ov::op::v1::Add>(std::make_shared<ov::op::v1::Multiply>(y4, mix.post), mixed);
    }

    // ---- KDA (Kimi Delta Attention) ---------------------------------------------------------------------------
    std::string kda(int il, const std::string& x) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const int64_t H = m_n_head, Dh = m_kda_hd, d_inner = H * Dh, K = m_d_conv;
        auto& graph = *m_emit.graph();

        auto conv = [&](const std::string& c) {
            const auto lin = mm(p + "attn_" + c + ".weight", x, p + "kda_" + c);
            const std::string cs = "conv_state_" + c + "_l" + std::to_string(il);
            m_emit.add_input(cs, f32, ps({1, 1, d_inner, K - 1}));
            auto t = m_emit.add_op("GGML_OP_TRANSPOSE", p + "kda_" + c + "_t", {lin});
            auto window = m_emit.add_op("GGML_OP_CONCAT", p + "kda_" + c + "_window", {cs, t}, 0, {{"concat_axis", int{0}}});
            auto cs_out = m_emit.add_op("GGML_OP_VIEW",
                                        cs + "_out",
                                        {window},
                                        3,
                                        {{"view_slice", std::vector<int64_t>{3, -(K - 1), K - 1}}});
            graph.model_output_names.push_back(cs_out);
            graph.recurrent_states.emplace_back(cs, cs_out);
            // conv weight [d_inner, 1, K] -> [d_inner, K]
            const auto cw = reg(p + "ssm_conv1d_" + c + "_2d", reshape(weight(p + "ssm_conv1d_" + c + ".weight"), {d_inner, K}));
            auto out = m_emit.add_op("GGML_OP_SSM_CONV",
                                     p + "kda_" + c + "_conv",
                                     {window, cw},
                                     0,
                                     {{"batch_major", true}, {"fuse_silu", true}});
            return m_emit.add_op("GGML_OP_RESHAPE",
                                 p + "kda_" + c + "_heads",
                                 {out},
                                 6,
                                 {{"reshape_target", std::vector<int64_t>{0, -1, H, Dh}}, {"special_zero", true}});
        };
        const auto q = conv("q");
        const auto k = conv("k");
        const auto v = conv("v");

        // f_a, g_a and beta read the same x: one launch with OV_GGUF_FUSE_SMALL_PROJ
        mm_group({p + "ssm_f_a.weight", p + "ssm_g_a.weight", p + "ssm_beta.weight"},
                 x,
                 {p + "kda_f_a", p + "kda_g_a", p + "kda_beta_lin"});
        // decay gate: g = lb * sigmoid(-(f_b f_a x + dt_bias) * A), per key dimension; ssm_a holds -exp(A_log)
        auto f = val(mm(p + "ssm_f_b.weight", p + "kda_f_a", p + "kda_f_b"));
        Out g1 = std::make_shared<ov::op::v1::Add>(f, reshape(weight(p + "ssm_dt.bias"), {d_inner}));
        g1 = std::make_shared<ov::op::v1::Multiply>(reshape(g1, {1, -1, H, Dh}), reshape(weight(p + "ssm_a"), {1, 1, H, 1}));
        Out g;
        if (std::isfinite(m_kda_lb)) {
            g = std::make_shared<ov::op::v1::Multiply>(
                std::make_shared<ov::op::v0::Sigmoid>(std::make_shared<ov::op::v1::Multiply>(g1, cf32(-1.0f))),
                cf32(m_kda_lb));
        } else {
            OPENVINO_THROW("[GGUF] glm5next: KDA without a gate lower bound is not supported");
        }
        const auto gate = reg(p + "kda_gate", g);

        std::string beta = p + "kda_beta_lin";
        beta = m_emit.add_op("GGML_UNARY_OP_SIGMOID", p + "kda_beta_sig", {beta});
        beta = m_emit.add_op("GGML_OP_RESHAPE",
                             p + "kda_beta",
                             {beta},
                             6,
                             {{"reshape_target", std::vector<int64_t>{0, -1, H, 1}}, {"special_zero", true}});

        const std::string ss = "ssm_state_l" + std::to_string(il);
        m_emit.add_input(ss, f32, ps({1, H, Dh, Dh}));
        const auto new_state = ss + "_out";
        auto attn = m_emit.add_op("GGML_OP_GATED_DELTA_NET",
                                  p + "kda_scan",
                                  {q, k, v, gate, beta, ss},
                                  0,
                                  {{"gdn_state_slots", int64_t{1}},
                                   {"fuse_qk_l2norm", true},
                                   {"qk_l2_norm_eps", 1e-6f},
                                   {"split_outputs", true}},
                                  {new_state});
        graph.model_output_names.push_back(new_state);
        graph.recurrent_states.emplace_back(ss, new_state);

        // RMSNorm(o) * sigmoid(g_b g_a x), per head
        auto normed = blocks::rms_norm(m_emit, attn, p + "ssm_norm.weight", p + "kda_normed", m_cfg.rms_eps);
        auto g2 = val(mm(p + "ssm_g_b.weight", p + "kda_g_a", p + "kda_g_b"));
        // The gate takes the scan output's live shape: [1, T, H, Dh] stateful, [T, 1, H, Dh] after
        // SDPAToPagedAttention (PagedGatedDeltaNet). Pinning [1, -1, H, Dh] broadcasts to [T, T, H, Dh] when paged.
        const auto o = val(normed);
        auto g_shaped = std::make_shared<ov::op::v1::Reshape>(g2, std::make_shared<ov::op::v3::ShapeOf>(o, ov::element::i64), false);
        auto gated = std::make_shared<ov::op::v1::Multiply>(o, std::make_shared<ov::op::v0::Sigmoid>(g_shaped));
        const auto merged = reg(p + "kda_gated", reshape(gated, {1, 1, -1, d_inner}));
        return mm(p + "attn_output.weight", merged, p + "kda_out");
    }

    // ---- nope MLA + k-pool DSA --------------------------------------------------------------------------------
    // Rows write into a per-layer cache Parameter through SET_ROWS, the KV-cache pattern MakeStateful turns
    // into a growing state. Returns the whole cache as [Tc, width].
    // The same cache in the [1, heads = 1, Tc, width] layout SparseAttention takes: MakeStateful grows it along
    // axis 2 with Concat(past, current), the form PagedSparseAttentionFusion matches.
    // rows_b1t: this call's rows as [B, 1, T, width] (B = 1 except after SDPAToPagedAttention, where B = tokens).
    Out cache_rows_bhsd(int il, const std::string& kind, const Out& rows_b1t, int64_t width) {
        const std::string c = "cache_" + kind + "_l" + std::to_string(il);
        m_emit.add_input(c, f32, ps({1, 1, D, width}));
        const auto r = reg(c + "_rows", rows_b1t);
        auto written = m_emit.add_op("GGML_OP_SET_ROWS", c + "_w", {r, "inp_kv_idx", c});
        m_emit.graph()->model_output_names.push_back(written);
        return val(written);
    }

    Out cache_rows(int il, const std::string& kind, const std::string& rows, int64_t width) {
        const std::string c = "cache_" + kind + "_l" + std::to_string(il);
        m_emit.add_input(c, f32, ps({1, D, 1, width}));
        auto r = m_emit.add_op("GGML_OP_RESHAPE",
                               c + "_rows",
                               {rows},
                               6,
                               {{"reshape_target", std::vector<int64_t>{1, -1, 1, width}}, {"special_zero", false}});
        auto written = m_emit.add_op("GGML_OP_SET_ROWS", c + "_w", {r, "inp_kv_idx", c});
        m_emit.graph()->model_output_names.push_back(written);
        return reshape(val(written), {-1, width});
    }


    // MLA + k-pool DSA through the public sparse-attention ops: QSAPrepare(softmax_gate) builds the pooled block
    // keys and carries them (and the incomplete block's rows) as recurrent state, SparseAttentionIndexer picks the
    // top blocks, SparseAttention attends to them plus the incomplete tail over the latent cache (k = v = latent).
    // CB conversion turns these into PagedQSAIndexer + PagedSparseAttention (FuseQSAIndexer,
    // PagedSparseAttentionFusion).
    // (B, T) of this call, from the positions: [1, 1, 1, T] as built, [B, 1, 1, T] after adapt_to_genai, and
    // [tokens, 1, 1, 1] after SDPAToPagedAttention. The builder's activations fold B * T into one row axis; the
    // attention ops need B and T apart so that the paged fusions see tokens on the batch axis.
    Out batch_tokens() {
        auto s = std::make_shared<ov::op::v3::ShapeOf>(val("inp_pos"), ov::element::i64);
        return std::make_shared<ov::op::v8::Gather>(s, ci64({0, 3}), ci64({0}));
    }
    // rows [.., B * T, w...] -> [B, T, tail...] (or [B, tail0, T, tail1...] with t_second)
    Out to_bt(const Out& rows, const std::vector<int64_t>& tail, bool t_second = false) {
        auto bt = batch_tokens();
        auto b = std::make_shared<ov::op::v8::Gather>(bt, ci64({0}), ci64({0}));
        auto t = std::make_shared<ov::op::v8::Gather>(bt, ci64({1}), ci64({0}));
        ov::OutputVector parts{b};
        if (t_second) {
            parts.push_back(ci64({tail[0]}));
            parts.push_back(t);
            for (size_t i = 1; i < tail.size(); i++) parts.push_back(ci64({tail[i]}));
        } else {
            parts.push_back(t);
            for (auto d : tail) parts.push_back(ci64({d}));
        }
        return std::make_shared<ov::op::v1::Reshape>(rows, std::make_shared<ov::op::v0::Concat>(parts, 0), false);
    }

    // [H, B*T, L] -> [H, B, T, L]
    Out to_bt_heads(const Out& x, int64_t H, int64_t L) {
        auto bt = batch_tokens();
        return std::make_shared<ov::op::v1::Reshape>(
            x, std::make_shared<ov::op::v0::Concat>(ov::OutputVector{ci64({H}), bt, ci64({L})}, 0), false);
    }

    std::string mla_public_dsa(int il, const std::string& x, const std::string& qr, const Out& q_abs, const Out& C) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const int64_t H = m_n_head, Dh = m_hd_mla, Dv = m_hd_v_mla, L = m_kv_lora;
        const int64_t R = m_kpool, Di = m_idx_d, Hi = m_idx_h;
        auto& graph = *m_emit.graph();

        auto iq = to_bt(val(mm(p + "indexer.attn_q_b.weight", qr, p + "indexer_q")), {Hi, Di});  // [B, T, Hi, Di]
        auto q_idx = transpose(iq, {0, 2, 1, 3});  // [B, Hi, T, Di]
        mm_group({p + "indexer.attn_k.weight", p + "indexer_compressor_gate.weight", p + "indexer.proj.weight"},
                 x,
                 {p + "indexer_k_lin", p + "indexer_gate", p + "indexer_w"});
        auto ik = m_emit.add_op("GGML_OP_NORM", p + "indexer_k_ln", {p + "indexer_k_lin"}, 0,
                                {{"eps", m_ln_eps}});
        Out ikn = std::make_shared<ov::op::v1::Add>(
            std::make_shared<ov::op::v1::Multiply>(val(ik), reshape(weight(p + "indexer.k_norm.weight"), {Di})),
            reshape(weight(p + "indexer.k_norm.bias"), {Di}));
        auto ig = val(p + "indexer_gate");
        auto raw = to_bt(std::make_shared<ov::op::v0::Concat>(ov::OutputVector{ikn, ig}, -1), {2 * Di});  // [B, T, 2Di]
        auto wts = to_bt(std::make_shared<ov::op::v1::Multiply>(val(p + "indexer_w"),
                                                                cf32(1.0f / std::sqrt(static_cast<float>(Di * Hi)))),
                         {Hi});  // [B, T, Hi]
        // key_length: tokens in the cache after this call = max position + 1
        auto pos = std::make_shared<ov::op::v0::Convert>(reshape(val("inp_pos"), {-1}), i32);
        auto key_length = std::make_shared<ov::op::v1::Add>(std::make_shared<ov::op::v1::ReduceMax>(pos, ci64({0}), true),
                                                            ov::op::v0::Constant::create(i32, {1}, {1}));
        const std::string sb = "idx_blocks_l" + std::to_string(il), si = "idx_incomplete_l" + std::to_string(il);
        m_emit.add_input(sb, f32, ps({1, D, Di}));
        m_emit.add_input(si, f32, ps({1, R - 1, 2 * Di}));
        auto empty3 = ov::op::v0::Constant::create(f32, {1, 0, 0}, std::vector<float>{});
        auto empty1 = ov::op::v0::Constant::create(f32, {0}, std::vector<float>{});
        auto empty_rope = ov::op::v0::Constant::create(f32, {1, 0}, std::vector<float>{});
        // GGUF ape is ne [Di, R], i.e. an OV [R, Di] tensor; QSAPrepare takes pool_bias [Di, R]
        auto bias = transpose(reshape(weight(p + "indexer_compressor_ape.weight"), {R, Di}), {1, 0});
        auto prep = std::make_shared<ov::op::v17::QSAPrepare>(
            ov::OutputVector{raw, val(sb), key_length, empty3, empty3, empty1, val(si), empty_rope, bias},
            R, 1e-6f, "softmax_gate");
        reg(sb + "_out", prep->output(0));
        reg(si + "_out", prep->output(1));
        for (const auto& st : {sb, si}) {
            graph.model_output_names.push_back(st + "_out");
            graph.recurrent_states.emplace_back(st, st + "_out");
        }

        auto sai = std::make_shared<ov::op::v17::SparseAttentionIndexer>(ov::OutputVector{q_idx, prep->output(0), key_length, wts},
                                                                         R, m_idx_topk, 1);
        // q_abs [H, B*T, L] -> [B, H, T, L]
        auto q4 = transpose(to_bt_heads(q_abs, H, L), {1, 0, 2, 3});
        const auto& kv = C;  // [B, 1, Tc, L], k = v = latent
        auto scale = cf32(1.0f / std::sqrt(static_cast<float>(Dh)));
        auto att = std::make_shared<ov::op::v17::SparseAttention>(
            ov::OutputVector{q4, kv, kv, sai->output(0), sai->output(1), key_length, reshape(scale, {1})}, R, 1, true);
        auto o_lat = reshape(transpose(att, {1, 0, 2, 3}), {H, -1, L});  // [B, H, T, L] -> [H, B*T, L]
        auto o = head_gemm(p + "attn_v_b.weight", o_lat, H, Dv, L, p + "mla_vb");  // [H, T, Dv]
        const auto merged = reg(p + "kqv_out", reshape(transpose(o, {1, 0, 2}), {1, 1, -1, H * Dv}));
        return mm(p + "attn_output.weight", merged, p + "attn_out");
    }

    std::string mla(int il, const std::string& x) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const int64_t H = m_n_head, Dh = m_hd_mla, Dv = m_hd_v_mla, L = m_kv_lora;

        auto qr = blocks::rms_norm(m_emit, mm(p + "attn_q_a.weight", x, p + "q_a"), p + "attn_q_a_norm.weight", p + "q_resid", m_cfg.rms_eps);
        auto q = transpose(reshape(val(mm(p + "attn_q_b.weight", qr, p + "q")), {-1, H, Dh}), {1, 0, 2});  // [H, T, Dh]
        auto lat = blocks::rms_norm(m_emit, mm(p + "attn_kv_a_mqa.weight", x, p + "kv_a"), p + "attn_kv_a_norm.weight", p + "kv_cmpr", m_cfg.rms_eps);
        // Trunk layers only: the NextN draft block (il >= n_layer) is not trained with the rotation (its weights
        // come in the original basis and are not Hadamard sites), so its latent must stay unrotated.
        if (m_emit.hadamard_mla_latent() && il < m_cfg.n_layer)
            lat = rotate_latent(lat, L, p + "kv_cmpr_rot");
        const bool public_dsa = env_flag("GLM5NEXT_PUBLIC_DSA");
        const auto C = public_dsa ? cache_rows_bhsd(il, "k", to_bt(val(lat), {1, L}, true), L)
                                  : cache_rows(il, "k", lat, L);  // [B,1,Tc,L] / [Tc, L]

        // absorb wk_b: q_abs[h] = q[h] wk_b[h]^T   (wk_b [H, L, Dh])
        auto q_abs = head_gemm(p + "attn_k_b.weight", q, H, L, Dh, p + "mla_kb");  // [H, T, L]
        if (public_dsa)
            return mla_public_dsa(il, x, qr, q_abs, C);
        auto scores = std::make_shared<ov::op::v0::MatMul>(q_abs, C, false, true);  // [H, T, Tc]
        Out s = std::make_shared<ov::op::v1::Multiply>(scores, cf32(1.0f / std::sqrt(static_cast<float>(Dh))));
        const Out mask = dsa_mask(il, x, qr);  // [T, Tc]
        // a token with no visible cell (only possible without the tail) attends to nothing, as in llama.cpp;
        // give it a finite row so softmax produces no NaN, then zero its weights
        // (compare with a finite threshold: a ReduceMax over all -inf may return the lowest finite float)
        auto live = std::make_shared<ov::op::v1::Greater>(std::make_shared<ov::op::v1::ReduceMax>(mask, ci64({-1}), true),
                                                          cf32(-1e30f));  // [T, 1]
        s = std::make_shared<ov::op::v1::Add>(s, std::make_shared<ov::op::v1::Select>(live, mask, cf32(0.0f)));
        auto prob = std::make_shared<ov::op::v1::Select>(live, std::make_shared<ov::op::v8::Softmax>(s, -1), cf32(0.0f));
        auto o_lat = std::make_shared<ov::op::v0::MatMul>(prob, C);  // [H, T, L]
        auto o = head_gemm(p + "attn_v_b.weight", o_lat, H, Dv, L, p + "mla_vb");  // [H, T, Dv]
        const auto merged = reg(p + "kqv_out", reshape(transpose(o, {1, 0, 2}), {1, 1, -1, H * Dv}));
        return mm(p + "attn_output.weight", merged, p + "attn_out");
    }

    // Additive [T, Tc] mask: causal self_kq_mask plus, for each token, every cell outside the top pools of
    // kpool keys (scored by the lightning indexer over softmax-pooled keys) and the incomplete tail.
    // Cell i holds position i (one sequence, the cache grows in order).
    Out dsa_mask(int il, const std::string& x, const std::string& qr) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const int64_t R = m_kpool, Di = m_idx_d, Hi = m_idx_h;

        auto iq = reshape(val(mm(p + "indexer.attn_q_b.weight", qr, p + "indexer_q")), {-1, Hi, Di});  // [T, Hi, Di]
        mm_group({p + "indexer.attn_k.weight", p + "indexer_compressor_gate.weight", p + "indexer.proj.weight"},
                 x,
                 {p + "indexer_k_lin", p + "indexer_gate", p + "indexer_w"});
        auto ik = m_emit.add_op("GGML_OP_NORM",
                                p + "indexer_k_ln",
                                {p + "indexer_k_lin"},
                                0,
                                {{"eps", m_ln_eps}});
        Out ikn = std::make_shared<ov::op::v1::Add>(
            std::make_shared<ov::op::v1::Multiply>(val(ik), reshape(weight(p + "indexer.k_norm.weight"), {Di})),
            reshape(weight(p + "indexer.k_norm.bias"), {Di}));
        auto ig = val(p + "indexer_gate");
        const auto kg = reg(p + "indexer_kg", std::make_shared<ov::op::v0::Concat>(ov::OutputVector{ikn, ig}, -1));
        const auto C = cache_rows(il, "idx", kg, 2 * Di);  // [Tc, 2*Di]

        // pools: the first P = floor(Tc / R) * R cells, pooled[j] = sum_s softmax_s(gate + ape[s]) * key
        auto tc = std::make_shared<ov::op::v8::Gather>(std::make_shared<ov::op::v3::ShapeOf>(C, i64), ci64({0}), ci64s(0));
        auto n_pool = std::make_shared<ov::op::v1::Divide>(tc, ci64({R}), true);  // [1]
        auto pooled_rows = std::make_shared<ov::op::v1::Multiply>(n_pool, ci64({R}));
        auto Cp = std::make_shared<ov::op::v8::Slice>(C, ci64({0}), pooled_rows, ci64({1}), ci64({0}));
        auto Cr = std::make_shared<ov::op::v1::Reshape>(
            Cp,
            std::make_shared<ov::op::v0::Concat>(ov::OutputVector{n_pool, ci64({R, 2 * Di})}, 0),
            false);  // [P, R, 2Di]
        auto keys = slice_last(Cr, 0, Di);
        auto gates = slice_last(Cr, Di, 2 * Di);
        auto ape = reshape(weight(p + "indexer_compressor_ape.weight"), {1, R, Di});
        auto w = std::make_shared<ov::op::v8::Softmax>(std::make_shared<ov::op::v1::Add>(gates, ape), 1);
        auto pooled_mul = std::make_shared<ov::op::v1::Multiply>(w, keys);
        auto pooled = std::make_shared<ov::op::v1::ReduceSum>(pooled_mul, ci64({1}), false);  // [P, Di]

        // score[t, j] = sum_h wts[t, h] * relu(iq[t, h] . pooled[j])
        auto wts = std::make_shared<ov::op::v1::Multiply>(
            reshape(val(p + "indexer_w"), {-1, Hi, 1}),
            cf32(1.0f / std::sqrt(static_cast<float>(Di * Hi))));
        auto mm_kq = std::make_shared<ov::op::v0::MatMul>(iq, pooled, false, true);
        auto kq = std::make_shared<ov::op::v0::Relu>(mm_kq);  // [T, Hi, P]
        // score[t, j] = sum_h w[t, h] * kq[t, h, j] as a batched MatMul [T, 1, H] x [T, H, P], not Multiply +
        // ReduceSum: on Arc B390 the GPU fused the broadcast Multiply into the f32 tiled gemm and produced
        // wrong scores; a second gemm leaves nothing to fuse.
        auto wrow = std::make_shared<ov::op::v1::Reshape>(wts, ci64({0, 1, Hi}), true);  // [T, 1, H]
        auto wkq = std::make_shared<ov::op::v0::MatMul>(wrow, kq, false, false);         // [T, 1, P]
        auto rsum = std::make_shared<ov::op::v0::Squeeze>(wkq, ci64({1}));               // [T, P]
        Out score = rsum;

        // visibility: pool j is complete at token position t when R*j + R-1 <= t
        auto pos = std::make_shared<ov::op::v0::Convert>(reshape(val("inp_pos"), {-1, 1}), i64);  // [T, 1]
        auto pool_ids = std::make_shared<ov::op::v4::Range>(ci64s(0), std::make_shared<ov::op::v0::Squeeze>(n_pool), ci64s(1), i64);  // [P]
        auto pool_last = std::make_shared<ov::op::v1::Add>(std::make_shared<ov::op::v1::Multiply>(pool_ids, ci64s(R)), ci64s(R - 1));
        auto visible = std::make_shared<ov::op::v1::LessEqual>(pool_last, pos);  // [T, P]
        const auto ninf = cf32(-std::numeric_limits<float>::infinity());
        score = std::make_shared<ov::op::v1::Select>(visible, score, ninf);
        // one dead column so TopK always has k >= 1 and a cache with no complete pool still works
        auto dead = std::make_shared<ov::op::v3::Broadcast>(
            ninf,
            std::make_shared<ov::op::v0::Concat>(
                ov::OutputVector{std::make_shared<ov::op::v8::Gather>(std::make_shared<ov::op::v3::ShapeOf>(score, i64), ci64({0}), ci64s(0)),
                                 ci64({1})},
                0));
        auto score_ext = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{score, dead}, 1);  // [T, P+1]
        auto k = std::make_shared<ov::op::v1::Maximum>(
            std::make_shared<ov::op::v1::Minimum>(std::make_shared<ov::op::v0::Squeeze>(n_pool), ci64s(m_idx_topk / R)),
            ci64s(1));
        // sort "value", not "none": the GPU TopK with sort none returns duplicate / uninitialized indices
        // (Arc B390, OV 46d2833b3d0). Downstream is order-independent (OneHot + ReduceMax).
        auto topk = std::make_shared<ov::op::v11::TopK>(score_ext, k, -1, "max", "value", i64, true);  // stable: ties -> lowest pool
        auto live = std::make_shared<ov::op::v0::Convert>(
            std::make_shared<ov::op::v1::Greater>(topk->output(0), ninf), f32);  // [T, k]
        auto depth = std::make_shared<ov::op::v1::Add>(std::make_shared<ov::op::v0::Squeeze>(n_pool), ci64s(1));
        auto onehot = std::make_shared<ov::op::v1::OneHot>(topk->output(1), depth, cf32(1.0f), cf32(0.0f), -1);  // [T, k, P+1]
        auto picked = std::make_shared<ov::op::v1::ReduceMax>(
            std::make_shared<ov::op::v1::Multiply>(onehot, std::make_shared<ov::op::v0::Unsqueeze>(live, ci64({2}))),
            ci64({1}),
            false);  // [T, P+1]
        auto picked_pools = std::make_shared<ov::op::v8::Slice>(picked, ci64({0}), n_pool, ci64({1}), ci64({1}));
        // pool flags -> cell flags over the first P*R cells, then zero-pad to Tc
        auto cells = std::make_shared<ov::op::v1::Reshape>(
            std::make_shared<ov::op::v0::Tile>(std::make_shared<ov::op::v0::Unsqueeze>(picked_pools, ci64({2})), ci64({1, 1, R})),
            ci64({0, -1}),
            true);  // [T, P*R]
        auto pad_end = std::make_shared<ov::op::v0::Concat>(
            ov::OutputVector{ci64({0}), std::make_shared<ov::op::v1::Subtract>(tc, pooled_rows)},
            0);
        auto cell_sel = std::make_shared<ov::op::v12::Pad>(cells, ci64({0, 0}), pad_end, cf32(0.0f), ov::op::PadMode::CONSTANT);  // [T, Tc]
        Out allowed = std::make_shared<ov::op::v1::Greater>(cell_sel, cf32(0.5f));
        if (m_tail) {
            // tail: the cells of the token's own incomplete pool, R*floor((t+1)/R) <= c <= t
            auto cell_ids = std::make_shared<ov::op::v4::Range>(ci64s(0), std::make_shared<ov::op::v0::Squeeze>(tc), ci64s(1), i64);  // [Tc]
            auto tail_lo = std::make_shared<ov::op::v1::Multiply>(
                std::make_shared<ov::op::v1::Divide>(std::make_shared<ov::op::v1::Add>(pos, ci64s(1)), ci64s(R), true),
                ci64s(R));
            auto tail = std::make_shared<ov::op::v1::LogicalAnd>(std::make_shared<ov::op::v1::GreaterEqual>(cell_ids, tail_lo),
                                                                 std::make_shared<ov::op::v1::LessEqual>(cell_ids, pos));
            allowed = std::make_shared<ov::op::v1::LogicalOr>(allowed, tail);
        }
        auto sel = std::make_shared<ov::op::v1::Select>(allowed, cf32(0.0f), ninf);  // [T, Tc]
        auto causal = std::make_shared<ov::op::v0::Squeeze>(val("self_kq_mask"), ci64({0, 1}));  // [1,1,T,Tc] -> [T, Tc]
        return std::make_shared<ov::op::v1::Add>(causal, sel);
    }

    GgufMetadata m_meta;
    std::string m_arch;
    ov::AnyMap m_options;
    DecoderConfig m_cfg;
    GraphEmitter m_emit;

    int64_t m_hc = 4, m_sk_iters = 20, m_n_head = 0, m_kda_hd = 0, m_d_conv = 4;
    int64_t m_q_lora = 0, m_kv_lora = 0, m_hd_mla = 0, m_hd_v_mla = 0;
    int64_t m_idx_h = 0, m_idx_d = 0, m_idx_topk = 0, m_kpool = 4;
    float m_hc_eps = 1e-6f, m_kda_lb = -5.0f, m_ln_eps = 1e-6f;
    bool m_tail = true;
    std::vector<bool> m_is_mla;
};

DecoderParameters glm5next_parameters(const GgufMetadata& metadata) {
    return resolve_decoder_parameters(metadata, RopeMode::Normal, {});
}

}  // namespace

std::shared_ptr<ModelBuilder> make_glm5next_builder(const BuildContext& context) {
    OPENVINO_ASSERT(context.weights, "[GGUF] glm5next builder requires a weight table");
    return std::make_shared<Glm5NextBuilder>(context, glm5next_parameters(context.metadata));
}

}  // namespace ov::frontend::gguf
