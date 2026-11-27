// Experiment (OV_GPU_HEAD_TWO_STAGE=k), included by transformations_pipeline.cpp inside an anonymous namespace.
// Same rewrite as the GGUF frontend's OV_GGUF_HEAD_TWO_STAGE, but run at compile time in the GPU plugin, i.e. after
// GenAI has sliced the head input to the sampled rows (apply_gather_before_matmul_transformation), so only sampled
// rows pay for the coarse pass and the k-row rescoring.
//   coarse = hidden x W4^T   (INT4 copy of the head, symmetric, f16 scale per 128 weights)
//   idx    = TopK(coarse, k)
//   exact  = <hidden, W[idx]>  (the original head rows)
//   logits = ScatterElementsUpdate(coarse, idx, exact)
// The head is the transpose_b MatMul whose weight is a bf16/f16 [V, E] Constant (directly or through one Convert)
// with V >= 32768 and E % 128 == 0; the largest such V wins.

std::shared_ptr<ov::Node> two_stage_int4_g128_copy(const std::shared_ptr<ov::op::v0::Constant>& w) {
    const auto shape = w->get_shape();
    const size_t rows = shape[0], cols = shape[1], gsz = 128, groups = cols / gsz;
    const bool is_bf16 = w->get_element_type() == ov::element::bf16;
    const auto* wb = static_cast<const ov::bfloat16*>(w->get_data_ptr());
    const auto* wh = static_cast<const ov::float16*>(w->get_data_ptr());
    auto qn = std::make_shared<ov::op::v0::Constant>(ov::element::i4, ov::Shape{rows, groups, gsz});
    auto sn = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{rows, groups, 1});
    auto* qd = static_cast<uint8_t*>(const_cast<void*>(qn->get_data_ptr()));
    auto* sd = static_cast<ov::float16*>(const_cast<void*>(sn->get_data_ptr()));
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
    // decompression subgraph the GPU plugin recognises: Convert(i4) -> Multiply(scale) -> Reshape [V, E]
    auto cvt = std::make_shared<ov::op::v0::Convert>(qn, ov::element::f16);
    auto scl = std::make_shared<ov::op::v1::Multiply>(cvt, sn);
    auto shp = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{static_cast<int64_t>(rows), static_cast<int64_t>(cols)});
    auto rsh = std::make_shared<ov::op::v1::Reshape>(scl, shp, false);
    return std::make_shared<ov::op::v0::Convert>(rsh, ov::element::f32);
}

void apply_two_stage_head_gpu(const std::shared_ptr<ov::Model>& model) {
    const char* env = std::getenv("OV_GPU_HEAD_TWO_STAGE");
    const int64_t k = env != nullptr ? std::atoll(env) : 0;
    if (k <= 0)
        return;
    std::shared_ptr<ov::op::v0::MatMul> head;
    std::shared_ptr<ov::op::v0::Constant> w;
    for (const auto& node : model->get_ordered_ops()) {
        auto mm = ov::as_type_ptr<ov::op::v0::MatMul>(node);
        if (!mm || mm->get_transpose_a() || !mm->get_transpose_b())
            continue;
        auto src = mm->get_input_node_shared_ptr(1);
        if (auto cv = ov::as_type_ptr<ov::op::v0::Convert>(src))
            src = cv->get_input_node_shared_ptr(0);
        auto c = ov::as_type_ptr<ov::op::v0::Constant>(src);
        if (!c || c->get_shape().size() != 2 || c->get_shape()[0] < 32768 || c->get_shape()[1] % 128 != 0 ||
            (c->get_element_type() != ov::element::bf16 && c->get_element_type() != ov::element::f16))
            continue;
        if (!w || c->get_shape()[0] > w->get_shape()[0]) {
            head = mm;
            w = c;
        }
    }
    if (!head) {
        std::fprintf(stderr, "[gpu two-stage head] no bf16/f16 [V>=32768, E] head MatMul found%c", 10);
        return;
    }
    const auto hidden = head->input_value(0);
    {
        std::string cons;
        for (const auto& t : head->output(0).get_target_inputs())
            cons += std::string(t.get_node()->get_type_name()) + " ";
        std::fprintf(stderr, "[gpu two-stage head] head input from %s %s, head output to %s%c", hidden.get_node()->get_type_name(),
                     hidden.get_node()->get_friendly_name().c_str(), cons.c_str(), 10);
    }
    auto w_hi = head->input_value(1);
    if (w_hi.get_element_type() != hidden.get_element_type())
        w_hi = std::make_shared<ov::op::v0::Convert>(w, hidden.get_element_type());
    auto w_lo = two_stage_int4_g128_copy(w);
    std::shared_ptr<ov::Node> w_lo_t = w_lo;
    if (hidden.get_element_type() != ov::element::f32)
        w_lo_t = std::make_shared<ov::op::v0::Convert>(w_lo, hidden.get_element_type());
    auto coarse = std::make_shared<ov::op::v0::MatMul>(hidden, w_lo_t, false, true);
    auto k_node = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {k});
    auto topk = std::make_shared<ov::op::v11::TopK>(coarse, k_node, -1, ov::op::TopKMode::MAX, ov::op::TopKSortType::NONE, ov::element::i32);
    auto axis0 = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0});
    auto rows = std::make_shared<ov::op::v8::Gather>(w_hi, topk->output(1), axis0);  // [..., k, E]
    auto h_u = std::make_shared<ov::op::v0::Unsqueeze>(hidden, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-2}));
    auto prod = std::make_shared<ov::op::v1::Multiply>(h_u, rows);
    auto exact = std::make_shared<ov::op::v1::ReduceSum>(prod, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1}), false);
    auto out = std::make_shared<ov::op::v12::ScatterElementsUpdate>(coarse, topk->output(1), exact,
                                                                    ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {-1}));
    out->set_friendly_name(head->get_friendly_name());
    ov::copy_runtime_info(head, {coarse, topk, rows, h_u, prod, exact, out});
    ov::replace_node(head, out);
    model->validate_nodes_and_infer_types();
    std::fprintf(stderr, "[gpu two-stage head] %s: [%zu x %zu] head, input %s, coarse INT4 g128, top-%lld rescored exactly%c",
                 out->get_friendly_name().c_str(), w->get_shape()[0], w->get_shape()[1],
                 hidden.get_partial_shape().to_string().c_str(), static_cast<long long>(k), 10);
}
