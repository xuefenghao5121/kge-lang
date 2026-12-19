#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/core/npu/NPUGuard.h"
#include <acl/acl.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <mutex>
#include <thread>
#include <vector>

using torch::Tensor;

namespace {

constexpr uint64_t CHECKSUM_MOD = (1ULL << 61) - 1;

struct LayerW {
  Tensor in_norm, post_norm;
  Tensor q, k, v, o;
  Tensor qn, kn;
  Tensor gate, up, down;
};

struct ModelState {
  Tensor embed, lm_head, final_norm;
  std::vector<LayerW> layers;
  int64_t hidden = 0, n_layers = 0, n_heads = 0, n_kv_heads = 0, head_dim = 0, intermediate = 0, vocab = 0;
  double theta = 1e6, eps = 1e-6, scaling = 0.0;
  bool initialized = false;
};

ModelState g;

Tensor rms_norm(const Tensor& x, const Tensor& w, double eps) {
  auto xf = x.to(torch::kFloat32);
  auto var = (xf * xf).mean(-1, true);
  auto y = xf * (var + eps).rsqrt();
  return w * y.to(x.scalar_type());
}

Tensor rotate_half(const Tensor& x) {
  int64_t half = x.size(-1) / 2;
  auto x1 = x.narrow(-1, 0, half);
  auto x2 = x.narrow(-1, half, half);
  return torch::cat({-x2, x1}, -1);
}

void init_model(std::vector<Tensor> weights, int64_t hidden, int64_t n_layers, int64_t n_heads,
                int64_t n_kv_heads, int64_t head_dim, int64_t intermediate, int64_t vocab,
                double theta, double eps) {
  if (static_cast<int64_t>(weights.size()) < 3 + 11 * n_layers) {
    throw std::runtime_error("not enough weight tensors");
  }
  g.embed = weights[0];
  g.lm_head = weights[1];
  g.final_norm = weights[2];
  g.layers.clear();
  g.layers.reserve(static_cast<size_t>(n_layers));
  size_t idx = 3;
  for (int64_t i = 0; i < n_layers; ++i) {
    LayerW l;
    l.in_norm = weights[idx++];
    l.post_norm = weights[idx++];
    l.q = weights[idx++];
    l.k = weights[idx++];
    l.v = weights[idx++];
    l.o = weights[idx++];
    l.qn = weights[idx++];
    l.kn = weights[idx++];
    l.gate = weights[idx++];
    l.up = weights[idx++];
    l.down = weights[idx++];
    g.layers.push_back(std::move(l));
  }
  g.hidden = hidden;
  g.n_layers = n_layers;
  g.n_heads = n_heads;
  g.n_kv_heads = n_kv_heads;
  g.head_dim = head_dim;
  g.intermediate = intermediate;
  g.vocab = vocab;
  g.theta = theta;
  g.eps = eps;
  g.scaling = 1.0 / std::sqrt(static_cast<double>(head_dim));
  g.initialized = true;
}

Tensor repeat_kv(const Tensor& x) {  // [B, kvH, S, D] -> [B, H, S, D]
  int64_t B = x.size(0), kvH = x.size(1), S = x.size(2), D = x.size(3);
  int64_t rep = g.n_heads / g.n_kv_heads;
  if (rep == 1) return x;
  return x.unsqueeze(2).expand({B, kvH, rep, S, D}).reshape({B, kvH * rep, S, D});
}

std::vector<Tensor> make_rope_tables(int64_t max_pos, const torch::TensorOptions& opt_float,
                                     const torch::TensorOptions& opt_dtype) {
  auto pos = torch::arange(0, max_pos, opt_float);
  auto idx = torch::arange(0, g.head_dim, 2, opt_float);
  auto inv_freq = torch::pow(g.theta, -(idx / static_cast<double>(g.head_dim)));
  auto freqs = torch::outer(pos, inv_freq);  // [max_pos, D/2]
  auto emb = torch::cat({freqs, freqs}, -1);
  Tensor cos = emb.cos().to(opt_dtype);
  Tensor sin = emb.sin().to(opt_dtype);
  return {cos, sin};
}

// Generate gen_tokens greedy tokens for every sequence in seqs on the current
// thread/device/stream. Right-pads sequences to max length for batched prefill.
std::vector<std::vector<int64_t>> generate_impl(const std::vector<std::vector<int64_t>>& seqs,
                                                int64_t gen_tokens) {
  at::NoGradGuard no_grad;
  const int64_t B = static_cast<int64_t>(seqs.size());
  if (B == 0 || gen_tokens <= 0) return std::vector<std::vector<int64_t>>(seqs.size());
  int64_t maxT = 0;
  std::vector<int64_t> lens(B);
  for (int64_t b = 0; b < B; ++b) {
    lens[b] = static_cast<int64_t>(seqs[b].size());
    maxT = std::max(maxT, lens[b]);
  }
  if (maxT <= 0) throw std::runtime_error("empty prompt");

  const auto device = g.embed.device();
  const auto dtype = g.embed.scalar_type();
  auto opt_long_dev = torch::TensorOptions().dtype(torch::kLong).device(device);
  auto opt_dtype_dev = torch::TensorOptions().dtype(dtype).device(device);
  auto opt_float_dev = torch::TensorOptions().dtype(torch::kFloat32).device(device);

  // Build padded input ids [B, maxT] on CPU then copy to device.
  Tensor ids_cpu = torch::zeros({B, maxT}, torch::TensorOptions().dtype(torch::kLong));
  auto ids_acc = ids_cpu.accessor<int64_t, 2>();
  for (int64_t b = 0; b < B; ++b) {
    for (int64_t t = 0; t < lens[b]; ++t) ids_acc[b][t] = seqs[b][static_cast<size_t>(t)];
  }
  Tensor ids = ids_cpu.to(device);
  Tensor hidden = g.embed.index_select(0, ids.reshape({-1})).reshape({B, maxT, g.hidden});

  int64_t max_seq = maxT + gen_tokens + 1;
  std::vector<Tensor> k_cache(g.n_layers), v_cache(g.n_layers);
  for (int64_t l = 0; l < g.n_layers; ++l) {
    k_cache[l] = torch::empty({B, max_seq, g.n_kv_heads, g.head_dim}, opt_dtype_dev);
    v_cache[l] = torch::empty({B, max_seq, g.n_kv_heads, g.head_dim}, opt_dtype_dev);
  }

  auto rope_tables = make_rope_tables(max_seq, opt_float_dev, opt_dtype_dev);
  Tensor cos_tab = rope_tables[0];
  Tensor sin_tab = rope_tables[1];
  Tensor cos_pre = cos_tab.narrow(0, 0, maxT).view({1, 1, maxT, g.head_dim});
  Tensor sin_pre = sin_tab.narrow(0, 0, maxT).view({1, 1, maxT, g.head_dim});

  // Prefill attention causal+padding mask: mask key pos > min(query pos, len-1)
  auto lens_dev = torch::from_blob(lens.data(), {B}, torch::TensorOptions().dtype(torch::kLong))
                      .clone()
                      .to(device);
  auto qpos = torch::arange(0, maxT, opt_long_dev).view({1, maxT, 1});
  auto kpos = torch::arange(0, maxT, opt_long_dev).view({1, 1, maxT});
  auto lens3 = lens_dev.view({B, 1, 1});
  auto max_q = torch::minimum(qpos, lens3 - 1);
  auto prefill_mask = (kpos > max_q).unsqueeze(1);  // [B,1,T,T]

  for (int64_t li = 0; li < g.n_layers; ++li) {
    const LayerW& L = g.layers[static_cast<size_t>(li)];
    Tensor residual = hidden;
    Tensor normed = rms_norm(hidden, L.in_norm, g.eps);

    Tensor q = torch::linear(normed, L.q).view({B, maxT, g.n_heads, g.head_dim});
    Tensor k = torch::linear(normed, L.k).view({B, maxT, g.n_kv_heads, g.head_dim});
    Tensor v = torch::linear(normed, L.v).view({B, maxT, g.n_kv_heads, g.head_dim});
    q = rms_norm(q, L.qn, g.eps).transpose(1, 2);  // [B,H,T,D]
    k = rms_norm(k, L.kn, g.eps).transpose(1, 2);  // [B,kvH,T,D]
    v = v.transpose(1, 2);

    q = q * cos_pre + rotate_half(q) * sin_pre;
    k = k * cos_pre + rotate_half(k) * sin_pre;

    k_cache[static_cast<size_t>(li)].narrow(1, 0, maxT).copy_(k.transpose(1, 2));
    v_cache[static_cast<size_t>(li)].narrow(1, 0, maxT).copy_(v.transpose(1, 2));

    Tensor kk = repeat_kv(k);
    Tensor vv = repeat_kv(v);
    Tensor scores = torch::matmul(q, kk.transpose(2, 3)) * g.scaling;
    scores = scores.to(torch::kFloat32).masked_fill(
        prefill_mask, -std::numeric_limits<float>::infinity());
    Tensor attn = torch::softmax(scores, -1).to(dtype);
    Tensor out = torch::matmul(attn, vv).transpose(1, 2).contiguous().view({B, maxT, g.hidden});
    out = torch::linear(out, L.o);
    hidden = residual + out;

    residual = hidden;
    normed = rms_norm(hidden, L.post_norm, g.eps);
    Tensor gate = torch::linear(normed, L.gate);
    Tensor up = torch::linear(normed, L.up);
    Tensor mlp = torch::silu(gate) * up;
    mlp = torch::linear(mlp, L.down);
    hidden = residual + mlp;
  }

  auto gather_idx = (lens_dev - 1).view({B, 1, 1}).expand({B, 1, g.hidden});
  Tensor last_hidden = hidden.gather(1, gather_idx).squeeze(1);  // [B, H]
  last_hidden = rms_norm(last_hidden, g.final_norm, g.eps);
  Tensor logits = torch::linear(last_hidden, g.lm_head).to(torch::kFloat32);  // [B, V]
  Tensor next = torch::argmax(logits, -1);  // [B]
  std::vector<Tensor> out_steps;
  out_steps.push_back(next);
  Tensor tokens_dev = next;
  std::vector<int64_t> cur_len = lens;
  Tensor positions_dev = lens_dev.clone();
  Tensor cur_len_dev = lens_dev.clone();
  auto row_idx = torch::arange(0, B, opt_long_dev);

  for (int64_t step = 1; step < gen_tokens; ++step) {
    int64_t max_valid = 0;
    for (int64_t b = 0; b < B; ++b) max_valid = std::max(max_valid, cur_len[static_cast<size_t>(b)] + 1);
    Tensor tok_dev = tokens_dev.reshape({B, 1});
    Tensor h = g.embed.index_select(0, tok_dev.reshape({-1})).reshape({B, 1, g.hidden});

    Tensor cos_dec = cos_tab.index_select(0, positions_dev).view({B, 1, 1, g.head_dim});
    Tensor sin_dec = sin_tab.index_select(0, positions_dev).view({B, 1, 1, g.head_dim});

    auto keypos = torch::arange(0, max_valid, opt_long_dev).view({1, 1, 1, max_valid});
    auto dec_mask = keypos > cur_len_dev.view({B, 1, 1, 1});  // [B,1,1,max_valid]

    for (int64_t li = 0; li < g.n_layers; ++li) {
      const LayerW& L = g.layers[static_cast<size_t>(li)];
      Tensor residual = h;
      Tensor normed = rms_norm(h, L.in_norm, g.eps);

      Tensor q = torch::linear(normed, L.q).view({B, 1, g.n_heads, g.head_dim});
      Tensor k = torch::linear(normed, L.k).view({B, 1, g.n_kv_heads, g.head_dim});
      Tensor v = torch::linear(normed, L.v).view({B, 1, g.n_kv_heads, g.head_dim});
      q = rms_norm(q, L.qn, g.eps).transpose(1, 2);  // [B,H,1,D]
      k = rms_norm(k, L.kn, g.eps).transpose(1, 2);  // [B,kvH,1,D]
      v = v.transpose(1, 2);

      q = q * cos_dec + rotate_half(q) * sin_dec;
      k = k * cos_dec + rotate_half(k) * sin_dec;

      Tensor k_t = k.transpose(1, 2).squeeze(1);  // [B,kvH,D]
      Tensor v_t = v.transpose(1, 2).squeeze(1);
      k_cache[static_cast<size_t>(li)].index_put_({row_idx, positions_dev}, k_t);
      v_cache[static_cast<size_t>(li)].index_put_({row_idx, positions_dev}, v_t);

      Tensor kc = k_cache[static_cast<size_t>(li)].narrow(1, 0, max_valid).transpose(1, 2);
      Tensor vc = v_cache[static_cast<size_t>(li)].narrow(1, 0, max_valid).transpose(1, 2);
      Tensor kk = repeat_kv(kc);
      Tensor vv = repeat_kv(vc);
      Tensor scores = torch::matmul(q, kk.transpose(2, 3)) * g.scaling;
      scores = scores.to(torch::kFloat32).masked_fill(
          dec_mask, -std::numeric_limits<float>::infinity());
      Tensor attn = torch::softmax(scores, -1).to(dtype);
      Tensor out = torch::matmul(attn, vv).transpose(1, 2).contiguous().view({B, 1, g.hidden});
      out = torch::linear(out, L.o);
      h = residual + out;

      residual = h;
      normed = rms_norm(h, L.post_norm, g.eps);
      Tensor gate = torch::linear(normed, L.gate);
      Tensor up = torch::linear(normed, L.up);
      Tensor mlp = torch::silu(gate) * up;
      mlp = torch::linear(mlp, L.down);
      h = residual + mlp;
    }

    Tensor last_h = rms_norm(h.squeeze(1), g.final_norm, g.eps);
    Tensor logits2 = torch::linear(last_h, g.lm_head).to(torch::kFloat32);
    Tensor nxt = torch::argmax(logits2, -1);
    out_steps.push_back(nxt);
    tokens_dev = nxt;
    for (int64_t b = 0; b < B; ++b) cur_len[static_cast<size_t>(b)] += 1;
    positions_dev = positions_dev + 1;
    cur_len_dev = cur_len_dev + 1;
  }
  Tensor all_tokens = torch::stack(out_steps, 1).to(torch::kCPU).contiguous();
  auto all_ptr = all_tokens.data_ptr<int64_t>();
  std::vector<std::vector<int64_t>> out_tokens(B);
  for (int64_t b = 0; b < B; ++b) {
    out_tokens[static_cast<size_t>(b)].resize(static_cast<size_t>(gen_tokens));
    for (int64_t s = 0; s < gen_tokens; ++s) {
      out_tokens[static_cast<size_t>(b)][static_cast<size_t>(s)] =
          all_ptr[b * gen_tokens + s];
    }
  }
  return out_tokens;
}

pybind11::dict generate_batch(std::vector<std::vector<int64_t>> seqs, int64_t gen_tokens) {
  pybind11::gil_scoped_release release;
  auto t0 = std::chrono::steady_clock::now();
  auto tokens = generate_impl(seqs, gen_tokens);
  auto t1 = std::chrono::steady_clock::now();
  pybind11::gil_scoped_acquire acquire;
  pybind11::dict d;
  d["tokens"] = tokens;
  d["wall_s"] = std::chrono::duration<double>(t1 - t0).count();
  return d;
}

pybind11::dict generate_relation_parallel(std::vector<std::vector<int64_t>> seqs, int64_t gen_tokens,
                                          int64_t workers) {
  pybind11::gil_scoped_release release;
  int64_t Q = static_cast<int64_t>(seqs.size());
  int64_t W = std::max<int64_t>(1, std::min(workers, Q));
  std::vector<c10_npu::NPUStream> streams;
  for (int64_t i = 0; i < W; ++i) streams.push_back(c10_npu::getNPUStreamFromPool(0));
  std::vector<std::vector<int64_t>> tokens(Q);
  std::vector<double> req_ms(Q, 0.0);
  std::vector<int64_t> worker_counts(W, 0);
  std::vector<std::thread> threads;
  auto t0 = std::chrono::steady_clock::now();
  for (int64_t w = 0; w < W; ++w) {
    threads.emplace_back([&, w]() {
      aclrtSetDevice(0);
      c10_npu::NPUStreamGuard guard(streams[static_cast<size_t>(w)]);
      for (int64_t i = w; i < Q; i += W) {
        auto s0 = std::chrono::steady_clock::now();
        std::vector<std::vector<int64_t>> one{seqs[static_cast<size_t>(i)]};
        auto toks = generate_impl(one, gen_tokens);
        auto s1 = std::chrono::steady_clock::now();
        tokens[static_cast<size_t>(i)] = std::move(toks[0]);
        req_ms[static_cast<size_t>(i)] =
            std::chrono::duration<double, std::milli>(s1 - s0).count();
        worker_counts[static_cast<size_t>(w)] += 1;
      }
      streams[static_cast<size_t>(w)].synchronize();
    });
  }
  for (auto& t : threads) t.join();
  auto t1 = std::chrono::steady_clock::now();
  pybind11::gil_scoped_acquire acquire;
  pybind11::dict d;
  d["tokens"] = tokens;
  d["wall_s"] = std::chrono::duration<double>(t1 - t0).count();
  d["workers"] = W;
  d["worker_requests"] = worker_counts;
  d["per_request_ms"] = req_ms;
  return d;
}

struct RequestPlan {
  int64_t len = 0;
  int64_t slot = 0;
  int64_t padded_len = 0;
  int64_t kv_rows = 0;
  uint64_t checksum = 0;
};

static RequestPlan make_request_plan(const std::vector<std::vector<int64_t>>& seqs, int64_t i,
                                     int64_t max_len, int64_t gen_tokens) {
  RequestPlan p;
  p.len = static_cast<int64_t>(seqs[static_cast<size_t>(i)].size());
  p.slot = i;
  p.padded_len = max_len;
  p.kv_rows = p.len + gen_tokens + 1;
  uint64_t acc = (static_cast<uint64_t>(i) * 1315423911ULL + static_cast<uint64_t>(p.len)) % CHECKSUM_MOD;
  for (int64_t t = 0; t < p.len; ++t) {
    int64_t tok = seqs[static_cast<size_t>(i)][static_cast<size_t>(t)];
    acc = (acc * 1000003ULL + static_cast<uint64_t>(tok)) % CHECKSUM_MOD;
  }
  p.checksum = acc;
  return p;
}

pybind11::dict plan_and_generate(std::vector<std::vector<int64_t>> seqs, int64_t gen_tokens,
                                 int64_t planner_threads) {
  pybind11::gil_scoped_release release;
  const int64_t Q = static_cast<int64_t>(seqs.size());
  int64_t max_len = 0;
  for (const auto& s : seqs) max_len = std::max<int64_t>(max_len, static_cast<int64_t>(s.size()));
  std::vector<RequestPlan> plans(static_cast<size_t>(Q));

  // Serial planning (for baseline timing comparison).
  auto ps0 = std::chrono::steady_clock::now();
  for (int64_t i = 0; i < Q; ++i) {
    plans[static_cast<size_t>(i)] = make_request_plan(seqs, i, max_len, gen_tokens);
  }
  auto ps1 = std::chrono::steady_clock::now();

  // Parallel relation planning layer (pure CPU, no NPU/ACL calls).
  int64_t T = std::max<int64_t>(1, std::min<int64_t>(planner_threads, Q));
  auto pp0 = std::chrono::steady_clock::now();
  std::vector<std::thread> planner;
  for (int64_t w = 0; w < T; ++w) {
    planner.emplace_back([&, w]() {
      for (int64_t i = w; i < Q; i += T) {
        plans[static_cast<size_t>(i)] = make_request_plan(seqs, i, max_len, gen_tokens);
      }
    });
  }
  for (auto& th : planner) th.join();
  auto pp1 = std::chrono::steady_clock::now();

  uint64_t plan_checksum = 0;
  int64_t useful_tokens = 0;
  for (const auto& p : plans) {
    plan_checksum = (plan_checksum * 1000003ULL + p.checksum) % CHECKSUM_MOD;
    useful_tokens += p.len;
  }
  int64_t padded_tokens = max_len * Q;

  // Aggregate execution layer: one batched forward covering all relations.
  auto e0 = std::chrono::steady_clock::now();
  auto tokens = generate_impl(seqs, gen_tokens);
  auto e1 = std::chrono::steady_clock::now();

  pybind11::gil_scoped_acquire acquire;
  pybind11::dict d;
  d["tokens"] = tokens;
  d["plan_serial_ms"] = std::chrono::duration<double, std::milli>(ps1 - ps0).count();
  d["plan_parallel_ms"] = std::chrono::duration<double, std::milli>(pp1 - pp0).count();
  d["exec_ms"] = std::chrono::duration<double, std::milli>(e1 - e0).count();
  d["e2e_ms"] = std::chrono::duration<double, std::milli>(e1 - pp0).count();
  d["useful_prompt_tokens"] = useful_tokens;
  d["padded_prompt_tokens"] = padded_tokens;
  d["padding_waste"] = static_cast<double>(padded_tokens) / std::max<int64_t>(1, useful_tokens);
  d["planner_threads"] = T;
  d["plan_checksum"] = plan_checksum;
  return d;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("init_model", &init_model);
  m.def("generate_batch", &generate_batch);
  m.def("generate_relation_parallel", &generate_relation_parallel);
  m.def("plan_and_generate", &plan_and_generate);
}
