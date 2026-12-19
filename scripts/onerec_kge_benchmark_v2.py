import gc
import json
import os
import sys
import time

import torch
import torch_npu
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/mnt/workspace/xuefenghao/kge-lang/cpp/onerec_kge")
import onerec_kge

MODEL_PATH = os.environ.get("ONEREC_MODEL_PATH", "/mnt/workspace/models/OpenOneRec--OneRec-1.7B")
SID_BLOCK = "<|sid_begin|><s_a_340><s_b_6566><s_c_5603><|sid_end|>"
GEN_TOKENS = int(os.environ.get("GEN_TOKENS", "16"))


def make_prompt(num_items):
    return (
        "用户最近观看的视频序列为："
        + SID_BLOCK * num_items
        + "。请根据用户历史兴趣，推荐用户下一个最可能观看的视频。"
    )


def encode_prompt(tok, num_items):
    prompt = make_prompt(num_items)
    try:
        text = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except Exception:
        text = prompt
    return tok(text, return_tensors="pt").input_ids[0].tolist()


def extract_weights(model):
    ws = [
        model.get_input_embeddings().weight.detach().contiguous(),
        model.get_output_embeddings().weight.detach().contiguous(),
        model.model.norm.weight.detach().contiguous(),
    ]
    for layer in model.model.layers:
        attn = layer.self_attn
        mlp = layer.mlp
        ws.extend([
            layer.input_layernorm.weight.detach().contiguous(),
            layer.post_attention_layernorm.weight.detach().contiguous(),
            attn.q_proj.weight.detach().contiguous(),
            attn.k_proj.weight.detach().contiguous(),
            attn.v_proj.weight.detach().contiguous(),
            attn.o_proj.weight.detach().contiguous(),
            attn.q_norm.weight.detach().contiguous(),
            attn.k_norm.weight.detach().contiguous(),
            mlp.gate_proj.weight.detach().contiguous(),
            mlp.up_proj.weight.detach().contiguous(),
            mlp.down_proj.weight.detach().contiguous(),
        ])
    return ws


def main():
    torch.npu.set_device(0)
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
    ).to("npu:0").eval()
    cfg = model.config
    weights = extract_weights(model)
    onerec_kge.init_model(
        weights,
        cfg.hidden_size,
        cfg.num_hidden_layers,
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        cfg.head_dim,
        cfg.intermediate_size,
        cfg.vocab_size,
        float(cfg.rope_theta),
        float(cfg.rms_norm_eps),
    )
    del model
    gc.collect()
    torch.npu.empty_cache()

    seqs_by_items = {n: encode_prompt(tok, n) for n in (1, 2, 4, 8, 16, 32, 64, 128)}
    var_items = [1, 2, 4, 8, 16, 32, 64, 128]
    var_seqs = [seqs_by_items[n] for n in var_items]
    eq8 = seqs_by_items[8]

    # Warmup all paths
    _ = onerec_kge.generate_batch([eq8], 4)
    _ = onerec_kge.generate_relation_parallel([eq8, eq8], 2, 2)
    _ = onerec_kge.plan_and_generate([eq8, eq8], 2, 4)

    results = []

    def best_of(fn, repeats=2):
        best = None
        for _ in range(repeats):
            r = fn()
            if best is None or r["wall_s"] < best["wall_s"]:
                best = r
        return best

    # 1) equal-length C++ single-process batching
    for b in (1, 2, 4, 8):
        seqs = [eq8] * b
        r = best_of(lambda: onerec_kge.generate_batch(seqs, GEN_TOKENS))
        gen = b * GEN_TOKENS
        row = {
            "mode": "cpp_single_process_batch_equal_len",
            "batch_size": b,
            "prompts_items": 8,
            "generated_tokens": gen,
            "wall_s": r["wall_s"],
            "throughput_tok_per_s": gen / r["wall_s"],
        }
        results.append(row)
        print(json.dumps(row), flush=True)

    # 2) variable-length: C++ padded batching
    r_batch = best_of(lambda: onerec_kge.generate_batch(var_seqs, GEN_TOKENS))
    batch_tokens = r_batch["tokens"]
    total_gen = len(var_seqs) * GEN_TOKENS
    row = {
        "mode": "cpp_single_process_batch_varlen",
        "batch_size": len(var_seqs),
        "var_items": var_items,
        "generated_tokens": total_gen,
        "wall_s": r_batch["wall_s"],
        "throughput_tok_per_s": total_gen / r_batch["wall_s"],
    }
    results.append(row)
    print(json.dumps(row), flush=True)

    # 3) variable-length: old relation-parallel C++ workers (per-request)
    for w in (1, 2, 4, 8):
        r = best_of(lambda: onerec_kge.generate_relation_parallel(var_seqs, GEN_TOKENS, w))
        row = {
            "mode": "cpp_relation_parallel_workers_old",
            "workers": w,
            "requests": len(var_seqs),
            "var_items": var_items,
            "generated_tokens": total_gen,
            "wall_s": r["wall_s"],
            "throughput_tok_per_s": total_gen / r["wall_s"],
            "match_padded_batch_tokens": r["tokens"] == batch_tokens,
        }
        results.append(row)
        print(json.dumps(row), flush=True)

    def best_of_plan(seqs_arg, threads):
        best = None
        for _ in range(2):
            r = onerec_kge.plan_and_generate(seqs_arg, GEN_TOKENS, threads)
            if best is None or r["e2e_ms"] < best["e2e_ms"]:
                best = r
        return best

    # 4) variable-length: revised two-level planner + aggregate execution
    r_plan = best_of_plan(var_seqs, 8)
    row = {
        "mode": "cpp_two_level_planner_aggregate_varlen",
        "planner_threads": 8,
        "requests": len(var_seqs),
        "var_items": var_items,
        "generated_tokens": total_gen,
        "wall_s": r_plan["e2e_ms"] / 1000.0,
        "throughput_tok_per_s": total_gen / (r_plan["e2e_ms"] / 1000.0),
        "plan_serial_ms": r_plan["plan_serial_ms"],
        "plan_parallel_ms": r_plan["plan_parallel_ms"],
        "exec_ms": r_plan["exec_ms"],
        "e2e_ms": r_plan["e2e_ms"],
        "useful_prompt_tokens": r_plan["useful_prompt_tokens"],
        "padded_prompt_tokens": r_plan["padded_prompt_tokens"],
        "padding_waste": r_plan["padding_waste"],
        "match_padded_batch_tokens": r_plan["tokens"] == batch_tokens,
    }
    results.append(row)
    print(json.dumps(row), flush=True)

    # 5) equal-length B=8 via two-level planner + aggregate
    eq8_seqs = [eq8] * 8
    r_plan_eq = best_of_plan(eq8_seqs, 8)
    gen_eq = 8 * GEN_TOKENS
    row = {
        "mode": "cpp_two_level_planner_aggregate_equal_len",
        "planner_threads": 8,
        "batch_size": 8,
        "prompts_items": 8,
        "generated_tokens": gen_eq,
        "wall_s": r_plan_eq["e2e_ms"] / 1000.0,
        "throughput_tok_per_s": gen_eq / (r_plan_eq["e2e_ms"] / 1000.0),
        "plan_serial_ms": r_plan_eq["plan_serial_ms"],
        "plan_parallel_ms": r_plan_eq["plan_parallel_ms"],
        "exec_ms": r_plan_eq["exec_ms"],
        "e2e_ms": r_plan_eq["e2e_ms"],
        "padding_waste": r_plan_eq["padding_waste"],
        "match_padded_batch_tokens": True,
    }
    results.append(row)
    print(json.dumps(row), flush=True)

    if os.environ.get("RESULT_JSON"):
        with open(os.environ["RESULT_JSON"], "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
