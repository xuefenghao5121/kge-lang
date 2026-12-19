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


def make_prompt(num_items):
    return (
        "用户最近观看的视频序列为："
        + SID_BLOCK * num_items
        + "。请根据用户历史兴趣，推荐用户下一个最可能观看的视频。"
    )


def build_text(tokenizer, prompt):
    try:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except Exception:
        return prompt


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
    print("config", cfg.hidden_size, cfg.num_hidden_layers, cfg.num_attention_heads,
          cfg.num_key_value_heads, cfg.head_dim, cfg.intermediate_size, cfg.vocab_size,
          cfg.rope_theta, cfg.rms_norm_eps, cfg.tie_word_embeddings, flush=True)

    ws = extract_weights(model)
    t0 = time.perf_counter()
    onerec_kge.init_model(
        ws,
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
    print("init_model", time.perf_counter() - t0, "tensors", len(ws), flush=True)

    text = build_text(tok, make_prompt(8))
    ids = tok(text, return_tensors="pt").input_ids[0].tolist()
    print("prompt tokens", len(ids), flush=True)

    with torch.no_grad():
        inp = torch.tensor([ids], dtype=torch.long, device="npu:0")
        t0 = time.perf_counter()
        py_out = model.generate(**{"input_ids": inp, "attention_mask": torch.ones_like(inp)}, max_new_tokens=16, do_sample=False)
        torch.npu.synchronize()
        py_dt = time.perf_counter() - t0
    py_ids = py_out[0][inp.shape[1]:].tolist()

    res = onerec_kge.generate_batch([ids], 16)
    cpp_ids = res["tokens"][0]
    print("py_dt", round(py_dt, 4), "cpp_wall", round(res["wall_s"], 4), flush=True)
    print("py_ids ", py_ids, flush=True)
    print("cpp_ids", cpp_ids, flush=True)
    print("match", py_ids == cpp_ids, "prefix_match", next((i for i, (a, b) in enumerate(zip(py_ids, cpp_ids)) if a != b), len(py_ids)), flush=True)
    print("py_text", repr(tok.decode(py_ids, skip_special_tokens=False))[:200], flush=True)
    print("cpp_text", repr(tok.decode(cpp_ids, skip_special_tokens=False))[:200], flush=True)


if __name__ == "__main__":
    main()
