import json
import os

import torch
import torch.nn.functional as F
import torch_npu
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = os.environ.get("QWEN_MODEL_PATH", "/mnt/workspace/models/Qwen2.5-1.5B-Instruct")
OUT_DIR = os.environ.get("QWEN_WORKLOAD_DIR", "/mnt/workspace/models/qwen_relation_workload")
Q = int(os.environ.get("Q_RELATIONS", "64"))
T = int(os.environ.get("T_TOKENS", "4"))
DEVICE = "npu:0"


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    total_tokens = Q * T
    base_text = (
        "稀疏注意力通过只选择 TopK 个最相关的历史 KV 块来计算注意力，从而降低长上下文推理成本。"
        "在关系级 Host 编排中，每条关系独立完成 InferShape、Tiling、内存规划和异步下发。"
        "Qwen2.5-1.5B 是 28 层解码器模型，隐藏维度 1536，中间维度 8960。"
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    ids = []
    while len(ids) < total_tokens:
        ids.extend(tokenizer(base_text, add_special_tokens=False).input_ids)
    ids = ids[:total_tokens]
    input_ids = torch.tensor([ids], dtype=torch.long, device=DEVICE)

    torch.npu.set_device(0)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True
    ).to(DEVICE)
    model.eval()

    gate_mod = model.model.layers[0].mlp.gate_proj
    captured = {}

    def capture_gate_input(module, inputs, output):
        captured["x"] = inputs[0].detach()

    handle = gate_mod.register_forward_hook(capture_gate_input)
    with torch.no_grad():
        out = model(input_ids=input_ids, output_hidden_states=True, use_cache=False)
    handle.remove()
    hidden = captured["x"][0]  # [total_tokens, hidden], actual layer0 gate_proj input
    weight = gate_mod.weight.detach()  # [8960, 1536]

    dtype_name = os.environ.get("DTYPE", "fp16")
    torch_dtype = torch.bfloat16 if dtype_name == "bf16" else torch.float16
    hidden_cast = hidden.to(torch_dtype).contiguous()
    weight_cast = weight.to(torch_dtype).contiguous()
    weight_t_cast = weight_cast.t().contiguous()  # [1536, 8960] for X[M,K] @ W[K,N]
    with torch.no_grad():
        ref_cast = F.linear(hidden_cast, weight_cast).to(torch_dtype).contiguous()
    torch.npu.synchronize()

    def raw_u16(t):
        return t.detach().contiguous().view(torch.uint16).cpu().numpy()

    hidden_cpu = raw_u16(hidden_cast)
    weight_cpu = raw_u16(weight_t_cast)
    ref_cpu = raw_u16(ref_cast)

    input_path = os.path.join(OUT_DIR, "input.bin")
    weight_path = os.path.join(OUT_DIR, "weight.bin")
    ref_path = os.path.join(OUT_DIR, "ref.bin")
    ids_path = os.path.join(OUT_DIR, "input_ids.json")
    hidden_cpu.tofile(input_path)
    weight_cpu.tofile(weight_path)
    ref_cpu.tofile(ref_path)
    with open(ids_path, "w") as f:
        json.dump(ids, f)

    meta = {
        "model": MODEL_PATH,
        "op": "model.layers.0.mlp.gate_proj",
        "device": DEVICE,
        "Q_relations": Q,
        "T_tokens_per_relation": T,
        "total_tokens": total_tokens,
        "M_per_relation": T,
        "K": hidden_cpu.shape[1],
        "N": weight_cpu.shape[1],
        "dtype": "bfloat16" if dtype_name == "bf16" else "float16",
        "input_file": input_path,
        "weight_file": weight_path,
        "ref_file": ref_path,
        "input_ids_file": ids_path,
        "input_bytes": int(hidden_cpu.size * hidden_cpu.itemsize),
        "weight_bytes": int(weight_cpu.size * weight_cpu.itemsize),
        "ref_bytes": int(ref_cpu.size * ref_cpu.itemsize),
        "hidden_absmax": float(hidden_cast.float().abs().max()),
        "weight_absmax": float(weight_cast.float().abs().max()),
        "ref_absmax": float(ref_cast.float().abs().max()),
    }
    with open(os.path.join(OUT_DIR, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
