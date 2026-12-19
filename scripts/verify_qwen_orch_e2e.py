import json
import os

import numpy as np
import torch
import torch_npu
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = os.environ.get("QWEN_MODEL_PATH", "/mnt/workspace/models/Qwen2.5-1.5B-Instruct")
WORKLOAD_DIR = os.environ.get("QWEN_WORKLOAD_DIR", "/mnt/workspace/models/qwen_relation_workload_Q128_T4")
DEVICE = "npu:0"


def main():
    torch.npu.set_device(0)
    meta = json.load(open(os.path.join(WORKLOAD_DIR, "meta.json")))
    ids = json.load(open(os.path.join(WORKLOAD_DIR, "input_ids.json")))
    total_tokens = len(ids)
    n_out = int(meta["N"])
    kge_path = os.environ.get("KGE_OUT_BIN", os.path.join(WORKLOAD_DIR, "kge_out.bin"))
    if meta.get("dtype") == "bfloat16":
        arr = np.fromfile(kge_path, dtype=np.uint16)
        assert arr.size == total_tokens * n_out, (arr.size, total_tokens, n_out)
        kge_gate = torch.from_numpy(arr).view(torch.bfloat16).reshape(total_tokens, n_out).to(DEVICE)
    else:
        arr = np.fromfile(kge_path, dtype=np.float16)
        assert arr.size == total_tokens * n_out, (arr.size, total_tokens, n_out)
        kge_gate = torch.from_numpy(arr.reshape(total_tokens, n_out)).to(torch.bfloat16).to(DEVICE)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True
    ).to(DEVICE)
    model.eval()
    input_ids = torch.tensor([ids], dtype=torch.long, device=DEVICE)

    with torch.no_grad():
        base = model(input_ids=input_ids, use_cache=False).logits

    gate_mod = model.model.layers[0].mlp.gate_proj

    def hook(module, inputs, output):
        x = inputs[0]
        if x.shape[0] == 1 and x.shape[1] == total_tokens:
            return kge_gate.unsqueeze(0)
        return output

    handle = gate_mod.register_forward_hook(hook)
    with torch.no_grad():
        repl = model(input_ids=input_ids, use_cache=False).logits
    handle.remove()

    diff = (repl.float() - base.float()).abs()
    base_top = base[:, -1, :].argmax(-1)
    repl_top = repl[:, -1, :].argmax(-1)
    print(f"total_tokens={total_tokens} n_out={n_out} kge_out_bin={kge_path}")
    print(f"logits_max_abs_diff={diff.max().item():.6f} mean_abs_diff={diff.mean().item():.6f}")
    print(f"last_token_top1_match={bool((base_top == repl_top).all().item())} "
          f"base_top1={tokenizer.decode([int(base_top[0])])!r} "
          f"kge_top1={tokenizer.decode([int(repl_top[0])])!r}")

    def gen_text(use_kge):
        h = gate_mod.register_forward_hook(hook) if use_kge else None
        try:
            with torch.no_grad():
                out = model.generate(
                    input_ids=input_ids, max_new_tokens=8, do_sample=False, use_cache=True
                )
            return tokenizer.decode(out[0][total_tokens:], skip_special_tokens=True), out[0][total_tokens:].tolist()
        finally:
            if h is not None:
                h.remove()

    base_txt, base_ids = gen_text(False)
    kge_txt, kge_ids = gen_text(True)
    print(f"gen8_base_ids={base_ids} gen8_kge_ids={kge_ids} match={base_ids == kge_ids}")
    print(f"gen8_base={base_txt!r}")
    print(f"gen8_kge ={kge_txt!r}")


if __name__ == "__main__":
    main()
