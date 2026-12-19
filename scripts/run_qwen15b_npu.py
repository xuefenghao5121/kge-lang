import os
import time

import torch
import torch_npu
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = os.environ.get("QWEN_MODEL_PATH", "/mnt/workspace/models/Qwen2.5-1.5B-Instruct")
DEVICE = "npu:0"


def build_inputs(tokenizer, prompt):
    messages = [{"role": "user", "content": prompt}]
    if getattr(tokenizer, "chat_template", None):
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        text = prompt
    return tokenizer(text, return_tensors="pt").to(DEVICE), text


def main():
    torch.npu.set_device(0)
    print("torch:", torch.__version__, "torch_npu:", torch_npu.__version__, flush=True)
    print("device_count:", torch.npu.device_count(), "device_name:", torch.npu.get_device_name(0), flush=True)

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    model = model.to(DEVICE)
    model.eval()
    torch.npu.synchronize()
    load_s = time.perf_counter() - t0
    p = next(model.parameters())
    print(f"model_loaded: {load_s:.2f}s dtype={p.dtype} device={p.device}", flush=True)
    try:
        print(f"npu_memory_allocated_MB: {torch.npu.memory_allocated() / 1024 / 1024:.1f}", flush=True)
    except Exception as e:
        print("memory_query_failed:", e, flush=True)

    prompts = [
        ("short", "请用一句话解释什么是稀疏注意力（Sparse Attention）。"),
        ("code", "用 Python 写一个快速排序函数，并用注释说明每一行。"),
    ]
    for name, prompt in prompts:
        inputs, raw = build_inputs(tokenizer, prompt)
        input_tokens = inputs.input_ids.shape[1]
        print(f"=== prompt={name} input_tokens={input_tokens} ===", flush=True)
        print("PROMPT:", prompt, flush=True)

        with torch.no_grad():
            _ = model.generate(**inputs, max_new_tokens=16, do_sample=False)
        torch.npu.synchronize()

        for max_new in (32, 128):
            torch.npu.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
            torch.npu.synchronize()
            dt = time.perf_counter() - t0
            gen = out[0][inputs.input_ids.shape[1]:]
            ntok = int(gen.shape[0])
            ans = tokenizer.decode(gen, skip_special_tokens=True)
            print(
                f"RESULT prompt={name} max_new={max_new} gen_tokens={ntok} "
                f"time={dt:.3f}s tok_per_s={ntok / dt:.2f}",
                flush=True,
            )
            print("OUTPUT:", ans, flush=True)


if __name__ == "__main__":
    main()
