import os
import time

import torch
import torch_npu
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

MODEL_PATH = os.environ.get("QWEN_MODEL_PATH", "/mnt/workspace/models/Qwen2.5-1.5B-Instruct")
DEVICE = "npu:0"


def main():
    torch.npu.set_device(0)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True
    ).to(DEVICE)
    model.eval()

    messages = [{"role": "user", "content": "请用三句话介绍稀疏注意力。"}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(DEVICE)
    input_tokens = inputs.input_ids.shape[1]

    with torch.no_grad():
        out = model(**inputs, use_cache=True)
    cache = out.past_key_values
    next_id = out.logits[:, -1].argmax(-1, keepdim=True)
    torch.npu.synchronize()

    steps = int(os.environ.get("PROFILE_STEPS", "32"))
    enqueue_times = []
    t_total0 = time.perf_counter()
    for _ in range(steps):
        torch.npu.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model(input_ids=next_id, past_key_values=cache, use_cache=True)
        t1 = time.perf_counter()
        enqueue_times.append(t1 - t0)
        next_id = out.logits[:, -1].argmax(-1, keepdim=True)
    torch.npu.synchronize()
    total = time.perf_counter() - t_total0

    enqueue_times.sort()
    med = enqueue_times[len(enqueue_times) // 2]
    print(f"input_tokens={input_tokens} decode_steps={steps}")
    print(f"per_step_host_enqueue_ms: min={enqueue_times[0]*1e3:.3f} median={med*1e3:.3f} max={enqueue_times[-1]*1e3:.3f}")
    print(f"total_e2e_ms={total*1e3:.3f} per_step_e2e_ms={total/steps*1e3:.3f}")
    print(f"host_share_of_e2e={med/total*steps:.4f}")


if __name__ == "__main__":
    main()
