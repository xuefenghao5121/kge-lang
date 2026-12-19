import json
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

MODEL_PATH = os.environ.get("QWEN_MODEL_PATH", "/mnt/workspace/models/Qwen2.5-1.5B-Instruct")
PROMPT = "用 Python 写一个快速排序函数，并用注释说明每一行。"


def main():
    import torch
    import torch_npu
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(1)
    torch.npu.set_device(0)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True
    ).to("npu:0")
    model.eval()

    messages = [{"role": "user", "content": PROMPT}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    max_new = int(os.environ.get("GEN_TOKENS", "32"))
    batches = [int(x) for x in os.environ.get("BATCHES", "1,2,4,8").split(",")]
    out_rows = []
    for b in batches:
        inputs = tokenizer([text] * b, return_tensors="pt").to("npu:0")
        with torch.no_grad():
            _ = model.generate(**inputs, max_new_tokens=4, do_sample=False)
        torch.npu.synchronize()
        best = None
        for _ in range(2):
            torch.npu.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
            torch.npu.synchronize()
            dt = time.perf_counter() - t0
            if best is None or dt < best:
                best = dt
        in_len = int(inputs.input_ids.shape[1])
        gen_len = int(out.shape[1]) - in_len
        total_tokens = b * gen_len
        row = {
            "batch_size": b,
            "max_new_tokens": max_new,
            "gen_tokens_per_request": gen_len,
            "total_tokens": total_tokens,
            "wall_s": best,
            "throughput_tok_per_s": total_tokens / best,
            "per_request_equiv_tok_per_s": gen_len / best,
        }
        out_rows.append(row)
        print(json.dumps(row), flush=True)
    if os.environ.get("RESULT_JSON"):
        with open(os.environ["RESULT_JSON"], "w") as f:
            json.dump(out_rows, f, indent=2)


if __name__ == "__main__":
    main()
