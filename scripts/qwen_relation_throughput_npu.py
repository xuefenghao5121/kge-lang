import json
import multiprocessing as mp
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

MODEL_PATH = os.environ.get("QWEN_MODEL_PATH", "/mnt/workspace/models/Qwen2.5-1.5B-Instruct")
PROMPT = "用 Python 写一个快速排序函数，并用注释说明每一行。"


def worker(idx, max_new_tokens, barrier, result_q):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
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
    inputs = tokenizer(text, return_tensors="pt").to("npu:0")

    with torch.no_grad():
        _ = model.generate(**inputs, max_new_tokens=4, do_sample=False)
    torch.npu.synchronize()

    barrier.wait()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    torch.npu.synchronize()
    dt = time.perf_counter() - t0
    generated = int(out.shape[1] - inputs.input_ids.shape[1])
    result_q.put({"idx": idx, "dt": dt, "generated": generated, "finish": time.time()})


def run_parallel(num_workers, max_new_tokens):
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(num_workers)
    q = ctx.Queue()
    procs = [
        ctx.Process(target=worker, args=(i, max_new_tokens, barrier, q))
        for i in range(num_workers)
    ]
    t_spawn_wall = time.time()
    for p in procs:
        p.start()
    results = []
    for _ in range(num_workers):
        results.append(q.get())
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"worker exit {p.exitcode}")
    starts = [r["finish"] - r["dt"] for r in results]
    wall_exact = max(r["finish"] for r in results) - min(starts)
    total_gen = sum(r["generated"] for r in results)
    return {
        "workers": num_workers,
        "max_new_tokens": max_new_tokens,
        "per_worker_dt_s": [round(r["dt"], 4) for r in results],
        "generated_per_worker": [r["generated"] for r in results],
        "total_generated": total_gen,
        "wall_s": wall_exact,
        "throughput_tok_per_s": total_gen / wall_exact,
        "startup_s": min(starts) - t_spawn_wall,
    }


def main():
    max_new = int(os.environ.get("GEN_TOKENS", "32"))
    worker_list = [int(x) for x in os.environ.get("WORKERS", "1,2,4").split(",")]
    out = []
    for w in worker_list:
        if w == 1:
            # single process baseline through the same worker path
            res = run_parallel(1, max_new)
        else:
            res = run_parallel(w, max_new)
        out.append(res)
        print(json.dumps(res), flush=True)
    if os.environ.get("RESULT_JSON"):
        with open(os.environ["RESULT_JSON"], "w") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
