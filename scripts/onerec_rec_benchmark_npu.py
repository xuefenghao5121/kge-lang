import json
import multiprocessing as mp
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

MODEL_PATH = os.environ.get("ONEREC_MODEL_PATH", "/mnt/workspace/models/OpenOneRec--OneRec-1.7B")
DEVICE = "npu:0"
SID_BLOCK = "<|sid_begin|><s_a_340><s_b_6566><s_c_5603><|sid_end|>"
GEN_TOKENS = int(os.environ.get("GEN_TOKENS", "16"))


def make_prompt(num_items):
    history = SID_BLOCK * num_items
    return (
        "用户最近观看的视频序列为："
        + history
        + "。请根据用户历史兴趣，推荐用户下一个最可能观看的视频。"
    )


def build_text(tokenizer, prompt):
    messages = [{"role": "user", "content": prompt}]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except Exception:
        return prompt


def load_model():
    import torch
    import torch_npu
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(1)
    torch.npu.set_device(0)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
    ).to(DEVICE)
    model.eval()
    return tokenizer, model


def run_batch_single(gen_tokens, var_items=None):
    import torch
    tokenizer, model = load_model()
    if var_items is None:
        prompts = [make_prompt(8)]
    else:
        prompts = [make_prompt(n) for n in var_items]
    texts = [build_text(tokenizer, p) for p in prompts]
    inputs = tokenizer(texts, return_tensors="pt", padding=True).to(DEVICE)
    input_tokens = int(inputs.input_ids.shape[1])
    padded_total = int(inputs.input_ids.numel())
    with torch.no_grad():
        _ = model.generate(**inputs, max_new_tokens=4, do_sample=False)
    torch.npu.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=gen_tokens, do_sample=False)
    torch.npu.synchronize()
    dt = time.perf_counter() - t0
    new_tokens_per_row = int(out.shape[1] - inputs.input_ids.shape[1])
    total_gen = len(prompts) * new_tokens_per_row
    return {
        "mode": "single_process_batch",
        "batch_size": len(prompts),
        "var_items": var_items,
        "input_padded_tokens": padded_total,
        "max_input_len": input_tokens,
        "generated_tokens": total_gen,
        "gen_per_request": new_tokens_per_row,
        "wall_s": dt,
        "throughput_tok_per_s": total_gen / dt,
        "sample_output": tokenizer.decode(
            out[0][inputs.input_ids.shape[1]:], skip_special_tokens=False
        )[:200],
    }


def worker(worker_id, prompts, gen_tokens, barrier, q):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch
    tokenizer, model = load_model()
    texts = [build_text(tokenizer, p) for p in prompts]
    barrier.wait()
    torch.npu.synchronize()
    t_start = time.perf_counter()
    per_req = []
    total_gen = 0
    for text in texts:
        inputs = tokenizer(text, return_tensors="pt").to(DEVICE)
        torch.npu.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=gen_tokens, do_sample=False)
        torch.npu.synchronize()
        dt = time.perf_counter() - t0
        gen = int(out.shape[0] and (out.shape[1] - inputs.input_ids.shape[1]))
        total_gen += gen
        per_req.append(dt)
    finish = time.perf_counter()
    q.put({"worker": worker_id, "start": t_start, "finish": finish,
           "per_req_dt_s": per_req, "generated": total_gen})


def run_multiprocess(prompts, gen_tokens, num_workers):
    ctx = mp.get_context("spawn")
    chunks = [[] for _ in range(num_workers)]
    for i, p in enumerate(prompts):
        chunks[i % num_workers].append(p)
    barrier = ctx.Barrier(num_workers)
    q = ctx.Queue()
    t_load0 = time.perf_counter()
    procs = [
        ctx.Process(target=worker, args=(i, chunks[i], gen_tokens, barrier, q))
        for i in range(num_workers)
    ]
    for p in procs:
        p.start()
    results = [q.get() for _ in range(num_workers)]
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"worker exit {p.exitcode}")
    starts = [r["start"] for r in results]
    finishes = [r["finish"] for r in results]
    wall = max(finishes) - min(starts)
    total_gen = sum(r["generated"] for r in results)
    return {
        "mode": "relation_parallel_workers",
        "workers": num_workers,
        "requests": len(prompts),
        "var_items": None,
        "generated_tokens": total_gen,
        "wall_s": wall,
        "throughput_tok_per_s": total_gen / wall,
        "worker_requests": [len(c) for c in chunks],
        "worker_wall_s": [round(r["finish"] - r["start"], 4) for r in results],
        "worker_total_dt_s": [round(sum(r["per_req_dt_s"]), 4) for r in results],
        "startup_s": max(starts) - t_load0,
    }


def main():
    out = []
    # A. single request real recommendation generation
    r = run_batch_single(GEN_TOKENS, var_items=None)
    out.append(r)
    print(json.dumps(r), flush=True)

    # B. equal-length batching B=2/4/8
    for b in (2, 4, 8):
        import torch
        tokenizer, model = load_model()
        prompts = [make_prompt(8) for _ in range(b)]
        texts = [build_text(tokenizer, p) for p in prompts]
        inputs = tokenizer(texts, return_tensors="pt", padding=True).to(DEVICE)
        with torch.no_grad():
            _ = model.generate(**inputs, max_new_tokens=4, do_sample=False)
        torch.npu.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            o = model.generate(**inputs, max_new_tokens=GEN_TOKENS, do_sample=False)
        torch.npu.synchronize()
        dt = time.perf_counter() - t0
        gen = b * int(o.shape[1] - inputs.input_ids.shape[1])
        row = {
            "mode": "single_process_batch_equal_len",
            "batch_size": b,
            "prompts_items": 8,
            "generated_tokens": gen,
            "wall_s": dt,
            "throughput_tok_per_s": gen / dt,
        }
        out.append(row)
        print(json.dumps(row), flush=True)
        del model

    # C. variable-length user histories: padded batching vs relation workers
    var_items = [int(x) for x in os.environ.get("VAR_ITEMS", "1,2,4,8,16,32,64,128").split(",")]
    r_var_batch = run_batch_single(GEN_TOKENS, var_items=var_items)
    out.append(r_var_batch)
    print(json.dumps(r_var_batch), flush=True)

    prompts = [make_prompt(n) for n in var_items]
    for w in (1, 2, 4, 8):
        rp = run_multiprocess(prompts, GEN_TOKENS, w)
        rp["var_items"] = var_items
        out.append(rp)
        print(json.dumps(rp), flush=True)

    if os.environ.get("RESULT_JSON"):
        with open(os.environ["RESULT_JSON"], "w") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
