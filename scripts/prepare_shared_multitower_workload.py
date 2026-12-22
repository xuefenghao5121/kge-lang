import json
import os
import shutil

import numpy as np
import torch
import torch.nn.functional as F
import torch_npu

SRC = os.environ.get("SHARED_SRC_ROOT", "/mnt/workspace/models/qwen_moe_shared_workload")
DST = os.environ.get("SHARED_MULTITOWER_ROOT", "/mnt/workspace/models/qwen_multitower_shared_workload")
E = 4
K = 1536
NE = 2240

os.makedirs(DST, exist_ok=True)
for name in ("requests.txt", "input.bin", "desc_meta.txt"):
    src = os.path.join(SRC, name)
    if os.path.exists(src):
        shutil.copyfile(src, os.path.join(DST, name))
route = np.fromfile(os.path.join(SRC, "route.bin"), dtype=np.int32)
route = np.where(route >= E, 0, route).astype(np.int32)
route.tofile(os.path.join(DST, "route.bin"))
for e in range(E):
    d = os.path.join(DST, f"expert_{e}")
    os.makedirs(d, exist_ok=True)
    for name in ("gate.bin", "up.bin", "down.bin"):
        shutil.copyfile(os.path.join(SRC, "expert_0", name), os.path.join(d, name))
with open(os.path.join(DST, "weight_groups.txt"), "w") as f:
    f.write("\n".join(["0"] * E) + "\n")

hidden_np = np.fromfile(os.path.join(SRC, "input.bin"), dtype=np.uint16).reshape(-1, K)
route = np.fromfile(os.path.join(DST, "route.bin"), dtype=np.int32)


def load_w(name, shape):
    a = np.fromfile(os.path.join(DST, "expert_0", f"{name}.bin"), dtype=np.uint16).reshape(shape)
    return torch.from_numpy(a.astype(np.int16)).view(torch.bfloat16).to("npu:0")


gate_bin = load_w("gate", (K, NE))
up_bin = load_w("up", (K, NE))
down_bin = load_w("down", (NE, K))
hidden = torch.from_numpy(hidden_np.astype(np.int16)).view(torch.bfloat16).to("npu:0")
with torch.no_grad():
    for e in range(E):
        idx = np.where(route == e)[0]
        x = hidden[torch.tensor(idx, dtype=torch.long, device="npu:0")]
        g = x @ gate_bin
        u = x @ up_bin
        y = (F.silu(g) * u) @ down_bin
        torch.npu.synchronize()
        y.to(torch.bfloat16).contiguous().view(torch.uint16).cpu().numpy().tofile(
            os.path.join(DST, f"expert_{e}", "ref.bin"))
meta = {
    "component": "shared-weight multi-tower dense MLP (4 towers, shared weight storage)",
    "E": E, "K": K, "NE": NE,
    "total_tokens": int(route.size),
    "expert_counts": [int((route == e).sum()) for e in range(E)],
    "shared_weights": True,
}
json.dump(meta, open(os.path.join(DST, "meta.json"), "w"), indent=2)
print(json.dumps(meta))
