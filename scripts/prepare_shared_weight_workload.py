import os
import shutil
import numpy as np
import torch
import torch.nn.functional as F
import torch_npu

SRC = "/mnt/workspace/models/qwen_moe_workload"
DST = "/mnt/workspace/models/qwen_moe_shared_workload"
E = 4
K = 1536
NE = 2240

os.makedirs(DST, exist_ok=True)
for name in ("requests.txt", "route.bin", "input.bin", "desc_meta.txt"):
    src = os.path.join(SRC, name)
    if os.path.exists(src):
        shutil.copyfile(src, os.path.join(DST, name))
for e in range(E):
    d = os.path.join(DST, f"expert_{e}")
    os.makedirs(d, exist_ok=True)
    for name in ("gate.bin", "up.bin", "down.bin"):
        shutil.copyfile(os.path.join(SRC, "expert_0", name),
                        os.path.join(d, name))
with open(os.path.join(DST, "weight_groups.txt"), "w") as f:
    f.write("\n".join(["0"] * E) + "\n")

hidden_np = np.fromfile(os.path.join(SRC, "input.bin"), dtype=np.uint16).reshape(-1, K)
route = np.fromfile(os.path.join(SRC, "route.bin"), dtype=np.int32)


def load_w(name, shape):
    a = np.fromfile(os.path.join(SRC, "expert_0", f"{name}.bin"), dtype=np.uint16).reshape(shape)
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


def bf16_to_f(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


ref0 = np.fromfile(os.path.join(SRC, "expert_0", "ref.bin"), dtype=np.uint16)
our0 = np.fromfile(os.path.join(DST, "expert_0", "ref.bin"), dtype=np.uint16)
print("shared workload ready, expert_0 maxerr:", float(np.max(np.abs(bf16_to_f(ref0) - bf16_to_f(our0)))))
