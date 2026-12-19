#!/usr/bin/env python3
"""Apply local simulator workarounds to a copied dav_2201 libnpu_drv.so.

Usage:
    python3 ge/apply_sim_patches.py /tmp/opencode/sim_b4/lib/libnpu_drv.so

Patches:
1. Ascend910B4 has 20 AIC / 40 AIV (simulator config originally used 24/48):
   - 0x5fa8: mov x1,#0x30 -> mov x1,#0x28
   - 0x6060: mov x1,#0x18 -> mov x1,#0x14
2. Driver stub halSqCqFree type 0 did not release SQ IDs; GE's temporary stream
   allocated SQ4, then run_graph allocated SQ5 which stars did not service.
   Redirect the type-0 branch at 0x6760 to the existing drvIdFree path at 0x67b0.
"""
import argparse
import struct

PATCHES = {
    0x5FA8: bytes.fromhex("010580d2"),
    0x6060: bytes.fromhex("810280d2"),
    0x6760: struct.pack("<I", 0x14000014),  # b 0x67b0
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lib")
    args = ap.parse_args()
    data = bytearray(open(args.lib, "rb").read())
    for off, new in PATCHES.items():
        if len(data) < off + len(new):
            raise SystemExit(f"file too small for patch at {off:#x}")
        data[off:off + len(new)] = new
        print(f"patched {off:#x}: {new.hex()}")
    open(args.lib, "wb").write(data)


if __name__ == "__main__":
    main()
