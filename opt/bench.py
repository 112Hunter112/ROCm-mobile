#!/usr/bin/env python3
"""
bench.py: GPU optimization lab for the RX 6800M (gfx1031, RDNA2).

Each experiment measures one idea that decides how fast a small model runs:
  info     what the GPU is and its peak numbers
  bw       memory bandwidth vs size (VRAM, Infinity Cache, PCIe)
  roofline matmul speed vs size: memory-bound -> compute-bound
  batch    the batching curve (why serving many users at once is ~free)
  launch   kernel launch overhead, and how graphs remove it
  alloc    PyTorch's caching allocator (ties to Nooks: few big KFD allocs)
  llm      a real small LLM: tokens/s vs batch, fp16 vs fp32, vs the bound

Run:  HSA_OVERRIDE_GFX_VERSION=10.3.0 HIP_VISIBLE_DEVICES=0 python bench.py all
      python bench.py batch          (one experiment)
      python bench.py llm --model Qwen/Qwen2.5-0.5B-Instruct
      add --pause to stop at the end so you can read the Nooks debugfs files
"""
import argparse
import time

import torch

DEV = "cuda" if torch.cuda.is_available() else "cpu"   # ROCm shows up as "cuda"

# RX 6800M peaks (spec sheet; laptop clocks vary, treat as ballpark)
PEAK_BW = 384e9        # 192-bit bus x 16 Gbps GDDR6 = 384 GB/s
PEAK_FP32 = 11.8e12    # 40 CUs x 64 lanes x 2 (FMA) x ~2.3 GHz
PEAK_FP16 = 2 * PEAK_FP32   # RDNA2 packed math: 2 fp16 per lane. No matrix cores.


def sync():
    if DEV == "cuda":
        torch.cuda.synchronize()


def timeit(fn, iters=20, warmup=3):
    """Average seconds per call. GPU work is async: launch returns at once,
    so we must synchronize before reading the clock, or we time nothing."""
    for _ in range(warmup):
        fn()
    sync()
    t = time.perf_counter()
    for _ in range(iters):
        fn()
    sync()
    return (time.perf_counter() - t) / iters


def hdr(title):
    print(f"\n=== {title} " + "=" * max(0, 60 - len(title)))


# ---------------------------------------------------------------- info
def exp_info(a):
    hdr("info")
    print("torch", torch.__version__, "| hip", getattr(torch.version, "hip", None))
    if DEV == "cpu":
        print("NO GPU visible. Check HSA_OVERRIDE_GFX_VERSION and groups.")
        return
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"[{i}] {p.name}  arch={getattr(p, 'gcnArchName', '?')}  "
              f"vram={p.total_memory / 2**30:.1f} GiB  CUs={p.multi_processor_count}")
    print(f"ballpark peaks: {PEAK_BW / 1e9:.0f} GB/s, "
          f"{PEAK_FP32 / 1e12:.1f} TFLOPS fp32, {PEAK_FP16 / 1e12:.1f} TFLOPS fp16")
    print(f"ridge point fp16 = {PEAK_FP16 / PEAK_BW:.0f} FLOP/byte "
          "(below this you are memory-bound)")


# ---------------------------------------------------------------- bandwidth
