#!/usr/bin/env python3
"""
whichkernel.py: what GPU kernel did the library actually run?
torch.profiler lists every kernel launched, with its GPU time. This is how you
debug "the vendor library is slow": find out WHICH kernel it picked.
"""
import torch
from rocm_guard import check_gpu
from torch.profiler import profile, ProfilerActivity


def show(title, f, iters=5):
    check_gpu()
    for _ in range(2):
        f()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        for _ in range(iters):
            f()
        torch.cuda.synchronize()
    print(f"\n== {title}")
    ev = [e for e in p.key_averages() if e.device_type.name == "CUDA" or getattr(e, "self_device_time_total", 0) > 0]
    ev.sort(key=lambda e: -getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0)))
    for e in ev[:4]:
        t = getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0))
        print(f"  {t / max(e.count, 1) / 1e3:9.2f} ms/call  x{e.count:<3} {e.key[:150]}")


if __name__ == "__main__":
    check_gpu()
    N, K = 16384, 8192
    W = torch.randn(N, K, device="cuda", dtype=torch.float16) * 0.02
    x1 = torch.randn(K, device="cuda", dtype=torch.float16)
    x2 = x1[None, :]
    x8 = torch.randn(8, K, device="cuda", dtype=torch.float16)
    lin = torch.nn.functional.linear
    show("fp16 W @ x (1-D vector)", lambda: W @ x1)
    show("fp16 F.linear(x[1,K], W)", lambda: lin(x2, W))
    show("fp16 F.linear(x[8,K], W)", lambda: lin(x8, W))
    A = torch.randn(2048, 2048, device="cuda")
    B = torch.randn(2048, 2048, device="cuda")
    show("fp32 GEMM 2048^3 (rocBLAS)", lambda: A @ B)
