#!/usr/bin/env python3
"""
prof.py: what one decode step of a small LLM actually runs on the GPU.

Prefill once, then profile N single-token decode steps and report:
  - GPU kernels launched per token (each one = a packet in the user-mode queue)
  - which kernels take the GPU time (matmul? attention? tiny elementwise ops?)
  - CPU time per step vs GPU time per step (is the GPU waiting on Python?)
Writes trace.json: open it at https://ui.perfetto.dev to see the timeline.

Run:  python prof.py                      (Qwen2.5-0.5B, fp16, batch 1)
      python prof.py --batch 8 --steps 16
"""
import argparse
import time

import torch
from rocm_guard import check_gpu
from torch.profiler import ProfilerActivity, profile
from transformers import AutoModelForCausalLM

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def sync():
    if DEV == "cuda":
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--prompt-len", type=int, default=64)
    ap.add_argument("--steps", type=int, default=8)
    a = ap.parse_args()
    if DEV == "cuda":
        check_gpu()

    dt = torch.float16 if DEV == "cuda" else torch.float32
    try:
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dt)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dt)
    model = model.to(DEV).eval()
    ids = torch.randint(10, min(model.config.vocab_size, 30000), (a.batch, a.prompt_len), device=DEV)

    def decode(n):
        with torch.no_grad():
            out = model(input_ids=ids, use_cache=True)          # prefill
            pkv, nxt = out.past_key_values, out.logits[:, -1:].argmax(-1)
            sync()
            t = time.perf_counter()
            for _ in range(n):                                  # decode, one token at a time
                out = model(input_ids=nxt, past_key_values=pkv, use_cache=True)
                pkv, nxt = out.past_key_values, out.logits[:, -1:].argmax(-1)
            sync()
            return (time.perf_counter() - t) / n

    decode(4)                                                   # warm-up
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if DEV == "cuda" else [])
    with profile(activities=acts) as prof:
        step = decode(a.steps)

    # kernels = events that ran on the device (ROCm reports them as "CUDA")
    kern = [e for e in prof.events()
            if str(getattr(e, "device_type", "")).endswith(("CUDA", "PrivateUse1"))]
    gpu_us = sum(e.device_time if hasattr(e, "device_time") else e.cuda_time for e in kern)
    per = max(a.steps, 1)
    print(f"\n{a.model} | batch {a.batch} | {DEV}")
    print(f"wall time per decode step : {step * 1e3:8.2f} ms   (profiler adds some overhead)")
    if kern:
        # the profile also contains the prefill; subtract by counting only the steps' share
        print(f"GPU kernels in profile    : {len(kern)}  (~{len(kern) / (per + 1):.0f} per forward pass)")
        print(f"GPU busy time per step    : {gpu_us / (per + 1) / 1e3:8.2f} ms")
        print("If GPU busy << wall time, the GPU is idle waiting on Python/launches.")

    try:
        table = prof.key_averages().table(sort_by="device_time_total", row_limit=15)
    except Exception:
        table = prof.key_averages().table(sort_by="cuda_time_total", row_limit=15)
    print(table)
    prof.export_chrome_trace("trace.json")
    print("wrote trace.json -> open at https://ui.perfetto.dev")


if __name__ == "__main__":
    main()
