#!/usr/bin/env python3
"""
llm_opt.py: optimize a small LLM on a 12 GB AMD GPU, one change at a time.

Each config changes ONE thing from the one before, so every speedup has a cause.
For each run we split the work the way a serving engineer does:
  prefill (TTFT)  process the whole prompt at once: big matmuls, compute-bound
  decode          one token per step: re-reads every weight, memory-bound
and we compute how close decode gets to the bandwidth roofline:
  achieved GB/s = weight bytes x decode steps/s   (vs 384 GB/s peak on a 6800M)

Run (inside the venv, with the ROCm env vars set):
  python llm_opt.py                                   # default model + configs
  python llm_opt.py --model Qwen/Qwen2.5-1.5B-Instruct --batches 1 8 32
  python llm_opt.py --configs fp16-sdpa compile       # just some configs
Writes results.md next to the script.
"""
import argparse
import os
import time

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM

DEV = "cuda" if torch.cuda.is_available() else "cpu"
PEAK_BW = 384e9


def sync():
    if DEV == "cuda":
        torch.cuda.synchronize()


# ---------------------------------------------------------------- int8 weights
class Int8Linear(nn.Module):
    """Weight-only int8: each output row keeps int8 values plus one fp16 scale.
    w_int8 = round(w / scale), scale = max|row| / 127. Memory per weight: 1 byte.
    The forward pass here dequantizes in plain PyTorch, so it materializes an
    fp16 copy every call. That saves memory but NOT time. Real speedups need a
    fused kernel that reads int8 straight from VRAM (llama.cpp, vLLM, Marlin)."""
