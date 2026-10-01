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
from torch.profiler import ProfilerActivity, profile
from transformers import AutoModelForCausalLM

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def sync():
    if DEV == "cuda":
        torch.cuda.synchronize()
