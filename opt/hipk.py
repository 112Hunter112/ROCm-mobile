#!/usr/bin/env python3
"""
hipk.py: write GPU kernels in C++, compile them at runtime, launch them
through the HIP *module* API (the twin of CUDA's driver API:
cuModuleLoadData / cuLaunchKernel), and race them against PyTorch.

  python hipk.py check        find the HIP runtime + hiprtc PyTorch is using
  python hipk.py gemv         fp16 matrix-vector (LLM decode at batch 1):
                              rocBLAS (torch) vs our kernel
  python hipk.py int8         int8 weights: naive torch dequant vs our FUSED kernel
  python hipk.py malloc       raw hipMalloc/hipFree vs PyTorch's caching allocator
  python hipk.py launch       10 vs 10000 launches of our kernel (pair with Nooks stats)

Options: --n ROWS --k COLS (default 16384 x 8192: fp16 W = 256 MiB, int8 W = 128 MiB,
both bigger than the 96 MB Infinity Cache, so we measure VRAM, not cache).

Layers you touch, top to bottom:
  Python (this file) -> ctypes -> hiprtc (C++ -> GPU code object)
  -> libamdhip64 hipModuleLoadData / hipModuleLaunchKernel
  -> user-mode queue + doorbell (no syscall) -> GPU
"""
import argparse
import ctypes as C
import os
import time

import torch

# ------------------------------------------------------------ the C++ kernels
SRC = r"""
typedef _Float16 h8  __attribute__((ext_vector_type(8)));    // 8 halves  = 16 bytes
typedef signed char c16 __attribute__((ext_vector_type(16)));  // 16 int8   = 16 bytes

// Block-wide sum of one float per thread, through shared memory (LDS).
