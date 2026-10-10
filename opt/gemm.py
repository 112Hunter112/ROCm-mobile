#!/usr/bin/env python3
"""
gemm.py: write a matrix-multiply kernel in HIP C++ and optimize it step by step,
the same ladder as Simon Boehm's CUDA worklog and seb-v's RDNA3 post, on your GPU.

  K1 naive         one thread per C element, threads walk DOWN rows of A (uncoalesced)
  K2 coalesced     same math, neighbouring threads take neighbouring columns
  K3 LDS tiling    16x16 tiles of A and B staged in shared memory (LDS), reused 16x
  K4 reg 4x4       64x64 block tile, each thread keeps a 4x4 patch of C in registers
  K5 reg 8x8+vec   128x128 block tile, 8x8 per thread, 16-byte vector loads
  rocBLAS          torch.matmul, the vendor library

Each step reports TFLOPS, % of peak at the CURRENT clock, registers per thread,
and correctness against torch. FP32, square N (default 2048: 17 GFLOP per call).

Run:  python gemm.py            python gemm.py --n 1024 --only K4 K5
"""
import argparse
import ctypes as C
import time

import torch

import hipk                      # reuse: library loading, hiprtc compile, error checks

SRC = r"""
#define IDX(r, c, ld) ((size_t)(r) * (ld) + (c))
typedef float f4 __attribute__((ext_vector_type(4)));

// K1: x -> row. Neighbouring threads read A from different rows (stride K) and
// write C with stride N: every load is its own memory transaction.
extern "C" __global__ void k1_naive(const float* A, const float* B, float* Cm, int M, int N, int K) {
    int row = blockIdx.x * 16 + threadIdx.x;
    int col = blockIdx.y * 16 + threadIdx.y;
    float s = 0.f;
    for (int k = 0; k < K; ++k) s += A[IDX(row, k, K)] * B[IDX(k, col, N)];
    Cm[IDX(row, col, N)] = s;
}

// K2: x -> col. A wavefront now reads one A value (broadcast) and a contiguous
// run of B, and writes a contiguous run of C: coalesced.
extern "C" __global__ void k2_coalesced(const float* A, const float* B, float* Cm, int M, int N, int K) {
    int col = blockIdx.x * 16 + threadIdx.x;
    int row = blockIdx.y * 16 + threadIdx.y;
    float s = 0.f;
    for (int k = 0; k < K; ++k) s += A[IDX(row, k, K)] * B[IDX(k, col, N)];
    Cm[IDX(row, col, N)] = s;
}

// K3: stage a 16x16 tile of A and of B in LDS; each value fetched from VRAM is
// used 16 times from LDS. Global traffic drops 16x.
extern "C" __global__ void k3_lds(const float* A, const float* B, float* Cm, int M, int N, int K) {
    __shared__ float As[16][16];
    __shared__ float Bs[16][17];                       // +1 column: avoid LDS bank conflicts
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * 16 + ty, col = blockIdx.x * 16 + tx;
    float s = 0.f;
    for (int k0 = 0; k0 < K; k0 += 16) {
        As[ty][tx] = A[IDX(row, k0 + tx, K)];
        Bs[ty][tx] = B[IDX(k0 + ty, col, N)];
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 16; ++k) s += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }
    Cm[IDX(row, col, N)] = s;
}

// K4: block computes 64x64 of C; each of 256 threads keeps a 4x4 patch in
// registers. Per k step a thread does 16 FMAs for 8 LDS reads (was 1 for 2).
