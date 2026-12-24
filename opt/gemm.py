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
from rocm_guard import check_gpu, device_path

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
extern "C" __global__ void __launch_bounds__(256)
k4_reg4(const float* A, const float* B, float* Cm, int M, int N, int K) {
    __shared__ float As[16][64];                       // [k][m]  (A stored transposed)
    __shared__ float Bs[16][64];                       // [k][n]
    int tx = threadIdx.x, ty = threadIdx.y, t = ty * 16 + tx;
    int bm = blockIdx.y * 64, bn = blockIdx.x * 64;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < K; k0 += 16) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) { int e = t + i * 256, r = e / 16, c = e % 16;
            As[c][r] = A[IDX(bm + r, k0 + c, K)]; }
        #pragma unroll
        for (int i = 0; i < 4; ++i) { int e = t + i * 256, r = e / 64, c = e % 64;
            Bs[r][c] = B[IDX(k0 + r, bn + c, N)]; }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            float a[4], b[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = As[k][ty * 4 + i];
            #pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = Bs[k][tx * 4 + j];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) Cm[IDX(bm + ty * 4 + i, bn + tx * 4 + j, N)] = acc[i][j];
}

// K5: 128x128 block tile, 8x8 per thread (64 FMAs per 4 vector LDS reads),
// and every global and LDS access is a 16-byte vector.
extern "C" __global__ void __launch_bounds__(256)
k5_reg8(const float* A, const float* B, float* Cm, int M, int N, int K) {
    __shared__ __attribute__((aligned(16))) float As[8][128];   // [k][m]
    __shared__ __attribute__((aligned(16))) float Bs[8][128];   // [k][n]
    int t = threadIdx.x, tx = t % 16, ty = t / 16;
    int bm = blockIdx.y * 128, bn = blockIdx.x * 128;
    float acc[8][8] = {};
    for (int k0 = 0; k0 < K; k0 += 8) {
        { int r = t / 2, c = (t % 2) * 4;
          f4 v = *(const f4*)&A[IDX(bm + r, k0 + c, K)];
          As[c][r] = v.x; As[c + 1][r] = v.y; As[c + 2][r] = v.z; As[c + 3][r] = v.w; }
        { int r = t / 32, c = (t % 32) * 4;
          *(f4*)&Bs[r][c] = *(const f4*)&B[IDX(k0 + r, bn + c, N)]; }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            f4 a0 = *(f4*)&As[k][ty * 8], a1 = *(f4*)&As[k][ty * 8 + 4];
            f4 b0 = *(f4*)&Bs[k][tx * 8], b1 = *(f4*)&Bs[k][tx * 8 + 4];
            float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            float b[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                #pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        size_t o = IDX(bm + ty * 8 + i, bn + tx * 8, N);
        *(f4*)&Cm[o]     = (f4){acc[i][0], acc[i][1], acc[i][2], acc[i][3]};
        *(f4*)&Cm[o + 4] = (f4){acc[i][4], acc[i][5], acc[i][6], acc[i][7]};
    }
}
"""


def launch2(fn, grid, block, *args):
    boxed = [C.c_void_p(a.data_ptr()) if isinstance(a, torch.Tensor) else C.c_int(a) for a in args]
    params = (C.c_void_p * len(boxed))(*[C.cast(C.pointer(b), C.c_void_p) for b in boxed])
    stream = C.c_void_p(torch.cuda.current_stream().cuda_stream)
    hipk.ck(hipk.HIP.hipModuleLaunchKernel(fn, grid[0], grid[1], 1, block[0], block[1], 1, 0,
                                           stream, params, None), "hipModuleLaunchKernel")


def attr(fn, which):
    v = C.c_int(-1)
    try:
        hipk.HIP.hipFuncGetAttribute(C.byref(v), which, fn)   # 4 = registers, 1 = static LDS bytes
    except Exception:
        pass
    return v.value


def current_mhz():
    try:
        for line in (device_path() / "pp_dpm_sclk").read_text().splitlines():
            if "*" in line:
                return int(line.split(":")[1].lower().split("mhz")[0])
    except Exception:
        pass
    return None


def bench(f):
    check_gpu()
    f(); torch.cuda.synchronize()
    t = time.perf_counter(); f(); torch.cuda.synchronize(); one = time.perf_counter() - t
    n = max(1, min(20, int(1.0 / max(one, 1e-6))))
    t = time.perf_counter()
    for _ in range(n):
        f()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--only", nargs="+", default=None)
    a = ap.parse_args()
    n = a.n
    if n <= 0 or n % 128:
        ap.error("N must be a positive multiple of 128")

    mod = hipk.setup(SRC)            # compile THIS file's GEMM kernels, not hipk's gemv ones
    mhz = current_mhz()
    mp = torch.cuda.get_device_properties(0).multi_processor_count   # RDNA reports WGPs
    lanes = mp * 128                                                 # 2 CUs x 64 lanes per WGP
    peak = lanes * 2 * mhz * 1e6 if mhz else None                    # FMA = 2 FLOPs
    A = torch.randn(n, n, device="cuda")
    B = torch.randn(n, n, device="cuda")
    Cm = torch.empty(n, n, device="cuda")
    ref = A @ B
    flops = 2 * n ** 3
    print(f"\nFP32 GEMM {n}x{n}x{n} = {flops / 1e9:.1f} GFLOP per call | shader clock "
          f"{mhz} MHz | peak {peak / 1e12 if peak else float('nan'):.2f} TFLOPS ({lanes} lanes x 2 x clock)")
    print(f"{'kernel':<16} {'ms':>9} {'TFLOPS':>8} {'%peak':>6} {'vs rocBLAS':>10} {'regs':>5} {'LDS B':>6}  correct")

    t_lib = bench(lambda: torch.matmul(A, B, out=Cm))
    rows = [("rocBLAS", t_lib, None)]
    g16 = (n // 16, n // 16)
    steps = [("K1 naive", "k1_naive", g16, (16, 16)),
             ("K2 coalesced", "k2_coalesced", g16, (16, 16)),
             ("K3 LDS tiling", "k3_lds", g16, (16, 16)),
             ("K4 reg 4x4", "k4_reg4", (n // 64, n // 64), (16, 16)),
             ("K5 reg 8x8+vec", "k5_reg8", (n // 128, n // 128), (256, 1))]
    for label, name, grid, block in steps:
        if a.only and label.split()[0] not in a.only:
            continue
        fn = hipk.get_fn(mod, name)
        Cm.zero_()
        t = bench(lambda: launch2(fn, grid, block, A, B, Cm, n, n, n))
        err = ((Cm - ref).abs().max() / ref.abs().max()).item()
        rows.append((label, t, (fn, err)))
    for label, t, extra in rows:
        tf = flops / t / 1e12
        pk = f"{100 * tf * 1e12 / peak:5.0f}%" if peak else "    ?"
        regs = lds = ok = ""
        if extra:
            fn, err = extra
            regs, lds = attr(fn, 4), attr(fn, 1)
            ok = "yes" if err < 1e-3 else f"NO ({err:.1e})"
        print(f"{label:<16} {t * 1e3:9.2f} {tf:8.3f} {pk:>6} {t_lib / t:9.2f}x {regs:>5} {lds:>6}  {ok}")
    if any(extra and not extra[1] < 1e-3 for _, _, extra in rows):
        raise SystemExit("a kernel did not agree with the reference")


if __name__ == "__main__":
    main()
