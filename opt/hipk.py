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
from rocm_guard import check_gpu

# ------------------------------------------------------------ the C++ kernels
SRC = r"""
typedef _Float16 h8  __attribute__((ext_vector_type(8)));    // 8 halves  = 16 bytes
typedef signed char c16 __attribute__((ext_vector_type(16)));  // 16 int8   = 16 bytes

// Block-wide sum of one float per thread, through shared memory (LDS).
__device__ float block_sum(float v) {
    __shared__ float s[256];
    s[threadIdx.x] = v;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o) s[threadIdx.x] += s[threadIdx.x + o];
        __syncthreads();
    }
    return s[0];
}

// y[row] = sum_k W[row,k] * x[k]. One block per output row.
// Thread t reads 16 bytes at offset 16*t, so a wavefront's loads are
// contiguous (coalesced): the memory system serves them in few transactions.
extern "C" __global__ void __launch_bounds__(256)
gemv_f16(const _Float16* __restrict__ W, const _Float16* __restrict__ x,
         _Float16* __restrict__ y, int K) {
    const h8* w = (const h8*)(W + (size_t)blockIdx.x * K);
    const h8* v = (const h8*)x;
    float acc = 0.f;
    for (int i = threadIdx.x; i < K / 8; i += blockDim.x) {
        h8 a = w[i], b = v[i];
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc += (float)a[j] * (float)b[j];
    }
    float s = block_sum(acc);
    if (threadIdx.x == 0) y[blockIdx.x] = (_Float16)s;
}

// Same, but W is int8 with one fp16 scale per row. We read int8 straight
// from VRAM (half the bytes of fp16) and dequantize in registers: fused.
extern "C" __global__ void __launch_bounds__(256)
gemv_i8(const signed char* __restrict__ W, const _Float16* __restrict__ scale,
        const _Float16* __restrict__ x, _Float16* __restrict__ y, int K) {
    const c16* w = (const c16*)(W + (size_t)blockIdx.x * K);
    const h8* v = (const h8*)x;
    float acc = 0.f;
    for (int i = threadIdx.x; i < K / 16; i += blockDim.x) {
        c16 a = w[i];
        h8 b0 = v[2 * i], b1 = v[2 * i + 1];
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc += (float)a[j] * (float)b0[j];
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc += (float)a[j + 8] * (float)b1[j];
    }
    float s = block_sum(acc);
    if (threadIdx.x == 0) y[blockIdx.x] = (_Float16)(s * (float)scale[blockIdx.x]);
}

// Tiny kernel for launch counting.
extern "C" __global__ void add_one(float* p, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] += 1.f;
}
"""


# ------------------------------------------------------------ find the libraries
def hip_lib_dir():
    check_gpu()
    torch.zeros(1, device="cuda")          # make torch load its HIP runtime
    for line in open("/proc/self/maps"):
        if "libamdhip64" in line:
            return os.path.dirname(line.split()[-1])
    raise SystemExit("PyTorch has no HIP runtime loaded. Is this the ROCm build?")


def load_libs():
    d = hip_lib_dir()
    names = sorted(os.listdir(d))
    hip = next(n for n in names if n.startswith("libamdhip64.so"))
    rtc = [n for n in names if n.startswith("libhiprtc.so")]
    # Same file torch already loaded -> same runtime, same device context.
    rtc_lib = C.CDLL(os.path.join(d, sorted(rtc)[0])) if rtc else None
    return C.CDLL(os.path.join(d, hip)), rtc_lib, d


HIP, RTC, LIBDIR = None, None, None


def ck(err, what):
    if err != 0:
        HIP.hipGetErrorString.restype = C.c_char_p
        raise RuntimeError(f"{what} failed: {err} {HIP.hipGetErrorString(err).decode()}")


# ------------------------------------------------------------ compile + load
def compile_module(src, arch):
    if RTC is None:
        raise SystemExit(f"No libhiprtc in {LIBDIR}: run `python hipk.py check` and paste it.")
    prog = C.c_void_p()
    ck(RTC.hiprtcCreateProgram(C.byref(prog), src.encode(), b"k.cpp", 0, None, None), "hiprtcCreateProgram")
    for flag in (f"--offload-arch={arch}", f"--gpu-architecture={arch}"):
        opts = (C.c_char_p * 2)(flag.encode(), b"-O3")
        err = RTC.hiprtcCompileProgram(prog, 2, opts)
        if err == 0:
            break
    if err != 0:
        n = C.c_size_t()
        RTC.hiprtcGetProgramLogSize(prog, C.byref(n))
        log = C.create_string_buffer(n.value)
        RTC.hiprtcGetProgramLog(prog, log)
        raise RuntimeError("compile failed:\n" + log.value.decode(errors="replace"))
    n = C.c_size_t()
    RTC.hiprtcGetCodeSize(prog, C.byref(n))
    code = C.create_string_buffer(n.value)
    RTC.hiprtcGetCode(prog, code)
    RTC.hiprtcDestroyProgram(C.byref(prog))
    mod = C.c_void_p()
    ck(HIP.hipModuleLoadData(C.byref(mod), code), "hipModuleLoadData")   # code object -> GPU memory
    print(f"compiled for {arch}: code object {n.value} bytes, loaded with hipModuleLoadData")
    return mod


def get_fn(mod, name):
    f = C.c_void_p()
    ck(HIP.hipModuleGetFunction(C.byref(f), mod, name.encode()), f"hipModuleGetFunction({name})")
    return f


def launch(fn, grid, block, *args):
    """hipModuleLaunchKernel: build the argument array and enqueue on torch's stream.
    This is the call that writes a dispatch packet and rings the doorbell."""
    boxed = []
    for a in args:
        if isinstance(a, torch.Tensor):
            boxed.append(C.c_void_p(a.data_ptr()))
        else:
            boxed.append(C.c_int(a))
    params = (C.c_void_p * len(boxed))(*[C.cast(C.pointer(b), C.c_void_p) for b in boxed])
    stream = C.c_void_p(torch.cuda.current_stream().cuda_stream)
    ck(HIP.hipModuleLaunchKernel(fn, grid, 1, 1, block, 1, 1, 0, stream, params, None),
       "hipModuleLaunchKernel")


def timeit(f, iters=30, warm=3):
    check_gpu()
    for _ in range(warm):
        f()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(iters):
        f()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters


def arch_name():
    p = torch.cuda.get_device_properties(0)
    return getattr(p, "gcnArchName", "gfx1030").split(":")[0]


# ------------------------------------------------------------ experiments
def exp_check(a):
    d = hip_lib_dir()
    print("HIP runtime dir:", d)
    for n in sorted(os.listdir(d)):
        if any(s in n for s in ("hiprtc", "comgr", "amdhip", "hsa-runtime")):
            print("  ", n)
    print("device:", torch.cuda.get_device_name(0), "| arch:", arch_name())


def setup(src=None):
    """Load the HIP libs and compile `src` (default: this file's kernels)."""
    global HIP, RTC, LIBDIR
    HIP, RTC, LIBDIR = load_libs()
    return compile_module(src if src is not None else SRC, arch_name())


def report(name, t, wbytes, err=None):
    e = "" if err is None else f"   max|err| {err:.3g}"
    print(f"{name:<34} {t * 1e6:9.0f} us  {wbytes / t / 1e9:7.1f} GB/s of weights{e}")


def exp_gemv(a):
    mod = setup()
    f16 = get_fn(mod, "gemv_f16")
    N, K = a.n, a.k
    W = torch.randn(N, K, device="cuda", dtype=torch.float16) * 0.02
    x = torch.randn(K, device="cuda", dtype=torch.float16)
    y = torch.empty(N, device="cuda", dtype=torch.float16)
    ref = (W.float() @ x.float())
    wb = W.numel() * 2
    print(f"\nW {N}x{K} fp16 = {wb / 2**20:.0f} MiB. Decode reads all of it per token.")
    t = timeit(lambda: W @ x)
    report("PyTorch W @ x  (rocBLAS)", t, wb, ((W @ x).float() - ref).abs().max().item())
    t = timeit(lambda: launch(f16, N, 256, W, x, y, K))
    launch(f16, N, 256, W, x, y, K); torch.cuda.synchronize()
    report("our gemv_f16  (HIP C++)", t, wb, (y.float() - ref).abs().max().item())
    print("GB/s near your measured VRAM bandwidth = the kernel is as fast as memory allows.")


def exp_int8(a):
    mod = setup()
    i8 = get_fn(mod, "gemv_i8")
    N, K = a.n, a.k
    Wf = torch.randn(N, K, device="cuda", dtype=torch.float16) * 0.02
    scale = (Wf.float().abs().amax(1) / 127).clamp(min=1e-8)
    Wq = torch.round(Wf.float() / scale[:, None]).to(torch.int8)
    scale = scale.half()
    x = torch.randn(K, device="cuda", dtype=torch.float16)
    y = torch.empty(N, device="cuda", dtype=torch.float16)
    ref = ((Wq.float() * scale.float()[:, None]) @ x.float())
    print(f"\nW {N}x{K}: fp16 {N * K * 2 / 2**20:.0f} MiB -> int8 {N * K / 2**20:.0f} MiB + scales")
    t = timeit(lambda: Wf @ x)
    report("fp16 PyTorch (baseline)", t, N * K * 2)
    t = timeit(lambda: (Wq.half() * scale[:, None]) @ x)
    report("int8 naive: dequant then matmul", t, N * K)
    t = timeit(lambda: launch(i8, N, 256, Wq, scale, x, y, K))
    launch(i8, N, 256, Wq, scale, x, y, K); torch.cuda.synchronize()
    report("int8 FUSED (our HIP C++)", t, N * K, (y.float() - ref).abs().max().item())
    print("Naive writes and re-reads an fp16 copy (3x the traffic). Fused reads int8 once:")
    print("half the bytes of fp16, so up to ~2x faster when decode is memory-bound.")


def exp_malloc(a):
    global HIP, RTC, LIBDIR
    HIP, RTC, LIBDIR = load_libs()
    size, n = 64 * 2**20, 20
    p = C.c_void_p()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        ck(HIP.hipMalloc(C.byref(p), C.c_size_t(size)), "hipMalloc")
        ck(HIP.hipFree(p), "hipFree")
    raw = (time.perf_counter() - t) / n
    keep = torch.empty(size, dtype=torch.uint8, device="cuda"); del keep   # prime the cache
    t = time.perf_counter()
    for _ in range(n):
        z = torch.empty(size, dtype=torch.uint8, device="cuda"); del z
    cached = (time.perf_counter() - t) / n
    print(f"\n64 MiB, {n} times each")
    print(f"raw hipMalloc + hipFree   : {raw * 1e6:9.1f} us per pair  (driver ioctls + page tables)")
    print(f"torch caching allocator   : {cached * 1e6:9.1f} us per pair  (reuses a cached block)")
    print(f"ratio                     : {raw / cached:9.0f}x")
    print("With Nooks loaded, `stats` shows kfd_ioctl_alloc_memory_of_gpu hits for the raw")
    print("loop and none for the cached one.")


def exp_launch(a):
    mod = setup()
    fn = get_fn(mod, "add_one")
    buf = torch.zeros(1024, device="cuda")
    for n in (10, 10000):
        if a.pause:
            input(f"\nabout to launch {n} kernels: read Nooks `stats`, then press Enter ")
        t = time.perf_counter()
        for _ in range(n):
            launch(fn, 4, 256, buf, 1024)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t
        print(f"{n:>6} launches: {dt / n * 1e6:6.1f} us each (Python ctypes + hipModuleLaunchKernel)")
    if a.pause:
        input("done: read Nooks `stats` again (ioctl hits should not have grown), press Enter ")
    print("value:", buf[0].item(), "(should be 10010)")


EXPS = {"check": exp_check, "gemv": exp_gemv, "int8": exp_int8,
        "malloc": exp_malloc, "launch": exp_launch}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=list(EXPS))
    ap.add_argument("--n", type=int, default=16384)
    ap.add_argument("--k", type=int, default=8192)
    ap.add_argument("--pause", action="store_true")
    a = ap.parse_args()
    if a.n <= 0 or a.k <= 0 or a.k % 16:
        ap.error("N must be positive and K a positive multiple of 16")
    EXPS[a.exp](a)
