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
from rocm_guard import check_gpu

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
def exp_bw(a):
    hdr("bw: device copy bandwidth vs size")
    print("A copy reads N bytes and writes N bytes, so traffic = 2N.")
    print(f"{'size':>9} {'GB/s':>8}  note")
    for mib in [1, 4, 16, 32, 64, 128, 256, 1024]:
        n = mib * 2**20
        x = torch.empty(n, dtype=torch.uint8, device=DEV)
        y = torch.empty_like(x)
        t = timeit(lambda: y.copy_(x), iters=50)
        gbs = 2 * n / t / 1e9
        note = "fits in 96 MB Infinity Cache" if 2 * mib <= 96 else "VRAM (GDDR6)"
        print(f"{mib:>6} MiB {gbs:>8.0f}  {note}")
        del x, y
    if DEV == "cuda":
        hdr("bw: host -> device over PCIe")
        n = 256 * 2**20
        for pinned in (False, True):
            h = torch.empty(n, dtype=torch.uint8).pin_memory() if pinned \
                else torch.empty(n, dtype=torch.uint8)
            d = torch.empty(n, dtype=torch.uint8, device=DEV)
            t = timeit(lambda: d.copy_(h, non_blocking=True), iters=10)
            print(f"{'pinned' if pinned else 'pageable':>9}: {n / t / 1e9:6.1f} GB/s")
        print("pageable memory is first copied into a pinned bounce buffer, so it is slower.")


# ---------------------------------------------------------------- roofline
def exp_roofline(a):
    hdr("roofline: square matmul C = A @ B")
    print("FLOPs = 2N^3. Bytes (min) = 3 N^2 x elt. Intensity = FLOPs / bytes.")
    for dt, peak in ((torch.float32, PEAK_FP32), (torch.float16, PEAK_FP16)):
        print(f"\n{str(dt):>15} {'N':>6} {'FLOP/B':>8} {'TFLOPS':>8} {'%peak':>6}")
        for n in [128, 256, 512, 1024, 2048, 4096]:
            A = torch.randn(n, n, device=DEV, dtype=dt)
            B = torch.randn(n, n, device=DEV, dtype=dt)
            t = timeit(lambda: A @ B)
            flops = 2 * n ** 3
            ai = flops / (3 * n * n * A.element_size())
            tf = flops / t / 1e12
            print(f"{'':>15} {n:>6} {ai:>8.0f} {tf:>8.2f} {100 * tf * 1e12 / peak:>5.0f}%")
    hdr("roofline: matrix-VECTOR (this is LLM decode at batch 1)")
    n = 8192
    W = torch.randn(n, n, device=DEV, dtype=torch.float16)
    x = torch.randn(n, 1, device=DEV, dtype=torch.float16)
    t = timeit(lambda: W @ x, iters=50)
    print(f"W {n}x{n} fp16 = {W.numel() * 2 / 2**20:.0f} MiB. Intensity ~1 FLOP/byte.")
    print(f"time {t * 1e6:.0f} us -> {W.numel() * 2 / t / 1e9:.0f} GB/s of weights streamed, "
          f"{2 * n * n / t / 1e12:.3f} TFLOPS")
    print("GB/s near peak bandwidth and TFLOPS tiny: memory-bound. The ALUs wait on DRAM.")


# ---------------------------------------------------------------- batching
def exp_batch(a):
    hdr("batch: one weight matrix, B tokens at once  (Y = W @ X)")
    n = 4096
    W = torch.randn(n, n, device=DEV, dtype=torch.float16)
    print(f"W is {W.numel() * 2 / 2**20:.0f} MiB fp16. Each call must read all of W once.")
    print(f"{'B':>5} {'us/call':>9} {'us/token':>9} {'TFLOPS':>8}")
    base = None
    for b in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]:
        X = torch.randn(n, b, device=DEV, dtype=torch.float16)
        t = timeit(lambda: W @ X, iters=50)
        base = base or t
        print(f"{b:>5} {t * 1e6:>9.0f} {t * 1e6 / b:>9.1f} {2 * n * n * b / t / 1e12:>8.2f}")
    print("Time per call stays almost flat while B is small: reading W dominates,")
    print("so extra tokens ride along for free. Once B passes the ridge point the")
    print("call becomes compute-bound and time grows with B. That knee is the best batch.")


# ---------------------------------------------------------------- launch overhead
def exp_launch(a):
    hdr("launch: many tiny kernels")
    if DEV == "cpu":
        print("needs a GPU")
        return
    x = torch.zeros(1024, device=DEV)
    k = 200

    def many():
        for _ in range(k):
            x.add_(1)

    t = timeit(many, iters=10)
    print(f"{k} tiny adds: {t * 1e6 / k:.1f} us per kernel (the work itself is ~nothing)")
    print("That is pure launch cost: build a packet, write it to the user-mode queue,")
    print("ring the doorbell. No syscall (Nooks saw zero per-launch ioctls), but still µs.")

    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        many()                       # warm up on a side stream before capture
    torch.cuda.current_stream().wait_stream(s)
    with torch.cuda.graph(g):
        many()
    t2 = timeit(g.replay, iters=10)
    print(f"same {k} adds as one HIP graph: {t2 * 1e6 / k:.1f} us per kernel "
          f"({t / t2:.1f}x faster)")
    print("A graph records the launches once and replays them with one submit.")
    print("This is why decode loops (hundreds of small kernels per token) use graphs.")


# ---------------------------------------------------------------- allocator
def exp_alloc(a):
    hdr("alloc: PyTorch caching allocator")
    if DEV == "cpu":
        print("needs a GPU")
        return
    torch.cuda.empty_cache()
    mb = lambda v: f"{v / 2**20:7.0f} MiB"
    print("allocated = tensors alive. reserved = memory PyTorch holds from the driver.")
    print("start          alloc", mb(torch.cuda.memory_allocated()),
          " reserved", mb(torch.cuda.memory_reserved()))
    xs = [torch.empty(64 * 2**20, dtype=torch.uint8, device=DEV) for _ in range(8)]
    print("8 x 64 MiB     alloc", mb(torch.cuda.memory_allocated()),
          " reserved", mb(torch.cuda.memory_reserved()))
    del xs
    print("after del      alloc", mb(torch.cuda.memory_allocated()),
          " reserved", mb(torch.cuda.memory_reserved()), " <- kept for reuse")
    ys = [torch.empty(64 * 2**20, dtype=torch.uint8, device=DEV) for _ in range(8)]
    print("re-alloc 8x    alloc", mb(torch.cuda.memory_allocated()),
          " reserved", mb(torch.cuda.memory_reserved()), " <- no new driver calls")
    del ys
    torch.cuda.empty_cache()
    print("empty_cache    alloc", mb(torch.cuda.memory_allocated()),
          " reserved", mb(torch.cuda.memory_reserved()), " <- returned to driver")
    print("Nooks view: KFD_ALLOC fires only when 'reserved' grows, not per tensor.")


# ---------------------------------------------------------------- real LLM
def exp_llm(a):
    hdr(f"llm: {a.model}")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"                 # decoder-only models pad on the left
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    prompt = "Summarize the duties of a party in civil discovery:"
    new = a.tokens

    for dt in (torch.float16, torch.float32):
        try:                                  # newer transformers: dtype=
            model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dt)
        except TypeError:                     # older: torch_dtype=
            model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dt)
        model = model.to(DEV).eval()
        wbytes = sum(p.numel() * p.element_size() for p in model.parameters())
        bound = PEAK_BW / wbytes
        print(f"\n{str(dt)}: weights {wbytes / 2**30:.2f} GiB -> bandwidth bound "
              f"~{bound:.0f} steps/s at batch 1 (every token re-reads all weights)")
        print(f"{'batch':>6} {'s':>7} {'tok/s total':>12} {'tok/s/user':>11} {'steps/s':>8}")
        for b in [1, 4, 16, 32]:
            enc = tok([prompt] * b, return_tensors="pt", padding=True).to(DEV)
            gen = lambda: model.generate(**enc, max_new_tokens=new, min_new_tokens=new,
                                         do_sample=False, pad_token_id=tok.pad_token_id)
            with torch.no_grad():
                gen()                         # warm-up: kernels, allocator, caches
                sync()
                t = time.perf_counter()
                gen()
                sync()
                t = time.perf_counter() - t
            print(f"{b:>6} {t:>7.2f} {b * new / t:>12.0f} {new / t:>11.1f} {new / t:>8.1f}")
        if DEV == "cuda":
            print(f"peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
        del model
        if DEV == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
    print("\nRead it like this: steps/s is well under the bound (Python + launch overhead")
    print("in HF generate). Total tok/s grows almost linearly with batch while per-user")
    print("speed barely drops: decode is memory-bound. fp32 doubles weight bytes and")
    print("roughly halves speed. Quantizing to int8/int4 cuts bytes again; vLLM adds")
    print("continuous batching, paged KV cache and graphs to close the gap to the bound.")


EXPS = {"info": exp_info, "bw": exp_bw, "roofline": exp_roofline, "batch": exp_batch,
        "launch": exp_launch, "alloc": exp_alloc, "llm": exp_llm}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=list(EXPS) + ["all"])
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--pause", action="store_true",
                    help="wait for Enter at the end (read Nooks debugfs meanwhile)")
    a = ap.parse_args()
    for name in (EXPS if a.exp == "all" else [a.exp]):
        if name == "llm" and a.exp == "all":
            continue                          # run llm on its own: it downloads a model
        if DEV == "cuda":
            check_gpu()
        EXPS[name](a)
    if a.pause:
        input("\npaused: in another terminal run "
              "`sudo cat /sys/kernel/debug/nooks_ledger/summary`, then press Enter ")
