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

import hipk                      # our HIP kernels
from rocm_guard import check_gpu

DEV = "cuda" if torch.cuda.is_available() else "cpu"
PEAK_BW = 384e9


def sync():
    if DEV == "cuda":
        torch.cuda.synchronize()


# ---------------------------------------------------------------- int8 weights
class Int8Linear(nn.Module):
    """Weight-only int8: each output row keeps int8 values plus one fp16 scale.
    w_int8 = round(w / scale), scale = max|row| / 127. Memory per weight: 1 byte.
    By default the forward pass dequantizes in plain PyTorch, so it materializes
    an fp16 copy every call. That saves memory but NOT time. With `fused` (the
    gemv_i8 kernel from hipk.py) a decode step at batch 1 reads int8 straight
    from VRAM instead. Prefill and larger batches still take the slow path."""

    def __init__(self, lin: nn.Linear, fused=None):
        super().__init__()
        self.fused = fused if lin.in_features % 16 == 0 else None  # 16-byte loads
        w = lin.weight.data.float()
        scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
        self.register_buffer("w", torch.round(w / scale).to(torch.int8))
        self.register_buffer("scale", scale.to(lin.weight.dtype))
        self.bias = lin.bias

    def forward(self, x):
        rows, cols = self.w.shape
        if (self.fused and x.shape[-1] == cols and x.numel() == cols
                and x.dtype == self.scale.dtype == torch.float16 and x.is_cuda):
            y = x.new_empty((*x.shape[:-1], rows))
            hipk.launch(self.fused, rows, 256, self.w, self.scale, x.contiguous(), y, cols)
        else:
            y = x @ (self.w.to(x.dtype) * self.scale).t()
        return y if self.bias is None else y + self.bias


def quantize_int8(model, fused=None):
    n = 0
    for name, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            if isinstance(child, nn.Linear) and "lm_head" not in f"{name}.{cname}":
                setattr(mod, cname, Int8Linear(child, fused))
                n += 1
    return n


# ---------------------------------------------------------------- configs
# name: (dtype, attention implementation, extra step)
CONFIGS = {
    "fp32-eager": (torch.float32, "eager", None),     # baseline: what you get by default
    "fp16-eager": (torch.float16, "eager", None),     # half the bytes per weight
    "fp16-sdpa":  (torch.float16, "sdpa", None),      # fused attention kernel
    "int8-w":     (torch.float16, "sdpa", "int8"),    # 1 byte/weight, naive dequant
    "int8-fused": (torch.float16, "sdpa", "fused"),   # same weights, our HIP kernel (decode, batch 1)
    "compile":    (torch.float16, "sdpa", "compile"), # static KV cache + graphs
}


def load(model_id, dtype, attn):
    kw = dict(attn_implementation=attn)
    try:
        m = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, **kw)
    except TypeError:
        m = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, **kw)
    return m.to(DEV).eval()


def weight_bytes(model):
    tot = 0
    for t in list(model.parameters()) + list(model.buffers()):
        tot += t.numel() * t.element_size()
    return tot


def run_generate(model, ids, new, static=False):
    if DEV == "cuda":
        check_gpu()
    kw = dict(max_new_tokens=new, min_new_tokens=new, do_sample=False,
              pad_token_id=model.config.eos_token_id or 0)
    if static:
        kw["cache_implementation"] = "static"
    sync()
    t = time.perf_counter()
    with torch.no_grad():
        model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), **kw)
    sync()
    return time.perf_counter() - t


def bench(model, batch, prompt_len, new, vocab, static=False):
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(100, min(vocab, 30000), (batch, prompt_len), generator=g).to(DEV)
    # warm up with the exact shapes we time: compile/graphs specialize on shape
    # (static cache length = prompt + new), so a new shape would recompile mid-timing
    for _ in range(2):
        run_generate(model, ids, 1, static)
        run_generate(model, ids, new, static)
    ttft = run_generate(model, ids, 1, static)       # prefill + 1 token
    total = run_generate(model, ids, new, static)
    decode = total - ttft
    if decode <= 0:
        raise RuntimeError("generation took less time than prefill, repeat the measurement")
    return ttft, (new - 1) / decode                  # seconds, decode steps per second


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    ap.add_argument("--batches", nargs="+", type=int, default=[1, 8, 32])
    ap.add_argument("--prompt-len", type=int, default=256)
    ap.add_argument("--tokens", type=int, default=64)
    a = ap.parse_args()
    if min(a.batches) < 1 or a.prompt_len < 1 or a.tokens < 2:
        ap.error("positive batches and prompt length and at least two output tokens required")
    if DEV == "cuda":
        check_gpu()

    name = torch.cuda.get_device_name(0) if DEV == "cuda" else "CPU"
    rows = []
    print(f"device {name} | model {a.model} | prompt {a.prompt_len} | new {a.tokens}")
    print(f"{'config':>11} {'B':>3} {'TTFT ms':>8} {'steps/s':>8} {'tok/s':>8} "
          f"{'GB/s':>6} {'%roof':>6} {'weights':>8} {'peakVRAM':>9}")
    for cfg in a.configs:
        dtype, attn, extra = CONFIGS[cfg]
        if DEV == "cuda":
            check_gpu()
            torch.cuda.empty_cache()
        try:
            model = load(a.model, dtype, attn)
            if extra in ("int8", "fused"):
                fused = hipk.get_fn(hipk.setup(), "gemv_i8") if extra == "fused" else None
                quantize_int8(model, fused)
                if DEV == "cuda":
                    torch.cuda.empty_cache()
            if extra == "compile":
                model.forward = torch.compile(model.forward, mode="reduce-overhead")
            wb = weight_bytes(model)
            for b in a.batches:
                if DEV == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                ttft, sps = bench(model, b, a.prompt_len, a.tokens,
                                  model.config.vocab_size, static=(extra == "compile"))
                gbs = wb * sps / 1e9
                peak = torch.cuda.max_memory_allocated() / 2**30 if DEV == "cuda" else 0
                row = (cfg, b, ttft * 1e3, sps, sps * b, gbs, 100 * gbs * 1e9 / PEAK_BW,
                       wb / 2**30, peak)
                rows.append(row)
                print(f"{cfg:>11} {b:>3} {row[2]:>8.0f} {sps:>8.1f} {row[4]:>8.0f} "
                      f"{gbs:>6.0f} {row[6]:>5.0f}% {row[7]:>7.2f}G {peak:>8.2f}G")
        except Exception as e:                       # e.g. torch.compile unsupported on gfx1030
            print(f"{cfg:>11} FAILED: {type(e).__name__}: {str(e).splitlines()[0][:90]}")
            rows.append((cfg, "-", "FAILED", type(e).__name__))
        finally:
            model = None
            if DEV == "cuda":
                torch.cuda.empty_cache()

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.md")
    with open(out, "w") as f:
        f.write(f"# {a.model} on {name}\n\nprompt {a.prompt_len} tokens, "
                f"{a.tokens} new tokens, greedy. Peak bandwidth assumed {PEAK_BW/1e9:.0f} GB/s.\n\n")
        f.write("| config | batch | TTFT ms | decode steps/s | tok/s total | GB/s | % roofline "
                "| weights GiB | peak VRAM GiB |\n|---|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            if r[2] == "FAILED":
                f.write(f"| {r[0]} | - | failed: {r[3]} | | | | | | |\n")
            else:
                f.write("| %s | %d | %.0f | %.1f | %.0f | %.0f | %.0f%% | %.2f | %.2f |\n" % r)
    print(f"\nwrote {out}")
    if any(r[2] == "FAILED" for r in rows):
        raise SystemExit("one or more benchmark configurations failed")


if __name__ == "__main__":
    main()
