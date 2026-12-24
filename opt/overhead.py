#!/usr/bin/env python3
"""
overhead.py: how much does the Nooks-GPU tracker slow a GPU program down?

Run it with the module loaded, then unloaded (sudo rmmod nooks_ledger), then
loaded again (A/B/A, so slow drift such as heat doesn't masquerade as overhead):

    python overhead.py --label loaded   --trials 7
    python overhead.py --label unloaded --trials 7
    python overhead.py --report          # table from overhead.jsonl

Each trial is a FRESH process, so it pays the hooked paths that happen once
(open /dev/kfd, create queues, first allocations) as well as the steady state.
Phases, per trial:
  init     torch + HIP context + first kernel  (KFD queue create, allocs: hooked)
  malloc   200 x raw hipMalloc/hipFree 64 MiB   (kfd_ioctl_alloc/free: hooked, worst case)
  launch   10000 tiny kernel launches            (user-mode queue + doorbell: NOT hooked)
  torch    300 fp32 1024^3 matmuls + elementwise (compute; caching allocator: few ioctls)
"""
import argparse
import json
import math
import os
import random
import statistics as st
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(HERE, "overhead.jsonl")
PAIRED = False
MODULE = "nooks_ledger"

CHILD = r"""
import time, json, ctypes as C
t0 = time.perf_counter()
import torch, sys
sys.path.insert(0, HERE)
import hipk
x = torch.ones(1, device="cuda"); torch.cuda.synchronize()
mod = hipk.setup()
fn = hipk.get_fn(mod, "add_one")
t1 = time.perf_counter()
p = C.c_void_p()
for _ in range(200):
    hipk.ck(hipk.HIP.hipMalloc(C.byref(p), C.c_size_t(64 << 20)), "hipMalloc")
    hipk.ck(hipk.HIP.hipFree(p), "hipFree")
torch.cuda.synchronize(); t2 = time.perf_counter()
buf = torch.zeros(1024, device="cuda")
for _ in range(10000):
    hipk.launch(fn, 4, 256, buf, 1024)
torch.cuda.synchronize(); t3 = time.perf_counter()
a = torch.randn(1024, 1024, device="cuda"); b = torch.randn(1024, 1024, device="cuda")
for _ in range(300):
    c = torch.relu(a @ b) * 0.5
torch.cuda.synchronize(); t4 = time.perf_counter()
print(json.dumps({"init": t1 - t0, "malloc": t2 - t1, "launch": t3 - t2, "torch": t4 - t3, "total": t4 - t0}))
"""


def module_loaded():
    return any(l.split()[0] == MODULE for l in open("/proc/modules"))


def run(label, trials):
    from rocm_guard import check_gpu
    if trials < 1:
        raise ValueError("trials must be positive")
    check_gpu()
    loaded = module_loaded()
    print(f"label={label}  {MODULE} loaded={loaded}  clocks=low")
    for i in range(trials):
        check_gpu()
        wall0 = time.perf_counter()
        out = subprocess.run([sys.executable, "-c", f"HERE={HERE!r}\n" + CHILD],
                             capture_output=True, text=True, check=True).stdout
        wall = time.perf_counter() - wall0
        r = json.loads(out.strip().splitlines()[-1])
        if module_loaded() != loaded:
            raise RuntimeError("module state changed during a trial")
        r.update(label=label, loaded=loaded, wall=wall, trial=i, module=MODULE,
                 junction_c=check_gpu(), clocks="low")
        with open(LOG, "a") as f:
            f.write(json.dumps(r) + "\n")
        print(f"  trial {i}: wall {wall:.2f}s  init {r['init']:.2f}  malloc {r['malloc']*1e3/200:.1f} ms/pair  "
              f"launch {r['launch']*1e6/10000:.1f} us  torch {r['torch']:.2f}s")


def boot_ci(A, B, k, n=10000, seed=0):
    """95% bootstrap interval for the % change in median from B (unloaded) to A (loaded).
    Resample each group with replacement, recompute the medians, take the 2.5/97.5 percentiles.
    Assumes runs are independent: an A/A check (two batches of the same condition) tests that."""
    rnd = random.Random(seed)
    d = []
    for _ in range(n):
        loaded = st.median(rnd.choice(A)[k] for _ in A)
        # One control resample supplies both the subtrahend and denominator.
        unloaded = st.median(rnd.choice(B)[k] for _ in B)
        d.append(100 * (loaded - unloaded) / unloaded)
    d.sort()
    return d[int(0.025 * n)], d[int(0.975 * n)]


def read_rows(path):
    rows = []
    with open(path, encoding="utf-8") as stream:
        for index, line in enumerate(stream, 1):
            r = json.loads(line)
            if not isinstance(r, dict) or type(r.get("loaded")) is not bool:
                raise ValueError(f"line {index}: expected a boolean loaded flag")
            for field in ("wall", "malloc", "init", "launch", "torch"):
                x = r.get(field)
                if type(x) not in (int, float) or not math.isfinite(x) or x <= 0:
                    raise ValueError(f"line {index}: invalid {field} time")
            r["rest"] = r["wall"] - r["malloc"]
            if r["rest"] <= 0:
                raise ValueError(f"line {index}: allocation time exceeds wall time")
            rows.append(r)
    if len({r.get("module", "unspecified") for r in rows}) > 1:
        raise ValueError("mixed module versions in one experiment")
    if {r["loaded"] for r in rows} != {True, False}:
        raise ValueError("need trials both loaded and unloaded")
    return rows


def paired_rounds(rows):
    if not rows or len(rows) % 2:
        raise ValueError("missing trial in paired log")
    pairs = []
    for i in range(0, len(rows), 2):
        a, b = rows[i:i + 2]
        if a["loaded"] == b["loaded"]:
            raise ValueError(f"round {i // 2 + 1} needs one trial per condition")
        pairs.append((a, b) if a["loaded"] else (b, a))
    return pairs


def paired_effect(pairs, key, n=10000, seed=0):
    # Resample whole rounds so the control stays with its neighbour.
    delta = [100 * (l[key] - u[key]) / u[key] for l, u in pairs]
    rnd = random.Random(seed)
    bs = sorted(st.median(rnd.choice(delta) for _ in delta) for _ in range(n))
    return st.median(delta), bs[int(n * 0.025)], bs[int(n * 0.975)]


def report():
    rows = read_rows(LOG)
    pairs = paired_rounds(rows) if PAIRED else []
    groups = {}
    for r in rows:
        groups.setdefault(r["loaded"], []).append(r)
    L, U = groups[True], groups[False]
    keys = ["wall", "rest", "init", "malloc", "launch", "torch"]
    print(f"{LOG}: n = {len(U)} unloaded / {len(L)} loaded")
    print(f"{'phase':<8} {'unloaded med':>13} {'loaded med':>11} {'overhead':>9}   95% bootstrap CI")
    for k in keys:
        u = st.median(r[k] for r in U); l = st.median(r[k] for r in L)
        lo, hi = boot_ci(L, U, k)
        print(f"{k:<8} {u:13.3f} {l:11.3f} {100 * (l - u) / u:8.1f}%   [{lo:+.1f}%, {hi:+.1f}%]")
    print("rest = wall - malloc. Wall time includes the allocation phase.")
    if PAIRED:
        # Interleaved logs (run_overhead_ab.sh): rows come in rounds of 2, one loaded + one unloaded,
        # run back to back. Compare within each round so slow drift (heat, background load) cancels,
        # then bootstrap over rounds, the real unit of independence.
        print(f"\npaired by round: {len(pairs)} rounds (loaded vs unloaded, same round)")
        for k in ["rest", "init", "launch", "torch", "wall"]:
            median, lo, hi = paired_effect(pairs, k)
            print(f"{k:<8} median {median:+6.2f}%   95% CI over rounds [{lo:+.2f}%, {hi:+.2f}%]")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="run")
    ap.add_argument("--trials", type=int, default=7)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--log", default=LOG, help="results file (default overhead.jsonl)")
    ap.add_argument("--paired", action="store_true", help="also compare within interleaved rounds")
    a = ap.parse_args()
    LOG, PAIRED = a.log, a.paired
    try:
        report() if a.report else run(a.label, a.trials)
    except (OSError, ValueError, RuntimeError) as error:
        ap.error(str(error))
