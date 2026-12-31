# Full-step study on the Ryzen 9 5900HX

**Separate layer arrays with saved activations gave the best repeatable
result.** Compared with the prior fastest stock Optax configuration, the
median full step fell from 754.08 to 639.15 ms (1.18×), and peak process
RSS fell 12.1%. The three paired process medians were 843→723, 745→618
and 693→605 ms. Repetition is limited and CPU load varied. The result
does not establish 10× or a GPU speedup.

## Protocol

The WSL2 guest exposed 16 logical CPUs. JAX and jaxlib 0.12.1, Optax
0.2.9. Windows reported an RX 6800M with driver 32.0.21045.35002.
WSL kernel 6.18.58.1 had /dev/dxg, no /dev/kfd, no ROCm runtime or
JAX ROCm plugin, and ROCm SMI libraries 5.7.0-1 only. The JAX probe
returned `RuntimeError: Unknown backend: 'gpu' requested, but no platforms that are instances of gpu are present. Platforms present are: cpu`.
No GPU training step or GPU peak measurement was possible.

All numbers below use CPU FP32, the same 54.5M-parameter transformer
(8,192 vocabulary, 512 hidden, 2,048 FFN, 8 heads, 12 layers), batch 2,
128 next-token predictions per sequence, parameter seed 0 and data seed 1.
The batch is fixed, resident and repeated as in the original study.
Training includes forward, loss, backward, AdamW at 1e-4 and parameter
updates. Each process compiles once, warms up twice and synchronizes
every step before stopping its timer. Compilation includes lowering.
Calling the compiled executable directly keeps recompiles out of timed
regions. No change to precision, learning rate, model or batch was tested.

RSS is the process high-water mark in MiB after resetting Linux
`clear_refs` mode 5 after warmup. It includes live allocations retained
by JAX and Python. Static MiB is the separate compiler estimate of arguments
plus outputs plus temporary storage minus aliases. A comparison uses the
maximum measured RSS, pooled step median and linear p95, and median
compile time. Repeats in independent processes reduce allocator carryover.
A single noisy timing is only a screen. Require repeated improvement of
at least 5% in time or RSS, in the same direction across paired runs,
plus numerical validation, before recommending a change. The cutoff is
a practical rule, not a confidence interval.

## Cost limits

[Raw attempts](results/experiments.jsonl) include a separately jitted
forward pass returning a pullback, a backward call, the AdamW update and
a host-to-CPU batch placement. These diagnostic boundaries force extra
materialization and synchronization. They cannot be added to the fused
wall time. For phase cost c and sum of medians T, the ceiling is T/(T-c).

| First profile | Median ms | p95 ms | Ideal speedup if free |
|---|---:|---:|---:|
| Backward | 483.84 | 641.98 | 2.020× |
| Forward | 357.43 | 472.32 | 1.595× |
| AdamW + apply | 116.43 | 201.87 | 1.138× |
| Batch placement | 0.58 | 0.82 | 1.0006× |
| Compilation in warm steps | 0 | 0 | 1.000× |

A 10× full-step gain needs to eliminate 90% of elapsed time. Even perfect
backpropagation alone cannot do that in this profile. The first experiments
targeted the backward graph, layout and retained activations. The original
checkpointed control has 2 HLO while loops, 38 copies and 182 fusions.
The fully unrolled stock control has 0, 297 and 964 respectively. Instruction
counts are leads, not measurements of bytes moved or time spent.

## Candidate list

These are hypotheses. Expected gains are search thresholds, not measured
results. Each row describes a reason to stop pursuing it. Any numerical
failure overrides a timing win. Reduced precision or algorithm changes
require loss-curve comparisons on at least three seeds before adoption.

| Idea | Mechanism | Expected gain | Disproof |
|---|---|---|---|
| Independent layer arrays | Avoid slicing and restacking layer gradients | 10% RSS | Same peak after changing storage |
| Selective rematerialization | Save dot outputs and recompute elementwise work | 5% RSS | Retained activations erase the saving |
| Full rematerialization | Recompute entire layer on reverse pass | 10% RSS | Scratch buffers dominate |
| Backward plus AdamW per layer | Release gradients before computing the previous layer | 15% RSS | Full gradient stays live |
| Donate parameters and state | Alias outputs to input buffers for in-place writes | 15% RSS | No aliases or lower peak |
| Pack only small leaves | Combine tiny elementwise launches | 5% time | Packing consumes more than launch savings |
| Scan layers | Shrink the executable and intermediate lifetimes | 5% RSS | Loop carries add buffers |
| Persistent flat parameters | Produce gradients in optimizer layout directly | 5% time | Full step still needs repacking |
| Partial scan unrolling | Expose adjacent projections to XLA | 5% time | HLO copies or peak grow without speedup |
| Selective HLO barriers | Separate final reads from donated writes | 5% RSS | HLO still copies the same large buffers |
| Shape and static-key audit | Prevent compile cache misses | 5% amortized time | Fixed executable already reused |
| Mixed BF16 projections | Reduce bandwidth for matrix products | 15% time on supported GPU | Casts dominate or loss drifts |
| BF16 first moment | Halve storage for one Adam state | 8% RSS | Cast scratch or loss drift |
| Blocked loss computation | Stream the vocabulary reduction | 5% RSS | Logits contribute too little to peak |
| Reuse attention residuals | Avoid redoing attention during replay | 5% time | Added reads cost more than recomputation |
| Overlap batch placement | Queue the next input while computing | 5% on transfer-heavy runs | Placement below 1% here |
| Custom HIP kernel | Replace a measured high-cost unfused sequence | 10% GPU time | No hotspot in hardware trace or no end-to-end gain |
| Core affinity | Reduce SMT contention on physical cores | 5% CPU time | Repeated pinned runs no faster |

## Exactness and reproduction

Three candidate executions each completed 100 successive steps against
the donated, fully unrolled, saved-activation stock AdamW control.
We compared all 100 losses and inspected every parameter, Adam count
and both moments at steps 1, 3, 10, 25, 50, 75 and 100. The fixed tolerance
was rtol 5e-5 and atol 5e-6. The largest observed parameter/state error was
zero. Loss after 100 steps was 0.11439213 on the repeated synthetic batch.
This checks implementation parity, not generalization. Other variants
were screened and discarded. None changed the optimizer algorithm or
numeric precision.

From `opt/jax_optim` with requirements-cpu.txt installed, use a new
Linux scratch directory for each study. Each invocation appends a JSON
line per measurement or verification result. Failed candidates have no
effect on the production training code.

```bash
export JAX_PLATFORMS=cpu
out=$(mktemp -d)/experiments.jsonl
run() { python step_study.py --log "$out" "$@"; }
run profile --steps 10
for v in original stock stock original stock original original stock; do run "$v"; done
for v in separate stock dots remat fused; do run "$v" --steps 10; done
run verify --compare separate fused original
for v in fused stock separate no_donation pack scan profile stock separate; do
    run "$v" --steps 10
done
```

The first block used the Windows checkout via WSL. The second block
used a Linux filesystem copy of the same model and training functions.
Parameter initialization, layout conversion, log writes and compilation
are all outside step timing. All variants used the same machine. A full
step includes model and optimizer work, with inputs already on device.

## Measured results

The historical comparison improved from 856.40 to 740.35 ms (1.16×) in
four runs of six timed steps per variant. This reproduced the direction
of the original 1,052→833 ms result, with a smaller gain. Peak RSS rose.
The subsequent control and independent arrays each have three runs of ten
steps. The fused update has two runs. The other screens have one each.
They are alternatives to the same tuned control, not cumulative changes.

| CPU FP32 configuration | n | Median ms | p95 ms | Compile s | Peak RSS MiB | Static MiB | Check and decision |
|---|---:|---:|---:|---:|---:|---:|---|
| Historical checkpointed scan | 24 | 856.40 | 964.55 | 1.20 | 1251.45 | 873.22 | 100 steps, historical reference |
| Historical fully unrolled, saved | 24 | 740.35 | 919.46 | 2.18 | 1456.76 | 1039.71 | 100 steps, historical winner |
| Stock fully unrolled, saved, donated | 30 | 754.08 | 971.44 | 2.22 | 1456.15 | 1039.71 | 100 steps, tuned reference |
| Separate layer arrays, saved | 30 | 639.15 | 804.74 | 2.54 | 1280.46 | 849.70 | 100 steps, keep for time and RSS |
| Save dots, rematerialize other work | 10 | 926.20 | 991.14 | 3.32 | 1373.70 | 954.70 | Screen only, reject |
| Rematerialize full layers | 10 | 1006.66 | 1169.17 | 2.92 | 1323.98 | 906.70 | Screen only, reject |
| Layer-wise backward and update | 20 | 892.29 | 1100.92 | 1.30 | 1091.70 | 696.70 | 100 steps, keep for memory only |
| Disable donation | 10 | 821.10 | 940.01 | 2.00 | 2230.52 | 1580.84 | Screen only, reject |
| Pack small leaves | 10 | 717.97 | 857.10 | 2.51 | 1439.48 | 1037.27 | Screen only, reject |
| Saved scan, no unroll | 10 | 784.36 | 880.90 | 1.40 | 1463.53 | 1081.04 | Screen only, reject |

The fused recipe includes its existing forward scan and layer recomputation.
It is a whole execution strategy, so its effect cannot be attributed to
update fusion alone. Its medians varied from 959 to 554 ms while both
RSS peaks stayed below 1,092 MiB. The second profile still put backward
first at 459.4 ms, followed by forward at 371.8 and AdamW at 111.7 ms.

## How to use the result

For identical FP32 layers, call `fast.unstack(params)` **once**, before
initializing stock AdamW. Use `make_plain_step(..., scanned=False,
remat=False)` and JIT with donation of arguments 0 and 1. Retain the
separate layout for subsequent steps. See `case("separate")` in
[step_study.py](../opt/jax_optim/step_study.py). The HLO for this layout
actually has more copies (379 versus 297). The measurement supports the
layout choice but does not identify a single removed copy as the cause.

With a stricter memory budget, use the existing layer-wise step for
elementwise AdamW. Against the fastest layout its peak fell another 14.7%
at a median time cost of 39.6%. Global clipping needs separate treatment.

An Optax documentation example comparing persistent parameter layouts and
donation is a reasonable upstream candidate. The memory-saving update could
be a second example with tests for tied embeddings, per-layer moment counts
and the restrictions on global transforms. The winning layout is model-side
and already uses stock Optax. These runs do not justify modifying Optax
defaults, changing AdamW arithmetic or shipping a HIP kernel.
