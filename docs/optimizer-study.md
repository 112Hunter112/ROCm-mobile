# How much memory does an optimizer step need?

**CPU experiment on December 23, 2026**

With buffer donation, the scanned model needed an estimated 873.2 MiB.
Updating one layer at a time reduced this to 696.7 MiB. Unrolling the same
model reduced it further to 676.7 MiB and gave the fastest median step in this
run. The unrolled program took longer to compile. Keep it as a control in any
future GPU comparison.

## Training

The [training data](results/jax-train-cpu.json) contains the memory components,
per-step timings and 22 losses per variant.

| Implementation | Median ms | IQR ms | Estimated MiB | Compile s |
|---|---:|---:|---:|---:|
| Scanned AdamW | 949.61 | 69.05 | 1,256.3 | 1.28 |
| Scanned AdamW with donation | 952.63 | 22.28 | 873.2 | 1.11 |
| Flattened AdamW | 1,461.05 | 94.91 | 1,248.3 | 1.00 |
| Fused backward | 896.35 | 63.07 | 696.7 | 1.35 |
| Fused with bf16 momentum | 890.30 | 56.71 | 589.2 | 1.39 |
| Unrolled AdamW with donation | 722.30 | 18.62 | 676.7 | 2.78 |
| Scanned AdamW with global clipping | 1,024.49 | 48.13 | 1,040.2 | 1.35 |
| Fused with two-pass global clipping | 1,502.76 | 56.15 | 712.7 | 1.60 |

All variants except the first donate parameters and optimizer state.
The 20.2% memory reduction for fused backward uses donated, scanned AdamW as
the baseline. Comparing only with the first row would also credit fusion
with the benefit of [buffer donation](https://docs.jax.dev/en/latest/buffer_donation.html).

**Clipping has a measurable cost.** Per-layer clipping changes the update.
The two-pass version uses one norm across all parameters, including both uses
of the tied embedding. At a threshold of 0.1 it reduced the estimated memory
by 31.5% and increased median time by 46.7% relative to the clipped reference.
The maximum absolute difference in the recorded losses was 0.00000215.
The double-precision tests also compare final parameters with Optax.
Using bf16 momentum changed the loss trajectory by up to 0.00724 in the
unclipped comparison. This short synthetic run cannot assess model quality.

## Many small tensors

For [336 LoRA-shaped tensors](results/jax-leaves-cpu.json), plain AdamW took
12.05 ms, flattening everything took 58.12 ms, and packing tensors of at most
16,384 elements took 13.71 ms. The corresponding counts of HLO fusion
instructions were 1,011, 344 and 488. Fewer instructions did not translate
to faster CPU updates. Only a GPU profiler can measure GPU kernel launches.

## Method and uncertainty

- AMD Ryzen 9 5900HX, 16 logical CPUs in Ubuntu WSL2. Python 3.12.3,
  JAX 0.12.1 and Optax 0.2.9, explicitly using the CPU backend.
- Twelve transformer layers, hidden width 512, feed-forward width 2,048,
  eight heads and 8,192 tokens in the vocabulary. The model has 54,538,752
  parameters. Each step uses the same seeded batch of two 128-token sequences.
- Each variant starts from the same parameters. The benchmark compiles first,
  performs two warmup steps and waits for completion of each timed call.
  The table uses 20 timed steps per variant. The small-tensor run uses 30.
  IQR is the difference between inclusive 75th and 25th percentiles.
- Estimated memory is compiled arguments plus outputs plus temporaries minus
  aliased bytes. It excludes other live arrays and runtime allocations.
  It measures neither process RSS nor device VRAM.
- These are single runs in a fixed order on a shared laptop. Variation,
  thermal changes and background activity can affect timings. The older
  [December 15 notes](../opt/jax_optim/README.md) contain different CPU times.
  The memory estimates are more consistent between the two runs.

## Relationship to prior work

[Optimizer Fusion](https://arxiv.org/abs/2104.00237) and
[LOMO](https://arxiv.org/abs/2306.09782) motivated updates during backward.
[JAX issue 30338](https://github.com/jax-ml/jax/issues/30338) discusses
automatic fusion, scans and custom backward rules. The outstanding lead in
the December 15 research note, [JAX issue 32468](https://github.com/jax-ml/jax/issues/32468),
concerns masked gradients and accumulation through array references.
It does not supply a matched benchmark for this design. The implementation
here uses [vector-Jacobian products](https://docs.jax.dev/en/latest/_autosummary/jax.vjp.html)
inside an explicit reverse scan. No priority claim follows from this survey.

See the [reproduction commands and constraints](../opt/jax_optim/README.md).
The next hardware question is whether the same trade-off survives on Radeon
with identical seeds, clipping thresholds and donation settings.
