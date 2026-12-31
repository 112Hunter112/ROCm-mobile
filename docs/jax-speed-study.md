# Where the JAX training step spends time

The December 31 experiments compare FP32 AdamW updates on an AMD Ryzen 9
5900HX under WSL2, with 16 logical CPUs available to JAX 0.12.1 and Optax
0.2.9. They use the same model parameters, input tokens, learning rate
and donation settings. Before timing each variant, the
harness runs three steps and checks the loss, parameters and both AdamW
moments against the original layout. The checks use relative tolerance
`5e-5` and absolute tolerance `5e-6`. Each timed call waits for execution
to finish. Compilation is timed separately. See
[JAX's benchmarking guide](https://docs.jax.dev/en/latest/benchmarking.html).

## Optimizer step on 336 LoRA-shaped tensors

| Layout | Median per update | Compiled memory estimate | Speed relative to tree |
|---|---:|---:|---:|
| Ordinary parameter tree | 12.86 ms | 67.1 MiB | 1.00× |
| Pack before each update | 45.76 ms | 100.7 MiB | 0.28× |
| Keep the parameters, gradients and moments packed | 5.92 ms | 67.1 MiB | 2.17× |

The optimizer inputs vary across elements. All compared parameters and
moments matched exactly after three steps. The persistent vector is
already packed when the timed executable starts. The result therefore
applies to an optimizer whose producer can supply gradients in that layout.
A runtime that receives a fresh tree each step also needs to account for the
cost of packing it. A first run gave a similar 2.19× ratio. The table reports
the repeat using the final validation settings. See the
[optimizer samples](results/jax-speed-optimizer-cpu.json).

A full training step can be dominated by other work. In the preserved
Radeon LoRA experiment, the optimizer's median 8.26 ms was 0.39% of the
2.113 s median step. Even a 10× reduction in just the optimizer would
save about 0.35% of that step if the rest of the pipeline stayed fixed.
See the [LoRA workload](../opt/README.md#lora-workload).

## Whole training step

The 54.5M-parameter model used batch 2 and sequence length 128. Each
variant has 24 timed steps across four rounds. The parameter count,
FP32 precision and optimizer are the same in each row. The
[training samples](results/jax-speed-train-cpu.json) include the raw timings.

| Training configuration | Median ms | IQR ms | Estimated MiB | Compile s | Speedup |
|---|---:|---:|---:|---:|---:|
| Checkpointed scan | 1051.91 | 344.86 | 873.2 | 1.40 | 1.00x |
| Scan with saved activations | 889.61 | 303.69 | 1081.0 | 1.42 | 1.18x |
| Checkpointed scan, four layers per iteration | 1084.52 | 334.15 | 922.7 | 1.61 | 0.97x |
| Four layers per iteration, saved activations | 1200.05 | 408.40 | 1153.0 | 2.30 | 0.88x |
| Fully unrolled with checkpointing | 930.87 | 246.21 | 906.7 | 2.39 | 1.13x |
| Fully unrolled with saved activations | 833.02 | 229.14 | 1039.7 | 2.37 | 1.26x |

The best tested configuration was **fully unrolled with saved activations**.
Its median step time fell from 1,051.91 to 833.02 ms. The speedup within
individual rounds ranged from 1.13× to 1.31×. The compiler memory estimate
rose from 873.2 to 1,039.7 MiB.

The following SwiGLU variants exceeded the numerical tolerance on the
54.5M-parameter model. The harness excluded them from timing.

- Wider SwiGLU, saved activations differed at 5 values. Maximum absolute error was 1.85e-05.
- Wider SwiGLU, four layers per iteration, saved activations differed at 5 values. Maximum absolute error was 1.85e-05.
- Wider SwiGLU, unrolled with checkpointing differed at 5 values. Maximum absolute error was 1.85e-05.

These results measure CPU execution. The compiler memory estimate and
the faster configurations still need a matched Radeon run.

## GPU work to prioritize

1. Profile a synchronized training step at the target batch and sequence
   length on a Radeon with a working ROCm JAX backend. Collect wall time,
   token throughput, launch counts, peak device memory and the breakdown
   across attention, matrix multiplication, loss and optimizer operations.
   See the [ROCm profiling guide](https://rocm.github.io/xla/scaling-book/rocm-profiling).
2. If the timeline shows many small pointwise kernels, keep the optimizer
   arrays in the layout used by the gradient producer and compare a fused
   update with the unchanged Optax control. Include any conversions in the
   end-to-end measurement.
3. For longer sequences, examine the attention forward and backward kernels.
   Test a supported fused backend and compare accuracy and memory at the same
   batch and sequence length. Availability depends on the GPU and ROCm build.
   See the [AMD optimization guide](https://rocm.github.io/xla/scaling-book/optimizations).
4. Compare mixed-precision matrix multiplication with FP32 optimizer
   state using identical training data. Track numerical drift and convergence
   as well as time. The results above use FP32 throughout. See
   [ROCm JAX compatibility](https://rocm.docs.amd.com/en/docs-7.2.2/compatibility/ml-compatibility/jax-compatibility.html).

## Reproduce on CPU

Use the [pinned JAX environment](../opt/jax_optim/README.md) and run from
`opt/jax_optim`. Choose a fresh path for each capture.

```sh
JAX_PLATFORMS=cpu python bench_speed.py optimizer --rounds 4 --steps 8 --output optimizer.json
JAX_PLATFORMS=cpu python bench_speed.py train --size small --batch 2 --sequence 128 --rounds 4 --steps 6 --output train.json
```

Each round shuffles variant order with a fixed seed and starts each variant
from the same state. Every block starts with two warmup updates. The JSON
stores the order, individual samples, comparison error, compile time and
compiler memory estimate. The compiler estimate excludes runtime allocations
and other arrays held by the benchmark.
