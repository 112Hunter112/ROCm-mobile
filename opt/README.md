# GPU kernel and LLM optimization on an RX 6800M

PyTorch on ROCm, plus hand-written HIP kernels compiled at run time.

## Reproduce the analysis on a CPU

From `opt/`, the following commands need only Python 3.10 or later.
They check the original file hashes and analyze the saved trials.

```sh
python -m unittest -v test_results
python overhead.py --report --paired --log results/overhead_ab.jsonl
```

With PyTorch and Transformers installed, `python -m unittest -v test_models`
also checks quantization, frozen weights, the seeded split and answer masking.
No pretrained weights are needed for these tests.

## Before any GPU run

The test laptop previously shut down under sustained GPU load. Only run on a
dedicated, monitored Linux system. Identify the discrete Radeon first.
`NOOKS_DRM_DEVICE` defaults to `/sys/class/drm/card1/device`. Set it to the
correct device and verify that it matches the GPU selected by the runtime.
The checks read the current clock mode and require a valid junction reading
below 85 °C. They cannot protect against a sudden temperature rise during a
kernel. Keep workload clocks low and check the configuration before starting.

    python rocm_guard.py

For the original RX 6800M trials the ROCm environment used these settings.
The architecture override is an experimental workaround specific to the test
machine. Check device enumeration before using it on another host.

    source ~/venv/bin/activate
    export HSA_OVERRIDE_GFX_VERSION=10.3.0   # gfx1031 runs gfx1030 kernels
    export HIP_VISIBLE_DEVICES=0             # the 6800M only

## Scripts

| Script | What it measures |
|---|---|
| `bench.py` | Bandwidth, roofline, batching, launch and allocation cost |
| `gemm.py` | Matrix multiply in five steps, from naive to register-tiled, against rocBLAS |
| `hipk.py` | Matrix-vector kernels: fp16, and int8 read straight from VRAM |
| `llm_opt.py` | Qwen2.5-0.5B, one change at a time |
| `lora.py` | Hand-written LoRA fine-tuning |
| `prof.py`, `whichkernel.py` | Which GPU kernels run, and for how long |
| `overhead.py`, `run_overhead_ab.sh` | Slowdown caused by the Nooks module |

## Measured on 2026-11-26

RX 6800M at locked low clocks (shader 300 MHz, memory 96 MHz), kernel
7.0.0-31-generic. These are not full-speed numbers.

Matrix multiply, fp32, 2048 x 2048. Peak at this clock is 1.54 TFLOPS.

| Kernel | ms | TFLOPS |
|---|---|---|
| K1 naive | 837.26 | 0.021 |
| K2 coalesced | 228.90 | 0.075 |
| K3 shared-memory tiles | 129.95 | 0.132 |
| K4 4x4 in registers | 34.68 | 0.495 |
| K5 8x8 in registers, vector loads | 19.33 | 0.889 |
| rocBLAS | 12.73 | 1.349 |

Two later runs of K5 gave 0.967 and 0.964 TFLOPS.

Matrix-vector, 16384 x 8192 (one large decode step):

| Kernel | ms |
|---|---|
| fp16, rocBLAS | 49.6 |
| fp16, `gemv_f16` | 11.5 |
| int8, dequantize then multiply | 123.1 |
| int8, fused `gemv_i8` | 5.2 |

Raw logs for the LLM, LoRA and overhead runs are in `results/`.

### What the paired logs establish

Eight rounds alternate the order of one loaded and one unloaded process.
For each round, compute `100 × (loaded − unloaded) / unloaded`. Report the
median of the eight changes and a percentile interval from 10,000 resamples
of complete rounds with seed 0. Negative values mean shorter observed times.

| Phase | Median change | 95% bootstrap interval |
|---|---:|---:|
| Whole process | −0.32% | −3.31% to +1.02% |
| Process excluding allocation | −0.24% | −4.03% to +1.46% |
| Torch compute | −0.27% | −8.49% to +1.46% |

The intervals cross zero. These eight rounds used the earlier Linux build,
so they cannot establish overhead for the current ledger. See the
[research log](../docs/research-log.md). The 21 trials in `overhead.jsonl`
are a separate, unpaired experiment. The report rejects incomplete pairs.

For a new run on a dedicated host, build the ledger for the running kernel,
leave it unloaded, activate your ROCm environment and run
`bash run_overhead_ab.sh 8`. The script requires sudo for module operations.
It writes a new file for each experiment and attempts to leave the module
unloaded. The stored files in `results/` remain unchanged.

### LoRA workload

The [saved run](results/lora_results.json) used 240 synthetic examples for
training and 60 for evaluation. Exact matches rose from 36/60 to 59/60,
including 29/30 on held-out templates. This evaluates formatting and a
synthetic keyword task. It says nothing about real legal decisions.
Median step time was 2.113 s, median optimizer time 8.26 ms and peak allocated
VRAM 5.16 GiB. The ratio of those medians is 0.39%, so accelerating only
the optimizer has little scope to speed up this particular workload.

## Not yet run

`llm_opt.py --configs int8-w int8-fused --batches 1` uses `gemv_i8` inside the
model. The Python side was checked on CPU against the slow path; it has not run
on the GPU, so there is no speedup to report.

For the separate training-step experiments, see [JAX and Optax](jax_optim/).
Their CPU measurements use a small transformer with synthetic inputs.

### Attribution

The matrix multiplication exercises follow the tiling and register-blocking
ideas discussed in [Simon Boehm's CUDA worklog](https://siboehm.com/articles/22/CUDA-MMM).
Model experiments use Qwen2.5-0.5B-Instruct. No model weights, vendor runtime
or third-party source distribution is included here. See the
[model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) for model terms.
