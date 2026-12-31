# Reducing the memory needed by an Optax training step

The current tests run on CPU. A run on the RX 6800M remains open.

## Reproduce on CPU

Use an isolated Python 3.12 environment from this directory.

```sh
python -m pip install -r requirements-cpu.txt
JAX_PLATFORMS=cpu python -m pytest -q
JAX_PLATFORMS=cpu python bench_optax.py train --size tiny --batch 2 --seq 32 --trials 5
```

- `fast_optax.py`: `make_fused_step` updates each layer inside the backward pass,
  so the full gradient is never stored. `flatten_small` packs only small tensors.
- `model.py`: small transformer used by the tests and benchmark.
- `bench_optax.py`: `train` (one change at a time) and `leaves` (336 LoRA-sized tensors).
- `test_fast_optax.py`: compares both against plain Optax in double precision.

## Measured comparisons

The [December 23 study](../../docs/optimizer-study.md) compares donated,
unrolled, fused and globally clipped steps on 54.5M parameters.

The [December 31 speed study](../../docs/jax-speed-study.md) compares
activation retention, scan unrolling, a wider SwiGLU projection and
optimizer layouts. For the conventional step, `make_plain_step` accepts
`remat=False` to save activations and `unroll=4` or `unroll=True` to
control the scanned loop. Check compile time and device memory at the
batch size you plan to use.

```sh
JAX_PLATFORMS=cpu python bench_optax.py train --size small --batch 2 --seq 128 --extended --trials 20 --json train.json
JAX_PLATFORMS=cpu python bench_optax.py leaves --trials 30 --json leaves.json
```

Choose a fresh path for each output. Two warmup steps update the model.
Their losses appear in the recorded trajectory and their timings are excluded.

## Limits

- `make_fused_step` matches a normal step only if the optimizer treats each
  tensor on its own (SGD, Adam, AdamW). `clip_by_global_norm` becomes per-layer
  clipping. To clip globally use the two-pass option below. Layers must
  be identical and stacked on a leading axis.
- Jit with `donate_argnums=(0, 1)`, or the saving is lost.
- bf16 momentum changes rounding, so results differ from plain AdamW. Its effect
  on training quality has not been tested.

### Global clipping

```python
opt = optax.adamw(1e-4)
state = init_state(opt, params)
step = make_fused_step(*model.make_fns(heads), opt, max_grad_norm=0.1)
step = jax.jit(step, donate_argnums=(0, 1))
params, state, loss = step(params, state, batch)
```

The first reverse scan reduces squared norms without updating the model.
The second recomputes each layer's gradients and clips with that single norm.
Use an optimizer without another clipping transform. Layers must be deterministic
across replays. The model adds both contributions from its tied input/output
embedding before computing the squared norm.

## CPU results (2026-12-15, JAX 0.12.1, Optax 0.2.9, WSL)

54.5M parameters, batch 2, sequence 128. "Need" is the compiler's figure for
arguments + outputs + scratch - donated buffers.

| Step | Median ms | Need MiB |
|---|---|---|
| AdamW | 470 | 1256 |
| + donate buffers | 493 | 873 |
| + `optax.flatten` | 746 | 1248 |
| + fused backward | 499 | 697 |
| + fused, bf16 momentum | 585 (IQR 112) | 589 |

Qwen-inspired synthetic shapes (419.6M parameters, batch 4, sequence 128), compiled
only: 6597 MiB donated, 5152 fused, 4342 fused with bf16 momentum.

Optimizer alone on 336 small tensors took 7.8 ms for AdamW, 25.5 ms for
`optax.flatten` and 9.0 ms for `flatten_small`. The number of compiled HLO
fusion instructions fell from 1011 to 344 (488 for `flatten_small`). This
count does not measure launches or speed on a GPU.

The first version of the fused step was 3x slower and used more memory: XLA
copied every stacked array at every layer. An `optimization_barrier` before the
writes fixed it. If memory rises after an edit, look for `copy(` in the HLO.

## Hardware experiment

Use a native Linux installation with a working ROCm JAX environment and review
the [hardware precautions](../README.md) first. Check the backend explicitly.

    python ../rocm_guard.py
    python -c "import jax; print(jax.devices()); assert jax.default_backend() == 'gpu'"
    python bench_optax.py leaves
    python bench_optax.py train --size small --batch 2

The RX 6800M does not appear in the [AMD WSL support matrix](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/wsl/wsl_compatibility.html).
Do not infer hardware support from a CPU run.

## Papers

- Optimizer Fusion, https://arxiv.org/abs/2104.00237: updating during the backward
  pass; 16% more throughput on MobileNetV2, batch 32, eager mode. Not usable with
  optimizers that need global information.
- LOMO, https://arxiv.org/abs/2306.09782: never holds more than one parameter's
  gradient; global-norm clipping then needs a second backward pass.
- AdaLomo, https://arxiv.org/abs/2310.10195: same idea with a factored second moment.
- Operator Fusion in XLA, https://arxiv.org/abs/2301.13062: XLA's horizontal fusion
  was motivated by the many small kernels of the optimizer step.
- PyLO slides, https://mlsys.org/media/mlsys-2026/Slides/3824_HZUGKXd.pdf: optimizer
  cost is fixed, so it matters less as the batch grows.
