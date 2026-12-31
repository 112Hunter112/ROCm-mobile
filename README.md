# Nooks-GPU

**How much application state can a Linux GPU driver observer recover?**
This branch tracks AMD GPU objects, records what changes around a reset
notification and tests a cooperating client in QEMU. The client can
recreate the objects from the ledger. It also needs a separate copy of
the buffer contents to continue correctly.

[Research report](docs/recovery-study.md) · [Optimizer study](docs/optimizer-study.md) · [Dated Linux source](docs/linux-history.md) · [Project outline](docs/nooks-gpu-project-outline.md)

## Results at a glance

| Experiment | Observation | Scope |
|---|---|---|
| [Job tracking](nooks-gpu/ledger/README.md#controlled-job-failures) | 480/480 controlled cases classified correctly | Linux 6.8 and 7.0 in QEMU |
| [Cooperative replay](nooks-gpu/ledger/README.md#cooperative-replay) | 64/64 restored runs matched uninterrupted output. All 24 negative controls stopped safely. | CPU work on mock-driver shared memory |
| [Tracker overhead](opt/) | −0.24% median, 95% interval −4.03% to +1.46% | Eight paired rounds on an RX 6800M with an earlier tracker |
| [JAX optimizer](docs/optimizer-study.md) | Estimated memory fell from 873.2 to 696.7 MiB with layer-wise updates. The unrolled control used 676.7 MiB. | CPU compilation and timed training steps |
| [JAX speed study](docs/jax-speed-study.md) | A persistent vector cut isolated optimizer time from 12.86 to 5.92 ms. The fastest full training step went from 1,052 to 833 ms. | FP32 CPU |

Physical Radeon recovery and overhead for the current build are open
questions. The guest has no GPU passthrough.

## Try it offline

From the repository root, Python 3.10 or newer can verify the saved
measurements without downloading models or opening any device.

```sh
python scripts/check.py
```

With Rust, Cargo, rustfmt and Clippy, add `--rust` to build and check
the reader. To inspect a recorded reset window directly, run

```sh
cargo run --locked --manifest-path nooks-gpu/nooksctl/Cargo.toml -- report nooks-gpu/nooksctl/examples/mock-reset.nooks
```

The example shows a reset reporter and a different process whose two
buffers disappear after an explicit process exit. The report only describes
what the samples show.

| Additional check | Environment |
|---|---|
| `python scripts/check.py --linux` | Linux, Bash, GCC and Linux DRM/KFD userspace headers |
| `python scripts/check.py --models` | [CPU PyTorch and Transformers](opt/README.md) |
| `python scripts/check.py --jax` | [JAX CPU environment](opt/jax_optim/README.md) |
| [Boot the guest](nooks-gpu/ledger/README.md#test-without-a-gpu) | Matching kernel, modules, headers, static BusyBox and QEMU |

## Components
- [Event tracker](nooks-gpu/) — per-process activity and return codes.
- [Object ledger](nooks-gpu/ledger/) — live buffers, mappings, contexts,
  queues, jobs and reset observations. The [VM tests](nooks-gpu/ledger/test/)
  exercise the tracker without passing a GPU through to the guest.
- [nooksctl](nooks-gpu/nooksctl/) — a Rust tool for reading, comparing and
  checking snapshots. It can analyze saved data on a laptop without ROCm.
- [ROCm experiments](opt/) — HIP kernels, inference, LoRA and a paired
  tracker overhead measurement with [preserved inputs](opt/results/).
- [JAX and Optax](opt/jax_optim/) — compare updates inside a scanned
  backward pass with a conventional optimizer step. Read the
  [memory, speed and clipping study](docs/optimizer-study.md).
- [Research log](docs/research-log.md) — dated work sessions and the
  provenance of the Linux measurements. The [94 reconstructed changes](https://github.com/112Hunter112/ROCm-mobile/commits/f25c6f956dc34b59a747290617718ecaee55fe1c/)
  record reported author dates. The original Linux Git objects were unavailable.
- `kernel/layer2_pm/` — earlier ROCm-Mobile Layer 2 exploration (power
  management, workload classification, memory tiering), kept for reference.

## Licensing

The [MIT license](LICENSE) covers the repository's original work unless a
file or component names another license. The Nooks kernel modules and mock
driver carry the Linux `GPL-2.0` identifier for [GPL version 2 only](LICENSES/GPL-2.0-only.txt).
The Rust reader uses the equivalent `GPL-2.0-only` SPDX identifier.
See the [Linux licensing rules](https://docs.kernel.org/process/license-rules.html).
