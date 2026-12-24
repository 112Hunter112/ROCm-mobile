# ROCm-mobile → Nooks-GPU

This project has pivoted from the original ROCm-Mobile pitch (see
`rocm_mobile_pitch (1).pdf`) to **Nooks-GPU: fault isolation and recovery for
GPU drivers**, extending Nooks (SOSP '03) and Shadow Drivers (OSDI '04) to
the amdgpu driver.

- `docs/nooks-gpu-project-outline.md` — full project outline, related work,
  phases, and evaluation plan.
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
  provenance of the Linux measurements.
- `kernel/layer2_pm/` — earlier ROCm-Mobile Layer 2 exploration (power
  management, workload classification, memory tiering), kept for reference.

## Licensing

The [MIT license](LICENSE) covers the repository's original work unless a
file or component names another license. The Nooks kernel modules and mock
driver carry the Linux `GPL-2.0` identifier for [GPL version 2 only](LICENSES/GPL-2.0-only.txt).
The Rust reader uses the equivalent `GPL-2.0-only` SPDX identifier.
See the [Linux licensing rules](https://docs.kernel.org/process/license-rules.html).
