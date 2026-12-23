# nooks_gpu — per-process amdgpu state tracker

> For per-object state rather than event counts on amdgpu, see
> [`ledger/`](ledger/README.md) and its [Rust reader](nooksctl/README.md).

Phase 1 of the Nooks-GPU project (see `docs/nooks-gpu-project-outline.md`):
a passive observation layer in the spirit of Shadow Drivers (OSDI '04),
implemented with kprobes so it loads on a **stock kernel with no patches**.

## What it does

- Driver knowledge lives in **probe profiles** selected at load time:
  `profile=amdgpu` (default), `i915`, `xe`, or `generic` (DRM core only —
  works with any driver). Adding a driver means adding one profile table.
- The amdgpu profile probes the ioctl surface (`amdgpu_drm_ioctl`,
  `amdgpu_gem_create_ioctl`, `amdgpu_gem_va_ioctl`, `amdgpu_cs_ioctl`,
  `amdgpu_ctx_ioctl`), the KFD/ROCm path (`kfd_ioctl`), and the reset entry
  point (`amdgpu_device_gpu_recover`). DRM-core symbols
  (`drm_gem_close_ioctl`, `drm_gem_mmap`) are probed under every profile.
  All symbol names are verified against kernel source, which is how we
  caught that `amdgpu_mmap` does not exist — amdgpu uses core
  `drm_gem_mmap` as its mmap handler.
- Pairs entries with return values via kretprobes: buffer creation
  success/failure, command-submission failures, and a per-process
  **live buffer-object estimate** (`create_ok - gem_close`).
- Tracks a tgid-keyed table: per-process event counters, comm, first/last
  activity, whether the process is still alive.
- Records the last 32 GPU reset events with the task that triggered them.
- Probes that don't resolve on your kernel are skipped, not fatal.

## Build & run (needs a machine with an AMD GPU + amdgpu loaded)

```sh
make                      # builds against /lib/modules/$(uname -r)/build
sudo insmod nooks_gpu.ko
sudo cat /sys/kernel/debug/nooks_gpu/processes
sudo cat /sys/kernel/debug/nooks_gpu/probes    # which probes attached
sudo cat /sys/kernel/debug/nooks_gpu/resets
sudo cat /sys/kernel/debug/nooks_gpu/stats
sudo rmmod nooks_gpu
```

Use a VM or a machine you can afford to reboot while developing; kprobes are
safe by design but this is kernel code under active development.

## Testing without AMD hardware (VM on any machine, incl. Apple Silicon)

Two options inside a Linux VM (UTM/Lima on macOS, or any x86 VM):

- `sudo modprobe amdgpu` — the module loads even with no AMD device, its
  symbols appear in kallsyms, and the amdgpu probes attach (they just never
  fire). Good for verifying load/attach/unload paths.
- `sudo insmod nooks_gpu.ko profile=generic` — probes DRM core's
  `drm_ioctl`, so the tracker produces *real* per-process counts against
  whatever DRM driver the VM uses (typically `virtio-gpu`).
- On Intel machines use `profile=i915` or `profile=xe` for full semantic
  tracking (create/submit/context), enabling the cross-driver comparison
  in the paper.

## Where would Apple Silicon (M-series) support go?

A new profile row in `ng_profiles[]` — that is the entire integration
surface. It is deliberately not there yet, for reasons documented in the
code: Asahi Linux has no GPU driver for M3-generation hardware at all, the
asahi driver is written in Rust (mangled kallsyms names need runtime
substring resolution instead of exact-name probes), and there is no
CUDA/ROCm-class compute stack for workload parity. On an M-series Mac the
supported path is a Linux VM with `profile=generic` (virtio-gpu).

## Status / caveats (honest)

- Compile-tested against Ubuntu 6.8.0-147-generic and 7.0.0-43-generic.
- **Not yet run on real RDNA2 hardware** — that is the immediate next step
  and requires the RX 6800M machine.
- The live-BO number is an estimate from create/close counts, not a handle
  set: it can drift on multi-DRM-driver systems (`drm_gem_close_ioctl` is
  core-DRM and counts closes for any driver), and it does not observe
  buffers freed implicitly at process exit. The separate ledger tracks handles,
  teardown, and individual KFD allocation and queue calls.
- `kfd_ioctl` in this event counter counts all ROCm ioctls as one class.
