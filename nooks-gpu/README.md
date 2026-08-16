# nooks_gpu — per-process amdgpu state tracker

Phase 1 of the Nooks-GPU project (see `docs/nooks-gpu-project-outline.md`):
a passive observation layer in the spirit of Shadow Drivers (OSDI '04),
implemented with kprobes so it loads on a **stock kernel with no patches**.

## What it does

- Attaches kprobes to the amdgpu ioctl surface (`amdgpu_drm_ioctl`,
  `amdgpu_gem_create_ioctl`, `amdgpu_gem_va_ioctl`, `amdgpu_cs_ioctl`,
  `amdgpu_ctx_ioctl`, `amdgpu_mmap`), GEM handle close in DRM core
  (`drm_gem_close_ioctl`), the KFD/ROCm path (`kfd_ioctl`), and the reset
  entry point (`amdgpu_device_gpu_recover`).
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

## Status / caveats (honest)

- Compile-tested against stock Ubuntu 24.04 headers (6.8.0-generic).
- **Not yet run on real RDNA2 hardware** — that is the immediate next step
  and requires the RX 6800M machine.
- The live-BO number is an estimate from create/close counts, not a handle
  set: it can drift on multi-DRM-driver systems (`drm_gem_close_ioctl` is
  core-DRM and counts closes for any driver), and it does not observe
  buffers freed implicitly at process exit. A true per-handle table (capture
  the returned handle in the kretprobe) is the next step.
- `kfd_ioctl` counts all ROCm ioctls as one class; per-command decoding of
  the KFD ABI is planned.
