# ROCm-mobile → Nooks-GPU

This project has pivoted from the original ROCm-Mobile pitch (see
`rocm_mobile_pitch (1).pdf`) to **Nooks-GPU: fault isolation and recovery for
GPU drivers**, extending Nooks (SOSP '03) and Shadow Drivers (OSDI '04) to
the amdgpu driver.

- `docs/nooks-gpu-project-outline.md` — full project outline, related work,
  phases, and evaluation plan.
- `nooks-gpu/` — Phase 1: kprobes-based per-process GPU state tracker with a
  debugfs interface; loads on a stock kernel, no patches.
- `kernel/layer2_pm/` — earlier ROCm-Mobile Layer 2 exploration (power
  management, workload classification, memory tiering), kept for reference.