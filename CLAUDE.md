# Nooks-GPU project context

This repo is the Nooks-GPU research project: fault isolation and recovery for
the amdgpu driver, extending Nooks (SOSP '03) and Shadow Drivers (OSDI '04).
Read `docs/nooks-gpu-project-outline.md` before making changes.

## Layout

- `nooks-gpu/` — Phase 1 kernel module: kprobes-based per-process amdgpu
  state tracker with debugfs output. The active work area.
- `nooks-gpu/ledger/` — per-handle amdgpu ledger module; tests run in a VM
  with `ledger/test/run-vm.sh`.
- `nooks-gpu/nooksctl/` — Rust reader for the ledger (`cargo test`).
- `opt/` — PyTorch/ROCm and HIP kernel experiments; read its README's clock
  warning before any GPU run.
- `docs/` — project outline and research notes.
- `kernel/layer2_pm/` — legacy ROCm-Mobile exploration; reference only, do
  not extend.

## Kernel-code rules for this repo

- kprobe/kretprobe handlers run in atomic context: no sleeping, no mutexes,
  spinlock_irqsave + GFP_ATOMIC only.
- Every probe must degrade gracefully if its symbol is missing — register
  failures are logged and skipped, never fatal (stock-kernel portability is
  a core project claim).
- Compile-test before committing:
  `apt-get install -y linux-headers-generic` then
  `make -C nooks-gpu KDIR=/lib/modules/<ver>/build`. Run `make clean` before
  committing; build artifacts are gitignored.
- Kernel style: tabs, /* */ comments, guard clauses, no typedefs for structs.

## Integrity rules

- Never backdate commits or fabricate commit history.
- Never write claims about experimental results (overhead numbers, workload
  characterization, recovery rates) until the experiment has actually run on
  hardware. The outline's §8 "Honest status" must be kept current.
- Hardware runs happen on the RDNA2 laptop (RX 6800M), not in this
  container. This container can only compile-test.
