# Nooks-GPU: Fault Isolation and Recovery for GPU Drivers

**Research project outline — extending Nooks (SOSP '03) and Shadow Drivers (OSDI '04) to modern GPU/accelerator drivers, with `amdgpu` as the target.**

Parth Aditya · University of Wisconsin–Madison
Advisor context: Prof. Michael Swift's driver-reliability line of work

---

## 1. Motivation

Device drivers have been the dominant source of OS failures for two decades. The
Nooks work showed that drivers could be isolated in lightweight kernel
protection domains so a driver fault does not corrupt the kernel, and Shadow
Drivers showed that a failed driver can be restarted and its state *replayed*
so applications never notice.

Both systems were built and evaluated on the drivers of their era: network
cards, sound cards, and IDE storage. Those drivers share three properties that
made recovery tractable:

1. **Small, class-standardized kernel interfaces** (e.g. every NIC implements
   `net_device_ops`), so one shadow driver covers a whole class.
2. **Modest, reconstructible state** — a NIC's state is roughly its
   configuration plus in-flight packets, which can be dropped safely.
3. **Kernel-mediated I/O paths** — every request passes through an
   interposable kernel API.

Modern GPU drivers violate all three. `amdgpu` is the largest driver in the
Linux tree (millions of lines including generated headers). Its userspace
interface is not a small class API but a large per-driver `ioctl` surface
(GEM buffer objects, GPU VM mappings, command submission, contexts, plus the
entirely separate KFD/ROCm compute path). Its per-process state is large and
long-lived: buffer objects backed by VRAM, CPU mappings of GPU memory, GPU
page tables, hardware queues. And userspace submits work through mapped
doorbells/queues that bypass the kernel entirely on the fast path.

Meanwhile GPUs have become the most important peripheral in the machine: a
GPU driver fault during an ML training run or on a desktop compositor takes
down the workload with it. `amdgpu` does have in-kernel reset support
(`amdgpu_gpu_recover`, and recently finer-grained per-queue/pipe resets), but
reset is *device* recovery, not *application* recovery — contexts are lost and
clients typically receive errors or crash.

**The research question:** can the Nooks/Shadow-Driver approach — passive
state tracking plus transparent restart-and-replay — be extended to a driver
of this scale and statefulness, and what does its state actually look like
under real workloads?

## 2. Background: what we are extending

- **Nooks** (Swift, Bershad, Levy — SOSP 2003): runs drivers in lightweight
  in-kernel protection domains; wrappers (XPC) interpose on every
  kernel↔driver call; an object tracker records kernel objects handed to the
  driver so they can be reclaimed after a fault.
- **Shadow Drivers** (Swift et al. — OSDI 2004): a per-class kernel agent that
  runs in *passive mode* during normal operation, taping the driver↔kernel
  interface and logging the state-defining calls; on failure it switches to
  *active mode*, impersonates the driver to its clients, restarts it, and
  replays the log to restore state.

The two ideas we carry forward are (a) the **passive-mode state tap** and
(b) the **replay-based recovery** model. The key adaptation is that for a GPU
the tap point is the ioctl/file-ops surface plus a handful of internal
functions, not a class interface — and the state to replay is orders of
magnitude larger.

## 3. Related work (positioning for the paper)

- **KSplit** (OSDI '22, best paper): automates identifying shared state for
  driver isolation; demonstrates isolation is now bottlenecked by interface
  complexity — exactly the problem a GPU driver maximizes.
- **LXDs / LVDs / Microdrivers**: isolation via IDL-generated glue and
  user/kernel splitting; none target GPU-class drivers.
- **CRIUgpu** (2025): transparent checkpointing of GPU workloads via
  CRIU + vendor plugins — checkpoint/restore is the userspace-cooperative
  cousin of shadow-driver replay, and a useful baseline.
- **Glider**: GPU library drivers for security — restructures the driver
  rather than observing it.
- **amdgpu's own reset/telemetry infrastructure**: `amdgpu_gpu_recover`
  debugfs hook, devcoredump on reset, per-ring debugfs files. These recover
  the *device* but not *client state* — the gap this project targets.
- **eBPF-era observation tooling** (kprobes/ftrace/tracepoints): makes the
  passive-mode tap deployable on a **stock kernel with no patches**, which
  none of the 2003-era systems could do. This is our observation substrate.

## 4. System design

The project is structured as four phases. Phases 1–2 are observation science
(and are publishable as a workload/state characterization on their own);
phases 3–4 are the isolation/recovery contribution.

### Phase 1 — `nooks_gpu`: per-process GPU state tracker (kprobes + debugfs)

A loadable kernel module — no kernel patches, works on a stock distro kernel —
that attaches kprobes to the amdgpu ioctl surface and key internal functions:

- `amdgpu_drm_ioctl` (all render-node traffic), `amdgpu_gem_create_ioctl`,
  `amdgpu_gem_va_ioctl` (GPU VM map/unmap), `amdgpu_cs_ioctl` (command
  submission), `amdgpu_ctx_ioctl` (context lifecycle), `amdgpu_gem_mmap`
  and the KFD compute path (`kfd_ioctl`) used by ROCm/PyTorch.
- `amdgpu_device_gpu_recover` to timestamp and attribute GPU resets.

It maintains a per-process (tgid-keyed) table of counters and lifetimes —
buffers created/freed, mappings, contexts, submissions, last activity — and
exposes it live through `debugfs` (`/sys/kernel/debug/nooks_gpu/`). This is
the passive-mode shadow driver's "tape", reconstructed from outside the
driver. Probes that fail to resolve on a given kernel are skipped gracefully,
so the module degrades instead of breaking across kernel versions.

### Phase 2 — Driver behavior characterization under real workloads

Using the Phase 1 module plus ftrace/tracepoints on RDNA2 hardware
(RX 6800M), characterize:

- the **ioctl mix and rate** of (a) PyTorch/ROCm training and inference,
  (b) graphics workloads (compositor, glmark2), (c) hybrid desktop use;
- the **size and lifetime distribution of per-process state** (how much would
  a shadow driver have to replay, and how fast does it churn?);
- the **blast radius of naturally occurring and induced GPU resets**: which
  processes die, which survive, what errors userspace sees.

The goal is to measure how many objects and bytes would need to be
restored for each workload.

### Phase 3 — Fault injection and failure study

Inject faults at the tracked boundary (kprobe/eBPF `override_return` on
error-injection-capable functions, plus forced resets via the
`amdgpu_gpu_recover` debugfs hook) and measure outcome classes: kernel oops,
device reset, hung queue, application error, silent corruption. This mirrors
the fault-injection methodology of the original Nooks evaluation, updated for
a GPU.

### Phase 4 — Recovery prototype (shadow-driver-style)

Scoped, in increasing ambition:

1. **Recovery observatory** — correlate samples with reset notifications
   and report which objects disappeared. Causality and content loss require
   independent checks.
2. **Guided re-attach**: for the ROCm compute path, snapshot the tracked
   state and replay context/queue/BO *creation* after a reset so a
   cooperating runtime can resume without a full process restart.
3. **Stretch — transparent survival**: shadow-driver-style impersonation for
   a narrow workload class (inference loop), where the tap log is sufficient
   to replay state with no application cooperation.

## 5. Evaluation plan

- **Overhead** of passive tracking: kprobe cost on the ioctl hot path,
  measured as end-to-end slowdown on PyTorch step time and glmark2 FPS
  (target: <2%).
- **Coverage**: tracked state vs. ground truth from amdgpu's own debugfs
  (`amdgpu_vm_info`, GEM lists) — does the external tap see everything?
- **Recovery**: success rate and downtime per workload class for each
  Phase 4 level, vs. baselines (plain GPU reset; CRIU-style checkpointing).

## 6. Original plan (Sep – Dec 2026)

These are proposed milestones. Section 8 describes completed work and
the [research log](research-log.md) records the development periods.

| When | Milestone |
|------|-----------|
| Sep | Phase 1 module functional on stock kernel; validated against amdgpu debugfs ground truth |
| Oct | Phase 2 characterization on RDNA2 (PyTorch + graphics); ftrace methodology written up |
| Nov | Phase 3 fault-injection study; Phase 4 level-1 recovery observatory |
| Dec | Paper draft (workshop-length); Phase 4 level-2 prototype as far as it gets |

## 7. Improvement directions beyond the initial scope

- **eBPF port** of the tracker (fentry/fexit + BPF maps) for lower overhead
  and safer deployment than raw kprobes.
- **KFD-first recovery**: the ROCm compute path has fewer, better-defined
  objects than the graphics path — likely the right first target for replay.
- **Multi-GPU / partitioned-GPU** state tracking.
- **Correlation with devcoredump**: attach the per-process state snapshot to
  the kernel's device coredump at reset time — potentially upstreamable.
- **Cross-driver generality**: repeat the characterization on another DRM
  driver (i915/xe) to argue the approach is not amdgpu-specific.

## 8. Implementation and measurements (2026-12-23)

- This repo previously hosted the broader ROCm-Mobile pitch; the project has
  pivoted to the Nooks-GPU scope above.
- The [research report](recovery-study.md) covers the event counter,
  object ledger, Rust reader and cooperative replay experiment.
- **Run on the RX 6800M (2026-11-26)**: an earlier build of the ledger. Its
  overhead on a PyTorch workload was too small to detect: -0.24%, 95% CI
  -4.0% to +1.5% over 8 interleaved rounds (logs in `opt/results/`). That
  measurement does not establish the <2% target for the current build.
- **Run in a VM (repeated 2026-12-23)**: `nooks_ledger` itself, on Ubuntu kernels
  6.8.0-147 and 7.0.0-43, against the real amdgpu module without a GPU and
  against a mock driver. [Guest transcripts](../nooks-gpu/ledger/README.md)
  show the coverage and deliberate job failures. This version still needs
  a physical GPU run.
- **Workload and reset analysis**: [nooksctl](../nooks-gpu/nooksctl/)
  records workload samples and reports hook rates, per-process memory peaks,
  object turnover and observed changes around reset events. The example
  captures a mock notification and deliberate process exit in QEMU.
- The controlled fault study classified 480 submissions across two guests.
  The cooperating client produced byte-identical results on all 64 restored
  runs and rejected 24 controls. The mock client deliberately discards its
  state after the marker. The computation runs on shared pages in the guest.
- **Still open** — compare with real kernel accounting, characterize physical
  workloads, measure fault outcomes and establish application recovery on a
  Radeon. No physical reset has been captured with this ledger.

## References

- M. Swift, B. Bershad, H. Levy. *Improving the Reliability of Commodity
  Operating Systems* (Nooks). SOSP 2003. https://nooks.cs.washington.edu/nooks-sosp.pdf
- M. Swift et al. *Recovering Device Drivers* (Shadow Drivers). OSDI 2004.
  https://www.usenix.org/legacy/event/osdi04/tech/swift/swift.pdf
- Y. Huang et al. *KSplit: Automating Device Driver Isolation.* OSDI 2022.
  https://www.usenix.org/conference/osdi22/presentation/huang-yongzhe
- CRIUgpu: *Transparent Checkpointing of GPU-Accelerated Workloads.*
  https://arxiv.org/pdf/2502.16631
- amdgpu kernel documentation: https://docs.kernel.org/gpu/amdgpu/index.html
  (debugfs: https://docs.kernel.org/gpu/amdgpu/debugfs.html)
- Swift group, *Reinventing Device Drivers*: https://pages.cs.wisc.edu/~swift/projects/drivers.html
