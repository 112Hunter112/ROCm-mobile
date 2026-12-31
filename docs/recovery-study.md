# What can an AMD GPU object ledger recover?

*Research report · December 2026 · Parth Aditya*

## Abstract

A Linux kernel module can record the arguments used to create GPU objects,
but those arguments leave an important question open. Will the application
get the same answer if it recreates the objects and continues?

We tested a cooperative client in two QEMU guests. It rebuilt five kinds of
objects with fresh handles and restored a saved buffer. **All 64 restored
runs produced the same bytes as uninterrupted execution.** The client
rejected 24 controls with missing data, damaged data or a failed allocation.
A metadata-only rebuild created the expected objects and still failed the
data check every time. These results cover CPU computation over shared
memory in a mock driver. Recovery of a physical Radeon remains untested.

## 1. Where to observe a GPU workload

[Nooks](https://nooks.cs.washington.edu/nooks-sosp.pdf) used object
tracking alongside driver isolation. [Shadow Drivers](https://www.usenix.org/legacy/event/osdi04/tech/swift/swift.pdf)
recorded state so a replacement driver could resume service. Our prototype
explores one part of that idea. It watches creation and release operations
in a stock kernel and gives a cooperating client enough information to
recreate a small set of objects. It does not isolate the driver from the
kernel or intercept every GPU instruction.

On AMD hardware a single application may allocate through both a DRM render
node and the Kernel Fusion Driver (KFD). A DRM handle belongs to an open
file. KFD state can survive a close of the device node. The
[ledger](../nooks-gpu/ledger/nooks_ledger.c) tracks these lifetimes separately.
It records successful creations and associates scheduler completions with
the original fence. A generation counter distinguishes two lifetimes of the
same numeric handle. A client taking a snapshot must still quiesce its own
operations because the ledger enumerates the table in pieces.

The [Rust reader](../nooks-gpu/nooksctl/) adds another view. It compares
objects across time and reports which processes held allocations near a
reset notification. In the [example capture](../nooks-gpu/nooksctl/examples/mock-reset.nooks)
process 150 reports a reset while process 136 holds 64 MiB of requested
VRAM and 16 MiB of GTT memory. The test then terminates process 136.
Attributing all lost state to the reporting process would miss both buffers.
The sequence alone cannot establish why a real client exited.

## 2. Experimental setup

The [guest harness](../nooks-gpu/ledger/test/run-vm.sh) boots x86-64 Linux
under QEMU software emulation with four virtual CPUs, 2 GiB of memory,
no network and no GPU passthrough. We tested Ubuntu kernels 6.8.0-147 and
7.0.0-43. The real amdgpu driver loaded without a physical device for a
probe attachment test. After unloading it, a mock render node and KFD
interface accepted controlled ioctl requests.

The mock uses Linux DRM handles, the kernel scheduler, fences and shared
memory. It emulates AMD contexts, virtual mappings and KFD requests.
A VRAM request in this guest is a request label. The buffer contents
live in system memory. The guest uses
[dma-buf synchronization](https://docs.kernel.org/driver-api/dma-buf.html)
around CPU access to the exported shared pages.

### Tracking under load

Eight threads made 160,000 create or import and close pairs in each guest.
The test also submitted jobs, exercised handle reuse, split and replaced
mappings, and checked cleanup after process exit. Afterward, a separate
allocation loop stayed active across five module reloads. Each reload had
to record fresh traffic.

| Observation | [6.8 transcript](results/vm-6.8.0-147.txt) | [7.0 transcript](results/vm-7.0.0-43.txt) |
|---|---:|---:|
| Hooks attached to real driver without a GPU | 22/23 | 23/23 |
| Jobs before the controlled fault trials | 35,105 | 35,105 |
| Normal / error / late / aborted | 35,101 / 2 / 1 / 1 | 35,101 / 2 / 1 / 1 |
| Dropped records or live objects after teardown | 0 | 0 |
| Successful reloads under traffic | 5/5 | 5/5 |

The missing 6.8 hook is `drm_dev_wedged_event`. Hook availability measures
whether a symbol could be instrumented. The guest has no independent AMD
VRAM accounting source, so hardware memory coverage remains unknown.

### Controlled faults

Each guest ran 40 rounds of six cases. One outstanding submission at a time
allowed the harness to compare all outcome counters before and after each
injection. The last case held a fence, emitted a notification and explicitly
released the fence. Both the held job and a 4 KiB allocation had to remain
visible at the marker. The last 32 records had to be ordered correctly after
the ring wrapped.

| Scenario | Observed outcome | Matched across both guests |
|---|---|---:|
| Normal dispatch | Completed | 80/80 |
| Scheduler I/O error | Error | 80/80 |
| Fence cancellation despite a successful return | Error | 80/80 |
| Submission stopped after arming | Aborted | 80/80 |
| Normal completion callback bypassed | Late | 80/80 |
| Held fence with a reset marker | Live until release, then completed | 80/80 |

The cancellation case illustrates why tracking the ioctl return alone
is insufficient. The fence carries the failure. These deterministic tests
check classification and cleanup. They do not estimate real fault rates.

## 3. Rebuilding a cooperating client

The [client](../nooks-gpu/ledger/test/recovery.c) runs six deterministic
CPU steps over a shared GEM buffer. One execution proceeds uninterrupted.
A second execution pauses after three steps and follows this sequence.

1. Copy the data and read the GEM buffer, GPU mapping, context, KFD
   allocation and queue records while the client is quiescent.
2. Emit a mock notification. Deliberately release the resources and
   verify that the ledger has no remaining rows for this process.
3. Occupy the old GEM handle number. Request fresh objects and use the new
   GEM handle at the old virtual address. Check the new generations and
   every saved creation argument used by this client.
4. Restore and compare all bytes before resuming. Run the final three
   steps and compare every byte with the uninterrupted execution.
5. Release the new graph and check for leaked objects.

The controls exercise distinct failure modes. Eight runs rebuilt the
metadata without copying the bytes. Eight flipped one bit after restoration.
Eight requested an invalid allocation after creating three objects. All 24
stopped before resuming and left no tracked objects.

## 4. Timing and interpretation

Each cell below summarizes 16 successful trials. The clock starts before
the notification and stops when the buffer has passed verification. It
includes explicit release, reconstruction, debugfs reads and restoration.
It excludes the earlier checkpoint copy and the last three CPU steps.
The [timing breakdown](../nooks-gpu/ledger/README.md#cooperative-replay)
reports those copies and the rebuild time separately.

| Guest | Buffer | Median time to resume | Middle 50% |
|---|---:|---:|---:|
| 6.8 | 64 KiB | 26.222 ms | 24.527–27.555 ms |
| 6.8 | 1 MiB | 52.264 ms | 50.371–54.450 ms |
| 7.0 | 64 KiB | 28.615 ms | 26.735–30.836 ms |
| 7.0 | 1 MiB | 58.594 ms | 56.816–63.288 ms |

The larger buffer took about twice as long to restore in each guest.
Two sizes cannot establish a scaling law. Guest scheduling, page faults,
host load and the fixed order of sizes all affect the comparison.
A single boot per kernel also limits any comparison between kernels.
No physical GPU reset latency is included.

### Separate hardware evidence

An [earlier Linux run](../opt/results/overhead_ab.jsonl) on an RX 6800M
compared an earlier tracker with the unloaded condition over eight paired
rounds. The median change in wall time excluding allocation was −0.24%
with a 95% paired bootstrap interval of −4.03% to +1.46%. The interval
includes zero. The [analysis](../opt/README.md) cannot establish the
current ledger's overhead or the proposed 2% budget.

## 5. Reproduction and open questions

From the repository root, run `python scripts/check.py` for the saved-data
checks. Run `python scripts/verify_vm.py` for the timing tables alone.
The [guest instructions](../nooks-gpu/ledger/README.md#test-without-a-gpu)
explain how to collect new transcripts. Preserve the kernel release, module
revision, host configuration and complete logs when comparing reruns.

A hardware evaluation needs a dedicated, monitored Radeon system. First
compare quiescent allocations with DRM fdinfo, KFD accounting and
[AMDGPU debugfs](https://docs.kernel.org/gpu/amdgpu/debugfs.html). Record
unsupported hooks and missing accounting separately. Reject measurements
with missed probes, dropped records, unexplained live objects or sensor
failures. Repeat the paired overhead experiment on the current build.

The next research question is how a runtime could checkpoint data that
changes while work is in flight. A real client also has device execution
state, external sharing and queue contents to reconcile.
[CRIUgpu](https://arxiv.org/abs/2502.16631) offers a relevant comparison
for a future checkpointing study. We did not run that baseline or test
transparent application survival.

## December 31 regression

Both kernels passed the same 240 fault cases, 32 restorations, 12 negative
controls and five live reloads per guest after the event-counter changes.
This repeat ran the two QEMU guests concurrently and took longer. The
timing table above uses the earlier nonconcurrent captures.
See [event-counter verification](../nooks-gpu/README.md#reading-the-counters).
