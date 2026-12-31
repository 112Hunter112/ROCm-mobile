# nooks_ledger: one record per live GPU object

`nooks_gpu` counts events. `nooks_ledger` keeps a record for every live buffer,
mapping, context, queue and in-flight job, with the arguments that created it.
That is the state a replay-based recovery would have to rebuild.

It needs no kernel patches. Hooks whose symbol is missing are logged and
skipped.

## Build and load

    make
    sudo kmodsign sha512 /var/lib/shim-signed/mok/MOK.priv \
        /var/lib/shim-signed/mok/MOK.der nooks_ledger.ko    # Secure Boot only
    sudo insmod nooks_ledger.ko
    sudo rmmod nooks_ledger

Files in `/sys/kernel/debug/nooks_ledger/` (root only):

| File | Contents |
|---|---|
| `summary` | Objects and memory per process |
| `objects` | Tab-separated records with a generation counter for each lifetime |
| `resets` | The last 32 GPU resets and how much state was live at each |
| `stats` | Hook counters, job outcomes and monotonic module start and sample times |

Save an object snapshot with
`sudo cat /sys/kernel/debug/nooks_ledger/objects > before.tsv`. It can contain
process names and addresses. Keep raw captures private.

Use [`nooksctl`](../nooksctl/) to summarize a snapshot, compare two files,
or check live VRAM totals against the kernel's DRM and KFD accounting.

The last column of `objects` is `generation`. It increases within a module
instance, including when a new object reuses an old handle. For jobs, the
printed key is this counter so the kernel fence pointer stays private. The
`a` through `d` columns are specific to each kind as documented in
`struct nl_obj`. `instance_ns` and `sampled_ns` in `stats` use the same
monotonic clock as reset events. Compare captures from one boot only.

## Test without a GPU

`test/run-vm.sh` boots a throwaway QEMU VM. It loads the module with no GPU
driver, with the real `amdgpu`, and with `test/mock`, a small driver that uses
amdgpu's function names and ioctls. `test/test_ledger.c` then checks every kind
of record. Run the script without arguments for usage. Keep the mock driver in
the guest. It registers the same device names as the real driver.

The guest must finish the object tests with no leaked objects or dropped
records. It also unloads and reattaches the ledger five times while a client
continuously allocates and closes buffers. Each reload must observe new calls.
The client deliberately keeps debugfs closed during this test because an open
reader pins the module. A guest failure, kernel warning with a stack trace,
missing completion marker or timeout fails the host command.

Set `NOOKSCTL` to the path of a statically linked x86-64 Linux reader to also
verify summary, diff, recording and reset reports against live mock clients.

Run from the repository root on Linux. Use an x86-64 kernel with kprobes,
debugfs and the AMD driver available as a module. Supply a matching kernel
build tree, boot image and module directory with a populated `modules.dep`.
Use a static BusyBox with the applets in the guest init script. The host
also needs GCC with static libc, Linux UAPI headers, make, kmod, zstd, gzip,
cpio and QEMU. Keep build paths outside directories with spaces.

```bash
set -eo pipefail
version=$(uname -r)
modules=/lib/modules/$version
mkdir -p captures
log=$(mktemp captures/guest.XXXXXX)
bash nooks-gpu/ledger/test/run-vm.sh "$modules/build" "/boot/vmlinuz-$version" "$modules" "$(command -v busybox)" | tee "$log"
python3 scripts/verify_vm.py "$log"
```

The example assumes the image is readable and all four inputs match.
An extracted distribution kernel can be used instead of the host kernel.
To enable the reader tests as well, set `NOOKSCTL` to an absolute path
before starting the guest. One way to build it with a Linux musl toolchain is

```bash
rustup target add x86_64-unknown-linux-musl
cargo build --locked --release --manifest-path nooks-gpu/nooksctl/Cargo.toml --target x86_64-unknown-linux-musl
export NOOKSCTL="$PWD/nooks-gpu/nooksctl/target/x86_64-unknown-linux-musl/release/nooksctl"
```

The default VM timeout is 480 seconds. Set `VM_TIMEOUT` in seconds if
software emulation needs longer. Load the mock module only in the guest.

### Controlled job failures

After the stress run, the guest submits one job at a time and checks the
change in **all four** outcome counters after each submission. It repeats
the following sequence 40 times. Each case must leave no pending job.

| Input from the mock | Observation required |
|---|---|
| Normal completion | One more `jobs_done` |
| Scheduler returns `-EIO` | One more `jobs_err` |
| The fence alone carries `-ECANCELED` | One more `jobs_err` |
| Submission aborts before dispatch | Caller receives `-EAGAIN` and one more `jobs_aborted` |
| Completion bypasses the normal callback | Cleanup adds one to `jobs_late` |
| Hold a fence, mark a reset, release it | A live job at the marker, then one more `jobs_done` |

The held job and a 4 KiB buffer must appear in the last 32 markers after the
reset ring wraps. The harness checks sequence numbers, timestamps, reporting
PID and live counts. A marker calls the mock driver's notification function.
Only the explicit release completes the job. No hardware reset is requested.

### Guest results from December 23, 2026

Both runs used QEMU software emulation, four virtual CPUs, 2 GiB RAM, no
network or GPU, and a statically linked x86-64 musl build of `nooksctl`.
The links provide guest console excerpts from boot through the reload test.

| Ubuntu kernel | Hooks attached with real driver | Mock jobs armed | Objects left at teardown | Successful reloads | Concurrent alloc/free pairs |
|---|---:|---:|---:|---:|---:|
| [6.8.0-147](../../docs/results/vm-6.8.0-147.txt) | 22/23 | 35,105 | 0 | 5/5 | 73,624 |
| [7.0.0-43](../../docs/results/vm-7.0.0-43.txt) | 23/23 | 35,105 | 0 | 5/5 | 61,228 |

The job count in the table covers the initial stress test. Each guest saw
two deliberate errors, one late completion and one abort. The remaining
35,101 jobs completed normally. The separate 240 controlled trials brought
the final number of jobs to 35,345 in each guest. In both guests the
reader saw the expected 64 MiB VRAM and 16 MiB GTT requests. The mock driver
does not expose the real AMD accounting counters. The `check` table is empty
in these logs. These tests measure tracking correctness under controlled
inputs. They cannot measure recovery or throughput on a physical GPU.

### Cooperative replay

The [test client](test/recovery.c) reads its five ledger rows, copies a
shared buffer to a checkpoint and emits a mock reset notification. It
explicitly releases the old objects. It then requests fresh handles, maps
the buffer at the original GPU virtual address, reconstructs the KFD
allocation and queue, and checks every byte before resuming. The workload
runs on the CPU over a Linux shared-memory GEM object in the guest.

Both kernels passed 32 restorations and rejected 12 controls each. A
missing copy, a flipped bit and an allocation error all prevented resume.
The guest verified that cleanup left no objects, including after a partial
rebuild. Run `python scripts/verify_vm.py` at the repository root to check
the saved transcripts and compute the timing table. To check a new run,
pass the path to its complete console log as an argument.

| Kernel | Bytes | Trials | Checkpoint copy, ms | Build, ms | Ready, ms | Ready Q1–Q3, ms |
|---|---:|---:|---:|---:|---:|---:|
| 6.8 | 65,536 | 16 | 0.537 | 3.119 | 26.222 | 24.527–27.555 |
| 6.8 | 1,048,576 | 16 | 0.926 | 20.141 | 52.264 | 50.371–54.450 |
| 7.0 | 65,536 | 16 | 0.567 | 4.010 | 28.615 | 26.735–30.836 |
| 7.0 | 1,048,576 | 16 | 1.049 | 22.242 | 58.594 | 56.816–63.288 |

Each time is the median of successful trials, including the first run.
The interquartile endpoints use linear interpolation. Copy measures only
the pre-fault memory copy. Build covers opening the new devices through
mapping the replacement dma-buf. Ready includes the marker, teardown,
rebuild, debugfs validation, restoration and comparison. It excludes
subsequent computation. QEMU scheduling affects these guest-clock times.
The negative controls have zero ready time because they never resumed.

## Known limits

- State created before the module loads is invisible. `unknown_frees` in
  `stats` counts frees of objects it never saw.
- Load it after `amdgpu`. If `amdgpu` is reloaded, reload this module too;
  `stats` shows dead hooks as `GONE`.
- A nonzero `nmissed` on an ioctl hook means records are missing or stale, so
  discard that run.
- Imported buffers have no size, because the import ioctl does not report one.
- GEM handle renames (`DRM_IOCTL_GEM_CHANGE_HANDLE`, kernel 7.0) and KFD state
  created by SVM or CRIU restore are not recorded.
- Mapping and clearing the same GPU address range from two threads at once can
  leave a stale mapping record.
- `drm_dev_wedged_event` does not exist on 6.8, so single-ring resets are not
  recorded there.
