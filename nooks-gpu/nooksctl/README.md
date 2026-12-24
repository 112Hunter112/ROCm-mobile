# nooksctl

Read the [AMD object ledger](../ledger/) without installing a Python stack.
The reader has no external crates. Run these commands from this directory.

```sh
cargo test --locked
cargo build --release --locked
cargo run --locked -- summary examples/before.tsv
cargo run --locked -- diff examples/before.tsv examples/after.tsv
```

The two example files are synthetic. Process 42 starts with a 64 MiB VRAM
buffer and a context. It releases the buffer, keeps the context and adds a
16 MiB GTT buffer. The diff should read `1 created, 1 gone, 2 live`.

## Examine a reset window

```sh
cargo run --locked -- report examples/mock-reset.nooks
```

The [example capture](examples/mock-reset.nooks) comes from the December 23
Ubuntu 7.0.0-43 VM. The mock driver reported a reset while process 136 held a
64 MiB VRAM request and a 16 MiB GTT request. The test then explicitly ended
that process. The next sample saw both objects gone. Reporter 150 issued the
mock notification. It did not own those buffers. Two optional hooks were
missing in the mock and the report lists both.

This distinction matters when analyzing a real workload. A disappearance
between two reads can be a normal close, termination, or a consequence of
a driver failure. The ledger cannot determine causality or tell whether the
contents of a retained allocation survived.

## Record a workload

On a lab machine with the current ledger loaded, start the recorder before
the workload in another terminal. Running from this directory, this example
takes 61 samples with a one-second pause after each sample except the last.

```sh
sudo ./target/release/nooksctl record trial.nooks 61 1000
sudo ./target/release/nooksctl report trial.nooks
```

Choose a fresh output file. On Linux the recorder requests mode 0600.
Captures can contain process names, IDs and application addresses. Share
reviewed aggregates only. The file includes a declared sample count, the
requested gap and delimited object, reset and stats tables. The reader rejects
incomplete captures, non-monotonic counters and samples across a module reload.

| Field | Interpretation |
|---|---|
| `elapsed_ms`, `max_read_ms` | Observed monotonic duration and widest read window. The requested pause excludes collection time. |
| `peak_objects`, memory peaks | Maximum observed at a sample. Short-lived allocations can fall between reads. |
| `created`, `gone` | Observed transitions after the first sample. A replacement increments both. |
| `last_seen_age_ms` | Lower bounds on ages at disappearance. Live objects at the last sample are excluded. |
| `hits_per_s` | Difference of cumulative hook counts divided by measured elapsed time. Each hook measures its own boundary. |
| `reset_records` | New notifications. A device reset can generate a start and a completion. Several notifications can share one window. |
| `overlaps_read` | A reset occurred while one of the two snapshots was being read. Ordering inside that read is uncertain. |

A process ID can be reused. Check the process name and workload boundaries.
The report warns about missing hooks, missed probes, dropped records and
ring overflow. Reject coverage claims from incomplete runs. Read the warnings
even when the command completes successfully.

## Live data

On a Linux host with the ledger loaded, `sudo ./target/release/nooksctl summary`
reads debugfs. `sudo ./target/release/nooksctl check` compares requested VRAM
per process with DRM fdinfo and the KFD sysfs counters. The command requires
access to other processes' accounting data.

The comparison covers processes present in the ledger. Allocations made
before attachment and unknown import sizes can lower coverage. The two
sources are sampled at different instants. Neither a missing row nor a
perfect match proves complete device coverage.

## Snapshot identity

Compare only captures from the same module instance. An object's kind, owner,
process ID and key identify it. The ledger assigns a new generation number
whenever it creates an object. A new generation at the same key counts as
one disappearance and one creation, even when the age increases. The older
11-column format still works, using a decrease in age as a weaker signal.
The list can change while the kernel enumerates it. The parser rejects
duplicate keys, mixed layouts and memory totals that cannot be represented.

This package is distributed under [GPL-2.0-only](../../LICENSES/GPL-2.0-only.txt).
