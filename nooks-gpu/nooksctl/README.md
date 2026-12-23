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
