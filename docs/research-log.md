# Research log

This log separates when the experiments were worked on from when their
source and results entered this branch. The dates below refer to 2026.

The [Linux source index](linux-history.md) links 103 sections to their
reported work days. It covers the tracker through the start of LoRA.
The branch contains 94 reconstructed changes with author-supplied dates.
The nine remaining links point to the existing memory tiering code.

| Period | Work or evidence | Basis |
|---|---|---|
| June 12–28 | ROCm-Mobile power, memory tiering and prefetch experiments | [Earlier history](https://github.com/112Hunter112/ROCm-mobile/commits/4a88078131c342ca47eac74ffb69d2b62d3572d6) |
| August 16 | Nooks-GPU proposal and the per-process event tracker | [Phase 1 branch](https://github.com/112Hunter112/ROCm-mobile/pull/1/commits) |
| September 11, 13, 15, 18, 21, 25 | Private Linux development | Dates first recalled by the author, expanded in the source index |
| October 1–4, 6, 9, 11, 13, 15, 16, 19, 25, 27 | Continued Linux implementation and iteration | Dates first recalled by the author, expanded in the source index |
| Through late November | Iteration on tracking and workload experiments | Author's account, followed by a preserved Linux snapshot |
| November 26 | Earlier ledger, KFD tests, HIP kernels, model experiments and paired timing data | Six Linux source archives and saved run logs |
| December 15 | Windows copies of the revised ledger, Rust reader, VM work and JAX CPU experiments | Imported source, build artifacts and dated project notes |
| December 23 | Rebuilt the tracker for two Ubuntu kernels, checked the preserved data, added fault and replay tests and compared optimizers | Branch commits and local reruns |

November 26 is a snapshot date. The archives contain successive versions of
the source without the original Git objects. The author later matched
individual sections of those files to work days. The reconstructed series
uses those associations. It cannot recover the original commit IDs,
intermediate edits or exact commit counts.

## Development windows reported by the author

Parth supplied these ranges after reviewing the components. The day column
counts calendar days in each inclusive range. Several efforts overlapped.
The estimates sum to **270**. The original individual commits and their
time of day are unavailable, so these counts cannot be verified from Git.

| Work | 2026 window | Days | Estimated commits |
|---|---|---:|---:|
| Original object tracker, KFD client and tracing script | Sep 11–24 | 14 | 38 |
| Memory tiering follow-up on `smu13_mem_tiering.c` | Sep 18–26 | 9 | 22 |
| Benchmark harness (`bench.py`), model inference and quantization | Sep 25–Oct 5 | 11 | 28 |
| GPU profiling | Oct 1–6 | 6 | 14 |
| HIP matrix-vector kernels | Oct 5–11 | 7 | 16 |
| Tiled matrix multiplication | Oct 9–15 | 7 | 18 |
| LoRA training and evaluation | Oct 14–23 | 10 | 26 |
| Tracker overhead experiment and logs | Oct 20–25 | 6 | 15 |
| Per-handle ledger, mappings, jobs and reset tracking | Oct 22–Nov 2 | 12 | 30 |
| Rust snapshot reader | Oct 30–Nov 6 | 8 | 20 |
| Mock driver and QEMU tests | Nov 5–14 | 10 | 24 |
| JAX and Optax scanned optimizer | Nov 12–19 | 8 | 19 |

The public memory tiering history starts on
[June 16](https://github.com/112Hunter112/ROCm-mobile/commit/082ae95)
and includes a [June 28 revision](https://github.com/112Hunter112/ROCm-mobile/commit/5967abf).
The surviving copy matches the June revision. The September range records
a later work period. The November mock test window refers to the original
driver and guest harness. The offline `verify_vm.py` validator, repeated
fault matrix and cooperative replay experiment were written in December.

## What survived the transfer

The first archive contains an earlier object tracker named `nooks_gpu` and a
KFD client. The next five contain the benchmark harness, followed by model
inference, profiling, HIP matrix-vector kernels and tiled matrix multiplication.
They predate the current split between the `nooks_gpu` event counter and
`nooks_ledger`. The old measurements describe that earlier system.

The author recalls transferring the project by email and making further
edits with Claude in December. File timestamps from that transfer cannot
establish when a component was first written. December reruns and changes
to the ledger, reader and optimizer have their own dates. A passing mock
test cannot establish a hardware recovery rate.
