# Research log

This log separates when the experiments were worked on from when their
source and results entered this branch. The dates below refer to 2026.

| Period | Work or evidence | Basis |
|---|---|---|
| June 12–28 | ROCm-Mobile power, memory tiering and prefetch experiments | [Earlier history](https://github.com/112Hunter112/ROCm-mobile/commits/4a88078131c342ca47eac74ffb69d2b62d3572d6) |
| August 16 | Nooks-GPU proposal and the per-process event tracker | [Phase 1 branch](https://github.com/112Hunter112/ROCm-mobile/pull/1/commits) |
| September 11, 13, 15, 18, 21, 25 | Private Linux development | Author's retrospective activity dates |
| October 1–4, 6, 9, 11, 13, 15, 16, 19, 25, 27 | Continued Linux implementation and iteration | Author's retrospective activity dates |
| Through late November | Iteration on tracking and workload experiments | Author's account, followed by a preserved Linux snapshot |
| November 26 | Earlier ledger, KFD tests, HIP kernels, model experiments and paired timing data | Six Linux source archives and saved run logs |
| December 15 | Windows import, revised ledger, Rust reader, VM work and JAX CPU experiments | Imported source, build artifacts and dated project notes |
| December 23 | Rebuilt the tracker for two Ubuntu kernels and checked the imported measurement files | Branch commits and local reruns |

November 26 is a snapshot date. The archives contain successive versions of
the source without the original Git objects. The September and October dates
identify work sessions. The available files cannot assign a particular diff
or commit count to each session.

## What survived the transfer

The first archive contains an earlier object tracker named `nooks_gpu` and a
KFD client. The next five contain the benchmark harness, followed by model
inference, profiling, HIP matrix-vector kernels and tiled matrix multiplication.
They predate the current split between the `nooks_gpu` event counter and
`nooks_ledger`. The old measurements describe that earlier system.

The later reader, ledger changes and JAX tests belong to the December work.
Keep results associated with the code that produced them. A passing mock
test cannot establish a hardware recovery rate.
