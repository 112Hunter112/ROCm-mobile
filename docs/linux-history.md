# Linux source history

Parth identified 103 sections of the surviving code and supplied the
dates below. They cover 34 days from September 11 through October 14,
2026. Each linked reconstruction adds source from a surviving file.
The nine memory tiering entries refer to code already in the June history.

## Reading the dates

The original Linux Git database was unavailable. Each reconstructed
commit uses the reported day as its author date. Noon in US Central time
is a placeholder because the time of day is unknown. Git records the actual
import as the committer date. Sections from one day follow the order of the
worksheet. The exact edit sequence and original commit boundaries are unknown.

This series starts from the [June tree](https://github.com/112Hunter112/ROCm-mobile/tree/4a88078).
It preserves the earlier Linux paths and a separate line of development
within this branch. Some intermediate sections stop inside a function or
a string of HIP source. Use the [current branch](../README.md) for builds.
Earlier versions predate the current thermal checks and should be read
as historical source only.

The [research log](research-log.md) lists all twelve work periods and
the original estimate of 270 commits. The links here reflect the dated
source sections that could be reconstructed from the available material.
The last entry covers the beginning of LoRA training code. December
measurements and the current replay experiment have their own history.

## 01  GPU object tracker and KFD

| Section | Work day | File | Change or area reviewed |
|---|---|---|---|
| [01-01](https://github.com/112Hunter112/ROCm-mobile/commit/85fc1421b05527ab0e6c2fb1243943b80d6bc94d) | Sep 11 | `nooks_gpu.c` | Define the object kinds, module state and ng_obj |
| [01-02](https://github.com/112Hunter112/ROCm-mobile/commit/6520b8f3f23ba085f3bfa3637221f8b498638065) | Sep 11 | `nooks_gpu.c` | Hash objects by kind, file and key |
| [01-03](https://github.com/112Hunter112/ROCm-mobile/commit/9e9259ff02e701df29c1ffe218ade751d3615291) | Sep 11 | `nooks_gpu.c` | Look up tracked objects under the table lock |
| [01-04](https://github.com/112Hunter112/ROCm-mobile/commit/ec6dc2f59967b295823eba12da28f478eddf291f) | Sep 12 | `nooks_gpu.c` | Limit tracked allocations and use GFP_ATOMIC in ng_add |
| [01-05](https://github.com/112Hunter112/ROCm-mobile/commit/ffedb5239c934184d2b49236608a124c4d504efd) | Sep 12 | `nooks_gpu.c` | Decrement the object count when unlinking an entry |
| [01-06](https://github.com/112Hunter112/ROCm-mobile/commit/c851cb6110a93003245e081f4174ac9478d7565f) | Sep 12 | `nooks_gpu.c` | Remove an object by key |
| [01-07](https://github.com/112Hunter112/ROCm-mobile/commit/2553548a32383c2d8e438e08cba19e97ab514152) | Sep 13 | `nooks_gpu.c` | Remove matching objects on teardown or a VA clear |
| [01-08](https://github.com/112Hunter112/ROCm-mobile/commit/638fa55ead39fef53dffb6f569686868808d3fdc) | Sep 13 | `nooks_gpu.c` | Detect overlapping virtual address ranges |
| [01-09](https://github.com/112Hunter112/ROCm-mobile/commit/701002e27040e6dab5e53ca72d0025289edf543b) | Sep 13 | `nooks_gpu.c` | Match mappings by handle and describe ioctl hooks |
| [01-10](https://github.com/112Hunter112/ROCm-mobile/commit/7e1452ed7ac80bd512bb40e5e2912f8d5cb6f81d) | Sep 14 | `nooks_gpu.c` | Save ioctl arguments on kretprobe entry |
| [01-11](https://github.com/112Hunter112/ROCm-mobile/commit/0813802a45a4818fb50228782d739925881309cd) | Sep 14 | `nooks_gpu.c` | Count returns and dispatch successful ioctls |
| [01-12](https://github.com/112Hunter112/ROCm-mobile/commit/32eccae322507751e26c291f2b8f77fa7ffd431b) | Sep 14 | `nooks_gpu.c` | Preserve the GEM size before the handle overwrites it |
| [01-13](https://github.com/112Hunter112/ROCm-mobile/commit/0038276f6a9a12e1a9c0392409b4afd822febd23) | Sep 15 | `nooks_gpu.c` | Remove a closed GEM buffer and its mappings |
| [01-14](https://github.com/112Hunter112/ROCm-mobile/commit/3f121097def74df426fff613f81279766448168a) | Sep 15 | `nooks_gpu.c` | Track VA map, unmap, clear and replace operations |
| [01-15](https://github.com/112Hunter112/ROCm-mobile/commit/12d7265717e32f2f77225b479f587a1e52dbc9af) | Sep 15 | `nooks_gpu.c` | Use the saved operation for context allocation and release |
| [01-16](https://github.com/112Hunter112/ROCm-mobile/commit/ac849652ebfe3761bcf4d7c4f110a932f26b1175) | Sep 16 | `nooks_gpu.c` | Record the virtual address of each KFD allocation |
| [01-17](https://github.com/112Hunter112/ROCm-mobile/commit/f5e316fc9367d7f88ee911a56837553929573e43) | Sep 16 | `nooks_gpu.c` | Retire freed KFD allocations |
| [01-18](https://github.com/112Hunter112/ROCm-mobile/commit/5c62d2500ac5b9ae5b913f8891648fa362b99d52) | Sep 16 | `nooks_gpu.c` | Record newly created KFD queues |
| [01-19](https://github.com/112Hunter112/ROCm-mobile/commit/5e09c44386b4e4dda321995f0f95b99c42c70c69) | Sep 17 | `nooks_gpu.c` | Retire KFD queues and populate the ioctl hook table |
| [01-20](https://github.com/112Hunter112/ROCm-mobile/commit/67179041b37a9723f7536b5b1133c4bda38c7603) | Sep 17 | `nooks_gpu.c` | Capture the scheduler job pointer on entry |
| [01-21](https://github.com/112Hunter112/ROCm-mobile/commit/e770000751dd6f51fe2fef6ba9e2bd10a003c97a) | Sep 18 | `nooks_gpu.c` | Track the fence at job arm and exclude kernel threads |
| [01-22](https://github.com/112Hunter112/ROCm-mobile/commit/1768fccbff2c01dbd5d25e87c8b7ba5c188d6c60) | Sep 18 | `nooks_gpu.c` | Match finished fences and count success and failure |
| [01-23](https://github.com/112Hunter112/ROCm-mobile/commit/6efb2d1d10956294a2b6b3aa5a6ac13562e3411d) | Sep 19 | `nooks_gpu.c` | Retire DRM state at last close |
| [01-24](https://github.com/112Hunter112/ROCm-mobile/commit/f6a3ca0c772812d3aee6726c245b3f3811739f88) | Sep 19 | `nooks_gpu.c` | Handle KFD teardown and define the remaining probes |
| [01-25](https://github.com/112Hunter112/ROCm-mobile/commit/0684c41eb5935fa02d92fac53b7c21ee601dd9e6) | Sep 20 | `nooks_gpu.c` | Summarize live objects by process |
| [01-26](https://github.com/112Hunter112/ROCm-mobile/commit/20709890c55209e34c175e87cedfac4d8d28ad8c) | Sep 20 | `nooks_gpu.c` | Expose object details and ages |
| [01-27](https://github.com/112Hunter112/ROCm-mobile/commit/77545dba80f1be56b26e23b108ae7ed9f5a60a1a) | Sep 21 | `nooks_gpu.c` | Report hook hits and missed probes |
| [01-28](https://github.com/112Hunter112/ROCm-mobile/commit/5719497e0e3653d06a2b55ca9317116523f23882) | Sep 22 | `nooks_gpu.c` | Register probes and debugfs files during module initialization |
| [01-29](https://github.com/112Hunter112/ROCm-mobile/commit/acc1c66415a5eb78f8e46cfb263f79c3a2252300) | Sep 23 | `nooks_gpu.c` | Unregister probes and release the object table on exit |
| [01-30](https://github.com/112Hunter112/ROCm-mobile/commit/45f16445dc0a809397e5845a3ae2674e3ccb4ad0) | Sep 24 | `test_kfd.c` | Set up the userspace KFD test client |
| [01-31](https://github.com/112Hunter112/ROCm-mobile/commit/5912e805ca7b36dd57f95c1d9381d3cef731316e) | Sep 24 | `test_kfd.c` | Drive KFD ioctls and close the test device |
| [01-32](https://github.com/112Hunter112/ROCm-mobile/commit/0f91a98afa4a2448337b7891580c3e66ae8bb7a2) | Sep 24 | `nooks.bt` | Initialize the bpftrace prototype |
| [01-33](https://github.com/112Hunter112/ROCm-mobile/commit/25c854d96f4a19acb65b14c6f5dd3086e2f2e5d0) | Sep 24 | `nooks.bt` | Trace successful KFD allocations |
| [01-34](https://github.com/112Hunter112/ROCm-mobile/commit/f0c157f2ca28298a72e0ea78afcbd26218a27b81) | Sep 24 | `nooks.bt` | Trace KFD queue creation |
| [01-35](https://github.com/112Hunter112/ROCm-mobile/commit/e9fe90bb6479c0fad9fa9304e0eff6b1830f5ac3) | Sep 24 | `nooks.bt` | Preserve GEM size on entry in the tracing script |
| [01-36](https://github.com/112Hunter112/ROCm-mobile/commit/b733797616b2d26caec74b33a6bb255e68c6e95c) | Sep 24 | `nooks.bt` | Count job events and print periodic trace summaries |
| [01-37](https://github.com/112Hunter112/ROCm-mobile/commit/effac994860df6a620fe7bc07d7ee9c56e61678c) | Sep 24 | `Makefile` | Build the tracker as an out-of-tree module |

## 02  Memory tiering

The public [June 16 implementation](https://github.com/112Hunter112/ROCm-mobile/commit/082ae95)
and [June 28 revision](https://github.com/112Hunter112/ROCm-mobile/commit/5967abf) predate the September
dates. The recovered file matches the June 28 revision byte for byte.
The September entries describe the author's recollection of follow-up work.
The links point to the corresponding June source lines.

| Section | Work day | File | Change or area reviewed |
|---|---|---|---|
| [02-01](https://github.com/112Hunter112/ROCm-mobile/blob/5967abf/kernel/layer2_pm/smu13_mem_tiering.c#L1) | Sep 18 | `smu13_mem_tiering.c` | Tiering manager structures and constants |
| [02-02](https://github.com/112Hunter112/ROCm-mobile/blob/5967abf/kernel/layer2_pm/smu13_mem_tiering.c#L43) | Sep 19 | `smu13_mem_tiering.c` | VRAM pressure as a percentage |
| [02-03](https://github.com/112Hunter112/ROCm-mobile/blob/5967abf/kernel/layer2_pm/smu13_mem_tiering.c#L57) | Sep 19 | `smu13_mem_tiering.c` | Eviction priority scoring |
| [02-04](https://github.com/112Hunter112/ROCm-mobile/blob/5967abf/kernel/layer2_pm/smu13_mem_tiering.c#L72) | Sep 20 | `smu13_mem_tiering.c` | Victim selection across the VRAM tier |
| [02-05](https://github.com/112Hunter112/ROCm-mobile/blob/5967abf/kernel/layer2_pm/smu13_mem_tiering.c#L94) | Sep 20 | `smu13_mem_tiering.c` | Accounting for migration to system memory |
| [02-06](https://github.com/112Hunter112/ROCm-mobile/blob/5967abf/kernel/layer2_pm/smu13_mem_tiering.c#L102) | Sep 21 | `smu13_mem_tiering.c` | Accounting for migration to VRAM |
| [02-07](https://github.com/112Hunter112/ROCm-mobile/blob/5967abf/kernel/layer2_pm/smu13_mem_tiering.c#L110) | Sep 22 | `smu13_mem_tiering.c` | Pressure handling, cooldown and low watermark |
| [02-08](https://github.com/112Hunter112/ROCm-mobile/blob/5967abf/kernel/layer2_pm/smu13_mem_tiering.c#L145) | Sep 23 | `smu13_mem_tiering.c` | Buffer insertion and capacity check |
| [02-09](https://github.com/112Hunter112/ROCm-mobile/blob/5967abf/kernel/layer2_pm/smu13_mem_tiering.c#L173) | Sep 24 | `smu13_mem_tiering.c` | Promotion on buffer access |

## 03  Benchmark and quantization

| Section | Work day | File | Change or area reviewed |
|---|---|---|---|
| [03-01](https://github.com/112Hunter112/ROCm-mobile/commit/227858d657926f550d8a9e547734b0624ac4d19b) | Sep 25 | `bench.py` | Detect the device and define benchmark peak rates |
| [03-02](https://github.com/112Hunter112/ROCm-mobile/commit/d492108f8428448076fb99280b347965273d6c18) | Sep 25 | `bench.py` | Synchronize benchmark devices |
| [03-03](https://github.com/112Hunter112/ROCm-mobile/commit/4a63ac70c0dc80d1297139fbd1d782e38d060fde) | Sep 25 | `bench.py` | Warm up and synchronize timed operations |
| [03-04](https://github.com/112Hunter112/ROCm-mobile/commit/c69aa90dad095dc8a7a192dcdfd352f7274548ec) | Sep 25 | `bench.py` | Format benchmark headings |
| [03-05](https://github.com/112Hunter112/ROCm-mobile/commit/f0e62da38622f349de173ce8fda45bb5e4bfaf2d) | Sep 26 | `bench.py` | Report device characteristics and the roofline ridge point |
| [03-06](https://github.com/112Hunter112/ROCm-mobile/commit/2cdee0a925a4906bf629b9537b42b1cd24c931dc) | Sep 27 | `bench.py` | Compare VRAM, cache and PCIe transfer rates |
| [03-07](https://github.com/112Hunter112/ROCm-mobile/commit/00ab93ad3eff4b697ced855c95a111061790901c) | Sep 28 | `bench.py` | Measure matrix and vector operations against the roofline |
| [03-08](https://github.com/112Hunter112/ROCm-mobile/commit/0bd886841a6694f9c006b2fcebea77a8bfd7a968) | Sep 29 | `bench.py` | Measure the effect of batching |
| [03-09](https://github.com/112Hunter112/ROCm-mobile/commit/c0e3aa0daea4a205c53cd5bfc235629c9e2c574a) | Sep 30 | `bench.py` | Compare small kernel launches with graph replay |
| [03-10](https://github.com/112Hunter112/ROCm-mobile/commit/0ec4db378335f6ae32f22f71362127bcbbc560ad) | Oct 1 | `bench.py` | Inspect the caching allocator |
| [03-11](https://github.com/112Hunter112/ROCm-mobile/commit/d752ffae149f29e7824a831d60c9f6991eb7a443) | Oct 2 | `bench.py` | Benchmark generation and expose the experiment selector |
| [03-12](https://github.com/112Hunter112/ROCm-mobile/commit/4435dc87acd46b0ea1b71fcf4d05e43adef91a54) | Oct 3 | `llm_opt.py` | Set up inference experiment constants |
| [03-13](https://github.com/112Hunter112/ROCm-mobile/commit/2ee6a297cd73a2a7a1cd5462626535afbf818112) | Oct 3 | `llm_opt.py` | Synchronize inference timings |
| [03-14](https://github.com/112Hunter112/ROCm-mobile/commit/d82f0366346cef00658909ebc16a3ec3384dced1) | Oct 3 | `llm_opt.py` | Describe the row-wise Int8Linear representation |
| [03-15](https://github.com/112Hunter112/ROCm-mobile/commit/66dd020c1043fcf10e08f1ca910717dee99fe389) | Oct 4 | `llm_opt.py` | Quantize linear weights and dequantize during the forward pass |
| [03-16](https://github.com/112Hunter112/ROCm-mobile/commit/cbee61b1bfe3f81a72da7c7a78ec73a02845ea53) | Oct 4 | `llm_opt.py` | Replace eligible linear layers with Int8Linear |
| [03-17](https://github.com/112Hunter112/ROCm-mobile/commit/fbffdcad5667f4287d582eb0c6f7856f89d9611a) | Oct 4 | `llm_opt.py` | Configure model loading and attention options |
| [03-18](https://github.com/112Hunter112/ROCm-mobile/commit/4256cdfe553fc47dd33a0fed21252d05350b229d) | Oct 4 | `llm_opt.py` | Count bytes occupied by model weights |
| [03-19](https://github.com/112Hunter112/ROCm-mobile/commit/dd81a755f44561c5f6dfcd11b6c3321a46d4b055) | Oct 5 | `llm_opt.py` | Generate text with an optional static cache |
| [03-20](https://github.com/112Hunter112/ROCm-mobile/commit/039f2fdae59d667c97f8887dd232ffcfde549280) | Oct 5 | `llm_opt.py` | Separate first-token latency from decoding after warmup |
| [03-21](https://github.com/112Hunter112/ROCm-mobile/commit/09e3e58ff275ba096c84a926f8a529c4c1cb3efa) | Oct 5 | `llm_opt.py` | Run inference comparisons and write the results table |

## 04  GPU profiling

| Section | Work day | File | Change or area reviewed |
|---|---|---|---|
| [04-01](https://github.com/112Hunter112/ROCm-mobile/commit/69d07cf3b0e91b302ea8e10e0d9db2e13afba431) | Oct 1 | `prof.py` | Set up the profiler imports |
| [04-02](https://github.com/112Hunter112/ROCm-mobile/commit/cb8ce8dd5ba91b8061c76a0dadbddb79d53b7c65) | Oct 1 | `prof.py` | Synchronize profiling runs |
| [04-03](https://github.com/112Hunter112/ROCm-mobile/commit/46224ce7caed93d14e65d25ec5f058c83e52aee6) | Oct 2 | `prof.py` | Load the model and prepare the profiling input |
| [04-04](https://github.com/112Hunter112/ROCm-mobile/commit/edea667f0a49172f3fd9bba110bae0cafb6fa66f) | Oct 3 | `prof.py` | Profile decoding, count kernels and export a trace |

## 05  HIP matrix-vector kernels

| Section | Work day | File | Change or area reviewed |
|---|---|---|---|
| [05-01](https://github.com/112Hunter112/ROCm-mobile/commit/118a5b4a48ac7e86e8edb1cea98660d595caad74) | Oct 5 | `hipk.py` | Set up ctypes and embedded HIP source |
| [05-02](https://github.com/112Hunter112/ROCm-mobile/commit/da90b858690dc9f29ea19e276938d5e166a32e53) | Oct 5 | `hipk.py` | Reduce block sums in shared memory |
| [05-03](https://github.com/112Hunter112/ROCm-mobile/commit/cec2cd7d5aff988862679ee72ffc8c86d272c09d) | Oct 6 | `hipk.py` | Vectorize half-precision matrix-vector multiplication |
| [05-04](https://github.com/112Hunter112/ROCm-mobile/commit/2b4a96017e10c1c2a073dec47c958b289b837218) | Oct 6 | `hipk.py` | Fuse int8 dequantization with matrix-vector multiplication |
| [05-05](https://github.com/112Hunter112/ROCm-mobile/commit/1bbb4ac5cd035703e0f43988e78bfa3a2e9feae3) | Oct 6 | `hipk.py` | Add a small kernel for counting launches |
| [05-06](https://github.com/112Hunter112/ROCm-mobile/commit/df57315b0e8c8f3234410b5120ebe290794d6862) | Oct 7 | `hipk.py` | Locate HIP libraries from the process memory map |
| [05-07](https://github.com/112Hunter112/ROCm-mobile/commit/6f3f977ec95e68c278440f162955557cdcd5a84a) | Oct 7 | `hipk.py` | Load HIP and HIPRTC |
| [05-08](https://github.com/112Hunter112/ROCm-mobile/commit/e0ae72646f3070faa129f3c76d320206715eec07) | Oct 7 | `hipk.py` | Check runtime return codes |
| [05-09](https://github.com/112Hunter112/ROCm-mobile/commit/5bd0ce2a22f2fb7c02e258e1740983be2e96dfd0) | Oct 8 | `hipk.py` | Compile HIP modules with an architecture flag fallback |
| [05-10](https://github.com/112Hunter112/ROCm-mobile/commit/1448c4fd393ea7bac2d6687f7c187875c0e4b746) | Oct 8 | `hipk.py` | Look up functions in a loaded module |
| [05-11](https://github.com/112Hunter112/ROCm-mobile/commit/6f6c95c1d3c3621dbcbf5be5ff6ac97368fd44dd) | Oct 8 | `hipk.py` | Pack kernel arguments and launch on the PyTorch stream |
| [05-12](https://github.com/112Hunter112/ROCm-mobile/commit/d2ccfc59421d6d74e8f25149b68132fe2a1951cb) | Oct 8 | `hipk.py` | Time repeated HIP calls |
| [05-13](https://github.com/112Hunter112/ROCm-mobile/commit/555b8c5520d1f43a063eca78780c81a033f77ac6) | Oct 9 | `hipk.py` | Identify the target GPU architecture |
| [05-14](https://github.com/112Hunter112/ROCm-mobile/commit/c988a110c72a2749243f722d580f9c0443368208) | Oct 9 | `hipk.py` | Report the loaded HIP libraries |
| [05-15](https://github.com/112Hunter112/ROCm-mobile/commit/53a407e67a192816c3f21ed94fc7b2dabf8d5b66) | Oct 9 | `hipk.py` | Prepare modules for experiments |
| [05-16](https://github.com/112Hunter112/ROCm-mobile/commit/c555307ffc3b9c10ec7c24a3dd22d57523cf66b6) | Oct 9 | `hipk.py` | Format experiment results |
| [05-17](https://github.com/112Hunter112/ROCm-mobile/commit/052205c25c1640c9d9d092304f2259e8cc1ecd90) | Oct 10 | `hipk.py` | Compare custom GEMV with rocBLAS |
| [05-18](https://github.com/112Hunter112/ROCm-mobile/commit/992f1c73031f4dd8987ac5e9e24eaec178131025) | Oct 10 | `hipk.py` | Compare separate and fused int8 operations |
| [05-19](https://github.com/112Hunter112/ROCm-mobile/commit/0731707e187324f9ec06b389129cfdab24fb064a) | Oct 10 | `hipk.py` | Compare raw allocation with the caching allocator |
| [05-20](https://github.com/112Hunter112/ROCm-mobile/commit/c02c9050b431e9a2a4d02f663542fa093a835d31) | Oct 11 | `hipk.py` | Measure launch costs and expose the HIP command line |

## 06  Tiled matrix multiplication

| Section | Work day | File | Change or area reviewed |
|---|---|---|---|
| [06-01](https://github.com/112Hunter112/ROCm-mobile/commit/2f5ada791a6cfa71b4e99ee39fa2a0707b6aea31) | Oct 9 | `gemm.py` | Initialize the matrix multiplication experiment and HIP source |
| [06-02](https://github.com/112Hunter112/ROCm-mobile/commit/534397cd1e9bfb44ed589fe5f196e517210798d3) | Oct 9 | `gemm.py` | Add the uncoalesced reference kernel |
| [06-03](https://github.com/112Hunter112/ROCm-mobile/commit/ae29c03529cb4d6e66483b4c2096d5c9d9f5f168) | Oct 10 | `gemm.py` | Coalesce accesses in the second kernel |
| [06-04](https://github.com/112Hunter112/ROCm-mobile/commit/be92f1f8ddbcf8e500a876b703f6ca10e5c00cd2) | Oct 10 | `gemm.py` | Tile multiplication in padded local memory |
| [06-05](https://github.com/112Hunter112/ROCm-mobile/commit/a2678581459db531f4f2ab86f02183458dcc9df2) | Oct 11 | `gemm.py` | Use a 64 by 64 tile with four rows per thread |
| [06-06](https://github.com/112Hunter112/ROCm-mobile/commit/d395218b7aaa89754227fa2756bf623219e92db5) | Oct 12 | `gemm.py` | Vectorize a 128 by 128 register tile |
| [06-07](https://github.com/112Hunter112/ROCm-mobile/commit/5585fc717e24f7bd15bde5819a72817f9879bc63) | Oct 12 | `gemm.py` | Launch kernels over a two-dimensional grid |
| [06-08](https://github.com/112Hunter112/ROCm-mobile/commit/8f2867f00f7353b528f5a39227fa1d9bb24417ed) | Oct 13 | `gemm.py` | Query register and local memory usage |
| [06-09](https://github.com/112Hunter112/ROCm-mobile/commit/b7c759fb4f741405a2581e2ad532f2955ba0b847) | Oct 13 | `gemm.py` | Read the current GPU clock from pp_dpm_sclk |
| [06-10](https://github.com/112Hunter112/ROCm-mobile/commit/ae082d9927b4d924827e0824d075bf3db7014f84) | Oct 13 | `gemm.py` | Adapt the timing loop to kernel duration |
| [06-11](https://github.com/112Hunter112/ROCm-mobile/commit/e31fd1e37b82adbee42f04c2543ddb44eea679d8) | Oct 14 | `gemm.py` | Run the kernel series against rocBLAS |

## 07  LoRA training and evaluation

| Section | Work day | File | Change or area reviewed |
|---|---|---|---|
| [07-01](https://github.com/112Hunter112/ROCm-mobile/commit/f25c6f956dc34b59a747290617718ecaee55fe1c) | Oct 14 | `lora.py` | Set up LoRA imports and training constants |

## Source checks

The first six source archives have November 26 timestamps. The completed
tracker, KFD test, tracing script, Makefile and five Python files match
their respective ZIP members byte for byte. Section 07-01 matches only
the header and setup from the Linux copy of LoRA. The import check also
compared every intermediate Git blob with the corresponding source prefix.
No reconstructed commit includes benchmark outputs or newly written fixes.
