# Qwen/Qwen2.5-0.5B-Instruct on AMD Radeon RX 6800M

prompt 256 tokens, 32 new tokens, greedy. Peak bandwidth assumed 384 GB/s.

| config | batch | TTFT ms | decode steps/s | tok/s total | GB/s | % roofline | weights GiB | peak VRAM GiB |
|---|---|---|---|---|---|---|---|---|
| fp16-eager | 1 | 269 | 5.4 | 5 | 5 | 1% | 0.92 | 0.98 |
| fp16-eager | 8 | 977 | 6.0 | 48 | 6 | 2% | 0.92 | 1.07 |
| fp16-sdpa | 1 | 267 | 6.8 | 7 | 7 | 2% | 0.92 | 0.98 |
| fp16-sdpa | 8 | 1514 | 6.5 | 52 | 6 | 2% | 0.92 | 1.09 |
| int8-w | 1 | 359 | 3.9 | 4 | 2 | 1% | 0.59 | 1.34 |
| int8-w | 8 | 1151 | 4.2 | 33 | 3 | 1% | 0.59 | 1.34 |
