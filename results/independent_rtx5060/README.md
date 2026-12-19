# submoe-splice: claims vs. independent re-run

Hardware: RTX 5060 Laptop GPU (8 GB), 32 GB RAM, Windows 11, llama.cpp b13435 (CUDA 13.5).
Model: Unsloth Qwen4-35B-A3B-UD-IQ2_XXS (the same GGUF the repo's local numbers use).
Speed: greedy decoding, 256 tokens, 3 runs after 1 warm-up, thinking off. Raw data: mtp_results_sweep1.json, mtp_results_extra.json (scripts: mtp_bench.py, extra_bench.py).
Tested code: submoe-serve from commit b5c8fdc; v2.5 (ce71d23) changes only how serve_cli finds llama-server, the VRAM profiles and MTP flags are identical, so the speed results apply to v2.5.

## Speed (tok/s)

| Config | Code | Thai | Draft accept (code/thai) |
|---|---|---|---|
| 8 GB profile (-ncmoe 24), 128K, MTP off | **26.7** | **27.2** | - |
| 8 GB profile, 128K, MTP n=1 (submoe-serve default) | 17.7 | 12.3 | 96% / 36% |
| 8 GB profile, 128K, MTP n=2 | 18.9 | 9.4 | 89% / 25% |
| 8 GB profile, 128K, MTP n=3 | 22.7 | 9.8 | 80% / 18% |
| 8 GB profile, 32K ctx, MTP off | 27.6 | 26.0 | - |
| 8 GB profile, 32K ctx, MTP n=1 | **29.5** | 14.7 | 96% / 36% |
| 4 GB profile (-cmoe), 128K, MTP off | 19.6 | 19.4 | - |
| 4 GB profile, 128K, MTP n=1 | 24.5 | 17.3 | 94% / 43% |
| 4 GB profile, 128K, MTP n=3 | 19.2-24.1 | 9.4 | 81% / 19% |

Repo claims (results/local_rtx3050ti_128k_mtp.json, RTX 3050 Ti 4 GB, -cmoe, 128K): MTP off 17.52 code / 19.70 Thai; n=1 23.61 (+34.8%) / 21.00 (+6.6%), accept 98.4% / 67.1%; n=3 -24.5% / -36.5%.

Findings:
- 4 GB profile reproduces: MTP off ~19.5 tok/s, MTP n=1 +25% on code.
- MTP n=1 on Thai is slower here (-11% to -55%); Thai draft acceptance is 36-43%, not 67%.
- submoe-serve's 8 GB profile enables MTP n=1 at 128K, which cost 34% (code) and 55% (Thai) vs MTP off. At 32K context (less VRAM pressure) MTP n=1 gives +7% on code, so VRAM pressure at 128K is the likely cause for code. Thai stays slower at any context.
- README says code +65.9% / 24.35 tok/s; the repo's own JSON says +34.8% / 23.61 tok/s.
- n=3 is not uniformly worst on code here (22.7 vs 17.7 for n=1 at 8 GB/128K).

## Quality

| Metric | Repo (R4, UD-IQ2_XXS) | This run | Comparable? |
|---|---|---|---|
| WikiText-2 EN PPL, 24,576 tokens, ctx 512 | 9.481 | 6.592 ± 0.148 | No |
| Python PPL, 16,384 tokens, ctx 512 | 2.224 | 1.804 ± 0.029 | No |

Not comparable because: (1) llama-perplexity scores only the second half of each 512-token chunk, while the repo scores every token (lower numbers here are expected); (2) the repo replaces only the expert weights with GGUF data and keeps attention etc. in BF16, so its "UD-IQ2_XXS" is not the real GGUF file.
HellaSwag / WinoGrande could not run: llama.cpp asserts "PLE n-gram embeddings do not support tokens shared by multiple sequences" for this architecture.

## Unit tests
- b5c8fdc: 10 passed, 2 skipped (needed the author's local GGUF path and libggml-base.so).
- v2.5 (ce71d23): 12 passed, 0 skipped. Matches the README badge.

## Not testable here
Spliced model (A3/A4), Triton and v2.5 CUDA kernel speedups, L4 4 GB-cap 72/89 tok/s, lm-eval accuracy claims: need the H200 calibration step, which produces the spliced files no runtime can load yet.
