# Ornith-1.5-35B-A3B on one DGX Spark (GB10)

[![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

Measured serve for [**Ornith-1.5-35B-A3B**](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B) — a ~35B mixture-of-experts model (~3B active params/token) from the Ornith team — on a single **NVIDIA DGX Spark (GB10 / SM121, ~128 GB unified memory)**. Measured 2026-08-19, release day.

**Two engines benchmarked head-to-head: vLLM and SGLang.** Both single-node `TP=1`, both at the model's **full native 262144 context**, both against the same NVFP4 checkpoint. No multi-Spark cluster needed — the NVFP4 checkpoint is ~21.4 GB and fits one Spark alongside a large KV cache.

## Scoreboard

| Metric | vLLM | SGLang | Winner |
|---|---:|---:|:---|
| Decode t/s | 74.8 | **74.9** | tie |
| Overall t/s (200 tok out) | **74.5** | 71.6 | vLLM +4% |
| Prefill @43k uncached | 4083 | **4839** | **SGLang +19%** |
| Prefill @~180k uncached | 2278 | **2513** | **SGLang +10%** |
| sixcat-eval overall | 85.0 | **87.1** | **SGLang +2.1** |
| hermes-agentic-bench | 14/20 (70%) | **16/20 (80%)** | **SGLang +10pts** |
| Cold start (first ever) | **~3 min** | ~60 min | **vLLM** |
| Warm start | **~3 min** | ~6 min | **vLLM** |

**Recommendation:** SGLang for long-context and quality-sensitive work. vLLM when you need fast restarts or iterate on serve configs.

**All prefill numbers are uncached** — measured with unique-nonce prompts ([`logs/prefill_uncached.py`](logs/prefill_uncached.py)) so prefix caching cannot inflate them. This matters: a naive repeated-prompt probe on this box reported 13350 tok/s prefill, which was pure prefix-cache reuse, not real throughput. Decode/overall come from [`logs/quick_tps_bench.py`](logs/quick_tps_bench.py). These are real end-to-end single-stream serving numbers, not `llama-bench` tg128/pp512.

## Versions

Use the **latest vLLM and SGLang releases** — both upstreams ship GB10 / sm_121 NVFP4 support, so no pinning or nightly build is required. Versions below are simply what was installed when these numbers were measured, recorded for reproducibility.

| Component | Version measured |
|---|---|
| vLLM | `0.1.dev1+g75231eff2.d20260809` |
| SGLang | `0.5.18.dev760+ge5a3e4d30` |
| PyTorch (SGLang venv) | `2.13.0+cu130` |
| FlashInfer | `0.6.17` |
| Driver / CUDA | `580.159.03` / CUDA 13.0 |
| GPU | NVIDIA GB10, compute capability 12.1 (sm_121a), ~124.6 GB usable unified |
| Arch | aarch64, Python 3.12 |

## Weights

[`ornith-ai/Ornith-1.5-35B-A3B-NVFP4`](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-NVFP4) — ~21.4 GB ModelOpt NVFP4 checkpoint (reported as `MIXED_PRECISION` / `W4A16_NVFP4` at load).

```bash
# HF token MUST be exported into the env first, or the download can silently
# freeze around ~11 MB (HTTP 401 masquerading as a hang)
export HF_TOKEN=$(cat ~/.cache/huggingface/token)
export HUGGINGFACE_HUB_TOKEN=$HF_TOKEN
hf download ornith-ai/Ornith-1.5-35B-A3B-NVFP4 --local-dir ./models/Ornith-1.5-35B-A3B-NVFP4
```

## Serve — vLLM

Full script: [`logs/serve.sh`](logs/serve.sh)

```bash
vllm serve ./models/Ornith-1.5-35B-A3B-NVFP4 \
  --served-model-name ornith-1.5-35b-a3b-nvfp4 \
  --host 127.0.0.1 --port 8100 \
  --trust-remote-code \
  --enable-prefix-caching \
  --moe-backend marlin \
  --gpu-memory-utilization 0.85 \
  --max-model-len 262144 \
  --enable-auto-tool-choice --tool-call-parser qwen3_xml \
  --reasoning-parser qwen3
```

- **`--moe-backend marlin`** — vLLM picks `MarlinNvFp4LinearKernel` and the `MARLIN` NVFP4 MoE backend out of `[FLASHINFER_TRTLLM, FLASHINFER_CUTEDSL, FLASHINFER_CUTLASS, VLLM_CUTLASS, MARLIN, HUMMING, EMULATION]`.
- **`--max-model-len 262144`** is free at idle — vLLM's paged KV allocator only commits memory proportional to what's in flight.
- Weight load ~2 min from local NVMe; torch.compile + CUDA graph capture adds ~1-2 min before `/health` is green.

## Serve — SGLang

Full script: [`logs/serve-sglang.sh`](logs/serve-sglang.sh)

```bash
# CRITICAL env — see pitfalls below, the server will not start without these
export PATH="$VENV/bin:$PATH"
export MAX_JOBS=4                 # cap parallel nvcc, or the OOM killer wins
export NVCC_THREADS=1
export FLASHINFER_NVCC_THREADS=1
export CPATH="$HOME/local-include/python3.12:$HOME/local-include:$CPATH"
export C_INCLUDE_PATH="$HOME/local-include/python3.12:$HOME/local-include:$C_INCLUDE_PATH"

python -m sglang.launch_server \
  --model-path ./models/Ornith-1.5-35B-A3B-NVFP4 \
  --served-model-name ornith-1.5-35b-a3b-nvfp4-sglang \
  --host 127.0.0.1 --port 8101 \
  --tp 1 \
  --context-length 262144 \
  --mem-fraction-static 0.65 \
  --moe-runner-backend flashinfer_cutlass \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3
```

### SGLang pitfalls on GB10 (each one cost a failed launch)

1. **`FileNotFoundError: 'ninja'`** — `PATH` must include the venv's `bin`. SGLang JIT-compiles kernels via ninja at startup.
2. **`fatal error: Python.h: No such file or directory`** — Triton JIT needs Python dev headers. No sudo on this box, so point `CPATH` at a user-space header tree.
3. **`fatal error: aarch64-linux-gnu/python3.12/pyconfig.h`** — Debian multiarch splits `pyconfig.h` out. `CPATH` needs **both** the `python3.12` dir *and* its parent.
4. **`NotImplementedError: Unsupported moe_runner_backend for NVFP4 MoE: MoeRunnerBackend.FLASHINFER_TRTLLM`** — must pass `--moe-runner-backend flashinfer_cutlass`.
5. **`RuntimeError: Rank 0 scheduler died during initialization (exit code: -9)`** — this is the **OOM killer**, not a code bug. The FlashInfer CUTLASS MoE build fans out to 38 parallel `nvcc` jobs and blew past 121 GB RAM (`ninja: build stopped: subcommand failed`, exit 137, repeated `Killed`). **Fix: `MAX_JOBS=4`.** With the cap, peak RAM stayed ~33 GB and the build completed.
6. **`mem-fraction-static 0.85` also OOM'd** during post-cache graph capture at 262144 ctx. **0.65 is the working value** — leaves room for the Mamba state cache (this is a hybrid GDN/Mamba model: `conv_state` 0.81 GB + `ssm_state` ~34.5 GB) plus KV.
7. **First launch is ~60 min**, almost entirely one-time CUDA kernel JIT into `~/.cache/sglang/`. Warm launches are ~6 min. Do not mistake this for a hang.
8. `Triton is not supported on current platform, roll back to CPU` appears early but is benign — once headers resolve, the GDN dispatcher correctly reports `decode=TritonGDNKernel, extend=TritonGDNKernel, verify=TritonGDNKernel`.

### Health check

```bash
curl -sf http://127.0.0.1:8100/v1/models     # vLLM
curl -sf http://127.0.0.1:8101/v1/models     # SGLang
```

Both should report `"max_model_len": 262144`.

## Benchmarks

### sixcat-eval

[`vcruz305/sixcat-eval`](https://github.com/vcruz305/sixcat-eval) — six community categories plus one overall score.

```bash
python -m sixcat \
  --base-url http://127.0.0.1:8101/v1 \
  --model ornith-1.5-35b-a3b-nvfp4-sglang \
  --limit 20 --max-minutes 45 \
  --out results/sixcat.json
```

| Category | vLLM | SGLang | n |
|---|---:|---:|---:|
| **Overall** | 85.0 | **87.1** | 180 |
| Knowledge | **85.0** | 82.5 | 80 |
| Math | 95.0 | 95.0 | 20 |
| Truth | 75.0 | 75.0 | 20 |
| Instruct | 70.0 | **75.0** | 20 |
| Code | 85.0 | **95.0** | 20 |
| Tools | 100.0 | 100.0 | 20 |

Both runs `timed_out: false`. Receipts: [`logs/sixcat-nvfp4-20260819.json`](logs/sixcat-nvfp4-20260819.json), [`logs/sixcat-sglang-20260819.json`](logs/sixcat-sglang-20260819.json).

### hermes-agentic-bench

[`vcruz305/hermes-agentic-bench`](https://github.com/vcruz305/hermes-agentic-bench) — `hermes_loop_gate.py`: 20 Hermes-shaped scripted-tool tasks scored on parse-ok, tool count, duplicate calls, and whether the model hits the consecutive-tool cap. No live Hermes process required, so it isolates model behavior from harness behavior.

```bash
python hermes_loop_gate.py \
  --base-url http://127.0.0.1:8101/v1 \
  --model ornith-1.5-35b-a3b-nvfp4-sglang \
  --output results_gate.json
```

| | vLLM | SGLang |
|---|---:|---:|
| Pass rate | 14/20 (70%) | **16/20 (80%)** |
| Mean tools/task | 3.05 | **2.40** |
| HIT_CAP | **0** | 1 |
| Duplicate-call tasks | 2 | **1** |
| Parse failures | 0 | 0 |

SGLang passes more tasks with fewer tool calls. Receipts: [`logs/hermes-agentic-gate-nvfp4-20260819.json`](logs/hermes-agentic-gate-nvfp4-20260819.json), [`logs/hermes-agentic-gate-sglang-20260819.json`](logs/hermes-agentic-gate-sglang-20260819.json).

## Comparison — other models on the same Spark fleet

sixcat overall, same harness and limits, all measured locally:

| Model | Overall | Knowledge | Math | Truth | Instruct | Code | Tools |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Ornith-1.5-35B-A3B-NVFP4 (SGLang)** | **87.1** | 82.5 | 95.0 | 75.0 | 75.0 | 95.0 | 100.0 |
| **Ornith-1.5-35B-A3B-NVFP4 (vLLM)** | **85.0** | 85.0 | 95.0 | 75.0 | 70.0 | 85.0 | 100.0 |
| Qwen3.8-27B stock Q4 | 82.3 | 88.8 | 40.0 | 85.0 | 80.0 | 100.0 | 100.0 |
| Qwen3.8-27B AEON Q4+MTP | 80.0 | 90.0 | 25.0 | 85.0 | 80.0 | 100.0 | 100.0 |
| Nemotron 3.5 Lightning NVFP4 | 57.9 | 17.5 | 80.0 | 65.0 | 35.0 | 60.0 | 90.0 |

Ornith-1.5 leads overall on either engine, and takes math by a wide margin (95 vs 25-40 for the Qwen builds).

## Files

```
logs/
  serve.sh                                 # vLLM serve script (ctx 262144)
  serve-sglang.sh                          # SGLang serve script (ctx 262144) + required env
  quick_tps_bench.py                       # decode / overall probe
  prefill_uncached.py                      # unique-nonce uncached prefill probe
  sixcat-nvfp4-20260819.json               # sixcat receipt, vLLM
  sixcat-sglang-20260819.json              # sixcat receipt, SGLang
  hermes-agentic-gate-nvfp4-20260819.json  # loop-gate receipt, vLLM
  hermes-agentic-gate-sglang-20260819.json # loop-gate receipt, SGLang
```

## License

MIT — see [LICENSE](LICENSE). Model weights are governed by their own license on the [Ornith-1.5 collection](https://huggingface.co/collections/ornith-ai/ornith-15); this repo covers the serving recipes and benchmark receipts only.
