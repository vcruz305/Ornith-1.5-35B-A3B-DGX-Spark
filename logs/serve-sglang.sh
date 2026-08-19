#!/usr/bin/env bash
set -euo pipefail
VENV=/home/victor/work/dflash-full/venv
export PATH="$VENV/bin:$PATH"
export MAX_JOBS=4
export NVCC_THREADS=1
export FLASHINFER_NVCC_THREADS=1
export CPATH="/home/victor/local-include/python3.12:/home/victor/local-include:${CPATH:-}"
export C_INCLUDE_PATH="/home/victor/local-include/python3.12:/home/victor/local-include:${C_INCLUDE_PATH:-}"
export HF_TOKEN="$(cat /home/victor/.cache/huggingface/token)"
export HUGGINGFACE_HUB_TOKEN="$HF_TOKEN"
MODEL=/home/victor/models/Ornith-1.5-35B-A3B-NVFP4
cd /home/victor/work
exec "$VENV/bin/python" -m sglang.launch_server \
  --model-path "$MODEL" \
  --served-model-name ornith-1.5-35b-a3b-nvfp4-sglang \
  --host 127.0.0.1 --port 8101 \
  --tp 1 \
  --context-length 262144 \
  --mem-fraction-static 0.65 \
  --moe-runner-backend flashinfer_cutlass \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3
