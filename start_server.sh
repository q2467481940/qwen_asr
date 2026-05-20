#!/bin/bash
set -e

MODEL_PATH="/root/Qwen3-ASR/Qwen3-ASR-0.6B"
HOST="0.0.0.0"
PORT=8000
GPU_MEM=0.28

echo "Starting Qwen3-ASR-0.6B streaming server on ${HOST}:${PORT} ..."
echo "Model: ${MODEL_PATH}"
echo ""

qwen-asr-demo-streaming \
    --asr-model-path "${MODEL_PATH}" \
    --gpu-memory-utilization "${GPU_MEM}" \
    --max-model-len 2048 \
    --host "${HOST}" \
    --port "${PORT}"
