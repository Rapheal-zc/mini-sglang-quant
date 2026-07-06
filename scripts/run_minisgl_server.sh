#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: bash scripts/run_minisgl_server.sh <config.env>" >&2
  exit 2
fi

CONFIG_PATH="$1"
if [[ ! -f "${CONFIG_PATH}" ]]; then
  echo "Config not found: ${CONFIG_PATH}" >&2
  exit 2
fi

set -a
source "${CONFIG_PATH}"
set +a

: "${CUDA_VISIBLE_DEVICES:=0}"
: "${MODEL_PATH:?MODEL_PATH is required}"
: "${DTYPE:=bfloat16}"
: "${TP_SIZE:=1}"
: "${HOST:=127.0.0.1}"
: "${PORT:=1919}"
: "${MAX_SEQ_LEN:=32768}"
: "${MAX_PREFILL_LENGTH:=4096}"
: "${MAX_RUNNING_REQUESTS:=32}"
: "${CUDA_GRAPH_MAX_BS:=32}"
: "${MEMORY_RATIO:=0.85}"
: "${CACHE_TYPE:=radix}"
: "${NUM_TOKENIZER:=0}"
: "${DISABLE_PYNCCL:=0}"
: "${KVARN_QDQ_MODE:=none}"
: "${KVARN_QDQ_BITS:=4}"
: "${KVARN_QDQ_GROUP_SIZE:=128}"

export CUDA_VISIBLE_DEVICES
export PATH="$(pwd)/.venv/bin:${PATH}"
export PYTHONPATH="${PYTHONPATH:-python}"

echo "Starting mini-sglang server:"
echo "  config=${CONFIG_PATH}"
echo "  model=${MODEL_PATH}"
echo "  tp=${TP_SIZE}"
echo "  port=${PORT}"
echo "  kvarn_qdq=${KVARN_QDQ_MODE}"

EXTRA_ARGS=()
if [[ "${DISABLE_PYNCCL}" == "1" || "${DISABLE_PYNCCL}" == "true" ]]; then
  EXTRA_ARGS+=(--disable-pynccl)
fi

.venv/bin/python -m minisgl.server.launch \
  --model-path "${MODEL_PATH}" \
  --dtype "${DTYPE}" \
  --tp-size "${TP_SIZE}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --max-seq-len-override "${MAX_SEQ_LEN}" \
  --max-prefill-length "${MAX_PREFILL_LENGTH}" \
  --max-running-requests "${MAX_RUNNING_REQUESTS}" \
  --cuda-graph-max-bs "${CUDA_GRAPH_MAX_BS}" \
  --memory-ratio "${MEMORY_RATIO}" \
  --cache-type "${CACHE_TYPE}" \
  --num-tokenizer "${NUM_TOKENIZER}" \
  --page-size "${PAGE_SIZE}"\
  --kvarn-qdq-mode "${KVARN_QDQ_MODE}" \
  --kvarn-qdq-bits "${KVARN_QDQ_BITS}" \
  --kvarn-qdq-group-size "${KVARN_QDQ_GROUP_SIZE}" \
  "${EXTRA_ARGS[@]}"
