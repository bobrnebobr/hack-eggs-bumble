#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR="${VENV_DIR:-.venv}"
MODEL="${OLLAMA_MODEL:-qwen2.5vl:7b}"
OLLAMA_URL="${OLLAMA_URL:-http://localhost:11434}"
DATA_DIR="${DATA_DIR:-data}"
OUTPUT_PATH="${OUTPUT_PATH:-outputs/submission.csv}"
PREDICTIONS_JSONL="${PREDICTIONS_JSONL:-outputs/ollama_predictions.jsonl}"
NUM_FRAMES="${NUM_FRAMES:-12}"
LIMIT="${LIMIT:-}"

if [ ! -d "$VENV_DIR" ]; then
  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi

source "${VENV_DIR}/bin/activate"
python -m pip install --upgrade pip
python -m pip install -e .

OLLAMA_MODEL="$MODEL" OLLAMA_HOST="${OLLAMA_HOST:-127.0.0.1:11434}" ./scripts/start_ollama.sh

if [ ! -f "${DATA_DIR}/test.csv" ] || [ ! -f "${DATA_DIR}/sample_submission.csv" ]; then
  echo "Data is not ready in ${DATA_DIR}; skipping prediction."
  echo "Expected at least ${DATA_DIR}/test.csv and ${DATA_DIR}/sample_submission.csv"
  exit 0
fi

cmd=(
  hackeggs-predict
  --data-dir "$DATA_DIR"
  --output "$OUTPUT_PATH"
  --predictions-jsonl "$PREDICTIONS_JSONL"
  --model "$MODEL"
  --ollama-url "$OLLAMA_URL"
  --num-frames "$NUM_FRAMES"
)

if [ -n "$LIMIT" ]; then
  cmd+=(--limit "$LIMIT")
fi

"${cmd[@]}"

