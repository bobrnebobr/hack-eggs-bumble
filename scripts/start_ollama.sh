#!/usr/bin/env bash
set -euo pipefail

MODEL="${OLLAMA_MODEL:-qwen2.5vl:7b}"
OLLAMA_HOST_VALUE="${OLLAMA_HOST:-127.0.0.1:11434}"
BASE_URL="http://${OLLAMA_HOST_VALUE}"
LOG_DIR="${LOG_DIR:-logs}"
LOG_FILE="${LOG_DIR}/ollama.log"

mkdir -p "$LOG_DIR"

if ! command -v ollama >/dev/null 2>&1; then
  echo "ollama is not installed. Install it from https://ollama.com/download and rerun this script." >&2
  exit 1
fi

if curl -fsS "${BASE_URL}/api/tags" >/dev/null 2>&1; then
  echo "Ollama is already running at ${BASE_URL}"
else
  echo "Starting Ollama at ${BASE_URL}"
  OLLAMA_HOST="$OLLAMA_HOST_VALUE" nohup ollama serve >"$LOG_FILE" 2>&1 &

  for _ in $(seq 1 30); do
    if curl -fsS "${BASE_URL}/api/tags" >/dev/null 2>&1; then
      break
    fi
    sleep 1
  done

  if ! curl -fsS "${BASE_URL}/api/tags" >/dev/null 2>&1; then
    echo "Ollama did not become ready. Check ${LOG_FILE}" >&2
    exit 1
  fi
fi

echo "Pulling ${MODEL}"
ollama pull "$MODEL"
echo "Ollama is ready with model ${MODEL}"

