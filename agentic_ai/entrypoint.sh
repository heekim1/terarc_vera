#!/usr/bin/env bash
set -euo pipefail

# Ingest once here (all profiles: Anthropic/HF + OpenAI small).
# Uvicorn workers must not repeat ingest — server startup checks INGEST_RAN_AT_ENTRYPOINT.
# Default: huggingface (Anthropic stacks) + openai-small (OpenAI stacks).
export STARTUP_INGEST_PROFILES="${STARTUP_INGEST_PROFILES:-all}"
export INGEST_RAN_AT_ENTRYPOINT=1
export STARTUP_INGEST=false

echo "Starting one-time ingestion (profiles=${STARTUP_INGEST_PROFILES})..."
if [ "${STARTUP_INGEST_PROFILES}" = "all" ]; then
  echo "  → chroma_db/anthropic/  (Anthropic stacks, HuggingFace MiniLM)"
  echo "  → chroma_db/openai/text-embedding-3-small/  (OpenAI stacks, small)"
elif [ "${STARTUP_INGEST_PROFILES}" = "huggingface" ]; then
  echo "  → chroma_db/anthropic/  (Anthropic chat stacks, HuggingFace MiniLM)"
else
  echo "  → see model_registry.py for profile → chroma path mapping"
fi
python ingest.py --embedding-profile "${STARTUP_INGEST_PROFILES}"

echo "Starting API server (startup ingest disabled in workers; already ran above)..."
exec uvicorn server:app --host 0.0.0.0 --port 8000 --workers "${UVICORN_WORKERS:-2}"