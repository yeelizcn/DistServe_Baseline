#!/usr/bin/env bash
# Foreground task entry; controller supplies a fixed absolute cwd/config/output.
set -euo pipefail
if [[ $# -ne 4 || -z "${LONG_AGENT_PYTHON:-}" || "$LONG_AGENT_PYTHON" != /* ]]; then
  printf 'usage: LONG_AGENT_PYTHON=/absolute/python %s PHASE RUN_ID CONFIG OUT\n' "$0" >&2
  exit 2
fi
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec "$LONG_AGENT_PYTHON" -m long_agent.supervisor "$@" </dev/null
