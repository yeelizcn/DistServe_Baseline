#!/usr/bin/env bash
# One foreground process for all subphases of a single eight-card allocation.
set -euo pipefail
if [[ $# -ne 3 || "${LONG_AGENT_PYTHON:-}" != /* || "${LONG_AGENT_CANN_ENV:-}" != /* || ! -r "$LONG_AGENT_CANN_ENV" ]]; then
  printf 'usage: LONG_AGENT_PYTHON=/absolute/python LONG_AGENT_CANN_ENV=/absolute/set_env.sh %s RUN_ID CONFIG OUT\n' "$0" >&2
  exit 2
fi
set +u
source "$LONG_AGENT_CANN_ENV"
set -u
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec "$LONG_AGENT_PYTHON" -u -m long_agent.bundle "$@" </dev/null
