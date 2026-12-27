#!/usr/bin/env bash
# Foreground task entry; controller supplies a fixed absolute cwd/config/output.
set -euo pipefail
if [[ $# -ne 4 || -z "${LONG_AGENT_PYTHON:-}" || "$LONG_AGENT_PYTHON" != /* ]]; then
  printf 'usage: LONG_AGENT_PYTHON=/absolute/python %s PHASE RUN_ID CONFIG OUT\n' "$0" >&2
  exit 2
fi
if [[ -z "${LONG_AGENT_CANN_ENV:-}" || "$LONG_AGENT_CANN_ENV" != /* || ! -r "$LONG_AGENT_CANN_ENV" ]]; then
  printf 'LONG_AGENT_CANN_ENV must point to the verified absolute CANN setup script\n' >&2
  exit 2
fi
set +u
source "$LONG_AGENT_CANN_ENV"
set -u
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec "$LONG_AGENT_PYTHON" -m long_agent.supervisor "$@" </dev/null
