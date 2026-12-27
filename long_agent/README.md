# Long-agent DistServe (Batch A)

This is the opt-in `long-agent-v1` path. The original text/API entrypoint remains for the legacy GPU branch. `distserve.engine.LLMEngine` consumes exact prompt token IDs in long-agent mode, emits first token from P and later tokens from D, ignores EOS up to the planned output budget, and does not forward reference completions. The driver preserves one active turn per session and a deterministic D assignment.

## Local work and evidence

```powershell
python -m long_agent.dataset $datasetRoot --manifest-out <new_path>
python -m long_agent.dataset $datasetRoot --sample --manifest-out <new_path>
python -m unittest discover -s tests -p 'test_*.py' -v
python -m long_agent.model_assets $modelRoot --hash-weights
```

The local end-to-end fixture (PowerShell example) exercises `long_agent.supervisor` and independently recomputes its 24-call sample. It **does not run inference** or give performance metrics. Inputs and run artifacts must remain out of Git.

```powershell
$env:PYTHONPATH = "$PWD/tests"
python -m long_agent.supervisor CPU_TEST DS-G0-local-fixture <fixture-config.json> <new-output-dir>
python -m long_agent.verify_run <output-dir> $datasetRoot --fixture --run-id DS-G0-local-fixture --config-sha256 <fixture-config-sha256>
```

Fixture config keys: `protocol_id=long-agent-v1`, `system=DistServe`, `config_id=CPU_FIXTURE_ONLY`, `seed=20261228`, `test_only=true`, `backend_kind=cpu_fixture`, `factory=long_agent_cpu_fixture:factory`, `dataset_root`, `deadline_s`, `run_authorized=false`. A fixture cannot be verified as a real Worker task.

## Site integration is not validated

The CUDA SwiftTransformer path at the base SHA only supports the older Qwen2.5-7B configuration. This branch does not promise BF16 14B NPU execution until a verified backend factory (weight/precision/real batching, page-aware KV and ordered P→D transport) is installed and passes G1/G2. Four distinct P and D replicas, per-rank actual work, transport completion, empty reset, and fault cleanup must be verified there. The target supervisor covers replay phases; the one-replica and minimal P→D numerical G1 probe requires the real site factory and site evidence.

The outer controller entrypoints are `python -m long_agent.campaign {plan,status,run,resume,verify} <campaign.json>`; task-local entry is `LONG_AGENT_PYTHON=/absolute/python LONG_AGENT_CANN_ENV=/absolute/set_env.sh bash scripts/run_910b.sh PHASE RUN_ID CONFIG OUT`. There is **no runnable target manifest or permit in this branch**. `plan` and `status` are read-only, `run` and `resume` check a campaign-specific permit and single-writer lock, and no run should be marked valid from artifacts alone. Review sites' CLI signature, ownership, exact argv recovery, reservation cleanup and limits; execute noninteractive real-site U trials before G4. The included controller tests exercise several failure cases with a fake Worker only. No resource cancellation or automatic configuration downgrade is enabled by default.

`long_agent.site_observe` only observes an existing attempt recorded in `intent.json` and `submit.json`, verifies exact ownership/argv, and cannot start or cancel Worker tasks. Its separately locked output is not a full campaign controller or an unattended-gate pass.
