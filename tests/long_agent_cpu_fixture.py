"""CPU-only fake DistServe endpoints. Never a runnable accelerator backend."""
import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace

from long_agent.native import DistServeStreams


class Endpoint:
    async def generate(self, prompt, ids, params, *, request_id, token_ids_only):
        if prompt is not None or not ids or not token_ids_only or not params.ignore_eos or params.temperature != 0.0:
            raise ValueError('native adapter did not preserve token-only replay contract')
        for seq in range(1, params.max_tokens + 1):
            await asyncio.sleep(0)
            yield SimpleNamespace(request_id=request_id, token_seq=seq, is_finished=seq==params.max_tokens,
                                  producer_stage='P' if seq==1 else 'D', new_token_id=101)


class Runtime:
    device_map = ()

    def __init__(self):
        self.backend = DistServeStreams([Endpoint() for _ in range(4)], SimpleNamespace)

    async def reset_and_assert_empty(self): return True
    async def assert_drained(self): return True
    async def evidence(self): return dict(fixture=True, work_devices=[])


@asynccontextmanager
async def factory(cfg, output):
    if cfg.get('test_only') is not True:
        raise ValueError('fixture cannot execute target task')
    # The fixture is too short for the low resolution Windows monotonic clock
    # on small workloads. Ensure we are not implicitly using it for real runs.
    yield Runtime()
