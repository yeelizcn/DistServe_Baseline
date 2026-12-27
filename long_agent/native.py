"""Read real StepOutput events from a DistServe engine per D replica."""
from __future__ import annotations

from contextlib import aclosing

from .dataset import MODEL_LEN, ValidationError
from .replay import End, Submission, Token


class DistServeStreams:
    def __init__(self, engines, sampling_params_factory=None):
        if not engines or len({id(e) for e in engines}) != len(engines):
            raise ValueError('each D replica requires a distinct engine endpoint')
        self.engines = tuple(engines)
        self.managed_legacy_engine = sampling_params_factory is None
        if sampling_params_factory is None:
            from distserve.request import SamplingParams
            sampling_params_factory = SamplingParams
        self.sampling_params_factory = sampling_params_factory

    async def stream(self, request: Submission):
        if not 0 <= request.d_replica < len(self.engines):
            raise ValidationError('requested D replica is not initialized')
        if not 0 < len(request.input_ids) or not 0 < request.max_output_tokens <= MODEL_LEN - len(request.input_ids):
            raise ValidationError('invalid logical input/output length')
        params = self.sampling_params_factory(n=1, best_of=1, temperature=0.0, top_p=1.0, top_k=-1,
                                              presence_penalty=0.0, frequency_penalty=0.0,
                                              ignore_eos=True, max_tokens=request.max_output_tokens)
        engine = self.engines[request.d_replica]
        if self.managed_legacy_engine and not (getattr(engine, 'engine_initialized', False) and
            getattr(engine.decoding_sched_config, 'continuous_long_agent', False)):
            raise ValidationError('real DistServe replica is not initialized in long-agent mode')
        outputs = engine.generate(None, list(request.input_ids), params,
                                  request_id=request.engine_request_id, token_ids_only=True)
        seen = 0
        async with aclosing(outputs) as stream:
            async for output in stream:
                seen += 1
                planned_end = seen == request.max_output_tokens
                if (output.request_id != request.engine_request_id or output.token_seq != seen or
                    type(output.is_finished) is not bool or output.is_finished != planned_end or
                    output.producer_stage != ('P' if seen == 1 else 'D') or seen > request.max_output_tokens):
                    raise ValidationError('DistServe stream has mismatched ID, order, stage, or stopping state')
                yield Token(request.request_id, output.token_seq, output.new_token_id, output.producer_stage)
        if seen != request.max_output_tokens:
            raise ValidationError('DistServe engine ended before its validated last token')
        # Only full-input DistServe engines may be passed here. They do not
        # retain P/D KV between calls and recompute the entire current prompt.
        yield End(request.request_id, seen, 0, len(request.input_ids))
