"""What one request may do to the others, and what a memory policy may do to one.

Every request shares one loop and one forward, so an exception raised inside a step
belongs to everybody in it. The first half of this file sends requests that used to
kill the loop and asks for two things: the sender gets a 400, and the next caller gets
an answer. The second half is the quieter failure, where nothing raises and the text
is wrong.
"""

from __future__ import annotations

import asyncio
import json

import pytest
import torch
from test_server import TOKENIZER, _body, _client, _engine, _model, _serving, run

from nanoserve.detokenizer import IncrementalDetokenizer
from nanoserve.engine import Engine
from nanoserve.sampling import MIN_TEMPERATURE, BatchedSampler, SamplingParams, sample
from nanoserve.scheduler import Request
from nanoserve.server import create_app
from nanoserve.serving import AsyncEngine, EngineStopped
from nanoserve.slots import SlotTableFull


def _post_then_ask_again(body: dict, engine=None):
    """Send `body`, then an ordinary request. Returns both responses."""

    async def scenario():
        serving, app = await _serving(engine)
        async with serving, _client(app) as client:
            # `json.dumps` writes a bare NaN and the server's parser reads one, which
            # `httpx`'s own `json=` refuses to send.
            first = await client.post(
                "/v1/completions",
                content=json.dumps(_body(**body)),
                headers={"content-type": "application/json"},
            )
            return first, await client.post("/v1/completions", json=_body())

    return run(scenario())


# --- a bad request is its own caller's problem ----------------------------------


@pytest.mark.parametrize(
    "field, value",
    [
        ("temperature", float("nan")),
        ("temperature", float("inf")),
        ("seed", 2**64),
        ("seed", -(2**63) - 1),
    ],
)
def test_a_value_torch_would_raise_on_is_refused_before_the_loop_sees_it(field, value):
    first, second = _post_then_ask_again({"temperature": 1.0, field: value})
    assert first.status_code == 400
    assert field in first.json()["detail"]
    assert second.status_code == 200


@pytest.mark.parametrize("temperature", [1e-5, 1e-40, 1e-300])
def test_a_very_cold_temperature_is_greedy_rather_than_nan(temperature):
    first, second = _post_then_ask_again({"temperature": temperature, "seed": 1})
    assert first.status_code == 200
    assert first.json()["choices"][0]["text"] == second.json()["choices"][0]["text"]


def test_the_single_row_sampler_has_the_same_floor():
    logits = torch.tensor([1.0, 30.0, 2.0])
    assert sample(logits, temperature=1e-300) == 1
    assert MIN_TEMPERATURE > 0


@pytest.mark.parametrize("prompt, max_tokens", [([1, 2, 3], 14), (list(range(20)), 4)])
def test_a_request_longer_than_a_row_is_refused_although_the_pool_could_hold_it(
    prompt, max_tokens
):
    engine = Engine.build(
        _model(), num_blocks=64, block_size=4, max_batch_size=4, max_model_len=16
    )
    first, second = _post_then_ask_again({"prompt": prompt, "max_tokens": max_tokens}, engine)
    assert first.status_code == 400
    assert "at most 16" in first.json()["detail"]
    assert second.status_code == 200


def test_a_request_of_exactly_max_model_len_is_served():
    engine = Engine.build(
        _model(), num_blocks=64, block_size=4, max_batch_size=1, max_model_len=16
    )
    assert len(engine.generate([[1, 2, 3]], max_new_tokens=13)[0]) == 16
    with pytest.raises(SlotTableFull):
        engine.generate([[1, 2, 3]], max_new_tokens=14)


@pytest.mark.parametrize("window, longest", [(1, 16), (2, 15), (4, 13)])
def test_a_deferral_window_refuses_only_what_would_overrun_the_row(window, longest):
    engine = Engine.build(
        _model(), num_blocks=64, block_size=4, max_batch_size=1, max_model_len=16,
        defer_window=window,
    )
    assert len(engine.generate([[1, 2, 3]], max_new_tokens=longest - 3)[0]) == longest
    with pytest.raises(SlotTableFull, match=f"at most {longest} per"):
        engine.generate([[1, 2, 3]], max_new_tokens=longest - 2)


@pytest.mark.parametrize(
    "field, value",
    [("stop", "a"), ("stop", ["a", "b"]), ("logprobs", 0), ("echo", True), ("best_of", 2),
     ("presence_penalty", 0.5), ("logit_bias", {"5": -100}), ("min_p", 0.1)],
)
def test_a_parameter_that_would_change_the_answer_is_refused_by_name(field, value):
    first, _ = _post_then_ask_again({field: value})
    assert first.status_code == 400
    assert field in first.json()["detail"]


def test_a_client_that_spells_out_the_defaults_is_served():
    first, second = _post_then_ask_again(
        {"stop": None, "logprobs": None, "echo": False, "best_of": 1, "presence_penalty": 0.0,
         "frequency_penalty": 0, "logit_bias": {}, "suffix": None, "user": "u",
         "stream_options": None}
    )
    assert first.status_code == 200
    assert first.json()["choices"] == second.json()["choices"]


def test_a_dead_loop_is_a_503_and_an_unhealthy_health_check():
    async def scenario():
        engine = _engine()

        def explode():
            raise RuntimeError("boom")

        engine.step = explode
        serving, app = await _serving(engine)
        async with serving, _client(app) as client:
            with pytest.raises(RuntimeError, match="boom"):
                await serving.generate([1, 2, 3])
            answer = await client.post("/v1/completions", json=_body())
            return answer, await client.get("/health")

    answer, health = run(scenario())
    assert answer.status_code == 503
    assert "boom" in answer.json()["detail"]
    assert health.status_code == 503
    assert health.json()["status"] == "stopped"


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("error", [RuntimeError("boom"), SlotTableFull("boom")])
def test_the_callers_in_flight_when_the_loop_dies_get_the_503_too(error, stream):
    async def scenario():
        engine = _engine()

        def explode():
            raise error

        engine.step = explode
        serving, app = await _serving(engine)
        async with serving, _client(app) as client:
            return await client.post("/v1/completions", json=_body(stream=stream))

    answer = run(scenario())
    assert answer.status_code == 503
    assert "boom" in answer.json()["detail"]


# --- a caller who leaves --------------------------------------------------------


def test_a_streaming_caller_who_leaves_before_the_first_token_is_aborted():
    """Queued behind a full batch, so no response exists and nothing else is watching."""

    async def scenario():
        serving = AsyncEngine(_engine(max_batch_size=1))
        app = create_app(serving, TOKENIZER, vocab_size=64)
        async with serving:
            blocker = asyncio.ensure_future(serving.generate([5, 6], max_new_tokens=200))
            body = json.dumps(_body(stream=True)).encode()
            left = asyncio.Event()
            messages = [{"type": "http.request", "body": body, "more_body": False}]
            sent = []

            async def receive():
                if messages:
                    return messages.pop()
                await left.wait()
                return {"type": "http.disconnect"}

            async def send(message):
                sent.append(message)

            scope = {
                "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
                "method": "POST", "path": "/v1/completions", "raw_path": b"/v1/completions",
                "query_string": b"", "scheme": "http", "server": ("t", 80), "root_path": "",
                "headers": [(b"content-type", b"application/json")],
            }
            handler = asyncio.ensure_future(app(scope, receive, send))
            while serving.num_active < 2:
                await asyncio.sleep(0)
            left.set()
            await handler
            still_blocked = not blocker.done()
            await blocker
            return still_blocked, sent[0]["status"], serving.engine.prefill_rows

    still_blocked, status, prefills = run(scenario())
    assert still_blocked
    assert status == 499
    assert prefills == 1  # the blocker's; the caller who left never cost a forward


def test_a_stopped_bridge_leaves_nothing_running_for_a_restart_to_finish():
    async def scenario():
        serving = AsyncEngine(_engine())
        await serving.start()
        future = serving.submit([1, 2, 3], max_new_tokens=200)
        while serving.steps < 2:
            await asyncio.sleep(0)
        await serving.stop()
        with pytest.raises(EngineStopped):
            await future
        await serving.start()
        issued = serving.engine.issued_tokens
        await serving.generate([1, 2, 3], max_new_tokens=4)
        await serving.stop()
        return serving.engine.issued_tokens - issued

    assert run(scenario()) == 4


# --- the text does not depend on the policy -------------------------------------


@pytest.mark.parametrize("window", [1, 2, 4])
def test_a_seeded_request_survives_preemption_with_tokens_still_on_the_device(window):
    """An evicted request's held tokens used to be dropped after the generator had
    moved past them, so the recompute drew different ones."""
    model = _model()
    prompts = [[1, 2, 3], [4, 5, 6, 7, 8], [9, 10], [11, 12, 13, 14, 15, 16, 17]]

    def outputs(**kw):
        engine = Engine.build(model, block_size=4, max_batch_size=4, **kw)
        requests = [
            engine.add_request(
                Request(f"r{i}", p, 11, sampling=SamplingParams(temperature=0.9, seed=i))
            )
            for i, p in enumerate(prompts)
        ]
        engine.run_to_completion()
        return engine, [r.output_token_ids for r in requests]

    _, alone = outputs(num_blocks=64)
    engine, squeezed = outputs(num_blocks=7, defer_window=window)
    assert engine.scheduler.num_preemptions > 0
    assert squeezed == alone
    assert engine.output.abandoned_tokens == 0


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs a second device")
def test_a_draw_happens_on_the_device_the_logits_are_on():
    logits = torch.randn(2, 8, device="mps")
    rows = [("a", SamplingParams(1.0, seed=1)), ("b", SamplingParams(1.0))]
    assert BatchedSampler(seed=0).sample_batch_device(logits, rows).device.type == "mps"


class _Utf8:
    def decode(self, token_ids) -> str:
        return bytes(token_ids).decode("utf-8", errors="replace")


@pytest.mark.parametrize("split", [1, 2, 3])
def test_a_prompt_that_ends_mid_character_streams_what_the_unary_answer_shows(split):
    raw = "😀 ok".encode()
    detokenizer = IncrementalDetokenizer(_Utf8(), b"hi " + raw[:split])
    streamed = detokenizer.extend(raw[split:]) + detokenizer.flush()
    assert streamed == _Utf8().decode(raw[split:])
