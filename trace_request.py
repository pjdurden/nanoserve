"""Watch two requests share an engine, one line per iteration. No GPU, no weights.

    python trace_request.py

docs/ONE_REQUEST.md walks through what this prints, line by line.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from nanoserve.config import ModelConfig
from nanoserve.engine import Engine
from nanoserve.loader import EMBED, LM_HEAD, Weights, expected_shapes
from nanoserve.model import LlamaModel
from nanoserve.scheduler import Request


def tiny_model() -> LlamaModel:
    """The real architecture at a size that runs in milliseconds, on random weights."""
    config = ModelConfig(
        vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
        num_attention_heads=8, num_key_value_heads=2, head_dim=4,
    )
    torch.manual_seed(0)
    tensors = {name: torch.randn(*shape) for name, shape in expected_shapes(config).items()}
    tensors[LM_HEAD] = tensors[EMBED]
    return LlamaModel(config, Weights(tensors, config))


def describe(request: Request, engine: Engine) -> str:
    """Tokens the request has, tokens its cache row has, and the blocks they are in."""
    if request.slot is None:
        return f"{request.state.value} {request.num_tokens} tok"
    cached = engine.cache.tables[request.slot].num_tokens
    return f"row {request.slot} {request.num_tokens} tok {cached} kv {request.block_ids}"


def trace() -> list[str]:
    engine = Engine.build(tiny_model(), num_blocks=5, block_size=4, max_batch_size=2)
    a = engine.add_request(Request("A", [1, 2, 3, 4, 5, 6], max_new_tokens=8))
    b = Request("B", [7, 8, 9], max_new_tokens=8)

    lines = [f"{'step':<5}{'prefill':<9}{'decode':<8}{'evicted':<9}{'A':<34}{'B':<34}free"]
    while engine.has_unfinished():
        if engine.iterations == 1:
            engine.add_request(b)  # arrives while A is already generating
        out = engine.step()
        if out.is_empty:
            break  # only a reap was left to do
        names = [" ".join(r.request_id for r in g) or "-"
                 for g in (out.prefill, out.decode, out.preempted)]
        lines.append(
            f"{engine.iterations:<5}{names[0]:<9}{names[1]:<8}{names[2]:<9}"
            f"{describe(a, engine):<34}{describe(b, engine):<34}{engine.allocator.num_free}"
        )
    lines.append(f"done: A {a.finish_reason}, B {b.finish_reason}, "
                 f"{engine.allocator.num_free} blocks free")
    return lines


if __name__ == "__main__":
    print("\n".join(trace()))
