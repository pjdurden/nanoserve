"""Day 57: two servers, one with CUDA graphs and one without, measured per token.

Run from the repo root with the venv python. The whole point is the pair, so this
script starts both arms itself:

    cd ~/nanoserve && .venv/bin/python graphbench.py --weights ./weights \
        --device cuda --requests 16 --rate 4 --max-tokens 128

    cd ~/nanoserve && .venv/bin/python graphbench.py --weights ./weights \
        --device cuda --rates 1,2,4,8 --requests 32 --max-tokens 128 \
        --csv docs/daily/data/day-57-graphbench.csv

Each arm is one process's worth of engine, launched through `build_app` with the
Week 13 flags on or off, served over a real socket by uvicorn, and driven by the
same `ClientPlan` list. Two passes per arm: a crowd, whose answers are compared
across the arms byte for byte, and an open-loop run at an offered rate, which is
where the latency numbers come from.

**The two percentiles are the report and a mean is not.** A capture removes host-side
launch overhead from every step, which moves the middle of the inter-token latency
distribution. A warm-up removes recordings that would otherwise happen inside one
unlucky request, which is only ever the tail. Averaged together, each hides the
other: a 200 ms recording spread over a thousand steps is 0.2 ms of mean and the
whole of the p99.

**Expect the gap to be smaller than the arithmetic says.** The eager arm is not
un-optimised: Day 49's compile already collapses some of the launches a graph would
have saved, so this is a three-way question measured two ways at a time, and
`--no-compile` is the third arm if you want to separate them.

**`replay_share` is the column to read first, and Day 58 is what moved it.** Day 57
found that a recorded read is a window from cache row zero, so a step whose scheduler
rows are not `(0, 1, ... n-1)` cannot replay any graph in the list and runs the
forward instead. That happens the moment one request in a batch finishes before its
neighbour, which is most of the time on a real workload, and it left four generation
lengths over eight slots replaying 26% of their decode steps. The persistent batch
moves the survivor down into the hole instead of leaving it where it was, and the
column goes to 100%. `--no-compact` is the control: same two arms, same list, the
Day-57 coverage.

    cd ~/nanoserve && .venv/bin/python graphbench.py --coverage \
        --csv docs/daily/data/day-58-graphbench.csv

**`--split-read` is the third arm, and Day 74 is what put it here.** A third server,
booted as the graphed arm with the split read on, so the two differ in the read and
nothing else and its ratios are taken against the graphed arm. It boots first, because
its arena decides the load: `split_prompt` repeats `--prompt` until it alone is past
the merge floor by the checkpoint's own tokenizer, and all three arms are sent that
padded prompt so the answers stay comparable. Its five claims (`split_claims`) join the
list, and its boot grades print under its row and land in the CSV.

    cd ~/nanoserve && .venv/bin/python graphbench.py --weights ./weights \
        --device cuda --rates 1,2,4,8 --requests 32 --max-tokens 128 --split-read \
        --csv docs/daily/data/day-74-graphbench.csv

**`--table` reprints a finished sweep, and Day 83 is what added it.** No weights, no
device, nothing booted: the CSV goes through `read_sweep` and its rows into the same
`print_table` the run used, so a card run can be looked at again without paying for
it again.

    cd ~/nanoserve && .venv/bin/python graphbench.py \
        --table docs/daily/data/day-74-graphbench.csv

Day 84 marks each row of the table `clean`, `lost`, `rerun` or `?` (see `row_mark`),
and lists the reruns under it with the claims they could not measure, so a reprinted
card sweep says which rows can be compared before anyone compares them.

Day 85 adds `--strict` to `--table`: the table still prints, then the exit code is 1 if
any row is a `rerun` or `?`, so `--table s.csv --strict && plot` needs no stdout parsing.
Day 86 takes more than one CSV, which is what a card booking leaves behind:

        --table day-74.csv day-77.csv day-79.csv --strict

prints each sweep's table under its path and fails once if any row of any of them is a
rerun, instead of one command and one exit code per file. Day 87 ends that with the
sweeps joined by load, one `itl_p50_speedup` column per sweep, and Day 88's `--join`
picks the column instead (`itl_p99_speedup`, or `split_itl_p50_speedup` when every
sweep was a split boot):

        --table day-74.csv day-77.csv day-79.csv --join itl_p99_speedup

Day 89's `--join` takes more than one column and prints one block per column, in the
order given, under the sweep tables printed once:

        --table day-74.csv day-77.csv day-79.csv --join itl_p50_speedup itl_p99_speedup

On CPU this script will still run and it will not report a speedup worth reading: the
recorder is `eager_recorder`, a stand-in with a capture's semantics and none of its
speed, so the "recorded" arm is a forward plus a copy. `--allow-cpu` is there for
checking the harness, and it prints a line saying exactly that.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import sys
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path

import torch

from nanoserve.acceptance import AcceptanceFailure, live_server
from nanoserve.compiled import MODES, dynamo_frames_abandoned, reset_compile_cache
from nanoserve.graphbench import (
    ArmDelta,
    SplitBoot,
    check_arm_replayed,
    check_arm_replayed_every_step,
    check_arm_was_crowded,
    check_arms_comparable,
    check_nothing_recorded_while_serving,
    check_same_answers,
    check_tail_not_worse,
    compile_claims,
    paired_plans,
    run_arm,
    split_claims,
    split_prompt,
)
from nanoserve.servebench import (
    MeasurementUnsound,
    burst_arrivals,
    fixed_arrivals,
    poisson_arrivals,
)

DEFAULT_PROMPT = "The capital of France is"

#: The toy model the coverage study runs on. Two layers over a real batched cache,
#: because the question it asks is about the scheduler's row assignment and not about
#: the model: a 1B checkpoint would produce the same table an hour later.
COVERAGE_BLOCK = 16
COVERAGE_LEN = 512


def _toy_engine(slots: int, compact: bool = False):
    """A graphed, warmed engine over a two-layer random model. No weights, no device."""
    from nanoserve.captured import eager_recorder
    from nanoserve.config import ModelConfig
    from nanoserve.engine import Engine
    from nanoserve.loader import EMBED, LM_HEAD, Weights, expected_shapes
    from nanoserve.model import LlamaModel

    config = ModelConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=4,
    )
    torch.manual_seed(0)
    tensors = {n: torch.randn(*s) for n, s in expected_shapes(config).items()}
    tensors[LM_HEAD] = tensors[EMBED]
    engine = Engine.build(
        LlamaModel(config, Weights(tensors, config)),
        num_blocks=slots * 64,
        block_size=COVERAGE_BLOCK,
        max_batch_size=slots,
        max_model_len=COVERAGE_LEN,
        bucket_decode=True,
        persist_inputs=True,
        capture_decode=True,
        capture_recorder=eager_recorder,
        compact_rows=compact,
    )
    engine.warm_decode()
    return engine


def coverage_row(
    *, slots: int, requests: int, lengths: tuple[int, ...], compact: bool = False
) -> dict:
    """How much of one workload's decode the capture could replay at all.

    The question Day 57 has to answer before any speedup is worth quoting, and it
    needs no device: a step can replay only while the scheduler's rows are
    `(0, 1, ... n-1)`, which is a property of who is holding which slot and not of
    what the kernels do. `lengths` is the generation budget, cycled over the
    requests, so `(16,)` is a batch that finishes together and `(4, 64)` is one where
    every short request leaves a hole in the middle of the row space.

    `compact` is Day 58's persistent batch, and it is the only thing that differs
    between the two halves of the table below. Nothing about the capture list, the
    bucket set or the pool changes: the same eight workloads are run against a
    scheduler that fills holes and one that does not.
    """
    from nanoserve.captured import CaptureStats
    from nanoserve.scheduler import Request

    engine = _toy_engine(slots, compact=compact)
    graphs = engine.decode_graphs
    # The day's own instrument, used on the day's own benchmark: the counters are
    # cumulative and the warm-up is already in them, so the run is a window.
    before = CaptureStats.of(graphs)
    for i in range(requests):
        engine.add_request(
            Request(f"r{i}", [1 + (i % 7), 2, 3, 4], max_new_tokens=lengths[i % len(lengths)])
        )
    while engine.has_unfinished():
        engine.step()
    served = CaptureStats.of(graphs).since(before)
    table = engine.cache.slot_table
    return {
        "compact": compact,
        "slots": slots,
        "requests": requests,
        "lengths": "/".join(str(x) for x in lengths),
        "decode_calls": served.calls,
        "replayed": served.replays,
        "scattered": served.scattered_calls,
        "replay_share": round(served.replay_share, 4),
        "graphs_held": graphs.count,
        "recorded_while_serving": served.captures,
        # Day 58's price, in the currency it is actually paid in. `row_moves` is one
        # per completion that left a hole; `row_moved_cells` is the int64 of
        # addressing those copies carried, and the K/V they address did not move.
        "row_moves": table.row_moves,
        "moved_cells": table.row_moved_cells,
    }


def run_coverage(args) -> list[dict]:
    """The table: what share of a real decode loop this engine's capture can cover.

    Both schedulers, same eight workloads, so the two shares sit next to each other
    and the only thing between them is whether the running rows were compacted. The
    last two columns are what the second half paid for its 100%: one row move per
    completion that left a hole, and the int64 of addressing those moves copied.
    """
    plans = [
        (4, 8, (16,)),
        (4, 8, (8, 16)),
        (4, 8, (4, 32)),
        (8, 16, (16,)),
        (8, 16, (8, 16)),
        (8, 16, (4, 32)),
        (8, 16, (4, 8, 16, 32)),
        (16, 32, (4, 32)),
    ]
    modes = [False] if args.no_compact else [False, True]
    rows = [
        coverage_row(slots=slots, requests=requests, lengths=lengths, compact=compact)
        for compact in modes
        for slots, requests, lengths in plans
    ]
    header = (
        f"{'batch':>10} {'slots':>6} {'requests':>9} {'gen lengths':>14} "
        f"{'decode steps':>13} {'replayed':>9} {'scattered':>10} {'share':>7} "
        f"{'moves':>6} {'cells':>7}"
    )
    print("what share of a decode loop can replay at all, by workload shape:")
    print(header)
    print("-" * len(header))
    for r in rows:
        label = "persistent" if r["compact"] else "free rows"
        print(
            f"{label:>10} {r['slots']:>6} {r['requests']:>9} {r['lengths']:>14} "
            f"{r['decode_calls']:>13} {r['replayed']:>9} {r['scattered']:>10} "
            f"{r['replay_share']:>6.0%} {r['row_moves']:>6} {r['moved_cells']:>7}"
        )
    return rows


def schedule_for(kind: str, n: int, *, rate: float | None, seed: int) -> list[float]:
    """Turn a flag into arrival offsets. Day 42's three processes, unchanged."""
    if kind == "burst":
        return burst_arrivals(n)
    if rate is None:
        raise SystemExit(f"--arrivals {kind} needs a --rate")
    if kind == "fixed":
        return fixed_arrivals(n, rate=rate)
    if kind == "poisson":
        return poisson_arrivals(n, rate=rate, seed=seed)
    raise SystemExit(f"unknown arrival process {kind!r}")


def build_one(args, *, graphs: bool, split: bool = False):
    """One arm's app: the same launcher call with the week's three flags on or off.

    Both arms get the same pool, the same served context, the same compile setting
    and the same scheduler. The only difference between the two processes is the
    capture, which is what makes the difference between the two reports attributable
    to it.

    `split` is Day 74's third arm, and only on top of `graphs`: the split read refuses
    to boot without the bucketed decode (Day 65), and a split server without the
    capture would differ from the graphed arm in two things. Refused here by name,
    before a checkpoint is loaded to find that out.
    """
    from nanoserve.launch import build_app

    if split and not graphs:
        raise SystemExit(
            "the split arm is the graphed arm with the split read on: the split needs "
            "the bucketed decode to boot at all"
        )
    return build_app(
        args.weights,
        device=args.device,
        dtype=args.dtype,
        block_size=args.block_size,
        max_batch_size=args.max_batch_size,
        max_model_len=args.max_model_len,
        num_blocks=args.num_blocks,
        kv_cache_bytes=args.kv_cache_bytes,
        compile_decode=None if args.no_compile or args.compile == "off" else args.compile,
        bucket_decode=graphs,
        persist_inputs=graphs,
        # Day 75. The flag the other two exist for, and the one this call left out
        # from Day 57 to Day 74: buckets and persistent inputs without it boot a
        # "graphs" arm with the graphs off. The first run of this script as a process
        # (`tests/test_toy_script.py`) is what noticed.
        capture_decode=graphs,
        # Day 58, and it goes to *both* arms on purpose. A persistent batch is a
        # scheduler property, not a capture one: giving it only to the graphed arm
        # would make the difference between the two reports attributable to two
        # changes at once, and the eager arm pays the same row copy per completion
        # for none of the benefit.
        compact_rows=not args.no_compact,
        split_read=split,
        warm=not args.no_warm,
        warm_rows=args.warm_rows,
        warm_width=args.warm_width,
    )


def describe(app) -> None:
    for line in app.state.plan.describe().splitlines():
        print(f"  {line}", file=sys.stderr, flush=True)
    if app.state.capture is not None:
        print(f"  {app.state.capture.describe()}", file=sys.stderr, flush=True)


def serve_arm(args, app, name: str, plans, arrivals, rate: float | None):
    with ExitStack() as stack:
        server = stack.enter_context(live_server(app))
        return asyncio.run(
            run_arm(
                server.base_url,
                plans,
                arrivals,
                name=name,
                target_rate=rate,
                timeout=args.timeout,
            )
        )


def padded_prompt(args, app) -> str:
    """`--prompt` past the split arm's merge floor, counted the way the server will.

    The arena comes off the booted app and not off `/health`, because it is the same
    object `boot_info` publishes and the load has to exist before any request does.
    The tokenizer is loaded from the checkpoint, as `build_app` loads it, and counted
    with `encode`, which is the call the completions handler makes on a string.
    """
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(args.weights))
    workspace = app.state.workspace.as_dict() if app.state.workspace else {}
    prompt = split_prompt(
        args.prompt,
        workspace,
        count=lambda text: len(tokenizer.encode(text)),
        max_tokens=args.max_tokens,
        max_model_len=args.max_model_len,
    )
    print(
        f"  prompt padded to {len(tokenizer.encode(prompt))} tokens, past a "
        f"{workspace['keys_per_split']}-key chunk",
        file=sys.stderr,
        flush=True,
    )
    return prompt


def measure(args, label: str, rate: float | None) -> ArmDelta:
    """Every arm, one offered load, and the comparison between them.

    With `--split-read` the split arm goes first, because its arena is what decides
    how long the prompt has to be, and the other two must be sent the same plans.

    Day 77: when the run compiles, every arm boots after `reset_compile_cache` and is
    charged the frames dynamo abandons between its boot and the end of its load. The
    arms share one process and dynamo keys its cache on the code object, so without
    the reset the second arm to compile `LlamaModel.forward` inherits the first one's
    entries, and on the toy run that was the eager arm, run in the interpreter.
    """
    reports = {}
    compiling = not (args.no_compile or args.compile == "off")
    abandoned: dict[str, int] = {}
    prompt = args.prompt
    split_app = None
    if args.split_read:
        print(f"\n[{label}] loading the split arm ...", file=sys.stderr, flush=True)
        if compiling:
            reset_compile_cache()
        before = dynamo_frames_abandoned()
        split_app = build_one(args, graphs=True, split=True)
        describe(split_app)
        prompt = padded_prompt(args, split_app)
    plans = paired_plans(
        args.requests,
        prompts=(prompt,),
        max_tokens=(args.max_tokens,),
        seed=args.seed,
    )
    arrivals = schedule_for(args.arrivals, len(plans), rate=rate, seed=args.seed)
    if split_app is not None:
        reports["split"] = serve_arm(args, split_app, "split", plans, arrivals, rate)
        abandoned["split"] = dynamo_frames_abandoned() - before
        # One process's worth of engine at a time: the next arm loads its own pool.
        del split_app
    for name, graphs in (("graphs", True), ("eager", False)):
        print(f"\n[{label}] loading the {name} arm ...", file=sys.stderr, flush=True)
        if compiling:
            reset_compile_cache()
        before = dynamo_frames_abandoned()
        app = build_one(args, graphs=graphs)
        describe(app)
        reports[name] = serve_arm(args, app, name, plans, arrivals, rate)
        abandoned[name] = dynamo_frames_abandoned() - before
        del app
    return ArmDelta(
        graphs=reports["graphs"],
        eager=reports["eager"],
        split=reports.get("split"),
        abandoned=abandoned if compiling else None,
    )


def claims(delta: ArmDelta, args) -> list[tuple[Callable[[], None], str]]:
    """Every gate one offered load is held to, as `(check, note)` in print order.

    The two-arm gates first, then `split_claims`, which is empty for a two-arm run,
    then (Day 77) `compile_claims`, which is empty for a run that did not compile.
    Day 76 moved this out of `main` so the row and the log grade the same list.
    """
    return [
        (lambda: check_arm_was_crowded(delta.graphs), "the graphed arm batched"),
        (lambda: check_arm_was_crowded(delta.eager), "the eager arm batched"),
        (lambda: check_same_answers(delta.graphs, delta.eager), "same answers"),
        (lambda: check_arm_replayed(delta.graphs), "the capture was used"),
        (
            lambda: check_nothing_recorded_while_serving(delta.graphs),
            "nothing recorded while serving",
        ),
        (
            lambda: check_arms_comparable(
                delta.graphs, delta.eager, min_samples=args.min_samples
            ),
            "the arms are comparable",
        ),
        (lambda: check_arm_replayed_every_step(delta.graphs), "the capture covered every step"),
        (
            lambda: check_tail_not_worse(delta, tolerance=args.tolerance),
            "the tail did not get worse",
        ),
        *split_claims(delta),
        *compile_claims(delta),
    ]


def grade(pairs) -> list[tuple[str, Exception | None]]:
    """Run each check and keep `(note, exc)`, with `None` for a pass.

    Only the two refusals a gate raises are kept. Anything else is a bug in a check,
    and a bug should crash the run rather than print as one more FAIL.
    """
    out: list[tuple[str, Exception | None]] = []
    for check, note in pairs:
        try:
            check()
            out.append((note, None))
        except (AcceptanceFailure, MeasurementUnsound) as exc:
            out.append((note, exc))
    return out


#: Between failed notes in `claims_failed`. No note holds it, so a split gives them back.
FAILED_SEP = "; "


#: The verdict, in the order it was appended to the row. Day 76 wrote the first two and
#: Day 80 the third, so every sweep CSV this file has written ends in a prefix of this
#: of length two or three, and `read_sweep` refuses one that does not.
VERDICT_COLUMNS = ("claims_ok", "claims_failed", "claims_unsound")


def verdict_columns(graded) -> dict:
    """The row's own verdict: how many claims held, and which ones did not.

    At the end of the row, so a CSV written before Day 76 is a prefix of one after it.
    An empty `claims_failed` is a clean row; a reader filters on it.

    Day 80: `claims_unsound` is the part of `claims_failed` refused as
    `MeasurementUnsound`, the notes the run could not measure rather than the ones it
    measured and lost. A row with it non-empty is not a result; a notebook drops it
    first and reads `claims_failed` on the rows that are left. Last, for the same
    prefix reason.
    """
    return {
        "claims_ok": sum(exc is None for _, exc in graded),
        "claims_failed": FAILED_SEP.join(note for note, exc in graded if exc is not None),
        "claims_unsound": FAILED_SEP.join(
            note for note, exc in graded if isinstance(exc, MeasurementUnsound)
        ),
    }


def write_csv(where: str, rows: list[dict]) -> None:
    path = Path(where)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwrote {path}")


def _notes(cell: str) -> list[str]:
    """A note column back as a list. `""` is no notes, not one empty note."""
    return cell.split(FAILED_SEP) if cell else []


#: Day 82: the columns `ArmDelta.row()` writes as measurements. A suffix rule for the
#: latency, ratio and throughput families, so a new `_ms` column is typed the day it
#: is added, and the four that do not follow it by name.
FLOAT_SUFFIXES = ("_ms", "_speedup", "_tok_s")
FLOAT_COLUMNS = ("replay_share", "split_read_error", "split_predicted", "split_measured")

#: Day 82: the columns that count something, so `12.5` in one is refused, not rounded.
INT_COLUMNS = ("itl_samples", "graphs_held", "recorded_while_serving")

#: Day 82: the only cells a sweep writes empty. They are the split boot's grade, `None`
#: when the boot graded or timed nothing, so they are its own keys and nobody's list.
NULLABLE_COLUMNS = tuple(SplitBoot().row())

#: How `csv` writes a `bool`, and the only two words `split_pays` may hold.
_BOOLS = {"True": True, "False": False}


def _typed(name: str, cell: str, where: str):
    """One cell as the type its column was written as. Day 82.

    An empty cell is `None` in a nullable column and a refusal anywhere else: a
    measured column with a hole in it is a row that did not measure, and `float("")`
    deep in a notebook is a worse place to find that out. A column this file does not
    know comes back as the string it was.
    """
    if cell == "" and name in NULLABLE_COLUMNS:
        return None
    try:
        if name == "split_pays":
            if cell not in _BOOLS:
                raise ValueError(f"not one of {sorted(_BOOLS)}")
            return _BOOLS[cell]
        if name in INT_COLUMNS:
            return int(cell)
        if name in FLOAT_COLUMNS or name.endswith(FLOAT_SUFFIXES):
            return float(cell)
    except ValueError as exc:
        raise ValueError(f"{where}: column {name} holds {cell!r}, which is not "
                         f"what it was written as ({exc})") from None
    return cell


def read_sweep(path) -> list[dict]:
    """A sweep CSV back as rows, with the verdict typed. Day 81.

    The one parser for these files, so a card notebook and the tests read a row the
    same way: `claims_ok` an int, `claims_failed` and `claims_unsound` lists of notes.

    Day 82: the rest of the row is typed too, so a notebook's first cell is a plot
    and not a cleaning step. Measurements are floats, counts are ints, `split_pays` is
    a bool, and the split boot's empty cells are `None` (see `_typed`). A column this
    code did not write is left as the file had it.

    Three refusals, all `ValueError`, because each is a file whose rows cannot be
    filtered and a plot of it would be a plot of rows nobody graded:

      - the header does not end in a prefix of `VERDICT_COLUMNS` of length two or
        three: no verdict at all (a `--coverage` table, or a pre-Day-76 sweep), a
        column moved, or something written after the verdict;
      - the file has no header;
      - an unsound note is not also a failed note. The writer cannot produce that, so
        the file was edited or written by something else.

    A Day 76 file reads, and its `claims_unsound` is `None`, not `[]`. It did not
    record which failures were unmeasurable, and "not recorded" is a different
    answer from "none": the reader has to choose what to do with it, so the parser
    does not choose for them.
    """
    with Path(path).open(newline="") as fh:
        reader = csv.DictReader(fh)
        header = reader.fieldnames
        if not header:
            raise ValueError(f"{path}: no header, so no verdict to read")
        tail = [c for c in header if c in VERDICT_COLUMNS]
        k = len(tail)
        if k < 2 or tuple(header[-k:]) != VERDICT_COLUMNS[:k]:
            raise ValueError(
                f"{path}: the header does not end in a known verdict "
                f"({', '.join(VERDICT_COLUMNS[:2])}[, {VERDICT_COLUMNS[2]}]); "
                f"it ends {header[-3:]}"
            )
        rows = []
        for raw in reader:
            where = f"{path}: row {raw.get('load')!r}"
            row = {
                name: _typed(name, cell, where)
                for name, cell in raw.items()
                if name not in VERDICT_COLUMNS
            }
            row["claims_ok"] = int(raw["claims_ok"])
            row["claims_failed"] = _notes(raw["claims_failed"])
            if k == 3:
                row["claims_unsound"] = _notes(raw["claims_unsound"])
                stray = set(row["claims_unsound"]) - set(row["claims_failed"])
                if stray:
                    raise ValueError(
                        f"{where}: claims_unsound is not a "
                        f"subset of claims_failed ({sorted(stray)} did not fail)"
                    )
            else:
                row["claims_unsound"] = None
            rows.append(row)
    return rows


def as_read(row: dict) -> dict:
    """A row `main` just built, as `read_sweep` would give it back from the CSV. Day 83.

    Only the two note columns change: they become lists, `""` the empty one. The rest
    of the row is already the type `_typed` reads it as, because it is the value that
    gets written. A copy, because `main` writes the CSV from the row it built.
    """
    return {
        **row,
        "claims_failed": _notes(row["claims_failed"]),
        "claims_unsound": _notes(row["claims_unsound"]),
    }


#: Day 84: what a row is, read off its two note columns, in the order a reader acts on
#: them. `rerun` and `?` are listed again under the table, so the table says which
#: rows can be compared before anyone compares them.
MARKS = ("clean", "lost", "rerun", "?")


def row_mark(row: dict) -> str:
    """What one row is: a result to compare, or a run to do again. Day 84.

    `clean` held every claim. `lost` failed some and measured every failure, so its
    numbers are a result that says no. `rerun` could not measure at least one claim,
    so its numbers are not a comparison at all. `?` is a Day 76 row, whose file did
    not record which failures were unmeasurable, with failures to ask about; a Day 76
    row with none is `clean`, because no failure means no unsound one.

    A string in either note column is refused as `print_table` refuses it: `"a; c"`
    is truthy, so it would read as a rerun, and its notes would list as letters.
    """
    failed, unsound = row["claims_failed"], row["claims_unsound"]
    if isinstance(failed, str) or isinstance(unsound, str):
        raise TypeError(
            f"row {row['load']!r}: a note column is the string the CSV holds; "
            "pass the row through as_read (or read it with read_sweep) first"
        )
    if not failed:
        return "clean"
    if unsound is None:
        return "?"
    return "rerun" if unsound else "lost"


def print_table(rows: list[dict]) -> None:
    """The sweep's table, from rows in the shape `read_sweep` returns.

    Day 83: one shape, so a live run (through `as_read`) and `--table <csv>` print
    the same lines from the same row. `claims_failed` is a list here, and a string is
    refused: `len` on it would count characters and print a wrong total quietly.

    Day 84: a `row` column before `claims` holds `row_mark`, so `9/13` on a row that
    lost and `9/13` on a row that could not measure no longer read the same. Under
    the table, each `rerun` row again with the notes that made it one (its unsound
    notes, not the ones it lost), in table order, which is the order to look at them
    in; then one line for `?` if any row has it. A table of results prints nothing
    under it, so a clean sweep reads as it always did.
    """
    header = (
        f"{'load':>10} {'ITL p50 graphs':>15} {'eager':>8} {'x':>6} "
        f"{'ITL p99 graphs':>15} {'eager':>8} {'x':>6} {'replayed':>9}"
    )
    split = "split_itl_p50_ms" in rows[0]
    if split:
        header += f" {'ITL p50 split':>14} {'vs graphs':>10}"
    # Day 76: held over total, so a row its own gates refused cannot pass for clean.
    header += f" {'row':>6} {'claims':>7}"
    print(header)
    print("-" * len(header))
    marks = []
    for r in rows:
        # Day 84: `row_mark` refuses a string in either note column, which is the
        # Day 83 refusal of a string `claims_failed`, and checks it before `len`.
        marks.append(row_mark(r))
        line = (
            f"{r['load']:>10} {r['graphs_itl_p50_ms']:>14.2f}m {r['eager_itl_p50_ms']:>7.2f}m "
            f"{r['itl_p50_speedup']:>5.2f}x {r['graphs_itl_p99_ms']:>14.2f}m "
            f"{r['eager_itl_p99_ms']:>7.2f}m {r['itl_p99_speedup']:>5.2f}x "
            f"{r['replay_share']:>9.0%}"
        )
        if split:
            line += f" {r['split_itl_p50_ms']:>13.2f}m {r['split_itl_p50_speedup']:>9.2f}x"
        total = r["claims_ok"] + len(r["claims_failed"])
        line += f" {marks[-1]:>6} {r['claims_ok']:>3}/{total:<3}"
        print(line)
    reruns = [r for r, m in zip(rows, marks) if m == "rerun"]
    if reruns or "?" in marks:
        print()
    if reruns:
        print("rerun, not a result: these claims could not be measured")
        for r in reruns:
            print(f"    {r['load']}: {FAILED_SEP.join(r['claims_unsound'])}")
    if "?" in marks:
        print("? written before Day 80: the file did not record which failures "
              "could not be measured")


def read_sweeps(paths: list[Path]) -> list[tuple[Path, list[dict]]]:
    """Every `--table` file parsed, before any of their tables prints. Day 86.

    All of the reading first, on purpose. A typo in the third of five paths would
    otherwise print two tables and then the real message, under them and off the
    screen, and the shell would have been handed output that looks like a partial
    answer. Nothing printed means nothing to mistake for one.

    The same path twice is refused here too. It would print its table twice under one
    heading and `--strict` would name it twice, and neither says anything the path
    said once.

    Every refusal is a sentence on stderr and a non-zero exit, not a traceback: a file
    that is missing, one the parser will not read (a `--coverage` table, a sweep from
    before Day 76), and one with a header and no rows, which has no table. The
    sentence carries the path, because with several files "which one" is the question.
    """
    seen = set()
    for path in paths:
        if path in seen:
            raise SystemExit(f"--table: {path} given twice; each sweep prints once")
        seen.add(path)
    sweeps = []
    for path in paths:
        try:
            rows = read_sweep(path)
        except (OSError, ValueError) as exc:
            raise SystemExit(f"--table: {exc}") from None
        if not rows:
            raise SystemExit(f"--table: {path} has a header and no rows, so no table")
        sweeps.append((path, rows))
    return sweeps


def join_by_load(sweeps) -> list[tuple[str, list[dict | None]]]:
    """Every sweep's rows lined up by `load`, one cell per sweep. Day 87.

    Loads come in the order they first appear, walking the sweeps in the order given.
    Not sorted: `load` is a label, and `"16 rps"` sorts before `"2 rps"` as a string,
    so a sorted join would put the sweep's own order out of order. A sweep that did
    not run a load has `None` in that cell, which `print_join` prints as a gap.

    A load twice in one sweep is a `ValueError` naming the path and the load. The
    cell has room for one row, and keeping either one would hide the other.
    """
    loads: dict[str, list[dict | None]] = {}
    for i, (path, rows) in enumerate(sweeps):
        seen = set()
        for r in rows:
            if r["load"] in seen:
                raise ValueError(f"{path}: load {r['load']!r} appears twice, so it "
                                 "has no one row to join")
            seen.add(r["load"])
            loads.setdefault(r["load"], [None] * len(sweeps))[i] = r
    return list(loads.items())


#: Day 88: the columns `--join` may put in the block, the default first. Three ratios,
#: one per question a booking asks: the median, the tail, and the split read over the
#: graphed arm. A latency in ms is left out on purpose: across cards and days it moves
#: with the card, and the ratio is the number that was measured against its own control.
JOIN_COLUMNS = ("itl_p50_speedup", "itl_p99_speedup", "split_itl_p50_speedup")


def check_join_column(sweeps, column: str) -> None:
    """Refuse a join column some sweep does not have, naming that sweep. Day 88.

    This is what keeps `split_itl_p50_speedup` to bookings where every sweep was a
    split boot. A two-arm sweep has no such column, and printing `-` for it would say
    "this sweep did not run this load", which is not why the cell is empty. Checked
    on each sweep's first row, which `read_sweep` gives the file's header as keys.
    """
    lacking = [str(path) for path, rows in sweeps if column not in rows[0]]
    if lacking:
        raise ValueError(f"--join {column}: not a column of {', '.join(lacking)}, so "
                         "the join would have a hole that is not a gap")


def _join_cell(row: dict | None, column: str = JOIN_COLUMNS[0]) -> str:
    """`-` for a gap, the mark for a row that is not a result, else its speedup."""
    if row is None:
        return "-"
    mark = row_mark(row)
    return mark if mark in ("rerun", "?") else f"{row[column]:.2f}x"


def print_join(sweeps, joined, column: str = JOIN_COLUMNS[0]) -> None:
    """The block under a booking's tables: each sweep's ITL p50 speedup, by load. Day 87.

    Day 88: `column` is `--join`'s choice from `JOIN_COLUMNS`, and the heading names
    it, so a p50 block and a p99 block pasted next to each other say which is which.

    The columns are `sweep 1`, `sweep 2`, ... in the order given, and the paths are
    listed under the block: a path is too wide for a heading, and two sweeps from two
    days are both called `sweep.csv`. A `rerun` or `?` cell prints its mark, because
    Day 84 already decided those numbers are not a comparison, and a comparison
    table is exactly where they would pass for one. `lost` prints its number.
    """
    print(f"{column}, joined by load:")
    header = f"{'load':>10}" + "".join(f" {f'sweep {i}':>8}" for i in range(1, len(sweeps) + 1))
    print(header)
    print("-" * len(header))
    for load, cells in joined:
        print(f"{load:>10}" + "".join(f" {_join_cell(c, column):>8}" for c in cells))
    for i, (path, _) in enumerate(sweeps, start=1):
        print(f"sweep {i}: {path}")


def join_columns(join: str | list[str] | None) -> list[str]:
    """`--join`'s names as the list of columns to print, in order. Day 89.

    `None` is Day 87's one block, and a bare string is Day 88's one column, so a
    notebook that called `reprint_sweeps(join="itl_p99_speedup")` is unchanged.

    Every name is checked against `JOIN_COLUMNS`, and a name given twice is refused,
    like a path given twice: its block would print twice under one heading and say
    nothing the first one did not. Both refusals are `SystemExit` sentences, raised
    before any file is printed.
    """
    if join is None:
        return [JOIN_COLUMNS[0]]
    names = [join] if isinstance(join, str) else list(join)
    seen: set[str] = set()
    for name in names:
        if name not in JOIN_COLUMNS:
            raise SystemExit(f"--join {name}: not one of {', '.join(JOIN_COLUMNS)}")
        if name in seen:
            raise SystemExit(f"--join: {name} given twice; each column prints once")
        seen.add(name)
    return names


def reprint_sweeps(
    paths: list[Path], strict: bool = False, join: str | list[str] | None = None
) -> dict[Path, list[str]]:
    """`--table`: finished sweeps' tables from their files, with nothing booted.

    Day 83 reprinted one. A card booking produces several, one per day or per card,
    and `nargs="+"` is what makes the five of them one command with one exit code
    instead of five commands whose first failure hides the other four tables.

    Each sweep's table prints under its path, in the order the paths were given, with
    a blank line between them. One path prints no heading: the heading is there to
    tell the tables apart, so Day 83's output for a single file is unchanged, down to
    the line.

    Day 85's `strict` becomes one verdict over all of them. Every table prints first,
    then the exit is 1 if any row in any sweep is a `rerun` or `?`, and the sentence
    names each offending path with its own loads. `lost` is a result and does not trip
    it, in one file or in five.

    Day 87: with more than one sweep, the last block joins them by `load` and puts
    each sweep's `itl_p50_speedup` in its own column (`join_by_load`, `print_join`).
    It prints before `strict` decides, so a failing booking still shows its join.

    Day 88: `join` picks that column from `JOIN_COLUMNS` (`None` is the Day 87 one).
    Naming it with one sweep is refused, because there is no block for it to change,
    and a column some sweep lacks is refused (`check_join_column`). Both before any
    table prints, like the duplicate load.

    Day 89: `join` may be a list (`join_columns`), and each column gets its own block,
    in the order given, with a blank line between blocks. The sweep tables still print
    once, above them all. Every column is checked against every sweep before the
    first table prints, so a third column one sweep lacks is a refusal with nothing on
    stdout, not two blocks and then a sentence.

    Returns each sweep's `row_mark` list, keyed by path, in the order given, so a
    notebook that opens a booking's worth of files does not re-derive the marks.
    """
    sweeps = read_sweeps(paths)
    named = len(sweeps) > 1
    columns = join_columns(join)
    if join is not None and not named:
        raise SystemExit(f"--join {' '.join(columns)}: one sweep prints no join, so "
                         "there is no column to choose; give --table two CSVs or more")
    # Day 87: joined before any table prints, so a load twice in one sweep is a
    # refusal with nothing on stdout, like every other refusal `read_sweeps` makes.
    try:
        if named:
            for column in columns:
                check_join_column(sweeps, column)
        joined = join_by_load(sweeps) if named else None
    except ValueError as exc:
        raise SystemExit(f"--table: {exc}") from None
    marks: dict[Path, list[str]] = {}
    bad: list[str] = []
    for i, (path, rows) in enumerate(sweeps):
        if named:
            if i:
                print()
            print(f"{path}:")
        print_table(rows)
        marks[path] = [row_mark(r) for r in rows]
        loads = [r["load"] for r, m in zip(rows, marks[path]) if m in ("rerun", "?")]
        if loads:
            bad.append(f"{path}: {', '.join(loads)}" if named else ", ".join(loads))
    if named:
        for column in columns:
            print()
            print_join(sweeps, joined, column)
    if strict and bad:
        raise SystemExit(f"--strict: not results (rerun or ?): {'; '.join(bad)}")
    return marks


def reprint(path: Path, strict: bool = False) -> list[str]:
    """One sweep's table, and its marks in table order. Day 83, Day 85's `strict`.

    The one-file case of `reprint_sweeps`, kept because one file is what a reader
    usually has and `marks[path]` is a layer they should not have to unwrap for it.
    """
    return reprint_sweeps([Path(path)], strict=strict)[Path(path)]


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="compare a graphed nanoserve with an eager one")
    target = p.add_argument_group("the two servers")
    target.add_argument("--weights", default=None, help="the checkpoint both arms load")
    target.add_argument(
        "--coverage",
        action="store_true",
        help="skip the servers: how much of a decode loop can replay at all, by workload",
    )
    target.add_argument(
        "--table",
        type=Path,
        default=None,
        nargs="+",
        metavar="CSV",
        help="skip the servers: reprint finished sweeps' tables from their CSVs",
    )
    target.add_argument(
        "--strict",
        action="store_true",
        help="with --table: exit 1 if any row of any sweep is a rerun or ?, after "
        "printing the tables",
    )
    target.add_argument(
        "--join",
        default=None,
        nargs="+",
        choices=JOIN_COLUMNS,
        help="with --table and two CSVs or more: the columns the sweeps are joined on, "
        f"one block each in the order given (default {JOIN_COLUMNS[0]})",
    )
    target.add_argument("--device", default="auto", help="auto | cuda | cpu")
    target.add_argument("--dtype", default="auto", help="auto | bfloat16 | float16 | float32")
    target.add_argument("--block-size", type=int, default=16)
    target.add_argument("--max-batch-size", type=int, default=8, help="concurrent slots")
    target.add_argument("--max-model-len", type=int, default=2048)
    target.add_argument("--num-blocks", type=int, default=None, help="skip KV sizing")
    target.add_argument("--kv-cache-bytes", type=int, default=None)
    # Day 75: the engine's own modes, offered by name. The default was "default",
    # `torch.compile`'s word, which `CompiledDecode` refuses at boot.
    target.add_argument(
        "--compile", default="dynamic", choices=MODES, help="the Day-49 mode, both arms"
    )
    target.add_argument("--no-compile", action="store_true", help="neither arm compiles")
    target.add_argument("--no-warm", action="store_true", help="record lazily, the control")
    target.add_argument("--warm-rows", type=int, default=None)
    target.add_argument("--warm-width", type=int, default=None)
    target.add_argument(
        "--no-compact",
        action="store_true",
        help="leave the running rows where the scheduler put them, the Day-57 engine",
    )
    target.add_argument(
        "--allow-cpu",
        action="store_true",
        help="run without a device, where a replay is a stand-in and no faster",
    )
    target.add_argument(
        "--split-read",
        action="store_true",
        help="a third arm: the graphed server with the split read on, prompts padded "
        "past its merge floor",
    )

    load = p.add_argument_group("the load")
    load.add_argument("--requests", type=int, default=16)
    load.add_argument("--rate", type=float, default=None, help="offered requests/second")
    load.add_argument("--rates", default=None, help="sweep, e.g. 1,2,4,8")
    load.add_argument(
        "--arrivals", default="poisson", choices=("poisson", "fixed", "burst")
    )
    load.add_argument("--prompt", default=DEFAULT_PROMPT)
    load.add_argument("--max-tokens", type=int, default=128)
    load.add_argument("--seed", type=int, default=0)
    load.add_argument("--timeout", type=float, default=600.0)
    load.add_argument("--min-samples", type=int, default=20, help="frame gaps a p99 needs")
    load.add_argument("--tolerance", type=float, default=0.10, help="slack on the p99 gate")
    load.add_argument("--csv", default=None, help="write the table here")
    load.add_argument(
        "--sanity",
        action="store_true",
        help="fail if the arms disagree, or the comparison does not support itself",
    )
    return p


def main() -> None:
    parser = make_parser()
    args = parser.parse_args()

    if args.strict and args.table is None:
        parser.error("--strict checks the sweeps' marks, so it needs --table <csv> ...")
    if args.join is not None and args.table is None:
        parser.error("--join chooses the column of --table's join, so it needs "
                     "--table <csv> <csv> ...")
    if args.table is not None:
        reprint_sweeps(args.table, strict=args.strict, join=args.join)
        return
    if args.coverage:
        rows = run_coverage(args)
        if args.csv:
            write_csv(args.csv, rows)
        return
    if args.weights is None:
        raise SystemExit("pass --weights (both arms load the same checkpoint), or --coverage")
    if args.rates is None and args.rate is None and args.arrivals != "burst":
        raise SystemExit("pass --rate, --rates, or --arrivals burst")
    if args.device == "cpu" and not args.allow_cpu:
        raise SystemExit(
            "on CPU there is no torch.cuda.graph, so the recorded arm is a forward "
            "plus a copy and is slower by exactly that copy. Pass --allow-cpu to run "
            "it anyway, for the harness rather than for the number."
        )
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise SystemExit("no CUDA device here; pass --allow-cpu to exercise the harness")

    loads: list[tuple[str, float | None]]
    if args.rates:
        loads = [(f"{r} rps", float(r)) for r in args.rates.split(",")]
    else:
        loads = [(f"{args.rate} rps" if args.rate else "burst", args.rate)]

    rows: list[dict] = []
    for label, rate in loads:
        delta = measure(args, label, rate)
        print(f"\n{label}:")
        print(delta.render())
        row = {"load": label, **delta.row()}
        row["replay_share"] = round(delta.graphs.served.replay_share, 4)
        rows.append(row)

        # The claims, reported rather than raised unless --sanity says otherwise, and
        # (Day 76) carried on the row, so the CSV says what the log said.
        graded = grade(claims(delta, args))
        row.update(verdict_columns(graded))
        for note, exc in graded:
            print(f"  ok    {note}" if exc is None else f"  FAIL  {note}:\n        {exc}")
        if args.sanity and row["claims_failed"]:
            raise SystemExit("\nthis comparison does not support its numbers")

    if len(rows) > 1:
        print()
        print_table([as_read(r) for r in rows])
    if args.csv:
        write_csv(args.csv, rows)


if __name__ == "__main__":
    main()
