"""Day 87: with more than one sweep, `--table` ends with the sweeps joined by load.

Day 86 printed a booking's sweeps one table under another. Nothing compared them,
and the question a reader has about five sweeps is not five questions: it is whether
`4 rps` moved between the first and the last. Answering it meant scrolling between
tables and lining the rows up by eye.

So after the last table, a block joins every sweep's rows by `load` and puts each
sweep's `itl_p50_speedup` in its own column:

  - **Loads in the order they first appear**, walking the sweeps in the order given.
    Not sorted: `load` is a label, and `"16 rps"` sorts before `"2 rps"` as a string.
  - **A gap is `-`**, where a sweep did not run that load. Not `0.00x`, which is a
    number, and not a missing line, which would shift the columns under it.
  - **A `rerun` or `?` row prints its mark, not its number.** Day 84's rule: those
    numbers are not a comparison, and a comparison table is where they would pass
    for one. `lost` prints its number, because it is a result that says no.
  - **The columns are `sweep 1`, `sweep 2`, ...**, with the paths listed under the
    block. A path is too long for a column heading, and a basename is not unique.
  - **One sweep prints no block.** There is nothing to join, and Day 83's output for
    one file stays the same down to the line.
  - **A load twice in one sweep is refused before anything prints.** The join would
    have to pick one row for the cell, and either choice hides the other.
"""

from __future__ import annotations

import pytest
from test_split_script import _script
from test_sweep_marks import CLEAN, LOST, UNSOUND, _day76, _row
from test_table_sweeps import _csv, _run


@pytest.fixture(scope="module")
def script():
    return _script()


def _at(script, load, speedup, graded=CLEAN):
    row = _row(script, load, graded)
    row["itl_p50_speedup"] = speedup
    return row


HEADING = "itl_p50_speedup, joined by load:"


def _block(out: str) -> list[str]:
    """The lines from the join's heading to the end of stdout."""
    lines = out.splitlines()
    return lines[lines.index(HEADING):]


# --- 1. the join, pure -----------------------------------------------------------------


def test_join_keeps_first_appearance_order_and_leaves_gaps(script):
    a = [_at(script, "2 rps", 1.2), _at(script, "16 rps", 1.5)]
    b = [_at(script, "4 rps", 1.3), _at(script, "2 rps", 1.4)]
    joined = script.join_by_load([("a.csv", a), ("b.csv", b)])
    assert [load for load, _ in joined] == ["2 rps", "16 rps", "4 rps"]
    cells = dict(joined)
    assert cells["2 rps"] == [a[0], b[1]]
    assert cells["16 rps"] == [a[1], None]
    assert cells["4 rps"] == [None, b[0]]


def test_a_load_twice_in_one_sweep_is_refused(script):
    a = [_at(script, "2 rps", 1.2), _at(script, "2 rps", 1.3)]
    with pytest.raises(ValueError, match=r"a\.csv.*2 rps"):
        script.join_by_load([("a.csv", a), ("b.csv", [_at(script, "2 rps", 1.4)])])


# --- 2. the block ----------------------------------------------------------------------


def test_the_block_comes_after_the_last_table(script, tmp_path):
    first = _csv(script, tmp_path, "a", [_at(script, "1 rps", 1.25)])
    second = _csv(script, tmp_path, "b", [_at(script, "1 rps", 1.5)])
    out = _run("--table", str(first), str(second)).stdout
    assert out.index(f"{second}:") < out.index(HEADING)


def test_the_block_lines(script, tmp_path):
    first = _csv(script, tmp_path, "a", [_at(script, "1 rps", 1.25),
                                         _at(script, "2 rps", 1.1)])
    second = _csv(script, tmp_path, "b", [_at(script, "2 rps", 1.5),
                                          _at(script, "4 rps", 0.9, LOST)])
    done = _run("--table", str(first), str(second))
    assert done.returncode == 0, done.stderr
    block = _block(done.stdout)
    header = f"{'load':>10} {'sweep 1':>8} {'sweep 2':>8}"
    assert block == [
        HEADING,
        header,
        "-" * len(header),
        f"{'1 rps':>10} {'1.25x':>8} {'-':>8}",
        f"{'2 rps':>10} {'1.10x':>8} {'1.50x':>8}",
        f"{'4 rps':>10} {'-':>8} {'0.90x':>8}",
        f"sweep 1: {first}",
        f"sweep 2: {second}",
    ]


def test_a_rerun_or_a_question_prints_its_mark_not_its_number(script, tmp_path):
    first = _csv(script, tmp_path, "a", [_at(script, "1 rps", 1.25, UNSOUND)])
    old = _day76(script, "1 rps")
    old["itl_p50_speedup"] = 1.75
    second = _csv(script, tmp_path, "b", [old])
    block = _block(_run("--table", str(first), str(second)).stdout)
    assert block[3] == f"{'1 rps':>10} {'rerun':>8} {'?':>8}"
    assert "1.25x" not in "\n".join(block) and "1.75x" not in "\n".join(block)


def test_one_sweep_prints_no_block(script, tmp_path):
    path = _csv(script, tmp_path, "a", [_at(script, "1 rps", 1.25)])
    assert HEADING not in _run("--table", str(path)).stdout


def test_strict_fails_after_the_block(script, tmp_path):
    first = _csv(script, tmp_path, "a", [_at(script, "1 rps", 1.25)])
    second = _csv(script, tmp_path, "b", [_at(script, "1 rps", 1.5, UNSOUND)])
    done = _run("--table", str(first), str(second), "--strict")
    assert done.returncode == 1
    assert _block(done.stdout)[-1] == f"sweep 2: {second}"
    assert "1 rps" in done.stderr


def test_a_load_twice_is_refused_before_any_table_prints(script, tmp_path):
    first = _csv(script, tmp_path, "a", [_at(script, "1 rps", 1.25),
                                         _at(script, "1 rps", 1.3)])
    second = _csv(script, tmp_path, "b", [_at(script, "1 rps", 1.5)])
    done = _run("--table", str(first), str(second))
    assert done.returncode != 0
    assert done.stdout == ""
    assert str(first) in done.stderr and "1 rps" in done.stderr
