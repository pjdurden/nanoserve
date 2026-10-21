"""Day 88: `--join` chooses the column the booking's join prints.

Day 87 joined a booking's sweeps by `load` and printed one metric, `itl_p50_speedup`.
The p99 is where graphs earn their keep under load (a replay removes the launch
stalls that make the tail), and a reader comparing days wants it in the same shape.

So `--join COLUMN` picks the column, from a fixed list (`JOIN_COLUMNS`):

  - **`itl_p50_speedup` is the default**, and with it the block is Day 87's, down to
    the line, heading included.
  - **`itl_p99_speedup` and `split_itl_p50_speedup`** are the other two. The block's
    heading names the column, so two blocks pasted side by side cannot be mistaken.
  - **A name not on the list is argparse's refusal.** A typo printing a join of a
    column nobody meant is worse than a usage line.
  - **A column some sweep does not have is refused before anything prints**, with
    the path that lacks it. That is how the split column is kept to bookings where
    every sweep was a split boot: a two-arm sweep has no `split_itl_p50_speedup`,
    and a `-` in its cell would say "did not run this load", which is not the reason.
  - **`--join` needs `--table` and more than one CSV.** With one sweep there is no
    block, and an option that silently does nothing reads as if it did something.
  - **A `rerun` or `?` cell still prints its mark**, whichever column is joined.
"""

from __future__ import annotations

import pytest
from test_split_script import _script
from test_sweep_marks import CLEAN, UNSOUND, _row
from test_table_sweeps import _csv, _run


@pytest.fixture(scope="module")
def script():
    return _script()


def _at(script, load, graded=CLEAN, split=False, **speedups):
    row = _row(script, load, graded, split)
    row.update(speedups)
    return row


def _block(out: str, column: str) -> list[str]:
    lines = out.splitlines()
    return lines[lines.index(f"{column}, joined by load:"):]


def _two(script, tmp_path, a, b):
    return _csv(script, tmp_path, "a", a), _csv(script, tmp_path, "b", b)


def test_the_columns_on_offer(script):
    assert script.JOIN_COLUMNS == ("itl_p50_speedup", "itl_p99_speedup",
                                   "split_itl_p50_speedup")


def test_the_default_is_day_87s_block(script, tmp_path):
    first, second = _two(script, tmp_path,
                         [_at(script, "1 rps", itl_p50_speedup=1.25, itl_p99_speedup=2.0)],
                         [_at(script, "1 rps", itl_p50_speedup=1.5, itl_p99_speedup=3.0)])
    plain = _run("--table", str(first), str(second))
    named = _run("--table", str(first), str(second), "--join", "itl_p50_speedup")
    assert plain.returncode == named.returncode == 0, plain.stderr + named.stderr
    assert plain.stdout == named.stdout
    assert _block(plain.stdout, "itl_p50_speedup")[3] == f"{'1 rps':>10} {'1.25x':>8} {'1.50x':>8}"


def test_the_p99_column(script, tmp_path):
    first, second = _two(script, tmp_path,
                         [_at(script, "1 rps", itl_p50_speedup=1.25, itl_p99_speedup=2.0)],
                         [_at(script, "1 rps", itl_p50_speedup=1.5, itl_p99_speedup=3.25),
                          _at(script, "2 rps", itl_p50_speedup=1.1, itl_p99_speedup=1.75)])
    done = _run("--table", str(first), str(second), "--join", "itl_p99_speedup")
    assert done.returncode == 0, done.stderr
    block = _block(done.stdout, "itl_p99_speedup")
    assert block[3:5] == [f"{'1 rps':>10} {'2.00x':>8} {'3.25x':>8}",
                          f"{'2 rps':>10} {'-':>8} {'1.75x':>8}"]
    assert "itl_p50_speedup, joined by load:" not in done.stdout


def test_the_split_column_when_every_sweep_was_a_split_boot(script, tmp_path):
    first, second = _two(script, tmp_path,
                         [_at(script, "1 rps", split=True, split_itl_p50_speedup=1.2)],
                         [_at(script, "1 rps", split=True, split_itl_p50_speedup=1.4)])
    done = _run("--table", str(first), str(second), "--join", "split_itl_p50_speedup")
    assert done.returncode == 0, done.stderr
    block = _block(done.stdout, "split_itl_p50_speedup")
    assert block[3] == f"{'1 rps':>10} {'1.20x':>8} {'1.40x':>8}"


def test_the_split_column_is_refused_when_a_sweep_was_two_arm(script, tmp_path):
    first, second = _two(script, tmp_path,
                         [_at(script, "1 rps", split=True)],
                         [_at(script, "1 rps", split=False)])
    done = _run("--table", str(first), str(second), "--join", "split_itl_p50_speedup")
    assert done.returncode != 0
    assert done.stdout == ""
    assert str(second) in done.stderr and str(first) not in done.stderr
    assert "split_itl_p50_speedup" in done.stderr


def test_a_column_not_on_the_list_is_a_usage_error(script, tmp_path):
    first, second = _two(script, tmp_path, [_at(script, "1 rps")], [_at(script, "1 rps")])
    done = _run("--table", str(first), str(second), "--join", "eager_itl_p50_ms")
    assert done.returncode == 2
    assert done.stdout == ""
    assert "invalid choice" in done.stderr and "--join" in done.stderr


def test_reprint_sweeps_refuses_a_column_off_the_list(script, tmp_path, capsys):
    first, second = _two(script, tmp_path, [_at(script, "1 rps")], [_at(script, "1 rps")])
    capsys.readouterr()
    with pytest.raises(SystemExit, match="eager_itl_p50_ms"):
        script.reprint_sweeps([first, second], join="eager_itl_p50_ms")
    assert capsys.readouterr().out == ""


def test_join_needs_table(script):
    done = _run("--join", "itl_p99_speedup")
    assert done.returncode == 2
    assert "--join chooses the column" in done.stderr and "--table" in done.stderr


def test_join_needs_more_than_one_sweep(script, tmp_path):
    path = _csv(script, tmp_path, "a", [_at(script, "1 rps")])
    done = _run("--table", str(path), "--join", "itl_p99_speedup")
    assert done.returncode != 0
    assert done.stdout == ""
    assert "one sweep prints no join" in done.stderr


def test_a_rerun_prints_its_mark_in_any_column(script, tmp_path):
    first, second = _two(script, tmp_path,
                         [_at(script, "1 rps", UNSOUND, itl_p99_speedup=2.5)],
                         [_at(script, "1 rps", itl_p99_speedup=3.0)])
    block = _block(_run("--table", str(first), str(second),
                        "--join", "itl_p99_speedup").stdout, "itl_p99_speedup")
    assert block[3] == f"{'1 rps':>10} {'rerun':>8} {'3.00x':>8}"
    assert "2.50x" not in "\n".join(block)


def test_reprint_sweeps_takes_the_column(script, tmp_path, capsys):
    first, second = _two(script, tmp_path,
                         [_at(script, "1 rps", itl_p99_speedup=2.0)],
                         [_at(script, "1 rps", itl_p99_speedup=3.0)])
    script.reprint_sweeps([first, second], join="itl_p99_speedup")
    assert "itl_p99_speedup, joined by load:" in capsys.readouterr().out
