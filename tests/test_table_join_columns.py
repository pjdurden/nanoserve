"""Day 89: `--join` takes more than one column, one block per column.

Day 88 made `--join COLUMN` pick the column a booking's join prints. A reader who
wants the median, the tail and the split read then runs `--table` three times and
gets the five sweep tables three times over. So `--join` takes the columns together:

    --table d74.csv d79.csv --join itl_p50_speedup itl_p99_speedup

  - **One block per column, in the order given**, each under its own heading, with a
    blank line between them. The sweep tables print once, above all the blocks.
  - **One column is Day 88's output, down to the line.** `--join itl_p99_speedup` is
    unchanged, and `reprint_sweeps(join="itl_p99_speedup")` still takes a string.
  - **Every column is checked against every sweep before anything prints.** The third
    column lacking from a sweep is a refusal with nothing on stdout, not two blocks
    and then a traceback.
  - **A column named twice is refused**, like a path given twice: its block would
    print twice and say nothing the first one did not.
"""

from __future__ import annotations

import pytest
from test_split_script import _script
from test_sweep_marks import UNSOUND
from test_table_join_column import _at, _two
from test_table_sweeps import _run


@pytest.fixture(scope="module")
def script():
    return _script()


def _heading(column: str) -> str:
    return f"{column}, joined by load:"


def test_two_columns_print_two_blocks_in_the_order_given(script, tmp_path):
    first, second = _two(script, tmp_path,
                         [_at(script, "1 rps", itl_p50_speedup=1.25, itl_p99_speedup=2.0)],
                         [_at(script, "1 rps", itl_p50_speedup=1.5, itl_p99_speedup=3.0)])
    done = _run("--table", str(first), str(second),
                "--join", "itl_p99_speedup", "itl_p50_speedup")
    assert done.returncode == 0, done.stderr
    lines = done.stdout.splitlines()
    p99, p50 = lines.index(_heading("itl_p99_speedup")), lines.index(_heading("itl_p50_speedup"))
    assert p99 < p50
    assert lines[p99 + 3] == f"{'1 rps':>10} {'2.00x':>8} {'3.00x':>8}"
    assert lines[p50 + 3] == f"{'1 rps':>10} {'1.25x':>8} {'1.50x':>8}"
    assert lines[p50 - 1] == ""
    assert lines[p50 - 2] == f"sweep 2: {second}"


def test_the_sweep_tables_print_once(script, tmp_path):
    first, second = _two(script, tmp_path,
                         [_at(script, "1 rps", itl_p99_speedup=2.0)],
                         [_at(script, "1 rps", itl_p99_speedup=3.0)])
    done = _run("--table", str(first), str(second),
                "--join", "itl_p50_speedup", "itl_p99_speedup")
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines().count(f"{first}:") == 1
    assert done.stdout.splitlines().count(f"{second}:") == 1
    last_table = done.stdout.index(f"{second}:")
    assert last_table < done.stdout.index(_heading("itl_p50_speedup"))


def test_each_block_is_the_one_column_block(script, tmp_path):
    first, second = _two(script, tmp_path,
                         [_at(script, "1 rps", itl_p50_speedup=1.25, itl_p99_speedup=2.0)],
                         [_at(script, "2 rps", itl_p50_speedup=1.5, itl_p99_speedup=3.0)])
    both = _run("--table", str(first), str(second),
                "--join", "itl_p50_speedup", "itl_p99_speedup").stdout
    p50 = _run("--table", str(first), str(second), "--join", "itl_p50_speedup").stdout
    p99 = _run("--table", str(first), str(second), "--join", "itl_p99_speedup").stdout
    p99_block = p99[p99.index(_heading("itl_p99_speedup")):]
    assert both == p50 + "\n" + p99_block


def test_a_column_one_sweep_lacks_is_refused_before_anything_prints(script, tmp_path):
    first, second = _two(script, tmp_path,
                         [_at(script, "1 rps", split=True)],
                         [_at(script, "1 rps", split=False)])
    done = _run("--table", str(first), str(second),
                "--join", "itl_p50_speedup", "split_itl_p50_speedup")
    assert done.returncode != 0
    assert done.stdout == ""
    assert "split_itl_p50_speedup" in done.stderr and str(second) in done.stderr


def test_a_column_named_twice_is_refused(script, tmp_path):
    first, second = _two(script, tmp_path, [_at(script, "1 rps")], [_at(script, "1 rps")])
    done = _run("--table", str(first), str(second),
                "--join", "itl_p99_speedup", "itl_p50_speedup", "itl_p99_speedup")
    assert done.returncode != 0
    assert done.stdout == ""
    assert "itl_p99_speedup given twice" in done.stderr


def test_every_name_is_checked_against_the_list(script, tmp_path):
    first, second = _two(script, tmp_path, [_at(script, "1 rps")], [_at(script, "1 rps")])
    done = _run("--table", str(first), str(second),
                "--join", "itl_p50_speedup", "eager_itl_p50_ms")
    assert done.returncode == 2
    assert done.stdout == ""
    assert "invalid choice" in done.stderr


def test_reprint_sweeps_takes_a_list(script, tmp_path, capsys):
    first, second = _two(script, tmp_path,
                         [_at(script, "1 rps", itl_p99_speedup=2.0)],
                         [_at(script, "1 rps", itl_p99_speedup=3.0)])
    capsys.readouterr()
    script.reprint_sweeps([first, second], join=["itl_p99_speedup", "itl_p50_speedup"])
    out = capsys.readouterr().out
    assert out.index(_heading("itl_p99_speedup")) < out.index(_heading("itl_p50_speedup"))


def test_reprint_sweeps_refuses_a_list_off_the_list(script, tmp_path, capsys):
    first, second = _two(script, tmp_path, [_at(script, "1 rps")], [_at(script, "1 rps")])
    capsys.readouterr()
    with pytest.raises(SystemExit, match="^--join eager_itl_p50_ms: not one of"):
        script.reprint_sweeps([first, second], join=["itl_p50_speedup", "eager_itl_p50_ms"])
    assert capsys.readouterr().out == ""


def test_reprint_sweeps_refuses_a_list_with_a_repeat(script, tmp_path, capsys):
    first, second = _two(script, tmp_path, [_at(script, "1 rps")], [_at(script, "1 rps")])
    capsys.readouterr()
    with pytest.raises(SystemExit, match="given twice"):
        script.reprint_sweeps([first, second], join=["itl_p50_speedup", "itl_p50_speedup"])
    assert capsys.readouterr().out == ""


def test_a_rerun_prints_its_mark_in_every_block(script, tmp_path):
    first, second = _two(script, tmp_path,
                         [_at(script, "1 rps", UNSOUND, itl_p50_speedup=1.9, itl_p99_speedup=2.5)],
                         [_at(script, "1 rps", itl_p50_speedup=1.5, itl_p99_speedup=3.0)])
    done = _run("--table", str(first), str(second),
                "--join", "itl_p50_speedup", "itl_p99_speedup")
    lines = done.stdout.splitlines()
    for column in ("itl_p50_speedup", "itl_p99_speedup"):
        assert lines[lines.index(_heading(column)) + 3].split()[2] == "rerun"
