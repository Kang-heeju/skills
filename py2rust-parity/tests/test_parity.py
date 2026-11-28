"""Tests for scripts/parity.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import parity

NO_TOL = parity.Tolerance()
PY = sys.executable


def script(tmp_path: Path, name: str, body: str) -> str:
    path = tmp_path / name
    path.write_text(body, encoding="utf-8")
    return f'"{PY}" "{path}"'


def inputs_dir(tmp_path: Path, values: list[str]) -> Path:
    folder = tmp_path / "inputs"
    folder.mkdir()
    for i, value in enumerate(values):
        (folder / f"{i:03}.txt").write_text(value, encoding="utf-8")
    return folder


@pytest.mark.unit
@pytest.mark.parametrize(
    ("left", "right", "field", "kind"),
    [
        ({"a": [1, {"b": "xy"}]}, {"a": [1, {"b": "xz"}]}, "$.a[1].b", "same_len"),
        ({"a": "abc"}, {"a": "ab"}, "$.a", "shorter"),
        ([1, 2], [1, 2, 3], "$", "longer"),
        ({"a": 1}, {"a": "1"}, "$.a", "type"),
        ({"a": 1, "b": 2}, {"a": 1}, "$.b", "missing_key"),
        ({"a": 1}, {"a": 1, "c": 2}, "$.c", "extra_key"),
        ({"a": 1, "b": 2}, {"b": 2, "a": 1}, "$", "key_order"),
        ({"a": True}, {"a": 1}, "$.a", "type"),
    ],
)
def test_diff_values_locates_first_difference(left: object, right: object, field: str, kind: str) -> None:
    found = parity.diff_values(left, right, NO_TOL)
    assert found is not None
    assert (found[0], found[4]) == (field, kind)


@pytest.mark.unit
def test_diff_values_equal_returns_none() -> None:
    assert parity.diff_values({"a": [1, 2.5, None, "x"]}, {"a": [1, 2.5, None, "x"]}, NO_TOL) is None


@pytest.mark.unit
def test_float_special_values() -> None:
    nan = float("nan")
    assert parity.diff_values(nan, nan, NO_TOL) is None
    assert parity.diff_values(0.0, -0.0, NO_TOL) is not None
    assert parity.diff_values(float("inf"), 1e308, parity.Tolerance(rel_tol=1.0)) is not None


@pytest.mark.unit
def test_tolerance_applies_to_floats_only() -> None:
    tol = parity.Tolerance(abs_tol=1e-6)
    assert parity.diff_values(1.0, 1.0000001, tol) is None
    assert parity.diff_values(1.0, 1.1, tol) is not None
    assert parity.diff_values(1, 2, parity.Tolerance(abs_tol=5.0)) is not None


@pytest.mark.unit
def test_group_replaces_list_indices() -> None:
    mismatch = parity.Mismatch("x", "normalize", "$.items[3].tags[0]", 0, 1, 1, "same_len")
    assert mismatch.group == ("normalize", "$.items[*].tags[*]", "same_len")


@pytest.mark.unit
def test_allowlist_requires_reason(tmp_path: Path) -> None:
    path = tmp_path / "allow.json"
    path.write_text(json.dumps([{"step": "output", "kind": "format"}]), encoding="utf-8")
    with pytest.raises(ValueError, match="reason"):
        parity.load_allowlist(path)


@pytest.mark.integration
def test_matching_commands_exit_zero(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cmd = script(tmp_path, "same.py", "import sys, json\nprint(json.dumps({'n': int(sys.stdin.read())}))\n")
    code = parity.main(["--py", cmd, "--rs", cmd, "--inputs", str(inputs_dir(tmp_path, ["1", "2"]))])
    assert code == 0
    assert "match 2  mismatch 0" in capsys.readouterr().out


@pytest.mark.integration
def test_mismatches_are_grouped_and_written(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    py = script(tmp_path, "py.py", "import sys, json\nprint(json.dumps({'q': int(sys.stdin.read()) // 2}))\n")
    rs = script(tmp_path, "rs.py", "import sys, json\nprint(json.dumps({'q': int(int(sys.stdin.read()) / 2)}))\n")
    out = tmp_path / "records.jsonl"
    folder = inputs_dir(tmp_path, ["4", "-3", "-5", "7"])
    code = parity.main(["--py", py, "--rs", rs, "--inputs", str(folder), "--out", str(out)])
    assert code == 1
    assert "mismatch 2" in capsys.readouterr().out
    records = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert {r["input_id"] for r in records} == {"001.txt", "002.txt"}
    assert all(r["field"] == "$.q" and r["step"] == "output" for r in records)


@pytest.mark.integration
def test_format_difference_and_ignore_format(tmp_path: Path) -> None:
    py = script(tmp_path, "py.py", "print('{\"a\": 1}')\n")
    rs = script(tmp_path, "rs.py", "print('{\"a\":1}')\n")
    folder = inputs_dir(tmp_path, ["x"])
    assert parity.main(["--py", py, "--rs", rs, "--inputs", str(folder)]) == 1
    assert parity.main(["--py", py, "--rs", rs, "--inputs", str(folder), "--ignore-format"]) == 0


@pytest.mark.integration
def test_checkpoint_reports_first_differing_step(tmp_path: Path) -> None:
    template = (
        "import os, json\n"
        "with open(os.environ['PARITY_CHECKPOINTS'], 'a') as f:\n"
        "    f.write(json.dumps({'step': 'parse', 'value': [1, 2]}) + '\\n')\n"
        "    f.write(json.dumps({'step': 'normalize', 'value': VALUE}) + '\\n')\n"
        "print('done')\n"
    )
    py = script(tmp_path, "py.py", template.replace("VALUE", "'abc'"))
    rs = script(tmp_path, "rs.py", template.replace("VALUE", "'abd'"))
    out = tmp_path / "records.jsonl"
    code = parity.main(["--py", py, "--rs", rs, "--inputs", str(inputs_dir(tmp_path, ["x"])), "--out", str(out)])
    record = json.loads(out.read_text(encoding="utf-8"))
    assert code == 1
    assert (record["step"], record["first_diff"]) == ("normalize", 2)


@pytest.mark.integration
def test_one_side_error_is_a_mismatch(tmp_path: Path) -> None:
    py = script(tmp_path, "py.py", "print('ok')\n")
    rs = script(tmp_path, "rs.py", "import sys\nsys.stderr.write('boom\\n')\nsys.exit(3)\n")
    out = tmp_path / "records.jsonl"
    code = parity.main(["--py", py, "--rs", rs, "--inputs", str(inputs_dir(tmp_path, ["x"])), "--out", str(out)])
    record = json.loads(out.read_text(encoding="utf-8"))
    assert code == 1
    assert record["kind"] == "error"
    assert "boom" in record["detail"]


@pytest.mark.integration
def test_allowlist_counts_apart(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    py = script(tmp_path, "py.py", "print('{\"a\": 1}')\n")
    rs = script(tmp_path, "rs.py", "print('{\"a\":1}')\n")
    allow = tmp_path / "allow.json"
    allow.write_text(json.dumps([{"kind": "format", "reason": "whitespace agreed"}]), encoding="utf-8")
    folder = inputs_dir(tmp_path, ["x"])
    code = parity.main(["--py", py, "--rs", rs, "--inputs", str(folder), "--allow", str(allow)])
    assert code == 0
    assert "allowed 1" in capsys.readouterr().out


@pytest.mark.integration
def test_determinism_check_catches_unpinned_output(tmp_path: Path) -> None:
    py = script(tmp_path, "py.py", "import os\nprint(os.urandom(8).hex())\n")
    folder = inputs_dir(tmp_path, ["x"])
    assert parity.main(["--py", py, "--inputs", str(folder), "--check-determinism"]) == 1


@pytest.mark.integration
def test_jsonl_inputs_and_missing_inputs(tmp_path: Path) -> None:
    cmd = script(tmp_path, "echo.py", "import sys\nsys.stdout.write(sys.stdin.read())\n")
    lines = tmp_path / "in.jsonl"
    lines.write_text('{"a": 1}\n\n{"a": 2}\n', encoding="utf-8")
    assert parity.main(["--py", cmd, "--rs", cmd, "--inputs", str(lines)]) == 0
    assert parity.main(["--py", cmd, "--rs", cmd, "--inputs", str(tmp_path / "nope")]) == 2
