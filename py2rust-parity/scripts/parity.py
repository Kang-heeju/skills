#!/usr/bin/env python3
"""Run the same inputs through two commands and group the mismatches.

Each command reads one input on stdin and writes its output to stdout.
A command may also append checkpoint lines, {"step": name, "value": any},
to the file named by the PARITY_CHECKPOINTS environment variable.
Standard library only.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

CHECKPOINT_ENV = "PARITY_CHECKPOINTS"
OUTPUT_STEP = "output"
EXIT_STEP = "exit"
INDEX_PATTERN = re.compile(r"\[\d+\]")
MAX_EXAMPLES = 3


@dataclass(frozen=True)
class Tolerance:
    abs_tol: float = 0.0
    rel_tol: float = 0.0

    @property
    def enabled(self) -> bool:
        return self.abs_tol > 0 or self.rel_tol > 0


@dataclass(frozen=True)
class Run:
    exit_code: int
    stdout: bytes
    stderr_tail: str
    checkpoints: tuple[tuple[str, Any], ...]


@dataclass(frozen=True)
class Mismatch:
    input_id: str
    step: str
    field: str
    first_diff: int
    python_len: int
    rust_len: int
    kind: str
    detail: str = ""

    @property
    def group(self) -> tuple[str, str, str]:
        return (self.step, INDEX_PATTERN.sub("[*]", self.field), self.kind)


@dataclass(frozen=True)
class Options:
    py_cmd: str
    rs_cmd: str
    timeout: float
    tolerance: Tolerance
    ignore_format: bool


def load_inputs(source: Path) -> list[tuple[str, bytes]]:
    """Read inputs from a directory (one file each) or a .jsonl file (one line each)."""
    if source.is_dir():
        files = sorted(p for p in source.iterdir() if p.is_file())
        return [(p.name, p.read_bytes()) for p in files]
    if not source.is_file():
        raise FileNotFoundError(f"inputs not found: {source}")
    lines = [ln for ln in source.read_bytes().splitlines() if ln.strip()]
    return [(f"{source.name}:{i + 1}", ln + b"\n") for i, ln in enumerate(lines)]


def read_checkpoints(path: Path) -> tuple[tuple[str, Any], ...]:
    if not path.exists():
        return ()
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return tuple((str(row["step"]), row.get("value")) for row in rows)


def run_command(cmd: str, data: bytes, timeout: float) -> Run:
    """Run one command with the input on stdin and collect output and checkpoints."""
    with tempfile.TemporaryDirectory() as tmp:
        checkpoint_path = Path(tmp) / "checkpoints.jsonl"
        env = {**os.environ, CHECKPOINT_ENV: str(checkpoint_path)}
        try:
            done = subprocess.run(
                cmd, shell=True, input=data, capture_output=True, timeout=timeout, env=env, check=False
            )
        except subprocess.TimeoutExpired:
            return Run(-1, b"", f"timeout after {timeout}s", ())
        tail = done.stderr.decode("utf-8", "replace").strip().splitlines()[-1:]
        try:
            checkpoints = read_checkpoints(checkpoint_path)
        except (ValueError, KeyError, TypeError) as exc:
            return Run(done.returncode, done.stdout, f"bad checkpoint file: {exc}", ())
        return Run(done.returncode, done.stdout, "".join(tail), checkpoints)


def first_diff_index(left: str | bytes, right: str | bytes) -> int:
    for i, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return i
    return min(len(left), len(right))


def size_of(value: Any) -> int:
    return len(value) if isinstance(value, (str, list, dict)) else len(json.dumps(value))


def length_kind(left_len: int, right_len: int) -> str:
    if left_len == right_len:
        return "same_len"
    return "shorter" if right_len < left_len else "longer"


def numbers_equal(left: float, right: float, tol: Tolerance) -> bool:
    if math.isnan(left) or math.isnan(right):
        return math.isnan(left) and math.isnan(right)
    if left == right:
        return math.copysign(1.0, left) == math.copysign(1.0, right)
    if not tol.enabled or math.isinf(left) or math.isinf(right):
        return False
    return math.isclose(left, right, rel_tol=tol.rel_tol, abs_tol=tol.abs_tol)


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def diff_values(left: Any, right: Any, tol: Tolerance, path: str = "$") -> tuple[str, int, int, int, str] | None:
    """Return (field, first_diff, python_len, rust_len, kind) for the first difference."""
    if is_number(left) and is_number(right):
        if isinstance(left, float) or isinstance(right, float):
            same = numbers_equal(float(left), float(right), tol)
        else:
            same = left == right
        return None if same else (path, 0, size_of(left), size_of(right), "value")
    if type(left) is not type(right):
        return (path, 0, size_of(left), size_of(right), "type")
    if isinstance(left, dict):
        return diff_dicts(left, right, tol, path)
    if isinstance(left, list):
        return diff_lists(left, right, tol, path)
    if left == right:
        return None
    if isinstance(left, str):
        return (path, first_diff_index(left, right), len(left), len(right), length_kind(len(left), len(right)))
    return (path, 0, size_of(left), size_of(right), "value")


def diff_dicts(
    left: dict[str, Any], right: dict[str, Any], tol: Tolerance, path: str
) -> tuple[str, int, int, int, str] | None:
    for key, value in left.items():
        if key not in right:
            return (f"{path}.{key}", 0, len(left), len(right), "missing_key")
        found = diff_values(value, right[key], tol, f"{path}.{key}")
        if found:
            return found
    extra = [key for key in right if key not in left]
    if extra:
        return (f"{path}.{extra[0]}", 0, len(left), len(right), "extra_key")
    if list(left) != list(right):
        return (path, first_diff_index(list(left), list(right)), len(left), len(right), "key_order")
    return None


def diff_lists(left: list[Any], right: list[Any], tol: Tolerance, path: str) -> tuple[str, int, int, int, str] | None:
    for i, (a, b) in enumerate(zip(left, right)):
        found = diff_values(a, b, tol, f"{path}[{i}]")
        if found:
            return found
    if len(left) != len(right):
        return (path, min(len(left), len(right)), len(left), len(right), length_kind(len(left), len(right)))
    return None


def parse_json(raw: bytes) -> tuple[bool, Any]:
    try:
        return True, json.loads(raw)
    except ValueError:
        return False, None


def compare_output(input_id: str, py: bytes, rs: bytes, opts: Options) -> Mismatch | None:
    """Compare final stdout: bytes first, then parsed JSON to locate the field."""
    if py == rs:
        return None
    py_ok, py_val = parse_json(py)
    rs_ok, rs_val = parse_json(rs)
    if py_ok and rs_ok:
        found = diff_values(py_val, rs_val, opts.tolerance)
        if found:
            return Mismatch(input_id, OUTPUT_STEP, *found)
        if opts.ignore_format or opts.tolerance.enabled:
            return None
        return Mismatch(input_id, OUTPUT_STEP, "$", first_diff_index(py, rs), len(py), len(rs), "format")
    kind = length_kind(len(py), len(rs)) if py_ok == rs_ok else "type"
    return Mismatch(input_id, OUTPUT_STEP, "$", first_diff_index(py, rs), len(py), len(rs), kind)


def compare_checkpoints(input_id: str, py: Run, rs: Run, tol: Tolerance) -> Mismatch | None:
    for (py_step, py_val), (rs_step, rs_val) in zip(py.checkpoints, rs.checkpoints):
        if py_step != rs_step:
            return Mismatch(input_id, py_step, "$", 0, 0, 0, "step_order", f"rust emitted {rs_step}")
        found = diff_values(py_val, rs_val, tol)
        if found:
            return Mismatch(input_id, py_step, *found)
    if len(py.checkpoints) != len(rs.checkpoints):
        longer = py.checkpoints if len(py.checkpoints) > len(rs.checkpoints) else rs.checkpoints
        step = longer[min(len(py.checkpoints), len(rs.checkpoints))][0]
        return Mismatch(input_id, step, "$", 0, len(py.checkpoints), len(rs.checkpoints), "step_missing")
    return None


def compare_runs(input_id: str, py: Run, rs: Run, opts: Options) -> Mismatch | None:
    """Report the earliest difference: checkpoints in order, then exit code, then stdout."""
    found = compare_checkpoints(input_id, py, rs, opts.tolerance)
    if found:
        return found
    if py.exit_code != rs.exit_code:
        detail = f"python exit {py.exit_code} [{py.stderr_tail}] / rust exit {rs.exit_code} [{rs.stderr_tail}]"
        return Mismatch(input_id, EXIT_STEP, "$", 0, len(py.stdout), len(rs.stdout), "error", detail)
    return compare_output(input_id, py.stdout, rs.stdout, opts)


def check_one(item: tuple[str, bytes], opts: Options) -> Mismatch | None:
    input_id, data = item
    py = run_command(opts.py_cmd, data, opts.timeout)
    rs = run_command(opts.rs_cmd, data, opts.timeout)
    return compare_runs(input_id, py, rs, opts)


def check_determinism(item: tuple[str, bytes], opts: Options) -> Mismatch | None:
    """Run the Python side twice; a difference means nondeterminism is not pinned."""
    input_id, data = item
    first = run_command(opts.py_cmd, data, opts.timeout)
    second = run_command(opts.py_cmd, data, opts.timeout)
    return compare_runs(input_id, first, second, opts)


def load_allowlist(path: Path | None) -> list[dict[str, str]]:
    if path is None:
        return []
    entries = json.loads(path.read_text(encoding="utf-8"))
    for entry in entries:
        if not entry.get("reason"):
            raise ValueError(f"allowlist entry needs a reason: {entry}")
    return entries


def allowed_reason(mismatch: Mismatch, allowlist: list[dict[str, str]]) -> str | None:
    step, field, kind = mismatch.group
    for entry in allowlist:
        keys = {"step": step, "field": field, "kind": kind}
        if all(entry.get(name, value) == value for name, value in keys.items()):
            return entry["reason"]
    return None


def format_groups(title: str, mismatches: list[Mismatch]) -> list[str]:
    if not mismatches:
        return []
    counts = Counter(m.group for m in mismatches)
    lines = [title]
    for group, count in counts.most_common():
        examples = [m.input_id for m in mismatches if m.group == group][:MAX_EXAMPLES]
        step, field, kind = group
        lines.append(f"  {count:>6}  step={step}  field={field}  kind={kind}  e.g. {', '.join(examples)}")
    return lines


def format_summary(total: int, open_items: list[Mismatch], allowed: list[tuple[Mismatch, str]]) -> str:
    matched = total - len(open_items) - len(allowed)
    rate = 100.0 * matched / total if total else 0.0
    lines = [f"inputs {total}  match {matched}  mismatch {len(open_items)}  allowed {len(allowed)}  rate {rate:.2f}%"]
    lines += format_groups("mismatch groups (count, largest first):", open_items)
    lines += format_groups("allowed groups:", [m for m, _ in allowed])
    return "\n".join(lines) + "\n"


def write_records(path: Path, open_items: list[Mismatch], allowed: list[tuple[Mismatch, str]]) -> None:
    rows = [asdict(m) for m in open_items] + [{**asdict(m), "allowed": why} for m, why in allowed]
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--py", required=True, help="shell command for the Python side (the oracle)")
    parser.add_argument("--rs", help="shell command for the Rust side")
    parser.add_argument("--inputs", required=True, type=Path, help="directory of input files, or a .jsonl file")
    parser.add_argument("--out", type=Path, help="write one JSON record per mismatch to this file")
    parser.add_argument("--allow", type=Path, help='JSON list of {"step","field","kind","reason"} to count apart')
    parser.add_argument("--abs-tol", type=float, default=0.0, help="absolute tolerance for floats")
    parser.add_argument("--rel-tol", type=float, default=0.0, help="relative tolerance for floats")
    parser.add_argument("--ignore-format", action="store_true", help="compare parsed JSON, not bytes")
    parser.add_argument("--check-determinism", action="store_true", help="run the Python side twice instead")
    parser.add_argument("--timeout", type=float, default=30.0, help="seconds per run")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 4, help="parallel runs")
    args = parser.parse_args(argv)
    if not args.check_determinism and not args.rs:
        parser.error("--rs is required unless --check-determinism is set")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        inputs = load_inputs(args.inputs)
        allowlist = load_allowlist(args.allow)
    except (OSError, ValueError) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2
    if not inputs:
        sys.stderr.write(f"error: no inputs in {args.inputs}\n")
        return 2
    tolerance = Tolerance(args.abs_tol, args.rel_tol)
    opts = Options(args.py, args.rs or args.py, args.timeout, tolerance, args.ignore_format)
    worker = check_determinism if args.check_determinism else check_one
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        found = [m for m in pool.map(lambda item: worker(item, opts), inputs) if m]
    allowed = [(m, why) for m in found if (why := allowed_reason(m, allowlist))]
    open_items = [m for m in found if allowed_reason(m, allowlist) is None]
    sys.stdout.write(format_summary(len(inputs), open_items, allowed))
    if args.out:
        write_records(args.out, open_items, allowed)
    return 1 if open_items else 0


if __name__ == "__main__":
    sys.exit(main())
