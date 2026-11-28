"""이벤트 로그(JSONL)에서 표본을 뽑아 요약 리포트를 출력한다.

사용법: python logsample.py events.jsonl [-n 5] [--seed 42]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime


def load(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def pick(events: list[dict], n: int, rng: random.Random) -> list[dict]:
    if n >= len(events):
        return list(events)
    return rng.sample(events, n)


def tag_counts(events: list[dict]) -> dict[str, int]:
    seen: set[str] = set()
    for e in events:
        seen.update(e.get("tags", []))
    return {t: sum(1 for e in events if t in e.get("tags", [])) for t in seen}


def build_report(events: list[dict], n: int, rng: random.Random, now: datetime) -> dict:
    sample = pick(events, n, rng)
    durations = [e["duration_ms"] for e in sample]
    return {
        "generated_at": now.strftime("%Y-%m-%d %H:%M:%S"),
        "run_id": f"{int(now.timestamp())}-{rng.randrange(16**6):06x}",
        "total": len(events),
        "sampled": len(sample),
        "ids": [e["id"] for e in sample],
        "mean_ms": sum(durations) / len(durations) if durations else 0,
        "p50_ms": sorted(durations)[len(durations) // 2] if durations else 0,
        "tags": tag_counts(sample),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="이벤트 로그 표본 리포트")
    parser.add_argument("path")
    parser.add_argument("-n", type=int, default=5, help="표본 크기")
    parser.add_argument("--seed", type=int, default=None, help="재현용 시드")
    args = parser.parse_args(argv)

    rng = random.Random(args.seed)
    report = build_report(load(args.path), args.n, rng, datetime.now())
    json.dump(report, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
