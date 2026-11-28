"""주문 목록을 고객별로 합산해 JSON 요약을 만든다.

사용법: python pricing.py < orders.json
"""
from __future__ import annotations

import json
import sys

BULK_STEP = 12
POINT_UNIT = 700


def bulk_packs(qty: int) -> int:
    """12개 묶음 수. 반품이면 수량이 음수로 들어온다."""
    return qty // BULK_STEP


def loose_items(qty: int) -> int:
    """묶음에 못 들어간 낱개 수."""
    return qty % BULK_STEP


def points(amount_cents: int) -> int:
    return amount_cents // POINT_UNIT


def to_won(amount: float) -> int:
    return round(amount)


def short_name(name: str, width: int = 6) -> str:
    return name.strip()[:width].ljust(width, ".")


def line_total(qty: int, unit_price: float, discount_rate: float) -> float:
    return round(qty * unit_price * (1 - discount_rate), 2)


def summarize(orders: list[dict]) -> str:
    by_customer: dict[str, dict] = {}
    for o in orders:
        name = o["customer"]
        row = by_customer.setdefault(
            name, {"customer": short_name(name), "qty": 0, "total": 0.0, "tags": []}
        )
        row["qty"] += o["qty"]
        row["total"] += line_total(o["qty"], o["unit_price"], o.get("discount", 0.0))
        for tag in o.get("tags", []):
            if tag not in row["tags"]:
                row["tags"].append(tag)

    rows = []
    for row in by_customer.values():
        rows.append(
            {
                "customer": row["customer"],
                "packs": bulk_packs(row["qty"]),
                "loose": loose_items(row["qty"]),
                "total": row["total"],
                "won": to_won(row["total"]),
                "points": points(to_won(row["total"] * 100)),
                "tags": row["tags"],
            }
        )
    rows = sorted(rows, key=lambda r: r["won"], reverse=True)
    grand = sum(r["total"] for r in rows)
    return json.dumps(
        {
            "rows": rows,
            "count": len(rows),
            "grand_total": grand,
            "avg": grand / len(rows) if rows else None,
        }
    )


if __name__ == "__main__":
    print(summarize(json.load(sys.stdin)))
