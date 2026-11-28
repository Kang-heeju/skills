"""일별·지역별 매출 리포트를 CSV로 출력한다.

사용법: python report.py sales.csv > report.csv
"""
from __future__ import annotations

import sys

import pandas as pd


def build(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    df["revenue"] = df["qty"] * df["price"]
    daily = df.groupby(["date", "region"], as_index=False)["revenue"].sum()
    pivot = daily.pivot_table(
        index="date", columns="region", values="revenue", aggfunc="sum"
    ).fillna(0.0)
    pivot["total"] = pivot.sum(axis=1)
    pivot["ma3"] = pivot["total"].rolling(3, min_periods=1).mean().round(2)
    pivot["rank"] = pivot["total"].rank(ascending=False, method="min").astype(int)
    return pivot


if __name__ == "__main__":
    build(sys.argv[1]).to_csv(sys.stdout, float_format="%.2f")
