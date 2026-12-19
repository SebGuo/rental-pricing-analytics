"""Rebuild operations tables from the aggregate, out-of-fold evaluation."""

import math
import sqlite3
from pathlib import Path

import pandas as pd
from render import render

ROOT = Path(__file__).resolve().parent


def main():
    db = sqlite3.connect(":memory:")
    db.create_function("root", 1, math.sqrt)
    for name in ["segments", "areas", "folds"]:
        pd.read_csv(ROOT / f"data/{name}.csv").to_sql(name, db, index=False)
    db.executescript((ROOT / "sql/review.sql").read_text())
    review = pd.read_sql("SELECT * FROM review", db)
    validation = pd.read_sql((ROOT / "sql/validation.sql").read_text(), db)
    totals = (
        review.groupby(["threshold", "lens"])[["n", "above", "below", "flags"]].sum().reset_index()
    )
    for _, pair in totals.groupby("threshold"):
        assert len(pair) == 2 and pair.iloc[0, 2:].equals(pair.iloc[1, 2:])
    assert set(validation.observations) == set(totals.n)
    for name, frame in [
        ("review", review),
        ("validation", validation),
        ("thresholds", totals[totals.lens == "Product"]),
    ]:
        frame.to_csv(ROOT / f"results/{name}.csv", index=False)
    render()


if __name__ == "__main__":
    main()
