"""Private training path. Never export listing IDs, coordinates or raw listing rows to results/."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import GroupKFold, KFold
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent


def features(frame):
    # All transformations are row-local. Fit the dummy column vocabulary on each training fold only.
    numeric = [
        "latitude",
        "longitude",
        "capacity",
        "bedrooms",
        "beds",
        "minimum_nights",
        "maximum_nights",
        "annual_availability",
        "total_reviews",
        "reviews_last_12m",
        "score_overall",
        "score_cleanliness",
        "score_checkin",
        "score_communication",
        "score_location",
        "score_value",
        "reviews_per_month",
        "host_total_listings",
    ]
    f = frame[numeric].copy()
    f["baths"] = pd.to_numeric(frame.bathrooms.str.extract(r"(\d+\.?\d*)", expand=False))
    f["shared_bath"] = frame.bathrooms.str.contains("shared", case=False, na=False).astype(int)
    for k in ["instant_book", "top_host", "host_verified"]:
        f[k] = frame[k].map({"t": 1, "f": 0})
    for k in ["host_response_rate", "host_acceptance_rate"]:
        f[k] = pd.to_numeric(frame[k].astype(str).str.rstrip("%"), errors="coerce") / 100
    f["people_per_room"] = frame.capacity / frame.bedrooms.clip(lower=1)
    f["beds_per_guest"] = frame.beds / frame.capacity.clip(lower=1)
    f["reviews_missing"] = frame.score_overall.isna().astype(int)
    f["long_stay"] = (frame.minimum_nights >= 28).astype(int)
    amenities = frame.amenities.fillna("").str.lower()
    f["amenity_count"] = amenities.str.count(",") + amenities.ne("").astype(int)
    for term in [
        "pool",
        "elevator",
        "terrace",
        "wifi",
        "air conditioning",
        "kitchen",
        "washer",
        "parking",
        "balcony",
        "heating",
        "dryer",
        "dishwasher",
        "patio",
        "workspace",
        "hot tub",
        "beach",
    ]:
        f[term] = amenities.str.contains(term, regex=False).astype(int)
    return pd.concat([f, pd.get_dummies(frame[["district", "listing_type"]], dtype=int)], axis=1)


def predict(train, y, test):
    left = features(train)
    right = features(test).reindex(columns=left.columns, fill_value=0)
    # Pass arrays to avoid punctuation restrictions on XGBoost feature names.
    reg = XGBRegressor(
        n_estimators=600,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        random_state=42,
        n_jobs=2,
    )
    reg.fit(left.to_numpy(dtype=float), y)
    return reg.predict(right.to_numpy(dtype=float)).astype(float)


def validate(train, y):
    results = []
    forecasts = {}
    for design, split in [
        ("Random listings", KFold(5, shuffle=True, random_state=42).split(train)),
        ("Unseen neighbourhoods", GroupKFold(5).split(train, groups=train.district)),
    ]:
        scores = np.zeros(len(y))
        naive = np.zeros(len(y))
        for fold, (a, b) in enumerate(split, 1):
            if design.startswith("Unseen"):
                assert not set(train.district.iloc[a]).intersection(train.district.iloc[b])
            naive[b] = y[a].mean()
            scores[b] = predict(train.iloc[a], y[a], train.iloc[b])
            for model, pred in [("Log mean", naive), ("XGBoost", scores)]:
                results.append(
                    {
                        "design": design,
                        "model": model,
                        "fold": fold,
                        "rows": len(b),
                        "rmse": root_mean_squared_error(y[b], pred[b]),
                    }
                )
        forecasts[design] = scores
    return pd.DataFrame(results), forecasts["Random listings"]


def main(source, private):
    data = pd.read_csv(source / "train.csv")
    test = pd.read_csv(source / "test_features.csv")
    sample = pd.read_csv(source / "sample_submission.csv")
    assert data.listing_id.is_unique and test.listing_id.is_unique
    assert not set(data.listing_id).intersection(test.listing_id)
    price = data.price.str.replace("[$,]", "", regex=True).astype(float)
    assert price.gt(0).all() and test.listing_id.equals(sample.listing_id)
    y = np.log(price.to_numpy())
    metrics, pred = validate(data, y)
    final = predict(data, y, test)
    assert np.isfinite(final).all() and np.isfinite(pred).all()
    private.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"listing_id": test.listing_id, "log_price": final}).to_csv(
        private / "submission.csv", index=False
    )
    # The denominator of a review flag is the model reference, not the observed price.
    gap = price / np.exp(pred) - 1
    pd.DataFrame(
        {
            "listing_id": data.listing_id,
            "posted": price,
            "reference": np.exp(pred),
            "relative_gap": gap,
        }
    ).to_csv(private / "exceptions.csv", index=False)
    metrics.to_csv(ROOT / "data/folds.csv", index=False, float_format="%.9f")
    group = pd.DataFrame(
        {
            "room": data.listing_type.replace({"Hotel room": "Other", "Shared room": "Other"}),
            "stay": np.where(data.minimum_nights >= 28, "28+ nights", "1–27 nights"),
            "size": pd.cut(data.capacity, [0, 2, 4, 100], labels=["1–2", "3–4", "5+"]).astype(str),
            "area": data.district,
            "posted": price,
            "reference": np.exp(pred),
            "sq": (y - pred) ** 2,
        }
    )
    for t in (20, 30, 50):
        group["high" + str(t)] = (gap >= t / 100).astype(int)
        group["low" + str(t)] = (gap <= -t / 100).astype(int)
    # Non-overlapping segments for filtering. Collapse rare types to avoid thin cross-tabs.
    group.loc[group.room == "Other", ["stay", "size"]] = "All"
    for keys, path in [(["room", "stay", "size"], "segments"), (["area"], "areas")]:
        if keys == ["area"]:
            group.loc[group.groupby("area").area.transform("size") < 80, "area"] = (
                "Other neighbourhoods"
            )
        sums = {key: (key, "sum") for key in group if key.startswith(("high", "low"))}
        g = (
            group.groupby(keys)
            .agg(
                n=("posted", "size"),
                price_sum=("posted", "sum"),
                ref_sum=("reference", "sum"),
                sum_sq=("sq", "sum"),
                **sums,
            )
            .reset_index()
        )
        assert g.n.sum() == len(data)
        g.to_csv(ROOT / f"data/{path}.csv", index=False, float_format="%.9f")
    pd.DataFrame(
        {
            "rows": [len(test)],
            "p10": [np.exp(np.quantile(final, 0.1))],
            "median": [np.exp(np.median(final))],
            "p90": [np.exp(np.quantile(final, 0.9))],
        }
    ).to_csv(ROOT / "results/test_summary.csv", index=False, float_format="%.2f")
    print(metrics.groupby(["design", "model"]).rmse.mean())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--private", type=Path, default=ROOT / "private")
    args = parser.parse_args()
    main(args.source, args.private)
