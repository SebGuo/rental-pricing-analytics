# Barcelona rental price model · Portfolio edition

**Purpose.** Estimate a nightly reference for manual review. This card documents the independent portfolio run, separate from the graded competition entry.

## Which model was used?

XGBoost predicts natural log nightly asking price using 600 trees, depth 5, learning rate 0.05, 80% row and column sampling and a fixed seed of 42. Inputs include location, room type, capacity, stay rules, amenities, host and review indicators. The model omits listing IDs. All features come from PDS 2026.

On 4,796 priced listings the mean five-fold log RMSE was **0.3871** with random folds and **0.4073** with entire neighbourhoods held out. The model was then fit on all labelled rows and produced 1,204 log-price predictions. No official score is inferred for those unlabelled rows.

## What failed to improve performance?

The course comparison gave ridge regression a mean fold error of 0.4572 versus 0.3854 for tuned XGBoost in that notebook. The simpler linear specification did not improve the benchmark. Those historical values were produced by a different pipeline from the portfolio implementation.

## What would improve the analysis?

Run a time-based evaluation on recent listings and revisit unusually high errors by stay policy. For a pre-listing estimate, remove inputs unavailable at the decision date, especially future review signals. Booking outcomes and price changes would be required to test the impact on revenue.
