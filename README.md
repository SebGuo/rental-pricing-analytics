[Sebastian Guo](https://github.com/SebGuo) &nbsp; / &nbsp; **A04** &nbsp; / &nbsp; Predictive analytics &nbsp; / &nbsp; [Case study](https://sebguo.github.io/cases/a04/) · [Portfolio](https://sebguo.github.io/)

# Pricing Strategy & Predictive Analytics

**Barcelona rentals · Nightly price benchmarks and review workload across neighbourhoods**

**[Live dashboard ↗](https://sebguo.github.io/rental-pricing-analytics/)** · [All UPF cases](https://sebguo.github.io/upf-business-analytics/) · [Model card](MODEL_CARD.md) · [Validation](results/validation.csv) · [Review segments](results/review.csv) · [SQL logic](sql/review.sql)

How should a marketplace prioritise unusual asking prices when the team can only review a limited number of listings?

**UPF-BSM · Practical Data Science** · 4,796 priced listings · 1,204 unlabelled listings · 62 training neighbourhoods · Python, XGBoost and SQL

![Barcelona rental pricing and review workload](preview.png)

## Executive summary

**Start with the 50% gap if the team has room for 600 reviews.** This illustrative capacity covers 572 flags. Moving to a 30% gap adds another 800. Sample smaller deviations to see which reviews lead to useful corrections before widening the queue.

| Evidence | Decision | What would change it |
|---|---|---|
| A 30% threshold flags 1,372 listings, or 28.6% of the labelled sample. | Review unusual listings against local comparables. | A confirmed pricing or data-entry issue should drive action. |
| Entire homes for five or more guests with a minimum stay below 28 nights account for 239 of these flags. | Start the high-volume review there. | Reorder the queue if verified error rates or the effort per review differ across groups. |
| Mean log error rises from 0.3871 to 0.4073 when entire neighbourhoods are held out. | Check local comparables in new markets before relying on model estimates. | Independent, recent listings from that market would support a stronger conclusion. |

## Business context and data sources

The UPF-BSM PDS 2026 group project predicted the natural log of a listing’s nightly asking price. The independent implementation uses the same course data and adds geography-aware validation, queue sizing, SQL and an offline dashboard. Prices retain the course data’s dollar notation. No exchange rate has been applied.

A listed price is an offer. Booking conversion, occupancy, realised daily rates, elasticity and profit cannot be inferred here. The model supports review. It does not set an optimal price or establish that a listing is mispriced.

## Model evaluation

| Holdout design | Training log mean | XGBoost | Relative error reduction |
|---|---:|---:|---:|
| Five random folds | 0.8082 | 0.3871 | 52.11% |
| Five folds grouped by neighbourhood | 0.8104 | 0.4073 | 49.74% |

The metric is the unweighted mean of five fold-level root mean squared errors on natural log price. The baseline uses the training fold’s mean log price. All dummies are aligned to training columns. Numeric missing values pass through to XGBoost. Predictors include capacity, room type, geography, minimum nights, parsed bathrooms, amenity flags, host and review signals. Listing IDs and price are excluded from the feature matrix.

The random split scores each listing once while it is held out. The geographic split places each neighbourhood in just one test fold. The latter is a transfer check within Barcelona. Both use a fixed configuration informed by prior coursework and neither estimates future-market accuracy. No labels are available for the 1,204 competition rows.

The June 16 course notebook reports 0.3854 for its tuned model. A later June 22 annotated notebook reports 0.3821 from a parameter search and then encounters an undefined export path. Those are historical cross-validation scores from different implementations. The table above comes from a new run. No leaderboard score is claimed.

## Review policy and workload

Reference = exponential of the held-out prediction. Gap = posted price / reference − 1. Flag when the absolute gap reaches the chosen percentage. Averages of back-transformed references can differ from average asking prices even for a well-calibrated model on the log scale.

| Gap | Above | Below | Total to review |
|---|---:|---:|---:|
| 20% | 1,094 | 1,097 | 2,191 |
| 30% | 764 | 608 | 1,372 |
| 50% | 442 | 130 | 572 |

The product and neighbourhood views describe the same listings. Never add their totals. Days refer to minimum permitted stay. Hotel and shared rooms are pooled. Neighbourhoods with fewer than 80 listings are combined. Pooled groups and cells with fewer than 50 observations stay visible but are excluded from priority rankings. Segment error pools squared residuals and differs slightly from the mean of fold errors.

## Reproduce

Open the downloaded **index.html** directly in a browser. Rebuild the analytical views from aggregate data in a fresh Python 3.12 environment.

~~~sh
python -m pip install -r requirements.txt
python build.py
python -m unittest -v
~~~

For full retraining, place the course files **train.csv**, **test_features.csv** and **sample_submission.csv** in a private folder. The script checks IDs, writes the 1,204 log predictions in submission order and exports row-level exceptions to an ignored local folder. Rebuild the aggregate dashboard afterwards.

~~~sh
python -m pip install -r training-requirements.txt
python train.py /path/to/private/course-folder
python build.py
python -m unittest -v
~~~

The repository contains [fold scores](data/folds.csv), [workload totals](results/thresholds.csv) and [test prediction quantiles](results/test_summary.csv). It omits original listings, IDs and coordinates. Reference tests lock the benchmark counts. Review them if the training library or source data changes.

---

Personal portfolio by Sebastian Guo · MSc in Management, Business Analytics · UPF Barcelona School of Management. The school mark identifies the academic context. This is an independent presentation of the work.
