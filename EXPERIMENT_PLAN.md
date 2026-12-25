# Experiment plan

Written on 25 December 2026, before any model was scored on the new data set. Later changes go in the section "Changes" at the
end, with date and reason. The text above it stays as it is.

**What was already known.** The first audit ran a similar comparison on other data (FRED-MD vintages 1999 to 2014): ridge
beat the autoregression by 5 to 8% at 1 and 3 months, not significantly, and the gain came from recessions. Version 1 of this project was
evaluated on 2016 to 2026. No model of this plan has been scored on a forecast date after 2014.

## Question
In real time, with only the numbers published at the forecast date, do many predictors and machine learning forecast the growth of
US industrial production better than its own past does?

## Target, dates and scores
- Growth over the next h = 1, 3, 6, 12 months, in annualised points, as defined in `data/README.md`. **Headline: h = 3.**
- Actual value: third release (main), latest vintage (robustness).
- Development: forecast dates 1983-07 to 2014-12. **Test: 2015-01 to 2026-11, opened once.**
- Main score: root mean squared error (RMSE), shown as a ratio to the autoregression. Also mean absolute error, and how often the
  direction is right, beside the share of "always up".

## Models
All models are fitted again at every forecast date, on all rows published by then (growing window).

| Name | What it is |
|---|---|
| `zero` | growth of 0 |
| `mean` | average growth in the training rows |
| `ar` | **the benchmark.** Regression on the last 1 to 12 monthly growth rates of production; number of lags by BIC |
| `factor` | the same, with 1 to 6 growth rates and 1 to 4 principal components of all predictors; both numbers by BIC |
| `ridge` | linear, all predictors with 2 lags, squared penalty |
| `enet` | the same with an elastic net penalty (half absolute, half squared) |
| `forest` | random forest: 100 trees, a third of the predictors per split, at least 5 rows per leaf, mean of 3 seeds (300 trees) |
| `boosting` | LightGBM: 200 trees, learning rate 0.03, 7 leaves, at least 20 rows per leaf, 70% of the rows and 50% of the predictors per tree, mean of 3 seeds |
| `combination` | plain average of `mean`, `ar`, `factor`, `ridge`, `enet`, `forest`, `boosting` |

- **Penalties** of `ridge` and `enet` are chosen at every forecast date by cross-validation inside the training rows: 5 blocks in time
  order, and the h rows next to each block are left out, because their targets overlap with it.
- **Tree settings are fixed here** and not tuned. The data have 180 to 600 rows, too few to tune many settings.
- No neural networks, for the same reason.

## Rules for extreme values, the same for all models
Decided now because the test period contains 2020. They use training rows only.
1. A predictor is cut at its training median plus or minus 5 times its interquartile range, in the training rows and in the forecast row. This
   includes the growth rates in `ar` and `factor`.
2. A forecast outside the range of the training targets is set to the nearest end of that range.

## Choice and test
1. All models are scored on the development dates. The **headline model** is the one with the lowest RMSE at h = 3 on the third release, among
   `factor`, `ridge`, `enet`, `forest`, `boosting` and `combination`.
2. The choice, the settings and the checksums of code and data are written to `results/frozen.json` and committed.
3. The test is run once, for all models and horizons.
4. **The one claim that is tested:** the headline model has a lower squared error than `ar` at h = 3 on the test dates. Two-sided
   Diebold-Mariano test with the correction of Harvey, Leybourne and Newbold, level 5%. All other comparisons are descriptions, without a claim.

## Fixed in advance as descriptions
- Results with and without the forecasts whose target period touches March 2020 to June 2021.
- Results in recessions and outside them (NBER), and running sums of the squared error difference.
- Results against the latest vintage, and without the five target months of the 2025 shutdown.
- **The price of hindsight:** the same models at the same dates, but with every number taken from the latest vintage, as most
  published exercises do. It shows how much accuracy revised data seem to add. It needs test vintages, so it is run after the test.

## What we expect
A gain of 0 to 8% at h = 1 and 3, little or none at 6 and 12, and a test period dominated by 2020. If no model beats `ar`, that is the
result, and the README says so.

## Changes
- **25 December 2026, rows of the factor model.** `ar` and `mean` use every row with 12 growth rates. `ridge`, `enet`, `forest` and `boosting` use every
  row with all predictors and their 2 lags. `factor` uses the rows in both groups. Reason: the production files of 1997 and 1998 start later, so the two
  groups differ by a few early rows there, and the first development run stopped at these dates. No score had been computed. This change was committed together with
  the development scores (e35cb36), so the git history alone does not prove that it came first. It was made before the test.
- **Trees of the random forest.** They were lowered from 200 to 100 per seed to save time, before this plan was first committed and before any score.
