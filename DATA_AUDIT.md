# Data audit of version 1

Version 1 reported that a random forest forecasts next month's US industrial production growth with an RMSE of about
0.90 and the right direction in about 63% of months. That result came from a mistake in the evaluation. This page says
what was wrong and what replaces it. How the new data work is in [data/README.md](data/README.md).

## 1. The evaluation months helped to choose the features

Version 1 built 243 features and kept the 40 that a random forest ranked highest **on all 398 months, including the
months used for evaluation**. The backtest then loaded that list. The selection had therefore already seen the answers.

`scripts/reproduce_v1_leak.py` repeats the backtest of version 1 (17 expanding folds of 24 months, same forest
settings) with one change: the 40 features are chosen again inside each fold, from its training months only.

| Forecast | Mean fold RMSE | Direction right |
|---|---|---|
| Forest, features chosen on all months, seed 42 (version 1) | 0.897 | 63.2% |
| Forest, features chosen inside each fold, seed 42 | 0.970 | 52.5% |
| Forest, features chosen on all months, mean of 5 seeds | 0.901 | 62.8% |
| Forest, features chosen inside each fold, mean of 5 seeds | 0.975 | 54.2% |
| Constant: mean of the training months | 0.935 | 58.6% |
| Always up | - | 58.6% |

Without the leak, the forest loses to a constant on both measures, with every one of the five seeds. All numbers are in
`data/description/v1_leak.json`.

Two earlier runs with separate code agree on the conclusion. The first audit found RMSE 0.969 and direction 55.4%
(average of three forests), and a recheck found 0.979 and 57.1%. The clean result depends on the random seed: RMSE goes
from 0.969 to 0.985 in our five runs, direction from 52.5% to 56.4%.

## 2. No simple benchmark

Version 1 compared its models with one simple rule, "next month equals this month", which is weak for such noisy data. On
the 48 months that all models share, forecasting zero growth had RMSE 0.521. The best model, an LSTM, had 0.537 and the
tuned forest 0.603 (first audit).

The headline also came from the backtest, while the neural networks were scored on a single later period. "Random forest
beats deep learning" compared different months.

## 3. Data from the future: revisions

Production figures are revised for years. Version 1 used the figures of March 2026 for every past forecast, although a
forecaster of 2008 could not know them.

In the new development data, growth over one month differs between first and third release by 3.3 annualised points (root
mean square), against a standard deviation of 7.5. The two have opposite signs in 8.8% of months. The third release and
today's figure differ by another 4.1 points.

## 4. An invented target

Version 1 filled gaps in all columns by copying the last value down, and the target was one of the columns. March 2026
production was not yet published, so the last row (February 2026) got its own growth, 0.151, as "next month's growth". The
same step filled missing prices and unemployment for October 2025 without a note.

## 5. Unclear forecast date

Row t used production of month t, which is published in month t + 1. This is not a leak, but the forecast could only be
made in month t + 1, and the README did not say so. The two neural networks also received data one month older than the
tree models.

## 6. Source and terms

All series came from FRED, and copies were published in the repository. FRED's terms restrict storing its content and
using it for machine learning. One series, consumer sentiment, belongs to the University of Michigan. The download script
also contained an API key.

## What replaces it

| Problem | Now |
|---|---|
| Features chosen on evaluation months | Data step selects and scales nothing. Models must do it inside each window |
| Weak benchmarks | Zero, constant and autoregressive benchmarks are in every table |
| Revised data | One vintage per forecast date, from the Philadelphia Fed. A test changes every later number on all 378 development dates, and the features stay identical |
| Filled target | Targets are never filled. A test checks it |
| Unclear date | Forecast on the last day of the month. Every series has its own delay |
| Test period reused | Forecast dates from 2015 are locked in a separate store |
| FRED files and key | Files no longer tracked, script with the key removed. **Both remain in the git history, so the key must be revoked** |

The test period is not perfectly untouched: version 1 was evaluated on 2016-2026, and those results were seen before this
rebuild. The new models were scored there once, on 25 December 2026, after their choice was frozen.
