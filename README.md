# Can machine learning forecast US industrial production in real time?

**Question.** Every month a forecaster knows about 30 economic numbers, such as jobs, interest rates and surveys. Do these numbers and machine learning forecast the growth of US industrial production better than its own past growth does?

**Answer.** I could not show it. In the test from 2015 to 2026, the model that I had chosen before had a 3.6% lower error than a simple autoregression at 3 months. That is within chance (p = 0.20). Forecasting "no growth at all" did slightly better than both.

Error (RMSE) of the forecasts for the next 3 months, relative to the autoregression. Below 1 is better:

| Forecast | Development, 1983 to 2014 | **Test, 2015 to 2026** | Test without March 2020 to June 2021 |
|---|---|---|---|
| Autoregression (benchmark) | 1.000 | **1.000** | 1.000 |
| Zero growth | 1.201 | **0.955** | 0.974 |
| Average growth so far | 1.106 | **0.960** | 0.956 |
| Factor model | 0.955 | **0.984** | 0.956 |
| Ridge regression | 0.985 | **0.987** | 0.978 |
| Elastic net | 0.971 | **0.969** | 0.972 |
| Random forest | 0.971 | **0.961** | 0.987 |
| LightGBM | 1.003 | **0.966** | 1.058 |
| **Combination** (average of all except zero growth) | 0.945 | **0.964** | 0.913 |

<sub>373 forecasts in development, 136 in the test, 118 in the last column. The autoregression predicts growth from the last 1 to 12 monthly growth rates of production. The combination was chosen as the headline model on the development period, before the test was opened.</sub>

<img src="results/figures/error_by_model.png" width="720" alt="Error of eight forecasts relative to the autoregression at 3 months. In the test, all lie between 0.95 and 0.99, and zero growth is the best.">

## What "real time" means here

Production figures are revised for years. Most exercises use today's figures for every past date, although nobody had them then. Here, every forecast sees only what had been published by the last day of its month: the old files of the Philadelphia Fed, with their gaps, delays and later corrected values.

HINDSIGHT_TEXT

## How sure is the result?

The combination against the autoregression, at all horizons:

| Months ahead | Development | Test | p-value, test | Test without March 2020 to June 2021 |
|---|---|---|---|---|
| 1 | 0.933 | 0.969 | 0.10 | 0.943 |
| **3 (headline)** | 0.945 | 0.964 | **0.20** | 0.913 |
| 6 | 0.995 | 0.955 | 0.30 | 0.935 |
| 12 | 0.995 | 0.905 | 0.19 | 0.895 |

- **One claim was tested:** a lower squared error at 3 months. It is not confirmed. The other numbers are descriptions.
- **The combination was better at every horizon, but never clearly.** The test has only 136 months, and their 3-month windows overlap.
- **2020 decides the test.** For the 18 forecasts that touch March 2020 to June 2021, the error of the autoregression is 31.2 points. For the others it is 3.7. Six of the 136 months make up 82% of the gain. No model saw the collapse coming.
- **The direction is no better than "always up".** The combination had the right sign in 65% of the test months, "always up" in 64%.
- **Zero growth is no good rule either.** It did well only because production has hardly grown since 2015. From 1983 to 2014 it was 20% worse than the autoregression.

<img src="results/figures/running_gain.png" width="760" alt="Running sum of the squared error difference. In the test, the line is flat until 2020, jumps in spring 2020, and then rises slowly.">

*Most of the gain comes from a few moments: 1991, 2008 and 2020.*

## Limits

- **The test period was not new to me.** Version 1 of this project was evaluated on 2016 to 2026, and I knew those results. The new models were not scored there before the test.
- **One country and one series.** The result says nothing about other countries or about GDP.
- **Few settings were tried.** The tree models have fixed settings, because 180 to 600 months are too few to tune many. There is no neural network, for the same reason.
- **Surveys and interest rates** come from today's files. Their publishers describe no revisions, but I have no old copies to prove it.
- **The plan is mine.** It is in the git history before the scores, but no outside service confirms the order.

## Method

- **Target.** Growth of industrial production over the next 1, 3, 6 and 12 months, in annualised points. The true value is the third published figure.
- **Forecasts.** A new forecast every month. All models are fitted again each time, on all months published by then.
- **Predictors.** 22 series at first, 29 from November 1998: production, capacity, jobs, hours, housing, money, interest rates, prices, consumption and a business survey.
- **Choice.** The [plan](EXPERIMENT_PLAN.md) fixed the models, the rule for the headline model and the statistical test before any score. The choice was frozen with checksums in [results/frozen.json](results/frozen.json) and committed. Then the test was run once.
- **Leak test.** All numbers published after the forecast date are replaced by random ones. No forecast changes.
- **p-value.** Diebold-Mariano test with the small-sample correction of Harvey, Leybourne and Newbold.

The data, their sources and the special cases, such as the government shutdowns, are in [data/README.md](data/README.md).

## What was wrong in version 1

Version 1 said that a random forest forecasts next month's production with the right direction in 63% of the months, and that trees beat neural networks. **Both claims were wrong, and I withdraw them.**

- **The features had seen the answers.** They were selected on all months, including the months used for the evaluation. Selected correctly, the same forest has the right direction in 54% of the months, and a constant forecast has a lower error than the forest (0.935 against 0.975).
- **Trees and neural networks were scored on different months.**
- **The data were today's revised figures,** not those of the time.

Details are in [DATA_AUDIT.md](DATA_AUDIT.md). The old code is under the git tag `pre-upgrade`.

## How to reproduce

You need Python 3.12, but no GPU and no API key.

```bash
git clone https://github.com/Rubens778/us-macro-forecasting
cd us-macro-forecasting
pip install -r requirements.txt
python scripts/analyse.py          # the tables, from the saved forecasts
python scripts/make_figures.py     # the figures
python -m pytest                   # the tests. Those that need the data are skipped
```

To make the forecasts again:

```bash
python scripts/build_dataset.py                       # downloads and checks the data
python scripts/run_experiment.py develop --workers 3  # about 20 minutes on a laptop
```

The step `test` refuses to run a second time. To repeat it, delete `results/test_scores.csv` and `results/test_started.json` in a copy.

The publishers update most files every month. After an update the download no longer matches my checksums, and the script stops. The data files are not in this repository, because the terms of the Philadelphia Fed do not mention sharing them.

## Files

```text
EXPERIMENT_PLAN.md   the plan, written before the scores
DATA_AUDIT.md        what was wrong in version 1
data/                description of the data (not the data)
src/rtdata/          loads the numbers known at each date, and keeps the test period locked
src/forecasting/     models, forecasts and scores
scripts/             download, experiment, tables, figures
results/             every forecast, every score, the frozen choice
tests/               tests, also of the numbers on this page
```
