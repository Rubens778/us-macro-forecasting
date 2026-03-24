# Macroeconomic Nowcasting with Machine Learning and Deep Learning

## Overview

This project develops a robust machine learning pipeline for forecasting short-term macroeconomic dynamics using U.S. monthly data. The primary objective is to predict **industrial production growth**, a key indicator of economic activity, using a combination of classical machine learning models and deep learning architectures.

The work emphasizes **realistic evaluation**, avoiding common pitfalls such as data leakage and random splits, and instead adopts a **time-aware rolling backtesting framework**.

---

## Problem Statement

Forecasting macroeconomic variables is inherently challenging due to:

* high noise levels
* structural breaks (e.g., financial crises, COVID-19)
* limited sample sizes
* complex interdependencies between indicators

This project addresses the following question:

> *To what extent can machine learning models reliably predict short-term economic activity using publicly available macroeconomic indicators?*

---

## Dataset
Features were taken from FRED using an API key.
The dataset is constructed from multiple macroeconomic time series, including:

* CPI (inflation proxy)
* Unemployment rate
* Industrial production index
* Federal funds rate
* Money supply (M2)
* Retail sales
* Housing indicators
* Consumer sentiment
* Treasury yields (2Y, 10Y)

The final dataset spans:

* **Period:** 1993 – 2026
* **Frequency:** Monthly
* **Observations:** ~400
* **Features:** 40+ engineered features

Feature engineering includes:

* lagged variables (1, 3, 6, 12 months)
* percentage changes and differences
* rolling statistics (means, volatility)
* yield spread construction

---

## Methodology

### 1. Data Processing

* Chronological splitting (train / validation / test)
* Missing value imputation (median)
* Feature scaling (standardization)
* Target transformation (for neural models)

---

### 2. Modeling Approaches

#### Classical Models

* Random Forest (baseline + tuned)
* Gradient Boosting

#### Deep Learning

* LSTM (sequence-based model)
* GRU (optimized recurrent model)

Sequence models use a **12-month rolling window** to capture temporal dependencies.

---

### 3. Evaluation Strategy

A key contribution of this project is the use of:

> **Expanding-window rolling backtesting**

This simulates real-world forecasting by training on past data and validating on future periods iteratively.

Metrics used:

* Mean Absolute Error (MAE)
* Root Mean Squared Error (RMSE)
* Directional Accuracy (sign prediction)

---

## Results

### Best Model

**Random Forest (tuned + feature selection)**

* RMSE (mean): ~0.90
* Directional Accuracy: ~63%

### Deep Learning Models

| Model | Observation                                |
| ----- | ------------------------------------------ |
| LSTM  | Unstable, weak validation performance      |
| GRU   | More stable, but still below Random Forest |

---

## Key Insights

* Tree-based models outperform deep learning in **small-to-medium macro datasets**

* Feature engineering significantly improves performance

* Deep learning requires either:

  * more data
  * or simpler input representations

* Economic shocks (e.g., COVID-19) strongly degrade performance across all models

---

## Visualizations

The project includes:

* Time series of target variable
* Rolling backtest performance
* Directional accuracy across folds
* GRU predictions vs actual values
* Residual analysis
* Target distribution

---

## Limitations

* Limited dataset size (~400 observations)
* High noise and regime changes
* No high-frequency (daily/weekly) signals
* Model performance varies across economic regimes

---

## Future Work

* Incorporate high-frequency indicators (nowcasting approach)
* Extend to multi-step forecasting
* Explore Transformer-based architectures
* Apply methodology to emerging markets (e.g., Albania)

---

## Conclusion

This project demonstrates that:

> Carefully designed machine learning pipelines can provide meaningful insights into macroeconomic forecasting, but model selection must align with data constraints.

In this setting, **ensemble tree methods outperform deep learning**, highlighting the importance of matching model complexity to dataset size and structure.

---

## Project Structure

```
macroNowcastingTft/
│
├── data/
│   └── processed/
    └── raw/
│
├── models/
│
├── reports/
│   ├── figures/
│   └── tables/
│
├── src/
│   ├── build_dataset.py
│   ├── feature_engineering.py
│   ├── feature_selection.py
│   ├── rolling_backtest.py
│   ├── train_lstm.py
│   ├── train_gru.py
│   └── generate_report_figures.py
│
└── README.md
```

---

## Author

Bachelor of Computer Science student with a focus on Machine Learning, Data Science, and applied economic modeling.

---

## Final Note

This project prioritizes **realism over inflated performance**, aiming to reflect the true difficulty of macroeconomic prediction rather than optimizing for superficial metrics.
