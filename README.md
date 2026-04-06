# Hull Tactical Market Prediction

This is my submission for the [Hull Tactical Market Prediction](https://www.kaggle.com/competitions/hull-tactical-market-prediction) Kaggle competition hosted by Hull Tactical Asset Allocation.

The competition asks you to build a daily position-sizing model for US equities. The scoring metric is a modified Sharpe ratio that penalises strategies with volatility exceeding 120% of the market's — so it's not just about maximising returns, it also cares about how you get there.

---

## What the problem actually is

You're given a dataset of daily market signals (roughly 90 features labelled M*, P*, V*, D*, E*, I*, S*) alongside forward daily returns and the risk-free rate. The goal is to output a daily allocation in [0, 2], where 0 means all cash, 1 means fully invested, and 2 means 2x leveraged.

The catch: the training data has a lot of missing values in the early rows (features were added over time), and financial time series have regime changes, autocorrelation structure, and fat tails that make standard ML cross-validation misleading.

---

## Approach

**Feature engineering**: I took the raw signals and built out lags, rolling z-scores, normalised momentum, Bollinger band positions, variance ratios (for detecting mean reversion vs momentum), and fractional differentiation (which preserves the memory structure in the series while making them more stationary). A handful of cross-feature interactions and regime features round it out.

The feature selection step uses LightGBM importance averaged over three random seeds, then drops highly correlated features. I ended up with around 100–120 features.

**Model**: A stacked ensemble of nine base learners — three LightGBM variants (standard, conservative, DART), two CatBoost variants (standard, conservative), Ridge, heavy Ridge, ElasticNet, and BayesianRidge — with a Ridge meta-learner on top of out-of-fold predictions. The individual models are regularised quite heavily because getting a stable Sharpe on financial data is mostly a regularisation problem.

**Cross-validation**: Purged K-Fold with a 12-day purge gap and ~1.2% embargo period. This removes samples that could leak information across the train/validation boundary, which matters a lot when you have rolling features.

**Position sizing**: Raw model predictions (excess return forecasts) are scaled to the [0, 2] allocation range. The scale factor is optimised against an in-sample Sharpe grid search, with a direction confidence term from an auxiliary LightGBM classifier that shrinks allocations when the model is uncertain.

---

## Results

| Metric | Value |
|---|---|
| Walk-forward Sharpe (10 windows) | ~0.75 |
| Volatility ratio vs market | ~0.34 (well within the 1.2x constraint) |
| Mean CV correlation (5 folds) | ~0.08 |
| Mean allocation | ~0.35 |

The vol ratio being well under 1.2 means we're not eating up potential Sharpe on the volatility penalty. The absolute Sharpe numbers look reasonable for a daily equity strategy.

---

## Files

```
hull_tactical_market_prediction.ipynb   main notebook (EDA → training → results → inference)
train.csv                               training data (~9k rows, 98 columns)
test.csv                                test data for Kaggle inference server
kaggle_evaluation/                      competition evaluation library
requirements.txt                        Python dependencies
```

Model artifacts (`model_artifacts.pkl`) are not committed because they're large and reproducible by running the notebook.

---

## Running it

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab hull_tactical_market_prediction.ipynb
```

Training takes around 5–10 minutes on a modern CPU with all 9 base models and 5 folds.

---

## Notes on the data

The features are anonymous — I don't know what M4 or V13 actually represent. Based on autocorrelation analysis the target shows mild mean reversion at lag 1 (ACF ≈ −0.03), and fairly strong volatility clustering (squared returns ACF ≈ 0.15+), which is why the regime features and variance ratio features are useful.

The early part of the dataset has near-100% missing values for most features (only D* signals are present initially). The SimpleImputer with median strategy handles this reasonably — the model just defaults towards the median-feature-value allocation for those rows.
