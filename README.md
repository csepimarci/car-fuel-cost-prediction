# What will next year's cars cost to drive?

**Predicting the annual fuel cost of new car models from their spec sheet. Machine learning on 48,656 EPA-tested cars, 1984–2025.**

> **Result:** on a locked test set (model years 2024–2025, 2,542 cars), my two-stage model predicts a car's annual
> fuel cost with an average error of **$85 per car** [95% CI: $75–$96]. XGBoost misses by $129, a Random Forest by
> $119 and a linear model by $270. Cross-validation had predicted $91, so the result held up on unseen data.

![Test results](assets/fp_test.png)

## The problem

Hundreds of new car models come out every year. Before a new car has been lab-tested, can we tell from its spec sheet
(engine, transmission, drive, vehicle class, fuel type, electric motor power…) what it will cost to drive for a year?
The target is the US EPA's **annual fuel cost** (USD per year for 15,000 miles). It works for gasoline, diesel, hybrid
and electric cars on the same scale.

## Approach

- **Split by time, not at random.** The model has to price *future* model years. Training used 1984–2023, and
  2024–2025 was locked away and evaluated **once**. Cross-validation was walk-forward (validate on 2019, 2020, … 2023,
  each time training only on earlier years).
- **Found and removed data leakage.** With every column, XGBoost scored R² = 0.999 ($5 error). That was too good
  to be true. **21 columns** were the target in another unit (MPG, CO₂, EPA scores…), measured in the same lab test.
  Without them, the honest error is $131.
- **A model ladder:** mean → naive median → linear regression → decision tree → XGBoost → Random Forest, all compared
  on the same folds with paired differences.
- **Error analysis drove the final design.** 82% of a new model year are *carry-overs* (same configuration as last
  year). For those, "same car, last year's cost" beat every ML model. So the final model has two stages:
  1. **Known configuration:** last year's measured cost.
  2. **New configuration:** a Random Forest trained on the spec sheet.
- **Honest evaluation:** 95% bootstrap confidence intervals (resampling whole car models), overfitting check
  (train $78 → CV $91 → test $85) and bias check by fuel type, vehicle class and year (all within ±1.1%).

![Carry-overs vs. new configurations](assets/fp_seen_new.png)

## Results on the locked test set (2024–2025)

| Model | Avg. error (MAE) [95% CI] | R² |
|---|---|---|
| **Two-stage model (final)** | **$85 [$75; $96]** | **0.984** |
| Random Forest | $119 [$106; $133] | 0.978 |
| XGBoost | $129 [$114; $144] | 0.978 |
| Naive: same car last year | $153 [$130; $179] | 0.914 |
| Linear regression (log cost) | $270 [$240; $301] | 0.911 |

The full write-up, with EDA, cleaning decisions, tuning, bias analysis and limitations, is in
**[final_presentation.md](final_presentation.md)**.

## Repository contents

| File | What it is |
|---|---|
| [`final_presentation.md`](final_presentation.md) | Full project write-up with charts |
| [`final_presentation.ipynb`](final_presentation.ipynb) | The complete analysis (downloads the data on first run) |
| [`exploration.md`](exploration.md) | First look at the data and early findings |
| [`build_assets.py`](build_assets.py) | Rebuilds every chart in `assets/` |
| `results.json`, `test_predictions.csv` | All reported numbers and the test-set predictions |

## Run it

```bash
python -m pip install -r requirements.txt
jupyter notebook final_presentation.ipynb   # downloads data/vehicles.csv from fueleconomy.gov
python build_assets.py                      # optional: redraw the charts
```

**Tech:** Python, pandas, NumPy, scikit-learn, XGBoost, matplotlib, Jupyter

**Data:** [fueleconomy.gov](https://www.fueleconomy.gov/feg/download.shtml), the official US fuel economy
database (public domain).

---

*Final project of a data science workshop. Author: Márton Csepregi, International Business Economics, ELTE GTK, Budapest.*
