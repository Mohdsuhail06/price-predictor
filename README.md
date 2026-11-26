# Price Predictor (Multiple Linear Regression from Scratch)

Predicts the price of a used car in Jordan from **5 pieces of information**: age, mileage, fuel type, gearbox and make.

```
price = b + w1*age + w2*km + (one weight per fuel type) + (gearbox weight) + (one weight per make)
```

Everything is written by hand in NumPy, then checked against `scikit-learn`:

| Idea | Function in `multireg.py` |
|---|---|
| Words to numbers (one-hot, with a reference category) | `one_hot`, `group_rare` |
| Scaling with training numbers only | `standardize_fit`, `standardize_apply` |
| Direct answer: normal equation | `fit_normal_equation` |
| Step by step: gradient descent on all weights at once | `fit_gradient_descent` |
| Prediction `X . w + b` | `predict` |

## How to run

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py          # train, compare, print results, save charts
python evaluate.py      # lesson 1.3: cross-validation, cleaning, leakage experiment
python -m pytest -v     # run the 13 tests
```

## Results

9,689 cars, 80% train / 20% test. The same test cars for every row below.

| information given to the model | columns | MAE (JOD) | RMSE (JOD) | R² |
|---|---|---|---|---|
| baseline (always guess the average) | 0 | 8,776 | 13,318 | 0.00 |
| age only | 1 | 6,961 | 11,983 | 0.19 |
| + mileage | 2 | 6,898 | 11,928 | 0.20 |
| + fuel and gearbox | 8 | 6,726 | 11,521 | 0.25 |
| + make (top 10 + Other) | 18 | **6,295** | **11,043** | **0.31** |

Normal equation, gradient descent and scikit-learn give **the same predictions** (largest difference: 0.0000 JOD).

What the weights say (same age and mileage, compared with a Hyundai, gasoline, automatic):

- every year of age: **−609 JOD**; every 100,000 km: **−1,800 JOD**
- Mercedes **+11,553**, BMW **+9,642**, Toyota **+3,032**, BYD **−6,504**

![R² steps](images/r2_steps.png)
![category weights](images/category_weights.png)
![predicted vs real](images/predicted_vs_real.png)
![learning curve](images/learning_curve.png)

## What I found in the data

The "predicted vs real" chart has a column of cars with a real price near **1,000 JOD** that the model prices at 15,000-20,000.
**442 cars that are 5 years old or newer are listed at about 1,000 JOD** (1000, 999, 1234, 1112...).
These look like placeholder prices, not real ones. 111 of them are BYD.
I first guessed this was why BYD gets a −6,504 weight, but after removing them the BYD weight stays about the same (−6,563), so the guess was wrong.
The real reason: almost every BYD is brand new and half are plug-in hybrids (+5,390), so the make weight has to pull the price down to the real ~13,950 JOD.
`main.py` keeps them on purpose, to show the problem. `evaluate.py` removes them (next section).

## Honest evaluation (`evaluate.py`, lesson 1.3)

One test split can be lucky or unlucky, so the model is graded with **5-fold cross-validation written by hand**
(`kfold_indices`, `cross_validate`). It matches scikit-learn's `cross_val_score` on the same folds (difference 0.000000).
Everything learned from data (top 10 makes, model averages) is recomputed in every round from that round's training cars only.

**1. Cleaning placeholder prices.** Rule fixed before looking at any score: remove a car if `price <= 1,500 AND age <= 5`
(a nearly new car is not sold for 1,000 JOD; an old one can be). 442 cars removed.

| | R² (5-fold CV) | MAE (JOD) |
|---|---|---|
| before cleaning | 0.277 ± 0.026 | 6,667 |
| after cleaning | **0.356 ± 0.022** | **6,318** |

**2. Data leakage experiment.** New feature: the average price of the car's model (e.g. all Toyota Corollas).

| how the average is computed | R² (5-fold CV) | MAE (JOD) |
|---|---|---|
| feature not used | 0.356 ± 0.022 | 6,318 |
| honest: training cars only | **0.537 ± 0.038** | 4,842 |
| leaky: all cars, test included | 0.613 ± 0.030 | 4,463 |

The leaky score is **fake**: 191 models have only one car, so their "average" is the car's own price, the answer itself.
The honest version is the real improvement: knowing the exact model helps a lot.

![cv rounds](images/cv_rounds.png)
![leakage](images/leakage.png)

## Limitations

- Without the model average, R² is about 0.36 after cleaning: condition and extras are still missing.
- The cleaning rule only catches new cars with fake prices; old cars with fake prices are not detectable this way.
- Weights describe **correlation, not cause**: "Manual +548" does not mean changing the gearbox raises the price.
- Small groups give unreliable weights (Mild Hybrid: only 196 cars, weight +10,637).
- A straight-line model can predict negative prices for very old cars.

## Data source

Jordan used-car listings, [Mendeley Data](https://data.mendeley.com/datasets/ddcz486x5t), licensed **CC BY 4.0**.
Columns taken from my [cars-data-cleaning](https://github.com/Mohdsuhail06/cars-data-cleaning) project.
