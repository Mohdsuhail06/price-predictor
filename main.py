"""Predict a used car's price in Jordan from age, mileage, fuel, gearbox and make.

Steps:
  1. Load the data.
  2. Split the cars: 80% to learn from (train), 20% kept aside as an exam (test).
  3. Turn every car into numbers: age, km, and one-hot columns for fuel, gearbox, make.
  4. Add the information step by step and watch the test score improve.
  5. Learn the full model three ways (normal equation, gradient descent, scikit-learn)
     and check that they agree.
  6. Print the weights and save the charts in images/.

Run:  python main.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from multireg import (
    fit_gradient_descent, fit_normal_equation, group_rare, mae, one_hot,
    predict, r2_score, rmse, split_train_test,
)

HERE = Path(__file__).parent
IMAGES = HERE / "images"
IMAGES.mkdir(exist_ok=True)


def build_features(df: pd.DataFrame, top_makes: list[str], parts: list[str]) -> pd.DataFrame:
    """Turn the cars into a table of numbers. `parts` says which information to include."""
    columns = [df[["car_age"]]]
    if "km" in parts:
        columns.append(df[["mileage_km"]])
    if "fuel_gear" in parts:
        columns.append(one_hot(df["fuel_type"], "fuel", reference="Gasoline"))
        columns.append(one_hot(df["transmission"], "gear", reference="Automatic"))
    if "make" in parts:
        make = df["make"].where(df["make"].isin(top_makes), "Other")
        columns.append(one_hot(make, "make", reference="Hyundai"))
    return pd.concat(columns, axis=1).astype(float)


def main() -> None:
    # 1. Load
    df = pd.read_csv(HERE / "data" / "cars.csv")
    y = df["price_JOD"].to_numpy(dtype=float)
    print(f"Cars: {len(df):,}")

    # 2. Split (the same rows for every model, so the comparison is fair)
    rows = np.arange(len(df))
    train_rows, test_rows, _, _ = split_train_test(rows, rows, test_ratio=0.2, seed=42)
    y_train, y_test = y[train_rows], y[test_rows]
    print(f"Train: {len(train_rows):,} cars | Test: {len(test_rows):,} cars\n")

    # The 10 most common makes, counted on the TRAINING cars only (the test is a secret).
    top_makes = group_rare(df["make"].iloc[train_rows], keep=10)
    top_makes = sorted(set(top_makes) - {"Other"})

    # 4. Add information step by step
    steps = [
        ("age only", ["age"]),
        ("+ km", ["age", "km"]),
        ("+ fuel & gearbox", ["age", "km", "fuel_gear"]),
        ("+ make", ["age", "km", "fuel_gear", "make"]),
    ]
    baseline = np.full_like(y_test, y_train.mean())
    print(f"{'information':<20}{'columns':>8}{'MAE (JOD)':>12}{'RMSE (JOD)':>12}{'R^2':>8}")
    print(f"{'baseline (average)':<20}{0:>8}{mae(y_test, baseline):>12,.0f}"
          f"{rmse(y_test, baseline):>12,.0f}{r2_score(y_test, baseline):>8.3f}")
    scores = []
    for name, parts in steps:
        table = build_features(df, top_makes, parts)
        x = table.to_numpy()
        weights = fit_normal_equation(x[train_rows], y_train)
        y_pred = predict(x[test_rows], weights)
        r2 = r2_score(y_test, y_pred)
        scores.append((name, r2))
        print(f"{name:<20}{x.shape[1]:>8}{mae(y_test, y_pred):>12,.0f}"
              f"{rmse(y_test, y_pred):>12,.0f}{r2:>8.3f}")

    # 5. Full model, three ways
    table = build_features(df, top_makes, steps[-1][1])
    names = list(table.columns)
    x = table.to_numpy()
    x_train, x_test = x[train_rows], x[test_rows]
    w_ne = fit_normal_equation(x_train, y_train)
    w_gd, history = fit_gradient_descent(x_train, y_train, learning_rate=0.1, steps=2000)
    sk = LinearRegression().fit(x_train, y_train)
    w_sk = np.concatenate([[sk.intercept_], sk.coef_])
    print("\nSame answer three ways? Biggest difference between the predictions (JOD):")
    print(f"  normal equation vs gradient descent: "
          f"{np.max(np.abs(predict(x_test, w_ne) - predict(x_test, w_gd))):.4f}")
    print(f"  normal equation vs scikit-learn    : "
          f"{np.max(np.abs(predict(x_test, w_ne) - predict(x_test, w_sk))):.4f}")

    # 6. The weights (reference car: Hyundai, Gasoline, Automatic)
    print(f"\nWeights (start b = {w_ne[0]:,.0f} JOD for a new Hyundai, gasoline, automatic):")
    for name, w in zip(names, w_ne[1:]):
        unit = " per year" if name == "car_age" else " per km" if name == "mileage_km" else ""
        print(f"  {name:<24}{w:>12,.3f}{unit}")

    # Example: the car from chapter 13 (2 years, 30,000 km), as a Toyota hybrid
    example = pd.DataFrame([{"car_age": 2, "mileage_km": 30_000, "fuel_type": "Hybrid",
                             "transmission": "Automatic", "make": "Toyota"}])
    ex = build_features(pd.concat([df.drop(columns="price_JOD"), example], ignore_index=True),
                        top_makes, steps[-1][1]).to_numpy()[-1:]
    print(f"\nExample: Toyota hybrid, 2 years, 30,000 km -> {predict(ex, w_ne)[0]:,.0f} JOD")

    # ---------- charts ----------
    # a. Test score as information is added
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar([n for n, _ in scores], [r for _, r in scores], color="#0E7A6B")
    for i, (_, r) in enumerate(scores):
        ax.text(i, r + 0.005, f"{r:.3f}", ha="center")
    ax.set(ylabel="R^2 on test cars", title="More information, better predictions")
    fig.tight_layout()
    fig.savefig(IMAGES / "r2_steps.png", dpi=120)

    # b. Category weights: how much each make / fuel / gearbox adds or removes
    cats = [(n, w) for n, w in zip(names, w_ne[1:]) if n not in ("car_age", "mileage_km")]
    cats.sort(key=lambda t: t[1])
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh([n for n, _ in cats], [w for _, w in cats],
            color=["#B5432F" if w < 0 else "#0E7A6B" for _, w in cats])
    ax.axvline(0, color="black", lw=0.8)
    ax.set(xlabel="JOD compared with Hyundai / Gasoline / Automatic",
           title="What each category adds to the price (same age and km)")
    fig.tight_layout()
    fig.savefig(IMAGES / "category_weights.png", dpi=120)

    # c. Predicted vs real price
    y_pred = predict(x_test, w_ne)
    lim = np.percentile(y_test, 99)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_test, y_pred, s=8, alpha=0.25)
    ax.plot([0, lim], [0, lim], color="crimson", label="perfect prediction")
    ax.set(xlim=(0, lim), ylim=(-5000, lim), xlabel="real price (JOD)",
           ylabel="predicted price (JOD)", title="Test cars: predicted vs real")
    ax.legend()
    fig.tight_layout()
    fig.savefig(IMAGES / "predicted_vs_real.png", dpi=120)

    # d. Gradient descent learning curve
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(history)
    ax.set(xlabel="step", ylabel="MSE (training)", yscale="log",
           title=f"Gradient descent: {len(w_gd)} weights learned at once")
    fig.tight_layout()
    fig.savefig(IMAGES / "learning_curve.png", dpi=120)
    print(f"\nCharts saved in {IMAGES.name}/")


if __name__ == "__main__":
    main()
