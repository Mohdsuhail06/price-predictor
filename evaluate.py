"""Lesson 1.3: grade the price model honestly.

  1. 5-fold cross-validation written by hand (and checked against scikit-learn).
  2. Remove placeholder prices with a fixed rule, then grade again.
  3. The leakage experiment: "average price of the car's model" computed
     the honest way (training cars only) vs the leaky way (all cars).

Everything that is learned from data (top 10 makes, model averages) is
recomputed inside every round from that round's training cars only.

Run:  python evaluate.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score

from main import build_features
from multireg import (
    cross_validate, fit_normal_equation, group_rare, kfold_indices, mae,
    model_average_price, predict, r2_score, remove_placeholder_prices,
)

HERE = Path(__file__).parent
IMAGES = HERE / "images"
ALL_PARTS = ["age", "km", "fuel_gear", "make"]
K, SEED = 5, 0


def run_cv(df: pd.DataFrame, extra: str = "none") -> tuple[list[float], list[float]]:
    """5-fold CV of the full model. extra = "none", "honest" or "leaky" (model average price).

    Returns R^2 and MAE for every round.
    """
    y = df["price_JOD"].to_numpy(dtype=float)
    r2s, maes = [], []
    for train, test in kfold_indices(len(df), K, SEED):
        # learned from this round's training cars only
        top_makes = sorted(set(group_rare(df["make"].iloc[train], keep=10)) - {"Other"})
        x = build_features(df, top_makes, ALL_PARTS).to_numpy()
        if extra != "none":
            rows_used = train if extra == "honest" else np.arange(len(df))   # leaky = all cars
            avg = model_average_price(df["make"] + " " + df["model"], y, rows_used)
            x = np.column_stack([x, avg])
        weights = fit_normal_equation(x[train], y[train])
        y_pred = predict(x[test], weights)
        r2s.append(r2_score(y[test], y_pred))
        maes.append(mae(y[test], y_pred))
    return r2s, maes


def show(name: str, r2s: list[float], maes: list[float]) -> None:
    print(f"  {name:<34} R^2 = {np.mean(r2s):.3f} +/- {np.std(r2s):.3f}   MAE = {np.mean(maes):,.0f} JOD")


def main() -> None:
    raw = pd.read_csv(HERE / "data" / "cars.csv")

    # 1. Cross-validation by hand
    print(f"1) {K}-fold cross-validation on all {len(raw):,} cars")
    r2_raw, mae_raw = run_cv(raw)
    print("  round scores:", "  ".join(f"{s:.3f}" for s in r2_raw))
    show("average", r2_raw, mae_raw)

    # Same folds, fixed features: does our CV match scikit-learn's?
    top = sorted(set(group_rare(raw["make"], keep=10)) - {"Other"})
    x_all = build_features(raw, top, ALL_PARTS).to_numpy()
    y_all = raw["price_JOD"].to_numpy(dtype=float)
    ours = cross_validate(x_all, y_all, K, SEED)
    theirs = cross_val_score(LinearRegression(), x_all, y_all, scoring="r2",
                             cv=kfold_indices(len(raw), K, SEED))
    print(f"  check vs scikit-learn (same folds): biggest difference = "
          f"{np.max(np.abs(np.array(ours) - theirs)):.6f}\n")

    # 2. Remove placeholder prices (rule fixed in advance: price <= 1,500 AND age <= 5)
    clean, removed = remove_placeholder_prices(raw, max_price=1500, max_age=5)
    print(f"2) Removed {removed} placeholder prices -> {len(clean):,} cars left")
    r2_clean, mae_clean = run_cv(clean)
    print("  round scores:", "  ".join(f"{s:.3f}" for s in r2_clean))
    show("before cleaning", r2_raw, mae_raw)
    show("after cleaning", r2_clean, mae_clean)
    print()

    # 3. Leakage experiment (on the clean data)
    print("3) Adding 'average price of the car's model' as a feature")
    results = {"without it": run_cv(clean, "none"),
               "honest (training cars only)": run_cv(clean, "honest"),
               "LEAKY (all cars, test included)": run_cv(clean, "leaky")}
    for name, (r2s, maes) in results.items():
        show(name, r2s, maes)
    singles = (clean["make"] + " " + clean["model"]).value_counts()
    print(f"  models with only one car: {(singles == 1).sum()} "
          f"-> the leaky 'average' of those is the car's own price")

    # ---------- charts ----------
    fig, ax = plt.subplots(figsize=(8, 4))
    rounds = np.arange(1, K + 1)
    ax.bar(rounds - 0.2, r2_raw, width=0.4, label="before cleaning", color="#9AB0A9")
    ax.bar(rounds + 0.2, r2_clean, width=0.4, label="after cleaning", color="#0E7A6B")
    ax.set(xlabel="cross-validation round", ylabel="R^2 on that round's test cars",
           title="5-fold cross-validation: every round is a different exam")
    ax.legend()
    fig.tight_layout()
    fig.savefig(IMAGES / "cv_rounds.png", dpi=120)

    fig, ax = plt.subplots(figsize=(8, 3.5))
    names = list(results)
    means = [np.mean(results[n][0]) for n in names]
    stds = [np.std(results[n][0]) for n in names]
    ax.barh(names, means, xerr=stds, color=["#9AB0A9", "#0E7A6B", "#B5432F"])
    for i, m in enumerate(means):
        ax.text(m + stds[i] + 0.01, i, f"{m:.3f}", va="center")
    ax.set(xlabel="R^2 (5-fold CV)", xlim=(0, max(means) + 0.12),
           title="Data leakage makes a model look better than it is")
    fig.tight_layout()
    fig.savefig(IMAGES / "leakage.png", dpi=120)
    print("\nCharts saved: images/cv_rounds.png, images/leakage.png")


if __name__ == "__main__":
    main()
