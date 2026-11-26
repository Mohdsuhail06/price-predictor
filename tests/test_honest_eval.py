"""Tests for the lesson 1.3 tools (cross-validation, cleaning, leakage). Run: python -m pytest -v"""
import numpy as np
import pandas as pd
import pytest

from multireg import cross_validate, kfold_indices, model_average_price, remove_placeholder_prices


def test_kfold_every_row_is_tested_exactly_once():
    folds = kfold_indices(n_rows=23, k=5, seed=0)
    assert len(folds) == 5
    tested = np.concatenate([test for _, test in folds])
    assert sorted(tested.tolist()) == list(range(23))          # every row once
    for train, test in folds:
        assert set(train).isdisjoint(set(test))                 # never in both
        assert len(train) + len(test) == 23                     # nothing lost


def test_cross_validate_on_a_perfect_line_scores_one():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 10, size=(40, 2))
    y = 3 * x[:, 0] - x[:, 1] + 5
    scores = cross_validate(x, y, k=4, seed=1)
    assert len(scores) == 4
    assert scores == pytest.approx([1.0] * 4)


def test_remove_placeholder_prices_needs_both_conditions():
    cars = pd.DataFrame({
        "car_age":   [1,    1,     30,   5,    6],
        "price_JOD": [1000, 15000, 1000, 1500, 1000],
    })
    clean, removed = remove_placeholder_prices(cars, max_price=1500, max_age=5)
    # removed: new & cheap (row 0) and the edge case age 5 / price 1500 (row 3)
    assert removed == 2
    assert clean["price_JOD"].tolist() == [15000, 1000, 1000]   # old cheap cars stay


def test_model_average_price_honest_vs_leaky():
    models = pd.Series(["Corolla", "Corolla", "Rare"])
    prices = np.array([10_000.0, 12_000.0, 50_000.0])
    train = np.array([0, 1])                     # "Rare" is only in the test part
    honest = model_average_price(models, prices, train_rows=train)
    leaky = model_average_price(models, prices, train_rows=np.arange(3))
    assert honest.tolist() == [11_000.0, 11_000.0, 11_000.0]   # unseen model -> train average
    assert leaky[2] == 50_000.0                                  # leak: its own price!
