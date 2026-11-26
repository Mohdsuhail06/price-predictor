"""Tests for multireg.py. Run with: python -m pytest -v"""
import numpy as np
import pandas as pd
import pytest

from multireg import (
    add_bias_column,
    fit_gradient_descent,
    fit_normal_equation,
    group_rare,
    one_hot,
    predict,
    r2_score,
    split_train_test,
    standardize_apply,
    standardize_fit,
)


def test_one_hot_drops_the_reference_category():
    fuel = pd.Series(["Gasoline", "Hybrid", "Electric", "Gasoline"])
    table = one_hot(fuel, prefix="fuel", reference="Gasoline")
    # Gasoline is the reference, so it gets no column (dummy variable trap).
    assert list(table.columns) == ["fuel_Electric", "fuel_Hybrid"]
    assert table.loc[0].tolist() == [0, 0]   # Gasoline -> all zeros
    assert table.loc[1].tolist() == [0, 1]   # Hybrid
    assert table.loc[2].tolist() == [1, 0]   # Electric


def test_group_rare_keeps_top_values():
    makes = pd.Series(["Kia"] * 3 + ["BMW"] * 2 + ["Lada"])
    grouped = group_rare(makes, keep=2)
    assert grouped.tolist() == ["Kia"] * 3 + ["BMW"] * 2 + ["Other"]


def test_standardize_uses_training_numbers_only():
    train = np.array([[0.0], [10.0]])          # mean 5, std 5
    test = np.array([[20.0]])
    mean, std = standardize_fit(train)
    assert mean[0] == pytest.approx(5.0)
    assert std[0] == pytest.approx(5.0)
    assert standardize_apply(train, mean, std)[:, 0] == pytest.approx([-1.0, 1.0])
    assert standardize_apply(test, mean, std)[0, 0] == pytest.approx(3.0)  # (20-5)/5


def test_add_bias_column():
    x = np.array([[2.0, 3.0], [4.0, 5.0]])
    assert add_bias_column(x).tolist() == [[1.0, 2.0, 3.0], [1.0, 4.0, 5.0]]


def test_normal_equation_finds_known_weights():
    # y = 2*x1 - 3*x2 + 10, exactly. The answer must be b=10, w=[2, -3].
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 10, size=(50, 2))
    y = 2 * x[:, 0] - 3 * x[:, 1] + 10
    weights = fit_normal_equation(x, y)
    assert weights == pytest.approx([10.0, 2.0, -3.0])


def test_gradient_descent_matches_normal_equation():
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 100, size=(300, 3))
    y = x @ np.array([5.0, -2.0, 0.5]) + 7 + rng.normal(0, 3, size=300)
    exact = fit_normal_equation(x, y)
    learned, history = fit_gradient_descent(x, y, learning_rate=0.1, steps=3000)
    assert learned == pytest.approx(exact, rel=1e-3, abs=1e-3)
    assert history[-1] < history[0]


def test_predict_is_x_dot_w_plus_b():
    x = np.array([[2.0, 30_000.0]])
    weights = np.array([20_038.0, -552.0, -0.016])   # [b, w1, w2], chapter 13
    assert predict(x, weights)[0] == pytest.approx(18_454.0)


def test_r2_perfect_is_one():
    y = np.array([1.0, 2.0, 3.0])
    assert r2_score(y, y) == pytest.approx(1.0)


def test_split_is_repeatable_and_disjoint():
    x = np.arange(20.0).reshape(10, 2)
    y = np.arange(10.0)
    a = split_train_test(x, y, test_ratio=0.3, seed=7)
    b = split_train_test(x, y, test_ratio=0.3, seed=7)
    assert np.array_equal(a[0], b[0])
    assert len(a[1]) == 3 and len(a[0]) == 7
    assert set(a[2]).isdisjoint(set(a[3]))
