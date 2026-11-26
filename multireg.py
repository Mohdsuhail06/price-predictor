"""Multiple linear regression (y_hat = X . w + b) written from scratch with NumPy.

Every piece matches a chapter of lesson 1.2 in the book:
  - one_hot / group_rare           -> chapter 16 (words become 0/1 columns)
  - standardize_fit / _apply       -> chapter 15 (scaling)
  - add_bias_column                -> chapter 13 (b becomes one more weight)
  - fit_normal_equation            -> chapter 14 (the direct answer)
  - fit_gradient_descent           -> chapter 7 + 15 (walk downhill, after scaling)
  - predict                        -> chapter 13 (multiply each number by its weight and add)

Weights are always stored as one array: [b, w1, w2, ..., wp].
"""
import numpy as np
import pandas as pd


# ---------- turning the data into numbers ----------

def group_rare(values: pd.Series, keep: int) -> pd.Series:
    """Keep the `keep` most common values, and call everything else "Other"."""
    top = values.value_counts().index[:keep]
    return values.where(values.isin(top), "Other")


def one_hot(values: pd.Series, prefix: str, reference: str) -> pd.DataFrame:
    """One column of 0/1 per category, except the reference category (chapter 16).

    The reference gets no column: a row of all zeros means "the reference".
    Giving it a column too would repeat information (the dummy variable trap).
    """
    table = pd.get_dummies(values, prefix=prefix, dtype=int)
    table = table.drop(columns=f"{prefix}_{reference}")
    return table[sorted(table.columns)]


def standardize_fit(x_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Learn the mean (mu) and spread (sigma) of every column, from TRAINING data only."""
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std[std == 0] = 1.0          # a column that never changes: leave it as it is
    return mean, std


def standardize_apply(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """z = (x - mu) / sigma, using the numbers learned from the training data."""
    return (x - mean) / std


def add_bias_column(x: np.ndarray) -> np.ndarray:
    """Put a column of 1s in front, so b is just the weight of that column."""
    return np.column_stack([np.ones(len(x)), x])


# ---------- learning the weights ----------

def fit_normal_equation(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The direct answer (chapter 14): solve (X^T X) w = X^T y.

    The book writes w = (X^T X)^-1 X^T y. np.linalg.solve gives the same w,
    but without computing the inverse, which is slower and less precise.
    Returns [b, w1, ..., wp].
    """
    xb = add_bias_column(x)
    return np.linalg.solve(xb.T @ xb, xb.T @ y)


def fit_gradient_descent(
    x: np.ndarray, y: np.ndarray, learning_rate: float = 0.1, steps: int = 1000
) -> tuple[np.ndarray, list[float]]:
    """Walk downhill on the MSE, all weights at once (chapters 7 and 15).

    1. Scale every column (mean 0, spread 1), so all directions are the same size.
    2. Repeat: prediction -> error -> slope for every weight -> small step downhill.
    3. Convert the weights back to the original units (age in years, km in km...).
    Returns [b, w1, ..., wp] and the MSE after every step.
    """
    mean, std = standardize_fit(x)
    xb = add_bias_column(standardize_apply(x, mean, std))
    n = len(y)
    weights = np.zeros(xb.shape[1])
    history = []
    for _ in range(steps):
        error = y - xb @ weights
        gradient = -(2 / n) * (xb.T @ error)     # one slope per weight
        weights -= learning_rate * gradient
        history.append(float(np.mean(error ** 2)))

    # Back to original units:  w_j = w_scaled_j / sigma_j,  b = b_scaled - sum(w_scaled_j * mu_j / sigma_j)
    w = weights[1:] / std
    b = weights[0] - np.sum(weights[1:] * mean / std)
    return np.concatenate([[b], w]), history


def predict(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """y_hat = X . w + b  (chapter 13: multiply each number by its weight, add, then add b)."""
    return x @ weights[1:] + weights[0]


# ---------- grading ----------

def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """On average, how many JOD are we off?"""
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Square root of the average squared error, in JOD."""
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """1 = perfect, 0 = no better than always guessing the average."""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return float(1 - ss_res / ss_tot)


def split_train_test(
    x: np.ndarray, y: np.ndarray, test_ratio: float = 0.2, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Shuffle the rows and keep `test_ratio` of them aside as an exam."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(x))
    n_test = int(len(x) * test_ratio)
    test_idx, train_idx = order[:n_test], order[n_test:]
    return x[train_idx], x[test_idx], y[train_idx], y[test_idx]


# ---------- honest evaluation (lesson 1.3) ----------

def kfold_indices(n_rows: int, k: int = 5, seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """Shuffle the rows and cut them into k pieces (chapter 22).

    Returns k pairs (train_rows, test_rows). In round i, piece i is the exam
    and the other k-1 pieces are for training. Every row is tested exactly once.
    """
    rng = np.random.default_rng(seed)
    pieces = np.array_split(rng.permutation(n_rows), k)
    folds = []
    for i in range(k):
        test = pieces[i]
        train = np.concatenate([pieces[j] for j in range(k) if j != i])
        folds.append((train, test))
    return folds


def cross_validate(x: np.ndarray, y: np.ndarray, k: int = 5, seed: int = 0) -> list[float]:
    """K-fold cross-validation with the normal equation. Returns one R^2 per round.

    CV = (1/K) * sum(score_k)  ->  take np.mean of the returned list.
    """
    scores = []
    for train, test in kfold_indices(len(y), k, seed):
        weights = fit_normal_equation(x[train], y[train])
        scores.append(r2_score(y[test], predict(x[test], weights)))
    return scores


def remove_placeholder_prices(
    df: pd.DataFrame, max_price: float = 1500, max_age: float = 5
) -> tuple[pd.DataFrame, int]:
    """Remove cars that are new AND cheap at the same time (chapter 25).

    Rule, written before looking at any score: remove if price <= max_price AND age <= max_age.
    An old car at 1,000 JOD can be real; a nearly new one cannot.
    Returns the clean table and how many cars were removed.
    """
    fake = (df["price_JOD"] <= max_price) & (df["car_age"] <= max_age)
    return df[~fake].reset_index(drop=True), int(fake.sum())


def model_average_price(models: pd.Series, prices: np.ndarray, train_rows: np.ndarray) -> np.ndarray:
    """For every car: the average price of its model, computed from `train_rows` only (chapter 24).

    Honest use: pass the training rows. A model never seen in training gets the
    overall training average. Passing ALL rows (test included) is the leak from
    the book: a model with a single car would then get its own price as a feature.
    """
    train_prices = pd.Series(prices[train_rows], index=models.iloc[train_rows].values)
    per_model = train_prices.groupby(level=0).mean()
    return models.map(per_model).fillna(train_prices.mean()).to_numpy(dtype=float)
