"""Small deterministic predictors and metrics for Experiment 5B."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from grouped_splits import inner_training_splits


REGIME_NAMES = ("LOW", "MEDIUM", "HIGH")
RIDGE_ALPHA_GRID = (0.0, 0.01, 0.1, 1.0, 10.0, 100.0)
PREDICTOR_FEATURES: dict[str, tuple[str, ...]] = {
    "context_only": ("context_tokens",),
    "model_context": ("model_id", "context_tokens"),
    "context_over_k": ("context_over_k_bound",),
    "lru_miss_fraction_only": ("prefix_lru_miss_fraction",),
    "pressure_primary": ("prefix_refetch_pressure",),
    "pressure_plus_unique": ("prefix_refetch_pressure", "prefix_unique_demand_over_capacity"),
    "full_causal_linear": (
        "prefix_refetch_pressure",
        "prefix_lru_miss_fraction",
        "prefix_first_touch_fraction",
        "prefix_unique_demand_over_capacity",
        "prefix_cache_occupancy",
        "prefix_evictions_per_demand_block",
        "prefix_reuse_hit_fraction",
        "mean_consecutive_demand_jaccard",
        "p95_consecutive_demand_churn",
        "generated_page_write_fraction",
        "model_id",
        "context_tokens",
    ),
}


def target_regimes(values: Sequence[float]) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    return np.where(array < 0.02, 0, np.where(array < 0.08, 1, 2)).astype(np.int64)


def feature_matrix(rows: Sequence[Mapping[str, Any]], names: Sequence[str], indices: Sequence[int]) -> np.ndarray:
    return np.asarray([[float(rows[int(index)][name]) for name in names] for index in indices], dtype=np.float64)


@dataclass
class RidgeModel:
    alpha: float
    mean: np.ndarray | None = None
    scale: np.ndarray | None = None
    coefficients: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> "RidgeModel":
        self.mean = x.mean(axis=0)
        scale = x.std(axis=0)
        self.scale = np.where(scale > 0, scale, 1.0)
        normalized = (x - self.mean) / self.scale
        design = np.column_stack([np.ones(len(normalized)), normalized])
        penalty = np.eye(design.shape[1], dtype=np.float64) * self.alpha
        penalty[0, 0] = 0.0
        self.coefficients = np.linalg.pinv(design.T @ design + penalty) @ design.T @ y
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.mean is None or self.scale is None or self.coefficients is None:
            raise RuntimeError("ridge model is not fit")
        normalized = (x - self.mean) / self.scale
        return np.column_stack([np.ones(len(normalized)), normalized]) @ self.coefficients

    def metadata(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "mean": [] if self.mean is None else self.mean.tolist(),
            "scale": [] if self.scale is None else self.scale.tolist(),
            "coefficients": [] if self.coefficients is None else self.coefficients.tolist(),
        }


@dataclass
class IsotonicModel:
    cuts: np.ndarray | None = None
    values: np.ndarray | None = None

    def fit(self, x: Sequence[float], y: Sequence[float]) -> "IsotonicModel":
        x_array = np.asarray(x, dtype=np.float64)
        y_array = np.asarray(y, dtype=np.float64)
        unique = np.unique(x_array)
        blocks: list[dict[str, float]] = []
        for value in unique:
            selected = y_array[x_array == value]
            blocks.append({"xmin": float(value), "xmax": float(value), "sum": float(selected.sum()), "count": float(len(selected))})
            while len(blocks) >= 2:
                left = blocks[-2]
                right = blocks[-1]
                if left["sum"] / left["count"] <= right["sum"] / right["count"]:
                    break
                merged = {
                    "xmin": left["xmin"],
                    "xmax": right["xmax"],
                    "sum": left["sum"] + right["sum"],
                    "count": left["count"] + right["count"],
                }
                blocks[-2:] = [merged]
        self.values = np.asarray([block["sum"] / block["count"] for block in blocks], dtype=np.float64)
        self.cuts = np.asarray(
            [(blocks[index]["xmax"] + blocks[index + 1]["xmin"]) / 2 for index in range(len(blocks) - 1)],
            dtype=np.float64,
        )
        return self

    def predict(self, x: Sequence[float]) -> np.ndarray:
        if self.cuts is None or self.values is None:
            raise RuntimeError("isotonic model is not fit")
        indices = np.searchsorted(self.cuts, np.asarray(x, dtype=np.float64), side="right")
        return self.values[indices]

    def metadata(self) -> dict[str, Any]:
        return {
            "cuts": [] if self.cuts is None else self.cuts.tolist(),
            "values": [] if self.values is None else self.values.tolist(),
        }


@dataclass
class ScalarThresholdModel:
    low_threshold: float | None = None
    high_threshold: float | None = None

    def fit(self, x: Sequence[float], labels: Sequence[int]) -> "ScalarThresholdModel":
        x_array = np.asarray(x, dtype=np.float64)
        label_array = np.asarray(labels, dtype=np.int64)
        unique = np.unique(x_array)
        candidates = [-math.inf]
        candidates.extend(float((left + right) / 2) for left, right in zip(unique[:-1], unique[1:]))
        candidates.append(math.inf)
        best: tuple[float, float, float, float] | None = None
        for low in candidates:
            for high in candidates:
                if low > high:
                    continue
                predicted = self._predict_with(x_array, low, high)
                metrics = classification_metrics(label_array, predicted)
                score = (metrics["macro_f1"], metrics["balanced_accuracy"], -_finite_order(low), -_finite_order(high))
                if best is None or score > best:
                    best = score
                    self.low_threshold = float(low)
                    self.high_threshold = float(high)
        if self.low_threshold is None or self.high_threshold is None:
            raise RuntimeError("threshold search failed")
        return self

    @staticmethod
    def _predict_with(x: np.ndarray, low: float, high: float) -> np.ndarray:
        return np.where(x < low, 0, np.where(x < high, 1, 2)).astype(np.int64)

    def predict(self, x: Sequence[float]) -> np.ndarray:
        if self.low_threshold is None or self.high_threshold is None:
            raise RuntimeError("threshold model is not fit")
        return self._predict_with(np.asarray(x, dtype=np.float64), self.low_threshold, self.high_threshold)

    def metadata(self) -> dict[str, Any]:
        return {"low_threshold": self.low_threshold, "high_threshold": self.high_threshold}


def _finite_order(value: float) -> float:
    if value == -math.inf:
        return -1e300
    if value == math.inf:
        return 1e300
    return value


def rankdata(values: Sequence[float]) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    order = np.argsort(array, kind="mergesort")
    ranks = np.empty(len(array), dtype=np.float64)
    cursor = 0
    while cursor < len(array):
        end = cursor + 1
        while end < len(array) and array[order[end]] == array[order[cursor]]:
            end += 1
        ranks[order[cursor:end]] = (cursor + end - 1) / 2 + 1
        cursor = end
    return ranks


def pearson(left: Sequence[float], right: Sequence[float]) -> float:
    x = np.asarray(left, dtype=np.float64)
    y = np.asarray(right, dtype=np.float64)
    if len(x) < 2 or np.all(x == x[0]) or np.all(y == y[0]):
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def spearman(left: Sequence[float], right: Sequence[float]) -> float:
    return pearson(rankdata(left), rankdata(right))


def continuous_metrics(actual: Sequence[float], predicted: Sequence[float]) -> dict[str, float]:
    y = np.asarray(actual, dtype=np.float64)
    p = np.asarray(predicted, dtype=np.float64)
    absolute = np.abs(y - p) * 100
    return {
        "spearman": spearman(y, p),
        "pearson": pearson(y, p),
        "mae_percentage_points": float(absolute.mean()),
        "median_absolute_error_percentage_points": float(np.median(absolute)),
    }


def confusion_matrix(actual: Sequence[int], predicted: Sequence[int]) -> np.ndarray:
    matrix = np.zeros((3, 3), dtype=np.int64)
    for truth, guess in zip(actual, predicted):
        matrix[int(truth), int(guess)] += 1
    return matrix


def classification_metrics(actual: Sequence[int], predicted: Sequence[int]) -> dict[str, float | int]:
    matrix = confusion_matrix(actual, predicted)
    f1_values = []
    recalls = []
    for label in range(3):
        true_positive = int(matrix[label, label])
        false_positive = int(matrix[:, label].sum() - true_positive)
        false_negative = int(matrix[label, :].sum() - true_positive)
        denominator = 2 * true_positive + false_positive + false_negative
        f1_values.append(2 * true_positive / denominator if denominator else 0.0)
        recall_denominator = int(matrix[label, :].sum())
        recalls.append(true_positive / recall_denominator if recall_denominator else 0.0)
    low_count = int(matrix[0, :].sum())
    return {
        "macro_f1": float(np.mean(f1_values)),
        "balanced_accuracy": float(np.mean(recalls)),
        "high_recall": float(recalls[2]),
        "false_high_rate_on_low": float(matrix[0, 2] / low_count) if low_count else math.nan,
        "low_as_low": int(matrix[0, 0]),
        "low_as_medium": int(matrix[0, 1]),
        "low_as_high": int(matrix[0, 2]),
        "medium_as_low": int(matrix[1, 0]),
        "medium_as_medium": int(matrix[1, 1]),
        "medium_as_high": int(matrix[1, 2]),
        "high_as_low": int(matrix[2, 0]),
        "high_as_medium": int(matrix[2, 1]),
        "high_as_high": int(matrix[2, 2]),
    }


def calibration_deciles(actual: Sequence[float], predicted: Sequence[float]) -> list[dict[str, float | int]]:
    y = np.asarray(actual, dtype=np.float64)
    p = np.asarray(predicted, dtype=np.float64)
    order = np.argsort(p, kind="mergesort")
    output = []
    for decile, indices in enumerate(np.array_split(order, min(10, len(order))), start=1):
        if not len(indices):
            continue
        output.append({
            "decile": decile,
            "count": len(indices),
            "mean_predicted": float(p[indices].mean()),
            "mean_observed": float(y[indices].mean()),
            "minimum_predicted": float(p[indices].min()),
            "maximum_predicted": float(p[indices].max()),
        })
    return output


def _select_ridge_alpha(
    rows: Sequence[Mapping[str, Any]],
    y: np.ndarray,
    feature_names: Sequence[str],
    train_indices: Sequence[int],
) -> float:
    inner = inner_training_splits(rows, train_indices)
    if len(inner) < 2:
        return 0.0
    scores = []
    for alpha in RIDGE_ALPHA_GRID:
        errors = []
        for inner_train, validation in inner:
            model = RidgeModel(alpha).fit(feature_matrix(rows, feature_names, inner_train), y[inner_train])
            predicted = model.predict(feature_matrix(rows, feature_names, validation))
            errors.extend(np.abs(y[validation] - predicted).tolist())
        scores.append((float(np.mean(errors)), alpha))
    return min(scores)[1]


def fit_predict_split(
    rows: Sequence[Mapping[str, Any]],
    y: Sequence[float],
    predictor: str,
    train_indices: Sequence[int],
    test_indices: Sequence[int],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    if predictor not in PREDICTOR_FEATURES:
        raise KeyError(predictor)
    y_array = np.asarray(y, dtype=np.float64)
    train = np.asarray(train_indices, dtype=np.int64)
    test = np.asarray(test_indices, dtype=np.int64)
    names = PREDICTOR_FEATURES[predictor]
    if predictor in {"pressure_primary", "lru_miss_fraction_only"}:
        train_x = feature_matrix(rows, names, train)[:, 0]
        test_x = feature_matrix(rows, names, test)[:, 0]
        continuous_model = IsotonicModel().fit(train_x, y_array[train])
        class_model = ScalarThresholdModel().fit(train_x, target_regimes(y_array[train]))
        predicted = continuous_model.predict(test_x)
        regimes = class_model.predict(test_x)
        metadata = {
            "kind": "isotonic_and_scalar_threshold",
            "features": list(names),
            "continuous": continuous_model.metadata(),
            "classification": class_model.metadata(),
        }
        return predicted, regimes, metadata
    alpha = _select_ridge_alpha(rows, y_array, names, train)
    model = RidgeModel(alpha).fit(feature_matrix(rows, names, train), y_array[train])
    predicted = model.predict(feature_matrix(rows, names, test))
    regimes = target_regimes(predicted)
    return predicted, regimes, {"kind": "ridge_linear", "features": list(names), **model.metadata()}


def grouped_bootstrap_intervals(
    actual: Sequence[float],
    predicted: Sequence[float],
    predicted_regimes: Sequence[int],
    group_ids: Sequence[str],
    key: str,
    *,
    resamples: int = 10_000,
    base_seed: int = 55_002,
) -> dict[str, tuple[float, float]]:
    y = np.asarray(actual, dtype=np.float64)
    p = np.asarray(predicted, dtype=np.float64)
    truth = target_regimes(y)
    guesses = np.asarray(predicted_regimes, dtype=np.int64)
    unique_groups = sorted(set(group_ids))
    indices_by_group = {
        group: np.asarray([index for index, value in enumerate(group_ids) if value == group], dtype=np.int64)
        for group in unique_groups
    }
    offset = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng((base_seed + offset) % (2**32))
    samples: dict[str, list[float]] = {
        "spearman": [],
        "pearson": [],
        "mae_percentage_points": [],
        "median_absolute_error_percentage_points": [],
        "macro_f1": [],
        "balanced_accuracy": [],
        "high_recall": [],
        "false_high_rate_on_low": [],
    }
    for _ in range(resamples):
        chosen = rng.integers(0, len(unique_groups), size=len(unique_groups))
        indices = np.concatenate([indices_by_group[unique_groups[int(index)]] for index in chosen])
        continuous = continuous_metrics(y[indices], p[indices])
        classes = classification_metrics(truth[indices], guesses[indices])
        for name in tuple(samples):
            value = continuous[name] if name in continuous else classes[name]
            if not math.isnan(float(value)):
                samples[name].append(float(value))
    output: dict[str, tuple[float, float]] = {}
    for name, values in samples.items():
        if not values:
            output[name] = (math.nan, math.nan)
        else:
            output[name] = tuple(float(value) for value in np.quantile(np.asarray(values), [0.025, 0.975]))
    return output
