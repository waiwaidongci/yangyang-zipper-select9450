"""Fit standardized Elastic Net with cyclic coordinate descent on training data.

试片在试验机上限仍未断时，破坏峰值读数只能当作真实破坏力的下限。该行以
``break_force_censored = 1`` 标记：拟合时保留该试片，但只有预测低于下限才计罚
``max(0, 下限 − 预测)²``；预测不低于下限时不产生残差。未标记的行按原实测处理，
因此旧台账升级后数值完全不变。
"""

from dataclasses import dataclass
from math import fsum, sqrt

from .settings import CENSORED, TARGET

MIN_SCALE = 1e-12
KKT_TOLERANCE = 1e-8
MAX_SWEEPS = 10_000
ACTIVE_TOLERANCE = 1e-15
ACTIVE_ROUNDS = 60


@dataclass(frozen=True)
class Fit:
    features: tuple[str, ...]
    centers: tuple[float, ...]
    scales: tuple[float, ...]
    coefficients: tuple[float, ...]
    intercept: float

    def predict(self, row: dict) -> float:
        return self.intercept + fsum(
            weight * ((row[field] - center) / scale)
            for field, center, scale, weight in zip(self.features, self.centers, self.scales, self.coefficients)
            if weight
        )

    def as_dict(self) -> dict:
        return {"features": list(self.features), "centers": list(self.centers), "scales": list(self.scales),
                "coefficients": list(self.coefficients), "intercept": self.intercept}

    @classmethod
    def from_dict(cls, data: dict) -> "Fit":
        return cls(tuple(data["features"]), tuple(data["centers"]), tuple(data["scales"]),
                   tuple(data["coefficients"]), data["intercept"])


def is_censored(row: dict) -> bool:
    return bool(row.get(CENSORED, 0))


def covariance(left: list[float], right: list[float]) -> float:
    return fsum(a * b for a, b in zip(left, right)) / len(left)


def standardize(rows: list[dict], feature: str) -> tuple[float, float, list[float]]:
    center = fsum(row[feature] for row in rows) / len(rows)
    centered = [row[feature] - center for row in rows]
    scale = sqrt(covariance(centered, centered))
    column = [value / scale for value in centered] if scale > MIN_SCALE else [0.0] * len(rows)
    return center, scale, column


def soft_threshold(value: float, penalty: float) -> float:
    return max(0.0, value - penalty) if value >= 0 else min(0.0, value + penalty)


def solve(gram: list[list[float]], correlation: list[float], l1: float, l2: float) -> tuple[float, ...]:
    weights = [0.0] * len(correlation)
    for _ in range(MAX_SWEEPS):
        largest_change = 0.0
        for index, (cross, row) in enumerate(zip(correlation, gram)):
            other_points = fsum(
                value * weights[j] for j, value in enumerate(row) if j != index
            )
            partial = cross - other_points
            updated = soft_threshold(partial, l1) / (row[index] + l2)
            largest_change = max(largest_change, abs(updated - weights[index]))
            weights[index] = updated
        if largest_change <= KKT_TOLERANCE:
            gradients = (
                fsum(a * b for a, b in zip(row, weights)) + l2 * weight - cross
                for row, weight, cross in zip(gram, weights, correlation)
            )
            residual = max(
                abs(weight - soft_threshold(weight - gradient, l1))
                for weight, gradient in zip(weights, gradients)
            )
            if residual <= KKT_TOLERANCE:
                return tuple(weights)
    raise ValueError("Elastic Net 未收敛，请提高惩罚强度或降低 L1 占比后重试。")


def _intercept_censored(targets, censored, means) -> float:
    """截尾目标下截距的无惩罚最优解：逐次收紧「预测低于下限」的活跃集。"""
    uncensored = [(targets[i] - means[i]) for i in range(len(targets)) if not censored[i]]
    censored_terms = [(targets[i] - means[i]) for i in range(len(targets)) if censored[i]]
    total_uncensored = fsum(uncensored)
    count_uncensored = len(uncensored)
    intercept = fsum(targets) / len(targets)
    for _ in range(ACTIVE_ROUNDS):
        active = [gap for gap in censored_terms if gap - intercept > 0]
        denominator = count_uncensored + len(active)
        if denominator == 0:
            updated = max(censored_terms) if censored_terms else 0.0
        else:
            updated = (total_uncensored + fsum(active)) / denominator
        if abs(updated - intercept) <= ACTIVE_TOLERANCE:
            return updated
        intercept = updated
    return intercept


def _coordinate_censored(column, base, targets, censored, beta, l1, l2) -> float:
    """在固定其余坐标时精确最小化一维凸目标（含单边平方损失与 L1/L2 惩罚）。"""
    count = len(column)
    uncensored_square = fsum(column[i] * column[i] for i in range(count) if not censored[i]) / count
    uncensored_part = fsum(
        column[i] * (base[i] - targets[i]) for i in range(count) if not censored[i]
    ) / count
    estimate = beta
    for _ in range(ACTIVE_ROUNDS):
        numerator = 0.0
        active_square = 0.0
        for i in range(count):
            if not censored[i]:
                continue
            slope = column[i]
            if slope == 0.0:
                continue
            if targets[i] - base[i] - slope * estimate > 0:
                numerator += slope * (targets[i] - base[i])
                active_square += slope * slope
        denominator = uncensored_square + l2 + active_square / count
        updated = soft_threshold(numerator / count - uncensored_part, l1) / denominator
        if abs(updated - estimate) <= ACTIVE_TOLERANCE:
            return updated
        estimate = updated
    return estimate


def _fit_censored(rows, features, alpha, l1_ratio) -> Fit:
    count = len(rows)
    targets = [row[TARGET] for row in rows]
    censored = [is_censored(row) for row in rows]
    l1 = alpha * l1_ratio
    l2 = alpha * (1 - l1_ratio)
    if not features:
        return Fit((), (), (), (), _intercept_censored(targets, censored, [0.0] * count))
    centers, scales, columns = zip(*(standardize(rows, feature) for feature in features))
    weights = [0.0] * len(features)
    prediction = [_intercept_censored(targets, censored, [0.0] * count)] * count
    intercept = prediction[0]
    for _ in range(MAX_SWEEPS):
        means = [value - intercept for value in prediction]
        updated_intercept = _intercept_censored(targets, censored, means)
        prediction = [updated_intercept + value for value in means]
        largest_change = abs(updated_intercept - intercept)
        intercept = updated_intercept
        for index, column in enumerate(columns):
            previous = weights[index]
            base = [prediction[i] - previous * column[i] for i in range(count)]
            updated = _coordinate_censored(column, base, targets, censored, previous, l1, l2)
            change = updated - previous
            weights[index] = updated
            if change:
                prediction = [value + change * column[i] for i, value in enumerate(prediction)]
            largest_change = max(largest_change, abs(change))
        if largest_change <= KKT_TOLERANCE:
            return Fit(features, centers, scales, tuple(weights), intercept)
    raise ValueError("Elastic Net 未收敛，请提高惩罚强度或降低 L1 占比后重试。")


def fit(rows: list[dict], features: tuple[str, ...], alpha: float, l1_ratio: float) -> Fit:
    if any(is_censored(row) for row in rows):
        return _fit_censored(rows, features, alpha, l1_ratio)
    intercept = fsum(row[TARGET] for row in rows) / len(rows)
    if not features:
        return Fit((), (), (), (), intercept)
    centers, scales, columns = zip(*(standardize(rows, feature) for feature in features))
    targets = [row[TARGET] - intercept for row in rows]
    gram = [[covariance(left, right) for right in columns] for left in columns]
    cross = [covariance(column, targets) for column in columns]
    weights = solve(gram, cross, alpha * l1_ratio, alpha * (1 - l1_ratio))
    return Fit(features, centers, scales, weights, intercept)
