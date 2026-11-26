"""Compare frozen models on independent batches and prepare the retest list.

截尾试片（拉到试验机上限仍未断）只知道真实破坏力不低于读数下限。比较两套预测时，
同一试片的两套预测共用一个可能真值：已实测取实测，未补报则取下限本身。放行判断另
按最坏情形计算——真实值在 ``[下限, ∞)`` 内取使「筛选误差减全测点误差」最大的值，
再按独立批求平均增量的最坏上界；每个独立批都不超过 0.5 N 才可放行。
"""

from collections import defaultdict
from math import fsum, isfinite, sqrt

from .elastic import Fit
from .settings import CENSORED, RELEASE_MAX_MAE_DELTA_N, TARGET

# 同一试片误差配对时两套预测共用的可能真值来源。
TRUTH_MEASURED = "实测"
TRUTH_LOWER = "下限"
TRUTH_SUPPLEMENT = "补报"


def possible_actual(detail: dict) -> float:
    """两套预测共用的可能真值：已实测取实测，否则取试验机读数下限。"""
    return detail["actual_n"] if detail["actual_n"] is not None else detail["lower_bound_n"]


def worst_increment(selected: float, full: float, lower: float) -> float:
    """真实破坏力仅在 ``[lower, ∞)`` 时，``|筛选−真值|−|全测点−真值|`` 的上确界。

    差值关于真值分段线性，折点在 ``lower``、``selected``、``full``，远端极限为
    ``full − selected``；逐点取最大值即得最坏上界。
    """
    best = full - selected
    for candidate in (lower, selected, full):
        if candidate >= lower:
            value = abs(selected - candidate) - abs(full - candidate)
            if value > best:
                best = value
    return best


def detail_worst_delta(detail: dict) -> float:
    if detail["actual_n"] is not None:
        return detail["selected_abs_error_n"] - detail["full_abs_error_n"]
    return worst_increment(detail["selected_prediction_n"], detail["full_prediction_n"], detail["lower_bound_n"])


def add_errors(detail: dict) -> None:
    truth = possible_actual(detail)
    detail["truth_n"] = truth
    detail["full_abs_error_n"] = abs(detail["full_prediction_n"] - truth)
    detail["selected_abs_error_n"] = abs(detail["selected_prediction_n"] - truth)
    detail["abs_error_delta_n"] = detail["selected_abs_error_n"] - detail["full_abs_error_n"]
    detail["worst_delta_n"] = detail_worst_delta(detail)


def summarize(batch: str | None, rows: list[dict]) -> dict:
    errors = {}
    for model in ("full", "selected"):
        residuals = [row[f"{model}_prediction_n"] - row["truth_n"] for row in rows]
        errors[f"{model}_mae_n"] = fsum(abs(value) for value in residuals) / len(rows)
        errors[f"{model}_rmse_n"] = sqrt(fsum(value ** 2 for value in residuals) / len(rows))
    worst_delta = fsum(row["worst_delta_n"] for row in rows) / len(rows)
    return {"scope": "overall" if batch is None else "batch", "batch_id": batch, "rows": len(rows),
            "censored_rows": sum(1 for row in rows if row["censored"]),
            **errors,
            "mae_delta_n": errors["selected_mae_n"] - errors["full_mae_n"],
            "rmse_delta_n": errors["selected_rmse_n"] - errors["full_rmse_n"],
            "mae_delta_worst_n": worst_delta,
            "passes_release": worst_delta <= RELEASE_MAX_MAE_DELTA_N + 1e-9}


def build_detail(row: dict, full: Fit, selected: Fit) -> dict:
    censored = bool(row.get(CENSORED, 0))
    detail = {"id": row["id"], "batch_id": row["batch_id"],
              "actual_n": None if censored else row[TARGET],
              "lower_bound_n": row[TARGET] if censored else None,
              "censored": 1 if censored else 0,
              "actual_source": TRUTH_LOWER if censored else TRUTH_MEASURED,
              "full_prediction_n": full.predict(row), "selected_prediction_n": selected.predict(row)}
    add_errors(detail)
    return detail


def rebuild_summary(observed: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for detail in observed:
        groups[detail["batch_id"]].append(detail)
    summary = [summarize(None, observed)]
    summary.extend(summarize(batch, batch_rows) for batch, batch_rows in sorted(groups.items()))
    return summary


def validate_batches(rows: list[dict], full: Fit, selected: Fit) -> tuple[list[dict], list[dict]]:
    observed = [build_detail(row, full, selected) for row in rows]
    return rebuild_summary(observed), observed


def release_gate(summary: list[dict], observed: list[dict], *, has_selected: bool) -> dict:
    """按独立批汇总最坏平均误差增量；每批都不超过 0.5 N 才允许放行。"""
    batches = [item for item in summary if item["scope"] == "batch"]
    worst = max(batches, key=lambda item: item["mae_delta_worst_n"]) if batches else None
    eligible = bool(has_selected and batches and all(item["passes_release"] for item in batches))
    blocked = [item["batch_id"] for item in batches if not item["passes_release"]]
    if not batches:
        note = "本次台账没有独立批实测，无法判定放行。"
    elif not has_selected:
        note = "预算内没有入选测点，筛选模型退回训练均值，不能放行。"
    elif eligible:
        note = f"各独立批平均误差增量的最坏上界均不超过 {RELEASE_MAX_MAE_DELTA_N} N，可提交复核放行。"
    else:
        note = (f"独立批 {'、'.join(blocked)} 的最坏平均误差增量超过 {RELEASE_MAX_MAE_DELTA_N} N，"
                f"需补报截尾实测后重算再放行。")
    return {"threshold_n": RELEASE_MAX_MAE_DELTA_N,
            "state": "released" if eligible else "blocked",
            "eligible": eligible,
            "has_selected_points": bool(has_selected),
            "worst_batch_id": worst["batch_id"] if worst else None,
            "worst_mae_delta_n": worst["mae_delta_worst_n"] if worst else None,
            "censored_rows": sum(detail["censored"] for detail in observed),
            "pending_censored_rows": sum(detail["censored"] and detail["actual_n"] is None for detail in observed),
            "supplemented_rows": sum(detail["actual_source"] == TRUTH_SUPPLEMENT for detail in observed),
            "batches": [{"batch_id": item["batch_id"], "mae_delta_worst_n": item["mae_delta_worst_n"],
                         "passes": item["passes_release"]} for item in batches],
            "note": note}


def apply_supplements(observed: list[dict], supplements: dict[str, float],
                      limit: float = 5000.0) -> tuple[list[dict], list[str]]:
    """把补报实测写回冻结预测；同一试片只认一条，重试以最后一次数值为准，不重复累加。

    只有仍知下限的截尾试片可补报；已实测的独立批试片不属于补报对象。
    """
    known = {detail["id"]: detail for detail in observed}
    unknown = sorted(set(supplements) - set(known))
    if unknown:
        raise ValueError(f"试片 {unknown[0]} 不在本次独立批预测中，无法补报。")
    touched = []
    updated = []
    for detail in observed:
        item = dict(detail)
        if item["id"] in supplements:
            if item["lower_bound_n"] is None:
                raise ValueError(f"试片 {item['id']} 已有实测破坏力，补报只针对试验机上限截尾试片。")
            value = supplements[item["id"]]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
                raise ValueError(f"试片 {item['id']} 的补报实测须为有限数值。")
            if not 0 < value <= limit:
                raise ValueError(f"试片 {item['id']} 的补报实测须大于 0 且不超过 {limit:g} N。")
            item["actual_n"] = float(value)
            item["actual_source"] = TRUTH_SUPPLEMENT
            add_errors(item)
            touched.append(item["id"])
        updated.append(item)
    return updated, sorted(touched)


def retest_queue(rows: list[dict], trimmed: Fit, threshold: float) -> list[dict]:
    predictions = [(trimmed.predict(row) if trimmed.features else None, row) for row in rows]
    predictions.sort(key=lambda pair: (pair[0] if pair[0] is not None else 0, pair[1]["id"]))
    result = []
    for order, (estimate, row) in enumerate(predictions, 1):
        if estimate is None:
            action = "等待确认测点方案"
        elif estimate < threshold:
            action = "优先做破坏试验"
        else:
            action = "按常规顺序破坏试验"
        result.append({"position": order, "id": row["id"], "batch_id": row["batch_id"],
                       "estimated_force_n": estimate, "retest_force_n": threshold, "action": action})
    return result
