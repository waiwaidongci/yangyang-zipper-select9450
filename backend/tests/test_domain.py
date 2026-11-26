"""离线校验截尾试片与独立批放行口径：python3 -I tests/test_domain.py

只依赖标准库与 domain 层，不需要启动 MySQL/Redis/fastapi。覆盖：
- 旧台账（无截尾列）数值不变；
- 截尾试片在重采样与最终拟合中保留，只在预测低于下限时计罚；
- 两套预测共用同一可能真值，逐片增量的最坏上界可核对；
- 每批平均增量最坏上界超 0.5 N 时拦截放行；
- 补报沿用原冻结模型重算，同一试片重试不重复计入。
"""

import copy
import os
import sys

BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BACKEND)

from src.domain.elastic import fit, is_censored  # noqa: E402
from src.domain.evaluation import worst_increment  # noqa: E402
from src.domain.project import analyze, apply_supplements_to_result, demo_rows  # noqa: E402
from src.domain.settings import CENSORED, RELEASE_MAX_MAE_DELTA_N, TARGET  # noqa: E402

failures = []


def check(name, condition, detail=""):
    print(f"  {'PASS' if condition else 'FAIL'} {name}" + (f" {detail}" if not condition else ""))
    if not condition:
        failures.append(name)


def table(result, key):
    return next(item for item in result["tables"] if item["key"] == key)


def censored_holdout_rows(rows, batch="ZP-V03", factor=0.5):
    for row in rows:
        if row["batch_id"] == batch and row["split"] == "holdout":
            row[CENSORED] = 1
            row[TARGET] = round(row[TARGET] * factor, 3)
    return rows


def test_legacy_unchanged():
    print("旧台账：无截尾列时数值与原先一致")
    baseline = analyze(demo_rows(), {})
    legacy = [{key: value for key, value in row.items() if key != CENSORED} for row in demo_rows()]
    result = analyze(legacy, {})
    check("全测点 MAE 保持 7.486492", abs(result["metrics"]["独立批全测点 MAE（N）"] - 7.486492) < 1e-6)
    check("筛选测点 MAE 保持 7.584860", abs(result["metrics"]["独立批筛选测点 MAE（N）"] - 7.584860) < 1e-6)
    check("无截尾试片", result["release"]["censored_rows"] == 0)
    check("默认样例可放行", result["release"]["eligible"] is True)
    check("旧路径与升级前同值", result["metrics"] == baseline["metrics"])


def test_worst_increment_is_upper_bound():
    print("最坏上界：逐片增量对 [下限, ∞) 内任意真值成立")
    import random
    rng = random.Random(7)
    bad = 0
    for _ in range(3000):
        lower, selected, full = rng.uniform(0, 200), rng.uniform(0, 200), rng.uniform(0, 200)
        bound = worst_increment(selected, full, lower)
        for truth in (lower, lower + 1e-6, selected, full, lower + 50, 1e6):
            if truth >= lower and abs(selected - truth) - abs(full - truth) > bound + 1e-6:
                bad += 1
    check("无越界样本", bad == 0, f"{bad} 处")


def test_censored_fit_respects_lower_bound():
    print("截尾拟合：预测低于下限计罚，样本保留")
    import random
    rng = random.Random(3)
    rows = []
    for _ in range(40):
        x1, x2 = rng.uniform(-1, 1), rng.uniform(-1, 1)
        force = 5 + 3 * x1 - 2 * x2 + rng.uniform(-0.3, 0.3)
        censored = force > 7.0
        rows.append({"x1": x1, "x2": x2, TARGET: min(force, 7.0), CENSORED: 1 if censored else 0})
    model = fit(rows, ("x1", "x2"), 0.1, 0.5)
    check("截尾样本计入样本量", sum(is_censored(row) for row in rows) > 0)

    def loss(candidate):
        total = 0.0
        count = len(rows)
        for row in rows:
            error = max(0.0, row[TARGET] - candidate.predict(row)) if is_censored(row) else candidate.predict(row) - row[TARGET]
            total += error * error / (2 * count)
        total += sum(0.05 * abs(weight) + 0.025 * weight * weight for weight in candidate.coefficients)
        return total

    baseline = loss(model)
    worse = 0
    from src.domain.elastic import Fit
    for index in range(len(model.coefficients)):
        for delta in (-1e-3, 1e-3):
            weights = list(model.coefficients)
            weights[index] += delta
            probe = Fit(model.features, model.centers, model.scales, tuple(weights), model.intercept)
            if loss(probe) < baseline - 1e-9:
                worse += 1
    check("拟合处于局部最优", worse == 0, f"{worse} 个方向可下降")


def test_censored_release_blocks_then_supplement_releases():
    print("放行：截尾超线拦截，补报后重算放行")
    rows = censored_holdout_rows(demo_rows())
    result = analyze(rows, {})
    release = result["release"]
    check("出现截尾试片", release["censored_rows"] > 0)
    check("截尾批次超放行线", release["eligible"] is False)
    check("拦截原因指向放行线", "超过" in release["note"] or "需补报" in release["note"])
    check("存在仍未实测的截尾试片", release["pending_censored_rows"] > 0)

    predictions = table(result, "holdout_predictions")["rows"]
    check("两套预测共用真值", all("truth_n" in row for row in predictions))
    supplements = {row["id"]: row["lower_bound_n"] + 20 for row in predictions if row["actual_n"] is None}
    updated, touched = apply_supplements_to_result(result, supplements)
    check("补报全部计入", sorted(touched) == sorted(supplements))
    check("补报后放行", updated["release"]["eligible"] is True)

    # 重试同一批补报：同一试片不重复计入。
    retried, touched_again = apply_supplements_to_result(updated, supplements)
    check("重试仍只计一遍", retried["release"]["supplemented_rows"] == len(supplements))
    check("重试不新增试片行", len(retried["evidence"]["holdout"]) == len(updated["evidence"]["holdout"]))
    check("重试放行结论稳定", retried["release"] == updated["release"])


def test_supplement_matches_full_rerun():
    print("补报重算：与原模型重算一致，不改点位")
    rows = censored_holdout_rows(demo_rows())
    result = analyze(rows, {})
    predictions = table(result, "holdout_predictions")["rows"]
    supplements = {row["id"]: row["lower_bound_n"] + 15 for row in predictions if row["actual_n"] is None}
    updated, _ = apply_supplements_to_result(result, supplements)

    corrected = copy.deepcopy(rows)
    for row in corrected:
        if row["split"] == "holdout" and row["id"] in supplements:
            row[TARGET] = supplements[row["id"]]
            row[CENSORED] = 0
    rerun = analyze(corrected, {})

    for key in ("holdout_batches", "holdout_predictions"):
        left = [{k: v for k, v in row.items() if k not in {"actual_source", "lower_bound_n", "censored", "censored_rows"}}
                for row in table(updated, key)["rows"]]
        right = [{k: v for k, v in row.items() if k not in {"actual_source", "lower_bound_n", "censored", "censored_rows"}}
                 for row in table(rerun, key)["rows"]]
        check(f"{key} 与从头重算的数值一致", left == right)
    check("点位保持不变", table(updated, "point_selection") == table(rerun, "point_selection"))
    check("待检清单不变", table(updated, "retest_queue") == table(rerun, "retest_queue"))


def test_supplement_rejects_non_censored_and_unknown():
    print("补报校验：拒绝未知试片与已实测试片")
    result = analyze(demo_rows(), {})
    predictions = table(result, "holdout_predictions")["rows"]
    measured = next(row["id"] for row in predictions if row["actual_n"] is not None)
    for name, supplements in (("未知试片", {"NOT-IN-HOLDOUT": 100.0}),
                              ("已实测试片", {measured: 100.0}),
                              ("越界数值", {predictions[0]["id"]: 0.0})):
        rejected = False
        try:
            apply_supplements_to_result(result, supplements)
        except ValueError:
            rejected = True
        check(f"拒绝{name}", rejected)


def main():
    test_legacy_unchanged()
    test_worst_increment_is_upper_bound()
    test_censored_fit_respects_lower_bound()
    test_censored_release_blocks_then_supplement_releases()
    test_supplement_matches_full_rerun()
    test_supplement_rejects_non_censored_and_unknown()
    check("放行线为 0.5 N", RELEASE_MAX_MAE_DELTA_N == 0.5)
    if failures:
        print(f"\n{len(failures)} 项失败: {', '.join(failures)}")
        raise SystemExit(1)
    print("\n全部通过")


if __name__ == "__main__":
    main()
