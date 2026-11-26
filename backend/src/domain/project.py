"""Entry points for dataset import, seeding and background execution."""

from collections import defaultdict

from .elastic import fit
from .evaluation import apply_supplements, rebuild_summary, release_gate, retest_queue, validate_batches
from .fixtures import demo_rows
from .records import normalize_rows
from .reports import point_table, release_table, resampling_table, retest_table, validation_tables
from .selection import point_plan
from .settings import CENSORED, FEATURES, RELEASE_MAX_MAE_DELTA_N, SPEC, parse_settings

__all__ = ["SPEC", "demo_rows", "normalize_rows", "analyze", "apply_supplements_to_result"]


def critical_warnings(chosen, comparison, observed, queue, release, censored_train) -> list[str]:
    warnings = []
    if not chosen:
        warnings.append("当前频率和布点预算下没有入选测点。独立批对照使用训练均值，待检件暂停排序建议。")
    censored_holdout = sum(1 for row in observed if row["censored"])
    if censored_train or censored_holdout:
        warnings.append(f"训练保留 {censored_train} 片、独立批保留 {censored_holdout} 片试验机上限未断试片，"
                        "读数只作破坏力下限，预测低于下限才计入误差。")
    if release["state"] != "released":
        warnings.append(release["note"])
    elif release["worst_mae_delta_n"] is not None and release["worst_mae_delta_n"] > 0:
        warnings.append(f"最坏独立批平均误差增量 {release['worst_mae_delta_n']:.6f} N，"
                        f"仍在 {RELEASE_MAX_MAE_DELTA_N} N 放行线内，请复核取舍。")
    if len(comparison) == 2:
        warnings.append("独立验证目前仅覆盖一个批次，建议结合其他生产批次复核。")
    if not queue:
        warnings.append("本次台账未含待检试片，待检清单为空。")
    return warnings


def build_metrics(context, comparison, release) -> dict:
    overall = comparison[0]
    options = context["options"]
    return {"入选测点数": len(context["chosen"]), "布点时间（秒/片）": context["used_seconds"],
            "预算（秒/片）": options["budget_seconds"],
            "独立批全测点 MAE（N）": round(overall["full_mae_n"], 6),
            "独立批筛选测点 MAE（N）": round(overall["selected_mae_n"], 6),
            "独立批 MAE 增量（N）": round(overall["mae_delta_n"], 6),
            "优先做破坏试验件数": context["priority_count"],
            "放行结论": "可放行" if release["eligible"] else "不可放行",
            "每批增量最坏上界（N）": (round(release["worst_mae_delta_n"], 6)
                                     if release["worst_mae_delta_n"] is not None else None)}


def build_summary(context, comparison, release, supplemented_rows: int) -> str:
    options = context["options"]
    overall = comparison[0]
    summary = (f"用 {context['train_rows']} 片历史试片完成 {options['resamples']} 轮整批重采样。"
               f"{len(context['chosen'])} 个测点入选，每片布点 {context['used_seconds']}/{options['budget_seconds']} 秒。"
               f"冻结训练模型后，对照 {len(comparison) - 1} 个独立批共 {overall['rows']} 片的误差，"
               f"其中截尾试片 {release['censored_rows']} 片。")
    if supplemented_rows:
        summary += f"本次沿用原模型补报 {supplemented_rows} 片截尾实测后重算该批。"
    summary += ("各独立批平均误差增量的最坏上界均不超过放行线。" if release["eligible"]
                else "本次运行不可放行：需处理超线独立批后再签核。")
    return summary


def build_context(options, train, chosen, used, priority_count) -> dict:
    return {"options": dict(options), "train_rows": len(train), "chosen": list(chosen),
            "used_seconds": used, "has_selected": bool(chosen), "priority_count": priority_count,
            "censored_train": sum(1 for row in train if row.get(CENSORED))}


def _tables(plan, full, trimmed, context, comparison, observed, queue, release, trace) -> list[dict]:
    return [point_table(plan, full, trimmed, context["options"]["budget_seconds"], context["options"]["resamples"]),
            *validation_tables(comparison, observed), release_table(release),
            retest_table(queue), resampling_table(trace)]


def analyze(rows: list[dict], settings: dict) -> dict:
    options = parse_settings(settings)
    cohorts = defaultdict(list)
    for row in sorted(normalize_rows(rows), key=lambda row: (row["batch_id"], row["id"])):
        cohorts[row["split"]].append(row)
    train = cohorts["train"]
    plan, trace = point_plan(train, options)
    chosen = tuple(point.feature for point in plan if point.status == "selected")
    used = sum(point.cost for point in plan if point.status == "selected")
    full = fit(train, FEATURES, options["alpha"], options["l1_ratio"])
    trimmed = fit(train, chosen, options["alpha"], options["l1_ratio"])
    comparison, observed = validate_batches(cohorts["holdout"], full, trimmed)
    queue = retest_queue(cohorts["pending"], trimmed, options["retest_force_n"])
    release = release_gate(comparison, observed, has_selected=bool(chosen))
    priority = sum(row["action"] == "优先做破坏试验" for row in queue)
    context = build_context(options, train, chosen, used, priority)
    return {
        "summary": build_summary(context, comparison, release, 0),
        "metrics": build_metrics(context, comparison, release),
        "release": release,
        "tables": _tables(plan, full, trimmed, context, comparison, observed, queue, release, trace),
        "warnings": critical_warnings(chosen, comparison, observed, queue, release, context["censored_train"]),
        "evidence": {"context": context, "holdout": observed, "supplements": {},
                     "frozen_models": {"full": full.as_dict(), "selected": trimmed.as_dict()}},
    }


def _replace_tables(tables: list[dict], replacements: dict[str, dict]) -> list[dict]:
    return [replacements.get(table["key"], table) for table in tables]


def apply_supplements_to_result(result: dict, supplements: dict) -> tuple[dict, list[str]]:
    """沿用原冻结模型重算补报后的独立批，全部算完才整体替换放行结果。

    同一试片只认一条补报；重试时以最后一次数值覆盖，不重复计入该片。
    """
    evidence = result.get("evidence")
    if not evidence or "holdout" not in evidence:
        raise ValueError("本次运行没有可重算的独立批证据，无法补报实测。")
    applied = dict(evidence.get("supplements", {}))
    applied.update(supplements or {})
    observed, touched = apply_supplements(evidence["holdout"], applied)
    context = evidence["context"]
    comparison = rebuild_summary(observed)
    release = release_gate(comparison, observed, has_selected=context["has_selected"])
    queue = [{"action": row["action"]} for row in
             next(table for table in result["tables"] if table["key"] == "retest_queue")["rows"]]
    validation = validation_tables(comparison, observed)
    replacements = {"holdout_batches": validation[0], "holdout_predictions": validation[1],
                    "release_gate": release_table(release)}
    return {
        **result,
        "summary": build_summary(context, comparison, release, release["supplemented_rows"]),
        "metrics": build_metrics(context, comparison, release),
        "release": release,
        "tables": _replace_tables(result["tables"], replacements),
        "warnings": critical_warnings(context["chosen"], comparison, observed, queue, release,
                                      context["censored_train"]),
        "evidence": {**evidence, "holdout": observed, "supplements": applied},
    }, touched
