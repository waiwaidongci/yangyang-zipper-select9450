"""Record supplemented destructive-test readings and re-score the frozen models.

补报只针对独立批中仍仅有下限的截尾试片。重算沿用运行里冻结的两套模型与缩放，
不改训练、重采样或入选点位；同一试片在同一批重算中只计一次，重试以最后一次数值
为准。全部算完后才在同一事务内替换该运行的独立批表与放行结果。
"""

from fastapi import HTTPException
from sqlalchemy import select

from src.constants.workflow import RunStatus
from src.domain.project import apply_supplements_to_result
from src.models.review import Review
from src.models.run import Run
from src.services.audit import record


def _normalize(pairs) -> dict[str, float]:
    supplements: dict[str, float] = {}
    for pair in pairs:
        if isinstance(pair, dict):
            supplements[pair["id"]] = pair["break_force_n"]
        else:
            supplements[pair.id] = pair.break_force_n
    return supplements


def apply_supplement_batch(session, run_id, pairs, actor):
    run = session.scalar(select(Run).where(Run.id == run_id).with_for_update())
    if run is None:
        raise LookupError("找不到运行")
    if run.status != RunStatus.COMPLETED or run.result is None:
        raise HTTPException(409, "仅可对计算成功的运行补报实测")
    if session.get(Review, run_id) is not None:
        raise HTTPException(409, "已签核运行的报告已冻结，如需补报请提交新的台账快照并重跑")
    supplements = _normalize(pairs)
    updated, touched = apply_supplements_to_result(run.result, supplements)
    # 算完整体写回：放行结论与独立批表一起更新，不会出现半套结果。
    run.result = updated
    record(session, "run.censored_supplemented", run.id, actor.id)
    session.commit()
    return {"run_id": run.id, "supplemented": touched, "release": updated["release"]}
