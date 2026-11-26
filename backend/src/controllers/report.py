from fastapi.responses import Response

from src.services.reviews import review_info
from src.services.runs import export_table, get_run, run_info
from src.utils.csv_files import write_rows


def report_detail(session, run_id, actor):
    run, review = get_run(session, run_id, actor)
    # evidence 是补报重算的内部证据，下载与详情只暴露面向业务的成果与放行结论。
    visible = {key: value for key, value in (run.result or {}).items() if key != 'evidence'}
    return {**run_info(run, review), 'result': visible, 'error': run.error,
            'review': review_info(review) if review else None}


def report_csv(session, run_id, key, actor):
    table = export_table(session, run_id, key, actor)
    return Response(write_rows(table['columns'], table['rows']), media_type='text/csv',
                    headers={'Content-Disposition': f'attachment; filename="run-{run_id}-{table["key"]}.csv"'})
