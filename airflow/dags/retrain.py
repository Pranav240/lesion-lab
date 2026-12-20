"""One run per delivered batch: receive, check, train, decide. Rules: docs/RETRAIN_PLAN.md.

Every step is safe to run twice, so Airflow may retry any of them.
"""

from datetime import timedelta

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG, Param

REFUSED = 99  # the exit code of `check` for a batch that must not be used

with DAG(
    "retrain",
    description="Simulated batches only. Research prototype, not medical advice.",
    schedule=None,
    max_active_runs=1,  # batches go one at a time, in the order they were sent
    params={"batch": Param("start", type="string", pattern="^[a-z0-9-]+$")},
    default_args={
        "retries": 5,
        "retry_delay": timedelta(seconds=20),
        "execution_timeout": timedelta(minutes=10),
    },
) as dag:
    previous = None
    for name in ("receive", "check", "train", "decide"):
        step = BashOperator(
            task_id=name,
            # The batch name goes in as a variable and never as part of the command.
            bash_command=f'exec /home/airflow/steps/bin/lesionlab-retrain step {name} "$BATCH"',
            env={"BATCH": "{{ params.batch }}"},
            append_env=True,
            skip_on_exit_code=REFUSED,
        )
        if previous:
            previous >> step
        previous = step
