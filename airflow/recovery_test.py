"""The three tests in section 6 of docs/RETRAIN_PLAN.md. They decide whether Airflow is kept.

All nine batches go through Airflow. Training of batch-1 is killed half way. MySQL, which also holds
Airflow's own state, is stopped for a minute while batch-3 is training. Nobody helps after that.

Start from empty databases, with Airflow running: uv run python airflow/recovery_test.py
"""

from __future__ import annotations

import json
import re
import subprocess
import threading
import time
from contextlib import closing
from pathlib import Path

import pandas as pd
import pymysql

from lesionlab.retrain.run import write_json
from lesionlab.store import db

OUT = Path("results/airflow")
BATCHES = ["start", "batch-1", "batch-2", "spoiled-repeats", "batch-3", "batch-4"]
BATCHES += ["spoiled-labels", "batch-5", "batch-6"]
KILLED, OUTAGE, OUTAGE_SECONDS = "batch-1", "batch-3", 60
LIMIT_MB, GIVE_UP_AFTER = 4096, 30 * 60
APP, NO_REASON = "lesionlab_airflow", "no reason recorded"

# Runs inside the scheduler container, which has no pkill.
KILL = """
import os, signal, sys
for pid in filter(str.isdigit, os.listdir("/proc")):
    try:
        words = open(f"/proc/{pid}/cmdline").read().split("\\0")
    except OSError:
        continue
    if words[-4:-1] == ["step", "train", sys.argv[1]] and "python" in words[0]:
        os.kill(int(pid), signal.SIGKILL)
        print("killed", pid)
"""


def compose(*args: str) -> str:
    command = ["docker", "compose", "--profile", "airflow", *args]
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()


def query(database: str, sql: str) -> pd.DataFrame:
    """Waits while MySQL is away, because this test is what takes it away."""
    while True:
        try:
            with closing(db.connect(database=database)) as conn, conn.cursor() as cur:
                cur.execute(sql)
                return pd.DataFrame(cur.fetchall(), columns=[c[0] for c in cur.description])
        except (pymysql.err.OperationalError, pymysql.err.InterfaceError):
            time.sleep(1)


def tries() -> pd.DataFrame:
    """Every try of every step, from Airflow's own table."""
    return query(
        "airflow",
        "SELECT run_id, task_id, try_number, state, start_date, end_date FROM task_instance "
        "WHERE dag_id = 'retrain' ORDER BY start_date, try_number",
    )


def wait_for(batch: str, step: str, states: tuple[str, ...]) -> pd.Series:
    deadline = time.time() + GIVE_UP_AFTER
    while time.time() < deadline:
        t = tries()
        found = t[(t["run_id"] == batch) & (t["task_id"] == step) & t["state"].isin(states)]
        if len(found):
            return found.iloc[-1]
        time.sleep(0.5)
    raise TimeoutError(f"{batch} {step} never became {states}")


def megabytes(text: str) -> float:
    """Docker writes 251.3MiB, or 0B for a container that is stopped."""
    number, unit = re.fullmatch(r"([\d.]+)([KMG]i)?B", text).groups()
    return float(number) * {None: 1 / 1024**2, "Ki": 1 / 1024, "Mi": 1.0, "Gi": 1024.0}[unit]


def watch_memory(samples: list[float], stop: threading.Event) -> None:
    while not stop.is_set():
        names = compose("ps", "-q").split()
        command = ["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", *names]
        out = subprocess.run(command, capture_output=True, text=True, check=False).stdout
        samples.append(sum(megabytes(line.split(" / ")[0]) for line in out.splitlines()))


def why(row: pd.Series) -> str:
    """What Airflow kept about this failure: the log of the try, or else its list of events."""
    path = f"dag_id=retrain/run_id={row.run_id}/task_id={row.task_id}/attempt={row.try_number}.log"
    show = f"cat '/opt/airflow/logs/{path}' 2>/dev/null || true"
    reasons, printed = [], ""
    for line in compose("exec", "-T", "airflow-scheduler", "bash", "-c", show).splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if entry.get("level") in ("error", "critical"):
            detail = entry.get("error_detail") or [{}]
            reasons.append(f"{entry['event']} {detail[0].get('exc_value', '')} [{printed}]")
        elif not entry["event"].startswith(("Command exited", "::")):
            printed = entry["event"].strip()[:120]  # the program's last words
    if reasons:
        return reasons[-1][:300]
    events = query(
        "airflow",
        "SELECT event, extra FROM log WHERE dag_id = 'retrain' "
        f"AND run_id = '{row.run_id}' AND task_id = '{row.task_id}' "
        f"AND try_number = {int(row.try_number)} "
        "AND event NOT IN ('running', 'success', 'up_for_retry') ORDER BY id",
    )
    return f"{events.iloc[-1].event}: {events.iloc[-1].extra}"[:300] if len(events) else NO_REASON


def main() -> None:
    if len(query(APP, "SELECT 1 FROM batches LIMIT 1")) or len(tries()):
        raise SystemExit("the databases already hold a run; start from empty ones")
    samples, stop, started = [], threading.Event(), time.time()
    watcher = threading.Thread(target=watch_memory, args=(samples, stop))
    watcher.start()
    try:
        for batch in BATCHES:
            conf = json.dumps({"batch": batch})
            trigger = ["airflow", "dags", "trigger", "retrain", "--run-id", batch, "--conf", conf]
            compose("exec", "-T", "airflow-scheduler", *trigger)
        first = wait_for("start", "train", ("success",))
        half = (first.end_date - first.start_date).total_seconds() / 2

        wait_for(KILLED, "train", ("running",))
        time.sleep(half)
        killed = compose(
            "exec", "-T", "airflow-scheduler", "/home/airflow/steps/bin/python", "-c", KILL, KILLED
        )
        wait_for(OUTAGE, "train", ("running",))
        compose("stop", "mysql")
        time.sleep(OUTAGE_SECONDS)
        compose("start", "mysql")
        last = wait_for(BATCHES[-1], "decide", ("success", "failed", "upstream_failed"))
        time.sleep(10)  # let the last run close
    finally:
        stop.set()
        watcher.join()

    history = tries()
    history["seconds"] = (history["end_date"] - history["start_date"]).dt.total_seconds().round(1)
    failed = ~history["state"].isin(["success", "skipped"])
    history["why"] = [
        why(r) if f else "" for r, f in zip(history.itertuples(), failed, strict=True)
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    history.to_csv(OUT / "tries.csv", index=False, lineterminator="\n")

    runs = query("airflow", "SELECT run_id, state FROM dag_run WHERE dag_id = 'retrain'")
    runs = runs.set_index("run_id")["state"]
    made = query(APP, "SELECT batch_id, decision FROM batch_decisions").set_index("batch_id")
    plain = pd.read_csv("results/retrain/batches.csv").set_index("batch")["decision"]
    log = query(APP, "SELECT COUNT(*) n FROM audit_log GROUP BY action, subject")
    rows = query(
        APP,
        "SELECT (SELECT COUNT(*) FROM batch_lesions) AS delivered, "
        "(SELECT COUNT(*) FROM training_lesions) AS training",
    ).iloc[0]
    delivered = pd.read_csv("results/retrain/batches.csv")["lesions"].sum()
    train = history[history["task_id"] == "train"]
    killed_tries = train[train["run_id"] == KILLED]
    done = history[history["state"] == "success"].groupby("run_id")["task_id"].nunique()
    result = {
        "1_killed_training_is_retried": bool(
            killed
            and runs[KILLED] == "success"
            and killed_tries["state"].iloc[-1] == "success"
            and len(killed_tries) >= 2
            and (log["n"] == 1).all()
            and rows["delivered"] == delivered
        ),
        "2_recovers_from_mysql_outage": bool(
            last["state"] == "success" and (runs == "success").all() and len(made) == len(BATCHES)
        ),
        "3_history_shows_when_how_often_and_why": bool(
            set(done.index) == set(BATCHES)
            and history.loc[~failed & (history["state"] == "success"), "start_date"].notna().all()
            and (history.loc[failed, "why"] != NO_REASON).all()
        ),
        "within_memory_limit": bool(max(samples) <= LIMIT_MB),
        "same_decisions_as_plain_python": bool(made["decision"].to_dict() == plain.to_dict()),
        "peak_memory_mb": round(max(samples)),
        "memory_samples": len(samples),
        "killed": killed,
        "failed_tries": int(failed.sum()),
        "training_rows": int(rows["training"]),
        "minutes": round((time.time() - started) / 60, 1),
    }
    write_json(OUT / "recovery_test.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
