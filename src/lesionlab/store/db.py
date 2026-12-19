"""Connect to MySQL, create the tables and store cross-validation results.

Two accounts are used. The owner creates tables. The app account can read and add rows, so
day-to-day code cannot drop a table or rewrite a result. The one exception is the assistant's
memories, which users can change and delete.
"""

from __future__ import annotations

import json
import os
import secrets
from collections.abc import Iterator
from contextlib import closing, contextmanager
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd
import pymysql
from pymysql.connections import Connection

from lesionlab.config import CLASSES, MEL, REPO_ROOT

if TYPE_CHECKING:  # these bring in PyTorch, which storing and retraining do not need
    from lesionlab.evaluate.analysis import FoldRule, Scored

ENV_FILE = REPO_ROOT / ".env"
APP_USER = "lesionlab_app"
PASSWORDS = (
    "LESIONLAB_DB_ROOT_PASSWORD",
    "LESIONLAB_DB_APP_PASSWORD",
    "LESIONLAB_AIRFLOW_SECRET",  # signs messages between the parts of Airflow
)


def write_env(path: Path = ENV_FILE) -> list[str]:
    """Add random local passwords that are missing. Existing lines are never changed."""
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    have = {line.partition("=")[0].strip() for line in text.splitlines()}
    new = [name for name in PASSWORDS if name not in have]
    if new:
        if text and not text.endswith("\n"):
            text += "\n"
        text += "".join(f"{name}={secrets.token_urlsafe(48)}\n" for name in new)
        path.write_text(text, encoding="utf-8")
    return new


def setting(name: str, default: str | None = None, path: Path = ENV_FILE) -> str:
    """An environment variable, or the same name in .env."""
    if name in os.environ:
        return os.environ[name]
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            key, found, value = line.partition("=")
            if found and key.strip() == name:
                return value.strip()
    if default is None:
        raise KeyError(f"{name} is not set; run `uv run lesionlab db-env`")
    return default


def connect(owner: bool = False, database: str | None = None) -> Connection:
    return pymysql.connect(
        host=setting("LESIONLAB_DB_HOST", "127.0.0.1"),
        port=int(setting("LESIONLAB_DB_PORT", "3307")),
        user="root" if owner else APP_USER,
        password=setting(PASSWORDS[0] if owner else PASSWORDS[1]),
        database=database or setting("LESIONLAB_DB_NAME", "lesionlab"),
        charset="utf8mb4",
        autocommit=False,
    )


@contextmanager
def transaction(conn: Connection) -> Iterator[pymysql.cursors.Cursor]:
    """All of the changes are kept, or none of them."""
    try:
        with conn.cursor() as cur:
            yield cur
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


def create_database(name: str) -> None:
    with closing(connect(owner=True, database="mysql")) as conn, conn.cursor() as cur:
        cur.execute(f"CREATE DATABASE IF NOT EXISTS `{name}`")


def grant_all(name: str) -> None:
    """For a database whose tables another program manages, such as Airflow's."""
    with closing(connect(owner=True, database="mysql")) as conn, conn.cursor() as cur:
        cur.execute(f"GRANT ALL ON `{name}`.* TO {APP_USER}")


def create_tables(conn: Connection) -> None:
    """Safe to run again. ``conn`` must be the owner's."""
    sql = files("lesionlab.store").joinpath("schema.sql").read_text(encoding="utf-8")
    sql = "\n".join(line for line in sql.splitlines() if not line.lstrip().startswith("--"))
    with transaction(conn) as cur:
        for statement in (s.strip() for s in sql.split(";")):
            if statement:
                cur.execute(statement)
        password = setting(PASSWORDS[1])
        cur.execute(f"CREATE USER IF NOT EXISTS {APP_USER} IDENTIFIED BY %s", (password,))
        cur.execute(f"ALTER USER {APP_USER} IDENTIFIED BY %s", (password,))
        database = conn.db.decode() if isinstance(conn.db, bytes) else conn.db
        cur.execute(f"GRANT SELECT, INSERT ON `{database}`.* TO {APP_USER}")
        cur.execute(f"GRANT UPDATE (text), DELETE ON `{database}`.memories TO {APP_USER}")
        # MLflow manages its own tables, so it gets its own database and full rights only there.
        cur.execute(f"CREATE DATABASE IF NOT EXISTS `{database}_mlflow`")
        cur.execute(f"GRANT ALL ON `{database}_mlflow`.* TO {APP_USER}")


def audit(cur: pymysql.cursors.Cursor, actor: str, action: str, subject: str, **details) -> None:
    """Add one entry, in the same transaction as the change it describes."""
    cur.execute(
        "INSERT INTO audit_log (actor, action, subject, details) VALUES (%s, %s, %s, %s)",
        (actor, action, subject, json.dumps(details, sort_keys=True)),
    )


def _count(cur: pymysql.cursors.Cursor, table: str) -> int:
    cur.execute(f"SELECT COUNT(*) FROM {table}")
    return cur.fetchone()[0]


def add_lesions(conn: Connection, meta: pd.DataFrame, actor: str) -> int:
    """Store every lesion and image once. Returns how many lesions were added."""
    columns = ["lesion_id", "label", "dataset", "dx_type", "sex", "age", "fold"]
    lesions = meta[columns].drop_duplicates("lesion_id")
    rows = [
        (
            r.lesion_id,
            CLASSES[r.label],
            r.dataset,
            r.dx_type,
            r.sex if r.sex in ("female", "male") else None,
            None if pd.isna(r.age) else int(r.age),
            int(r.fold),
        )
        for r in lesions.itertuples(index=False)
    ]
    with transaction(conn) as cur:
        if _count(cur, "lesions"):
            return 0
        cur.executemany("INSERT INTO lesions VALUES (%s, %s, %s, %s, %s, %s, %s)", rows)
        cur.executemany(
            "INSERT INTO images VALUES (%s, %s, %s)",
            meta[["image_id", "lesion_id", "ham_lesion_id"]].to_numpy().tolist(),
        )
        audit(cur, actor, "add-lesions", "HAM10000", lesions=len(rows), images=len(meta))
    return len(rows)


def add_model(
    conn: Connection, scored: Scored, rules: list[FoldRule], code: str, actor: str
) -> int | None:
    """Store one arm's cross-validation risks. Returns None if it is already stored."""
    with transaction(conn) as cur:
        cur.execute("SELECT 1 FROM models WHERE arm = %s AND code = %s", (scored.arm, code))
        if cur.fetchone():
            return None
        cur.execute("INSERT INTO models (arm, code) VALUES (%s, %s)", (scored.arm, code))
        model = cur.lastrowid
        cur.executemany(
            "INSERT INTO model_folds VALUES (%s, %s, %s)",
            [(model, k, float(rule.cutoff)) for k, rule in enumerate(rules)],
        )
        risks = zip(scored.lesions["lesion_id"], scored.prob[:, MEL], strict=True)
        cur.executemany(
            "INSERT INTO predictions VALUES (%s, %s, %s)", [(model, i, float(p)) for i, p in risks]
        )
        audit(cur, actor, "add-model", scored.arm, code=code, lesions=len(scored.prob))
    return model


def melanoma_counts(conn: Connection, code: str) -> pd.DataFrame:
    """Found, missed, cleared and false alarms per arm, counted by MySQL."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT arm,
                   CAST(SUM(IF(is_melanoma AND flagged, lesions, 0)) AS SIGNED),
                   CAST(SUM(IF(is_melanoma AND NOT flagged, lesions, 0)) AS SIGNED),
                   CAST(SUM(IF(NOT is_melanoma AND NOT flagged, lesions, 0)) AS SIGNED),
                   CAST(SUM(IF(NOT is_melanoma AND flagged, lesions, 0)) AS SIGNED)
            FROM melanoma_results WHERE code = %s GROUP BY arm ORDER BY arm
            """,
            (code,),
        )
        names = ["arm", "found", "missed", "cleared", "false_alarms"]
        return pd.DataFrame(cur.fetchall(), columns=names).set_index("arm")
