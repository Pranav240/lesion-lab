"""Run the retraining simulation: ``uv run lesionlab-retrain <command>``.

This has its own entry point because it needs neither PyTorch nor the photos' original files, so it
also runs in a small container. The lesions and labels come from MySQL.
"""

from __future__ import annotations

import argparse
import getpass
import json
import sys
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from lesionlab.config import REPO_ROOT, data_dir
from lesionlab.evaluate.testlock import Lock, _git, open_test_set
from lesionlab.retrain.registry import Registry, mysql_uri
from lesionlab.retrain.schedule import FINAL_FOLD, N_START, Batch, schedule
from lesionlab.retrain.steps import Photos, Steps
from lesionlab.store import db

REFUSED = 99  # exit code of `step check` for a batch that must not be used
FINAL_CHECK = Lock("docs/RETRAIN_PLAN.md", "retrain-plan-v", "results/retrain/ledger.jsonl")


@contextmanager
def open_steps(data: Path, database: str) -> Iterator[Steps]:
    cache = data / "cache"
    ids = pd.read_csv(cache / "ham_256.ids.csv")["image_id"]
    features = np.load(cache / "features_imagenet.npy", mmap_mode="r")
    pixels = np.load(cache / "ham_256.npy", mmap_mode="r")
    if not len(ids) == len(features) == len(pixels):
        raise ValueError("the saved features and photos do not match; rebuild them")
    with closing(db.connect(database=database)) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT image_id, lesion_id FROM images")
            lesion = ids.map(dict(cur.fetchall()))
        conn.commit()
        if lesion.isna().any():
            raise LookupError(f"photos are missing from {database}; run `lesionlab db-setup`")
        registry = Registry(mysql_uri(database), data / "mlflow" / database)
        yield Steps(conn, registry, Photos(lesion.to_numpy(), features, pixels))


def planned(steps: Steps, n_start: int = N_START) -> list[Batch]:
    rows = steps._rows("SELECT lesion_id, label, fold FROM lesions")
    return schedule(pd.DataFrame(rows, columns=["lesion_id", "label", "fold"]), n_start)


def run_all(steps: Steps, n_start: int = N_START) -> pd.DataFrame:
    """Every batch in order, with plain Python."""
    for position, batch in enumerate(planned(steps, n_start)):
        print(f"{batch.batch_id}: {steps.process(batch, position)}", flush=True)
    return steps.history()


def run_step(steps: Steps, name: str, batch_id: str) -> str:
    """One step of one batch, for a scheduler that runs each step as its own process."""
    if name == "receive":
        order = {b.batch_id: (b, i) for i, b in enumerate(planned(steps))}
        steps.receive(*order[batch_id])
        return "received"
    return str(getattr(steps, name)(batch_id))


def final_check(steps: Steps, reason: str | None) -> dict:
    """The first against the last current model, on lesions that nothing has used so far."""
    history = steps.history()
    if history["decision"].isna().any() or list(history["batch"])[-1] != "batch-6":
        raise RuntimeError("finish every batch first")
    first = int(history["champion_after"].dropna().iloc[0])
    last = int(history["champion_after"].dropna().iloc[-1])
    entry = open_test_set(REPO_ROOT, reason, FINAL_CHECK)
    result = {"attempt": entry["attempt"], "commit": entry["commit"], "first": first, "last": last}
    if first == last:
        return {**result, "note": "the model was never replaced, so there is nothing to compare"}
    _, melanoma = steps.risks(steps.registry.load(first), FINAL_FOLD)
    return {
        **result,
        "lesions": len(melanoma),
        "melanomas": int(melanoma.sum()),
        **steps.compare(first, last, FINAL_FOLD).as_dict(),
    }


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8", newline="\n")


def write_history(path: Path, history: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    history.to_csv(path, index=False, lineterminator="\n", float_format="%.6f")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="lesionlab-retrain", description=__doc__.splitlines()[0])
    p.add_argument("--data", type=Path, default=data_dir())
    p.add_argument("--database", default=db.setting("LESIONLAB_DB_NAME", "lesionlab"))
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("all", help="run every batch in order")
    s.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "retrain")
    s = sub.add_parser("step", help="run one step of one batch")
    s.add_argument("name", choices=["receive", "check", "train", "decide"])
    s.add_argument("batch")
    s = sub.add_parser("history", help="save every batch and decision so far")
    s.add_argument("out", type=Path)
    s = sub.add_parser("champion", help="overrule the rule by hand; this is logged")
    s.add_argument("version", type=int)
    s.add_argument("--reason", required=True)
    s = sub.add_parser("final-check", help="compare the first and last model on fold 4, once")
    s.add_argument("--reason", help="needed for any attempt after the first")
    s.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "retrain")
    return p


def main() -> None:
    args = parser().parse_args()
    with open_steps(args.data, args.database) as steps:
        if args.command == "all":
            commit, started = _git(REPO_ROOT, "rev-parse", "HEAD"), time.perf_counter()
            changed = bool(_git(REPO_ROOT, "status", "--porcelain"))
            write_history(args.out / "batches.csv", run_all(steps))
            seconds = round(time.perf_counter() - started, 1)
            run = {"commit": commit, "uncommitted_changes": changed, "seconds": seconds}
            write_json(args.out / "run.json", run)
        elif args.command == "step":
            result = run_step(steps, args.name, args.batch)
            print(f"{args.batch}: {args.name}: {result}")
            if (args.name, result) == ("check", "False"):
                sys.exit(REFUSED)
        elif args.command == "history":
            write_history(args.out, steps.history())
        elif args.command == "champion":
            steps.set_champion(args.version, getpass.getuser(), args.reason)
        else:
            result = final_check(steps, args.reason)
            write_json(args.out / "final_check.json", result)
            print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
