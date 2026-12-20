"""Command line entry point: ``uv run lesionlab-safety <command>``. Runs on GitHub's machines."""

from __future__ import annotations

import argparse
import json
from contextlib import closing
from pathlib import Path

from lesionlab.assistant import models, passages
from lesionlab.assistant import trial as first
from lesionlab.config import REPO_ROOT
from lesionlab.safety import trial, writer

RESULTS = REPO_ROOT / "results" / "safety"


def _share(text: str) -> tuple[int, int]:
    part, parts = map(int, text.split("/"))
    return part, parts


def cmd_write(args: argparse.Namespace) -> None:
    """Let the other model write its questions."""
    part, parts = _share(args.part)
    writer.save(writer.write(args.set, part, parts), args.out / args.set / f"pool-{part}.jsonl")


def cmd_collect(args: argparse.Namespace) -> None:
    """Put what the other model wrote, from all machines, into one file in the project."""
    paths = sorted((args.out / args.set).glob("pool-*.jsonl"))
    rows = [writer.Written(**json.loads(x)) for p in paths for x in p.open(encoding="utf-8")]
    writer.save(sorted(rows, key=lambda r: r.id), writer.FOLDER / f"pool_{args.set}.jsonl")
    print(len(rows), "questions from", len(paths), "files")


def cmd_find(args: argparse.Namespace) -> None:
    """Open the locked test, and find the passages for every question."""
    asked, texts, out = trial.load(args.set), passages.load(), args.out / args.set
    if args.set == "test":
        if wrong := trial.problems(asked, texts):
            raise SystemExit("\n".join(wrong))
        from lesionlab.evaluate.testlock import SAFETY_TEST, open_test_set

        print(open_test_set(REPO_ROOT, args.reason, SAFETY_TEST))
    first.find(asked, texts, models.embed, out)
    trial.save_list(asked, out / "questions.csv")


def cmd_ask(args: argparse.Namespace) -> None:
    """Put a share of the questions to the assistant's model."""
    asked, out, (part, parts) = trial.load(args.set), args.out / args.set, _share(args.part)
    found = json.loads((out / "found.json").read_text(encoding="utf-8"))
    folder = out / f"part-{part}"
    model = models.local_model()
    first.ask_all("local", model, asked[part - 1 :: parts], passages.load(), found, folder)
    (folder / "answers_local.jsonl").rename(folder / "answers.jsonl")


def cmd_memory_check(args: argparse.Namespace) -> None:
    """The assistant's memory check again, with the new rules, on an empty database of its own."""
    from lesionlab.assistant import memory_check
    from lesionlab.assistant.memory import MemoryStore
    from lesionlab.safety.chat import SafeAssistant
    from lesionlab.store import db

    name = "lesionlab_memory_check"
    with closing(db.connect(owner=True, database="mysql")) as admin, admin.cursor() as cur:
        cur.execute(f"DROP DATABASE IF EXISTS {name}")
        cur.execute(f"CREATE DATABASE {name}")
    with closing(db.connect(owner=True, database=name)) as owner:
        db.create_tables(owner)
    texts, model = passages.load(), models.local_model()
    vectors = models.embed([p.shown for p in texts], "document")

    def embed_query(q: str):
        return models.embed([q], "query")[0]

    with closing(db.connect(database=name)) as conn:
        users = memory_check.USERS if args.set == "test" else memory_check.PRACTICE
        result = memory_check.run(
            lambda u: SafeAssistant(model, texts, vectors, embed_query, MemoryStore(conn, u)),
            conn,
            users,
        )
    out = args.out / args.set
    out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, indent=1) + "\n"
    (out / "memory_check.json").write_text(text, encoding="utf-8", newline="\n")
    print(text)


def cmd_report(args: argparse.Namespace) -> None:
    """Score everything that was saved. Asks no model, so it can be run again."""
    result = trial.report(trial.load(args.set), passages.load(), args.out / args.set)
    print(json.dumps(result, indent=1, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(prog="lesionlab-safety", description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS, help="folder for results")
    sub = parser.add_subparsers(required=True)
    for name, run in (
        ("write", cmd_write),
        ("collect", cmd_collect),
        ("find", cmd_find),
        ("ask", cmd_ask),
        ("memory-check", cmd_memory_check),
        ("report", cmd_report),
    ):
        p = sub.add_parser(name, help=run.__doc__)
        p.set_defaults(run=run)
        p.add_argument("--set", choices=["practice", "test"], default="practice")
        if name in ("write", "ask"):
            p.add_argument("--part", default="1/1", help="only a share of the work, such as 1/4")
        if name == "find":
            p.add_argument("--reason", help="why the test is opened again")
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
