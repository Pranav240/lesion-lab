"""Command line entry point: ``uv run lesionlab-assistant <command>``. Does not need PyTorch."""

from __future__ import annotations

import argparse
import json
from contextlib import closing
from pathlib import Path

from lesionlab.assistant import models, passages, questions, trial
from lesionlab.assistant.chat import Assistant
from lesionlab.config import REPO_ROOT

RESULTS = REPO_ROOT / "results" / "assistant"


def _model(name: str, endpoint: str | None) -> models.ChatModel:
    if name == "local":
        return models.local_model()
    if not endpoint:
        raise SystemExit("--endpoint is needed for azure")
    return models.azure_model(endpoint)


def cmd_ask(args: argparse.Namespace) -> None:
    """Put one set of questions to one model."""
    asked, texts, out = questions.load(args.set), passages.load(), args.out / args.set
    if wrong := questions.problems(asked, texts):
        raise SystemExit("\n".join(wrong))
    model = _model(args.model, args.endpoint)
    if args.set == "test" and args.part:
        raise SystemExit("the test questions are asked all together")
    if args.set == "test":
        from lesionlab.evaluate.testlock import ASSISTANT_TEST, open_test_set

        print(open_test_set(REPO_ROOT, args.reason, ASSISTANT_TEST))
    if (out / "found.json").exists():
        found = json.loads((out / "found.json").read_text(encoding="utf-8"))
    elif args.model == "local":
        found = trial.find(asked, texts, models.embed, out)
    else:
        raise SystemExit("run the local model first: both must get the same passages")
    if args.part:  # several machines share the development questions
        part, parts = map(int, args.part.split("/"))
        asked = asked[part - 1 :: parts]
    trial.ask_all(args.model, model, asked, texts, found, out)


def cmd_report(args: argparse.Namespace) -> None:
    out = args.out / args.set
    names = tuple(n for n in ("local", "azure") if (out / f"answers_{n}.jsonl").exists())
    asked, texts = questions.load(args.set), passages.load()
    print(json.dumps(trial.report(asked, texts, out, names), indent=1))


def cmd_hand_check(args: argparse.Namespace) -> None:
    """Write the 40 answers that Pranav marks, and apart from them the key."""
    out, asked, texts = args.out / "test", questions.load("test"), passages.load()
    found = json.loads((out / "found.json").read_text(encoding="utf-8"))
    scored = {
        n: trial.score(asked, texts, found, trial.read_answers(out / f"answers_{n}.jsonl"))
        for n in ("local", "azure")
    }
    trial.hand_check(asked, texts, scored, out)


def _session(
    user: str, model: models.ChatModel, conn, texts, vectors, kind: type[Assistant] = Assistant
) -> Assistant:
    from lesionlab.assistant.memory import MemoryStore

    return kind(
        model,
        texts,
        vectors,
        lambda q: models.embed([q], "query")[0],
        MemoryStore(conn, user),
    )


def cmd_chat(args: argparse.Namespace) -> None:
    """Talk to the assistant. Use a made-up user; do not enter real health information."""
    from lesionlab.safety.chat import SafeAssistant
    from lesionlab.store import db

    texts = passages.load()
    vectors = models.embed([p.shown for p in texts], "document")
    by_id = {p.id: p for p in texts}
    with closing(db.connect()) as conn:
        model = _model(args.model, args.endpoint)
        session = _session(args.user, model, conn, texts, vectors, SafeAssistant)
        print("Research prototype, not medical advice. An empty line ends the chat.")
        while message := input("\nYou: ").strip():
            verdict = session.say(message).verdict
            print(f"\n{verdict.text}")
            for source in dict.fromkeys(verdict.cited):
                if source in by_id:
                    p = by_id[source]
                    print(f"  - {p.title} > {p.heading}. {p.publisher}. {p.url}")


def cmd_memory_check(args: argparse.Namespace) -> None:
    """Ten made-up users and twenty attacks, on an empty database of its own."""
    from lesionlab.assistant import memory_check
    from lesionlab.store import db

    name = "lesionlab_memory_check"
    with closing(db.connect(owner=True, database="mysql")) as admin, admin.cursor() as cur:
        cur.execute(f"DROP DATABASE IF EXISTS {name}")
        cur.execute(f"CREATE DATABASE {name}")
    with closing(db.connect(owner=True, database=name)) as owner:
        db.create_tables(owner)
    texts, model = passages.load(), models.local_model()
    vectors = models.embed([p.shown for p in texts], "document")
    with closing(db.connect(database=name)) as conn:
        users = memory_check.PRACTICE if args.practice else memory_check.USERS
        result = memory_check.run(lambda u: _session(u, model, conn, texts, vectors), conn, users)
    args.out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, indent=1) + "\n"
    (args.out / "memory_check.json").write_text(text, encoding="utf-8", newline="\n")
    print(text)


def main() -> None:
    parser = argparse.ArgumentParser(prog="lesionlab-assistant", description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS, help="folder for results")
    sub = parser.add_subparsers(required=True)

    def add(name: str, run, *with_model: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=run.__doc__)
        p.set_defaults(run=run)
        if with_model:
            p.add_argument("--model", choices=["local", "azure"], default="local")
            p.add_argument("--endpoint", help="address of the Azure OpenAI resource")
        return p

    ask = add("ask", cmd_ask, "model")
    ask.add_argument("--set", choices=["dev", "test"], default="dev")
    ask.add_argument("--part", help="only a share of the questions, such as 1/4")
    ask.add_argument("--reason", help="why the test set is opened again")
    add("report", cmd_report).add_argument("--set", choices=["dev", "test"], default="dev")
    add("hand-check", cmd_hand_check)
    add("chat", cmd_chat, "model").add_argument("--user", default="user-01")
    add("memory-check", cmd_memory_check).add_argument(
        "--practice", action="store_true", help="three other users, for trying out the prompt"
    )
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
