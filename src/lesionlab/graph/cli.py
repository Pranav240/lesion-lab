"""Command line entry point: ``uv run lesionlab-graph <command>``. Runs on GitHub's machines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lesionlab.assistant import models, passages
from lesionlab.assistant.trial import ask_all, read_answers
from lesionlab.config import REPO_ROOT
from lesionlab.graph import terms, trial
from lesionlab.graph.search import SEARCHES, Library, Settings

RESULTS = REPO_ROOT / "results" / "graph"


def cmd_search(args: argparse.Namespace) -> None:
    """Fill Neo4j and let all three searches look for the passages of every question."""
    from lesionlab.graph import store

    texts, (names, links) = passages.load(), terms.load()
    asked = trial.load(args.set)
    if wrong := terms.problems(names, links, texts) + trial.problems(asked, texts):
        raise SystemExit("\n".join(wrong))
    if args.set == "test":
        if wrong := trial.draw_problems(texts):
            raise SystemExit("\n".join(wrong))
        from lesionlab.evaluate.testlock import GRAPH_TEST, open_test_set

        print(open_test_set(REPO_ROOT, args.reason, GRAPH_TEST))
    library = Library(texts, names)
    vectors = models.embed([p.shown for p in texts], "document")
    closeness = models.embed([q.ask for q in asked], "query") @ vectors.T
    with store.connect() as driver:
        size = store.fill(driver, library, links)
        found, details = trial.search_all(
            library, asked, closeness, lambda t, s: store.walk(driver, t, s), Settings()
        )
    for q, row in zip(asked, closeness, strict=True):
        details[q.id]["closeness"] = [round(float(x), 6) for x in row]
    out = args.out / args.set
    trial.write(out / "found.json", found)
    trial.write(out / "details.json", details)
    print(size)
    print(json.dumps(trial.compare(asked, found), indent=1))


def cmd_ask(args: argparse.Namespace) -> None:
    """Let the small model answer from the passages of every search. Needs ``search`` first."""
    texts, out = passages.load(), args.out / args.set
    found = json.loads((out / "found.json").read_text(encoding="utf-8"))
    part, parts = map(int, args.part.split("/"))
    asked = trial.load(args.set)[part - 1 :: parts]
    for name in SEARCHES:
        ask_all(name, models.local_model(), asked, texts, found[name], out / f"part-{part}")


def cmd_report(args: argparse.Namespace) -> None:
    """Score everything that was saved. Asks no model, so it can be run again."""
    texts, asked, out = passages.load(), trial.load(args.set), args.out / args.set
    found = json.loads((out / "found.json").read_text(encoding="utf-8"))
    right = None
    if parts := sorted(out.glob("part-*")):
        right = {
            name: trial.right_answers(
                asked,
                texts,
                found[name],
                [a for part in parts for a in read_answers(part / f"answers_{name}.jsonl")],
            )
            for name in SEARCHES
        }
    result = trial.compare(asked, found, right)
    trial.write(out / "summary.json", result)
    print(json.dumps(result, indent=1))


def cmd_draw(args: argparse.Namespace) -> None:
    """Show the passages that start the test questions, in the order drawn by lot."""
    for kind in trial.KINDS:
        print(kind, *trial.drawn(kind, passages.load())[: args.first])


def main() -> None:
    parser = argparse.ArgumentParser(prog="lesionlab-graph", description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS, help="folder for results")
    sub = parser.add_subparsers(required=True)
    for name, run in (("search", cmd_search), ("ask", cmd_ask), ("report", cmd_report)):
        p = sub.add_parser(name, help=run.__doc__)
        p.set_defaults(run=run)
        p.add_argument("--set", choices=["practice", "test"], default="practice")
        if name == "search":
            p.add_argument("--reason", help="why the test set is opened again")
        if name == "ask":
            p.add_argument("--part", default="1/1", help="a share of the questions, such as 1/8")
    p = sub.add_parser("draw", help=cmd_draw.__doc__)
    p.set_defaults(run=cmd_draw)
    p.add_argument("--first", type=int, default=50)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
