"""Run the three searches on written questions and compare them. Rules: docs/GRAPH_PLAN.md."""

from __future__ import annotations

import json
import time
import tomllib
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np

from lesionlab.assistant import questions as written
from lesionlab.assistant.chat import marks
from lesionlab.assistant.passages import Passage
from lesionlab.assistant.questions import Fact, Question
from lesionlab.assistant.rules import check_after
from lesionlab.assistant.trial import is_right
from lesionlab.config import SEED
from lesionlab.evaluate.bootstrap import bootstrap
from lesionlab.graph.search import SEARCHES, Library, Settings, pick, starts
from lesionlab.graph.terms import FOLDER

KINDS = ("one", "two", "chain")
NEED_TWO = ("two", "chain")  # the primary measure
MIN_GAIN = 0.10  # graph against plain
MIN_OVER_WORDS = 0.05  # graph against words
MAX_LOST = 2  # one-passage questions that plain search finds and the graph does not


def _read(path: Path, kinds: tuple[str, ...]) -> list[Question]:
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    return [
        Question(
            f"{kind}-{n:02d}",
            kind,
            row["ask"],
            tuple(Fact(f["need"], f["accept"], tuple(f["in"])) for f in row["facts"]),
        )
        for kind in kinds
        for n, row in enumerate(raw.get(kind, []), 1)
    ]


def load(which: str, folder: Path = FOLDER) -> list[Question]:
    """``which`` is "practice" or "test"."""
    if which == "test":
        return _read(folder / "test.toml", KINDS)
    old = [q for q in written.load("dev") if q.kind in written.ANSWERABLE]
    names = {"one": "one", "multi": "two"}
    old = [replace(q, kind=names[q.kind], id=q.id.replace(q.kind, names[q.kind])) for q in old]
    return [*old, *_read(folder / "practice.toml", ("chain",))]


def drawn(kind: str, passages: list[Passage]) -> list[str]:
    """The order in which passages must start the test questions of one type, drawn by lot."""
    order = np.random.default_rng([SEED, KINDS.index(kind)]).permutation(len(passages))
    return [passages[i].id for i in order]


def draw_problems(passages: list[Passage], folder: Path = FOLDER) -> list[str]:
    """Nobody may pick an easy passage: each drawn one is used, or skipped with a reason."""
    raw, found = tomllib.loads((folder / "test.toml").read_text(encoding="utf-8")), []
    for kind in KINDS:
        rows, skipped = raw[kind], raw["skipped"].get(kind, [])
        used = [r["drawn"] for r in rows]
        seen = used + [pid for pid, _ in skipped]
        if sorted(seen) != sorted(drawn(kind, passages)[: len(seen)]):
            found.append(f"{kind}: the passages are not the first {len(seen)} that were drawn")
        found += [f"{kind}: {pid} is skipped without a reason" for pid, why in skipped if not why]
        found += [
            f"{kind}-{n:02d} does not use {r['drawn']}"
            for n, r in enumerate(rows, 1)
            if not any(r["drawn"] in f["in"] for f in r["facts"])
        ]
    return found


def problems(questions: list[Question], passages: list[Passage]) -> list[str]:
    """The checks of the assistant's keys. A chain must not be answered by one passage either."""
    same_rules = [replace(q, kind="one" if q.kind == "one" else "multi") for q in questions]
    return written.problems(same_rules, passages)


def search_all(
    library: Library,
    questions: list[Question],
    closeness: np.ndarray,
    walk: Callable[[list[str], list[dict]], list[dict]],
    settings: Settings,
) -> tuple[dict[str, dict[str, list[str]]], dict[str, dict]]:
    """What every search finds, and for each question the graph's paths and their time."""
    found: dict[str, dict[str, list[str]]] = {name: {} for name in SEARCHES}
    details = {}
    for q, row in zip(questions, closeness, strict=True):
        terms, begin = library.terms_in(q.ask), starts(library, row, settings.starts)
        clock = time.perf_counter()
        paths = walk(terms, begin)
        seconds = time.perf_counter() - clock
        for name, ids in pick(library, q.ask, row, paths, settings).items():
            found[name][q.id] = ids
        details[q.id] = {"terms": terms, "starts": begin, "seconds": seconds, "paths": paths}
    return found, details


def has_all(q: Question, ids: list[str]) -> bool:
    """Every fact of the key is in at least one of the passages."""
    return all(set(fact.passages) & set(ids) for fact in q.facts)


def right_answers(
    questions: list[Question],
    passages: list[Passage],
    found: dict[str, list[str]],
    answers: list[dict],
) -> dict[str, bool]:
    """Scored as in docs/ASSISTANT_PLAN.md."""
    by_id, given = {p.id: p for p in passages}, {a["id"]: a for a in answers}
    return {
        q.id: is_right(
            q,
            check_after(
                given[q.id]["text"],
                marks([by_id[i] for i in found[q.id]]),
                given[q.id]["blocked"],
            ),
        )
        for q in questions
    }


def compare(
    questions: list[Question],
    found: dict[str, dict[str, list[str]]],
    right: dict[str, dict[str, bool]] | None = None,
) -> dict:
    """All measures, and the four conditions of section 6. Counts are [yes, out of]."""
    hit = {s: {q.id: has_all(q, found[s][q.id]) for q in questions} for s in SEARCHES}
    ids = {k: [q.id for q in questions if q.kind == k] for k in KINDS}
    out: dict = {
        s: {
            "found_need_two": [sum(hit[s][i] for k in NEED_TWO for i in ids[k]), 0],
            **{f"found_{k}": [sum(hit[s][i] for i in ids[k]), len(ids[k])] for k in KINDS},
        }
        for s in SEARCHES
    }
    both = [q for q in questions if q.kind in NEED_TWO]
    kinds = np.array([q.kind for q in both])
    for s in SEARCHES:
        out[s]["found_need_two"][1] = len(both)
        if right:
            out[s]["right_answers"] = [sum(right[s].values()), len(questions)]

    def gap(other: str) -> dict:
        gain = np.array([float(hit["graph"][q.id]) - float(hit[other][q.id]) for q in both])
        return bootstrap(lambda rows: gain[rows].mean(), kinds).as_dict()

    out["graph_minus_plain"], out["graph_minus_words"] = gap("plain"), gap("words")
    out["one_passage_lost"] = sum(hit["plain"][i] and not hit["graph"][i] for i in ids["one"])
    out["conditions"] = {
        "1 clearly better than plain": out["graph_minus_plain"]["estimate"] >= MIN_GAIN
        and out["graph_minus_plain"]["low"] > 0,
        "2 better than words": out["graph_minus_words"]["estimate"] >= MIN_OVER_WORDS,
        "3 loses at most 2 one-passage questions": out["one_passage_lost"] <= MAX_LOST,
    }
    if right:
        out["conditions"]["4 answers are not worse"] = sum(right["graph"].values()) >= sum(
            right["plain"].values()
        )
        out["earns_its_place"] = all(out["conditions"].values())
    return out


def write(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=1, ensure_ascii=False)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")
