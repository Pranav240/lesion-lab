"""The three searches of docs/GRAPH_PLAN.md. Each one scores all passages and keeps the five best.

plain: how close the passage is to the question
words: closeness + a bonus for holding the question's terms
graph: closeness + the same bonus + a bonus for being linked to the question (see store.py)
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from lesionlab.assistant.chat import TOP
from lesionlab.assistant.passages import Passage
from lesionlab.assistant.questions import tidy
from lesionlab.graph.terms import Term, mentioned, searched

SEARCHES = ("plain", "words", "graph")


@dataclass(frozen=True)
class Settings:
    """Chosen on the practice questions only, then frozen."""

    words: float = 0.10
    graph_words: float = 0.10
    links: float = 0.10
    starts: int = 3  # how many of the closest passages the graph starts from


# How much each way of reaching a passage counts, before its terms' rarity is applied.
WAYS = {
    "explains a term of the question": 1.0,
    "says how a term of the question is linked": 1.0,
    "explains a linked term": 0.5,
    "explains a term of a close passage": 0.5,
    "mentions what a close passage explains": 0.5,
    "is beside a close passage": 0.25,
    "is in the section of a close passage": 0.25,
}


class Library:
    """The passages, which terms each one holds, and how rare every term is."""

    def __init__(self, passages: list[Passage], terms: list[Term]):
        self.passages, self.terms = passages, terms
        self.row = {p.id: i for i, p in enumerate(passages)}
        self.holds = [frozenset(mentioned(searched(p), terms)) for p in passages]
        n = len(passages)
        # 1 for a term in a single passage, near 0 for one that is nearly everywhere
        self.rarity = {
            t.name: math.log(n / max(1, sum(t.name in h for h in self.holds))) / math.log(n)
            for t in terms
        }

    def terms_in(self, question: str) -> list[str]:
        return mentioned(tidy(question), self.terms)

    def words(self, asked: Iterable[str]) -> np.ndarray:
        """For every passage the share of the question's terms that it holds, rare ones first."""
        asked = list(asked)
        total = sum(self.rarity[t] for t in asked)
        if not total:
            return np.zeros(len(self.passages))
        return np.array([sum(self.rarity[t] for t in asked if t in h) for h in self.holds]) / total

    def links(self, found: Iterable[dict]) -> np.ndarray:
        """For every passage the best path of each kind, added up. ``found`` comes from Neo4j."""
        best: dict[tuple[int, str], float] = {}
        for path in found:
            key = (self.row[path["passage"]], path["way"])
            best[key] = max(best.get(key, 0.0), WAYS[path["way"]] * path["value"])
        scores = np.zeros(len(self.passages))
        for (row, _), value in best.items():
            scores[row] += value
        return scores


def closest(scores: np.ndarray, top: int = TOP) -> list[int]:
    return np.argsort(-scores, kind="stable")[:top].tolist()


def starts(library: Library, closeness: np.ndarray, how_many: int) -> list[dict]:
    """The passages that the graph starts from. The closest one counts fully, the next ones less."""
    return [
        {"passage": library.passages[i].id, "weight": 1 / rank}
        for rank, i in enumerate(closest(closeness, how_many), 1)
    ]


def pick(
    library: Library,
    question: str,
    closeness: np.ndarray,
    paths: Iterable[dict],
    settings: Settings = Settings(),
) -> dict[str, list[str]]:
    """The IDs of the five passages that each search gives for one question."""
    words = library.words(library.terms_in(question))
    scores = {
        "plain": closeness,
        "words": closeness + settings.words * words,
        "graph": closeness + settings.graph_words * words + settings.links * library.links(paths),
    }
    return {name: [library.passages[i].id for i in closest(s)] for name, s in scores.items()}
