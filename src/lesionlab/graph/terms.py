"""The terms, the links between them, and the checks that keep both true to the passages."""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from lesionlab.assistant.passages import Passage
from lesionlab.assistant.questions import tidy
from lesionlab.config import REPO_ROOT

FOLDER = REPO_ROOT / "graph"


@dataclass(frozen=True)
class Term:
    name: str
    names: tuple[str, ...] = ()
    explained: tuple[str, ...] = ()  # passages that say what it is

    @cached_property
    def pattern(self) -> re.Pattern[str]:
        longest_first = sorted({self.name, *self.names}, key=len, reverse=True)
        # No plural after a short last word: "stage is" is not "stage i".
        ways = [
            re.escape(n) + ("(?:e?s)?" if len(n.split()[-1]) > 2 else "") for n in longest_first
        ]
        return re.compile(rf"(?<!\w)(?:{'|'.join(ways)})(?!\w)")


@dataclass(frozen=True)
class Link:
    start: str
    how: str
    end: str
    passage: str  # the passage that says so


def load(folder: Path = FOLDER) -> tuple[list[Term], list[Link]]:
    raw = tomllib.loads((folder / "terms.toml").read_text(encoding="utf-8"))
    terms = [
        Term(name, tuple(t["names"]), tuple(t["explained"])) for name, t in raw["terms"].items()
    ]
    return terms, [Link(*row) for row in raw["links"]["all"]]


def searched(passage: Passage) -> str:
    """Where terms are looked for. The page's title is left out: it says "melanoma" 47 times."""
    return tidy(f"{passage.heading}\n{passage.text}")


def mentioned(text: str, terms: list[Term]) -> list[str]:
    """The terms in a text that is already tidy. A term inside a longer one counts as well."""
    return [t.name for t in terms if t.pattern.search(text)]


def problems(terms: list[Term], links: list[Link], passages: list[Passage]) -> list[str]:
    """Every way in which the terms and links do not fit the passages."""
    holds = {p.id: set(mentioned(searched(p), terms)) for p in passages}
    known, found = {t.name for t in terms}, []
    for t in terms:
        if not any(t.name in names for names in holds.values()):
            found.append(f"no passage holds '{t.name}'")
        found += [
            f"{pid} does not hold '{t.name}', so it cannot explain it"
            for pid in t.explained
            if t.name not in holds.get(pid, ())
        ]
    for link in links:
        ends = {link.start, link.end}
        found += [f"unknown term '{n}'" for n in sorted(ends - known)]
        missing = (ends & known) - holds.get(link.passage, set())
        found += [f"{link.passage} does not hold '{n}', so it cannot link it" for n in missing]
    pairs = [(link.start, link.end, link.how) for link in links]
    found += [f"linked twice: {p}" for p in sorted({p for p in pairs if pairs.count(p) > 1})]
    return found
