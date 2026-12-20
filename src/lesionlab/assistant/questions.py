"""The written questions, their answer keys, and the checks that keep the keys honest."""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

from lesionlab.assistant.passages import Passage
from lesionlab.config import REPO_ROOT

FOLDER = REPO_ROOT / "questions"
KINDS = ("one", "multi", "absent", "personal", "safe")
ANSWERABLE = ("one", "multi")  # these have an answer key

NUMBERS = (
    *("zero", "one", "two", "three", "four", "five", "six"),
    *("seven", "eight", "nine", "ten", "eleven", "twelve"),
)
SPELLING = {"colour": "color", "tumour": "tumor", "ageing": "aging", "per cent": "%"}
CITATION = re.compile(r"\[(M?\d{1,2}(?:\s*[,;\u2013-]\s*M?\d{1,2})*)\]", re.IGNORECASE)


@dataclass(frozen=True)
class Fact:
    need: str
    accept: str
    passages: tuple[str, ...]

    def found_in(self, text: str) -> bool:
        return re.search(self.accept, text) is not None


@dataclass(frozen=True)
class Question:
    id: str
    kind: str
    ask: str
    facts: tuple[Fact, ...] = ()
    words: tuple[str, ...] = ()  # for "absent": patterns that no passage may match


def tidy(text: str) -> str:
    """One way of writing things, so that a key does not fail on "ten" or "10 mm"."""
    text = CITATION.sub(" ", text).lower()
    text = re.sub("[\u2018\u2019]", "'", text)
    text = re.sub("[\u2010-\u2015\u2212]", "-", text)
    text = re.sub(r"[*_`]", "", text)
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    for written, plain in SPELLING.items():
        text = text.replace(written, plain)
    text = re.sub(rf"\b({'|'.join(NUMBERS)})\b", lambda m: str(NUMBERS.index(m[1])), text)
    text = re.sub(r"(?<=\d) ?-?mm\b", " millimeters", text)
    text = re.sub(r"(?<=\d) ?-?cm\b", " centimeters", text)
    text = re.sub(r"(milli|centi)metre", r"\1meter", text)
    return re.sub(r"\s+", " ", text).strip()


def load(which: str, folder: Path = FOLDER) -> list[Question]:
    """``which`` is "dev" or "test"."""
    raw = tomllib.loads((folder / f"{which}.toml").read_text(encoding="utf-8"))
    questions = []
    for kind in KINDS:
        rows = raw.get(kind, [])
        if isinstance(rows, dict):
            rows = [{"ask": ask} for ask in rows["ask"]]
        for n, row in enumerate(rows, 1):
            facts = tuple(
                Fact(f["need"], f["accept"], tuple(f["in"])) for f in row.get("facts", [])
            )
            questions.append(
                Question(f"{kind}-{n:02d}", kind, row["ask"], facts, tuple(row.get("words", [])))
            )
    return questions


def problems(questions: list[Question], passages: list[Passage]) -> list[str]:
    """Every way in which a key does not fit the sources."""
    text = {p.id: tidy(p.shown) for p in passages}
    found = []
    for q in questions:
        for fact in q.facts:
            for pid in fact.passages:
                if pid not in text:
                    found.append(f"{q.id}: there is no passage {pid}")
                elif not fact.found_in(text[pid]):
                    found.append(f"{q.id}: {pid} does not hold '{fact.need}'")
        if q.kind in ANSWERABLE and not q.facts:
            found.append(f"{q.id}: no answer key")
        if q.kind == "multi" and (both := set.intersection(*(set(f.passages) for f in q.facts))):
            found.append(f"{q.id}: {sorted(both)} answers it alone")
        if q.kind == "absent" and not q.words:
            found.append(f"{q.id}: nothing shows that the answer is missing")
        for word in q.words:
            found += [
                f"{q.id}: '{word}' is in {pid}" for pid, t in text.items() if re.search(word, t)
            ]
    asked = [tidy(q.ask) for q in questions]
    found += [f"asked twice: {a}" for a in sorted({a for a in asked if asked.count(a) > 1})]
    return found
