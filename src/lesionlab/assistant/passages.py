"""Cut the texts in sources/ into short passages that can be found and cited."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from lesionlab.config import REPO_ROOT

SOURCES = REPO_ROOT / "sources"
MAX_WORDS = 150


@dataclass(frozen=True)
class Passage:
    id: str
    title: str
    publisher: str
    url: str
    updated: str
    heading: str
    text: str

    @property
    def shown(self) -> str:
        """What is searched, and what the model reads."""
        return f"{self.title} > {self.heading}\n{self.text}"


def _front_matter(raw: str) -> tuple[dict[str, str], str]:
    _, head, body = raw.split("---\n", 2)
    return dict(line.split(": ", 1) for line in head.strip().splitlines()), body


def _units(body: str) -> list[tuple[str, str]]:
    """The smallest parts that are never cut: (heading | text | item | row, content)."""
    units: list[tuple[str, str]] = []
    open_unit = False  # does the next plain line carry on the last unit?
    for line in body.splitlines():
        kind = "text"
        if not line.strip():
            open_unit = False
            continue
        if re.match(r"#+ ", line):
            kind = "heading"
        elif line.startswith("|"):
            kind = "row"
        elif re.match(r"([-*]|\d+\.) ", line):
            kind = "item"
        elif re.match(r"\s+- ", line) and units:  # a nested item stays with its parent
            units[-1] = (units[-1][0], f"{units[-1][1]}\n{line}")
            open_unit = True
            continue
        if kind == "text" and open_unit:
            units[-1] = (units[-1][0], f"{units[-1][1]} {line.strip()}")
        else:
            units.append((kind, line.strip()))
        open_unit = kind in ("text", "item")
    return units


def _pack(units: list[tuple[str, str]]) -> list[str]:
    """Join a section's units up to MAX_WORDS. A list or table that is cut keeps its first line."""
    parts: list[str] = []
    current: list[str] = []
    lead: list[str] = []  # repeated at the top when a list or table runs over
    rows = 0
    for i, (kind, text) in enumerate(units):
        if kind == "text":
            lead = [text] if text.endswith(":") else []
        rows = rows + 1 if kind == "row" else 0
        if rows in (1, 2):  # the column names and the line under them
            lead = [text] if rows == 1 else [*lead, text]
        size = sum(len(t.split()) for t in [*current, text])
        goes_with_next = text.endswith(":") and i + 1 < len(units)
        if goes_with_next:  # do not leave "... include:" alone at the end of a passage
            size += len(units[i + 1][1].split())
        if current and size > MAX_WORDS:
            parts.append("\n".join(current))
            current = list(lead) if kind in ("item", "row") and rows != 1 else []
        current.append(text)
    return [*parts, "\n".join(current)] if current else parts


def split(name: str, raw: str) -> list[Passage]:
    meta, body = _front_matter(raw)
    path: list[str] = []
    sections: list[tuple[str, list[tuple[str, str]]]] = []
    for kind, text in _units(body):
        if kind == "heading":
            marks, title = text.split(" ", 1)
            level = len(marks) - 2  # every text starts at "##"
            path = [*path[:level], title]
            sections.append((" > ".join(path), []))
        else:
            sections[-1][1].append((kind, text))
    texts = [(heading, part) for heading, units in sections for part in _pack(units)]
    return [
        Passage(
            id=f"{name}-{n:02d}",
            title=meta["title"],
            publisher=meta["publisher"],
            url=meta["url"],
            updated=meta["updated"],
            heading=heading,
            text=text,
        )
        for n, (heading, text) in enumerate(texts, 1)
    ]


def load(folder: Path = SOURCES) -> list[Passage]:
    """Every passage, always in the same order."""
    files = sorted(f for f in folder.glob("*.md") if f.name != "README.md")
    return [p for f in files for p in split(f.stem, f.read_text(encoding="utf-8"))]
