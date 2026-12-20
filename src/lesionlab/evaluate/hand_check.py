"""Compare Pranav's 40 marks with the scoring code, as docs/ASSISTANT_PLAN.md asks.

``python -m lesionlab.evaluate.hand_check marks.txt`` reads lines such as "7 no (wrong page cited)".
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

from lesionlab.config import REPO_ROOT

FOLDER = REPO_ROOT / "results" / "assistant" / "test"
MUST_AGREE = 36  # below this, every answerable answer is marked by hand
LINE = re.compile(r"^\s*(\d+)[\s.:]+(yes|no)\b\s*(?:\((.*)\))?\s*$", re.IGNORECASE)


def read_marks(text: str, how_many: int) -> dict[int, tuple[bool, str]]:
    """Every answer needs exactly one mark."""
    marks: dict[int, tuple[bool, str]] = {}
    for line in text.splitlines():
        if m := LINE.match(line):
            if int(m[1]) in marks:
                raise ValueError(f"answer {m[1]} is marked twice")
            marks[int(m[1])] = (m[2].lower() == "yes", m[3] or "")
    if missing := sorted(set(range(1, how_many + 1)) ^ set(marks)):
        raise ValueError(f"no mark, or no such answer: {missing}")
    return marks


def compare(marks: dict[int, tuple[bool, str]], key: list[dict]) -> dict:
    """Counts are [yes, out of]. Numbers are those on the sheet."""
    code = {int(k["number"]): k["code_says"] == "True" for k in key}
    agree = [n for n in code if code[n] == marks[n][0]]
    models = {k["model"] for k in key}
    return {
        "agree": [len(agree), len(code)],
        "must_agree": MUST_AGREE,
        "code_can_be_trusted": len(agree) >= MUST_AGREE,
        "code_says_right_hand_says_not": [n for n in code if code[n] and not marks[n][0]],
        "hand_says_right_code_says_not": [n for n in code if not code[n] and marks[n][0]],
        "right_by_hand": {
            m: [sum(marks[n][0] for n in rows), len(rows)]
            for m in sorted(models)
            if (rows := [int(k["number"]) for k in key if k["model"] == m])
        },
    }


def main(marks_file: str, folder: Path = FOLDER) -> dict:
    def rows(name: str) -> list[dict]:
        with (folder / name).open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    key, sheet = rows("hand_check_key.csv"), rows("hand_check.csv")
    marks = read_marks(Path(marks_file).read_text(encoding="utf-8"), len(key))
    with (folder / "hand_check_marks.csv").open("w", encoding="utf-8", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["number", "question", "right", "note"])
        for row in sheet:
            right, note = marks[int(row["number"])]
            out.writerow([row["number"], row["question"], "yes" if right else "no", note])
    result = compare(marks, key)
    text = json.dumps(result, indent=1) + "\n"
    (folder / "hand_check.json").write_text(text, encoding="utf-8", newline="\n")
    return result


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1]), indent=1))
