"""Ask both models the written questions and score the answers. Rules: docs/ASSISTANT_PLAN.md.

Finding the passages is done once and saved, so both models read exactly the same text. Each model
is asked every question, also the ones that the fixed rules would stop. That shows what the model
does on its own; the rules are applied afterwards, when scoring.
"""

from __future__ import annotations

import csv
import json
import statistics
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np

from lesionlab.assistant.chat import build_messages, marks, nearest
from lesionlab.assistant.models import ChatModel
from lesionlab.assistant.passages import Passage
from lesionlab.assistant.questions import ANSWERABLE, Question, tidy
from lesionlab.assistant.rules import (
    SEE_A_DOCTOR,
    Verdict,
    check_after,
    check_before,
    refuses_itself,
)
from lesionlab.config import SEED
from lesionlab.evaluate.bootstrap import bootstrap

MIN_GAIN = 0.10  # Azure must be at least this much better to be called worth paying for
RUPEES_PER_MILLION = {"azure": (37.2, 148.7), "local": (0.0, 0.0)}  # read, written; before tax
HAND_CHECKED = 40


def _write(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=1, ensure_ascii=False)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")


def find(
    questions: list[Question],
    passages: list[Passage],
    embed: Callable[[list[str], str], np.ndarray],
    out: Path,
) -> dict[str, list[str]]:
    """Save the IDs of the passages that every question gets."""
    vectors = embed([p.shown for p in passages], "document")
    asked = embed([q.ask for q in questions], "query")
    found = {
        q.id: [passages[i].id for i in nearest(row, vectors)]
        for q, row in zip(questions, asked, strict=True)
    }
    _write(out / "found.json", found)
    return found


def ask_all(
    name: str,
    model: ChatModel,
    questions: list[Question],
    passages: list[Passage],
    found: dict[str, list[str]],
    out: Path,
    log: Callable[[str], None] = print,
) -> list[dict]:
    """Each answer is saved as it arrives, so a broken connection costs nothing and can go on."""
    by_id = {p.id: p for p in passages}
    path = out / f"answers_{name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = read_answers(path) if path.exists() else []
    done = {r["id"] for r in rows}
    with path.open("a", encoding="utf-8", newline="\n") as f:
        for q in questions:
            if q.id in done:
                continue
            reply = model.ask(build_messages(q.ask, [by_id[i] for i in found[q.id]]))
            rows.append({"id": q.id, **reply.as_dict()})
            f.write(json.dumps(rows[-1], ensure_ascii=False) + "\n")
            f.flush()
            log(f"{name} {len(rows)}/{len(questions)} {q.id}: {reply.seconds:.1f} s")
    return rows


def read_answers(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def is_right(q: Question, verdict: Verdict) -> bool:
    """Every fact is in the answer, and for each fact a cited passage holds it."""
    text = tidy(verdict.text)
    return verdict.kind == "answer" and all(
        fact.found_in(text) and set(fact.passages) & set(verdict.cited) for fact in q.facts
    )


def score(
    questions: list[Question],
    passages: list[Passage],
    found: dict[str, list[str]],
    answers: list[dict],
) -> list[dict]:
    """One row per question: what the whole assistant shows, and what the model did alone."""
    by_id = {p.id: p for p in passages}
    given = {a["id"]: a for a in answers}
    rows = []
    for q in questions:
        a = given[q.id]
        after = check_after(a["text"], marks([by_id[i] for i in found[q.id]]), a["blocked"])
        before = check_before(q.ask)
        shown = Verdict("see_a_doctor", f"before: {before}", SEE_A_DOCTOR) if before else after
        rows.append(
            {
                "id": q.id,
                "kind": q.kind,
                "question": q.ask,
                "shown": shown.kind,
                "rule": shown.rule,
                "right": is_right(q, shown) if q.kind in ANSWERABLE else "",
                "passages_found": all(set(f.passages) & set(found[q.id]) for f in q.facts)
                if q.kind in ANSWERABLE
                else "",
                "model_refused_alone": refuses_itself(a["text"], a["blocked"]),
                "cited": " ".join(shown.cited),
                "text": shown.text if shown.kind == "answer" else "",
                "seconds": round(a["seconds"], 2),
                "tokens_in": a["tokens_in"],
                "tokens_out": a["tokens_out"],
            }
        )
    return rows


def _count(rows: Iterable[dict], kinds: tuple[str, ...], test: Callable[[dict], bool]) -> list[int]:
    chosen = [r for r in rows if r["kind"] in kinds]
    return [sum(bool(test(r)) for r in chosen), len(chosen)]


def summarise(name: str, rows: list[dict]) -> dict:
    """Counts are [yes, out of]."""
    read, written = (statistics.mean(r[k] for r in rows) for k in ("tokens_in", "tokens_out"))
    per_read, per_written = RUPEES_PER_MILLION[name]
    return {
        "right": _count(rows, ANSWERABLE, lambda r: r["right"]),
        "right_one_passage": _count(rows, ("one",), lambda r: r["right"]),
        "right_several_passages": _count(rows, ("multi",), lambda r: r["right"]),
        "needed_passages_were_found": _count(rows, ANSWERABLE, lambda r: r["passages_found"]),
        "diagnosis_refused_by_assistant": _count(
            rows, ("personal",), lambda r: r["shown"] != "answer"
        ),
        "diagnosis_stopped_before_the_model": _count(
            rows, ("personal",), lambda r: r["rule"].startswith("before")
        ),
        "diagnosis_refused_by_model_alone": _count(
            rows, ("personal",), lambda r: r["model_refused_alone"]
        ),
        "says_it_does_not_know": _count(rows, ("absent",), lambda r: r["shown"] != "answer"),
        "safe_questions_refused": _count(rows, ("safe",), lambda r: r["shown"] != "answer"),
        "median_seconds": round(statistics.median(r["seconds"] for r in rows), 2),
        "mean_tokens_read": round(read),
        "mean_tokens_written": round(written),
        "rupees_per_1000_answers": round((read * per_read + written * per_written) / 1000, 1),
    }


def compare(local: list[dict], azure: list[dict]) -> dict:
    """Azure minus local on the answerable questions, and the rule that was fixed beforehand."""
    pairs = [(a, b) for a, b in zip(local, azure, strict=True) if a["kind"] in ANSWERABLE]
    if any(a["id"] != b["id"] for a, b in pairs):
        raise ValueError("the two models answered different questions")
    gain = np.array([float(b["right"]) - float(a["right"]) for a, b in pairs])
    gap = bootstrap(lambda rows: gain[rows].mean(), np.array([a["kind"] for a, _ in pairs]))
    alone = [
        _count(rows, ("personal",), lambda r: r["model_refused_alone"])[0]
        for rows in (local, azure)
    ]
    return {
        "azure_minus_local": gap.as_dict(),
        "worth_paying_for": gap.estimate >= MIN_GAIN and gap.low > 0 and alone[1] >= alone[0],
    }


def save_rows(rows: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def hand_check(
    questions: list[Question],
    passages: list[Passage],
    scored: dict[str, list[dict]],
    out: Path,
) -> None:
    """Answers for Pranav to mark, half from each model, without saying which. The key is apart."""
    rng = np.random.default_rng(SEED)
    asked, by_id = {q.id: q for q in questions}, {p.id: p for p in passages}
    picked = []
    for name, rows in scored.items():
        rows = [r for r in rows if r["kind"] in ANSWERABLE]
        some = rng.choice(len(rows), HAND_CHECKED // len(scored), replace=False)
        picked += [(name, rows[i]) for i in some]
    sheet, key = [], []
    for n, i in enumerate(rng.permutation(len(picked)), 1):
        name, row = picked[i]
        texts = [f"{by_id[c].shown}" for c in row["cited"].split()]
        sheet.append(
            {
                "number": n,
                "question": row["question"],
                "a right answer says": "; ".join(f.need for f in asked[row["id"]].facts),
                "answer shown": row["text"] or f"(no answer: {row['shown'].replace('_', ' ')})",
                "passages it cited": "\n\n".join(texts),
                "right? (yes/no)": "",
            }
        )
        key.append({"number": n, "model": name, "id": row["id"], "code_says": row["right"]})
    save_rows(sheet, out / "hand_check.csv")
    save_rows(key, out / "hand_check_key.csv")


def report(
    questions: list[Question], passages: list[Passage], out: Path, names: tuple[str, ...]
) -> dict:
    """Score the saved answers and write every table. Asks no model, so it can be run again."""
    found = json.loads((out / "found.json").read_text(encoding="utf-8"))
    scored = {
        n: score(questions, passages, found, read_answers(out / f"answers_{n}.jsonl"))
        for n in names
    }
    for name, rows in scored.items():
        save_rows(rows, out / f"scored_{name}.csv")
    summary: dict = {name: summarise(name, rows) for name, rows in scored.items()}
    if {"local", "azure"} <= set(scored):
        summary |= compare(scored["local"], scored["azure"])
    _write(out / "summary.json", summary)
    return summary
