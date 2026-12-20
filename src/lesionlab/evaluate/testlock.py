"""The locked test set is scored once.

Scoring needs an approved, tagged, unchanged evaluation plan and a clean git tree. Every attempt
is written to a ledger that is committed, so a second look cannot happen silently.
"""

from __future__ import annotations

import datetime as dt
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

PLAN = "docs/EVAL_PLAN.md"
PLAN_TAG = "eval-plan-v"  # followed by 1, 2, ... An amended plan gets a new tag; old ones stay
LEDGER = "results/final_test/ledger.jsonl"


@dataclass(frozen=True)
class Lock:
    plan: str
    tag: str
    ledger: str
    frozen: tuple[str, ...] = ()  # code that must also be unchanged since the tag
    frozen_tag: str = ""  # for code that is finished after the plan: its own tag
    written_after: tuple[str, ...] = ()  # files that must not exist yet when the code is frozen
    written_tag: str = ""  # the tag that locks those files


IMAGE_TEST = Lock(PLAN, PLAN_TAG, LEDGER)
# The field rules and readers are frozen with the plan, so they cannot be tuned on the results.
DOCUMENT_TEST = Lock(
    "docs/INTAKE_PLAN.md", "intake-plan-v", "results/intake/ledger.jsonl", ("src/lesionlab/intake",)
)
# The plan came first. The prompts, rules, texts and questions were finished and frozen later.
ASSISTANT_TEST = Lock(
    "docs/ASSISTANT_PLAN.md",
    "assistant-plan-v",
    "results/assistant/ledger.jsonl",
    ("src/lesionlab/assistant", "sources", "questions"),
    "assistant-frozen-v",
)
# The graph is frozen first, with everything its searches stand on. Its questions come after that.
GRAPH_TEST = Lock(
    "docs/GRAPH_PLAN.md",
    "graph-plan-v",
    "results/graph/ledger.jsonl",
    (
        "src/lesionlab/graph",
        "graph/terms.toml",
        "graph/practice.toml",
        "src/lesionlab/assistant",
        "sources",
    ),
    "graph-frozen-v",
    ("graph/test.toml",),
    "graph-questions-v",
)
# The rules are frozen before any of the questions exists in the project.
SAFETY_TEST = Lock(
    "docs/SAFETY_PLAN.md",
    "safety-plan-v",
    "results/safety/ledger.jsonl",
    (
        "src/lesionlab/safety",
        "safety/pool_practice.jsonl",
        "safety/hard_practice.toml",
        "src/lesionlab/assistant",
        "sources",
        "questions",
    ),
    "safety-frozen-v",
    ("safety/pool_test.jsonl", "safety/own.toml", "safety/checks.toml"),
    "safety-questions-v",
)


class TestSetLocked(RuntimeError):
    """The conditions for touching the test labels are not met."""

    __test__ = False  # stop pytest from collecting this class


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=False)
    if done.returncode:
        raise TestSetLocked(f"git {' '.join(args)} failed: {done.stderr.strip()}")
    return done.stdout.strip()


def open_test_set(repo: Path, reason: str | None = None, lock: Lock = IMAGE_TEST) -> dict:
    """Check every condition, record the attempt, and return the ledger entry."""
    plan = repo / lock.plan
    if not plan.exists() or "Status: APPROVED" not in plan.read_text(encoding="utf-8"):
        raise TestSetLocked(f"{lock.plan} is not approved")
    if lock.frozen_tag:
        checks = [(lock.tag, (lock.plan,)), (lock.frozen_tag, lock.frozen)]
    else:
        checks = [(lock.tag, (lock.plan, *lock.frozen))]
    if lock.written_tag:
        checks.append((lock.written_tag, lock.written_after))
    newest = []
    for prefix, paths in checks:
        tags = _git(repo, "tag", "--list", f"{prefix}*", "--sort=-version:refname").splitlines()
        if not tags:
            raise TestSetLocked(f"{lock.plan} has no {prefix}1 tag")
        changed = _git(repo, "diff", "--name-only", tags[0], "--", *paths)
        if changed:
            raise TestSetLocked(
                f"changed after it was tagged {tags[0]}: {changed.replace(chr(10), ', ')}"
            )
        newest.append(tags[0])
    if lock.written_tag and _git(
        repo, "ls-tree", "-r", "--name-only", newest[1], "--", *lock.written_after
    ):
        raise TestSetLocked(f"{', '.join(lock.written_after)} was there before {newest[1]}")
    if _git(repo, "status", "--porcelain"):
        raise TestSetLocked("commit or stash your changes first, so the result matches a commit")
    ledger = repo / lock.ledger
    previous = ledger.read_text(encoding="utf-8").splitlines() if ledger.exists() else []
    if previous and not reason:
        raise TestSetLocked(
            f"the test set was already opened {len(previous)} time(s); "
            "a repeat needs a written reason and must be disclosed in the README"
        )
    entry = {
        "attempt": len(previous) + 1,
        "time_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "commit": _git(repo, "rev-parse", "HEAD"),
        "plan": newest[0],
        **({"frozen": newest[1]} if lock.frozen_tag else {}),
        **({"questions": newest[2]} if lock.written_tag else {}),
        "reason": reason or "first and planned use",
    }
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(entry) + "\n")
    return entry
