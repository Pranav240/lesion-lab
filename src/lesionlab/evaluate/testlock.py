"""The locked test set is scored once.

Scoring needs an approved, tagged, unchanged evaluation plan and a clean git tree. Every attempt
is written to a ledger that is committed, so a second look cannot happen silently.
"""

from __future__ import annotations

import datetime as dt
import json
import subprocess
from pathlib import Path

PLAN = "docs/EVAL_PLAN.md"
PLAN_TAG = "eval-plan-v"  # followed by 1, 2, ... An amended plan gets a new tag; old ones stay
LEDGER = "results/final_test/ledger.jsonl"


class TestSetLocked(RuntimeError):
    """The conditions for touching the test labels are not met."""

    __test__ = False  # stop pytest from collecting this class


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=False)
    if done.returncode:
        raise TestSetLocked(f"git {' '.join(args)} failed: {done.stderr.strip()}")
    return done.stdout.strip()


def open_test_set(repo: Path, reason: str | None = None) -> dict:
    """Check every condition, record the attempt, and return the ledger entry."""
    plan = repo / PLAN
    if not plan.exists() or "Status: APPROVED" not in plan.read_text(encoding="utf-8"):
        raise TestSetLocked(f"{PLAN} is not approved")
    tags = _git(repo, "tag", "--list", f"{PLAN_TAG}*", "--sort=-version:refname").splitlines()
    if not tags:
        raise TestSetLocked(f"the plan has no {PLAN_TAG}1 tag")
    if _git(repo, "diff", "--name-only", tags[0], "--", PLAN):
        raise TestSetLocked(f"{PLAN} changed after it was tagged {tags[0]}")
    if _git(repo, "status", "--porcelain"):
        raise TestSetLocked("commit or stash your changes first, so the result matches a commit")
    ledger = repo / LEDGER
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
        "plan": tags[0],
        "reason": reason or "first and planned use",
    }
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(entry) + "\n")
    return entry
