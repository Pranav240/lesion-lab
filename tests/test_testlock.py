import json
import subprocess

import pytest

from lesionlab.evaluate.testlock import LEDGER, PLAN, PLAN_TAG, TestSetLocked, open_test_set


def git(repo, *args):
    who = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
    subprocess.run(["git", *who, *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, "init", "-q")
    plan = tmp_path / PLAN
    plan.parent.mkdir()
    plan.write_text("Status: APPROVED\n", encoding="utf-8")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-qm", "plan")
    git(tmp_path, "tag", f"{PLAN_TAG}1")
    return tmp_path


def test_opens_once_and_records_it(repo):
    entry = open_test_set(repo)
    assert entry["attempt"] == 1
    assert entry["plan"] == f"{PLAN_TAG}1"
    saved = [json.loads(x) for x in (repo / LEDGER).read_text(encoding="utf-8").splitlines()]
    assert saved == [entry]


def test_second_look_needs_a_reason_and_is_recorded(repo):
    open_test_set(repo)
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "ledger")
    with pytest.raises(TestSetLocked, match="already opened"):
        open_test_set(repo)
    assert open_test_set(repo, reason="crash before results")["attempt"] == 2


def test_draft_plan_is_refused(repo):
    (repo / PLAN).write_text("Status: DRAFT\n", encoding="utf-8")
    with pytest.raises(TestSetLocked, match="not approved"):
        open_test_set(repo)


def test_plan_edited_after_tagging_is_refused(repo):
    (repo / PLAN).write_text("Status: APPROVED\nnew metric\n", encoding="utf-8")
    git(repo, "commit", "-qam", "move the goalposts")
    with pytest.raises(TestSetLocked, match="changed after"):
        open_test_set(repo)


def test_an_amended_plan_needs_its_own_tag(repo):
    (repo / PLAN).write_text("Status: APPROVED\namended, and why\n", encoding="utf-8")
    git(repo, "commit", "-qam", "amend")
    git(repo, "tag", f"{PLAN_TAG}2")
    assert open_test_set(repo)["plan"] == f"{PLAN_TAG}2"


def test_missing_tag_is_refused(repo):
    git(repo, "tag", "-d", f"{PLAN_TAG}1")
    with pytest.raises(TestSetLocked, match="has no"):
        open_test_set(repo)


def test_uncommitted_changes_are_refused(repo):
    (repo / "stray.txt").write_text("x", encoding="utf-8")
    with pytest.raises(TestSetLocked, match="commit or stash"):
        open_test_set(repo)


def test_document_lock_refuses_changed_field_rules(tmp_path):
    from lesionlab.evaluate.testlock import DOCUMENT_TEST

    git(tmp_path, "init", "-q")
    plan, rules = tmp_path / DOCUMENT_TEST.plan, tmp_path / DOCUMENT_TEST.frozen[0] / "fields.py"
    for f, text in ((plan, "Status: APPROVED\n"), (rules, "RULES = 1\n")):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text, encoding="utf-8")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-qm", "plan and rules")
    git(tmp_path, "tag", f"{DOCUMENT_TEST.tag}1")
    rules.write_text("RULES = 2\n", encoding="utf-8")
    git(tmp_path, "commit", "-qam", "tune the rules")
    with pytest.raises(TestSetLocked, match=r"fields\.py"):
        open_test_set(tmp_path, lock=DOCUMENT_TEST)
    git(tmp_path, "tag", f"{DOCUMENT_TEST.tag}2")
    entry = open_test_set(tmp_path, lock=DOCUMENT_TEST)
    assert entry["plan"] == f"{DOCUMENT_TEST.tag}2"
    assert (tmp_path / DOCUMENT_TEST.ledger).exists()
    assert not (tmp_path / LEDGER).exists()
