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


def test_assistant_lock_needs_both_tags_and_frozen_questions(tmp_path):
    from lesionlab.evaluate.testlock import ASSISTANT_TEST as LOCK

    git(tmp_path, "init", "-q")
    plan = tmp_path / LOCK.plan
    prompts, asked = tmp_path / LOCK.frozen[0] / "chat.py", tmp_path / "questions" / "test.toml"
    for f, text in ((plan, "Status: APPROVED\n"), (prompts, "S = 1\n"), (asked, "a = 1\n")):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text, encoding="utf-8")
    (tmp_path / "sources").mkdir()
    (tmp_path / "sources" / "a.md").write_text("a", encoding="utf-8")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-qm", "all")
    git(tmp_path, "tag", f"{LOCK.tag}1")
    with pytest.raises(TestSetLocked, match="assistant-frozen-v1"):
        open_test_set(tmp_path, lock=LOCK)
    prompts.write_text("S = 2\n", encoding="utf-8")  # the plan's tag does not freeze the prompts
    git(tmp_path, "commit", "-qam", "tune on the development questions")
    git(tmp_path, "tag", f"{LOCK.frozen_tag}1")
    entry = open_test_set(tmp_path, lock=LOCK)
    assert (entry["plan"], entry["frozen"]) == (f"{LOCK.tag}1", f"{LOCK.frozen_tag}1")
    asked.write_text("a = 2\n", encoding="utf-8")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-qm", "an easier question")
    with pytest.raises(TestSetLocked, match=r"test\.toml"):
        open_test_set(tmp_path, "again", LOCK)


def test_graph_questions_must_be_written_after_the_graph_is_frozen(tmp_path):
    from lesionlab.evaluate.testlock import GRAPH_TEST as LOCK

    git(tmp_path, "init", "-q")
    asked = tmp_path / LOCK.written_after[0]
    for path in (LOCK.plan, "src/lesionlab/graph/search.py", *LOCK.frozen[1:3]):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text("Status: APPROVED\n", encoding="utf-8")
    for folder in LOCK.frozen[3:]:
        (tmp_path / folder).mkdir(parents=True)
        (tmp_path / folder / "a.py").write_text("a = 1\n", encoding="utf-8")

    def save(*tags):
        git(tmp_path, "add", "-A")
        git(tmp_path, "commit", "-qm", "x", "--allow-empty")
        for tag in tags:
            git(tmp_path, "tag", tag)

    save(f"{LOCK.tag}1", f"{LOCK.frozen_tag}1")
    asked.write_text("a = 1\n", encoding="utf-8")
    save()
    with pytest.raises(TestSetLocked, match="graph-questions-v1"):
        open_test_set(tmp_path, lock=LOCK)
    save(f"{LOCK.written_tag}1")
    entry = open_test_set(tmp_path, lock=LOCK)
    assert (entry["frozen"], entry["questions"]) == (
        f"{LOCK.frozen_tag}1",
        f"{LOCK.written_tag}1",
    )
    # A graph that is changed and frozen again has seen the questions, so it may not use them.
    (tmp_path / LOCK.frozen[1]).write_text("terms that fit the questions\n", encoding="utf-8")
    save(f"{LOCK.frozen_tag}2")
    with pytest.raises(TestSetLocked, match="was there before graph-frozen-v2"):
        open_test_set(tmp_path, "again", LOCK)
