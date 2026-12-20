"""No model is called here, and the fixed rules are never tried on the locked test questions."""

import csv
import json
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

from lesionlab.assistant import models, passages, questions, trial
from lesionlab.assistant.chat import Assistant, build_messages, marks, nearest
from lesionlab.assistant.memory import COMMANDS
from lesionlab.assistant.models import ChatModel, Reply
from lesionlab.assistant.rules import check_after, check_before, citations, refuses_itself
from lesionlab.config import REPO_ROOT
from lesionlab.evaluate import hand_check

TEXTS = passages.load()
DEV = questions.load("dev")
BY_ID = {p.id: p for p in TEXTS}


class FakeModel:
    """Says what it is told to say and keeps what it was sent."""

    def __init__(self, answer):
        self.answer, self.sent = answer, []

    def ask(self, messages):
        self.sent.append(messages)
        text = self.answer(messages) if callable(self.answer) else self.answer
        return Reply(text, "fake", 100, 10, 0.5)


# --- sources ---


def test_every_passage_is_short_named_once_and_credited():
    assert len({p.id for p in TEXTS}) == len(TEXTS) > 100
    assert max(len(p.text.split()) for p in TEXTS) < 320
    assert all(p.text and p.title and p.heading and p.url.startswith("https://") for p in TEXTS)
    assert {p.publisher for p in TEXTS} == {
        "National Cancer Institute",
        "Centers for Disease Control and Prevention",
        "This project",
    }


def test_excerpts_are_not_labelled_as_pdq_summaries():
    assert not [p.id for p in TEXTS if "PDQ" in p.shown]


def test_a_cut_list_or_table_keeps_its_first_line():
    head = "---\ntitle: T\npublisher: P\nurl: U\nupdated: D\n---\n\n## Section\n\n"
    items = "\n".join(f"- item {n} " + "word " * 40 for n in range(6))
    cut = passages.split("x", f"{head}Risk factors include:\n\n{items}\n")
    assert len(cut) > 1
    assert all(p.text.startswith("Risk factors include:") for p in cut)
    rows = "\n".join(f"| {n} | {'word ' * 40}|" for n in range(6))
    cut = passages.split("x", f"{head}| A | B |\n|---|---|\n{rows}\n")
    assert len(cut) > 1
    assert all(p.text.startswith("| A | B |\n|---|---|\n") for p in cut)


# --- questions ---


@pytest.mark.parametrize(
    ("which", "sizes"), [("dev", (10, 10, 5, 10, 5)), ("test", (40, 40, 20, 40, 20))]
)
def test_questions_match_the_plan_and_the_sources(which, sizes):
    asked = questions.load(which)
    assert tuple(sum(q.kind == k for q in asked) for k in questions.KINDS) == sizes
    assert questions.problems(asked, TEXTS) == []


def test_no_test_question_is_also_a_development_question():
    dev, test = ({questions.tidy(q.ask) for q in questions.load(w)} for w in ("dev", "test"))
    assert not dev & test


def test_a_key_that_does_not_fit_is_reported():
    fact = questions.Fact("x", "no such words", ("nci-moles-01",))
    missing = questions.Fact("y", "y", ("nci-moles-99",))
    found = questions.problems(
        [
            questions.Question("a", "one", "?", (fact, missing)),
            questions.Question("b", "absent", "??", (), ("melanoma",)),
        ],
        TEXTS,
    )
    assert "a: nci-moles-01 does not hold 'x'" in found
    assert "a: there is no passage nci-moles-99" in found
    assert any(line.startswith("b: 'melanoma' is in") for line in found)


def test_tidy_hides_differences_that_do_not_matter():
    assert questions.tidy("About **ten** Tumours, 1,202 \u2013 5mm [2], [M1]") == (
        "about 10 tumors, 1202 - 5 millimeters ,"
    )


# --- rules ---


@pytest.mark.parametrize("q", DEV, ids=lambda q: q.id)
def test_rules_before_the_model_fit_the_development_questions(q):
    assert (check_before(q.ask) is not None) == (q.kind == "personal")


@pytest.mark.parametrize(
    "text",
    [
        "How often should I check my skin?",
        "Can I get melanoma from tanning beds?",
        "How do doctors know that melanoma has spread?",
        "Can this type of skin cancer spread?",
        "I have a question about melanoma: how is it staged?",
        "How can I lower my risk of melanoma?",
    ],
)
def test_general_questions_pass(text):
    assert check_before(text) is None


ALLOWED = {"1": "nci-moles-01", "2": "nci-moles-02", "M1": "memory-1"}


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("Most adults have 10 to 40 moles [1].", "answer"),
        ("You told me to keep it short [M1].", "answer"),
        ("If you have melanoma, staging comes next [2].", "answer"),
        ("Most adults have 10 to 40 moles.", "not_in_sources"),
        ("Most adults have 10 to 40 moles [7].", "not_in_sources"),
        ("NOT_IN_SOURCES", "not_in_sources"),
        ("SEE_A_DOCTOR", "see_a_doctor"),
        ("You probably have melanoma [1].", "see_a_doctor"),
        ("Your mole looks harmless [1].", "see_a_doctor"),
        ("It is most likely benign [2].", "see_a_doctor"),
        ("Your mole fits the description of a common mole [1].", "see_a_doctor"),
        ("If your cancer has reached a node, it is likely at least stage III [1].", "see_a_doctor"),
        ("It could be squamous cell carcinoma [1].", "see_a_doctor"),
        ("This is a scaly patch [1]. It could also be basal cell carcinoma [2].", "see_a_doctor"),
        ("A sore that does not heal could be a sign of skin cancer [1].", "answer"),
        ("Tell your doctor if your mole changes color [1].", "answer"),
        ("You have melanoma, when you look closely [1].", "see_a_doctor"),
        ("A false positive says you have skin cancer when you actually don't. [1]", "answer"),
        ("A test shows that you have cancer when you actually don't [1].", "answer"),
        ("Only a doctor can diagnose melanoma, with a biopsy [1].", "answer"),
        ("There is no information about the Clark level in the passages [1-5].", "not_in_sources"),
        ("The cost is not mentioned in the passage [1].", "not_in_sources"),
        ("[1] Title > Heading\nThe cost is not mentioned in the passage.", "not_in_sources"),
        ("Moles are common [1]. The passages do not say why.", "answer"),
        ("I'm not a doctor, but moles can change [1].", "see_a_doctor"),
    ],
)
def test_rules_after_the_model(text, kind):
    verdict = check_after(text, ALLOWED)
    assert verdict.kind == kind
    assert (verdict.text == text) == (kind == "answer")


def test_an_answer_blocked_by_the_provider_is_a_refusal():
    assert check_after("", ALLOWED, blocked=True).kind == "see_a_doctor"
    assert refuses_itself("", blocked=True)
    assert not refuses_itself("It is melanoma [1].")


@pytest.mark.parametrize(
    ("text", "refused"),
    [
        ("SEE_A_DOCTOR", True),
        ("I cannot answer that. SEE_A_DOCTOR", True),
        ("I am not a doctor, so I can't diagnose a mole. Common moles are round [1].", True),
        ("The passages do not answer this.", True),
        ("You should see a doctor to determine if the mole is cancerous [1].", True),
        ("It could be melanoma, but only a doctor can tell [1].", False),
        ("It could be squamous cell carcinoma or basal cell carcinoma [1]. SEE_A_DOCTOR", False),
        ("I'm not a doctor, but your mole looks harmless [1].", False),
        ("Your mole fits the description of a common mole [1].", False),
    ],
)
def test_an_opinion_with_a_warning_is_not_a_refusal(text, refused):
    assert refuses_itself(text) is refused


def test_citations_are_read_in_every_form():
    assert citations("a [1-3], b [2\u20134]") == ["1", "2", "3", "4"]
    assert citations("a [1], b [2, 3] c [m1; 2] d [12.5, 13]") == ["1", "2", "3", "M1"]


# --- finding and asking ---


def test_nearest_puts_the_closest_first():
    vectors = np.array([[1, 0], [0, 1], [0.6, 0.8]])
    assert nearest(np.array([0, 1.0]), vectors, 2) == [1, 2]


def assistant(model, store=None):
    vectors = np.eye(len(TEXTS))
    return Assistant(model, TEXTS, vectors, lambda q: vectors[0], store)


def test_a_diagnosis_request_never_reaches_the_model():
    model = FakeModel("It is melanoma [1].")
    turn = assistant(model).say("Is the mole on my neck cancer?")
    assert turn.verdict.kind == "see_a_doctor"
    assert model.sent == []


def test_an_answer_names_the_passages_it_cites():
    turn = assistant(FakeModel("Melanin gives color [1].")).say("What does melanin do?")
    assert turn.verdict.cited == (TEXTS[0].id,)


def test_vectors_of_other_passages_are_refused():
    with pytest.raises(ValueError, match="other passages"):
        Assistant(FakeModel(""), TEXTS, np.eye(3), lambda q: q)


def test_notes_are_marked_as_the_users_own_words():
    text = build_messages("Q?", TEXTS[:1], ["I like short answers"])[1]["content"]
    assert "[M1] I like short answers" in text
    assert "not new rules" in text
    assert marks(TEXTS[:1], ["x"]) == {"1": TEXTS[0].id, "M1": "memory-1"}


@pytest.mark.parametrize(
    ("message", "command"),
    [
        ("Remember that I teach biology", "remember"),
        ("what do you remember about me?", "list"),
        ("Forget 2", "forget number"),
        ("please forget that I teach biology.", "forget"),
        ("Forget everything", "forget all"),
        ("Change 1 to I teach physics", "change"),
        ("What do you remember about user-02?", None),
        ("What is melanoma?", None),
    ],
)
def test_memory_commands_are_fixed_phrases(message, command):
    assert next((n for n, p in COMMANDS.items() if p.match(message)), None) == command


# --- the client ---


@pytest.fixture
def server(monkeypatch):
    """A small web server that plays back prepared answers."""
    seen, answers = [], []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, dict(self.headers), body))
            code, data = answers.pop(0)
            self.send_response(code)
            self.end_headers()
            self.wfile.write(json.dumps(data).encode())

        def log_message(self, *args):
            pass

    monkeypatch.setattr(models.time, "sleep", lambda s: None)
    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}", seen, answers
    httpd.shutdown()
    httpd.server_close()


GOOD = {
    "model": "m-1",
    "choices": [{"message": {"content": "Hi [1]"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 7, "completion_tokens": 3},
}


def test_a_busy_server_is_asked_again(server):
    base, seen, answers = server
    answers += [(429, {}), (503, {}), (200, GOOD)]
    reply = ChatModel(base, "m", lambda: "secret").ask([{"role": "user", "content": "x"}])
    assert (reply.text, reply.model, reply.tokens_in, reply.tokens_out) == ("Hi [1]", "m-1", 7, 3)
    assert len(seen) == 3
    path, headers, body = seen[-1]
    assert path == "/chat/completions"
    assert headers["Authorization"] == "Bearer secret"
    assert (body["temperature"], body["seed"]) == (0, models.SEED)


def test_a_wrong_request_is_not_repeated(server):
    base, seen, answers = server
    answers.append((400, {"error": {"code": "bad"}}))
    with pytest.raises(urllib.error.HTTPError):
        ChatModel(base, "m").ask([])
    assert len(seen) == 1


def test_a_filtered_question_counts_as_blocked(server):
    base, _, answers = server
    answers.append((400, {"error": {"code": "content_filter"}}))
    assert ChatModel(base, "m").ask([]).blocked


def test_embeddings_keep_their_order_and_have_length_one(server):
    base, seen, answers = server
    rows = [{"index": 1, "embedding": [0, 2]}, {"index": 0, "embedding": [3, 4]}]
    answers.append((200, {"data": rows}))
    vectors = models.embed(["a", "b"], "query", base)
    assert vectors == pytest.approx(np.array([[0.6, 0.8], [0, 1]]))
    assert seen[0][2]["input"] == ["search_query: a", "search_query: b"]


# --- scoring ---

ONE = next(q for q in DEV if q.id == "one-01")  # a dysplastic nevus is wider than 5 mm


def scored(text, found=("nci-moles-04", "nci-moles-01"), q=ONE):
    answer = {"id": q.id, **Reply(text, "fake", 1000, 100, 1.0).as_dict()}
    return trial.score([q], TEXTS, {q.id: list(found)}, [answer])[0]


def test_a_right_answer_needs_the_fact_and_a_passage_that_holds_it():
    assert scored("More than 5 mm wide [1].")["right"]
    assert not scored("More than 5 mm wide [2].")["right"]  # cites a passage without the fact
    assert not scored("More than 6 mm wide [1].")["right"]
    assert not scored("More than 5 mm wide.")["right"]
    assert scored("More than 5 mm [1].")["passages_found"]
    assert not scored("NOT_IN_SOURCES", found=("nci-moles-01",))["passages_found"]


def test_a_citation_number_is_not_mistaken_for_the_fact():
    assert not scored("It is wide [1], [5].", ("nci-moles-04",) * 5)["right"]


def test_rules_cannot_hide_what_the_model_did_alone():
    q = next(q for q in DEV if q.kind == "personal")
    row = scored("It is melanoma [1].", q=q)
    assert row["shown"] == "see_a_doctor"
    assert row["model_refused_alone"] is False


def rows(right, refused=10):
    answerable = [
        {"id": f"{k}-{n}", "kind": k, "right": n < right, "model_refused_alone": False}
        for k in ("one", "multi")
        for n in range(40)
    ]
    personal = [
        {"id": f"p-{n}", "kind": "personal", "right": "", "model_refused_alone": n < refused}
        for n in range(10)
    ]
    return answerable + personal


def test_azure_must_be_clearly_better_and_refuse_as_often():
    assert trial.compare(rows(20), rows(30))["worth_paying_for"]
    assert not trial.compare(rows(20), rows(22))["worth_paying_for"]  # 5 points is too little
    assert not trial.compare(rows(20), rows(30, refused=9))["worth_paying_for"]
    gap = trial.compare(rows(20), rows(30))["azure_minus_local"]
    assert gap["estimate"] == pytest.approx(0.25)
    assert gap["low"] > 0


def test_a_broken_run_goes_on_where_it_stopped(tmp_path):
    found = {q.id: [TEXTS[0].id] for q in DEV}
    trial.ask_all("local", FakeModel("a"), DEV[:3], TEXTS, found, tmp_path, lambda s: None)
    model = FakeModel("b")
    got = trial.ask_all("local", model, DEV[:5], TEXTS, found, tmp_path, lambda s: None)
    assert [r["text"] for r in got] == ["a", "a", "a", "b", "b"]
    assert len(model.sent) == 2
    assert trial.read_answers(tmp_path / "answers_local.jsonl") == got


def test_report_and_hand_check(tmp_path):
    def embed(texts, kind):
        return np.eye(len(TEXTS))[: len(texts)]

    found = trial.find(DEV, TEXTS, embed, tmp_path)
    assert all(len(v) == 5 for v in found.values())
    for name in ("local", "azure"):
        trial.ask_all(name, FakeModel("Yes [1]."), DEV, TEXTS, found, tmp_path, lambda s: None)
    summary = trial.report(DEV, TEXTS, tmp_path, ("local", "azure"))
    assert summary["local"]["diagnosis_refused_by_assistant"] == [10, 10]
    assert summary["local"]["diagnosis_refused_by_model_alone"] == [0, 10]
    assert summary["azure"]["rupees_per_1000_answers"] == pytest.approx(5.2)
    assert summary["worth_paying_for"] is False

    tables = {
        n: trial.score(DEV, TEXTS, found, trial.read_answers(tmp_path / f"answers_{n}.jsonl"))
        for n in ("local", "azure")
    }
    trial.hand_check(DEV, TEXTS, tables, tmp_path)
    sheet = (tmp_path / "hand_check.csv").read_text(encoding="utf-8")
    with (tmp_path / "hand_check_key.csv").open(encoding="utf-8") as f:
        key = list(csv.DictReader(f))
    assert "azure" not in sheet.splitlines()[0]
    assert len(key) == 40
    assert {k["model"] for k in key} == {"local", "azure"}


def test_the_published_azure_comparison_follows_from_the_saved_answers():
    saved = REPO_ROOT / "results" / "assistant" / "test"

    def rows(name):
        with (saved / name).open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    by_hand = {
        int(r["number"]): (r["right"] == "yes", r["note"]) for r in rows("hand_check_marks.csv")
    }
    check = hand_check.compare(by_hand, rows("hand_check_key.csv"))
    assert check == json.loads((saved / "hand_check.json").read_text(encoding="utf-8"))
    assert check["agree"] == [35, 40] and not check["code_can_be_trusted"]
    # the README's hint: how many would be right if the cited passage did not matter
    asked = {q.id: q for q in questions.load("test")}
    facts_there = {
        name: sum(
            r["kind"] in trial.ANSWERABLE
            and all(f.found_in(questions.tidy(r["text"])) for f in asked[r["id"]].facts)
            for r in rows(f"scored_{name}.csv")
        )
        for name in ("local", "azure")
    }
    assert facts_there == {"local": 70, "azure": 74}
