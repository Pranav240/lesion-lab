"""The graph, its three searches and the rules of docs/GRAPH_PLAN.md."""

import os

import numpy as np
import pytest

from lesionlab.assistant import passages
from lesionlab.graph import terms, trial
from lesionlab.graph.search import WAYS, Library, Settings, closest, pick, starts
from lesionlab.graph.terms import Link, Term

TEXTS = passages.load()
TERMS, LINKS = terms.load()
LIBRARY = Library(TEXTS, TERMS)
PRACTICE = trial.load("practice")


def test_terms_and_links_are_true_to_the_passages():
    assert terms.problems(TERMS, LINKS, TEXTS) == []
    assert len(TERMS) > 150 and len(LINKS) > 200


def test_wrong_links_are_noticed():
    wrong = [
        Link("chemotherapy", "treats", "sunburn", "nci-moles-01"),
        Link("melanoma", "is a", "nothing like this", "nci-moles-10"),
    ]
    found = " ".join(terms.problems([*TERMS, Term("unicorn")], wrong, TEXTS))
    assert "no passage holds 'unicorn'" in found
    assert "unknown term 'nothing like this'" in found
    assert "nci-moles-01 does not hold 'chemotherapy'" in found


@pytest.mark.parametrize(
    ("text", "name", "expected"),
    [
        ("stage iii melanoma", "stage iii", True),
        ("stage iii melanoma", "stage ii", False),
        ("stages iiia and iiib", "stage iii", True),
        ("which stage is it", "stage i", False),
        ("stage i melanoma", "stage i", True),
        ("many biopsies", "biopsy", True),
        ("a tan", "suntan", True),
        ("an important result", "suntan", False),
        ("the app", "mobile app", True),
        ("it appears", "mobile app", False),
    ],
)
def test_terms_are_matched_as_whole_words(text, name, expected):
    assert (name in terms.mentioned(text, TERMS)) is expected


def test_practice_questions_fit_the_sources():
    assert [sum(q.kind == k for q in PRACTICE) for k in trial.KINDS] == [10, 10, 10]
    assert trial.problems(PRACTICE, TEXTS) == []


def test_passages_are_drawn_by_lot_and_none_is_passed_over(tmp_path):
    first = {k: trial.drawn(k, TEXTS)[:3] for k in trial.KINDS}
    assert first["one"] != first["two"] != first["chain"]
    assert sorted(trial.drawn("one", TEXTS)) == sorted(p.id for p in TEXTS)

    def check(use, skip, why="only a heading"):
        rows = "".join(
            f"[[{k}]]\nask = '?'\ndrawn = '{first[k][use]}'\n"
            f"facts = [{{ need = 'x', accept = 'x', in = ['{first[k][use]}'] }}]\n"
            for k in trial.KINDS
        )
        skipped = "".join(f"{k} = [['{first[k][skip]}', '{why}']]\n" for k in trial.KINDS)
        (tmp_path / "test.toml").write_text(f"{rows}[skipped]\n{skipped}", encoding="utf-8")
        return trial.draw_problems(TEXTS, tmp_path)

    assert check(use=1, skip=0) == []
    assert len(check(use=1, skip=0, why="")) == 3
    assert "not the first 2 that were drawn" in check(use=2, skip=0)[0]  # one was passed over


@pytest.mark.skipif(not (terms.FOLDER / "test.toml").exists(), reason="not written yet")
def test_locked_questions_fit_the_sources():
    """Looks at the keys only. Nothing is searched here."""
    asked = trial.load("test")
    assert [sum(q.kind == k for q in asked) for k in trial.KINDS] == [40, 40, 40]
    assert trial.problems(asked, TEXTS) == []
    assert trial.draw_problems(TEXTS) == []


def test_rare_terms_count_more():
    assert LIBRARY.rarity["xeroderma pigmentosum"] > 0.7 > 0.2 > LIBRARY.rarity["melanoma"] > 0
    words = LIBRARY.words(["xeroderma pigmentosum", "melanoma"])
    assert words.max() == pytest.approx(1)
    assert words[LIBRARY.row["nci-moles-24"]] == pytest.approx(1)
    assert 0 < words[LIBRARY.row["nci-moles-10"]] < 0.2  # holds only "melanoma"
    assert not LIBRARY.words([]).any()


def test_links_keep_the_best_path_of_each_kind():
    ways = list(WAYS)
    paths = [
        {"passage": "nci-moles-01", "way": ways[0], "value": 0.2},
        {"passage": "nci-moles-01", "way": ways[0], "value": 0.6},
        {"passage": "nci-moles-01", "way": ways[2], "value": 0.4},
    ]
    scores = LIBRARY.links(paths)
    assert scores[LIBRARY.row["nci-moles-01"]] == pytest.approx(0.6 + 0.5 * 0.4)
    assert np.count_nonzero(scores) == 1


def test_three_searches_differ_only_by_their_bonus():
    closeness = np.linspace(0.5, 0.4, len(TEXTS))  # the first passages are the closest
    far = TEXTS[-1].id
    path = [{"passage": far, "way": next(iter(WAYS)), "value": 1.0}]
    question = "Is xeroderma pigmentosum inherited?"
    chosen = pick(LIBRARY, question, closeness, path, Settings(words=1, graph_words=0, links=1))
    assert chosen["plain"] == [p.id for p in TEXTS[:5]]
    assert "nci-moles-24" in chosen["words"] and far not in chosen["words"]
    assert far in chosen["graph"] and "nci-moles-24" not in chosen["graph"]
    none = pick(LIBRARY, question, closeness, [], Settings(words=0, graph_words=0, links=1))
    assert none["plain"] == none["words"] == none["graph"]
    assert all(len(ids) == 5 for ids in chosen.values())


def test_starts_are_the_closest_passages():
    closeness = np.zeros(len(TEXTS))
    closeness[[7, 3]] = [0.9, 0.8]
    assert starts(LIBRARY, closeness, 2) == [
        {"passage": TEXTS[7].id, "weight": 1.0},
        {"passage": TEXTS[3].id, "weight": 0.5},
    ]
    assert closest(closeness, 2) == [7, 3]


def _found(graph: int, words: int, plain: int, lost: int = 0) -> dict:
    """Searches that find everything for the first so many questions that need two passages."""
    two = [q for q in PRACTICE if q.kind != "one"]
    one = [q for q in PRACTICE if q.kind == "one"]

    def ids(q, yes):
        return [f.passages[0] for f in q.facts] if yes else ["none"]

    return {
        name: {
            **{q.id: ids(q, i < n) for i, q in enumerate(two)},
            **{q.id: ids(q, name != "graph" or i >= lost) for i, q in enumerate(one)},
        }
        for name, n in (("graph", graph), ("words", words), ("plain", plain))
    }


def test_all_four_conditions_are_needed():
    right = {s: {q.id: True for q in PRACTICE} for s in ("plain", "words", "graph")}
    result = trial.compare(PRACTICE, _found(20, 12, 8), right)
    assert result["graph"]["found_need_two"] == [20, 20]
    assert result["plain"]["found_one"] == [10, 10]
    assert result["graph_minus_plain"]["estimate"] == pytest.approx(0.6)
    assert result["earns_its_place"]

    assert not trial.compare(PRACTICE, _found(9, 5, 8), right)["earns_its_place"]  # too small
    assert not trial.compare(PRACTICE, _found(20, 20, 8), right)["earns_its_place"]  # words do it
    assert trial.compare(PRACTICE, _found(20, 12, 8, lost=2), right)["earns_its_place"]
    assert not trial.compare(PRACTICE, _found(20, 12, 8, lost=3), right)["earns_its_place"]
    worse = right | {"graph": {**right["graph"], PRACTICE[0].id: False}}
    assert not trial.compare(PRACTICE, _found(20, 12, 8), worse)["earns_its_place"]


def test_a_passage_must_hold_every_fact():
    q = next(q for q in PRACTICE if q.id == "chain-01")
    first, second = (f.passages[0] for f in q.facts)
    assert trial.has_all(q, [second, "x", first])
    assert not trial.has_all(q, [first])


def test_right_answers_need_fact_and_citation():
    q = next(q for q in PRACTICE if q.id == "chain-09")
    found = {q.id: ["nci-screening-15", "nci-screening-16"]}

    def right(text):
        answer = [{"id": q.id, "text": text, "blocked": False}]
        return trial.right_answers([q], TEXTS, found, answer)[q.id]

    assert right("A biopsy often follows [1]. It can leave a scar [2].")
    assert not right("A biopsy often follows [1]. It can leave a scar.")  # no passage for the scar
    assert not right("A biopsy often follows [1].")


@pytest.fixture(scope="module")
def driver():
    if "LESIONLAB_GRAPH_PASSWORD" not in os.environ:
        pytest.skip("needs Neo4j, which runs in CI")
    from lesionlab.graph import store

    with store.connect() as driver:
        store.fill(driver, LIBRARY, LINKS)
        yield driver


def test_neo4j_holds_the_whole_graph(driver):
    from lesionlab.graph import store

    again = store.fill(driver, LIBRARY, LINKS)  # filling twice must not double anything

    def count(query):
        return driver.execute_query(query)[0][0][0]

    assert count("MATCH (p:Passage) RETURN count(p)") == len(TEXTS)
    assert count("MATCH (t:Term) RETURN count(t)") == len(TERMS)
    assert count("MATCH ()-[l:LINKED]->() RETURN count(l)") == len(LINKS)
    assert count("MATCH ()-[m:MENTIONS]->() RETURN count(m)") == sum(map(len, LIBRARY.holds))
    assert count("MATCH (p:Page) RETURN count(p)") == len({p.title for p in TEXTS})
    assert again["nodes"] == count("MATCH (n) RETURN count(n)")


def test_neo4j_walks_from_a_drug_to_its_kind_of_treatment(driver):
    from lesionlab.graph import store

    paths = {(p["passage"], p["way"]): p["value"] for p in store.walk(driver, ["vemurafenib"], [])}
    told = "says how a term of the question is linked"
    assert paths["nci-melanoma-treatment-39", told] == pytest.approx(
        LIBRARY.rarity["vemurafenib"] / 2, abs=1e-6
    )
    assert ("nci-melanoma-treatment-39", "explains a linked term") in paths
    assert {way for _, way in paths} <= set(WAYS)


def test_neo4j_walks_from_a_close_passage(driver):
    from lesionlab.graph import store

    begin = [{"passage": "nci-melanoma-treatment-40", "weight": 1.0}]
    paths = {(p["passage"], p["way"]) for p in store.walk(driver, [], begin)}
    assert ("nci-melanoma-treatment-47", "mentions what a close passage explains") in paths
    assert ("nci-melanoma-treatment-41", "is beside a close passage") in paths
    assert ("nci-melanoma-treatment-35", "explains a term of a close passage") in paths
    assert all(passage != "nci-melanoma-treatment-40" for passage, _ in paths)
    assert store.walk(driver, [], []) == []


def test_chart_is_drawn_from_the_summary(tmp_path):
    from lesionlab.evaluate.plots import found_by_search

    asked = trial.load("practice")
    nothing = {s: {q.id: [] for q in asked} for s in trial.SEARCHES}
    path = found_by_search(trial.compare(asked, nothing), tmp_path / "found.png")
    assert path.stat().st_size > 10_000
