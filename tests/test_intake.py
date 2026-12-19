import io
import json
import math
from types import SimpleNamespace

import numpy as np
import pdfplumber
import pytest

from lesionlab.intake import compare, fields
from lesionlab.intake.readers import AzureReader, LocalReader, _lines
from lesionlab.intake.synth import (
    BANNER,
    FIELDS,
    LAYOUTS,
    QUALITIES,
    SITES,
    WORDINGS,
    digital_pdf,
    make_reports,
    pages,
    scanned_pdf,
    write_set,
)


def test_reports_are_repeatable_and_balanced():
    reports = make_reports(1, 3)
    assert reports == make_reports(1, 3)
    assert reports != make_reports(2, 3)
    assert len(reports) == 3 * len(LAYOUTS) * len(QUALITIES)
    for r in reports:
        assert r.patient_code.startswith("SYN-")
        assert r.body_site in SITES and r.diagnosis in WORDINGS
        assert (r.breslow_mm is not None) == (r.diagnosis == "mel")
        assert r.margins in ("clear", "involved")


def test_every_page_says_synthetic_and_page_counts_hold():
    reports = make_reports(5, 2)
    long, short = (next(r for r in reports if r.two_pages is flag) for flag in (True, False))
    for r, n in ((long, 2), (short, 1)):
        pdf = digital_pdf(r)
        assert pages(pdf) == n
        with pdfplumber.open(io.BytesIO(pdf)) as doc:
            assert all(BANNER in (p.extract_text() or "") for p in doc.pages)


def test_scans_have_no_text_layer():
    r = make_reports(5, 1)[0]
    for quality in ("scanned", "poor scan", "photo"):
        with pdfplumber.open(io.BytesIO(scanned_pdf(digital_pdf(r), 1, quality))) as doc:
            assert not "".join(p.extract_text() or "" for p in doc.pages).strip()


def test_digital_reports_are_read_perfectly_in_every_layout():
    reader = LocalReader()
    for r in (r for r in make_reports(9, 2) if r.quality == "digital"):
        reading = reader(digital_pdf(r))
        assert reading.how == "text layer"
        assert fields.extract(reading.text) == r.truth(), r.layout


def test_local_ocr_reads_a_scanned_report(tmp_path):
    r = next(r for r in make_reports(3, 1) if r.quality == "scanned" and not r.two_pages)
    reading = LocalReader()(scanned_pdf(digital_pdf(r), 4))
    assert reading.how == "local OCR"
    got = fields.extract(reading.text)
    assert sum(got[f] == r.truth()[f] for f in FIELDS) >= 6


@pytest.mark.parametrize(
    "text",
    [
        "Specimen date: 14 Mar 2026",
        "Specimen date: 14/03/2026",
        "Specimen date 2026-03-14",
        "Specimen date: March 14, 2026",
        "Specimen date March 14,2026",  # OCR dropped the space
        "Specimen date March 14. 2026",  # OCR read the comma as a full stop
        "The specimen was taken on 14 March 2026 from the back.",
    ],
)
def test_every_date_format(text):
    assert fields.specimen_date(text) == "2026-03-14"


def test_letters_read_in_place_of_digits_are_fixed():
    assert fields.report_id("Report ID: DP-2O26-12345I") == "DP-2026-123451"
    assert fields.patient_code("Patient code: SYN-4O2l9") == "SYN-40219"
    assert fields.report_id("no id here") is None
    assert fields.diagnosis("Diagnosis Basal celi carcinoma") == "bcc"


def test_every_wording_maps_back_to_its_class():
    for label, wordings in WORDINGS.items():
        for w in wordings:
            assert fields.diagnosis(f"Diagnosis: {w}") == label, w
            assert fields.diagnosis(f"the diagnosis is {w.lower()}.") == label, w


def test_sites_match_whole_words_only():
    assert fields.body_site("Body site: Lower extremity") == "lower extremity"
    assert fields.body_site("Body site: linear Face") == "face"  # not the "ear" inside "linear"


def test_breslow_and_margins():
    assert fields.breslow_mm("Breslow thickness: 1.2 mm") == 1.2
    assert fields.breslow_mm("Breslow thickness 1 ,2 mm") == 1.2
    assert fields.breslow_mm("Breslow thickness: Not applicable") is None
    assert fields.margins("Margins: Clear, closest margin 2.5 mm") == "clear"
    assert fields.margins("Margins: involved at the deep margin") == "involved"


def test_tilted_ocr_boxes_are_put_back_in_lines():
    angle, words, boxes = math.radians(3), [], []
    for row, y in enumerate((100, 130)):
        for col, x in enumerate((0, 250, 500)):
            corners = np.array([[x, y], [x + 200, y], [x + 200, y + 20], [x, y + 20]], float)
            c, s = math.cos(angle), math.sin(angle)
            boxes.append(corners @ np.array([[c, s], [-s, c]]))
            words.append(f"r{row}c{col}")
    order = np.random.default_rng(0).permutation(len(words))
    text = _lines(np.array(boxes)[order], [words[i] for i in order])
    assert text.splitlines() == ["r0c0 r0c1 r0c2", "r1c0 r1c1 r1c2"]


def test_azure_reader_sends_the_pdf_and_returns_its_text():
    calls = []

    class Client:
        def begin_analyze_document(self, model, body, content_type):
            calls.append((model, body.read(), content_type))
            result = SimpleNamespace(content="Report ID: DP-2026-000001", pages=[1, 2])
            return SimpleNamespace(result=lambda: result)

    reading = AzureReader("https://example.invalid", client=Client())(b"%PDF-1.4 tiny")
    assert calls == [("prebuilt-layout", b"%PDF-1.4 tiny", "application/octet-stream")]
    assert (reading.text, reading.pages, reading.how) == (
        "Report ID: DP-2026-000001",
        2,
        "prebuilt-layout",
    )
    with pytest.raises(ValueError, match="4 MB"):
        AzureReader("https://example.invalid", client=Client())(b"0" * (4 * 1024 * 1024 + 1))


def test_same_handles_missing_values_and_numbers():
    assert compare.same(None, None)
    assert not compare.same(1.2, None)
    assert compare.same(1.2, 1.2)
    assert not compare.same(1.2, 1.3)
    assert compare.same("clear", "clear")


def _text(truth: dict, drop: str | None = None) -> str:
    labels = {
        "report_id": "Report ID",
        "patient_code": "Patient code",
        "specimen_date": "Specimen date",
        "body_site": "Body site",
        "diagnosis": "Diagnosis",
        "breslow_mm": "Breslow thickness",
        "margins": "Margins",
    }
    values = {
        **truth,
        "diagnosis": WORDINGS[truth["diagnosis"]][0],
        "breslow_mm": f"{truth['breslow_mm']:.1f} mm" if truth["breslow_mm"] else "Not applicable",
    }
    return "\n".join(f"{labels[f]}: {values[f]}" for f in FIELDS if f != drop)


def _made_up_readings(local_misses_on=("poor scan",)):
    """Azure reads every field; local misses the diagnosis on the qualities given."""
    answers = {
        f"{n:03d}": r.truth() | {"layout": r.layout, "quality": r.quality}
        for n, r in enumerate(make_reports(8, 2))
    }
    readings = []
    for name, truth in answers.items():
        miss = "diagnosis" if truth["quality"] in local_misses_on else None
        for reader, drop in (("azure", None), ("local", miss)):
            text = _text(truth, drop)
            readings.append(
                {"reader": reader, "report": name, "pages": 1, "seconds": 1.0, "text": text}
            )
    return answers, readings


def _summary(local_misses_on):
    answers, readings = _made_up_readings(local_misses_on)
    return compare.summarise(compare.score(answers, readings), readings, n_resamples=200)


def test_scoring_and_the_decision_rule():
    answers, readings = _made_up_readings()
    assert len(compare.score(answers, readings)) == 2 * len(answers) * len(FIELDS)
    summary = _summary(("poor scan",))
    assert summary["readers"]["azure"]["fields_right_image_only"] == 1.0
    # Local misses one field in seven on poor scans, a third of the image-only reports.
    assert summary["readers"]["local"]["fields_right_image_only"] == pytest.approx(1 - 1 / 21)
    assert summary["readers"]["local"]["by_quality"] == pytest.approx(
        {"digital": 1, "scanned": 1, "poor scan": 6 / 7, "photo": 1}, abs=1e-4
    )
    gap = summary["azure_minus_local_image_only"]
    assert gap["estimate"] == pytest.approx(1 / 21)  # real, but under the 5-point margin
    assert gap["low"] > 0
    assert summary["azure_earns_its_place"] is False

    # The same miss on every poor scan and photo: a 2-in-21 gap, about 9.5 points.
    clear = _summary(("poor scan", "photo"))
    assert clear["azure_minus_local_image_only"]["estimate"] == pytest.approx(2 / 21)
    assert clear["azure_earns_its_place"] is True

    tie = _summary(())
    assert tie["azure_minus_local_image_only"]["estimate"] == 0
    assert tie["azure_earns_its_place"] is False


def test_comparison_chart_is_drawn(tmp_path):
    both = _summary(("poor scan", "photo"))
    local_only = {"reports": both["reports"], "readers": {"local": both["readers"]["local"]}}
    for name, summary in (("both", both), ("local", local_only)):
        assert compare.plot(summary, tmp_path / f"{name}.png").stat().st_size > 10_000


def test_sets_are_written_with_answers_and_cached_readings(tmp_path):
    reports = write_set(tmp_path / "set", 6, 1)
    answers = json.loads((tmp_path / "set" / "answers.json").read_text(encoding="utf-8"))
    assert len(answers) == len(reports) == len(LAYOUTS) * len(QUALITIES)
    digital = tmp_path / "digital"
    digital.mkdir()
    keep = {k: v for k, v in answers.items() if v["quality"] == "digital"}
    for k in keep:
        (digital / f"{k}.pdf").write_bytes((tmp_path / "set" / f"{k}.pdf").read_bytes())
    (digital / "answers.json").write_text(json.dumps(keep), encoding="utf-8")

    class Counting(LocalReader):
        calls = 0

        def __call__(self, pdf):
            Counting.calls += 1
            return super().__call__(pdf)

    first = compare.read_all(digital, Counting(), tmp_path / "cache", log=lambda _: None)
    again = compare.read_all(digital, Counting(), tmp_path / "cache", log=lambda _: None)
    assert Counting.calls == len(keep)
    assert [r["text"] for r in first] == [r["text"] for r in again]
    assert compare.score(keep, again)["right"].all()


def test_evaluation_carries_on_after_a_lost_connection(tmp_path, monkeypatch):
    from lesionlab.intake import readers, synth
    from lesionlab.intake.readers import Reading

    read = {"local": 0, "azure": 0}

    class Fake:
        def __init__(self, endpoint=None):
            pass

        def __call__(self, pdf):
            if self.name == "azure" and read["azure"] == 5 and not read.get("dropped"):
                read["dropped"] = True
                raise ConnectionError("network drop")
            read[self.name] += 1
            return Reading("Margins: clear", 1.0, 1, "fake")

    monkeypatch.setattr(readers, "LocalReader", type("Local", (Fake,), {"name": "local"}))
    monkeypatch.setattr(readers, "AzureReader", type("Azure", (Fake,), {"name": "azure"}))
    monkeypatch.setattr(synth, "SETS", {"eval": (6, 1)})
    args = ("eval", tmp_path / "data", "https://example.invalid", tmp_path / "out", lambda _: None)
    with pytest.raises(ConnectionError):
        compare.run(*args)
    assert not (tmp_path / "out").exists()  # a broken run leaves no result behind
    summary, _ = compare.run(*args)
    n = len(LAYOUTS) * len(QUALITIES)
    assert (read["local"], read["azure"]) == (n, n)  # nothing was read twice
    assert summary["reports"] == n
