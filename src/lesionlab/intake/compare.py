"""Read a set of synthetic reports with each reader, score every field, and compare the readers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from lesionlab.config import N_BOOTSTRAP
from lesionlab.evaluate.bootstrap import bootstrap
from lesionlab.intake.fields import extract
from lesionlab.intake.synth import FIELDS

MARGIN = 0.05  # Azure must be at least 5 points better on image-only reports to earn its place


def same(truth, got) -> bool:
    if truth is None or got is None:
        return truth is None and got is None
    if isinstance(truth, float):
        return isinstance(got, float) and abs(truth - got) < 1e-9
    return truth == got


def read_all(folder: Path, reader, cache: Path | None = None, log=print) -> list[dict]:
    """Read every report in ``folder``. A cache keeps the free tier's pages for new documents."""
    answers = json.loads((folder / "answers.json").read_text(encoding="utf-8"))
    readings = []
    for name in answers:
        pdf = (folder / f"{name}.pdf").read_bytes()
        saved = (
            cache / f"{reader.name}-{hashlib.sha256(pdf).hexdigest()[:16]}.json" if cache else None
        )
        if saved and saved.exists():
            readings.append({**json.loads(saved.read_text(encoding="utf-8")), "report": name})
            continue
        r = reader(pdf)
        reading = {
            "reader": reader.name,
            "report": name,
            "how": r.how,
            "pages": r.pages,
            "seconds": round(r.seconds, 3),
            "text": r.text,
        }
        if saved:
            saved.parent.mkdir(parents=True, exist_ok=True)
            saved.write_text(json.dumps(reading), encoding="utf-8")
        log(f"{reader.name} {name}: {r.pages} page(s), {r.seconds:.1f} s, {r.how}")
        readings.append(reading)
    return readings


def score(answers: dict, readings: list[dict]) -> pd.DataFrame:
    """One row per reader, report and field."""
    rows = []
    for r in readings:
        truth, got = answers[r["report"]], extract(r["text"])
        for f in FIELDS:
            rows.append(
                {
                    "reader": r["reader"],
                    "report": r["report"],
                    "layout": truth["layout"],
                    "quality": truth["quality"],
                    "field": f,
                    "truth": truth[f],
                    "got": got[f],
                    "right": same(truth[f], got[f]),
                }
            )
    return pd.DataFrame(rows)


def summarise(fields: pd.DataFrame, readings: list[dict], n_resamples: int = N_BOOTSTRAP) -> dict:
    fields = fields.assign(right=fields["right"].astype(float))
    image = fields[fields["quality"] != "digital"]
    out: dict = {"reports": int(fields["report"].nunique()), "readers": {}}
    for name, d in fields.groupby("reader"):
        pages = sum(r["pages"] for r in readings if r["reader"] == name)
        seconds = sum(r["seconds"] for r in readings if r["reader"] == name)
        mine = image[image["reader"] == name]
        out["readers"][name] = {
            "fields_right_image_only": float(mine["right"].mean()),
            "by_quality": d.groupby("quality")["right"].mean().round(4).to_dict(),
            "by_layout_image_only": mine.groupby("layout")["right"].mean().round(4).to_dict(),
            "by_field_image_only": mine.groupby("field")["right"].mean().round(4).to_dict(),
            "reports_all_right": float(d.groupby("report")["right"].min().mean()),
            "pages": pages,
            "seconds_per_page": round(seconds / pages, 3),
        }
    if {"azure", "local"} <= set(out["readers"]):
        per_report = image.pivot_table(
            index=["report", "layout", "quality"], columns="reader", values="right", aggfunc="mean"
        ).reset_index()
        gap = (per_report["azure"] - per_report["local"]).to_numpy()
        strata = (per_report["layout"] + "/" + per_report["quality"]).to_numpy()
        ci = bootstrap(lambda rows: float(gap[rows].mean()), strata, n_resamples)
        out["azure_minus_local_image_only"] = ci.as_dict()
        out["azure_earns_its_place"] = bool(ci.estimate >= MARGIN and ci.low > 0)
    return out


def save(folder: Path, fields: pd.DataFrame, readings: list[dict], summary: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    fields.to_csv(folder / "fields.csv", index=False)
    with (folder / "texts.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r) + "\n" for r in readings)
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def describe(summary: dict) -> str:
    lines = [f"{summary['reports']} reports"]
    for name, s in summary["readers"].items():
        lines.append(
            f"{name}: {s['fields_right_image_only']:.1%} of fields right on image-only reports; "
            f"{s['reports_all_right']:.1%} of reports fully right; {s['seconds_per_page']} s/page"
        )
        lines.append(
            "  by quality: " + ", ".join(f"{k} {v:.1%}" for k, v in s["by_quality"].items())
        )
    if "azure_minus_local_image_only" in summary:
        ci = summary["azure_minus_local_image_only"]
        lines.append(
            f"Azure minus local: {ci['estimate']:+.1%} [{ci['low']:+.1%}, {ci['high']:+.1%}]; "
            f"Azure earns its place: {summary['azure_earns_its_place']}"
        )
    return "\n".join(lines)


def run(
    which: str, data: Path, endpoint: str | None, out: Path, log=print
) -> tuple[dict, pd.DataFrame]:
    """Make one set of reports, read it with the local reader (and Azure if given), and score it.

    Readings of the development set are cached, so re-running it while writing the field rules
    does not use up the free tier's pages. The evaluation set is read once, so it has no cache.
    """
    from lesionlab.intake.readers import AzureReader, LocalReader
    from lesionlab.intake.synth import SETS, write_set

    seed, per_cell = SETS[which]
    folder = data / "intake" / which
    write_set(folder, seed, per_cell)
    answers = json.loads((folder / "answers.json").read_text(encoding="utf-8"))
    cache = folder / "readings" if which == "dev" else None
    readings = []
    for reader in [LocalReader()] + ([AzureReader(endpoint)] if endpoint else []):
        readings += read_all(folder, reader, cache, log)
    fields = score(answers, readings)
    summary = summarise(fields, readings)
    save(out, fields, readings, summary)
    return summary, fields
