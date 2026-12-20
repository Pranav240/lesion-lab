"""Hand-written rules that take the seven fields out of a report's text.

Written and checked on the development set only. Both readers' text goes through these same rules.
"""

from __future__ import annotations

import datetime as dt
import re

from lesionlab.intake.synth import SITES

# Letters that OCR often reads in place of digits, only used inside ID numbers.
_DIGITS = str.maketrans({"O": "0", "o": "0", "D": "0", "I": "1", "l": "1", "|": "1", "S": "5"})
_DIAGNOSES = (  # checked in this order; the first match wins
    ("mel", r"melanoma"),
    ("bcc", r"basal"),
    ("akiec", r"actinic|bowen|squamous\s*cell\s*carcinoma\s*in\s*situ"),
    ("bkl", r"seborrh?o?eic|lentig|lichen\s*planus"),
    ("df", r"dermatofibroma|fibrous\s*histiocytoma"),
    ("vasc", r"angioma|pyogenic|haemangioma|hemangioma"),
    ("nv", r"na?evus"),
)
_MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


def _flat(text: str) -> str:
    """One line, single spaces: label and value end up next to each other whatever the layout."""
    return re.sub(r"\s+", " ", text).strip()


def _after(text: str, label: str, span: int = 80) -> str:
    found = re.search(label, text, re.IGNORECASE)
    return text[found.end() : found.end() + span] if found else ""


def _number(raw: str) -> str:
    return raw.translate(_DIGITS)


def report_id(text: str) -> str | None:
    found = re.search(r"DP\s*[-\u2013]?\s*([0-9OoIlS|]{4})\s*[-\u2013]?\s*([0-9OoDIlS|]{6})", text)
    return f"DP-{_number(found[1])}-{_number(found[2])}" if found else None


def patient_code(text: str) -> str | None:
    found = re.search(r"SYN\s*[-\u2013]?\s*([0-9OoDIlS|]{5})", text)
    return f"SYN-{_number(found[1])}" if found else None


def _date(text: str) -> dt.date | None:
    patterns = (
        (r"(\d{4})\s*-\s*(\d{1,2})\s*-\s*(\d{1,2})", lambda m: (m[1], m[2], m[3])),
        (r"(\d{1,2})\s*/\s*(\d{1,2})\s*/\s*(\d{4})", lambda m: (m[3], m[2], m[1])),
        (r"(\d{1,2})\s+([A-Za-z]{3})[a-z]*\.?\s+(\d{4})", lambda m: (m[3], m[2], m[1])),
        (r"([A-Za-z]{3})[a-z]*\.?\s+(\d{1,2})\s*[,.]?\s*(\d{4})", lambda m: (m[3], m[1], m[2])),
    )
    best = None
    for pattern, parts in patterns:
        for m in re.finditer(pattern, text):
            year, month, day = parts(m)
            if month.isalpha():
                if month[:3].lower() not in _MONTHS:
                    continue
                month = _MONTHS.index(month[:3].lower()) + 1
            try:
                found = dt.date(int(year), int(month), int(day))
            except ValueError:
                continue
            if best is None or m.start() < best[0]:
                best = (m.start(), found)
    return best[1] if best else None


def specimen_date(text: str) -> str | None:
    place = _after(text, r"specimen\s*date|taken\s*on") or text
    found = _date(place)
    return found.isoformat() if found else None


def body_site(text: str) -> str | None:
    place = (_after(text, r"body\s*site|from\s*the", 40) or text).lower()
    hits = [(m.start(), -len(s), s) for s in SITES if (m := re.search(rf"\b{s}\b", place))]
    return min(hits)[2] if hits else None


def diagnosis(text: str) -> str | None:
    place = _after(text, r"diagnosis", 120) or text
    for label, pattern in _DIAGNOSES:
        if re.search(pattern, place, re.IGNORECASE):
            return label
    return None


def breslow_mm(text: str) -> float | None:
    place = _after(text, r"breslow\s*thickness", 40)
    found = re.search(r"(\d+)\s*[.,]\s*(\d)\s*mm", place)
    return float(f"{found[1]}.{found[2]}") if found else None


def margins(text: str) -> str | None:
    place = _after(text, r"margins?\s*[:.]?", 40).lower()
    for word in ("involved", "clear"):
        if word in place:
            return word
    return None


RULES = {
    "report_id": report_id,
    "patient_code": patient_code,
    "specimen_date": specimen_date,
    "body_site": body_site,
    "diagnosis": diagnosis,
    "breslow_mm": breslow_mm,
    "margins": margins,
}


def extract(text: str) -> dict:
    flat = _flat(text)
    return {name: rule(flat) for name, rule in RULES.items()}
