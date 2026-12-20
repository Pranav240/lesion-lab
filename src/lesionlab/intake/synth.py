"""Made-up dermatopathology reports with known answers.

Nothing here comes from a real patient. Patients are only ``SYN-`` codes and every page says it is a
synthetic test document.
"""

from __future__ import annotations

import datetime as dt
import io
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

# The development set, then the one-time evaluation set: (seed, reports per layout and quality).
# Kept here, inside the folder the plan's tag freezes, so the evaluation set cannot be re-rolled.
SETS = {"dev": (101, 5), "eval": (20261218, 10)}
LAYOUTS = ("form", "table", "narrative")
QUALITIES = ("digital", "scanned", "poor scan", "photo")
# How each image-only quality is spoiled.
SCANS = {
    "scanned": dict(dpi=150, turn=2, noise=12, blur=(0.3, 0.8), ink=1.0, jpeg=(45, 70), specks=0),
    "poor scan": dict(
        dpi=100, turn=3, noise=20, blur=(0.6, 0.9), ink=0.7, jpeg=(30, 45), specks=1e-3
    ),
    # A phone photo of the printed page, as sent over a messaging app.
    "photo": dict(dpi=150, noise=6, blur=(0.5, 1.0), jpeg=(55, 70), long_side=1600),
}
FIELDS = (
    "report_id",
    "patient_code",
    "specimen_date",
    "body_site",
    "diagnosis",
    "breslow_mm",
    "margins",
)
SITES = (
    "abdomen",
    "acral",
    "back",
    "chest",
    "ear",
    "face",
    "foot",
    "genital",
    "hand",
    "lower extremity",
    "neck",
    "scalp",
    "trunk",
    "upper extremity",
)
# Several ways a pathologist might word each of the seven HAM10000 diagnoses.
WORDINGS = {
    "akiec": ("Actinic keratosis", "Squamous cell carcinoma in situ (Bowen's disease)"),
    "bcc": ("Basal cell carcinoma, nodular type", "Superficial basal cell carcinoma"),
    "bkl": ("Seborrhoeic keratosis", "Solar lentigo", "Lichen planus-like keratosis"),
    "df": ("Dermatofibroma", "Benign fibrous histiocytoma (dermatofibroma)"),
    "mel": ("Malignant melanoma, superficial spreading type", "Invasive malignant melanoma"),
    "nv": ("Compound melanocytic naevus", "Junctional naevus", "Benign intradermal nevus"),
    "vasc": ("Cherry angioma", "Pyogenic granuloma (lobular capillary haemangioma)"),
}
DATE_FORMATS = ("%d %b %Y", "%d/%m/%Y", "%Y-%m-%d", "%B %d, %Y")
FILLER = (
    "Sections show skin with the lesion described below.",
    "The epidermis shows mild hyperkeratosis.",
    "There is a sparse perivascular lymphocytic infiltrate in the superficial dermis.",
    "Deeper levels have been examined.",
    "Special stains were reviewed with appropriate controls.",
    "The dermis shows solar elastosis.",
    "No lymphovascular invasion is identified in the sections examined.",
    "The specimen was received in formalin and processed in full.",
)
BANNER = "SYNTHETIC TEST DOCUMENT - NOT A REAL PATIENT - RESEARCH PROTOTYPE"


@dataclass(frozen=True)
class Report:
    """The truth for one report, plus how it is drawn."""

    report_id: str
    patient_code: str
    specimen_date: str  # ISO date
    body_site: str
    diagnosis: str  # one of the seven HAM10000 classes
    breslow_mm: float | None  # melanoma only
    margins: str  # "clear" or "involved"
    layout: str
    quality: str
    two_pages: bool
    # How the values are written on the page; not scored.
    date_text: str
    diagnosis_text: str
    margin_text: str
    filler: tuple[str, ...]

    def truth(self) -> dict:
        return {f: getattr(self, f) for f in FIELDS}


def make_reports(seed: int, per_cell: int) -> list[Report]:
    """``per_cell`` reports for every layout and quality, in a fixed order."""
    rng = np.random.default_rng(seed)
    classes = sorted(WORDINGS)
    reports = []
    for layout in LAYOUTS:
        for quality in QUALITIES:
            for _ in range(per_cell):
                diagnosis = classes[rng.integers(len(classes))]
                day = dt.date(2024, 1, 1) + dt.timedelta(days=int(rng.integers(0, 1065)))
                clear = rng.random() < 0.8
                closest = round(float(rng.uniform(0.5, 6)), 1)
                breslow = round(float(rng.uniform(0.2, 4.5)), 1) if diagnosis == "mel" else None
                two_pages = bool(rng.random() < 1 / 3)
                lines = int(rng.integers(60, 72) if two_pages else rng.integers(2, 5))
                reports.append(
                    Report(
                        report_id=f"DP-{day.year}-{int(rng.integers(1, 999999)):06d}",
                        patient_code=f"SYN-{int(rng.integers(10000, 99999))}",
                        specimen_date=day.isoformat(),
                        body_site=SITES[rng.integers(len(SITES))],
                        diagnosis=diagnosis,
                        breslow_mm=breslow,
                        margins="clear" if clear else "involved",
                        layout=layout,
                        quality=quality,
                        two_pages=two_pages,
                        date_text=day.strftime(DATE_FORMATS[rng.integers(len(DATE_FORMATS))]),
                        diagnosis_text=WORDINGS[diagnosis][rng.integers(len(WORDINGS[diagnosis]))],
                        margin_text=(
                            f"Clear, closest margin {closest} mm"
                            if clear
                            else "Involved at the deep margin"
                        ),
                        filler=tuple(FILLER[i] for i in rng.integers(0, len(FILLER), lines)),
                    )
                )
    return reports


def _breslow_text(r: Report) -> str:
    return f"{r.breslow_mm:.1f} mm" if r.breslow_mm is not None else "Not applicable"


def _story(r: Report) -> list:
    body = ParagraphStyle("body", fontName="Helvetica", fontSize=10.5, leading=14)
    head = ParagraphStyle("head", parent=body, fontName="Helvetica-Bold", fontSize=13, leading=18)
    small = ParagraphStyle("small", parent=body, fontSize=8, textColor="#555555")
    story = [
        Paragraph(BANNER, small),
        Spacer(1, 3 * mm),
        Paragraph("Dermatopathology Report", head),
        Spacer(1, 3 * mm),
    ]
    rows = [
        ("Report ID", r.report_id),
        ("Patient code", r.patient_code),
        ("Specimen date", r.date_text),
        ("Body site", r.body_site.capitalize()),
    ]
    microscopy = [Paragraph("<b>Microscopic description</b>", body)]
    microscopy += [
        Paragraph(" ".join(r.filler[i : i + 3]), body) for i in range(0, len(r.filler), 3)
    ]
    results = [
        ("Diagnosis", r.diagnosis_text),
        ("Breslow thickness", _breslow_text(r)),
        ("Margins", r.margin_text),
    ]
    if r.layout == "form":
        story += [Paragraph(f"<b>{k}:</b> {v}", body) for k, v in rows]
        story += [Spacer(1, 4 * mm), *microscopy, Spacer(1, 4 * mm)]
        story += [Paragraph(f"<b>{k}:</b> {v}", body) for k, v in results]
    elif r.layout == "table":
        grid = TableStyle(
            [
                ("FONT", (0, 0), (-1, -1), "Helvetica", 10.5),
                ("FONT", (0, 0), (0, -1), "Helvetica-Bold", 10.5),
                ("GRID", (0, 0), (-1, -1), 0.6, "#444444"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
        story += [Table(rows, colWidths=(45 * mm, 110 * mm), style=grid)]
        story += [Spacer(1, 4 * mm), *microscopy, Spacer(1, 4 * mm)]
        story += [Table(results, colWidths=(45 * mm, 110 * mm), style=grid)]
    else:
        breslow = (
            f"Breslow thickness is {r.breslow_mm:.1f} mm."
            if r.breslow_mm is not None
            else "Breslow thickness: not applicable."
        )
        story += [
            Paragraph(
                f"Report {r.report_id} for patient {r.patient_code}. The specimen was taken on "
                f"{r.date_text} from the {r.body_site}.",
                body,
            ),
            Spacer(1, 4 * mm),
            *microscopy,
            Spacer(1, 4 * mm),
            Paragraph(
                f"In summary, the diagnosis is {r.diagnosis_text.lower()}. {breslow} "
                f"Margins: {r.margin_text.lower()}.",
                body,
            ),
        ]
    story += [Spacer(1, 6 * mm), Paragraph(BANNER, small)]
    return story


def digital_pdf(r: Report) -> bytes:
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=22 * mm,
        rightMargin=22 * mm,
        topMargin=20 * mm,
        title="Synthetic dermatopathology report",
        author="lesion-lab synthetic generator",
        invariant=True,
    )
    doc.build(_story(r))
    return buffer.getvalue()


def _perspective(pairs: list) -> np.ndarray:
    """Coefficients for PIL's perspective transform, from (output point, input point) pairs."""
    rows, values = [], []
    for (x, y), (u, v) in pairs:
        rows += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        values += [u, v]
    return np.linalg.solve(np.array(rows, float), np.array(values, float))


def _photograph(page, rng: np.random.Generator, how: dict):
    """The page lying on a dark table, shot at a slant, in uneven light with a soft shadow."""
    from PIL import Image, ImageFilter

    w, h = page.size
    pad = int(0.06 * w)
    table = Image.new("L", (w + 2 * pad, h + 2 * pad), 45)
    table.paste(page, (pad, pad))
    width, height = table.size
    corners = [(pad, pad), (pad + w, pad), (pad + w, pad + h), (pad, pad + h)]
    moved = [
        (x + rng.uniform(-0.04, 0.04) * w, y + rng.uniform(-0.04, 0.04) * w) for x, y in corners
    ]
    coeffs = _perspective(list(zip(moved, corners, strict=True)))
    photo = table.transform((width, height), Image.PERSPECTIVE, coeffs, Image.BICUBIC, fillcolor=45)
    y, x = np.mgrid[0:height, 0:width] / max(width, height)
    angle = rng.uniform(0, 2 * np.pi)
    slope = x * np.cos(angle) + y * np.sin(angle)
    light = 1 - 0.35 * (slope - slope.min()) / np.ptp(slope)
    cx, cy, size = rng.uniform(0.2, 0.8), rng.uniform(0.2, 0.8), rng.uniform(0.15, 0.3)
    light *= 1 - 0.3 * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * size**2))
    pixels = np.asarray(photo, dtype=np.float32) * light
    pixels += rng.normal(0, how["noise"], pixels.shape)
    tint = np.array([1.0, 0.96, 0.88], dtype=np.float32)  # warm indoor light
    rgb = np.clip(pixels[..., None] * tint, 0, 255).astype(np.uint8)
    image = Image.fromarray(rgb).filter(ImageFilter.GaussianBlur(float(rng.uniform(*how["blur"]))))
    scale = how["long_side"] / max(image.size)
    return image.resize((round(image.width * scale), round(image.height * scale)), Image.LANCZOS)


def scanned_pdf(pdf: bytes, seed: int, quality: str = "scanned") -> bytes:
    """Print each page to an image, then spoil it as a scanner or a phone camera would."""
    import pypdfium2 as pdfium
    from PIL import Image, ImageFilter

    rng = np.random.default_rng(seed)
    how = SCANS[quality]
    dpi = how["dpi"]
    pages = []
    for page in pdfium.PdfDocument(pdf):
        image = page.render(scale=dpi / 72).to_pil().convert("L")
        if quality == "photo":
            pages.append(_photograph(image, rng, how))
            continue
        turn = float(rng.uniform(-how["turn"], how["turn"]))
        image = image.rotate(turn, expand=True, fillcolor=255)
        pixels = np.asarray(image, dtype=np.float32)
        pixels = 255 - (255 - pixels) * how["ink"]  # faded toner
        pixels += rng.normal(0, how["noise"], pixels.shape)
        specks = rng.random(pixels.shape) < how["specks"]
        pixels[specks] = 0
        image = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))
        image = image.filter(ImageFilter.GaussianBlur(float(rng.uniform(*how["blur"]))))
        jpeg = io.BytesIO()
        image.save(jpeg, "JPEG", quality=int(rng.integers(*how["jpeg"])))
        pages.append(Image.open(jpeg).convert("RGB"))
    out = io.BytesIO()
    fixed = time.gmtime(0)  # a fixed date keeps the bytes, and so the reading cache, repeatable
    pages[0].save(
        out,
        "PDF",
        resolution=dpi,
        save_all=True,
        append_images=pages[1:],
        creationDate=fixed,
        modDate=fixed,
    )
    return out.getvalue()


def pages(pdf: bytes) -> int:
    import pypdfium2 as pdfium

    return len(pdfium.PdfDocument(pdf))


def write_set(folder: Path, seed: int, per_cell: int) -> list[Report]:
    """Write every report as a PDF and the answers as one JSON file."""
    folder.mkdir(parents=True, exist_ok=True)
    reports = make_reports(seed, per_cell)
    for n, r in enumerate(reports):
        pdf = digital_pdf(r)
        if pages(pdf) != (2 if r.two_pages else 1):
            raise RuntimeError(f"report {n} has {pages(pdf)} pages; adjust the filler length")
        if r.quality != "digital":
            pdf = scanned_pdf(pdf, seed * 1000 + n, r.quality)
        (folder / f"{n:03d}.pdf").write_bytes(pdf)
    answers = {f"{n:03d}": asdict(r) for n, r in enumerate(reports)}
    (folder / "answers.json").write_text(json.dumps(answers, indent=1) + "\n", encoding="utf-8")
    return reports
