"""Turn a PDF into plain text. Each reader only reads; the same rules then take the fields out."""

from __future__ import annotations

import io
import os
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

OCR_DPI = 200


@dataclass(frozen=True)
class Reading:
    text: str
    seconds: float
    pages: int
    how: str  # "text layer", "local OCR" or the Azure model


def _lines(boxes: np.ndarray, texts: list[str]) -> str:
    """Put OCR snippets back into lines, top to bottom and left to right."""
    if not len(texts):
        return ""
    # A scan is often a little tilted. Measure the tilt from the boxes' top edges and undo it, or
    # the end of one line drifts into the next.
    dx, dy = (boxes[:, 1] - boxes[:, 0]).T
    wide = dx > 3 * np.abs(dy) + 1
    tilt = float(np.median(np.arctan2(dy[wide], dx[wide]))) if wide.any() else 0.0
    cos, sin = np.cos(-tilt), np.sin(-tilt)
    x, y = boxes[..., 0], boxes[..., 1]
    boxes = np.stack([x * cos - y * sin, x * sin + y * cos], axis=-1)
    top, bottom = boxes[:, :, 1].min(1), boxes[:, :, 1].max(1)
    middle, height, left = (top + bottom) / 2, bottom - top, boxes[:, :, 0].min(1)
    lines: list[list[int]] = []
    for i in np.argsort(middle, kind="stable"):
        if lines and abs(middle[i] - np.mean([middle[j] for j in lines[-1]])) < 0.5 * height[i]:
            lines[-1].append(int(i))
        else:
            lines.append([int(i)])
    return "\n".join(
        " ".join(texts[i] for i in sorted(line, key=lambda j: left[j])) for line in lines
    )


class LocalReader:
    """pdfplumber for PDFs with a text layer, RapidOCR on the laptop CPU for scans."""

    name = "local"

    def __init__(self) -> None:
        self._ocr = None

    def ocr(self, pdf: bytes) -> list[str]:
        import pypdfium2 as pdfium

        if self._ocr is None:
            from rapidocr import RapidOCR

            self._ocr = RapidOCR()
        pages = []
        for page in pdfium.PdfDocument(pdf):
            image = np.asarray(page.render(scale=OCR_DPI / 72).to_pil().convert("RGB"))
            found = self._ocr(image)
            boxes = np.zeros((0, 4, 2)) if found.boxes is None else np.asarray(found.boxes)
            pages.append(_lines(boxes, list(found.txts or ())))
        return pages

    def __call__(self, pdf: bytes) -> Reading:
        import pdfplumber

        start = time.perf_counter()
        with pdfplumber.open(io.BytesIO(pdf)) as doc:
            pages = [p.extract_text() or "" for p in doc.pages]
        how = "text layer"
        if not "".join(pages).strip():
            pages, how = self.ocr(pdf), "local OCR"
        return Reading("\n".join(pages), time.perf_counter() - start, len(pages), how)


class AzureReader:
    """Azure AI Document Intelligence.

    Signs in with your Azure CLI login, so no key is stored. If ``AZURE_DOCUMENT_INTELLIGENCE_KEY``
    is set in your own shell, that key is used instead. It is never written to the repo.
    """

    name = "azure"
    model = "prebuilt-layout"
    max_bytes = 4 * 1024 * 1024  # the free tier's limit per document

    def __init__(self, endpoint: str, client: Any = None) -> None:
        if client is None:
            from azure.ai.documentintelligence import DocumentIntelligenceClient

            key = os.environ.get("AZURE_DOCUMENT_INTELLIGENCE_KEY")
            if key:
                from azure.core.credentials import AzureKeyCredential

                credential: Any = AzureKeyCredential(key)
            else:
                from azure.identity import AzureCliCredential

                credential = AzureCliCredential()
            client = DocumentIntelligenceClient(endpoint, credential)
        self.client = client

    def __call__(self, pdf: bytes) -> Reading:
        if len(pdf) > self.max_bytes:
            raise ValueError(f"{len(pdf)} bytes is over the free tier's 4 MB limit")
        start = time.perf_counter()
        poller = self.client.begin_analyze_document(
            self.model, body=io.BytesIO(pdf), content_type="application/octet-stream"
        )
        result = poller.result()
        return Reading(result.content, time.perf_counter() - start, len(result.pages), self.model)
