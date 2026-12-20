"""Constants fixed by docs/EVAL_PLAN.md. Change them only with a new plan version."""

from __future__ import annotations

import os
from pathlib import Path

CLASSES: tuple[str, ...] = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")
CLASS_NAMES: dict[str, str] = {
    "akiec": "Actinic keratosis / Bowen's",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Nevus",
    "vasc": "Vascular lesion",
}
CLASS_TO_INDEX: dict[str, int] = {c: i for i, c in enumerate(CLASSES)}
MEL = CLASS_TO_INDEX["mel"]

SEED = 20261216
N_FOLDS = 5
INNER_SPLITS = 8  # one of eight parts of the training lesions becomes the inner validation set
TARGET_SPECIFICITY = 0.90
N_BOOTSTRAP = 5000

REPO_ROOT = Path(__file__).resolve().parents[2]


def data_dir() -> Path:
    """Folder holding raw/ and cache/. Kept outside the repo so images are never committed."""
    return Path(os.environ.get("LESIONLAB_DATA", REPO_ROOT.parent / "data"))
