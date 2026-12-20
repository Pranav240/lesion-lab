"""Load and validate the HAM10000 and ISIC 2018 Task 3 test metadata."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from lesionlab.config import CLASS_TO_INDEX, CLASSES

HAM_FILE = "HAM10000_metadata.csv"
TEST_FILE = "ISIC2018_Task3_Test_GroundTruth.csv"
REQUIRED = ("lesion_id", "image_id", "dx", "dx_type", "age", "sex", "localization", "dataset")


class MetadataError(ValueError):
    """The metadata breaks an assumption the evaluation depends on."""


def validate(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise MetadataError(f"missing columns: {missing}")
    for col in ("lesion_id", "image_id", "dx"):
        if df[col].isna().any():
            raise MetadataError(f"{col} has empty values")
    if df["image_id"].duplicated().any():
        raise MetadataError("image_id is not unique")
    unknown = sorted(set(df["dx"]) - set(CLASSES))
    if unknown:
        raise MetadataError(f"unknown diagnoses: {unknown}")
    if (df.groupby("lesion_id")["dx"].nunique() > 1).any():
        raise MetadataError("a lesion has more than one diagnosis")
    return df


def load(path: Path) -> pd.DataFrame:
    df = validate(pd.read_csv(path))
    df["label"] = df["dx"].map(CLASS_TO_INDEX).astype(int)
    # Age 0 is a placeholder in this dataset, not a newborn.
    df["age"] = df["age"].where(df["age"] > 0)
    for col in ("sex", "localization", "dataset"):
        df[col] = df[col].fillna("unknown")
    return df.sort_values("image_id", ignore_index=True)


def load_ham(raw: Path) -> pd.DataFrame:
    """The 10,015 images used for training and cross-validation."""
    return load(raw / HAM_FILE)
