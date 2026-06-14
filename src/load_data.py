"""Download, clean, and load the UCI hospital readmissions dataset."""

from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path

import pandas as pd
import requests

from src.config import (
    CATEGORICAL_FEATURES,
    DATA_PROCESSED,
    DATA_RAW,
    DROP_COLUMNS,
    ID_COLUMNS,
    NUMERIC_FEATURES,
    PROCESSED_FILENAME,
    RAW_CSV_FILENAME,
    RAW_ZIP_FILENAME,
    TARGET,
    TOP_SPECIALTY_COUNT,
    UCI_ZIP_URL,
)


AGE_MAP = {
    "[0-10)": 5,
    "[10-20)": 15,
    "[20-30)": 25,
    "[30-40)": 35,
    "[40-50)": 45,
    "[50-60)": 55,
    "[60-70)": 65,
    "[70-80)": 75,
    "[80-90)": 85,
    "[90-100)": 95,
}


def download_raw(dest_dir: Path | None = None) -> Path:
    dest_dir = dest_dir or DATA_RAW
    dest_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dest_dir / RAW_ZIP_FILENAME
    csv_path = dest_dir / RAW_CSV_FILENAME

    if csv_path.exists():
        print(f"Raw CSV already exists: {csv_path}")
        return csv_path

    if not zip_path.exists():
        print(f"Downloading from {UCI_ZIP_URL} ...")
        response = requests.get(UCI_ZIP_URL, timeout=120)
        response.raise_for_status()
        zip_path.write_bytes(response.content)
        print(f"Saved zip to {zip_path}")

    with zipfile.ZipFile(zip_path) as zf:
        zf.extract(RAW_CSV_FILENAME, path=dest_dir)
    print(f"Extracted {csv_path}")
    return csv_path


def _icd_group(value: object) -> str:
    if pd.isna(value) or str(value).strip() in {"", "?", "NULL"}:
        return "Unknown"
    text = str(value).strip()
    if text.startswith("V"):
        return "V"
    if text.startswith("E"):
        return "E"
    if text[0].isdigit():
        return text[0]
    return "Other"


def _top_specialty(series: pd.Series, n: int = TOP_SPECIALTY_COUNT) -> pd.Series:
    top = series.value_counts().head(n).index.tolist()
    return series.where(series.isin(top), other="Other")


def clean_raw(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.replace("?", pd.NA)

    df["readmit_30d"] = (df["readmitted"].astype(str).str.strip() == "<30").astype(int)
    df["readmit_30d_label"] = df["readmit_30d"].map({0: "No 30-day readmit", 1: "Readmit <30d"})

    df["age_mid"] = df["age"].map(AGE_MAP)
    df["diag_1_group"] = df["diag_1"].map(_icd_group)
    df["diag_2_group"] = df["diag_2"].map(_icd_group)
    df["diag_3_group"] = df["diag_3"].map(_icd_group)
    df["medical_specialty"] = _top_specialty(df["medical_specialty"].fillna("Unknown"))

    drop_cols = ID_COLUMNS + DROP_COLUMNS + ["age", "diag_1", "diag_2", "diag_3"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    keep = NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET, "readmit_30d_label"]
    return df[keep]


def load_raw(path: Path | None = None) -> pd.DataFrame:
    path = path or (DATA_RAW / RAW_CSV_FILENAME)
    if not path.exists():
        download_raw(path.parent)
    df = pd.read_csv(path, na_values=["?", "NULL", ""], low_memory=False)
    return clean_raw(df)


def save_processed(df: pd.DataFrame, path: Path | None = None) -> Path:
    path = path or (DATA_PROCESSED / PROCESSED_FILENAME)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Processed data saved: {path} ({len(df):,} rows)")
    return path


def load_processed(path: Path | None = None) -> pd.DataFrame:
    path = path or (DATA_PROCESSED / PROCESSED_FILENAME)
    if path.exists():
        return pd.read_csv(path)
    df = load_raw()
    save_processed(df, path)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Download UCI hospital readmissions data")
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()

    raw_path = download_raw()
    if args.download_only:
        return

    df = load_raw(raw_path)
    save_processed(df)
    rate = df[TARGET].mean()
    print(f"30-day readmission rate: {rate:.1%}")
    print(df["readmit_30d_label"].value_counts())


if __name__ == "__main__":
    main()
