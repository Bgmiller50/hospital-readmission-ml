"""Smoke tests for the hospital readmission pipeline."""

from pathlib import Path

import pandas as pd
import pytest

from src.analytics import run_analytics
from src.config import PROJECT_ROOT, TARGET
from src.eda import data_quality_summary, run_eda
from src.load_data import load_processed
from src.train import FEATURE_COLS, train_and_select


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    return load_processed()


@pytest.fixture
def df_sample(df: pd.DataFrame) -> pd.DataFrame:
    pos = df[df[TARGET] == 1].sample(min(2500, (df[TARGET] == 1).sum()), random_state=42)
    neg = df[df[TARGET] == 0].sample(min(2500, (df[TARGET] == 0).sum()), random_state=42)
    return pd.concat([pos, neg]).sample(frac=1, random_state=42).reset_index(drop=True)


def test_processed_data_loads(df: pd.DataFrame) -> None:
    assert len(df) > 90000
    assert TARGET in df.columns
    assert set(FEATURE_COLS).issubset(df.columns)


def test_target_is_binary(df: pd.DataFrame) -> None:
    assert set(df[TARGET].unique()).issubset({0, 1})


def test_eda_summary(df: pd.DataFrame) -> None:
    summary = data_quality_summary(df)
    assert summary["n_rows"] > 90000
    assert 5 < summary["readmit_30d_rate_pct"] < 25


def test_sql_analytics(df_sample: pd.DataFrame) -> None:
    report = run_analytics(df_sample)
    assert len(report["queries"]) == 3
    assert len(report["queries"]["03_los_readmission_buckets.sql"]) >= 3


def test_train_and_select(df_sample: pd.DataFrame) -> None:
    model, name, meta = train_and_select(df_sample)
    assert name in ("logistic_regression", "random_forest")
    assert meta["best_roc_auc"] > 0.55
    assert "cv_roc_auc_mean" in meta
    assert model.predict_proba(df_sample[FEATURE_COLS].head(5)).shape == (5, 2)


def test_eda_generates_figures(df_sample: pd.DataFrame, tmp_path: Path) -> None:
    out = tmp_path / "figures"
    report = run_eda(df_sample, out_dir=out)
    assert (out / "readmission_balance.png").exists()
    assert len(report["figures"]) >= 5


def test_project_structure() -> None:
    required = [
        PROJECT_ROOT / "src" / "load_data.py",
        PROJECT_ROOT / "src" / "analytics.py",
        PROJECT_ROOT / "src" / "train.py",
        PROJECT_ROOT / "sql" / "01_readmission_by_demographics.sql",
        PROJECT_ROOT / "notebooks" / "01_end_to_end_analysis.ipynb",
        PROJECT_ROOT / "reports" / "PROJECT_REPORT.md",
    ]
    for path in required:
        assert path.exists(), f"Missing: {path}"
