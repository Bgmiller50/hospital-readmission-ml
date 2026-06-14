"""Exploratory data analysis — summary stats and figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import CATEGORICAL_FEATURES, FIGURES_DIR, NUMERIC_FEATURES, TARGET, rel_path
from src.load_data import load_processed


def data_quality_summary(df: pd.DataFrame) -> dict:
    missing = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET]].isna().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    target_counts = df[TARGET].value_counts().to_dict()
    target_pct = (df[TARGET].value_counts(normalize=True) * 100).round(1).to_dict()

    return {
        "n_rows": int(len(df)),
        "n_encounters": int(len(df)),
        "n_features": len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES),
        "readmit_30d_rate_pct": round(float(df[TARGET].mean() * 100), 2),
        "missing_counts": {k: int(v) for k, v in missing.items() if v > 0},
        "missing_pct": {k: float(v) for k, v in missing_pct.items() if v > 0},
        "target_counts": {str(k): int(v) for k, v in target_counts.items()},
        "target_pct": {str(k): float(v) for k, v in target_pct.items()},
        "median_los_days": float(df["time_in_hospital"].median()),
        "median_medications": float(df["num_medications"].median()),
    }


def plot_readmission_rate(df: pd.DataFrame, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df["readmit_30d_label"].value_counts()
    counts.plot(kind="bar", ax=ax, color=["#4C78A8", "#E45756"])
    ax.set_title("30-day readmission class balance")
    ax.set_ylabel("Encounters")
    ax.set_xlabel("")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    fig.tight_layout()
    path = out_dir / "readmission_balance.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_los_by_readmit(df: pd.DataFrame, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.boxplot(data=df, x="readmit_30d_label", y="time_in_hospital", palette=["#4C78A8", "#E45756"], ax=ax)
    ax.set_title("Length of stay by 30-day readmission status")
    ax.set_xlabel("")
    ax.set_ylabel("Days in hospital")
    fig.tight_layout()
    path = out_dir / "los_by_readmission.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_prior_utilization(df: pd.DataFrame, out_dir: Path) -> Path:
    util_cols = ["number_outpatient", "number_emergency", "number_inpatient"]
    plot_df = df.melt(
        id_vars="readmit_30d_label",
        value_vars=util_cols,
        var_name="visit_type",
        value_name="count",
    )
    plot_df["visit_type"] = plot_df["visit_type"].str.replace("number_", "").str.title()

    g = sns.catplot(
        data=plot_df,
        x="readmit_30d_label",
        y="count",
        col="visit_type",
        kind="box",
        sharey=False,
        height=3.5,
        aspect=1.1,
        palette=["#4C78A8", "#E45756"],
    )
    g.fig.suptitle("Prior-year utilization by readmission status", y=1.04)
    path = out_dir / "prior_utilization.png"
    g.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(g.fig)
    return path


def plot_readmit_by_specialty(df: pd.DataFrame, out_dir: Path) -> Path:
    specialty_rate = (
        df.groupby("medical_specialty")[TARGET]
        .agg(rate="mean", n="count")
        .query("n >= 200")
        .sort_values("rate", ascending=False)
        .head(12)
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    specialty_rate["rate"].plot(kind="barh", ax=ax, color="#E45756")
    ax.set_title("30-day readmission rate by specialty (n ≥ 200)")
    ax.set_xlabel("Readmission rate")
    ax.set_ylabel("")
    fig.tight_layout()
    path = out_dir / "readmit_by_specialty.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_medications_by_readmit(df: pd.DataFrame, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.boxplot(data=df, x="readmit_30d_label", y="num_medications", palette=["#4C78A8", "#E45756"], ax=ax)
    ax.set_title("Medication count by readmission status")
    ax.set_xlabel("")
    ax.set_ylabel("Distinct medications")
    fig.tight_layout()
    path = out_dir / "medications_by_readmission.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def run_eda(df: pd.DataFrame | None = None, out_dir: Path | None = None) -> dict:
    if df is None:
        df = load_processed()
    out_dir = out_dir or FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = data_quality_summary(df)
    figures = {
        "readmission_balance": rel_path(plot_readmission_rate(df, out_dir)),
        "los_by_readmission": rel_path(plot_los_by_readmit(df, out_dir)),
        "prior_utilization": rel_path(plot_prior_utilization(df, out_dir)),
        "readmit_by_specialty": rel_path(plot_readmit_by_specialty(df, out_dir)),
        "medications_by_readmission": rel_path(plot_medications_by_readmit(df, out_dir)),
    }

    report = {"summary": summary, "figures": figures}
    report_path = out_dir.parent / "eda_summary.json"
    report_path.write_text(json.dumps(report, indent=2))

    print(f"EDA complete — {summary['n_rows']:,} encounters")
    print(f"30-day readmission rate: {summary['readmit_30d_rate_pct']}%")
    print(f"Report saved: {report_path}")
    return report


def main() -> None:
    run_eda()


if __name__ == "__main__":
    main()
