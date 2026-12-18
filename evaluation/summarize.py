#!/usr/bin/env python3
"""
Summarize restoration evaluation results into report-ready CSV and Markdown tables.

Expected input columns (as in the supplied results.csv):
image, category, damage, level, pipeline, seconds, peak_vram_mb,
faces_restored, psnr, ssim, lpips, musiq, identity,
reference_faces_detected, output_faces_detected

Run from project root:
    python evaluation/summarize.py
    python evaluation/summarize.py --input results/eval/results.csv

Outputs:
    results/eval/summary.csv
        Mean metrics grouped by category, damage, level, and pipeline.

    results/eval/pipeline_summary.csv
        Overall mean metrics grouped by category and pipeline.

    results/eval/report_tables.md
        Markdown tables suitable for an evaluation report.

Face detection rate is calculated only over rows where category == "faces":
    count(output_faces_detected > 0) / number of face rows
It is not calculated on scene rows, since a scene is not expected to contain a
face. For scene groups, face_detection_rate is left blank.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "results" / "eval" / "results.csv"
DEFAULT_OUTPUT_DIR = ROOT / "results" / "eval"

GROUP_COLUMNS = ["category", "damage", "level", "pipeline"]
METRIC_COLUMNS = [
    "psnr", "ssim", "lpips", "musiq", "identity",
    "seconds", "peak_vram_mb", "faces_restored",
    "reference_faces_detected", "output_faces_detected",
]
REQUIRED_COLUMNS = [
    "image", "category", "damage", "level", "pipeline",
    "seconds", "peak_vram_mb", "psnr", "ssim", "lpips", "musiq",
    "identity", "output_faces_detected",
]


def load_results(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Results CSV not found: {path}")

    df = pd.read_csv(path)
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(
            "results.csv is missing required columns: " + ", ".join(missing)
        )

    # Convert metrics to numeric without turning missing identity values into 0.
    for column in METRIC_COLUMNS:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    for column in ("category", "damage", "level", "pipeline"):
        df[column] = df[column].astype("string").str.strip()

    df["output_faces_detected"] = pd.to_numeric(
        df["output_faces_detected"], errors="coerce"
    )

    invalid_categories = sorted(
        set(df["category"].dropna().str.lower()) - {"faces", "scenes"}
    )
    if invalid_categories:
        raise ValueError(f"Unexpected categories in results.csv: {invalid_categories}")

    if df.empty:
        raise ValueError("results.csv contains no result rows.")

    return df


def mean_table(df: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    available_metrics = [c for c in METRIC_COLUMNS if c in df.columns]
    grouped = (
        df.groupby(group_columns, dropna=False)[available_metrics]
        .mean(numeric_only=True)
        .reset_index()
    )
    counts = (
        df.groupby(group_columns, dropna=False)
        .size()
        .rename("n_images")
        .reset_index()
    )
    grouped = grouped.merge(counts, on=group_columns, how="left")

    # Detection rate is meaningful only for face-category rows.
    face_rows = df[df["category"].str.lower() == "faces"].copy()
    if not face_rows.empty:
        face_rows["_detected"] = (
            face_rows["output_faces_detected"].fillna(0) > 0
        ).astype(float)
        detection = (
            face_rows.groupby(group_columns, dropna=False)["_detected"]
            .mean()
            .rename("face_detection_rate")
            .reset_index()
        )
        grouped = grouped.merge(detection, on=group_columns, how="left")
    else:
        grouped["face_detection_rate"] = np.nan

    # Ensure the column exists even when input omitted optional detection counts.
    if "face_detection_rate" not in grouped:
        grouped["face_detection_rate"] = np.nan

    return grouped


def pipeline_table(df: pd.DataFrame) -> pd.DataFrame:
    """Overall per-category/per-pipeline means and face detection rate."""
    group_columns = ["category", "pipeline"]
    available_metrics = [c for c in METRIC_COLUMNS if c in df.columns]

    means = (
        df.groupby(group_columns, dropna=False)[available_metrics]
        .mean(numeric_only=True)
        .reset_index()
    )
    counts = (
        df.groupby(group_columns, dropna=False)
        .size().rename("n_rows").reset_index()
    )
    table = means.merge(counts, on=group_columns, how="left")

    face_rows = df[df["category"].str.lower() == "faces"].copy()
    if not face_rows.empty:
        face_rows["_detected"] = (
            face_rows["output_faces_detected"].fillna(0) > 0
        ).astype(float)
        detection = (
            face_rows.groupby("pipeline")["_detected"]
            .agg(["mean", "sum", "count"])
            .reset_index()
            .rename(columns={
                "mean": "face_detection_rate",
                "sum": "rows_with_face_detected",
                "count": "face_rows",
            })
        )
        table = table.merge(detection, on="pipeline", how="left")
    else:
        table["face_detection_rate"] = np.nan
        table["rows_with_face_detected"] = np.nan
        table["face_rows"] = np.nan

    # A scene pipeline's face detection rate is N/A, not zero.
    table.loc[table["category"].str.lower() != "faces", "face_detection_rate"] = np.nan
    table.loc[table["category"].str.lower() != "faces",
              ["rows_with_face_detected", "face_rows"]] = np.nan
    return table


def format_report_table(df: pd.DataFrame, title: str) -> str:
    """Create a Markdown table with consistent report-friendly rounding."""
    view = df.copy()
    for column in view.select_dtypes(include=["number"]).columns:
        if column == "face_detection_rate":
            view[column] = view[column].map(
                lambda value: "" if pd.isna(value) else f"{value * 100:.1f}%"
            )
        elif column in {"n_images", "n_rows", "faces_restored",
                        "reference_faces_detected", "output_faces_detected",
                        "rows_with_face_detected", "face_rows"}:
            view[column] = view[column].map(
                lambda value: "" if pd.isna(value) else f"{value:.0f}"
            )
        else:
            view[column] = view[column].map(
                lambda value: "" if pd.isna(value) else f"{value:.4f}"
            )

    return f"## {title}\n\n{view.to_markdown(index=False)}\n"


def main():
    parser = argparse.ArgumentParser(description="Summarize restoration results.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    df = load_results(args.input.resolve())
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Detailed table: one aggregate for each category × damage × level × pipeline.
    detailed = mean_table(df, GROUP_COLUMNS)
    detailed = detailed.sort_values(GROUP_COLUMNS).reset_index(drop=True)

    # Compact table: one aggregate per category × pipeline across all damage levels.
    overall = pipeline_table(df)
    overall = overall.sort_values(["category", "pipeline"]).reset_index(drop=True)

    detailed_path = args.output_dir / "summary.csv"
    overall_path = args.output_dir / "pipeline_summary.csv"
    report_path = args.output_dir / "report_tables.md"

    detailed.to_csv(detailed_path, index=False, float_format="%.6f")
    overall.to_csv(overall_path, index=False, float_format="%.6f")

    report = [
        "# Image Restoration Evaluation Summary\n",
        f"Source: `{args.input.resolve()}`\n",
        f"Total result rows: **{len(df)}**\n",
        f"Unique source images: **{df['image'].nunique()}**\n",
        format_report_table(overall, "Overall results by category and pipeline"),
        format_report_table(detailed, "Results by damage, level, and pipeline"),
        "## Metric interpretation\n",
        "- PSNR, SSIM, MUSIQ, identity: higher is better.\n",
        "- LPIPS, seconds, peak VRAM: lower is better.\n",
        "- Face detection rate: percentage of face-category result rows where "
        "`output_faces_detected > 0`. Scene rows are not included.\n",
        "- Identity means exclude missing values; they are not treated as zero.\n",
    ]
    report_path.write_text("\n".join(report), encoding="utf-8")

    print(f"Input rows:       {len(df)}")
    print(f"Unique images:    {df['image'].nunique()}")
    print(f"Detailed groups:  {len(detailed)}")
    print(f"Pipeline groups:  {len(overall)}")
    print(f"Saved: {detailed_path}")
    print(f"Saved: {overall_path}")
    print(f"Saved: {report_path}")


if __name__ == "__main__":
    main()
