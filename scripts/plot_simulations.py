#!/usr/bin/env python3
"""Summarize Monte Carlo trials and reproduce the manuscript simulation figures."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
Z_VALUE = 1.959963984540054
METHOD_ORDER = ["dc", "adj", "dim", "debiased"]
METHOD_LABELS = {
    "dc": r"$\widehat{\tau}_{\mathrm{dc}}$",
    "adj": r"$\widehat{\tau}_{\mathrm{adj}}$",
    "dim": r"$\widehat{\tau}_{\mathrm{DIM}}$",
    "debiased": r"$\widehat{\tau}_{\mathrm{debias}}$",
}
METHOD_STYLES = {
    "dc": {"color": "#D62728", "marker": "o", "linestyle": "-"},
    "adj": {"color": "#2CA02C", "marker": "^", "linestyle": "--"},
    "dim": {"color": "#1F77B4", "marker": "*", "linestyle": "-."},
    "debiased": {"color": "#222222", "marker": "v", "linestyle": "-."},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir", type=Path, default=ROOT / "results" / "paper" / "simulation"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "figures" / "reproduced" / "paper"
    )
    parser.add_argument(
        "--variance-column",
        default="variance_paper",
        choices=["variance_paper", "variance_root_sum", "variance_young", "variance_alternative"],
        help="Variance convention used for coverage and interval length.",
    )
    return parser.parse_args()


def summarize(trials: pd.DataFrame, variance_column: str) -> pd.DataFrame:
    required = {
        "study",
        "parameter",
        "sample_size",
        "dimension",
        "repetition",
        "method",
        "true_ate",
        "estimate",
        variance_column,
    }
    missing = required.difference(trials.columns)
    if missing:
        raise ValueError(f"Trial data are missing columns: {sorted(missing)}")
    data = trials.copy()
    data["error"] = data["estimate"] - data["true_ate"]
    data["squared_error"] = data["error"] ** 2
    data["covered"] = data["error"].abs() <= Z_VALUE * np.sqrt(data[variance_column])
    data["ci_length"] = 2.0 * Z_VALUE * np.sqrt(data[variance_column])
    summary = (
        data.groupby(["study", "parameter", "sample_size", "dimension", "method"], as_index=False)
        .agg(
            repetitions=("repetition", "count"),
            mse=("squared_error", "mean"),
            bias=("error", "mean"),
            coverage=("covered", "mean"),
            ci_length=("ci_length", "mean"),
        )
        .sort_values(["study", "parameter", "sample_size", "method"])
    )
    summary["variance_column"] = variance_column
    return summary


def _plot_panel(
    ax: plt.Axes,
    data: pd.DataFrame,
    metric: str,
    *,
    log_y: bool,
    include_debiased: bool,
) -> None:
    methods = METHOD_ORDER if include_debiased else METHOD_ORDER[:3]
    for method in methods:
        selected = data[data["method"] == method].sort_values("sample_size")
        if selected.empty:
            continue
        ax.plot(
            selected["sample_size"],
            selected[metric],
            label=METHOD_LABELS[method],
            linewidth=1.3,
            markersize=4,
            **METHOD_STYLES[method],
        )
    ax.set_xscale("log")
    if log_y:
        ax.set_yscale("log")
    if metric == "coverage":
        ax.axhline(0.95, color="#888888", linewidth=0.8, linestyle=":")
        ax.set_ylim(-0.03, 1.03)
    ax.grid(True, which="both", color="#D8D8D8", linewidth=0.45)
    ax.set_xlabel("Sample size $n$")


def _metric_label(metric: str) -> str:
    return {
        "mse": "Mean squared error",
        "coverage": "Coverage rate",
        "ci_length": "Length of 95% CI",
        "bias": "Bias",
    }[metric]


def plot_combined(summary: pd.DataFrame, study: str, metric: str, output: Path) -> None:
    selected = summary[summary["study"] == study]
    parameters = sorted(selected["parameter"].unique())
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.35), sharex=False)
    include_debiased = study == "linear"
    parameter_symbol = r"\gamma" if study == "linear" else r"\alpha"
    for index, (ax, parameter) in enumerate(zip(axes.flat, parameters, strict=True)):
        panel = selected[np.isclose(selected["parameter"], parameter)]
        _plot_panel(ax, panel, metric, log_y=metric == "mse", include_debiased=include_debiased)
        ax.set_title(f"({chr(65 + index)}) ${parameter_symbol}={parameter:g}$", fontsize=10)
        ax.set_ylabel(_metric_label(metric))
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def plot_separate(summary: pd.DataFrame, study: str, metric: str, output_dir: Path) -> None:
    selected = summary[summary["study"] == study]
    include_debiased = study == "linear"
    parameter_symbol = r"\gamma" if study == "linear" else r"\alpha"
    stem = "linear" if study == "linear" else "holder"
    metric_suffix = "" if metric == "mse" else f"-{metric.replace('ci_', '')}"
    for parameter in sorted(selected["parameter"].unique()):
        panel = selected[np.isclose(selected["parameter"], parameter)]
        fig, ax = plt.subplots(figsize=(5.2, 3.8))
        _plot_panel(ax, panel, metric, log_y=metric == "mse", include_debiased=include_debiased)
        ax.set_ylabel(_metric_label(metric))
        ax.set_title(f"${parameter_symbol}={parameter:g}$")
        ax.legend(frameon=False, fontsize=9)
        fig.tight_layout()
        name = f"plot-{stem}{metric_suffix}-{parameter:g}.pdf"
        fig.savefig(output_dir / name, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    args = parse_args()
    frames = []
    for filename in ["linear_trials.csv.gz", "nonparametric_trials.csv.gz"]:
        path = args.input_dir / filename
        if path.exists():
            frames.append(pd.read_csv(path))
    if not frames:
        raise FileNotFoundError(f"No trial CSV files found in {args.input_dir}")
    trials = pd.concat(frames, ignore_index=True)
    summary = summarize(trials, args.variance_column)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "simulation_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"Wrote {summary_path}")

    filenames = {
        ("linear", "mse"): "simulation-linear.pdf",
        ("linear", "coverage"): "simulation-linear-coverage.pdf",
        ("linear", "ci_length"): "simulation-linear-length.pdf",
        ("nonparametric", "mse"): "nonpar-simulation.pdf",
        ("nonparametric", "coverage"): "nonpar-simulation-coverage.pdf",
        ("nonparametric", "ci_length"): "nonpar-simulation-length.pdf",
    }
    for (study, metric), filename in filenames.items():
        if study not in set(summary["study"]):
            continue
        plot_combined(summary, study, metric, args.output_dir / filename)
        plot_separate(summary, study, metric, args.output_dir)
        print(f"Wrote {args.output_dir / filename}")


if __name__ == "__main__":
    main()
