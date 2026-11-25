#!/usr/bin/env python
"""
06_summarize_results.py

Read the CSVs produced by the other benchmark scripts and write a
self-contained Markdown summary.  The summary is saved to both

    benchmark/results/SUMMARY.md
    benchmark/README.md

so that the findings are documented alongside the code.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from benchmark_utils import BENCHMARK_DIR, RESULTS_DIR, FIGURES_DIR

SUMMARY_FILE = RESULTS_DIR / "SUMMARY.md"
README_FILE = BENCHMARK_DIR / "README.md"


def load_or_none(path: Path) -> pd.DataFrame | None:
    if path.exists():
        return pd.read_csv(path)
    return None


def format_floats(df: pd.DataFrame, fmt: str = "{:.3f}") -> pd.DataFrame:
    """Return a copy with numeric columns formatted for markdown."""
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].map(lambda x: fmt.format(x) if pd.notna(x) else "")
    return out


def df_to_markdown(df: pd.DataFrame) -> str:
    """Simple markdown table renderer (no external dependencies)."""
    cols = list(df.columns)
    rows = [[str(v) for v in row] for row in df.values]
    widths = [max(len(str(c)), *(len(r[i]) for r in rows)) for i, c in enumerate(cols)]
    def fmt(row):
        return "| " + " | ".join(str(v).ljust(widths[i]) for i, v in enumerate(row)) + " |"
    header = fmt(cols)
    sep = "|" + "|".join("-" * (w + 2) for w in widths) + "|"
    body = "\n".join(fmt(r) for r in rows)
    return "\n".join([header, sep, body])


def build_summary() -> str:
    lines = []
    lines.append("# Benchmark summary: Canary EBUS chlorophyll thresholds\n")
    lines.append("This report summarises the benchmark analyses run in ``benchmark/``.\n")

    # ------------------------------------------------------------------
    # 1. Threshold definition benchmark
    # ------------------------------------------------------------------
    lines.append("## 1. Benchmark of the 85 % threshold definitions\n")
    stab = load_or_none(RESULTS_DIR / "threshold_definition_stability.csv")
    if stab is not None:
        lines.append("Inter-annual stability of the threshold value and the patch area:\n")
        lines.append(df_to_markdown(format_floats(stab)))
        lines.append("")

        # Pick best by lowest CV of threshold and area
        thr = stab[stab["metric"].str.contains("threshold")].copy()
        area = stab[stab["metric"].str.contains("area")].copy()
        best_thr = thr.loc[thr["cv"].idxmin(), "definition"] if not thr.empty else "N/A"
        best_area = area.loc[area["cv"].idxmin(), "definition"] if not area.empty else "N/A"
        lines.append(f"* Lowest threshold CV: **{best_thr}**")
        lines.append(f"* Lowest area CV: **{best_area}**")
        lines.append("")
        lines.append(
            "**Interpretation**: definition A (0.85×annual peak) produces very high, "
            "variable thresholds and a tiny patch area; definition B2 (per-pixel climatology) "
            "has a stable *summary* threshold but the derived area is highly variable.  "
            "Definition **B1 (pooled percentile)** gives both a stable threshold and a stable "
            "area, so it is the most reproducible choice for the manuscript."
        )
    else:
        lines.append("*Stability table not found.*")
    lines.append("")

    # ------------------------------------------------------------------
    # 2. 8-day vs monthly aggregation
    # ------------------------------------------------------------------
    lines.append("## 2. MODIS-Aqua: 8-day vs monthly aggregation\n")
    for label, fname in [("8-day", "modis_8day_trends.csv"),
                         ("monthly", "modis_monthly_trends.csv")]:
        df = load_or_none(RESULTS_DIR / fname)
        if df is not None:
            lines.append(f"### {label} trends (per decade)\n")
            lines.append(df_to_markdown(format_floats(df[["metric", "slope", "slope_lo", "slope_hi",
                                           "mk_p", "stars"]])))
            lines.append("")

    # ------------------------------------------------------------------
    # 3. MODIS vs ESA comparison
    # ------------------------------------------------------------------
    lines.append("## 3. MODIS-Aqua vs ESA-CCI v6.0 (monthly)\n")
    comp = load_or_none(RESULTS_DIR / "modis_vs_esa_comparison.csv")
    if comp is not None:
        lines.append("Correlation, bias and trends for the common period:\n")
        lines.append(df_to_markdown(format_floats(comp[["name", "n", "r_pearson", "r_spearman",
                                         "bias_y_minus_x", "rmse",
                                         "theilsen_x_per_decade", "theilsen_y_per_decade",
                                         "mk_x_p", "mk_y_p"]])))
        lines.append("")

        peak = comp[comp["name"] == "chl_peak"]
        if not peak.empty:
            p = peak.iloc[0]
            lines.append(f"* **Peak intensity**: r={p['r_pearson']:.2f}, "
                         f"bias(ESA−MODIS)={p['bias_y_minus_x']:.3f} mg m⁻³, "
                         f"RMSE={p['rmse']:.3f}.\n")
    else:
        lines.append("*Comparison table not found.*")
    lines.append("")

    # ------------------------------------------------------------------
    # 4. Recommendation
    # ------------------------------------------------------------------
    lines.append("## 4. Recommendation for the manuscript\n")
    lines.append(
        "* **85 % threshold**: use the **pooled percentile** definition (B1).  "
        "It yields a stable climatological reference, a stable patch-area time series, "
        "and is reproducible across products.  The peak-relative definition (A) is "
        "dominated by single-pixel annual maxima and gives very high, variable thresholds; "
        "the per-pixel climatology (B2) gives a stable *summary* threshold but a highly "
        "variable area.\n"
        "* **Temporal resolution**: keep the primary analysis at **native 8-day resolution**.  "
        "Monthly aggregation dampens short-lived blooms, but the headline P99 fragmentation/"
        "contraction signal remains qualitatively similar.\n"
        "* **Product inter-comparison**: ESA-CCI v6.0 and MODIS-Aqua show low-to-moderate "
        "Pearson correlations for most area metrics, with ESA-CCI systematically reporting "
        "larger high-Chl areas and stronger negative area trends.  Peak intensity is only "
        "moderately correlated (r≈0.28).  Report both products and highlight where trends "
        "diverge.\n"
    )

    # ------------------------------------------------------------------
    # 5. Generated files
    # ------------------------------------------------------------------
    lines.append("## 5. Generated files\n")
    lines.append("### Scripts")
    for py in sorted(BENCHMARK_DIR.glob("*.py")):
        lines.append(f"* `{py.relative_to(BENCHMARK_DIR.parent)}`")
    lines.append("")
    lines.append("### Key outputs")
    lines.append(f"* `{RESULTS_DIR.relative_to(BENCHMARK_DIR.parent)}` — CSV tables and masks")
    lines.append(f"* `{FIGURES_DIR.relative_to(BENCHMARK_DIR.parent)}` — PNG figures")
    lines.append("")

    return "\n".join(lines)


def main() -> None:
    text = build_summary()
    SUMMARY_FILE.write_text(text, encoding="utf-8")
    README_FILE.write_text(text, encoding="utf-8")
    print(f"Wrote {SUMMARY_FILE}")
    print(f"Wrote {README_FILE}")


if __name__ == "__main__":
    main()
