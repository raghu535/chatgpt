#!/usr/bin/env python3
"""
Daily 0-DTE Ranker (LOCKED HEADERS) — AUTO MODE

- Auto-picks latest ExportTable*.csv in the current folder
- Scores ALL rows
- Writes ranked_out.csv (includes Final_Score + all derived cols)
- Prints Top N summary to console

Run:
  python ranker.py
"""

from __future__ import annotations
import os
import sys
import numpy as np
import pandas as pd


# -----------------------------
# SETTINGS (edit if you want)
# -----------------------------
AUTO_INPUT_PREFIXES = ("ExportTable",)   # matches ExportTable (4).csv etc
OUTPUT_CSV = "ranked_out.csv"
TOP_N = 25


REQUIRED = [
    "Symbol",
    "% Change from Open",
    "IV30 Change",
    "IV30 vs. HV10",
    "Call Premium",
    "Put Premium",
    "Cumulative Call Delta",
    "Cumulative Put Delta",
    "Cumulative Put Gamma",
    "Cumulative Call Gamma",
    "Call Put Ratio",
    "Call Volume",
    "Put Volume",
    "Sigma 1 Sigma 2 Ratio",
    "Sigma 2 Percentage Change",
    "IV30 Percentile",
    "IV30 vs. HV30",
    "Percent Average Put Volume",
    "Percent Average Call Volume",
]


def pick_latest_input() -> str:
    files = [f for f in os.listdir(".") if f.lower().endswith(".csv")]
    if not files:
        raise FileNotFoundError("No CSV files found in current folder.")

    # Prefer ExportTable*.csv
    candidates = [
        f for f in files
        if any(f.startswith(p) for p in AUTO_INPUT_PREFIXES)
    ]
    if candidates:
        return max(candidates, key=os.path.getmtime)

    # Fallback: newest CSV
    return max(files, key=os.path.getmtime)


def rnorm(s: pd.Series) -> pd.Series:
    """Robust normalize to [0,1] using 5th-95th percentiles."""
    x = pd.to_numeric(s, errors="coerce")
    lo, hi = np.nanpercentile(x, 5), np.nanpercentile(x, 95)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo == 0:
        return pd.Series(np.zeros(len(x)), index=s.index)
    return ((x - lo) / (hi - lo)).clip(0, 1)


def clip01(x: pd.Series) -> pd.Series:
    return pd.to_numeric(x, errors="coerce").clip(0, 1)


def ensure_required(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")


def score(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    # Cast numerics
    for c in REQUIRED:
        if c != "Symbol":
            out[c] = pd.to_numeric(out[c], errors="coerce")

    # --- Derived columns ---
    out["Prem_Total"] = out["Call Premium"].abs() + out["Put Premium"].abs()
    out["Net_Delta"]  = out["Cumulative Call Delta"] + out["Cumulative Put Delta"]  # put delta often negative
    out["Net_Gamma"]  = out["Cumulative Call Gamma"] - out["Cumulative Put Gamma"]
    out["Opt_Vol_Total"] = out["Call Volume"] + out["Put Volume"]
    out["RelVol_Total"]  = out["Percent Average Call Volume"] + out["Percent Average Put Volume"]

    # Volatility components
    out["IV_Cheap"] = clip01(1 - (out["IV30 Percentile"] / 100.0))
    out["IV_Change_Str"] = rnorm(out["IV30 Change"].abs())
    out["IV_vs_HV10_Str"] = rnorm(out["IV30 vs. HV10"].abs())
    out["IV_vs_HV30_Str"] = rnorm(out["IV30 vs. HV30"].abs())

    # Flow/participation components
    out["Delta_Str"] = rnorm(out["Net_Delta"].abs())
    out["Gamma_Str"] = rnorm(out["Net_Gamma"].abs())
    out["Premium_Str"] = rnorm(out["Prem_Total"])
    out["Volume_Str"]  = rnorm(out["Opt_Vol_Total"])
    out["RelVolume_Str"] = rnorm(out["RelVol_Total"])
    out["CPR_Str"] = rnorm(out["Call Put Ratio"].abs())

    # Risk framing components
    out["Tail_Risk_Str"] = rnorm(out["Sigma 1 Sigma 2 Ratio"])
    out["Sigma2_Shock_Str"] = rnorm(out["Sigma 2 Percentage Change"].abs())

    # Context / extension
    out["Extension_Str"] = rnorm(out["% Change from Open"].abs())  # bigger = more extended

    # --- Bucket scores ---
    out["Score_Volatility"] = (
        4.0*out["IV_Cheap"] +
        1.5*out["IV_Change_Str"] +
        1.5*out["IV_vs_HV10_Str"] +
        1.0*out["IV_vs_HV30_Str"]
    )

    out["Score_OrderFlow"] = (
        4.0*out["Delta_Str"] +
        3.5*out["Gamma_Str"] +
        3.0*out["Premium_Str"] +
        1.0*out["CPR_Str"]
    )

    out["Score_Volume"] = (
        3.0*out["Volume_Str"] +
        3.0*out["RelVolume_Str"]
    )

    out["Score_Risk"] = (
        2.0*out["Tail_Risk_Str"] +
        1.5*out["Sigma2_Shock_Str"]
    )

    out["Score_Context"] = (
        2.0*(1.0 - out["Extension_Str"])
    )

    # --- Final score ---
    out["Final_Score"] = (
        out["Score_Volatility"] +
        out["Score_OrderFlow"] +
        out["Score_Volume"] +
        out["Score_Risk"] +
        out["Score_Context"]
    )

    # --- Event-risk / premium-without-delta ---
    out["Abs_Net_Delta"] = out["Net_Delta"].abs()
    out["Abs_Net_Gamma"] = out["Net_Gamma"].abs()
    out["Low_Delta_Str"] = 1.0 - rnorm(out["Abs_Net_Delta"])
    out["Low_Gamma_Str"] = 1.0 - rnorm(out["Abs_Net_Gamma"])

    out["Premium_Without_Delta"] = (
        (out["Premium_Str"] > 0.65) &
        (out["Low_Delta_Str"] > 0.60) &
        (out["Low_Gamma_Str"] > 0.55)
    )

    out["Score_EventRisk"] = (
        2.0*out["IV_Cheap"] +
        1.5*out["IV_vs_HV30_Str"] +
        1.5*out["RelVolume_Str"] +
        1.0*out["Premium_Str"] +
        1.0*out["Low_Delta_Str"]
    )

    out["Final_Score"] = out["Final_Score"] + 0.6*out["Score_EventRisk"]

    out["Conclusion"] = "—"
    out.loc[out["Score_EventRisk"] >= 4.5, "Conclusion"] = "Event Risk – Watch"
    out.loc[out["Premium_Without_Delta"], "Conclusion"] = "Paying for movement (not direction)"

    # Flags
    ivp = out["IV30 Percentile"]
    weak_dir = (out["Delta_Str"] < 0.40) & (out["Gamma_Str"] < 0.40)

    out["Flag"] = np.where(
        out["Final_Score"] < 6.0, "No-Trade",
        np.where((ivp >= 65) & weak_dir, "Premium-Selling", "Directional")
    )

    # Gamma labels
    out["Gamma_Label"] = "—"
    out.loc[
        (out["Gamma_Str"] > 0.70) & (out["Delta_Str"] > 0.60) & (ivp < 75),
        "Gamma_Label"
    ] = "Gamma squeeze candidate"

    out.loc[
        (out["% Change from Open"].abs() > 8) & (out["IV30 Change"] < 0) & (out["Delta_Str"] < 0.50),
        "Gamma_Label"
    ] = "Trap risk"

    # Rank
    out = out.sort_values("Final_Score", ascending=False).reset_index(drop=True)
    out["Rank"] = np.arange(1, len(out) + 1)
    return out


def main():
    input_csv = pick_latest_input()
    print(f"Using input: {input_csv}")

    df = pd.read_csv(input_csv)
    ensure_required(df)

    ranked = score(df)
    ranked.to_csv(OUTPUT_CSV, index=False)

    print(f"\nSaved: {OUTPUT_CSV}")
    print("\nTOP", TOP_N)
    cols = ["Rank", "Symbol", "Final_Score", "Flag", "Gamma_Label", "Conclusion"]
    print(ranked[cols].head(TOP_N).to_string(index=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
