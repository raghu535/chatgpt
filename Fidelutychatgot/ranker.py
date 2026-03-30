#!/usr/bin/env python3
"""
Daily 0-DTE Ranker (LOCKED HEADERS) — FINAL (STOCKS)

What it does
- Reads your daily Fidelity export CSV (default: ExportTable.csv in the same folder)
- Computes derived signals + Final_Score + Rank + Flag + Gamma_Label + Conclusion
- Writes ranked_out.csv (same folder)
- Prints Top N to console (default 30) with readable rounding

No typing file names needed:
    python ranker.py
Optionally:
    python ranker.py --top 50
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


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


def rnorm(s: pd.Series) -> pd.Series:
    """Robust normalize to [0,1] using 5th-95th percentiles."""
    x = pd.to_numeric(s, errors="coerce")
    if x.notna().sum() == 0:
        return pd.Series(np.zeros(len(x)), index=s.index)

    lo, hi = np.nanpercentile(x, 5), np.nanpercentile(x, 95)
    if not np.isfinite(lo) or not np.isfinite(hi) or (hi - lo) == 0:
        return pd.Series(np.zeros(len(x)), index=s.index)

    return ((x - lo) / (hi - lo)).clip(0, 1)


def clip01(x: pd.Series) -> pd.Series:
    return pd.to_numeric(x, errors="coerce").clip(0, 1)


def ensure_required(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")


def pick_input_csv(explicit: str | None) -> Path:
    """
    Default behavior: use ExportTable.csv in the script folder.
    If not found, fallback to the newest ExportTable*.csv in the script folder.
    """
    script_dir = Path(__file__).resolve().parent

    if explicit:
        p = Path(explicit)
        if not p.is_absolute():
            p = script_dir / p
        if not p.exists():
            raise FileNotFoundError(f"Input not found: {p}")
        return p

    preferred = script_dir / "ExportTable.csv"
    if preferred.exists():
        return preferred

    cands = sorted(script_dir.glob("ExportTable*.csv"), key=lambda x: x.stat().st_mtime, reverse=True)
    if not cands:
        raise FileNotFoundError(
            "Could not find ExportTable.csv (or any ExportTable*.csv) next to this script."
        )
    return cands[0]


def score(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    # Cast numerics
    for c in REQUIRED:
        if c != "Symbol":
            out[c] = pd.to_numeric(out[c], errors="coerce")

    # Derived columns
    out["Prem_Total"] = out["Call Premium"].abs() + out["Put Premium"].abs()
    out["Net_Delta"] = out["Cumulative Call Delta"] + out["Cumulative Put Delta"]
    out["Net_Gamma"] = out["Cumulative Call Gamma"] - out["Cumulative Put Gamma"]
    out["Opt_Vol_Total"] = out["Call Volume"] + out["Put Volume"]
    out["RelVol_Total"] = out["Percent Average Call Volume"] + out["Percent Average Put Volume"]

    # Volatility components
    out["IV_Cheap"] = clip01(1 - (out["IV30 Percentile"] / 100.0))
    out["IV_Change_Str"] = rnorm(out["IV30 Change"].abs())
    out["IV_vs_HV10_Str"] = rnorm(out["IV30 vs. HV10"].abs())
    out["IV_vs_HV30_Str"] = rnorm(out["IV30 vs. HV30"].abs())

    # Flow/participation components
    out["Delta_Str"] = rnorm(out["Net_Delta"].abs())
    out["Gamma_Str"] = rnorm(out["Net_Gamma"].abs())
    out["Premium_Str"] = rnorm(out["Prem_Total"])
    out["Volume_Str"] = rnorm(out["Opt_Vol_Total"])
    out["RelVolume_Str"] = rnorm(out["RelVol_Total"])
    out["CPR_Str"] = rnorm(out["Call Put Ratio"].abs())

    # Risk framing components
    out["Tail_Risk_Str"] = rnorm(out["Sigma 1 Sigma 2 Ratio"])
    out["Sigma2_Shock_Str"] = rnorm(out["Sigma 2 Percentage Change"].abs())

    # Context / extension
    out["Extension_Str"] = rnorm(out["% Change from Open"].abs())

    # Bucket scores
    out["Score_Volatility"] = (
        4.0 * out["IV_Cheap"]
        + 1.5 * out["IV_Change_Str"]
        + 1.5 * out["IV_vs_HV10_Str"]
        + 1.0 * out["IV_vs_HV30_Str"]
    )

    out["Score_OrderFlow"] = (
        4.0 * out["Delta_Str"]
        + 3.5 * out["Gamma_Str"]
        + 3.0 * out["Premium_Str"]
        + 1.0 * out["CPR_Str"]
    )

    out["Score_Volume"] = (3.0 * out["Volume_Str"] + 3.0 * out["RelVolume_Str"])
    out["Score_Risk"] = (2.0 * out["Tail_Risk_Str"] + 1.5 * out["Sigma2_Shock_Str"])
    out["Score_Context"] = 2.0 * (1.0 - out["Extension_Str"])

    # Base score
    out["Final_Score"] = (
        out["Score_Volatility"]
        + out["Score_OrderFlow"]
        + out["Score_Volume"]
        + out["Score_Risk"]
        + out["Score_Context"]
    )

    # Event-risk / Premium without Delta
    out["Abs_Net_Delta"] = out["Net_Delta"].abs()
    out["Abs_Net_Gamma"] = out["Net_Gamma"].abs()

    out["Low_Delta_Str"] = 1.0 - rnorm(out["Abs_Net_Delta"])
    out["Low_Gamma_Str"] = 1.0 - rnorm(out["Abs_Net_Gamma"])

    out["Premium_Without_Delta"] = (
        (out["Premium_Str"] > 0.65)
        & (out["Low_Delta_Str"] > 0.60)
        & (out["Low_Gamma_Str"] > 0.55)
    )

    out["Score_EventRisk"] = (
        2.0 * out["IV_Cheap"]
        + 1.5 * out["IV_vs_HV30_Str"]
        + 1.5 * out["RelVolume_Str"]
        + 1.0 * out["Premium_Str"]
        + 1.0 * out["Low_Delta_Str"]
    )

    out["Final_Score"] = out["Final_Score"] + 0.6 * out["Score_EventRisk"]

    out["Conclusion"] = "—"
    out.loc[out["Score_EventRisk"] >= 4.5, "Conclusion"] = "Event Risk – Watch"
    out.loc[out["Premium_Without_Delta"], "Conclusion"] = "Paying for movement (not direction)"

    # Flags
    ivp = out["IV30 Percentile"]
    weak_dir = (out["Delta_Str"] < 0.40) & (out["Gamma_Str"] < 0.40)

    out["Flag"] = np.where(
        out["Final_Score"] < 6.0,
        "No-Trade",
        np.where((ivp >= 65) & weak_dir, "Premium-Selling", "Directional"),
    )

    # Gamma labels
    out["Gamma_Label"] = "—"
    out.loc[
        (out["Gamma_Str"] > 0.70) & (out["Delta_Str"] > 0.60) & (ivp < 75),
        "Gamma_Label",
    ] = "Gamma squeeze candidate"

    out.loc[
        (out["% Change from Open"].abs() > 8)
        & (out["IV30 Change"] < 0)
        & (out["Delta_Str"] < 0.50),
        "Gamma_Label",
    ] = "Trap risk"

    # Rank
    out = out.sort_values("Final_Score", ascending=False).reset_index(drop=True)
    out["Rank"] = np.arange(1, len(out) + 1)

    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--input",
        "-i",
        default=None,
        help="Optional. Default: ExportTable.csv next to script. If missing, newest ExportTable*.csv.",
    )
    ap.add_argument("--output", "-o", default="ranked_out.csv", help="Output ranked CSV")
    ap.add_argument("--top", type=int, default=30, help="Print Top N")
    args = ap.parse_args()

    in_path = pick_input_csv(args.input)
    out_path = Path(args.output)
    if not out_path.is_absolute():
        out_path = Path(__file__).resolve().parent / out_path

    print(f"Using input: {in_path.name}")

    df = pd.read_csv(in_path)
    ensure_required(df)

    ranked = score(df)

    # Save full precision to CSV
    ranked.to_csv(out_path, index=False)

    # Print readable top list (Final_Score rounded only for display)
    cols = ["Rank", "Symbol", "Final_Score", "Flag", "Gamma_Label", "Conclusion"]
    top_view = ranked[cols].head(args.top).copy()
    top_view["Final_Score"] = pd.to_numeric(top_view["Final_Score"], errors="coerce").round(2)

    print(f"\nTOP {args.top}")
    print(top_view.to_string(index=False))
    print(f"\nSaved: {out_path.name}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        raise SystemExit(1)
