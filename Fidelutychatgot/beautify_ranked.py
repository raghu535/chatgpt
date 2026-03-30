#!/usr/bin/env python3
"""
Beautify ranked output into a readable Excel file (2 decimals).

Default usage (no filenames):
    python beautify_ranked.py

What it does:
- Reads ranked_out.csv next to this script (or newest ranked*.csv fallback)
- Writes ranked_pretty.xlsx next to this script
- Formats:
  - Rank + Volume-like columns as integers (0 decimals)
  - Most numeric columns as 2 decimals
  - Booleans remain TRUE/FALSE
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def pick_input_csv(explicit: str | None) -> Path:
    """
    Default behavior:
      1) ranked_out.csv next to script
      2) newest ranked*.csv next to script
    """
    script_dir = Path(__file__).resolve().parent

    if explicit:
        p = Path(explicit)
        if not p.is_absolute():
            p = script_dir / p
        if not p.exists():
            raise FileNotFoundError(f"Input not found: {p}")
        return p

    preferred = script_dir / "ranked_out.csv"
    if preferred.exists():
        return preferred

    cands = sorted(script_dir.glob("ranked*.csv"), key=lambda x: x.stat().st_mtime, reverse=True)
    if not cands:
        raise FileNotFoundError("Could not find ranked_out.csv (or any ranked*.csv) next to this script.")
    return cands[0]


def autosize_columns(ws, df: pd.DataFrame, max_width: int = 60) -> None:
    for i, col in enumerate(df.columns, start=1):
        header_len = len(str(col))
        try:
            series = df[col].astype(str)
            max_len = max(series.map(len).max(), header_len)
        except Exception:
            max_len = header_len
        ws.column_dimensions[ws.cell(row=1, column=i).column_letter].width = min(max_len + 2, max_width)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--input", "-i", default=None,
        help="Optional. Default: ranked_out.csv next to script. If missing, newest ranked*.csv."
    )
    ap.add_argument("--output", "-o", default="ranked_pretty.xlsx", help="Output Excel file")
    args = ap.parse_args()

    script_dir = Path(__file__).resolve().parent
    in_path = pick_input_csv(args.input)

    out_path = Path(args.output)
    if not out_path.is_absolute():
        out_path = script_dir / out_path

    print(f"Using input: {in_path.name}")

    df = pd.read_csv(in_path)

    # Identify column types
    bool_cols = [c for c in df.columns if df[c].dtype == bool]

    # Heuristic integer columns (no decimals)
    int_like_cols = set()
    for c in df.columns:
        name = c.lower()
        if c in {"Rank"}:
            int_like_cols.add(c)
        # Common volume/count fields
        if "volume" in name or name.endswith("_vol") or "opt_vol" in name:
            int_like_cols.add(c)
        # Some exports have "Count" style fields
        if "count" in name:
            int_like_cols.add(c)

    # Ensure we only treat numeric cols as int-like
    int_like_cols = {c for c in int_like_cols if pd.api.types.is_numeric_dtype(df[c])}

    # All other numeric columns -> 2 decimals
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    two_dec_cols = [c for c in numeric_cols if c not in int_like_cols]

    # Write with formatting
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Ranked")
        wb = writer.book
        ws = writer.sheets["Ranked"]

        # Freeze header + enable filter
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions

        # Create formats
        from openpyxl.styles import Font, Alignment
        from openpyxl.utils import get_column_letter

        header_font = Font(bold=True)
        for cell in ws[1]:
            cell.font = header_font
            cell.alignment = Alignment(vertical="center")

        # Apply number formats
        col_index = {col: idx + 1 for idx, col in enumerate(df.columns)}

        # Int-like -> 0 decimals
        for c in int_like_cols:
            j = col_index[c]
            for r in range(2, ws.max_row + 1):
                ws.cell(row=r, column=j).number_format = "0"

        # Two-decimal cols -> 2 decimals
        for c in two_dec_cols:
            j = col_index[c]
            for r in range(2, ws.max_row + 1):
                ws.cell(row=r, column=j).number_format = "0.00"

        # Booleans -> keep as TRUE/FALSE (Excel general)
        for c in bool_cols:
            j = col_index[c]
            for r in range(2, ws.max_row + 1):
                ws.cell(row=r, column=j).number_format = "General"

        # Make it readable
        autosize_columns(ws, df)

    print(f"Beautified file saved → {out_path.name}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        raise SystemExit(1)
