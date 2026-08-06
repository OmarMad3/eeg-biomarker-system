import os
import sys

import pandas as pd
from openpyxl.styles import PatternFill

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from preprocess import build_both_conditions
from spectral_features import compute_spectral_features, summarize

SUBJECT = 1
RUNS = range(1, 15)
OUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw_vs_clean_by_run.xlsx")

FEATURES = ["delta", "theta", "alpha", "beta", "gamma", "tbr", "paf"]

# EEGBCI run -> task condition (physionet.org/content/eegmmidb documentation).
RUN_CONDITIONS = {
    1: "Baseline, resting, eyes open",
    2: "Baseline, resting, eyes closed",
    3: "Motor execution -- left/right fist",
    7: "Motor execution -- left/right fist",
    11: "Motor execution -- left/right fist",
    4: "Motor imagery -- left/right fist",
    8: "Motor imagery -- left/right fist",
    12: "Motor imagery -- left/right fist",
    5: "Motor execution -- both fists/feet",
    9: "Motor execution -- both fists/feet",
    13: "Motor execution -- both fists/feet",
    6: "Motor imagery -- both fists/feet",
    10: "Motor imagery -- both fists/feet",
    14: "Motor imagery -- both fists/feet",
}

# Row highlight color per condition group (light fills so text stays readable).
CONDITION_COLORS = {
    "Baseline, resting, eyes open": "FFDDEBF7",
    "Baseline, resting, eyes closed": "FFBDD7EE",
    "Motor execution -- left/right fist": "FFE2EFDA",
    "Motor imagery -- left/right fist": "FFC6E0B4",
    "Motor execution -- both fists/feet": "FFFCE4D6",
    "Motor imagery -- both fists/feet": "FFF8CBAD",
}


def main():
    per_run_rows = []

    for run in RUNS:
        print(f"Run {run}/{RUNS[-1]} ...", flush=True)
        raw_epochs, clean_epochs = build_both_conditions(subject=SUBJECT, run=run)

        raw_summary = summarize(compute_spectral_features(raw_epochs))
        clean_summary = summarize(compute_spectral_features(clean_epochs))

        for feat in FEATURES:
            raw_v = raw_summary[feat]
            clean_v = clean_summary[feat]
            pct_change = 100 * (clean_v - raw_v) / raw_v if raw_v != 0 else float("nan")

            per_run_rows.append({
                "condition": RUN_CONDITIONS[run],
                "run": run,
                "feature": feat,
                "raw": raw_v,
                "clean": clean_v,
                "% change": pct_change,
            })

    long_df = pd.DataFrame(per_run_rows)
    write_workbook(long_df, OUT_PATH)
    print(f"\nSaved -> {OUT_PATH}")


def write_workbook(long_df, out_path):
    # Stable sort: preserves each run's original FEATURES-ordered rows, just reorders by run.
    long_df = long_df.sort_values("run", kind="mergesort")

    # Wide view: rows = run (natural 1-14 order), columns = feature, values = % change.
    wide_df = long_df.pivot_table(index="run", columns="feature", values="% change", sort=False)[FEATURES]
    wide_df.insert(0, "condition", [RUN_CONDITIONS[run] for run in wide_df.index])

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        wide_df.to_excel(writer, sheet_name="% change by run")
        long_df.to_excel(writer, sheet_name="raw vs clean (long)", index=False)

        _color_rows_by_condition(writer.sheets["% change by run"], condition_col=2, header_rows=1)
        _color_rows_by_condition(writer.sheets["raw vs clean (long)"], condition_col=1, header_rows=1)


def _color_rows_by_condition(worksheet, condition_col, header_rows):
    """Fill each data row's cells based on the condition named in `condition_col` (1-indexed)."""
    for row in worksheet.iter_rows(min_row=header_rows + 1):
        condition = row[condition_col - 1].value
        color = CONDITION_COLORS.get(condition)
        if color is None:
            continue
        fill = PatternFill(start_color=color, end_color=color, fill_type="solid")
        for cell in row:
            cell.fill = fill


if __name__ == "__main__":
    main()
