"""
Computes the numbers needed for Results 3.6.

1. NUMERICAL CONCORDANCE (automated)
   Extracts every number the model stated in its narrative and matches each
   against the deterministic feature report, at the narrative's own
   precision — so a report value of 0.6723 counts as a match for "0.67".

   The resulting claim is exact and countable: "n of n numerical claims in
   the generated summary matched the computed values."

2. UNSUPPORTED STATEMENTS (manual — the script only assists)
   Unmatched numbers are printed with context. Non-numerical claims still
   need one careful read; no script catches "consistent with early decline".
"""

import re

# ----------------------------------------------------------------------
# Paste both outputs below, for the SAME recording.
# ----------------------------------------------------------------------
REPORT = """
Subject: 3, Run: 1 (Baseline, eyes open (resting state))
Condition analyzed: Resting state (fixed-length epochs)
Epoch length: 4.0s
Number of epochs: 14

Spectral features (relative band power, mean across epochs):
  delta: 0.3719
  theta: 0.2351
  alpha: 0.1575
  beta: 0.1733
  gamma: 0.0622
  tbr: 1.4389
  paf: 9.2143

Comparison against illustrative literature reference ranges:
  delta: value=0.372, range=0.35-0.55, status=within typical literature range
  theta: value=0.235, range=0.1-0.2, status=above typical literature range
  alpha: value=0.157, range=0.1-0.4, status=within typical literature range
  beta: value=0.173, range=0.1-0.2, status=within typical literature range
  gamma: value=0.062, range=0.01-0.05, status=above typical literature range
  tbr: value=1.439, range=0.8-2.0, status=within typical literature range
  paf: value=9.214, range=9.0-11.0, status=within typical literature range

Coherence (mean pairwise channel coherence per band, 0-1):
  delta: 0.713
  theta: 0.714
  alpha: 0.6979
  beta: 0.7862
  gamma: 0.835
"""

NARRATIVE = """
Based on the provided data, here are some observations and notes:

Pattern observations:

The subject's power distribution is relatively even across bands, with a slight dominance of delta and theta activity.
The alpha band has relatively low power (0.1575), which might be expected in a resting state, but it falls within the reference range.
Features outside illustrative reference ranges:

Theta band power (0.2351) is above the typical literature range (0.1-0.2).
Gamma band power (0.0622) is above the typical literature range (0.01-0.05).
Confounds and potential explanations:

The high theta band power could be due to drowsiness or increased arousal state, which might not necessarily indicate a pathological condition.
Similarly, the elevated gamma band power could be related to increased arousal or attention.
However, without further information on the subject's behavior, electrode placement, and other contextual factors, it is difficult to say for certain.
Plausible limitations:

The small number of epochs (14) might limit the reliability of the results, especially considering the relatively short epoch length (4s).
The illustrative reference ranges provided are broad and based on averages from larger datasets; individual differences can be significant.
As a reviewer, I would like to note that these results should not be used for diagnostic purposes. This analysis is strictly for descriptive purposes only.
Please keep in mind that this summary is based solely on the provided data and does not imply any specific clinical conclusion or diagnosis.
"""

NUM = re.compile(r"-?\d+(?:\.\d+)?")


def numbers(text):
    return [(float(m.group()), m.group(), m.start()) for m in NUM.finditer(text)]


def precision(raw):
    return len(raw.split(".")[1]) if "." in raw else 0


def context(text, i, raw, width=45):
    lo, hi = max(0, i - width), min(len(text), i + len(raw) + width)
    return " ".join(text[lo:hi].split())


def main():
    if "<paste" in REPORT or "<paste" in NARRATIVE:
        raise SystemExit(
            "REPORT and NARRATIVE still hold the placeholder text.\n"
            "Paste build_feature_report() into REPORT and run_llm_analysis()\n"
            "into NARRATIVE, for the same recording, then rerun."
        )

    report_vals = [v for v, _, _ in numbers(REPORT)]
    narr = numbers(NARRATIVE)

    if not report_vals:
        raise SystemExit("No numbers found in REPORT — check what you pasted.")
    if not narr:
        raise SystemExit(
            "No numbers found in NARRATIVE. Either the paste is empty, or the\n"
            "model produced prose containing no figures at all — which is\n"
            "itself worth reporting, since it means the narrative asserts\n"
            "nothing that can be checked against the computed values."
        )

    matched, unmatched = [], []
    for val, raw, idx in narr:
        p = precision(raw)
        hit = any(round(r, p) == round(val, p) for r in report_vals)
        (matched if hit else unmatched).append((val, raw, idx))

    total = len(narr)
    print("=" * 64)
    print("NUMERICAL CONCORDANCE")
    print("=" * 64)
    print(f"numbers in report             : {len(report_vals)}")
    print(f"numerical claims in narrative : {total}")
    print(f"matching the computed report  : {len(matched)}")
    print(f"not matched                   : {len(unmatched)}")
    print(f"concordance                   : {100*len(matched)/total:.1f}%")

    if unmatched:
        print("\nunmatched values — check each by hand:")
        for val, raw, idx in unmatched:
            print(f"  {raw:>10}   ...{context(NARRATIVE, idx, raw)}...")
    else:
        print("\nEvery numerical claim traced to a computed value.")

    print("\nAlso skim the MATCHED values: a number can appear in the report")
    print("yet be attached to the wrong feature in the narrative. The script")
    print("cannot detect that, and it is the more serious failure.")

    print("\n" + "=" * 64)
    print("MANUAL REVIEW — read the narrative once and count:")
    print("=" * 64)
    print("  [ ] statements naming a condition or diagnosis")
    print("  [ ] statements asserting a cause or mechanism")
    print("  [ ] comparisons or trends not present in the report")
    print("  [ ] any clinical recommendation")
    print("  Report the count; quote one verbatim if any occurred.")


def literature_counts(flags):
    """`flags` = your comparison records, each with status below/within/above."""
    total = len(flags)
    out = [f for f in flags if f["status"] != "within"]
    print(f"\ncomparisons evaluated : {total}")
    print(f"outside range         : {len(out)} ({100*len(out)/total:.1f}%)")
    for f in out:
        print(f"   {f.get('feature','?'):<24} {f['status']:<6} {f.get('channel','')}")


if __name__ == "__main__":
    main()