# `dashboard.py` — Explainer

## What it is

A **Streamlit web dashboard** for an EEG (brain signal) analysis pipeline. It lets someone pick a subject/run from a public EEG dataset (EEGBCI, via the `mne` library), then walks through signal quality, preprocessing, extracted features, and some "clinical insight" comparisons — all with live plots.

## Structure, top to bottom

### 1. Imports & setup (lines 1–26)

Pulls in `pandas` / `matplotlib` for data and plots, `streamlit` for the UI, and `mne` for EEG signal processing. It also imports several custom modules from the project (`load_eeg`, `quality_check`, `preprocess`, `spectral_features`, `clinical_insight`) — these do the actual scientific work; the dashboard is just the UI layer on top of them.

### 2. The cached pipeline — `run_pipeline` (lines 33–49)

This is the core of the file. Given a `subject` and `run` number, it:

1. Loads the raw EEG recording.
2. Runs a channel quality check.
3. Builds two versions of the epoched data — **raw** and **clean** (after preprocessing/artifact rejection).
4. Computes spectral (frequency-band) features for both.

It's wrapped in `@st.cache_data`, so this expensive pipeline only re-runs when the subject/run changes — not every time the user tweaks a display option.

### 3. Plotting helpers (lines 52–119)

- **`band_power_per_channel` / `plot_topomap_row`** — compute power in each frequency band (delta, theta, alpha, etc.) per electrode and draw scalp "topomap" heatmaps, one per band, per condition (raw/clean).
- **`_with_montage`** — a small fix-up step, since the dataset's channel names don't match standard electrode-position templates until renamed.
- **`plot_psd_comparison`** — draws one chart overlaying the raw vs. clean power spectral density (power by frequency), normalized so each curve sums to 1.

### 4. A modal dialog (lines 122–142)

`show_condition_associations` pops up a window listing conditions from the literature that have been associated with an out-of-range feature — with a prominent disclaimer that this is not diagnostic.

### 5. The page itself (lines 148 onward)

This is where the UI is actually laid out, top to bottom:

- **Sidebar** — pick subject (1–109) and run (1–14); this triggers `run_pipeline`.
- **Section 1 — Signal Quality** — shows how many channels were checked/flagged bad, usable %, and a detail table.
- **Section 2 — Preprocessing** — shows epoch counts before/after cleaning, and how many were dropped.
- **Section 3 — Spectral Features** — tables comparing raw vs. clean feature values (band powers, theta/beta ratio, peak alpha frequency, etc.), with % change and a normalized comparison.
- **Section 4 — Clinical Insight** — a radio toggle between three modes:
  - *Within-subject baseline* — flags epochs that deviate from that subject's own typical activity (no population comparison).
  - *Literature reference ranges* — compares averaged values to broad illustrative literature ranges, with a button that opens the modal dialog of possible associations.
  - *Raw vs. clean* — runs the same literature-comparison logic on both raw and clean data to show how much preprocessing changes what gets flagged (i.e., separating real signal from artifact).

  Every mode carries explicit "not a diagnostic tool" disclaimers.
- **Section 5 — Visualizations** — renders the topomaps (raw and clean) and the PSD comparison plot built earlier.
- A closing caption notes more feature types (complexity, connectivity, etc.) are planned.

## Key takeaway

It's a **demo/proof-of-concept pipeline UI**, not a diagnostic app: load → quality-check → clean → extract features → compare raw vs. cleaned data → visualize, with heavy, repeated disclaimers that the "clinical insight" parts are illustrative only.
