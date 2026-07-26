import os
import sys

import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import mne
from mne.datasets import eegbci

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "Spectral features"))

from load_eeg import load_test_raw
from quality_check import check_channel_quality
from preprocess import build_both_conditions
from spectral_features import compute_spectral_features, summarize, normalize_for_comparison, BANDS
from clinical_insight import (
    within_subject_insight,
    literature_comparison_insight,
    condition_association_insight,
)


st.set_page_config(page_title="EEG Biomarker Dashboard", layout="wide")


# ---------------------------------------------------------------
# CACHED PIPELINE RUN -- so changing a display option doesn't
# re-run the whole pipeline, only changing subject/run does.
# ---------------------------------------------------------------
@st.cache_data(show_spinner="Running pipeline (load -> quality check -> preprocess -> spectral features)...")
def run_pipeline(subject, run):
    raw = load_test_raw(subject=subject, run=run)
    quality_report = check_channel_quality(raw)

    raw_epochs, clean_epochs = build_both_conditions(subject=subject, run=run)

    raw_results = compute_spectral_features(raw_epochs)
    clean_results = compute_spectral_features(clean_epochs)

    return {
        "quality_report": quality_report,
        "raw_epochs": raw_epochs,
        "clean_epochs": clean_epochs,
        "raw_results": raw_results,
        "clean_results": clean_results,
    }


def band_power_per_channel(epochs):
    """
    Compute band power per CHANNEL, averaged across epochs -- this is
    the quantity a topomap plots (one value per electrode), distinct
    from spectral_features.py's per-epoch, channel-averaged output.
    """
    psd = epochs.compute_psd(method="welch", fmin=1, fmax=40, verbose=False)
    data, freqs = psd.get_data(return_freqs=True)  # (n_epochs, n_channels, n_freqs)
    mean_over_epochs = data.mean(axis=0)             # (n_channels, n_freqs)

    band_power = {}
    for lo, hi, name in BANDS:
        mask = (freqs >= lo) & (freqs < hi)
        band_power[name] = mean_over_epochs[:, mask].mean(axis=1)  # (n_channels,)
    return band_power


def _with_montage(epochs):
    """
    Return a copy of epochs with standard 10-05 electrode positions attached.
    EEGBCI channel names (e.g. "Fc5.") don't match any montage as-is, so
    topomap plotting needs them standardized first.
    """
    epochs = epochs.copy()
    eegbci.standardize(epochs)
    epochs.set_montage("standard_1005", on_missing="ignore")
    return epochs


def plot_topomap_row(epochs, title):
    """Build a matplotlib figure: one topomap per band, for one condition."""
    epochs = _with_montage(epochs)
    band_power = band_power_per_channel(epochs)
    band_names = [b[2] for b in BANDS]

    fig, axes = plt.subplots(1, len(band_names), figsize=(15, 3))
    fig.suptitle(title)

    for ax, band_name in zip(axes, band_names):
        mne.viz.plot_topomap(
            band_power[band_name], epochs.info, axes=ax, show=False
        )
        ax.set_title(band_name)

    fig.tight_layout()
    return fig


def plot_psd_comparison(raw_epochs, clean_epochs):
    """Normalized PSD (relative power, each curve sums to 1) averaged across channels and epochs, raw vs. clean overlaid."""
    fig, ax = plt.subplots(figsize=(9, 5))

    for epochs, label, color in [
        (raw_epochs, "Raw", "tab:red"),
        (clean_epochs, "Clean", "tab:blue"),
    ]:
        psd = epochs.compute_psd(method="welch", fmin=1, fmax=45, verbose=False)
        data, freqs = psd.get_data(return_freqs=True)  # (n_epochs, n_channels, n_freqs)
        mean_psd = data.mean(axis=(0, 1))                # average over epochs & channels
        norm_psd = mean_psd / mean_psd.sum()             # relative power: fraction of total power
        ax.plot(freqs, norm_psd, label=label, color=color)

    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Relative power (fraction of total power)")
    ax.set_title("Normalized PSD \u2014 Raw vs. Clean (averaged across channels & epochs)")
    ax.legend()
    ax.grid(alpha=0.3)
    return fig


@st.dialog("Possible literature associations", width="large")
def show_condition_associations(condition_results):
    """Modal window listing conditions the literature has associated with each out-of-range feature."""
    st.error(
        "**Not a diagnostic tool.** These are conditions mentioned somewhere "
        "in the EEG literature alongside a feature value outside the "
        "illustrative reference range shown in the panel behind this "
        "window -- nothing more. Evidence quality varies widely, several "
        "associations below are contested or unreplicated, and confounds "
        "like age, medication, and arousal state are not accounted for. A "
        "single out-of-range feature is not evidence of any of these "
        "conditions."
    )
    for row in condition_results:
        st.subheader(f"{row['feature']} — {row['status']} (value: {row['value']})")
        for assoc in row["possible_associations"]:
            st.markdown(f"**{assoc['condition']}**")
            st.caption(assoc["evidence"])
        st.divider()
    if st.button("Close"):
        st.rerun()


# ---------------------------------------------------------------
# SIDEBAR CONTROLS
# ---------------------------------------------------------------
st.sidebar.header("Recording")
subject = st.sidebar.number_input("Subject", min_value=1, max_value=109, value=1, step=1)
run = st.sidebar.number_input("Run", min_value=1, max_value=14, value=1, step=1)

results = run_pipeline(subject, run)

# ---------------------------------------------------------------
# HEADER
# ---------------------------------------------------------------
st.title("EEG Biomarker Pipeline \u2014 Dashboard")
st.caption(f"Subject {subject}, Run {run} \u00b7 Spectral feature family \u00b7 Raw vs. preprocessed comparison")

# ---------------------------------------------------------------
# QUALITY PANEL
# ---------------------------------------------------------------
st.header("1. Signal Quality")
quality_df = pd.DataFrame(results["quality_report"])
n_bad = quality_df["flagged_bad"].sum()

col1, col2, col3 = st.columns(3)
col1.metric("Channels checked", len(quality_df))
col2.metric("Flagged bad", int(n_bad))
col3.metric("Usable %", f"{100 * (1 - n_bad / len(quality_df)):.1f}%")

with st.expander("Per-channel quality detail"):
    st.dataframe(quality_df, width="stretch")

# ---------------------------------------------------------------
# PREPROCESSING PANEL
# ---------------------------------------------------------------
st.header("2. Preprocessing (filter + amplitude rejection)")
raw_epochs = results["raw_epochs"]
clean_epochs = results["clean_epochs"]

col1, col2, col3 = st.columns(3)
col1.metric("Raw epochs", len(raw_epochs))
col2.metric("Clean epochs", len(clean_epochs))
col3.metric("Dropped by amplitude rejection", len(raw_epochs) - len(clean_epochs))

# ---------------------------------------------------------------
# SPECTRAL FEATURES PANEL
# ---------------------------------------------------------------
st.header("3. Spectral Features \u2014 Raw vs. Clean")

raw_summary = summarize(results["raw_results"])
clean_summary = summarize(results["clean_results"])

comparison_rows = []
for k in raw_summary:
    raw_v = raw_summary[k]
    clean_v = clean_summary[k]
    pct_change = 100 * (clean_v - raw_v) / raw_v if raw_v != 0 else float("nan")
    comparison_rows.append({
        "feature": k, "raw": round(raw_v, 3), "clean": round(clean_v, 3),
        "% change": f"{pct_change:+.1f}%"
    })

st.dataframe(pd.DataFrame(comparison_rows), width="stretch")

raw_norm, clean_norm = normalize_for_comparison(raw_summary, clean_summary)
normalized_rows = [
    {"feature": k, "raw (norm)": round(raw_norm[k], 3), "clean (norm)": round(clean_norm[k], 3)}
    for k in raw_norm
]
st.caption("Min-max normalized (0-1 scale, per-feature raw/clean range) — makes tbr and paf comparable to the band-power fractions.")
st.dataframe(pd.DataFrame(normalized_rows), width="stretch")

with st.expander("Per-epoch spectral feature tables"):
    tab1, tab2 = st.tabs(["Raw", "Clean"])
    with tab1:
        st.dataframe(pd.DataFrame(results["raw_results"]), width="stretch")
    with tab2:
        st.dataframe(pd.DataFrame(results["clean_results"]), width="stretch")

# ---------------------------------------------------------------
# PLOTS -- generated live from the pipeline's actual output
# ---------------------------------------------------------------
# ---------------------------------------------------------------
# CLINICAL INSIGHT PANEL
# ---------------------------------------------------------------
st.header("4. Clinical Insight")
st.warning(
    "This panel is a proof-of-concept demonstration of the pipeline's "
    "architecture, not a validated clinical or diagnostic tool. No claim "
    "is made about this subject's health status."
)

insight_mode = st.radio(
    "Approach",
    ["Within-subject baseline", "Literature reference ranges (illustrative)"],
    horizontal=True,
)

if insight_mode == "Within-subject baseline":
    st.caption(
        "Flags individual epochs that deviate from THIS subject's own "
        "typical activity. Makes no claim about population norms -- an "
        "internal-consistency check only."
    )
    epoch_flags, baseline_stats = within_subject_insight(results["clean_results"])
    st.dataframe(pd.DataFrame(epoch_flags), width="stretch")

else:
    st.caption(
        "Compares this subject's averaged values against broad, "
        "approximate ranges drawn from published EEG literature. These "
        "are NOT validated for this specific pipeline, montage, or "
        "recording condition -- illustrative only, not diagnostic "
        "cutoffs. TBR's clinical validity in particular is actively "
        "contested in the literature."
    )
    clean_summary_for_insight = summarize(results["clean_results"])
    lit_results = literature_comparison_insight(clean_summary_for_insight)
    st.dataframe(pd.DataFrame(lit_results), width="stretch")

    condition_results = condition_association_insight(lit_results)
    if condition_results:
        n = len(condition_results)
        if st.button(
            f"View possible literature associations ({n} feature{'s' if n != 1 else ''} out of range)",
            icon=":material/menu_book:",
        ):
            show_condition_associations(condition_results)
    else:
        st.caption("All features fall within the illustrative literature range — no literature associations to surface.")

# ---------------------------------------------------------------
# PLOTS -- generated live from the pipeline's actual output
# ---------------------------------------------------------------
st.header("5. Visualizations")

st.subheader("Band-power topography")
st.pyplot(plot_topomap_row(raw_epochs, "Raw"))
st.pyplot(plot_topomap_row(clean_epochs, "Clean"))

st.subheader("Power spectral density")
st.pyplot(plot_psd_comparison(raw_epochs, clean_epochs))

st.divider()
st.caption(
    "Future feature families (complexity, connectivity, epilepsy, asymmetry) "
    "will get their own panels here as they're built."
)