import os
import sys

import numpy as np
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
from preprocess import (
    build_both_conditions,
    build_preprocessing_history,
    is_resting_state_run,
    RUN_LABELS,
    EPOCH_LENGTH_SEC,
    MIN_EPOCH_LENGTH_SEC,
    MAX_EPOCH_LENGTH_SEC,
)
from spectral_features import (
    compute_spectral_features, summarize, normalize_for_comparison, BANDS,
    build_normative_population,
)
from clinical_insight import (
    within_subject_insight,
    literature_comparison_insight,
    condition_association_insight,
    compare_raw_vs_clean_conditions,
    normative_population_insight,
)
from connectivity import compute_coherence, plot_coherence_heatmaps
from llm_analysis import build_feature_report, run_llm_analysis, DEFAULT_MODEL as DEFAULT_LLM_MODEL, DEFAULT_HOST as DEFAULT_LLM_HOST
from neurolm_analysis import load_tokenizer as load_neurolm_tokenizer, load_neurolm, pick_device as pick_neurolm_device, score_raw as score_raw_with_neurolm

DEFAULT_NORMATIVE_POOL_SIZE = 8
DEFAULT_COHERENCE_RELIABLE_EPOCH_SEC = 5.0  # multitaper needs ~5 cycles at the lowest band edge (1 Hz)


st.set_page_config(page_title="EEG Biomarker Dashboard", layout="wide")


# ---------------------------------------------------------------
# CACHED PIPELINE RUN -- so changing a display option doesn't
# re-run the whole pipeline, only changing subject/run/epoch length does.
# ---------------------------------------------------------------
@st.cache_data(show_spinner="Running pipeline (load -> quality check -> preprocess)...")
def run_pipeline(subject, run, epoch_length):
    raw = load_test_raw(subject=subject, run=run)
    quality_report = check_channel_quality(raw)

    raw_epochs, clean_epochs = build_both_conditions(subject=subject, run=run, epoch_length=epoch_length)

    return {
        "quality_report": quality_report,
        "raw_epochs": raw_epochs,
        "clean_epochs": clean_epochs,
    }


@st.cache_data(show_spinner="Computing spectral features for selected epoch type(s)...")
def compute_condition_features(subject, run, epoch_length, condition_labels):
    """
    Subsets the cached pipeline's epochs to `condition_labels` (a tuple of
    epochs.event_id names, e.g. ("left_fist",) for a task run -- None for
    resting-state runs, which have no condition structure) and computes
    spectral features on the subset. Layered on top of run_pipeline so
    changing which epoch type(s) to analyze doesn't re-run the expensive
    load/filter/ICA steps.
    """
    pipeline = run_pipeline(subject, run, epoch_length)
    raw_epochs, clean_epochs = pipeline["raw_epochs"], pipeline["clean_epochs"]

    if condition_labels:
        raw_epochs = raw_epochs[list(condition_labels)]
        clean_epochs = clean_epochs[list(condition_labels)]

    raw_results = compute_spectral_features(raw_epochs)
    clean_results = compute_spectral_features(clean_epochs)

    return {
        "raw_epochs": raw_epochs,
        "clean_epochs": clean_epochs,
        "raw_results": raw_results,
        "clean_results": clean_results,
    }


@st.cache_data(show_spinner="Computing coherence (mne-connectivity)...")
def compute_coherence_cached(subject, run, epoch_length, condition_labels, which):
    data = compute_condition_features(subject, run, epoch_length, condition_labels)
    epochs = data["clean_epochs"] if which == "clean" else data["raw_epochs"]
    return compute_coherence(epochs)


@st.cache_data(show_spinner="Building preprocessing history (running each stage individually)...")
def get_preprocessing_history(subject, run):
    return build_preprocessing_history(subject=subject, run=run)


@st.cache_data(show_spinner="Building normative population (running pipeline on reference subjects)...")
def get_normative_population(reference_subjects, run, condition="clean"):
    """Returns (population_relative, population_absolute, skipped) -- see spectral_features.build_normative_population()."""
    return build_normative_population(list(reference_subjects), run=run, condition=condition)


def band_power_per_channel(epochs, relative=False):
    """
    Compute band power per CHANNEL, averaged across epochs -- this is
    the quantity a topomap plots (one value per electrode), distinct
    from spectral_features.py's per-epoch, channel-averaged output.

    relative: if False (default), returns absolute power. If True, each
              channel's band powers are divided by that channel's own
              total power across the 5 bands (1-40 Hz) -- so the topomap
              shows each band's SHARE of that channel's power rather than
              its raw magnitude. This can change the spatial pattern:
              a channel with high absolute power in every band may look
              unremarkable in relative terms, while a channel with modest
              absolute power concentrated in one band can stand out.
    """
    psd = epochs.compute_psd(method="welch", fmin=1, fmax=40, verbose=False)
    data, freqs = psd.get_data(return_freqs=True)  # (n_epochs, n_channels, n_freqs)
    mean_over_epochs = data.mean(axis=0)             # (n_channels, n_freqs)

    band_power = {}
    for lo, hi, name in BANDS:
        mask = (freqs >= lo) & (freqs < hi)
        band_power[name] = mean_over_epochs[:, mask].mean(axis=1)  # (n_channels,)

    if relative:
        total_power = np.sum([band_power[name] for _, _, name in BANDS], axis=0)  # (n_channels,)
        band_power = {
            name: np.divide(power, total_power, out=np.zeros_like(power), where=total_power > 0)
            for name, power in band_power.items()
        }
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


def plot_topomap_row(epochs, title, relative=False):
    """Build a matplotlib figure: one topomap per band, for one condition."""
    epochs = _with_montage(epochs)
    band_power = band_power_per_channel(epochs, relative=relative)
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


def plot_psd_comparison(raw_epochs, clean_epochs, normalize=True):
    """
    PSD averaged across channels and epochs, raw vs. clean overlaid.
    normalize=True (default): each curve is divided by its own total
    power, so both curves sum to 1 -- this is RELATIVE power, comparable
    across raw/clean regardless of any overall power-level difference.
    normalize=False: ABSOLUTE PSD (uV^2/Hz) -- reveals overall power-level
    differences between raw and clean that the normalized view hides.
    """
    fig, ax = plt.subplots(figsize=(9, 5))

    for epochs, label, color in [
        (raw_epochs, "Raw", "tab:red"),
        (clean_epochs, "Clean", "tab:blue"),
    ]:
        psd = epochs.compute_psd(method="welch", fmin=1, fmax=45, verbose=False)
        data, freqs = psd.get_data(return_freqs=True)  # (n_epochs, n_channels, n_freqs)
        mean_psd = data.mean(axis=(0, 1))                # average over epochs & channels
        plotted_psd = mean_psd / mean_psd.sum() if normalize else mean_psd
        ax.plot(freqs, plotted_psd, label=label, color=color)

    ax.set_xlabel("Frequency (Hz)")
    if normalize:
        ax.set_ylabel("Relative power (fraction of total power)")
        ax.set_title("Normalized PSD — Raw vs. Clean (averaged across channels & epochs)")
    else:
        ax.set_ylabel("Absolute power (µV²/Hz)")
        ax.set_title("Absolute PSD — Raw vs. Clean (averaged across channels & epochs)")
    ax.legend()
    ax.grid(alpha=0.3)
    return fig


def plot_stage_psd_overlay(history, normalize=True):
    """One PSD curve per preprocessing-history stage, overlaid -- shows where spectral changes actually happen."""
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = plt.cm.viridis(np.linspace(0, 1, len(history)))

    for stage, color in zip(history, colors):
        psd = stage["raw"].compute_psd(method="welch", fmin=1, fmax=45, picks="eeg", verbose=False)
        data, freqs = psd.get_data(return_freqs=True)  # (n_channels, n_freqs)
        mean_psd = data.mean(axis=0)
        plotted_psd = mean_psd / mean_psd.sum() if normalize else mean_psd
        ax.plot(freqs, plotted_psd, label=stage["step"], color=color)

    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Relative power (fraction of total power)" if normalize else "Absolute power (µV²/Hz)")
    ax.set_title("PSD across preprocessing stages")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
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
            for cite in assoc.get("citations", []):
                st.markdown(f"- [{cite['citation']}]({cite['url']})")
        st.divider()
    if st.button("Close"):
        st.rerun()


# ---------------------------------------------------------------
# SIDEBAR CONTROLS
# ---------------------------------------------------------------
st.sidebar.header("Recording")
subject = st.sidebar.number_input("Subject", min_value=1, max_value=109, value=1, step=1)
run = st.sidebar.number_input("Run", min_value=1, max_value=14, value=1, step=1)
st.sidebar.caption(f"Run {run}: {RUN_LABELS.get(run, 'Unknown run')}")

st.sidebar.header("Epoching")
resting_state = is_resting_state_run(run)
if resting_state:
    epoch_length = st.sidebar.slider(
        "Epoch length (resting state)",
        min_value=MIN_EPOCH_LENGTH_SEC, max_value=MAX_EPOCH_LENGTH_SEC,
        value=EPOCH_LENGTH_SEC, step=0.5,
        help=(
            "Fixed-length window used to segment this resting-state recording. "
            "Shorter epochs give more of them (more statistical power for "
            "within-subject comparisons) but a noisier per-epoch PSD estimate; "
            f"the coherence panel below needs >={DEFAULT_COHERENCE_RELIABLE_EPOCH_SEC:.0f}s "
            "per epoch for a reliable delta-band (1-4 Hz) estimate."
        ),
    )
    if epoch_length < DEFAULT_COHERENCE_RELIABLE_EPOCH_SEC:
        st.sidebar.caption(
            f"⚠️ Epochs shorter than {DEFAULT_COHERENCE_RELIABLE_EPOCH_SEC:.0f}s make the "
            "delta-band coherence estimate unreliable (needs ~5 cycles at 1 Hz)."
        )
else:
    epoch_length = EPOCH_LENGTH_SEC
    st.sidebar.caption("Task run — epoched around each T0/T1/T2 cue (see 'Epoch type' below), not fixed-length.")

pipeline = run_pipeline(subject, run, epoch_length)

condition_labels = None
condition_label_display = "Resting state (fixed-length epochs)"
if not resting_state:
    available_labels = sorted(pipeline["clean_epochs"].event_id.keys())
    st.sidebar.header("Epoch type")
    selected_labels = st.sidebar.multiselect(
        "Analyze only these epoch types",
        options=available_labels,
        default=available_labels,
        help=(
            "EEGBCI task runs cue rest (T0) and a movement (T1/T2 -- executed "
            "or imagined, depending on the run) -- pick a subset to analyze, "
            "e.g. only the imagined-left-fist epochs vs. only rest."
        ),
    )
    if not selected_labels:
        st.sidebar.warning("Select at least one epoch type -- defaulting to all.")
        selected_labels = available_labels
    condition_labels = tuple(sorted(selected_labels))
    condition_label_display = ", ".join(condition_labels)

results = compute_condition_features(subject, run, epoch_length, condition_labels)

raw_summary = summarize(results["raw_results"])
clean_summary = summarize(results["clean_results"])
literature_results_common = literature_comparison_insight(clean_summary)

# ---------------------------------------------------------------
# HEADER
# ---------------------------------------------------------------
st.title("EEG Biomarker Pipeline — Dashboard (NeuroLM comparison)")
st.caption(
    f"Subject {subject}, Run {run} ({RUN_LABELS.get(run, 'Unknown run')}) · "
    f"Condition: {condition_label_display} · Raw vs. preprocessed comparison"
)

tab_dashboard, tab_llm = st.tabs(["Pipeline Dashboard", "LLM Comparison"])

coherence_result = None

with tab_dashboard:
    # ---------------------------------------------------------------
    # QUALITY PANEL
    # ---------------------------------------------------------------
    st.header("1. Signal Quality")
    quality_df = pd.DataFrame(pipeline["quality_report"])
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
    if not resting_state:
        st.caption(f"Epoch type(s) analyzed: {condition_label_display}")

    # ---------------------------------------------------------------
    # BIOMARKERS -- spectral features + connectivity, each collapsible
    # to save space.
    # ---------------------------------------------------------------
    st.header("3. Biomarkers")

    with st.expander("Spectral Features — Raw vs. Clean", expanded=True):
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

    with st.expander("Connectivity — Coherence", expanded=True):
        st.caption(
            "Pairwise channel-to-channel coherence per frequency band, computed "
            "with mne-connectivity's spectral_connectivity_epochs (multitaper). "
            "Coherence measures how consistently two channels' phase "
            "relationship repeats across epochs at a given frequency — 1 = "
            "perfectly consistent, 0 = no consistent relationship. This is a "
            "first connectivity biomarker; more methods (PLV, wPLI, "
            "graph-theory summaries) can slot in alongside it."
        )

        coherence_condition = st.radio(
            "Compute coherence on:", ["Clean", "Raw"], horizontal=True, key="coherence_condition"
        )
        n_coherence_epochs = len(clean_epochs) if coherence_condition == "Clean" else len(raw_epochs)

        if n_coherence_epochs < 2:
            st.warning(
                f"Only {n_coherence_epochs} epoch(s) available for the current selection -- "
                "coherence needs at least 2 epochs to estimate."
            )
        else:
            try:
                coherence_result = compute_coherence_cached(
                    subject, run, epoch_length, condition_labels, coherence_condition.lower()
                )
            except Exception as e:
                st.error(f"Coherence computation failed: {e}")

        if coherence_result:
            coherence_epochs = clean_epochs if coherence_condition == "Clean" else raw_epochs
            actual_epoch_duration = coherence_epochs.tmax - coherence_epochs.tmin
            if actual_epoch_duration < DEFAULT_COHERENCE_RELIABLE_EPOCH_SEC:
                st.caption(
                    f"⚠️ These epochs are {actual_epoch_duration:.1f}s long, below "
                    f"{DEFAULT_COHERENCE_RELIABLE_EPOCH_SEC:.0f}s — the delta-band (1-4 Hz) "
                    "coherence estimate above is unreliable (multitaper needs ~5 cycles at "
                    "the lowest frequency)."
                )
            band_mean_df = pd.DataFrame([
                {"band": band, "mean coherence (all channel pairs)": round(value, 3)}
                for band, value in coherence_result["band_mean"].items()
            ])
            st.dataframe(band_mean_df, width="stretch")
            st.pyplot(plot_coherence_heatmaps(
                coherence_result, title=f"{coherence_condition} — channel x channel coherence"
            ))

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
        [
            "Within-subject baseline",
            "Literature reference ranges (illustrative)",
            "Normative population (z-score vs. reference subjects)",
            "Raw vs. clean — effect of preprocessing on conditions",
        ],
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

    elif insight_mode == "Literature reference ranges (illustrative)":
        st.caption(
            "Compares this subject's averaged values against broad, "
            "approximate ranges drawn from published EEG literature. These "
            "are NOT validated for this specific pipeline, montage, or "
            "recording condition -- illustrative only, not diagnostic "
            "cutoffs. TBR's clinical validity in particular is actively "
            "contested in the literature."
        )
        lit_results = literature_results_common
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

    elif insight_mode == "Normative population (z-score vs. reference subjects)":
        st.caption(
            "Z-scores this subject's averaged values against a reference "
            "population of OTHER EEGBCI subjects run through this exact "
            "pipeline (same preprocessing, same run), instead of literature "
            "cutoffs or the subject's own epochs. This reference pool is a "
            "healthy motor-imagery/BCI-research sample, NOT an age-matched "
            "clinical qEEG normative database -- illustrative only."
        )

        all_subjects = list(range(1, 110))
        default_pool = [s for s in all_subjects if s != subject][:DEFAULT_NORMATIVE_POOL_SIZE]
        reference_subjects = st.multiselect(
            "Reference subjects (excludes the currently selected subject)",
            options=[s for s in all_subjects if s != subject],
            default=default_pool,
            help="Each reference subject re-runs the full load -> quality check -> "
                 "preprocess -> spectral-features pipeline, so keep this pool small.",
        )

        if len(reference_subjects) < 2:
            st.warning("Select at least 2 reference subjects to estimate a population standard deviation.")
        else:
            population_rel, _, skipped_subjects = get_normative_population(
                tuple(sorted(reference_subjects)), run, condition="clean"
            )

            if skipped_subjects:
                st.warning(
                    f"Skipped {len(skipped_subjects)} reference subject(s) whose recording failed "
                    "quality-check preprocessing (e.g. every channel flagged bad) rather than "
                    "aborting the whole population: "
                    + ", ".join(f"subject {s}" for s, _ in skipped_subjects)
                )

            if len(population_rel) < 2:
                st.error(
                    "Fewer than 2 reference subjects processed successfully -- select additional "
                    "reference subjects to replace the skipped ones."
                )
            else:
                norm_results_rel, _ = normative_population_insight(clean_summary, population_rel)

                st.subheader("Z-scores vs. reference population")
                st.dataframe(pd.DataFrame(norm_results_rel), width="stretch")

                norm_condition_results = condition_association_insight(norm_results_rel)
                if norm_condition_results:
                    n = len(norm_condition_results)
                    if st.button(
                        f"View possible literature associations ({n} feature{'s' if n != 1 else ''} out of range)",
                        icon=":material/menu_book:",
                        key="normative_associations_button",
                    ):
                        show_condition_associations(norm_condition_results)
                else:
                    st.caption("All features fall within the normative population range — no literature associations to surface.")

    else:
        st.error(
            "**Not a diagnostic tool.** This panel runs the same illustrative "
            "literature-association logic on the RAW and CLEAN data "
            "independently, purely to show how much preprocessing changes "
            "which conditions would even be *surfaced* -- it says nothing "
            "about whether this subject actually has any of them."
        )
        comparison = compare_raw_vs_clean_conditions(raw_summary, clean_summary)

        if not comparison:
            st.caption("No feature was flagged against the illustrative literature range in either raw or clean data.")
        else:
            n_raw_only = sum(1 for row in comparison if row["clean_status"] is None)
            n_clean_only = sum(1 for row in comparison if row["raw_status"] is None)
            n_both = len(comparison) - n_raw_only - n_clean_only

            col1, col2, col3 = st.columns(3)
            col1.metric("Flagged in raw only (likely artifact)", n_raw_only)
            col2.metric("Flagged in both", n_both)
            col3.metric("Flagged in clean only", n_clean_only)

            for row in comparison:
                st.subheader(row["feature"])
                if row["raw_status"] is None:
                    st.markdown("**Raw:** within range — no association surfaced")
                else:
                    st.markdown(f"**Raw:** {row['raw_status']} (value: {row['raw_value']})")
                    for assoc in row["raw_possible_associations"]:
                        st.markdown(f"- {assoc['condition']}")
                        st.caption(assoc["evidence"])
                        for cite in assoc.get("citations", []):
                            st.markdown(f"  - [{cite['citation']}]({cite['url']})")
                if row["clean_status"] is None:
                    st.markdown("**Clean:** within range — no association surfaced")
                else:
                    st.markdown(f"**Clean:** {row['clean_status']} (value: {row['clean_value']})")
                    for assoc in row["clean_possible_associations"]:
                        st.markdown(f"- {assoc['condition']}")
                        st.caption(assoc["evidence"])
                        for cite in assoc.get("citations", []):
                            st.markdown(f"  - [{cite['citation']}]({cite['url']})")
                st.info(row["persistence"])
                st.divider()

    # ---------------------------------------------------------------
    # PREPROCESSING HISTORY PANEL
    # ---------------------------------------------------------------
    st.header("5. Preprocessing History")
    st.caption(
        "Re-runs the preprocessing pipeline one stage at a time (bad-channel "
        "drop -> bandpass filter -> notch filter -> ICA -> edge crop) and "
        "measures the CONTINUOUS signal after each stage, so you can see "
        "where amplitude and band-power changes actually happen -- rather "
        "than only the raw-vs-clean summary above."
    )
    show_history = st.checkbox(
        "Compute preprocessing history (re-runs the pipeline stage by stage; slower)",
        value=False,
    )
    if show_history:
        history = get_preprocessing_history(subject, run)
        history_rows = [
            {"step": h["step"], "description": h["description"], **h["metrics"]}
            for h in history
        ]
        st.dataframe(pd.DataFrame(history_rows), width="stretch")

        all_stage_names = [h["step"] for h in history]
        selected_stages = st.multiselect(
            "Stage(s) to show in the PSD overlay below",
            options=all_stage_names,
            default=all_stage_names,
        )
        if not selected_stages:
            st.caption("Select at least one stage to plot.")
        else:
            selected_history = [h for h in history if h["step"] in selected_stages]
            st.pyplot(plot_stage_psd_overlay(selected_history))

    # ---------------------------------------------------------------
    # PLOTS -- generated live from the pipeline's actual output
    # ---------------------------------------------------------------
    st.header("6. Visualizations")

    st.subheader("Band-power topography")
    st.caption(
        "Absolute: each electrode's raw band power. Relative: each electrode's "
        "band power as a share of that electrode's own total power (1-40 Hz) -- "
        "normalizing can change WHERE a band appears strongest, since electrodes "
        "with high power in every band no longer dominate the map."
    )
    topo_tab_abs, topo_tab_rel = st.tabs(["Absolute", "Relative"])
    with topo_tab_abs:
        st.pyplot(plot_topomap_row(raw_epochs, "Raw (absolute)", relative=False))
        st.pyplot(plot_topomap_row(clean_epochs, "Clean (absolute)", relative=False))
    with topo_tab_rel:
        st.pyplot(plot_topomap_row(raw_epochs, "Raw (relative)", relative=True))
        st.pyplot(plot_topomap_row(clean_epochs, "Clean (relative)", relative=True))

    st.subheader("Power spectral density")
    st.caption("Each curve divided by its own total power (both sum to 1) — isolates shape differences between raw and clean.")
    st.pyplot(plot_psd_comparison(raw_epochs, clean_epochs, normalize=True))

    st.divider()
    st.caption(
        "Future feature families (complexity, epilepsy, asymmetry) will get "
        "their own panels here as they're built."
    )

# ---------------------------------------------------------------
# LLM COMPARISON TAB -- Llama (free-text read of extracted features)
# side by side with NeuroLM (https://github.com/935963004/NeuroLM).
#
# These two are NOT doing the same task. NeuroLM's released checkpoint
# (NeuroLM-B) was never instruction-tuned -- its downstream tasks (TUAB,
# TUEV, etc.) require gated datasets and real fine-tuning this dashboard
# doesn't have. The only capability the base checkpoint genuinely has is
# its pretraining objective: predicting each channel's next discrete EEG
# token one second ahead. So instead of free text, NeuroLM's column shows
# that objective's loss/accuracy/perplexity on this subject's raw EEG --
# a "how typical does this signal look to NeuroLM" score, not a written
# analysis. It also runs on raw EEG through NeuroLM's own required
# preprocessing (0.1-75 Hz, 60 Hz notch, 200 Hz), independent of this
# dashboard's clean/raw epochs built for the other panels.
# ---------------------------------------------------------------
@st.cache_resource(show_spinner="Loading NeuroLM-B checkpoint (~2.4GB) and VQ tokenizer (~1.9GB)...")
def get_neurolm_models():
    device = pick_neurolm_device()
    tokenizer = load_neurolm_tokenizer(device=device)
    model = load_neurolm(device=device)
    return tokenizer, model, device


with tab_llm:
    st.header("LLM comparison")

    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Model A — Llama (baseline)")
        st.warning(
            "Sends the extracted feature summary below (numbers only, never "
            "raw EEG) to a locally running Llama model (via Ollama) for a "
            "plain-language read of the pipeline's output. Not a diagnostic "
            "tool -- the model's response can be wrong."
        )
        host_a = st.text_input("Ollama host", value=DEFAULT_LLM_HOST, key="host_a")
        model_a = st.text_input(
            "Model",
            value=DEFAULT_LLM_MODEL,
            key="model_a",
            help="Must already be pulled locally, e.g.: ollama pull llama3.1:8b",
        )

        feature_report = build_feature_report(
            subject=subject,
            run=run,
            run_label=RUN_LABELS.get(run, "Unknown run"),
            epoch_length=epoch_length if resting_state else None,
            condition_label=condition_label_display,
            spectral_summary=clean_summary,
            literature_results=literature_results_common,
            connectivity_band_mean=coherence_result["band_mean"] if coherence_result else None,
            n_epochs=len(clean_epochs),
        )
        report_text = st.text_area(
            "Feature report sent to Llama (editable)", value=feature_report, height=220,
        )

        if st.button("Run Llama analysis", icon=":material/psychology:"):
            with st.spinner(f"Calling Llama ({model_a}) via Ollama..."):
                try:
                    analysis = run_llm_analysis(report_text, model=model_a, host=host_a)
                    st.session_state["llm_result_a"] = analysis
                    st.session_state["llm_error_a"] = None
                except Exception as e:
                    st.session_state["llm_result_a"] = None
                    st.session_state["llm_error_a"] = (
                        f"{e} — is Ollama running ('ollama serve' or 'brew services start ollama') "
                        f"with the model pulled ('ollama pull {model_a}')?"
                    )

        if st.session_state.get("llm_error_a"):
            st.error(f"Llama call failed: {st.session_state['llm_error_a']}")
        if st.session_state.get("llm_result_a"):
            st.markdown(st.session_state["llm_result_a"])

    with col_b:
        st.subheader("Model B — NeuroLM (EEG-token predictability)")
        st.warning(
            "Runs NeuroLM-B locally on this subject's raw EEG. Outputs a "
            "numeric score, not text: how well NeuroLM predicts each "
            "channel's next 1-second EEG token, exactly the objective it "
            "was pretrained on. Lower loss / higher accuracy / lower "
            "perplexity = this signal looks more 'typical' relative to "
            "NeuroLM's ~25,000-hour training corpus. Not a diagnostic tool, "
            "and not comparable to Llama's free-text output on the left."
        )

        n_epochs_to_score = st.slider(
            "Windows to score", min_value=1, max_value=10, value=3,
            help="Each window is scored independently; more windows = slower but a more stable average.",
        )
        neurolm_epoch_length = st.slider(
            "Window length (s)", min_value=1.0, max_value=8.0, value=4.0, step=1.0,
            help="Fixed-length windows cut from the raw signal -- independent of the epoch length chosen in the sidebar.",
        )

        if st.button("Run NeuroLM scoring", icon=":material/neurology:"):
            try:
                tokenizer, neurolm_model, neurolm_device = get_neurolm_models()
                with st.spinner(f"Scoring {n_epochs_to_score} window(s) on {neurolm_device}..."):
                    raw_for_neurolm = load_test_raw(subject=subject, run=run)
                    neurolm_result = score_raw_with_neurolm(
                        raw_for_neurolm, tokenizer, neurolm_model, neurolm_device,
                        n_epochs=n_epochs_to_score, epoch_length_sec=neurolm_epoch_length,
                    )
                st.session_state["neurolm_result"] = neurolm_result
                st.session_state["neurolm_error"] = None
            except Exception as e:
                st.session_state["neurolm_result"] = None
                st.session_state["neurolm_error"] = str(e)

        if st.session_state.get("neurolm_error"):
            st.error(f"NeuroLM scoring failed: {st.session_state['neurolm_error']}")
        if st.session_state.get("neurolm_result"):
            result = st.session_state["neurolm_result"]
            st.caption(
                f"Scored {result['n_epochs_scored']} of {result['n_epochs_available']} "
                f"available {neurolm_epoch_length:.0f}s windows."
            )
            m1, m2, m3 = st.columns(3)
            m1.metric("Mean loss", f"{result['mean_loss']:.3f}")
            m2.metric("Mean accuracy", f"{100 * result['mean_accuracy']:.1f}%")
            m3.metric("Mean perplexity", f"{result['mean_perplexity']:.0f}")
            st.dataframe(pd.DataFrame(result["per_epoch"]), width="stretch")
