import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import yasa
from mne.datasets import eegbci

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from preprocess import build_both_conditions

BANDS = [
    (1, 4, "delta"),
    (4, 8, "theta"),
    (8, 13, "alpha"),
    (13, 30, "beta"),
    (30, 40, "gamma"),
]

BAND_DICT = {name: (lo, hi) for lo, hi, name in BANDS}

PLOT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")

def compute_spectral_features(epochs, relative=True):
    """
    Compute per-epoch spectral features from an MNE Epochs object,
    using yasa.bandpower() for the band-power calculation.

    relative: if True (default), each band is expressed as a fraction of
              that epoch/channel's total power -- this is the unit
              LITERATURE_RANGES and the rest of clinical_insight.py are
              calibrated against. If False, returns ABSOLUTE band power
              in uV^2/Hz instead, so you can see how much of a raw-vs-
              clean or subject-to-subject difference is really a shift in
              overall signal power (e.g. ICA removing a large-amplitude
              blink artifact) versus a genuine change in the relative
              spectral shape. paf is unaffected by this flag -- it's a
              frequency location, not a power value. tbr is affected, but
              only slightly: normalization happens per CHANNEL (each
              channel divided by its own total power) before averaging
              across channels, so the channel-averaged theta/beta ratio
              computed from relative power is a ratio-of-averages that
              doesn't exactly equal the one computed from absolute power
              unless every channel happens to have the same total power.

    Returns a list of dicts, one per epoch:
        {"epoch": int, "delta": float, "theta": float, "alpha": float,
         "beta": float, "gamma": float, "tbr": float, "paf": float}
    """
    data = epochs.get_data()          # (n_epochs, n_channels, n_samples)
    sf = epochs.info["sfreq"]
    ch_names = epochs.ch_names

    results = []
    for epoch_idx in range(data.shape[0]):
        epoch_data = data[epoch_idx]  # (n_channels, n_samples)

        # YASA's bandpower() expects data in microvolts, not volts.
        epoch_data_uv = epoch_data * 1e6

        bp_df = yasa.bandpower(
            epoch_data_uv, sf=sf, ch_names=ch_names,
            bands=BANDS, relative=relative
        )
        # bp_df has one row per channel, one column per band.
        # Average across channels -> one spectrum per epoch.
        band_means = bp_df[[b[2] for b in BANDS]].mean(axis=0)
 
        row = {"epoch": epoch_idx}
        for _, _, band_name in BANDS:
            row[band_name] = band_means[band_name]
 
        row["tbr"] = row["theta"] / row["beta"] if row["beta"] > 0 else np.nan
 
        # PAF: not provided by YASA -- computed manually from the raw PSD,
        # same approach as before. Kept isolated here so it's clear this
        # one feature is still custom code, not library-sourced.
        row["paf"] = _peak_alpha_frequency(epoch_data, sf)
 
        results.append(row)
 
    return results
 
 
def _peak_alpha_frequency(epoch_data, sf):
    """
    Manual PAF computation (YASA has no built-in equivalent).
    epoch_data: (n_channels, n_samples), in Volts.
    """
    from scipy.signal import welch
    freqs, psd = welch(epoch_data, fs=sf, nperseg=min(epoch_data.shape[1], int(sf * 2)))
    mean_psd = psd.mean(axis=0)  # average across channels
    alpha_mask = (freqs >= 8) & (freqs < 13)
    alpha_freqs = freqs[alpha_mask]
    alpha_power = mean_psd[alpha_mask]
    return alpha_freqs[np.argmax(alpha_power)]
 
 
def _with_montage(epochs):
    """
    Return a copy of epochs with standard 10-05 electrode positions attached.

    EEGBCI channel names (e.g. "Fc5.") don't match any montage as-is, so
    topomap plotting needs them standardized first. Done on a copy so it
    never touches the channel names used for feature extraction.
    """
    epochs = epochs.copy()
    eegbci.standardize(epochs)
    epochs.set_montage("standard_1005", on_missing="ignore")
    return epochs


def plot_psd_comparison(raw_epochs, clean_epochs, out_dir=PLOT_DIR):
    """Overlay summed PSD (total power across epochs & channels) for raw vs. clean epochs."""
    os.makedirs(out_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    for epochs, label, color in [(raw_epochs, "Raw", "tab:red"), (clean_epochs, "Clean", "tab:blue")]:
        spectrum = epochs.compute_psd(fmin=1, fmax=45, picks="eeg", verbose=False)
        data, freqs = spectrum.get_data(return_freqs=True)  # (n_epochs, n_channels, n_freqs)
        sum_psd = data.sum(axis=(0, 1))                  # sum across epochs & channels
        ax.plot(freqs, sum_psd, label=label, color=color)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Summed power")
    ax.set_title("Summed PSD — Raw vs. Clean (summed across channels & epochs)")
    ax.legend()
    fig.tight_layout()

    out_path = os.path.join(out_dir, "psd_raw_vs_clean.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved PSD comparison plot -> {out_path}")
    return out_path

def plot_band_topomap(epochs, label, out_dir=PLOT_DIR):
    """Plot scalp topography of average band power for one condition."""
    os.makedirs(out_dir, exist_ok=True)
    epochs = _with_montage(epochs)
    spectrum = epochs.compute_psd(fmin=1, fmax=45, picks="eeg", verbose=False)

    fig = spectrum.plot_topomap(bands=BAND_DICT, ch_type="eeg",
                                 normalize=True, show=False)
    fig.suptitle(f"Band-power topography — {label}")

    out_path = os.path.join(out_dir, f"topomap_{label.lower()}.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved topomap plot -> {out_path}")
    return out_path


def generate_all_plots(raw_epochs, clean_epochs, out_dir=PLOT_DIR):
    """Generate and save the full set of PSD/topomap figures for both conditions."""
    plot_psd_comparison(raw_epochs, clean_epochs, out_dir)
    plot_band_topomap(raw_epochs, "Raw", out_dir)
    plot_band_topomap(clean_epochs, "Clean", out_dir)


def print_spectral_report(results, label):
    """Pretty-print a spectral feature table for one condition (raw or clean)."""
    print(f"\n{'=' * 78}")
    print(f"SPECTRAL FEATURES — {label}")
    print(f"{'=' * 78}")
    header = f"{'Epoch':<7}{'Delta':<10}{'Theta':<10}{'Alpha':<10}{'Beta':<10}{'Gamma':<10}{'TBR':<8}{'PAF(Hz)'}"
    print(header)
    for row in results:
        print(f"{row['epoch']:<7}{row['delta']:<10.2f}{row['theta']:<10.2f}"
              f"{row['alpha']:<10.2f}{row['beta']:<10.2f}{row['gamma']:<10.2f}"
              f"{row['tbr']:<8.2f}{row['paf']:.2f}")
 
 
def summarize(results):
    """Return mean value across all epochs for each feature -- quick headline numbers."""
    keys = ["delta", "theta", "alpha", "beta", "gamma", "tbr", "paf"]
    return {k: float(np.mean([r[k] for r in results])) for k in keys}


def build_normative_population(subjects, run=1, condition="clean"):
    """
    Run the full pipeline (load -> quality check -> preprocess -> spectral
    features) for each subject in `subjects` and collect their averaged
    feature summary, in BOTH relative and absolute band-power units. Used
    to build the reference population for
    clinical_insight.normative_population_insight(), which z-scores a
    patient against these subjects instead of literature cutoffs or the
    patient's own epochs.

    Both units are computed from the same preprocessed epochs (the
    expensive part -- load/quality-check/filter/ICA -- runs once per
    subject; only the cheap final band-power step runs twice), so callers
    can compare how normalization changes the population's z-scores
    without doubling pipeline cost.

    subjects: iterable of EEGBCI subject IDs (int, 1-109) to use as the
              reference population -- exclude the patient's own subject ID.
    condition: "clean" or "raw" -- which preprocessing condition's epochs
               to summarize for each reference subject. Must match
               whichever condition the patient's own summary was computed
               from, since normative_population_insight compares like for
               like.

    A handful of EEGBCI recordings fail quality_check's channel-quality
    thresholds badly enough that every channel gets flagged bad (real
    recording-quality outliers, not a bug in this function) -- such a
    subject is skipped rather than aborting the whole population build,
    since one bad reference recording shouldn't block z-scoring against
    everyone else.

    Returns: (population_relative, population_absolute, skipped) --
             the population lists each have one dict per successfully
             processed subject (spectral_features.summarize() output, in
             relative or absolute units respectively); skipped is a list
             of (subject, error_message) for subjects whose pipeline
             raised.
    """
    population_relative = []
    population_absolute = []
    skipped = []
    for subject in subjects:
        try:
            raw_epochs, clean_epochs = build_both_conditions(subject=subject, run=run)
            epochs = clean_epochs if condition == "clean" else raw_epochs
            results_relative = compute_spectral_features(epochs)
            results_absolute = compute_spectral_features(epochs, relative=False)
        except ValueError as e:
            skipped.append((subject, str(e)))
            continue
        population_relative.append(summarize(results_relative))
        population_absolute.append(summarize(results_absolute))
    return population_relative, population_absolute, skipped


def normalize_for_comparison(raw_summary, clean_summary):
    """
    Min-max normalize each feature's raw/clean summary values to [0, 1], using
    the combined (raw, clean) range as the scale for that feature.

    tbr and paf live on completely different scales than the band-power
    fractions, so a side-by-side raw/clean comparison across all features
    needs this to be meaningful. Returns (raw_norm, clean_norm) dicts.
    """
    raw_norm, clean_norm = {}, {}
    for k in raw_summary:
        raw_v, clean_v = raw_summary[k], clean_summary[k]
        lo, hi = min(raw_v, clean_v), max(raw_v, clean_v)
        if hi > lo:
            raw_norm[k] = (raw_v - lo) / (hi - lo)
            clean_norm[k] = (clean_v - lo) / (hi - lo)
        else:
            raw_norm[k] = clean_norm[k] = 0.5
    return raw_norm, clean_norm


# ---------------------------------------------------------------
# STANDALONE TEST — runs the full before/after comparison.
# ---------------------------------------------------------------
if __name__ == "__main__":
    raw_epochs, clean_epochs = build_both_conditions(subject=1, run=1)
 
    raw_results = compute_spectral_features(raw_epochs)
    clean_results = compute_spectral_features(clean_epochs)
 
    print_spectral_report(raw_results, "RAW (unprocessed)")
    print_spectral_report(clean_results, "CLEAN (preprocessed)")
 
    raw_summary = summarize(raw_results)
    clean_summary = summarize(clean_results)
 
    print(f"\n{'=' * 78}")
    print("MEAN ACROSS ALL EPOCHS — RAW vs. CLEAN")
    print(f"{'=' * 78}")
    print(f"{'Feature':<10}{'Raw':<15}{'Clean':<15}{'% Change'}")
    for k in raw_summary:
        raw_v = raw_summary[k]
        clean_v = clean_summary[k]
        pct_change = 100 * (clean_v - raw_v) / raw_v if raw_v != 0 else float("nan")
        print(f"{k:<10}{raw_v:<15.3f}{clean_v:<15.3f}{pct_change:+.1f}%")

    raw_norm, clean_norm = normalize_for_comparison(raw_summary, clean_summary)
    print(f"\n{'=' * 78}")
    print("MIN-MAX NORMALIZED COMPARISON (0-1 scale, per-feature range)")
    print(f"{'=' * 78}")
    print(f"{'Feature':<10}{'Raw (norm)':<15}{'Clean (norm)':<15}")
    for k in raw_norm:
        print(f"{k:<10}{raw_norm[k]:<15.3f}{clean_norm[k]:<15.3f}")

    generate_all_plots(raw_epochs, clean_epochs)