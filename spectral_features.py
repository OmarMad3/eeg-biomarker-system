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

def compute_spectral_features(epochs):
    """
    Compute per-epoch spectral features from an MNE Epochs object,
    using yasa.bandpower() for the band-power calculation.
 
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
 
        # relative=True -> each band is already normalized (fraction of total power per channel).
        bp_df = yasa.bandpower(
            epoch_data_uv, sf=sf, ch_names=ch_names,
            bands=BANDS, relative=True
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
    """Overlay average normalized PSD (relative power, each curve sums to 1) for raw vs. clean epochs."""
    os.makedirs(out_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    for epochs, label, color in [(raw_epochs, "Raw", "tab:red"), (clean_epochs, "Clean", "tab:blue")]:
        spectrum = epochs.compute_psd(fmin=1, fmax=45, picks="eeg", verbose=False)
        data, freqs = spectrum.get_data(return_freqs=True)  # (n_epochs, n_channels, n_freqs)
        mean_psd = data.mean(axis=(0, 1))                    # average across epochs & channels
        norm_psd = mean_psd / mean_psd.sum()                 # relative power: fraction of total power
        ax.plot(freqs, norm_psd, label=label, color=color)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Relative power (fraction of total power)")
    ax.set_title("Normalized PSD — Raw vs. Clean (averaged across channels & epochs)")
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