import mne
import numpy as np
from mne.datasets import eegbci


def neighbor_correlation(data, index, window=2):
    """Average correlation of channel `index` with nearby channels."""
    n_channels = data.shape[0]
    lo = max(0, index - window)
    hi = min(n_channels, index + window + 1)
    neighbor_indices = [i for i in range(lo, hi) if i != index]
 
    this_channel = data[index]
    correlations = []
    for n_idx in neighbor_indices:
        corr = np.corrcoef(this_channel, data[n_idx])[0, 1]
        correlations.append(abs(corr))
    return np.mean(correlations)


def snr_estimate(raw, index):
    """Ratio of brain-band power to out-of-band power for one channel."""
    psd, freqs = raw.compute_psd(
        picks=[index], fmin=0.5, fmax=70, verbose=False
    ).get_data(return_freqs=True)
    psd = psd[0]  # only one channel requested
 
    brain_band = (freqs >= 1) & (freqs <= 40)
    noise_band = ~brain_band
    
    

 
    brain_power = np.mean(psd[brain_band])
    noise_power = np.mean(psd[noise_band]) if noise_band.any() else 1e-20
 
    return brain_power / noise_power

OUTLIER_Z_THRESHOLD = 3.5   # Iglewicz & Hoaglin's recommended modified-z cutoff for outliers


def _modified_z_scores(values):
    """
    Median/MAD-based modified z-score: robust to outliers, unlike a
    mean/std z-score (a couple of genuinely bad channels won't drag the
    "typical" value used as the reference point the way they would drag
    a mean). Returns 0 for every value if MAD is 0 (all values identical).
    """
    values = np.asarray(values, dtype=float)
    median = np.median(values)
    mad = np.median(np.abs(values - median))
    if mad == 0:
        return np.zeros_like(values)
    return 0.6745 * (values - median) / mad


def check_channel_quality(raw, z_threshold=OUTLIER_Z_THRESHOLD):
    """
    Run neighbor-correlation and SNR checks on every channel in `raw`,
    then flag a channel as bad if it is a statistical OUTLIER relative to
    the OTHER CHANNELS IN THIS SAME RECORDING (a robust median/MAD-based
    z-score), rather than against a fixed absolute cutoff.

    This distinguishes a genuinely defective electrode (bad contact,
    disconnection -- clearly worse than its peers) from a recording that
    is uniformly noisier than other recordings but has no individually
    defective channel. Some EEGBCI recordings have broadband noise (e.g.
    muscle/EMG artifact) elevated across nearly every channel; a fixed
    absolute threshold flags all or nearly all of them as bad -- which
    then starves downstream preprocessing (ICA needs at least a couple of
    channels to fit) of anything to work with. Judging channels relative
    to their own recording's distribution leaves such recordings with
    their channels intact, since none of them is defective RELATIVE TO
    THE OTHERS -- the recording is just lower quality overall, which this
    per-channel check isn't meant to gate on.

    Returns a list of dicts, one per channel:
        {"channel": str, "neighbor_corr": float, "snr": float,
         "corr_z": float, "snr_z": float, "flagged_bad": bool}
    """
    data = raw.get_data()
    ch_names = raw.ch_names

    corrs = [neighbor_correlation(data, i) for i in range(len(ch_names))]
    snrs = [snr_estimate(raw, i) for i in range(len(ch_names))]

    # Only the LOW side is "bad" for both metrics, so only negative z's count.
    corr_z = _modified_z_scores(corrs)
    snr_z = _modified_z_scores(snrs)

    quality_report = []
    for i, name in enumerate(ch_names):
        is_bad = (corr_z[i] < -z_threshold) or (snr_z[i] < -z_threshold)

        quality_report.append({
            "channel": name,
            "neighbor_corr": round(corrs[i], 3),
            "snr": round(snrs[i], 2),
            "corr_z": round(float(corr_z[i]), 2),
            "snr_z": round(float(snr_z[i]), 2),
            "flagged_bad": bool(is_bad),
        })

    return quality_report


def print_quality_report(quality_report):
    """Pretty-print a quality report produced by check_channel_quality()."""
    print("=" * 90)
    print(f"{'Channel':<10}{'Neighbor Corr':<16}{'Corr Z':<10}{'SNR':<10}{'SNR Z':<10}{'Status'}")
    print("=" * 90)

    n_bad = 0
    for row in quality_report:
        status = "FLAGGED BAD" if row["flagged_bad"] else "ok"
        if row["flagged_bad"]:
            n_bad += 1
        print(f"{row['channel']:<10}{row['neighbor_corr']:<16}{row['corr_z']:<10}{row['snr']:<10}{row['snr_z']:<10}{status}")
 
    print("=" * 65)
    print(f"\n{n_bad} of {len(quality_report)} channels flagged as bad.")
    usable_pct = 100 * (1 - n_bad / len(quality_report))
    print(f"Approximate usable-channel percentage: {usable_pct:.1f}%")


if __name__ == "__main__":
    subject = 1
    run = 1
    edf_paths = eegbci.load_data(subject, run, path="./eeg_data", update_path=True)
    EDF_PATH = edf_paths[0]
 
    raw = mne.io.read_raw_edf(EDF_PATH, preload=True, verbose=False)
    print(f"Loaded {len(raw.ch_names)} channels at {raw.info['sfreq']} Hz\n")
    print("Computing quality metrics per channel (this takes a few seconds)...\n")
 
    report = check_channel_quality(raw)
    print_quality_report(report)



