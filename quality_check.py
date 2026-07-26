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

CORR_THRESHOLD = 0.3   # below this, a channel is "poorly connected" to its neighbors
SNR_THRESHOLD = 1.5    # below this, brain-band power isn't clearly above noise



def check_channel_quality(raw, corr_threshold=CORR_THRESHOLD, snr_threshold=SNR_THRESHOLD):
    """
    Run neighbor-correlation and SNR checks on every channel in `raw`.
 
    Returns a list of dicts, one per channel:
        {"channel": str, "neighbor_corr": float, "snr": float, "flagged_bad": bool}
    """
    data = raw.get_data()
    ch_names = raw.ch_names
 
    quality_report = []
    for i, name in enumerate(ch_names):
        corr = neighbor_correlation(data, i)
        snr = snr_estimate(raw, i)
        is_bad = (corr < corr_threshold) or (snr < snr_threshold)
 
        quality_report.append({
            "channel": name,
            "neighbor_corr": round(corr, 3),
            "snr": round(snr, 2),
            "flagged_bad": is_bad,
        })
 
    return quality_report


def print_quality_report(quality_report):
    """Pretty-print a quality report produced by check_channel_quality()."""
    print("=" * 65)
    print(f"{'Channel':<10}{'Neighbor Corr':<18}{'SNR':<10}{'Status'}")
    print("=" * 65)
 
    n_bad = 0
    for row in quality_report:
        status = "FLAGGED BAD" if row["flagged_bad"] else "ok"
        if row["flagged_bad"]:
            n_bad += 1
        print(f"{row['channel']:<10}{row['neighbor_corr']:<18}{row['snr']:<10}{status}")
 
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



