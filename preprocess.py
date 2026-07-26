import os
import sys
import warnings

import mne
import numpy as np
from mne.preprocessing import ICA

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from load_eeg import load_test_raw
from quality_check import check_channel_quality

EPOCH_LENGTH_SEC = 4.0

REJECT_CRITERIA = dict(eeg=700e-6)
EDGE_CROP_SEC = 1.0

# ICA settings. EEGBCI recordings have no dedicated EOG channel, so the
# frontal-most electrodes (closest to the eyes) are used as an EOG proxy
# for automatic eye-blink component detection.
ICA_N_COMPONENTS = 15
ICA_RANDOM_STATE = 97
ICA_EOG_PROXY_CHANNELS = ["Fp1.", "Fp2.", "Fpz."]



def drop_bad_channels(raw):
    """Run quality_check and remove any channel flagged as bad."""
    report = check_channel_quality(raw)
    bad_channels = [r["channel"] for r in report if r["flagged_bad"]]

    if bad_channels:
        print(f"Dropping {len(bad_channels)} bad channel(s): {bad_channels}")
        raw.drop_channels(bad_channels)
    else:
        print("No channels flagged bad -- keeping all channels.")
 
    return raw



def run_ica(raw_filtered):
    """
    Fit ICA on the filtered signal and remove components that look like
    eye-blink artifacts, using the frontal electrodes as an EOG proxy
    since this dataset has no dedicated EOG channel.
    """
    n_components = min(ICA_N_COMPONENTS, len(raw_filtered.ch_names) - 1)
    ica = ICA(
        n_components=n_components,
        method="fastica",
        random_state=ICA_RANDOM_STATE,
        max_iter="auto",
    )
    # sklearn's fastica solver (during fit) and MNE's PCA back-projection
    # (during find_bads_eog/apply) trigger benign divide-by-zero/overflow
    # RuntimeWarnings on some scipy versions; verified the resulting
    # mixing/unmixing matrices and sources are always finite and
    # well-conditioned, so these are safe to silence.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        ica.fit(raw_filtered, verbose=False)

        eog_proxies = [ch for ch in ICA_EOG_PROXY_CHANNELS if ch in raw_filtered.ch_names]
        if eog_proxies:
            eog_indices, _ = ica.find_bads_eog(raw_filtered, ch_name=eog_proxies, verbose=False)
        else:
            print("ICA: no frontal proxy channels available -- skipping EOG detection.")
            eog_indices = []

    if eog_indices:
        print(f"ICA: removing {len(eog_indices)} eye-blink-like component(s): {eog_indices}")
        ica.exclude = eog_indices
    else:
        print("ICA: no eye-blink-like components detected -- nothing removed.")

    raw_clean = raw_filtered.copy()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        ica.apply(raw_clean, verbose=False)
    return raw_clean


def diagnose_epoch_amplitudes(raw):
    """
    Build epochs (without any rejection applied) and measure the
    peak-to-peak amplitude WITHIN each individual epoch -- this is
    the actual quantity REJECT_CRITERIA is compared against, unlike
    diagnose_amplitudes() which looks at the whole recording at once.
    """
    raw_filtered = raw.copy()
    raw_filtered.filter(l_freq=1.0, h_freq=40.0, verbose=False)
    raw_filtered.notch_filter(freqs=60.0, verbose=False)
    raw_filtered = run_ica(raw_filtered)
    raw_filtered.crop(
        tmin=EDGE_CROP_SEC,
        tmax=raw_filtered.times[-1] - EDGE_CROP_SEC
    )

    events = mne.make_fixed_length_events(raw_filtered, duration=EPOCH_LENGTH_SEC)
    epochs = mne.Epochs(
        raw_filtered, events, tmin=0, tmax=EPOCH_LENGTH_SEC,
        baseline=None, preload=True, reject=None, verbose=False
    )

    data = epochs.get_data()
    ptp_per_epoch = (data.max(axis=2) - data.min(axis=2)).max(axis=1)

    print("\n" + "=" * 60)
    print("PER-EPOCH AMPLITUDE DIAGNOSTIC (what REJECT_CRITERIA actually sees)")
    print("=" * 60)
    for i, ptp in enumerate(ptp_per_epoch):
        print(f"Epoch {i:2d}: worst-channel peak-to-peak = {ptp*1e6:7.1f} uV")
    print(f"\nMin  : {ptp_per_epoch.min()*1e6:.1f} uV")
    print(f"Median: {np.median(ptp_per_epoch)*1e6:.1f} uV")
    print(f"Max  : {ptp_per_epoch.max()*1e6:.1f} uV")

def make_raw_epochs(raw):
    """
    Segment the UNTOUCHED signal into fixed-length epochs.
    This is the 'before preprocessing' condition.
    """
    # Crop the same edge buffer as the clean condition, so both sides
    # are epoched from identical time windows -- filtering/rejection
    # should be the only difference between raw_epochs and clean_epochs.
    raw_cropped = raw.copy()
    raw_cropped.crop(
        tmin=EDGE_CROP_SEC,
        tmax=raw_cropped.times[-1] - EDGE_CROP_SEC
    )

    events = mne.make_fixed_length_events(raw_cropped, duration=EPOCH_LENGTH_SEC)
    epochs = mne.Epochs(
        raw_cropped, events, tmin=0, tmax=EPOCH_LENGTH_SEC,
        baseline=None, preload=True, verbose=False
    )
    return epochs


def make_clean_epochs(raw):
    """
    Filter the signal, run ICA to remove eye-blink artifacts, then
    segment into fixed-length epochs, dropping any epoch that still
    contains an amplitude spike too large to be real brain signal.
    This is the 'after preprocessing' condition.
    """
    raw_filtered = raw.copy()
 
    # Bandpass: keep 1-40 Hz, the range almost all real EEG activity
    # (and the biomarkers you'll extract) live in.
    raw_filtered.filter(l_freq=1.0, h_freq=40.0, verbose=False)
 
    # Notch: remove 60 Hz electrical/power-line noise (US mains frequency).
    raw_filtered.notch_filter(freqs=60.0, verbose=False)

    # ICA: identify and remove eye-blink-like components.
    raw_filtered = run_ica(raw_filtered)

    # Crop off the distorted edges introduced by filtering, so they
    # can't corrupt any epoch's amplitude.
    raw_filtered.crop(
        tmin=EDGE_CROP_SEC,
        tmax=raw_filtered.times[-1] - EDGE_CROP_SEC
    )

    events = mne.make_fixed_length_events(raw_filtered, duration=EPOCH_LENGTH_SEC)
    epochs = mne.Epochs(
        raw_filtered, events, tmin=0, tmax=EPOCH_LENGTH_SEC,
        baseline=None, preload=True, reject=REJECT_CRITERIA, verbose=False
    )
    return epochs


def build_both_conditions(subject=1, run=1):
    """
    Main entry point other files (spectral_features.py, etc.) should
    import and call. Loads, quality-checks, and returns BOTH conditions
    from the same recording.
 
    Returns: (raw_epochs, clean_epochs)
    """
    raw = load_test_raw(subject=subject, run=run)
    raw = drop_bad_channels(raw)
 
    raw_epochs = make_raw_epochs(raw.copy())
    clean_epochs = make_clean_epochs(raw.copy())
 
    return raw_epochs, clean_epochs

if __name__ == "__main__":
    raw = load_test_raw(subject=1, run=1)
    raw = drop_bad_channels(raw)
    diagnose_epoch_amplitudes(raw)
 
    raw_epochs = make_raw_epochs(raw.copy())
    clean_epochs = make_clean_epochs(raw.copy())
 
    print("\n" + "=" * 60)
    print("RESULT")
    print("=" * 60)
    print(f"Raw (unprocessed) epochs   : {len(raw_epochs)}")
    print(f"Clean (preprocessed) epochs: {len(clean_epochs)}")
    print(f"Epochs dropped by cleaning : {len(raw_epochs) - len(clean_epochs)}")