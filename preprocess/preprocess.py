import os
import sys
import warnings

import mne
import numpy as np
from mne.preprocessing import ICA
from scipy.signal import welch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from load_eeg import load_test_raw
from quality_check import check_channel_quality

EPOCH_LENGTH_SEC = 4.0
MIN_EPOCH_LENGTH_SEC = 1.0
MAX_EPOCH_LENGTH_SEC = 10.0

REJECT_CRITERIA = dict(eeg=700e-6)
EDGE_CROP_SEC = 1.0

# ---------------------------------------------------------------
# EXPERIMENT / RUN METADATA
# ---------------------------------------------------------------
# EEGBCI (PhysioNet) runs 1-2 are resting-state baselines (eyes open /
# eyes closed) with only a single "T0" (rest) annotation spanning the
# whole recording -- fixed-length epoching is the only option there,
# which is what the dashboard's epoch-length slider controls.
#
# Runs 3-14 are task runs: subjects alternately perform (execution) or
# imagine (imagery) a movement on cue, and each run carries "T0"
# (rest), "T1", and "T2" annotations marking cue onsets. T1/T2 mean
# different movements depending on the run (left/right fist vs. both
# fists/both feet), per the EEGBCI documentation. Epoching these by
# event (rather than fixed-length) is what lets the dashboard offer
# "analyze only the left-fist-imagery epochs" style selection.
RESTING_STATE_RUNS = {1, 2}

_LEFT_RIGHT_FIST_RUNS = {3, 4, 7, 8, 11, 12}
_FISTS_FEET_RUNS = {5, 6, 9, 10, 13, 14}
_EXECUTION_RUNS = {3, 5, 7, 9, 11, 13}
_IMAGERY_RUNS = {4, 6, 8, 10, 12, 14}

RUN_LABELS = {
    1: "Baseline, eyes open (resting state)",
    2: "Baseline, eyes closed (resting state)",
}
for _r in _LEFT_RIGHT_FIST_RUNS | _FISTS_FEET_RUNS:
    _paradigm = "Motor execution" if _r in _EXECUTION_RUNS else "Motor imagery"
    _movement = "left/right fist" if _r in _LEFT_RIGHT_FIST_RUNS else "both fists/both feet"
    RUN_LABELS[_r] = f"{_paradigm}: {_movement}"


def is_resting_state_run(run):
    return run in RESTING_STATE_RUNS


def event_label_map(run):
    """
    Map this run's raw annotation descriptions ("T0"/"T1"/"T2") to
    semantic condition labels, based on which movement this run's T1/T2
    actually denote. Used to relabel events so callers (and the
    dashboard's epoch-type selector) can pick epochs by name instead of
    an opaque T0/T1/T2 code.
    """
    if is_resting_state_run(run):
        return {"T0": "rest"}
    if run in _LEFT_RIGHT_FIST_RUNS:
        return {"T0": "rest", "T1": "left_fist", "T2": "right_fist"}
    if run in _FISTS_FEET_RUNS:
        return {"T0": "rest", "T1": "both_fists", "T2": "both_feet"}
    raise ValueError(f"Unrecognized EEGBCI run number: {run}")

# ICA settings. EEGBCI recordings have no dedicated EOG channel, so the
# frontal-most electrodes (closest to the eyes) are used as an EOG proxy
# for automatic eye-blink component detection.
ICA_N_COMPONENTS = 15
ICA_RANDOM_STATE = 97
ICA_EOG_PROXY_CHANNELS = ["Fp1.", "Fp2.", "Fpz."]
MIN_CHANNELS_FOR_ICA = 2  # ICA needs n_components = len(channels) - 1 >= 1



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
    if len(raw_filtered.ch_names) < MIN_CHANNELS_FOR_ICA:
        raise ValueError(
            f"Only {len(raw_filtered.ch_names)} channel(s) remain after quality-based "
            f"dropping -- ICA needs at least {MIN_CHANNELS_FOR_ICA} to fit a single "
            "component. This subject's recording is likely too noisy across too many "
            "channels for this pipeline."
        )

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

def clean_continuous(raw):
    """
    Filter, notch, and run ICA on the CONTINUOUS signal (no epoching
    yet). Shared by both the fixed-length (resting-state) and
    event-based (task-run) epoching paths below, so "what counts as
    clean" is defined in exactly one place.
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
    return raw_filtered


def make_raw_epochs(raw, epoch_length=EPOCH_LENGTH_SEC):
    """
    Segment the UNTOUCHED signal into fixed-length epochs.
    This is the 'before preprocessing' condition. Used for resting-state
    runs (1-2), where there's no task event structure to epoch around.
    """
    # Crop the same edge buffer as the clean condition, so both sides
    # are epoched from identical time windows -- filtering/rejection
    # should be the only difference between raw_epochs and clean_epochs.
    raw_cropped = raw.copy()
    raw_cropped.crop(
        tmin=EDGE_CROP_SEC,
        tmax=raw_cropped.times[-1] - EDGE_CROP_SEC
    )

    events = mne.make_fixed_length_events(raw_cropped, duration=epoch_length)
    epochs = mne.Epochs(
        raw_cropped, events, tmin=0, tmax=epoch_length,
        baseline=None, preload=True, verbose=False
    )
    return epochs


def make_clean_epochs(raw, epoch_length=EPOCH_LENGTH_SEC):
    """
    Filter the signal, run ICA to remove eye-blink artifacts, then
    segment into fixed-length epochs, dropping any epoch that still
    contains an amplitude spike too large to be real brain signal.
    This is the 'after preprocessing' condition. Used for resting-state
    runs (1-2).
    """
    raw_filtered = clean_continuous(raw)

    events = mne.make_fixed_length_events(raw_filtered, duration=epoch_length)
    epochs = mne.Epochs(
        raw_filtered, events, tmin=0, tmax=epoch_length,
        baseline=None, preload=True, reject=REJECT_CRITERIA, verbose=False
    )
    return epochs


def _event_epochs_from_raw(raw, run, tmin, tmax, reject):
    """Build event-locked epochs from `raw`'s T0/T1/T2 annotations, relabeled to semantic condition names (see event_label_map)."""
    events, event_id = mne.events_from_annotations(raw, verbose=False)
    label_map = event_label_map(run)
    relabeled_event_id = {
        label_map[desc]: code for desc, code in event_id.items() if desc in label_map
    }
    epochs = mne.Epochs(
        raw, events, event_id=relabeled_event_id, tmin=tmin, tmax=tmax,
        baseline=None, preload=True, reject=reject, verbose=False
    )
    return epochs


def make_raw_event_epochs(raw, run, tmin=-0.5, tmax=4.0):
    """
    Event-locked epochs from the UNTOUCHED signal -- the 'before
    preprocessing' condition for task runs (3-14). Each epoch is
    labeled by condition (e.g. "rest", "left_fist") via epochs.event_id,
    so callers can select a subset with epochs["left_fist"] or
    epochs[["left_fist", "right_fist"]].
    """
    return _event_epochs_from_raw(raw.copy(), run, tmin, tmax, reject=None)


def make_clean_event_epochs(raw, run, tmin=-0.5, tmax=4.0):
    """
    Filter + ICA the signal, then build event-locked epochs -- the
    'after preprocessing' condition for task runs (3-14).
    """
    raw_filtered = clean_continuous(raw)
    return _event_epochs_from_raw(raw_filtered, run, tmin, tmax, reject=REJECT_CRITERIA)


def build_both_conditions(subject=1, run=1, epoch_length=EPOCH_LENGTH_SEC, event_tmin=-0.5, event_tmax=4.0):
    """
    Main entry point other files (spectral_features.py, etc.) should
    import and call. Loads, quality-checks, and returns BOTH conditions
    from the same recording.

    Resting-state runs (1-2) are epoched fixed-length, using
    `epoch_length` (seconds) -- this is what the dashboard's epoch-length
    slider controls. Task runs (3-14) are instead epoched around each
    T0/T1/T2 cue (`event_tmin`/`event_tmax` seconds relative to cue
    onset), since fixed-length epoching would ignore the trial structure.

    Returns: (raw_epochs, clean_epochs)
    """
    raw = load_test_raw(subject=subject, run=run)
    raw = drop_bad_channels(raw)

    if is_resting_state_run(run):
        raw_epochs = make_raw_epochs(raw.copy(), epoch_length=epoch_length)
        clean_epochs = make_clean_epochs(raw.copy(), epoch_length=epoch_length)
    else:
        raw_epochs = make_raw_event_epochs(raw.copy(), run, tmin=event_tmin, tmax=event_tmax)
        clean_epochs = make_clean_event_epochs(raw.copy(), run, tmin=event_tmin, tmax=event_tmax)

    return raw_epochs, clean_epochs


# ---------------------------------------------------------------
# PREPROCESSING HISTORY -- how the continuous signal changes at each
# stage of the pipeline (dashboard's "Preprocessing history" panel).
# ---------------------------------------------------------------
# Local copy of the band edges (not imported from spectral_features.py,
# which imports build_both_conditions FROM this module -- importing it
# back here would create a circular import).
HISTORY_BANDS = [
    (1, 4, "delta"),
    (4, 8, "theta"),
    (8, 13, "alpha"),
    (13, 30, "beta"),
    (30, 40, "gamma"),
]


def _stage_metrics(raw):
    """Summary metrics describing the continuous EEG signal at one preprocessing stage."""
    data = raw.get_data(picks="eeg")  # (n_channels, n_samples), Volts
    data_uv = data * 1e6

    freqs, psd = welch(data, fs=raw.info["sfreq"], nperseg=min(data.shape[1], int(raw.info["sfreq"] * 2)))
    mean_psd = psd.mean(axis=0)  # average across channels, (n_freqs,)
    total_power = float(np.trapz(mean_psd, freqs))

    band_power = {}
    for lo, hi, name in HISTORY_BANDS:
        mask = (freqs >= lo) & (freqs < hi)
        band_power[name] = float(np.trapz(mean_psd[mask], freqs[mask]) / total_power) if total_power > 0 else 0.0

    return {
        "n_channels": len(raw.ch_names),
        "duration_sec": round(float(raw.times[-1]), 1),
        "mean_abs_amplitude_uv": round(float(np.mean(np.abs(data_uv))), 2),
        "mean_peak_to_peak_uv": round(float(np.mean(data_uv.max(axis=1) - data_uv.min(axis=1))), 2),
        **{f"{name}_rel_power": round(p, 3) for name, p in band_power.items()},
    }


def build_preprocessing_history(subject=1, run=1):
    """
    Run the preprocessing pipeline one stage at a time, capturing a
    snapshot of the continuous signal (and summary metrics) after each
    stage -- quality check -> filter -> notch -> ICA -> edge crop. Lets
    the dashboard show how the EEG signal actually changes at each step,
    rather than only the final raw-vs-clean comparison.

    This intentionally re-implements clean_continuous() stage by stage
    (instead of calling it) so each intermediate `raw` can be captured
    -- it's a diagnostic/reporting path, not the fast path other code
    should call.

    Returns: list of dicts, one per stage:
        {"step": str, "description": str, "raw": mne.io.Raw, "metrics": dict}
    """
    history = []

    raw = load_test_raw(subject=subject, run=run)
    history.append({
        "step": "1. Raw (loaded)",
        "description": "Untouched recording as loaded from disk.",
        "raw": raw.copy(),
        "metrics": _stage_metrics(raw),
    })

    quality_report = check_channel_quality(raw)
    bad_channels = [r["channel"] for r in quality_report if r["flagged_bad"]]
    raw_dropped = raw.copy()
    if bad_channels:
        raw_dropped.drop_channels(bad_channels)
    history.append({
        "step": "2. Bad channels dropped",
        "description": (
            f"Dropped {len(bad_channels)} channel(s) flagged bad by quality_check: {bad_channels}"
            if bad_channels else "No channels flagged bad -- all channels kept."
        ),
        "raw": raw_dropped.copy(),
        "metrics": _stage_metrics(raw_dropped),
    })

    raw_filtered = raw_dropped.copy()
    raw_filtered.filter(l_freq=1.0, h_freq=40.0, verbose=False)
    history.append({
        "step": "3. Bandpass filter (1-40 Hz)",
        "description": "Removes slow drift and high-frequency noise outside the EEG band of interest.",
        "raw": raw_filtered.copy(),
        "metrics": _stage_metrics(raw_filtered),
    })

    raw_notched = raw_filtered.copy()
    raw_notched.notch_filter(freqs=60.0, verbose=False)
    history.append({
        "step": "4. Notch filter (60 Hz)",
        "description": "Removes US power-line electrical noise.",
        "raw": raw_notched.copy(),
        "metrics": _stage_metrics(raw_notched),
    })

    raw_ica = run_ica(raw_notched.copy())
    history.append({
        "step": "5. ICA (eye-blink removal)",
        "description": "Removes eye-blink-like independent components, using frontal channels as an EOG proxy.",
        "raw": raw_ica.copy(),
        "metrics": _stage_metrics(raw_ica),
    })

    raw_cropped = raw_ica.copy()
    raw_cropped.crop(tmin=EDGE_CROP_SEC, tmax=raw_cropped.times[-1] - EDGE_CROP_SEC)
    history.append({
        "step": "6. Edge crop",
        "description": f"Trims {EDGE_CROP_SEC}s from each end to remove filter-edge distortion before epoching.",
        "raw": raw_cropped.copy(),
        "metrics": _stage_metrics(raw_cropped),
    })

    return history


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