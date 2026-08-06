import os

import mne
from mne.datasets import eegbci

EEG_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eeg_data")


def load_test_raw(subject=1, run=1):
    """Download (if needed) and load one EEGBCI recording as an MNE Raw object."""
    edf_paths = eegbci.load_data(subject, run, path=EEG_DATA_DIR, update_path=True)
    raw = mne.io.read_raw_edf(edf_paths[0], preload=True, verbose=False)
    return raw


if __name__ == "__main__":
    raw = load_test_raw(subject=1, run=1)

    print("=" * 60)
    print("BASIC RECORDING INFO")
    print("=" * 60)
    print(f"Number of channels : {len(raw.ch_names)}")
    print(f"Channel names      : {raw.ch_names}")
    print(f"Sampling rate      : {raw.info['sfreq']} Hz")
    print(f"Duration           : {raw.times[-1]:.1f} sec "
          f"({raw.times[-1] / 60:.1f} min)")
    print(f"Highpass filter    : {raw.info['highpass']} Hz")
    print(f"Lowpass filter     : {raw.info['lowpass']} Hz")
