"""
Day 1 script: load an EDF EEG file and print a basic quality/info report.

This is intentionally minimal — it does NOT clean the signal yet
(that's Day 4-5). Today's job is just: can we reliably read a file
and know what's in it.

Run:
    python load_eeg.py
"""

import mne
import numpy as np

# ---------------------------------------------------------------
# 1. GET A TEST FILE
# ---------------------------------------------------------------
# First run: this downloads a small sample automatically from PhysioNet.
# Later: point EDF_PATH at your own file instead.
from mne.datasets import eegbci

subject = 1
run = 1  # run 1 = baseline, eyes open resting state
edf_paths = eegbci.load_data(subject, run, path="./eeg_data", update_path=True)
EDF_PATH = edf_paths[0]

print(f"\nUsing file: {EDF_PATH}\n")

# ---------------------------------------------------------------
# 2. LOAD IT
# ---------------------------------------------------------------
raw = mne.io.read_raw_edf(EDF_PATH, preload=True, verbose=False)

# ---------------------------------------------------------------
# 3. BASIC INFO REPORT
# ---------------------------------------------------------------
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

# ---------------------------------------------------------------
# 4. VERY BASIC SIGNAL QUALITY CHECK
# ---------------------------------------------------------------
# This is a placeholder for Day 2-3's real quality-check module.
# For now: just flag channels that are suspiciously flat (likely
# disconnected electrode) or suspiciously huge (likely gross artifact).
data = raw.get_data()  # shape: (n_channels, n_samples), in Volts

print("\n" + "=" * 60)
print("QUICK CHANNEL SANITY CHECK")
print("=" * 60)

flat_threshold_volts = 1e-8      # essentially zero variance
huge_threshold_volts = 5e-4      # 500 microvolts std is very large for EEG

flagged = []
for ch_name, ch_data in zip(raw.ch_names, data):
    std = np.std(ch_data)
    if std < flat_threshold_volts:
        flagged.append((ch_name, "FLAT (possibly disconnected)", std))
    elif std > huge_threshold_volts:
        flagged.append((ch_name, "NOISY (large amplitude)", std))

if flagged:
    print(f"{len(flagged)} channel(s) flagged:")
    for ch_name, reason, std in flagged:
        print(f"  - {ch_name}: {reason} (std={std:.2e} V)")
else:
    print("No channels flagged by this basic check.")

print("\nDone. This confirms the pipeline can read a real EDF file")
print("end-to-end. Quality checks get built out properly on Day 2-3.")
