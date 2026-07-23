import mne
import numpy as np


#uploading file from the MNE dataset (EEGBCI) to avoid any issues with file paths

from mne.datasets import eegbci

subject = 1
run = 1  # run 1 = baseline, eyes open resting state
edf_paths = eegbci.load_data(subject, run, path="./eeg_data", update_path=True)
EDF_PATH = edf_paths[0]

print(f"\nUsing file: {EDF_PATH}\n")


raw = mne.io.read_raw_edf(EDF_PATH, preload=True, verbose=False)


#metadata about the recording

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


#signal quality check: compute standard deviation of each channel and flag any that are flat or noisy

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
