"""
Aligned before/after figure for eye-blink artifact removal.

Both panels plot the SAME time window on the recording clock, so any
difference between them is caused by preprocessing and not by the 1 s
edge crop that clean_continuous() applies.

Blink times are detected with MNE on the frontal EOG proxy channels
(Fp1/Fpz/Fp2), the same proxy preprocess.run_ica() uses to pick the
component it removes.

Run:  python blink_before_after.py
"""

import matplotlib.pyplot as plt
import mne
import numpy as np
from matplotlib.patches import Rectangle
from mne.preprocessing import find_eog_events

from load_eeg import load_test_raw
from preprocess.preprocess import ICA_EOG_PROXY_CHANNELS, run_ica

SUBJECT, RUN = 1, 1
TMIN, TMAX = 8.0, 18.0          # window shown in BOTH panels (seconds)
SHOW_CHANNELS = ["Fp1.", "Fpz.", "Fp2.", "Fc5.", "Fcz.", "Fc4.", "C3..", "Cz.."]
SPACING_UV = 170.0              # vertical offset between traces
OUT = "blink_before_after.png"


def build():
    raw = load_test_raw(subject=SUBJECT, run=RUN)

    # Same steps as clean_continuous(), but WITHOUT the final crop, so the
    # cleaned signal keeps the original time axis and the two panels align.
    clean = raw.copy()
    clean.filter(l_freq=1.0, h_freq=40.0, verbose=False)
    clean.notch_filter(freqs=60.0, verbose=False)
    clean = run_ica(clean)

    proxies = [c for c in ICA_EOG_PROXY_CHANNELS if c in raw.ch_names]
    events = find_eog_events(raw, ch_name=proxies, verbose=False)
    blinks = (events[:, 0] - raw.first_samp) / raw.info["sfreq"]
    blinks = blinks[(blinks > TMIN) & (blinks < TMAX)]
    print(f"blinks in {TMIN:.0f}-{TMAX:.0f} s: {np.round(blinks, 2)}")

    picks = [raw.ch_names.index(c) for c in SHOW_CHANNELS]
    labels = [c.strip(".") for c in SHOW_CHANNELS]
    sfreq = raw.info["sfreq"]
    s, e = int(TMIN * sfreq), int(TMAX * sfreq)
    t = np.arange(s, e) / sfreq

    fig, axes = plt.subplots(2, 1, figsize=(17, 12), dpi=150, sharex=True)
    panels = [
        (raw, "BEFORE - raw", "#d62728", "blink"),
        (clean, "AFTER - 1-40 Hz + 60 Hz notch + ICA", "#0f7b3f", "blink removed"),
    ]
    n = len(picks)
    for ax, (obj, title, color, tag) in zip(axes, panels):
        data = obj.get_data(picks=picks, start=s, stop=e) * 1e6   # -> uV
        ax.set_facecolor((192 / 255, 212 / 255, 230 / 255))
        for b in blinks:
            ax.add_patch(Rectangle((b - 0.13, -(n - 0.4) * SPACING_UV), 0.26,
                                   (n + 2.6) * SPACING_UV, facecolor=color,
                                   alpha=0.20, edgecolor=color, lw=2, zorder=2))
            ax.text(b, 2.45 * SPACING_UV, tag, color=color, fontsize=11.5,
                    fontweight="bold", ha="center", va="center", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=color, lw=1.4))
        for k in range(n):
            ax.plot(t, -k * SPACING_UV + data[k], color="#111", lw=0.85, zorder=3)
        ax.set_yticks([-k * SPACING_UV for k in range(n)])
        ax.set_yticklabels(labels, fontsize=12, fontweight="bold")
        ax.set_xlim(TMIN, TMAX)
        ax.set_ylim(-(n - 0.05) * SPACING_UV, 2.85 * SPACING_UV)
        yb = -(n - 0.75) * SPACING_UV
        ax.plot([TMIN + 0.06] * 2, [yb, yb + 100], color="#c2185b", lw=3.5,
                solid_capstyle="butt", zorder=7)
        ax.text(TMIN + 0.13, yb + 50, "100 uV", color="#c2185b", fontsize=10,
                va="center", fontweight="bold", zorder=7)
        ax.set_title(title, color=color, fontsize=14.5, fontweight="bold", loc="left", pad=7)
        for sp in ax.spines.values():
            sp.set_edgecolor(color)
            sp.set_linewidth(2.5)

    axes[1].set_xlabel("Time (s) - recording clock", fontsize=12)
    fig.suptitle(
        f"S{SUBJECT:03d}R{RUN:02d} - identical {TMIN:.0f}-{TMAX:.0f} s window "
        f"and identical 100 uV scale in both panels",
        fontsize=17, fontweight="bold", y=0.975)
    fig.tight_layout(rect=[0, 0, 1, 0.945])
    fig.savefig(OUT, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    build()
