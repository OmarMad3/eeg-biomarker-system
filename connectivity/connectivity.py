import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from mne_connectivity import spectral_connectivity_epochs

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Same band edges as spectral_features.py's BANDS -- kept as a local
# copy rather than imported, since spectral_features.py imports FROM
# preprocess.py and this module sits alongside it; duplicating five
# tuples is simpler than restructuring the import graph for it.
BANDS = [
    (1, 4, "delta"),
    (4, 8, "theta"),
    (8, 13, "alpha"),
    (13, 30, "beta"),
    (30, 40, "gamma"),
]


def compute_coherence(epochs, bands=BANDS, method="coh"):
    """
    Compute pairwise channel-to-channel connectivity per frequency band
    using mne-connectivity's spectral_connectivity_epochs -- the
    standard MNE-ecosystem implementation, not a custom one.

    method: "coh" (magnitude-squared coherence, the default and the
            biomarker asked for first) or any other method
            spectral_connectivity_epochs supports (e.g. "plv", "wpli").

    Needs at least 2 epochs (spectral_connectivity_epochs estimates
    coherence FROM the variability across epochs).

    Returns a dict:
        "ch_names": list of channel names, matching matrix row/col order
        "bands": dict band_name -> (n_channels, n_channels) symmetric
                 coherence matrix, averaged over that band's frequencies
        "band_mean": dict band_name -> float, mean coherence across all
                 unique channel pairs (upper triangle, excl. diagonal) --
                 a single-number whole-head connectivity summary per band
    """
    if len(epochs) < 2:
        raise ValueError(
            f"compute_coherence needs at least 2 epochs to estimate connectivity "
            f"(got {len(epochs)})."
        )

    fmin = tuple(lo for lo, hi, name in bands)
    fmax = tuple(hi for lo, hi, name in bands)
    band_names = [name for lo, hi, name in bands]

    con = spectral_connectivity_epochs(
        epochs, method=method, mode="multitaper",
        sfreq=epochs.info["sfreq"], fmin=fmin, fmax=fmax,
        faverage=True, verbose=False,
    )
    # (n_channels, n_channels, n_bands); spectral_connectivity_epochs only
    # fills the lower triangle (con[i, j] for i > j) since coherence is
    # symmetric -- mirror each band into a full symmetric matrix.
    data = con.get_data(output="dense")
    ch_names = epochs.ch_names
    n_ch = len(ch_names)
    triu_idx = np.triu_indices(n_ch, k=1)

    band_matrices = {}
    band_mean = {}
    for i, name in enumerate(band_names):
        mat = data[:, :, i]
        mat = mat + mat.T - np.diag(np.diag(mat))
        band_matrices[name] = mat
        band_mean[name] = float(mat[triu_idx].mean()) if n_ch > 1 else float("nan")

    return {"ch_names": ch_names, "bands": band_matrices, "band_mean": band_mean}


def plot_coherence_heatmaps(coherence_result, title=""):
    """Build a matplotlib figure: one channel x channel coherence heatmap per band."""
    band_names = list(coherence_result["bands"].keys())
    ch_names = coherence_result["ch_names"]

    fig, axes = plt.subplots(1, len(band_names), figsize=(4 * len(band_names), 4))
    if len(band_names) == 1:
        axes = [axes]
    fig.suptitle(title)

    for ax, band_name in zip(axes, band_names):
        mat = coherence_result["bands"][band_name]
        im = ax.imshow(mat, vmin=0, vmax=1, cmap="viridis")
        ax.set_title(band_name)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    return fig
