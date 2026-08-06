"""
Runs NeuroLM-B (https://github.com/935963004/NeuroLM) on EEG epochs and reports
its pretraining-objective score -- cross-entropy / accuracy / perplexity at
predicting each channel's next discrete EEG token one second ahead, exactly as
computed by the original repo's train_pretrain.py evaluate().

NeuroLM was never instruction-tuned for free-text summarization or for any
task resembling our EEGBCI motor-imagery/resting-state runs (its downstream
tasks -- TUAB, TUEV, etc. -- require gated datasets and real fine-tuning we
don't have). This module only exercises the one capability the released
NeuroLM-B checkpoint genuinely has out of the box: scoring how "typical" a
channel's EEG signal looks against what NeuroLM learned from ~25,000 hours of
pretraining data. Lower loss / higher accuracy / lower perplexity = the model
finds this signal easier to predict.

NeuroLM's own preprocessing spec (0.1-75 Hz bandpass, 50/60 Hz notch, 200 Hz
resample, microvolt units) differs from this project's biomarker pipeline
(1-40 Hz, native 160 Hz) -- this module re-derives its own epochs from the
raw recording rather than reusing the dashboard's clean/raw epochs, since
NeuroLM's tokenizer expects its exact preprocessing.
"""

import os
from collections import OrderedDict

import numpy as np
import torch
from mne.datasets import eegbci

from .model.model import GPTConfig
from .model.model_neural_transformer import NTConfig
from .model.model_neurolm import NeuroLM
from .model.model_vq import VQ

DEFAULT_CHECKPOINT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "neurolm_checkpoints"
)
BLOCK_SIZE = 1024
TARGET_SFREQ = 200
NOTCH_FREQ_HZ = 60.0  # EEGBCI is PhysioNet/US data -- 60 Hz mains
FILTER_LOW_HZ = 0.1
FILTER_HIGH_HZ = 75.0
AMPLITUDE_SCALE = 100.0  # matches the official PickleLoader's `data / 100`

# Copied verbatim from the official repo's dataset.py -- this is the fixed
# channel vocabulary NeuroLM's spatial (per-channel) embedding was trained on.
STANDARD_1020 = [
    'FP1', 'FPZ', 'FP2',
    'AF9', 'AF7', 'AF5', 'AF3', 'AF1', 'AFZ', 'AF2', 'AF4', 'AF6', 'AF8', 'AF10',
    'F9', 'F7', 'F5', 'F3', 'F1', 'FZ', 'F2', 'F4', 'F6', 'F8', 'F10',
    'FT9', 'FT7', 'FC5', 'FC3', 'FC1', 'FCZ', 'FC2', 'FC4', 'FC6', 'FT8', 'FT10',
    'T9', 'T7', 'C5', 'C3', 'C1', 'CZ', 'C2', 'C4', 'C6', 'T8', 'T10',
    'TP9', 'TP7', 'CP5', 'CP3', 'CP1', 'CPZ', 'CP2', 'CP4', 'CP6', 'TP8', 'TP10',
    'P9', 'P7', 'P5', 'P3', 'P1', 'PZ', 'P2', 'P4', 'P6', 'P8', 'P10',
    'PO9', 'PO7', 'PO5', 'PO3', 'PO1', 'POZ', 'PO2', 'PO4', 'PO6', 'PO8', 'PO10',
    'O1', 'OZ', 'O2', 'O9', 'CB1', 'CB2',
    'IZ', 'O10', 'T3', 'T5', 'T4', 'T6', 'M1', 'M2', 'A1', 'A2',
    'CFC1', 'CFC2', 'CFC3', 'CFC4', 'CFC5', 'CFC6', 'CFC7', 'CFC8',
    'CCP1', 'CCP2', 'CCP3', 'CCP4', 'CCP5', 'CCP6', 'CCP7', 'CCP8',
    'T1', 'T2', 'FTT9h', 'TTP7h', 'TPP9h', 'FTT10h', 'TPP8h', 'TPP10h',
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1", "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
    'pad', 'I1', 'I2',
]
PAD_CHAN_INDEX = STANDARD_1020.index('pad')


def pick_device():
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _strip_prefix(state_dict, prefix):
    fixed = OrderedDict()
    for k, v in state_dict.items():
        fixed[k[len(prefix):] if k.startswith(prefix) else k] = v
    return fixed


def load_tokenizer(checkpoint_dir=DEFAULT_CHECKPOINT_DIR, device=None):
    """Loads the standalone VQ tokenizer (VQ.pt) used to turn EEG windows into
    discrete codebook-index targets -- mirrors train_pretrain.py's tokenizer setup."""
    device = device or pick_device()
    ckpt = torch.load(os.path.join(checkpoint_dir, "VQ.pt"), map_location=device, weights_only=False)

    encoder_args = dict(n_layer=12, n_head=12, n_embd=768, block_size=1024,
                         bias=False, dropout=0., num_classes=0, in_chans=1, out_chans=16)
    for k in ['n_layer', 'n_head', 'n_embd', 'block_size', 'bias']:
        encoder_args[k] = ckpt['encoder_args'][k]
    decoder_args = dict(n_layer=4, n_head=12, n_embd=768, block_size=1024,
                         bias=False, dropout=0., num_classes=0, in_chans=128)
    for k in ['n_layer', 'n_head', 'n_embd', 'block_size', 'bias']:
        decoder_args[k] = ckpt['decoder_args'][k]

    tokenizer = VQ(NTConfig(**encoder_args), NTConfig(**decoder_args))

    sd = _strip_prefix(ckpt['model'], '_orig_mod.')
    vq_state = OrderedDict((k[3:], v) for k, v in sd.items() if k.startswith('VQ.'))
    tokenizer.load_state_dict(vq_state)
    tokenizer.eval()
    tokenizer.to(device)
    for p in tokenizer.parameters():
        p.requires_grad = False
    return tokenizer


def load_neurolm(checkpoint_dir=DEFAULT_CHECKPOINT_DIR, device=None):
    """Loads the NeuroLM-B checkpoint -- mirrors train_pretrain.py's 'resume' branch,
    since NeuroLM-B.pt is exactly such a saved checkpoint."""
    device = device or pick_device()
    ckpt = torch.load(os.path.join(checkpoint_dir, "NeuroLM-B.pt"), map_location=device, weights_only=False)

    gptconf = GPTConfig(**ckpt['model_args'])
    model = NeuroLM(gptconf, init_from='scratch')
    sd = _strip_prefix(ckpt['model'], '_orig_mod.')
    model.load_state_dict(sd)
    model.eval()
    model.to(device)
    for p in model.parameters():
        p.requires_grad = False
    return model


def _prepare_raw_for_neurolm(raw):
    """Re-derives NeuroLM's own required preprocessing from the raw recording:
    EEG channels only, standardized 10-20 names, 0.1-75 Hz bandpass, 60 Hz notch,
    resampled to 200 Hz. Independent of this project's own biomarker pipeline,
    which filters/resamples differently for its own purposes."""
    raw = raw.copy().pick("eeg")
    eegbci.standardize(raw)
    raw.rename_channels(lambda name: name.upper())

    missing = [ch for ch in raw.ch_names if ch not in STANDARD_1020]
    if missing:
        raise ValueError(
            f"Channel(s) not in NeuroLM's known vocabulary, cannot score: {missing}"
        )

    raw.filter(l_freq=FILTER_LOW_HZ, h_freq=FILTER_HIGH_HZ, verbose=False)
    raw.notch_filter(freqs=NOTCH_FREQ_HZ, verbose=False)
    raw.resample(TARGET_SFREQ, verbose=False)
    return raw


def _epoch_to_tensors(epoch_data, ch_names, device):
    """epoch_data: (n_channels, n_times) array at 200 Hz, n_times a multiple of 200.
    Builds the (X_eeg, input_chans, input_time, input_mask, gpt_mask, num_chans,
    num_tokens) tuple exactly as PickleLoader.__getitem__(GPT_training=True) does."""
    n_channels, n_times = epoch_data.shape
    if n_times % TARGET_SFREQ != 0:
        raise ValueError(f"Epoch length {n_times} samples is not a whole number of seconds at {TARGET_SFREQ} Hz")
    n_seconds = n_times // TARGET_SFREQ
    num_tokens = n_channels * n_seconds
    if num_tokens > BLOCK_SIZE:
        raise ValueError(
            f"{n_channels} channels x {n_seconds}s = {num_tokens} tokens exceeds NeuroLM's "
            f"block size ({BLOCK_SIZE}) -- use fewer seconds per window."
        )
    if n_seconds >= 64:
        raise ValueError("Epoch is too long -- NeuroLM's time embedding only supports up to 63 seconds per window.")

    data = torch.from_numpy(epoch_data.astype(np.float32)) * 1e6 / AMPLITUDE_SCALE  # volts -> uV, then /100
    # 'N (A T) -> (A N) T', T=200: time-major ordering, channel-minor within each second
    data = data.view(n_channels, n_seconds, TARGET_SFREQ).permute(1, 0, 2).reshape(num_tokens, TARGET_SFREQ)

    X = torch.zeros((BLOCK_SIZE, TARGET_SFREQ))
    X[:num_tokens] = data

    chan_indices = [STANDARD_1020.index(ch) for ch in ch_names]
    input_chans = (chan_indices * n_seconds) + [PAD_CHAN_INDEX] * (BLOCK_SIZE - num_tokens)
    input_chans = torch.IntTensor(input_chans)

    input_time = [t for t in range(n_seconds) for _ in range(n_channels)] + [0] * (BLOCK_SIZE - num_tokens)
    input_time = torch.IntTensor(input_time)

    input_mask = torch.ones(BLOCK_SIZE)
    input_mask[num_tokens:] = 0

    gpt_mask = torch.tril(torch.ones(BLOCK_SIZE, BLOCK_SIZE)).view(1, BLOCK_SIZE, BLOCK_SIZE)
    for i in range(n_seconds):
        gpt_mask[:, i * n_channels:(i + 1) * n_channels, i * n_channels:(i + 1) * n_channels] = 1
    gpt_mask[:, :, num_tokens:] = 0

    to_device = lambda t: t.unsqueeze(0).to(device)
    return (
        to_device(X), to_device(input_chans), to_device(input_time),
        to_device(input_mask).bool(), to_device(gpt_mask).bool(),
        n_channels, num_tokens,
    )


def score_raw(raw, tokenizer, model, device, n_epochs=3, epoch_length_sec=4.0):
    """Scores up to `n_epochs` fixed-length windows cut from `raw`. Returns a dict with
    per-epoch loss/accuracy/perplexity and the mean across epochs actually scored."""
    prepared = _prepare_raw_for_neurolm(raw)

    import mne
    epochs = mne.make_fixed_length_epochs(prepared, duration=epoch_length_sec, preload=True, verbose=False)
    n_available = len(epochs)
    if n_available == 0:
        raise ValueError("No fixed-length windows fit in this recording at the requested epoch length.")

    ch_names = epochs.ch_names
    data = epochs.get_data()[:n_epochs]

    per_epoch = []
    vocab_size = model.GPT2.config.vocab_size
    for epoch_data in data:
        X_eeg, input_chans, input_time, input_mask, gpt_mask, num_chans, num_tokens = _epoch_to_tensors(
            epoch_data, ch_names, device
        )
        with torch.no_grad():
            # get_codebook_indices expands the 2D input_mask internally -- do not pre-expand it here.
            codebook_indices = tokenizer.get_codebook_indices(X_eeg, input_chans, input_time, input_mask)
            y_eeg = torch.full((1, BLOCK_SIZE), fill_value=-1 - vocab_size, device=device)
            y_eeg[0, :num_tokens - num_chans] = codebook_indices[0, num_chans:num_tokens]
            # NeuroLM.forward returns (loss, log, logits) -- the "log" dict (not the 3rd
            # return value) is where the already-scalar loss/accuracy actually live,
            # matching how the official repo's own evaluate() reads these results.
            _, log, _ = model(X_eeg, y_eeg, None, None, input_chans, input_time, input_mask, eeg_mask=gpt_mask)
        loss_value = float(log["val/loss"])
        per_epoch.append({
            "loss": loss_value,
            "accuracy": float(log["val/accuracy"]),
            "perplexity": float(np.exp(loss_value)),
        })

    return {
        "n_epochs_scored": len(per_epoch),
        "n_epochs_available": n_available,
        "per_epoch": per_epoch,
        "mean_loss": float(np.mean([e["loss"] for e in per_epoch])),
        "mean_accuracy": float(np.mean([e["accuracy"] for e in per_epoch])),
        "mean_perplexity": float(np.mean([e["perplexity"] for e in per_epoch])),
    }
