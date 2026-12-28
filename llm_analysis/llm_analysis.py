import os

import ollama

CLOUD_HOST = "https://ollama.com"

# With LLM_CLOUD_KEY set (Streamlit Cloud secret), default to Ollama's hosted
# API. Without it (your laptop), default to the local Ollama server.
USE_CLOUD = bool(os.environ.get("LLM_CLOUD_KEY"))
DEFAULT_HOST = CLOUD_HOST if USE_CLOUD else "http://localhost:11434"
DEFAULT_MODEL = "gpt-oss:20b" if USE_CLOUD else "llama3.1:8b"

SYSTEM_PROMPT = (
    "You are assisting a researcher reviewing quantitative EEG features "
    "extracted by an analysis pipeline (spectral band powers, theta/beta "
    "ratio, peak alpha frequency, inter-channel coherence). Summarize "
    "patterns in the data, note any features that fall outside the "
    "illustrative reference ranges provided, and mention plausible "
    "confounds (drowsiness, eye-blink/muscle artifact, age, arousal "
    "state, epoch count/length limiting reliability, etc.) that could "
    "explain them. You are NOT a diagnostic tool and must not suggest a "
    "diagnosis or clinical conclusion -- explicitly say so if the data "
    "looks superficially consistent with a condition mentioned in the "
    "literature. Be concise and specific to the numbers given, not "
    "generic EEG background."
)


def build_feature_report(
    subject,
    run,
    run_label,
    epoch_length,
    condition_label,
    spectral_summary,
    literature_results=None,
    connectivity_band_mean=None,
    n_epochs=None,
):
    """
    Turn the pipeline's extracted features/biomarkers into a plain-text
    report the LLM can read -- the exact same numbers already shown
    elsewhere on the dashboard, just serialized to text instead of a
    dataframe.

    spectral_summary: dict from spectral_features.summarize() (relative
                       band powers, tbr, paf).
    literature_results: optional list of dicts from
                       clinical_insight.literature_comparison_insight().
    connectivity_band_mean: optional dict band_name -> mean coherence
                       (see connectivity.compute_coherence()["band_mean"]).

    Returns: a text report string, ready to pass to run_llm_analysis().
    """
    lines = [
        f"Subject: {subject}, Run: {run} ({run_label})",
        f"Condition analyzed: {condition_label}",
        f"Epoch length: {epoch_length}s" if epoch_length else "Epoching: event-locked",
    ]
    if n_epochs is not None:
        lines.append(f"Number of epochs: {n_epochs}")

    lines.append("\nSpectral features (relative band power, mean across epochs):")
    for feature, value in spectral_summary.items():
        lines.append(f"  {feature}: {round(value, 4)}")

    if literature_results:
        lines.append("\nComparison against illustrative literature reference ranges:")
        for row in literature_results:
            lines.append(
                f"  {row['feature']}: value={row['value']}, "
                f"range={row['literature_range']}, status={row['status']}"
            )

    if connectivity_band_mean:
        lines.append("\nCoherence (mean pairwise channel coherence per band, 0-1):")
        for band, value in connectivity_band_mean.items():
            lines.append(f"  {band}: {round(value, 4)}")

    return "\n".join(lines)


def run_llm_analysis(feature_report, model=DEFAULT_MODEL, host=DEFAULT_HOST):
    """
    Send `feature_report` (see build_feature_report) to a locally running
    Ollama server and return the model's text analysis.

    Requires Ollama installed and running (https://ollama.com) with the
    model pulled first, e.g.:
        brew install ollama && brew services start ollama
        ollama pull llama3.1:8b

    Raises ConnectionError if Ollama isn't reachable at `host`, or
    ollama.ResponseError if the model isn't pulled -- callers (the
    dashboard) are expected to catch and display these rather than this
    module swallowing them silently.
    """
    # Only ever send the key to ollama.com: the host box is editable by visitors.
    # Don't rename it to OLLAMA_API_KEY -- the ollama library automatically sends
    # a variable with that name to whatever host is entered.
    headers = {}
    if host.strip().rstrip("/") == CLOUD_HOST and os.environ.get("LLM_CLOUD_KEY"):
        headers["Authorization"] = f"Bearer {os.environ['LLM_CLOUD_KEY']}"
    client = ollama.Client(host=host.strip(), headers=headers)
    response = client.chat(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": feature_report},
        ],
    )
    return response["message"]["content"]