import numpy as np
 
FEATURES = ["delta", "theta", "alpha", "beta", "gamma", "tbr", "paf"]
 
 
# ---------------------------------------------------------------
# APPROACH 1: WITHIN-SUBJECT BASELINE
# ---------------------------------------------------------------
def within_subject_insight(per_epoch_results, z_threshold=2.0):
    """
    Flags individual epochs that deviate from this subject's OWN mean
    and standard deviation across their own epochs. No claim about
    population norms -- purely an internal-consistency check.
 
    per_epoch_results: list of dicts from spectral_features.py
                        (one dict per epoch; keys = delta/theta/.../paf)
 
    Returns: (per_epoch_flags, baseline_stats)
    """
    baseline = {}
    for f in FEATURES:
        values = np.array([row[f] for row in per_epoch_results])
        baseline[f] = {"mean": float(values.mean()), "std": float(values.std())}
 
    flagged = []
    for row in per_epoch_results:
        entry = {"epoch": row["epoch"]}
        for f in FEATURES:
            std = baseline[f]["std"]
            z = (row[f] - baseline[f]["mean"]) / std if std > 0 else 0.0
            entry[f"{f}_z"] = round(z, 2)
            entry[f"{f}_flag"] = (
                "deviates from subject's own baseline" if abs(z) > z_threshold
                else "typical for this subject"
            )
        flagged.append(entry)
 
    return flagged, baseline
 
 
# ---------------------------------------------------------------
# APPROACH 2: LITERATURE REFERENCE RANGES (ILLUSTRATIVE ONLY)
# ---------------------------------------------------------------
# Broad, approximate ranges drawn from general EEG literature for
# healthy resting-state adults. NOT validated for this specific
# pipeline/montage/recording condition, and these vary considerably
# across studies, age groups, and methodologies -- especially TBR,
# whose clinical validity is itself actively contested in the
# literature (see Arns et al.'s critique discussed earlier).
# TREAT AS ILLUSTRATIVE ONLY, NOT A DIAGNOSTIC CUTOFF.
LITERATURE_RANGES = {
    "delta": (0.35, 0.55),   # relative power
    "theta": (0.10, 0.20),
    "alpha": (0.10, 0.40),
    "beta":  (0.10, 0.20),
    "gamma": (0.01, 0.05),
    "tbr":   (0.8, 2.0),     # contested -- see methodological notes
    "paf":   (9.0, 11.0),    # Hz, healthy adult resting
}
 
 
def literature_comparison_insight(mean_feature_values):
    """
    Compares averaged feature values (e.g. from spectral_features.summarize())
    against broad, illustrative literature reference ranges.
 
    mean_feature_values: dict, e.g. output of spectral_features.summarize()
 
    Returns: list of dicts, one per feature.
    """
    results = []
    for feature, value in mean_feature_values.items():
        if feature not in LITERATURE_RANGES:
            continue
        lo, hi = LITERATURE_RANGES[feature]
        if value < lo:
            status = "below typical literature range"
        elif value > hi:
            status = "above typical literature range"
        else:
            status = "within typical literature range"
 
        results.append({
            "feature": feature,
            "value": round(value, 3),
            "literature_range": f"{lo}-{hi}",
            "status": status,
        })

    return results


# ---------------------------------------------------------------
# APPROACH 3: CONDITION ASSOCIATIONS (ILLUSTRATIVE, NOT DIAGNOSTIC)
# ---------------------------------------------------------------
# Coarse mapping from a feature's out-of-range status (per
# literature_comparison_insight) to conditions/states mentioned SOMEWHERE
# in the published EEG literature. This does not weigh evidence quality,
# replication status, or confounds like age, medication, or arousal
# state -- it is a pointer into the literature, not a classifier. Several
# entries (TBR/ADHD, frontal-alpha-asymmetry/depression, gamma/
# schizophrenia) are actively contested or have failed to replicate in
# large cohorts; that is noted per entry rather than omitted, since
# the contested status is itself clinically relevant context.
CONDITION_ASSOCIATIONS = {
    "delta": {
        "above typical literature range": [
            {"condition": "diffuse cortical slowing / encephalopathy",
             "evidence": "well-replicated finding in clinical EEG for excess delta while awake; routine drowsiness or eye closure during recording is a far more common, benign cause"},
            {"condition": "traumatic brain injury (chronic)",
             "evidence": "moderate evidence, findings heterogeneous across studies"},
        ],
    },
    "theta": {
        "above typical literature range": [
            {"condition": "ADHD (theta/beta ratio literature)",
             "evidence": "contested -- see Arns et al.'s critique; effect has failed to replicate in several large cohorts"},
            {"condition": "drowsiness / reduced vigilance",
             "evidence": "well-replicated; the most common explanation for elevated theta in an awake recording"},
            {"condition": "mild cognitive impairment",
             "evidence": "preliminary, mixed replication"},
        ],
    },
    "alpha": {
        "below typical literature range": [
            {"condition": "anxiety",
             "evidence": "preliminary, small effect sizes"},
            {"condition": "acute stress / heightened arousal",
             "evidence": "well-replicated normal physiological response (alpha suppression), not itself a condition"},
        ],
        "above typical literature range": [
            {"condition": "relaxed wakefulness / drowsiness onset",
             "evidence": "well-replicated normal physiological state, not a condition"},
        ],
    },
    "beta": {
        "above typical literature range": [
            {"condition": "anxiety",
             "evidence": "moderate evidence"},
            {"condition": "benzodiazepine or sedative use",
             "evidence": "well-replicated pharmacological effect, not a clinical condition"},
        ],
    },
    "gamma": {
        "above typical literature range": [
            {"condition": "elevated cognitive load / active processing",
             "evidence": "well-replicated but nonspecific to any condition"},
            {"condition": "schizophrenia (gamma-band abnormality literature)",
             "evidence": "highly contested; direction of effect is inconsistent across studies"},
        ],
    },
    "tbr": {
        "above typical literature range": [
            {"condition": "ADHD",
             "evidence": "an FDA-cleared aid used TBR as of 2013, but subsequent large studies (Arns et al.) found it does not reliably discriminate ADHD from controls -- treat as historical/contested, not diagnostic"},
        ],
    },
    "paf": {
        "below typical literature range": [
            {"condition": "cognitive decline / early Alzheimer's disease literature",
             "evidence": "moderate evidence in older adults; PAF also slows with normal healthy aging, so age must be accounted for before drawing any conclusion"},
            {"condition": "reduced alertness / drowsiness",
             "evidence": "well-replicated; the most common cause of transient PAF slowing"},
        ],
    },
}


def condition_association_insight(literature_results):
    """
    Given the output of literature_comparison_insight(), attaches candidate
    conditions/states mentioned in the EEG literature for each feature that
    fell outside the illustrative reference range.

    THIS IS NOT A DIAGNOSTIC TOOL. It surfaces conditions that have been
    associated with a given feature deviation somewhere in the published
    literature -- it does not weigh evidence quality, replication status,
    or confounds (age, medication, arousal state, comorbidities). Several
    associations are contested or unreplicated (noted per entry). A single
    spectral feature falling outside a broad illustrative range is not
    evidence of any of these conditions.

    literature_results: list of dicts from literature_comparison_insight()

    Returns: list of dicts, one per feature that has a candidate
             association for its current status (features within range,
             or with no catalogued association, are omitted).
    """
    results = []
    for row in literature_results:
        feature = row["feature"]
        status = row["status"]
        associations = CONDITION_ASSOCIATIONS.get(feature, {}).get(status)
        if not associations:
            continue
        results.append({
            "feature": feature,
            "value": row["value"],
            "status": status,
            "possible_associations": associations,
        })

    return results