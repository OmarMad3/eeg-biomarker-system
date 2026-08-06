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
            direction = "below"
        elif value > hi:
            direction = "above"
        else:
            direction = "within"
        status = (
            f"{direction} typical literature range" if direction != "within"
            else "within typical literature range"
        )
 
        results.append({
            "feature": feature,
            "value": round(value, 3),
            "literature_range": f"{lo}-{hi}",
            "direction": direction,
            "status": status,
        })

    return results


# ---------------------------------------------------------------
# APPROACH 3: CONDITION ASSOCIATIONS (ILLUSTRATIVE, NOT DIAGNOSTIC)
# ---------------------------------------------------------------
# Coarse mapping from a feature's out-of-range direction (below/above,
# from EITHER literature_comparison_insight OR normative_population_insight
# -- both emit a "direction" field so they share this same lookup) to
# conditions/states studied in the published EEG literature. This does not
# weigh evidence quality, replication status, or confounds like age,
# medication, or arousal state -- it is a pointer into the literature, not
# a classifier. Each entry carries real citations (via Consensus, which
# indexes PubMed/Scopus/Semantic Scholar/ArXiv) rather than an unsourced
# evidence claim. Several entries (TBR/ADHD, gamma/schizophrenia) are
# actively contested or have produced inconsistent findings across
# studies; that is noted per entry rather than omitted, since the
# contested status is itself clinically relevant context.
CONDITION_ASSOCIATIONS = {
    "delta": {
        "above": [
            {"condition": "diffuse cortical slowing / encephalopathy",
             "evidence": "well-replicated finding in clinical EEG for excess delta while awake; routine drowsiness or eye closure during recording is a far more common, benign cause",
             "citations": [
                 {"citation": "Pastor et al. 2020, Journal of Clinical Medicine — \"Specific EEG Encephalopathy Pattern in SARS-CoV-2 Patients\"",
                  "url": "https://consensus.app/papers/details/c3e9ebe262a954828b9b34125140de65/?utm_source=claude_desktop"},
             ]},
            {"condition": "traumatic brain injury (chronic / post-traumatic epilepsy risk)",
             "evidence": "moderate evidence in acute/severe TBI (higher delta power predicted post-traumatic epilepsy risk); the ACNS practice guideline found evidence does NOT support qEEG for diagnosing mild TBI specifically -- findings are heterogeneous by TBI severity and use case",
             "citations": [
                 {"citation": "Pease et al. 2023, Epilepsia — \"Predicting posttraumatic epilepsy using admission EEG after severe traumatic brain injury\"",
                  "url": "https://consensus.app/papers/details/f41ae102fdd15abeae70b74ff9819cf4/?utm_source=claude_desktop"},
                 {"citation": "Tenney et al. 2021, Journal of Clinical Neurophysiology — ACNS Practice Guideline: \"Use of Quantitative EEG for the Diagnosis of Mild Traumatic Brain Injury\"",
                  "url": "https://consensus.app/papers/details/694d70d67a8a5d44b3e409d378369d75/?utm_source=claude_desktop"},
             ]},
        ],
    },
    "theta": {
        "above": [
            {"condition": "ADHD (theta/beta ratio literature)",
             "evidence": "contested -- an AAN practice advisory found the evidence insufficient to support clinical use and warned of a high false-positive rate; controlled studies found TBR did not track ADHD status or arousal as claimed",
             "citations": [
                 {"citation": "Gloss et al. 2016, Neurology — \"Practice advisory: The utility of EEG theta/beta power ratio in ADHD diagnosis\" (American Academy of Neurology)",
                  "url": "https://consensus.app/papers/details/9320c640ebf55f629f9c0f741e21a853/?utm_source=claude_desktop"},
                 {"citation": "Barry et al. 2009, Biological Psychiatry — \"EEG theta/beta ratio and arousal in ADHD: evidence of independent processes\"",
                  "url": "https://consensus.app/papers/details/ee6647a937c95527b24b0f9087a9fe9f/?utm_source=claude_desktop"},
                 {"citation": "Kiiski et al. 2019, bioRxiv — \"EEG spectral power, but not theta/beta ratio, is a neuromarker for adult ADHD\"",
                  "url": "https://consensus.app/papers/details/1cf93b6ae78a5180b1909426e07a9624/?utm_source=claude_desktop"},
             ]},
            {"condition": "drowsiness / reduced vigilance",
             "evidence": "well-replicated; a widely cited review of mental workload/fatigue studies found the consistent EEG signature of drowsiness includes increased theta power -- the most common explanation for elevated theta in an awake recording",
             "citations": [
                 {"citation": "Borghini et al. 2014, Neuroscience and Biobehavioral Reviews — \"Measuring neurophysiological signals in aircraft pilots and car drivers for the assessment of mental workload, fatigue and drowsiness\"",
                  "url": "https://consensus.app/papers/details/ad56e8a7ae3f563598677f11adb67839/?utm_source=claude_desktop"},
             ]},
            {"condition": "mild cognitive impairment / early Alzheimer's disease",
             "evidence": "moderate, growing evidence; elevated relative theta power has been proposed as an early qEEG marker preceding more overt slowing, and predicts progression from MCI to dementia in some cohorts",
             "citations": [
                 {"citation": "Musaeus et al. 2018, Journal of Alzheimer's Disease — \"EEG Theta Power Is an Early Marker of Cognitive Decline in Dementia due to Alzheimer's Disease\" (n=372 across 6 memory clinics)",
                  "url": "https://consensus.app/papers/details/0217fa7f2a0e59c2b8e45dc71bd0807b/?utm_source=claude_desktop"},
                 {"citation": "Jelic et al. 2000, Neurobiology of Aging — \"Quantitative electroencephalography in mild cognitive impairment: longitudinal changes and possible prediction of Alzheimer's disease\"",
                  "url": "https://consensus.app/papers/details/79cb95bb699957fcaeaab85f4f3bbff2/?utm_source=claude_desktop"},
                 {"citation": "Hamilton et al. 2021, International Psychogeriatrics — \"Slowing on quantitative EEG is associated with transition to dementia in mild cognitive impairment\"",
                  "url": "https://consensus.app/papers/details/258e158a2fb05fc1a5c479521b66e204/?utm_source=claude_desktop"},
             ]},
        ],
    },
    "alpha": {
        "below": [
            {"condition": "anxiety",
             "evidence": "preliminary; a genetic-linkage study tied a candidate gene (CRH-BP) regulating stress physiology to both resting alpha power and anxiety disorder risk, but effect sizes are small and this is not a diagnostic marker",
             "citations": [
                 {"citation": "Enoch et al. 2008, PLoS ONE — \"Common Genetic Origins for EEG, Alcoholism and Anxiety: The Role of CRH-BP\"",
                  "url": "https://consensus.app/papers/details/47de5a7c301255558d64440c5f64b871/?utm_source=claude_desktop"},
             ]},
            {"condition": "acute stress / heightened arousal",
             "evidence": "well-replicated normal physiological response (alpha desynchronization with emotional/attentional arousal), not itself a condition",
             "citations": [
                 {"citation": "Kim et al. 2021, PLoS ONE — \"Emotional arousal due to video stimuli reduces local and inter-regional synchronization of oscillatory cortical activities in alpha- and beta-bands\"",
                  "url": "https://consensus.app/papers/details/6a968fe7fc5a562785da38269db8d381/?utm_source=claude_desktop"},
             ]},
        ],
        "above": [
            {"condition": "relaxed wakefulness / drowsiness onset",
             "evidence": "well-replicated normal physiological state (posterior alpha rises with eyes closed / relaxed rest and attenuates with attention), not a condition",
             "citations": [
                 {"citation": "Wan et al. 2018, Human Brain Mapping — \"From Eyes-closed to Eyes-open: Role of Cholinergic Projections in EC-to-EO Alpha Reactivity\"",
                  "url": "https://consensus.app/papers/details/8246fe0d0e4e57699ded9bdeef8ade06/?utm_source=claude_desktop"},
             ]},
        ],
    },
    "beta": {
        "above": [
            {"condition": "anxiety",
             "evidence": "moderate evidence; elevated resting beta power has correlated with self-reported anxiety severity in clinical samples, though usually studied alongside comorbid depression rather than in isolation",
             "citations": [
                 {"citation": "Lin et al. 2021, Journal of Affective Disorders — \"EEG patterns in patients comorbid with major depressive disorder and anxiety symptoms\" (n=270)",
                  "url": "https://consensus.app/papers/details/851fb1655da1551690763c621bd029a9/?utm_source=claude_desktop"},
             ]},
            {"condition": "benzodiazepine or sedative use",
             "evidence": "well-replicated pharmacological effect (GABA-A agonists reliably increase EEG beta power), not a clinical condition -- an important confound if the patient is taking a sedative/hypnotic",
             "citations": [
                 {"citation": "van Lier et al. 2004, Neuropharmacology — \"Effects of diazepam and zolpidem on EEG beta frequencies are behavior-specific in rats\"",
                  "url": "https://consensus.app/papers/details/d82ff43f62ba5b068c80ff10517dc73c/?utm_source=claude_desktop"},
                 {"citation": "Jensen et al. 2005, NeuroImage — \"On the human sensorimotor-cortex beta rhythm: Sources and modeling\" (benzodiazepine challenge in humans)",
                  "url": "https://consensus.app/papers/details/537301509066522ab53ae6bda183206d/?utm_source=claude_desktop"},
             ]},
        ],
    },
    "gamma": {
        "above": [
            {"condition": "elevated cognitive load / active processing",
             "evidence": "well-replicated but nonspecific to any condition -- gamma power tracks working-memory load and encoding in healthy subjects",
             "citations": [
                 {"citation": "Michels et al. 2010, PLoS ONE — \"Simultaneous EEG-fMRI during a Working Memory Task: Modulations in Low and High Frequency Bands\"",
                  "url": "https://consensus.app/papers/details/437c9ca6f53a5c53bfdf46a554462147/?utm_source=claude_desktop"},
                 {"citation": "Lundqvist et al. 2016, Neuron — \"Gamma and beta bursts underlie working memory\"",
                  "url": "https://consensus.app/papers/details/bb6819827a045431966327147f0c7e57/?utm_source=claude_desktop"},
             ]},
            {"condition": "schizophrenia (gamma-band abnormality literature)",
             "evidence": "highly contested; gamma-band synchrony abnormalities are well documented in schizophrenia, but a systematic review found the DIRECTION of resting gamma power change is inconsistent across studies (increases, decreases, and no change all reported)",
             "citations": [
                 {"citation": "Uhlhaas & Singer 2010, Nature Reviews Neuroscience — \"Abnormal neural oscillations and synchrony in schizophrenia\"",
                  "url": "https://consensus.app/papers/details/47abd6b7649e547aa417aa3469a065dc/?utm_source=claude_desktop"},
                 {"citation": "Bianciardi et al. 2021, Neuroscience and Biobehavioral Reviews — systematic review finding inconsistent direction of gamma-band power alterations in schizophrenia",
                  "url": "https://consensus.app/papers/details/3e4047292ae35c9385e64e1898384998/?utm_source=claude_desktop"},
             ]},
        ],
    },
    "tbr": {
        "above": [
            {"condition": "ADHD",
             "evidence": "an EEG-based aid (NEBA) was FDA-cleared in 2013 to help rule ADHD into a differential, using an elevated theta/beta ratio; a subsequent AAN evidence review found the combination of TBR and frontal beta power insufficiently accurate and warned of a high false-positive misdiagnosis rate if used to confirm rather than merely widen a differential -- treat as historical/contested, not diagnostic",
             "citations": [
                 {"citation": "Gloss et al. 2016, Neurology — AAN Practice Advisory on EEG theta/beta power ratio in ADHD diagnosis",
                  "url": "https://consensus.app/papers/details/9320c640ebf55f629f9c0f741e21a853/?utm_source=claude_desktop"},
                 {"citation": "Stein et al. 2016, Journal of Child Psychology and Psychiatry — response defending NEBA's intended (narrower) clinical use",
                  "url": "https://consensus.app/papers/details/628b02ae7de15fdb80b1ac8fea7e1013/?utm_source=claude_desktop"},
                 {"citation": "Arns et al. 2018, European Neuropsychopharmacology (iSPOT-A trial, n=336) — found no TBR difference between ADHD and controls at baseline",
                  "url": "https://consensus.app/papers/details/4be56b5e9bad5cf697d46a833b7b386a/?utm_source=claude_desktop"},
             ]},
        ],
    },
    "paf": {
        "below": [
            {"condition": "cognitive decline / early Alzheimer's disease literature",
             "evidence": "moderate evidence in older adults -- a slowed individual/peak alpha frequency has predicted faster subsequent cognitive decline in both AD patients and non-demented amyloid-positive adults; PAF also slows with normal healthy aging, so age must be accounted for before drawing any conclusion",
             "citations": [
                 {"citation": "Motolese et al. 2025, Journal of Alzheimer's Disease — lower baseline individual alpha frequency predicted faster MMSE decline in biologically confirmed AD (6.8 Hz vs 9.1 Hz, p=0.003)",
                  "url": "https://consensus.app/papers/details/db8be897a52253549ddc9335cac32df2/?utm_source=claude_desktop"},
                 {"citation": "Gouw et al. 2017, Neurobiology of Aging — lower alpha power/peak frequency associated with clinical progression in n=205 nondemented, amyloid-positive subjects",
                  "url": "https://consensus.app/papers/details/ece37e2ca0e158139f6ecf8d0ff98c90/?utm_source=claude_desktop"},
             ]},
            {"condition": "reduced alertness / drowsiness / normal healthy aging",
             "evidence": "well-replicated; alpha peak frequency slows with drowsiness and also with normal healthy aging independent of any pathology, which is the most common confound when PAF looks slowed",
             "citations": [
                 {"citation": "Scally et al. 2018, Neurobiology of Aging — \"Resting-state EEG power and connectivity are associated with alpha peak frequency slowing in healthy aging\"",
                  "url": "https://consensus.app/papers/details/1fb8abeb4b985dc2b5865fbdf6d7131a/?utm_source=claude_desktop"},
             ]},
        ],
    },
}


def condition_association_insight(range_results):
    """
    Given the output of EITHER literature_comparison_insight() or
    normative_population_insight() (both emit a "direction" field of
    "below"/"within"/"above"), attaches candidate conditions/states
    studied in the EEG literature for each feature that fell outside its
    reference range -- literature cutoffs or a normative subject
    population, whichever range_results came from.

    THIS IS NOT A DIAGNOSTIC TOOL. It surfaces conditions that have been
    associated with a given feature deviation somewhere in the published
    literature -- it does not weigh evidence quality, replication status,
    or confounds (age, medication, arousal state, comorbidities). Several
    associations are contested or have produced inconsistent findings
    across studies (noted per entry, with real citations). A single
    spectral feature falling outside a reference range is not evidence of
    any of these conditions.

    range_results: list of dicts from literature_comparison_insight() or
                   normative_population_insight()

    Returns: list of dicts, one per feature that has a candidate
             association for its current direction (features within range,
             or with no catalogued association, are omitted).
    """
    results = []
    for row in range_results:
        feature = row["feature"]
        direction = row["direction"]
        associations = CONDITION_ASSOCIATIONS.get(feature, {}).get(direction)
        if not associations:
            continue
        results.append({
            "feature": feature,
            "value": row["value"],
            "status": row["status"],
            "possible_associations": associations,
        })

    return results


# ---------------------------------------------------------------
# APPROACH 3B: NORMATIVE POPULATION COMPARISON (ILLUSTRATIVE ONLY)
# ---------------------------------------------------------------
def normative_population_insight(patient_summary, population_summaries, z_threshold=2.0):
    """
    Z-scores a patient's averaged feature values against a reference
    population of OTHER subjects run through this same pipeline, instead
    of the broad literature cutoffs in LITERATURE_RANGES (Approach 2) or
    the patient's own epochs (Approach 1, within_subject_insight).

    This is the same z-score math as within_subject_insight, just computed
    across subjects instead of across one subject's own epochs -- see
    spectral_features.build_normative_population() for how to build
    population_summaries from a set of reference subjects.

    Only as good as the reference population it's given: every reference
    subject must be processed with the same preprocessing/montage/
    recording condition as the patient, or differences reflect pipeline
    noise rather than physiology. The EEGBCI dataset this project uses is
    a healthy motor-imagery/BCI-research sample, not an age-matched
    clinical qEEG normative database -- treat results as illustrative,
    not a validated norm. The "direction" field lets these results feed
    into condition_association_insight() exactly like
    literature_comparison_insight()'s output does.

    patient_summary: dict, e.g. output of spectral_features.summarize()
                      for the subject being assessed.
    population_summaries: list of dicts, each shaped like patient_summary
                      -- one per reference subject, at least 2 required
                      to estimate a standard deviation.

    Returns: (per_feature_results, population_stats)
    """
    if len(population_summaries) < 2:
        raise ValueError("normative_population_insight needs at least 2 reference subjects to estimate population variance.")

    population_stats = {}
    for f in FEATURES:
        values = np.array([s[f] for s in population_summaries])
        population_stats[f] = {
            "mean": float(values.mean()),
            "std": float(values.std()),
            "n": len(values),
        }

    results = []
    for f in FEATURES:
        mean = population_stats[f]["mean"]
        std = population_stats[f]["std"]
        z = (patient_summary[f] - mean) / std if std > 0 else 0.0
        if z < -z_threshold:
            direction = "below"
        elif z > z_threshold:
            direction = "above"
        else:
            direction = "within"
        status = (
            f"{direction} normative population range" if direction != "within"
            else "within normative population range"
        )

        results.append({
            "feature": f,
            "value": round(patient_summary[f], 3),
            "population_mean": round(mean, 3),
            "population_std": round(std, 3),
            "n_reference_subjects": population_stats[f]["n"],
            "z": round(z, 2),
            "direction": direction,
            "status": status,
        })

    return results, population_stats


# ---------------------------------------------------------------
# APPROACH 4: RAW VS. CLEAN -- EFFECT OF PREPROCESSING ON INSIGHT
# ---------------------------------------------------------------
def compare_raw_vs_clean_conditions(raw_summary, clean_summary):
    """
    Runs the literature-comparison + condition-association pipeline
    (Approaches 2 & 3 above) independently on the RAW (unprocessed) and
    CLEAN (preprocessed) mean feature values, then merges the two so you
    can see which candidate conditions are an artifact of not
    preprocessing versus which persist regardless.

    raw_summary / clean_summary: dicts from spectral_features.summarize(),
                                  one computed on raw_epochs, one on
                                  clean_epochs (see preprocess.py).

    Returns: list of dicts, one per feature that was flagged (had a
             candidate association) in the raw data, the clean data, or
             both. Each entry includes a `persistence` note explaining
             what that pattern suggests about preprocessing's effect.
    """
    raw_lit = literature_comparison_insight(raw_summary)
    clean_lit = literature_comparison_insight(clean_summary)
    raw_cond = {row["feature"]: row for row in condition_association_insight(raw_lit)}
    clean_cond = {row["feature"]: row for row in condition_association_insight(clean_lit)}

    comparison = []
    for feature in FEATURES:
        in_raw = feature in raw_cond
        in_clean = feature in clean_cond
        if not in_raw and not in_clean:
            continue

        if in_raw and in_clean:
            persistence = (
                "flagged in both raw and clean data -- less likely to be "
                "purely a preprocessing artifact, though still not "
                "diagnostic on its own"
            )
        elif in_raw and not in_clean:
            persistence = (
                "flagged in raw data only, resolved after preprocessing -- "
                "suggests the deviation was an artifact (eye blinks, muscle "
                "activity, line noise, or amplitude spikes) rather than a "
                "genuine brain-signal difference"
            )
        else:
            persistence = (
                "flagged in clean data only, not present in raw -- check "
                "whether filtering/ICA/epoch rejection introduced or "
                "amplified this before treating it as meaningful"
            )

        comparison.append({
            "feature": feature,
            "raw_status": raw_cond.get(feature, {}).get("status"),
            "raw_value": raw_cond.get(feature, {}).get("value"),
            "raw_possible_associations": raw_cond.get(feature, {}).get("possible_associations"),
            "clean_status": clean_cond.get(feature, {}).get("status"),
            "clean_value": clean_cond.get(feature, {}).get("value"),
            "clean_possible_associations": clean_cond.get(feature, {}).get("possible_associations"),
            "persistence": persistence,
        })

    return comparison