"""Shared training and reporting for the offline binary model experiments."""

import math

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from classifiers import dermfm_zero
from classifiers.benchmark import FLAGGED, NO_RESULT, paired_rate_intervals, screen_counts, screening_decisions
from classifiers.lesion_crop import frame_photo
from classifiers.train import FOLDS, TrainingConfig, TrainingData, file_sha256, fit_frozen_head, member_training_mask


def dermoscopy_development_features(config: TrainingConfig, data: TrainingData) -> np.ndarray:
    development = data.rows.loc[data.rows["split"].eq("train") & ~data.calibration]
    rows = development.assign(clinical_path=development["dermoscopic_path"])
    rows["clinical_sha256"] = [file_sha256(config.data_dir / path) for path in rows["clinical_path"]]
    features, _, cached = dermfm_zero.encode_clinical(
        rows,
        config.data_dir,
        config.device,
        config.batch_size,
        prepare_photo=frame_photo,
        image_settings={"view": "dermoscopy", "frame": "600x450"},
    )
    if features.shape != (len(rows), 1024) or not np.isfinite(features).all():
        raise ValueError("Invalid training dermoscopy embeddings")
    print(f"Dermoscopy views: {len(rows)} · cache reused: {cached}")
    return features


def fit_augmented_heads(
    config: TrainingConfig,
    data: TrainingData,
    originals: np.ndarray,
    rotations: pd.DataFrame,
    *,
    teacher_features: np.ndarray | None = None,
) -> list[Pipeline]:
    development = data.rows["split"].eq("train") & ~data.calibration
    labels = data.rows["diagnosis_code"].eq("MEL")
    dev_labels = labels[development].to_numpy(dtype=bool)
    folds = data.rows.loc[development, "validation_fold"].to_numpy()
    heads = []
    with threadpool_limits(limits=4):
        for fold in FOLDS:
            train = member_training_mask(data, fold)
            targets = labels[train].to_numpy(dtype=bool)
            x = np.concatenate((originals[train], rotations.loc[data.rows.index[train]].to_numpy()))
            if teacher_features is None:
                weights = np.full(len(x), 0.5)
                heads.append(fit_frozen_head(x, np.tile(targets, 2), config.regularization_c, sample_weight=weights))
                continue

            # Each inner teacher sees one fold and guides only the other fold.
            inner_folds = [other for other in FOLDS if other != fold]
            teacher_scores = np.full(len(folds), np.nan)
            for source, target in (inner_folds, inner_folds[::-1]):
                fit = folds == source
                score = folds == target
                teacher = fit_frozen_head(teacher_features[fit], dev_labels[fit], config.regularization_c)
                teacher_scores[score] = teacher.predict_proba(teacher_features[score])[:, 1]
            soft_targets = 0.75 * targets + 0.25 * teacher_scores[train[development].to_numpy(dtype=bool)]
            positive_weights = 0.5 * np.tile(soft_targets, 2)
            negative_weights = 0.5 - positive_weights
            heads.append(
                fit_frozen_head(
                    np.concatenate((x, x)),
                    np.repeat([True, False], len(x)),
                    config.regularization_c,
                    sample_weight=np.concatenate((positive_weights, negative_weights)),
                )
            )
    return heads


def locked_cutoff(scores: np.ndarray, melanoma: np.ndarray, target: float) -> float:
    positives = scores[melanoma & np.isfinite(scores)]
    required = math.ceil(int(melanoma.sum()) * target)
    if len(positives) < required:
        raise ValueError("Insufficient calibration scores to reach the sensitivity target")
    return float(np.sort(positives)[-required])


def compare_holdout(
    cases: pd.DataFrame, baseline: np.ndarray, candidate: np.ndarray, baseline_cutoff: float, candidate_cutoff: float, target: float
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    melanoma = cases["diagnosis_code"].eq("MEL").to_numpy()
    old = screening_decisions(baseline, baseline_cutoff)
    new = screening_decisions(candidate, candidate_cutoff)
    pairs = cases.assign(baseline=old, candidate=new)
    summaries = pd.DataFrame([screen_counts(old, melanoma), screen_counts(new, melanoma)], index=["Rotation baseline", "Candidate"])
    new_missing = (old != NO_RESULT) & (new == NO_RESULT)
    changes = pd.DataFrame(
        [
            {
                "Actual diagnosis": label,
                "Flagged by baseline only": int((subset & (old == FLAGGED) & (new != FLAGGED)).sum()),
                "Flagged by candidate only": int((subset & (old != FLAGGED) & (new == FLAGGED)).sum()),
                "New no-results": int((subset & new_missing).sum()),
            }
            for label, subset in (
                ("Melanoma", melanoma),
                ("Nevus", cases["diagnosis_code"].eq("NV").to_numpy()),
                ("Other non-melanoma", cases["diagnosis_code"].ne("NV").to_numpy() & ~melanoma),
            )
        ]
    ).set_index("Actual diagnosis")
    intervals = paired_rate_intervals(pairs)
    control, trial = summaries.iloc[0], summaries.iloc[1]
    passes = (
        trial["Sensitivity"] >= target
        and trial["Melanomas flagged"] >= control["Melanomas flagged"]
        and trial["False alarms"] < control["False alarms"]
        and not new_missing.any()
    )
    if passes and intervals.loc["Non-melanoma false-alarm rate", "95% CI upper"] < 0:
        outcome = "The candidate meets the benchmark rule."
    elif passes:
        outcome = "The candidate meets the count-based rule with an inconclusive false-alarm interval."
    else:
        outcome = "The candidate falls short of the benchmark rule."
    return summaries, changes, intervals, outcome
