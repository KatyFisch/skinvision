# Melanoma screening benchmark

## What counts as an improvement

- Compare the candidate with the full-photo **melanoma-vs-rest rotation
  baseline** introduced in [experiment 03](../notebooks/experiments/03_photo_augmentation.ipynb)
  and refit on the corrected split in [experiment 05](../notebooks/experiments/05_mirrored_rotations.ipynb).
  It uses frozen DermFM-Zero features and logistic heads with C = 0.01.
  Each training photo and its randomly assigned quarter-turn copy each have
  half weight. Calibration and scoring use a single original photo. Use
  the same photos and diagnosis labels from the corrected v2 split for
  both models. The v2 rotation baseline flagged **89 of 90 melanomas**
  and raised **237 false alarms among 959 non-melanomas**.
- Use grouped development folds for fitting and selection. Set each model's
  cutoff on the reserved calibration photos at the highest cutoff that flags
  at least **95% of calibration melanomas**. Lock the cutoffs before examining
  benchmark outcomes. The 95% target is for this research comparison.
- On the frozen MILK10k benchmark, a candidate meets the count-based rule if
  it flags at least 95% of melanomas **and** at least as many as the baseline,
  produces strictly fewer false alarms, and produces no new no-results on
  cases the baseline could score. Keep no-results visible, including among
  melanomas. Use all actual melanomas and all actual non-melanomas as the
  denominators for sensitivity and false-alarm rate, respectively.
- Report the paired changes, including melanomas gained and lost, false
  alarms added and avoided, and coverage changes. Report 95% paired bootstrap
  intervals for rate differences using the frozen duplicate groups as the
  resampling units. Mark the interval unavailable when there are no observed
  changes for that measure. A count-based win with a false-alarm interval
  spanning zero is inconclusive. The benchmark has been examined repeatedly
  and has no patient IDs, so these comparisons remain exploratory.

Experiments 01–04 used the original v1 split. That rotation benchmark flagged
90 of 90 melanomas with 232 false alarms. v2 groups identical decoded pixels
and keeps test-linked groups together in the holdout.
The [training notebook](../notebooks/train_app_classifiers.ipynb) reproduces
and saves the new binary baseline by default.

The score-blending experiment fixed one model before evaluation: a logistic
regression (C = 1) on the standardized logits of the binary and 11-class
melanoma scores. It fit out-of-fold predictions from the existing three
development folds using the originals-only binary and direct 11-class
recipes. Calibration and benchmark photos stayed out of the blend fit.

## External phone cohort

The entire [PAD-UFES-20 v1 release](https://doi.org/10.17632/zr7vgbcyr2.1) is
reserved for external evaluation under CC BY 4.0. It has 2,298 clinical
smartphone photos from 1,373 patients. Its 52 melanoma photos represent
36 biopsy-proven patient–lesion pairs. The published metadata reuses lesion
numbers across patients, so identify a lesion by the patient and lesion IDs
together and keep all photos from each patient in the external test.

Download the [original metadata CSV](https://data.mendeley.com/public-files/datasets/zr7vgbcyr2/files/fa850265-57da-48f0-ba3e-998b3e44b1f6/file_downloaded)
into `data/external/pad-ufes-20-v1/metadata.csv`, then run:

```sh
uv run --locked python -m classifiers.eval_split.reserve_phone_cohort
```

The script pins the release checksum and writes the local roster and aggregate
manifest under `data/external/pad-ufes-20-v1/reserved/`. The roster checksum is
`99c6b1a2b53d6ab1e5918bcdd9f05c49cc88d5941507eeedada4085651b64f8f`. Keep the
metadata, roster and images under ignored `data/`. Experiment notebooks load
MILK10k only.

After selecting the model and cutoff, obtain the release's image archives,
verify the roster and screen for available cross-dataset duplicates before
scoring. Run the same image pipeline and locked cutoffs for the baseline and
candidate, group uncertainty by patient, and show results for the full cohort
and its biopsy-confirmed subset. The source documents the confirmation method
per image. Full foundation-model pretraining overlap is unknown.

PAD-UFES-20 uses clinical smartphone photos and has six diagnosis categories.
Reserve a separate cohort of independently labeled self-taken photos with
patient IDs for claims about ordinary user submissions. The PAD cohort is
reserved from metadata and has not been scored.

[PAD-UFES-20 dataset paper](https://pubmed.ncbi.nlm.nih.gov/32939378/) ·
[STARD-AI reporting guidance](https://www.nature.com/articles/s41591-025-03953-8) ·
[External evaluation guidance](https://www.bmj.com/content/384/bmj-2023-074820.long)
