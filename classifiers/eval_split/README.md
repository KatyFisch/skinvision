# Frozen MILK10k split

The [training notebook](../../notebooks/train_app_classifiers.ipynb) creates or
verifies both manifests from the original MILK10k release. To generate or verify
just the manifests from the repository root, run the command below.

```sh
uv run --locked python -m classifiers.eval_split.create_splits --include-full
```

Pass `--data-dir /path/to/data` or set `MILK10K_DATA_DIR` to use shared data.
The CSVs stay in the ignored `splits/` directory under the data directory.

- **v2 (default)** uses decoded RGB pixels from both views to catch copies
  with different file metadata or encodings. It keeps the original holdout
  and moves any linked cases into it. Other newly linked cases share their
  earliest development fold. The full split has 5,240 lesions, including
  1,049 holdout lesions. Calibration is selected again by whole groups.
- **v1 (`--version v1`)** preserves the original byte-hash split and the
  1,048-lesion holdout used by experiments 01–04.

Each row records clinical and dermoscopic paths relative to the data directory,
diagnosis, duplicate group, split, and development fold in `milk10k-<version>.csv`.
The `milk10k-mel-nv-<version>.csv` subset adds the binary target, with NV as 0
and MEL as 1. The seed-42 generator recreates the original split before
grouping and filtering. The source lacks patient IDs. An existing version is
verified before use. Changed assignments require a new manifest version.

Calibration groups are reserved within the development folds. Each ensemble head
fits on the non-calibration groups from two folds. The holdout is evaluated
after calibration fixes the cutoff. [MILK10k training release](https://doi.org/10.34970/648456)
