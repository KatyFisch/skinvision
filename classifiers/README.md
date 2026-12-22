# Train the lesion classifiers

Use [Train the app classifiers](../notebooks/train_app_classifiers.ipynb)
to go from the raw MILK10k release to a saved model and a prediction.

## Set up

1. Put the extracted MILK10k clinical and dermoscopic images and the training
   CSVs in `data/` or set `MILK10K_DATA_DIR` to a shared dataset path.
2. Accept the [DermFM-Zero-Open research terms](https://huggingface.co/redlessone/DermFM-Zero).
   If the pinned checkpoint is absent from the local data directory, run
   `uv run --locked hf auth login` with Hugging Face access to the model.
3. For padded-crop training, use the U-Net checkpoint from the segmentation
   notebook. Set `SEGMENTATION_MODEL` to the exported `.pth` file. The direct
   11-class workflow uses the original clinical photos.
   [Segmentation notebook](../notebooks/segmentation.ipynb)
4. The final cell defaults to a bundled gallery sample. Set `SAMPLE_PHOTO`
   to try another curated JPEG or PNG.

Launch JupyterLab from the repository root.

```sh
uv run --locked jupyter lab --LabApp.extension_manager=readonly notebooks/train_app_classifiers.ipynb
```

Set `TASK` to `mel_vs_rest` for melanoma vs. all other MILK10k diagnoses,
`direct_11` for individual diagnoses, or `padded_crop` for melanoma vs. nevus.
The default melanoma-vs-rest recipe trains on originals plus one rotated copy
per eligible photo, with equal weight per lesion. Set `ROTATE_TRAINING_PHOTOS`
to `False` to reproduce the originals-only binary recipe.
For `direct_11`, set it to `True` to reproduce the
[11-class rotation experiment](../notebooks/experiments/04_multiclass_rotation.ipynb).
The notebook also exposes the data and output paths, device, batch
size, calibration settings, and logistic regression regularization. Run it once
per task. Clear notebook outputs before committing.

## Data and outputs

The workflow creates or verifies the [frozen MILK10k splits](eval_split/README.md)
from the raw release. New training defaults to the v2 split, which keeps
decoded-pixel duplicates together. Set `CATALOG = Path("final_data.csv")` to use Katharina's
existing image catalog export. Catalog paths resolve relative to the dataset
directory. The loader verifies image IDs and labels against the frozen split
and records the catalog checksum. The classifier uses just the clinical photo.

The original clinical frames are 600 × 450. The full-photo models use them at
native resolution. The padded-crop recipe frames the lesion with surrounding skin
and falls back to the original frame for an empty mask. Feature extraction
caches the frozen embeddings locally. The first run needs the checkpoint and
can take substantially longer than later runs. For curated inference, the
direct classifier limits the longest side to 600 pixels for larger images and
keeps the aspect ratio.

Each saved directory contains `heads.joblib`, `metrics.json`, calibration and
holdout predictions, and `run_manifest.json`. Training writes the manifest
automatically. It records the code revision and working-tree status, dataset
and image checksums, the exact lesions used to fit each ensemble member,
calibration and holdout assignments, augmentation settings when enabled,
component versions, and checksums for the saved weights and reports.
Embedding cache entries are keyed by image content and
feature extraction settings. The first run with this cache format rebuilds the
embeddings.

The notebook reloads the heads with the pinned DermFM-Zero-Open weights.
Padded-crop inference also needs the U-Net checkpoint. Keep the raw data,
per-run manifests, training outputs, and downloaded encoder weights local.
Load model bundles from trusted sources.

The [demo](../README.md#run-the-local-photo-demo) uses the checked-in melanoma-vs-rest
and direct 11-class heads. It fetches the U-Net checkpoint from the repository
on first use unless the tuned U-Net is trained locally. Pass a saved
melanoma-vs-rest or padded-crop directory with `--model` to try a new run. A
padded-crop model also uses the router checkpoint. The demo also accepts the existing ResNet cascade `model.json`
and its referenced checkpoints.

## Explain a padded-crop prediction

The [padded-crop Grad-CAM notebook](../notebooks/explain_padded_crop.ipynb)
loads the three fitted heads and MEL cutoff from the checked-in
`models/mel-vs-nv-padded-crop.pth`. It reuses the app's crop and requires the
local U-Net checkpoint and access to the
[pinned DermFM-Zero-Open weights](https://huggingface.co/redlessone/DermFM-Zero).
Each collaborator can download the encoder under their own Hugging Face
account.

```sh
uv run --locked jupyter lab --LabApp.extension_manager=readonly notebooks/explain_padded_crop.ipynb
```

To update the shared heads from a new padded-crop run, export the fitted heads
and cutoff from the repository root.

```sh
uv run --locked python -m classifiers.export_padded_crop data/models/padded-crop models/mel-vs-nv-padded-crop.pth
```

See the [experiment record](../docs/classifier-experiments.md) for the results,
selection rationale, and limits of the evaluation.
