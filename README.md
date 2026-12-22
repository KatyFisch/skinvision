# SkinVision

SkinVision explores possible skin lesion diagnoses from phone photos.\
The local demo shows classifier predictions on curated examples.

<https://github.com/user-attachments/assets/1a37cb33-6a45-4515-b219-e24a6088547f>

## Set up

Install [uv](https://docs.astral.sh/uv/getting-started/installation/). Sign in to
Hugging Face, accept the research terms on the
[DermFM-Zero model page](https://huggingface.co/redlessone/DermFM-Zero), and create
a [read token](https://huggingface.co/settings/tokens) from that account so the
pretrained encoder can download.

Copy [.env.sample](.env.sample) to `.env` and set `HF_TOKEN` to your read token.
Git ignores `.env`. To use the same token from another worktree, pass the
absolute path to the primary checkout's `.env` as `--env-file`.

```dotenv
HF_TOKEN=
```

Start the demo from the repository root.

```sh
uv run --locked --env-file .env python -m demo
```

If you authenticate with `uv run --locked hf auth login`, you can omit
`--env-file .env` from the demo and training commands.

Open [the local demo](http://127.0.0.1:8765) and pick a sample photo. On the first
run, the demo also fetches the U-Net checkpoint using your Git access to this
repository, unless you have trained the tuned U-Net.

The demo outlines the lesion with the tuned U-Net from the
[segmentation notebook](notebooks/segmentation.ipynb) once you have run it
(`models/segmentation/checkpoint.pth`). Without it, the demo uses the bundled
ResNet-18 U-Net.

A [melanoma-vs-rest model](docs/classifier-experiments.md#in-the-demo) checks every
full photo first. If it does not flag melanoma, the 11-class model names the most
likely other diagnosis. To run the earlier demo with the router and the
melanoma-vs-nevus model, pass `--model models/mel-vs-nv-padded-crop.pth`.

For training, download the images, metadata, supplemental metadata, and ground
truth from [ISIC’s MILK10k downloads](https://challenge.isic-archive.com/data/#milk10k).
Put the extracted `MILK10k_Training_Input/` folder and all three CSVs directly
in `data/`.

To retrain the U-Net, also get the Task 1 training images and masks and the
Task 3 training labels from [ISIC 2017](https://challenge.isic-archive.com/data/#2017).
Extract them into `data/` and run both preprocessing scripts from the repo root.

```sh
uv run --locked python preprocessing/resize_isic.py
uv run --locked python preprocessing/preprocess.py
```

## Notebooks and training

- [Data audit](notebooks/01_data_audit.ipynb) checks labels, paired photos, and duplicates.
- [Segmentation](notebooks/segmentation.ipynb) trains the U-Net on ISIC 2017 with
  the config chosen by the hyperparameter search
  (`uv run python -m skinvision.segmentation.tune`); the notebook explains both.
- [Nevus weighting experiment](notebooks/experiments/01_nevus_weighting.ipynb)
  tests whether giving moles more weight reduces melanoma false alarms.
- [Score blending experiment](notebooks/experiments/02_score_blending.ipynb)
  compares the two full-photo melanoma scores under the
  [melanoma benchmark protocol](docs/melanoma-benchmark.md).
- [Training photo augmentation](notebooks/experiments/03_photo_augmentation.ipynb)
  compares adding rotations or mild lighting changes to the original photos.
- [11-class rotation experiment](notebooks/experiments/04_multiclass_rotation.ipynb)
  tests whether rotated training photos improve non-melanoma diagnoses.
- [Binary mirroring experiment](notebooks/experiments/05_mirrored_rotations.ipynb)
  compares rotations with mirrored rotations on the corrected split.
- [Four-view scoring experiment](notebooks/experiments/06_four_view_scoring.ipynb)
  tests averaging the binary model's scores across four orientations.
- [Whole photo and crop](notebooks/experiments/07_full_photo_and_crop.ipynb),
  [dermoscopy teacher](notebooks/experiments/08_dermoscopy_teacher.ipynb), and
  [last-block fine-tuning](notebooks/experiments/09_finetune_last_block.ipynb)
  compare three ways to improve the binary model. See the
  [core model decision](docs/classifier-experiments.md#core-model-decision).
- [Captum explanations](notebooks/captum_classifier.ipynb) show what drives the
  melanoma-vs-nevus model, with Integrated Gradients on holdout photos and
  generated "most melanoma" and "most nevus" images.
- [Padded-crop Grad-CAM](notebooks/explain_padded_crop.ipynb) visualizes what
  influenced a prediction. [Legacy Grad-CAM](notebooks/explain_classification.ipynb)
  explains the earlier classifier.

Open the [app classifier training notebook](notebooks/train_app_classifiers.ipynb).

```sh
uv run --locked --env-file .env jupyter lab --LabApp.extension_manager=readonly notebooks/train_app_classifiers.ipynb
```

Set `TASK` to `mel_vs_rest` for melanoma vs. all other MILK10k diagnoses,
`direct_11` for individual diagnoses, or `padded_crop` for melanoma vs. nevus.
The default melanoma-vs-rest run uses the
[rotation baseline](docs/melanoma-benchmark.md).
For `padded_crop`, set `SEGMENTATION_MODEL` to
`repo_root / "data/checkpoints/demo-checkpoints-v1/unet_segmentation_full.pth"`
to reuse the demo’s U-Net.
Run the cells in order to train, evaluate, and save the model.

## Attribution

- MILK study team. [MILK10k](https://doi.org/10.34970/648456). ISIC Archive, 2025.
  MILK study team. [MILK10k Benchmark](https://doi.org/10.34970/262082).
  ISIC Archive, 2025. Both use
  [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
  The legacy Grad-CAM notebook adds model overlays to a dataset photo.
  [Dataset paper by Tschandl et al.](https://doi.org/10.1016/j.jid.2025.06.1594)
- We crop and resize images and masks from the
  [ISIC 2017 Challenge](https://challenge.isic-archive.com/data/#2017)
  ([CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)).
  [Challenge paper by Codella et al.](https://arxiv.org/abs/1710.05006)
- Our classifiers use frozen DermFM-Zero-Open features. The
  [Hugging Face checkpoint terms](https://huggingface.co/redlessone/DermFM-Zero#intended-use-and-license)
  specify [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)
  for noncommercial academic research and restrict redistribution of weights
  and derivative checkpoints. [DermFM-Zero paper](https://arxiv.org/abs/2602.10624),
  [PanDerm paper](https://doi.org/10.1038/s41591-025-03747-y).
- The demo and video use cropped and resized photos from the
  [sample catalog](demo/samples.py), including
  [Cherry angioma by JOAN](https://commons.wikimedia.org/wiki/File:Angioma_cereza_en_hombro.jpg)
  ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
  Diagnosis descriptions summarize Wikipedia articles and use the
  [MILK10k categories](https://challenge.isic-archive.com/landing/milk10k/).
