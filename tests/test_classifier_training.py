import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from PIL import Image

from classifiers.catalog import MILK_DIAGNOSES
from classifiers.dermfm_zero import WEIGHTS_SHA256
from classifiers.encoders import cached_embeddings
from classifiers.eval_split.create_splits import FULL_MANIFEST_NAME, GROUND_TRUTH_FILE, METADATA_FILE
from classifiers.export_padded_crop import PaddedCropTorchModel, export_heads
from classifiers.model import TASK_LABELS, DermFMClassifier, Task
from classifiers.score_bands import melanoma_score_band
from classifiers.train import (
    TrainingConfig,
    TrainingData,
    calibration_mask,
    evaluate_model,
    fit_frozen_head,
    fit_model,
    prepare_data,
    save_model,
)


class ClassifierTrainingTest(TestCase):
    def setUp(self) -> None:
        self.rows = pd.DataFrame(
            [
                {
                    "validation_fold": fold,
                    "group_id": f"{fold}-{diagnosis}-{group}",
                    "diagnosis_code": diagnosis,
                    "split": "train" if fold else "test",
                }
                for fold in range(4)
                for diagnosis in MILK_DIAGNOSES
                for group in range(5)
                for _ in range(2)
            ]
        ).rename_axis("lesion_id")
        self.rows["clinical_path"] = "clinical.png"
        self.rows["clinical_sha256"] = sha256(b"test photo").hexdigest()
        self.calibration = calibration_mask(self.rows)

    def test_prepare_data_records_checksums_for_the_dataset_and_clinical_inputs(self) -> None:
        with TemporaryDirectory() as workspace:
            root = Path(workspace)
            (root / "splits").mkdir()
            inputs = {
                METADATA_FILE: b"metadata",
                GROUND_TRUTH_FILE: b"labels",
                f"splits/{FULL_MANIFEST_NAME}": b"assignments",
                "clinical.png": b"clinical image bytes",
            }
            for name, content in inputs.items():
                (root / name).write_bytes(content)
            config = TrainingConfig(root, "direct_11", torch.device("cpu"))
            with patch("classifiers.train.freeze_splits", return_value=self.rows):
                data = prepare_data(config)
            self.assertEqual(data.provenance["manifest_sha256"], sha256(inputs[f"splits/{FULL_MANIFEST_NAME}"]).hexdigest())
            self.assertEqual(
                data.provenance["dataset"]["source_files"],
                {name: sha256(inputs[name]).hexdigest() for name in (METADATA_FILE, GROUND_TRUTH_FILE)},
            )
            self.assertEqual(data.rows["clinical_sha256"].unique().tolist(), [sha256(inputs["clinical.png"]).hexdigest()])

    def test_embedding_cache_tracks_image_content(self) -> None:
        with TemporaryDirectory() as workspace:
            root = Path(workspace)
            path = root / "clinical.png"
            rows = pd.DataFrame({"clinical_path": [path.name], "clinical_sha256": [""]})

            def encode() -> tuple[np.ndarray, dict[str, str], bool]:
                return cached_embeddings(
                    "test",
                    rows,
                    root,
                    torch.device("cpu"),
                    1,
                    lambda photo: torch.tensor(np.asarray(photo)[0, 0, :1]),
                    lambda: torch.nn.Identity(),
                    {},
                    dtype=torch.float32,
                )

            for pixel in (0, 255):
                Image.new("RGB", (1, 1), (pixel, 0, 0)).save(path)
                rows.loc[0, "clinical_sha256"] = sha256(path.read_bytes()).hexdigest()
                embeddings, _, reused = encode()
                self.assertFalse(reused)
                self.assertEqual(embeddings.item(), pixel)
                self.assertTrue(encode()[2])

            rows.loc[0, "clinical_sha256"] = "unexpected image hash"
            with self.assertRaisesRegex(ValueError, "Clinical image changed"):
                encode()

    def test_calibration_groups_and_holdout_are_excluded_from_every_ensemble_member(self) -> None:
        rows = self.rows
        calibration = self.calibration
        self.assertTrue(calibration.groupby(rows["group_id"]).nunique().eq(1).all())
        self.assertEqual(set(rows.loc[calibration, "split"]), {"train"})
        self.assertEqual(len(rows.loc[calibration]), 3 * len(MILK_DIAGNOSES) * 2)

        features = np.arange(len(rows), dtype=float)[:, None]
        config = TrainingConfig(Path("data"), "direct_11", torch.device("cpu"))

        with patch("classifiers.train.fit_frozen_head", wraps=fit_frozen_head) as fit:
            model = fit_model(config, TrainingData(rows, calibration, {}), features)

        self.assertEqual(len(model.heads), 3)
        for fold, call in enumerate(fit.call_args_list, start=1):
            seen = call.args[0][:, 0].astype(int)
            training = rows.loc[seen]
            self.assertEqual(set(training["split"]), {"train"})
            self.assertEqual(set(training["validation_fold"]), {1, 2, 3} - {fold})
            self.assertFalse(calibration.loc[seen].any())

    def test_rotation_training_pairs_each_eligible_original_with_half_weight_views(self) -> None:
        rows = self.rows
        eligible = rows["split"].eq("train") & ~self.calibration
        features = np.arange(len(rows), dtype=float)[:, None]
        rotations = pd.DataFrame(features[eligible] + len(rows), index=rows.index[eligible])
        config = TrainingConfig(Path("data"), "mel_vs_rest", torch.device("cpu"), rotate_training_photos=True)
        data = TrainingData(rows, self.calibration, {})

        with (
            patch("classifiers.train.encode_development_variants", return_value={"Rotations": rotations}) as encode,
            patch("classifiers.train.fit_frozen_head", wraps=fit_frozen_head) as fit,
        ):
            model = fit_model(config, data, features)

        encode.assert_called_once_with(config, data, include_lighting=False)
        for fold, call in enumerate(fit.call_args_list, start=1):
            train_features, targets, _ = call.args
            seen = rows.index[eligible & rows["validation_fold"].ne(fold)]
            expected_features = np.concatenate((features[seen], rotations.loc[seen].to_numpy()))
            np.testing.assert_array_equal(train_features, expected_features)
            np.testing.assert_array_equal(targets, np.tile(rows.loc[seen, "diagnosis_code"].eq("MEL"), 2))
            np.testing.assert_array_equal(call.kwargs["sample_weight"], np.full(len(seen) * 2, 0.5))
            self.assertEqual(model.training_rows_per_member[fold], len(seen) * 2)

    def test_tasks_save_and_reload_with_the_same_decision_rule(self) -> None:
        with TemporaryDirectory() as workspace:
            root = Path(workspace)
            checkpoint = root / "unet.pth"
            checkpoint.touch()
            splits = root / "splits"
            splits.mkdir()
            (splits / FULL_MANIFEST_NAME).write_text("training fixture")
            for name in (METADATA_FILE, GROUND_TRUTH_FILE, "clinical.png"):
                (root / name).write_bytes(b"training fixture")
            tasks: tuple[Task, ...] = ("padded_crop", "direct_11", "mel_vs_rest")
            for task in tasks:
                with self.subTest(task=task):
                    config = TrainingConfig(root, task, torch.device("cpu"), segmentation_model=checkpoint)
                    with patch("classifiers.train.freeze_splits", return_value=self.rows.rename_axis("lesion_id")):
                        data = prepare_data(config)
                    rows = data.rows
                    features = np.eye(len(MILK_DIAGNOSES))[[MILK_DIAGNOSES.index(label) for label in rows["diagnosis_code"]]]
                    model = fit_model(config, data, features)
                    reports, predictions = evaluate_model(config, data, features, model)
                    provenance: dict = {"encoder": {"sha256": WEIGHTS_SHA256}}
                    if task == "padded_crop":
                        provenance.update(
                            context_transforms={"padded_crop": {"margin_fraction_of_longest_side": 0.25, "minimum_margin_px": 12}},
                            empty_mask_policy="original_photo",
                        )
                    output = save_model(config, data, model, provenance, reports, predictions, root)
                    manifest = json.loads((output / "run_manifest.json").read_text())
                    self.assertEqual(manifest["run_id"], output.name)
                    self.assertEqual(manifest["encoder"]["sha256"], WEIGHTS_SHA256)
                    self.assertEqual(
                        {row["lesion_id"] for row in manifest["samples"] if row["role"] == "calibration"}, set(rows.index[data.calibration])
                    )
                    self.assertEqual(
                        {row["lesion_id"] for row in manifest["samples"] if row["role"] == "holdout"}, set(predictions["holdout"].index)
                    )
                    self.assertEqual(
                        {fold: len(lesions) for fold, lesions in manifest["fit_lesions_by_member"].items()},
                        {str(fold): count for fold, count in model.training_rows_per_member.items()},
                    )
                    self.assertEqual(
                        set(manifest["artifacts"]),
                        {"heads.joblib", "metrics.json", "calibration_predictions.csv", "holdout_predictions.csv"},
                    )
                    for filename, artifact in manifest["artifacts"].items():
                        self.assertEqual(artifact["sha256"], sha256((output / filename).read_bytes()).hexdigest())
                    sample_id = predictions["holdout"].index[-1]
                    sample = features[rows.index.get_loc(sample_id)]
                    photo = Image.new("RGB", (16, 16))
                    demo_results = []
                    with patch(
                        "classifiers.dermfm_zero.load_clinical_encoder", return_value=lambda _, encoded=sample: torch.tensor(encoded[None])
                    ):
                        reloaded = DermFMClassifier(output, root, config.device, expected_task=task)
                        result = reloaded.predict(photo)
                        if task == "padded_crop":
                            exported = root / "heads.pth"
                            export_heads(output, exported)
                            demo_results = [PaddedCropTorchModel(path, root, config.device).predict(photo) for path in (output, exported)]
                    self.assertEqual(result["research_prediction"], predictions["holdout"].at[sample_id, "prediction"])
                    score = result["melanoma_score"]
                    assert isinstance(score, float)
                    np.testing.assert_allclose(score, predictions["holdout"].at[sample_id, "score_MEL"], rtol=1e-6)
                    if task == "padded_crop":
                        self.assertEqual(result["melanoma_score_band"], melanoma_score_band(score, reloaded.cutoff))
                        for demo_result in demo_results:
                            self.assertEqual(demo_result["research_prediction"], result["research_prediction"])
                            self.assertEqual(demo_result["melanoma_score_band"], result["melanoma_score_band"])
                            demo_score = demo_result["melanoma_score"]
                            assert isinstance(demo_score, float)
                            np.testing.assert_allclose(demo_score, score, rtol=1e-6)
                    elif task == "direct_11":
                        self.assertNotIn("melanoma_score_band", result)
                        competing_scores = np.zeros(len(reloaded.labels))
                        competing_scores[reloaded.labels.index("MEL")] = 0.50
                        competing_scores[reloaded.labels.index("NV")] = 0.30
                        competing_scores[reloaded.labels.index("BCC")] = 0.20
                        with patch.object(reloaded, "score_photo", return_value=competing_scores):
                            self.assertEqual(reloaded.predict_other(photo), ("BCC", 0.20))
                    else:
                        self.assertEqual(set(rows["diagnosis_code"]), set(MILK_DIAGNOSES))
                        self.assertEqual(set(predictions["holdout"]["prediction"]), set(TASK_LABELS[task]))
                        self.assertEqual(reports["holdout"]["classification_report"]["NOT_MEL"]["support"], 100)
