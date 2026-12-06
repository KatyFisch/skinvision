"""Reproducible, training-only photo variants for the augmentation experiment."""

from collections.abc import Callable

import numpy as np
import pandas as pd
from PIL import Image

from classifiers import dermfm_zero
from classifiers.train import TrainingConfig, TrainingData

AUGMENTATION_SEED = 42
ROTATIONS = (Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270)
EXPOSURES = (0.90, 1.10)
WHITE_BALANCES = (-0.04, 0.04)


def rotation_variants() -> list[tuple[str, Callable[[Image.Image], Image.Image]]]:
    return [(turn.name, lambda image, turn=turn: image.transpose(turn)) for turn in ROTATIONS]


def lighting_variant(exposure: float, warmth: float) -> Callable[[Image.Image], Image.Image]:
    gains = (exposure * (1 + warmth), exposure, exposure * (1 - warmth))
    lookup = [max(0, min(255, round(value * gain))) for gain in gains for value in range(256)]
    return lambda image: image.point(lookup)


def lighting_variants() -> list[tuple[str, Callable[[Image.Image], Image.Image]]]:
    return [
        (f"exposure={exposure:.2f},warmth={warmth:+.2f}", lighting_variant(exposure, warmth))
        for exposure in EXPOSURES
        for warmth in WHITE_BALANCES
    ]


def encode_development_variants(config: TrainingConfig, data: TrainingData) -> dict[str, pd.DataFrame]:
    """Encode one orientation and one lighting variant per non-calibration development photo."""
    development = data.rows.loc[data.rows["split"].eq("train") & ~data.calibration]
    generator = np.random.default_rng(AUGMENTATION_SEED)
    encoded = {}
    for family, variants in (("Rotations", rotation_variants()), ("Lighting", lighting_variants())):
        assignments = generator.permutation(len(development)) % len(variants)
        parts = []
        for index, (name, transform) in enumerate(variants):
            batch = development.iloc[assignments == index]
            if batch.empty:
                continue
            print(f"{family}, {name}: {len(batch)} development photos", flush=True)
            features, _, cached = dermfm_zero.encode_clinical(
                batch,
                config.data_dir,
                config.device,
                config.batch_size,
                prepare_photo=transform,
                image_settings={"augmentation": name, "augmentation_version": "1"},
            )
            if features.ndim != 2 or len(features) != len(batch) or not np.isfinite(features).all():
                raise ValueError(f"Invalid embeddings for {name}")
            print(f"Embeddings cached: {'yes' if cached else 'newly encoded'}", flush=True)
            parts.append(pd.DataFrame(features, index=batch.index))
        encoded[family] = pd.concat(parts, verify_integrity=True).loc[development.index]
    return encoded
