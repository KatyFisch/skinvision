"""Reproducible, training-only photo variants for the augmentation experiment."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from classifiers import dermfm_zero

if TYPE_CHECKING:
    from classifiers.train import TrainingConfig, TrainingData

AUGMENTATION_SEED = 42
AUGMENTATION_VERSION = "1"
MIRROR_SEED = 43
MIRROR_FRACTION = 0.5
ROTATIONS = (Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270)
ROTATION_VIEW_WEIGHT = 0.5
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


def encode_development_variants(config: TrainingConfig, data: TrainingData, *, include_lighting: bool = True) -> dict[str, pd.DataFrame]:
    """Encode one variant per selected recipe on non-calibration development photos."""
    development = data.rows.loc[data.rows["split"].eq("train") & ~data.calibration]
    generator = np.random.default_rng(AUGMENTATION_SEED)
    mirrored = np.random.default_rng(MIRROR_SEED).permutation(len(development)) < int(len(development) * MIRROR_FRACTION)
    recipes = [("Rotations", rotation_variants())]
    if include_lighting:
        recipes.append(("Lighting", lighting_variants()))

    def encode(batch: pd.DataFrame, name: str, transform: Callable[[Image.Image], Image.Image]) -> np.ndarray:
        print(f"{name}: {len(batch)} development photos", flush=True)
        features, _, cached = dermfm_zero.encode_clinical(
            batch,
            config.data_dir,
            config.device,
            config.batch_size,
            prepare_photo=transform,
            image_settings={"augmentation": name, "augmentation_version": AUGMENTATION_VERSION},
        )
        if features.ndim != 2 or len(features) != len(batch) or not np.isfinite(features).all():
            raise ValueError(f"Invalid embeddings for {name}")
        print(f"Embeddings cached: {'yes' if cached else 'newly encoded'}", flush=True)
        return features

    encoded = {}
    for family, variants in recipes:
        assignments = generator.permutation(len(development)) % len(variants)
        parts = []
        for index, (name, transform) in enumerate(variants):
            assigned = assignments == index
            batch = development.iloc[assigned]
            if batch.empty:
                continue
            features = encode(batch, name, transform)
            selected = mirrored[assigned]
            if config.mirror_rotated_photos and family == "Rotations" and selected.any():
                features = features.copy()
                features[selected] = encode(
                    batch.iloc[selected], f"{name},horizontal_mirror", lambda image, transform=transform: ImageOps.mirror(transform(image))
                )
            parts.append(pd.DataFrame(features, index=batch.index))
        encoded[family] = pd.concat(parts, verify_integrity=True).loc[development.index]
    return encoded
