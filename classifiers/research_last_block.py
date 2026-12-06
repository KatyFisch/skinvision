"""A one-pass binary pilot that updates only DermFM's final transformer block."""

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.pipeline import Pipeline
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits

from classifiers import dermfm_zero
from classifiers.augmentation import AUGMENTATION_SEED, ROTATIONS
from classifiers.encoders import load_rgb
from classifiers.train import FOLDS, TrainingConfig, TrainingData, member_training_mask

LEARNING_RATE = 1e-5
TRAINING_SEED = 42


class LastBlockPilot(nn.Module):
    def __init__(self, encoder: dermfm_zero.DermFMVisionTransformer, heads: list[Pipeline], device: torch.device) -> None:
        super().__init__()
        self.encoder = encoder
        self.last_blocks = nn.ModuleList(copy.deepcopy(encoder.blocks[-1]).float().requires_grad_(True) for _ in heads)
        self.heads = nn.ModuleList()
        for head in heads:
            scaler = head.named_steps["standardscaler"]
            regression = head.named_steps["logisticregression"]
            weight = regression.coef_[0] / scaler.scale_
            bias = regression.intercept_[0] - weight @ scaler.mean_
            linear = nn.Linear(len(weight), 1, device=device)
            with torch.no_grad():
                linear.weight.copy_(torch.as_tensor(weight, device=device, dtype=torch.float32).unsqueeze(0))
                linear.bias.fill_(float(bias))
            self.heads.append(linear.requires_grad_(False))
        self.encoder.norm.float()
        self.encoder.fc_norm.float()

    @torch.no_grad()
    def frozen_tokens(self, images: torch.Tensor) -> torch.Tensor:
        x = self.encoder.patch_embed(images)
        x = self.encoder._pos_embed(x)
        x = self.encoder.norm_pre(self.encoder.patch_drop(x))
        for block in self.encoder.blocks[:-1]:
            x = block(x)
        return x

    def member_logits(self, index: int, tokens: torch.Tensor) -> torch.Tensor:
        x = self.last_blocks[index](tokens.float())
        x = self.encoder.forward_head(self.encoder.norm(x), pre_logits=True)
        return self.heads[index](x).squeeze(-1)

    @torch.inference_mode()
    def scores(self, images: torch.Tensor) -> torch.Tensor:
        tokens = self.frozen_tokens(images)
        return torch.stack([self.member_logits(index, tokens).sigmoid() for index in range(len(self.heads))]).mean(dim=0)


def picture_batch(rows: pd.DataFrame, config: TrainingConfig, angles: np.ndarray | None = None) -> torch.Tensor:
    preprocess = dermfm_zero.clinical_preprocess()
    views = []
    for index, (path, checksum) in enumerate(rows[["clinical_path", "clinical_sha256"]].itertuples(index=False, name=None)):
        photo = load_rgb(config.data_dir / path, expected_sha256=checksum)
        if angles is not None and (angle := int(angles[index])) > 0:
            photo = photo.transpose(ROTATIONS[angle - 1])
        views.append(preprocess(photo))
    return torch.stack(views).to(device=config.device, dtype=dermfm_zero.clinical_dtype(config.device))


def fit_last_block(config: TrainingConfig, data: TrainingData, heads: list[Pipeline]) -> LastBlockPilot:
    """Train in one shared image pass, with a separate final block for each fold."""
    torch.manual_seed(TRAINING_SEED)
    encoder = dermfm_zero.load_clinical_encoder(config.data_dir, config.device)
    model = LastBlockPilot(encoder, heads, config.device)
    optimizers = [torch.optim.AdamW(block.parameters(), lr=LEARNING_RATE, weight_decay=0.01) for block in model.last_blocks]
    development = data.rows["split"].eq("train") & ~data.calibration
    rows = data.rows.loc[development]
    member_masks = [member_training_mask(data, fold).loc[rows.index].to_numpy(dtype=bool) for fold in FOLDS]
    targets = torch.tensor(rows["diagnosis_code"].eq("MEL").to_numpy(), device=config.device, dtype=torch.float32)

    # Match the saved baseline's quarter-turn assignment without stacking mixed image shapes.
    assigned = np.random.default_rng(AUGMENTATION_SEED).permutation(len(rows)) % len(ROTATIONS) + 1
    angles = np.concatenate((np.zeros(len(rows), dtype=int), assigned))
    indices = np.tile(np.arange(len(rows)), 2)
    rng = np.random.default_rng(TRAINING_SEED)
    batches = []
    for parity in (0, 1):
        order = rng.permutation(np.flatnonzero(angles % 2 == parity))
        batches.extend(order[start : start + config.batch_size] for start in range(0, len(order), config.batch_size))
    rng.shuffle(batches)

    seen = np.zeros(len(member_masks), dtype=int)
    for batch_number, batch in enumerate(batches, start=1):
        ids = indices[batch]
        tokens = model.frozen_tokens(picture_batch(rows.iloc[ids], config, angles[batch]))
        for index, (mask, optimizer) in enumerate(zip(member_masks, optimizers, strict=True)):
            positions = np.flatnonzero(mask[ids])
            if not len(positions):
                continue
            selected = torch.as_tensor(positions, device=config.device)
            y = targets[torch.as_tensor(ids[positions], device=config.device)]
            optimizer.zero_grad(set_to_none=True)
            logits = model.member_logits(index, tokens.index_select(0, selected))
            loss = binary_cross_entropy_with_logits(logits, y, reduction="sum") / config.batch_size
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.last_blocks[index].parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            seen[index] += len(positions)
        if batch_number == 1 or batch_number % 25 == 0 or batch_number == len(batches):
            print(f"Fine-tuned shared batch {batch_number}/{len(batches)}", flush=True)

    if not np.array_equal(seen, [2 * int(mask.sum()) for mask in member_masks]):
        raise RuntimeError("Fine-tuning views differ from the planned group-fold training inputs")
    print(f"Training views per head: {seen.tolist()}", flush=True)
    return model.eval()


def score_last_block(model: LastBlockPilot, config: TrainingConfig, rows: pd.DataFrame, label: str) -> np.ndarray:
    batches = []
    for start in range(0, len(rows), config.batch_size):
        batch = rows.iloc[start : start + config.batch_size]
        batches.append(model.scores(picture_batch(batch, config)).cpu().numpy())
        if start == 0 or (start // config.batch_size + 1) % 25 == 0 or start + config.batch_size >= len(rows):
            print(f"{label}: scored {min(start + config.batch_size, len(rows))}/{len(rows)}", flush=True)
    return np.concatenate(batches)


def save_last_blocks(model: LastBlockPilot, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"last_blocks": model.last_blocks.state_dict(), "heads": model.heads.state_dict()}, path)
