"""Hyperparameter search for the lesion segmentation model.

Stage 1, explore: Optuna tries `--trials` configs. Its TPE sampler picks each
new config based on the results so far, and its median pruner stops a run
early when its validation loss is worse than the median of earlier runs at the
same epoch. The study is stored in a SQLite file, so an interrupted search
continues where it stopped when you start the same command again.

Stage 2, confirm: the `--top` best configs of stage 1 are trained again with
each of the `--seeds`. The best of many trials is partly best by luck (the
winner's curse); the mean over new seeds is a fairer comparison. The config
with the lowest mean validation loss wins. Its run with the median validation
loss gives the seed, and the result is saved to models/segmentation/best_config.json,
which the notebook trains again. The test set is not used in either stage.

Usage (from the project folder):
    uv run python -m skinvision.segmentation.tune              # both stages
    uv run python -m skinvision.segmentation.tune --stage confirm
    uv run python -m skinvision.segmentation.tune --smoke      # a few minutes, checks that everything runs

Every training run writes its own folder under data/experiments/segmentation/<study>/.
"""

import argparse
import dataclasses
import json
import shutil
from datetime import datetime
from pathlib import Path

import optuna
import pandas as pd
import torch

from skinvision.segmentation.config import BEST_CONFIG_PATH, EXPERIMENTS_DIR, MODELS_DIR, TrainConfig, load_config, save_config
from skinvision.segmentation.train import train

# The config tuned by hand before the search; tried first, as a reference point
BASELINE = TrainConfig()


def suggest_config(trial: optuna.Trial, epochs: int) -> TrainConfig:
    """The search space: one config per trial. Settings not listed keep their defaults.

    The architecture stays Unet: UnetPlusPlus trains about 3.5 times slower and
    does not fit on a 12 GB GPU with batch size 16. Image size stays fixed too:
    larger images would make every run more than twice as long.
    """
    attention = trial.suggest_categorical("decoder_attention", ["none", "scse"])
    return TrainConfig(
        encoder=trial.suggest_categorical("encoder", ["resnet34", "resnet50", "efficientnet-b3"]),
        decoder_attention=None if attention == "none" else attention,
        batch_size=trial.suggest_categorical("batch_size", [8, 16]),
        learning_rate=trial.suggest_float("learning_rate", 3e-5, 1e-3, log=True),
        weight_decay=trial.suggest_float("weight_decay", 1e-4, 1e-1, log=True),
        freeze_encoder_epochs=trial.suggest_categorical("freeze_encoder_epochs", [0, 3]),
        lr_factor=trial.suggest_categorical("lr_factor", [0.5, 1.0]),  # 1.0 = constant learning rate
        epochs=epochs,
    )


def baseline_params() -> dict:
    """BASELINE as Optuna parameters, to enqueue it as the first trial."""
    return {
        "decoder_attention": BASELINE.decoder_attention or "none",
        "encoder": BASELINE.encoder,
        "batch_size": BASELINE.batch_size,
        "learning_rate": BASELINE.learning_rate,
        "weight_decay": BASELINE.weight_decay,
        "freeze_encoder_epochs": BASELINE.freeze_encoder_epochs,
        "lr_factor": BASELINE.lr_factor,
    }


def open_study(study_dir: Path, study_name: str, smoke: bool) -> optuna.Study:
    study_dir.mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{(study_dir / 'optuna.db').as_posix()}"
    # Prune only after a few complete trials and a few epochs: early epochs say little
    pruner = optuna.pruners.MedianPruner(n_startup_trials=1 if smoke else 5, n_warmup_steps=1 if smoke else 8)
    sampler = optuna.samplers.TPESampler(seed=0, multivariate=True, n_startup_trials=2 if smoke else 10)
    return optuna.create_study(
        storage=storage, study_name=study_name, direction="minimize", sampler=sampler, pruner=pruner, load_if_exists=True
    )


def explore(study: optuna.Study, study_dir: Path, n_trials: int, epochs: int, max_images: int | None, timeout_hours: float | None):
    """Stage 1: run trials until the study has `n_trials` finished trials."""
    # A run that was interrupted (Ctrl+C, crash, power) stays "running" in the database
    for trial in study.get_trials(deepcopy=False, states=[optuna.trial.TrialState.RUNNING]):
        study._storage.set_trial_state_values(trial._trial_id, optuna.trial.TrialState.FAIL)
        print(f"Trial {trial.number} was interrupted earlier; marked as failed.")

    if not study.trials:
        study.enqueue_trial(baseline_params())

    finished = study.get_trials(deepcopy=False, states=[optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED])

    remaining = n_trials - len(finished)
    if remaining <= 0:
        print(f"Stage 1: the study already has {len(finished)} finished trials.")
        return
    print(f"Stage 1: {len(finished)} trials finished, running {remaining} more.")

    def objective(trial: optuna.Trial) -> float:
        config = suggest_config(trial, epochs)
        print(f"\n=== Trial {trial.number}: {trial.params}", flush=True)
        best_so_far = float("inf")

        def report(epoch: int, val_loss: float):
            nonlocal best_so_far
            best_so_far = min(best_so_far, val_loss)
            # Report the best validation loss so far: that is what the trial returns in the end
            trial.report(best_so_far, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned(f"pruned after epoch {epoch}")

        try:
            result = train(config, study_dir / f"trial-{trial.number:03d}", save_checkpoint=False, on_epoch=report, max_images=max_images)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            raise
        best = result.history.loc[result.history["epoch"] == result.best_epoch].iloc[0]
        trial.set_user_attr("best_epoch", result.best_epoch)
        trial.set_user_attr("val_iou", float(best["val_iou"]))
        trial.set_user_attr("val_dice", float(best["val_dice"]))
        return result.best_val_loss

    study.optimize(
        objective,
        n_trials=remaining,
        timeout=None if timeout_hours is None else timeout_hours * 3600,
        catch=(torch.OutOfMemoryError,),  # a config that does not fit on the GPU fails; the search goes on
        gc_after_trial=True,
    )


def top_trials(study: optuna.Study, top: int) -> list[optuna.trial.FrozenTrial]:
    """The `top` complete trials with the lowest validation loss, without duplicate configs."""
    complete = sorted(study.get_trials(states=[optuna.trial.TrialState.COMPLETE]), key=lambda t: t.value)
    chosen, seen = [], set()
    for trial in complete:
        key = json.dumps(trial.params, sort_keys=True)
        if key not in seen:
            seen.add(key)
            chosen.append(trial)
    return chosen[:top]


def confirm(
    study: optuna.Study, study_dir: Path, top: int, seeds: list[int], max_images: int | None, best_config_path: Path
) -> pd.DataFrame:
    """Stage 2: retrain the best configs with new seeds and save the winner."""
    candidates = top_trials(study, top)
    if not candidates:
        raise SystemExit("Stage 2 needs at least one complete trial from stage 1.")

    rows = []
    for rank, trial in enumerate(candidates, start=1):
        base = load_config(study_dir / f"trial-{trial.number:03d}" / "config.json")
        for seed in seeds:
            # Named by trial and seed, not rank: if the ranking changes, finished runs are still found
            run_dir = study_dir / "confirm" / f"trial{trial.number:03d}-seed{seed}"
            metrics_path = run_dir / "metrics.json"
            if not metrics_path.exists():  # finished runs are kept, so an interrupted stage 2 resumes
                print(f"\n=== Stage 2: rank {rank} (trial {trial.number}), seed {seed}", flush=True)
                train(dataclasses.replace(base, random_seed=seed), run_dir, save_checkpoint=False, max_images=max_images)
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            rows.append(dict(rank=rank, trial=trial.number, stage1_val_loss=trial.value, seed=seed, run=run_dir.name, **metrics))

    runs = pd.DataFrame(rows)
    runs.to_csv(study_dir / "confirmation.csv", index=False)

    summary = runs.groupby(["rank", "trial"])["best_val_loss"].agg(["mean", "std"]).reset_index().sort_values("mean")
    print("\nStage 2, validation loss over seeds:\n" + summary.to_string(index=False))

    # Winner: lowest mean. Its run with the median validation loss is the one the notebook reproduces
    winner_trial = int(summary.iloc[0]["trial"])
    winner_runs = runs[runs["trial"] == winner_trial].sort_values("best_val_loss").reset_index(drop=True)
    median_run = winner_runs.iloc[(len(winner_runs) - 1) // 2]

    config = load_config(study_dir / "confirm" / median_run["run"] / "config.json")
    save_config(
        config,
        best_config_path,
        study=study.study_name,
        stage1_trial=winner_trial,
        stage1_val_loss=float(median_run["stage1_val_loss"]),
        seeds=seeds,
        mean_val_loss=float(winner_runs["best_val_loss"].mean()),
        std_val_loss=float(winner_runs["best_val_loss"].std()) if len(winner_runs) > 1 else None,
        expected_val_loss=float(median_run["best_val_loss"]),
        expected_best_epoch=int(median_run["best_epoch"]),
        run=f"{study_dir.name}/confirm/{median_run['run']}",
        max_images=max_images,  # not None only in smoke runs: then the notebook's result differs
        created=datetime.now().isoformat(timespec="seconds"),
    )
    print(f"\nWinner: trial {winner_trial}, seed {config.random_seed}. Saved to {best_config_path}")
    return runs


def export_trials(study: optuna.Study, study_dir: Path, copy_to: Path | None):
    """Save one row per trial (parameters, state, validation loss) as CSV."""
    trials = study.trials_dataframe(attrs=("number", "state", "value", "params", "user_attrs", "duration"))
    trials.to_csv(study_dir / "trials.csv", index=False)
    if copy_to is not None:
        copy_to.mkdir(parents=True, exist_ok=True)
        shutil.copy(study_dir / "trials.csv", copy_to / "tuning_trials.csv")
        if (study_dir / "confirmation.csv").exists():
            shutil.copy(study_dir / "confirmation.csv", copy_to / "tuning_confirmation.csv")


def check_gpu_memory(allow_busy: bool, required_gb: float = 9.0):
    """Stop if other programs (e.g. a Jupyter kernel) hold too much GPU memory.

    On Windows a GPU that runs out of memory does not fail: it moves data to
    system RAM, and training becomes 20 to 100 times slower. The largest
    configs in the search space need about 8 GB.
    """
    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU found; the search would take weeks on the CPU.")
    free_gb = torch.cuda.mem_get_info()[0] / 2**30
    if free_gb < required_gb and not allow_busy:
        raise SystemExit(
            f"Only {free_gb:.1f} GB of GPU memory are free; the search needs about {required_gb:.0f} GB. "
            "Shut down Jupyter kernels and other GPU programs, or pass --allow-busy-gpu."
        )
    # Above this share of the GPU's memory, a run fails with an out-of-memory error instead of slowing down
    torch.cuda.set_per_process_memory_fraction(0.92)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=["explore", "confirm", "all"], default="all")
    parser.add_argument("--study", default="search-v1", help="study name; also the folder under data/experiments/segmentation/")
    parser.add_argument("--trials", type=int, default=40, help="stage 1: total number of finished trials")
    parser.add_argument("--timeout-hours", type=float, default=None, help="stage 1: start no new trial after this time")
    parser.add_argument("--top", type=int, default=3, help="stage 2: number of configs to confirm")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3], help="stage 2: seeds per config")
    parser.add_argument("--smoke", action="store_true", help="tiny run (few images and epochs) that only checks the code")
    parser.add_argument("--allow-busy-gpu", action="store_true", help="start even if other programs use much GPU memory")
    args = parser.parse_args()

    epochs, max_images = TrainConfig().epochs, None
    best_config_path, copy_to = BEST_CONFIG_PATH, MODELS_DIR
    if args.smoke:
        # Everything small; results go to the smoke study's folder, never to models/
        args.study, args.trials, args.top, args.seeds = "smoke", 4, 2, [1, 2]
        epochs, max_images = 3, 16
        copy_to = None

    study_dir = EXPERIMENTS_DIR / args.study
    if args.smoke:
        best_config_path = study_dir / "best_config.json"

    check_gpu_memory(args.allow_busy_gpu)

    optuna.logging.set_verbosity(optuna.logging.INFO)
    study = open_study(study_dir, args.study, args.smoke)

    if args.stage in ("explore", "all"):
        explore(study, study_dir, args.trials, epochs, max_images, args.timeout_hours)
        export_trials(study, study_dir, copy_to)
    if args.stage in ("confirm", "all"):
        confirm(study, study_dir, args.top, args.seeds, max_images, best_config_path)
        export_trials(study, study_dir, copy_to)


if __name__ == "__main__":
    main()
