"""Tune the terrain CNN on a fixed validation partition with resumable Optuna trials."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import optuna
import torch
from optuna.trial import TrialState
from sqlalchemy.pool import NullPool

from .data import load_manifest
from .train import HERE, nonnegative_float, positive, save_json, train

SEARCH_VERSION = 1


def study_contract(args):
    return {"search_version": SEARCH_VERSION,
            "implementation_sha256": {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
                                      for name in ("model.py", "data.py", "train.py", "tune.py")},
            "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
            "data_root": str(args.data_root.resolve()),
            "objective": "minimum validation weighted cross entropy over epochs",
            "direction": "minimize", "epochs": args.epochs, "patience": args.patience,
            "min_delta": args.min_delta,
            "image_size": args.image_size, "seed": args.seed, "device": args.device,
            "threads": args.threads, "max_batches": args.max_batches,
            "widths": args.widths, "batch_sizes": args.batch_sizes,
            "learning_rate": [args.lr_min, args.lr_max],
            "weight_decay": [args.decay_min, args.decay_max],
            "torch_version": str(torch.__version__), "optuna_version": optuna.__version__}


def export_best(study, study_dir: Path, export_dir: Path):
    """Publish a completed full-data winner; preserve unrelated existing artifacts."""
    winner = study.best_trial
    source = study_dir / "trials" / f"trial_{winner.number:05d}"
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    if config["smoke_test"]:
        print("Limited-batch study: best model export skipped.", flush=True)
        return
    export_dir.mkdir(parents=True, exist_ok=True)
    provenance_path = export_dir / "selection.json"
    owner = {"study_name": study.study_name, "study_dir": str(study_dir.resolve())}
    filenames = ("best.pt", "config.json", "manifest.json", "history.json")
    if provenance_path.exists():
        previous = json.loads(provenance_path.read_text(encoding="utf-8"))
        if any(previous.get(key) != value for key, value in owner.items()):
            raise ValueError("Export directory belongs to another study; choose a different --export-dir")
    elif any((export_dir / filename).exists() for filename in filenames):
        raise ValueError("Export directory contains an existing model without selection metadata; choose another --export-dir")
    with (source / "best.pt").open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    selection = {**owner, "trial": winner.number, "params": winner.params,
                 "validation_loss": winner.value, "epoch": winner.user_attrs["best_epoch"],
                 "checkpoint_sha256": checksum, "manifest_sha256": config["manifest_sha256"],
                 "objective": "minimize validation weighted cross entropy", "test_evaluated": False}
    # Stage complete copies before replacing the previous exports.
    with tempfile.TemporaryDirectory(prefix="export-", dir=export_dir) as temporary:
        staged = Path(temporary)
        for filename in filenames:
            shutil.copy2(source / filename, staged / filename)
        save_json(staged / "selection.json", selection)
        for filename in (*filenames, "selection.json"):
            (staged / filename).replace(export_dir / filename)
    print(f"Exported trial {winner.number} to {export_dir}", flush=True)


def run_study(args):
    load_manifest(args.manifest)
    torch.set_num_threads(args.threads)
    args.study_dir = args.study_dir.resolve()
    args.study_dir.mkdir(parents=True, exist_ok=True)
    contract = study_contract(args)
    storage_url = "sqlite:///" + (args.study_dir / "study.db").as_posix()
    # Release SQLite file handles between calls, including on Windows.
    storage = optuna.storages.RDBStorage(storage_url, engine_kwargs={"poolclass": NullPool})
    study = optuna.create_study(
        study_name="terrain-cnn", storage=storage, load_if_exists=True, direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=args.seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=3),
    )
    previous = study.user_attrs.get("contract")
    if previous is None:
        if study.trials:
            raise ValueError("Existing study has no experiment contract; choose a new --study-dir")
        study.set_user_attr("contract", contract)
    elif previous != contract:
        raise ValueError("Study settings or manifest changed; resume with identical settings or use a new --study-dir")

    def objective(trial):
        # A trial-specific sampler seed avoids replaying startup draws on resume.
        study.sampler = optuna.samplers.TPESampler(seed=args.seed + trial.number)
        training_args = argparse.Namespace(
            command="train", data_root=args.data_root, manifest=args.manifest,
            run_dir=args.study_dir / "trials" / f"trial_{trial.number:05d}",
            epochs=args.epochs, patience=args.patience, min_delta=args.min_delta, image_size=args.image_size,
            width=trial.suggest_categorical("width", args.widths),
            batch_size=trial.suggest_categorical("batch_size", args.batch_sizes),
            learning_rate=trial.suggest_float("learning_rate", args.lr_min, args.lr_max, log=True),
            weight_decay=trial.suggest_float("weight_decay", args.decay_min, args.decay_max, log=True),
            seed=args.seed, device=args.device, threads=args.threads, max_batches=args.max_batches,
        )

        def report(epoch, validation):
            value = validation["loss"]
            if value is None or not np.isfinite(value):
                raise ValueError("Trial produced an invalid validation loss")
            trial.report(value, step=epoch)
            if trial.should_prune():
                raise optuna.TrialPruned(f"Pruned at epoch {epoch}")

        result = train(training_args, epoch_callback=report)
        trial.set_user_attr("best_epoch", result["best_epoch"])
        return result["best_val_loss"]

    def publish(study, trial):
        if trial.state == TrialState.COMPLETE and study.best_trial.number == trial.number:
            export_best(study, args.study_dir, args.export_dir)

    study.optimize(objective, n_trials=args.n_trials, n_jobs=1, callbacks=[publish], gc_after_trial=True)
    complete = [trial for trial in study.trials if trial.state == TrialState.COMPLETE]
    summary = {"study_name": study.study_name, "contract": contract,
               "trials": [{"number": trial.number, "state": trial.state.name,
                           "value": trial.value, "params": trial.params} for trial in study.trials],
               "best_trial": study.best_trial.number if complete else None,
               "best_value": study.best_value if complete else None,
               "best_params": study.best_params if complete else None}
    save_json(args.study_dir / "summary.json", summary)
    # Restore an export that was removed between resumptions, even if no new trial won.
    if complete:
        export_best(study, args.study_dir, args.export_dir)
        print(f"Best completed trial: {study.best_trial.number}; validation loss: {study.best_value:.6f}", flush=True)
    return study


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=HERE / "data/data")
    parser.add_argument("--manifest", type=Path, default=HERE / "data/manifest.json")
    parser.add_argument("--study-dir", type=Path, default=HERE / "runs/optuna")
    parser.add_argument("--export-dir", type=Path, default=HERE.parent / "best_model")
    parser.add_argument("--n-trials", type=positive, default=20, help="Additional trials on each invocation")
    parser.add_argument("--epochs", type=positive, default=50)
    parser.add_argument("--patience", type=positive, default=5)
    parser.add_argument("--min-delta", type=nonnegative_float, default=1e-4,
                        help="Minimum absolute validation loss decrease to reset early stopping")
    parser.add_argument("--image-size", type=positive, default=224)
    parser.add_argument("--widths", type=positive, nargs="+", default=[8, 16, 32])
    parser.add_argument("--batch-sizes", type=positive, nargs="+", default=[4, 8, 16])
    parser.add_argument("--lr-min", type=float, default=1e-5)
    parser.add_argument("--lr-max", type=float, default=3e-3)
    parser.add_argument("--decay-min", type=float, default=1e-6)
    parser.add_argument("--decay-max", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=positive, default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--max-batches", type=positive, help="Execution check only; disables model export")
    args = parser.parse_args(argv)
    if args.image_size < 8 or any(width < 4 or width % 4 for width in args.widths):
        parser.error("image size must be at least 8; widths must be positive multiples of 4")
    for low, high in ((args.lr_min, args.lr_max), (args.decay_min, args.decay_max)):
        if not np.isfinite([low, high]).all() or not 0 < low <= high:
            parser.error("Search ranges must be finite and satisfy 0 < minimum <= maximum")
    return args


if __name__ == "__main__":
    run_study(parse_args())
