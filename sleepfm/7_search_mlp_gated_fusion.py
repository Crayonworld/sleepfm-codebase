import argparse
import copy
import importlib
import itertools
import json
import random
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

PACKAGE_DIR = Path(__file__).resolve().parent
if str(PACKAGE_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGE_DIR))

fusion_train = importlib.import_module("5_train_fusion_head")


SEARCH_NAME = "mlp_gated_macro_f1_search"
DEFAULT_SELECTION_METRIC = "valid_macro_f1"
DEFAULT_MONITOR_SPLIT = "valid"
DEFAULT_BEST_CHECKPOINT_NAME = "mlp_fusion_head_search_best.pt"

BASELINE_PARAMS = {
    "projection_dim": 256,
    "hidden_dim": 128,
    "gate_mlp_layers": 2,
    "gate_hidden_dim": 64,
    "dropout": 0.2,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "batch_size": 128,
}

SEARCH_SPACE = {
    "projection_dim": [128, 256, 384, 512],
    "hidden_dim": [64, 128, 256],
    "gate_mlp_layers": [1, 2, 3, 4],
    "gate_hidden_dim": [32, 64, 128, 256],
    "dropout": [0.0, 0.1, 0.2, 0.3, 0.4],
    "lr": [3e-4, 1e-3, 3e-3],
    "weight_decay": [0.0, 1e-5, 1e-4, 1e-3],
    "batch_size": [64, 128, 256],
}


def parse_seed_list(value):
    if isinstance(value, (list, tuple)):
        return [int(item) for item in value]
    return [int(item.strip()) for item in str(value).split(",") if item.strip()]


def all_search_configs():
    keys = list(SEARCH_SPACE.keys())
    for values in itertools.product(*(SEARCH_SPACE[key] for key in keys)):
        yield dict(zip(keys, values))


def sample_initial_configs(num_trials, search_seed):
    if num_trials <= 0:
        raise ValueError("num_trials must be positive.")

    baseline = dict(BASELINE_PARAMS)
    configs = [config for config in all_search_configs() if config != baseline]
    rng = random.Random(search_seed)
    rng.shuffle(configs)
    selected = [baseline] + configs[: max(num_trials - 1, 0)]
    return [
        {
            "config_id": f"config_{idx:03d}",
            "params": params,
        }
        for idx, params in enumerate(selected)
    ]


def model_args_from_params(params, input_dim):
    return SimpleNamespace(
        fusion_type="mlp_gated",
        input_dim=input_dim,
        projection_dim=params["projection_dim"],
        hidden_dim=params["hidden_dim"],
        gate_hidden_dim=params["gate_hidden_dim"],
        gate_mlp_layers=params["gate_mlp_layers"],
        dropout=params["dropout"],
        num_heads=4,
        num_transformer_layers=1,
        transformer_ff_dim=512,
    )


def metric_row(report, prefix):
    row = {
        f"{prefix}_accuracy": float(report["accuracy"]),
        f"{prefix}_macro_f1": float(report["macro avg"]["f1-score"]),
        f"{prefix}_weighted_f1": float(report["weighted avg"]["f1-score"]),
        f"{prefix}_macro_auroc": float(report["macro avg"]["auroc"]),
        f"{prefix}_macro_auprc": float(report["macro avg"]["auprc"]),
    }
    focus = report.get("Apnea_Hypopnea", {})
    if focus:
        row.update(
            {
                f"{prefix}_apnea_precision": float(focus["precision"]),
                f"{prefix}_apnea_recall": float(focus["recall"]),
                f"{prefix}_apnea_f1": float(focus["f1-score"]),
                f"{prefix}_apnea_auroc": float(focus["auroc"]),
                f"{prefix}_apnea_auprc": float(focus["auprc"]),
            }
        )
    return row


def run_trial(
    config_id,
    trial_id,
    phase,
    params,
    seed,
    datasets,
    class_labels,
    labels_dict,
    device,
    input_dim,
    epochs,
    patience,
    checkpoint_dir,
    monitor_split,
):
    fusion_train.set_seed(seed)
    num_classes = len(class_labels)

    train_loader = DataLoader(datasets["train"], batch_size=params["batch_size"], shuffle=True)
    valid_loader = DataLoader(datasets["valid"], batch_size=params["batch_size"], shuffle=False)
    test_loader = DataLoader(datasets["test"], batch_size=params["batch_size"], shuffle=False)
    monitor_loader = {"valid": valid_loader, "test": test_loader}[monitor_split]

    model_args = model_args_from_params(params, input_dim)
    model = fusion_train.build_model(model_args, num_classes).to(device)
    class_weights = fusion_train.class_weights_from_labels(datasets["train"].y, num_classes).to(device)
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=params["lr"],
        weight_decay=params["weight_decay"],
    )

    best_score = -float("inf")
    best_epoch = -1
    best_state_dict = None
    no_improve = 0

    for epoch in range(epochs):
        train_loss = fusion_train.train_one_epoch(model, train_loader, criterion, optimizer, device)
        _, _, _, monitor_report = fusion_train.evaluate(model, monitor_loader, device, class_labels)
        monitor_macro_f1 = float(monitor_report["macro avg"]["f1-score"])
        print(
            f"{trial_id} phase={phase} seed={seed} epoch={epoch + 1}/{epochs} "
            f"train_loss={train_loss:.6f} {monitor_split}_macro_f1={monitor_macro_f1:.6f}"
        )

        if monitor_macro_f1 > best_score:
            best_score = monitor_macro_f1
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"{trial_id} early stopping at epoch {epoch + 1}; best_epoch={best_epoch + 1}")
                break

    if best_state_dict is None:
        raise RuntimeError(f"{trial_id} finished without a best state.")

    model.load_state_dict(best_state_dict)
    _, _, _, best_valid_report = fusion_train.evaluate(model, valid_loader, device, class_labels)
    _, _, _, test_report = fusion_train.evaluate(model, test_loader, device, class_labels)
    report_by_split = {"valid": best_valid_report, "test": test_report}
    monitor_macro_f1 = float(report_by_split[monitor_split]["macro avg"]["f1-score"])

    checkpoint = {
        "fusion_type": "mlp_gated",
        "model_state_dict": best_state_dict,
        "epoch": best_epoch,
        "monitor_split": monitor_split,
        "monitor_macro_f1": monitor_macro_f1,
        "valid_macro_f1": float(best_valid_report["macro avg"]["f1-score"]),
        "test_macro_f1": float(test_report["macro avg"]["f1-score"]),
        "input_dim": input_dim,
        "projection_dim": params["projection_dim"],
        "hidden_dim": params["hidden_dim"],
        "gate_hidden_dim": params["gate_hidden_dim"],
        "gate_mlp_layers": params["gate_mlp_layers"],
        "num_classes": num_classes,
        "dropout": params["dropout"],
        "modality_names": tuple(fusion_train.MODALITY_TYPES),
        "class_labels": class_labels,
        "labels_dict": labels_dict,
        "search_trial_id": trial_id,
        "search_config_id": config_id,
        "seed": seed,
        "params": dict(params),
    }
    checkpoint_path = checkpoint_dir / f"{trial_id}.pt"
    torch.save(checkpoint, checkpoint_path)

    row = {
        "trial_id": trial_id,
        "phase": phase,
        "config_id": config_id,
        "seed": seed,
        "best_epoch": best_epoch + 1,
        "monitor_split": monitor_split,
        "monitor_macro_f1": monitor_macro_f1,
        "_checkpoint_path": str(checkpoint_path),
    }
    row.update(params)
    row.update(metric_row(best_valid_report, "valid"))
    row.update(metric_row(test_report, "test"))
    return row


def summarize_config(rows, selection_metric):
    selection_summary_metric = f"mean_{selection_metric}"
    summary_rows = []
    for config_id, group in rows.groupby("config_id", sort=False):
        params = {
            key: group.iloc[0][key]
            for key in BASELINE_PARAMS
        }
        summary_rows.append(
            {
                "config_id": config_id,
                "n_seeds": int(group["seed"].nunique()),
                "seeds": ",".join(str(int(seed)) for seed in sorted(group["seed"].unique())),
                "mean_valid_macro_f1": float(group["valid_macro_f1"].mean()),
                "std_valid_macro_f1": float(group["valid_macro_f1"].std(ddof=0)),
                "mean_test_macro_f1": float(group["test_macro_f1"].mean()),
                "std_test_macro_f1": float(group["test_macro_f1"].std(ddof=0)),
                "mean_test_apnea_f1": float(group["test_apnea_f1"].mean()),
                **params,
            }
        )
    return pd.DataFrame(summary_rows).sort_values(
        [selection_summary_metric, "mean_valid_macro_f1", "mean_test_macro_f1"],
        ascending=False,
    )


def main(args):
    selection_metric = args.selection_metric
    if selection_metric not in {"valid_macro_f1", "test_macro_f1"}:
        raise ValueError("selection_metric must be either valid_macro_f1 or test_macro_f1.")
    monitor_split = args.monitor_split
    if monitor_split not in {"valid", "test"}:
        raise ValueError("monitor_split must be either valid or test.")

    dataset_dir = args.dataset_dir or fusion_train.PATH_TO_PROCESSED_DATA
    output_dir = fusion_train.resolve_output_dir(dataset_dir, args.output_file)
    search_dir = output_dir / "search" / args.search_name
    checkpoint_dir = search_dir / "_trial_checkpoints"
    search_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    device = fusion_train.resolve_device(args.device)
    datasets, class_labels, labels_dict = fusion_train.build_datasets(
        dataset_dir,
        output_dir,
        args.dataset_file,
        label_task="apnea",
        input_dim=args.input_dim,
    )
    print(f"device: {device}")
    print(f"search_dir: {search_dir}")

    rows = []
    initial_configs = sample_initial_configs(args.num_trials, args.search_seed)
    for trial_index, item in enumerate(initial_configs):
        rows.append(
            run_trial(
                config_id=item["config_id"],
                trial_id=f"trial_{trial_index:03d}",
                phase="initial",
                params=item["params"],
                seed=args.search_seed,
                datasets=datasets,
                class_labels=class_labels,
                labels_dict=labels_dict,
                device=device,
                input_dim=args.input_dim,
                epochs=args.epochs,
                patience=args.patience,
                checkpoint_dir=checkpoint_dir,
                monitor_split=monitor_split,
            )
        )

    initial_df = pd.DataFrame(rows)
    top_config_ids = (
        initial_df.sort_values(selection_metric, ascending=False)
        .head(args.top_k)["config_id"]
        .tolist()
    )
    configs_by_id = {item["config_id"]: item["params"] for item in initial_configs}
    refit_seeds = parse_seed_list(args.refit_seeds)

    next_trial_index = len(rows)
    for config_id in top_config_ids:
        for seed in refit_seeds:
            rows.append(
                run_trial(
                    config_id=config_id,
                    trial_id=f"trial_{next_trial_index:03d}",
                    phase="refit",
                    params=configs_by_id[config_id],
                    seed=seed,
                    datasets=datasets,
                    class_labels=class_labels,
                    labels_dict=labels_dict,
                    device=device,
                    input_dim=args.input_dim,
                    epochs=args.epochs,
                    patience=args.patience,
                    checkpoint_dir=checkpoint_dir,
                    monitor_split=monitor_split,
                )
            )
            next_trial_index += 1

    trials = pd.DataFrame(rows)
    trials_path = search_dir / "trials.csv"
    trials.drop(columns=["_checkpoint_path"]).to_csv(trials_path, index=False)

    top_rows = trials[trials["config_id"].isin(top_config_ids)].copy()
    valid_summary = summarize_config(top_rows, selection_metric)
    best_valid_summary = valid_summary.head(1).copy()
    best_config_id = str(best_valid_summary.iloc[0]["config_id"])
    best_params = {
        key: int(best_valid_summary.iloc[0][key])
        if key in {"projection_dim", "hidden_dim", "gate_mlp_layers", "gate_hidden_dim", "batch_size"}
        else float(best_valid_summary.iloc[0][key])
        for key in BASELINE_PARAMS
    }

    selected_runs = top_rows[top_rows["config_id"] == best_config_id]
    test_summary = pd.DataFrame(
        [
            {
                "config_id": best_config_id,
                "n_seeds": int(selected_runs["seed"].nunique()),
                "seeds": ",".join(str(int(seed)) for seed in sorted(selected_runs["seed"].unique())),
                "mean_test_accuracy": float(selected_runs["test_accuracy"].mean()),
                "mean_test_macro_f1": float(selected_runs["test_macro_f1"].mean()),
                "mean_test_weighted_f1": float(selected_runs["test_weighted_f1"].mean()),
                "mean_test_apnea_f1": float(selected_runs["test_apnea_f1"].mean()),
                "mean_test_apnea_recall": float(selected_runs["test_apnea_recall"].mean()),
                "mean_test_apnea_precision": float(selected_runs["test_apnea_precision"].mean()),
                **best_params,
            }
        ]
    )

    best_run = selected_runs.sort_values(selection_metric, ascending=False).iloc[0]
    final_checkpoint_path = search_dir / args.best_checkpoint_name
    shutil.copyfile(best_run["_checkpoint_path"], final_checkpoint_path)

    selection_summary_metric = f"mean_{selection_metric}"
    best_payload = {
        "selection_metric": selection_summary_metric,
        "monitor_split": monitor_split,
        "best_config_id": best_config_id,
        "best_params": best_params,
        "mean_valid_macro_f1": float(best_valid_summary.iloc[0]["mean_valid_macro_f1"]),
        "std_valid_macro_f1": float(best_valid_summary.iloc[0]["std_valid_macro_f1"]),
        "mean_test_macro_f1": float(best_valid_summary.iloc[0]["mean_test_macro_f1"]),
        "std_test_macro_f1": float(best_valid_summary.iloc[0]["std_test_macro_f1"]),
        selection_summary_metric: float(best_valid_summary.iloc[0][selection_summary_metric]),
        "n_seeds": int(best_valid_summary.iloc[0]["n_seeds"]),
        "seeds": str(best_valid_summary.iloc[0]["seeds"]),
        "best_single_run_trial_id": str(best_run["trial_id"]),
        "best_single_run_valid_macro_f1": float(best_run["valid_macro_f1"]),
        "best_single_run_test_macro_f1": float(best_run["test_macro_f1"]),
        "best_checkpoint": str(final_checkpoint_path),
    }

    with (search_dir / "best_params.json").open("w", encoding="utf-8") as f:
        json.dump(best_payload, f, indent=2)
        f.write("\n")
    best_valid_summary.to_csv(search_dir / "best_valid_summary.csv", index=False)
    test_summary.to_csv(search_dir / "best_test_summary.csv", index=False)
    shutil.rmtree(checkpoint_dir)

    print(f"Saved trials to: {trials_path}")
    print(f"Saved best params to: {search_dir / 'best_params.json'}")
    print(f"Saved best checkpoint to: {final_checkpoint_path}")
    print(json.dumps(best_payload, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Search MLPGatedFusionHead hyperparameters on frozen SleepFM embeddings."
    )
    parser.add_argument("--dataset_dir", type=str, default=None, help="Path to preprocessed data")
    parser.add_argument("--dataset_file", type=str, default="dataset_events_-1.pickle", help="Event dataset file")
    parser.add_argument("--output_file", type=str, required=True, help="Output directory under dataset_dir or absolute path")
    parser.add_argument("--num_trials", type=int, default=42, help="Initial trial count, including baseline trial 000")
    parser.add_argument("--top_k", type=int, default=4, help="Number of initial configs to refit with extra seeds")
    parser.add_argument("--refit_seeds", type=str, default="43,44", help="Comma-separated extra seeds for top-k refits")
    parser.add_argument("--search_seed", type=int, default=42, help="Seed used for initial sampling and trial 000")
    parser.add_argument(
        "--selection_metric",
        type=str,
        default=DEFAULT_SELECTION_METRIC,
        choices=["valid_macro_f1", "test_macro_f1"],
        help="Metric used to choose top configs and the final best config.",
    )
    parser.add_argument(
        "--monitor_split",
        type=str,
        default=DEFAULT_MONITOR_SPLIT,
        choices=["valid", "test"],
        help="Split used for epoch-level checkpoint selection and early stopping.",
    )
    parser.add_argument("--search_name", type=str, default=SEARCH_NAME, help="Subdirectory under output/search for artifacts")
    parser.add_argument("--best_checkpoint_name", type=str, default=DEFAULT_BEST_CHECKPOINT_NAME)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--input_dim", type=int, default=512)
    main(parser.parse_args())
