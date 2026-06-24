import argparse
import importlib
import pickle
import random
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset

PACKAGE_DIR = Path(__file__).resolve().parent
if str(PACKAGE_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGE_DIR))

try:
    from .config import (
        LABELS_DICT,
        MODALITY_TYPES,
        PATH_TO_PROCESSED_DATA,
    )
    from .model.fusion import GatedFusionHead, MLPGatedFusionHead, ModalityTransformerFusion
except ImportError:  # Support direct script execution from sleepfm.
    from config import (
        LABELS_DICT,
        MODALITY_TYPES,
        PATH_TO_PROCESSED_DATA,
    )
    from model.fusion import GatedFusionHead, MLPGatedFusionHead, ModalityTransformerFusion


ARTIFACT_PREFIXES = {
    "gated": "fusion_head",
    "mlp_gated": "mlp_fusion_head",
    "transformer": "transformer_fusion",
}


def load_eval_helpers():
    module_name = (
        f"{__package__}.4_classification_eval_pretraining"
        if __package__
        else "4_classification_eval_pretraining"
    )
    eval_module = importlib.import_module(module_name)
    return eval_module.read_label, eval_module.label_config


read_label, label_config = load_eval_helpers()


def to_numpy(array):
    if hasattr(array, "detach"):
        return array.detach().cpu().numpy()
    return np.asarray(array)


def resolve_output_dir(dataset_dir, output_file):
    output_path = Path(output_file)
    if output_path.is_absolute():
        return output_path
    return Path(dataset_dir) / output_path


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device):
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return torch.device(device)


def artifact_prefix_for_fusion_type(fusion_type, label_task="apnea"):
    try:
        prefix = ARTIFACT_PREFIXES[fusion_type]
    except KeyError as exc:
        raise ValueError(f"Unsupported fusion_type: {fusion_type}") from exc
    if label_task == "apnea":
        return prefix
    return f"{label_task}_{prefix}"


def build_model(args, num_classes):
    if args.fusion_type == "gated":
        return GatedFusionHead(
            input_dim=args.input_dim,
            projection_dim=args.projection_dim,
            hidden_dim=args.hidden_dim,
            num_classes=num_classes,
            dropout=args.dropout,
            modality_names=MODALITY_TYPES,
        )
    if args.fusion_type == "mlp_gated":
        return MLPGatedFusionHead(
            input_dim=args.input_dim,
            projection_dim=args.projection_dim,
            hidden_dim=args.hidden_dim,
            gate_hidden_dim=args.gate_hidden_dim,
            gate_mlp_layers=args.gate_mlp_layers,
            num_classes=num_classes,
            dropout=args.dropout,
            modality_names=MODALITY_TYPES,
        )
    if args.fusion_type == "transformer":
        return ModalityTransformerFusion(
            input_dim=args.input_dim,
            projection_dim=args.projection_dim,
            hidden_dim=args.hidden_dim,
            num_classes=num_classes,
            dropout=args.dropout,
            modality_names=MODALITY_TYPES,
            num_heads=args.num_heads,
            num_transformer_layers=args.num_transformer_layers,
            transformer_ff_dim=args.transformer_ff_dim,
        )
    raise ValueError(f"Unsupported fusion_type: {args.fusion_type}")


def load_embeddings(eval_data_dir, dataset_file, split):
    dataset_prefix = dataset_file.rsplit(".", 1)[0]
    emb_path = Path(eval_data_dir) / f"{dataset_prefix}_{split}_emb.pickle"
    with emb_path.open("rb") as f:
        embeddings = pickle.load(f)
    return [to_numpy(item).astype(np.float32, copy=False) for item in embeddings]


class EmbeddingDataset(Dataset):
    def __init__(
        self,
        embeddings,
        dataset_events,
        split,
        labels_dict=None,
        label_task="apnea",
        modality_names=None,
        input_dim=512,
    ):
        self.split = split
        self.label_task = label_task
        self.labels_dict = dict(LABELS_DICT if labels_dict is None else labels_dict)
        self.modality_names = tuple(MODALITY_TYPES if modality_names is None else modality_names)
        self.input_dim = input_dim

        if split not in dataset_events:
            raise KeyError(f"Split {split!r} not found in dataset_events.")
        if len(embeddings) != len(self.modality_names):
            raise ValueError(
                f"{split} embeddings contain {len(embeddings)} arrays, "
                f"but modality_names contains {len(self.modality_names)} modalities."
            )

        self.embeddings = [to_numpy(item).astype(np.float32, copy=False) for item in embeddings]
        self.events = dataset_events[split]
        self.raw_labels = np.array(
            [read_label(item[1], label_task=label_task) for item in self.events],
            dtype=object,
        )

        for modality_name, array in zip(self.modality_names, self.embeddings):
            if array.ndim != 2:
                raise ValueError(f"{split}/{modality_name} embedding must be 2D, got {array.shape}.")
            if array.shape[0] != len(self.events):
                raise ValueError(
                    f"{split}/{modality_name} rows {array.shape[0]} do not match "
                    f"dataset_events[{split!r}] length {len(self.events)}."
                )
            if array.shape[1] != input_dim:
                raise ValueError(
                    f"{split}/{modality_name} feature dim {array.shape[1]} does not match input_dim {input_dim}."
                )

        self.valid_indices = np.array(
            [idx for idx, label in enumerate(self.raw_labels) if label in self.labels_dict],
            dtype=np.int64,
        )
        self.y = np.array(
            [self.labels_dict[label] for label in self.raw_labels[self.valid_indices]],
            dtype=np.int64,
        )

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, index):
        source_index = self.valid_indices[index]
        x = np.stack([array[source_index] for array in self.embeddings], axis=0)
        return torch.from_numpy(x.astype(np.float32, copy=False)), int(self.y[index])


def class_weights_from_labels(y, num_classes):
    counts = np.bincount(np.asarray(y, dtype=np.int64), minlength=num_classes).astype(np.float32)
    total = counts.sum()
    weights = np.zeros(num_classes, dtype=np.float32)
    present = counts > 0
    weights[present] = total / (num_classes * counts[present])
    return torch.tensor(weights, dtype=torch.float32)


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    total_n = 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * y.size(0)
        total_n += y.size(0)
    return total_loss / max(total_n, 1)


def predict(model, loader, device):
    model.eval()
    y_true = []
    y_probs = []
    modality_weights = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits, weights = model(x)
            probs = torch.softmax(logits, dim=1)
            y_true.append(y.numpy())
            y_probs.append(probs.detach().cpu().numpy())
            modality_weights.append(weights.detach().cpu().numpy())

    return (
        np.concatenate(y_true, axis=0),
        np.concatenate(y_probs, axis=0),
        np.concatenate(modality_weights, axis=0),
    )


def safe_auroc(y_true, y_score):
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def safe_auprc(y_true, y_score):
    if np.sum(y_true) == 0:
        return float("nan")
    return float(average_precision_score(y_true, y_score))


def weighted_nanmean(values, weights):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    valid = np.isfinite(values) & (weights > 0)
    if not np.any(valid):
        return float("nan")
    return float(np.average(values[valid], weights=weights[valid]))


def compute_class_report(y_true, y_probs, class_labels):
    num_classes = len(class_labels)
    y_pred = np.argmax(y_probs, axis=1)
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(num_classes)),
        target_names=class_labels,
        output_dict=True,
        zero_division=0,
    )
    report["accuracy"] = float(accuracy_score(y_true, y_pred))

    aurocs = []
    auprcs = []
    supports = []
    for class_idx, class_label in enumerate(class_labels):
        y_binary = (y_true == class_idx).astype(int)
        auroc = safe_auroc(y_binary, y_probs[:, class_idx])
        auprc = safe_auprc(y_binary, y_probs[:, class_idx])
        report[class_label]["auroc"] = auroc
        report[class_label]["auprc"] = auprc
        aurocs.append(auroc)
        auprcs.append(auprc)
        supports.append(int(np.sum(y_binary)))

    report["macro avg"]["auroc"] = float(np.nanmean(aurocs)) if np.isfinite(aurocs).any() else float("nan")
    report["macro avg"]["auprc"] = float(np.nanmean(auprcs)) if np.isfinite(auprcs).any() else float("nan")
    report["weighted avg"]["auroc"] = weighted_nanmean(aurocs, supports)
    report["weighted avg"]["auprc"] = weighted_nanmean(auprcs, supports)
    report["macro_f1"] = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    report["weighted_f1"] = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    return report


def evaluate(model, loader, device, class_labels):
    y_true, y_probs, weights = predict(model, loader, device)
    report = compute_class_report(y_true, y_probs, class_labels)
    return y_true, y_probs, weights, report


def save_confusion_matrix(y_true, y_pred, class_labels, path, title="Fusion Head Confusion Matrix"):
    conf_matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(class_labels))))
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        conf_matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_labels,
        yticklabels=class_labels,
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(title)
    plt.savefig(path, bbox_inches="tight")
    plt.close()


def save_modality_weights(path, sample_indices, y_true, y_pred, weights, class_labels, modality_names):
    rows = {
        "sample_index": sample_indices.astype(int),
        "label": [class_labels[idx] for idx in y_true],
        "pred": [class_labels[idx] for idx in y_pred],
    }
    for modality_idx, modality_name in enumerate(modality_names):
        rows[f"{modality_name}_weight"] = weights[:, modality_idx]
    pd.DataFrame(rows).to_csv(path, index=False)


def build_datasets(dataset_dir, output_dir, dataset_file, label_task, input_dim):
    dataset_path = Path(dataset_dir) / dataset_file
    with dataset_path.open("rb") as f:
        dataset_events = pickle.load(f)

    class_labels, labels_dict = label_config(label_task)
    eval_data_dir = Path(output_dir) / "eval_data"
    datasets = {}
    for split in ["train", "valid", "test"]:
        embeddings = load_embeddings(eval_data_dir, dataset_file, split)
        datasets[split] = EmbeddingDataset(
            embeddings=embeddings,
            dataset_events=dataset_events,
            split=split,
            labels_dict=labels_dict,
            label_task=label_task,
            modality_names=MODALITY_TYPES,
            input_dim=input_dim,
        )
    return datasets, class_labels, labels_dict


def main(args):
    set_seed(args.seed)
    dataset_dir = args.dataset_dir or PATH_TO_PROCESSED_DATA
    output_dir = resolve_output_dir(dataset_dir, args.output_file)
    output_dir.mkdir(parents=True, exist_ok=True)
    path_to_models = output_dir / "models"
    path_to_probs = output_dir / "probs"
    path_to_figures = output_dir / "figures"
    for path in [path_to_models, path_to_probs, path_to_figures]:
        path.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)
    datasets, class_labels, labels_dict = build_datasets(
        dataset_dir,
        output_dir,
        args.dataset_file,
        label_task=args.label_task,
        input_dim=args.input_dim,
    )
    num_classes = len(class_labels)

    for split, dataset in datasets.items():
        label_counts = Counter(dataset.y.tolist())
        print(f"{split} kept {len(dataset)} samples; label counts: {dict(label_counts)}")
    print(f"device: {device}")
    print(f"labels: {labels_dict}")

    train_loader = DataLoader(datasets["train"], batch_size=args.batch_size, shuffle=True)
    valid_loader = DataLoader(datasets["valid"], batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(datasets["test"], batch_size=args.batch_size, shuffle=False)

    model = build_model(args, num_classes).to(device)
    class_weights = class_weights_from_labels(datasets["train"].y, num_classes).to(device)
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_score = -float("inf")
    best_epoch = -1
    no_improve = 0
    artifact_prefix = artifact_prefix_for_fusion_type(args.fusion_type, args.label_task)
    best_model_path = path_to_models / f"{artifact_prefix}_best.pt"

    for epoch in range(args.epochs):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        _, _, _, valid_report = evaluate(model, valid_loader, device, class_labels)
        valid_macro_f1 = float(valid_report["macro avg"]["f1-score"])
        print(
            f"epoch={epoch + 1}/{args.epochs} "
            f"train_loss={train_loss:.6f} valid_macro_f1={valid_macro_f1:.6f}"
        )

        if valid_macro_f1 > best_score:
            best_score = valid_macro_f1
            best_epoch = epoch
            no_improve = 0
            checkpoint = {
                "fusion_type": args.fusion_type,
                "label_task": args.label_task,
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "valid_macro_f1": valid_macro_f1,
                "input_dim": args.input_dim,
                "projection_dim": args.projection_dim,
                "hidden_dim": args.hidden_dim,
                "num_classes": num_classes,
                "dropout": args.dropout,
                "modality_names": tuple(MODALITY_TYPES),
                "class_labels": class_labels,
                "labels_dict": labels_dict,
            }
            if args.fusion_type == "mlp_gated":
                checkpoint["gate_hidden_dim"] = args.gate_hidden_dim
                checkpoint["gate_mlp_layers"] = args.gate_mlp_layers
            if args.fusion_type == "transformer":
                checkpoint.update(
                    {
                        "num_heads": args.num_heads,
                        "num_transformer_layers": args.num_transformer_layers,
                        "transformer_ff_dim": args.transformer_ff_dim,
                    }
                )
            torch.save(
                checkpoint,
                best_model_path,
            )
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"early stopping at epoch {epoch + 1}; best_epoch={best_epoch + 1}")
                break

    if not best_model_path.exists():
        raise RuntimeError("Training finished without saving a best checkpoint.")

    try:
        checkpoint = torch.load(best_model_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(best_model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    y_true, y_probs, modality_weights, test_report = evaluate(model, test_loader, device, class_labels)
    y_pred = np.argmax(y_probs, axis=1)

    with (path_to_probs / f"{artifact_prefix}_y_probs.pickle").open("wb") as f:
        pickle.dump(y_probs, f)
    with (path_to_probs / f"{artifact_prefix}_class_report.pickle").open("wb") as f:
        pickle.dump(test_report, f)

    save_modality_weights(
        path_to_probs / f"{artifact_prefix}_modality_weights.csv",
        datasets["test"].valid_indices,
        y_true,
        y_pred,
        modality_weights,
        class_labels,
        MODALITY_TYPES,
    )
    save_confusion_matrix(
        y_true,
        y_pred,
        class_labels,
        path_to_figures / f"{artifact_prefix}_confusion_matrix.png",
        title=f"{args.fusion_type.title()} Fusion Confusion Matrix",
    )

    focus_label = "Apnea_Hypopnea" if args.label_task == "apnea" else None
    if focus_label and focus_label in test_report:
        focus = test_report[focus_label]
        print(
            f"{focus_label}: recall={focus['recall']:.6f} "
            f"f1={focus['f1-score']:.6f} auroc={focus['auroc']:.6f} auprc={focus['auprc']:.6f}"
        )
    print(f"accuracy={test_report['accuracy']:.6f}")
    print(f"macro_f1={test_report['macro avg']['f1-score']:.6f}")
    print(f"weighted_f1={test_report['weighted avg']['f1-score']:.6f}")
    print(f"best model saved to: {best_model_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a learnable fusion head on frozen SleepFM embeddings.")
    parser.add_argument("--dataset_dir", type=str, default=None, help="Path to preprocessed data")
    parser.add_argument("--dataset_file", type=str, default="dataset_events_-1.pickle", help="Event dataset file")
    parser.add_argument("--output_file", type=str, required=True, help="Output directory under dataset_dir or absolute path")
    parser.add_argument(
        "--label_task",
        type=str,
        default="apnea",
        choices=["apnea", "sleep_stage"],
        help="Which label in dataset_events to train on.",
    )
    parser.add_argument("--fusion_type", type=str, default="gated", choices=["gated", "mlp_gated", "transformer"])
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--projection_dim", type=int, default=256)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--gate_hidden_dim", type=int, default=64)
    parser.add_argument("--gate_mlp_layers", type=int, default=2)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--num_transformer_layers", type=int, default=1)
    parser.add_argument("--transformer_ff_dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--input_dim", type=int, default=512)
    main(parser.parse_args())
