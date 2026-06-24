import argparse
import os
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

try:
    from loguru import logger
except ImportError:
    import logging

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

PACKAGE_DIR = Path(__file__).resolve().parent
if str(PACKAGE_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGE_DIR))

from config import (
    CLASS_LABELS,
    LABELS_DICT,
    MODALITY_TYPES,
    PATH_TO_PROCESSED_DATA,
    SLEEP_STAGE_CLASS_LABELS,
    SLEEP_STAGE_LABELS_DICT,
)
from utils import train_model


def label_config(label_task):
    if label_task == "apnea":
        return list(CLASS_LABELS), dict(LABELS_DICT)
    if label_task == "sleep_stage":
        return list(SLEEP_STAGE_CLASS_LABELS), dict(SLEEP_STAGE_LABELS_DICT)
    raise ValueError(f"Unsupported label_task: {label_task}")


def read_label(label_entry, label_task="apnea"):
    if label_task == "sleep_stage":
        if isinstance(label_entry, dict):
            if "sleep_stage" in label_entry:
                return label_entry["sleep_stage"]
            if len(label_entry) == 1:
                return next(iter(label_entry.keys()))
            raise KeyError("sleep_stage")
        return label_entry

    if isinstance(label_entry, dict):
        if "label" in label_entry:
            return label_entry["label"]
        if len(label_entry) == 1:
            return next(iter(label_entry.keys()))
    return label_entry


def to_numpy(array):
    if hasattr(array, "detach"):
        return array.detach().cpu().numpy()
    return np.asarray(array)


def select_embeddings(embeddings, modality_type):
    arrays = [to_numpy(item) for item in embeddings]
    if modality_type == "combined":
        return np.concatenate(arrays, axis=1)
    return arrays[MODALITY_TYPES.index(modality_type)]


def main(args):
    dataset_dir = args.dataset_dir or PATH_TO_PROCESSED_DATA
    output_file = args.output_file
    path_to_output = os.path.join(dataset_dir, output_file)
    modality_type = args.modality_type
    model_name = args.model_name
    class_labels, labels_dict = label_config(args.label_task)
    artifact_prefix = (
        modality_type
        if args.label_task == "apnea"
        else f"{args.label_task}_{modality_type}"
    )

    path_to_figures = os.path.join(path_to_output, "figures")
    path_to_models = os.path.join(path_to_output, "models")
    path_to_probs = os.path.join(path_to_output, "probs")
    for path in [path_to_figures, path_to_models, path_to_probs]:
        os.makedirs(path, exist_ok=True)

    dataset_event_file = args.dataset_file
    dataset_prefix = dataset_event_file.rsplit(".", 1)[0]
    emb_files = {
        split: f"{dataset_prefix}_{split}_emb.pickle"
        for split in ["train", "valid", "test"]
    }

    logger.info(f"modality_type: {modality_type}")
    logger.info(f"label_task: {args.label_task}")
    logger.info(f"dataset_event_file: {dataset_event_file}")
    logger.info(f"output: {path_to_output}")

    with open(os.path.join(dataset_dir, dataset_event_file), "rb") as f:
        dataset_events = pickle.load(f)

    path_to_eval_data = os.path.join(path_to_output, "eval_data")
    embeddings = {}
    for split, file_name in emb_files.items():
        with open(os.path.join(path_to_eval_data, file_name), "rb") as f:
            embeddings[split] = pickle.load(f)

    labels = {
        split: np.array([read_label(item[1], args.label_task) for item in dataset_events[split]])
        for split in ["train", "valid", "test"]
    }
    logger.info(f"Train Labels: {Counter(labels['train'])}")
    logger.info(f"Valid Labels: {Counter(labels['valid'])}")
    logger.info(f"Test Labels: {Counter(labels['test'])}")

    emb_train = select_embeddings(embeddings["train"], modality_type)
    emb_test = select_embeddings(embeddings["test"], modality_type)

    indices_train = np.array([idx for idx, label in enumerate(labels["train"]) if label in labels_dict])
    indices_test = np.array([idx for idx, label in enumerate(labels["test"]) if label in labels_dict])

    X_train = emb_train[indices_train]
    y_train = np.array([labels_dict[item] for item in labels["train"][indices_train]])
    X_test = emb_test[indices_test]
    y_test = np.array([labels_dict[item] for item in labels["test"][indices_test]])

    path_to_save = os.path.join(path_to_figures, f"{model_name}_{artifact_prefix}")
    model, y_probs, class_report = train_model(
        X_train,
        X_test,
        y_train,
        y_test,
        path_to_save,
        class_labels,
        model_name=model_name,
        max_iter=args.max_iter,
    )

    logger.info("Saving model...")
    with open(os.path.join(path_to_models, f"{artifact_prefix}_model.pickle"), "wb") as file:
        pickle.dump(model, file)

    logger.info("Saving probabilities...")
    with open(os.path.join(path_to_probs, f"{artifact_prefix}_y_probs.pickle"), "wb") as file:
        pickle.dump(y_probs, file)

    logger.info("Saving class report...")
    with open(os.path.join(path_to_probs, f"{artifact_prefix}_class_report.pickle"), "wb") as file:
        pickle.dump(class_report, file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate frozen SleepFM embeddings.")
    parser.add_argument("--output_file", type=str, required=True, help="Output directory under dataset_dir")
    parser.add_argument("--dataset_dir", type=str, default=None, help="Path to preprocessed data")
    parser.add_argument("--dataset_file", type=str, default="dataset_events_-1.pickle", help="Event dataset file")
    parser.add_argument(
        "--label_task",
        type=str,
        default="apnea",
        choices=["apnea", "sleep_stage"],
        help="Which label in dataset_events to train on.",
    )
    parser.add_argument(
        "--modality_type",
        type=str,
        choices=["respiratory", "sleep_stages", "ekg", "eeg_stft", "combined"],
        default="combined",
        help="Embedding modality to evaluate",
    )
    parser.add_argument("--num_per_event", type=int, default=-1, help="Kept for CLI compatibility")
    parser.add_argument("--model_name", type=str, default="logistic", choices=["logistic", "xgb"], help="Model type")
    parser.add_argument("--max_iter", type=int, default=1000, help="Max iterations for Logistic Regression")
    main(parser.parse_args())
