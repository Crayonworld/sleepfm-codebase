import pandas as pd
import numpy as np
import pickle
import os
from pathlib import Path
from sklearn.model_selection import train_test_split
import argparse
try:
    from loguru import logger
except ImportError:
    import logging

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
from tqdm import tqdm
import multiprocessing
import h5py
from config import (
    CLASS_LABELS,
    LABEL_MAP,
    PATH_TO_PROCESSED_DATA,
    PATH_TO_RAW_DATA,
    SLEEP_STAGE_EVENT_ID_TO_LABEL,
    SLEEP_STAGE_LABELS_DICT,
)
import random


def read_apnea_label(label_entry):
    if isinstance(label_entry, dict):
        if "label" in label_entry:
            return label_entry["label"]
        if len(label_entry) == 1:
            return next(iter(label_entry.keys()))
    return label_entry


def read_sampling_rate_hz(header_path):
    with open(header_path, "r") as file:
        first_line = file.readline().split()
    return float(first_line[2])


def extract_sleep_stage_labels(arousal_mat_path):
    with h5py.File(arousal_mat_path, "r") as h5:
        group = h5["data"]["sleep_stages"]
        label_names = list(group.keys())
        stage_arrays = [
            np.asarray(group[label][:]).reshape(-1)
            for label in label_names
        ]
        labels = np.stack(stage_arrays, axis=1)
    return labels, label_names


def trim_sleep_stage_labels_like_extraction(labels):
    if labels.shape[1] <= 4:
        return labels
    diff = np.diff(labels, axis=0)
    cutoff = np.where(diff[:, 4] != 0)[0] + 1
    if len(cutoff) == 0:
        return labels
    return labels[cutoff[0] + 1 :, :]


def sleep_stage_for_epoch(labels, label_names, sampling_rate_hz, epoch_start_sec, epoch_end_sec):
    start = max(0, int(round(float(epoch_start_sec) * sampling_rate_hz)))
    end = min(labels.shape[0], int(round(float(epoch_end_sec) * sampling_rate_hz)))
    if end <= start:
        return None
    counts = labels[start:end].sum(axis=0)
    if not np.any(counts):
        return None
    raw_stage = label_names[int(np.argmax(counts))]
    return LABEL_MAP.get(raw_stage, raw_stage)


def sleep_stage_event_id(stage_label):
    for event_id, label in SLEEP_STAGE_EVENT_ID_TO_LABEL.items():
        if label == stage_label:
            return event_id
    return None


def backfill_sleep_stage_labels(mrn, labels_dict, raw_data_path=PATH_TO_RAW_DATA):
    if not labels_dict:
        return False
    if all(
        isinstance(label_entry, dict) and "sleep_stage" in label_entry
        for label_entry in labels_dict.values()
    ):
        return False

    record_dir = Path(raw_data_path) / mrn
    header_path = record_dir / f"{mrn}.hea"
    arousal_mat_path = record_dir / f"{mrn}-arousal.mat"
    if not header_path.exists() or not arousal_mat_path.exists():
        logger.info(f"{mrn} raw sleep-stage files do not exist")
        return False

    sampling_rate_hz = read_sampling_rate_hz(header_path)
    labels, label_names = extract_sleep_stage_labels(arousal_mat_path)
    labels = trim_sleep_stage_labels_like_extraction(labels)

    changed = False
    for label_entry in labels_dict.values():
        if not isinstance(label_entry, dict) or "sleep_stage" in label_entry:
            continue
        if "epoch_start_sec" not in label_entry or "epoch_end_sec" not in label_entry:
            continue
        stage_label = sleep_stage_for_epoch(
            labels,
            label_names,
            sampling_rate_hz,
            label_entry["epoch_start_sec"],
            label_entry["epoch_end_sec"],
        )
        event_id = sleep_stage_event_id(stage_label)
        if event_id is None:
            continue
        label_entry["sleep_stage"] = stage_label
        label_entry["sleep_stage_id"] = SLEEP_STAGE_LABELS_DICT[stage_label]
        label_entry["sleep_stage_event_id"] = event_id
        changed = True
    return changed


def make_event_record(event_item, fallback_label):
    if isinstance(event_item, tuple) and len(event_item) == 2:
        return event_item
    return event_item, fallback_label


def strip_event_metadata(event_item):
    if isinstance(event_item, tuple) and len(event_item) == 2:
        return event_item[0]
    return event_item


def strip_dataset_metadata(dataset):
    stripped = {}
    for split, split_rows in dataset.items():
        stripped[split] = []
        for row in split_rows:
            mrn = next(iter(row.keys()))
            stripped[split].append(
                {
                    mrn: {
                        label: [strip_event_metadata(item) for item in event_items]
                        for label, event_items in row[mrn].items()
                    }
                }
            )
    return stripped

def parallel_prepare_data(args):

    mrns = args[0]
    dataset_dir = args[1]
    mrn_pretrain = args[2]
    mrn_train = args[3]
    mrn_valid = args[4]
    mrn_test = args[5]

    data_dict = {
        "pretrain": [],
        "train": [], 
        "valid": [],
        "test": []
    }

    empty_label_dict_counts = 0
    path_to_Y = os.path.join(dataset_dir, "Y")
    for mrn in tqdm(mrns):
        one_patient_dict = {
            mrn: {}
        }

        path_to_X = os.path.join(dataset_dir, "X")
        path_to_patient = os.path.join(path_to_X, mrn)
        path_to_label = os.path.join(path_to_Y, f"{mrn}.pickle")

        if mrn in mrn_pretrain:
            split_name = "pretrain"
        elif mrn in mrn_train:
            split_name = "train"
        elif mrn in mrn_valid:
            split_name = "valid"
        elif mrn in mrn_test:
            split_name = "test"
        else:
            raise Warning(f"{mrn} Not in any split")

        if os.path.exists(path_to_label):
            with open(path_to_label, 'rb') as file:
                labels_dict = pickle.load(file)
            if backfill_sleep_stage_labels(mrn, labels_dict):
                with open(path_to_label, "wb") as file:
                    pickle.dump(labels_dict, file)
        else:
            logger.info(f"{mrn} label does not exist")
            continue
        
        if len(labels_dict) == 0:
            logger.info(f"{mrn} label_dict is empty")
            empty_label_dict_counts += 1
            continue
        
        if not os.path.exists(path_to_patient):
            logger.info(f"{mrn} data does not exist")
            continue

        for event_data_name in os.listdir(path_to_patient):
            event_data_path = os.path.join(path_to_patient, event_data_name)

            label_entry = labels_dict[event_data_name]
            label = read_apnea_label(label_entry)
            if label not in CLASS_LABELS:
                logger.info(f"{event_data_name} has unsupported label {label}")
                continue

            if label not in one_patient_dict[mrn]:
                one_patient_dict[mrn][label] = []
            
            one_patient_dict[mrn][label].append((event_data_path, label_entry))

        data_dict[split_name].append(one_patient_dict)
    
    logger.info(f"Total Empty label Dicts: {empty_label_dict_counts}")

    return data_dict

def main():
    parser = argparse.ArgumentParser(description="Process data and create a dataset")
    parser.add_argument("--dataset_dir", type=str, default=None, help="Path to the data directory")
    parser.add_argument("--random_state", type=int, default=42, help="Random state for train-test split")
    parser.add_argument("--test_size", type=int, default=100, help="Size of test set")
    parser.add_argument("--debug", action="store_true", help="Debugging")
    parser.add_argument("--num_threads", type=int, default=4, help="Number of threads for parallel processing")
    parser.add_argument("--min_sample", type=int, default=-1, help="Sample dataset")

    args = parser.parse_args()

    dataset_dir = args.dataset_dir

    if dataset_dir == None:
        dataset_dir = PATH_TO_PROCESSED_DATA

    random_state = args.random_state
    num_threads = args.num_threads
    test_size = args.test_size

    path_to_X = os.path.join(dataset_dir, "X")
    mrns = os.listdir(path_to_X)

    if args.debug:
        logger.info("Running in Debug Mode")
        mrns = mrns[:100]
    logger.info(f"Number of Mrns being processed: {len(mrns)}")

    mrn_pretrain, mrn_train = train_test_split(mrns, test_size=0.25, random_state=random_state)
    mrn_train, mrn_test = train_test_split(mrn_train, test_size=test_size, random_state=random_state)
    mrn_train, mrn_valid = train_test_split(mrn_train, test_size=0.10, random_state=random_state)

    mrn_pretrain = set(mrn_pretrain)
    mrn_train = set(mrn_train)
    mrn_valid = set(mrn_valid)
    mrn_test = set(mrn_test)

    logger.info(f"Total Pretrain/Train/Valid/Test Splits: {len(mrn_pretrain), len(mrn_train), len(mrn_valid), len(mrn_test)}")

    mrns_per_thread = np.array_split(mrns, num_threads)

    tasks = [(mrns_one_thread, dataset_dir, mrn_pretrain, mrn_train, mrn_valid, mrn_test) for mrns_one_thread in mrns_per_thread]
    with multiprocessing.Pool(num_threads) as pool:
        preprocessed_results = list(pool.imap_unordered(parallel_prepare_data, tasks))

    dataset = {}
    for data_dict in preprocessed_results:
        for key, value in data_dict.items():
            if key not in dataset:
                dataset[key] = value
            else:
                dataset[key].extend(value)

    for key in dataset:
        dataset[key] = sorted(dataset[key], key=lambda x: list(x.keys())[0])

    logger.info(f"Saving in path: {dataset_dir}")
    with open(os.path.join(dataset_dir, f"dataset.pickle"), 'wb') as file:
        pickle.dump(strip_dataset_metadata(dataset), file)

    dataset_event = {}
    for split, split_data in tqdm(dataset.items(), total=len(dataset)):
        sampled_data = []
        for item in split_data:
            mrn = list(item.keys())[0]
            patient_data = item[mrn]
            for event, event_data in patient_data.items():
                if args.min_sample == -1:
                    sampled_events = event_data
                else:
                    random.seed(args.random_state)
                    sampled_events = random.sample(event_data, args.min_sample) if len(event_data) > args.min_sample else event_data
                
                sampled_events = [
                    make_event_record(event_item, event)
                    for event_item in sampled_events
                ]
                sampled_data.extend(sampled_events)
        
        random.seed(args.random_state)
        random.shuffle(sampled_data)
        dataset_event[split] = sampled_data

    with open(os.path.join(dataset_dir, f"dataset_events_{args.min_sample}.pickle"), 'wb') as file:
        pickle.dump(dataset_event, file)

if __name__ == "__main__":
    main()



