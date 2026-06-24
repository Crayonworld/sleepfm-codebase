import os
import pickle

import numpy as np
import pandas
import torch

try:
    from ..apnea_features import eeg_stft_transform
    from ..config import CHANNEL_DATA_IDS, LABELS_DICT, SLEEP_STAGE_LABELS_DICT
except ImportError:  # Support direct script execution from sleepfm_apnea.
    from apnea_features import eeg_stft_transform
    from config import CHANNEL_DATA_IDS, LABELS_DICT, SLEEP_STAGE_LABELS_DICT


MODALITY_TO_CHANNEL_GROUP = {
    "respiratory": "Respiratory",
    "sleep_stages": "Sleep_Stages",
    "ekg": "EKG",
    "eeg_stft": "EEG_STFT",
}


def _read_label(label_entry, label_task="apnea"):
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


def _label_dict(label_task):
    if label_task == "apnea":
        return LABELS_DICT
    if label_task == "sleep_stage":
        return SLEEP_STAGE_LABELS_DICT
    raise ValueError(f"Unsupported label_task: {label_task}")


def _select_modality(data: np.ndarray, modality_type: str) -> np.ndarray:
    if modality_type not in MODALITY_TO_CHANNEL_GROUP:
        raise ValueError(f'Target type "{modality_type}" is not recognized.')

    group = MODALITY_TO_CHANNEL_GROUP[modality_type]
    selected = data[CHANNEL_DATA_IDS[group]]
    if modality_type == "eeg_stft":
        return eeg_stft_transform(selected)
    return selected.astype(np.float32, copy=False)


class EventDatasetSupervised(torch.utils.data.Dataset):
    def __init__(self, root, split="train", modality_type="sleep_stages", label_task="apnea"):
        self.split = split
        self.modality_type = modality_type
        self.label_task = label_task
        self.labels_dict = _label_dict(label_task)

        with open(root, "rb") as f:
            self.dataset = pickle.load(f)

        if split == "combined":
            self.dataset = self.dataset["pretrain"] + self.dataset["train"]
        else:
            self.dataset = self.dataset[split]

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        data_path = self.dataset[index][0]
        event = _read_label(self.dataset[index][1], self.label_task)
        event_num = self.labels_dict[event]

        data = np.load(data_path)
        if self.modality_type == "combined":
            targets = [
                _select_modality(data, "respiratory"),
                _select_modality(data, "sleep_stages"),
                _select_modality(data, "ekg"),
                _select_modality(data, "eeg_stft"),
            ]
            return tuple(targets), event_num

        return _select_modality(data, self.modality_type), event_num


class EventDataset(torch.utils.data.Dataset):
    def __init__(self, root, split="train", modality_type=None):
        self.split = split
        if modality_type is None:
            modality_type = ["respiratory", "sleep_stages", "ekg", "eeg_stft"]
        if isinstance(modality_type, list):
            self.modality_type = modality_type
        else:
            self.modality_type = [modality_type]

        with open(root, "rb") as f:
            self.dataset = pickle.load(f)

        self.dataset = self.dataset[split]

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        data_path = self.dataset[index][0]
        data = np.load(data_path)
        return tuple(_select_modality(data, modality) for modality in self.modality_type)


_cache = {}


def cache_csv(path, sep=None):
    if path in _cache:
        return _cache[path]
    x = pandas.read_csv(path, sep=sep)
    _cache[path] = x
    return x


def cache_pkl(path):
    if path in _cache:
        return _cache[path]
    with open(path, "rb") as f:
        x = pickle.load(f)
    _cache[path] = x
    return x
