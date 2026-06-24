"""Sets paths based on configuration files."""

import configparser
import os
import types

_FILENAME = None
_PARAM = {}

CONFIG = types.SimpleNamespace(
    FILENAME=_FILENAME,
    DATASETS=_PARAM.get("datasets", "datasets"),
    OUTPUT=_PARAM.get("output", "output"),
    CACHE=_PARAM.get("cache", ".cache"),
)

#define the paths
PATH_TO_RAW_DATA = r"E:\Data\CinC\training"
PATH_TO_PROCESSED_DATA = os.path.join("datasets", "cinc_sleep_apnea")

# Define Sleep related global variables

MODALITY_TYPES = ["respiratory", "sleep_stages", "ekg", "eeg_stft"]
CLASS_LABELS = ["Normal", "Apnea_Hypopnea"]
NUM_CLASSES = 2

LABELS_DICT = {
    "Normal": 0,
    "Apnea_Hypopnea": 1,
}

SLEEP_STAGE_CLASS_LABELS = ["Wake", "Stage 1", "Stage 2", "Stage 3", "REM"]
SLEEP_STAGE_LABELS_DICT = {
    label: idx for idx, label in enumerate(SLEEP_STAGE_CLASS_LABELS)
}
SLEEP_STAGE_EVENT_ID_TO_LABEL = {
    1: "Wake",
    2: "Stage 1",
    3: "Stage 2",
    4: "Stage 3",
    5: "REM",
}

APNEA_HYPOPNEA_EVENT_LABELS = {
    "resp_hypopnea",
    "resp_obstructiveapnea",
    "resp_centralapnea",
    "resp_mixedapnea",
}

STFT_CONFIG = {
    "n_fft": 256,
    "win_length": 256,
    "hop_length": 128,
    "center": False,
}

EVENT_TO_ID = {
    "Wake": 1, 
     "Stage 1": 2, 
     "Stage 2": 3, 
     "Stage 3": 4, 
     "Stage 4": 4, 
     "REM": 5,
}

LABEL_MAP = {
    "Sleep stage W": "Wake", 
    "Sleep stage N1": "Stage 1", 
    "Sleep stage N2": "Stage 2", 
    "Sleep stage N3": "Stage 3", 
    "Sleep stage R": "REM", 
    "W": "Wake", 
    "N1": "Stage 1", 
    "N2": "Stage 2", 
    "N3": "Stage 3", 
    "REM": "REM", 
    "wake": "Wake", 
    "nonrem1": "Stage 1", 
    "nonrem2": "Stage 2", 
    "nonrem3": "Stage 3", 
    "rem": "REM", 
}


# Define the channels in your dataset
ALL_CHANNELS = ['F3-M2',
 'F4-M1',
 'C3-M2',
 'C4-M1',
 'O1-M2',
 'O2-M1',
 'E1-M2',
 'Chin1-Chin2',
 'ABD',
 'CHEST',
 'AIRFLOW',
 'SaO2',
 'ECG']


CHANNEL_DATA = {
    "Respiratory": ["CHEST", "SaO2", "ABD"],
    "Sleep_Stages": ["C3-M2", "C4-M1", "O1-M2", "O2-M1", "E1-M2"],
    "EKG": ["ECG"],
    "EEG_STFT": ["C3-M2", "C4-M1", "O1-M2", "O2-M1", "E1-M2"],
    }


CHANNEL_DATA_IDS = {
    "Respiratory": [ALL_CHANNELS.index(item) for item in CHANNEL_DATA["Respiratory"]], 
    "Sleep_Stages": [ALL_CHANNELS.index(item) for item in CHANNEL_DATA["Sleep_Stages"]], 
    "EKG": [ALL_CHANNELS.index(item) for item in CHANNEL_DATA["EKG"]],
    "EEG_STFT": [ALL_CHANNELS.index(item) for item in CHANNEL_DATA["EEG_STFT"]],
 }

MODALITY_CHANNELS = {
    "respiratory": CHANNEL_DATA["Respiratory"],
    "sleep_stages": CHANNEL_DATA["Sleep_Stages"],
    "ekg": CHANNEL_DATA["EKG"],
    "eeg_stft": CHANNEL_DATA["EEG_STFT"],
}

MODALITY_IN_CHANNELS = {
    "respiratory": len(CHANNEL_DATA_IDS["Respiratory"]),
    "sleep_stages": len(CHANNEL_DATA_IDS["Sleep_Stages"]),
    "ekg": len(CHANNEL_DATA_IDS["EKG"]),
    "eeg_stft": len(CHANNEL_DATA_IDS["EEG_STFT"]) * (STFT_CONFIG["n_fft"] // 2 + 1),
}
