"""Utilities for exploring PhysioNet/CinC 2018 training data.

The helpers are intentionally read-only. They scan headers, HDF5 labels,
WFDB annotations, and selected signal windows for notebooks.
"""

from __future__ import annotations

import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Iterable

import h5py
import numpy as np
import pandas as pd


DEFAULT_TRAINING_PATH = r"E:\Data\CinC\training"
DEFAULT_CACHE_DIR = Path(__file__).resolve().parent / "cache"
DEFAULT_SAMPLING_RATE_HZ = 200
DEFAULT_EPOCH_SECONDS = 30

SLEEP_STAGE_ORDER = ["wake", "nonrem1", "nonrem2", "nonrem3", "rem", "undefined"]
SLEEP_STAGE_DISPLAY = {
    "wake": "Wake",
    "nonrem1": "N1",
    "nonrem2": "N2",
    "nonrem3": "N3",
    "rem": "REM",
    "undefined": "Undefined",
}
SLEEP_STAGE_CN = {
    "wake": "清醒",
    "nonrem1": "非快速眼动1期",
    "nonrem2": "非快速眼动2期",
    "nonrem3": "非快速眼动3期",
    "rem": "快速眼动期",
    "undefined": "未定义",
}

AROUSAL_VECTOR_MEANINGS = {
    -1.0: "不评分区域",
    0.0: "非觉醒区域",
    1.0: "目标觉醒区域",
}

RESPIRATORY_TYPE_MAP = {
    "resp_hypopnea": "hypopnea",
    "resp_obstructiveapnea": "obstructive_apnea",
    "resp_centralapnea": "central_apnea",
    "resp_mixedapnea": "mixed_apnea",
    "resp_partialobstructive": "partial_obstructive",
    "resp_hypoventilation": "hypoventilation",
    "resp_cheynestokesbreath": "cheyne_stokes_breath",
}
APNEA_RELATED_TYPES = {
    "hypopnea",
    "obstructive_apnea",
    "central_apnea",
    "mixed_apnea",
    "partial_obstructive",
}

SLEEPFM_CHANNEL_GROUPS = {
    "Respiratory": ["CHEST", "SaO2", "ABD"],
    "Sleep_Stages": ["C3-M2", "C4-M1", "O1-M2", "O2-M1", "E1-M2"],
    "EKG": ["ECG"],
}


def env_flag(name: str, default: bool = True) -> bool:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def get_notebook_config() -> dict:
    max_subjects = os.environ.get("CINC_MAX_SUBJECTS", "").strip()
    return {
        "training_path": os.environ.get("CINC_TRAINING_PATH", DEFAULT_TRAINING_PATH),
        "max_subjects": int(max_subjects) if max_subjects else None,
        "record_id": os.environ.get("CINC_RECORD_ID", "").strip() or None,
        "use_cache": env_flag("CINC_USE_CACHE", True),
        "cache_dir": DEFAULT_CACHE_DIR,
    }


def ensure_cache_dir(cache_dir: str | Path = DEFAULT_CACHE_DIR) -> Path:
    path = Path(cache_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_or_build_csv(
    cache_path: str | Path,
    use_cache: bool,
    builder: Callable[[], pd.DataFrame],
) -> pd.DataFrame:
    path = Path(cache_path)
    if use_cache and path.exists():
        return pd.read_csv(path)
    df = builder()
    ensure_cache_dir(path.parent)
    df.to_csv(path, index=False)
    return df


def _limit_records(df: pd.DataFrame, max_subjects: int | None) -> pd.DataFrame:
    if max_subjects is None or max_subjects < 0:
        return df
    return df.head(max_subjects).copy()


def discover_records(root: str | Path, max_subjects: int | None = None) -> pd.DataFrame:
    root_path = Path(root)
    rows = []
    for subject_dir in sorted(path for path in root_path.iterdir() if path.is_dir()):
        record_id = subject_dir.name
        expected = {
            f"{record_id}.mat",
            f"{record_id}.hea",
            f"{record_id}.arousal",
            f"{record_id}-arousal.mat",
        }
        files = sorted(path.name for path in subject_dir.iterdir() if path.is_file())
        extra_files = [name for name in files if name not in expected]
        signal_mat_path = subject_dir / f"{record_id}.mat"
        header_path = subject_dir / f"{record_id}.hea"
        wfdb_arousal_path = subject_dir / f"{record_id}.arousal"
        arousal_mat_path = subject_dir / f"{record_id}-arousal.mat"
        rows.append(
            {
                "record_id": record_id,
                "record_dir": str(subject_dir),
                "signal_mat_path": str(signal_mat_path),
                "header_path": str(header_path),
                "wfdb_arousal_path": str(wfdb_arousal_path),
                "arousal_mat_path": str(arousal_mat_path),
                "has_signal_mat": signal_mat_path.exists(),
                "has_header": header_path.exists(),
                "has_wfdb_arousal": wfdb_arousal_path.exists(),
                "has_arousal_mat": arousal_mat_path.exists(),
                "file_count": len(files),
                "extra_files": ";".join(extra_files),
            }
        )
    return _limit_records(pd.DataFrame(rows), max_subjects)


def parse_header(header_path: str | Path) -> dict:
    path = Path(header_path)
    lines = [line.strip() for line in path.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"Header file is empty: {path}")

    first = lines[0].split()
    if len(first) < 4:
        raise ValueError(f"Header first line has fewer than 4 fields: {path}")

    record_id = first[0]
    n_channels = int(first[1])
    sampling_rate_hz = float(first[2])
    if sampling_rate_hz.is_integer():
        sampling_rate_hz = int(sampling_rate_hz)
    n_samples = int(first[3])

    channels = []
    channel_units = {}
    for line in lines[1:]:
        parts = line.split()
        if len(parts) < 9:
            continue
        channel = parts[-1]
        channels.append(channel)
        channel_units[channel] = parts[2]

    duration_seconds = n_samples / float(sampling_rate_hz)
    return {
        "record_id": record_id,
        "n_channels": n_channels,
        "sampling_rate_hz": sampling_rate_hz,
        "n_samples": n_samples,
        "duration_seconds": duration_seconds,
        "duration_hours": duration_seconds / 3600.0,
        "channels": channels,
        "channel_units": channel_units,
    }


def attach_header_metadata(records: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for row in records.to_dict("records"):
        if not row.get("has_header", False):
            rows.append({**row, "header_error": "missing header"})
            continue
        try:
            header = parse_header(row["header_path"])
            rows.append({**row, **header, "header_error": ""})
        except Exception as exc:  # pragma: no cover - defensive notebook path
            rows.append({**row, "header_error": repr(exc)})
    return pd.DataFrame(rows)


def _stage_keys(group: h5py.Group) -> list[str]:
    keys = list(group.keys())
    ordered = [stage for stage in SLEEP_STAGE_ORDER if stage in keys]
    ordered.extend(sorted(key for key in keys if key not in ordered))
    return ordered


def _read_flat_dataset(dataset: h5py.Dataset) -> np.ndarray:
    return np.asarray(dataset[:]).reshape(-1)


def scan_sleep_stage_h5(records: pd.DataFrame | Iterable[dict], epoch_seconds: int = DEFAULT_EPOCH_SECONDS):
    records_df = pd.DataFrame(records)
    stage_rows = []
    quality_rows = []

    for row in records_df.to_dict("records"):
        record_id = row["record_id"]
        sampling_rate_hz = float(row.get("sampling_rate_hz", DEFAULT_SAMPLING_RATE_HZ))
        path = row["arousal_mat_path"]
        try:
            with h5py.File(path, "r") as h5:
                group = h5["data"]["sleep_stages"]
                keys = _stage_keys(group)
                total_samples = int(_read_flat_dataset(group[keys[0]]).shape[0]) if keys else 0
                coverage = np.zeros(total_samples, dtype=np.int16)

                for stage in keys:
                    values = _read_flat_dataset(group[stage])
                    sample_count = int(np.nansum(values))
                    coverage += values.astype(np.int16)
                    stage_rows.append(
                        {
                            "record_id": record_id,
                            "stage": stage,
                            "stage_display": SLEEP_STAGE_DISPLAY.get(stage, stage),
                            "stage_cn": SLEEP_STAGE_CN.get(stage, stage),
                            "sample_count": sample_count,
                            "seconds": sample_count / sampling_rate_hz,
                            "epoch_30s_approx": sample_count / sampling_rate_hz / epoch_seconds,
                            "sample_fraction": sample_count / total_samples if total_samples else np.nan,
                        }
                    )

                quality_rows.append(
                    {
                        "record_id": record_id,
                        "total_samples": total_samples,
                        "stage_keys": ";".join(keys),
                        "coverage_min": int(coverage.min()) if total_samples else np.nan,
                        "coverage_max": int(coverage.max()) if total_samples else np.nan,
                        "zero_label_samples": int(np.sum(coverage == 0)),
                        "multi_label_samples": int(np.sum(coverage > 1)),
                        "quality_error": "",
                    }
                )
        except Exception as exc:  # pragma: no cover - defensive notebook path
            quality_rows.append(
                {
                    "record_id": record_id,
                    "total_samples": np.nan,
                    "stage_keys": "",
                    "coverage_min": np.nan,
                    "coverage_max": np.nan,
                    "zero_label_samples": np.nan,
                    "multi_label_samples": np.nan,
                    "quality_error": repr(exc),
                }
            )

    return pd.DataFrame(stage_rows), pd.DataFrame(quality_rows)


def scan_arousal_vector(records: pd.DataFrame | Iterable[dict]) -> pd.DataFrame:
    records_df = pd.DataFrame(records)
    rows = []
    for row in records_df.to_dict("records"):
        sampling_rate_hz = float(row.get("sampling_rate_hz", DEFAULT_SAMPLING_RATE_HZ))
        try:
            with h5py.File(row["arousal_mat_path"], "r") as h5:
                values = _read_flat_dataset(h5["data"]["arousals"])
                unique_values, counts = np.unique(values[np.isfinite(values)], return_counts=True)
                total = int(np.sum(counts))
                for value, count in zip(unique_values, counts):
                    numeric_value = float(value)
                    rows.append(
                        {
                            "record_id": row["record_id"],
                            "arousal_value": numeric_value,
                            "meaning_cn": AROUSAL_VECTOR_MEANINGS.get(numeric_value, "未知"),
                            "sample_count": int(count),
                            "seconds": int(count) / sampling_rate_hz,
                            "sample_fraction": int(count) / total if total else np.nan,
                        }
                    )
        except Exception as exc:  # pragma: no cover - defensive notebook path
            rows.append(
                {
                    "record_id": row["record_id"],
                    "arousal_value": np.nan,
                    "meaning_cn": "读取失败",
                    "sample_count": np.nan,
                    "seconds": np.nan,
                    "sample_fraction": np.nan,
                    "error": repr(exc),
                }
            )
    return pd.DataFrame(rows)


def scan_wfdb_annotations(records: pd.DataFrame | Iterable[dict]):
    try:
        import wfdb
    except ImportError as exc:  # pragma: no cover - environment-specific
        raise ImportError("Install wfdb to parse .arousal annotation files: pip install wfdb") from exc

    records_df = pd.DataFrame(records)
    annotation_rows = []
    errors = []

    for row in records_df.to_dict("records"):
        record_id = row["record_id"]
        sampling_rate_hz = float(row.get("sampling_rate_hz", DEFAULT_SAMPLING_RATE_HZ))
        base = str(Path(row["wfdb_arousal_path"]).with_suffix(""))
        try:
            ann = wfdb.rdann(base, "arousal")
            for sample, symbol, aux_note in zip(ann.sample, ann.symbol, ann.aux_note):
                annotation_rows.append(
                    {
                        "record_id": record_id,
                        "sample": int(sample),
                        "time_sec": int(sample) / sampling_rate_hz,
                        "symbol": symbol,
                        "aux_note": str(aux_note),
                        "sampling_rate_hz": sampling_rate_hz,
                    }
                )
        except Exception as exc:  # pragma: no cover - defensive notebook path
            errors.append({"record_id": record_id, "wfdb_error": repr(exc)})

    annotations = pd.DataFrame(annotation_rows)
    if annotations.empty:
        counts = pd.DataFrame(columns=["aux_note", "count"])
    else:
        counts = (
            annotations.groupby("aux_note", dropna=False)
            .size()
            .reset_index(name="count")
            .sort_values("count", ascending=False)
            .reset_index(drop=True)
        )
    return annotations, counts, pd.DataFrame(errors)


def interval_label(aux_note: str) -> str:
    note = str(aux_note).strip()
    if note.startswith("("):
        note = note[1:]
    if note.endswith(")"):
        note = note[:-1]
    return note


def is_interval_start(aux_note: str) -> bool:
    note = str(aux_note).strip()
    return note.startswith("(") and not note.endswith(")")


def is_interval_end(aux_note: str) -> bool:
    note = str(aux_note).strip()
    return note.endswith(")") and not note.startswith("(")


def pair_interval_events(annotations: pd.DataFrame):
    interval_columns = [
        "record_id",
        "event_label",
        "event_group",
        "start_sample",
        "end_sample",
        "duration_samples",
        "start_sec",
        "end_sec",
        "duration_sec",
        "sampling_rate_hz",
        "start_aux_note",
        "end_aux_note",
    ]
    unmatched_columns = ["record_id", "event_label", "sample", "aux_note", "unmatched_side"]
    if annotations.empty:
        return pd.DataFrame(columns=interval_columns), pd.DataFrame(columns=unmatched_columns)

    interval_rows = []
    unmatched_rows = []
    for record_id, group in annotations.sort_values(["record_id", "sample"]).groupby("record_id"):
        open_starts: dict[str, list[dict]] = defaultdict(list)
        for row in group.to_dict("records"):
            note = str(row["aux_note"])
            label = interval_label(note)
            if is_interval_start(note):
                open_starts[label].append(row)
            elif is_interval_end(note):
                if open_starts[label]:
                    start = open_starts[label].pop(0)
                    sampling_rate_hz = float(row.get("sampling_rate_hz") or start.get("sampling_rate_hz") or DEFAULT_SAMPLING_RATE_HZ)
                    start_sample = int(start["sample"])
                    end_sample = int(row["sample"])
                    duration_samples = end_sample - start_sample
                    interval_rows.append(
                        {
                            "record_id": record_id,
                            "event_label": label,
                            "event_group": label.split("_", 1)[0] if "_" in label else "other",
                            "start_sample": start_sample,
                            "end_sample": end_sample,
                            "duration_samples": duration_samples,
                            "start_sec": start_sample / sampling_rate_hz,
                            "end_sec": end_sample / sampling_rate_hz,
                            "duration_sec": duration_samples / sampling_rate_hz,
                            "sampling_rate_hz": sampling_rate_hz,
                            "start_aux_note": str(start["aux_note"]),
                            "end_aux_note": note,
                        }
                    )
                else:
                    unmatched_rows.append(
                        {
                            "record_id": record_id,
                            "event_label": label,
                            "sample": int(row["sample"]),
                            "aux_note": note,
                            "unmatched_side": "end",
                        }
                    )

        for label, starts in open_starts.items():
            for start in starts:
                unmatched_rows.append(
                    {
                        "record_id": record_id,
                        "event_label": label,
                        "sample": int(start["sample"]),
                        "aux_note": str(start["aux_note"]),
                        "unmatched_side": "start",
                    }
                )

    return pd.DataFrame(interval_rows, columns=interval_columns), pd.DataFrame(unmatched_rows, columns=unmatched_columns)


def classify_respiratory_events(intervals: pd.DataFrame) -> pd.DataFrame:
    df = intervals.copy()
    if df.empty:
        for column in ["is_respiratory", "respiratory_type", "is_sleep_apnea_related"]:
            df[column] = []
        return df

    respiratory_types = []
    is_respiratory = []
    is_apnea_related = []
    for label in df["event_label"].astype(str):
        respiratory = label.startswith("resp_")
        event_type = RESPIRATORY_TYPE_MAP.get(label)
        if event_type is None:
            event_type = "other_respiratory" if respiratory else "non_respiratory"
        respiratory_types.append(event_type)
        is_respiratory.append(respiratory)
        is_apnea_related.append(event_type in APNEA_RELATED_TYPES)

    df["is_respiratory"] = is_respiratory
    df["respiratory_type"] = respiratory_types
    df["is_sleep_apnea_related"] = is_apnea_related
    return df


def summarize_respiratory_events(intervals: pd.DataFrame) -> pd.DataFrame:
    classified = classify_respiratory_events(intervals)
    respiratory = classified[classified["is_respiratory"]].copy()
    if respiratory.empty:
        return pd.DataFrame(
            columns=[
                "event_label",
                "respiratory_type",
                "event_count",
                "record_count",
                "total_duration_sec",
                "mean_duration_sec",
                "median_duration_sec",
            ]
        )
    return (
        respiratory.groupby(["event_label", "respiratory_type"], dropna=False)
        .agg(
            event_count=("event_label", "size"),
            record_count=("record_id", "nunique"),
            total_duration_sec=("duration_sec", "sum"),
            mean_duration_sec=("duration_sec", "mean"),
            median_duration_sec=("duration_sec", "median"),
        )
        .reset_index()
        .sort_values("event_count", ascending=False)
        .reset_index(drop=True)
    )


def stage_points_from_annotations(annotations: pd.DataFrame) -> pd.DataFrame:
    if annotations.empty:
        return pd.DataFrame(columns=["record_id", "sample", "time_sec", "sleep_stage"])
    stage_notes = {"W", "N1", "N2", "N3", "R"}
    rows = annotations[annotations["aux_note"].isin(stage_notes)].copy()
    rows = rows.rename(columns={"aux_note": "sleep_stage"})
    return rows[["record_id", "sample", "time_sec", "sleep_stage", "sampling_rate_hz"]].reset_index(drop=True)


def load_sleep_stage_epochs(arousal_mat_path: str | Path, sampling_rate_hz: float = DEFAULT_SAMPLING_RATE_HZ, epoch_seconds: int = DEFAULT_EPOCH_SECONDS) -> pd.DataFrame:
    with h5py.File(arousal_mat_path, "r") as h5:
        group = h5["data"]["sleep_stages"]
        keys = _stage_keys(group)
        arrays = [_read_flat_dataset(group[key]).astype(np.int16) for key in keys]
    matrix = np.vstack(arrays)
    coverage = matrix.sum(axis=0)
    label_idx = matrix.argmax(axis=0)
    epoch_samples = int(sampling_rate_hz * epoch_seconds)
    starts = np.arange(0, matrix.shape[1], epoch_samples, dtype=int)
    rows = []
    for epoch_index, start_sample in enumerate(starts):
        idx = int(label_idx[start_sample])
        stage = keys[idx]
        rows.append(
            {
                "epoch_index": epoch_index,
                "start_sample": int(start_sample),
                "start_sec": start_sample / sampling_rate_hz,
                "stage": stage,
                "stage_display": SLEEP_STAGE_DISPLAY.get(stage, stage),
                "stage_cn": SLEEP_STAGE_CN.get(stage, stage),
                "coverage": int(coverage[start_sample]),
            }
        )
    return pd.DataFrame(rows)


def select_record(records: pd.DataFrame, record_id: str | None = None) -> pd.Series:
    if records.empty:
        raise ValueError("No records available")
    if record_id:
        match = records[records["record_id"] == record_id]
        if match.empty:
            raise ValueError(f"Record not found: {record_id}")
        return match.iloc[0]
    return records.iloc[0]


def load_signal_sample(
    record: pd.Series | dict,
    channels: list[str] | None = None,
    start_sec: float = 0.0,
    duration_sec: float = 120.0,
) -> tuple[pd.DataFrame, dict]:
    from scipy.io import loadmat

    row = dict(record)
    header = parse_header(row["header_path"])
    sampling_rate_hz = float(header["sampling_rate_hz"])
    all_channels = header["channels"]
    selected_channels = channels or all_channels
    channel_indices = [all_channels.index(channel) for channel in selected_channels if channel in all_channels]
    if not channel_indices:
        raise ValueError("None of the requested channels exist in the record header")

    signal = loadmat(row["signal_mat_path"], variable_names=["val"])["val"]
    start_sample = max(0, int(start_sec * sampling_rate_hz))
    end_sample = min(signal.shape[1], start_sample + int(duration_sec * sampling_rate_hz))
    data = signal[channel_indices, start_sample:end_sample].T
    time_sec = np.arange(start_sample, end_sample) / sampling_rate_hz
    frame = pd.DataFrame(data, columns=[all_channels[index] for index in channel_indices])
    frame.insert(0, "time_sec", time_sec)
    metadata = {
        "record_id": row["record_id"],
        "sampling_rate_hz": sampling_rate_hz,
        "start_sample": start_sample,
        "end_sample": end_sample,
        "channels": [all_channels[index] for index in channel_indices],
    }
    return frame, metadata


def event_counts_by_record(intervals: pd.DataFrame) -> pd.DataFrame:
    if intervals.empty:
        return pd.DataFrame(columns=["record_id", "event_label", "event_count"])
    return (
        intervals.groupby(["record_id", "event_label"])
        .size()
        .reset_index(name="event_count")
        .sort_values(["record_id", "event_count"], ascending=[True, False])
        .reset_index(drop=True)
    )


def top_aux_notes(annotations: pd.DataFrame, n: int = 30) -> pd.DataFrame:
    if annotations.empty:
        return pd.DataFrame(columns=["aux_note", "count"])
    counts = Counter(annotations["aux_note"])
    return pd.DataFrame(counts.most_common(n), columns=["aux_note", "count"])
