"""Helpers for sleep apnea / hypopnea epoch labels."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable


APNEA_HYPOPNEA_EVENT_LABELS = {
    "resp_hypopnea",
    "resp_obstructiveapnea",
    "resp_centralapnea",
    "resp_mixedapnea",
}

CLASS_LABELS = ["Normal", "Apnea_Hypopnea"]
LABELS_DICT = {"Normal": 0, "Apnea_Hypopnea": 1}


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


def pair_interval_events(annotation_rows: Iterable[dict]) -> list[dict]:
    """Pair WFDB interval start/end annotation rows into event intervals."""
    intervals: list[dict] = []
    open_starts: dict[str, list[dict]] = defaultdict(list)

    for row in sorted(annotation_rows, key=lambda item: int(item["sample"])):
        aux_note = str(row.get("aux_note", ""))
        label = interval_label(aux_note)
        if is_interval_start(aux_note):
            open_starts[label].append(row)
            continue
        if is_interval_end(aux_note) and open_starts[label]:
            start = open_starts[label].pop(0)
            sampling_rate_hz = float(
                row.get("sampling_rate_hz")
                or start.get("sampling_rate_hz")
                or row.get("fs")
                or start.get("fs")
            )
            start_sample = int(start["sample"])
            end_sample = int(row["sample"])
            intervals.append(
                {
                    "event_label": label,
                    "start_sample": start_sample,
                    "end_sample": end_sample,
                    "start_sec": start_sample / sampling_rate_hz,
                    "end_sec": end_sample / sampling_rate_hz,
                    "duration_sec": (end_sample - start_sample) / sampling_rate_hz,
                }
            )

    return intervals


def compute_epoch_apnea_label(
    epoch_start_sec: float,
    epoch_end_sec: float,
    events: Iterable[dict],
    threshold_sec: float = 10.0,
) -> dict:
    apnea_hypopnea_duration_sec = 0.0
    for event in events:
        if str(event.get("event_label")) not in APNEA_HYPOPNEA_EVENT_LABELS:
            continue
        overlap = max(
            0.0,
            min(float(epoch_end_sec), float(event["end_sec"]))
            - max(float(epoch_start_sec), float(event["start_sec"])),
        )
        apnea_hypopnea_duration_sec += overlap

    apnea_hypopnea_duration_sec = round(apnea_hypopnea_duration_sec, 6)
    label = (
        "Apnea_Hypopnea"
        if apnea_hypopnea_duration_sec >= threshold_sec
        else "Normal"
    )
    return {
        "label": label,
        "label_id": LABELS_DICT[label],
        "apnea_hypopnea_duration_sec": apnea_hypopnea_duration_sec,
        "epoch_start_sec": float(epoch_start_sec),
        "epoch_end_sec": float(epoch_end_sec),
    }
