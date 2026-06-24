from pathlib import Path


def discover_cinc_record_dirs(raw_data_dir):
    raw_data_dir = Path(raw_data_dir)
    record_dirs = []

    for path in sorted(raw_data_dir.iterdir()):
        if not path.is_dir():
            continue
        if path.name in {"RECORDS", "ANNOTATORS"}:
            continue
        if len(list(path.iterdir())) != 4:
            continue
        record_dirs.append(path)

    return record_dirs
