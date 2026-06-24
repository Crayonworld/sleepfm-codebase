import importlib
import pickle
import subprocess
import sys
import types
from pathlib import Path

import nbformat
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def test_apnea_label_uses_only_positive_events_and_ten_second_threshold():
    from sleepfm_apnea.apnea_labels import compute_epoch_apnea_label

    assert compute_epoch_apnea_label(0.0, 30.0, [])["label"] == "Normal"
    assert (
        compute_epoch_apnea_label(
            0.0,
            30.0,
            [{"event_label": "resp_hypopnea", "start_sec": 0.0, "end_sec": 9.9}],
        )["label"]
        == "Normal"
    )
    assert (
        compute_epoch_apnea_label(
            0.0,
            30.0,
            [{"event_label": "resp_hypopnea", "start_sec": 0.0, "end_sec": 10.0}],
        )["label"]
        == "Apnea_Hypopnea"
    )
    assert (
        compute_epoch_apnea_label(
            0.0,
            30.0,
            [{"event_label": "resp_partialobstructive", "start_sec": 0.0, "end_sec": 20.0}],
        )["label"]
        == "Normal"
    )


def test_apnea_label_accumulates_cross_boundary_positive_overlap():
    from sleepfm_apnea.apnea_labels import compute_epoch_apnea_label

    below_threshold = compute_epoch_apnea_label(
        30.0,
        60.0,
        [{"event_label": "resp_obstructiveapnea", "start_sec": 20.0, "end_sec": 39.99}],
    )
    at_threshold = compute_epoch_apnea_label(
        30.0,
        60.0,
        [{"event_label": "resp_obstructiveapnea", "start_sec": 20.0, "end_sec": 40.0}],
    )
    accumulated = compute_epoch_apnea_label(
        0.0,
        30.0,
        [
            {"event_label": "resp_centralapnea", "start_sec": 0.0, "end_sec": 4.0},
            {"event_label": "resp_mixedapnea", "start_sec": 10.0, "end_sec": 16.0},
        ],
    )

    assert below_threshold["label"] == "Normal"
    assert below_threshold["apnea_hypopnea_duration_sec"] == 9.99
    assert at_threshold["label"] == "Apnea_Hypopnea"
    assert accumulated["label"] == "Apnea_Hypopnea"
    assert accumulated["apnea_hypopnea_duration_sec"] == 10.0


def test_apnea_extraction_metadata_keeps_apnea_and_sleep_stage_labels(monkeypatch):
    repo_root = Path(__file__).resolve().parents[1]
    apnea_root = repo_root / "sleepfm_apnea"
    monkeypatch.syspath_prepend(str(apnea_root))

    extraction = importlib.import_module("sleepfm_apnea.0_extract_pretraining_data")

    metadata = extraction.build_epoch_label_metadata(
        0.0,
        30.0,
        [{"event_label": "resp_hypopnea", "start_sec": 5.0, "end_sec": 20.0}],
        sleep_stage_event_id=3,
    )

    assert metadata["label"] == "Apnea_Hypopnea"
    assert metadata["label_id"] == 1
    assert metadata["sleep_stage"] == "Stage 2"
    assert metadata["sleep_stage_id"] == 2
    assert metadata["sleep_stage_event_id"] == 3


def test_apnea_extraction_detects_existing_sleep_stage_metadata(tmp_path, monkeypatch):
    repo_root = Path(__file__).resolve().parents[1]
    apnea_root = repo_root / "sleepfm_apnea"
    monkeypatch.syspath_prepend(str(apnea_root))

    extraction = importlib.import_module("sleepfm_apnea.0_extract_pretraining_data")

    label_path = tmp_path / "tr03-0005.pickle"
    assert not extraction.labels_have_sleep_stage_metadata(label_path)

    with label_path.open("wb") as f:
        pickle.dump({"tr03-0005_0.npy": {"label": "Normal"}}, f)
    assert not extraction.labels_have_sleep_stage_metadata(label_path)

    with label_path.open("wb") as f:
        pickle.dump(
            {"tr03-0005_0.npy": {"label": "Normal", "sleep_stage": "Wake"}},
            f,
        )
    assert extraction.labels_have_sleep_stage_metadata(label_path)


def test_apnea_eval_can_select_sleep_stage_labels_from_dataset_metadata():
    eval_script = importlib.import_module("sleepfm_apnea.4_classification_eval_pretraining")

    metadata = {
        "label": "Normal",
        "label_id": 0,
        "sleep_stage": "REM",
        "sleep_stage_id": 4,
        "sleep_stage_event_id": 5,
    }

    class_labels, label_dict = eval_script.label_config("sleep_stage")

    assert eval_script.read_label(metadata, label_task="apnea") == "Normal"
    assert eval_script.read_label(metadata, label_task="sleep_stage") == "REM"
    assert class_labels == ["Wake", "Stage 1", "Stage 2", "Stage 3", "REM"]
    assert label_dict["REM"] == 4


def test_prepare_dataset_backfills_sleep_stage_labels_from_raw_h5(tmp_path, monkeypatch):
    import h5py

    fake_logger = types.SimpleNamespace(info=lambda *args, **kwargs: None)
    monkeypatch.setitem(sys.modules, "loguru", types.SimpleNamespace(logger=fake_logger))
    monkeypatch.syspath_prepend(str(REPO_ROOT / "sleepfm_apnea"))

    prepare_dataset = importlib.import_module("sleepfm_apnea.1_prepare_dataset")

    record_dir = tmp_path / "training" / "tr03-0005"
    record_dir.mkdir(parents=True)
    (record_dir / "tr03-0005.hea").write_text(
        "tr03-0005 1 2 12\n0 0 0 0 0 0 0 0 C3-M2\n",
        encoding="utf-8",
    )
    with h5py.File(record_dir / "tr03-0005-arousal.mat", "w") as h5:
        group = h5.create_group("data").create_group("sleep_stages")
        group.create_dataset("wake", data=np.array([[1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0]]))
        group.create_dataset("nonrem1", data=np.array([[0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]]))
        group.create_dataset("nonrem2", data=np.zeros((1, 12), dtype=int))
        group.create_dataset("nonrem3", data=np.zeros((1, 12), dtype=int))
        group.create_dataset("rem", data=np.zeros((1, 12), dtype=int))
        group.create_dataset("undefined", data=np.zeros((1, 12), dtype=int))

    labels = {
        "tr03-0005_0.npy": {
            "label": "Normal",
            "label_id": 0,
            "epoch_start_sec": 0.0,
            "epoch_end_sec": 3.0,
        }
    }

    changed = prepare_dataset.backfill_sleep_stage_labels(
        "tr03-0005",
        labels,
        tmp_path / "training",
    )

    assert changed is True
    assert labels["tr03-0005_0.npy"]["sleep_stage"] == "Wake"
    assert labels["tr03-0005_0.npy"]["sleep_stage_id"] == 0
    assert labels["tr03-0005_0.npy"]["sleep_stage_event_id"] == 1


def test_eeg_stft_transform_returns_effnet_ready_shape_and_finite_values():
    from sleepfm_apnea.apnea_features import eeg_stft_transform

    waveform = np.random.default_rng(42).normal(size=(5, 7680)).astype(np.float32)
    stft = eeg_stft_transform(waveform)

    assert stft.shape == (645, 59)
    assert stft.dtype == np.float32
    assert np.isfinite(stft).all()


def test_event_dataset_returns_four_modalities_in_config_order(tmp_path, monkeypatch):
    fake_torchvision = types.SimpleNamespace(
        datasets=types.SimpleNamespace(VisionDataset=object)
    )
    fake_logger = types.SimpleNamespace(info=lambda *args, **kwargs: None)
    monkeypatch.setitem(sys.modules, "torchvision", fake_torchvision)
    monkeypatch.setitem(sys.modules, "loguru", types.SimpleNamespace(logger=fake_logger))

    repo_root = Path(__file__).resolve().parents[1]
    apnea_root = repo_root / "sleepfm_apnea"
    model_root = apnea_root / "model"
    monkeypatch.syspath_prepend(str(apnea_root))
    monkeypatch.syspath_prepend(str(model_root))

    dataset_module = importlib.import_module("sleepfm_apnea.model.dataset")

    epoch_path = tmp_path / "epoch.npy"
    np.save(epoch_path, np.random.default_rng(7).normal(size=(13, 7680)).astype(np.float32))
    dataset_path = tmp_path / "dataset_events_-1.pickle"
    with dataset_path.open("wb") as f:
        pickle.dump(
            {
                "pretrain": [
                    (
                        str(epoch_path),
                        {"label": "Normal", "sleep_stage": "Stage 2"},
                    )
                ]
            },
            f,
        )

    dataset = dataset_module.EventDataset(
        str(dataset_path),
        split="pretrain",
        modality_type=["respiratory", "sleep_stages", "ekg", "eeg_stft"],
    )
    resp, sleep, ekg, eeg_stft = dataset[0]

    assert resp.shape == (3, 7680)
    assert sleep.shape == (5, 7680)
    assert ekg.shape == (1, 7680)
    assert eeg_stft.shape == (645, 59)

    supervised = dataset_module.EventDatasetSupervised(
        str(dataset_path),
        split="pretrain",
        modality_type="ekg",
        label_task="sleep_stage",
    )
    _, label_id = supervised[0]
    assert label_id == 2


def test_sleepfm_apnea_notebooks_are_valid_and_keep_chinese_text():
    notebook_paths = sorted(
        (Path(__file__).resolve().parents[1] / "notebooks" / "sleepfm_apnea").glob(
            "*.ipynb"
        )
    )

    assert [path.name for path in notebook_paths] == [
        "00_config_and_data_check.ipynb",
        "01_extract_epochs_and_label_qc.ipynb",
        "02_prepare_split_qc.ipynb",
        "03_stft_branch_debug.ipynb",
        "04_pretrain_monitor.ipynb",
        "05_embedding_and_eval.ipynb",
        "06_modality_embedding_combo_eval.ipynb",
    ]

    for path in notebook_paths:
        notebook = nbformat.read(path, as_version=4)
        sources = "\n".join(cell.source for cell in notebook.cells)
        assert any("\u4e00" <= char <= "\u9fff" for char in sources)
        assert "?" not in sources
        assert "???" not in sources


def test_sleepfm_apnea_notebooks_gate_long_pipeline_steps():
    notebook_paths = sorted(
        (Path(__file__).resolve().parents[1] / "notebooks" / "sleepfm_apnea").glob(
            "*.ipynb"
        )
    )

    for path in notebook_paths:
        notebook = nbformat.read(path, as_version=4)
        sources = "\n".join(cell.source for cell in notebook.cells)
        if "RUN_LONG_STEPS" in sources:
            assert "RUN_LONG_STEPS = False" in sources or "RUN_LONG_STEPS = True" in sources
            assert "if RUN_LONG_STEPS:" in sources


def test_sleepfm_apnea_notebooks_are_configured_for_300_subject_experiment():
    notebook_dir = REPO_ROOT / "notebooks" / "sleepfm_apnea"
    notebook_sources = {
        path.name: "\n".join(cell.source for cell in nbformat.read(path, as_version=4).cells)
        for path in [
            notebook_dir / "01_extract_epochs_and_label_qc.ipynb",
            notebook_dir / "02_prepare_split_qc.ipynb",
            notebook_dir / "04_pretrain_monitor.ipynb",
            notebook_dir / "05_embedding_and_eval.ipynb",
        ]
    }

    dataset_dir_line = 'DATASET_DIR = PROJECT_ROOT / "datasets" / "cinc_sleep_apnea_300"'
    for source in notebook_sources.values():
        assert dataset_dir_line in source

    assert '"--num_files", "300"' in notebook_sources["01_extract_epochs_and_label_qc.ipynb"]
    assert '"--test_size", "30"' in notebook_sources["02_prepare_split_qc.ipynb"]


def test_pretrain_monitor_handles_empty_training_log(tmp_path, capsys):
    import matplotlib
    import pandas as pd

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    notebook_path = REPO_ROOT / "notebooks" / "sleepfm_apnea" / "04_pretrain_monitor.ipynb"
    notebook = nbformat.read(notebook_path, as_version=4)
    log_cell = next(cell.source for cell in notebook.cells if "log_files = sorted" in cell.source)

    log_dir = tmp_path / "log"
    log_dir.mkdir()
    (log_dir / "empty.tsv").write_text("Epoch\tSplit\tTotal Loss\n", encoding="utf-8")

    namespace = {
        "OUTPUT_DIR": tmp_path,
        "pd": pd,
        "plt": plt,
        "display": lambda *args, **kwargs: None,
    }
    exec(log_cell, namespace)

    captured = capsys.readouterr()
    assert "No training rows in latest log yet" in captured.out


def test_config_notebook_imports_config_when_kernel_cwd_is_notebook_dir():
    notebook_path = REPO_ROOT / "notebooks" / "sleepfm_apnea" / "00_config_and_data_check.ipynb"
    script = f"""
import nbformat
from pathlib import Path

notebook = nbformat.read(Path({str(notebook_path)!r}), as_version=4)
exec(notebook.cells[1].source)
"""

    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=notebook_path.parent,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr


def test_sleepfm_apnea_runtime_dependencies_include_wfdb():
    extraction_script = (REPO_ROOT / "sleepfm_apnea" / "0_extract_pretraining_data.py").read_text(
        encoding="utf-8"
    )
    requirements = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").lower()

    assert "import wfdb" in extraction_script
    assert any(line.partition("==")[0].strip() == "wfdb" for line in requirements.splitlines())


def test_cinc_record_discovery_skips_metadata_files(tmp_path):
    from sleepfm_apnea.cinc_files import discover_cinc_record_dirs

    (tmp_path / "MD5SUMS").write_text("checksum metadata\n", encoding="utf-8")
    (tmp_path / "RECORDS").write_text("record index\n", encoding="utf-8")
    valid_record = tmp_path / "tr03-0005"
    valid_record.mkdir()
    for name in [
        "tr03-0005.hea",
        "tr03-0005.mat",
        "tr03-0005.arousal",
        "tr03-0005-arousal.mat",
    ]:
        (valid_record / name).write_text("", encoding="utf-8")

    incomplete_record = tmp_path / "tr03-0029"
    incomplete_record.mkdir()
    (incomplete_record / "tr03-0029.hea").write_text("", encoding="utf-8")

    assert discover_cinc_record_dirs(tmp_path) == [valid_record]


def test_pretrain_resolve_device_fails_when_cuda_is_requested_but_unavailable(monkeypatch):
    repo_root = Path(__file__).resolve().parents[1]
    apnea_root = repo_root / "sleepfm_apnea"
    model_root = apnea_root / "model"
    monkeypatch.syspath_prepend(str(apnea_root))
    monkeypatch.syspath_prepend(str(model_root))

    pretrain = importlib.import_module("sleepfm_apnea.2_pretrain")
    monkeypatch.setattr(pretrain.torch.cuda, "is_available", lambda: False)

    try:
        pretrain.resolve_device("cuda")
    except RuntimeError as exc:
        assert "CUDA was requested" in str(exc)
    else:
        raise AssertionError("resolve_device('cuda') should fail when CUDA is unavailable")


def test_pretrain_progress_unit_defaults_to_epoch(monkeypatch):
    repo_root = Path(__file__).resolve().parents[1]
    apnea_root = repo_root / "sleepfm_apnea"
    model_root = apnea_root / "model"
    monkeypatch.syspath_prepend(str(apnea_root))
    monkeypatch.syspath_prepend(str(model_root))

    pretrain = importlib.import_module("sleepfm_apnea.2_pretrain")
    monkeypatch.setattr(sys, "argv", ["2_pretrain.py"])

    assert pretrain.parse_args().progress_unit == "epoch"


def test_pretrain_notebook_requests_cuda_explicitly():
    notebook = nbformat.read(
        REPO_ROOT / "notebooks" / "sleepfm_apnea" / "04_pretrain_monitor.ipynb",
        as_version=4,
    )
    sources = "\n".join(cell.source for cell in notebook.cells)

    assert '"--device", "cuda"' in sources


def test_pretrain_notebook_uses_epoch_level_progress():
    notebook = nbformat.read(
        REPO_ROOT / "notebooks" / "sleepfm_apnea" / "04_pretrain_monitor.ipynb",
        as_version=4,
    )
    sources = "\n".join(cell.source for cell in notebook.cells)

    assert '"--progress_unit", "epoch"' in sources
