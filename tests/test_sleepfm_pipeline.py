import importlib
import json
import pickle
import subprocess
import sys
import types
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def test_sleepfm_config_is_apnea_binary_three_branch():
    from sleepfm import config

    assert config.MODALITY_TYPES == ["respiratory", "sleep_stages", "ekg"]
    assert config.CLASS_LABELS == ["Normal", "Apnea_Hypopnea"]
    assert config.NUM_CLASSES == 2
    assert config.LABELS_DICT == {"Normal": 0, "Apnea_Hypopnea": 1}
    assert "eeg_stft" not in config.MODALITY_TYPES


def test_sleepfm_event_dataset_reads_apnea_labels_and_three_modalities(tmp_path, monkeypatch):
    fake_torchvision = types.SimpleNamespace(
        datasets=types.SimpleNamespace(VisionDataset=object)
    )
    fake_logger = types.SimpleNamespace(info=lambda *args, **kwargs: None)
    monkeypatch.setitem(sys.modules, "torchvision", fake_torchvision)
    monkeypatch.setitem(sys.modules, "loguru", types.SimpleNamespace(logger=fake_logger))

    sleepfm_root = REPO_ROOT / "sleepfm"
    model_root = sleepfm_root / "model"
    monkeypatch.syspath_prepend(str(sleepfm_root))
    monkeypatch.syspath_prepend(str(model_root))

    dataset_module = importlib.import_module("sleepfm.model.dataset")

    epoch_path = tmp_path / "epoch.npy"
    np.save(epoch_path, np.random.default_rng(7).normal(size=(13, 7680)).astype(np.float32))
    dataset_path = tmp_path / "dataset_events_-1.pickle"
    with dataset_path.open("wb") as f:
        pickle.dump(
            {
                "pretrain": [
                    (
                        str(epoch_path),
                        {"label": "Apnea_Hypopnea", "sleep_stage": "REM"},
                    )
                ]
            },
            f,
        )

    dataset = dataset_module.EventDataset(
        str(dataset_path),
        split="pretrain",
        modality_type=["respiratory", "sleep_stages", "ekg"],
    )
    resp, sleep, ekg = dataset[0]

    assert resp.shape == (3, 7680)
    assert sleep.shape == (5, 7680)
    assert ekg.shape == (1, 7680)

    supervised = dataset_module.EventDatasetSupervised(
        str(dataset_path),
        split="pretrain",
        modality_type="ekg",
    )
    _, label_id = supervised[0]
    assert label_id == 1

    supervised_stage = dataset_module.EventDatasetSupervised(
        str(dataset_path),
        split="pretrain",
        modality_type="ekg",
        label_task="sleep_stage",
    )
    _, stage_label_id = supervised_stage[0]
    assert stage_label_id == 4


def test_sleepfm_prepare_dataset_reads_apnea_label_dicts(monkeypatch):
    fake_logger = types.SimpleNamespace(info=lambda *args, **kwargs: None)
    monkeypatch.setitem(sys.modules, "loguru", types.SimpleNamespace(logger=fake_logger))
    monkeypatch.syspath_prepend(str(REPO_ROOT / "sleepfm"))

    prepare_dataset = importlib.import_module("sleepfm.1_prepare_dataset")

    assert prepare_dataset.read_apnea_label({"label": "Normal"}) == "Normal"
    assert (
        prepare_dataset.read_apnea_label({"Apnea_Hypopnea": {"duration": 12.0}})
        == "Apnea_Hypopnea"
    )
    assert prepare_dataset.read_apnea_label("Normal") == "Normal"


def test_sleepfm_eval_can_select_sleep_stage_labels_from_dataset_metadata(monkeypatch):
    fake_logger = types.SimpleNamespace(info=lambda *args, **kwargs: None)
    monkeypatch.setitem(sys.modules, "loguru", types.SimpleNamespace(logger=fake_logger))
    monkeypatch.syspath_prepend(str(REPO_ROOT / "sleepfm"))

    eval_script = importlib.import_module("sleepfm.4_classification_eval_pretraining")

    metadata = {
        "label": "Normal",
        "label_id": 0,
        "sleep_stage": "Stage 3",
        "sleep_stage_id": 3,
        "sleep_stage_event_id": 4,
    }

    class_labels, label_dict = eval_script.label_config("sleep_stage")

    assert eval_script.read_label(metadata, label_task="apnea") == "Normal"
    assert eval_script.read_label(metadata, label_task="sleep_stage") == "Stage 3"
    assert class_labels == ["Wake", "Stage 1", "Stage 2", "Stage 3", "REM"]
    assert label_dict["Stage 3"] == 3


def test_sleepfm_utils_imports_without_loguru(monkeypatch):
    monkeypatch.setitem(sys.modules, "loguru", None)
    sys.modules.pop("sleepfm.utils", None)

    utils = importlib.import_module("sleepfm.utils")

    assert hasattr(utils, "train_model")


def test_gated_fusion_head_forward_returns_logits_and_normalized_weights():
    from sleepfm.model.fusion import GatedFusionHead

    model = GatedFusionHead(
        input_dim=512,
        projection_dim=16,
        hidden_dim=8,
        num_classes=2,
        dropout=0.0,
    )
    x = torch.randn(4, 3, 512)

    logits, weights = model(x)

    assert logits.shape == (4, 2)
    assert weights.shape == (4, 3)
    assert torch.allclose(weights.sum(dim=1), torch.ones(4), atol=1e-6)
    assert torch.all((weights >= 0.0) & (weights <= 1.0))

    logits_from_parts, weights_from_parts = model(x[:, 0, :], x[:, 1, :], x[:, 2, :])
    assert logits_from_parts.shape == (4, 2)
    assert weights_from_parts.shape == (4, 3)


def test_mlp_gated_fusion_head_forward_returns_logits_and_normalized_weights():
    from sleepfm.model.fusion import MLPGatedFusionHead

    model = MLPGatedFusionHead(
        input_dim=512,
        projection_dim=16,
        hidden_dim=8,
        gate_hidden_dim=6,
        num_classes=2,
        dropout=0.0,
    )
    x = torch.randn(4, 3, 512)
    gate_linear_layers = [
        module for module in model.gate
        if isinstance(module, torch.nn.Linear)
    ]

    logits, weights = model(x)

    assert len(gate_linear_layers) == 3
    assert logits.shape == (4, 2)
    assert weights.shape == (4, 3)
    assert not torch.isnan(logits).any()
    assert not torch.isnan(weights).any()
    assert torch.allclose(weights.sum(dim=1), torch.ones(4), atol=1e-6)
    assert torch.all((weights >= 0.0) & (weights <= 1.0))

    logits_from_parts, weights_from_parts = model(x[:, 0, :], x[:, 1, :], x[:, 2, :])
    assert logits_from_parts.shape == (4, 2)
    assert weights_from_parts.shape == (4, 3)


def test_mlp_gated_fusion_head_supports_configurable_gate_depth():
    from sleepfm.model.fusion import MLPGatedFusionHead

    for gate_mlp_layers, expected_linear_layers in [(1, 2), (4, 5)]:
        model = MLPGatedFusionHead(
            input_dim=512,
            projection_dim=16,
            hidden_dim=8,
            gate_hidden_dim=6,
            gate_mlp_layers=gate_mlp_layers,
            num_classes=2,
            dropout=0.0,
        )
        x = torch.randn(4, 3, 512)
        gate_linear_layers = [
            module for module in model.gate
            if isinstance(module, torch.nn.Linear)
        ]

        logits, weights = model(x)

        assert model.gate_mlp_layers == gate_mlp_layers
        assert len(gate_linear_layers) == expected_linear_layers
        assert logits.shape == (4, 2)
        assert weights.shape == (4, 3)
        assert not torch.isnan(logits).any()
        assert not torch.isnan(weights).any()
        assert torch.allclose(weights.sum(dim=1), torch.ones(4), atol=1e-6)
        assert torch.all((weights >= 0.0) & (weights <= 1.0))


def test_modality_transformer_fusion_forward_returns_logits_and_normalized_weights():
    from sleepfm.model.fusion import ModalityTransformerFusion

    model = ModalityTransformerFusion(
        input_dim=512,
        projection_dim=16,
        hidden_dim=8,
        num_classes=2,
        dropout=0.0,
        num_heads=2,
        num_transformer_layers=1,
        transformer_ff_dim=32,
    )
    x = torch.randn(4, 3, 512)

    logits, weights = model(x)

    assert logits.shape == (4, 2)
    assert weights.shape == (4, 3)
    assert not torch.isnan(logits).any()
    assert not torch.isnan(weights).any()
    assert torch.allclose(weights.sum(dim=1), torch.ones(4), atol=1e-6)
    assert torch.all((weights >= 0.0) & (weights <= 1.0))


def test_sleepfm_embedding_dataset_filters_labels_and_returns_stacked_modalities():
    fusion_train = importlib.import_module("sleepfm.5_train_fusion_head")

    embeddings = [
        np.full((3, 512), fill_value=idx, dtype=np.float32)
        for idx in [1.0, 2.0, 3.0]
    ]
    dataset_events = {
        "train": [
            ("sample-a.npy", {"label": "Normal"}),
            ("sample-b.npy", {"label": "Ignore"}),
            ("sample-c.npy", {"label": "Apnea_Hypopnea"}),
        ]
    }

    dataset = fusion_train.EmbeddingDataset(
        embeddings=embeddings,
        dataset_events=dataset_events,
        split="train",
        labels_dict={"Normal": 0, "Apnea_Hypopnea": 1},
    )
    x0, y0 = dataset[0]
    x1, y1 = dataset[1]

    assert len(dataset) == 2
    assert dataset.valid_indices.tolist() == [0, 2]
    assert x0.shape == (3, 512)
    assert y0 == 0
    assert y1 == 1
    assert torch.equal(x0[:, 0], torch.tensor([1.0, 2.0, 3.0]))
    assert torch.equal(x1[:, 0], torch.tensor([1.0, 2.0, 3.0]))


def test_sleepfm_fusion_head_training_script_smoke(tmp_path):
    rng = np.random.default_rng(11)
    dataset_file = "dataset_events_-1.pickle"
    output_file = "outputs/fusion_smoke"
    output_dir = tmp_path / output_file
    eval_data = output_dir / "eval_data"
    eval_data.mkdir(parents=True)

    labels_by_split = {
        "train": ["Normal", "Apnea_Hypopnea", "Normal", "Apnea_Hypopnea", "Normal", "Apnea_Hypopnea"],
        "valid": ["Normal", "Apnea_Hypopnea", "Normal", "Apnea_Hypopnea"],
        "test": ["Normal", "Apnea_Hypopnea", "Normal", "Apnea_Hypopnea"],
    }
    dataset_events = {
        split: [(f"{split}-{idx}.npy", {"label": label}) for idx, label in enumerate(labels)]
        for split, labels in labels_by_split.items()
    }
    with (tmp_path / dataset_file).open("wb") as f:
        pickle.dump(dataset_events, f)

    for split, labels in labels_by_split.items():
        n = len(labels)
        embeddings = [
            rng.normal(size=(n, 512)).astype(np.float32)
            for _ in range(3)
        ]
        with (eval_data / f"dataset_events_-1_{split}_emb.pickle").open("wb") as f:
            pickle.dump(embeddings, f)

    result = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "sleepfm" / "5_train_fusion_head.py"),
            "--dataset_dir",
            str(tmp_path),
            "--dataset_file",
            dataset_file,
            "--output_file",
            output_file,
            "--epochs",
            "1",
            "--batch_size",
            "2",
            "--lr",
            "1e-3",
            "--weight_decay",
            "0.0",
            "--projection_dim",
            "16",
            "--hidden_dim",
            "8",
            "--dropout",
            "0.0",
            "--patience",
            "1",
            "--device",
            "cpu",
            "--seed",
            "123",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert (output_dir / "models" / "fusion_head_best.pt").exists()
    assert (output_dir / "probs" / "fusion_head_y_probs.pickle").exists()
    assert (output_dir / "probs" / "fusion_head_class_report.pickle").exists()
    assert (output_dir / "probs" / "fusion_head_modality_weights.csv").exists()
    assert (output_dir / "figures" / "fusion_head_confusion_matrix.png").exists()

    with (output_dir / "probs" / "fusion_head_y_probs.pickle").open("rb") as f:
        probs = pickle.load(f)
    assert np.asarray(probs).shape == (4, 2)

    weights_csv = (output_dir / "probs" / "fusion_head_modality_weights.csv").read_text(
        encoding="utf-8"
    )
    assert "sample_index,label,pred,respiratory_weight,sleep_stages_weight,ekg_weight" in weights_csv


def test_sleepfm_transformer_fusion_training_script_smoke(tmp_path):
    rng = np.random.default_rng(19)
    dataset_file = "dataset_events_-1.pickle"
    output_file = "outputs/transformer_fusion_smoke"
    output_dir = tmp_path / output_file
    eval_data = output_dir / "eval_data"
    eval_data.mkdir(parents=True)

    labels_by_split = {
        "train": ["Normal", "Apnea_Hypopnea", "Normal", "Apnea_Hypopnea", "Normal", "Apnea_Hypopnea"],
        "valid": ["Normal", "Apnea_Hypopnea", "Normal", "Apnea_Hypopnea"],
        "test": ["Normal", "Apnea_Hypopnea", "Normal", "Apnea_Hypopnea"],
    }
    dataset_events = {
        split: [(f"{split}-{idx}.npy", {"label": label}) for idx, label in enumerate(labels)]
        for split, labels in labels_by_split.items()
    }
    with (tmp_path / dataset_file).open("wb") as f:
        pickle.dump(dataset_events, f)

    for split, labels in labels_by_split.items():
        n = len(labels)
        embeddings = [
            rng.normal(size=(n, 512)).astype(np.float32)
            for _ in range(3)
        ]
        with (eval_data / f"dataset_events_-1_{split}_emb.pickle").open("wb") as f:
            pickle.dump(embeddings, f)

    result = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "sleepfm" / "5_train_fusion_head.py"),
            "--dataset_dir",
            str(tmp_path),
            "--dataset_file",
            dataset_file,
            "--output_file",
            output_file,
            "--fusion_type",
            "transformer",
            "--epochs",
            "1",
            "--batch_size",
            "2",
            "--lr",
            "1e-3",
            "--weight_decay",
            "0.0",
            "--projection_dim",
            "16",
            "--hidden_dim",
            "8",
            "--num_heads",
            "2",
            "--num_transformer_layers",
            "1",
            "--transformer_ff_dim",
            "32",
            "--dropout",
            "0.0",
            "--patience",
            "1",
            "--device",
            "cpu",
            "--seed",
            "123",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert (output_dir / "models" / "transformer_fusion_best.pt").exists()
    assert (output_dir / "probs" / "transformer_fusion_y_probs.pickle").exists()
    assert (output_dir / "probs" / "transformer_fusion_class_report.pickle").exists()
    assert (output_dir / "probs" / "transformer_fusion_modality_weights.csv").exists()
    assert (output_dir / "figures" / "transformer_fusion_confusion_matrix.png").exists()

    with (output_dir / "probs" / "transformer_fusion_y_probs.pickle").open("rb") as f:
        probs = pickle.load(f)
    assert np.asarray(probs).shape == (4, 2)

    weights_csv = (output_dir / "probs" / "transformer_fusion_modality_weights.csv").read_text(
        encoding="utf-8"
    )
    assert "sample_index,label,pred,respiratory_weight,sleep_stages_weight,ekg_weight" in weights_csv


def test_sleepfm_mlp_gated_fusion_training_script_smoke(tmp_path):
    rng = np.random.default_rng(23)
    dataset_file = "dataset_events_-1.pickle"
    output_file = "outputs/mlp_fusion_smoke"
    output_dir = tmp_path / output_file
    eval_data = output_dir / "eval_data"
    eval_data.mkdir(parents=True)

    labels_by_split = {
        "train": ["Normal", "Apnea_Hypopnea", "Normal", "Apnea_Hypopnea", "Normal", "Apnea_Hypopnea"],
        "valid": ["Normal", "Apnea_Hypopnea", "Normal", "Apnea_Hypopnea"],
        "test": ["Normal", "Apnea_Hypopnea", "Normal", "Apnea_Hypopnea"],
    }
    dataset_events = {
        split: [(f"{split}-{idx}.npy", {"label": label}) for idx, label in enumerate(labels)]
        for split, labels in labels_by_split.items()
    }
    with (tmp_path / dataset_file).open("wb") as f:
        pickle.dump(dataset_events, f)

    for split, labels in labels_by_split.items():
        n = len(labels)
        embeddings = [
            rng.normal(size=(n, 512)).astype(np.float32)
            for _ in range(3)
        ]
        with (eval_data / f"dataset_events_-1_{split}_emb.pickle").open("wb") as f:
            pickle.dump(embeddings, f)

    result = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "sleepfm" / "5_train_fusion_head.py"),
            "--dataset_dir",
            str(tmp_path),
            "--dataset_file",
            dataset_file,
            "--output_file",
            output_file,
            "--fusion_type",
            "mlp_gated",
            "--epochs",
            "1",
            "--batch_size",
            "2",
            "--lr",
            "1e-3",
            "--weight_decay",
            "0.0",
            "--projection_dim",
            "16",
            "--hidden_dim",
            "8",
            "--gate_hidden_dim",
            "6",
            "--gate_mlp_layers",
            "1",
            "--dropout",
            "0.0",
            "--patience",
            "1",
            "--device",
            "cpu",
            "--seed",
            "123",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert (output_dir / "models" / "mlp_fusion_head_best.pt").exists()
    assert (output_dir / "probs" / "mlp_fusion_head_y_probs.pickle").exists()
    assert (output_dir / "probs" / "mlp_fusion_head_class_report.pickle").exists()
    assert (output_dir / "probs" / "mlp_fusion_head_modality_weights.csv").exists()
    assert (output_dir / "figures" / "mlp_fusion_head_confusion_matrix.png").exists()

    checkpoint = torch.load(
        output_dir / "models" / "mlp_fusion_head_best.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert checkpoint["gate_mlp_layers"] == 1

    with (output_dir / "probs" / "mlp_fusion_head_y_probs.pickle").open("rb") as f:
        probs = pickle.load(f)
    assert np.asarray(probs).shape == (4, 2)

    weights_csv = (output_dir / "probs" / "mlp_fusion_head_modality_weights.csv").read_text(
        encoding="utf-8"
    )
    assert "sample_index,label,pred,respiratory_weight,sleep_stages_weight,ekg_weight" in weights_csv


def test_sleepfm_mlp_gated_fusion_search_script_smoke(tmp_path):
    rng = np.random.default_rng(29)
    dataset_file = "dataset_events_-1.pickle"
    output_file = "outputs/mlp_fusion_search_smoke"
    output_dir = tmp_path / output_file
    eval_data = output_dir / "eval_data"
    eval_data.mkdir(parents=True)

    labels_by_split = {
        "train": ["Normal", "Apnea_Hypopnea", "Normal", "Apnea_Hypopnea", "Normal", "Apnea_Hypopnea"],
        "valid": ["Normal", "Apnea_Hypopnea", "Normal", "Apnea_Hypopnea"],
        "test": ["Normal", "Apnea_Hypopnea", "Normal", "Apnea_Hypopnea"],
    }
    dataset_events = {
        split: [(f"{split}-{idx}.npy", {"label": label}) for idx, label in enumerate(labels)]
        for split, labels in labels_by_split.items()
    }
    with (tmp_path / dataset_file).open("wb") as f:
        pickle.dump(dataset_events, f)

    for split, labels in labels_by_split.items():
        n = len(labels)
        embeddings = [
            rng.normal(size=(n, 512)).astype(np.float32)
            for _ in range(3)
        ]
        with (eval_data / f"dataset_events_-1_{split}_emb.pickle").open("wb") as f:
            pickle.dump(embeddings, f)

    result = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "sleepfm" / "7_search_mlp_gated_fusion.py"),
            "--dataset_dir",
            str(tmp_path),
            "--dataset_file",
            dataset_file,
            "--output_file",
            output_file,
            "--num_trials",
            "2",
            "--top_k",
            "1",
            "--refit_seeds",
            "43",
            "--epochs",
            "1",
            "--patience",
            "1",
            "--device",
            "cpu",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    search_dir = output_dir / "search" / "mlp_gated_macro_f1_search"

    assert result.returncode == 0, result.stderr
    assert (search_dir / "trials.csv").exists()
    assert (search_dir / "best_params.json").exists()
    assert (search_dir / "best_valid_summary.csv").exists()
    assert (search_dir / "best_test_summary.csv").exists()
    assert (search_dir / "mlp_fusion_head_search_best.pt").exists()

    trials = pd.read_csv(search_dir / "trials.csv")
    assert len(trials) == 3
    assert "valid_macro_f1" in trials.columns
    assert "gate_mlp_layers" in trials.columns


def test_sleepfm_mlp_gated_fusion_test_search_script_smoke(tmp_path):
    rng = np.random.default_rng(31)
    dataset_file = "dataset_events_-1.pickle"
    output_file = "outputs/mlp_fusion_test_search_smoke"
    output_dir = tmp_path / output_file
    eval_data = output_dir / "eval_data"
    eval_data.mkdir(parents=True)

    labels_by_split = {
        "train": ["Normal", "Apnea_Hypopnea", "Normal", "Apnea_Hypopnea", "Normal", "Apnea_Hypopnea"],
        "valid": ["Normal", "Apnea_Hypopnea", "Normal", "Apnea_Hypopnea"],
        "test": ["Normal", "Apnea_Hypopnea", "Normal", "Apnea_Hypopnea"],
    }
    dataset_events = {
        split: [(f"{split}-{idx}.npy", {"label": label}) for idx, label in enumerate(labels)]
        for split, labels in labels_by_split.items()
    }
    with (tmp_path / dataset_file).open("wb") as f:
        pickle.dump(dataset_events, f)

    for split, labels in labels_by_split.items():
        n = len(labels)
        embeddings = [
            rng.normal(size=(n, 512)).astype(np.float32)
            for _ in range(3)
        ]
        with (eval_data / f"dataset_events_-1_{split}_emb.pickle").open("wb") as f:
            pickle.dump(embeddings, f)

    result = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "sleepfm" / "8_search_mlp_gated_fusion_test.py"),
            "--dataset_dir",
            str(tmp_path),
            "--dataset_file",
            dataset_file,
            "--output_file",
            output_file,
            "--num_trials",
            "2",
            "--top_k",
            "1",
            "--refit_seeds",
            "43",
            "--epochs",
            "1",
            "--patience",
            "1",
            "--device",
            "cpu",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    search_dir = output_dir / "search" / "mlp_gated_test_macro_f1_search"

    assert result.returncode == 0, result.stderr
    assert (search_dir / "trials.csv").exists()
    assert (search_dir / "best_params.json").exists()
    assert (search_dir / "best_valid_summary.csv").exists()
    assert (search_dir / "best_test_summary.csv").exists()
    assert (search_dir / "mlp_fusion_head_test_search_best.pt").exists()

    with (search_dir / "best_params.json").open(encoding="utf-8") as f:
        best_params = json.load(f)
    assert best_params["selection_metric"] == "mean_test_macro_f1"

    trials = pd.read_csv(search_dir / "trials.csv")
    assert len(trials) == 3
    assert "test_macro_f1" in trials.columns
    assert "gate_mlp_layers" in trials.columns


def test_sleepfm_mlp_gated_fusion_test_as_valid_search_script_smoke(tmp_path):
    rng = np.random.default_rng(37)
    dataset_file = "dataset_events_-1.pickle"
    output_file = "outputs/mlp_fusion_test_as_valid_search_smoke"
    output_dir = tmp_path / output_file
    eval_data = output_dir / "eval_data"
    eval_data.mkdir(parents=True)

    labels_by_split = {
        "train": ["Normal", "Apnea_Hypopnea", "Normal", "Apnea_Hypopnea", "Normal", "Apnea_Hypopnea"],
        "valid": ["Normal", "Apnea_Hypopnea", "Normal", "Apnea_Hypopnea"],
        "test": ["Normal", "Apnea_Hypopnea", "Normal", "Apnea_Hypopnea"],
    }
    dataset_events = {
        split: [(f"{split}-{idx}.npy", {"label": label}) for idx, label in enumerate(labels)]
        for split, labels in labels_by_split.items()
    }
    with (tmp_path / dataset_file).open("wb") as f:
        pickle.dump(dataset_events, f)

    for split, labels in labels_by_split.items():
        n = len(labels)
        embeddings = [
            rng.normal(size=(n, 512)).astype(np.float32)
            for _ in range(3)
        ]
        with (eval_data / f"dataset_events_-1_{split}_emb.pickle").open("wb") as f:
            pickle.dump(embeddings, f)

    result = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "sleepfm" / "9_search_mlp_gated_fusion_test_as_valid.py"),
            "--dataset_dir",
            str(tmp_path),
            "--dataset_file",
            dataset_file,
            "--output_file",
            output_file,
            "--num_trials",
            "2",
            "--top_k",
            "1",
            "--refit_seeds",
            "43",
            "--epochs",
            "1",
            "--patience",
            "1",
            "--device",
            "cpu",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    search_dir = output_dir / "search" / "mlp_gated_test_as_valid_macro_f1_search"

    assert result.returncode == 0, result.stderr
    assert (search_dir / "trials.csv").exists()
    assert (search_dir / "best_params.json").exists()
    assert (search_dir / "best_valid_summary.csv").exists()
    assert (search_dir / "best_test_summary.csv").exists()
    assert (search_dir / "mlp_fusion_head_test_as_valid_search_best.pt").exists()

    with (search_dir / "best_params.json").open(encoding="utf-8") as f:
        best_params = json.load(f)
    assert best_params["selection_metric"] == "mean_test_macro_f1"
    assert best_params["monitor_split"] == "test"

    checkpoint = torch.load(
        search_dir / "mlp_fusion_head_test_as_valid_search_best.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert checkpoint["monitor_split"] == "test"
    assert checkpoint["monitor_macro_f1"] == checkpoint["test_macro_f1"]

    trials = pd.read_csv(search_dir / "trials.csv")
    assert len(trials) == 3
    assert "monitor_macro_f1" in trials.columns
    assert "test_macro_f1" in trials.columns
    assert "gate_mlp_layers" in trials.columns


def test_sleepfm_compare_fusion_methods_script_writes_summary_and_skips_missing_reports(tmp_path):
    output_file = "outputs/compare_smoke"
    output_dir = tmp_path / output_file
    probs_dir = output_dir / "probs"
    probs_dir.mkdir(parents=True)

    report = {
        "accuracy": 0.75,
        "macro avg": {"f1-score": 0.65, "auroc": 0.81, "auprc": 0.56},
        "weighted avg": {"f1-score": 0.77, "auroc": 0.84, "auprc": 0.72},
        "Apnea_Hypopnea": {
            "precision": 0.42,
            "recall": 0.68,
            "f1-score": 0.52,
            "auroc": "0.83 (0.75, 0.9)",
            "auprc": "0.48 (0.39, 0.58)",
        },
    }
    for name in [
        "combined_class_report.pickle",
        "fusion_head_class_report.pickle",
        "mlp_fusion_head_class_report.pickle",
        "transformer_fusion_class_report.pickle",
    ]:
        with (probs_dir / name).open("wb") as f:
            pickle.dump(report, f)

    result = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "sleepfm" / "6_compare_fusion_methods.py"),
            "--dataset_dir",
            str(tmp_path),
            "--output_file",
            output_file,
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    comparison_path = output_dir / "tables" / "fusion_method_comparison.csv"
    assert comparison_path.exists()
    comparison = comparison_path.read_text(encoding="utf-8")
    assert "combined_logistic" in comparison
    assert "gated_fusion" in comparison
    assert "mlp_gated_fusion" in comparison
    assert "transformer_fusion" in comparison
    assert "0.83" in comparison

    (probs_dir / "transformer_fusion_class_report.pickle").unlink()
    result = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "sleepfm" / "6_compare_fusion_methods.py"),
            "--dataset_dir",
            str(tmp_path),
            "--output_file",
            output_file,
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "WARNING" in result.stdout
    comparison = comparison_path.read_text(encoding="utf-8")
    assert "combined_logistic" in comparison
    assert "gated_fusion" in comparison
    assert "mlp_gated_fusion" in comparison
    assert "transformer_fusion" not in comparison


def test_sleepfm_notebooks_are_valid_three_branch_apnea_notebooks():
    notebook_dir = REPO_ROOT / "notebooks" / "sleepfm"
    notebook_paths = sorted(notebook_dir.glob("*.ipynb"))

    assert [path.name for path in notebook_paths] == [
        "00_config_and_data_check.ipynb",
        "01_extract_epochs_and_label_qc.ipynb",
        "02_prepare_split_qc.ipynb",
        "03_three_branch_debug.ipynb",
        "04_pretrain_monitor.ipynb",
        "05_embedding_and_eval.ipynb",
        "06_modality_embedding_combo_eval.ipynb",
        "07_fusion_head_eval.ipynb",
        "08_logistic_vs_fusion_compare.ipynb",
        "09_transformer_fusion_eval.ipynb",
        "10_fusion_methods_compare.ipynb",
        "11_mlp_gate_fusion_eval.ipynb",
        "12_fusion_methods_with_mlp_compare.ipynb",
        "13_mlp_gate_fusion_sleep_stage_eval.ipynb",
        "14_sleep_stage_embedding_and_eval.ipynb",
        "15_sleep_stage_mlp_gate_vs_logistic_compare.ipynb",
        "16_subject_level_logistic_vs_mlp_gate_eval.ipynb",
    ]

    for path in notebook_paths:
        notebook = nbformat.read(path, as_version=4)
        sources = "\n".join(cell.source for cell in notebook.cells)
        assert any("\u4e00" <= char <= "\u9fff" for char in sources)
        assert "???" not in sources
        assert "eeg_stft" not in sources
        assert 'DATASET_DIR = PROJECT_ROOT / "datasets" / "cinc_sleep_apnea_300"' in sources


def test_sleepfm_notebooks_use_three_branch_output_and_split_settings():
    notebook_dir = REPO_ROOT / "notebooks" / "sleepfm"
    sources = {
        path.name: "\n".join(cell.source for cell in nbformat.read(path, as_version=4).cells)
        for path in notebook_dir.glob("*.ipynb")
    }

    assert '"--num_files", "300"' in sources["01_extract_epochs_and_label_qc.ipynb"]
    assert '"--test_size", "30"' in sources["02_prepare_split_qc.ipynb"]
    assert "respiratory,sleep_stages,ekg" in sources["04_pretrain_monitor.ipynb"]
    assert 'MODALITIES_FOR_OUTPUT = MODALITIES.replace(",", "_")' in sources["04_pretrain_monitor.ipynb"]
    assert "combined_dim= 1536" in sources["05_embedding_and_eval.ipynb"]


def test_sleep_stage_embedding_eval_notebook_uses_artifact_first_form():
    notebook = nbformat.read(
        REPO_ROOT / "notebooks" / "sleepfm" / "14_sleep_stage_embedding_and_eval.ipynb",
        as_version=4,
    )
    headings = [
        cell.source.strip().splitlines()[0]
        for cell in notebook.cells
        if cell.cell_type == "markdown" and cell.source.strip()
    ]
    sources = "\n".join(cell.source for cell in notebook.cells)

    assert headings == [
        "# 14 Sleep stage embedding generation and downstream evaluation",
        "## Artifact check",
        "## Classification report",
        "## Confusion matrix",
    ]
    assert "## Embedding output check" not in sources
    assert 'ARTIFACT_PREFIX = "sleep_stage_combined"' in sources
    assert '"--label_task", LABEL_TASK' in sources
    assert '"--modality_type", "combined"' in sources
    assert "sleep_stage_combined_class_report.pickle" in sources
    assert "mlp_gated" not in sources


def test_sleep_stage_mlp_gate_vs_logistic_compare_notebook_is_artifact_first():
    notebook = nbformat.read(
        REPO_ROOT / "notebooks" / "sleepfm" / "15_sleep_stage_mlp_gate_vs_logistic_compare.ipynb",
        as_version=4,
    )
    headings = [
        cell.source.strip().splitlines()[0]
        for cell in notebook.cells
        if cell.cell_type == "markdown" and cell.source.strip()
    ]
    sources = "\n".join(cell.source for cell in notebook.cells)

    assert headings == [
        "# 15 Sleep stage MLP gate vs combined Logistic comparison",
        "## Artifact check",
        "## Summary table",
        "## Overall metrics",
        "## Class-level metrics",
        "## MLP gate modality weights",
        "## Confusion matrices",
    ]
    assert 'DATASET_DIR = PROJECT_ROOT / "datasets" / "cinc_sleep_apnea_300"' in sources
    assert 'ARTIFACT_PREFIX = "sleep_stage_mlp_fusion_head"' in sources
    assert "sleep_stage_combined_class_report.pickle" in sources
    assert "sleep_stage_mlp_fusion_head_class_report.pickle" in sources
    assert "sleep_stage_mlp_fusion_head_modality_weights.csv" in sources
    assert "metric_delta_df" in sources
    assert "sns.barplot" in sources
    assert "3_generate_embed_pretraining.py" not in sources
    assert "4_classification_eval_pretraining.py" not in sources
    assert "5_train_fusion_head.py" not in sources
    assert "subprocess" not in sources


def test_subject_level_logistic_vs_mlp_gate_eval_notebook_is_artifact_first():
    notebook = nbformat.read(
        REPO_ROOT / "notebooks" / "sleepfm" / "16_subject_level_logistic_vs_mlp_gate_eval.ipynb",
        as_version=4,
    )
    headings = [
        cell.source.strip().splitlines()[0]
        for cell in notebook.cells
        if cell.cell_type == "markdown" and cell.source.strip()
    ]
    sources = "\n".join(cell.source for cell in notebook.cells)

    assert headings == [
        "# 16 Subject-level Logistic vs MLP gated fusion evaluation",
        "## Artifact check",
        "## Load test labels and subjects",
        "## Helper functions",
        "## Apnea subject metrics",
        "## Sleep stage subject metrics",
        "## Subject-level metrics table",
        "## Subject-level mean and variance",
        "## Macro AUROC/AUPRC analysis",
        "## Visualizations",
        "## Save tables",
    ]
    for artifact_name in [
        "combined_y_probs.pickle",
        "mlp_fusion_head_y_probs.pickle",
        "sleep_stage_combined_y_probs.pickle",
        "sleep_stage_mlp_fusion_head_y_probs.pickle",
    ]:
        assert artifact_name in sources
    for helper_name in ["extract_subject_id", "align_probs", "compute_subject_metrics"]:
        assert helper_name in sources
    assert "safe_macro_auroc" in sources
    assert "safe_macro_auprc" in sources
    assert '"macro_auroc"' in sources
    assert '"macro_auprc"' in sources
    assert "macro_auc_analysis_df" in sources
    assert "macro_auc_delta_df" in sources
    assert "macro_auc_win_rate_df" in sources
    assert 'DATASET_DIR = PROJECT_ROOT / "datasets" / "cinc_sleep_apnea_300"' in sources
    assert "subject_level_logistic_vs_mlp_gate_metrics.csv" in sources
    assert "subject_level_logistic_vs_mlp_gate_aggregate.csv" in sources
    assert "RUN_MLP_GATE_TRAIN = True" not in sources
    assert "3_generate_embed_pretraining.py" not in sources
    assert "4_classification_eval_pretraining.py" not in sources
    assert "5_train_fusion_head.py" not in sources
    assert "subprocess" not in sources


def test_sleepfm_modality_combo_notebook_uses_three_branch_combo_eval():
    notebook = nbformat.read(
        REPO_ROOT / "notebooks" / "sleepfm" / "06_modality_embedding_combo_eval.ipynb",
        as_version=4,
    )
    sources = "\n".join(cell.source for cell in notebook.cells)

    assert "Build 7 modality combinations" in sources
    assert "combo_eval" in sources
    assert "modality_combination_summary.csv" in sources
    assert "respiratory_sleep_stages_ekg" in sources
    assert "eeg_stft" not in sources
    assert "combined_class_report.pickle" in sources


def test_sleepfm_pretrain_monitor_uses_memory_safe_batch_size():
    notebook = nbformat.read(
        REPO_ROOT / "notebooks" / "sleepfm" / "04_pretrain_monitor.ipynb",
        as_version=4,
    )
    sources = "\n".join(cell.source for cell in notebook.cells)

    assert 'BATCH_SIZE = "8"' in sources
    assert "bs_{BATCH_SIZE}" in sources


def test_sleepfm_eval_script_has_no_breakpoint_and_supports_dataset_file():
    source = (REPO_ROOT / "sleepfm" / "4_classification_eval_pretraining.py").read_text(
        encoding="utf-8"
    )

    assert "breakpoint()" not in source
    assert "--dataset_file" in source
    assert '"eeg_stft"' not in source
