from pathlib import Path

import nbformat


REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "06_sleepfm_vs_sleepfm_apnea_analysis.ipynb"


def test_sleepfm_comparison_notebook_is_valid_and_documented():
    notebook = nbformat.read(NOTEBOOK_PATH, as_version=4)
    sources = "\n".join(cell.source for cell in notebook.cells)

    assert any("\u4e00" <= char <= "\u9fff" for char in sources)
    assert "下游评估优先" in sources
    assert 'DATASET_DIR = PROJECT_ROOT / "datasets" / "cinc_sleep_apnea_300"' in sources


def test_sleepfm_comparison_notebook_references_existing_outputs_and_artifacts():
    notebook = nbformat.read(NOTEBOOK_PATH, as_version=4)
    sources = "\n".join(cell.source for cell in notebook.cells)

    assert (
        "output_leave_one_out_dataset_events_-1_lr_0.001_lr_sp_5_wd_0.0_bs_32_"
        "respiratory_sleep_stages_ekg"
    ) in sources
    assert (
        "output_leave_one_out_dataset_events_-1_lr_0.001_lr_sp_5_wd_0.0_bs_32_"
        "respiratory_sleep_stages_ekg_eeg_stft"
    ) in sources
    assert "dataset_events_-1.pickle" in sources
    assert "combined_class_report.pickle" in sources
    assert "combined_y_probs.pickle" in sources


def test_sleepfm_comparison_notebook_finds_repo_root_from_notebooks_dir(monkeypatch):
    notebook = nbformat.read(NOTEBOOK_PATH, as_version=4)
    setup_source = next(cell.source for cell in notebook.cells if cell.cell_type == "code")

    monkeypatch.chdir(REPO_ROOT / "notebooks")
    namespace = {}
    exec(compile(setup_source, str(NOTEBOOK_PATH), "exec"), namespace)

    assert namespace["PROJECT_ROOT"] == REPO_ROOT
    assert namespace["DATASET_DIR"] == REPO_ROOT / "datasets" / "cinc_sleep_apnea_300"


def test_sleepfm_comparison_notebook_contains_metric_and_plot_logic_only():
    notebook = nbformat.read(NOTEBOOK_PATH, as_version=4)
    sources = "\n".join(cell.source for cell in notebook.cells)

    assert "roc_curve" in sources
    assert "precision_recall_curve" in sources
    assert "confusion_matrix" in sources
    assert "balanced_accuracy_score" in sources
    assert "RUN_LONG_STEPS" not in sources
    assert "run_streamed_process" not in sources
    assert "2_pretrain.py" not in sources
    assert "3_generate_embed_pretraining.py" not in sources
    assert "4_classification_eval_pretraining.py" not in sources
