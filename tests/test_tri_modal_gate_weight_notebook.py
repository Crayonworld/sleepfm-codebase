from pathlib import Path

import nbformat


REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = (
    REPO_ROOT
    / "notebooks"
    / "sleepfm_tri_modal_experiments"
    / "04_gate_weight_analysis.ipynb"
)


def test_gate_weight_notebook_includes_sleep_stage_task_analysis():
    notebook = nbformat.read(NOTEBOOK_PATH, as_version=4)
    sources = "\n".join(cell.source for cell in notebook.cells)

    assert "SLEEP_STAGE_CLASS_LABELS" in sources
    assert "labels_for_task_split" in sources
    assert "run_sleep_stage_task_analysis" in sources
    assert "sleep_stage_task_metrics.csv" in sources
    assert "sleep_stage_gate_weight_sample_level.csv" in sources
    assert "sleep_stage_confusion_matrix" in sources
    assert "sleep_stage_gate_weight_by_true_stage" in sources


def test_gate_weight_notebook_has_publication_violin_plots_for_both_tasks():
    notebook = nbformat.read(NOTEBOOK_PATH, as_version=4)
    sources = "\n".join(cell.source for cell in notebook.cells)

    assert "plot_gate_weight_violin" in sources
    assert "MODALITY_PALETTE" in sources
    assert "apnea_gate_weight_by_label_violin" in sources
    assert "sleep_stage_gate_weight_violin_plot" in sources
    assert "sleep_stage_gate_weight_by_true_stage_violin" in sources
    assert "inner=\"quart\"" in sources or '"inner": "quart"' in sources
