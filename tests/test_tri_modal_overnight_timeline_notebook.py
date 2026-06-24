from pathlib import Path

import nbformat


REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = (
    REPO_ROOT
    / "notebooks"
    / "sleepfm_tri_modal_experiments"
    / "05_overnight_case_timeline.ipynb"
)


def test_overnight_timeline_notebook_includes_sleep_stage_task_timeline():
    notebook = nbformat.read(NOTEBOOK_PATH, as_version=4)
    sources = "\n".join(cell.source for cell in notebook.cells)

    assert "SLEEP_STAGE_CLASS_LABELS" in sources
    assert "run_sleep_stage_case_predictions" in sources
    assert "pred_stage" in sources
    assert "stage_correct" in sources
    assert "sleep_stage_probability_columns" in sources
    assert "sleep_stage_task_overnight_timeline" in sources
    assert "Predicted sleep stage" in sources
