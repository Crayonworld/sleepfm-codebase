import unittest
import ast
from pathlib import Path

import nbformat


class CinCNotebookEncodingTests(unittest.TestCase):
    def test_notebooks_keep_chinese_text_without_question_mark_mojibake(self):
        notebook_paths = sorted((Path(__file__).resolve().parents[1] / "notebooks" / "cinc").glob("*.ipynb"))
        self.assertEqual(len(notebook_paths), 5)

        for path in notebook_paths:
            with self.subTest(path=path.name):
                notebook = nbformat.read(path, as_version=4)
                sources = "\n".join(cell.source for cell in notebook.cells)
                self.assertTrue(any("\u4e00" <= char <= "\u9fff" for char in sources))
                self.assertNotIn("???", sources)

    def test_real_signal_window_notebook_contains_modal_view_controls(self):
        path = Path(__file__).resolve().parents[1] / "notebooks" / "cinc" / "04_real_signal_30s_modal_windows.ipynb"
        notebook = nbformat.read(path, as_version=4)
        sources = "\n".join(cell.source for cell in notebook.cells)

        self.assertIn("WINDOW_SECONDS = 10.0", sources)
        self.assertIn("MODALITY_CHANNELS", sources)
        self.assertIn("脑电/眼电/肌电", sources)
        self.assertIn("呼吸", sources)
        self.assertIn("ECG", sources)

    def test_real_signal_window_notebook_code_cells_are_valid_python(self):
        path = Path(__file__).resolve().parents[1] / "notebooks" / "cinc" / "04_real_signal_30s_modal_windows.ipynb"
        notebook = nbformat.read(path, as_version=4)

        for index, cell in enumerate(notebook.cells):
            if cell.cell_type == "code":
                with self.subTest(cell_index=index):
                    ast.parse(cell.source)


if __name__ == "__main__":
    unittest.main()
