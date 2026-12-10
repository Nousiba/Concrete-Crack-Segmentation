"""Check Python cells in the organized notebooks for syntax errors."""
import json
from pathlib import Path
import unittest


class NotebookSyntaxTests(unittest.TestCase):
    def test_notebook_python_cells_compile(self):
        root = Path(__file__).resolve().parents[1]
        notebook_paths = [
            root / "CSE281_Phase3_Concrete_Crack_FIXED.ipynb",
            root / "notebooks" / "01_image_analysis.ipynb",
            root / "notebooks" / "02_results.ipynb",
            root / "notebooks" / "03_noise_robustness.ipynb",
        ]
        for notebook_path in notebook_paths:
            with self.subTest(notebook=notebook_path.name):
                self.assertTrue(notebook_path.is_file())
                notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
                code_cells = [
                    (index, "".join(cell.get("source", [])))
                    for index, cell in enumerate(notebook["cells"])
                    if cell.get("cell_type") == "code"
                ]
                self.assertGreater(len(code_cells), 0)
                for index, source in code_cells:
                    # Shell and IPython magic lines are valid notebook syntax,
                    # but are not Python statements and are executed by Colab.
                    python_source = "\n".join(
                        line for line in source.splitlines()
                        if not line.lstrip().startswith(("!", "%"))
                    )
                    with self.subTest(notebook=notebook_path.name, cell=index):
                        compile(python_source, f"{notebook_path.name}_cell_{index}", "exec")


if __name__ == "__main__":
    unittest.main()
