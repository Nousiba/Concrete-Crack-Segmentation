"""Check that Python code cells in the Phase 3 notebook are syntactically valid."""
import json
from pathlib import Path
import unittest


class NotebookSyntaxTests(unittest.TestCase):
    def test_phase3_code_cells_compile(self):
        notebook_path = (
            Path(__file__).resolve().parents[1]
            / "CSE281_Phase3_Concrete_Crack_FIXED.ipynb"
        )
        notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
        code_cells = [
            (index, "".join(cell.get("source", [])))
            for index, cell in enumerate(notebook["cells"])
            if cell.get("cell_type") == "code"
        ]
        self.assertGreater(len(code_cells), 0)
        for index, source in code_cells:
            with self.subTest(cell=index):
                compile(source, f"phase3_cell_{index}", "exec")


if __name__ == "__main__":
    unittest.main()
