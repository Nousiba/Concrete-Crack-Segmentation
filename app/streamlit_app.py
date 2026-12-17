"""Streamlit app entry point retained at the repository root for deployment.

The implementation lives in this package so local development and hosted
deployment use the same code.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from streamlit_app import main  # noqa: E402

if __name__ == "__main__":
    main()
