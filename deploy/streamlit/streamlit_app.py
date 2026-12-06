"""Streamlit Community Cloud entrypoint for the web demo.

Its folder holds the pinned requirements.txt that Community Cloud installs (it looks in the
entrypoint's folder first). The package itself isn't installed there, so put `src/` on the path.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from yugioh_rag.web import main  # noqa: E402

main()
