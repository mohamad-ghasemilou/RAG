"""Entry point so `uv run evaluator.py` works from the project root."""

import runpy
import sys
from pathlib import Path

src = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(src))
runpy.run_path(str(src / "evaluator.py"), run_name="__main__")
