"""Convenience launcher: `python run_app.py` starts Streamlit from the repo root."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parent
    cmd = [sys.executable, "-m", "streamlit", "run", str(root / "app.py"), *sys.argv[1:]]
    return subprocess.call(cmd, cwd=str(root))


if __name__ == "__main__":
    raise SystemExit(main())
