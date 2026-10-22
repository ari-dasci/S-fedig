"""Standalone CLI to launch an Optuna sweep for any method (see ``sweeps.sweep`` for options)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sweeps.sweep import main  # noqa: E402

if __name__ == "__main__":
    main()
