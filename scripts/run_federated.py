"""Standalone CLI runner for federated training experiments (see ``fedig.cli`` for options)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fedig.cli import main  # noqa: E402

if __name__ == "__main__":
    main(methods=["fedig", "fedavg", "fedsr", "fediir"])
