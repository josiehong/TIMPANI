#!/usr/bin/env python3
"""Command-line entry point for TIMPANI experiments."""

from pathlib import Path
import sys

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from timp.runner import main


if __name__ == "__main__":
    main()
