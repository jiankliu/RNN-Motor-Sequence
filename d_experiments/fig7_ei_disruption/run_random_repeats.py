#!/usr/bin/env python3
"""Random within-class repeats only (see ``run_dose.py``)."""

from __future__ import annotations

import sys
from pathlib import Path

EXPERIMENT_DIR = Path(__file__).resolve().parent
if str(EXPERIMENT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_DIR))

from dose_random_repeats import (  # noqa: E402
    load_random_repeats_summary,
    run_all_random_repeats,
)

__all__ = ["load_random_repeats_summary", "run_all_random_repeats"]

from run_dose import main  # noqa: E402

if __name__ == "__main__":
    main(random_only=True)
