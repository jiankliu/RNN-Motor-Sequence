#!/usr/bin/env python3
"""Regenerate ``a_data/condition_map.csv`` from ``behData.mat`` and Wang geometry.

Run from repo root::

    uv run python b_train_scripts/c_run_checks/generate_condition_map.py
"""

from drnn.data.generation import generate_condition_map

if __name__ == "__main__":
    path = generate_condition_map()
    print(f"Wrote {path}")
