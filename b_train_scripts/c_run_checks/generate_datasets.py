#!/usr/bin/env python3
"""Build the derived datasets used for training and figures.

Place the Zenodo files first:

    a_data/source/behData.mat
    a_data/source/NKT_158.mat

Then, from the repo root:

    uv run python b_train_scripts/c_run_checks/generate_datasets.py

Writes ``a_data/behav/``, ``a_data/nkt/``, and ``a_data/condition_map.csv``.
"""

from __future__ import annotations

import argparse

from drnn.constants import BEH_PATH, NKT_PATH
from drnn.data.generation import (
    generate_condition_map,
    generate_events_csv,
    generate_kinematics_trials_dataset,
    generate_pca_input_specs,
    generate_velocity_trials_dataset,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    missing = [path for path in (BEH_PATH, NKT_PATH) if not path.is_file()]
    if missing:
        joined = "\n".join(f"  {path}" for path in missing)
        raise SystemExit(
            "Missing MATLAB source files. Download them from "
            "https://zenodo.org/records/10637305 and place them at:\n"
            f"{joined}"
        )

    generate_events_csv()
    generate_condition_map()
    generate_velocity_trials_dataset()
    generate_kinematics_trials_dataset()
    generate_pca_input_specs()
    print("Derived datasets written under a_data/behav, a_data/nkt, and a_data/condition_map.csv")


if __name__ == "__main__":
    main()
