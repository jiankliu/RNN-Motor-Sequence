"""Cue RNN inputs use MovDir2 (theta21) on channels 3–4 for DR conditions."""

from __future__ import annotations

import numpy as np
import pandas as pd

from drnn.data.dataloader import CONDITION_DF
from drnn.data.rnn_dataset import _default_cond_map, _fill_input_channels


def test_dr_second_channels_use_theta21_not_theta2() -> None:
    dr_cid = next(
        int(cid)
        for cid, row in CONDITION_DF.iterrows()
        if bool(row["dr"]) and not pd.isna(row["theta21"]) and not pd.isna(row["theta2"])
    )
    row = CONDITION_DF.loc[dr_cid]
    theta21 = int(row["theta21"])
    theta2 = int(row["theta2"])
    if theta21 == theta2:
        return

    rule = _default_cond_map()[dr_cid]
    x = _fill_input_channels(
        rule,
        seq_cue_on=0,
        seq_cue_off=10,
        go_cue_on=100,
        total_len=100,
        direction_duration_samples=50,
    )
    r21 = np.radians(theta21)
    assert np.isclose(x[0, 2], np.sin(r21))
    assert np.isclose(x[0, 3], np.cos(r21))
    r2 = np.radians(theta2)
    assert not np.isclose(x[0, 2], np.sin(r2)) or not np.isclose(x[0, 3], np.cos(r2))
