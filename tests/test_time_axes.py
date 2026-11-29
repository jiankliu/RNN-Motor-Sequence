"""Regression checks for shared time-bin and time-axis helpers."""

from __future__ import annotations

import numpy as np

from drnn.constants import DT, GO_COMPARE_PRE_S, MO_PRE_S
from drnn.data.data_utils import (
    anchor_bin_index,
    continuous_anchor_time_axis,
    mo_bin_index,
    mo_relative_time_axis,
    relative_time_axis,
)


def test_mo_bin_index_matches_rounded_pre() -> None:
    assert mo_bin_index() == int(round(MO_PRE_S / DT))


def test_mo_relative_time_axis_matches_relative_time_axis() -> None:
    for n_time in (1, 230, 266):
        mo_axis = mo_relative_time_axis(n_time)
        utils_axis = relative_time_axis(n_time, window_pre_s=MO_PRE_S)
        np.testing.assert_array_equal(mo_axis, utils_axis)


def test_anchor_bin_index_go_align() -> None:
    assert anchor_bin_index("go") == int(round(GO_COMPARE_PRE_S / DT))


def test_relative_time_axis_uses_rounded_window_pre() -> None:
    n_time = 50
    window_pre = 1.15
    dt = 0.01
    expected = (np.arange(n_time) - int(round(window_pre / dt))) * dt
    np.testing.assert_array_equal(
        relative_time_axis(n_time, window_pre_s=window_pre, dt_s=dt),
        expected,
    )


def test_continuous_axis_keeps_unrounded_window_pre() -> None:
    n_time = 10
    window_pre = 0.675
    dt = 0.01
    axis = continuous_anchor_time_axis(n_time, window_pre, dt)
    assert axis[0] == -window_pre
    rounded = relative_time_axis(n_time, window_pre_s=window_pre, dt_s=dt)
    assert axis[0] != rounded[0]
