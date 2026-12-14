"""Tile selection and patient summaries of the frozen-feature screens."""
# pylint: disable=missing-function-docstring
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments" / "frozen_features"))
import screen_ideas as si  # noqa: E402  # pylint: disable=wrong-import-position,import-error


def make_meta():
    """Two patients, four tiles each; patient A's tiles 0-1 are reference, 0-2 tumor."""
    return pd.DataFrame({
        "patient_id": ["A"] * 4 + ["B"] * 4,
        "in_reference": [True, True, False, False] + [False] * 4,
        "in_tumor": [True, True, True, False] + [False] * 4,
    })


def test_reference_and_tumor_selections_intersect():
    rows = si.select_rows(make_meta(), reference_only=True, tumor_only=True)
    assert list(rows) == [0, 1]


def test_cap_applies_after_the_selection_and_per_patient():
    rows = si.select_rows(make_meta(), cap=2)
    assert (rows < 4).sum() == 2
    assert (rows >= 4).sum() == 2
    capped = si.select_rows(make_meta(), tumor_only=True, cap=2)
    assert set(capped) <= {0, 1, 2} and len(capped) == 2


def test_selection_without_its_marker_column_is_refused():
    with pytest.raises(SystemExit):
        si.select_rows(make_meta().drop(columns="in_tumor"), tumor_only=True)


def test_patient_means_ignore_row_order():
    tiles = np.array([[1.0], [10.0], [3.0], [30.0]])
    index = np.array([0, 1, 0, 1])
    mean, spread = si.patient_means(tiles, index, 2)
    assert mean.ravel().tolist() == [2.0, 20.0]
    assert spread.ravel().tolist() == [1.0, 10.0]


def test_patient_without_tiles_is_an_error():
    with pytest.raises(ValueError):
        si.patient_means(np.ones((2, 1)), np.array([0, 0]), 2)
