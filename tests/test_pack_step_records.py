"""pack_step_records keeps every accepted search step, however long the row."""
import numpy as np

from scripts.intervention.intervene_lib import pack_step_records


def _row(n_steps, start=0):
    """n_steps single-feature steps with features start, start+1, ... and sign +1."""
    return [(np.array([0.1 * s, 1 - 0.1 * s]), [(start + s, +1)]) for s in range(n_steps)]


def test_pads_to_longest_row_and_min_steps():
    steps = [[], _row(2), _row(25, start=100)]
    out = pack_step_records(steps, pred_shape=(2,), min_steps=20)

    assert out["step_preds"].shape == (3, 25, 2)
    assert out["step_features"].shape == (3, 25, 3)
    assert out["selected_features"].shape == (3, 25)
    # Nothing past step 20 is dropped.
    assert out["step_features"][2, 24, 0] == 124
    assert out["selected_features"][2].tolist() == list(range(100, 125))
    # Short and empty rows are padded.
    assert np.isnan(out["step_preds"][0]).all()
    assert out["step_sizes"][1].tolist() == [1, 1] + [0] * 23
    assert out["selected_features"][1].tolist() == [0, 1] + [-1] * 23

    short = pack_step_records([_row(2)], pred_shape=(2,), min_steps=20)
    assert short["step_preds"].shape == (1, 20, 2)
    assert short["selected_features"].shape == (1, 2)


def test_multi_feature_steps_keep_order_and_sign():
    steps = [[(0.5, [(7, -1), (3, +1)]), (0.2, [(9, +1), (4, -1), (1, -1)])]]
    out = pack_step_records(steps, pred_shape=())

    assert out["step_preds"].shape == (1, 2)
    np.testing.assert_allclose(out["step_preds"][0], [0.5, 0.2])
    assert out["step_sizes"][0].tolist() == [2, 3]
    assert out["step_features"][0].tolist() == [[7, 3, -1], [9, 4, 1]]
    assert out["step_signs"][0].tolist() == [[-1, 1, 0], [1, -1, -1]]
    assert out["selected_features"][0].tolist() == [7, 3, 9, 4, 1]
    assert out["selected_signs"][0].tolist() == [-1, 1, 1, -1, -1]


def test_no_accepted_steps_anywhere():
    out = pack_step_records([[], []], pred_shape=(3,))
    assert out["step_preds"].shape == (2, 0, 3)
    assert out["selected_features"].shape == (2, 1)
    assert (out["selected_features"] == -1).all()
