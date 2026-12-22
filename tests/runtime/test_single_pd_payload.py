"""One robot's substep PD frames keep live inputs and independent outputs."""

import numpy as np
import pytest

from botlab._runtime._physics_ctrl import compose_scoped_actions, single_pd_payload

VALUES = ("target", "kps", "kds", "effort_min", "effort_max")
OFFSETS = {"qpos_indices": "qpos_offset", "qvel_indices": "qvel_offset",
           "ctrl_indices": "actuator_start"}


def layout():
    return {"dimension": 3, "qpos_offset": 17, "qvel_offset": 14, "actuator_start": 6}


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_single_pd_owns_every_frame_and_reads_dynamic_values(dtype):
    scope = layout()
    view = {key: np.arange(3, dtype=dtype) for key in VALUES}
    view["ctrl_indices"] = np.array([2, 0, 1], dtype=np.int32)
    cache = {}
    first = single_pd_payload("arm", scope, view, cache)
    for key in VALUES:
        view[key] += 10
    second = single_pd_payload("arm", scope, view, cache)
    ctrl, grouped = compose_scoped_actions({"arm": scope}, {"arm": ("pd", view)}, ())
    assert ctrl is None
    assert second.keys() == first.keys() == grouped.keys()
    for name, values in second.items():
        np.testing.assert_array_equal(values, grouped[name])
        assert values.dtype == (np.float64 if name in VALUES else np.int64)
        # Independent of the frame before and of the live view (the five value columns of one
        # frame are rows of one allocation, made for that frame alone).
        assert not np.shares_memory(values, first[name])
        if name in VALUES:
            assert not np.shares_memory(values, view[name])
        if name in VALUES:
            np.testing.assert_array_equal(first[name], [0, 1, 2])
            np.testing.assert_array_equal(values, [10, 11, 12])
        values[:] = 42
    third = single_pd_payload("arm", scope, view, cache)
    for name in third:
        np.testing.assert_array_equal(third[name], grouped[name])


@pytest.mark.parametrize("key, offset", OFFSETS.items())
def test_cached_indices_follow_scope_and_in_place_edits(key, offset):
    scope = layout()
    view = {name: [0, 1, 2] for name in VALUES}
    cache = {}

    def read():
        return single_pd_payload("arm", scope, view, cache)[key].tolist()

    start = scope[offset]
    assert read() == [start, start + 1, start + 2]
    local = view[key] = np.array([2, 0, 1], dtype=np.int64)
    assert read() == [start + 2, start, start + 1]
    local[:] = [1, 2, 0]
    assert read() == [start + 1, start + 2, start]
    scope[offset] = 4
    assert read() == [5, 6, 4]
    for invalid in (-1, 3):
        local[2] = invalid
        with pytest.raises(ValueError, match=f"{key} index is outside"):
            read()
    view[key] = [0, 1]
    with pytest.raises(ValueError, match=f"{key} must contain 3 values"):
        read()
    del view[key]
    assert read() == [4, 5, 6]
