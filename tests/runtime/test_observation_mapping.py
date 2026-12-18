"""Repeated observation transforms reuse only the mapping, never state or output."""

from types import SimpleNamespace

import numpy as np
import pytest

from botlab._runtime._observations import _values, get_mujoco_observation, transform_vector


def test_mapped_values_follow_source_order_and_preserve_float32_rounding():
    config = {
        "indices": [2, 0, 2],
        "defaultAngles": [0.3, 0.4, 1.00000002],
        "scale": [3.1, 2, 4.5],
    }
    source = np.array([0.8, 1.2, 1.00000006], dtype=np.float64)
    first = transform_vector(source, config)
    expected = source[[2, 0, 2]].astype(np.float32)
    expected -= np.array([1.00000002, 0.3, 1.00000002], dtype=np.float32)
    expected *= np.array([4.5, 3.1, 4.5], dtype=np.float32)
    np.testing.assert_array_equal(first, expected)
    hits = _values._cached_mapping.cache_info().hits
    source[2] = 3
    second = transform_vector(source, config)
    assert _values._cached_mapping.cache_info().hits == hits + 1
    assert second.dtype == np.float32
    assert second[0] == second[2] == 9
    second[:] = 0
    np.testing.assert_array_equal(first, expected)
    assert transform_vector(source, config)[0] == 9


@pytest.mark.parametrize("container", [list, np.asarray])
def test_in_place_changes_to_indices_defaults_and_scale_take_effect_immediately(container):
    config = {"indices": container([1, 0]), "defaultAngles": container([1., 2.]), "scale": container([2., 3.])}
    source = [4, 5]
    np.testing.assert_array_equal(transform_vector(source, config), [9, 6])
    config["indices"][0] = 0
    config["defaultAngles"][0] = 3
    config["scale"][0] = -4
    np.testing.assert_array_equal(transform_vector(source, config), [-4, -4])
    config["scale"][0] = np.nan
    with pytest.raises(ValueError, match="scale must contain finite numbers"):
        transform_vector(source, config)


@pytest.mark.parametrize("positive,negative", [(0., -0.), ([0., 1.], [-0., 1.])])
def test_float32_sign_is_preserved_when_scale_changes(positive, negative):
    assert not np.signbit(transform_vector([1, 1], {"scale": positive})[0])
    assert np.signbit(transform_vector([1, 1], {"scale": negative})[0])


def test_cached_map_still_validates_source_length_and_configuration():
    config = {"indices": "2, 0", "defaultAngles": "1", "scale": 1}
    np.testing.assert_array_equal(transform_vector([1, 2, 4], config), [3, 0])
    with pytest.raises(ValueError, match="source index 2 exceeds observation length 2"):
        transform_vector([1, 2], config)
    for new, message in [
        ({"scale": True}, "scale must be a number"),
        ({"indices": [-1]}, "indices must be non-negative integers"),
        ({"indices": [[1]]}, "indices must contain finite numbers"),
        ({"defaultAngles": [1, 2]}, "transform value index 2 exceeds length 2"),
        ({"scale": [1, 2]}, "transform value index 2 exceeds length 2"),
    ]:
        with pytest.raises(ValueError, match=message):
            transform_vector([1, 2, 4], {**config, **new})


@pytest.mark.parametrize("kind,field", [("obs-dof-pos", "qpos"), ("obs-dof-vel", "qvel")])
def test_joint_readers_check_the_entire_live_slice_before_gathering(kind, field):
    data = SimpleNamespace(qpos=[1, 2, 3], qvel=[1, 2, 3])
    context = {"model": SimpleNamespace(njnt=0), "data": data,
               "nodeData": {"dim": 3, "indices": [0, 2], "scale": 2}}
    np.testing.assert_array_equal(get_mujoco_observation(kind, context), [2, 6])
    getattr(data, field)[1] = np.nan
    with pytest.raises(ValueError, match=rf"{field}\[1\] must be finite"):
        get_mujoco_observation(kind, context)
    context["nodeData"]["dim"] = 4
    with pytest.raises(ValueError, match="slice 0:4 exceeds length 3"):
        get_mujoco_observation(kind, context)


def test_float64_action_keeps_scalar_conversion_for_subnormals():
    raw = np.array([1e-39], dtype=np.float64)
    with np.errstate(under="raise"):
        expected = _values.vector_from(raw.tolist(), 1, "action")
        actual = _values.vector_from(raw, 1, "action")
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("dim", [2, 3, 5])
def test_action_arrays_match_scalar_conversion_and_never_alias(dtype, dim):
    raw = np.array([-0.0, 0, 1.00000006, 0, -0.1], dtype=dtype)[::2]
    context = {"model": SimpleNamespace(nu=3), "data": SimpleNamespace(),
               "nodeData": {"dim": dim}, "lastAction": raw}
    actions = get_mujoco_observation("obs-actions", context)
    expected = get_mujoco_observation("obs-actions", dict(context, lastAction=raw.tolist()))
    assert actions.dtype == np.float32 and actions.tobytes() == expected.tobytes()
    assert not np.shares_memory(actions, raw)
    raw[-1] = np.inf
    with pytest.raises(ValueError, match="obs-actions must contain finite numbers"):
        get_mujoco_observation("obs-actions", context)


@pytest.mark.parametrize("kind,field", [("obs-qpos", "qpos"), ("obs-qvel", "qvel")])
def test_state_slice_checks_dynamic_offset_and_reports_first_nonfinite_in_slice(kind, field):
    source = np.array([np.nan, 1.0, 2.0, 3.0, np.inf])
    context = {"data": SimpleNamespace(**{field: source}), field + "Offset": 1,
               "nodeData": {"indices": [2, 0]}}
    np.testing.assert_array_equal(get_mujoco_observation(kind, context), [3, 1])
    context[field + "Offset"] = 3
    with pytest.raises(ValueError, match="slice 3:6 exceeds length 5"):
        get_mujoco_observation(kind, context)
    context[field + "Offset"] = 1
    source[2:4] = [np.nan, np.inf]
    with pytest.raises(ValueError, match=rf"{field}\[1\] must be finite"):
        get_mujoco_observation(kind, context)
