"""Public import paths that external drivers use.

botlab-python's runtime internals stay in ``botlab._runtime``; the interfaces
an embedder (headless driver, plan kernel, HIL store/agent) relies on live in
public modules with explicit ``__all__`` and are documented in
``docs/embedding.md``. These tests pin those paths so a refactor cannot move
them back behind a private name.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

import botlab


def test_plan_description_and_kernel_public_surface():
    from botlab import plan_description, plan_kernel

    expected_ops = {
        "ObservationOp", "ModelOp", "ClockOp", "ScalarOp", "AffineOp",
        "VectorMathOp", "ClampOp", "ReorderOp", "MuxOp", "MotionSampleOp",
        "HistoryOp", "PositionPdOp", "PassthroughOp",
    }
    assert expected_ops <= set(plan_description.__all__)
    assert "PLAN_DESCRIPTION_VERSION" in plan_description.__all__
    assert isinstance(plan_description.PLAN_DESCRIPTION_VERSION, int)
    assert {"PlanDescription", "PlanStep", "PlanLink", "PlanGuard",
            "PlanOperation", "OPERATION_NAMES"} <= set(plan_description.__all__)
    for op in expected_ops:
        assert type(getattr(plan_description, op)) is type

    assert {"PlanKernelUnsupported", "register_plan_kernel",
            "registered_plan_kernel", "KernelBinding", "PlanExecutor"} <= set(
                plan_kernel.__all__)
    assert callable(plan_kernel.register_plan_kernel)
    assert callable(plan_kernel.registered_plan_kernel)


def test_observation_public_primitives():
    np = pytest.importorskip("numpy")
    pytest.importorskip("mujoco")
    from botlab import observations

    for name in (
        "ObservationProcessor", "fill_observation", "SET_DATA", "SET_OUTPUT_DATA",
        "projected_gravity_from_quaternion", "transform_vector", "observation_mapping",
        "SNAPSHOT_FIELDS", "RAW_QUERIES", "ROW_QUERIES", "JOINT_QUERIES",
        "SENSOR_QUERIES", "SCALAR_ENTITY_QUERIES", "derived_body_velocities",
        "camera_frame_size", "camera_output_mode",
    ):
        assert name in observations.__all__
        assert hasattr(observations, name)

    processor = observations.ObservationProcessor()
    processor.init({"dim": 2})
    processor.set_output_data(0, np.array([3.0, 4.0], dtype=np.float32))
    assert processor.output_buffers[0].tolist() == [3.0, 4.0]
    assert observations.SET_DATA is observations.ObservationProcessor.set_data
    assert observations.SET_OUTPUT_DATA is observations.ObservationProcessor.set_output_data
    assert observations.ObservationProcessor.set_output_data is (
        observations.ObservationProcessor._set_output_data)

    gather, defaults, scale = observations.observation_mapping(
        2, [1, 0], [0.0, 1.0], [2.0, 3.0])
    assert gather is not None and gather.tolist() == [1, 0]
    assert defaults.tolist() == [1.0, 0.0]
    assert scale.tolist() == [3.0, 2.0]
    transformed = observations.transform_vector(
        np.array([1.0, 2.0], dtype=np.float32),
        {"indices": [1, 0], "defaultAngles": [0.0, 1.0], "scale": [2.0, 3.0]})
    assert transformed.tolist() == [3.0, 2.0]

    gravity = observations.projected_gravity_from_quaternion([1.0, 0.0, 0.0, 0.0])
    assert np.allclose(gravity, [0.0, 0.0, -1.0])

    assert observations.ROW_QUERIES["body.xpos"] == ("body", "xpos", 3, "nbody")
    assert observations.RAW_QUERIES["qpos"] == "qpos"
    assert observations.JOINT_QUERIES["joint.qpos"] == "qpos"
    assert "sensor.data" in observations.SENSOR_QUERIES
    assert observations.SCALAR_ENTITY_QUERIES["actuator.ctrl"] == "ctrl"
    assert "contact_force_body" in observations.SNAPSHOT_FIELDS
    assert callable(observations.derived_body_velocities)

    assert observations.camera_frame_size({"width": 4, "height": 3}) == (4, 3)
    assert observations.camera_output_mode({"outputMode": "depth"}) == "depth"
    assert {"ctrlIndices", "qposIndices", "qvelIndices"} <= set(botlab.PD_COLUMNS)


def test_display_and_command_input_public_surface():
    pytest.importorskip("websockets")
    from botlab import command_input, display

    assert {"DisplayCommandError", "parse_input_snapshot"} <= set(display.__all__)
    samples = display.parse_input_snapshot(
        [{"type": "keys", "pressed": ["KeyW", "KeyW"]}])
    assert samples == ({"type": "keys", "pressed": ["KeyW"]},)
    with pytest.raises(display.DisplayCommandError):
        display.parse_input_snapshot([{"type": "nope"}])

    assert {"set_input_snapshot", "restore_input_snapshot", "release_command_node",
            "release_all_command_nodes", "reset_input_state"} <= set(command_input.__all__)
    previous = command_input.set_input_snapshot(samples)
    try:
        command_input.set_input_snapshot(
            [{"type": "keys", "pressed": ["KeyA"]}])
    finally:
        command_input.restore_input_snapshot(previous)
    command_input.release_all_command_nodes()


def test_restricted_yaml_parser_is_public():
    assert "parse_restricted_yaml" not in botlab.sdk.__all__
    assert "parse_restricted_yaml" in botlab.__all__
    assert botlab.parse_restricted_yaml is botlab.sdk.parse_restricted_yaml
    assert botlab.parse_restricted_yaml(
        "config/runtime.yaml", "a: 1\nb: [true, \"x\"]\n"
    ) == {"a": 1, "b": [True, "x"]}
    with pytest.raises(ValueError, match=r"config/runtime.yaml"):
        botlab.parse_restricted_yaml("config/runtime.yaml", "a: &anchor 1\n")


def test_hil_public_modules_and_artifact_primitives(tmp_path):
    from botlab import inference
    from botlab.hil import (
        agent,
        artifacts,
        gateway,
        onnx,
        protocol,
        service,
        wsstream,
    )

    required = {
        inference: {
            "BACKEND_ENTRY_POINT_GROUP", "BackendRouter", "BoundInference",
            "InferenceBackend", "InferenceSession", "ModelBinding", "ModelSource",
            "OnnxRuntimeBackend", "OnnxRuntimeSession", "OnnxSessionPool",
            "PortMeta", "configure_inference", "controller_inference_info",
            "create_inference_backend", "discover_inference_backends",
            "shared_session_pool",
        },
        protocol: {"HilError", "MAX_FRAME_BYTES", "SHA256", "receive", "send",
                   "endpoint_address", "gateway_endpoint", "tensor", "tensors", "ports"},
        service: {"unit_hash", "check_env_token", "install_service", "uninstall_service"},
        wsstream: {"WebSocketStream", "gateway_url", "connect_gateway"},
        agent: {"AgentState", "AgentServer", "StreamEnded", "serve_stream",
                "AgentHandler", "main"},
        gateway: {"Gateway", "make_server", "RECV_TIMEOUT"},
        onnx: {"require_embedded_tensors"},
        artifacts: {"ProjectStore", "UPLOAD_OPS", "MODEL_KINDS", "PROJECT_ID",
                    "STAGING_ID", "build_digest", "dispatch_upload", "resources_of",
                    "validate_manifest", "validate_artifact", "atomic_json",
                    "exclusive_lock", "file_sha256", "regular_path",
                    "directory_entries"},
    }
    for module, names in required.items():
        assert names <= set(module.__all__), module.__name__
        for name in names:
            assert hasattr(module, name), (module.__name__, name)

    path = tmp_path / "nested" / "value.json"
    artifacts.atomic_json(path, {"z": 1, "a": [2]})
    assert path.read_text() == '{"a":[2],"z":1}'
    assert artifacts.file_sha256(path) == hashlib.sha256(path.read_bytes()).hexdigest()
    assert artifacts.regular_path(path) == path
    assert artifacts.directory_entries(tmp_path / "nested") == [path]
    assert artifacts.directory_entries(tmp_path / "missing") == []
    with artifacts.exclusive_lock(tmp_path / "lease", wait=False) as acquired:
        assert acquired is True
    link = tmp_path / "link"
    link.symlink_to(path)
    with pytest.raises(protocol.HilError, match="symlinks"):
        artifacts.regular_path(link)

    model = (Path(__file__).parent / "assets" / "identity.onnx").read_bytes()
    assert onnx.require_embedded_tensors(model) is None
