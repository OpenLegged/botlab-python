"""Unit tests for the vendor-agnostic ``botlab.inference`` plugin contract.

Covers:
1. Protocol conformance for built-in ``OnnxRuntimeBackend`` and a generic
   third-party accelerator plugin (zero vendor-specific code in botlab-python).
2. ``entry_points("botlab.inference.backends")`` and ``module:factory`` discovery,
   plus hard errors on unknown backends or invalid factories/options.
3. ``OnnxRuntimeBackend`` multi-EP selection, ``provider_options`` forwarding,
   ``disable_fallback()``, and unavailable/fallback EP hard failures.
4. ``controller_inference_info()`` parsing of ``{prefix}_ORT_PROVIDER_OPTIONS``.
5. ``BackendRouter`` + ``OnnxSessionPool`` + ``ModelProcessor`` end-to-end
   mixed-backend execution (model A routed by ``onnx_sha256`` to a third-party
   plugin with ``artifact_path`` / ``artifact_meta``, model B routed to ORT-CPU),
   hard-fail when a bound backend fails (never falling back to CPU), and
   ``describe_backends()`` / ``session_info()`` reporting.
6. Static guard ensuring zero vendor names appear in ``src/botlab/``.
"""
from __future__ import annotations

import hashlib
import re
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from botlab._runtime import _inference
from botlab._runtime._processors import _model_session
from botlab._runtime._processors._model import ModelProcessor
from botlab.inference import (
    BACKEND_ENTRY_POINT_GROUP,
    BackendRouter,
    BoundInference,
    InferenceBackend,
    InferenceSession,
    ModelBinding,
    ModelSource,
    OnnxRuntimeBackend,
    OnnxSessionPool,
    PortMeta,
    controller_inference_info,
    create_inference_backend,
    discover_inference_backends,
)

MODEL_PATH = Path(__file__).parent / "assets" / "identity.onnx"
MODEL_BYTES = MODEL_PATH.read_bytes()
MODEL_SHA = hashlib.sha256(MODEL_BYTES).hexdigest()

# Second distinct valid ONNX byte stream: reuse a valid ONNX fixture if present,
# otherwise build a minimal valid graph with the `onnx` package when available.
SECOND_MODEL_PATH = Path(__file__).parent / "assets" / "identity_2.onnx"


def _make_distinct_onnx_bytes() -> bytes:
    """Return valid ONNX bytes with a different SHA-256 than ``MODEL_BYTES``."""
    if SECOND_MODEL_PATH.is_file():
        data = SECOND_MODEL_PATH.read_bytes()
        if hashlib.sha256(data).hexdigest() != MODEL_SHA:
            return data
    onnx = pytest.importorskip("onnx")
    model = onnx.load_model_from_string(MODEL_BYTES)
    model.doc_string = "botlab-test-second-model"
    data = model.SerializeToString()
    assert hashlib.sha256(data).hexdigest() != MODEL_SHA
    return data


# -- generic mock third-party accelerator plugin -------------------------------


class FakeBoundInference:
    """Zero-copy bound handle that scales the input by a configured factor."""

    def __init__(self, in_name: str, out_name: str, shape: tuple[int, ...], scale: float):
        self.inputs = {in_name: np.zeros(shape, dtype=np.float32)}
        self.outputs = {out_name: np.zeros(shape, dtype=np.float32)}
        self._in_name = in_name
        self._out_name = out_name
        self._scale = scale
        self.calls = 0

    def run(self) -> None:
        self.calls += 1
        np.multiply(self.inputs[self._in_name], self._scale, out=self.outputs[self._out_name])


class FakeAcceleratorSession:
    def __init__(self, model: ModelSource, *, backend_name: str, scale: float, shape: tuple[int, ...]):
        self.model = model
        self.closed = False
        self.bound_handles: list[FakeBoundInference] = []
        self._in_port = PortMeta(name="input", dtype="float32", shape=shape)
        self._out_port = PortMeta(name="output", dtype="float32", shape=shape)
        self.info = {
            "backend": backend_name,
            "provider": f"{backend_name}-native",
            "onnx_sha256": model.onnx_sha256,
            "artifact_path": str(model.artifact_path) if model.artifact_path else None,
            "artifact_meta": dict(model.artifact_meta),
            "scale": scale,
        }
        self._scale = scale

    def get_inputs(self) -> tuple[PortMeta, ...]:
        return (self._in_port,)

    def get_outputs(self) -> tuple[PortMeta, ...]:
        return (self._out_port,)

    def bind(self, shapes: dict[str, tuple[int, ...]]) -> FakeBoundInference:
        in_shape = tuple(shapes.get(self._in_port.name) or self._in_port.shape)
        handle = FakeBoundInference(
            self._in_port.name, self._out_port.name, in_shape, self._scale
        )
        self.bound_handles.append(handle)
        return handle

    def close(self) -> None:
        self.closed = True


class FakeAcceleratorBackend:
    """Hardware-agnostic stand-in for any external NPU/GPU plugin package."""

    def __init__(self, *, name: str = "acme-npu", scale: float = 3.0, fail_on_open: bool = False):
        self.name = name
        self.scale = scale
        self.fail_on_open = fail_on_open
        self.opened: list[tuple[ModelSource, dict[str, Any]]] = []

    def describe(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "provider": f"{self.name}-native",
            "formats": [".onnx"],
        }

    def open(self, model: ModelSource, options: dict[str, Any] | None = None) -> FakeAcceleratorSession:
        opts = dict(options or {})
        self.opened.append((model, opts))
        if self.fail_on_open:
            raise RuntimeError(f"{self.name} failed to initialize device")
        ort_shape = _identity_model_shape()
        return FakeAcceleratorSession(
            model,
            backend_name=self.name,
            scale=float(opts.get("scale", self.scale)),
            shape=ort_shape,
        )


def create_fake_plugin(**options: Any) -> FakeAcceleratorBackend:
    return FakeAcceleratorBackend(**options)


def _identity_model_shape() -> tuple[int, ...]:
    ort = pytest.importorskip("onnxruntime")
    sess = ort.InferenceSession(MODEL_BYTES, providers=["CPUExecutionProvider"])
    return tuple(sess.get_inputs()[0].shape)


# -- 1. Protocol conformance ---------------------------------------------------


def test_protocol_conformance_builtin_and_third_party():
    pytest.importorskip("onnxruntime")
    ort_backend = OnnxRuntimeBackend(provider="CPUExecutionProvider", intra_op_threads=1)
    assert isinstance(ort_backend, InferenceBackend)
    src = ModelSource.from_bytes("policy", MODEL_BYTES)
    ort_session = ort_backend.open(src)
    try:
        assert isinstance(ort_session, InferenceSession)
        in_ports = ort_session.get_inputs()
        assert isinstance(in_ports[0], PortMeta)
        assert in_ports[0].dtype == "float32"
        assert in_ports[0].type == "tensor(float)"
        bound = ort_session.bind({in_ports[0].name: tuple(in_ports[0].shape)})
        assert isinstance(bound, BoundInference)
        arr = bound.inputs[in_ports[0].name]
        arr.fill(2.5)
        bound.run()
        np.testing.assert_allclose(bound.outputs[ort_session.get_outputs()[0].name], arr)
    finally:
        ort_session.close()
    with pytest.raises(RuntimeError, match="closed"):
        ort_session.get_inputs()

    plugin = FakeAcceleratorBackend()
    assert isinstance(plugin, InferenceBackend)
    plugin_session = plugin.open(src)
    assert isinstance(plugin_session, InferenceSession)
    bound_p = plugin_session.bind({})
    assert isinstance(bound_p, BoundInference)
    plugin_session.close()
    assert plugin_session.closed


# -- 2. Discovery & factory validation -----------------------------------------


def test_discover_only_builtin_ort_by_default(monkeypatch):
    monkeypatch.setattr(
        "botlab._runtime._inference_backends.group_entry_points",
        lambda group: [],
    )
    found = discover_inference_backends()
    assert list(found.keys()) == ["onnxruntime"]
    assert found["onnxruntime"] is OnnxRuntimeBackend


def test_discover_entry_points_and_module_factory(monkeypatch):
    class FakeEntryPoint:
        def __init__(self, name: str, loader):
            self.name = name
            self._loader = loader

        def load(self):
            return self._loader

    seen_groups: list[str] = []

    def fake_group_eps(group: str):
        seen_groups.append(group)
        return [FakeEntryPoint("acme-npu", create_fake_plugin)]

    monkeypatch.setattr(
        "botlab._runtime._inference_backends.group_entry_points",
        fake_group_eps,
    )
    found = discover_inference_backends()
    assert seen_groups == [BACKEND_ENTRY_POINT_GROUP]
    assert set(found) == {"onnxruntime", "acme-npu"}

    ep_backend = create_inference_backend("acme-npu", {"scale": 5.0})
    assert ep_backend.describe()["backend"] == "acme-npu"
    assert ep_backend.scale == 5.0

    mod_backend = create_inference_backend(
        "tests.test_inference_backends:create_fake_plugin",
        {"name": "custom-accel", "scale": 7.0},
    )
    assert mod_backend.describe()["backend"] == "custom-accel"
    assert mod_backend.scale == 7.0


def test_create_backend_hard_errors():
    with pytest.raises(ValueError, match="Unknown inference backend"):
        create_inference_backend("nonexistent-backend")
    with pytest.raises(ValueError, match="module:factory"):
        create_inference_backend(":missing_module")
    with pytest.raises(ValueError, match="Cannot import"):
        create_inference_backend("no_such_package_xyz:create")
    with pytest.raises(ValueError, match="missing callable"):
        create_inference_backend("builtins:dict")
    with pytest.raises(ValueError, match="does not accept option"):
        create_inference_backend("onnxruntime", {"not_an_option": 123})


# -- 3. OnnxRuntimeBackend multi-EP & hard-fail checks -------------------------


def test_ort_backend_provider_options_and_disable_fallback(monkeypatch):
    import onnxruntime as ort

    recorded: dict[str, Any] = {}

    class StubSession:
        def __init__(self, model_bytes, *, sess_options, providers):
            recorded["model_bytes"] = model_bytes
            recorded["sess_options"] = sess_options
            recorded["providers"] = providers
            recorded["fallback_disabled"] = False

        def get_providers(self):
            return ["CustomAccelExecutionProvider", "CPUExecutionProvider"]

        def get_inputs(self):
            return [types.SimpleNamespace(name="x", type="tensor(float)", shape=[1, 2])]

        def get_outputs(self):
            return [types.SimpleNamespace(name="y", type="tensor(float)", shape=[1, 2])]

        def disable_fallback(self):
            recorded["fallback_disabled"] = True

    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CustomAccelExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setattr(ort, "InferenceSession", StubSession)
    monkeypatch.setattr(
        "botlab._runtime._processors._ort_binding.bound_session",
        lambda session, info=None: types.SimpleNamespace(
            info=info,
            get_inputs=session.get_inputs,
            get_outputs=session.get_outputs,
            bind=lambda shapes: None,
            get_providers=session.get_providers,
            get_session_options=lambda: recorded["sess_options"],
            close=lambda: None,
        ),
    )

    backend = OnnxRuntimeBackend(
        provider="CustomAccelExecutionProvider",
        provider_options={"device_id": 1, "precision": "fp16"},
        intra_op_threads=2,
    )
    src = ModelSource.from_bytes("actor", b"fake-onnx")
    session = backend.open(src)
    assert recorded["providers"] == [("CustomAccelExecutionProvider", {"device_id": 1, "precision": "fp16"})]
    assert recorded["fallback_disabled"] is True
    assert session.info["provider"] == "CustomAccelExecutionProvider"
    assert session.info["provider_options"] == {"device_id": 1, "precision": "fp16"}
    assert session.info["intra_op_threads"] == 2
    session.close()

    # Explicit fallback_providers allows subgraph partitioning without disabling fallback,
    # while still requiring the primary EP to be active[0].
    recorded.clear()
    backend_sub = OnnxRuntimeBackend(
        provider="CustomAccelExecutionProvider",
        provider_options={"device_id": 0},
        fallback_providers=["CPUExecutionProvider"],
    )
    session_sub = backend_sub.open(src)
    assert recorded["providers"] == [
        ("CustomAccelExecutionProvider", {"device_id": 0}),
        "CPUExecutionProvider",
    ]
    assert recorded["fallback_disabled"] is False
    assert session_sub.info["fallback_providers"] == ["CPUExecutionProvider"]
    session_sub.close()


def test_ort_backend_hard_fails_unavailable_and_silent_fallback(monkeypatch):
    import onnxruntime as ort

    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    backend = OnnxRuntimeBackend(provider="MissingExecutionProvider")
    with pytest.raises(RuntimeError, match="unavailable"):
        backend.open(ModelSource.from_bytes("m", MODEL_BYTES))

    # Even if listed as available, ORT silently returning CPU must raise.
    class FallbackSession:
        def __init__(self, *args, **kwargs):
            pass

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def disable_fallback(self):
            pytest.fail("must raise before disable_fallback when wrong EP initialized")

    monkeypatch.setattr(ort, "get_available_providers", lambda: ["BrokenEP", "CPUExecutionProvider"])
    monkeypatch.setattr(ort, "InferenceSession", FallbackSession)
    with pytest.raises(RuntimeError, match="failed to initialize"):
        OnnxRuntimeBackend(provider="BrokenEP").open(ModelSource.from_bytes("m", MODEL_BYTES))


# -- 4. controller_inference_info() provider_options env -----------------------


def test_controller_inference_info_provider_options_env(monkeypatch):
    monkeypatch.setattr(_inference, "_policy", _inference.InferencePolicy("TESTINF", dict, None, type(None)))
    monkeypatch.setenv("TESTINF_ORT_PROVIDER_OPTIONS", '{"device_id": 0, "opt": true}')
    info = controller_inference_info()
    assert info["provider_options"] == {"device_id": 0, "opt": True}

    monkeypatch.setenv("TESTINF_ORT_PROVIDER_OPTIONS", "not-json")
    with pytest.raises(ValueError, match="JSON object"):
        controller_inference_info()

    monkeypatch.setenv("TESTINF_ORT_PROVIDER_OPTIONS", "[1, 2, 3]")
    with pytest.raises(ValueError, match="JSON object"):
        controller_inference_info()

    monkeypatch.delenv("TESTINF_ORT_PROVIDER_OPTIONS", raising=False)
    monkeypatch.setenv("TESTINF_ORT_PROVIDER", "CustomEP")
    monkeypatch.setenv("TESTINF_ORT_FALLBACK_PROVIDERS", "SecondaryEP, CPUExecutionProvider")
    info_fb = controller_inference_info(available=["CustomEP", "SecondaryEP", "CPUExecutionProvider"])
    assert info_fb["fallback_providers"] == ["SecondaryEP", "CPUExecutionProvider"]

    with pytest.raises(ValueError, match="unavailable"):
        controller_inference_info(available=["CustomEP"])


# -- 5. BackendRouter + OnnxSessionPool + ModelProcessor mixed execution -------


def test_router_mixed_backends_end_to_end_and_reporting(monkeypatch, tmp_path):
    pytest.importorskip("onnxruntime")
    second_bytes = _make_distinct_onnx_bytes()
    assert hashlib.sha256(second_bytes).hexdigest() != MODEL_SHA

    model_a = tmp_path / "model_a.onnx"
    model_b = tmp_path / "model_b.onnx"
    artifact_file = tmp_path / "model_a.compiled"
    model_a.write_bytes(MODEL_BYTES)
    model_b.write_bytes(second_bytes)
    artifact_file.write_bytes(b"precompiled-artifact")

    plugin = FakeAcceleratorBackend(name="acme-npu", scale=4.0)
    router = BackendRouter(
        bindings={
            MODEL_SHA: ModelBinding(
                backend="acme-npu",
                options={"scale": 4.0},
                artifact_path=artifact_file,
                artifact_meta={"precision": "fp16"},
            )
        },
        default_backend="onnxruntime",
        backends={"acme-npu": plugin},
        prefix="TESTR",
    )

    previous_policy = _inference.policy()
    monkeypatch.setattr(_inference, "_policy", previous_policy)
    monkeypatch.setattr(_model_session, "_SHARED_SESSION_POOL", OnnxSessionPool(available_providers=["CPUExecutionProvider"]))
    router.install(prefix="TESTR")

    pool = _model_session.shared_session_pool()
    # Direct open_model & report
    descriptions = router.describe_backends()
    names = {item["backend"] for item in descriptions}
    assert {"onnxruntime", "acme-npu"} <= names

    # Run model A (plugin-routed) and model B (ORT-CPU) through ModelProcessor
    shape = _identity_model_shape()
    width = int(np.prod(shape))
    proc_a = ModelProcessor(session_pool=pool)
    proc_a.init({"nodeId": "node-a", "resourceId": "res-a", "modelPath": str(model_a)}, [width])
    proc_b = ModelProcessor(session_pool=pool)
    proc_b.init({"nodeId": "node-b", "resourceId": "res-b", "modelPath": str(model_b)}, [width])

    sample = np.arange(width, dtype=np.float32) + 1.0
    proc_a.compute([sample])
    np.testing.assert_allclose(proc_a.output_buffers[0], sample * 4.0)

    proc_b.compute([sample])
    np.testing.assert_allclose(proc_b.output_buffers[0], sample)

    # Verify artifact metadata reached the plugin and session_info reports both
    assert len(plugin.opened) == 1
    opened_source, opened_opts = plugin.opened[0]
    assert opened_source.onnx_sha256 == MODEL_SHA
    assert opened_source.artifact_path == artifact_file
    assert opened_source.artifact_meta == {"precision": "fp16"}
    assert opened_opts == {"scale": 4.0}

    sess_info = pool.session_info()
    assert sess_info["res-a"]["backend"] == "acme-npu"
    assert sess_info["res-a"]["artifact_path"] == str(artifact_file)
    assert sess_info["res-b"]["providers"] == ["CPUExecutionProvider"]

    session_a = pool.peek("res-a")
    pool.clear()
    assert session_a.closed is True
    assert pool.session_info() == {}


def test_router_hard_fails_when_bound_backend_fails(monkeypatch, tmp_path):
    """Explicit binding failure must raise immediately — never fall back to CPU."""
    model_file = tmp_path / "bound.onnx"
    model_file.write_bytes(MODEL_BYTES)

    failing = FakeAcceleratorBackend(name="broken-npu", fail_on_open=True)
    router = BackendRouter(
        bindings={MODEL_SHA: ModelBinding(backend="broken-npu")},
        default_backend="onnxruntime",
        backends={"broken-npu": failing},
        prefix="TESTFAIL",
    )
    monkeypatch.setattr(_inference, "_policy", _inference.policy())
    router.install(prefix="TESTFAIL")

    pool = OnnxSessionPool(available_providers=["CPUExecutionProvider"])
    with pytest.raises(RuntimeError, match="failed to initialize device"):
        pool.get("res-fail", str(model_file))


def test_router_default_backend_applies_without_per_model_bindings(monkeypatch, tmp_path):
    model_file = tmp_path / "default.onnx"
    model_file.write_bytes(MODEL_BYTES)

    plugin = FakeAcceleratorBackend(name="default-npu", scale=2.0)
    router = BackendRouter(
        default_backend="default-npu",
        backends={"default-npu": plugin},
        prefix="TESTDEF",
    )
    monkeypatch.setattr(_inference, "_policy", _inference.policy())
    router.install(prefix="TESTDEF")

    pool = OnnxSessionPool(available_providers=["CPUExecutionProvider"])
    session = pool.get("res-def", str(model_file))
    assert session.info["backend"] == "default-npu"
    assert len(plugin.opened) == 1
    pool.clear()


# -- 5b. {prefix}_BACKEND and ORT auto provider --------------------------------


def test_ort_backend_auto_prefers_installed_accelerator_and_keeps_cpu_last(monkeypatch):
    ort = pytest.importorskip("onnxruntime")
    recorded = {}

    class RecordingSession:
        def __init__(self, *args, **kwargs):
            recorded["providers"] = kwargs.get("providers")
            recorded["bytes"] = args[0]

        def get_inputs(self):
            return []

        def get_outputs(self):
            return []

        def get_providers(self):
            return ["CustomAccelExecutionProvider", "CPUExecutionProvider"]

    monkeypatch.setattr(
        ort, "get_available_providers",
        lambda: ["CPUExecutionProvider", "CustomAccelExecutionProvider"],
    )
    monkeypatch.setattr(ort, "InferenceSession", RecordingSession)
    backend = OnnxRuntimeBackend()
    session = backend.open(ModelSource.from_bytes("m", MODEL_BYTES))
    assert recorded["providers"] == ["CustomAccelExecutionProvider", "CPUExecutionProvider"]
    assert session.info["provider"] == "CustomAccelExecutionProvider"


def test_configured_backend_env_opens_models_on_the_named_plugin(monkeypatch, tmp_path):
    model_file = tmp_path / "policy.onnx"
    model_file.write_bytes(MODEL_BYTES)
    plugin = FakeAcceleratorBackend(name="acme-npu", scale=5.0)
    monkeypatch.setattr(_inference, "_policy", _inference.policy())
    monkeypatch.setenv("BOTLAB_BACKEND", "tests.test_inference_backends:_configured_plugin_factory")

    def factory(**options):
        return plugin

    monkeypatch.setattr(sys.modules[__name__], "_configured_plugin_factory", factory, raising=False)
    pool = OnnxSessionPool(available_providers=["CPUExecutionProvider"])
    session = pool.get("res-env", str(model_file))
    assert session.info["backend"] == "acme-npu"
    assert len(plugin.opened) == 1
    assert plugin.opened[0][0].onnx_sha256 == MODEL_SHA
    pool.clear()
    assert session.closed is True


def test_unknown_configured_backend_hard_fails(monkeypatch, tmp_path):
    model_file = tmp_path / "policy.onnx"
    model_file.write_bytes(MODEL_BYTES)
    monkeypatch.setattr(_inference, "_policy", _inference.policy())
    monkeypatch.setenv("BOTLAB_BACKEND", "no-such-backend")
    pool = OnnxSessionPool(available_providers=["CPUExecutionProvider"])
    with pytest.raises(RuntimeError, match="no-such-backend"):
        pool.get("res-missing", str(model_file))


# -- 6. Strict vendor neutrality guard ----------------------------------------


def test_no_vendor_specific_names_in_botlab_source():
    src_root = Path(__file__).resolve().parent.parent / "src" / "botlab"
    # Note: generic ORT EP examples in docstrings may mention standard names;
    # forbid any vendor SDK/runtime modules or identifiers in code & strings.
    forbidden = re.compile(r"\b(rknn|rknnlite|bpu|hbm_runtime|huixi|tensorrt)\b", re.IGNORECASE)
    hits: list[str] = []
    for path in sorted(src_root.rglob("*.py")):
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            match = forbidden.search(line)
            if match:
                hits.append(f"{path.relative_to(src_root)}:{lineno}: {line.strip()}")
    assert not hits, "Found vendor-specific references in src/botlab:\n" + "\n".join(hits)
