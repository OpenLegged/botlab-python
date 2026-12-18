"""Reusable ONNX Runtime CPU bindings for static float32 controller models."""

import threading


def configure_cpu_options(options):
    """Leave intra-op parallelism up to the board's thread setting."""
    import onnxruntime as ort

    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    for pool in ("intra_op", "inter_op"):
        options.add_session_config_entry(f"session.{pool}.allow_spinning", "0")


def bind_cpu_session(session):
    """Keep ordinary ORT execution for dynamic I/O and mixed providers."""
    if session.get_providers() != ["CPUExecutionProvider"]:
        return session
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if not inputs or not outputs:
        return session
    for port in (*inputs, *outputs):
        if (port.type != "tensor(float)" or not port.shape
                or any(type(dim) is not int or dim <= 0 for dim in port.shape)):
            return session
    # An ONNX graph can expose an input as a direct output. ORT can then
    # alias the input instead of writing the preallocated output buffer.
    if {port.name for port in inputs}.intersection(port.name for port in outputs):
        return session
    return _BoundCpuSession(session, inputs, outputs)


class _BoundCpuSession:
    def __init__(self, session, inputs, outputs):
        import numpy as np

        self._session = session
        self._lock = threading.Lock()
        self._binding = session.io_binding()
        self._inputs = {port.name: np.empty(port.shape, np.float32) for port in inputs}
        self._outputs = {port.name: np.empty(port.shape, np.float32) for port in outputs}
        for name, buf in self._inputs.items():
            self._binding.bind_cpu_input(name, buf)
        for name, buf in self._outputs.items():
            self._binding.bind_output(name, "cpu", 0, np.float32, buf.shape, buf.ctypes.data)

    def __getattr__(self, name):
        return getattr(self._session, name)

    def run(self, output_names, input_feed, run_options=None):
        import numpy as np

        # Let ORT validate unusual calls and report its native errors. In
        # particular, a NumPy assignment alone would accept broadcast shapes.
        names = output_names or self._outputs
        if (run_options is not None or input_feed.keys() != self._inputs.keys()
                or any(name not in self._outputs for name in names)):
            return self._session.run(output_names, input_feed, run_options)
        for name, buf in self._inputs.items():
            value = input_feed[name]
            if not isinstance(value, np.ndarray) or value.shape != buf.shape or value.dtype != buf.dtype:
                return self._session.run(output_names, input_feed)

        # The pool can share a session. Keep the bound buffers private even
        # when callers hold a previous output as the next recurrent input.
        with self._lock:
            for name, buf in self._inputs.items():
                np.copyto(buf, input_feed[name])
            self._session.run_with_iobinding(self._binding)
            return [self._outputs[name].copy() for name in names]
