"""Every ONNX Runtime session runs on bound buffers.

``bind(shapes)`` hands out resident input and output arrays over one IOBinding: a step writes
its input, runs, and reads its output, with no feed dictionary and nothing for ORT to allocate.
An input of dynamic shape gets the shape the caller asks for at bind. An output of dynamic shape
is learned from one run at bind (ORT allocates that one) and copied into from then on; an output
that is an input under another name is that input's buffer, as ORT aliases it.
"""

import threading

import numpy as np
import onnxruntime as ort

# ONNX element types, by the name ORT reports in ``port.type`` (NumPy's "float" is float64).
# bfloat16 is left out on purpose: nothing here converts it, so such a port is refused by name.
_TYPES = {
    "float": "float32", "double": "float64", "float16": "float16",
    "bool": "bool", "int8": "int8", "uint8": "uint8", "int16": "int16", "uint16": "uint16",
    "int32": "int32", "uint32": "uint32", "int64": "int64", "uint64": "uint64",
}


def _dtype(port):
    name = str(getattr(port, "type", "") or "")
    name = name[7:-1] if name.startswith("tensor(") and name.endswith(")") else name
    if name not in _TYPES:
        raise ValueError(f'[onnxruntime] port "{port.name}" has the unsupported type "{name}"')
    return np.dtype(_TYPES[name])


def _numpy(value):
    """An output ORT allocated: an ``OrtValue`` until asked for its array."""
    return value.numpy() if isinstance(value, ort.OrtValue) else value


def _static(shape):
    return all(type(dim) is int and dim > 0 for dim in shape)


def configure_cpu_options(options):
    """Leave intra-op parallelism up to the board's thread setting."""
    import onnxruntime as ort

    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    for pool in ("intra_op", "inter_op"):
        options.add_session_config_entry(f"session.{pool}.allow_spinning", "0")


def bound_session(session, info=None):
    """``session`` with ``bind`` as its way to run: every model node goes through it."""
    return _OrtSession(session, info=info)


class _OrtSession:
    def __init__(self, session, info=None):
        self._session, self._lock = session, threading.Lock()
        self._closed = False
        if info is not None:
            self.info = dict(info)
        else:
            providers = list(session.get_providers()) if callable(getattr(session, "get_providers", None)) else []
            opts = session.get_session_options() if callable(getattr(session, "get_session_options", None)) else None
            threads = getattr(opts, "intra_op_num_threads", 0) or "auto"
            self.info = {
                "backend": "onnxruntime",
                "providers": providers,
                "intra_op_threads": threads,
            }

    def __getattr__(self, name):
        if self._closed or self._session is None:
            raise RuntimeError("ONNX Runtime session is closed")
        return getattr(self._session, name)

    def bind(self, shapes):
        if self._closed or self._session is None:
            raise RuntimeError("ONNX Runtime session is closed")
        return _OrtBound(self._session, self._lock, shapes)

    def close(self):
        self._closed = True
        self._session = None


class _OrtBound:
    __slots__ = ("inputs", "outputs", "_session", "_lock", "_binding", "_bound", "_copies")

    def __init__(self, session, lock, shapes):
        binding = self._binding = session.io_binding()
        self._session, self._lock = session, lock
        self.inputs = {}
        for port in session.get_inputs():
            shape = tuple(shapes.get(port.name) or port.shape)
            if not _static(shape):
                raise ValueError(
                    f'[onnxruntime] input "{port.name}" has no static shape {shape}: '
                    "bind it with the shape to feed"
                )
            buffer = np.zeros(shape, _dtype(port))
            binding.bind_cpu_input(port.name, buffer)
            self.inputs[port.name] = buffer
        # ``get_outputs()`` answers every bound output in binding order, static and allocated
        # alike: the names are kept in that order, and the allocated ones by their position.
        self.outputs, self._bound, self._copies = {}, [], []
        for port in session.get_outputs():
            shape, dtype = tuple(port.shape), _dtype(port)
            if port.name in self.inputs:
                # ORT hands the input tensor out as it is: no buffer of its own.
                self.outputs[port.name] = self.inputs[port.name]
                continue
            self._bound.append(port.name)
            if _static(shape):
                buffer = np.zeros(shape, dtype)
                binding.bind_output(port.name, "cpu", 0, dtype, shape, buffer.ctypes.data)
            else:
                # ORT allocates this one; a run at bind learns its shape, then it is copied.
                binding.bind_output(port.name, "cpu", 0, dtype)
                self._copies.append(len(self._bound) - 1)
                buffer = None
            self.outputs[port.name] = buffer
        if self._copies:
            self._learn()

    def _learn(self):
        """Run once over the zeroed inputs to size the outputs ORT allocates."""
        with self._lock:
            self._session.run_with_iobinding(self._binding)
            values = self._binding.get_outputs()
            for index in self._copies:
                value = _numpy(values[index])
                self.outputs[self._bound[index]] = np.zeros(value.shape, value.dtype)

    def run(self):
        # The pool can share a session: one caller's run at a time over its buffers.
        with self._lock:
            self._session.run_with_iobinding(self._binding)
            if self._copies:
                values = self._binding.get_outputs()
                for index in self._copies:
                    name = self._bound[index]
                    value = _numpy(values[index])
                    buffer = self.outputs[name]
                    if buffer.shape != value.shape:
                        raise ValueError(
                            f'[onnxruntime] output "{name}" changed shape {buffer.shape} to '
                            f"{value.shape} between runs"
                        )
                    np.copyto(buffer, value)
