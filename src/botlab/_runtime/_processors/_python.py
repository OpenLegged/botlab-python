"""``proc-python``: a named Python computation in the control graph.

Python mirror of ``PythonComputationProcessor.ts``. The project registers its
computations by name (``botlab.compute()`` -> ``botlab_host.registerComputation``
-> the runtime session -> :func:`register_graph_computation`); a node names
one, and the processor calls it once per control step however many branches
read its outputs, like the browser engine's shared per-step sample.
"""

import numpy as np


def _error(message):
    return ValueError(f"[botlab] {message}")


_computations = {}


def register_graph_computation(name, run, reset=None, dispose=None):
    """One registration per graph node: ``run(inputs, frame)`` returns the
    ordered output vectors, ``reset()`` clears node-owned state at the start of
    an episode and ``dispose()`` releases it with the graph."""
    if not name or name in _computations:
        raise _error(f"Invalid or duplicate computation {name}")
    _computations[name] = {"run": run, "reset": reset, "dispose": dispose}


def clear_graph_computations():
    for operation in _computations.values():
        dispose = operation["dispose"]
        if dispose is not None:
            dispose()
    _computations.clear()


def _safe_positive_integer(value):
    return (
        isinstance(value, (int, np.integer))
        and not isinstance(value, bool)
        and 0 < int(value) <= 2 ** 53 - 1
    )


class PythonComputationProcessor:
    """``uses_frame = True``: the computation reads the control-step frame, so
    the executor passes ``compute(inputs, frame)`` like it does for proc-clock.
    """

    uses_frame = True

    def __init__(self):
        self.output_buffers = []
        self._computation = None
        self._run = None
        self._reset = None
        self._initialized = False
        self._sample_index = None
        self._sample = None

    def init(self, config, input_dims=None):
        computation = config.get("computation")
        input_names = config.get("inputNames")
        output_names = config.get("outputNames")
        output_dims = config.get("outputDims")
        dims = list(input_dims or [])
        wired = (
            isinstance(computation, str)
            and isinstance(input_names, list)
            and dims
            and len(dims) == len(input_names)
            and all(input_names)
            and isinstance(output_names, list)
            and isinstance(output_dims, list)
            and output_dims
            and len(output_dims) == len(output_names)
            and all(_safe_positive_integer(value) for value in output_dims)
        )
        if not wired:
            raise _error("Invalid computation wiring")
        operation = _computations.get(computation)
        if operation is None:
            raise _error(f"Missing project computation {computation}")
        self._computation = computation
        self._run = operation["run"]
        self._reset = operation["reset"]
        self._initialized = False
        self._sample_index = None
        self._sample = None
        self.output_buffers = [np.zeros(int(value), dtype=np.float32) for value in output_dims]

    def compute(self, inputs, frame=None):
        if frame is None:
            raise _error("A Python computation requires a strict control step")
        if self._sample is None or self._sample_index != frame.index:
            self._sample_index = frame.index
            self._sample = self._run(list(inputs), frame)
        outputs = self._sample
        if len(outputs) != len(self.output_buffers):
            raise _error("Wrong computation output count")
        for slot, buffer in enumerate(self.output_buffers):
            raw = outputs[slot]
            if isinstance(raw, np.ndarray) and raw.dtype == np.float32 and raw.ndim == 1:
                if raw.shape[0] != buffer.shape[0] or not np.isfinite(raw).all():
                    raise _error(f"Invalid computation output slot {slot}")
                buffer[:] = raw
                continue
            try:
                value = np.asarray(raw, dtype=np.float64).reshape(-1)
            except (TypeError, ValueError):
                raise _error(f"Invalid computation output slot {slot}") from None
            if value.shape[0] != buffer.shape[0] or not np.isfinite(value).all():
                raise _error(f"Invalid computation output slot {slot}")
            buffer[:] = value

    def reset(self):
        for buffer in self.output_buffers:
            buffer[:] = 0.0
        # The first reset always reaches the project; a later one only when a
        # step ran since, so an untouched node keeps its state (the TS rule).
        if self._run is None or (self._initialized and self._sample is None):
            return
        self._sample = None
        if self._reset is not None:
            self._reset()
        self._initialized = True


REGISTRY = {"proc-python": PythonComputationProcessor}
