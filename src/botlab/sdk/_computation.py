"""Typed Python computation nodes in the same graph as observations and models."""
import asyncio
import inspect

import botlab_host

from ._compat import create_proxy
from ._declaration import _host_value, _non_empty_string
from ._runtime_types import Frame
from ._signal import Signal, _require_signal
from ._trace_compute import try_lower_compute
from ._vectors import _non_negative_integer, _positive_integer, require_vector

_USER_INPUT_KEY_CACHE = {}


def compute(name, *, inputs, outputs, run, reset=None):
    """Connect named input Signals to a stateful vector operation.

    run(values, frame) receives local copies and returns {output: vector}.
    The node is shared by all consumers in a control period: run executes
    once per control step however many branches read its outputs, and every
    consumer of that step receives the same result. Its synchronous reset,
    if supplied, initializes node-owned state at the start of an episode.
    """
    name = _non_empty_string(name, "compute name")
    if not callable(run) or (reset is not None and not callable(reset)):
        raise TypeError("compute requires a callable run and optional reset")
    if not isinstance(inputs, dict) or not inputs or not isinstance(outputs, dict) or not outputs:
        raise ValueError("compute requires named inputs and output dimensions")
    keys = tuple(_non_empty_string(k, "compute input") for k in inputs)
    signals = tuple(_require_signal(inputs[k], f"{name}.{k}") for k in keys)
    dims = {_non_empty_string(k, "compute output"): _positive_integer(d, f"{name}.{k}")
            for k, d in outputs.items()}
    if reset is None:
        lowered = try_lower_compute(name, keys, signals, dims, run)
        if lowered is not None:
            return lowered
    signal = Signal("proc-python", name, {
        "computation": name, "inputNames": list(keys),
        "outputNames": list(dims), "outputDims": list(dims.values()),
    }, signals, node_id=name)
    previous = None
    result = None
    ready = False
    # [index, future] of an async run that was started and has not finished.
    # A consumer of that index waits for the same run instead of calling run
    # again; the future is created on the loop once a consumer awaits.
    in_flight = None

    def restart():
        nonlocal previous, result, ready
        if ready and previous is None:
            return
        if reset is not None:
            pending = reset()
            if inspect.isawaitable(pending):
                if inspect.iscoroutine(pending):
                    pending.close()
                raise TypeError(f"{name} reset must be synchronous")
        previous = result = None
        ready = True

    def pack(values, index):
        nonlocal previous, result
        if not isinstance(values, dict) or values.keys() != dims.keys():
            raise ValueError(f"{name} must produce outputs {list(dims)}")
        result = [require_vector(values[key], dim, f"{name}.{key}") for key, dim in dims.items()]
        previous = index
        return result

    def shared(marker):
        if marker[1] is None:
            marker[1] = asyncio.get_running_loop().create_future()
        return marker[1]

    async def wait(marker):
        return await shared(marker)

    async def finish(pending, index, marker):
        nonlocal in_flight
        future = shared(marker)
        try:
            packed = pack(await pending, index)
        except BaseException as error:
            if in_flight is marker:
                in_flight = None
            if isinstance(error, Exception):
                future.set_exception(error)
                # The consumer that started the run re-raises below; a run
                # nobody shared must not also log an unretrieved exception.
                future.exception()
            else:
                future.cancel()
            raise
        if in_flight is marker:
            in_flight = None
        future.set_result(packed)
        return packed

    def execute(vectors, dt, time, index):
        nonlocal in_flight
        if previous == index:
            return result
        if in_flight is not None and in_flight[0] == index:
            return wait(in_flight)
        vectors = _host_value(vectors)
        if len(vectors) != len(keys):
            raise ValueError(f"wrong input count for {name}")
        # NumPy and browser memoryviews both expose tolist(). Convert scalars
        # to plain Python numbers so metrics and scene events serialize alike.
        values = {key: vector.tolist() if hasattr(vector, "tolist") else list(vector)
                  for key, vector in zip(keys, vectors)}
        outputs = run(values, Frame(dt, time, index))
        if inspect.isawaitable(outputs):
            marker = in_flight = [index, None]
            return finish(outputs, index, marker)
        return pack(outputs, index)

    if create_proxy is None:
        botlab_host.registerComputation(name, execute, restart)
    else:
        step_proxy, reset_proxy = create_proxy(execute), create_proxy(restart)
        try:
            botlab_host.registerComputation(name, step_proxy, reset_proxy)
        except Exception:
            step_proxy.destroy()
            reset_proxy.destroy()
            raise
    return {key: signal._output(i, f"{name}-{key}") for i, key in enumerate(dims)}


def _keys(keys):
    if not isinstance(keys, (list, tuple)):
        raise TypeError("user_input expects a list of keyboard codes")
    return list(dict.fromkeys(_non_empty_string(key, "keyboard code") for key in keys))


def user_input(keys):
    """Selected keys and four controller slots, each with four axes and 17 buttons."""
    selected = _keys(keys)
    return Signal("obs-user-input", "user-input", {"keys": selected, "dim": len(selected) + 84})


class UserInput:
    """Read the keyboard and gamepads from the current graph input only."""

    def __init__(self, values, keys):
        cache_key = tuple(keys) if isinstance(keys, (list, tuple)) else None
        cached = _USER_INPUT_KEY_CACHE.get(cache_key) if cache_key is not None else None
        if cached is None:
            selected = _keys(keys)
            indices = {name: i for i, name in enumerate(selected)}
            if cache_key is not None and len(_USER_INPUT_KEY_CACHE) < 256:
                _USER_INPUT_KEY_CACHE[cache_key] = (selected, indices)
        else:
            selected, indices = cached
        self._values = require_vector(values, len(selected) + 84, "user_input")
        self._indices = indices

    def key_pressed(self, code):
        if code not in self._indices:
            raise ValueError(f"Key {code!r} is not connected to user_input")
        return self._values[self._indices[code]] > 0.5

    def _pad(self, slot, index, width):
        if _non_negative_integer(slot, "gamepad") >= 4 or _non_negative_integer(index, "index") >= width:
            raise ValueError("gamepad slot or input index out of range")
        return len(self._indices) + 21 * slot + index

    def gamepad_pressed(self, button, *, gamepad=0):
        return self._values[self._pad(gamepad, button, 17) + 4] > 0.5

    def gamepad_axis(self, axis, *, gamepad=0):
        return self._values[self._pad(gamepad, axis, 4)]
