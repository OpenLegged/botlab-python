"""Symbolic tracer and SLP vectorizer for pure numeric ``compute()`` nodes.

When a stateless ``compute(name, inputs=..., outputs=..., run=fn)`` (no ``reset``)
performs pure fixed-shape numeric math over its inputs — including Python
element-wise ``for`` loops, list comprehensions, and dict/list packing — this
pass traces ``fn`` once at declaration time and folds isomorphic scalar
expressions into native vectorized Control Plan signals (``proc-math``,
``proc-vector-math``, ``proc-clamp``, ``proc-reorder``, ``proc-mux``).

Any runtime-dependent branch, mutation of external state, unknown input width,
or unsupported operation raises ``_CannotTrace`` and falls back cleanly to the
standard ``proc-python`` node.
"""

import builtins
import inspect
import math
import os
import types

from ._math import absolute, reduce_sum, sqrt
from ._signal import Signal, concat, constant, where


class _CannotTrace(Exception):
    """Raised when a computation cannot be safely lowered to a static graph."""


def _infer_signal_dim(signal):
    """Return the static output width of ``signal``, or ``None`` if unknown."""
    if not isinstance(signal, Signal):
        return None
    kind = signal._type
    data = signal._data or {}
    if kind == "proc-python":
        dims = data.get("outputDims")
        if isinstance(dims, list) and signal._output_slot < len(dims):
            return int(dims[signal._output_slot])
        return None
    if kind == "proc-demux":
        sizes = data.get("sizes")
        if isinstance(sizes, list) and signal._output_slot < len(sizes):
            return int(sizes[signal._output_slot])
        return None
    if kind == "obs-constant":
        dim = data.get("dim")
        return int(dim) if isinstance(dim, int) and dim > 0 else None
    if kind == "proc-reorder":
        indices = data.get("indices")
        return len(indices) if isinstance(indices, list) else None
    if kind == "proc-mux":
        total = 0
        for child in signal._inputs:
            d = _infer_signal_dim(child)
            if d is None:
                return None
            total += d
        return total
    if kind in ("proc-math", "proc-clamp", "proc-delay"):
        return _infer_signal_dim(signal._inputs[0]) if signal._inputs else None
    if kind == "proc-vector-math":
        if len(signal._inputs) < 2:
            return None
        d0 = _infer_signal_dim(signal._inputs[0])
        d1 = _infer_signal_dim(signal._inputs[1])
        if d0 is None or d1 is None:
            return None
        return max(d0, d1)
    if kind == "proc-where":
        return _infer_signal_dim(signal._inputs[1]) if len(signal._inputs) >= 3 else None
    if kind == "proc-mode-select":
        return _infer_signal_dim(signal._inputs[1]) if len(signal._inputs) >= 2 else None
    if kind == "proc-action-hook":
        return _infer_signal_dim(signal._inputs[0]) if signal._inputs else None
    if kind == "model-onnx":
        if isinstance(data.get("outputDim"), int):
            return int(data["outputDim"])
        policies = data.get("policies")
        if isinstance(policies, list) and policies and isinstance(policies[0].get("outputDim"), int):
            return int(policies[0]["outputDim"])
        return None
    if kind == "proc-signal-math":
        op = data.get("operation")
        if op == "abs" and signal._inputs:
            return _infer_signal_dim(signal._inputs[0])
        return None
    if kind == "proc-history":
        base = _infer_signal_dim(signal._inputs[0]) if signal._inputs else None
        stack = data.get("stackSize")
        return base * int(stack) if base is not None and isinstance(stack, int) else None
    if isinstance(data.get("dim"), int) and data["dim"] > 0:
        return int(data["dim"])
    if isinstance(data.get("indices"), list) and data["indices"]:
        return len(data["indices"])
    return None


def _is_const(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _const_float(value):
    if not _is_const(value):
        raise _CannotTrace("non-numeric constant")
    v = float(value)
    if not math.isfinite(v):
        raise _CannotTrace("non-finite constant")
    return v


class _SymScalar:
    """One symbolic scalar expression produced while tracing ``compute()``."""

    __slots__ = ("op", "args")

    def __init__(self, op, args):
        self.op = op
        self.args = args

    def __bool__(self):
        raise _CannotTrace("runtime-dependent boolean branch")

    def __float__(self):
        raise _CannotTrace("float() on symbolic scalar")

    def __int__(self):
        raise _CannotTrace("int() on symbolic scalar")

    def _bin(self, op, other, reverse=False):
        if not isinstance(other, _SymScalar):
            other = _const_float(other)
        return _SymScalar(op, (other, self) if reverse else (self, other))

    def __add__(self, other):
        return self._bin("add", other)

    def __radd__(self, other):
        return self._bin("add", other, reverse=True)

    def __sub__(self, other):
        return self._bin("sub", other)

    def __rsub__(self, other):
        return self._bin("sub", other, reverse=True)

    def __mul__(self, other):
        return self._bin("mul", other)

    def __rmul__(self, other):
        return self._bin("mul", other, reverse=True)

    def __truediv__(self, other):
        return self._bin("div", other)

    def __rtruediv__(self, other):
        return self._bin("div", other, reverse=True)

    def __neg__(self):
        return _SymScalar("neg", (self,))

    def __pos__(self):
        return self

    def __abs__(self):
        return _SymScalar("abs", (self,))

    def __pow__(self, exponent):
        if not _is_const(exponent):
            raise _CannotTrace("non-constant exponent")
        exp = _const_float(exponent)
        if exp == 0.0:
            return 1.0
        if exp == 1.0:
            return self
        if exp == 2.0:
            return self * self
        if exp == 3.0:
            return (self * self) * self
        if exp == 0.5:
            return _SymScalar("sqrt", (self,))
        if exp == -1.0:
            return 1.0 / self
        if exp == -0.5:
            return 1.0 / _SymScalar("sqrt", (self,))
        raise _CannotTrace(f"unsupported exponent {exp}")

    def __lt__(self, other):
        raise _CannotTrace("runtime comparison")

    def __le__(self, other):
        raise _CannotTrace("runtime comparison")

    def __gt__(self, other):
        raise _CannotTrace("runtime comparison")

    def __ge__(self, other):
        raise _CannotTrace("runtime comparison")


class _SymVector:
    """Fixed-length symbolic vector view over a ``Signal``."""

    __slots__ = ("_signal", "_dim", "_elements")

    def __init__(self, signal, dim):
        self._signal = signal
        self._dim = dim
        self._elements = tuple(_SymScalar("gather", (signal, dim, i)) for i in range(dim))

    def __len__(self):
        return self._dim

    def __iter__(self):
        return iter(self._elements)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return list(self._elements[index])
        if isinstance(index, int) and not isinstance(index, bool):
            return self._elements[index]
        raise _CannotTrace("unsupported index type")


class _TraceFrame:
    """Minimal frame proxy: accessing runtime time/index aborts static tracing."""

    @property
    def dt(self):
        raise _CannotTrace("frame.dt")

    @property
    def time(self):
        raise _CannotTrace("frame.time")

    @property
    def index(self):
        raise _CannotTrace("frame.index")


def _all_const(items):
    return all(_is_const(item) for item in items)


def _as_const_operand(items):
    vals = [_const_float(v) for v in items]
    first = vals[0]
    if all(v == first for v in vals):
        return first
    return vals


def _sym_pair(op, a, b):
    if not isinstance(a, _SymScalar):
        a = _const_float(a)
    if not isinstance(b, _SymScalar):
        b = _const_float(b)
    # Fold min(max(x, lo), hi) and max(min(x, hi), lo) directly into a single clamp op.
    if op == "min":
        if isinstance(a, _SymScalar) and a.op == "max":
            x, lo = a.args
            if _is_const(lo) and not isinstance(b, _SymScalar) and lo <= b:
                return _SymScalar("clamp", (x, lo, b))
            if _is_const(x) and not isinstance(b, _SymScalar) and x <= b:
                return _SymScalar("clamp", (lo, x, b))
            if isinstance(lo, _SymScalar) or isinstance(b, _SymScalar):
                if not _is_const(x):
                    return _SymScalar("clamp", (x, lo, b))
        if isinstance(b, _SymScalar) and b.op == "max":
            x, lo = b.args
            if _is_const(lo) and not isinstance(a, _SymScalar) and lo <= a:
                return _SymScalar("clamp", (x, lo, a))
            if _is_const(x) and not isinstance(a, _SymScalar) and x <= a:
                return _SymScalar("clamp", (lo, x, a))
    elif op == "max":
        if isinstance(a, _SymScalar) and a.op == "min":
            x, hi = a.args
            if _is_const(hi) and not isinstance(b, _SymScalar) and b <= hi:
                return _SymScalar("clamp", (x, b, hi))
            if _is_const(x) and not isinstance(b, _SymScalar) and b <= x:
                return _SymScalar("clamp", (hi, b, x))
        if isinstance(b, _SymScalar) and b.op == "min":
            x, hi = b.args
            if _is_const(hi) and not isinstance(a, _SymScalar) and a <= hi:
                return _SymScalar("clamp", (x, a, hi))
            if _is_const(x) and not isinstance(a, _SymScalar) and a <= x:
                return _SymScalar("clamp", (hi, a, x))
    return _SymScalar(op, (a, b))


def _sym_min(*args, **kwargs):
    if kwargs or len(args) < 2 or not any(isinstance(a, _SymScalar) for a in args):
        return builtins.min(*args, **kwargs)
    acc = args[0]
    for nxt in args[1:]:
        acc = _sym_pair("min", acc, nxt)
    return acc


def _sym_max(*args, **kwargs):
    if kwargs or len(args) < 2 or not any(isinstance(a, _SymScalar) for a in args):
        return builtins.max(*args, **kwargs)
    acc = args[0]
    for nxt in args[1:]:
        acc = _sym_pair("max", acc, nxt)
    return acc


def _sym_sum(iterable, start=0):
    items = list(iterable)
    if not any(isinstance(a, _SymScalar) for a in items):
        return builtins.sum(items, start)
    if not items:
        return start
    base = _SymScalar("sum", (tuple(items),))
    if start == 0:
        return base
    return base + _const_float(start)


def _sym_sqrt(x):
    if isinstance(x, _SymScalar):
        return _SymScalar("sqrt", (x,))
    return math.sqrt(x)


def _emit_vector(items, depth=0):
    """Fold a list of ``N`` symbolic scalars / constants into vectorized ``Signal`` ops."""
    if depth > 64:
        raise _CannotTrace("expression too deep")
    n = len(items)
    if n == 0:
        raise _CannotTrace("empty output")
    if _all_const(items):
        return constant([_const_float(v) for v in items])

    # All items share the same symbolic op? Vectorize in one shot!
    if all(isinstance(x, _SymScalar) for x in items):
        op = items[0].op
        if all(x.op == op for x in items):
            if op == "gather":
                sig = items[0].args[0]
                src_dim = items[0].args[1]
                if all(x.args[0] is sig for x in items):
                    indices = [x.args[2] for x in items]
                    if len(indices) == src_dim and indices == list(range(src_dim)):
                        return sig
                    return sig[indices]
            elif op == "neg":
                return -_emit_vector([x.args[0] for x in items], depth + 1)
            elif op == "abs":
                return absolute(_emit_vector([x.args[0] for x in items], depth + 1))
            elif op == "sqrt":
                return sqrt(_emit_vector([x.args[0] for x in items], depth + 1))
            elif op == "sum":
                parts = [reduce_sum(_emit_vector(list(x.args[0]), depth + 1)) for x in items]
                return parts[0] if len(parts) == 1 else concat(parts)
            elif op == "clamp":
                src = _emit_vector([x.args[0] for x in items], depth + 1)
                lows = [x.args[1] for x in items]
                highs = [x.args[2] for x in items]
                if _all_const(lows) and _all_const(highs):
                    lo_vals = [_const_float(v) for v in lows]
                    hi_vals = [_const_float(v) for v in highs]
                    if any(lo > hi for lo, hi in zip(lo_vals, hi_vals)):
                        raise _CannotTrace("clamp lower exceeds upper")
                    return src.clip(_as_const_operand(lo_vals), _as_const_operand(hi_vals))
                lo_sig = constant([_const_float(v) for v in lows]) if _all_const(lows) else _emit_vector(lows, depth + 1)
                hi_sig = constant([_const_float(v) for v in highs]) if _all_const(highs) else _emit_vector(highs, depth + 1)
                return src.clip(lo_sig, hi_sig)
            elif op in ("min", "max"):
                lefts = [x.args[0] for x in items]
                rights = [x.args[1] for x in items]
                l = constant([_const_float(v) for v in lefts]) if _all_const(lefts) else _emit_vector(lefts, depth + 1)
                r = constant([_const_float(v) for v in rights]) if _all_const(rights) else _emit_vector(rights, depth + 1)
                return where(l < r, l, r) if op == "min" else where(l > r, l, r)
            elif op in ("add", "sub", "mul", "div"):
                lefts = [x.args[0] for x in items]
                rights = [x.args[1] for x in items]
                if _all_const(lefts):
                    c = _as_const_operand(lefts)
                    r = _emit_vector(rights, depth + 1)
                    if op == "add":
                        return r + c
                    if op == "sub":
                        return c - r
                    if op == "mul":
                        return c * r
                    return constant([_const_float(v) for v in lefts]) / r
                if _all_const(rights):
                    l = _emit_vector(lefts, depth + 1)
                    c = _as_const_operand(rights)
                    if op == "add":
                        return l + c
                    if op == "sub":
                        return l - c
                    if op == "mul":
                        return l * c
                    return l / c
                l = _emit_vector(lefts, depth + 1)
                r = _emit_vector(rights, depth + 1)
                if op == "add":
                    return l + r
                if op == "sub":
                    return l - r
                if op == "mul":
                    return l * r
                return l / r

    # Fallback: group consecutive homogeneous runs into smaller vectorized chunks.
    if n > 1:
        parts = []
        i = 0
        while i < n:
            if _is_const(items[i]):
                j = i + 1
                while j < n and _is_const(items[j]):
                    j += 1
                parts.append(constant([_const_float(v) for v in items[i:j]]))
                i = j
            elif isinstance(items[i], _SymScalar):
                op = items[i].op
                sig = items[i].args[0] if op == "gather" else None
                j = i + 1
                while (
                    j < n
                    and isinstance(items[j], _SymScalar)
                    and items[j].op == op
                    and (op != "gather" or items[j].args[0] is sig)
                ):
                    j += 1
                parts.append(_emit_vector(items[i:j], depth + 1))
                i = j
            else:
                raise _CannotTrace("unsupported element in output")
        if len(parts) > 16:
            raise _CannotTrace("too many heterogeneous scalar fragments")
        return concat(parts)

    raise _CannotTrace("unhandled symbolic scalar")


def try_lower_compute(name, keys, signals, dims, run):
    """Attempt to lower a stateless pure numeric ``compute()`` to native ``Signal`` ops.

    Returns ``{output_name: Signal}`` on success, or ``None`` if the computation
    must remain a ``proc-python`` node.
    """
    if os.environ.get("BOTLAB_TRACE_COMPUTE", "1") == "0":
        return None
    if inspect.iscoroutinefunction(run):
        return None

    sym_inputs = {}
    for key, signal in zip(keys, signals):
        if signal._type == "obs-user-input":
            return None
        dim = _infer_signal_dim(signal)
        if dim is None:
            return None
        sym_inputs[key] = _SymVector(signal, dim)

    traced_run = run
    if isinstance(run, types.FunctionType):
        injected = {}
        if "min" not in run.__globals__:
            injected["min"] = _sym_min
        if "max" not in run.__globals__:
            injected["max"] = _sym_max
        if "sum" not in run.__globals__:
            injected["sum"] = _sym_sum
        if run.__globals__.get("sqrt") is math.sqrt:
            injected["sqrt"] = _sym_sqrt
        if injected:
            traced_run = types.FunctionType(
                run.__code__,
                {**run.__globals__, **injected},
                run.__name__,
                run.__defaults__,
                run.__closure__,
            )

    try:
        raw_outputs = traced_run(sym_inputs, _TraceFrame())
        if inspect.isawaitable(raw_outputs):
            if inspect.iscoroutine(raw_outputs):
                raw_outputs.close()
            return None
        if not isinstance(raw_outputs, dict) or raw_outputs.keys() != dims.keys():
            return None
        # Ensure every declared input signal is consumed and at least one numeric op occurred.
        used_signals = set()
        has_math = False

        def _collect_used(node):
            nonlocal has_math
            if isinstance(node, _SymScalar):
                if node.op == "gather":
                    used_signals.add(id(node.args[0]))
                else:
                    has_math = True
                    for arg in node.args:
                        _collect_used(arg)
            elif isinstance(node, (tuple, list)):
                for item in node:
                    _collect_used(item)

        lowered = {}
        for out_key, expected_dim in dims.items():
            raw_vec = raw_outputs[out_key]
            if isinstance(raw_vec, _SymVector):
                items = list(raw_vec._elements)
            elif isinstance(raw_vec, (list, tuple)):
                items = list(raw_vec)
            else:
                return None
            if len(items) != expected_dim:
                return None
            for item in items:
                _collect_used(item)
            lowered[out_key] = _emit_vector(items)
        if not has_math or not all(id(sig) in used_signals for sig in signals):
            return None
        return lowered
    except _CannotTrace:
        return None
    except Exception:
        # Never swallow or alter real user errors during declaration — fall back
        # to normal proc-python so runtime error behavior stays identical.
        return None
