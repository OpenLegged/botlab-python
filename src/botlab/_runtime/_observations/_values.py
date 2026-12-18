"""Number coercion, vector parsing and the slice/transform chain shared by observation readers."""

import math
from functools import lru_cache

import numpy as np


def _error(prefix, message):
    return ValueError(f"[{prefix}] {message}")


def _number(raw):
    """JS ``Number()`` coercion: null -> 0, bools -> 0/1, numeric strings parse."""
    if raw is None:
        return 0.0
    if isinstance(raw, bool):
        return 1.0 if raw else 0.0
    if isinstance(raw, (int, float, np.integer, np.floating)):
        return float(raw)
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return 0.0
        try:
            return float(stripped)
        except ValueError:
            return float("nan")
    return float("nan")


def _is_integer(value):
    value = float(value)
    return math.isfinite(value) and value.is_integer()


def _flat(source, label):
    """``requireArray`` + flatten: MjData gives 2-D views, TS reads flat ones."""
    if source is None:
        raise _error("mujocoObservations", f"{label} is missing or not array-like")
    try:
        array = np.asarray(source, dtype=np.float64)
    except (TypeError, ValueError):
        raise _error("mujocoObservations", f"{label} is missing or not array-like") from None
    if array.ndim == 0:
        raise _error("mujocoObservations", f"{label} is missing or not array-like")
    return array if array.ndim == 1 else array.reshape(-1)


def _float32_slice(source, label, start=0, end=None):
    """``float32Slice``: bounds-checked finite-checked float32 copy."""
    values = _flat(source, label)
    length = len(values)
    if start < 0:
        raise _error("mujocoObservations", f"{label} slice start {start} is negative")
    if end is not None and end < start:
        raise _error("mujocoObservations", f"{label} slice end {end} is before start {start}")
    if start > length or (end is not None and end > length):
        shown = length if end is None else end
        raise _error(
            "mujocoObservations",
            f"{label} slice {start}:{shown} exceeds length {length}",
        )
    safe_end = length if end is None else end
    output = values[start:safe_end]
    finite = np.isfinite(output)
    if not finite.all():
        raise _error("mujocoObservations", f"{label}[{finite.argmin()}] must be finite")
    return output.astype(np.float32)


# ---------------------------------------------------------------------------
# mujocoObservationTransforms.ts mirror
# ---------------------------------------------------------------------------


def parse_number_list(raw, label):
    if raw is None:
        return None

    if isinstance(raw, (int, float, np.integer, np.floating)) and not isinstance(raw, bool):
        value = _number(raw)
        if not math.isfinite(value):
            raise _error("mujocoObservations", f"{label} must contain finite numbers")
        return [value]

    if isinstance(raw, str):
        parts = [part for part in raw.replace(",", " ").split() if part]
        if not parts:
            return None
        values = [_number(part) for part in parts]
        if not all(math.isfinite(value) for value in values):
            raise _error("mujocoObservations", f"{label} must contain finite numbers")
        return values

    if isinstance(raw, (list, tuple, np.ndarray)):
        values = [_number(value) for value in raw]
        if not all(math.isfinite(value) for value in values):
            raise _error("mujocoObservations", f"{label} must contain finite numbers")
        return values

    raise _error(
        "mujocoObservations",
        f"{label} must be a number, list string, or numeric array",
    )


def _first_present(config, keys):
    """JS ``??`` chain: only ``None`` (and missing keys) fall through."""
    for key in keys:
        if key in config and config[key] is not None:
            return config[key]
    return None


def configured_dim(config, fallback):
    raw = _first_present(config or {}, ("dim",))
    if raw is None or raw == "":
        if fallback > 0:
            return int(math.floor(fallback))
        raise _error("mujocoObservations", "observation dimension could not be inferred")
    dim = _number(raw)
    if math.isfinite(dim) and dim > 0:
        return int(math.floor(dim))
    raise _error(
        "mujocoObservations",
        f"observation dimension must be positive, got {raw}",
    )


def vector_from(raw, dim, label, fallback=0.0):
    if not _is_integer(dim) or dim <= 0:
        raise _error("mujocoObservations", f"{label} dimension must be a positive integer")
    dim = int(dim)
    output = np.full(dim, fallback, dtype=np.float32)
    # Runtime actions are already numeric. Check the entire input before any
    # truncation, just as parse_number_list does for user-provided values.
    if type(raw) is np.ndarray and raw.ndim == 1 and raw.dtype == np.float32:
        if not np.isfinite(raw).all():
            raise _error("mujocoObservations", f"{label} must contain finite numbers")
        output[:raw.size] = raw[:dim]
        return output
    values = parse_number_list(raw, label)
    if not values:
        return output
    count = min(len(values), dim)
    output[:count] = values[:count]
    return output


def constant_vector(config):
    config = config or {}
    values = parse_number_list(_first_present(config, ("values",)), "obs-constant values")
    if not values:
        raise _error("mujocoObservations", "obs-constant requires a finite values array")
    dim = configured_dim(config, len(values))
    if len(values) != dim:
        raise _error(
            "mujocoObservations",
            f"obs-constant values length {len(values)} does not match dim {dim}",
        )
    return np.asarray(values, dtype=np.float32)


def _index_map(raw):
    if isinstance(raw, (list, tuple)) and raw and all(type(i) is int and i >= 0 for i in raw):
        return raw
    values = parse_number_list(raw, "indices")
    if not values:
        return None
    indices = [int(math.trunc(value)) for value in values]
    if any(value < 0 or not _is_integer(value) for value in values):
        raise _error("mujocoObservations", "indices must be non-negative integers")
    return indices


def _mapped_values(values, order):
    if values is None:
        return None
    if len(values) == 1:
        return np.float32(values[0])
    for index in order:
        if index >= len(values):
            raise _error(
                "mujocoObservations",
                f"transform value index {index} exceeds length {len(values)}",
            )
    return np.asarray([values[index] for index in order], dtype=np.float32)


def _mapping(length, indices, defaults, scale):
    """Only configuration is reusable. Both transforms use the source index."""
    defaults = parse_number_list(defaults, "default position")
    indices = _index_map(indices)
    scale = parse_number_list(scale, "scale")
    if indices is not None:
        for index in indices:
            if index < 0 or index >= length:
                raise _error(
                    "mujocoObservations",
                    f"source index {index} exceeds observation length {length}",
                )
    order = range(length) if indices is None else indices
    gather = None if indices is None else np.asarray(indices, dtype=np.intp)
    return gather, _mapped_values(defaults, order), _mapped_values(scale or None, order)


# Lists are the normal project representation. Snapshot their contents so
# edits apply on the next frame. Limit retention across projects and runs.
_cached_mapping = lru_cache(maxsize=64, typed=True)(_mapping)


def _coefficient(raw):
    # Python keys equate -0.0 and 0.0. Numeric strings keep the sign through
    # parse_number_list, including for in-place edits to a vector of scales.
    if isinstance(raw, (float, np.floating)) and raw == 0:
        return str(raw)
    return raw


def _coefficients(raw):
    # Only flat number lists are valid. Leave nested inputs for the parser.
    if isinstance(raw, (list, tuple)):
        return tuple(map(_coefficient, raw))
    return _coefficient(raw)


def transform_vector(values, config):
    """``transformVector``: index gather, default subtraction, scalar/vector scale."""
    config = config or {}
    values = np.asarray(values, dtype=np.float32)
    indices, defaults, scale = config.get("indices"), config.get("defaultAngles"), config.get("scale")
    if indices is None and defaults is None and scale is None:
        return values.copy()
    try:
        gather, defaults, scale = _cached_mapping(
            len(values), tuple(indices) if isinstance(indices, list) else indices,
            _coefficients(defaults), _coefficients(scale),
        )
    except TypeError:
        # NumPy arrays and nested invalid inputs are unhashable. Use the same
        # parser and validation as an uncached call.
        gather, defaults, scale = _mapping(len(values), indices, defaults, scale)
    output = values.copy() if gather is None else values[gather]
    if defaults is not None:
        output -= defaults
    if scale is not None:
        output *= scale
    return output


def _finite_copy(values, label):
    values = _flat(values, label)
    finite = np.isfinite(values)
    if not finite.all():
        raise _error("botlab", f"{label}[{finite.argmin()}] must be finite")
    return values.astype(np.float32)


def _positive_integer(value, label):
    number = _number(value)
    if not _is_integer(number) or number <= 0:
        raise _error("botlab", f"{label} must be a positive integer")
    return int(number)
