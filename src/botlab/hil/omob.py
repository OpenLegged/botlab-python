"""OMOB v1 (OMO Binary) wire codec: BotLab's ``omo`` byte pipe, frame by frame.

The page's simulated robot and a board's control host speak OMOB v1 over the
gateway's opaque ``omo`` pipe (``dev-docs/omo-binary-wire-spec.md``; mirrored
byte for byte from ``omoWire.ts`` / ``omoBinary.ts``). Every frame is a 32-byte
little-endian header and one payload:

* the data plane — STATE, COMMAND, RECEIPT, SENSOR — a binary meta block and
  8-byte-aligned raw sections;
* the control plane — INFO, RESET, MANAGE_REQUEST/REPLY/EVENT, SIM_DETACH,
  TELEMETRY — one compact JSON document.

Hot path: fixed layouts go through precompiled ``struct.Struct`` objects on
``memoryview`` objects, and every decoded numeric or image section is a
``numpy.frombuffer`` view over the frame's bytes — nothing is copied. The
decoded views are read-only and live only as long as the frame's buffer does.

Camera JPEG: ``decode_rgb_jpeg`` turns an RGB frame a SENSOR entry carries into
a ``uint8`` ``(height, width, 3)`` array with the fastest decoder installed —
libjpeg-turbo (PyTurboJPEG), then OpenCV, then Pillow — imported on first use,
so that loading this module loads none of them.

Python 3.10+ (RK3588 boards run 3.10).
"""

from __future__ import annotations

import importlib
import io
import json
import math
import struct
import threading
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from .._compat import SLOTS, zip
from .protocol import MAX_FRAME_BYTES

# ---------------------------------------------------------------------------
# Wire constants (omoWire.ts / export-omob-golden.py)
# ---------------------------------------------------------------------------

OMOB_MAGIC = 0x424F4D4F
OMOB_VERSION = 1
OMOB_HEADER_BYTES = 32
# A frame is one gateway message, so the gateway's 48 MiB budget is the frame's, header included.
OMOB_MAX_FRAME_BYTES = MAX_FRAME_BYTES
OMOB_MAX_PAYLOAD_BYTES = OMOB_MAX_FRAME_BYTES - OMOB_HEADER_BYTES
OMOB_NO_GENERATION = 0xFFFFFFFF

OMO_STATE = 0x01
OMO_COMMAND = 0x02
OMO_RECEIPT = 0x03
OMO_SENSOR = 0x04
OMO_INFO = 0x10
OMO_RESET = 0x11
OMO_MANAGE_REQUEST = 0x12
OMO_MANAGE_REPLY = 0x13
OMO_MANAGE_EVENT = 0x14
OMO_SIM_DETACH = 0x15
OMO_TELEMETRY = 0x16

OMOB_FLAG_KEEP = 0x01
OMOB_FLAG_MORE = 0x02
OMOB_FLAG_DELTA = 0x04

DATA_PLANE = frozenset((OMO_STATE, OMO_COMMAND, OMO_RECEIPT, OMO_SENSOR))
CONTROL_PLANE = frozenset(
    (
        OMO_INFO,
        OMO_RESET,
        OMO_MANAGE_REQUEST,
        OMO_MANAGE_REPLY,
        OMO_MANAGE_EVENT,
        OMO_SIM_DETACH,
        OMO_TELEMETRY,
    )
)
DEVICE_PLANE = frozenset(
    (OMO_MANAGE_REQUEST, OMO_MANAGE_REPLY, OMO_MANAGE_EVENT, OMO_SIM_DETACH)
)
KNOWN_TYPES = DATA_PLANE | CONTROL_PLANE
TYPE_NAMES = {
    OMO_STATE: "state",
    OMO_COMMAND: "command",
    OMO_RECEIPT: "receipt",
    OMO_SENSOR: "sensor",
    OMO_INFO: "info",
    OMO_RESET: "reset",
    OMO_MANAGE_REQUEST: "manage request",
    OMO_MANAGE_REPLY: "manage reply",
    OMO_MANAGE_EVENT: "manage event",
    OMO_SIM_DETACH: "sim detach",
    OMO_TELEMETRY: "telemetry",
}

# Section dtypes.
OMOB_U8 = 0x00
OMOB_U16LE = 0x01
OMOB_F32LE = 0x02
OMOB_F64LE = 0x03
OMOB_I32LE = 0x04
OMOB_U32LE = 0x05
OMOB_RGB8 = 0x06
OMOB_JPEG = 0x07
OMOB_DEPTH16LE = 0x08
OMOB_LABEL16LE = 0x09
OMOB_CONTROLS = 0x0A
DTYPES = frozenset(range(11))
ELEMENT_BYTES = (1, 2, 4, 8, 4, 4, 1, 1, 2, 2, 1)
SIZED_BY_CONTENT = frozenset((OMOB_JPEG, OMOB_CONTROLS))

COMMON_META_BYTES = 16
META_FLAGS_AT = 32
DESC_COUNT_AT = 34
STR_OFF_AT = 36
STR_LEN_AT = 40
DESC_OFF_AT = 44
DESCRIPTOR_BYTES = 32
STRREF_BYTES = 8
STRREF_NULL = 0xFFFFFFFF
FIXED_META_AT = OMOB_HEADER_BYTES + COMMON_META_BYTES  # 48

# Precompiled C structs: every hot-path pack/unpack goes through these.
HEADER_STRUCT = struct.Struct("<IBBBBIIdII")
COMMON_META_STRUCT = struct.Struct("<HHIII")
DESCRIPTOR_STRUCT = struct.Struct("<IHBBIIIIII")
STR_REF_STRUCT = struct.Struct("<II")
ENTRY_STRUCT = struct.Struct("<IIBBBBIIffIIIIf")  # 48-byte SENSOR entry
STATE_FIXED_STRUCT = struct.Struct("<BBHIIIII")
STATE_TAIL_STRUCT = struct.Struct("<qII")
STATE_RESERVED_STRUCT = struct.Struct("<II")
COMMAND_FIXED_STRUCT = struct.Struct("<BBBBdI")
COMMAND_COUNTS_STRUCT = struct.Struct("<IIII")
RECEIPT_FIXED_STRUCT = struct.Struct("<BBBB")
SENSOR_FIXED_STRUCT = struct.Struct("<HHIII")
U8_STRUCT = struct.Struct("<B")
U16_STRUCT = struct.Struct("<H")
U32_STRUCT = struct.Struct("<I")
I32_STRUCT = struct.Struct("<i")
F32_STRUCT = struct.Struct("<f")
# Whole fixed metas, read and written in one go: the fixed fields, then the
# string references, then the counts / tail. Byte for byte the row structs
# above laid next to each other.
STATE_META_STRUCT = struct.Struct("<BBHIIIII" + "II" * 3 + "qII")
COMMAND_META_STRUCT = struct.Struct("<BBBBdI" + "II" * 4 + "IIII")
RECEIPT_META_STRUCT = struct.Struct("<BBBB" + "II" * 3 + "I")


@lru_cache(maxsize=256)
def _row_table(row: struct.Struct, count: int) -> struct.Struct:
    """``count`` rows of one fixed layout, packed or unpacked in a single call.
    The tables of a link keep the same sizes from one frame to the next."""
    return struct.Struct(row.format[0] + row.format[1:] * count)


# Up to this many rows of a table are unpacked in one call; a larger table, which
# only a hostile frame names, takes the per-row path so no huge format is built.
_TABLE_ROWS_AT_ONCE = 64


NP_U8 = np.dtype("u1")
NP_U16LE = np.dtype("<u2")
NP_U32LE = np.dtype("<u4")
NP_I32LE = np.dtype("<i4")
NP_F32LE = np.dtype("<f4")
NP_F64LE = np.dtype("<f8")

# STATE fixed meta
OMO_STATE_PAUSED = 0x01
OMO_STATE_HAS_LAST_APPLIED = 0x02
OMO_STATE_HAS_SESSION = 0x04
OMO_STATE_HAS_REASON = 0x08
OMO_STATE_HAS_PARAMETERS = 0x10
OMO_STATE_HAS_CONTROLS = 0x20
STATE_META_BYTES = 64
STATE_FIXED_END = FIXED_META_AT + STATE_META_BYTES  # 112
STATE_SECTION_NAMES = frozenset(
    ("joints", "qpos", "qvel", "inputs_valid", "parameters", "controls")
)
STATUS_CODES = {"idle": 0, "active": 1, "stopped": 2, "fault": 3}
STATUS_NAMES = ("idle", "active", "stopped", "fault")

# CONTROLS block
CONTROL_KINDS = {"keys": 1, "gamepad": 2, "touch": 3}
CONTROL_KIND_NAMES = {1: "keys", 2: "gamepad", 3: "touch"}

# COMMAND
OMO_COMMAND_HAS_OUTPUT = 0x01
OMO_COMMAND_TELEMETRY_FOLLOWS = 0x02
OMO_COMMAND_HAS_STEP_SUBSTEPS = 0x04
OMO_COMMAND_HAS_EXPIRES_AT = 0x08
OMO_COMMAND_HAS_TARGETS = 0x10
OMO_OUTPUT_NONE = 0
OMO_OUTPUT_CTRL = 1
OMO_OUTPUT_SUBSTEP_PD = 2
OMO_OUTPUT_MIXED = 3
OMO_COMMAND_MODES = {
    "botlab": 0,
    "effort": 1,
    "position_pd": 2,
    "mujoco_ctrl": 3,
    "substep_pd": 4,
}
MODE_NAMES = {v: k for k, v in OMO_COMMAND_MODES.items()}
OMOB_MODE_NONE = 0xFF
COMMAND_META_BYTES = 64
COMMAND_FIXED_END = FIXED_META_AT + COMMAND_META_BYTES  # 112
PD_VALUE_FIELDS = ("target", "kps", "kds", "effortMin", "effortMax")
PD_INDEX_FIELDS = ("ctrlIndices", "qposIndices", "qvelIndices")
PD_FIELDS = PD_VALUE_FIELDS + PD_INDEX_FIELDS
# The sections a COMMAND carries for ``substep_pd``, by field, in the order read.
PD_SECTION_NAMES = tuple(f"substepPd.{field}" for field in PD_FIELDS)
TARGET_FIELDS = {
    "effort": ("tau",),
    "position_pd": ("q_des", "dq_des", "kp", "kd", "tau_ff", "tau_min", "tau_max"),
    "mujoco_ctrl": ("ctrl",),
    "substep_pd": ("target", "kp", "kd", "effort_min", "effort_max"),
}

# RECEIPT
OMO_RECEIPT_HAS_SEQUENCE = 0x01
OMO_RECEIPT_HAS_CONTEXT = 0x02
OMO_RECEIPT_HAS_REASON = 0x04
OMO_RECEIPT_HAS_KIND = 0x08
OMO_RECEIPT_HAS_GENERATION = 0x10
RECEIPT_META_BYTES = 32
RECEIPT_KINDS = {"control": 1, "stop": 2}
RECEIPT_KIND_NAMES = ("", "control", "stop")

# SENSOR
OMO_SENSOR_FLOAT = 0
OMO_SENSOR_RGB8 = 1
OMO_SENSOR_JPEG = 2
OMO_SENSOR_DEPTH16 = 3
OMO_SENSOR_LABEL16 = 4
SENSOR_KIND_NAMES = ("float", "rgb8", "jpeg", "depth16", "label16")
SENSOR_KIND_CODES = {name: i for i, name in enumerate(SENSOR_KIND_NAMES)}
OMO_SENSOR_HAS_AGE_STEPS = 0x01
OMO_SENSOR_HAS_GIMBAL_ANGLES = 0x02
OMO_CAMERA_CHANNELS = {"rgb": 1, "depth": 2, "semantic": 3, "thermal": 4}
SENSOR_META_BYTES = 16
SENSOR_FIXED_END = FIXED_META_AT + SENSOR_META_BYTES  # 64
SENSOR_ENTRY_BYTES = 48

_MISSING = object()


# ---------------------------------------------------------------------------
# Errors and small helpers
# ---------------------------------------------------------------------------


class OmoWireError(ValueError):
    """A frame is malformed and the link must be dropped."""


class OmoWireBroken(OmoWireError):
    """OMOB v1 framing/payload violation."""


class OmoFrameTooLarge(ValueError):
    """A frame exceeds the gateway's 48 MiB single-message limit."""


class OmoConnectionClosed(ConnectionError):
    """The WebSocket peer closed the connection."""


def _broken(detail: str) -> OmoWireBroken:
    return OmoWireBroken(
        f"[omo] what came from the peer is not an OMOB v1 frame: {detail}"
    )


def _frame_too_large(ftype: int, size: int) -> OmoFrameTooLarge:
    hint = (
        " Reduce camera resolution or observation size, then reset."
        if ftype in (OMO_SENSOR, OMO_STATE)
        else ""
    )
    return OmoFrameTooLarge(
        f"[omo] {TYPE_NAMES.get(ftype, 'frame')} frame of {size} bytes exceeds the "
        f"{OMOB_MAX_FRAME_BYTES // (1024 * 1024)} MiB gateway limit.{hint}"
    )


def _align8(value: int) -> int:
    return (value + 7) & ~7


def _as_bytes_mv(data: Any) -> memoryview:
    """Return a contiguous 1-D unsigned-byte memoryview without copying."""
    if isinstance(data, OmoFrame):  # type: ignore[name-defined]
        data = data.bytes
    elif not isinstance(data, (bytes, bytearray, memoryview)):
        maybe = getattr(data, "bytes", None)
        if isinstance(maybe, (bytes, bytearray, memoryview)):
            data = maybe
    mv = data if isinstance(data, memoryview) else memoryview(data)
    if mv.ndim != 1 or not mv.c_contiguous:
        mv = mv.cast("B")
    elif mv.format != "B":
        mv = mv.cast("B")
    return mv


def _get(obj: Any, name: str, default: Any = _MISSING, alias: str | None = None) -> Any:
    if isinstance(obj, Mapping):
        if name in obj:
            return obj[name]
        if alias is not None and alias in obj:
            return obj[alias]
    else:
        if hasattr(obj, name):
            return getattr(obj, name)
        if alias is not None and hasattr(obj, alias):
            return getattr(obj, alias)
    if default is _MISSING:
        raise ValueError(f"[omo] missing required field {name!r}")
    return default


def _u8(value: Any, what: str) -> int:
    # The hot path is a plain int; bool and every other type take the long way.
    if type(value) is int:
        if 0 <= value <= 0xFF:
            return value
        raise ValueError(f"[omo] {what} {value!r} is not a u8")
    if isinstance(value, bool):
        return int(value)
    try:
        result = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"[omo] {what} {value!r} is not a u8") from None
    if result != value or result < 0 or result > 0xFF:
        raise ValueError(f"[omo] {what} {value!r} is not a u8")
    return result


def _u16(value: Any, what: str) -> int:
    if type(value) is int:
        if 0 <= value <= 0xFFFF:
            return value
        raise ValueError(f"[omo] {what} {value!r} is not a u16")
    if isinstance(value, bool):
        value = int(value)
    try:
        result = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"[omo] {what} {value!r} is not a u16") from None
    if result != value or result < 0 or result > 0xFFFF:
        raise ValueError(f"[omo] {what} {value!r} is not a u16")
    return result


def _u32(value: Any, what: str) -> int:
    if type(value) is int:
        if 0 <= value <= 0xFFFFFFFF:
            return value
        raise ValueError(f"[omo] {what} {value!r} is not a u32")
    if isinstance(value, bool):
        value = int(value)
    try:
        result = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"[omo] {what} {value!r} is not a u32") from None
    if result != value or result < 0 or result > 0xFFFFFFFF:
        raise ValueError(f"[omo] {what} {value!r} is not a u32")
    return result


def _i32(value: Any, what: str) -> int:
    if type(value) is int:
        if -0x80000000 <= value <= 0x7FFFFFFF:
            return value
        raise ValueError(f"[omo] {what} {value!r} is not an i32")
    try:
        result = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"[omo] {what} {value!r} is not an i32") from None
    if result != value or result < -0x80000000 or result > 0x7FFFFFFF:
        raise ValueError(f"[omo] {what} {value!r} is not an i32")
    return result


def _i64(value: Any, what: str) -> int:
    if type(value) is int:
        if -(1 << 63) <= value <= (1 << 63) - 1:
            return value
        raise ValueError(f"[omo] {what} {value!r} is not an i64")
    try:
        result = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"[omo] {what} {value!r} is not an i64") from None
    if result != value or result < -(1 << 63) or result > (1 << 63) - 1:
        raise ValueError(f"[omo] {what} {value!r} is not an i64")
    return result


def _utf8_bytes(text: str) -> bytes:
    if not isinstance(text, str):
        raise ValueError(f"[omo] expected a string, got {type(text).__name__}")
    return text.encode("utf-8")


def _utf8_size(text: str) -> int:
    return len(text.encode("utf-8"))


def _decode_utf8(mv: memoryview, offset: int, length: int, what: str) -> str:
    try:
        return mv[offset : offset + length].tobytes().decode("utf-8")
    except UnicodeDecodeError:
        raise _broken(f"{what} is not UTF-8") from None


def _pack_into_f32_scalar(value: float) -> memoryview:
    return memoryview(F32_STRUCT.pack(float(value)))


# ---------------------------------------------------------------------------
# Decoded document objects
# ---------------------------------------------------------------------------


@dataclass(**SLOTS)
class OmoWireHeader:
    type: int
    flags: int
    seq: int
    payload_size: int
    stamp: float
    generation: int
    meta_size: int


@dataclass(**SLOTS)
class OmoSection:
    name: str
    dtype: int
    dims: tuple[int, ...]
    offset: int
    byte_length: int


@dataclass(**SLOTS)
class OmoFrame:
    header: OmoWireHeader
    bytes: memoryview
    payload: Any = None
    text: str | None = None
    document: dict[str, Any] | None = None


@dataclass(**SLOTS)
class OmoInputStatus:
    name: str
    valid: bool


@dataclass(**SLOTS)
class OmoStateView:
    target_id: str
    generation: int
    sequence: int
    stamp: float
    status: str
    paused: bool
    reason: str | None
    session: str | None
    inputs: list[OmoInputStatus]
    last_applied_command_seq: int | None = None
    joints: Any = None
    qpos: Any = None
    qvel: Any = None
    parameters: Any = None
    sim_data: dict[str, Any] | None = None
    controls: list[dict[str, Any]] | None = None


@dataclass(**SLOTS)
class OmoCommandOutput:
    kind: int
    nu: int
    pd_count: int
    ctrl: Any = None
    substep_pd: dict[str, Any] | None = None


@dataclass(**SLOTS)
class OmoCommand:
    target_id: str | None
    generation: int
    sequence: int
    stamp: float
    session: str | None
    controller: str | None
    task: str | None
    kind: str | int
    mode: str | int
    output_kind: int
    expires_at: float
    telemetry_follows: bool
    targets: list[tuple[str, dict[str, float]]]
    output: OmoCommandOutput
    step_substeps: int | None = None


@dataclass(**SLOTS)
class OmoReceipt:
    accepted: bool
    sequence: int | None
    reason: str | None
    stamp: float
    target_id: str | None = None
    generation: int | None = None
    session: str | None = None
    kind: str | None = None


@dataclass(**SLOTS)
class OmoSensorEntry:
    id: str
    kind: str
    channel: int
    sample_seq: int
    width: int
    height: int
    channels: int
    depth_scale: float
    dims: tuple[int, ...]
    data: Any
    section_name: str = ""
    age_steps: int | None = None
    gimbal: dict[str, float] | None = None
    dtype: int | None = None


# ---------------------------------------------------------------------------
# Wire header and control-plane frames
# ---------------------------------------------------------------------------


def read_omo_wire_header(data: Any, length: int | None = None) -> OmoWireHeader:
    """Validate and unpack the 32-byte OMOB v1 header."""
    mv = _as_bytes_mv(data)
    if len(mv) < OMOB_HEADER_BYTES:
        raise _broken(f"a frame of {len(mv)} bytes is shorter than its header")
    (
        magic,
        version,
        flags,
        ftype,
        header_size,
        seq,
        payload_size,
        stamp,
        generation,
        meta_size,
    ) = HEADER_STRUCT.unpack_from(mv, 0)
    if magic != OMOB_MAGIC:
        first = " ".join(f"{b:02x}" for b in mv[0:4])
        raise OmoWireError(
            "[omo] what came from the peer is not an OMOB v1 frame: "
            f"its first bytes are {first}, not 4f 4d 4f 42. "
            "An OMO that still speaks the JSON wire on this pipe is not supported"
        )
    if version != OMOB_VERSION:
        raise _broken(f"version {version}, not {OMOB_VERSION}")
    if header_size != OMOB_HEADER_BYTES:
        raise _broken(
            f"a header of {header_size} bytes, not {OMOB_HEADER_BYTES}"
        )
    if ftype not in KNOWN_TYPES:
        raise _broken(f"type 0x{ftype:02x} is not defined")
    name = TYPE_NAMES.get(ftype, "frame")
    if flags & ~(OMOB_FLAG_KEEP | OMOB_FLAG_MORE | OMOB_FLAG_DELTA):
        raise _broken(f"the {name}'s flags 0x{flags:02x} set bits v1 reserves")
    if flags & OMOB_FLAG_DELTA:
        raise _broken(f"the {name} sets DELTA, which v1 does not carry")
    if ftype in DATA_PLANE and flags & OMOB_FLAG_KEEP:
        raise _broken(
            f"the {name} sets KEEP, which only the control plane latches"
        )
    if flags & OMOB_FLAG_MORE and ftype != OMO_SENSOR:
        raise _broken(
            f"the {name} sets MORE, which only a split sensor sample sets"
        )
    if payload_size > OMOB_MAX_PAYLOAD_BYTES:
        raise _frame_too_large(ftype, OMOB_HEADER_BYTES + payload_size)
    if meta_size > payload_size:
        raise _broken(f"the {name}'s meta_size {meta_size} exceeds its payload")
    if ftype in DATA_PLANE:
        if meta_size % 8 != 0:
            raise _broken(
                f"the {name}'s meta_size {meta_size} is not a multiple of 8"
            )
    elif meta_size != 0:
        raise _broken(
            f"the {name} is control plane and carries a meta_size of {meta_size}"
        )
    if length is not None and length != OMOB_HEADER_BYTES + payload_size:
        raise _broken(
            f"the {name} is {length} bytes long and says "
            f"{OMOB_HEADER_BYTES + payload_size}"
        )
    return OmoWireHeader(
        type=ftype,
        flags=flags,
        seq=seq,
        payload_size=payload_size,
        stamp=stamp,
        generation=generation,
        meta_size=meta_size,
    )


def _json_compact(document: Mapping[str, Any]) -> str:
    try:
        return json.dumps(
            document,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"[omo] control document is not JSON serialisable: {exc}") from None


def encode_omo_control_frame(
    frame_type: int,
    text: str | None = None,
    *,
    document: Mapping[str, Any] | None = None,
    seq: int = 0,
    stamp: float = 0.0,
    generation: int | None = None,
    keep: bool = False,
    flags: int | None = None,
) -> bytearray:
    """Encode one control-plane frame: 32-byte header + raw UTF-8 JSON."""
    if frame_type in DATA_PLANE:
        raise ValueError(
            f"[omo] {TYPE_NAMES.get(frame_type)} frame carries a binary layout, not JSON"
        )
    if frame_type not in CONTROL_PLANE:
        raise ValueError(f"[omo] type 0x{frame_type:02x} is not defined")
    if text is None:
        if document is None:
            raise ValueError("[omo] a control frame needs text or document")
        text = _json_compact(document)
    elif not isinstance(text, str):
        raise ValueError("[omo] control frame text must be str")
    payload = text.encode("utf-8")
    if len(payload) > OMOB_MAX_PAYLOAD_BYTES:
        raise _frame_too_large(frame_type, OMOB_HEADER_BYTES + len(payload))
    if flags is None:
        effective_flags = OMOB_FLAG_KEEP if keep else 0
    else:
        effective_flags = _u8(flags, "flags")
        if effective_flags & ~OMOB_FLAG_KEEP:
            raise ValueError("[omo] control-plane flags may only set KEEP")
    gen = OMOB_NO_GENERATION if generation is None else _u32(generation, "generation")
    out = bytearray(OMOB_HEADER_BYTES + len(payload))
    HEADER_STRUCT.pack_into(
        out,
        0,
        OMOB_MAGIC,
        OMOB_VERSION,
        effective_flags,
        frame_type,
        OMOB_HEADER_BYTES,
        _u32(seq, "seq"),
        len(payload),
        float(stamp),
        gen,
        0,
    )
    out[OMOB_HEADER_BYTES:] = payload
    return out


def decode_omo_control_frame(data: Any) -> OmoFrame:
    mv = _as_bytes_mv(data)
    header = read_omo_wire_header(mv, len(mv))
    if header.type not in CONTROL_PLANE:
        raise _broken(
            f"a frame of type 0x{header.type:02x} was read as a control frame"
        )
    payload = mv[OMOB_HEADER_BYTES : OMOB_HEADER_BYTES + header.payload_size]
    try:
        text = payload.tobytes().decode("utf-8")
    except UnicodeDecodeError:
        raise _broken(
            f"the {TYPE_NAMES.get(header.type)}'s payload is not UTF-8"
        ) from None

    def _reject_constant(value: str) -> None:
        raise ValueError(value)

    try:
        document = json.loads(text, parse_constant=_reject_constant)
    except (ValueError, TypeError):
        raise _broken(
            f"the {TYPE_NAMES.get(header.type)}'s payload is not JSON"
        ) from None
    if not isinstance(document, dict):
        raise _broken(
            f"the {TYPE_NAMES.get(header.type)}'s payload is not a JSON object"
        )
    return OmoFrame(header=header, bytes=mv, payload=None, text=text, document=document)


# ---------------------------------------------------------------------------
# Binary meta writer / reader (shared by all data-plane frames)
# ---------------------------------------------------------------------------


# Laid-out frames by layout (see ``_Writer.__init__``): bytes, meta size, section
# offsets, string references and the extra-table offset. Bounded, so a link that
# keeps changing shapes does not grow it without end. A gateway may encode from
# more than one thread, so the cache is only read or changed under its lock.
_LAYOUTS: dict[tuple, tuple[bytes, int, tuple[int, ...], tuple, int]] = {}
_LAYOUTS_LOCK = threading.Lock()
_LAYOUTS_MAX = 16


class _Plan:
    __slots__ = ("fixed", "extra", "strings", "sections")

    def __init__(self) -> None:
        # Bytes between the 16-byte common meta and the string table.
        self.fixed = 0
        # Bytes of an extra table between strings and descriptors (SENSOR).
        self.extra = 0
        self.strings: list[str | None] = []
        # (name_string_index, dtype, dims, payload_memoryview)
        self.sections: list[tuple[int, int, tuple[int, ...], memoryview]] = []

    def string(self, text: str | None) -> int:
        self.strings.append(text)
        return len(self.strings) - 1

    def section(
        self,
        name_index: int,
        dtype: int,
        dims: Sequence[int],
        payload: Any,
    ) -> int:
        if isinstance(payload, memoryview):
            mv = payload
            if mv.ndim != 1 or mv.format != "B":
                mv = mv.cast("B")
        else:
            mv = memoryview(payload)
            if mv.ndim != 1 or mv.format != "B":
                mv = mv.cast("B")
        self.sections.append((name_index, int(dtype), tuple(int(d) for d in dims), mv))
        return len(self.sections) - 1


class _Writer:
    """Lays out a data-plane frame once; every section value is written once."""

    __slots__ = ("out", "extra", "plan", "str_refs", "offsets")

    def __init__(
        self,
        ftype: int,
        *,
        seq: int,
        stamp: float,
        generation: int,
        flags: int,
        plan: _Plan,
    ) -> None:
        self.plan = plan
        if len(plan.sections) > 0xFFFF:
            raise ValueError(
                f"[omo] a frame names {len(plan.sections)} sections; at most 65535 fit"
            )
        # What fixes the layout of every byte but the payloads and the header's
        # per-frame fields: the type, the flags, the fixed sizes, the strings and
        # the sections (name, dtype, dims, payload length). The command for a
        # robot is such a layout, laid out once and then met every frame.
        layout = (
            ftype,
            flags,
            plan.fixed,
            plan.extra,
            tuple(plan.strings),
            tuple(
                (name, dtype, dims, len(payload))
                for name, dtype, dims, payload in plan.sections
            ),
        )
        with _LAYOUTS_LOCK:
            cached = _LAYOUTS.get(layout)
        if cached is not None:
            template, meta_size, offsets, self.str_refs, self.extra = cached
            out = bytearray(template)
            self.out = out
            self.offsets = offsets
            # Checked every time, in the order a fresh layout checks them.
            HEADER_STRUCT.pack_into(
                out,
                0,
                OMOB_MAGIC,
                OMOB_VERSION,
                _u8(flags, "flags"),
                _u8(ftype, "frame type"),
                OMOB_HEADER_BYTES,
                _u32(seq, "sequence"),
                len(template) - OMOB_HEADER_BYTES,
                float(stamp),
                _u32(generation, "generation"),
                meta_size,
            )
            out_mv = memoryview(out)
            for (_, _, _, payload), at in zip(plan.sections, offsets):
                if len(payload):
                    out_mv[at : at + len(payload)] = payload
            out_mv.release()
            return
        encoded_strings: list[bytes | None] = []
        str_refs: list[tuple[int, int] | None] = []
        string_offset = 0
        for text in plan.strings:
            if text is None:
                encoded_strings.append(None)
                str_refs.append(None)
                continue
            raw = _utf8_bytes(text)
            encoded_strings.append(raw)
            str_refs.append((string_offset, len(raw)))
            string_offset += len(raw)
        self.str_refs = str_refs
        str_len = string_offset
        str_off = FIXED_META_AT + plan.fixed
        extra = _align8(str_off + str_len)
        desc_off = _align8(extra + plan.extra)
        meta_size = _align8(desc_off + DESCRIPTOR_BYTES * len(plan.sections)) - OMOB_HEADER_BYTES
        offsets: list[int] = []
        at = OMOB_HEADER_BYTES + meta_size
        for _, _, _, payload in plan.sections:
            at = _align8(at)
            offsets.append(at)
            at += len(payload)
        if at > OMOB_MAX_FRAME_BYTES:
            raise _frame_too_large(ftype, at)
        self.offsets = offsets
        self.extra = extra
        out = bytearray(at)
        self.out = out
        HEADER_STRUCT.pack_into(
            out,
            0,
            OMOB_MAGIC,
            OMOB_VERSION,
            _u8(flags, "flags"),
            _u8(ftype, "frame type"),
            OMOB_HEADER_BYTES,
            _u32(seq, "sequence"),
            at - OMOB_HEADER_BYTES,
            float(stamp),
            _u32(generation, "generation"),
            meta_size,
        )
        COMMON_META_STRUCT.pack_into(
            out,
            META_FLAGS_AT,
            0,
            len(plan.sections),
            str_off,
            str_len,
            desc_off,
        )
        if string_offset:
            # One write for the whole table: the strings in their order, each
            # after the previous one, a null one adding nothing.
            out[str_off : str_off + string_offset] = b"".join(
                raw or b"" for raw in encoded_strings
            )
        descriptors: list[int] = []
        for index, (name_index, dtype, dims, payload) in enumerate(plan.sections):
            if name_index < 0 or name_index >= len(str_refs):
                raise ValueError("[omo] section name string index out of range")
            name_ref = str_refs[name_index]
            if name_ref is None:
                raise ValueError("[omo] a section needs a non-null name")
            if dtype not in DTYPES:
                raise ValueError(f"[omo] unknown section dtype {dtype}")
            rank = len(dims)
            if rank < 1 or rank > 4:
                raise ValueError(f"[omo] section dims rank {rank} is not 1..4")
            checked_dims = [_u32(d, "dimension") for d in dims]
            descriptors += (
                name_ref[0], name_ref[1], dtype, rank,
                *checked_dims, *([0] * (4 - rank)), offsets[index], len(payload),
            )
        # One pack for the whole descriptor table, after every descriptor was
        # checked in order as before: the same bytes, whichever fails first.
        if descriptors:
            _row_table(DESCRIPTOR_STRUCT, len(plan.sections)).pack_into(out, desc_off, *descriptors)
        # The frame with everything but its payloads and fixed meta: what the
        # next frame of this layout starts from.
        with _LAYOUTS_LOCK:
            if len(_LAYOUTS) >= _LAYOUTS_MAX:
                _LAYOUTS.clear()
            _LAYOUTS[layout] = (
                bytes(out),
                meta_size,
                tuple(offsets),
                tuple(str_refs),
                extra,
            )
        out_mv = memoryview(out)
        for index, (_, _, _, payload) in enumerate(plan.sections):
            if len(payload):
                off = offsets[index]
                out_mv[off : off + len(payload)] = payload
        out_mv.release()

    def ref_pair(self, index: int) -> tuple[int, int]:
        ref = self.str_refs[index]
        return (STRREF_NULL, 0) if ref is None else ref


class _Reader:
    __slots__ = ("mv", "header", "str_off", "str_len", "sections", "_by_name")

    def __init__(self, mv: memoryview, header: OmoWireHeader, fixed_end: int) -> None:
        self.mv = mv
        self.header = header
        meta_end = OMOB_HEADER_BYTES + header.meta_size
        if meta_end < fixed_end:
            raise _broken(
                f"the meta block of {header.meta_size} bytes ends before the fixed meta does"
            )
        meta_flags, desc_count, str_off, str_len, desc_off = COMMON_META_STRUCT.unpack_from(
            mv, META_FLAGS_AT
        )
        if meta_flags != 0:
            raise _broken(
                f"meta_flags 0x{meta_flags:x} sets bits v1 does not define"
            )
        if str_off < fixed_end or str_off + str_len > meta_end:
            raise _broken("the string table lies outside the meta block")
        if (
            desc_off < str_off + str_len
            or desc_off % 8 != 0
            or desc_off + desc_count * DESCRIPTOR_BYTES > meta_end
        ):
            raise _broken(
                "the descriptor table lies outside the meta block or is not aligned"
            )
        self.str_off = str_off
        self.str_len = str_len
        sections: list[OmoSection] = []
        by_name: dict[str, OmoSection] = {}
        end = meta_end
        # Every descriptor at once (the table was just checked to lie inside
        # the meta block); each is still judged in its turn, in order.
        table = (
            _row_table(DESCRIPTOR_STRUCT, desc_count).unpack_from(mv, desc_off)
            if desc_count <= _TABLE_ROWS_AT_ONCE else ()
        )
        for index in range(desc_count):
            if table:
                at = index * 10
                (
                    name_off,
                    name_len,
                    dtype,
                    rank,
                    d0,
                    d1,
                    d2,
                    d3,
                    offset,
                    byte_length,
                ) = table[at : at + 10]
            else:
                (
                    name_off,
                    name_len,
                    dtype,
                    rank,
                    d0,
                    d1,
                    d2,
                    d3,
                    offset,
                    byte_length,
                ) = DESCRIPTOR_STRUCT.unpack_from(mv, desc_off + index * DESCRIPTOR_BYTES)
            if dtype not in DTYPES or rank < 1 or rank > 4:
                raise _broken(f"section {index} has dtype {dtype} and rank {rank}")
            all_dims = (d0, d1, d2, d3)
            past_rank = d3 | (d2 if rank < 3 else 0) | (d1 if rank < 2 else 0)
            if past_rank:
                raise _broken(f"section {index} sets a dimension past its rank")
            shape = all_dims[:rank]
            elements = 1
            for dim in shape:
                elements *= dim
            if dtype not in SIZED_BY_CONTENT:
                expected = elements * ELEMENT_BYTES[dtype]
                if byte_length != expected:
                    shape_text = "x".join(str(d) for d in shape)
                    raise _broken(
                        f"section {index} is {byte_length} bytes; its {shape_text} of dtype {dtype} take {expected}"
                    )
            if (
                offset < meta_end
                or offset % 8 != 0
                or offset + byte_length > len(mv)
            ):
                raise _broken(
                    f"section {index} lies outside the frame's data area or is not 8-byte aligned"
                )
            if offset < end:
                raise _broken(f"section {index} overlaps the section before it")
            end = offset + byte_length
            if name_off + name_len > str_len:
                raise _broken(f"section {index}'s name lies outside the string table")
            name = _decode_utf8(mv, str_off + name_off, name_len, f"section {index}'s name")
            if name in by_name:
                raise _broken(f'section "{name}" is described twice')
            section = OmoSection(name, dtype, shape, offset, byte_length)
            sections.append(section)
            by_name[name] = section
        self.sections = sections
        self._by_name = by_name

    def section(self, name: str) -> OmoSection | None:
        return self._by_name.get(name)

    def text(self, offset: int, length: int, what: str) -> str:
        if offset + length > self.str_len:
            raise _broken(f"{what} lies outside the string table")
        return _decode_utf8(self.mv, self.str_off + offset, length, what)

    def ref(self, offset: int, length: int) -> str | None:
        """What a ``(offset, length)`` string reference names."""
        if offset == STRREF_NULL:
            if length != 0:
                raise _broken("a null string reference has a length")
            return None
        return self.text(offset, length, "a string reference")

    def string(self, at: int) -> str | None:
        return self.ref(*STR_REF_STRUCT.unpack_from(self.mv, at))

    def typed(self, section: OmoSection, dtype: np.dtype) -> np.ndarray:
        off = section.offset
        return np.frombuffer(
            self.mv[off : off + section.byte_length], dtype=dtype
        )


def _data_frame_mv(data: Any, expected_type: int) -> tuple[memoryview, OmoWireHeader]:
    mv = _as_bytes_mv(data)
    header = read_omo_wire_header(mv, len(mv))
    if header.type != expected_type:
        raise _broken(
            f"a frame of type 0x{header.type:02x} was read as type 0x{expected_type:02x}"
        )
    return mv, header


# ---------------------------------------------------------------------------
# Section payload helpers
# ---------------------------------------------------------------------------


def _f32_section(values: Any, what: str) -> tuple[memoryview, np.ndarray]:
    if isinstance(values, np.ndarray):
        arr = values if values.dtype == NP_F32LE else np.ascontiguousarray(values, dtype=NP_F32LE)
    else:
        arr = np.asarray(values, dtype=NP_F32LE)
    if not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr)
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    return memoryview(arr).cast("B"), arr


def _f64_section(values: Any) -> tuple[memoryview, np.ndarray]:
    if isinstance(values, np.ndarray):
        arr = values if values.dtype == NP_F64LE else np.ascontiguousarray(values, dtype=NP_F64LE)
    else:
        arr = np.asarray(values, dtype=NP_F64LE)
    if not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr)
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    return memoryview(arr).cast("B"), arr


def _i32_section(values: Any) -> tuple[memoryview, np.ndarray]:
    if isinstance(values, np.ndarray):
        arr = values if values.dtype == NP_I32LE else np.ascontiguousarray(values, dtype=NP_I32LE)
    else:
        arr = np.asarray(values, dtype=NP_I32LE)
    if not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr)
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    return memoryview(arr).cast("B"), arr


def _u8_raw_section(
    values: Any,
) -> tuple[memoryview, int]:
    if isinstance(values, (bytes, bytearray, memoryview)):
        mv = _as_bytes_mv(values)
        return mv, len(mv)
    if isinstance(values, np.ndarray):
        if values.dtype != NP_U8:
            arr = np.ascontiguousarray(values, dtype=NP_U8)
        elif not values.flags.c_contiguous:
            arr = np.ascontiguousarray(values)
        else:
            arr = values
    else:
        arr = np.asarray(values, dtype=NP_U8)
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    return memoryview(arr).cast("B"), arr.size


def _u16_raw_section(
    values: Any,
) -> tuple[memoryview, int]:
    if isinstance(values, (bytes, bytearray, memoryview)):
        mv = _as_bytes_mv(values)
        if len(mv) % 2 != 0:
            raise ValueError("[omo] a 16-bit array needs an even byte length")
        return mv, len(mv) // 2
    if isinstance(values, np.ndarray):
        if values.dtype == NP_U16LE:
            arr = values if values.flags.c_contiguous else np.ascontiguousarray(values)
        else:
            arr = np.ascontiguousarray(values, dtype=NP_U16LE)
    else:
        arr = np.asarray(values, dtype=NP_U16LE)
    if not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr)
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    return memoryview(arr).cast("B"), arr.size


# ---------------------------------------------------------------------------
# CONTROLS block (the user-input block of a STATE)
# ---------------------------------------------------------------------------


def encode_omo_controls(controls: Iterable[Any]) -> bytearray:
    controls_list = list(controls)
    size = 2
    for command in controls_list:
        ctype = _get(command, "type")
        size += 4
        if ctype == "gamepad":
            for pad in _get(command, "pads", []):
                pid = _get(pad, "id")
                axes = _get(pad, "axes", [])
                buttons = _get(pad, "buttons", [])
                size = ((size + 2 + _utf8_size(pid) + 10 + 3) & ~3) + 4 * (
                    len(axes) + len(buttons)
                )
        elif ctype in ("keys", "touch"):
            for key in _get(command, "pressed", []):
                size += 2 + _utf8_size(key)
        else:
            raise ValueError(f"[omo] unknown control type {ctype!r}")
    out = bytearray(size)
    at = 0
    U16_STRUCT.pack_into(out, at, len(controls_list))
    at += 2

    def write_text(value: str) -> None:
        nonlocal at
        raw = _utf8_bytes(value)
        U16_STRUCT.pack_into(out, at, len(raw))
        at += 2
        out[at : at + len(raw)] = raw
        at += len(raw)

    for command in controls_list:
        ctype = _get(command, "type")
        kind = CONTROL_KINDS.get(ctype)
        if kind is None:
            raise ValueError(f"[omo] unknown control type {ctype!r}")
        flags = 1 if ctype == "touch" and bool(_get(command, "active", False)) else 0
        pads = _get(command, "pads", []) if ctype == "gamepad" else []
        pressed = _get(command, "pressed", []) if ctype != "gamepad" else []
        items = len(pads) if ctype == "gamepad" else len(pressed)
        out[at] = kind
        out[at + 1] = flags
        U16_STRUCT.pack_into(out, at + 2, _u16(items, "control items"))
        at += 4
        if ctype != "gamepad":
            for key in pressed:
                write_text(key)
            continue
        for pad in pads:
            write_text(_get(pad, "id"))
            pad_index = _i32(_get(pad, "index", 0), "gamepad index")
            connected = bool(_get(pad, "connected", False))
            axes = _get(pad, "axes", [])
            buttons = _get(pad, "buttons", [])
            I32_STRUCT.pack_into(out, at, pad_index)
            out[at + 4] = 1 if connected else 0
            out[at + 5] = 0
            U16_STRUCT.pack_into(out, at + 6, _u16(len(axes), "gamepad axes"))
            U16_STRUCT.pack_into(out, at + 8, _u16(len(buttons), "gamepad buttons"))
            at = (at + 10 + 3) & ~3
            for axis in axes:
                F32_STRUCT.pack_into(out, at, float(axis))
                at += 4
            for button in buttons:
                value = (
                    _get(button, "value")
                    if isinstance(button, Mapping) or hasattr(button, "value")
                    else button
                )
                F32_STRUCT.pack_into(out, at, float(value))
                at += 4
    if at != size:
        raise AssertionError(
            f"[omo] the controls block was laid out as {size} bytes and {at} were written"
        )
    return out


def decode_omo_controls(data: Any) -> list[dict[str, Any]]:
    mv = _as_bytes_mv(data)
    length = len(mv)

    def fail(detail: str) -> None:
        raise _broken(f"the controls block {detail}")

    if length < 2:
        fail("is shorter than its count")
    count = U16_STRUCT.unpack_from(mv, 0)[0]
    controls: list[dict[str, Any]] = []
    at = 2

    def read_text(what: str) -> str:
        nonlocal at
        if at + 2 > length:
            fail(f"ends inside a {what}")
        n = U16_STRUCT.unpack_from(mv, at)[0]
        at += 2
        if at + n > length:
            fail(f"ends inside a {what}")
        try:
            value = mv[at : at + n].tobytes().decode("utf-8")
        except UnicodeDecodeError:
            fail(f"carries a {what} that is not UTF-8")
        at += n
        return value

    for index in range(count):
        if at + 4 > length:
            fail("ends inside a command")
        kind = mv[at]
        flags = mv[at + 1]
        items = U16_STRUCT.unpack_from(mv, at + 2)[0]
        at += 4
        if (
            kind < 1
            or kind > 3
            or flags > 1
            or (kind != CONTROL_KINDS["touch"] and flags != 0)
        ):
            fail(f"has command {index} of kind {kind} with flags {flags}")
        ctype = CONTROL_KIND_NAMES[kind]
        if ctype != "gamepad":
            pressed = [read_text("key") for _ in range(items)]
            if ctype == "touch":
                controls.append({"type": "touch", "active": flags == 1, "pressed": pressed})
            else:
                controls.append({"type": "keys", "pressed": pressed})
            continue
        pads: list[dict[str, Any]] = []
        for _ in range(items):
            pid = read_text("pad id")
            if at + 10 > length:
                fail("ends inside a gamepad")
            index_value = I32_STRUCT.unpack_from(mv, at)[0]
            connected = mv[at + 4]
            axes_n = U16_STRUCT.unpack_from(mv, at + 6)[0]
            buttons_n = U16_STRUCT.unpack_from(mv, at + 8)[0]
            if connected > 1 or mv[at + 5] != 0:
                fail("has a gamepad whose connected or reserved byte is set wrong")
            at = (at + 10 + 3) & ~3
            if at + 4 * (axes_n + buttons_n) > length:
                fail("ends inside a gamepad's floats")
            pad: dict[str, Any] = {
                "id": pid,
                "index": index_value,
                "connected": connected == 1,
                "axes": [],
                "buttons": [],
            }
            for axis in range(axes_n):
                pad["axes"].append(F32_STRUCT.unpack_from(mv, at + 4 * axis)[0])
            for button in range(buttons_n):
                value = F32_STRUCT.unpack_from(mv, at + 4 * (axes_n + button))[0]
                pad["buttons"].append({"pressed": value > 0.5, "value": value})
            at += 4 * (axes_n + buttons_n)
            pads.append(pad)
        controls.append({"type": "gamepad", "pads": pads})
    if at != length:
        fail(f"is {length} bytes and ends at {at}")
    return controls


# ---------------------------------------------------------------------------
# STATE
# ---------------------------------------------------------------------------


def _joints_section(joints: Any) -> tuple[memoryview, int]:
    if joints is None:
        return memoryview(b""), 0
    if isinstance(joints, np.ndarray):
        arr = np.ascontiguousarray(joints, dtype=NP_F32LE)
        if arr.ndim == 2:
            if arr.shape[1] != 3:
                raise ValueError("[omo] joints must have shape [njoints, 3]")
            n = arr.shape[0]
            flat = arr.reshape(-1)
        elif arr.ndim == 1:
            if arr.size % 3 != 0:
                raise ValueError("[omo] joints flat array is not a multiple of 3")
            n = arr.size // 3
            flat = arr
        else:
            raise ValueError("[omo] joints must be a 1-D or 2-D array")
        return (memoryview(flat).cast("B"), n) if n else (memoryview(b""), 0)
    seq = list(joints)
    if not seq:
        return memoryview(b""), 0
    first = seq[0]
    if isinstance(first, (tuple, list)) and len(first) >= 3 and not isinstance(
        first[0], str
    ):
        arr = np.empty((len(seq), 3), dtype=NP_F32LE)
        for i, joint in enumerate(seq):
            arr[i, 0] = float(joint[0])
            arr[i, 1] = float(joint[1])
            arr[i, 2] = float(joint[2])
        return memoryview(arr).cast("B"), len(seq)
    if isinstance(first, Mapping) or hasattr(first, "position") or hasattr(first, "velocity"):
        arr = np.empty((len(seq), 3), dtype=NP_F32LE)
        for i, joint in enumerate(seq):
            arr[i, 0] = float(_get(joint, "position"))
            arr[i, 1] = float(_get(joint, "velocity"))
            arr[i, 2] = float(_get(joint, "effort"))
        return memoryview(arr).cast("B"), len(seq)
    arr = np.ascontiguousarray(seq, dtype=NP_F32LE)
    if arr.ndim == 2 and arr.shape[1] == 3:
        return memoryview(arr.reshape(-1)).cast("B"), arr.shape[0]
    if arr.size % 3 != 0:
        raise ValueError("[omo] joints flat sequence is not a multiple of 3")
    return memoryview(arr.reshape(-1)).cast("B"), arr.size // 3


def _input_name_valid(item: Any) -> tuple[str, bool]:
    if isinstance(item, Mapping):
        return item["name"], bool(item["valid"])
    if isinstance(item, (tuple, list)):
        return item[0], bool(item[1])
    return _get(item, "name"), bool(_get(item, "valid"))


def encode_omo_state_frame(state: Any) -> bytearray:
    inputs = list(_get(state, "inputs", []))
    joints = _get(state, "joints", None)
    qpos = _get(state, "qpos", None)
    qvel = _get(state, "qvel", None)
    parameters = _get(state, "parameters", None)
    sim_data = _get(state, "sim_data", None)
    controls_doc = _get(state, "controls", None)
    if (qpos is None) != (qvel is None):
        raise ValueError("[omo] a state carries qpos and qvel together")
    target_id = _get(state, "target_id")
    reason = _get(state, "reason", None)
    session = _get(state, "session", None)
    paused = bool(_get(state, "paused", False))
    status_value = _get(state, "status")
    if isinstance(status_value, str):
        if status_value not in STATUS_CODES:
            raise ValueError(f"[omo] {status_value!r} is not a state status")
        status_code = STATUS_CODES[status_value]
    else:
        status_code = int(status_value)
        if status_code < 0 or status_code >= len(STATUS_NAMES):
            raise ValueError(f"[omo] {status_value!r} is not a state status")
    last_applied_value = _get(state, "last_applied_command_seq", None)
    last_applied = (
        None
        if last_applied_value is None
        else _i64(last_applied_value, "last_applied_command_seq")
    )
    controls_block: bytearray | None = None
    control_count = 0
    if controls_doc is not None:
        control_list = list(controls_doc)
        control_count = len(control_list)
        if control_count:
            controls_block = encode_omo_controls(control_list)
    flags = (
        (OMO_STATE_PAUSED if paused else 0)
        | (OMO_STATE_HAS_LAST_APPLIED if last_applied is not None else 0)
        | (OMO_STATE_HAS_SESSION if session is not None else 0)
        | (OMO_STATE_HAS_REASON if reason is not None else 0)
        | (OMO_STATE_HAS_PARAMETERS if parameters is not None else 0)
        | (OMO_STATE_HAS_CONTROLS if controls_block is not None else 0)
    )
    if len(inputs) > 0xFFFF:
        raise ValueError("[omo] a state carries more than 65535 inputs")

    plan = _Plan()
    plan.fixed = STATE_META_BYTES + STRREF_BYTES * len(inputs)
    target_idx = plan.string(target_id)
    reason_idx = plan.string(reason)
    session_idx = plan.string(session)
    input_name_idxs = [plan.string(_input_name_valid(item)[0]) for item in inputs]

    njoints = 0
    nq = 0
    nv = 0
    nparam = 0

    def add_section(name: str, dtype: int, dims: Sequence[int], payload: memoryview) -> None:
        plan.section(plan.string(name), dtype, dims, payload)

    joints_payload, njoints = _joints_section(joints)
    if njoints > 0:
        add_section("joints", OMOB_F32LE, (njoints, 3), joints_payload)

    qpos_payload = memoryview(b"")
    if qpos is not None:
        qpos_payload, qpos_arr = _f32_section(qpos, "qpos")
        nq = qpos_arr.size
        if nq > 0:
            add_section("qpos", OMOB_F32LE, (nq,), qpos_payload)

    qvel_payload = memoryview(b"")
    if qvel is not None:
        qvel_payload, qvel_arr = _f32_section(qvel, "qvel")
        nv = qvel_arr.size
        if nv > 0:
            add_section("qvel", OMOB_F32LE, (nv,), qvel_payload)

    if inputs:
        valid_bytes = bytes(1 if _input_name_valid(item)[1] else 0 for item in inputs)
        add_section(
            "inputs_valid", OMOB_U8, (len(inputs),), memoryview(valid_bytes)
        )

    if parameters is not None:
        parameters_payload, parameters_arr = _f32_section(parameters, "parameters")
        nparam = parameters_arr.size
        add_section("parameters", OMOB_F32LE, (nparam,), parameters_payload)

    if sim_data is not None:
        for field, values in sim_data.items():
            if isinstance(values, np.ndarray):
                if values.size == 0:
                    continue
                if values.dtype == NP_F32LE:
                    arr = values if values.flags.c_contiguous else np.ascontiguousarray(values)
                    arr = arr.reshape(-1)
                    payload = memoryview(arr).cast("B")
                    dtype = OMOB_F32LE
                else:
                    payload, arr = _f64_section(values)
                    dtype = OMOB_F64LE
            else:
                if len(values) == 0:
                    continue
                payload, arr = _f64_section(values)
                dtype = OMOB_F64LE
            add_section(f"sim_data.{field}", dtype, (arr.size,), payload)

    if controls_block is not None:
        add_section(
            "controls",
            OMOB_CONTROLS,
            (len(controls_block),),
            memoryview(controls_block),
        )

    writer = _Writer(
        OMO_STATE,
        seq=_u32(_get(state, "sequence"), "sequence"),
        stamp=float(_get(state, "stamp")),
        generation=_u32(_get(state, "generation"), "generation"),
        flags=0,
        plan=plan,
    )
    out = writer.out
    STATE_META_STRUCT.pack_into(
        out,
        FIXED_META_AT,
        status_code,
        flags,
        len(inputs),
        njoints,
        nq,
        nv,
        nparam,
        control_count,
        *writer.ref_pair(target_idx),
        *writer.ref_pair(reason_idx),
        *writer.ref_pair(session_idx),
        0 if last_applied is None else last_applied,
        0,
        0,
    )
    if input_name_idxs:
        refs: list[int] = []
        for name_idx in input_name_idxs:
            refs += writer.ref_pair(name_idx)
        _row_table(STR_REF_STRUCT, len(input_name_idxs)).pack_into(out, STATE_FIXED_END, *refs)
    return out


def decode_omo_state_frame(data: Any) -> OmoStateView:
    mv, header = _data_frame_mv(data, OMO_STATE)
    input_count = U16_STRUCT.unpack_from(mv, FIXED_META_AT + 2)[0]
    reader = _Reader(mv, header, STATE_FIXED_END + input_count * STRREF_BYTES)
    # The whole fixed meta, in one read: past ``_Reader`` the frame holds all of it.
    (
        status_code,
        flags,
        header_inputs,
        njoints,
        nq,
        nv,
        parameter_count,
        control_count,
        target_off,
        target_len,
        reason_off,
        reason_len,
        session_off,
        session_len,
        last_applied,
        reserved0,
        reserved1,
    ) = STATE_META_STRUCT.unpack_from(mv, FIXED_META_AT)
    if status_code >= len(STATUS_NAMES):
        raise _broken(
            f"STATE status {status_code} is not one of idle, active, stopped, fault"
        )
    if (flags & 0xC0) != 0 or reserved0 != 0 or reserved1 != 0:
        raise _broken("STATE sets reserved bits")
    target_id = reader.ref(target_off, target_len)
    if target_id is None or target_id == "":
        raise _broken("STATE names no target")
    reason = reader.ref(reason_off, reason_len)
    session = reader.ref(session_off, session_len)

    def has(bit: int) -> bool:
        return (flags & bit) != 0

    if has(OMO_STATE_HAS_REASON) != (reason is not None) or has(
        OMO_STATE_HAS_SESSION
    ) != (session is not None):
        raise _broken(
            "STATE flags and string references disagree on its reason or session"
        )

    def section_of(name: str, dtype: int, rank: int = 1) -> OmoSection:
        section = reader.section(name)
        if section is None or section.dtype != dtype or len(section.dims) != rank:
            raise _broken(
                f"STATE has no {name} section of dtype {dtype} and rank {rank}"
            )
        return section

    input_names: list[str] = []
    if input_count > 0:
        names = (
            _row_table(STR_REF_STRUCT, input_count).unpack_from(mv, STATE_FIXED_END)
            if input_count <= _TABLE_ROWS_AT_ONCE
            else ()
        )
        for index in range(input_count):
            if names:
                name = reader.ref(names[index * 2], names[index * 2 + 1])
            else:
                name = reader.string(STATE_FIXED_END + index * STRREF_BYTES)
            if name is None:
                raise _broken("STATE names an input by a null reference")
            input_names.append(name)

    joints = None
    if njoints > 0:
        section = section_of("joints", OMOB_F32LE, 2)
        if section.dims[0] != njoints or section.dims[1] != 3:
            raise _broken("STATE joints are not [njoints, 3]")
        joints = reader.typed(section, NP_F32LE)
    qpos = None
    if nq > 0:
        qpos = reader.typed(section_of("qpos", OMOB_F32LE), NP_F32LE)
    qvel = None
    if nv > 0:
        qvel = reader.typed(section_of("qvel", OMOB_F32LE), NP_F32LE)
    if has(OMO_STATE_HAS_PARAMETERS) != (
        parameter_count > 0 and reader.section("parameters") is not None
    ):
        raise _broken("STATE flags and sections disagree on parameters")
    parameters = None
    if parameter_count > 0:
        parameters = reader.typed(section_of("parameters", OMOB_F32LE), NP_F32LE)
    if has(OMO_STATE_HAS_CONTROLS) != (reader.section("controls") is not None) or has(
        OMO_STATE_HAS_CONTROLS
    ) != (control_count > 0):
        raise _broken("STATE flags, control_count and controls block disagree")
    controls = None
    if has(OMO_STATE_HAS_CONTROLS):
        section = reader.section("controls")
        assert section is not None
        controls = decode_omo_controls(
            mv[section.offset : section.offset + section.byte_length]
        )
        if len(controls) != control_count:
            raise _broken("STATE control_count and controls block disagree")
    inputs: list[OmoInputStatus] = []
    if input_count > 0:
        valid_section = section_of("inputs_valid", OMOB_U8)
        valid = reader.typed(valid_section, NP_U8)
        if valid.size != input_count:
            raise _broken("STATE inputs_valid is not [inputs]")
        for index, name in enumerate(input_names):
            value = int(valid[index])
            if value > 1:
                raise _broken(
                    "STATE inputs_valid holds a byte that is neither 0 nor 1"
                )
            inputs.append(OmoInputStatus(name, value == 1))
    sim_data: dict[str, np.ndarray] | None = None
    for section in reader.sections:
        if section.name in STATE_SECTION_NAMES:
            continue
        if not section.name.startswith("sim_data."):
            raise _broken(
                f'STATE carries a section "{section.name}" v1 does not define'
            )
        if (
            section.dtype not in (OMOB_F32LE, OMOB_F64LE)
            or len(section.dims) != 1
        ):
            raise _broken(
                f'STATE sim_data section "{section.name}" is not a 1-D float'
            )
        if sim_data is None:
            sim_data = {}
        sim_data[section.name[len("sim_data.") :]] = reader.typed(
            section, NP_F32LE if section.dtype == OMOB_F32LE else NP_F64LE
        )
    if qpos is not None and qpos.size != nq:
        raise _broken("STATE qpos is not [nq]")
    if qvel is not None and qvel.size != nv:
        raise _broken("STATE qvel is not [nv]")
    if parameters is not None and parameters.size != parameter_count:
        raise _broken("STATE parameters is not [parameter_count]")
    return OmoStateView(
        target_id=target_id,
        generation=header.generation,
        sequence=header.seq,
        stamp=header.stamp,
        status=STATUS_NAMES[status_code],
        paused=has(OMO_STATE_PAUSED),
        reason=reason,
        session=session,
        inputs=inputs,
        last_applied_command_seq=(
            int(last_applied) if has(OMO_STATE_HAS_LAST_APPLIED) else None
        ),
        joints=joints,
        qpos=qpos,
        qvel=qvel,
        parameters=parameters,
        sim_data=sim_data,
        controls=controls,
    )


# ---------------------------------------------------------------------------
# COMMAND
# ---------------------------------------------------------------------------


def encode_omo_command_frame(command: Any) -> bytearray:
    output = _get(command, "output", None)
    ctrl_values = None
    pd = None
    if output is not None:
        ctrl_values = _get(output, "ctrl", None)
        pd = _get(output, "substep_pd", None, alias="substepPd")
    has_ctrl = ctrl_values is not None
    has_pd = pd is not None
    mode_value = _get(command, "mode", "")
    if mode_value is None or mode_value == "":
        mode_byte = OMOB_MODE_NONE
    elif isinstance(mode_value, str):
        if mode_value not in OMO_COMMAND_MODES:
            raise ValueError(f"[omo] unknown command mode {mode_value}")
        mode_byte = OMO_COMMAND_MODES[mode_value]
    else:
        mode_byte = _u8(mode_value, "command mode")
    kind_value = _get(command, "kind")
    if kind_value == "control":
        kind_code = 1
    elif kind_value == "stop":
        kind_code = 2
    elif isinstance(kind_value, int) and kind_value in (1, 2):
        kind_code = kind_value
    else:
        raise ValueError(f"[omo] unknown command kind {kind_value!r}")
    target_id = _get(command, "target_id", None)
    session = _get(command, "session", None)
    controller = _get(command, "controller", None)
    task = _get(command, "task", None)
    expires_raw = _get(command, "expires_at", None)
    has_expires = expires_raw is not None and not (
        isinstance(expires_raw, float) and math.isinf(expires_raw) and expires_raw > 0
    )
    step_raw = _get(command, "step_substeps", None)
    has_step = step_raw is not None
    telemetry_follows = bool(_get(command, "telemetry_follows", False))

    raw_targets = _get(command, "targets", None)
    if raw_targets is None:
        target_pairs: list[tuple[str, Any]] = []
    elif isinstance(raw_targets, Mapping):
        target_pairs = list(raw_targets.items())
    else:
        target_pairs = [(pair[0], pair[1]) for pair in raw_targets]
    flattened_targets: list[tuple[str, str, float]] = []
    for joint, body in target_pairs:
        if isinstance(body, Mapping):
            entries = body.items()
        elif hasattr(body, "__dict__"):
            entries = vars(body).items()
        else:
            raise ValueError(
                f"[omo] command target {joint!r} must be a mapping of field -> float"
            )
        for field, value in entries:
            flattened_targets.append((str(joint), str(field), float(value)))

    flags = (
        (OMO_COMMAND_HAS_OUTPUT if (has_ctrl or has_pd) else 0)
        | (OMO_COMMAND_TELEMETRY_FOLLOWS if telemetry_follows else 0)
        | (OMO_COMMAND_HAS_STEP_SUBSTEPS if has_step else 0)
        | (OMO_COMMAND_HAS_EXPIRES_AT if has_expires else 0)
        | (OMO_COMMAND_HAS_TARGETS if flattened_targets else 0)
    )
    if has_ctrl and not has_pd:
        output_kind = OMO_OUTPUT_CTRL
    elif has_pd and not has_ctrl:
        output_kind = OMO_OUTPUT_SUBSTEP_PD
    elif has_ctrl and has_pd:
        output_kind = OMO_OUTPUT_MIXED
    else:
        output_kind = OMO_OUTPUT_NONE

    plan = _Plan()
    plan.fixed = COMMAND_META_BYTES
    target_idx = plan.string(target_id)
    session_idx = plan.string(session)
    controller_idx = plan.string(controller)
    task_idx = plan.string(task)

    ctrl_payload: memoryview | None = None
    nu = 0
    if has_ctrl:
        ctrl_payload, ctrl_arr = _f32_section(ctrl_values, "ctrl")
        nu = ctrl_arr.size
        plan.section(plan.string("ctrl"), OMOB_F32LE, (nu,), ctrl_payload)

    pd_count = 0
    if has_pd:
        for field in PD_FIELDS:
            if field not in pd or pd[field] is None:
                continue
            values = pd[field]
            if field in PD_VALUE_FIELDS:
                payload, arr = _f32_section(values, f"substepPd.{field}")
                dtype = OMOB_F32LE
            else:
                payload, arr = _i32_section(values)
                dtype = OMOB_I32LE
            plan.section(plan.string(f"substepPd.{field}"), dtype, (arr.size,), payload)
        target_values = pd.get("target") if isinstance(pd, Mapping) else None
        if target_values is None and not isinstance(pd, Mapping):
            try:
                target_values = _get(pd, "target", None)
            except Exception:
                target_values = None
        if target_values is not None:
            arr = (
                target_values
                if isinstance(target_values, np.ndarray)
                else np.asarray(target_values)
            )
            pd_count = int(arr.size if arr.ndim == 1 else len(target_values))

    for joint, field, value in flattened_targets:
        payload = _pack_into_f32_scalar(value)
        plan.section(
            plan.string(f"targets.{joint}.{field}"), OMOB_F32LE, (1,), payload
        )

    writer = _Writer(
        OMO_COMMAND,
        seq=_u32(_get(command, "sequence"), "sequence"),
        stamp=float(_get(command, "stamp", 0.0) or 0.0),
        generation=_u32(_get(command, "generation"), "generation"),
        flags=0,
        plan=plan,
    )
    out = writer.out
    COMMAND_META_STRUCT.pack_into(
        out,
        FIXED_META_AT,
        kind_code,
        mode_byte,
        flags,
        output_kind,
        float(expires_raw) if has_expires else 0.0,
        _u32(step_raw, "step_substeps") if has_step else 0,
        *writer.ref_pair(target_idx),
        *writer.ref_pair(session_idx),
        *writer.ref_pair(controller_idx),
        *writer.ref_pair(task_idx),
        nu,
        pd_count,
        len(target_pairs),
        0,
    )
    return out


def decode_omo_command_frame(data: Any) -> OmoCommand:
    mv, header = _data_frame_mv(data, OMO_COMMAND)
    reader = _Reader(mv, header, COMMAND_FIXED_END)
    # The whole fixed meta, in one read: past ``_Reader`` the frame holds all of it.
    fixed = COMMAND_META_STRUCT.unpack_from(mv, FIXED_META_AT)
    (
        kind_code,
        mode_byte,
        flags,
        output_kind,
        expires_raw,
        step_substeps,
    ) = fixed[:6]
    nu, pd_count, target_count, reserved = fixed[14:18]
    if (flags & 0xE0) != 0 or reserved != 0:
        raise _broken("COMMAND sets reserved bits")

    def has(bit: int) -> bool:
        return (flags & bit) != 0

    substep_pd: dict[str, np.ndarray] = {}
    for field, section_name in zip(PD_VALUE_FIELDS, PD_SECTION_NAMES):
        section = reader.section(section_name)
        if section is None:
            continue
        if section.dtype != OMOB_F32LE:
            raise _broken(f"COMMAND substepPd.{field} is not float32")
        substep_pd[field] = reader.typed(section, NP_F32LE)
    for field, section_name in zip(PD_INDEX_FIELDS, PD_SECTION_NAMES[len(PD_VALUE_FIELDS):]):
        section = reader.section(section_name)
        if section is None:
            continue
        if section.dtype != OMOB_I32LE:
            raise _broken(f"COMMAND substepPd.{field} is not int32")
        substep_pd[field] = reader.typed(section, NP_I32LE)
    ctrl = reader.section("ctrl")
    ctrl_values = None
    if ctrl is not None:
        if ctrl.dtype != OMOB_F32LE or (
            output_kind != OMO_OUTPUT_NONE
            and output_kind != OMO_OUTPUT_SUBSTEP_PD
            and ctrl.dims[0] != nu
        ):
            raise _broken("COMMAND ctrl is not a float32 [nu]")
        ctrl_values = reader.typed(ctrl, NP_F32LE)

    named: dict[str, dict[str, float]] = {}
    for section in reader.sections:
        name = section.name
        if name == "ctrl" or name.startswith("substepPd."):
            continue
        dot = name.rfind(".")
        if not name.startswith("targets.") or dot <= 8:
            raise _broken(f'COMMAND carries a section "{name}" v1 does not define')
        joint = name[8:dot]
        field = name[dot + 1 :]
        if joint == "" or field == "":
            raise _broken(f'COMMAND carries a section "{name}" v1 does not define')
        if section.dtype != OMOB_F32LE or len(section.dims) != 1 or section.byte_length != 4:
            raise _broken(f'COMMAND target "{name}" is not one float32')
        value = float(reader.typed(section, NP_F32LE)[0])
        target = named.get(joint)
        if target is None:
            target = {}
            named[joint] = target
        target[field] = value
    targets = list(named.items())
    if has(OMO_COMMAND_HAS_TARGETS) != (len(targets) > 0) or target_count != len(targets):
        raise _broken("COMMAND flags, target_count and target sections disagree")
    kind: str | int = "control" if kind_code == 1 else "stop" if kind_code == 2 else kind_code
    if mode_byte == OMOB_MODE_NONE or (kind_code == 2 and mode_byte == 0):
        mode: str | int = ""
    else:
        mode = MODE_NAMES.get(mode_byte, mode_byte)
    output = OmoCommandOutput(
        kind=output_kind,
        nu=nu,
        pd_count=pd_count,
        ctrl=ctrl_values,
        substep_pd=substep_pd if substep_pd else None,
    )
    return OmoCommand(
        target_id=reader.ref(fixed[6], fixed[7]),
        generation=header.generation,
        sequence=header.seq,
        stamp=header.stamp,
        session=reader.ref(fixed[8], fixed[9]),
        controller=reader.ref(fixed[10], fixed[11]),
        task=reader.ref(fixed[12], fixed[13]),
        kind=kind,
        mode=mode,
        output_kind=output_kind,
        expires_at=expires_raw if has(OMO_COMMAND_HAS_EXPIRES_AT) else math.inf,
        telemetry_follows=has(OMO_COMMAND_TELEMETRY_FOLLOWS),
        targets=targets,
        output=output,
        step_substeps=step_substeps if has(OMO_COMMAND_HAS_STEP_SUBSTEPS) else None,
    )


# ---------------------------------------------------------------------------
# RECEIPT
# ---------------------------------------------------------------------------


def encode_omo_receipt_frame(receipt: Any) -> bytearray:
    sequence = _get(receipt, "sequence", None)
    reason = _get(receipt, "reason", None)
    target_id = _get(receipt, "target_id", None)
    session = _get(receipt, "session", None)
    generation = _get(receipt, "generation", None)
    kind_name = _get(receipt, "kind", None)
    context = target_id is not None and session is not None
    kind_code = RECEIPT_KINDS.get(kind_name or "", 0)
    flags = (
        (OMO_RECEIPT_HAS_SEQUENCE if sequence is not None else 0)
        | (OMO_RECEIPT_HAS_CONTEXT if context else 0)
        | (OMO_RECEIPT_HAS_REASON if reason is not None else 0)
        | (OMO_RECEIPT_HAS_KIND if kind_code != 0 else 0)
        | (OMO_RECEIPT_HAS_GENERATION if generation is not None else 0)
    )
    plan = _Plan()
    plan.fixed = RECEIPT_META_BYTES
    reason_idx = plan.string(reason)
    target_idx = plan.string(target_id if context else None)
    session_idx = plan.string(session if context else None)
    writer = _Writer(
        OMO_RECEIPT,
        seq=0 if sequence is None else _u32(sequence, "sequence"),
        stamp=float(_get(receipt, "stamp")),
        generation=(
            OMOB_NO_GENERATION if generation is None else _u32(generation, "generation")
        ),
        flags=0,
        plan=plan,
    )
    out = writer.out
    RECEIPT_META_STRUCT.pack_into(
        out,
        FIXED_META_AT,
        1 if bool(_get(receipt, "accepted")) else 0,
        flags,
        kind_code,
        0,
        *writer.ref_pair(reason_idx),
        *writer.ref_pair(target_idx),
        *writer.ref_pair(session_idx),
        0,
    )
    return out


def decode_omo_receipt_frame(data: Any) -> OmoReceipt:
    mv, header = _data_frame_mv(data, OMO_RECEIPT)
    reader = _Reader(mv, header, FIXED_META_AT + RECEIPT_META_BYTES)
    # The whole fixed meta, in one read: past ``_Reader`` the frame holds all of it.
    accepted, flags, kind, reserved0, reason_off, reason_len, target_off, target_len, session_off, session_len, reserved1 = RECEIPT_META_STRUCT.unpack_from(
        mv, FIXED_META_AT
    )
    if accepted > 1 or kind > 2 or (flags & 0xE0) != 0 or reserved0 != 0 or reserved1 != 0:
        raise _broken("RECEIPT carries a value v1 does not define")

    def has(bit: int) -> bool:
        return (flags & bit) != 0

    if has(OMO_RECEIPT_HAS_KIND) and not has(OMO_RECEIPT_HAS_CONTEXT):
        raise _broken("RECEIPT has a kind without a context")
    reason = reader.ref(reason_off, reason_len)
    if has(OMO_RECEIPT_HAS_REASON) != (reason is not None):
        raise _broken("RECEIPT flags and its reason disagree")
    target_id = reader.ref(target_off, target_len)
    session = reader.ref(session_off, session_len)
    if has(OMO_RECEIPT_HAS_CONTEXT) != (
        target_id is not None and session is not None
    ):
        raise _broken("RECEIPT flags and its context disagree")
    return OmoReceipt(
        accepted=accepted == 1,
        sequence=header.seq if has(OMO_RECEIPT_HAS_SEQUENCE) else None,
        reason=reason,
        stamp=header.stamp,
        target_id=target_id,
        generation=header.generation if has(OMO_RECEIPT_HAS_GENERATION) else None,
        session=session,
        kind=RECEIPT_KIND_NAMES[kind] if has(OMO_RECEIPT_HAS_KIND) else None,
    )


# ---------------------------------------------------------------------------
# SENSOR
# ---------------------------------------------------------------------------


def _prepare_sensor_entry(
    sensor_id: str,
    slot_index: int,
    entry: Any,
    *,
    section_name: str | None = None,
) -> dict[str, Any]:
    if not isinstance(sensor_id, str) or sensor_id == "":
        raise ValueError("[omo] a sensor has an empty id")
    kind_raw = _get(entry, "kind")
    if isinstance(kind_raw, str):
        if kind_raw not in SENSOR_KIND_CODES:
            raise ValueError(f"[omo] unknown sensor kind {kind_raw!r}")
        kind_code = SENSOR_KIND_CODES[kind_raw]
    else:
        kind_code = _u8(kind_raw, "sensor kind")
        if kind_code >= len(SENSOR_KIND_NAMES):
            raise ValueError(f"[omo] unknown sensor kind {kind_raw!r}")
    kind = SENSOR_KIND_NAMES[kind_code]
    channel_raw = _get(entry, "channel", None)
    if channel_raw is None:
        if kind == "float":
            channel = slot_index
        elif kind in ("rgb8", "jpeg"):
            channel = OMO_CAMERA_CHANNELS["rgb"]
        elif kind == "depth16":
            channel = OMO_CAMERA_CHANNELS["depth"]
        else:
            channel = OMO_CAMERA_CHANNELS["semantic"]
    else:
        channel = _u8(channel_raw, "sensor channel")
    sample_seq = _u32(
        _get(entry, "sample_seq", None, alias="sampleSeq"),
        f'sensor "{sensor_id}" sample sequence',
    )
    age_raw = _get(entry, "age_steps", None, alias="ageSteps")
    age_steps = None if age_raw is None else _u32(age_raw, "age_steps")
    gimbal_raw = _get(entry, "gimbal", None)
    pan = 0.0
    tilt = 0.0
    has_gimbal = gimbal_raw is not None
    if has_gimbal:
        pan = float(_get(gimbal_raw, "pan", 0.0))
        tilt = float(_get(gimbal_raw, "tilt", 0.0))
    entry_flags = (
        (OMO_SENSOR_HAS_AGE_STEPS if age_steps is not None else 0)
        | (OMO_SENSOR_HAS_GIMBAL_ANGLES if has_gimbal else 0)
    )
    if section_name is None:
        supplied_name = _get(entry, "section_name", None)
        if isinstance(supplied_name, str) and supplied_name:
            section_name = supplied_name
        else:
            section_name = f"{sensor_id}#{slot_index}"

    data = _get(entry, "data")
    width = 0
    height = 0
    channels = 0
    depth_scale = 0.0
    if kind == "float":
        dims_raw = _get(entry, "dims")
        dims = tuple(_u32(d, "dimension") for d in dims_raw)
        if len(dims) < 1 or len(dims) > 4:
            raise ValueError(
                f'[omo] sensor "{sensor_id}" dims {list(dims)} are not rank 1..4'
            )
        payload, arr = _f32_section(data, f'sensor "{sensor_id}" data')
        elements = 1
        for dim in dims:
            elements *= dim
        if arr.size != elements:
            raise ValueError(
                f'[omo] sensor "{sensor_id}" dims {list(dims)} do not size its {arr.size} values'
            )
        dtype = OMOB_F32LE
        byte_length = arr.size * 4
    elif kind == "rgb8":
        width = _u32(_get(entry, "width", 0), "width")
        height = _u32(_get(entry, "height", 0), "height")
        payload, _ = _u8_raw_section(data)
        byte_length = len(payload)
        if byte_length != width * height * 3:
            raise ValueError(
                f'[omo] sensor "{sensor_id}" publishes a rgb8 frame of {byte_length} bytes for {width}x{height}'
            )
        dims = (height, width, 3)
        dtype = OMOB_RGB8
        channels = 3
    elif kind == "jpeg":
        width = _u32(_get(entry, "width", 0), "width")
        height = _u32(_get(entry, "height", 0), "height")
        payload, _ = _u8_raw_section(data)
        byte_length = len(payload)
        if byte_length == 0:
            raise ValueError(
                f'[omo] sensor "{sensor_id}" publishes a jpeg frame of 0 bytes for {width}x{height}'
            )
        dims = (height, width)
        dtype = OMOB_JPEG
        channels = 3
    elif kind == "depth16":
        width = _u32(_get(entry, "width", 0), "width")
        height = _u32(_get(entry, "height", 0), "height")
        payload, elements = _u16_raw_section(data)
        byte_length = len(payload)
        if elements != width * height or byte_length != width * height * 2:
            raise ValueError(
                f'[omo] sensor "{sensor_id}" publishes a depth16 frame of {byte_length} bytes for {width}x{height}'
            )
        dims = (height, width)
        dtype = OMOB_DEPTH16LE
        channels = 1
        depth_scale = float(_get(entry, "depth_scale", 0.0, alias="depthScale"))
    else:  # label16
        width = _u32(_get(entry, "width", 0), "width")
        height = _u32(_get(entry, "height", 0), "height")
        payload, elements = _u16_raw_section(data)
        byte_length = len(payload)
        if elements != width * height or byte_length != width * height * 2:
            raise ValueError(
                f'[omo] sensor "{sensor_id}" publishes a label16 frame of {byte_length} bytes for {width}x{height}'
            )
        dims = (height, width)
        dtype = OMOB_LABEL16LE
        channels = 1
        depth_scale = 0.0

    return {
        "id": sensor_id,
        "name": section_name,
        "kind": kind,
        "kind_code": kind_code,
        "channel": channel,
        "flags": entry_flags,
        "sample_seq": sample_seq,
        "age_steps": 0 if age_steps is None else age_steps,
        "pan": pan,
        "tilt": tilt,
        "width": width,
        "height": height,
        "channels": channels,
        "dtype": dtype,
        "dims": dims,
        "depth_scale": depth_scale,
        "payload": payload,
        "byte_length": byte_length,
    }


def _encode_sensor_prepared(
    prepared: Sequence[dict[str, Any]],
    *,
    seq: int,
    stamp: float,
    generation: int,
    more: bool,
) -> bytearray:
    if not prepared:
        raise ValueError("[omo] a SENSOR frame needs at least one entry")
    if len(prepared) > 0xFFFF:
        raise ValueError("[omo] a SENSOR frame holds at most 65535 entries")
    plan = _Plan()
    plan.fixed = SENSOR_META_BYTES
    plan.extra = SENSOR_ENTRY_BYTES * len(prepared)
    refs: list[tuple[int, int]] = []
    for item in prepared:
        id_idx = plan.string(item["id"])
        name_idx = plan.string(item["name"])
        section_idx = plan.section(
            name_idx,
            item["dtype"],
            item["dims"],
            item["payload"],
        )
        refs.append((id_idx, section_idx))
    writer = _Writer(
        OMO_SENSOR,
        seq=_u32(seq, "sequence"),
        stamp=float(stamp),
        generation=_u32(generation, "generation"),
        flags=OMOB_FLAG_MORE if more else 0,
        plan=plan,
    )
    out = writer.out
    SENSOR_FIXED_STRUCT.pack_into(
        out, FIXED_META_AT, len(prepared), 0, writer.extra, 0, 0
    )
    entries: list[Any] = []
    for item, (id_idx, section_idx) in zip(prepared, refs, strict=True):
        entries += (
            *writer.ref_pair(id_idx),
            item["kind_code"],
            item["channel"],
            item["flags"],
            0,
            item["sample_seq"],
            item["age_steps"],
            item["pan"],
            item["tilt"],
            item["width"],
            item["height"],
            item["channels"],
            section_idx,
            item["depth_scale"],
        )
    # One pack for the whole entry table: the rows of ``ENTRY_STRUCT`` next to each other.
    _row_table(ENTRY_STRUCT, len(prepared)).pack_into(out, writer.extra, *entries)
    return out


def encode_omo_sensor_frame(
    entries: Sequence[Any],
    *,
    seq: int = 0,
    stamp: float = 0.0,
    generation: int | None = None,
    more: bool = False,
) -> bytearray:
    """Encode one SENSOR frame from an ordered list of slots/entries."""
    slot_counters: dict[str, int] = {}
    prepared: list[dict[str, Any]] = []
    for entry in entries:
        sensor_id = _get(entry, "id")
        slot_index = slot_counters.get(sensor_id, 0)
        slot_counters[sensor_id] = slot_index + 1
        prepared.append(_prepare_sensor_entry(sensor_id, slot_index, entry))
    return _encode_sensor_prepared(
        prepared,
        seq=seq,
        stamp=stamp,
        generation=OMOB_NO_GENERATION if generation is None else generation,
        more=more,
    )


def decode_omo_sensor_frame(data: Any) -> list[OmoSensorEntry]:
    mv, header = _data_frame_mv(data, OMO_SENSOR)
    reader = _Reader(mv, header, SENSOR_FIXED_END)
    count, reserved0, entries_off, reserved1, reserved2 = SENSOR_FIXED_STRUCT.unpack_from(
        mv, FIXED_META_AT
    )
    if count == 0 or reserved0 != 0 or reserved1 != 0 or reserved2 != 0:
        raise _broken("SENSOR has no entries or sets reserved fields")
    meta_end = OMOB_HEADER_BYTES + header.meta_size
    if (
        entries_off % 8 != 0
        or entries_off < SENSOR_FIXED_END
        or entries_off + count * SENSOR_ENTRY_BYTES > meta_end
    ):
        raise _broken(
            "SENSOR entries_off is not aligned, or its entries lie outside the meta block"
        )
    used: set[int] = set()
    entries: list[OmoSensorEntry] = []
    # Every entry row at once (the table was just checked to lie inside the
    # meta block); each is still judged in its turn, in order.
    table = (
        _row_table(ENTRY_STRUCT, count).unpack_from(mv, entries_off)
        if count <= _TABLE_ROWS_AT_ONCE
        else ()
    )
    for index in range(count):
        at = entries_off + index * SENSOR_ENTRY_BYTES
        if table:
            row = table[index * 15 : index * 15 + 15]
        else:
            row = ENTRY_STRUCT.unpack_from(mv, at)
        (
            _id_off,
            _id_len,
            kind_code,
            channel,
            flags,
            entry_reserved,
            sample_seq,
            age_steps_raw,
            pan,
            tilt,
            width,
            height,
            channels,
            desc_index,
            depth_scale_raw,
        ) = row
        if (
            kind_code >= len(SENSOR_KIND_NAMES)
            or (flags & ~0x03) != 0
            or entry_reserved != 0
        ):
            raise _broken(
                f"SENSOR entry {index} has kind {kind_code} and flags {flags}"
            )
        if desc_index >= len(reader.sections):
            raise _broken(
                f"SENSOR entry {index} points past the descriptor table"
            )
        if desc_index in used:
            raise _broken("SENSOR entries point at one section twice")
        used.add(desc_index)
        section = reader.sections[desc_index]
        kind = SENSOR_KIND_NAMES[kind_code]
        sensor_id = reader.string(at)
        if sensor_id is None or sensor_id == "":
            raise _broken(f"SENSOR entry {index} names no sensor")
        channels_field = channels
        shaped = False
        if kind == "float":
            shaped = section.dtype in (OMOB_F32LE, OMOB_F64LE)
        else:
            base_shape = (
                len(section.dims) >= 2
                and section.dims[0] == height
                and section.dims[1] == width
            )
            if kind == "rgb8":
                shaped = (
                    base_shape
                    and section.dtype == OMOB_RGB8
                    and len(section.dims) == 3
                    and channels_field == 3
                )
            elif kind == "jpeg":
                shaped = (
                    base_shape
                    and section.dtype == OMOB_JPEG
                    and len(section.dims) == 2
                    and channels_field == 3
                    and section.byte_length > 0
                )
            elif kind == "depth16":
                shaped = (
                    base_shape
                    and section.dtype == OMOB_DEPTH16LE
                    and len(section.dims) == 2
                    and channels_field == 1
                )
            else:
                shaped = (
                    base_shape
                    and section.dtype == OMOB_LABEL16LE
                    and len(section.dims) == 2
                    and channels_field == 1
                )
        if not shaped:
            raise _broken(
                f"SENSOR entry {index} is not a {kind} section of {width}x{height}"
            )
        if kind == "float":
            data_view = reader.typed(
                section, NP_F32LE if section.dtype == OMOB_F32LE else NP_F64LE
            )
        elif kind in ("rgb8", "jpeg"):
            data_view = reader.typed(section, NP_U8)
        else:
            data_view = reader.typed(section, NP_U16LE)
        entries.append(
            OmoSensorEntry(
                id=sensor_id,
                kind=kind,
                channel=channel,
                sample_seq=sample_seq,
                width=width,
                height=height,
                channels=channels_field,
                depth_scale=float(depth_scale_raw) if kind == "depth16" else 0.0,
                dims=section.dims,
                data=data_view,
                section_name=section.name,
                age_steps=(
                    age_steps_raw if (flags & OMO_SENSOR_HAS_AGE_STEPS) else None
                ),
                gimbal=(
                    {"pan": float(pan), "tilt": float(tilt)}
                    if (flags & OMO_SENSOR_HAS_GIMBAL_ANGLES)
                    else None
                ),
                dtype=section.dtype,
            )
        )
    if len(used) != len(reader.sections):
        raise _broken("SENSOR describes a section no entry takes")
    return entries


# ---------------------------------------------------------------------------
# Whole-frame parsing / decoding and stream reassembly
# ---------------------------------------------------------------------------


def parse_omo_frame(data: Any) -> OmoFrame:
    """Validate the header, parse control-plane JSON, keep data payload raw."""
    mv = _as_bytes_mv(data)
    header = read_omo_wire_header(mv, len(mv))
    if header.type in CONTROL_PLANE:
        frame = decode_omo_control_frame(mv)
        return frame
    return OmoFrame(header=header, bytes=mv, payload=None)


def decode_omo_frame(data: Any) -> OmoFrame:
    """Decode one complete OMOB frame, dispatching on its header type."""
    mv = _as_bytes_mv(data)
    header = read_omo_wire_header(mv, len(mv))
    if header.type == OMO_STATE:
        return OmoFrame(header, mv, decode_omo_state_frame(mv))
    if header.type == OMO_COMMAND:
        return OmoFrame(header, mv, decode_omo_command_frame(mv))
    if header.type == OMO_RECEIPT:
        return OmoFrame(header, mv, decode_omo_receipt_frame(mv))
    if header.type == OMO_SENSOR:
        return OmoFrame(header, mv, decode_omo_sensor_frame(mv))
    return decode_omo_control_frame(mv)


class OmoWireReader:
    """Incremental OMOB stream splitter; yields complete OmoFrame objects."""

    __slots__ = ("_pending",)

    def __init__(self) -> None:
        self._pending = bytearray()

    def push(self, data: Any) -> list[OmoFrame]:
        mv = _as_bytes_mv(data)
        frames: list[OmoFrame] = []
        if self._pending:
            self._pending.extend(mv)
            self._drain_buffer(frames)
            return frames
        offset = 0
        total = len(mv)
        while offset < total:
            remaining = total - offset
            if remaining < OMOB_HEADER_BYTES:
                self._pending.extend(mv[offset:])
                break
            header = read_omo_wire_header(mv[offset : offset + OMOB_HEADER_BYTES])
            size = OMOB_HEADER_BYTES + header.payload_size
            if remaining >= size:
                frame_mv = mv[offset : offset + size]
                frames.append(self._make_frame(frame_mv, header))
                offset += size
            else:
                self._pending.extend(mv[offset:])
                break
        return frames

    def _drain_buffer(self, frames: list[OmoFrame]) -> None:
        pos = 0
        while True:
            buf_mv = memoryview(self._pending)
            total = len(buf_mv)
            if total - pos < OMOB_HEADER_BYTES:
                buf_mv.release()
                break
            header = read_omo_wire_header(buf_mv[pos : pos + OMOB_HEADER_BYTES])
            size = OMOB_HEADER_BYTES + header.payload_size
            if total - pos < size:
                buf_mv.release()
                break
            raw = bytes(buf_mv[pos : pos + size])
            buf_mv.release()
            frames.append(self._make_frame(memoryview(raw), header))
            pos += size
        if pos:
            del self._pending[:pos]

    @staticmethod
    def _make_frame(mv: memoryview, header: OmoWireHeader) -> OmoFrame:
        if header.type in CONTROL_PLANE:
            return decode_omo_control_frame(mv)
        return OmoFrame(header=header, bytes=mv)

    def clear(self) -> None:
        self._pending.clear()


# ---------------------------------------------------------------------------
# Camera JPEG decoding (the board's fast path for the RGB frames a SENSOR carries)
# ---------------------------------------------------------------------------

# The decoder settled on — its name and a ``memoryview -> RGB array`` function — found on the first frame.
_JPEG_DECODER: tuple[str, Any] | None = None
# Why each decoder faster than the chosen one was passed over, by name, as a diagnostic line.
_JPEG_DECODER_SKIPPED: dict[str, str] = {}


def _reason(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}".strip()
    return text.splitlines()[0] if text else type(exc).__name__


def _leaf(path: str) -> str:
    return str(path).replace("\\", "/").rpartition("/")[2]


def _try_import(name: str) -> Any:
    """A module the board may or may not have: None when it is not installed or cannot load."""
    try:
        return importlib.import_module(name)
    except Exception as exc:
        _JPEG_DECODER_SKIPPED[name] = _reason(exc)
        return None


# libjpeg-turbo's verdicts are read off Python's warnings registry, which is one for the process: through
# that decoder, calls from several threads take turns.
_JPEG_DECODE_LOCK = threading.Lock()


def _turbojpeg_rgb_decoder() -> Any:
    """libjpeg-turbo through PyTurboJPEG: a SIMD C decode into an ``uint8`` ``(height, width, 3)`` array."""
    module = _try_import("turbojpeg")
    if module is None:
        return None
    try:
        handle = module.TurboJPEG()
        pixel_format = module.TJPF_RGB
    except Exception as exc:
        # The wrapper is installed, but not the libturbojpeg it loads, or not the version it speaks: as
        # good as absent here.
        _JPEG_DECODER_SKIPPED["turbojpeg"] = _reason(exc)
        return None
    wrapper = _leaf(getattr(module, "__file__", "") or "turbojpeg.py")

    def libjpeg(item: warnings.WarningMessage) -> bool:
        """libjpeg's verdicts: the plain warnings the wrapper raises from its own file, as `__report_error` does."""
        return item.category is UserWarning and _leaf(item.filename) == wrapper

    def decode(buf: Any) -> np.ndarray:
        # libjpeg-turbo reports a frame it could only partly read — one cut short inside its scan — as a
        # warning and hands back the image with the rest in grey. The wrapper passes that warning on
        # through `warnings`, which would print it once and then be quiet: it is taken here instead, and
        # the frame refused, as OpenCV and Pillow refuse it.
        with _JPEG_DECODE_LOCK, warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            image = handle.decode(buf, pixel_format=pixel_format)
        refused = [str(item.message) for item in caught if libjpeg(item)]
        for item in caught:
            if not libjpeg(item):
                # Another warning of the moment: passed on as it would have been.
                warnings.warn_explicit(item.message, item.category, item.filename, item.lineno)
        if refused:
            raise ValueError("; ".join(refused))
        if image is None:
            raise ValueError("turbojpeg returned no image")
        return image

    return decode


def _cv2_rgb_decoder() -> Any:
    """OpenCV's ``imdecode`` (C++): its libjpeg-turbo, read as BGR and swapped into RGB in one pass."""
    module = _try_import("cv2")
    if module is None:
        return None

    def decode(buf: Any) -> np.ndarray:
        image = module.imdecode(np.frombuffer(buf, dtype=np.uint8), module.IMREAD_COLOR)
        if image is None:
            raise ValueError("cv2.imdecode returned no image")
        return module.cvtColor(image, module.COLOR_BGR2RGB)

    return decode


def _pil_rgb_decoder() -> Any:
    """Pillow's ``Image``: libjpeg through Python, the last resort."""
    module = _try_import("PIL.Image")
    if module is None:
        return None

    def decode(buf: Any) -> np.ndarray:
        with module.open(io.BytesIO(buf)) as image:
            return np.ascontiguousarray(np.asarray(image.convert("RGB")))

    return decode


_JPEG_DECODERS: tuple[tuple[str, Any], ...] = (
    ("turbojpeg", _turbojpeg_rgb_decoder),
    ("cv2", _cv2_rgb_decoder),
    ("pillow", _pil_rgb_decoder),
)


def _jpeg_decoder() -> tuple[str, Any]:
    """The fastest JPEG decoder this board has, found once: its name and a ``memoryview -> RGB array``."""
    global _JPEG_DECODER
    if _JPEG_DECODER is None:
        for name, make in _JPEG_DECODERS:
            decode = make()
            if decode is not None:
                _JPEG_DECODER = (name, decode)
                break
        if _JPEG_DECODER is None:
            raise ImportError(
                "[omo] decode_rgb_jpeg needs PyTurboJPEG, OpenCV or Pillow, and none of them is usable: "
                + "; ".join(f"{name}: {reason}" for name, reason in _JPEG_DECODER_SKIPPED.items())
            )
    return _JPEG_DECODER


def jpeg_decoder_status() -> dict[str, Any]:
    """The decoder ``decode_rgb_jpeg`` settled on, and why each faster one was passed over."""
    return {"backend": _jpeg_decoder()[0], "skipped": dict(_JPEG_DECODER_SKIPPED)}


def decode_rgb_jpeg(buf: Any) -> np.ndarray:
    """Decode one JPEG frame into an ``uint8`` array of shape ``(height, width, 3)``, RGB.

    `buf` is the JPEG's bytes, or whatever views them — a memoryview, the
    ``uint8`` array a SENSOR entry's ``data`` is — and is read in place, never
    copied. One decoder, the fastest installed, does every frame. A frame it
    cannot read whole — not a JPEG, cut short, empty — raises ``ValueError``:
    it is not handed on to a slower decoder, and no blank image stands in for
    it. Through libjpeg-turbo, calls from several threads take turns.
    """
    name, decode = _jpeg_decoder()
    try:
        image = decode(_as_bytes_mv(buf))
    except Exception as exc:
        raise ValueError(f"[omo] the JPEG frame could not be decoded by {name}: {exc}") from exc
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            f"[omo] {name} decoded a JPEG into shape {image.shape} of {image.dtype}, "
            "not (height, width, 3) of uint8"
        )
    if image.shape[0] == 0 or image.shape[1] == 0:
        # libjpeg answers bytes that are no JPEG with a warning and an empty image; that is no reading.
        raise ValueError(f"[omo] {name} read an empty {image.shape[0]}x{image.shape[1]} image out of the JPEG frame")
    return image
