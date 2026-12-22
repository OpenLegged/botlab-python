"""OMOB v1 on the board: the codec against BotLab's cross-language golden, the
``omo`` pipe the agent serves over a paired link, and the gateway that carries
it unread.

The frames these tests put on the wire are the ones the page writes
(``omoController.ts`` / ``omoBinary.ts``): an INFO naming the model, STATEs at
50 Hz over a 500 Hz clock, SENSOR samples, and the management of
``omoManage.ts``. What the board answers is read back with the same codec.
"""
from __future__ import annotations

import base64
import hashlib
import json
import socket
import struct
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from botlab.hil import agent as agent_module
from botlab.hil import omob
from botlab.hil.agent import AgentServer, AgentState, direct_endpoints, serve_stream
from botlab.hil.artifacts import build_digest
from botlab.hil.gateway import Gateway, serve_gateway
from botlab.hil.gateway import main as gateway_main
from botlab.hil.omo_pipe import HoldPolicy, ModelPolicy, OmoPipe, build_policy, serve_omo_pipe
from botlab.hil.protocol import (
    LEASE_RELEASE_CLOSE_CODE,
    MAX_CHUNK_BYTES,
    VERSION,
    HilError,
    receive,
    send,
    set_nodelay,
)
from botlab.hil.wsstream import WebSocketStream, connect_gateway

GOLDEN = Path(__file__).parent / "fixtures" / "omob-v1.json"
MODEL = (Path(__file__).parent / "assets" / "identity.onnx").read_bytes()
TOKEN = "omo-test-token"
DEVICE = "omo-board"
MAX_FRAME_BYTES = 48 * 1024 * 1024

# A 32x16 JPEG at quality 95 without chroma subsampling: its left half red, its
# right half blue. Every decoder reads it back as (255, 0, 0) then (0, 0, 255),
# in that order — one reading BGR would swap the halves.
JPEG = bytes.fromhex(
    "ffd8ffe000104a46494600010100000100010000ffdb0043000201010101010201010102020202020403020202020504"
    "040304060506060605060606070908060709070606080b08090a0a0a0a0a06080b0c0b0a0c090a0a0affdb0043010202"
    "02020202050303050a0706070a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a"
    "0a0a0a0a0a0a0a0a0a0a0a0a0a0affc00011080010002003011100021101031101ffc4001f0000010501010101010100"
    "000000000000000102030405060708090a0bffc400b5100002010303020403050504040000017d010203000411051221"
    "31410613516107227114328191a1082342b1c11552d1f02433627282090a161718191a25262728292a3435363738393a"
    "434445464748494a535455565758595a636465666768696a737475767778797a838485868788898a9293949596979899"
    "9aa2a3a4a5a6a7a8a9aab2b3b4b5b6b7b8b9bac2c3c4c5c6c7c8c9cad2d3d4d5d6d7d8d9dae1e2e3e4e5e6e7e8e9eaf1"
    "f2f3f4f5f6f7f8f9faffc4001f0100030101010101010101010000000000000102030405060708090a0bffc400b51100"
    "020102040403040705040400010277000102031104052131061241510761711322328108144291a1b1c109233352f015"
    "6272d10a162434e125f11718191a262728292a35363738393a434445464748494a535455565758595a63646566676869"
    "6a737475767778797a82838485868788898a92939495969798999aa2a3a4a5a6a7a8a9aab2b3b4b5b6b7b8b9bac2c3c4"
    "c5c6c7c8c9cad2d3d4d5d6d7d8d9dae2e3e4e5e6e7e8e9eaf2f3f4f5f6f7f8f9faffda000c03010002110311003f00f8"
    "bebf94cff7f02803e43aff00aa83fe6bc2803ebcaff9573fe9402803e43aff00aa83fe6bc2803fffd9"
)


# -- the codec against the golden ---------------------------------------------


def golden_frames() -> dict[str, bytes]:
    frames = json.loads(GOLDEN.read_text(encoding="utf-8"))["frames"]
    return {name: bytes.fromhex(text) for name, text in frames.items()}


def encode_back(raw: bytes) -> bytearray:
    """Decode one golden frame as the board reads its type, and encode it again."""
    header = omob.read_omo_wire_header(raw, len(raw))
    if header.type == omob.OMO_STATE:
        return omob.encode_omo_state_frame(omob.decode_omo_state_frame(raw))
    if header.type == omob.OMO_COMMAND:
        return omob.encode_omo_command_frame(omob.decode_omo_command_frame(raw))
    if header.type == omob.OMO_RECEIPT:
        return omob.encode_omo_receipt_frame(omob.decode_omo_receipt_frame(raw))
    if header.type == omob.OMO_SENSOR:
        entries = omob.decode_omo_sensor_frame(raw)
        return omob.encode_omo_sensor_frame(entries, seq=header.seq, stamp=header.stamp,
                                            generation=header.generation,
                                            more=bool(header.flags & omob.OMOB_FLAG_MORE))
    frame = omob.decode_omo_control_frame(raw)
    return omob.encode_omo_control_frame(frame.header.type, frame.text, seq=frame.header.seq,
                                         stamp=frame.header.stamp, generation=frame.header.generation,
                                         flags=frame.header.flags)


def test_golden_has_the_twelve_frames_the_page_wrote():
    assert set(golden_frames()) == {
        "state", "state_with_controls", "command", "command_targets", "stop", "receipt", "sensor",
        "sensor_more", "info", "reset", "manage_request", "telemetry"}


@pytest.mark.parametrize("name", sorted(golden_frames()))
def test_golden_frame_round_trips_byte_for_byte(name):
    raw = golden_frames()[name]
    header = omob.read_omo_wire_header(raw, len(raw))
    assert raw[:8] == b"OMOB\x01" + bytes([header.flags, header.type, 32])
    again = bytes(encode_back(raw))
    assert again == raw
    assert omob.read_omo_wire_header(again, len(again)) == header
    whole = omob.decode_omo_frame(raw)
    assert whole.header == header
    if header.type in omob.CONTROL_PLANE:
        # A control frame is its JSON document, once, with no envelope around it.
        assert raw[32:].startswith(b"{") and whole.document == json.loads(raw[32:])
        assert whole.text == raw[32:].decode("utf-8")
    else:
        assert whole.payload is not None


@pytest.mark.parametrize("name", ["info", "reset", "manage_request", "telemetry"])
def test_golden_control_frames_encode_from_their_document(name):
    raw = golden_frames()[name]
    frame = omob.decode_omo_control_frame(raw)
    again = omob.encode_omo_control_frame(frame.header.type, document=frame.document,
                                          seq=frame.header.seq, stamp=frame.header.stamp,
                                          generation=frame.header.generation, flags=frame.header.flags)
    assert bytes(again) == raw


def test_golden_frames_mean_what_the_page_wrote():
    """What the twelve frames decode to, as the web's own golden test reads them."""
    frames = {name: omob.decode_omo_frame(raw) for name, raw in golden_frames().items()}

    state = frames["state"].payload
    assert state.target_id == "仿真器" and state.status == "stopped"
    assert state.paused and state.reason == "stop command 9" and state.session == "s" * 36
    assert state.generation == 2 and state.sequence == 7 and state.last_applied_command_seq == 9
    assert [(item.name, item.valid) for item in state.inputs] == [("simulation", True), ("pad", False)]
    assert state.joints.shape == (6,) and state.qpos.shape == (3,) and state.qvel.shape == (2,)
    assert state.parameters.shape == (3,) and state.controls is None
    assert set(state.sim_data) == {"ctrl", "xquat"}
    assert state.sim_data["ctrl"].dtype == np.float32 and state.sim_data["xquat"].dtype == np.float64
    # The arrays are views into the frame's bytes, read-only: nothing was copied.
    assert not state.qpos.flags.owndata and not state.qpos.flags.writeable

    controls = frames["state_with_controls"].payload
    assert controls.controls == [{"type": "keys", "pressed": ["KeyW", "ArrowUp"]}]

    command = frames["command"].payload
    assert command.kind == "control" and command.mode == "botlab"
    assert command.output_kind == omob.OMO_OUTPUT_MIXED and command.output.nu == 2
    np.testing.assert_array_equal(command.output.ctrl, np.array([0.125, -0.25], dtype=np.float32))
    assert set(command.output.substep_pd) == set(omob.PD_FIELDS)
    assert command.output.substep_pd["ctrlIndices"].dtype == np.int32
    assert command.expires_at == 0.04 and command.step_substeps == 5 and command.telemetry_follows

    targets = frames["command_targets"].payload
    assert targets.output_kind == omob.OMO_OUTPUT_NONE
    assert targets.targets == [("hip", {"q_des": pytest.approx(0.3), "kp": 10.0}),
                               ("knee", {"tau": pytest.approx(0.7)})]

    stop = frames["stop"].payload
    assert stop.kind == "stop" and stop.mode == "" and stop.output_kind == omob.OMO_OUTPUT_NONE
    assert stop.expires_at == float("inf")

    receipt = frames["receipt"].payload
    assert receipt.accepted and receipt.sequence == 1 and receipt.kind == "control"
    assert receipt.generation == 2 and receipt.target_id == "sim" and receipt.session == "s" * 36
    assert receipt.reason == "stale generation"

    sensor = frames["sensor"].payload
    assert [entry.kind for entry in sensor] == ["float", "rgb8", "depth16", "jpeg", "label16"]
    assert [entry.id for entry in sensor] == ["scan", "cam", "cam", "cam", "cam"]
    assert [entry.channel for entry in sensor] == [0, 1, 2, 1, 3]
    np.testing.assert_allclose(sensor[0].data, np.array([1.0, 0.5], dtype=np.float32))
    assert sensor[1].dims == (1, 2, 3) and sensor[1].data.tobytes() == bytes([0, 128, 255, 64, 32, 96])
    assert sensor[1].age_steps == 2 and sensor[1].gimbal == {"pan": 0.25, "tilt": -0.5}
    assert sensor[2].kind == "depth16" and sensor[2].depth_scale == 10.0
    np.testing.assert_array_equal(sensor[2].data, np.array([0, 32768, 65535, 1], dtype=np.uint16))
    assert sensor[3].dtype == omob.OMOB_JPEG and sensor[3].data.tobytes() == bytes([0xFF, 0xD8, 0xFF, 0xD9])
    np.testing.assert_array_equal(sensor[4].data, np.array([0, 7], dtype=np.uint16))
    assert frames["sensor"].header.seq == 4 and frames["sensor"].header.generation == 2

    assert frames["sensor_more"].header.flags == omob.OMOB_FLAG_MORE
    assert frames["info"].header.flags == omob.OMOB_FLAG_KEEP
    assert frames["info"].document["dimensions"] == {"nq": 3, "nv": 2, "nu": 2}
    assert frames["reset"].header.generation == 2 and frames["reset"].document == {"generation": 2}
    assert frames["manage_request"].header.seq == 9
    assert frames["manage_request"].document == {"id": 9, "op": "status"}
    assert frames["telemetry"].document == {"metrics": {"speed": 0.25}}
    assert frames["telemetry"].header.seq == 1 and frames["telemetry"].header.generation == 2


def test_reader_reassembles_frames_from_any_cut():
    frames = list(golden_frames().items())
    rng = np.random.default_rng(7)
    for name, raw in frames:
        # Every fixed cut, then random ones: a frame may arrive a byte at a time or whole.
        cuts = sorted({1, 2, 7, 13, 31, 32, 33, 40, len(raw) // 2, len(raw) - 1} - {0})
        for size in cuts:
            reader = omob.OmoWireReader()
            got = [frame for at in range(0, len(raw), size) for frame in reader.push(raw[at:at + size])]
            assert [bytes(frame.bytes) for frame in got] == [raw], (name, size)
        for _ in range(5):
            reader, got, at = omob.OmoWireReader(), [], 0
            while at < len(raw):
                step = int(rng.integers(1, 40))
                got.extend(reader.push(raw[at:at + step]))
                at += step
            assert [bytes(frame.bytes) for frame in got] == [raw], name
    # Or all at once, glued: twelve frames in one message come out as twelve.
    reader = omob.OmoWireReader()
    glued = reader.push(b"".join(raw for _, raw in frames))
    assert [bytes(frame.bytes) for frame in glued] == [raw for _, raw in frames]
    assert [frame.header.type for frame in glued] == [
        omob.OMO_STATE, omob.OMO_STATE, omob.OMO_COMMAND, omob.OMO_COMMAND, omob.OMO_COMMAND,
        omob.OMO_RECEIPT, omob.OMO_SENSOR, omob.OMO_SENSOR, omob.OMO_INFO, omob.OMO_RESET,
        omob.OMO_MANAGE_REQUEST, omob.OMO_TELEMETRY]
    assert glued[8].document["target_id"] == "sim"      # control frames arrive parsed


def test_reader_forgets_what_arrived_in_part():
    raw = golden_frames()["reset"]
    reader = omob.OmoWireReader()
    assert reader.push(raw[:20]) == []                  # a header that is not whole yet waits
    reader.clear()                                      # ... and is dropped with the link's trust
    # What follows is read from its own start: the rest of the forgotten frame is no header.
    with pytest.raises(omob.OmoWireError, match="first bytes are"):
        reader.push(raw[20:] + raw)
    reader.clear()
    assert [bytes(frame.bytes) for frame in reader.push(raw)] == [raw]


def patched(raw: bytes, at: int, data: bytes) -> bytearray:
    frame = bytearray(raw)
    frame[at:at + len(data)] = data
    return frame


BROKEN, TOO_LARGE = omob.OmoWireError, omob.OmoFrameTooLarge


@pytest.mark.parametrize("name,at,data,reason,error", [
    ("info", 0, b"OMOC", "not an OMOB v1 frame", BROKEN),   # a JSON-wire peer, or anything else
    ("info", 4, b"\x02", "version 2", BROKEN),
    ("info", 7, b"\x1f", "a header of 31 bytes", BROKEN),
    ("info", 6, b"\x05", "type 0x05 is not defined", BROKEN),
    ("info", 5, b"\x04", "DELTA", BROKEN),
    ("info", 5, b"\x08", "flags 0x08 set bits v1 reserves", BROKEN),
    ("info", 28, struct.pack("<I", 8), "control plane and carries a meta_size", BROKEN),
    # Refused at the header, before a byte of it is read.
    ("info", 12, struct.pack("<I", MAX_FRAME_BYTES), "exceeds the 48 MiB gateway limit", TOO_LARGE),
    ("state", 5, b"\x01", "KEEP, which only the control plane", BROKEN),
    ("command", 5, b"\x02", "MORE, which only a split sensor", BROKEN),
    ("state", 28, struct.pack("<I", 7), "meta_size 7 is not a multiple of 8", BROKEN),
])
def test_reader_refuses_what_is_not_a_frame(name, at, data, reason, error):
    with pytest.raises(error, match=reason):
        omob.parse_omo_frame(patched(golden_frames()[name], at, data))


def test_data_frame_decoder_checks_what_the_header_only_promises():
    raw = golden_frames()["state"]
    with pytest.raises(omob.OmoWireError, match="ends before the fixed meta"):
        omob.decode_omo_state_frame(patched(raw, 28, struct.pack("<I", 0)))
    # A section pointed outside the frame, or one named twice, is a broken frame too.
    descriptor_at = omob.COMMON_META_STRUCT.unpack_from(raw, omob.META_FLAGS_AT)[4]   # desc_off
    with pytest.raises(omob.OmoWireError, match="lies outside the frame's data area"):
        omob.decode_omo_state_frame(patched(raw, descriptor_at + 24, struct.pack("<I", 8)))
    with pytest.raises(omob.OmoWireError, match="described twice"):
        omob.decode_omo_state_frame(patched(raw, descriptor_at + 32, raw[descriptor_at:descriptor_at + 6]))
    sensor = golden_frames()["sensor"]
    entries_at = omob.SENSOR_FIXED_STRUCT.unpack_from(sensor, omob.FIXED_META_AT)[2]   # entries_off
    with pytest.raises(omob.OmoWireError, match="entry 0 has kind 5"):
        omob.decode_omo_sensor_frame(bytearray(sensor[:entries_at + 8]) + b"\x05" + sensor[entries_at + 9:])


def control_bytes(frame_type, payload) -> bytearray:
    """A control-plane frame around raw payload bytes, its length told truly."""
    frame = bytearray(omob.OMOB_HEADER_BYTES + len(payload))
    omob.HEADER_STRUCT.pack_into(frame, 0, omob.OMOB_MAGIC, omob.OMOB_VERSION, 0, frame_type,
                                 omob.OMOB_HEADER_BYTES, 0, len(payload), 0.0, omob.OMOB_NO_GENERATION, 0)
    frame[omob.OMOB_HEADER_BYTES:] = payload
    return frame


@pytest.mark.parametrize("payload,reason", [
    (b'{"a":NaN}', "not JSON"),                # a constant JSON must not carry
    (b"{nope", "not JSON"),
    (b"[1,2]", "not a JSON object"),
    (b'"text"', "not a JSON object"),
    (b"\xff\xfe", "not UTF-8"),
])
def test_reader_refuses_a_control_payload_that_is_not_one_object(payload, reason):
    with pytest.raises(omob.OmoWireError, match=reason):
        omob.parse_omo_frame(control_bytes(omob.OMO_INFO, payload))


def test_reader_checks_the_length_it_is_given():
    raw = golden_frames()["manage_request"]
    with pytest.raises(omob.OmoWireError, match="says 54"):
        omob.read_omo_wire_header(raw, len(raw) + 1)
    reader = omob.OmoWireReader()
    assert [bytes(frame.bytes) for frame in reader.push(raw + b"\x00\x01")] == [raw]
    with pytest.raises(omob.OmoWireError, match="first bytes are 00 01"):
        reader.push(b"\x00" * 30)                        # the stray bytes were a header's start


def test_encoders_refuse_what_the_wire_cannot_carry():
    with pytest.raises(ValueError, match="binary layout"):
        omob.encode_omo_control_frame(omob.OMO_STATE, "{}")
    with pytest.raises(ValueError, match="not defined"):
        omob.encode_omo_control_frame(0x05, "{}")
    with pytest.raises(ValueError, match="needs text or document"):
        omob.encode_omo_control_frame(omob.OMO_INFO)
    with pytest.raises(ValueError, match="JSON serialisable"):
        omob.encode_omo_control_frame(omob.OMO_INFO, document={"a": {1, 2}})
    with pytest.raises(ValueError, match="qpos and qvel together"):
        omob.encode_omo_state_frame({"target_id": "sim", "generation": 1, "sequence": 1, "stamp": 0.0,
                                     "status": "idle", "qpos": [0.0]})
    with pytest.raises(ValueError, match="is not a state status"):
        omob.encode_omo_state_frame({"target_id": "sim", "generation": 1, "sequence": 1, "stamp": 0.0,
                                     "status": "paused"})
    with pytest.raises(ValueError, match="u32"):
        omob.encode_omo_control_frame(omob.OMO_INFO, "{}", seq=-1)


def _has_jpeg_decoder() -> bool:
    try:
        omob._jpeg_decoder()
    except ImportError:
        return False
    return True


@pytest.mark.skipif(not _has_jpeg_decoder(), reason="no JPEG decoder installed (PyTurboJPEG, OpenCV, Pillow)")
def test_decode_rgb_jpeg_reads_rgb_from_whatever_views_the_bytes():
    image = omob.decode_rgb_jpeg(JPEG)
    assert image.dtype == np.uint8 and image.shape == (16, 32, 3)
    np.testing.assert_allclose(image[:, :16], np.tile(np.array([255, 0, 0], np.uint8), (16, 16, 1)), atol=2)
    np.testing.assert_allclose(image[:, 16:], np.tile(np.array([0, 0, 255], np.uint8), (16, 16, 1)), atol=2)
    larger = b"\x00" * 7 + JPEG + b"\x00" * 9
    for viewed in (memoryview(JPEG), np.frombuffer(JPEG, dtype=np.uint8),
                   memoryview(larger)[7:-9], np.frombuffer(larger, dtype=np.uint8)[7:-9]):
        np.testing.assert_array_equal(omob.decode_rgb_jpeg(viewed), image)
    # What is not a whole JPEG is refused: never an empty image, never one with the rest in grey.
    for junk in (b"", b"not a jpeg", JPEG[:32], JPEG[:200], JPEG[:-30]):
        with pytest.raises(ValueError, match="could not be decoded"):
            omob.decode_rgb_jpeg(junk)


# -- the page's frames --------------------------------------------------------


def info_frame(**extra) -> bytearray:
    """What ``OmoController.describe()`` sends: the model as the page reads it."""
    document = {"target_id": "sim", "protocol": 3, "modes": ["botlab"],
                "dimensions": {"nq": 3, "nv": 3, "nu": 2}, "control_period": 0.02, "timestep": 0.002,
                "wire": "omob/1", "camera_encodings": ["rgb8", "jpeg", "depth16"]}
    document.update(extra)
    return omob.encode_omo_control_frame(omob.OMO_INFO, document=document, keep=True)


def state_frame(sequence, generation, *, status="idle", stamp=None, qpos=(0.1, 0.2, 0.3),
                qvel=(0.0, 0.0, 0.0), paused=False, session=None, reason=None) -> bytearray:
    document = {"target_id": "sim", "generation": generation, "sequence": sequence,
                "stamp": sequence * 0.02 if stamp is None else stamp, "status": status,
                "paused": paused, "session": session, "reason": reason,
                "inputs": [{"name": "simulation", "valid": True}],
                "qpos": np.asarray(qpos, dtype=np.float32), "qvel": np.asarray(qvel, dtype=np.float32)}
    return omob.encode_omo_state_frame(document)


def manage(request_id, op, **params) -> bytearray:
    return omob.encode_omo_control_frame(omob.OMO_MANAGE_REQUEST,
                                         document={"id": request_id, "op": op, **params}, seq=request_id)


def receipt(sequence, generation, *, accepted=True, session="s", reason=None, kind="control") -> bytearray:
    document = {"accepted": accepted, "sequence": sequence, "stamp": 0.5, "target_id": "sim",
                "session": session, "generation": generation, "kind": kind}
    if reason is not None:
        document["reason"] = reason
    return omob.encode_omo_receipt_frame(document)


def sensor_frame(entries, *, seq=0, generation=2, more=False) -> bytearray:
    return omob.encode_omo_sensor_frame(entries, seq=seq, stamp=seq * 0.02, generation=generation, more=more)


def camera(sensor_id="cam", *, width=4, height=2, sample_seq=1, value=7):
    return {"id": sensor_id, "kind": "rgb8", "width": width, "height": height, "channel": 1,
            "sample_seq": sample_seq, "data": np.full((height, width, 3), value, dtype=np.uint8)}


def decoded(frame) -> omob.OmoCommand:
    assert frame.header.type == omob.OMO_COMMAND
    return omob.decode_omo_command_frame(frame.bytes)


class Backend:
    def describe(self):
        return {"backend": "onnxruntime", "provider": "test"}


class Page:
    """The page's end of an ``omo`` pipe, in memory: frames in, the board's frames out."""

    def __init__(self, state, **options):
        self.sent = []
        self.pipe = OmoPipe(state, self.sent.append, **options)

    def feed(self, *payloads) -> None:
        self.pipe.feed(b"".join(bytes(payload) for payload in payloads))

    def take(self, kind=None) -> list[omob.OmoFrame]:
        frames = [omob.parse_omo_frame(payload) for payload in self.sent]
        self.sent.clear()
        return frames if kind is None else [frame for frame in frames if frame.header.type == kind]

    def reply(self) -> omob.OmoFrame:
        (frame,) = self.take(omob.OMO_MANAGE_REPLY)
        return frame

    def command(self) -> omob.OmoCommand:
        (frame,) = self.take(omob.OMO_COMMAND)
        return decoded(frame)


def agent_state(tmp_path, name="board") -> AgentState:
    return AgentState(tmp_path / name / "models", Backend(), root=tmp_path / name / "botlab")


def deployment(project_id="project-one", name="Example"):
    """A valid model-service deployment, as a page stages one."""
    digest = hashlib.sha256(MODEL).hexdigest()
    path = f"models/{digest}.onnx"
    manifest = {"schema": 1, "project": {"id": project_id, "name": name},
                "execution_kind": "model-service", "backend": "onnxruntime",
                "project_digest": hashlib.sha256(project_id.encode()).hexdigest(),
                "control_hz": 50, "physics_hz": 200,
                "models": [{"id": "policy", "sha256": digest, "path": path, "size": len(MODEL),
                            "config": {}}]}
    manifest["build_id"] = build_digest(manifest)
    return {"manifest": manifest, "files": {path: base64.b64encode(MODEL).decode()}}


def running_page(tmp_path, name="board", **options) -> Page:
    """A pipe with a run going: the robot described, reset into generation 2, its idle state answered."""
    page = Page(agent_state(tmp_path, name), **options)
    page.feed(info_frame(), state_frame(0, 1), manage(1, "start"))
    reset, reply = page.take()
    assert reset.header.type == omob.OMO_RESET and reply.document["ok"] is True
    page.feed(state_frame(0, 2))
    return page


# -- the pipe -----------------------------------------------------------------


def test_pipe_commands_the_robot_only_under_a_run(tmp_path):
    page = Page(agent_state(tmp_path))
    page.feed(info_frame(), state_frame(0, 1))
    assert page.take() == []                 # described and shown, but nothing is going: no command
    page.feed(manage(1, "start"))
    reset, reply = page.take()
    # A managed host restores the robot before its first command: RESET names the
    # generation the robot is on, and the clock the board asks of it.
    assert reset.header.type == omob.OMO_RESET and reset.header.generation == 1
    assert reset.document == {"generation": 1, "project": {"plans": [], "fields": [],
                                                           "robot": {"nq": 3, "nv": 3},
                                                           "clock": {"mode": "lockstep"}}}
    assert reply.header.type == omob.OMO_MANAGE_REPLY and reply.header.seq == 1
    run = reply.document["run"]
    assert reply.document["ok"] is True and reply.document["id"] == 1
    assert run["state"] == "running" and run["id"] == 1 and run["pid"] > 0
    # A state of the generation just reset is superseded; the new generation's is answered.
    page.feed(state_frame(0, 1))
    assert page.take() == []
    page.feed(state_frame(0, 2))
    command = page.command()
    assert (command.kind, command.mode, command.sequence, command.generation) == ("control", "botlab", 1, 2)
    assert command.target_id == "sim" and command.session and command.controller and command.task
    assert command.output_kind == omob.OMO_OUTPUT_CTRL and command.targets == []
    assert command.expires_at == pytest.approx(0.5) and command.step_substeps is None
    # The default controller: a zero-pose hold on the last nu joints, at its effort limit.
    np.testing.assert_array_equal(command.output.ctrl, [-1.0, -1.0])


def test_a_run_may_wait_for_the_robot_to_attach(tmp_path):
    page = Page(agent_state(tmp_path))
    page.feed(manage(1, "start"))            # nothing described yet: the reset waits for a state
    assert [frame.header.type for frame in page.take()] == [omob.OMO_MANAGE_REPLY]
    page.feed(info_frame(), state_frame(0, 4))
    reset = page.take(omob.OMO_RESET)[0]
    assert reset.header.generation == 4
    page.feed(state_frame(0, 5))
    assert page.command().generation == 5


def test_pipe_answers_each_new_state_once_and_reads_the_receipts(tmp_path):
    page = running_page(tmp_path)
    first = page.command()
    assert page.pipe.stats["commands"] == 1
    # A heartbeat repeating the idle state, or one that says the page is paused, gets no second command.
    page.feed(state_frame(0, 2), state_frame(0, 2, status="active", paused=True))
    assert page.take() == []
    page.feed(receipt(1, 2, session=first.session))
    assert page.pipe.stats["accepted"] == 1 and page.pipe.last_receipt_ms >= 0
    page.feed(state_frame(1, 2, status="active", qpos=(0.0, 0.0, 0.0), qvel=(0.0, 0.5, 1.0)))
    second = page.command()
    assert second.sequence == 2 and second.session == first.session
    np.testing.assert_allclose(second.output.ctrl, [-0.25, -0.5], atol=1e-6)   # -kd * dq, nothing to hold
    # A receipt nobody waits for — an old sequence, a stop — is read and dropped.
    page.feed(receipt(1, 2), receipt(9, 1, accepted=False, reason="stale generation", kind="stop"))
    assert page.pipe.stats["refused"] == 0 and page.take() == []
    # The page restarted the robot on its own: a new generation is a new session, and the run goes on.
    page.feed(info_frame(), state_frame(0, 3, status="idle"))
    third = page.command()
    assert third.generation == 3 and third.sequence == 1 and third.session != first.session


def test_pipe_restarts_a_lockstep_robot_that_refused_its_next_command(tmp_path):
    page = running_page(tmp_path)
    page.command()
    page.feed(receipt(1, 2), state_frame(1, 2, status="active"))
    page.command()
    # In lockstep nothing follows a refused command, so the board restarts the robot and goes on.
    page.feed(receipt(2, 2, accepted=False, reason="expired command"))
    reset = page.take(omob.OMO_RESET)[0]
    assert reset.header.generation == 2 and page.pipe.running()
    page.feed(state_frame(0, 3))
    assert page.command().sequence == 1


def test_pipe_fails_a_run_the_robot_keeps_refusing(tmp_path):
    page = running_page(tmp_path)
    for _ in range(3):
        page.command()
        page.feed(receipt(1, 2, accepted=False, reason="invalid ctrl vector"))
        page.feed(state_frame(0, 2))
    event, reset = page.take()
    run = page.pipe.state.omo_run
    assert event.header.type == omob.OMO_MANAGE_EVENT
    assert event.document == {"event": "run.ended", "run": run}
    assert run["state"] == "ended" and run["ended"] == "failed" and run["by"] == "watchdog"
    assert "refused 3 commands in a row: invalid ctrl vector" in run["reason"]
    assert reset.header.type == omob.OMO_RESET and reset.header.generation == 2   # left idle for the next run
    page.feed(state_frame(0, 3))
    assert page.take() == [] and page.pipe.stats["refused"] == 3


def test_pipe_ends_the_run_when_the_robot_faults_or_detaches(tmp_path):
    page = running_page(tmp_path, "faulted")
    page.feed(state_frame(4, 2, status="fault", reason="physics blew up"))
    event = page.take(omob.OMO_MANAGE_EVENT)[0]
    run = page.pipe.state.omo_run
    assert event.document["event"] == "run.ended" and event.document["run"]["ended"] == "failed"
    assert run["reason"] == "physics blew up" and run["wall"] >= 0 and run["lines"]
    page.feed(state_frame(5, 2, status="fault"))
    assert page.take() == []                 # the fault's heartbeats end nothing twice

    page = running_page(tmp_path, "detached")
    page.feed(omob.encode_omo_control_frame(omob.OMO_SIM_DETACH, document={}))
    event = page.take(omob.OMO_MANAGE_EVENT)[0]
    assert event.document["run"]["ended"] == "lost" and "detached" in event.document["run"]["reason"]
    assert page.pipe.info is None and page.pipe.generation is None and page.pipe.sensors == {}
    # The page attaches another model: nothing goes until it starts another run.
    page.feed(info_frame(), state_frame(0, 7))
    assert page.take() == []
    page.feed(manage(2, "start"))
    reset, reply = page.take()
    assert reset.header.generation == 7 and reply.document["run"]["id"] == 2


def test_pipe_keeps_the_latest_sensor_sample_per_slot(tmp_path):
    seen = {}

    def policy(state, sensors, info):
        seen.clear()
        seen.update(sensors)
        return {"ctrl": np.zeros(2, dtype=np.float32)}

    page = running_page(tmp_path, policy=policy)
    page.take()                                            # the run's first command, before any sensor came
    assert seen == {}
    page.feed(sensor_frame([{"id": "cam", "kind": "jpeg", "width": 32, "height": 16, "channel": 1,
                             "sample_seq": 1, "data": JPEG},
                            {"id": "scan", "kind": "float", "dims": [2], "sample_seq": 1,
                             "data": [1.0, 0.5]}]))
    assert sorted(page.pipe.sensors) == ["cam#1", "scan#0"]
    camera_entry = page.pipe.sensor("cam")
    assert camera_entry.kind == "jpeg" and camera_entry.data.tobytes() == JPEG
    assert page.pipe.sensor("scan").data.tolist() == [1.0, 0.5]
    page.feed(sensor_frame([{"id": "scan", "kind": "float", "dims": [2], "sample_seq": 2,
                             "data": [3.0, 4.0]}]))
    assert len(page.pipe.sensors) == 2 and page.pipe.sensor("scan").data.tolist() == [3.0, 4.0]
    page.feed(state_frame(1, 2, status="active"))
    page.command()
    assert sorted(seen) == ["cam#1", "scan#0"] and seen["scan#0"].data.tolist() == [3.0, 4.0]
    # The views live in the frame's bytes: read-only, never a copy.
    assert not seen["scan#0"].data.flags.writeable and not seen["scan#0"].data.flags.owndata
    # A new generation is a new robot: no sample of the old one is carried over.
    page.feed(info_frame(), state_frame(0, 3))
    assert page.pipe.sensors == {}


def test_hold_policy_holds_the_zero_pose_on_the_actuated_tail():
    floating_base = {"nq": 9, "nv": 8, "nu": 2}
    state = omob.decode_omo_state_frame(state_frame(
        0, 1, qpos=(1, 0, 0, 0, 0, 0, 0, 0.25, -0.1), qvel=(0, 0, 0, 0, 0, 0, 2.0, -4.0)))
    default = HoldPolicy()(state, {}, {"dimensions": floating_base})
    np.testing.assert_allclose(default["ctrl"], [-1.0, 1.0])            # -6 and 4, at the 1.0 limit
    gentle = HoldPolicy(kp=1.0, kd=0.1, effort_limit=100.0)(state, {}, {"dimensions": floating_base})
    np.testing.assert_allclose(gentle["ctrl"], [-0.45, 0.5], atol=1e-6)
    assert HoldPolicy()(state, {}, None) is None                        # no model described: no command
    broken = omob.decode_omo_state_frame(state_frame(0, 1, qpos=(0.0, 0.2, float("nan")), qvel=(0, 0, 1.0)))
    np.testing.assert_array_equal(HoldPolicy()(broken, {}, {"dimensions": {"nq": 3, "nv": 3, "nu": 2}})["ctrl"],
                               [0.0, 0.0])
    with pytest.raises(HilError, match="effort limit"):
        HoldPolicy(effort_limit=0)


def test_reset_negotiates_the_clock_with_the_page(tmp_path):
    both = dict(clock_modes=["lockstep", "realtime"], default_clock_mode="lockstep", max_step_substeps=50)
    page = Page(agent_state(tmp_path, "realtime"), clock_mode="realtime")
    page.feed(info_frame(**both), state_frame(0, 1), manage(1, "start"))
    clock = page.take(omob.OMO_RESET)[0].document["project"]["clock"]
    assert clock == {"mode": "realtime", "state_rate_hz": 50.0, "command_timeout_s": 0.5}
    page.feed(state_frame(0, 2, status="idle", stamp=1.0))
    command = page.command()
    assert command.step_substeps is None                           # realtime steps a period, never a number
    assert command.expires_at == pytest.approx(1.5)                 # the robot's clock, 0.5 s ahead of its stamp

    page = Page(agent_state(tmp_path, "substeps"), step_substeps=10, telemetry=False)
    page.feed(info_frame(**both), state_frame(0, 1), manage(1, "start"), state_frame(0, 2))
    assert page.command().step_substeps == 10                       # lockstep: the board may name the substeps

    # A rate the page cannot step exactly is not asked for: the board falls back to lockstep.
    page = Page(agent_state(tmp_path, "odd"), clock_mode="realtime")
    page.feed(info_frame(control_period=0.0166, **both), state_frame(0, 1), manage(1, "start"))
    assert page.take(omob.OMO_RESET)[0].document["project"]["clock"] == {"mode": "lockstep"}

    # A page that names no clocks is an older one: whatever the board prefers, it runs lockstep.
    page = Page(agent_state(tmp_path, "old"), clock_mode="realtime")
    page.feed(info_frame(), state_frame(0, 1), manage(1, "start"))
    assert page.take(omob.OMO_RESET)[0].document["project"]["clock"] == {"mode": "lockstep"}


def test_telemetry_follows_the_command_it_announces(tmp_path):
    def policy(state, sensors, info):
        return {"ctrl": np.ones(2, dtype=np.float32),
                "report": {"metrics": {"speed": 0.25, "nan": float("nan"), "count": 2},
                           "readback": {"q": state.qpos[-1]}}}

    page = running_page(tmp_path, policy=policy)
    command, telemetry = page.take()
    assert command.header.type == omob.OMO_COMMAND and telemetry.header.type == omob.OMO_TELEMETRY
    decoded_command = decoded(command)
    assert decoded_command.telemetry_follows and decoded_command.output_kind == omob.OMO_OUTPUT_CTRL
    assert telemetry.header.seq == decoded_command.sequence
    assert telemetry.header.generation == decoded_command.generation
    document = telemetry.document
    assert document["metrics"] == {"speed": 0.25, "count": 2.0}     # what is not a finite number is left out
    assert document["readback"] == {"q": pytest.approx(0.3)}
    assert document["calls"] == 1 and document["inference_ms"] >= 0 and document["compute_ms"] >= 0
    assert document["receipt_ms"] is None                           # only the preceding receipt is known
    # Not a frame of the hot path: a command within the interval announces none.
    page.feed(state_frame(1, 2, status="active"))
    (next_command,) = page.take()
    assert decoded(next_command).telemetry_follows is False


def test_telemetry_reports_the_preceding_receipt_once_its_interval_passed(tmp_path, monkeypatch):
    monkeypatch.setattr("botlab.hil.omo_pipe.TELEMETRY_INTERVAL_S", 0.0)
    page = running_page(tmp_path)
    page.take()
    page.feed(receipt(1, 2), state_frame(1, 2, status="active"))
    _, telemetry = page.take()
    assert telemetry.header.seq == 2 and telemetry.document["receipt_ms"] >= 0
    assert telemetry.document["calls"] == 2


def test_a_controller_that_fails_ends_the_run_not_the_link(tmp_path):
    calls = []

    def broken(state, sensors, info):
        calls.append(state.sequence)
        if len(calls) == 1:
            raise RuntimeError("policy exploded")
        return {"ctrl": [1.0, float("nan")]}      # not a vector the robot would take

    page = Page(agent_state(tmp_path), policy=broken, telemetry=False)
    page.feed(info_frame(), state_frame(0, 1), manage(1, "start"))
    page.take()
    page.feed(state_frame(0, 2))
    event = page.take(omob.OMO_MANAGE_EVENT)[0]
    assert "policy exploded" in event.document["run"]["reason"]
    # The pipe itself is whole: the page's management still works, and a new run gets its answer.
    page.feed(manage(2, "status"))
    assert page.reply().document["run"]["state"] == "ended"
    page.feed(manage(3, "start"))
    page.take()
    page.feed(state_frame(0, 3))
    event = page.take(omob.OMO_MANAGE_EVENT)[0]
    assert "not finite" in event.document["run"]["reason"] and calls == [0, 0]


def test_manage_status_reports_the_device_and_its_projects(tmp_path):
    state = agent_state(tmp_path)
    page = Page(state)
    page.feed(manage(4, "status"))
    reply = page.reply()
    document = reply.document
    assert reply.header.type == omob.OMO_MANAGE_REPLY and reply.header.seq == 4
    assert document["ok"] is True and document["id"] == 4 and document["service"] == "omo"
    for key in ("version", "python", "namespace", "root"):          # what omoManage.ts insists on
        assert isinstance(document[key], str) and document[key]
    assert f"OMOB v{omob.OMOB_VERSION}" in document["version"]
    assert document["ros"] is None and document["chunk"] == MAX_CHUNK_BYTES
    assert document["run"] is None and document["projects"] == []
    assert document["agent"]["pipes"] == ["omo"] and document["capabilities"] == {}

    # A deployed project is listed as the page's deploymentsOf reads it ...
    artifact = deployment()
    manifest, digest = artifact["manifest"], artifact["manifest"]["models"][0]["sha256"]
    # ... deployed over this very pipe: the agent's project operations answer by name.
    page.feed(manage(5, "projects.deploy", artifact=artifact))
    assert page.reply().document["already_deployed"] is False
    page.feed(manage(6, "status"))
    (project,) = page.reply().document["projects"]
    assert project["id"] == "project-one" and project["name"] == "Example"
    assert project["current_build_id"] == manifest["build_id"]
    (release,) = project["releases"]
    assert release["build_id"] == manifest["build_id"] and release["name"] == "Example"
    assert release["execution_kind"] == "model-service"
    assert release["project_digest"] == manifest["project_digest"]
    assert release["resources"][0]["sha256"] == digest and release["created_at"] > 0
    page.feed(manage(7, "projects.list"))
    document = page.reply().document
    assert document["projects"][0]["id"] == "project-one" and document["loaded"] is None

    # A run names a deployed build; one the board does not hold is refused in so many words.
    page.feed(manage(8, "start", project_id="project-one", build_id=manifest["build_id"]))
    run = page.reply().document["run"]
    assert run["state"] == "running" and run["project"] == "project-one"
    assert run["build_id"] == manifest["build_id"] and run["name"] == "Example"
    assert run["project_digest"] == manifest["project_digest"]
    page.feed(manage(9, "log", after=0, max=10))
    assert page.reply().document["run"] == run["id"]
    page.feed(manage(10, "start", project_id="project-one", build_id="0" * 64))
    assert page.reply().document["ok"] is False            # a run is going
    page.feed(manage(11, "stop"))
    assert page.reply().document["run"]["ended"] == "stopped"
    page.feed(manage(12, "start", project_id="project-one", build_id="0" * 64))
    document = page.reply().document
    assert document["ok"] is False and "not deployed" in document["error"]


def test_manage_stop_and_reset_hand_the_run_back_to_the_page(tmp_path):
    page = running_page(tmp_path)
    page.command()
    page.feed(manage(2, "reset", run_id=1))
    reset, reply = page.take()
    assert reset.header.type == omob.OMO_RESET and reply.header.type == omob.OMO_MANAGE_REPLY
    assert reset.header.generation == 2
    assert reply.document["run_id"] == 1 and reply.document["run"]["state"] == "running"
    page.feed(state_frame(0, 3))
    assert page.command().sequence == 1                    # the run goes on from a restored robot
    page.feed(manage(3, "stop", user_stop=True))
    stop, reply = page.take()
    assert decoded(stop).kind == "stop" and decoded(stop).generation == 3
    assert decoded(stop).mode == "" and decoded(stop).output_kind == omob.OMO_OUTPUT_NONE
    assert reply.document["run"]["ended"] == "stopped" and reply.document["run"]["by"] == "page"
    page.feed(state_frame(0, 3, status="stopped", reason="stop command 2"))
    assert page.take() == []
    page.feed(manage(4, "stop"))
    assert page.reply().document["run"]["id"] == 1          # none going: the last one's record
    page.feed(manage(5, "reset", run_id=1))
    assert page.reply().document["ok"] is False


def test_manage_refuses_what_it_cannot_do(tmp_path):
    page = Page(agent_state(tmp_path))
    page.feed(manage(1, "robot.observe", stream="x"),
              manage(2, "start", mode="real", project_id="p", build_id="0" * 64),
              manage(3, "reset", run_id=1),
              manage(4, "stop"),
              manage(5, "start", project_id="p"))
    replies = page.take(omob.OMO_MANAGE_REPLY)
    assert [reply.header.seq for reply in replies] == [1, 2, 3, 4, 5]
    assert [reply.document["ok"] for reply in replies] == [False, False, False, True, False]
    assert replies[0].document["error"] == "Unsupported management operation: robot.observe"
    assert "no real robot" in replies[1].document["error"]
    assert replies[2].document["error"] == "No active run to reset"
    assert replies[3].document["run"] is None and replies[4].document["error"]
    # A request without a usable id is still answered — under 0 — never left to time out.
    page.feed(omob.encode_omo_control_frame(omob.OMO_MANAGE_REQUEST,
                                            document={"id": "x", "op": "status"}),
              omob.encode_omo_control_frame(omob.OMO_MANAGE_REQUEST, document={"op": "log", "max": -1}))
    replies = page.take(omob.OMO_MANAGE_REPLY)
    assert [reply.document["id"] for reply in replies] == [0, 0]
    assert [reply.document["ok"] for reply in replies] == [True, False]


def test_a_reset_the_page_never_acts_on_fails_the_run(tmp_path, monkeypatch):
    monkeypatch.setattr("botlab.hil.omo_pipe.RESET_TIMEOUT_S", 0.05)
    page = Page(agent_state(tmp_path))
    page.feed(info_frame(), state_frame(0, 1), manage(1, "start"))
    page.take()
    # While the page restores its physics, states of the old generation may still come: superseded.
    page.feed(state_frame(0, 1), state_frame(1, 1, status="active"))
    assert page.take() == []
    time.sleep(0.06)
    page.feed(state_frame(0, 1))                          # the same generation, past all patience
    event = page.take(omob.OMO_MANAGE_EVENT)[0]
    assert event.document["run"]["ended"] == "failed"
    assert "did not restart" in event.document["run"]["reason"]


def hold_with_gain(state) -> HoldPolicy:
    return HoldPolicy(kp=3.0)


class DoublingBackend(Backend):
    def load(self, path):
        return "handle", [{"name": "obs", "dtype": "float32", "shape": [2]}], [
            {"name": "action", "dtype": "float32", "shape": [2]}]

    def infer(self, handle, inputs):
        return {"action": inputs["obs"] * 2}


def test_the_controller_is_the_agent_s_own_or_the_default(tmp_path, monkeypatch):
    monkeypatch.delenv("BOTLAB_OMO_POLICY", raising=False)
    state = agent_state(tmp_path)
    assert isinstance(build_policy(state), HoldPolicy)
    monkeypatch.setenv("BOTLAB_OMO_POLICY", "tests.test_omob_pipe:hold_with_gain")
    assert build_policy(state).kp == 3.0
    # A policy model the backend runs: observe builds its feeds, its first output is the command.
    backend = DoublingBackend()
    policy = ModelPolicy(backend, backend.load(None), lambda state, sensors, info: {"obs": state.qpos[-2:]})
    state.omo_policy = policy
    assert build_policy(state) is policy
    robot = omob.decode_omo_state_frame(state_frame(0, 1, qpos=(9.0, 0.25, -0.5)))
    np.testing.assert_allclose(policy(robot, {}, None)["ctrl"], [0.5, -1.0])
    with pytest.raises(HilError, match="no output port"):
        ModelPolicy(backend, backend.load(None), lambda *_: {}, action_port="missing")
    # A factory that cannot be found refuses the pipe when the page asks for it, with the lease intact.
    state.omo_policy = "tests.test_omob_pipe:no_such_factory"
    with pytest.raises(HilError, match="Cannot load policy"):
        state.dispatch(object(), {"op": "pipe.open", "name": "omo"})
    state.omo_policy = "hold_with_gain"                   # a name with no factory in it
    with pytest.raises(HilError, match="module:factory"):
        state.dispatch(object(), {"op": "pipe.open", "name": "omo"})
    state.omo_policy = "tests.test_omob_pipe:hold_with_gain"
    assert state.dispatch(object(), {"op": "pipe.open", "name": "omo"}) == {"pipe": "omo"}
    with pytest.raises(HilError, match="Unknown pipe: relay"):
        state.dispatch(object(), {"op": "pipe.open", "name": "relay"})


def test_pipe_ignores_a_state_of_a_generation_the_robot_has_left(tmp_path):
    page = running_page(tmp_path)
    page.command()
    page.feed(state_frame(0, 3))                            # the robot restarted on its own
    command = page.command()
    assert command.generation == 3 and command.sequence == 1
    page.feed(state_frame(7, 2, status="active"))           # a late state of the generation it left
    assert page.take() == [] and page.pipe.generation == 3
    page.feed(state_frame(1, 3, status="active"))           # the present generation still steps
    assert page.command().sequence == 2


def test_the_pipe_s_deployments_belong_to_its_link(tmp_path):
    state, link, sent = agent_state(tmp_path), object(), []
    pipe = OmoPipe(state, sent.append, owner=link)
    artifact = deployment()
    build_id = artifact["manifest"]["build_id"]
    pipe.feed(bytes(manage(1, "projects.deploy", artifact=artifact))
              + bytes(manage(2, "projects.load", project_id="project-one", build_id=build_id)))
    replies = [omob.parse_omo_frame(payload).document for payload in sent]
    assert [reply["ok"] for reply in replies] == [True, True]
    assert replies[1]["loaded"]["build_id"] == build_id
    # Loaded through the pipe, the selection is the link's: it goes when the link does.
    assert state.project_owner is link and pipe.owner is link
    state.disconnect(link)
    assert state.loaded is None and state.project_owner is None


def read_frame(sock) -> omob.OmoFrame:
    """One OMOB frame off a stream socket: its header, then exactly its payload."""
    def exact(size):
        data = b""
        while len(data) < size:
            part = sock.recv(size - len(data))
            assert part, "the agent closed its link"
            data += part
        return data

    header = exact(omob.OMOB_HEADER_BYTES)
    return omob.parse_omo_frame(header + exact(omob.HEADER_STRUCT.unpack_from(header, 0)[6]))


def test_a_tcp_agent_hands_its_socket_to_the_pipe_too(tmp_path):
    """``botlab-agent serve`` has no gateway: the pipe rides its TCP socket the same way."""
    state = agent_state(tmp_path)
    server = AgentServer(("127.0.0.1", 0), state)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with socket.create_connection(server.server_address, timeout=5) as sock:
            send(sock, {"op": "hello"})
            assert receive(sock)["device"]["pipes"] == ["omo"]
            send(sock, {"op": "pipe.open", "name": "omo"})
            assert receive(sock)["pipe"] == "omo"
            # A stream, not a message boundary: the frame may arrive in any number of pieces.
            status = bytes(manage(1, "status"))
            sock.sendall(status[:5])
            time.sleep(0.01)
            sock.sendall(status[5:])
            assert read_frame(sock).document["root"] == str(state.store.root)
            sock.sendall(bytes(info_frame()) + bytes(state_frame(0, 1)) + bytes(manage(2, "start")))
            assert read_frame(sock).header.type == omob.OMO_RESET
            assert read_frame(sock).document["run"]["state"] == "running"
            sock.sendall(bytes(state_frame(0, 2)))
            assert decoded(read_frame(sock)).sequence == 1
            assert read_frame(sock).header.type == omob.OMO_TELEMETRY   # the one its command announced
            sock.sendall(b"not an OMOB frame at all, honestly")   # a header's worth of anything else
            assert sock.recv(1024) == b""            # the link is dropped for it, not answered
    finally:
        server.shutdown()
        server.server_close()
    assert state.omo_run["ended"] == "lost"


class ScriptedStream:
    """A socket-shaped stream that plays bytes back and keeps what was sent.

    Reads are served a chunk at a time, at most ``size`` bytes of each, as a
    socket would; a scripted exception stands for an idle timeout or a closed link.
    """

    def __init__(self, *chunks, error=None):
        self.chunks = list(chunks)
        self.raises = [chunk for chunk in chunks if isinstance(chunk, BaseException)]
        self.error = error or OSError("stream closed")
        self.buffer = b""
        self.sent = []
        self.closed = False
        self.timeout = None

    def settimeout(self, value):
        self.timeout = value

    def recv(self, size):
        while not self.buffer:
            if not self.chunks:
                raise self.error
            chunk = self.chunks.pop(0)
            if isinstance(chunk, BaseException):    # an idle timeout, a closed link
                raise chunk
            self.buffer = bytes(chunk)
        result, self.buffer = self.buffer[:size], self.buffer[size:]
        return result

    def sendall(self, data):
        self.sent.append(bytes(data))

    def close(self):
        self.closed = True


def test_serve_omo_pipe_reads_the_link_until_it_closes(tmp_path):
    state = agent_state(tmp_path)
    idle = TimeoutError("idle")
    stream = ScriptedStream(
        idle,                                     # an idle read keeps the pipe alive
        bytes(info_frame()), bytes(state_frame(0, 1))[:10], bytes(state_frame(0, 1))[10:],
        bytes(manage(1, "start")), bytes(state_frame(0, 2)), bytes(sensor_frame([camera()])),
    )
    with pytest.raises(OSError, match="stream closed"):
        serve_omo_pipe(state, stream)
    assert stream.timeout == 120
    assert [omob.parse_omo_frame(payload).header.type for payload in stream.sent] == [
        omob.OMO_RESET, omob.OMO_MANAGE_REPLY, omob.OMO_COMMAND, omob.OMO_TELEMETRY]
    assert state.omo_run["ended"] == "lost"          # a run cannot outlive the pipe that drove it


def test_serve_omo_pipe_drops_the_link_for_what_is_not_a_frame(tmp_path, capsys):
    state = agent_state(tmp_path)
    legacy = struct.pack("!I", 26) + b'{"topic":"info","text":"{}"}'   # the JSON wire OMOB replaced
    stream = ScriptedStream(bytes(manage(1, "status")), legacy)
    serve_omo_pipe(state, stream)                   # returns, having closed the stream itself
    assert stream.closed
    assert omob.parse_omo_frame(stream.sent[0]).document["ok"] is True and len(stream.sent) == 1
    assert "omo pipe dropped" in capsys.readouterr().err


def hil(payload: dict) -> bytes:
    body = json.dumps({**payload, "version": VERSION}).encode()
    return struct.pack("!I", len(body)) + body


def parse_hil(data: bytes) -> dict:
    size = struct.unpack("!I", data[:4])[0]
    return json.loads(data[4:4 + size])


def test_serve_stream_hands_the_link_to_the_pipe(tmp_path):
    """hello and pipe.open speak HIL's framing; from the reply on, the same stream is OMOB's."""
    state = agent_state(tmp_path)
    status = bytes(manage(1, "status"))
    stream = ScriptedStream(hil({"op": "hello"}), hil({"op": "pipe.open", "name": "omo"}),
                            status[:9], status[9:], bytes(manage(2, "start")))
    with pytest.raises(OSError):
        serve_stream(state, stream)
    assert parse_hil(stream.sent[0])["device"]["pipes"] == ["omo"]
    assert parse_hil(stream.sent[1])["pipe"] == "omo"
    assert [omob.parse_omo_frame(payload).header.type for payload in stream.sent[2:]] == [
        omob.OMO_MANAGE_REPLY, omob.OMO_MANAGE_REPLY]
    assert omob.parse_omo_frame(stream.sent[2]).header.seq == 1
    # Nothing is described yet: the run's reset waits for the robot, and the reply says it started.
    assert omob.parse_omo_frame(stream.sent[3]).document["run"]["state"] == "running"
    # The stream's end is the pipe's: what it was reading carried no run beyond it.
    assert state.omo_run["ended"] == "lost"


def test_hello_offers_the_pipe_and_where_the_gateway_listens(tmp_path, monkeypatch):
    state = AgentState(tmp_path / "models", Backend(), root=tmp_path / "botlab")
    device = state.dispatch(object(), {"op": "hello"})["device"]
    assert device["pipes"] == ["omo"] and device["direct_endpoints"] == []
    monkeypatch.setattr(agent_module, "_local_ipv4_addresses",
                        lambda: [("10.42.0.102", "usb0"), ("192.168.1.20", "wlan0"),
                                 ("10.0.0.5", "enx245ebe7bc43f")])
    # Only the address the gateway itself listens on is offered, named as the page reads it.
    state.gateway = "ws://192.168.1.20:50060"
    assert state.device()["direct_endpoints"] == [
        {"kind": "lan", "url": "ws://192.168.1.20:50060", "label": "wlan0"}]
    assert direct_endpoints("ws://10.42.0.102:50061") == [{"kind": "usb", "url": "ws://10.42.0.102:50061",
                                                           "label": "usb0"}]
    assert direct_endpoints("ws://10.0.0.5:1") == [{"kind": "usb", "url": "ws://10.0.0.5:1",
                                                    "label": "enx245ebe7bc43f"}]
    # A loopback gateway is an SSH tunnel's end, another machine's is not this board's: neither is direct.
    for gateway in (None, "ws://127.0.0.1:50060", "ws://localhost:50060", "ws://10.42.0.102",
                    "ws://192.168.1.20:99999", "ws://8.8.8.8:50060", "not a url", ""):
        assert direct_endpoints(gateway) == []


def test_local_addresses_are_private_dialable_and_named():
    addresses = agent_module._local_ipv4_addresses()
    for address, name in addresses:
        assert address.count(".") == 3 and not address.startswith("127.")
        assert agent_module._is_dialable(agent_module.ipaddress.IPv4Address(address))
        assert name is None or not name.startswith(agent_module._VIRTUAL_INTERFACES)
    assert agent_module._interface_kind("usb0") == agent_module._interface_kind("enx245ebe7bc43f") == "usb"
    assert agent_module._interface_kind("wlan0") == agent_module._interface_kind(None) == "lan"


def test_set_nodelay_tunes_a_tcp_socket_and_leaves_the_rest_alone():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as tuned:
        tuned.bind(("127.0.0.1", 0))
        assert set_nodelay(tuned) is True
        assert tuned.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY) == 1

        class Connection:  # a websockets connection: its socket is an instance attribute
            socket = tuned

        class AsyncConnection:  # the asyncio kind keeps it behind the transport
            transport = type("Transport", (), {"get_extra_info": staticmethod(lambda _name: tuned)})()

        assert set_nodelay(Connection()) and set_nodelay(AsyncConnection())
    assert set_nodelay(object()) is False                      # a mock with no socket behind it
    assert set_nodelay(type("Connection", (), {"socket": None})()) is False
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as unix:   # no Nagle to turn off there
        assert set_nodelay(unix) is False
    closed = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    closed.close()
    assert set_nodelay(closed) is False


# -- the gateway link ---------------------------------------------------------


def listen(server_gateway: Gateway):
    """The production server — its real frame budget, compression and pings — on a free loopback port."""
    server = serve_gateway(server_gateway, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.fixture
def link(tmp_path):
    """A gateway with a registered agent that serves the real ``serve_stream``."""
    pytest.importorskip("websockets")
    server_gateway = Gateway(TOKEN)
    server = listen(server_gateway)
    endpoint = f"ws://127.0.0.1:{server.socket.getsockname()[1]}"
    state = AgentState(tmp_path / "models", Backend(), root=tmp_path / "botlab", gateway=endpoint)
    agent = AgentThread(endpoint, state)
    wait_until(lambda: DEVICE in server_gateway.agents, "the agent never registered")
    yield endpoint, server_gateway, agent
    agent.close()
    server.shutdown()


class AgentThread:
    """The resident board agent of ``botlab-agent connect``: dial, serve, redial."""

    def __init__(self, endpoint, state):
        self.endpoint, self.state = endpoint, state
        self.stop = threading.Event()
        self.stream = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while not self.stop.is_set():
            try:
                stream = connect_gateway(self.endpoint, "agent", DEVICE, TOKEN)
            except HilError:
                self.stop.wait(0.05)
                continue
            self.stream = stream
            try:
                serve_stream(self.state, stream)
            except (OSError, EOFError, ValueError):
                pass
            finally:
                self.state.disconnect(stream)
                released = stream.close_code == LEASE_RELEASE_CLOSE_CODE
                stream.close()
                self.stream = None
            if not released:
                self.stop.wait(0.05)

    def close(self):
        self.stop.set()
        stream, self.stream = self.stream, None
        if stream:
            stream.close()
        self.thread.join(timeout=5)


def wait_until(predicate, message, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, message
        time.sleep(0.01)


def ws_dial(url, token=None):
    """A raw dial that reads as the page's or an agent's, on any websockets release:
    ``legacy`` keeps the long-lived connection only where the release has it."""
    import inspect

    from websockets.sync.client import connect as ws_connect

    options = dict(open_timeout=5, max_size=64 * 1024 * 1024)
    if token:
        options["additional_headers"] = [("Authorization", f"Bearer {token}")]
    if "legacy" in inspect.signature(ws_connect).parameters:
        options["legacy"] = True
    return ws_connect(url, **options)


def dial(endpoint):
    """A coordinator's channel, as the page dials it: offering deflate, which the gateway must decline."""
    return WebSocketStream(ws_dial(f"{endpoint}/device/{DEVICE}", TOKEN))


def take(raw, kind):
    """The next frame of one type off a raw socket; others on the way are skipped."""
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        frame = omob.parse_omo_frame(raw.recv(timeout=5))
        if frame.header.type == kind:
            return frame
    pytest.fail(f"no {omob.TYPE_NAMES[kind]} frame arrived")


def test_gateway_carries_the_omo_pipe_end_to_end(link):
    """hello → pipe.open("omo") → MANAGE_REQUEST → INFO → RESET → STATE → COMMAND → RECEIPT → SENSOR."""
    endpoint, server_gateway, agent = link
    seen = []
    agent.state.omo_policy = lambda state, sensors, info: seen.append((state.sequence, sorted(sensors))) or \
        {"ctrl": np.zeros(2, dtype=np.float32)}
    stream = dial(endpoint)
    try:
        send(stream, {"op": "hello"})
        hello = receive(stream)
        assert hello["ok"] is True and hello["version"] == VERSION
        assert hello["device"]["pipes"] == ["omo"]
        assert hello["device"]["direct_endpoints"] == []     # a loopback gateway: the tunnel's end
        send(stream, {"op": "pipe.open", "name": "omo"})
        opened = receive(stream)
        assert opened["ok"] is True and opened["pipe"] == "omo" and opened["version"] == VERSION

        # From here on the link is the pipe's: raw binary messages, no framing of the gateway's.
        raw = stream.websocket
        raw.send(bytes(manage(1, "status")))
        status = take(raw, omob.OMO_MANAGE_REPLY)
        assert status.header.seq == 1 and status.document["ok"] is True
        assert status.document["agent"]["hostname"] == socket.gethostname()
        assert status.document["run"] is None
        raw.send(bytes(info_frame()) + bytes(state_frame(0, 1)))         # glued, as describe() sends them
        raw.send(bytes(manage(2, "start")))
        assert take(raw, omob.OMO_RESET).header.generation == 1
        assert take(raw, omob.OMO_MANAGE_REPLY).document["run"]["state"] == "running"
        raw.send(bytes(state_frame(0, 2)))
        command = decoded(take(raw, omob.OMO_COMMAND))
        assert (command.kind, command.sequence, command.generation) == ("control", 1, 2)
        telemetry = take(raw, omob.OMO_TELEMETRY)
        assert telemetry.header.seq == 1 and telemetry.document["compute_ms"] >= 0
        raw.send(bytes(receipt(1, 2, session=command.session)))
        # A camera's frame, larger than any text frame and opaque to the gateway: 640x360 RGB and a JPEG.
        raw.send(bytes(sensor_frame([camera(width=640, height=360, sample_seq=1),
                                     {"id": "cam", "kind": "jpeg", "width": 32, "height": 16, "channel": 2,
                                      "sample_seq": 1, "data": JPEG},
                                     {"id": "scan", "kind": "float", "dims": [3], "sample_seq": 1,
                                      "data": [1.0, 2.0, 3.0]}])))
        raw.send(bytes(state_frame(1, 2, status="active")))
        command = decoded(take(raw, omob.OMO_COMMAND))
        assert command.sequence == 2
        wait_until(lambda: len(seen) == 2, "the controller never saw the state")
        assert seen[-1][0] == 1 and seen[-1][1] == ["cam#1", "cam#2", "scan#0"]
        raw.send(bytes(manage(3, "stop")))
        assert decoded(take(raw, omob.OMO_COMMAND)).kind == "stop"
        assert take(raw, omob.OMO_MANAGE_REPLY).document["run"]["ended"] == "stopped"
        # Nagle is off on every socket of the loop, and nothing was compressed on the way.
        registered = server_gateway.agents[DEVICE]
        for live in (registered.websocket.socket, registered.host.socket, agent.stream.websocket.socket):
            assert live.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY) == 1
        for connection in (raw, agent.stream.websocket):
            assert "permessage-deflate" not in str(connection.response.headers)
    finally:
        stream.close()


def test_a_refused_pipe_leaves_the_link_as_it_was(link):
    _, _, agent = link
    stream = dial(agent.endpoint)
    try:
        send(stream, {"op": "pipe.open", "name": "relay"})
        refused = receive(stream)
        assert refused["ok"] is False and refused["error"] == "Unknown pipe: relay"
        assert refused["lease_preserved"] is True
        send(stream, {"op": "hello"})                       # the page keeps its paired link
        assert receive(stream)["ok"] is True
        agent.state.omo_policy = "tests.test_omob_pipe:no_such_factory"
        send(stream, {"op": "pipe.open", "name": "omo"})
        refused = receive(stream)
        assert refused["ok"] is False and "Cannot load policy" in refused["error"]
        assert refused["lease_preserved"] is True
        agent.state.omo_policy = None
        send(stream, {"op": "pipe.open", "name": "omo"})
        assert receive(stream)["pipe"] == "omo"
        stream.websocket.send(bytes(manage(1, "status")))    # the link took the pipe after all
        assert take(stream.websocket, omob.OMO_MANAGE_REPLY).document["ok"] is True
    finally:
        stream.close()


class EchoAgent:
    """A stand-in for an agent that confirmed a pipe: it answers HIL's hello and
    pipe.open, then sends every binary message back exactly as it came."""

    def __init__(self, endpoint):
        self.raw = ws_dial(f"{endpoint}/agent/{DEVICE}", TOKEN)
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        try:
            while True:
                message = self.raw.recv(timeout=10)
                if not isinstance(message, bytes):
                    return
                try:
                    size = struct.unpack("!I", message[:4])[0]
                    body = json.loads(message[4:4 + size])
                except (ValueError, struct.error):
                    self.raw.send(message)                  # the pipe's: unread, whole
                    continue
                extra = {"device": {"pipes": ["omo"]}} if body["op"] == "hello" else {"pipe": "omo"}
                payload = json.dumps({"ok": True, "version": VERSION, **extra}).encode()
                self.raw.send(struct.pack("!I", len(payload)) + payload)
        except Exception:                                   # the test's close, or the gateway's
            pass

    def close(self):
        self.raw.close()


def test_gateway_relays_the_pipe_binary_both_ways_unread():
    pytest.importorskip("websockets")
    server_gateway = Gateway(TOKEN)
    server = listen(server_gateway)
    endpoint = f"ws://127.0.0.1:{server.socket.getsockname()[1]}"
    echo = EchoAgent(endpoint)
    try:
        wait_until(lambda: DEVICE in server_gateway.agents, "the echo agent never registered")
        stream = dial(endpoint)
        try:
            send(stream, {"op": "hello"})
            assert receive(stream)["device"]["pipes"] == ["omo"]
            send(stream, {"op": "pipe.open", "name": "omo"})
            assert receive(stream)["pipe"] == "omo"
            raw = stream.websocket
            rng = np.random.default_rng(3)
            # A byte, a socket buffer's worth, a camera's RGB8 frame, a pageful of
            # tensors: each comes back as it went, with nothing read into it.
            for size in (1, 65535, 65536, 300_003, 921_600, 4_000_011):
                blob = rng.integers(0, 256, size, dtype=np.uint8).tobytes()
                raw.send(blob)
                assert raw.recv(timeout=10) == blob
            golden = b"".join(golden_frames()[name] for name in sorted(golden_frames()))
            raw.send(golden)
            assert raw.recv(timeout=10) == golden
            # Text is still not the relay's to carry.
            raw.send("a text frame on a binary link")
            with pytest.raises(OSError):
                receive(stream)
        finally:
            stream.close()
    finally:
        echo.close()
        server.shutdown()


def test_gateway_and_agent_dial_with_no_compression_and_the_whole_frame_budget(monkeypatch, capsys):
    seen = {}

    class Server:
        socket = type("Socket", (), {"getsockname": staticmethod(lambda: ("127.0.0.1", 50060))})()
        done = threading.Event()

        def serve_forever(self):
            self.done.wait(5)

        def shutdown(self):
            seen["shutdown"] = True
            self.done.set()

    def serve(handler, host, port, **options):
        seen.update(handler=handler, host=host, port=port, **options)
        return Server()

    monkeypatch.setattr("websockets.sync.server.serve", serve)
    monkeypatch.setenv("BOTLAB_HIL_TOKEN", "up-test-token")
    monkeypatch.setenv("BOTLAB_HIL_GATEWAY_TOKEN", "gateway-test-token")
    assert gateway_main(["--port", "50060"]) == 0
    assert seen["compression"] is None and seen["max_size"] == MAX_FRAME_BYTES
    assert seen["host"] == "127.0.0.1" and seen["port"] == 50060 and seen["shutdown"]
    capsys.readouterr()


# -- the codec against what the previous one answered -------------------------
# The frames and answers below were taken from the codec before the per-frame
# hot path was redone (dev at f1ef2e8): two frames of special floats byte for
# byte, sixteen seeded commands by digest, and one damaged frame for each kind
# of refusal with its complete message.

BROKEN = "[omo] what came from the peer is not an OMOB v1 frame: "

# qpos = [-0.0, nan, inf], qvel = [-inf, 0.0], stamp/sequence/generation kept.
EDGE_STATE_FRAME = bytes.fromhex(
    "4f4d4f4201000120070000003802000048afbc9af2d77a3e02000000c801000000000700800000008700"
    "000008010000021f02000200000003000000020000000300000000000000000000000900000009000000"
    "0e0000001700000024000000090000000000000000000000000000003b0000000a000000450000000300"
    "0000e4bbbfe79c9fe599a873746f7020636f6d6d616e6420397373737373737373737373737373737373"
    "7373737373737373737373737373737373737373696d756c6174696f6e7061646a6f696e747371706f73"
    "7176656c696e707574735f76616c6964706172616d657465727373696d5f646174612e6374726c73696d"
    "5f646174612e787175617400480000000600020202000000030000000000000000000000e80100001800"
    "00004e0000000400020103000000000000000000000000000000000200000c0000005200000004000201"
    "020000000000000000000000000000001002000008000000560000000c00000102000000000000000000"
    "0000000000001802000002000000620000000a0002010300000000000000000000000000000020020000"
    "0c0000006c0000000d000201020000000000000000000000000000003002000008000000790000000e00"
    "03010400000000000000000000000000000038020000200000009a99993e000000bf00004441cdcccc3d"
    "0ad723bc00002040000000800000c07f0000807f00000000000080ff0000000001000000000000000000"
    "003f000080be0000e040000000000000803e0000003f000000000000f03f000000000000000000000000"
    "000000000000000000000000"
)

# target = [-0.0, nan, inf, -inf, 1.5], kps = [0.0, -0.0], seq 99, stamp -0.0,
# generation 7.
EDGE_COMMAND_FRAME = bytes.fromhex(
    "4f4d4f420100022063000000640200000000000000000000070000001002000000000900700000009d00"
    "00001001000001000f037b14ae47e17aa43f050000000000000003000000030000000100000004000000"
    "0300000007000000030000000200000005000000000000000000000073696d736f6d6f72756e6374726c"
    "7375627374657050642e7461726765747375627374657050642e6b70737375627374657050642e6b6473"
    "7375627374657050642e6566666f72744d696e7375627374657050642e6566666f72744d617873756273"
    "74657050642e6374726c496e64696365737375627374657050642e71706f73496e646963657373756273"
    "74657050642e7176656c496e64696365730000000a000000040002010200000000000000000000000000"
    "000030020000080000000e00000010000201050000000000000000000000000000003802000014000000"
    "1e0000000d0002010200000000000000000000000000000050020000080000002b0000000d0002010100"
    "000000000000000000000000000058020000040000003800000013000201010000000000000000000000"
    "0000000060020000040000004b0000001300020101000000000000000000000000000000680200000400"
    "00005e000000150004010100000000000000000000000000000070020000040000007300000015000401"
    "010000000000000000000000000000007802000004000000880000001500040101000000000000000000"
    "00000000000080020000040000000000003e000080be000000800000c07f0000807f000080ff0000c03f"
    "0000000000000000000000800000803f00000000000080c0000000000000804000000000010000000000"
    "0000010000000000000001000000"
)


def _mutated(frame: str, *edits: tuple[int, str, int]) -> bytes:
    raw = bytearray(golden_frames()[frame])
    for at, kind, value in edits:
        if kind == "u8":
            raw[at] = value
        elif kind == "u16":
            struct.pack_into("<H", raw, at, value)
        elif kind == "u32":
            struct.pack_into("<I", raw, at, value)
        elif kind == "or":
            raw[at] |= value
        elif kind == "trim":
            raw = raw[:value]
        elif kind == "append":
            raw = raw + bytes([value])
        else:
            raise AssertionError(kind)
    return bytes(raw)


DAMAGED_CASES = [
    (
        "bad magic",
        "state",
        ((0, "u8", 0x00),),
        omob.OmoWireError,
        "[omo] what came from the peer is not an OMOB v1 frame: its first bytes are "
        "00 4d 4f 42, not 4f 4d 4f 42. An OMO that still speaks the JSON wire on "
        "this pipe is not supported",
    ),
    ("bad version", "state", ((4, "u8", 2),), omob.OmoWireBroken, BROKEN + "version 2, not 1"),
    (
        "bad header size",
        "state",
        ((7, "u8", 33),),
        omob.OmoWireBroken,
        BROKEN + "a header of 33 bytes, not 32",
    ),
    (
        "unknown type",
        "state",
        ((6, "u8", 0xEE),),
        omob.OmoWireBroken,
        BROKEN + "type 0xee is not defined",
    ),
    (
        "reserved flags",
        "state",
        ((5, "u8", 0x80),),
        omob.OmoWireBroken,
        BROKEN + "the state's flags 0x80 set bits v1 reserves",
    ),
    (
        "delta flag",
        "state",
        ((5, "u8", 0x04),),
        omob.OmoWireBroken,
        BROKEN + "the state sets DELTA, which v1 does not carry",
    ),
    (
        "keep on data plane",
        "state",
        ((5, "u8", 0x01),),
        omob.OmoWireBroken,
        BROKEN + "the state sets KEEP, which only the control plane latches",
    ),
    (
        "more on command",
        "command",
        ((5, "u8", 0x02),),
        omob.OmoWireBroken,
        BROKEN + "the command sets MORE, which only a split sensor sample sets",
    ),
    (
        "frame too large",
        "state",
        ((12, "u32", 0x3000000),),
        omob.OmoFrameTooLarge,
        "[omo] state frame of 50331680 bytes exceeds the 48 MiB gateway limit. "
        "Reduce camera resolution or observation size, then reset.",
    ),
    (
        "meta not a multiple of 8",
        "state",
        ((28, "u32", 41),),
        omob.OmoWireBroken,
        BROKEN + "the state's meta_size 41 is not a multiple of 8",
    ),
    (
        "meta ends before fixed meta",
        "state",
        ((28, "u32", 40),),
        omob.OmoWireBroken,
        BROKEN + "the meta block of 40 bytes ends before the fixed meta does",
    ),
    (
        "meta over payload",
        "state",
        ((28, "u32", 999999),),
        omob.OmoWireBroken,
        BROKEN + "the state's meta_size 999999 exceeds its payload",
    ),
    (
        "meta on control frame",
        "info",
        ((28, "u32", 8),),
        omob.OmoWireBroken,
        BROKEN + "the info is control plane and carries a meta_size of 8",
    ),
    (
        "short header",
        "state",
        ((0, "trim", 31),),
        omob.OmoWireBroken,
        BROKEN + "a frame of 31 bytes is shorter than its header",
    ),
    (
        "truncated frame",
        "state",
        ((0, "trim", 599),),
        omob.OmoWireBroken,
        BROKEN + "the state is 599 bytes long and says 600",
    ),
    (
        "trailing byte",
        "state",
        ((0, "append", 0),),
        omob.OmoWireBroken,
        BROKEN + "the state is 601 bytes long and says 600",
    ),
    (
        "meta flags",
        "state",
        ((32, "u8", 1),),
        omob.OmoWireBroken,
        BROKEN + "meta_flags 0x1 sets bits v1 does not define",
    ),
    (
        "string table outside meta",
        "state",
        ((40, "u32", 10000),),
        omob.OmoWireBroken,
        BROKEN + "the string table lies outside the meta block",
    ),
    (
        "descriptor table unaligned",
        "state",
        ((44, "u32", 265),),
        omob.OmoWireBroken,
        BROKEN + "the descriptor table lies outside the meta block or is not aligned",
    ),
    (
        "descriptor dtype",
        "state",
        ((264 + 6, "u8", 99),),
        omob.OmoWireBroken,
        BROKEN + "section 0 has dtype 99 and rank 2",
    ),
    (
        "descriptor rank zero",
        "state",
        ((264 + 7, "u8", 0),),
        omob.OmoWireBroken,
        BROKEN + "section 0 has dtype 2 and rank 0",
    ),
    (
        "descriptor dimension past rank",
        "state",
        ((264 + 16, "u32", 1),),
        omob.OmoWireBroken,
        BROKEN + "section 0 sets a dimension past its rank",
    ),
    (
        "descriptor byte length",
        "state",
        ((264 + 28, "u32", 20),),
        omob.OmoWireBroken,
        BROKEN + "section 0 is 20 bytes; its 2x3 of dtype 2 take 24",
    ),
    (
        "descriptor offset unaligned",
        "state",
        ((264 + 24, "u32", 489),),
        omob.OmoWireBroken,
        BROKEN + "section 0 lies outside the frame's data area or is not 8-byte aligned",
    ),
    (
        "descriptor overlap",
        "state",
        ((264 + 32 + 24, "u32", 488),),
        omob.OmoWireBroken,
        BROKEN + "section 1 overlaps the section before it",
    ),
    (
        "duplicate section name",
        "state",
        ((264 + 32, "u32", 72), (264 + 32 + 4, "u16", 6)),
        omob.OmoWireBroken,
        BROKEN + 'section "joints" is described twice',
    ),
    (
        "section name not UTF-8",
        "state",
        ((128 + 72, "u8", 0xFF),),
        omob.OmoWireBroken,
        BROKEN + "section 0's name is not UTF-8",
    ),
    (
        "section name outside table",
        "state",
        ((264, "u32", 200),),
        omob.OmoWireBroken,
        BROKEN + "section 0's name lies outside the string table",
    ),
    (
        "state reserved bits",
        "state",
        ((49, "u8", 0x80),),
        omob.OmoWireBroken,
        BROKEN + "STATE sets reserved bits",
    ),
    (
        "state controls flag",
        "state",
        ((49, "or", 0x20),),
        omob.OmoWireBroken,
        BROKEN + "STATE flags, control_count and controls block disagree",
    ),
    (
        "state has no target",
        "state",
        ((72, "u32", 0xFFFFFFFF), (76, "u32", 0)),
        omob.OmoWireBroken,
        BROKEN + "STATE names no target",
    ),
    (
        "command reserved bits",
        "command",
        ((50, "or", 0x20),),
        omob.OmoWireBroken,
        BROKEN + "COMMAND sets reserved bits",
    ),
    (
        "sensor has no entries",
        "sensor",
        ((48, "u16", 0),),
        omob.OmoWireBroken,
        BROKEN + "SENSOR has no entries or sets reserved fields",
    ),
    (
        "sensor entries unaligned",
        "sensor",
        ((52, "u32", 65),),
        omob.OmoWireBroken,
        BROKEN + "SENSOR entries_off is not aligned, or its entries lie outside the meta block",
    ),
    (
        "sensor entry kind",
        "sensor",
        ((112 + 8, "u8", 99),),
        omob.OmoWireBroken,
        BROKEN + "SENSOR entry 0 has kind 99 and flags 0",
    ),
    (
        "sensor entry flags",
        "sensor",
        ((112 + 10, "u8", 0x80),),
        omob.OmoWireBroken,
        BROKEN + "SENSOR entry 0 has kind 0 and flags 128",
    ),
    (
        "sensor entry reserved",
        "sensor",
        ((112 + 11, "u8", 1),),
        omob.OmoWireBroken,
        BROKEN + "SENSOR entry 0 has kind 0 and flags 0",
    ),
    (
        "sensor entry past descriptors",
        "sensor",
        ((112 + 40, "u32", 99),),
        omob.OmoWireBroken,
        BROKEN + "SENSOR entry 0 points past the descriptor table",
    ),
    (
        "sensor entry same section twice",
        "sensor",
        ((112 + 48 + 40, "u32", 0),),
        omob.OmoWireBroken,
        BROKEN + "SENSOR entries point at one section twice",
    ),
    (
        "sensor entry no id",
        "sensor",
        ((112, "u32", 0xFFFFFFFF), (116, "u32", 0)),
        omob.OmoWireBroken,
        BROKEN + "SENSOR entry 0 names no sensor",
    ),
    (
        "sensor entry wrong shape",
        "sensor",
        ((292, "u8", 0),),
        omob.OmoWireBroken,
        BROKEN + "SENSOR entry 3 is not a jpeg section of 2x1",
    ),
]


@pytest.mark.parametrize(
    "label,frame,edits,error,message",
    DAMAGED_CASES,
    ids=[case[0] for case in DAMAGED_CASES],
)
def test_a_damaged_frame_is_refused_with_the_same_answer(label, frame, edits, error, message):
    with pytest.raises(error) as refused:
        omob.decode_omo_frame(_mutated(frame, *edits))
    assert str(refused.value) == message
    assert type(refused.value) is error


def test_a_frame_read_as_another_type_is_refused():
    with pytest.raises(omob.OmoWireBroken) as refused:
        omob.decode_omo_state_frame(golden_frames()["command"])
    assert (
        str(refused.value)
        == BROKEN + "a frame of type 0x02 was read as type 0x01"
    )


def test_special_float_frames_stay_byte_for_byte_the_same():
    state = omob.decode_omo_state_frame(EDGE_STATE_FRAME)
    assert bytes(omob.encode_omo_state_frame(state)) == EDGE_STATE_FRAME
    assert state.qpos.view(np.uint32).tolist() == [0x80000000, 0x7FC00000, 0x7F800000]
    assert state.qvel.view(np.uint32).tolist() == [0xFF800000, 0x00000000]

    command = omob.decode_omo_command_frame(EDGE_COMMAND_FRAME)
    assert bytes(omob.encode_omo_command_frame(command)) == EDGE_COMMAND_FRAME
    assert command.sequence == 99 and command.generation == 7
    assert command.stamp == 0.0
    pd = command.output.substep_pd
    assert pd["target"].view(np.uint32).tolist() == [
        0x80000000,
        0x7FC00000,
        0x7F800000,
        0xFF800000,
        0x3FC00000,
    ]
    assert pd["kps"].view(np.uint32).tolist() == [0x00000000, 0x80000000]


def _random_command(seed: int) -> dict[str, Any]:
    """A command of seeded shapes and words, many of them NaN, inf or -0.0."""
    import random

    rng = random.Random(seed)

    def floats(count: int) -> np.ndarray:
        specials = (0x80000000, 0x80000001, 0x7FC00000, 0x7F800000, 0xFF800000, 0)
        words = [
            specials[rng.randrange(len(specials))]
            if rng.randrange(5) == 0
            else rng.getrandbits(32)
            for _ in range(count)
        ]
        return np.frombuffer(struct.pack(f"<{count}I", *words), dtype="<f4").astype(np.float32)

    def indices(count: int) -> np.ndarray:
        choices = (-0x80000000, -1, 0, 1, 0x7FFFFFFF)
        values = [
            choices[rng.randrange(len(choices))]
            if rng.randrange(4) == 0
            else rng.randrange(-5000, 5000)
            for _ in range(count)
        ]
        return np.array(values, dtype=np.int32)

    def count() -> int:
        return rng.randrange(0, 7)

    pd = {
        "target": floats(count()),
        "kps": floats(count()),
        "kds": floats(count()),
        "effortMin": floats(count()),
        "effortMax": floats(count()),
        "ctrlIndices": indices(count()),
        "qposIndices": indices(count()),
        "qvelIndices": indices(count()),
    }
    return {
        "kind": "control",
        "mode": "substep_pd",
        "target_id": "sim",
        "session": "session-" + str(seed),
        "controller": "ctrl",
        "task": "task",
        "sequence": seed,
        "stamp": float(seed) / 4.0 - 3.0,
        "generation": seed + 1,
        "expires_at": (seed + 0.5) if seed % 2 else None,
        "output": {"substep_pd": pd},
    }


RANDOM_COMMAND_SHA256 = (
    "ef122f3ccc1528e8568769547799a7ad321b7e1f716ce7a7f27c248b2f1ca040",
    "d3395e544e594cf62136aed73689440ea5dc75f8142dc7f1552f75f8ab133d0e",
    "0b37d0b28009ce4dcc167ba34dba3730ec61c8789a561830b3eb30d07539e8cf",
    "d804c2077515e4ce272dfe674e26e8714038de1bbaccf36888504652a1b53fde",
    "b08e738206119389cb1dea6ade50219fd92f7d847fff16df89096066e942dec6",
    "c86abf7da31dbed530433a5b819451ac71db314e54b3b1dfa45551e455853ca9",
    "63600160050c6fd81135c58889950e9f942ead866e01576f5c18f1e55bd5e67a",
    "77b3d88e88da8f0ff4d932d2777450c4eaaede7eae8e0ed903e078e7df4ff239",
    "4384856c2bfcb03fa5d5ef16011faf35536488e2071018b8d59257d809c40639",
    "b60eee916e82b0fd091f32cb388f7bc9966e01cb2aa0c515f5e22d70dbd36f01",
    "74ce3b649af115c2246f4bb289b4d482cc5c1aacf95e931da1e7f8e82afde375",
    "2d21cc7e305a393766858df67d2df7be28cbcbe07bab63893f51f70ab962e2c5",
    "0789807a3c2fb4fc9f939199aa3a6ec33b5dcb16d8a2fe1bba1e7d69c6fcb88d",
    "3afdca665b14e6b52d78113452df4e65963448d4ba913e027a1d074fdc8ec8f2",
    "ecfc63e0e34d85fbac886774125490f6e490a2e6d126f8f5a4ada0f1641a6ad1",
    "7beb773bf6234ca99a8a0c12f6a721362eb417c60e882426e1f8efdaf3e2406d",
)


def test_seeded_random_commands_encode_exactly_as_the_previous_codec():
    for seed, expected_digest in enumerate(RANDOM_COMMAND_SHA256, start=1):
        command = _random_command(seed)
        frame = omob.encode_omo_command_frame(command)
        assert hashlib.sha256(bytes(frame)).hexdigest() == expected_digest, seed
        decoded = omob.decode_omo_command_frame(frame)
        for field, values in command["output"]["substep_pd"].items():
            assert decoded.output.substep_pd[field].tobytes() == values.tobytes(), (seed, field)
        assert decoded.sequence == seed and decoded.generation == seed + 1
        assert decoded.expires_at == ((seed + 0.5) if seed % 2 else float("inf"))
        assert bytes(omob.encode_omo_command_frame(decoded)) == bytes(frame)


def test_a_layout_is_laid_out_once_and_the_frame_is_still_right():
    """The command a robot gets every step keeps its layout: a later frame of
    that layout is written from the laid-out one, byte for byte, with new numbers."""
    command = {
        "kind": "control",
        "mode": "substep_pd",
        "target_id": "sim",
        "session": "s" * 36,
        "controller": "c",
        "task": "t",
        "sequence": 1,
        "stamp": 2.5,
        "generation": 3,
        "expires_at": 9.0,
        "output": {
            "substep_pd": {
                "target": np.array([1, -0.0, np.nan], dtype=np.float32),
                "kps": [1.5, 2.5, 3.5],
            }
        },
    }
    omob._LAYOUTS.clear()
    first = omob.encode_omo_command_frame(command)
    assert len(omob._LAYOUTS) == 1
    command.update(sequence=2, stamp=3.5, generation=4, expires_at=10.5)
    command["output"]["substep_pd"]["target"][0] = 0.5
    second = omob.encode_omo_command_frame(command)
    assert omob.read_omo_wire_header(second, len(second)).seq == 2
    # The header and the fixed meta are written afresh, not taken from the cache.
    assert bytes(first[:32]) != bytes(second[:32])
    assert bytes(first[48 : 48 + omob.COMMAND_META_BYTES]) != bytes(
        second[48 : 48 + omob.COMMAND_META_BYTES]
    )
    decoded = omob.decode_omo_command_frame(second)
    assert decoded.sequence == 2 and decoded.stamp == 3.5 and decoded.generation == 4
    assert decoded.expires_at == 10.5
    assert decoded.output.substep_pd["target"].view(np.uint32).tolist() == [
        0x3F000000,
        0x80000000,
        0x7FC00000,
    ]
    # A different shape is a different layout; the table stays bounded.
    for size in range(1, 25):
        command["output"]["substep_pd"]["target"] = np.zeros(size, dtype=np.float32)
        frame = omob.encode_omo_command_frame(command)
        assert omob.decode_omo_command_frame(frame).output.substep_pd["target"].shape == (size,)
    assert len(omob._LAYOUTS) <= omob._LAYOUTS_MAX
    # The per-frame numbers are still checked on the laid-out path, in the same order.
    plan = omob._Plan()
    omob._LAYOUTS.clear()
    omob._Writer(omob.OMO_COMMAND, seq=1, stamp=0.0, generation=1, flags=0, plan=plan)
    assert len(omob._LAYOUTS) == 1
    with pytest.raises(ValueError, match="flags 300 is not a u8"):
        omob._Writer(omob.OMO_COMMAND, seq=1, stamp=0.0, generation=1, flags=300, plan=plan)
    with pytest.raises(ValueError, match="sequence -1 is not a u32"):
        omob._Writer(omob.OMO_COMMAND, seq=-1, stamp=0.0, generation=1, flags=0, plan=plan)
    with pytest.raises(ValueError, match="generation -1 is not a u32"):
        omob._Writer(omob.OMO_COMMAND, seq=1, stamp=0.0, generation=-1, flags=0, plan=plan)


def test_layout_cache_is_safe_across_encode_threads():
    commands = []
    for size in range(1, 26):
        commands.append(
            {
                "kind": "control",
                "mode": "substep_pd",
                "target_id": "sim",
                "sequence": size,
                "stamp": float(size),
                "generation": size,
                "output": {
                    "substep_pd": {
                        "target": np.full(size, size + 0.5, dtype=np.float32),
                        "kps": np.array([size, -0.0], dtype=np.float32),
                    }
                },
            }
        )
    expected = [bytes(omob.encode_omo_command_frame(command)) for command in commands]
    assert len(omob._LAYOUTS) <= omob._LAYOUTS_MAX
    omob._LAYOUTS.clear()
    workers = 8
    barrier = threading.Barrier(workers)
    failures: list[tuple[int, int, str]] = []

    def work(worker: int) -> None:
        barrier.wait()
        for turn in range(60):
            index = (worker * 7 + turn) % len(commands)
            frame = bytes(omob.encode_omo_command_frame(commands[index]))
            if frame != expected[index]:
                failures.append((worker, index, "bytes"))
                continue
            decoded = omob.decode_omo_command_frame(frame)
            target = decoded.output.substep_pd["target"]
            if target.shape != (index + 1,) or target[0] != index + 1.5:
                failures.append((worker, index, "decode"))

    threads = [threading.Thread(target=work, args=(worker,)) for worker in range(workers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not failures
    assert len(omob._LAYOUTS) <= omob._LAYOUTS_MAX
