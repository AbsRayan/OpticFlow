"""Length-prefixed JSON metadata, grayscale PNG frames and angular flow replies."""

import json
import struct
import time

import cv2
import numpy as np


def send_reply(sock, message):
    data = json.dumps(message, allow_nan=False).encode()
    if len(data) > 4096:
        raise ValueError("Oversized reply")
    sock.sendall(struct.pack("!I", len(data)) + data)


def receive_reply(sock):
    size = struct.unpack("!I", read_exact(sock, 4))[0]
    if not 0 < size <= 4096:
        raise ValueError("Invalid reply size")
    return json.loads(read_exact(sock, size))


def validate_reply(reply, seq, sim_s, age_s):
    """Return rejection reason; ages are measured ONLY on the sending PC."""
    if reply.get("seq") != seq or reply.get("sim_s") != sim_s:
        return "frame_mismatch"
    values = [reply.get(k) for k in ["x", "y", "dt", "quality"]]
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in values):
        return "invalid_values"
    if not np.isfinite(values).all():
        return "invalid_values"
    if (
        not 0.001 <= reply["dt"] <= 0.2
        or not 0 <= reply["quality"] <= 255
        or int(reply["quality"]) != reply["quality"]
    ):
        return "invalid_values"
    if not 0 <= age_s <= 0.3:
        return "stale"
    return None


def send_frame(sock, gray, metadata):
    ok, encoded = cv2.imencode(".png", gray, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise RuntimeError("PNG encoding failed")
    header = json.dumps(metadata, allow_nan=False).encode()
    payload = encoded.tobytes()
    sock.sendall(struct.pack("!II", len(header), len(payload)) + header + payload)


def read_exact(sock, size):
    data = bytearray()
    while len(data) < size:
        chunk = sock.recv(size - len(data))
        if not chunk:
            raise EOFError("Frame sender disconnected")
        data.extend(chunk)
    return bytes(data)


def receive_frame(sock, timings=None):
    began = time.monotonic()
    nh, ni = struct.unpack("!II", read_exact(sock, 8))
    if not 0 < nh <= 65536 or not 0 < ni <= 2000000:
        raise ValueError("Invalid packet size")
    metadata = json.loads(read_exact(sock, nh))
    payload = read_exact(sock, ni)
    received = time.monotonic()
    gray = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_GRAYSCALE)
    if timings is not None:
        timings.update(
            receive_wait_ms=(received - began) * 1000,
            decode_ms=(time.monotonic() - received) * 1000,
            png_bytes=ni,
        )
    if gray is None or gray.shape != (480, 640):
        raise ValueError("Expected 640x480 grayscale frame")
    return gray, metadata
