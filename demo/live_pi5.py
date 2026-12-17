"""Synchronize Gazebo images with SITL attitude and relay Pi flow to the local bridge."""

import argparse
import csv
import json
import signal
import socket
import threading
import time
from collections import Counter, deque
from contextlib import ExitStack
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np

from opticflow.flow_geometry import slerp
from opticflow.live_pi5_core import controller_rotation
from opticflow.pi_frame_wire import receive_reply, send_frame, validate_reply

CAMERA_FILE = Path(__file__).parent / "camera_assets" / "camera.json"
ATTITUDE_ADDRESS = ("127.0.0.1", 14661)
FLOW_ADDRESS = ("127.0.0.1", 14662)
PI_PORT = 14670


def seconds(stamp):
    return stamp.sec + stamp.nsec * 1e-9


def bracket(values, timestamp):
    """Interpolate only inside a pair of samples at most 60 ms apart."""
    for left, right in pairwise(values):
        if left[0] <= timestamp <= right[0]:
            gap = right[0] - left[0]
            if 0 < gap <= 0.06:
                return left, right, (timestamp - left[0]) / gap
            break
    raise ValueError("No matching sensor samples")


class Sensors:
    """Short queues shared by Gazebo callbacks and the attitude receiver."""

    def __init__(self):
        self.lock = threading.Lock()
        self.frames = deque(maxlen=8)
        self.attitudes = deque(maxlen=600)
        self.ranges = deque(maxlen=200)
        self.offsets = deque(maxlen=100)
        self.clock = self.last_boot = self.last_packet = None
        self.counts = Counter()

    def on_clock(self, msg):
        with self.lock:
            self.clock = seconds(msg.sim)

    def on_range(self, msg):
        if len(msg.ranges) != 1:
            return
        distance = msg.ranges[0]
        if np.isfinite(distance) and msg.range_min < distance < msg.range_max:
            with self.lock:
                self.ranges.append((seconds(msg.header.stamp), distance))
                self.counts["range"] += 1

    def on_image(self, msg):
        rows = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
        rgb = rows[:, : msg.width * 3].reshape(msg.height, msg.width, 3)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        with self.lock:
            if len(self.frames) == self.frames.maxlen:
                self.counts["queue_drops"] += 1
            self.frames.append((seconds(msg.header.stamp), gray, time.monotonic()))
            self.counts["images"] += 1

    def receive_attitude(self, sock, stop, log):
        writer = csv.writer(log)
        writer.writerow(
            [
                "boot_s",
                "mapped_sim_s",
                "qx",
                "qy",
                "qz",
                "qw",
                "wx_frd",
                "wy_frd",
                "wz_frd",
                "offset_s",
                "offset_spread_s",
            ]
        )
        while not stop.is_set():
            try:
                packet = json.loads(sock.recv(4096))
                boot = float(packet["boot_s"])
                q = np.asarray(packet["q_xyzw"], dtype=float)
                gyro = np.asarray(packet["gyro_frd"], dtype=float)
                if (
                    q.shape != (4,)
                    or not np.isfinite(q).all()
                    or np.linalg.norm(q) < 1e-8
                    or not np.isfinite(boot)
                    or gyro.shape != (3,)
                    or not np.isfinite(gyro).all()
                ):
                    raise ValueError("Invalid attitude")
            except socket.timeout:
                continue
            except (ValueError, KeyError, TypeError, OverflowError):
                self.counts["bad_packets"] += 1
                continue

            with self.lock:
                self.last_packet = time.monotonic()
                self.counts["attitude_packets"] += 1
                if self.clock is None:
                    continue
                if self.last_boot is not None and boot <= self.last_boot:
                    self.counts["out_of_order"] += 1
                    continue
                self.last_boot = boot
                # Gazebo and the controller have different clock origins. Estimate
                # their offset from local receipt times, never the Pi system clock.
                self.offsets.append(self.clock - boot)
                low, offset, high = np.percentile(self.offsets, [5, 50, 95])
                spread = float(high - low)
                mapped = boot + float(offset)
                if len(self.offsets) < 20 or spread > 0.03:
                    self.counts["clock_unstable"] += 1
                elif not self.attitudes or mapped > self.attitudes[-1][0]:
                    self.attitudes.append((mapped, q, float(offset), spread))
            writer.writerow([boot, mapped, *q, *gyro, offset, spread])
            log.flush()

    def next_frame(self, shift_ms):
        with self.lock:
            if not self.frames:
                return None
            timestamp, gray, arrival = self.frames[0]
            try:
                left, right, fraction = bracket(self.attitudes, timestamp + shift_ms / 1000)
                attitude = controller_rotation(slerp(left[1], right[1], fraction))
                lo, hi, weight = bracket(self.ranges, timestamp)
                distance = lo[1] * (1 - weight) + hi[1] * weight
                if self.last_packet is None or time.monotonic() - self.last_packet > 1:
                    raise ValueError("Stale controller")
            except ValueError:
                if time.monotonic() - arrival > 1:
                    self.frames.popleft()
                    self.counts["sync_drops"] += 1
                return None
            self.frames.popleft()
            return timestamp, gray, arrival, attitude, distance, right[2], right[3]

    def check_inputs(self, started):
        now = time.monotonic()
        if now - started > 45:
            missing = []
            if self.clock is None:
                missing.append("Gazebo clock")
            if not self.counts["images"]:
                missing.append("camera")
            if not self.counts["range"]:
                missing.append("downward range")
            if self.last_packet is None:
                missing.append("controller attitude")
            if missing:
                raise RuntimeError(
                    f"Missing {', '.join(missing)} after 45s. Check Gazebo and bridge.log"
                )
        if self.last_packet is not None and now - self.last_packet > 15:
            raise RuntimeError("Controller attitude stopped for 15s. Check bridge.log")


def relay_frame(frame, camera, shift_ms, pi, bridge, counts, writer):
    timestamp, gray, arrival, attitude, distance, offset, spread = frame
    height = float(distance * attitude[2, 2])
    seq = counts["pi_frames_sent"]
    dispatched = time.monotonic()
    send_frame(
        pi,
        gray,
        dict(
            seq=seq,
            sim_s=timestamp,
            height_m=height,
            slant_range_m=distance,
            body_flu_to_enu=attitude.tolist(),
            clock_offset_s=offset,
            offset_spread_s=spread,
            pc_frame_wait_ms=(dispatched - arrival) * 1000,
            attitude_query_shift_ms=shift_ms,
            camera=camera,
            return_flow=True,
            pi_manual_no_gps=True,
            pi_gps_fusion=False,
            pi_no_gps_hold=False,
        ),
    )
    counts["pi_frames_sent"] += 1
    reply = receive_reply(pi)
    returned = time.monotonic()
    age = returned - arrival
    if not isinstance(reply, dict):
        raise ValueError("Invalid Pi reply. Expected a JSON object")
    rejection = validate_reply(reply, seq, timestamp, age)
    if rejection is not None:
        counts["pi_return_rejected_" + rejection] += 1
        status = rejection
    else:
        # Keep the independent range channel available throughout pre-arm checks.
        suppress = height < 0.5 or attitude[2, 2] <= 0.5
        packet = dict(
            x=0.0 if suppress else reply["x"],
            y=0.0 if suppress else reply["y"],
            quality=0 if suppress else reply["quality"],
            dt=reply["dt"],
            boot_s=timestamp - offset,
            distance=height,
            range_m=distance,
            wall_s=arrival,
        )
        bridge.sendto(json.dumps(packet, allow_nan=False).encode(), FLOW_ADDRESS)
        counts["pi_return_forwarded"] += 1
        if suppress:
            counts["pi_return_flow_suppressed"] += 1
        status = "range_forwarded_flow_suppressed" if suppress else "forwarded"
    writer.writerow(
        [
            seq,
            timestamp,
            age * 1000,
            (returned - dispatched) * 1000,
            reply.get("quality"),
            reply.get("x"),
            reply.get("y"),
            status,
        ]
    )


def run(args, sensors, stop):
    from gz.msgs10.clock_pb2 import Clock
    from gz.msgs10.image_pb2 import Image
    from gz.msgs10.laserscan_pb2 import LaserScan
    from gz.transport13 import Node

    camera = json.loads(CAMERA_FILE.read_text(encoding="utf-8"))
    cv2.setNumThreads(2)
    with ExitStack() as stack:
        try:
            pi = stack.enter_context(
                socket.create_connection((args.export_pi, PI_PORT), timeout=10)
            )
        except OSError as exc:
            raise RuntimeError(
                f"Cannot connect to Pi at {args.export_pi}:{PI_PORT}. "
                f"Start the Pi receiver and check network access. {exc}"
            ) from exc
        pi.settimeout(2)
        bridge = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
        sock = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
        sock.bind(ATTITUDE_ADDRESS)
        sock.settimeout(0.2)
        controller_file = stack.enter_context(
            (args.output / "controller.csv").open("w", newline="")
        )
        replies = stack.enter_context((args.output / "pi_return.csv").open("w", newline=""))
        writer = csv.writer(replies)
        writer.writerow(
            [
                "seq",
                "sim_s",
                "age_from_pc_receipt_ms",
                "roundtrip_ms",
                "quality",
                "x_rad_s",
                "y_rad_s",
                "status",
            ]
        )
        thread = threading.Thread(
            target=sensors.receive_attitude, args=(sock, stop, controller_file), daemon=True
        )
        thread.start()
        stack.callback(thread.join, timeout=2)
        stack.callback(stop.set)
        node = Node()
        for kind, topic, callback in (
            (Clock, "/world/opticflow/clock", sensors.on_clock),
            (LaserScan, camera["flow_sensors"]["range_topic"], sensors.on_range),
            (Image, camera["raw_image_topic"], sensors.on_image),
        ):
            if not node.subscribe(kind, topic, callback):
                raise RuntimeError(f"Gazebo subscription failed for {topic}")
            stack.callback(node.unsubscribe, topic)
        print(
            f"LIVE: waiting for camera, range and controller attitude. Logs in {args.output}",
            flush=True,
        )
        started = time.monotonic()
        last_print = 0
        while not stop.is_set():
            sensors.check_inputs(started)
            frame = sensors.next_frame(args.attitude_shift_ms)
            if frame is not None:
                try:
                    relay_frame(
                        frame, camera, args.attitude_shift_ms, pi, bridge, sensors.counts, writer
                    )
                except (EOFError, OSError) as exc:
                    raise RuntimeError(
                        f"Pi connection interrupted. Check the Pi receiver and network. {exc}"
                    ) from exc
                replies.flush()
            now = time.monotonic()
            if now - last_print > 3:
                print("LIVE " + json.dumps(sensors.counts), flush=True)
                last_print = now
            stop.wait(0.005)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-pi", required=True, help="Pi receiver address on TCP port 14670")
    parser.add_argument(
        "--attitude-shift-ms",
        type=float,
        default=0.0,
        help="Shift the time used for attitude interpolation in milliseconds",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not np.isfinite(args.attitude_shift_ms) or abs(args.attitude_shift_ms) > 20:
        parser.error("attitude shift must be finite and within +/-20 ms")
    args.output.mkdir(parents=True, exist_ok=True)
    sensors = Sensors()
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    error = None
    try:
        run(args, sensors, stop)
    except KeyboardInterrupt:
        stop.set()
    except Exception as exc:
        error = str(exc)
        raise
    finally:
        result = dict(
            counts=dict(sensors.counts),
            error=error,
            export_pi=args.export_pi,
            attitude_query_shift_ms=args.attitude_shift_ms,
            control="Manual ALT_HOLD/LOITER with GPS disabled before startup",
            flow_output="Rotation-compensated angular rates from the Pi to the local MAVLink bridge",
            clock="Approximate alignment using the rolling median of Gazebo time minus controller boot time",
        )
        (args.output / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
