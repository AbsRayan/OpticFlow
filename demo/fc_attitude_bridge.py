"""MAVLink bridge for the local ArduCopter SITL demo with GPS disabled.

Forward controller attitude to the frame sender. Return compensated flow
and independent Gazebo range measurements to the controller. The pilot
arms, takes off and selects LOITER. Only the timer can request LAND.
"""

import argparse
import csv
import json
import math
import os
import signal
import socket
import time
from contextlib import closing
from pathlib import Path

from demo.loiter_timer import LoiterTimer
from demo.range_forwarder import valid_sample

# OPTICAL_FLOW.flow_rate_x and flow_rate_y are MAVLink 2 extension fields.
os.environ["MAVLINK20"] = "1"
from pymavlink import mavutil

CONTROLLER = "tcp:127.0.0.1:5762"
ATTITUDE = ("127.0.0.1", 14661)
FLOW = ("127.0.0.1", 14662)
RANGE = ("127.0.0.1", 14663)

# Reject other SITL profiles before sending measurements or mode requests.
REQUIRED_PARAMS = {
    "FLOW_TYPE": 5,
    "FLOW_OPTIONS": 1,
    "FLOW_ORIENT_YAW": 0,
    "FLOW_FXSCALER": 0,
    "FLOW_FYSCALER": 0,
    "EK3_FLOW_USE": 1,
    "EK3_SRC_OPTIONS": 0,
    "EK3_SRC1_POSXY": 0,
    "EK3_SRC1_VELXY": 5,
    "EK3_SRC1_POSZ": 1,
    "EK3_SRC1_VELZ": 0,
    "EK3_SRC1_YAW": 1,
    "EK3_SRC2_VELXY": 0,
    "EK3_SRC3_VELXY": 0,
    "EK3_RNG_USE_HGT": -1,
    "RNGFND1_TYPE": 10,
    "RNGFND1_ORIENT": 25,
    "RNGFND1_MIN": 0.1,
    "RNGFND1_MAX": 20,
    "RNGFND1_ADDR": 17,
    "GPS1_TYPE": 0,
    "GPS2_TYPE": 0,
    "SIM_GPS1_ENABLE": 0,
    "SIM_GPS2_ENABLE": 0,
    "PLND_ENABLED": 0,
}


def from_controller(link, msg):
    return (
        msg is not None
        and msg.get_srcSystem() == link.target_system
        and msg.get_srcComponent() == link.target_component
    )


def read_parameter(link, name):
    for _ in range(3):
        link.mav.param_request_read_send(
            link.target_system, link.target_component, name.encode(), -1
        )
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            msg = link.recv_match(type="PARAM_VALUE", blocking=True, timeout=0.2)
            if from_controller(link, msg) and msg.param_id == name:
                return msg.param_value
    return None


def verify_profile(link):
    heartbeat = link.wait_heartbeat(timeout=20)
    if heartbeat is None:
        raise RuntimeError(f"No heartbeat on {CONTROLLER}")
    if heartbeat.autopilot == mavutil.mavlink.MAV_AUTOPILOT_INVALID:
        raise RuntimeError("Heartbeat is not from an autopilot")
    link.target_system = heartbeat.get_srcSystem()
    link.target_component = heartbeat.get_srcComponent()
    print(
        f"Controller address: system={link.target_system}, component={link.target_component}",
        flush=True,
    )
    for name, expected in REQUIRED_PARAMS.items():
        value = read_parameter(link, name)
        if value is None or not math.isfinite(value) or abs(value - expected) > 0.01:
            raise RuntimeError(
                f"Incorrect SITL profile: {name} should be {expected}, got {value}. "
                "Restart SITL with the no-GPS demo parameters."
            )
    return heartbeat


def request_interval(link, message_id, interval_us):
    link.mav.command_long_send(
        link.target_system,
        link.target_component,
        mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL,
        0,
        message_id,
        interval_us,
        0,
        0,
        0,
        0,
        0,
    )


def request_attitude(link, rate):
    for interval in [4000, 10000] if rate == 250 else [10000]:
        request_interval(link, mavutil.mavlink.MAVLINK_MSG_ID_ATTITUDE_QUATERNION, interval)
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            ack = link.recv_match(type="COMMAND_ACK", blocking=True, timeout=0.2)
            if (
                not from_controller(link, ack)
                or ack.command != mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL
            ):
                continue
            if ack.result == mavutil.mavlink.MAV_RESULT_ACCEPTED:
                print(f"ATTITUDE: accepted request {1_000_000 / interval:g} Hz", flush=True)
                return
            print(
                f"ATTITUDE: request {1_000_000 / interval:g} Hz rejected, result={ack.result}",
                flush=True,
            )
            break
    raise RuntimeError("Controller did not accept an attitude stream request")


def packets(sock, limit):
    """Drain a bounded batch so neither sensor can starve controller telemetry."""
    for _ in range(limit):
        try:
            packet = json.loads(sock.recv(4096))
        except BlockingIOError:
            return
        except ValueError:
            continue
        if isinstance(packet, dict):
            yield packet


def valid_flow(packet, now, last_boot_s):
    try:
        fields = ("wall_s", "boot_s", "x", "y", "distance", "quality")
        return (
            all(math.isfinite(packet[k]) for k in fields)
            and 0 <= now - packet["wall_s"] <= 0.3
            and last_boot_s < packet["boot_s"] < 2**64 / 1e6
            and 0 <= packet["quality"] <= 255
        )
    except (KeyError, TypeError, OverflowError):
        return False


class Bridge:
    def __init__(self, link, timer, feedback, range_writer):
        self.link = link
        self.timer = timer
        self.feedback = feedback
        self.range_writer = range_writer
        self.controller_boot_ms = None
        self.last_range_sim = -math.inf
        self.last_flow_time = -1.0
        self.sent = self.echoes = 0
        self.range_sent = self.range_echoes = 0
        self.received = 0
        self.last_att = time.monotonic()
        self.status_messages = []
        self.running = True

    def stop(self, *_):
        self.running = False

    def send_range(self, sample):
        now = time.monotonic()
        if self.controller_boot_ms is None or not valid_sample(sample, now, self.last_range_sim):
            return
        self.last_range_sim = float(sample["sim_s"])
        distance_cm = round(float(sample["range_m"]) * 100)
        # Timestamp from the latest FC attitude. Preserve slant range, in cm.
        self.link.mav.distance_sensor_send(
            self.controller_boot_ms, 10, 2000, distance_cm, 0, 17, 25, 255
        )
        self.range_sent += 1
        self.range_writer.writerow(["sent", now, self.controller_boot_ms, distance_cm, 17, 25])

    def send_flow(self, flow):
        if not valid_flow(flow, time.monotonic(), self.last_flow_time):
            return
        self.last_flow_time = flow["boot_s"]
        self.link.mav.optical_flow_send(
            max(0, int(flow["boot_s"] * 1e6)),
            0,
            0,
            0,
            0.0,
            0.0,
            int(flow["quality"]),
            float(flow["distance"]),
            flow_rate_x=flow["x"],
            flow_rate_y=flow["y"],
        )
        self.sent += 1

    def receive(self, msg, now, attitude_socket):
        self.timer.receive(msg, now)
        kind = msg.get_type()
        if kind == "ATTITUDE_QUATERNION":
            self.controller_boot_ms = int(msg.time_boot_ms)
            packet = {
                "boot_s": msg.time_boot_ms / 1000,
                "q_xyzw": [msg.q2, msg.q3, msg.q4, msg.q1],
                "gyro_frd": [msg.rollspeed, msg.pitchspeed, msg.yawspeed],
            }
            attitude_socket.sendto(json.dumps(packet).encode(), ATTITUDE)
            self.received += 1
            self.last_att = now
        elif kind == "COMMAND_ACK" and msg.command == mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL:
            print("Telemetry request ACK:", msg.result, flush=True)
        elif kind == "STATUSTEXT":
            self.status_messages.append({"wall_s": now, "severity": msg.severity, "text": msg.text})
            print("AP:", msg.text, flush=True)
        elif kind == "DISTANCE_SENSOR" and msg.orientation == 25:
            self.range_echoes += 1
            self.range_writer.writerow(
                ["received", now, msg.time_boot_ms, msg.current_distance, msg.id, msg.orientation]
            )
            if self.range_echoes % 50 == 0:
                print(
                    f"RANGE: sent={self.range_sent}, controller feedback={self.range_echoes}, "
                    f"distance={msg.current_distance / 100:.2f}m",
                    flush=True,
                )
        elif kind == "OPTICAL_FLOW":
            self.feedback.writerow(
                [now, msg.time_usec, msg.flow_rate_x, msg.flow_rate_y, msg.quality]
            )
            self.echoes += 1
            if self.echoes % 100 == 0:
                print(
                    f"FLOW: sent={self.sent}, controller feedback={self.echoes}, quality={msg.quality}",
                    flush=True,
                )

    def run(self, attitude_socket, flow_socket, range_socket):
        last_beat = 0
        while self.running:
            now = time.monotonic()
            if now - last_beat > 1:
                self.link.mav.heartbeat_send(
                    mavutil.mavlink.MAV_TYPE_GCS, mavutil.mavlink.MAV_AUTOPILOT_INVALID, 0, 0, 0
                )
                last_beat = now
            msg = self.link.recv_match(blocking=True, timeout=0.2)
            for sample in packets(range_socket, 16):
                self.send_range(sample)
            for flow in packets(flow_socket, 8):
                self.send_flow(flow)
            if from_controller(self.link, msg):
                self.receive(msg, now, attitude_socket)
            self.timer.tick(now)
            if now - self.last_att > 15:
                raise RuntimeError(
                    "No controller attitude for 15 seconds. Check SERIAL1_PROTOCOL and message support."
                )

    def save_summary(self, output):
        reports = {
            "flow_transport.json": dict(
                sent=self.sent,
                controller_feedback=self.echoes,
                fusion="Flow-only source 1, GPS disabled before startup, manual ALT_HOLD/LOITER",
            ),
            "range_transport.json": dict(
                sent=self.range_sent,
                controller_feedback=self.range_echoes,
                independent_of_pi=True,
                units="cm on MAVLink, slant range",
            ),
            "controller_status.json": self.status_messages,
            "loiter_timer.json": dict(
                stage=self.timer.stage,
                target_sim_s=self.timer.seconds,
                min_wall_s=self.timer.min_wall_seconds,
                events=self.timer.events,
            ),
        }
        for name, data in reports.items():
            (output / name).write_text(json.dumps(data, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--attitude-rate-hz",
        type=int,
        choices=[100, 250],
        default=250,
        help="Request 250 Hz with fallback to 100 Hz, or request 100 Hz directly",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--loiter-seconds", type=float, default=60)
    parser.add_argument("--loiter-min-wall-seconds", type=float, default=0)
    args = parser.parse_args()
    if not 1 <= args.loiter_seconds <= 1800 or not 0 <= args.loiter_min_wall_seconds <= 1800:
        parser.error("Invalid LOITER duration")

    args.output.mkdir(parents=True, exist_ok=True)
    with closing(
        mavutil.mavlink_connection(CONTROLLER, source_system=254, source_component=191, retries=3)
    ) as link:
        heartbeat = verify_profile(link)
        timer = LoiterTimer(link, args.loiter_seconds, args.loiter_min_wall_seconds)
        timer.receive(heartbeat)
        with (
            socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as attitude_socket,
            socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as flow_socket,
            socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as range_socket,
            (args.output / "flow_received.csv").open("w", newline="", buffering=1) as feedback_file,
            (args.output / "range_transport.csv").open("w", newline="", buffering=1) as range_file,
        ):
            flow_socket.bind(FLOW)
            flow_socket.setblocking(False)
            range_socket.bind(RANGE)
            range_socket.setblocking(False)
            feedback = csv.writer(feedback_file)
            feedback.writerow(
                ["receipt_wall_s", "fc_time_field", "flow_x_rad_s", "flow_y_rad_s", "quality"]
            )
            range_writer = csv.writer(range_file)
            range_writer.writerow(
                ["direction", "wall_s", "boot_ms", "distance_cm", "sensor_id", "orientation"]
            )

            print(
                f"MANUAL NO GPS: profile verified. LOITER timer: {timer.seconds:g}s simulation, "
                f"minimum {timer.min_wall_seconds:g}s wall time, automatic LAND",
                flush=True,
            )
            request_attitude(link, args.attitude_rate_hz)
            request_interval(link, mavutil.mavlink.MAVLINK_MSG_ID_OPTICAL_FLOW, 33333)
            request_interval(link, mavutil.mavlink.MAVLINK_MSG_ID_DISTANCE_SENSOR, 100000)
            request_interval(link, mavutil.mavlink.MAVLINK_MSG_ID_GLOBAL_POSITION_INT, 200000)
            bridge = Bridge(link, timer, feedback, range_writer)
            signal.signal(signal.SIGTERM, bridge.stop)
            print(
                "Connected: attitude request accepted, independent Gazebo range relay enabled",
                flush=True,
            )
            try:
                bridge.run(attitude_socket, flow_socket, range_socket)
            except KeyboardInterrupt:
                pass
            finally:
                print("Controller attitude packets:", bridge.received, flush=True)
                bridge.save_summary(args.output)


if __name__ == "__main__":
    main()
