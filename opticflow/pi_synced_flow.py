"""Run the optical-flow receiver on the Pi. The PC owns the MAVLink connection."""

import argparse
import csv
import json
import socket
import time
from pathlib import Path

import cv2
import numpy as np

from .live_pi5_core import LiveOdometry
from .pi_frame_wire import receive_frame, send_reply
from .raw_flow import RawFlow


class FlowSession:
    """One camera, one clock domain and one stream of consecutive image pairs."""

    def __init__(self, camera):
        self.camera = camera
        self.last_time = None
        self.odometry = LiveOdometry(camera)
        self.flow = RawFlow(camera)

    def process(self, gray, meta):
        if (
            meta.get("return_flow") is not True
            or meta.get("pi_manual_no_gps") is not True
            or meta.get("pi_gps_fusion")
            or meta.get("pi_no_gps_hold")
        ):
            raise ValueError("Expected the manual LOITER profile with GPS disabled")
        if meta["camera"] != self.camera:
            raise ValueError("Camera calibration changed during the session")
        t = float(meta["sim_s"])
        height = float(meta["height_m"])
        attitude = np.asarray(meta["body_flu_to_enu"], dtype=float)
        if (
            not np.isfinite([t, height]).all()
            or height <= 0
            or attitude.shape != (3, 3)
            or not np.isfinite(attitude).all()
        ):
            raise ValueError("Invalid sensor metadata")
        if self.last_time is not None and t <= self.last_time:
            raise ValueError("Non-increasing simulation timestamp")
        self.last_time = t
        start = time.monotonic()
        result = self.flow.update(gray, t, height, attitude)
        # Metric odometry is a separate output. The controller receives angular flow.
        odom = None
        if height >= 4 and attitude[2, 2] > 0.5:
            odom = self.odometry.update(gray, t, attitude, height)
        reply = dict(
            seq=meta["seq"],
            sim_s=t,
            x=result["x"],
            y=result["y"],
            quality=result["quality"],
            dt=result["dt"],
            processing_ms=(time.monotonic() - start) * 1000,
        )
        return reply, odom


def process_stream(connection, output):
    connection.settimeout(15)
    session = None
    count = valid = 0
    last_print = time.monotonic()
    with (output / "flow.csv").open("w", newline="") as log:
        writer = csv.writer(log)
        writer.writerow(
            [
                "sim_s",
                "height_m",
                "quality",
                "x_rad_s",
                "y_rad_s",
                "vx_m_s",
                "vy_m_s",
                "processing_ms",
            ]
        )
        while True:
            try:
                gray, meta = receive_frame(connection)
            except EOFError:
                if not count:
                    raise
                print(f"Sender disconnected after {count} frames", flush=True)
                return
            if session is None:
                session = FlowSession(meta["camera"])
                (output / "camera.json").write_text(json.dumps(session.camera, indent=2))
            reply, odom = session.process(gray, meta)
            send_reply(connection, reply)
            count += 1
            valid += int(reply["quality"] > 0)
            velocity = odom["velocity"][:2] if odom and odom["valid"] else [None, None]
            writer.writerow(
                [
                    reply["sim_s"],
                    meta["height_m"],
                    reply["quality"],
                    reply["x"],
                    reply["y"],
                    *velocity,
                    reply["processing_ms"],
                ]
            )
            if time.monotonic() - last_print >= 2:
                log.flush()
                last_print = time.monotonic()
                print(
                    f"frames={count} valid_flow={valid} height={meta['height_m']:.2f}m "
                    f"processing_ms={reply['processing_ms']:.1f}",
                    flush=True,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind", default="0.0.0.0", help="Local IPv4 interface on a trusted LAN")
    parser.add_argument("--output", type=Path, help="New directory for the session")
    args = parser.parse_args()
    output = args.output or Path.home() / "opticflow-runs" / time.strftime("%Y%m%d-%H%M%S")
    cv2.setNumThreads(2)
    try:
        with socket.socket() as server:
            server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server.bind((args.bind, 14670))
            server.listen(1)
            print(f"Waiting for PC on TCP {args.bind}:14670", flush=True)
            connection, address = server.accept()
            with connection:
                output.mkdir(parents=True, exist_ok=False)
                print(f"Connected to {address[0]}. Logs in {output}", flush=True)
                process_stream(connection, output)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
