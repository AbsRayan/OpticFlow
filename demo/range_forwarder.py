"""Independent Gazebo range -> local bridge relay. No images or Pi connection."""

import json
import math
import signal
import socket
import time


def valid_sample(packet, now, last_sim):
    try:
        t, distance, arrival = (float(packet[k]) for k in ("sim_s", "range_m", "wall_s"))
        return (
            all(math.isfinite(v) for v in (t, distance, arrival))
            and t > last_sim
            and 0.1 < distance < 20
            and 0 <= now - arrival <= 0.3
        )
    except (KeyError, TypeError, ValueError):
        return False


def main():
    from gz.msgs10.laserscan_pb2 import LaserScan
    from gz.transport13 import Node

    running = True

    def stop(*_):
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    node = Node()

    def receive(m):
        if len(m.ranges) != 1:
            return
        distance = m.ranges[0]
        if not math.isfinite(distance) or not m.range_min < distance < m.range_max:
            return
        packet = dict(
            sim_s=m.header.stamp.sec + m.header.stamp.nsec * 1e-9,
            range_m=distance,
            wall_s=time.monotonic(),
        )
        sock.sendto(json.dumps(packet).encode(), ("127.0.0.1", 14663))

    if not node.subscribe(LaserScan, "/opticflow/range", receive):
        raise RuntimeError("Range subscription failed")
    print("Independent range relay active on localhost:14663", flush=True)
    try:
        while running:
            time.sleep(0.1)
    finally:
        node.unsubscribe("/opticflow/range")
        sock.close()


if __name__ == "__main__":
    main()
