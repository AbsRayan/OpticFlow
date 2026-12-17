"""Offline MAVLink2 extension round trip; does not connect to SITL."""

import os

os.environ["MAVLINK20"] = "1"
import unittest

from pymavlink import mavutil


class WireTests(unittest.TestCase):
    def test_downward_range_wire_format(self):
        sender = mavutil.mavlink.MAVLink(None, srcSystem=254, srcComponent=191)
        message = sender.distance_sensor_encode(1000, 10, 2000, 503, 0, 17, 25, 255)
        decoded = mavutil.mavlink.MAVLink(None).parse_char(message.pack(sender))
        self.assertEqual(decoded.current_distance, 503)
        self.assertEqual(decoded.min_distance, 10)
        self.assertEqual(decoded.max_distance, 2000)
        self.assertEqual(decoded.orientation, 25)
        self.assertEqual(decoded.id, 17)

    def test_rates_survive_wire_format(self):
        sender = mavutil.mavlink.MAVLink(None, srcSystem=254, srcComponent=191)
        message = sender.optical_flow_encode(
            1000000, 0, 0, 0, 0.0, 0.0, 220, 5.0, flow_rate_x=-0.12, flow_rate_y=0.18
        )
        wire = message.pack(sender)
        self.assertEqual(wire[0], 0xFD)
        decoded = mavutil.mavlink.MAVLink(None).parse_char(wire)
        self.assertAlmostEqual(decoded.flow_rate_x, -0.12, places=6)
        self.assertAlmostEqual(decoded.flow_rate_y, 0.18, places=6)
        self.assertEqual(decoded.quality, 220)


if __name__ == "__main__":
    unittest.main()
