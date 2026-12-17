"""Contracts between the camera, Pi receiver and local SITL profile."""

import json
import unittest
from pathlib import Path

import cv2
import numpy as np

from demo.fc_attitude_bridge import REQUIRED_PARAMS, valid_flow
from demo.live_pi5 import CAMERA_FILE
from opticflow.pi_frame_wire import validate_reply
from opticflow.pi_synced_flow import FlowSession


class DemoTests(unittest.TestCase):
    def setUp(self):
        camera = json.loads(CAMERA_FILE.read_text(encoding="utf-8"))
        self.session = FlowSession(camera)
        self.metadata = dict(
            camera=camera,
            seq=0,
            sim_s=1.0,
            height_m=1.8,
            return_flow=True,
            pi_manual_no_gps=True,
            body_flu_to_enu=np.eye(3).tolist(),
        )

    def test_controller_profile_matches_bridge(self):
        profile = Path(__file__).resolve().parents[1] / "demo" / "opticflow.parm"
        values = {}
        for line in profile.read_text(encoding="utf-8").splitlines():
            if line and not line.startswith("#"):
                key, value = line.split()
                self.assertNotIn(key, values)
                values[key] = float(value)
        for key, expected in REQUIRED_PARAMS.items():
            self.assertAlmostEqual(values[key], expected, msg=key)

    def test_compensated_reply_from_translated_frame(self):
        rng = np.random.default_rng(42)
        image = rng.integers(0, 256, (480, 640), dtype=np.uint8)
        shifted = cv2.warpAffine(image, np.float32([[1, 0, 2], [0, 1, 0]]), (640, 480))
        first, _ = self.session.process(image, self.metadata)
        self.assertEqual(first["quality"], 0)
        t = 1.0 + 1 / 30
        second, _ = self.session.process(shifted, dict(self.metadata, sim_s=t, seq=1))
        self.assertIsNone(validate_reply(second, 1, t, 0.05))
        self.assertGreater(second["quality"], 0)
        self.assertAlmostEqual(second["x"], 2 * 30 / self.metadata["camera"]["fx_px"], delta=0.01)
        self.assertAlmostEqual(second["y"], 0, delta=0.01)

    def test_wrong_profile_and_repeated_time_are_rejected(self):
        frame = np.zeros((480, 640), dtype=np.uint8)
        for flag in (
            dict(pi_manual_no_gps=False),
            dict(pi_gps_fusion=True),
            dict(return_flow=False),
        ):
            with self.assertRaises(ValueError):
                self.session.process(frame, dict(self.metadata, **flag))
        self.session.process(frame, self.metadata)
        with self.assertRaises(ValueError):
            self.session.process(frame, self.metadata)

    def test_invalid_or_stale_flow_does_not_reach_mavlink(self):
        flow = dict(wall_s=10.0, boot_s=2.0, x=0.1, y=0.0, quality=220, distance=1.8)
        self.assertTrue(valid_flow(flow, 10.1, 1.9))
        self.assertFalse(valid_flow(flow, 10.31, 1.9))
        self.assertFalse(valid_flow(flow, 10.1, 2.0))
        self.assertFalse(valid_flow(dict(flow, y=float("nan")), 10.1, 1.9))
