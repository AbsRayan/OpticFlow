"""Check the actual LK pipeline and controller flow conventions."""

import unittest

import cv2
import numpy as np

from opticflow.flow_geometry import BODY_FROM_CAMERA
from opticflow.raw_flow import RawFlow


class RawFlowTests(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(fx_px=528.0, fy_px=528.0, cx_px=319.5, cy_px=239.5)
        rng = np.random.default_rng(73)
        self.image = cv2.GaussianBlur(rng.integers(0, 256, (480, 640), dtype=np.uint8), (3, 3), 0)

    def test_translation_axes_and_units(self):
        # Camera right/down: FC rightward motion gives negative X flow;
        # FC forward motion gives positive Y flow. Rates are radians/second.
        flow = RawFlow(self.cfg)
        self.assertEqual(flow.update(self.image, 0, 5)["quality"], 0)
        moved = cv2.warpAffine(self.image, np.float32([[1, 0, -2], [0, 1, 3]]), (640, 480))
        result = flow.update(moved, 1 / 30, 5)
        self.assertGreater(result["quality"], 150)
        np.testing.assert_allclose(
            [result["x"], result["y"]], np.array([-2, 3]) * 30 / 528, rtol=0.12
        )

    def test_rotation_is_retained(self):
        # Pure positive body roll: camera rotation about negative camera Y.
        # The image moves right even with zero translation.
        k = np.array([[528.0, 0, 319.5], [0, 528.0, 239.5], [0, 0, 1.0]])
        a = 0.004
        c = np.cos(a)
        s = np.sin(a)
        rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        moved = cv2.warpPerspective(self.image, k @ rotation @ np.linalg.inv(k), (640, 480))
        flow = RawFlow(self.cfg)
        flow.update(self.image, 0, 5)
        result = flow.update(moved, 1 / 30, 5)
        self.assertGreater(result["quality"], 150)
        self.assertAlmostEqual(result["x"], a * 30, delta=0.01)

    def test_gap_and_missing_texture(self):
        flow = RawFlow(self.cfg)
        flow.update(self.image, 0, 5)
        self.assertEqual(flow.update(self.image, 1, 5)["quality"], 0)
        blank = np.zeros_like(self.image)
        flow = RawFlow(self.cfg)
        flow.update(blank, 0, 5)
        self.assertEqual(flow.update(blank, 1 / 30, 5)["quality"], 0)

    def test_compensation_removes_rotation_but_keeps_translation(self):
        k = np.array([[528.0, 0, 319.5], [0, 528.0, 239.5], [0, 0, 1.0]])
        for axis in ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]):
            rot, _ = cv2.Rodrigues(np.array(axis) * 0.006)
            r1 = BODY_FROM_CAMERA @ rot.T @ BODY_FROM_CAMERA.T
            for translation in (0.0, 2.0):
                shift = np.array([[1.0, 0.0, translation], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
                moved = cv2.warpPerspective(
                    self.image, shift @ k @ rot @ np.linalg.inv(k), (640, 480)
                )
                flow = RawFlow(self.cfg)
                flow.update(self.image, 0, 5, np.eye(3))
                result = flow.update(moved, 1 / 30, 5, r1)
                self.assertGreater(result["quality"], 150)
                self.assertAlmostEqual(result["x"], translation * 30 / 528, delta=0.012)
                self.assertAlmostEqual(result["y"], 0, delta=0.012)


if __name__ == "__main__":
    unittest.main()
