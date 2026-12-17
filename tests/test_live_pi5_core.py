import unittest

import cv2
import numpy as np

from opticflow.live_pi5_core import LiveOdometry, controller_rotation


class LiveTests(unittest.TestCase):
    def test_mavlink_axes(self):
        r = controller_rotation([0, 0, 0, 1])
        np.testing.assert_allclose(r @ np.array([1, 0, 0]), [0, 1, 0])
        np.testing.assert_allclose(r @ np.array([0, 1, 0]), [-1, 0, 0])
        np.testing.assert_allclose(r @ np.array([0, 0, 1]), [0, 0, 1])

    def test_original_tracker_stream(self):
        cfg = dict(fx_px=528.0, fy_px=528.0, cx_px=319.5, cy_px=239.5)
        core = LiveOdometry(cfg)
        cv2.setRNGSeed(42)
        rng = np.random.default_rng(7)
        img = cv2.GaussianBlur(rng.integers(0, 256, (480, 640), dtype=np.uint8), (3, 3), 0)
        self.assertIsNone(core.update(img, 0.0, np.eye(3), 5))
        for i in range(1, 25):
            frame = cv2.warpAffine(img, np.float32([[1, 0, 2 * i], [0, 1, i]]), (640, 480))
            got = core.update(frame, i / 30, np.eye(3), 5)
            self.assertTrue(got["valid"])
            np.testing.assert_allclose(
                got["position"][:2], np.array([i, -2 * i]) * 5 / 528, atol=0.003
            )
        self.assertGreater(core.commits, 2)
        with self.assertRaises(ValueError):
            core.update(img, 0.1, np.eye(3), 5)


if __name__ == "__main__":
    unittest.main()
