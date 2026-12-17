"""Validate the original intended case: translation, no rotations, keyframe resets."""

import unittest

import cv2
import numpy as np

from opticflow import opticflow_pi5_height_only as pi5


class OriginalTranslationTest(unittest.TestCase):
    def test_translation_across_multiple_keyframes(self):
        cv2.setRNGSeed(42)
        old = (pi5.CX, pi5.CY, pi5.FOCAL_PX)
        pi5.CX, pi5.CY, pi5.FOCAL_PX = 319.5, 239.5, 527.8379324754401
        try:
            rng = np.random.default_rng(7)
            image = cv2.GaussianBlur(rng.integers(0, 256, (480, 640), dtype=np.uint8), (3, 3), 0)
            odo = pi5.KeyframeOdometry(image, 500.0)
            commits = 0
            for i in range(1, 31):
                frame = cv2.warpAffine(image, np.float32([[1, 0, 2 * i], [0, 1, i]]), (640, 480))
                shift, *_ = odo.update(frame, 500.0)
                self.assertIsNotNone(shift)
                commits += int(odo.key_gray is frame)
                np.testing.assert_allclose(
                    [odo.x, odo.y], -np.array([2 * i, i]) * 500 / pi5.FOCAL_PX, atol=0.15
                )
            self.assertGreater(commits, 2)
        finally:
            pi5.CX, pi5.CY, pi5.FOCAL_PX = old


if __name__ == "__main__":
    unittest.main()
