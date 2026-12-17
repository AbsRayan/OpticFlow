"""Independent projected-point checks for geometry signs and rotation removal."""

import unittest

import numpy as np

from opticflow.flow_geometry import (
    BODY_FROM_CAMERA,
    CAMERA_OFFSET,
    rotation,
    visual_velocity,
)


class GeometryTests(unittest.TestCase):
    def check_motion(self, delta, rotvec):
        k = np.array([[528.0, 0, 319.5], [0, 528.0, 239.5], [0, 0, 1]])
        a = np.linalg.norm(rotvec)
        q = np.r_[np.asarray(rotvec) * np.sin(a / 2) / a, np.cos(a / 2)] if a else [0, 0, 0, 1]
        r0 = np.eye(3)
        r1 = rotation(q)
        origin0 = np.array([0.0, 0.0, 5.0])
        origin1 = origin0 + delta
        cam0 = origin0 + r0 @ CAMERA_OFFSET
        cam1 = origin1 + r1 @ CAMERA_OFFSET
        xx, yy = np.meshgrid(np.linspace(-1, 1, 8), np.linspace(-1, 1, 6))
        ground = np.column_stack((xx.ravel(), yy.ravel(), np.zeros(xx.size)))

        def project(cam, r):
            points = (ground - cam) @ (r @ BODY_FROM_CAMERA)
            image = points @ k.T
            return image[:, :2] / image[:, 2, None]

        got = visual_velocity(
            project(cam0, r0), project(cam1, r1), r0, r1, cam0[2], cam1[2], 0.04, k
        )
        np.testing.assert_allclose(got, np.asarray(delta) / 0.04, atol=1e-10)

    def test_translation(self):
        self.check_motion([0.02, -0.01, 0], [0, 0, 0])

    def test_pure_rotation(self):
        self.check_motion([0, 0, 0], [0.03, -0.02, 0.04])

    def test_translation_rotation_climb(self):
        self.check_motion([0.02, -0.01, 0.015], [0.03, -0.02, 0.04])


if __name__ == "__main__":
    unittest.main()
