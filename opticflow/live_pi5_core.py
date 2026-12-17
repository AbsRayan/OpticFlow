"""Hardware-independent streaming core, original Pi5 tracking + external attitude.
All timestamps supplied by adapters must already share a time domain.
"""

import numpy as np

from . import opticflow_pi5_height_only as pi5
from .flow_geometry import CAMERA_OFFSET, ground_vectors, rotation


def controller_rotation(q_xyzw):
    """MAVLink body FRD -> NED quaternion becomes body FLU -> world ENU."""
    enu_from_ned = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    frd_from_flu = np.diag([1.0, -1.0, -1.0])
    return enu_from_ned @ rotation(q_xyzw) @ frd_from_flu


class LiveOdometry:
    def __init__(self, cfg):
        pi5.FOCAL_PX = cfg["fx_px"]
        pi5.CX = cfg["cx_px"]
        pi5.CY = cfg["cy_px"]
        if cfg["fx_px"] != cfg["fy_px"]:
            raise ValueError("Pi5 algorithm requires fx=fy")
        self.k = np.array(
            [[cfg["fx_px"], 0, cfg["cx_px"]], [0, cfg["fy_px"], cfg["cy_px"]], [0, 0, 1.0]]
        )
        self.odo = None
        self.position = np.zeros(3)
        self.key_position = np.zeros(3)
        self.previous_t = None
        self.previous_valid = False
        self.commits = 0

    def update(self, gray, t, r, h):
        if not np.isfinite(r).all() or not np.isfinite(h) or h <= 0:
            raise ValueError("Invalid attitude/height")
        if self.previous_t is not None and t <= self.previous_t:
            raise ValueError("Non-increasing frame time")
        if self.odo is None:
            self.odo = pi5.KeyframeOdometry(gray, h * 100)
            self.key_r = r
            self.key_h = h
            self.previous_t = t
            yaw = np.arctan2(r[1, 0], r[0, 0])
            c, s = np.cos(yaw), np.sin(yaw)
            self.basis = np.array([[c, s, 0], [s, -c, 0], [0, 0, 1.0]])
            return None
        dt = t - self.previous_t
        before = self.position.copy()
        shift, p0, p1, good = self.odo.update(gray, h * 100)
        valid = shift is not None and good is not None and good.sum() >= pi5.MIN_GOOD_POINTS
        if valid:
            a = p0.reshape(-1, 2)[good]
            b = p1.reshape(-1, 2)[good]
            delta = np.median(
                ground_vectors(a, self.key_r, self.key_h, self.k) - ground_vectors(b, r, h, self.k),
                axis=0,
            )
            self.position = self.key_position + delta - (r - self.key_r) @ CAMERA_OFFSET
        if self.odo.key_gray is gray:
            self.commits += 1
            self.key_position = self.position.copy()
            self.key_r = r
            self.key_h = h
        velocity = (
            self.basis @ (self.position - before) / dt
            if valid and self.previous_valid and dt <= 0.2
            else np.full(3, np.nan)
        )
        self.previous_t = t
        self.previous_valid = valid
        return {
            "valid": valid,
            "points": int(good.sum()) if good is not None else 0,
            "position": self.basis @ self.position,
            "velocity": velocity,
            "commits": self.commits,
        }
