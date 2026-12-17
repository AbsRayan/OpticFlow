"""Frame-to-frame angular flow in rad/s, with optional camera rotation compensation."""

import numpy as np

from . import opticflow_pi5_height_only as pi5
from .flow_geometry import BODY_FROM_CAMERA


class RawFlow:
    def __init__(self, cfg):
        self.cfg = cfg
        self.previous = None
        self.time = None
        self.attitude = None

    def update(self, gray, t, height_m, attitude=None):
        old, old_t, old_r = self.previous, self.time, self.attitude
        self.previous = gray
        self.time = t
        self.attitude = attitude
        result = {"x": 0.0, "y": 0.0, "quality": 0, "dt": 0.0}
        if old is None:
            return result
        dt = t - old_t
        result["dt"] = dt
        if not 0.001 <= dt <= 0.2:
            return result
        pts = pi5.get_dynamic_features(old, height_m * 100, pi5.MIN_GOOD_POINTS)
        if pts is None or len(pts) < pi5.MIN_GOOD_POINTS:
            return result
        shift, p1, good = pi5.measure_shift(old, gray, pts)
        if shift is None or good is None or good.sum() < pi5.MIN_GOOD_POINTS:
            return result
        a = pts.reshape(-1, 2)[good]
        b = p1.reshape(-1, 2)[good]
        center = np.array([self.cfg["cx_px"], self.cfg["cy_px"]])
        f = np.array([self.cfg["fx_px"], self.cfg["fy_px"]])
        angle0 = np.arctan((a - center) / f)
        angle1 = np.arctan((b - center) / f)
        raw_rate = np.median(angle1 - angle0, axis=0) / dt
        if attitude is not None:
            if old_r is None:
                return result
            # Predict where each old ray lands under rotation alone. Subtract
            # its angular change before aggregating the residual translation.
            rays = np.column_stack(((a - center) / f, np.ones(len(a))))
            relative = BODY_FROM_CAMERA.T @ attitude.T @ old_r @ BODY_FROM_CAMERA
            rotated = rays @ relative.T
            if not np.isfinite(rotated).all() or np.any(rotated[:, 2] <= 0.1):
                return result
            angle0 = np.arctan(rotated[:, :2] / rotated[:, 2, None])
        rate = np.median(angle1 - angle0, axis=0) / dt
        if not np.isfinite(rate).all():
            return result
        return {
            "x": float(rate[0]),
            "y": float(rate[1]),
            "raw_x": float(raw_rate[0]),
            "raw_y": float(raw_rate[1]),
            "quality": int(255 * good.sum() / len(pts)),
            "dt": dt,
        }
