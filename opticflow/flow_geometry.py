"""Planar projection, attitude interpolation and velocity in Gazebo ENU coordinates."""

import numpy as np

# Columns are optical camera axes expressed in body FLU.
BODY_FROM_CAMERA = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
CAMERA_OFFSET = np.array([0.0, 0.0, -0.05])


def rotation(q):
    """Unit quaternion xyzw -> body-to-world rotation."""
    x, y, z, w = np.asarray(q) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def slerp(a, b, f):
    a = np.asarray(a) / np.linalg.norm(a)
    b = np.asarray(b) / np.linalg.norm(b)
    dot = float(a @ b)
    if dot < 0:
        b = -b
        dot = -dot
    dot = np.clip(dot, -1, 1)
    if dot > 0.9995:
        q = a + f * (b - a)
        return q / np.linalg.norm(q)
    angle = np.arccos(dot)
    return (np.sin((1 - f) * angle) * a + np.sin(f * angle) * b) / np.sin(angle)


def ground_vectors(pixels, r_body, camera_height, k):
    """Camera-to-ground vectors in world frame, using a horizontal ground plane."""
    rays = np.column_stack((pixels, np.ones(len(pixels)))) @ np.linalg.inv(k).T
    rays = rays @ (r_body @ BODY_FROM_CAMERA).T
    if camera_height <= 0 or np.any(rays[:, 2] >= -0.1):
        raise ValueError("Nonpositive height or ground rays too close to horizon")
    return rays * (-camera_height / rays[:, 2, None])


def visual_velocity(p0, p1, r0, r1, h0, h1, dt, k):
    """Return world XYZ body-origin velocity, compensating attitude and lever arm.

    h0/h1 are vertical CAMERA heights above a planar surface. Attitude and
    height are sensor inputs, horizontal positions are deliberately excluded.
    """
    if not 0 < dt <= 0.2:
        raise ValueError("Invalid frame interval")
    if len(p0) < 20:
        raise ValueError("Too few tracked features")
    delta = ground_vectors(p0, r0, h0, k) - ground_vectors(p1, r1, h1, k)
    delta -= (r1 - r0) @ CAMERA_OFFSET
    return np.median(delta, axis=0) / dt
