import socket
import threading
import unittest

import numpy as np

from opticflow.pi_frame_wire import (
    receive_frame,
    receive_reply,
    send_frame,
    send_reply,
    validate_reply,
)


class FrameWireTests(unittest.TestCase):
    def test_return_identity_age_and_numeric_guards(self):
        good = dict(seq=4, sim_s=12.0, x=0.1, y=-0.2, dt=1 / 30, quality=240)
        self.assertIsNone(validate_reply(good, 4, 12.0, 0.1))
        self.assertEqual(validate_reply(good, 4, 12.0, 0.301), "stale")
        self.assertEqual(validate_reply(good, 5, 12.0, 0.1), "frame_mismatch")
        self.assertEqual(validate_reply(dict(good, x=float("nan")), 4, 12.0, 0.1), "invalid_values")
        self.assertEqual(validate_reply(dict(good, dt=0), 4, 12.0, 0.1), "invalid_values")
        left, right = socket.socketpair()
        with left, right:
            send_reply(left, good)
            self.assertEqual(receive_reply(right), good)

    def test_lossless_frame_and_capture_metadata(self):
        original = np.random.default_rng(4).integers(0, 256, (480, 640), dtype=np.uint8)
        meta = {"sim_s": 123.456, "height_m": 5.1, "body_flu_to_enu": np.eye(3).tolist()}
        left, right = socket.socketpair()
        with left, right:
            left.settimeout(3)
            right.settimeout(3)
            thread = threading.Thread(target=send_frame, args=(left, original, meta))
            thread.start()
            timings = {}
            decoded, received = receive_frame(right, timings)
            thread.join(3)
            self.assertFalse(thread.is_alive())
            np.testing.assert_array_equal(decoded, original)
            self.assertEqual(received, meta)
            self.assertGreater(timings["png_bytes"], 0)
            self.assertGreaterEqual(timings["receive_wait_ms"], 0)
            self.assertGreaterEqual(timings["decode_ms"], 0)

    def test_disconnection_does_not_hang(self):
        left, right = socket.socketpair()
        left.close()
        with right:
            with self.assertRaises(EOFError):
                receive_frame(right)


if __name__ == "__main__":
    unittest.main()
