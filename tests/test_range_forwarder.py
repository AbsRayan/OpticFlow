import unittest

from demo.range_forwarder import valid_sample


class RangeFreshnessTests(unittest.TestCase):
    def test_ground_range_does_not_require_flow(self):
        self.assertTrue(valid_sample(dict(sim_s=1.0, range_m=0.145, wall_s=10.0), 10.02, 0.0))

    def test_stale_duplicate_and_bad_ranges_are_rejected(self):
        packet = dict(sim_s=2.0, range_m=5.0, wall_s=10.0)
        self.assertFalse(valid_sample(packet, 10.31, 1.0))
        self.assertFalse(valid_sample(packet, 10.01, 2.0))
        for value in (float("nan"), float("inf"), 0.0, 21.0):
            self.assertFalse(valid_sample(dict(packet, range_m=value), 10.01, 1.0))
        self.assertFalse(valid_sample({}, 10.01, 1.0))


if __name__ == "__main__":
    unittest.main()
