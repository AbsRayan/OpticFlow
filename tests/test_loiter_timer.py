import unittest
from types import SimpleNamespace

from demo.loiter_timer import LoiterTimer


class Dummy:
    def __init__(self):
        self.calls = []

    def set_mode(self, mode):
        self.calls.append(("mode", mode))


class LoiterTimerTests(unittest.TestCase):
    def test_receive_tracks_airborne_loiter_and_manual_mode_change(self):
        def message(kind, **fields):
            return SimpleNamespace(get_type=lambda: kind, **fields)

        link = Dummy()
        timer = LoiterTimer(link)
        timer.receive(message("HEARTBEAT", base_mode=128, custom_mode=5))
        timer.receive(message("GLOBAL_POSITION_INT", time_boot_ms=100000, relative_alt=1800))
        timer.tick(10)
        self.assertTrue(timer.armed)
        self.assertEqual(timer.stage, "holding")
        self.assertAlmostEqual(timer.alt, 1.8)
        self.assertEqual(timer.start, 100)

        timer.receive(message("ATTITUDE_QUATERNION", time_boot_ms=105500))
        timer.tick(15.5)
        self.assertEqual(timer.boot, 105.5)
        timer.receive(message("HEARTBEAT", base_mode=128, custom_mode=2))
        timer.tick(16)
        self.assertTrue(timer.finished)
        self.assertEqual(link.calls, [])

    def ready(self):
        link = Dummy()
        s = LoiterTimer(link)
        s.armed = True
        s.alt = 1.8
        s.mode = 5
        s.boot = 100
        return link, s

    def test_simulation_time_and_land_retry(self):
        link, s = self.ready()
        s.tick(10)
        s.boot = 159.9
        s.tick(500)
        self.assertEqual(link.calls, [])
        s.boot = 160
        s.tick(501)
        self.assertEqual(link.calls, [("mode", "LAND")])
        s.tick(501.5)
        self.assertEqual(len(link.calls), 1)
        s.tick(502)
        self.assertEqual(len(link.calls), 2)
        self.assertEqual(sum(e["event"] == "complete" for e in s.events), 1)

    def test_manual_exit_cancels(self):
        link, s = self.ready()
        s.tick(10)
        s.mode = 2
        s.boot = 110
        s.tick(20)
        s.mode = 5
        s.boot = 200
        s.tick(100)
        self.assertTrue(s.finished)
        self.assertEqual(link.calls, [])

    def test_wait_for_airborne_loiter(self):
        link, s = self.ready()
        s.mode = 2
        s.tick(10)
        self.assertEqual(s.stage, "waiting")
        s.mode = 5
        s.alt = 0.1
        s.tick(11)
        self.assertEqual(s.stage, "waiting")
        s.alt = 1.8
        s.tick(12)
        self.assertEqual(s.stage, "holding")

    def test_endurance_requires_wall_and_sim_time(self):
        for sim_first in (True, False):
            link = Dummy()
            s = LoiterTimer(link, 600, 600)
            s.armed = True
            s.alt = 1.8
            s.mode = 5
            s.boot = 100
            s.tick(1000)
            s.boot = 700 if sim_first else 699
            s.tick(1599 if sim_first else 1600)
            self.assertEqual(link.calls, [])
            s.boot = 700
            s.tick(1600)
            self.assertEqual(link.calls, [("mode", "LAND")])
            complete = next(e for e in s.events if e["event"] == "complete")
            self.assertEqual(complete["elapsed_wall_s"], 600)
            self.assertEqual(complete["elapsed_sim_s"], 600)

    def test_invalid_duration_rejected(self):
        for seconds, wall in [(0, 0), (float("nan"), 0), (600, -1), (600, float("inf"))]:
            with self.assertRaises(ValueError):
                LoiterTimer(Dummy(), seconds, wall)

    def test_endurance_disarm_before_completion(self):
        link = Dummy()
        s = LoiterTimer(link, 600, 600)
        s.armed = True
        s.alt = 1.8
        s.mode = 5
        s.boot = 100
        s.tick(1000)
        s.boot = 200
        s.armed = False
        s.tick(1100)
        self.assertTrue(s.finished)
        self.assertNotIn("complete", [e["event"] for e in s.events])
        s.armed = True
        s.boot = 800
        s.tick(1700)
        self.assertEqual(link.calls, [])


if __name__ == "__main__":
    unittest.main()
