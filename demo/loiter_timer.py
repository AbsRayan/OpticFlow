"""Request LAND once a manually entered SITL LOITER has run long enough."""

import math
import time


class LoiterTimer:
    """One-shot timer. Leaving LOITER cancels any future landing requests."""

    LOITER = 5  # ArduCopter custom_mode
    ARMED = 128  # MAV_MODE_FLAG_SAFETY_ARMED

    def __init__(self, link, seconds=60, min_wall_seconds=0):
        if not math.isfinite(seconds) or not 1 <= seconds <= 1800:
            raise ValueError("LOITER duration must be 1..1800 simulation seconds")
        if not math.isfinite(min_wall_seconds) or not 0 <= min_wall_seconds <= 1800:
            raise ValueError("Minimum wall duration must be 0..1800 seconds")
        self.link = link
        self.seconds = seconds
        self.min_wall_seconds = min_wall_seconds
        self.armed = False
        self.mode = self.alt = self.boot = None
        self.last_pos = self.last_hb = 0.0
        self.last_hb_sim = self.last_pos_sim = None
        self.start = self.start_wall = self.last_progress = None
        self.last_send = 0.0
        self.stage = "waiting"
        self.finished = False
        self.events = []

    def receive(self, msg, now=None):
        """Track the pilot's mode and relative altitude using the SITL clock."""
        now = time.monotonic() if now is None else now
        kind = msg.get_type()
        if kind == "HEARTBEAT":
            self.armed = bool(msg.base_mode & self.ARMED)
            self.mode = msg.custom_mode
            self.last_hb = now
            self.last_hb_sim = self.boot
        elif kind == "GLOBAL_POSITION_INT":
            self.alt = msg.relative_alt / 1000
            self.last_pos_sim = msg.time_boot_ms / 1000
            self.last_pos = now
            self.boot = max(self.boot or 0, self.last_pos_sim)
        elif kind == "ATTITUDE_QUATERNION":
            self.boot = max(self.boot or 0, msg.time_boot_ms / 1000)

    def tick(self, now=None):
        now = time.monotonic() if now is None else now
        if self.finished:
            return
        if self.stage == "waiting":
            if not (
                self.armed
                and self.mode == self.LOITER
                and self.boot is not None
                and self.alt is not None
                and self.alt >= 1
            ):
                return
            self.start = self.boot
            self.start_wall = self.last_progress = now
            self.stage = "holding"
            self.events.append(
                dict(
                    event="loiter_start",
                    boot_s=self.boot,
                    elapsed_wall_s=0,
                    target_sim_s=self.seconds,
                    min_wall_s=self.min_wall_seconds,
                )
            )
            print(
                f"LOITER TIMER: started at boot_s={self.boot:.3f}. LAND after "
                f"{self.seconds:g}s simulation and at least {self.min_wall_seconds:g}s wall time",
                flush=True,
            )

        elapsed_sim = self.boot - self.start
        elapsed_wall = now - self.start_wall
        if not self.armed or self.mode != self.LOITER:
            self.events.append(
                dict(
                    event="left_loiter",
                    boot_s=self.boot,
                    mode=self.mode,
                    armed=self.armed,
                    elapsed_sim_s=elapsed_sim,
                    elapsed_wall_s=elapsed_wall,
                )
            )
            self.finished = True
            return
        if self.stage == "holding" and now - self.last_progress >= 30:
            print(
                f"LOITER TIMER: sim={elapsed_sim:.1f}/{self.seconds:g}s "
                f"wall={elapsed_wall:.1f}/{self.min_wall_seconds:g}s minimum",
                flush=True,
            )
            self.last_progress = now
        if elapsed_sim < self.seconds or elapsed_wall < self.min_wall_seconds:
            return
        if self.stage == "holding":
            self.events.append(
                dict(
                    event="complete",
                    boot_s=self.boot,
                    elapsed_sim_s=elapsed_sim,
                    elapsed_wall_s=elapsed_wall,
                )
            )
            self.stage = "landing"
        # Retry until the controller acknowledges the mode change in a heartbeat.
        if now - self.last_send >= 1:
            self.link.set_mode("LAND")
            self.last_send = now
            print(
                f"LOITER TIMER: duration complete (sim={elapsed_sim:.1f}s, wall={elapsed_wall:.1f}s). "
                "LAND requested",
                flush=True,
            )
