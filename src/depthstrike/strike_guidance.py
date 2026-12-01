"""Display-only cues derived from the same metric flight used for scoring."""
from collections import deque
from dataclasses import dataclass
from functools import partial
from statistics import median

import numpy as np


@dataclass(frozen=True)
class StrikeWindow:
    point: np.ndarray
    opens: float
    closes: float


def strike_window(cue, radius, band, contact_fraction, *, forward_m=0., minimum_depth_m=0.):
    """Find a continuous visit to the calibrated reach, including bends in the flight."""
    strike_time = cue.planned_strike_time_s
    depth_span = cue.end[2] - cue.start[2]
    if forward_m > 0. and cue.incoming and cue.uniform and depth_span > 0.:
        depth_speed = depth_span / (cue.end_s - cue.start_s)
        earliest_reachable = cue.start_s + (minimum_depth_m - cue.start[2]) / depth_speed
        earliest_aim = max(cue.earliest_strike_s + .10, earliest_reachable)
        strike_time -= min(forward_m / depth_speed, max(0., strike_time - earliest_aim))
    anchor = cue.position(strike_time)
    knots = (cue.start_s, *cue.motion_knots(cue.start_s, cue.end_s), cue.end_s)
    intervals = []
    for start, end in zip(knots, knots[1:]):
        first, last = cue.position(start), cue.position(end)
        enter = contact_fraction(anchor, anchor, first, last, radius, band)
        if enter is None:
            continue
        leave = contact_fraction(anchor, anchor, last, first, radius, band)
        if leave is None:
            continue
        opening, closing = start + enter * (end - start), end - leave * (end - start)
        if closing <= opening:
            continue
        if intervals and opening <= intervals[-1][1] + 1e-8:
            intervals[-1] = intervals[-1][0], closing
        else:
            intervals.append((opening, closing))
    for opens, closes in intervals:
        if opens <= strike_time <= closes:
            return StrikeWindow(anchor, max(opens, cue.earliest_strike_s), closes)
    return None


def miss_reason(delta, ready):
    x, y, z = map(float, delta)
    largest = max(abs(x), abs(y), abs(z))
    if largest < .04:
        return None
    if abs(y) == largest:
        return "too_high" if y < 0 else "too_low"
    if abs(x) == largest:
        # The player faces the sensor, so the sensor's horizontal axis is mirrored.
        return "too_right" if x < 0 else "too_left"
    if z < 0:
        return "too_near"
    return "too_short" if ready else "too_early"


@dataclass
class _Attempt:
    started: float
    travel: float
    best_gap: float
    delta: np.ndarray
    ready: bool


class StrikeGuide:
    def __init__(self, max_gap, *, forward_m=0., minimum_depth_m=0.):
        self.max_gap = max_gap
        self.forward_m, self.minimum_depth_m = forward_m, minimum_depth_m
        self.travel_times = deque(maxlen=7)
        self.warmup = {}
        self.cue = self.window = None
        self.attempts = {}
        self.rejected_overlap = False
        self.feedback = None
        self.feedback_until = -np.inf
        self.radius = self.target_radius = 0.
        self.disk = False
        self.band = 0.
        self.vertical_ratio = 1.

    def clear_observations(self):
        self.warmup.clear()
        self.attempts.clear()
        self.feedback = None
        self.rejected_overlap = False

    def measure_warmup(self, stamp, measured):
        self.warmup = {side: v for side, v in self.warmup.items() if side in measured}
        for side, point in measured.items():
            previous = self.warmup.get(side)
            began = start_depth = None
            if previous is not None and 0 < stamp - previous[0] <= self.max_gap:
                at, depth, began, start_depth = previous
                step = depth - point[2]
                if step > .008 and began is None:
                    began, start_depth = at, depth
                if began is not None:
                    duration = stamp - began
                    if point[2] <= start_depth - .085 and .06 <= duration <= .55:
                        self.travel_times.append(duration)
                        began = start_depth = None
                    elif step < -.012 or duration > .55:
                        began = start_depth = None
            self.warmup[side] = stamp, point[2], began, start_depth

    def activate(self, cue, radius, band, target_radius, contact_fraction, *, disk=False, vertical_ratio=1.):
        if cue is self.cue:
            return
        self.cue = cue
        self.window = None
        if cue is not None and cue.kind != "bomb":
            solver = partial(contact_fraction, disk=True, vertical_ratio=vertical_ratio) if disk else contact_fraction
            self.window = strike_window(cue, radius, band, solver,
                                        forward_m=self.forward_m, minimum_depth_m=self.minimum_depth_m)
        self.radius, self.target_radius = radius, target_radius
        self.disk, self.band = disk, band
        self.vertical_ratio = vertical_ratio
        self.attempts.clear()
        self.rejected_overlap = False
        if cue is not None and cue.kind == "bomb":
            self.feedback = None

    def overlap_rejected(self, target_id):
        if self.cue is not None and self.cue.target_id == target_id:
            self.rejected_overlap = True

    def lose_hand(self, side):
        self.attempts.pop(side, None)

    def _show_feedback(self, elapsed, reason):
        if reason is not None and (self.feedback is None or elapsed >= self.feedback_until):
            self.feedback = reason
            self.feedback_until = elapsed + .95

    def _finish_attempt(self, attempt, elapsed):
        if attempt.travel >= .055:
            reason = ("needs_stroke" if self.rejected_overlap and attempt.best_gap <= .01 else
                      miss_reason(attempt.delta, attempt.ready))
            self._show_feedback(elapsed, reason)

    def observe_stroke(self, side, previous, current, elapsed, dt):
        if self.window is None or previous is None or not 0 < dt <= self.max_gap:
            self.attempts.pop(side, None)
            return
        bird = self.cue.position(elapsed)
        motion = current - previous
        step = float(np.linalg.norm(motion))
        advancing = step >= max(.008, .30 * dt) and motion[2] <= .006 and motion @ (bird - previous) > 0.
        delta = current - bird
        distance = (max(float(np.hypot(delta[0], delta[1] / self.vertical_ratio)) - self.radius, abs(delta[2]) - self.band) if self.disk
                    else float(np.linalg.norm(delta)) - self.radius)
        # A hand can be short before the bird arrives and spatially wrong once it is in reach.
        ready = elapsed >= self.window.opens
        attempt = self.attempts.get(side)
        if attempt is not None and (not advancing or elapsed - attempt.started > .45):
            self._finish_attempt(attempt, elapsed)
            self.attempts.pop(side, None)
            return
        if advancing and attempt is None:
            self.attempts[side] = _Attempt(elapsed, step, distance, delta, ready)
        elif advancing:
            attempt.travel += step
            if distance < attempt.best_gap:
                attempt.best_gap, attempt.delta, attempt.ready = distance, delta, ready

    def finish(self, target_id, elapsed, *, hit):
        if self.cue is None or self.cue.target_id != target_id:
            return
        if hit:
            self.feedback = None
        else:
            if self.rejected_overlap:
                self._show_feedback(elapsed, "needs_stroke")
            for attempt in self.attempts.values():
                self._finish_attempt(attempt, elapsed)
        self.attempts.clear()
        self.window = None
        self.rejected_overlap = False

    def snapshot(self, elapsed):
        feedback = self.feedback if elapsed < self.feedback_until else None
        if self.window is None:
            return {"feedback": feedback} if feedback is not None else None
        motion_s = median(self.travel_times) if self.travel_times else .20
        lead = float(np.clip(motion_s + .09, .18, .58))
        wait = self.window.opens - elapsed
        phase = ("passed" if elapsed >= self.window.closes else "ready" if wait <= 0.
                 else "prepare" if wait <= lead else "approach")
        return {"target_id": self.cue.target_id, "aim_m": self.window.point.tolist(),
                "visual_radius_m": self.target_radius * 1.25, "phase": phase,
                "time_to_open_s": wait, "motion_lead_s": lead, "feedback": feedback}
