"""Causal calibration from a short, continuously observed reach."""
from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class _Endpoint:
    start: float
    end: float
    wrists: np.ndarray
    center: np.ndarray
    shoulder: np.ndarray


class NaturalReach:
    """Pair two stable endpoints only when we observed the motion between them."""

    def __init__(self):
        self.samples = deque()
        self.endpoints = deque()

    def clear(self):
        self.samples.clear()
        self.endpoints.clear()

    def update(self, stamp, wrist, shoulder, raw_wrist):
        if (not wrist.is_observed or wrist.depth_quality < .85 or raw_wrist is None or not raw_wrist.is_observed
                or raw_wrist.depth_quality < .70 or shoulder is None
                or not shoulder.is_observed or shoulder.depth_quality < .75):
            self.clear()
            return None
        if self.samples and not 0 < stamp - self.samples[-1][0] <= .12:
            self.clear()
        self.samples.append((stamp, wrist.position, shoulder.position, raw_wrist.position[2]))
        while self.samples and stamp - self.samples[0][0] > 1.5:
            self.samples.popleft()
        while self.endpoints and self.endpoints[0].start < self.samples[0][0]:
            self.endpoints.popleft()
        if stamp - self.samples[0][0] < .28:
            return None
        times = np.array([s[0] for s in self.samples])
        begin = np.searchsorted(times, stamp - .28, side="right") - 1
        if len(times) - begin < 5:
            return None
        wrists = np.array([s[1] for s in self.samples])
        shoulders = np.array([s[2] for s in self.samples])
        raw_depths = np.array([s[3] for s in self.samples])
        last = wrists[begin:]
        center = np.median(last, axis=0)
        shoulder_center = np.median(shoulders[begin:], axis=0)
        if (np.ptp(last[:, 2]) > .028 or np.max(np.linalg.norm(last - center, axis=1)) > .05
                or np.max(np.linalg.norm(shoulders[begin:] - shoulder_center, axis=1)) > .03):
            return None
        for first in reversed(self.endpoints):
            forward = first.center[2] - center[2]
            if (first.end >= times[begin] or forward < .085
                    or np.linalg.norm(first.center[:2] - center[:2]) > .6 * forward
                    or np.min(first.wrists[:, 2]) - np.max(last[:, 2]) < .055):
                continue
            travel = wrists[(times >= first.end) & (times <= times[begin]), 2]
            increments = np.diff(travel)
            whole_shoulder = shoulders[times >= first.start] - first.shoulder
            raw_path = raw_depths[times >= first.start]
            raw_forward = np.median(raw_depths[(times >= first.start) & (times <= first.end)]) - np.median(raw_depths[begin:])
            raw_steps = np.diff(raw_path)
            if (raw_forward < .065 or np.max(np.abs(raw_steps)) > .065
                    or np.count_nonzero(raw_steps < -.004) < 3):
                continue
            if (len(travel) >= 3 and np.max(np.abs(increments)) <= .055
                    and np.max(increments) <= .017 and np.maximum(increments, 0).sum() <= .02
                    and np.max(np.linalg.norm(whole_shoulder, axis=1)) <= .055):
                return first.wrists, last
        self.endpoints.append(_Endpoint(times[begin], stamp, last.copy(), center, shoulder_center))
        return None


class RapidReach:
    """A faster motion may have no hold; require forward steps in raw metric observations."""

    def __init__(self):
        self.samples = deque()

    def clear(self):
        self.samples.clear()

    def update(self, stamp, wrist, raw_wrist, raw_shoulder):
        joints = (wrist, raw_wrist, raw_shoulder)
        if any(j is None or j.position is None or j.provenance != "observed" or
               j.depth_quality < .70 or j.confidence < .60 for j in joints):
            self.clear()
            return None
        if self.samples and not 0 < stamp - self.samples[-1][0] <= .080:
            self.clear()
        self.samples.append((stamp, raw_wrist.position, wrist.position, raw_shoulder.position))
        while stamp - self.samples[0][0] > .70:
            self.samples.popleft()
        if len(self.samples) < 9 or stamp - self.samples[0][0] < .25:
            return None
        samples = list(self.samples)
        raw = np.array([s[1] for s in samples])
        if np.ptp(raw[-3:, 2]) > .035 or np.max(raw[:, 2]) - np.median(raw[-3:, 2]) < .14:
            return None
        filtered = np.array([s[2] for s in samples])
        shoulders = np.array([s[3] for s in samples])
        end = np.median(raw[-3:], axis=0)
        filtered_end_z = np.median(filtered[-3:, 2])
        if abs(filtered_end_z - end[2]) > .045:
            return None
        for i in reversed(range(len(samples) - 8)):
            if stamp - samples[i][0] < .25:
                continue
            initial = raw[i:i + 3]
            start = np.median(initial, axis=0)
            travel = start[2] - end[2]
            if (travel < .14 or np.ptp(initial[:, 2]) > .035
                    or np.median(filtered[i:i + 3, 2]) - filtered_end_z < .12
                    or np.linalg.norm(start[:2] - end[:2]) > .55 * travel):
                continue
            steps = np.diff(raw[i:, 2])
            shoulder_origin = np.median(shoulders[i:i + 3], axis=0)
            if (np.max(np.abs(steps)) <= .07 and np.maximum(steps, 0).sum() <= .025
                    and np.count_nonzero(steps < -.008) >= 4
                    and np.max(np.linalg.norm(shoulders[i:] - shoulder_origin, axis=1)) <= .05):
                return initial, raw[-3:]
        return None


class ShortReach:
    """Measure a modest continuous reach relative to the same shoulder, without a terminal hold."""

    def __init__(self):
        self.samples = deque()

    def clear(self):
        self.samples.clear()

    def update(self, stamp, point, shoulder, knuckles=None):
        if point is None or shoulder is None:
            self.clear()
            return None
        if self.samples and not 0 < stamp - self.samples[-1][0] <= .105:
            self.clear()
        self.samples.append((stamp, point, shoulder, knuckles))
        while stamp - self.samples[0][0] > .65:
            self.samples.popleft()
        if len(self.samples) < 6:
            return None
        samples = list(self.samples)
        hand = np.array([s[1] for s in samples])
        body = np.array([s[2] for s in samples])
        relative = hand - body
        end = hand[-2:].mean(axis=0)
        end_rel = relative[-2:].mean(axis=0)
        raised = end_rel[2] < .035 and end_rel[1] < .16
        if np.max(np.linalg.norm(hand - end, axis=1)) < .065:
            return None
        for i in reversed(range(len(samples) - 5)):
            duration = stamp - samples[i][0]
            if duration < .16:
                continue
            start = hand[i:i+2].mean(axis=0)
            delta = end - start
            offset = end_rel - relative[i:i+2].mean(axis=0)
            if np.max(np.linalg.norm(body[i:] - body[i], axis=1)) > .06:
                continue
            if delta[2] <= -.065 and offset[2] <= -.060 and np.linalg.norm(offset[:2]) <= -1.3 * offset[2]:
                axis = np.array([0., 0., -1.])
            elif np.linalg.norm(offset[:2]) >= .075 and abs(delta[2]) < .07:
                axis = np.array([*offset[:2], 0.]) / np.linalg.norm(offset[:2])
                if not raised:
                    # A waist-level swipe needs a second measured part of the hand
                    # travelling in the same direction as the wrist.
                    edges = (samples[i:i+2], samples[-2:])
                    fingers = [[s[3] - s[2] for s in edge if s[3] is not None] for edge in edges]
                    if (not all(len(v) == 2 for v in fingers) or
                            (np.mean(fingers[1], axis=0) - np.mean(fingers[0], axis=0)) @ axis < .060):
                        continue
            else:
                continue
            travel = float(axis @ delta)
            # A median of three removes one depth/identity flicker without
            # synthesizing gradual progress across a genuine position step.
            def projected_steps(points):
                values = points[i:] @ axis
                interior = np.median(np.array([values[:-2], values[1:-1], values[2:]]), axis=0)
                return np.diff(np.r_[values[0], interior, values[-1]])
            step = projected_steps(hand)
            rel_step = projected_steps(relative)
            if (travel < .060 or np.max(np.linalg.norm(np.diff(hand[i:], axis=0), axis=1)) > .085
                    or max(abs(step)) > min(.065, .65 * travel)
                    or max(abs(rel_step)) > .70 * (axis @ offset)
                    or np.maximum(-step, 0.).sum() > .22 * travel
                    or np.maximum(-rel_step, 0.).sum() > .32 * (axis @ offset)
                    or np.count_nonzero((step > .004) & (rel_step > .003)) < 3):
                continue
            return hand[i:i+2], hand[-2:]
        return None
