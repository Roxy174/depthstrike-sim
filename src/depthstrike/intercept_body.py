"""Presentation-only station tracking in metric capture-camera coordinates."""
from collections import deque
from math import expm1

import numpy as np


class TorsoFollower:
    NEUTRAL_WINDOW_S = .28
    NEUTRAL_MIN_S = .20
    NEUTRAL_SPREAD_M = .035
    SHOULDER_HIP_DEPTH_AGREEMENT_M = .085
    DEADBAND_M = .025
    UPPER_BODY_LATERAL_LIMIT_M = .14
    TRAVEL_LIMIT_M = (.42, .24)
    MAX_SPEED_M_S = .9
    RECOVERY_S = .10
    SMOOTHING_S = .09

    def __init__(self, config):
        self.config = config
        self.samples = deque()
        self.shoulder_origin = None
        self.hip_origin = None
        self.offset = np.zeros(2)
        self.observed_s = 0.

    def _pair_center(self, frame, joint_type):
        pair = [frame.joints.get(f"{side}_{joint_type}") for side in ("left", "right")]
        if any(joint is None or joint.provenance != "observed" or not joint.is_observed
               or joint.confidence < self.config.confidence_threshold
               or not self.config.min_depth_m <= joint.position[2] <= self.config.max_depth_m
               for joint in pair):
            return None
        left, right = pair
        if np.linalg.norm(left.position - right.position) < .08:
            return None
        return ((left.position + right.position) * .5)[[0, 2]]

    def _stable_center(self, positions):
        samples = np.asarray(positions)
        median = np.median(samples, axis=0)
        if np.max(np.linalg.norm(samples - median, axis=1)) <= self.NEUTRAL_SPREAD_M:
            return median
        return None

    def calibrate(self, frame, dt):
        shoulder = self._pair_center(frame, "shoulder")
        if dt <= 0 or shoulder is None:
            self.samples.clear()
        if shoulder is None:
            return
        hip = self._pair_center(frame, "hip")
        stamp = frame.timestamp_s
        self.samples.append((stamp, shoulder, hip))
        while self.samples and self.samples[0][0] < stamp - self.NEUTRAL_WINDOW_S:
            self.samples.popleft()
        if len(self.samples) < 4 or stamp - self.samples[0][0] < self.NEUTRAL_MIN_S:
            return
        origin = self._stable_center([shoulder for _, shoulder, _ in self.samples])
        if origin is None:
            self.shoulder_origin = self.hip_origin = None
            return
        hips = [hip for _, _, hip in self.samples if hip is not None]
        self.shoulder_origin = origin
        self.hip_origin = self._stable_center(hips) if len(hips) >= len(self.samples) * .75 else None

    def snapshot(self, mode):
        return {"mode": mode, "offset_m": [float(self.offset[0]), 0., float(self.offset[1])]}

    def update(self, frame, dt):
        if self.shoulder_origin is None:
            return self.snapshot("unavailable")
        shoulder = self._pair_center(frame, "shoulder")
        if dt <= 0 or shoulder is None:
            self.observed_s = 0.
            return self.snapshot("held")
        self.observed_s += dt
        if self.observed_s < self.RECOVERY_S:
            return self.snapshot("held")

        shoulder_shift = shoulder - self.shoulder_origin
        hips = self._pair_center(frame, "hip") if self.hip_origin is not None else None
        goal = self.offset.copy()
        mode = "shoulders"
        if hips is not None:
            hip_shift = hips - self.hip_origin
            goal[0] = 0. if abs(hip_shift[0]) <= self.DEADBAND_M else hip_shift[0]
            if abs(hip_shift[1] - shoulder_shift[1]) <= self.SHOULDER_HIP_DEPTH_AGREEMENT_M:
                goal[1] = 0. if abs(hip_shift[1]) <= self.DEADBAND_M else hip_shift[1]
            mode = "torso"
        elif abs(self.offset[0]) <= self.UPPER_BODY_LATERAL_LIMIT_M:
            cap = self.UPPER_BODY_LATERAL_LIMIT_M
            if abs(shoulder_shift[0]) <= self.DEADBAND_M:
                goal[0] = 0.
            else:
                goal[0] = np.clip(shoulder_shift[0], -cap, cap)

        bounded = np.clip(goal, np.negative(self.TRAVEL_LIMIT_M), self.TRAVEL_LIMIT_M)
        delta = (bounded - self.offset) * -expm1(-dt / self.SMOOTHING_S)
        norm = np.linalg.norm(delta)
        if norm > self.MAX_SPEED_M_S * dt:
            delta *= self.MAX_SPEED_M_S * dt / norm
        self.offset += delta
        if np.linalg.norm(self.offset - bounded) < .001:
            self.offset = bounded
        return self.snapshot(mode)
