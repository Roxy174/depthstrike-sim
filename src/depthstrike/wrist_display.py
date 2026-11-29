"""Short-lived image-plane movement for display when wrist depth drops out."""
from dataclasses import dataclass
from math import hypot

import numpy as np

from .fusion import deproject_pixel
from .hand import usable
from .types import DEPTH_ONLY_REASONS, Joint3D


MAX_AGE_S = .15
MAX_DISPLACEMENT_M = .18
MIN_HAND_SEPARATION_UV = .04
HANDS = ("left", "right")


@dataclass(frozen=True)
class _Anchor:
    stamp: float
    measured: np.ndarray
    ray_point: np.ndarray


class WristDisplay:
    def __init__(self, config):
        self.config = config
        self.reset()

    def reset(self):
        self.intrinsics = None
        self.anchors = {}

    def _project(self, point, depth):
        i = self.intrinsics
        return deproject_pixel(point.u * i.width, point.v * i.height, depth, i)

    def update(self, frame, landmarks, intrinsics):
        if intrinsics != self.intrinsics:
            self.reset()
            self.intrinsics = intrinsics
        if intrinsics is None:
            return {}

        threshold = max(.7, self.config.confidence_threshold)
        visual = {}
        stamp = frame.timestamp_s
        for hand in HANDS:
            name = f"{hand}_wrist"
            joint, point = frame.joints.get(name), landmarks.get(name)
            if joint is not None and joint.is_observed:
                self.anchors.pop(hand, None)
                if usable(point, threshold) and self.config.min_depth_m <= joint.position[2] <= self.config.max_depth_m:
                    try:
                        ray_point = self._project(point, joint.position[2])
                    except ValueError:
                        continue
                    self.anchors[hand] = _Anchor(stamp, joint.position, ray_point)
                continue

            anchor = self.anchors.get(hand)
            allowed = min(MAX_AGE_S, self.config.prediction_horizon_s)
            if anchor is None or not 0 < stamp - anchor.stamp <= allowed + 1e-9:
                self.anchors.pop(hand, None)
                continue
            if joint is None or joint.invalid_reason not in DEPTH_ONLY_REASONS or not usable(point, threshold):
                # A pose or identity break ends this track, even inside the time limit.
                self.anchors.pop(hand, None)
                continue
            other = landmarks.get("right_wrist" if hand == "left" else "left_wrist")
            if usable(other, threshold) and hypot(other.u - point.u, other.v - point.v) < MIN_HAND_SEPARATION_UV:
                self.anchors.pop(hand, None)
                continue
            shifted = self._project(point, anchor.measured[2]) - anchor.ray_point
            if np.linalg.norm(shifted) > MAX_DISPLACEMENT_M:
                self.anchors.pop(hand, None)
                continue
            visual[hand] = Joint3D(anchor.measured + shifted, point.confidence, provenance="predicted",
                                   depth_quality=0., age_s=stamp - anchor.stamp)
        return visual
