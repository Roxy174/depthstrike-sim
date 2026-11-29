"""Conservative wrist resampling against a static depth background."""

from collections import Counter
from dataclasses import replace

import numpy as np

from .fusion import _forearm_sections, estimate_joint
from .hand import OTHER_WRIST_CLEARANCE, WRISTS, usable
from .masks import person_mask_2d


BACKGROUND_SAMPLE_PERIOD_S = .10
BACKGROUND_SAMPLES = 3
BACKGROUND_STRIDE = 2
BACKGROUND_STABILITY_M = .045
FOREGROUND_SEPARATION_M = .10
MIN_SAMPLE_QUALITY = .72


def _reliable(joint):
    return (joint is not None and joint.is_observed and joint.provenance == "observed"
            and joint.confidence >= .70 and joint.depth_quality >= .65)


def _surface_near_wrist(frame, config, point, foreground, previous):
    sample = estimate_joint(point, frame, config, mask=foreground)
    if sample.is_observed and sample.depth_quality >= MIN_SAMPLE_QUALITY:
        return sample

    # A landmark near the silhouette can fall just outside the front surface.
    # Shift only to a nearby measured patch on the same side of the background.
    camera = frame.intrinsics
    x = min(round(point.u * camera.width), camera.width - 1)
    y = min(round(point.v * camera.height), camera.height - 1)
    radius = int(np.clip(round(.014 * min(camera.fx, camera.fy) / previous[2]), 4, 8))
    half = config.depth_window_px // 2
    x0, x1 = max(0, x-radius-half), min(camera.width, x+radius+half+1)
    y0, y1 = max(0, y-radius-half), min(camera.height, y+radius+half+1)
    patch = foreground[y0:y1, x0:x1]
    size = config.depth_window_px
    if min(patch.shape) < size:
        return None
    window = np.lib.stride_tricks.sliding_window_view(patch, (size, size))
    ys, xs = np.nonzero(window.mean(axis=(-2, -1)) >= MIN_SAMPLE_QUALITY)
    ys += y0 + half
    xs += x0 + half
    if not len(xs):
        return None
    distances = (xs - x)**2 + (ys - y)**2
    nearest = distances.argmin()
    if distances[nearest] > radius**2:
        return None
    anchor = replace(point, u=xs[nearest] / camera.width, v=ys[nearest] / camera.height)
    sample = estimate_joint(anchor, frame, config, mask=foreground)
    return sample if sample.is_observed and sample.depth_quality >= MIN_SAMPLE_QUALITY else None


class DepthForeground:
    def __init__(self, config):
        self.config = config
        self.counts = Counter()
        self.reset()

    def reset(self):
        self.anchors = {}
        self._background = None
        self._votes = None
        self._sampled_at = float("-inf")
        self._seen_player = False

    def confirm(self, raw, tracked):
        for name in WRISTS:
            wrist, accepted = raw.joints.get(name), tracked.joints.get(name)
            if _reliable(wrist) and accepted is not None and accepted.is_observed:
                self.anchors[name] = (raw.timestamp_s, wrist.position)
            elif (wrist is not None and wrist.is_observed
                    and (accepted is None or not accepted.is_observed)):
                self.anchors.pop(name, None)

    def _learn(self, frame, points, mask, joints):
        self._seen_player |= bool(points) or mask is not None
        if frame.timestamp_s - self._sampled_at < BACKGROUND_SAMPLE_PERIOD_S:
            return
        shoulders = [joints.get(name) for name in ("left_shoulder", "right_shoulder")]
        if self._seen_player and (mask is None or not all(map(_reliable, shoulders))):
            return
        depth = frame.depth_m[::BACKGROUND_STRIDE, ::BACKGROUND_STRIDE]
        if self._background is None:
            self._background = np.zeros_like(depth)
            self._votes = np.zeros(depth.shape, dtype=np.uint8)
        eligible = (self._votes < BACKGROUND_SAMPLES) & (depth > 0) & np.isfinite(depth)
        if self._seen_player:
            torso_back = max(joint.position[2] for joint in shoulders)
            eligible &= (mask[::BACKGROUND_STRIDE, ::BACKGROUND_STRIDE] < .15) & (depth >= torso_back + .18)
        similar = np.abs(self._background - depth) <= BACKGROUND_STABILITY_M
        restart = eligible & ~similar
        np.copyto(self._background, depth, where=restart)
        np.copyto(self._votes, 1, where=restart)
        self._votes += eligible & similar
        self._sampled_at = frame.timestamp_s
        self.counts["background_samples"] += 1

    def recover(self, frame, points, mask, skeleton):
        mask = person_mask_2d(mask, frame.depth_m.shape)
        joints = skeleton.joints
        self._learn(frame, points, mask, joints)
        if mask is None or self._background is None:
            return {}
        candidates = {}
        foreground = arm_support = None
        for name, other in zip(WRISTS, reversed(WRISTS)):
            joint = joints.get(name)
            if joint is None or joint.invalid_reason != "outside_person" or name not in self.anchors:
                continue
            at, previous = self.anchors[name]
            age = frame.timestamp_s - at
            if not 0 < age <= self.config.max_track_gap_s:
                continue
            point, competing = points.get(name), points.get(other)
            if not usable(point, .80):
                continue
            if (usable(competing, .55)
                    and np.hypot(point.u - competing.u, point.v - competing.v) < OTHER_WRIST_CLEARANCE):
                continue
            side = name.split("_", 1)[0]
            elbow, shoulder = joints.get(f"{side}_elbow"), joints.get(f"{side}_shoulder")
            if not (_reliable(elbow) and _reliable(shoulder)):
                continue
            if foreground is None:
                height, width = frame.depth_m.shape
                rows = np.arange(height)[:, None] // BACKGROUND_STRIDE
                cols = np.arange(width)[None, :] // BACKGROUND_STRIDE
                foreground = ((self._votes[rows, cols] >= BACKGROUND_SAMPLES)
                              & (self._background[rows, cols] - frame.depth_m >= FOREGROUND_SEPARATION_M)
                              & (frame.depth_m >= self.config.min_depth_m)
                              & (frame.depth_m <= self.config.max_depth_m))
            self.counts["attempted"] += 1
            sample = _surface_near_wrist(frame, self.config, point, foreground, previous)
            if (sample is None
                    or np.linalg.norm(sample.position - previous) > min(.25, .045 + 3. * age)
                    or not .10 <= np.linalg.norm(sample.position - elbow.position) <= .48):
                continue
            # Current arm sections support the candidate's side and depth.
            if arm_support is None:
                threshold = self.config.segmentation_threshold or self.config.confidence_threshold
                arm_support = foreground | (mask >= threshold)
            sections = _forearm_sections(frame, arm_support, elbow.position, sample.position)
            if sections is None or sum(value >= .30 for value in sections) < 4:
                continue
            candidates[name] = replace(sample, provenance="depth_patch")
        return candidates
