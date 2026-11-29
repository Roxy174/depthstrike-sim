"""Common skeleton input boundary: live capture, deterministic demo or replay."""
from contextlib import nullcontext
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, replace
import numpy as np

from .capture import GeminiSource
from .automatic_layout import direct_target_positions
from .config import AppConfig
from .depth_foreground import DepthForeground
from .fusion import (
    estimate_fist_center, estimate_joint, forearm_wrist_depth, fuse_skeleton, nearby_wrist_depth,
    recover_approaching_wrist, wrist_supported_by_palm,
)
from .hand import (
    OTHER_WRIST_CLEARANCE, HandEstimator, WRISTS, crossed_hand_candidates, crossing_search_region,
    forearm_search, hand_search_region, match_hand_candidates, matches_wrist_ray, track_hand_pair,
    usable, wrist_anchor_distance,
)
from .interaction import estimate_hand
from .pose import PoseEstimator
from .spatial import project
from .tracking import arm_outside_body
from .types import FIST_ANCHOR_MAX_AGE_S, WRIST_DEPTH_HOLE_REASONS, FistAnchor, FrameTimeout, Joint3D, Landmark, RGBDFrame, SkeletonFrame


HAND_SCHEDULES = ("on-demand", "every-frame")
HAND_RETRY_S = .18
HAND_REACQUIRE_RETRY_S = .065
MAX_REACQUIRED_FOREARM_LENGTH_M = .48
CROSSING_IDENTITY_MAX_AGE_S = .24
WRIST_REACQUISITION_REASONS = {
    "invalid_depth", "insufficient_depth", "outside_person", "depth_discontinuity", "wrist_surface_ambiguous",
}
WRIST_RESAMPLE_MAX_AGE_S = .085


def coherent_wrist_surface(wrist, fist, elbow):
    offset = wrist - fist
    return (.025 <= np.linalg.norm(offset) <= .115 and abs(offset[2]) <= .095
            and .10 <= np.linalg.norm(wrist - elbow) <= .45)


@dataclass(frozen=True)
class _WristElbowTrack:
    frame: RGBDFrame
    wrist_m: np.ndarray
    elbow_m: np.ndarray
    forearm_length_m: float
    origin_at_s: float


@dataclass(frozen=True)
class _FistCapture:
    frame: RGBDFrame
    skeleton: SkeletonFrame
    landmarks: dict
    recent: dict
    forearms: dict
    mask: np.ndarray | None
    crossing_reference: tuple[RGBDFrame, dict[str, FistAnchor]] | None = None
    wrist_crop: tuple[str, Landmark, _WristElbowTrack] | None = None


class CameraPoseSource:
    def __init__(self, config, *, capture=None, estimator=None, metrics=None, hand_model=None,
                 hand_schedule="on-demand", measure_fist_centers=False, background_fist_centers=False,
                 recognition=None):
        if hand_schedule not in HAND_SCHEDULES:
            raise ValueError("Unknown hand model schedule")
        if measure_fist_centers and hand_model is None:
            raise ValueError("Fist-center measurements require Hand Landmarker")
        if background_fist_centers and not measure_fist_centers:
            raise ValueError("Background hand inference requires fist-center measurements")
        self.config = config
        self.metrics = metrics
        self.recognition = recognition
        self.capture = self.estimator = None
        self.hand_estimator = None
        self.hand_schedule = ("background" if background_fist_centers else
                              "every-frame" if measure_fist_centers else hand_schedule)
        self._fist_center_quality = ({hand: Counter() for hand in ("left", "right")}
                                     if measure_fist_centers else {})
        self.last_rgbd = None
        self.last_landmarks = {}
        self.last_wrist_sources = {}
        self._wrist_anchors = {}
        self._hand_failures = {}
        self._hand_schedule_counts = Counter()
        self._previous_skeleton = None
        self._fist_executor = None
        self._fist_future = None
        self._fist_capture = None
        self._crossing_anchors = {}
        self._crossing_rgbd = None
        self._fist_failure = None
        self._next_fist_side = WRISTS[0]
        self._previous_fist_region = None
        self._same_fist_region_jobs = 0
        self._reacquisition_wrist_anchors = {}
        self._wrist_elbow_tracks = {}
        self._depth_anchors = {}
        self._depth_foreground = (DepthForeground(config)
                                  if config.depth_foreground_recovery and config.fusion_mode == "masked" else None)
        self._motion_wrists = {}
        self._nearby_depth_anchors = {}
        self._last_input_t = None
        self._quality_frames = 0
        self._hand_quality = {h: Counter() for h in ('left', 'right')}
        self.actions = []
        try:
            self.capture = capture if capture is not None else GeminiSource(config)
            self.estimator = estimator if estimator is not None else PoseEstimator(config)
            if hand_model is not None:
                self.hand_estimator = HandEstimator(hand_model)
            if background_fist_centers:
                self._fist_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="depthstrike-fist")
        except BaseException:
            self.close()
            raise

    def _clear_depth_history(self):
        if self.recognition is not None:
            self.recognition.reset()
        self._depth_anchors.clear()
        if self._depth_foreground is not None:
            self._depth_foreground.anchors.clear()
        self._motion_wrists.clear()
        self._nearby_depth_anchors.clear()
        self._reacquisition_wrist_anchors.clear()
        self._wrist_elbow_tracks.clear()
        self._previous_fist_region = None
        self._same_fist_region_jobs = 0
        self._wrist_anchors.clear()
        self._hand_failures.clear()
        self._previous_skeleton = None
        self._fist_capture = None
        self._crossing_anchors.clear()
        self._crossing_rgbd = None

    def begin_sample(self, metrics):
        """Measure from the next frame after an unrecorded camera preview."""
        self.metrics = metrics
        self._clear_depth_history()
        if self._depth_foreground is not None:
            self._depth_foreground.reset()
            self._depth_foreground.counts.clear()
        self._last_input_t = None
        self._quality_frames = 0
        self._hand_schedule_counts.clear()
        for counts in self._hand_quality.values():
            counts.clear()
        for counts in self._fist_center_quality.values():
            counts.clear()
        if self.recognition is not None:
            for counts in self.recognition.counts.values():
                counts.clear()

    def handle_action(self, action, *, paused=False):
        if self.recognition is not None and action in {"reset", "recalibrate", "pause", "tracking_lost"}:
            self.recognition.reset()
        if self._depth_foreground is not None:
            if action == "reset":
                self._depth_foreground.reset()
            elif action in {"pause", "tracking_lost"}:
                self._depth_foreground.anchors.clear()
        if action == "reset" or (action in {"pause", "tracking_lost"} and (
                self.config.guide_wrist_depth_gaps or self.config.prioritize_lost_wrist
                or self.config.resample_tracked_wrist_depth)):
            self._clear_depth_history()
        elif action in {"pause", "tracking_lost"}:
            self._motion_wrists.clear()

    def read(self):
        try:
            return self._read()
        except FrameTimeout:
            if self.recognition is not None:
                self.recognition.reset()
            if self._depth_foreground is not None:
                self._depth_foreground.anchors.clear()
            self._motion_wrists.clear()
            self._nearby_depth_anchors.clear()
            self._reacquisition_wrist_anchors.clear()
            self._wrist_elbow_tracks.clear()
            self._wrist_anchors.clear()
            self._hand_failures.clear()
            self._fist_capture = None
            self._crossing_anchors.clear()
            self._crossing_rgbd = None
            if self.config.depth_recovery_requires_continuity:
                self._clear_depth_history()
                self._last_input_t = None
                self.last_rgbd = None
                self.last_landmarks = {}
                self.last_wrist_sources = {}
                self.actions = []
            raise

    def _read(self):
        with self.metrics.measure("capture") if self.metrics else nullcontext():
            frame = self.capture.read()
        if frame is None:
            return None
        self.actions = list(getattr(self.capture, "actions", ()))
        strict = self.config.depth_recovery_requires_continuity
        previous = self._previous_skeleton
        time_break = (self._last_input_t is not None
                      and not 0 < frame.timestamp_s - self._last_input_t <= self.config.max_track_gap_s)
        replay_break = bool({"reset", "recalibrate"}.intersection(self.actions)) or (strict and "tracking_lost" in self.actions)
        frame_break = ((strict or self.hand_estimator is not None) and previous is not None
                       and frame.frame_id != previous.frame_id + 1)
        intrinsics_changed = self.last_rgbd is not None and frame.intrinsics != self.last_rgbd.intrinsics
        if self._depth_foreground is not None and (
                intrinsics_changed or {"reset", "recalibrate"}.intersection(self.actions)
                or (self._last_input_t is not None and not 0 < frame.timestamp_s - self._last_input_t <= 1.)):
            self._depth_foreground.reset()
        guidance_break = ((self.config.guide_wrist_depth_gaps or self.config.prioritize_lost_wrist
                           or self.config.resample_tracked_wrist_depth)
                          and ("pause" in self.actions or "tracking_lost" in self.actions or intrinsics_changed))
        if time_break or replay_break or frame_break or guidance_break:
            self._clear_depth_history()
        if "pause" in self.actions or intrinsics_changed:
            self._motion_wrists.clear()
        self._last_input_t = frame.timestamp_s
        horizon = min(self.config.depth_recovery_s, self.config.max_track_gap_s)
        self._depth_anchors = {name: anchor for name, anchor in self._depth_anchors.items()
                               if 0 < frame.timestamp_s-anchor[0] <= horizon+1e-9}
        self.last_rgbd = frame
        with self.metrics.measure("pose") if self.metrics else nullcontext():
            pose_landmarks = self.estimator.detect(frame)
        self.last_landmarks = dict(pose_landmarks) if self.recognition is not None else pose_landmarks
        self.last_wrist_sources = {hand: "pose" for hand in self._hand_quality if f"{hand}_wrist" in self.last_landmarks}
        fusion = {"mask": getattr(self.estimator, "last_mask", None), "previous": self._previous_skeleton,
                  "depth_anchors": self._depth_anchors}
        with self.metrics.measure("fusion") if self.metrics else nullcontext():
            result = fuse_skeleton(frame, self.last_landmarks, self.config, **fusion)
        if self.hand_estimator is not None:
            result = self._supplement_wrists(frame, result, fusion)
        if self._depth_foreground is not None and not {"pause", "tracking_lost"}.intersection(self.actions):
            with self.metrics.measure("depth_foreground") if self.metrics else nullcontext():
                candidates = self._depth_foreground.recover(frame, self.last_landmarks, fusion["mask"], result)
                measured = {name: joint for name, joint in candidates.items()
                            if not self._arm_geometry_rejected(result.joints, name, joint)}
                if measured:
                    result = replace(result, joints={**result.joints, **measured})
                    self._depth_foreground.counts["resampled"] += len(measured)
                    self.last_wrist_sources.update({name.split("_", 1)[0]: "depth_foreground" for name in measured})
        if self.config.motion_wrist_depth_recovery and self.config.fusion_mode == "masked":
            result = self._recover_approaching_wrists(frame, result, fusion["mask"])
        if self.recognition is not None:
            if {"pause", "tracking_lost"}.intersection(self.actions):
                self.recognition.reset()
            else:
                candidates = self.recognition.recover(frame, pose_landmarks, fusion["mask"], result,
                                                      self._wrist_usable, self.metrics)
                if candidates:
                    result = replace(result, joints={**result.joints,
                                                     **{name: value[0] for name, value in candidates.items()}})
                    for name, (_, ray, method) in candidates.items():
                        self.last_landmarks[name] = ray
                        self.last_wrist_sources[name.split("_", 1)[0]] = method
        if self.config.guide_wrist_depth_gaps and not guidance_break and self.config.fusion_mode == "masked":
            hints = self._nearby_wrist_depths(frame, result, fusion["mask"])
            if hints:
                result = replace(result, nearby_wrist_depth_m=hints)
        if horizon > 0 and self.config.fusion_mode == 'masked':
            if strict:
                # A joint that failed fusion or pose detection must establish
                # a new measured surface before filling another center hole.
                self._depth_anchors = {name: anchor for name, anchor in self._depth_anchors.items()
                                       if name in result.joints and result.joints[name].is_observed}
            self._depth_anchors.update({name: (frame.timestamp_s, joint) for name, joint in result.joints.items()
                                       if joint.provenance == 'observed' and joint.is_observed})
        self._previous_skeleton = result
        self._quality_frames += 1
        for side, counts in self._fist_center_quality.items():
            joint = result.joints.get(f"{side}_fist_center")
            if joint is not None:
                counts["measured_3d" if joint.is_observed else joint.invalid_reason] += 1
            anchor = result.fist_anchors.get(side)
            if anchor is not None:
                key = "delayed_verified_wrist" if anchor.center_m is None else "delayed_measured_3d"
                counts[key] += 1
        for hand, counts in self._hand_quality.items():
            name = f'{hand}_wrist'
            point, joint = self.last_landmarks.get(name), result.joints.get(name)
            detector = self.last_wrist_sources.get(hand, "pose")
            if point is None:
                counts['pose_missing'] += 1
            elif not self.config.confidence_threshold <= point.confidence <= 1.:
                counts[f'{detector}_low_confidence'] += 1
            elif not (0 <= point.u < 1 and 0 <= point.v < 1):
                counts[f'{detector}_out_of_frame'] += 1
            else:
                counts[f'{detector}_confident'] += 1
                if joint is not None and joint.is_observed:
                    counts['measured_3d'] += 1
                    if joint.provenance in ('depth_patch', 'hand_surface'):
                        counts[joint.provenance] += 1
                else:
                    counts['fusion_'+((joint.invalid_reason or 'invalid_depth') if joint is not None else 'missing_joint')] += 1
        return result

    def _nearby_wrist_depths(self, frame, result, mask):
        self._nearby_depth_anchors = {side: anchor for side, anchor in self._nearby_depth_anchors.items()
                                      if 0 < frame.timestamp_s - anchor.timestamp_s <= .105}
        for side, anchor in result.fist_anchors.items():
            if anchor.crossing_verified:
                self._nearby_depth_anchors.pop(side, None)
            elif anchor.wrist_independent and anchor.center_m is not None and 0 < frame.timestamp_s - anchor.timestamp_s <= .105:
                self._nearby_depth_anchors[side] = anchor
        previous = self._previous_skeleton
        if previous is None or frame.frame_id != previous.frame_id + 1 or mask is None:
            return {}
        if not .015 <= frame.timestamp_s - previous.timestamp_s <= .065:
            return {}
        hints = {}
        for side, anchor in self._nearby_depth_anchors.items():
            name = f"{side}_wrist"
            old = previous.joints.get(name)
            current = result.joints.get(name)
            point = self.last_landmarks.get(name)
            other = "right_wrist" if side == "left" else "left_wrist"
            if (old is None or not old.is_observed or current is None or current.invalid_reason not in WRIST_DEPTH_HOLE_REASONS
                    or not usable(point, .93) or not self.config.min_depth_m <= anchor.wrist_m[2] <= self.config.max_depth_m):
                continue
            x, y = project([anchor.wrist_m], frame.intrinsics)[0]
            seed = Landmark(float(x) / frame.intrinsics.width, float(y) / frame.intrinsics.height, .90)
            if not usable(seed, .90) or not matches_wrist_ray(seed, point, self.last_landmarks.get(other)):
                continue
            depth = nearby_wrist_depth(frame, self.config, point, mask, anchor.wrist_m[2])
            if depth is not None and .018 <= old.position[2] - depth <= .14:
                hints[side] = depth
        for side in ("left", "right"):
            name, elbow_name = f"{side}_wrist", f"{side}_elbow"
            wrist, elbow = result.joints.get(name), result.joints.get(elbow_name)
            point = self.last_landmarks.get(name)
            if (wrist is None or wrist.invalid_reason != "wrist_surface_ambiguous"
                    or elbow is None or not elbow.is_observed or elbow.depth_quality < .70
                    or self._arm_geometry_rejected(result.joints, elbow_name, elbow)
                    or not usable(point, .88) or not self._wrist_on_separate_side(point, name, self.last_landmarks)):
                continue
            depth = forearm_wrist_depth(frame, self.config, point, elbow.position, mask)
            if depth is not None:
                hints[side] = depth
        return hints

    def accept_tracked_wrists(self, tracked):
        if (self._depth_foreground is None and not self.config.motion_wrist_depth_recovery
                and not self._wrist_elbow_tracks):
            return
        raw = self._previous_skeleton
        if tracked is None or raw is None or (tracked.frame_id, tracked.timestamp_s) != (raw.frame_id, raw.timestamp_s):
            self._motion_wrists.clear()
            self._wrist_elbow_tracks.clear()
            if self._depth_foreground is not None:
                self._depth_foreground.anchors.clear()
            return
        if self._depth_foreground is not None:
            self._depth_foreground.confirm(raw, tracked)
        for name in WRISTS:
            accepted = tracked.joints.get(name)
            confirmed = accepted is not None and accepted.is_observed
            if not confirmed:
                self._wrist_elbow_tracks.pop(name, None)
            if not self.config.motion_wrist_depth_recovery:
                continue
            joint = raw.joints.get(name)
            if (joint is not None and joint.is_observed and joint.provenance == "observed"
                    and joint.confidence >= .90 and joint.depth_quality >= .65 and confirmed):
                last = self._motion_wrists.get(name, ())[-1:]
                self._motion_wrists[name] = last + ((raw.frame_id, raw.timestamp_s, joint.position),)
            else:
                self._motion_wrists.pop(name, None)

    def _recover_approaching_wrists(self, frame, baseline, mask):
        updates = {}
        for name, other in zip(WRISTS, reversed(WRISTS)):
            joint = baseline.joints.get(name)
            if joint is None or joint.invalid_reason not in WRIST_DEPTH_HOLE_REASONS:
                continue
            wrist, competing = self.last_landmarks.get(name), self.last_landmarks.get(other)
            if not usable(wrist, .90):
                continue
            if usable(competing, .70) and np.hypot(wrist.u - competing.u, wrist.v - competing.v) < OTHER_WRIST_CLEARANCE:
                continue
            sample = recover_approaching_wrist(frame, self.config, wrist, mask, self._motion_wrists.get(name, ()))
            if sample is not None and not self._arm_geometry_rejected(baseline.joints, name, sample):
                updates[name] = sample
                self.last_wrist_sources[name.split("_", 1)[0]] = "pose_motion_depth"
        return replace(baseline, joints={**baseline.joints, **updates}) if updates else baseline

    def _wrist_depth_ready(self, frame, point):
        # A small same-frame probe can reopen an unsuccessful attempt as soon as depth returns.
        height, width = frame.depth_m.shape
        y = min(round(point.v * height), height - 1)
        x = min(round(point.u * width), width - 1)
        patch = frame.depth_m[max(0, y-1):y+2, max(0, x-1):x+2]
        return np.count_nonzero((patch >= self.config.min_depth_m) & (patch <= self.config.max_depth_m)) >= 4

    def _arm_geometry_rejected(self, joints, name, joint):
        return (self.config.intercept_stable_upper_body and joint.is_observed
                and arm_outside_body(self.config, joints, name, joint.position))

    def _wrist_usable(self, joints, name):
        joint = joints.get(name)
        return joint is not None and joint.is_observed and not self._arm_geometry_rejected(joints, name, joint)

    def _supplement_wrists(self, frame, baseline, fusion):
        confidence = self.config.confidence_threshold
        stamp = frame.timestamp_s
        self._wrist_anchors = {name: (at, point) for name, (at, point) in self._wrist_anchors.items() if stamp - at <= .25}
        recent = {name: point for name, (_, point) in self._wrist_anchors.items()}
        missing = [name for name in WRISTS if not self._wrist_usable(baseline.joints, name)]
        suspect = {name for name in missing if name in baseline.joints and baseline.joints[name].is_observed}
        anchors = {}
        forearms = {}
        for name in missing:
            current = self.last_landmarks.get(name)
            if usable(current, confidence):
                anchors[name] = current
                continue
            if name in recent:
                anchors[name] = recent[name]
            # A returning wrist can move beyond its old image region before that anchor expires.
            side = name.split("_", 1)[0]
            shoulder, elbow = f"{side}_shoulder", f"{side}_elbow"
            if all(key in baseline.joints and baseline.joints[key].is_observed for key in (shoulder, elbow)):
                search = forearm_search(self.last_landmarks.get(shoulder), self.last_landmarks.get(elbow), confidence)
                if search is not None:
                    forearms[name] = search
        search_names = anchors.keys() | forearms.keys()
        policy = "background" if self.hand_schedule == "background" else "inferred"
        if self.hand_schedule == "on-demand":
            self._hand_failures = {name: failure for name, failure in self._hand_failures.items() if name in search_names}
            if not missing:
                policy = "measured_skip"
            elif not search_names:
                policy = "no_anchor_skip"
            else:
                due = any(self._hand_search_due(frame, name, anchors.get(name), name in forearms)
                          for name in search_names)
                if not due:
                    policy = "cooldown_skip"
        self._hand_schedule_counts[policy] += 1
        result = baseline
        if self.hand_schedule == "background":
            result = self._background_fists(frame, baseline, recent, forearms, fusion["mask"])
            if self._wrist_elbow_tracks:
                with self.metrics.measure("wrist_continuation") if self.metrics else nullcontext():
                    result = self._continue_wrist_elbow_tracks(frame, result, fusion["mask"])
        elif policy == "inferred":
            self._hand_schedule_counts["geometry_retry"] += len(suspect)
            remaining = missing
            geometry_cropped = set()
            if self.hand_schedule == "on-demand":
                detect_regions = getattr(self.hand_estimator, "detect_regions", None)
                regions = [hand_search_region(frame, anchors.get(name), forearms.get(name))
                           for name in missing if name in search_names]
                if regions and detect_regions is not None:
                    # These wrists have a usable image anchor. Global search adds latency
                    # without making a distant hand a valid replacement.
                    geometry_cropped = suspect & search_names
                    with self.metrics.measure("hand") if self.metrics else nullcontext():
                        candidates = detect_regions(frame, regions)
                    with self.metrics.measure("hand_fusion") if self.metrics else nullcontext():
                        result = self._apply_hand_candidates(
                            frame, result, candidates, recent, remaining, forearms, fusion,
                        )
                    self._hand_schedule_counts["crop_attempts"] += 1
                    remaining = [name for name in missing if not self._wrist_usable(result.joints, name)]
            full_search = [name for name in remaining if name not in geometry_cropped]
            if full_search or self.hand_schedule == "every-frame":
                with self.metrics.measure("hand") if self.metrics else nullcontext():
                    candidates = (self._detect_fist_regions(frame, recent, forearms) if self._fist_center_quality
                                  else self.hand_estimator.detect(frame))
                recovered = [self.last_landmarks[name] for name in missing if name not in remaining]
                if recovered:
                    candidates = [candidate for candidate in candidates if all(
                        np.hypot(candidate.wrist.u - point.u, candidate.wrist.v - point.v) > .035
                        for point in recovered)]
                with self.metrics.measure("hand_fusion") if self.metrics else nullcontext():
                    result = self._apply_hand_candidates(
                        frame, result, candidates, recent, full_search, forearms, fusion,
                    )
            if self.hand_schedule == "on-demand":
                for name in search_names:
                    if self._wrist_usable(result.joints, name):
                        self._hand_failures.pop(name, None)
                    else:
                        ready = name in anchors and self._wrist_depth_ready(frame, anchors[name])
                        self._hand_failures[name] = (stamp, ready)
            self._hand_schedule_counts["geometry_recovered"] += sum(self._wrist_usable(result.joints, name) for name in suspect)
        for name in WRISTS:
            point = self.last_landmarks.get(name)
            if usable(point, confidence):
                self._wrist_anchors[name] = (stamp, point)
        return result

    def _detect_fist_regions(self, frame, recent, forearms):
        crossing = self._crossing_crop(frame)
        if crossing is not None:
            candidates = self._infer_fists(frame, [crossing])
            if len(candidates) >= 2:
                return candidates
        return self._infer_fists(frame, list(self._fist_regions(frame, recent, forearms).values()))

    def _crossing_crop(self, frame):
        if getattr(self.hand_estimator, "detect_regions", None) is None:
            return None
        return crossing_search_region(frame, self.last_landmarks, self.config.confidence_threshold)

    def _fist_regions(self, frame, recent, forearms):
        regions = {}
        if getattr(self.hand_estimator, "detect_regions", None) is not None:
            for name in WRISTS:
                point = self.last_landmarks.get(name)
                anchor = point if usable(point, self.config.confidence_threshold) else recent.get(name)
                region = hand_search_region(frame, anchor, forearms.get(name))
                if region is not None:
                    regions[name] = region
            if regions:
                self._hand_schedule_counts["fist_crop_attempts"] += 1
        return regions

    def _infer_fists(self, frame, regions):
        if regions:
            return self.hand_estimator.detect_regions(frame, regions)
        return self.hand_estimator.detect(frame)

    def _priority_fist_side(self, frame, baseline, regions):
        previous = self._previous_skeleton
        if (not self.config.prioritize_lost_wrist or previous is None or len(regions) != 2
                or frame.frame_id != previous.frame_id + 1 or not 0 < frame.timestamp_s - previous.timestamp_s <= .085):
            return None
        left, right = (self.last_landmarks.get(name) for name in WRISTS)
        if (not all(usable(point, .72) for point in (left, right))
                or np.hypot(left.u - right.u, left.v - right.v) < .10):
            return None
        shoulders = [self.last_landmarks.get(f"{side}_shoulder") for side in ("left", "right")]
        if (all(usable(point, .72) for point in shoulders)
                and (shoulders[0].u - shoulders[1].u) * (left.u - right.u) <= 0):
            return None
        for name, other in zip(WRISTS, reversed(WRISTS)):
            old = previous.joints.get(name)
            joint = baseline.joints.get(name)
            if (old is not None and old.invalid_reason in WRIST_REACQUISITION_REASONS and joint is not None
                    and (joint.is_observed or joint.invalid_reason in WRIST_REACQUISITION_REASONS)
                    and self._wrist_usable(baseline.joints, other)
                    and (name != self._previous_fist_region or self._same_fist_region_jobs < 2)):
                return name
        return None

    def _background_fists(self, frame, baseline, recent, forearms, mask):
        if self._fist_failure is not None:
            return baseline
        if self._fist_future is not None and not self._fist_future.done():
            self._hand_schedule_counts["background_busy"] += 1
            return self._guard_crossing_wrists(baseline)
        result = baseline
        completed_capture = None
        if self._fist_future is not None:
            capture = self._fist_capture
            try:
                candidates = self._fist_future.result()
            except Exception as exc:
                self._fist_failure = f"{type(exc).__name__}: {exc}"
                self._hand_schedule_counts["background_failed"] += 1
                self._fist_future = self._fist_capture = None
                return baseline
            self._fist_future = self._fist_capture = None
            if (capture is not None and capture.frame.intrinsics == frame.intrinsics
                    and 0 < frame.timestamp_s - capture.frame.timestamp_s <= FIST_ANCHOR_MAX_AGE_S + 1.e-9):
                if capture.wrist_crop is None:
                    with self.metrics.measure("hand_fusion") if self.metrics else nullcontext():
                        result = replace(baseline, fist_anchors=self._fuse_fist_anchors(capture, candidates))
                completed_capture = capture
                if len(result.fist_anchors) == 2 and all(anchor.crossing_verified for anchor in result.fist_anchors.values()):
                    self._crossing_anchors = dict(result.fist_anchors)
                    self._crossing_rgbd = capture.frame
                    self._hand_schedule_counts["background_crossed_pair"] += 1
                    if capture.crossing_reference is not None:
                        self._hand_schedule_counts["background_crossed_pair_refreshed"] += 1
                self._hand_schedule_counts["background_completed"] += 1
            else:
                self._hand_schedule_counts["background_discarded"] += 1
        crop = self._crossing_refresh_regions(frame, baseline)
        reference = None
        wrist_crop = None
        side = None
        if crop:
            reference = self._crossing_rgbd, dict(self._crossing_anchors)
            self._hand_schedule_counts["background_crossed_pair_refresh_attempt"] += 1
        else:
            crossing = self._crossing_crop(frame)
            regions = self._fist_regions(frame, recent, forearms)
            preferred = self._priority_fist_side(frame, baseline, regions)
            if preferred is not None:
                side = preferred
                self._hand_schedule_counts["background_reacquisition_priority"] += 1
            elif crossing is not None:
                crop = (crossing,)
            elif regions:
                side = self._next_fist_side if self._next_fist_side in regions else next(iter(regions))
            if side is not None:
                self._next_fist_side = WRISTS[1] if side == WRISTS[0] else WRISTS[0]
                crop = (regions[side],)
                # Recenter the scheduled crop only after keeping its original side and crossing priority.
                if crossing is None and self.config.resample_tracked_wrist_depth:
                    wrist_crop = self._tracked_wrist_crop(frame, baseline, mask, side)
                    if wrist_crop is not None:
                        crop = (hand_search_region(frame, wrist_crop[1], None),)
                        self._hand_schedule_counts["background_wrist_crop_attempted"] += 1
        self._same_fist_region_jobs = (self._same_fist_region_jobs + 1 if side == self._previous_fist_region
                                       else 1) if side is not None else 0
        self._previous_fist_region = side
        snapshot = replace(frame, color_rgb=frame.color_rgb.copy(), depth_m=frame.depth_m.copy())
        self._fist_capture = _FistCapture(snapshot, baseline, dict(self.last_landmarks), recent, forearms,
                                          None if mask is None else mask.copy(), reference, wrist_crop)
        self._fist_future = self._fist_executor.submit(self._infer_fists, snapshot, crop)
        self._hand_schedule_counts["background_submitted"] += 1
        result = self._guard_crossing_wrists(result)
        if self.config.resample_tracked_wrist_depth and completed_capture is not None:
            with self.metrics.measure("wrist_resample") if self.metrics else nullcontext():
                if result.fist_anchors:
                    result = self._resample_current_wrists(completed_capture.frame, frame, result, mask)
                if completed_capture.crossing_reference is None and candidates:
                    result = self._remeasure_wrist_with_elbow(completed_capture, candidates, frame, result, mask)
        return result

    def _tracked_wrist_crop(self, frame, baseline, mask, name):
        track = self._wrist_elbow_tracks.get(name)
        if (mask is None or track is None or frame.intrinsics != track.frame.intrinsics
                or frame.frame_id != track.frame.frame_id + 1
                or not 0 < frame.timestamp_s - track.frame.timestamp_s <= WRIST_RESAMPLE_MAX_AGE_S
                or frame.timestamp_s - track.origin_at_s > FIST_ANCHOR_MAX_AGE_S + 1.e-9):
            return None
        side = name.split("_", 1)[0]
        elbow_name = f"{side}_elbow"
        elbow = baseline.joints.get(elbow_name)
        wrist = baseline.joints.get(name)
        if (elbow is None or not elbow.is_observed or elbow.depth_quality < .70
                or self._arm_geometry_rejected(baseline.joints, elbow_name, elbow)
                or np.linalg.norm(elbow.position - track.elbow_m) > .10
                or wrist is None or (not wrist.is_observed and wrist.invalid_reason not in WRIST_REACQUISITION_REASONS)
                or (wrist.is_observed and
                    abs(np.linalg.norm(wrist.position - elbow.position) - track.forearm_length_m) < .065)):
            return None
        i = frame.intrinsics
        u, v = project([track.wrist_m], i)[0] / [i.width, i.height]
        point = Landmark(u, v, .90)
        pose = self.last_landmarks.get(name)
        if (self._wrist_on_separate_side(point, name, self.last_landmarks)
                and (not usable(pose, .75) or np.hypot(u - pose.u, v - pose.v) >= .10)):
            return name, point, track
        return None

    @staticmethod
    def _wrist_on_separate_side(wrist, name, landmarks):
        side = name.split("_", 1)[0]
        other = "right" if side == "left" else "left"
        shoulder = landmarks.get(f"{side}_shoulder")
        opposite = landmarks.get(f"{other}_shoulder")
        competing = landmarks.get(f"{other}_wrist")
        if not all(usable(point, .75) for point in (wrist, shoulder, opposite, competing)):
            return False
        width = shoulder.u - opposite.u
        center = (shoulder.u + opposite.u) * .5
        direction = 1. if width > 0. else -1.
        return (.075 <= abs(width) <= .50 and (wrist.u - center) * direction >= .03
                and (center - competing.u) * direction >= .03)

    def _remeasure_wrist_with_elbow(self, capture, candidates, current, baseline, mask):
        previous = capture.frame
        age = current.timestamp_s - previous.timestamp_s
        if (mask is None or previous.intrinsics != current.intrinsics
                or not 0 < age <= WRIST_RESAMPLE_MAX_AGE_S
                or not 1 <= current.frame_id - previous.frame_id <= 3):
            return baseline
        prior = None
        if capture.wrist_crop is not None:
            name, point, prior = capture.wrist_crop
            current_track = self._wrist_elbow_tracks.get(name)
            # The completed crop cannot revive a track invalidated while inference was running.
            if (current_track is None or current_track.origin_at_s != prior.origin_at_s
                    or current_track.frame.frame_id != current.frame_id - 1):
                return baseline
            other = WRISTS[1] if name == WRISTS[0] else WRISTS[0]
            found = [candidate for candidate in candidates if name == f"{candidate.side}_wrist"
                     and usable(candidate.wrist, .88)
                     and matches_wrist_ray(candidate.wrist, point, capture.landmarks.get(other))]
            matches = {name: found[0]} if len(found) == 1 else {}
        else:
            matches = match_hand_candidates(candidates, capture.landmarks, capture.recent,
                                            self.config.confidence_threshold, forearms=capture.forearms)
        updates = {}
        for name, candidate in matches.items():
            side = name.split("_", 1)[0]
            anchor = baseline.fist_anchors.get(side)
            incumbent = baseline.joints.get(name)
            if (candidate.side != side or self.last_wrist_sources.get(side) == "hand_flow"
                    or (anchor is not None and (anchor.crossing_verified or anchor.center_m is not None))
                    or incumbent is None or (not incumbent.is_observed
                        and incumbent.invalid_reason not in WRIST_REACQUISITION_REASONS)
                    or not usable(candidate.wrist, .88)
                    or not self._wrist_on_separate_side(candidate.wrist, name, capture.landmarks)):
                continue
            elbow_name = f"{side}_elbow"
            old_elbow = capture.skeleton.joints.get(elbow_name)
            elbow = baseline.joints.get(elbow_name)
            if any(joint is None or not joint.is_observed or joint.depth_quality < .70
                   or self._arm_geometry_rejected(joints, elbow_name, joint)
                   for joints, joint in ((capture.skeleton.joints, old_elbow), (baseline.joints, elbow))):
                continue
            seed = estimate_joint(candidate.wrist, previous, self.config, mask=capture.mask,
                                  wrist_surface=True, hand_points=candidate.palm)
            if (not seed.is_observed or seed.depth_quality < .85
                    or self._arm_geometry_rejected(capture.skeleton.joints, name, seed)):
                continue
            measured_length = np.linalg.norm(seed.position - old_elbow.position)
            if not .12 <= measured_length <= .42:
                continue
            length = measured_length if prior is None else prior.forearm_length_m
            if prior is not None:
                elapsed = previous.timestamp_s - prior.frame.timestamp_s
                if abs(measured_length - length) > .045 or np.linalg.norm(seed.position - prior.wrist_m) > .035 + 3. * elapsed:
                    continue
            if incumbent.is_observed and abs(np.linalg.norm(incumbent.position - elbow.position) - length) < .065:
                continue
            self._hand_schedule_counts["background_wrist_elbow_flow_attempted"] += 1
            track = _WristElbowTrack(previous, seed.position, old_elbow.position, length, previous.timestamp_s)
            sample = self._sample_wrist_elbow_track(track, current, baseline, mask, name, elbow)
            if sample is None:
                continue
            point, wrist = sample
            if incumbent.is_observed and np.linalg.norm(incumbent.position - wrist.position) < .075:
                continue
            self._save_wrist_elbow_track(name, track, current, wrist, elbow)
            updates[name] = wrist
            self.last_landmarks[name] = point
            self.last_wrist_sources[side] = "hand_flow"
            self._hand_schedule_counts["background_wrist_elbow_remeasured"] += 1
            if prior is not None:
                self._hand_schedule_counts["background_wrist_crop_refreshed"] += 1
        return replace(baseline, joints={**baseline.joints, **updates}) if updates else baseline

    def _sample_wrist_elbow_track(self, track, current, baseline, mask, name, elbow):
        points = track_hand_pair(track.frame, current, (track.wrist_m, track.elbow_m))
        if points is None or not self._wrist_on_separate_side(points[0], name, self.last_landmarks):
            return None
        i = current.intrinsics
        elbow_uv = project([elbow.position], i)[0] / [i.width, i.height]
        if np.linalg.norm(elbow_uv - (points[1].u, points[1].v)) > .025:
            return None
        age = current.timestamp_s - track.frame.timestamp_s
        wrist = estimate_joint(points[0], current, self.config, mask=mask, wrist_surface=True)
        if (not wrist.is_observed or wrist.depth_quality < .85
                or self._arm_geometry_rejected(baseline.joints, name, wrist)
                or np.linalg.norm(wrist.position - track.wrist_m) > .035 + 3. * age
                or abs(np.linalg.norm(wrist.position - elbow.position) - track.forearm_length_m) > .045):
            return None
        return points[0], replace(wrist, provenance="hand_surface")

    def _save_wrist_elbow_track(self, name, track, current, wrist, elbow):
        capture = self._fist_capture
        # The capture worker already owns a copy whenever it started on this frame.
        snapshot = (capture.frame if capture is not None and capture.frame.frame_id == current.frame_id
                    and capture.frame.timestamp_s == current.timestamp_s
                    else replace(current, color_rgb=current.color_rgb.copy()))
        self._wrist_elbow_tracks[name] = replace(track, frame=snapshot, wrist_m=wrist.position,
                                                elbow_m=elbow.position)

    def _continue_wrist_elbow_tracks(self, frame, baseline, mask):
        updates = {}
        for name, track in tuple(self._wrist_elbow_tracks.items()):
            if track.frame.frame_id == frame.frame_id:
                continue
            # A single disallowed frame ends this chain. A new hand crop may seed it again.
            del self._wrist_elbow_tracks[name]
            side = name.split("_", 1)[0]
            anchor = baseline.fist_anchors.get(side)
            age = frame.timestamp_s - track.frame.timestamp_s
            if (mask is None or track.frame.intrinsics != frame.intrinsics
                    or frame.frame_id != track.frame.frame_id+1 or not 0 < age <= WRIST_RESAMPLE_MAX_AGE_S
                    or frame.timestamp_s - track.origin_at_s > FIST_ANCHOR_MAX_AGE_S + 1.e-9
                    or self.last_wrist_sources.get(side) == "hand_flow"
                    or (anchor is not None and anchor.crossing_verified)):
                continue
            incumbent = baseline.joints.get(name)
            elbow_name = f"{side}_elbow"
            elbow = baseline.joints.get(elbow_name)
            if (incumbent is None or (not incumbent.is_observed
                        and incumbent.invalid_reason not in WRIST_REACQUISITION_REASONS)
                    or elbow is None or not elbow.is_observed or elbow.depth_quality < .70
                    or self._arm_geometry_rejected(baseline.joints, elbow_name, elbow)):
                continue
            self._hand_schedule_counts["background_wrist_elbow_continue_attempted"] += 1
            sample = self._sample_wrist_elbow_track(track, frame, baseline, mask, name, elbow)
            if sample is None:
                continue
            point, wrist = sample
            agrees = incumbent.is_observed and np.linalg.norm(incumbent.position - wrist.position) < .075
            if (incumbent.is_observed and not agrees
                    and abs(np.linalg.norm(incumbent.position - elbow.position) - track.forearm_length_m) < .065):
                continue
            self._save_wrist_elbow_track(name, track, frame, wrist, elbow)
            if not agrees:
                updates[name] = wrist
                self.last_landmarks[name] = point
                self.last_wrist_sources[side] = "hand_flow"
                self._hand_schedule_counts["background_wrist_elbow_continued"] += 1
        return replace(baseline, joints={**baseline.joints, **updates}) if updates else baseline

    def _resample_current_wrists(self, previous, current, baseline, mask):
        age = current.timestamp_s - previous.timestamp_s
        if (mask is None or previous.intrinsics != current.intrinsics or not 0 < age <= WRIST_RESAMPLE_MAX_AGE_S
                or not 1 <= current.frame_id - previous.frame_id <= 3):
            return baseline
        updates = {}
        for name, other in zip(WRISTS, reversed(WRISTS)):
            side = name.split("_", 1)[0]
            anchor = baseline.fist_anchors.get(side)
            if (anchor is None or not anchor.wrist_independent or anchor.center_m is None
                    or (anchor.frame_id, anchor.timestamp_s) != (previous.frame_id, previous.timestamp_s)):
                continue
            incumbent = baseline.joints.get(name)
            elbow = baseline.joints.get(f"{side}_elbow")
            if (incumbent is None or (not incumbent.is_observed and incumbent.invalid_reason not in WRIST_REACQUISITION_REASONS)
                    or elbow is None or not elbow.is_observed or elbow.depth_quality < .55
                    or self._arm_geometry_rejected(baseline.joints, f"{side}_elbow", elbow)):
                continue
            self._hand_schedule_counts["background_wrist_resample_attempted"] += 1
            points = track_hand_pair(previous, current, (anchor.wrist_m, anchor.center_m))
            if points is None or not matches_wrist_ray(points[0], self.last_landmarks.get(name), self.last_landmarks.get(other)):
                continue
            wrist, fist = (estimate_joint(point, current, self.config, mask=mask, wrist_surface=True) for point in points)
            if (not wrist.is_observed or wrist.depth_quality < .70 or not fist.is_observed or fist.depth_quality < .65
                    or not coherent_wrist_surface(wrist.position, fist.position, elbow.position)
                    or self._arm_geometry_rejected(baseline.joints, name, wrist)):
                continue
            motion = wrist.position - anchor.wrist_m
            # Similar image patches can remain after both depth samples jump behind an occluding hand.
            if (motion[2] > .06 + 2.5 * age or np.linalg.norm(motion) > .03 + 6. * age
                    or np.linalg.norm((wrist.position - fist.position) - np.subtract(anchor.wrist_m, anchor.center_m)) > .065
                    or (incumbent.is_observed and np.linalg.norm(incumbent.position - wrist.position) < .075)):
                continue
            fused = replace(wrist, provenance="hand_surface", depth_quality=min(wrist.depth_quality, fist.depth_quality))
            updates[name] = fused
            self.last_landmarks[name] = points[0]
            self.last_wrist_sources[side] = "hand_flow"
            self._hand_schedule_counts["background_wrist_resampled"] += 1
            if (fused.depth_quality >= .85 and elbow.depth_quality >= .70
                    and self._wrist_on_separate_side(points[0], name, self.last_landmarks)):
                length = np.linalg.norm(np.subtract(anchor.wrist_m, anchor.elbow_m))
                if (.12 <= length <= .42 and abs(np.linalg.norm(fused.position - elbow.position) - length) <= .045
                        and np.linalg.norm(np.subtract(elbow.position, anchor.elbow_m)) <= .10):
                    track = _WristElbowTrack(previous, np.asarray(anchor.wrist_m), np.asarray(anchor.elbow_m),
                                             length, previous.timestamp_s)
                    self._save_wrist_elbow_track(name, track, current, fused, elbow)
                    self._hand_schedule_counts["background_wrist_elbow_seeded_from_fist"] += 1
        return replace(baseline, joints={**baseline.joints, **updates}) if updates else baseline

    def _crossing_refresh_regions(self, frame, baseline):
        old = self._crossing_rgbd
        if (old is None or old.intrinsics != frame.intrinsics
                or not 0 < frame.timestamp_s - old.timestamp_s <= CROSSING_IDENTITY_MAX_AGE_S + 1.e-9
                or getattr(self.hand_estimator, "detect_regions", None) is None
                or not self._crossing_conflicts(baseline)):
            return ()
        i = frame.intrinsics
        wrists = [self._crossing_anchors[side].wrist_m for side in ("left", "right")]
        landmarks = [Landmark(x/i.width, y/i.height, 1.) for x, y in project(wrists, i)]
        if not all(usable(point, self.config.confidence_threshold) for point in landmarks):
            return ()
        regions = tuple(hand_search_region(frame, point, None) for point in landmarks)
        return regions if regions[0] != regions[1] else ()

    def _guard_crossing_wrists(self, frame):
        if not self._crossing_anchors:
            return frame
        age = frame.timestamp_s - self._crossing_anchors["left"].timestamp_s
        if age > CROSSING_IDENTITY_MAX_AGE_S + 1.e-9:
            self._crossing_anchors.clear()
            self._crossing_rgbd = None
            return frame
        conflicting = self._crossing_conflicts(frame)
        if not conflicting:
            return frame
        if age > FIST_ANCHOR_MAX_AGE_S + 1.e-9:
            # An older pair can veto a reciprocal swap only while both wrist
            # surfaces are corroborated in the current image and depth frame.
            if len(conflicting) != 2 or not self._crossing_pair_still_visible(frame):
                return frame
            self._hand_schedule_counts["background_crossed_pair_corroborated"] += 1
        joints = dict(frame.joints)
        for name in conflicting:
            joints[name] = Joint3D(None, invalid_reason="hand_crossing_identity")
            self.last_landmarks.pop(name, None)
            self.last_wrist_sources[name.split("_", 1)[0]] = "hand_crossing_pending"
            self._hand_schedule_counts["background_crossed_wrist_withheld"] += 1
        return replace(frame, joints=joints)

    def _crossing_conflicts(self, frame):
        conflicts = []
        for side, other in (("left", "right"), ("right", "left")):
            name = f"{side}_wrist"
            wrist = frame.joints.get(name)
            if wrist is None or not wrist.is_observed:
                continue
            expected = self._crossing_anchors[side].wrist_m
            competing = self._crossing_anchors[other].wrist_m
            own_distance = np.linalg.norm(wrist.position - expected)
            wrong_distance = np.linalg.norm(wrist.position - competing)
            if wrong_distance <= .12 and own_distance - wrong_distance >= .08:
                conflicts.append(name)
        return conflicts

    def _crossing_pair_still_visible(self, frame):
        capture, current = self._crossing_rgbd, self.last_rgbd
        if (capture is None or current is None or capture.intrinsics != current.intrinsics
                or (current.frame_id, current.timestamp_s) != (frame.frame_id, frame.timestamp_s)):
            return False
        if any(frame.joints[name].depth_quality < .70 for name in WRISTS):
            return False
        wrists = [self._crossing_anchors[side].wrist_m for side in ("left", "right")]
        return self._crossing_wrist_patch_matches(capture, current, wrists) is not None

    @staticmethod
    def _crossing_wrist_patch_matches(capture, current, wrists):
        import cv2

        intrinsics = current.intrinsics
        pixels = project(wrists, intrinsics)
        patch = max(4, round(.019 * intrinsics.width))
        search = round(.05 * intrinsics.width)
        extent = patch + search
        depth_radius = max(1, round(.008 * intrinsics.width))
        if np.linalg.norm(pixels[0] - pixels[1]) <= 2 * patch:
            return None
        matches = []
        for (x, y), wrist in zip(np.rint(pixels).astype(int), wrists):
            if not (extent <= x < intrinsics.width - extent and extent <= y < intrinsics.height - extent):
                return None
            old = capture.color_rgb[y-patch:y+patch+1, x-patch:x+patch+1]
            recent = current.color_rgb[y-extent:y+extent+1, x-extent:x+extent+1]
            template = cv2.cvtColor(old, cv2.COLOR_RGB2GRAY)
            if template.std() < 12.:
                return None
            scores = cv2.matchTemplate(cv2.cvtColor(recent, cv2.COLOR_RGB2GRAY), template, cv2.TM_CCOEFF_NORMED)
            _, best, _, (u, v) = cv2.minMaxLoc(scores)
            if best < .90:
                return None
            px, py = x + u - search, y + v - search
            depth = current.depth_m[py-depth_radius:py+depth_radius+1, px-depth_radius:px+depth_radius+1]
            if np.mean(np.abs(depth - wrist[2]) <= .075) < .60:
                return None
            matches.append((px, py))
        return matches

    def _refresh_crossed_wrist_observations(self, capture, candidates):
        credible = [candidate for candidate in candidates
                    if usable(candidate.wrist, max(.83, self.config.confidence_threshold))]
        if len(credible) != 2 or {candidate.side for candidate in credible} != {"left", "right"}:
            return None
        frame = capture.frame
        old, anchors = capture.crossing_reference
        reference = [anchors[side].wrist_m for side in ("left", "right")]
        matches = self._crossing_wrist_patch_matches(old, frame, reference)
        if matches is None:
            return None
        assigned = {f"{candidate.side}_wrist": candidate for candidate in credible}
        i = frame.intrinsics
        for name, own, other in zip(WRISTS, matches, reversed(matches)):
            wrist = assigned[name].wrist
            position = np.array([wrist.u * i.width, wrist.v * i.height])
            near = np.linalg.norm(position - own)
            if near > .055 * i.width or np.linalg.norm(position - other) - near < .035 * i.width:
                return None
        measured = self._measure_crossed_wrists(frame, capture.skeleton, assigned, capture.mask, require_centers=False)
        if measured is None:
            return None
        fused, centers = measured
        if any(np.linalg.norm(fused[name].position - point) > .10 for name, point in zip(WRISTS, reference)):
            return None
        return assigned, fused, centers

    def _fuse_fist_anchors(self, capture, candidates):
        confidence = self.config.confidence_threshold
        if capture.crossing_reference is not None:
            crossed = self._refresh_crossed_wrist_observations(capture, candidates)
            if crossed is None:
                return {}
        else:
            crossed = self._crossed_wrist_observations(capture.frame, capture.skeleton, candidates,
                                                      capture.landmarks, capture.mask)
        if crossed is None:
            assigned = match_hand_candidates(candidates, capture.landmarks, capture.recent,
                                             confidence, forearms=capture.forearms)
        else:
            assigned, corrected, centers = crossed
        anchors = {}
        for name, candidate in assigned.items():
            frame = capture.frame
            center = (centers.get(name.replace("_wrist", "_fist_center")) if crossed is not None
                      else estimate_fist_center(candidate.knuckles, frame, self.config, mask=capture.mask))
            side = name.split("_", 1)[0]
            if center is None or (center.is_observed and center.depth_quality >= .55):
                joints = capture.skeleton.joints
                references = []
                for key in (name, f"{side}_elbow"):
                    joint = corrected.get(key, joints.get(key)) if crossed is not None else joints.get(key)
                    valid = (joint is not None and joint.is_observed and joint.confidence >= confidence
                             and joint.depth_quality >= .55 and not self._arm_geometry_rejected(joints, key, joint))
                    references.append(tuple(joint.position) if valid else None)
                wrist, elbow = references
                independent = None
                if self.config.independent_fist_wrist_anchors and crossed is None and center is not None and elbow is not None:
                    if wrist is None or np.linalg.norm(center.position - wrist) > .14:
                        independent = self._independent_wrist(capture, name, candidate, center, elbow)
                if independent is not None:
                    wrist = independent
                    self._hand_schedule_counts["background_independent_wrist"] += 1
                anchors[side] = FistAnchor(frame.frame_id, frame.timestamp_s, None if center is None else center.position, wrist, elbow,
                                           crossing_verified=crossed is not None, wrist_independent=independent is not None)
                if self.config.prioritize_lost_wrist:
                    if crossed is not None:
                        self._reacquisition_wrist_anchors.pop(side, None)
                    elif independent is not None:
                        self._reacquisition_wrist_anchors[side] = anchors[side]
            elif self.config.prioritize_lost_wrist and crossed is None:
                anchor = self._confirm_wrist_without_fist(capture, name, candidate, self._reacquisition_wrist_anchors.get(side))
                if anchor is not None:
                    anchors[side] = anchor
                    self._hand_schedule_counts["background_reacquired_wrist_only"] += 1
        return anchors

    def _independent_wrist(self, capture, name, candidate, center, elbow):
        wrist = self._independent_wrist_measurement(capture, name, candidate)
        if wrist is None or not coherent_wrist_surface(wrist.position, center.position, elbow):
            return None
        return tuple(wrist.position)

    def _independent_wrist_measurement(self, capture, name, candidate):
        side = name.split("_", 1)[0]
        point = candidate.wrist
        other = "right_wrist" if side == "left" else "left_wrist"
        if (candidate.side != side or not usable(point, .83)
                or not matches_wrist_ray(point, capture.landmarks.get(name), capture.landmarks.get(other))):
            return None
        wrist = estimate_joint(point, capture.frame, self.config, mask=capture.mask,
                               wrist_surface=True, hand_points=candidate.palm)
        if (not wrist.is_observed or wrist.depth_quality < .70
                or self._arm_geometry_rejected(capture.skeleton.joints, name, wrist)):
            return None
        return wrist

    def _confirm_wrist_without_fist(self, capture, name, candidate, previous):
        frame = capture.frame
        if previous is None or not (0 < frame.timestamp_s - previous.timestamp_s <= .25 + 1.e-9):
            return None
        side = name.split("_", 1)[0]
        elbow_name = f"{side}_elbow"
        joints = capture.skeleton.joints
        elbow = joints.get(elbow_name)
        incumbent = joints.get(name)
        if (elbow is None or not elbow.is_observed or elbow.depth_quality < .70
                or elbow.confidence < self.config.confidence_threshold or self._arm_geometry_rejected(joints, elbow_name, elbow)
                or incumbent is None or (not incumbent.is_observed and incumbent.invalid_reason not in WRIST_REACQUISITION_REASONS)):
            return None
        wrist = self._independent_wrist_measurement(capture, name, candidate)
        if (wrist is None or wrist.depth_quality < .80 or np.linalg.norm(wrist.position - previous.wrist_m) > .09
                or np.linalg.norm(elbow.position - previous.elbow_m) > .065
                or (incumbent.is_observed and np.linalg.norm(incumbent.position - wrist.position) < .075)):
            return None
        forearm = np.linalg.norm(wrist.position - elbow.position)
        previous_forearm = np.linalg.norm(np.subtract(previous.wrist_m, previous.elbow_m))
        if not .10 <= forearm <= .45 or abs(forearm - previous_forearm) > .045:
            return None
        return FistAnchor(frame.frame_id, frame.timestamp_s, None, wrist.position, elbow.position, wrist_independent=True)

    def _hand_search_due(self, frame, name, anchor, can_reacquire):
        failure = self._hand_failures.get(name)
        if failure is None:
            return True
        failed_at, depth_ready = failure
        interval = HAND_REACQUIRE_RETRY_S if can_reacquire else HAND_RETRY_S
        return (frame.timestamp_s - failed_at >= interval - 1e-9
                or (anchor is not None and not depth_ready and self._wrist_depth_ready(frame, anchor)))

    def _apply_hand_candidates(self, frame, baseline, candidates, recent, missing, forearms, fusion):
        confidence = self.config.confidence_threshold
        crossed = self._crossed_wrist_observations(frame, baseline, candidates, self.last_landmarks, fusion["mask"])
        assigned = match_hand_candidates(candidates, self.last_landmarks, recent, confidence, forearms=forearms)
        if crossed is not None:
            assigned, corrected, centers = crossed
            self._hand_schedule_counts["crossed_pair_corrected"] += 1
            self.last_landmarks.update({name: item.wrist for name, item in assigned.items()})
            self.last_wrist_sources.update(dict.fromkeys(("left", "right"), "hand_crossing"))
            return replace(baseline, joints={**baseline.joints, **corrected, **centers})
        missing = {name: assigned[name] for name in missing if name in assigned}
        if not missing and not self._fist_center_quality:
            return baseline
        joints = dict(baseline.joints)
        for side in self._fist_center_quality:
            candidate = assigned.get(f"{side}_wrist")
            joints[f"{side}_fist_center"] = (
                estimate_fist_center(candidate.knuckles, frame, self.config, mask=fusion["mask"])
                if candidate is not None else Joint3D(None, invalid_reason="hand_unmatched")
            )
        if not missing:
            return replace(baseline, joints=joints)
        hand_points = {name: candidate.palm for name, candidate in missing.items()}
        wrists = {name: candidate.wrist for name, candidate in missing.items()}
        refined = fuse_skeleton(frame, wrists, self.config, wrist_hand_points=hand_points, **fusion).joints
        for name, point in wrists.items():
            joint = refined[name]
            side = name.split("_", 1)[0]
            reacquired = name in forearms and wrist_anchor_distance(recent.get(name), point, confidence) is None
            if self._arm_geometry_rejected(baseline.joints, name, joint):
                continue
            old = baseline.joints.get(name)
            if old is not None and old.is_observed:
                # A background measurement is replaceable only with corroborated current depth.
                elbow = baseline.joints.get(f"{side}_elbow")
                if not joint.is_observed or joint.depth_quality < .55:
                    continue
                usable_elbow = (elbow is not None and elbow.is_observed and elbow.confidence >= confidence
                                and elbow.depth_quality >= .55
                                and not self._arm_geometry_rejected(baseline.joints, f"{side}_elbow", elbow))
                if usable_elbow:
                    if not .08 <= np.linalg.norm(joint.position - elbow.position) <= MAX_REACQUIRED_FOREARM_LENGTH_M:
                        continue
                elif not wrist_supported_by_palm(point, joint, hand_points[name], frame, self.config, fusion["mask"]):
                    continue
            if reacquired:
                elbow = baseline.joints[f"{side}_elbow"]
                if (not joint.is_observed
                        or np.linalg.norm(joint.position - elbow.position) > MAX_REACQUIRED_FOREARM_LENGTH_M):
                    continue
            if joint.is_observed or not usable(self.last_landmarks.get(name), confidence):
                self.last_landmarks[name] = point
                self.last_wrist_sources[side] = "hand_forearm" if reacquired else "hand"
                joints[name] = joint
        return replace(baseline, joints=joints)

    def _crossed_wrist_observations(self, frame, baseline, candidates, landmarks, mask):
        if not self._fist_center_quality:
            return None
        assigned = crossed_hand_candidates(candidates, landmarks, self.config.confidence_threshold)
        if not assigned:
            return None
        measured = self._measure_crossed_wrists(frame, baseline, assigned, mask, require_centers=True)
        return (assigned, *measured) if measured is not None else None

    def _measure_crossed_wrists(self, frame, baseline, assigned, mask, *, require_centers):
        points = {name: item.wrist for name, item in assigned.items()}
        palms = {name: item.palm for name, item in assigned.items()}
        fused = fuse_skeleton(frame, points, self.config, mask=mask, wrist_hand_points=palms).joints
        centers = {}
        for name, item in assigned.items():
            wrist = fused[name]
            if (not wrist.is_observed or wrist.depth_quality < .55
                    or self._arm_geometry_rejected(baseline.joints, name, wrist)):
                return None
            center = estimate_fist_center(item.knuckles, frame, self.config, mask=mask)
            if (not center.is_observed or center.depth_quality < .55
                    or not .022 <= np.linalg.norm(wrist.position - center.position) <= .16):
                if require_centers:
                    return None
            else:
                centers[name.replace("_wrist", "_fist_center")] = center
        return fused, centers

    def quality_summary(self):
        result = {'frames': self._quality_frames, 'scope': 'pose_and_depth_before_motion_filter_availability_not_accuracy',
                  'hands': deepcopy({h: dict(c) for h, c in self._hand_quality.items()})}
        if self.hand_estimator is not None:
            result["hand_schedule"] = {"mode": self.hand_schedule, "counts": dict(self._hand_schedule_counts)}
            if self._fist_failure is not None:
                result["hand_schedule"]["error"] = self._fist_failure
        if self._fist_center_quality:
            result["fist_centers"] = {hand: dict(counts) for hand, counts in self._fist_center_quality.items()}
        if self._depth_foreground is not None:
            result["depth_foreground"] = dict(self._depth_foreground.counts)
        if self.recognition is not None:
            result["recognition_candidates"] = self.recognition.summary()
        return result

    @property
    def last_hand_axes(self):
        return getattr(self.estimator, "last_hand_axes", {})

    def describe(self):
        metadata = self.capture.describe() if hasattr(self.capture, "describe") else {"source": "rgbd-replay"}
        metadata = {**metadata, "pose_model": getattr(self.estimator, "metadata", {})}
        if self.hand_estimator is not None:
            metadata["hand_model"] = self.hand_estimator.metadata
            metadata["hand_schedule"] = self.hand_schedule
        if self._fist_center_quality:
            metadata["fist_center_source"] = "current_depth_at_hand_mcp_landmarks"
        if self.recognition is not None:
            metadata["recognition_candidates"] = self.recognition.describe()
        return metadata

    def close(self):
        try:
            if self.recognition is not None:
                self.recognition.close()
            if self._fist_executor is not None:
                self._fist_executor.shutdown(wait=True, cancel_futures=True)
                self._fist_future = self._fist_capture = None
            if self.hand_estimator is not None:
                self.hand_estimator.close()
        finally:
            try:
                if self.estimator is not None:
                    self.estimator.close()
            finally:
                if self.capture is not None:
                    self.capture.close()

    def __enter__(self): return self
    def __exit__(self, *args): self.close()


class DemoPoseSource:
    """Analytic upper-body motion, explicitly not a camera or model evaluation."""
    def __init__(self, config=None, fps=30., total_frames=None):
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Demo fps must be positive")
        self.fps, self.total_frames = fps, total_frames
        self.config = config or AppConfig()
        self.index = 0
        self._motion_index = 0.
        self._demo_paused = False
        self.closed = False
        self.actions = []
        self.last_rgbd = None
        if self.config.interaction_mode == "guided":
            if self.config.punch_speed_m_s > 2. or self.config.smoothing_tau_s > .1:
                raise ValueError("Synthetic demo supports punch_speed_m_s <= 2 and smoothing_tau_s <= 0.1; use a matching replay for other settings")
            if 1 / fps > self.config.max_track_gap_s + 1e-9:
                raise ValueError("Demo fps cannot provide continuous guided tracking for max_track_gap_s")
            c = self.config
            self._segments = [
                (c.calibration_duration_s + .25, 0., 0.),
                (.25, 1., 0.), (c.reach_hold_s + .25, 1., 0.),
                (.25, 0., 0.), (c.return_guard_s + .25, 0., 0.),
                (.25, 0., 1.), (c.reach_hold_s + .25, 0., 1.),
                (.25, 0., 0.), (c.return_guard_s + .25, 0., 0.)]
            self._setup_end = sum(s[0] for s in self._segments)
            self._official_start = self._setup_end + 2.4 + c.countdown_s + .5
            self._validate_guided_geometry()

    def _rewind_guided_phase(self):
        """Restart only the interrupted scripted hold, without rewinding frame time."""
        t = self._motion_index / self.fps
        elapsed = 0.
        for duration, _, _ in self._segments:
            if t < elapsed + duration:
                self._motion_index = elapsed * self.fps
                return
            elapsed += duration
        if t < self._setup_end + 2.4:
            cycle = int((t - self._setup_end) / 1.2)
            self._motion_index = (self._setup_end + cycle * 1.2) * self.fps
        elif t < self._official_start:
            self._motion_index = (self._setup_end + 2.4) * self.fps

    def handle_action(self, action, *, paused=False):
        if self.config.interaction_mode != "guided": return
        if action == "reset":
            self._motion_index = 0.
            self._demo_paused = False
        elif action == "pause":
            self._demo_paused = paused
            if not paused: self._rewind_guided_phase()
        elif action == "tracking_lost":
            self._rewind_guided_phase()

    def _validate_guided_geometry(self):
        from .calibration import calibrated_target_center
        from .geometry import segment_sphere_intersection
        c = self.config
        elbow = Joint3D((0, .16, 1.93), 1)
        neutral = estimate_hand({"left_elbow": elbow, "left_wrist": Joint3D((0, .04, 1.85), 1)}, "left", c)
        extended = estimate_hand({"left_elbow": elbow, "left_wrist": Joint3D((0, .04, 1.35), 1)}, "left", c)
        if neutral.position is None or extended.position is None:
            raise ValueError("Demo cannot construct valid fist proxies with this configuration")
        reach = 2. - extended.position[2]
        center = calibrated_target_center(np.array((0., 0., 2.)), neutral.position, extended.position, c)
        safe = (center is not None and 2. - neutral.position[2] <= c.guard_extension_m
                and reach - (2. - neutral.position[2]) >= c.reach_min_increment_m
                and all(c.min_depth_m + r <= p[2] <= c.max_depth_m - r for p, r in (
                    (neutral.position, c.hand_radius_m), (extended.position, c.hand_radius_m), (center, c.target_radius_m)))
                and np.linalg.norm(center - neutral.position) > c.hand_radius_m + c.target_radius_m + .02
                and segment_sphere_intersection(neutral.position, extended.position, center,
                    c.hand_radius_m + c.target_radius_m) is not None)
        if not safe:
            raise ValueError("Synthetic demo geometry cannot satisfy this guided configuration; use default reach/depth parameters or a matching replay")

    @staticmethod
    def _punch_reach(phase):
        if .25 <= phase < .45: return (phase - .25) / .2
        if .45 <= phase < .65: return 1.
        if .65 <= phase < .95: return 1 - (phase - .65) / .3
        return 0.

    def _guided_reaches(self, t):
        elapsed = 0.
        before = np.zeros(2)
        for duration, left, right in self._segments:
            goal = np.array((left, right))
            if t < elapsed + duration:
                return before + (goal - before) * ((t - elapsed) / duration)
            elapsed += duration
            before = goal
        if t < self._setup_end + 2.4:
            cycle = (t - self._setup_end) / 1.2
        elif t < self._official_start:
            return (0., 0.)
        else:
            cycle = (t - self._official_start) / 1.2
        reach = self._punch_reach((cycle % 1) * 1.2)
        return (reach, 0.) if int(cycle) % 2 == 0 else (0., reach)

    def read(self):
        if self.closed or self.total_frames is not None and self.index >= self.total_frames:
            return None
        t = self.index/self.fps
        if self.config.interaction_mode == "guided":
            left, right = self._guided_reaches(self._motion_index / self.fps)
            left_z, right_z = 1.85 - .5 * left, 1.85 - .5 * right
            elbows = {"left_elbow": (-.2, .16, 1.93), "right_elbow": (.2, .16, 1.93)}
        else:
            cycle = max(0., t-1.2)/1.2
            reach = self._punch_reach((cycle % 1)*1.2) if t >= 1.2 else 0.
            left_z = 1.85-.5*reach if int(cycle) % 2 == 0 else 1.85
            right_z = 1.85-.5*reach if int(cycle) % 2 else 1.85
            elbows = {"left_elbow": (-.24, .2, (2+left_z)/2), "right_elbow": (.24, .2, (2+right_z)/2)}
        values = {"nose": (0, -.25, 1.98),
                  "left_shoulder": (-.2, 0, 2.), "right_shoulder": (.2, 0, 2.),
                  **elbows,
                  "left_wrist": (-.2, .04, left_z), "right_wrist": (.2, .04, right_z),
                  "left_hip": (-.15, .5, 2.), "right_hip": (.15, .5, 2.)}
        if self.config.interaction_mode == "direct":
            # Follow the same sequence of spatial slots as the live round.
            # This is scripted motion, not a tracker or a camera evaluation.
            slot = (int(cycle) // 2) % self.config.direct_targets_per_hand
            centers = direct_target_positions({h: np.array(values[f'{h}_shoulder'])
                                               for h in ('left', 'right')}, self.config)
            for n, hand in enumerate(("left", "right")):
                amount = reach if int(cycle) % 2 == n else 0.
                neutral = np.array(values[f"{hand}_wrist"])
                neutral[2] = 1.85
                shoulder = np.array(values[f"{hand}_shoulder"])
                end = centers[2 * slot + n] + (0., 0., -.05)
                # Leave enough follow-through for a challenge authored from
                # this synthetic peak to have an eligible sphere-entry time.
                end[2] = min(end[2], shoulder[2] - self.config.attack_extension_m
                             - self.config.hand_radius_m - self.config.target_radius_m - .05)
                wrist = neutral + amount * (end - neutral)
                values[f"{hand}_wrist"] = wrist
                values[f"{hand}_elbow"] = (shoulder + wrist) / 2 + (0., .12, 0.)
        result = SkeletonFrame(self.index, t, {name: Joint3D(value, .99) for name, value in values.items()})
        self.index += 1
        if not self._demo_paused: self._motion_index += 1
        return result

    def describe(self): return {"source": "synthetic demo", "evidence": "synthetic", "fps": self.fps,
                                "interaction_mode": self.config.interaction_mode}
    def close(self): self.closed = True
    def __enter__(self): return self
    def __exit__(self, *args): self.close()
