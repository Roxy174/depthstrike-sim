"""Convert pose and depth evidence into causal upper-body observations."""

from math import isfinite

from .hand import usable
from .types import ARM_JOINT_NAMES, FIST_ANCHOR_MAX_AGE_S, WRIST_DEPTH_HOLE_REASONS, ArmJointObservation, ArmObservationFrame


_IDENTITY_REASONS = {"wrist_identity_ambiguous"}
_HISTORY_BREAKS = {"pause", "reset", "tracking_lost"}


def _observe_joint(raw, checked, point, source, config):
    reason = checked.invalid_reason if checked is not None else "missing_joint"
    ambiguous = reason in _IDENTITY_REASONS
    has_uv = usable(point, config.confidence_threshold) and not ambiguous
    xyz = quality = provenance = None
    if (raw is not None and raw.is_observed and checked is not None and checked.is_observed
            and raw.confidence >= config.confidence_threshold and raw.depth_quality > 0):
        depth = raw.position[2]
        if depth < config.min_depth_m:
            reason = "below_depth_range"
        elif depth > config.max_depth_m:
            reason = "above_depth_range"
        else:
            xyz = tuple(float(value) for value in raw.position)
            quality, provenance = raw.depth_quality, raw.provenance
    if xyz is None and reason is None:
        reason = "missing_measured_depth"
    return ArmJointObservation(
        (float(point.u), float(point.v)) if has_uv else None,
        xyz, (xyz is not None,) * 3,
        float(point.confidence) if has_uv else 0.,
        quality or 0., 0. if ambiguous else 1. if xyz is not None else None,
        source, provenance, reason,
    )


class ArmObservationStream:
    def __init__(self, config):
        self.config = config
        self.reset()

    def reset(self):
        self.previous = None
        self.invalidate()

    def invalidate(self):
        self.break_next = True
        self.history_start_id = None

    def update(self, frame, landmarks, intrinsics, *, validated=None, actions=(),
               host_pair_delta_s=None, wrist_sources=None):
        if validated is not None and (validated.frame_id, validated.timestamp_s) != (frame.frame_id, frame.timestamp_s):
            raise ValueError("Arm observations require the same raw and validated frame")
        if "reset" in actions:
            self.reset()
        broken = self.break_next or bool(_HISTORY_BREAKS.intersection(actions))
        if self.previous is not None:
            old_id, old_time, old_intrinsics = self.previous
            if frame.frame_id <= old_id:
                return None
            dt = frame.timestamp_s - old_time
            broken |= (frame.frame_id != old_id + 1 or not 0 < dt <= self.config.max_track_gap_s
                       or intrinsics != old_intrinsics)
        self.previous = (frame.frame_id, frame.timestamp_s, intrinsics)
        self.break_next = False
        if broken:
            self.history_start_id = frame.frame_id
        checked = frame.joints if validated is None else validated.joints
        sources = wrist_sources or {}
        joints = {}
        for name in ARM_JOINT_NAMES:
            side, kind = name.split("_")
            point = landmarks.get(name)
            source = sources.get(side) if kind == "wrist" else None
            joint = checked.get(name)
            if (self.config.guard_occluded_wrists and kind == "wrist" and joint is not None
                    and joint.invalid_reason in {"outside_person", "wrist_overlaps_elbow"}):
                point = None
            joints[name] = _observe_joint(frame.joints.get(name), joint, point,
                                          source or ("pose" if point is not None else None), self.config)
        fist_centers = {}
        for side in ("left", "right"):
            name = f"{side}_fist_center"
            if name not in frame.joints:
                continue
            center = _observe_joint(frame.joints.get(name), checked.get(name), None, "hand", self.config)
            if (joints[f"{side}_wrist"].identity_confidence != 0. and
                    center.xyz_m is not None and center.depth_quality >= .55):
                fist_centers[side] = center.xyz_m
        fist_anchors = {
            side: anchor for side, anchor in frame.fist_anchors.items()
            if side in ("left", "right") and joints[f"{side}_wrist"].identity_confidence != 0.
            and self.history_start_id <= anchor.frame_id < frame.frame_id
            and 0 < frame.timestamp_s - anchor.timestamp_s <= FIST_ANCHOR_MAX_AGE_S + 1.e-9
            and self.config.min_depth_m <= (anchor.center_m or anchor.wrist_m)[2] <= self.config.max_depth_m
        }
        pair = host_pair_delta_s
        if pair is not None and (not isfinite(pair) or pair < 0):
            pair = None
        depth_hints = {}
        if self.config.guide_wrist_depth_gaps and not broken:
            for side, depth in frame.nearby_wrist_depth_m.items():
                joint = joints[f"{side}_wrist"]
                gap = joint.reason in WRIST_DEPTH_HOLE_REASONS and joint.image_confidence >= .93
                surface = joint.reason == "wrist_surface_ambiguous" and joint.image_confidence >= .88
                if ((gap or surface) and joint.uv is not None
                        and self.config.min_depth_m + .055 <= depth <= self.config.max_depth_m):
                    depth_hints[side] = depth
        return ArmObservationFrame(frame.frame_id, frame.timestamp_s, intrinsics, joints, broken, pair,
                                   fist_centers, fist_anchors, depth_hints)
