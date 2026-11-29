"""Shared data contracts. Coordinates: camera X right, Y down, Z forward (m)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, TYPE_CHECKING

if TYPE_CHECKING:
    from .calibration import GuidanceState
    from .feedback import HandFeedback

import numpy as np


DEPTH_ONLY_REASONS = {
    "invalid_depth", "insufficient_depth", "outside_person", "depth_discontinuity", "missing_mask",
    "wrist_surface_ambiguous", "below_depth_range", "above_depth_range", "depth_reacquire_unconfirmed",
}
WRIST_DEPTH_HOLE_REASONS = frozenset({"invalid_depth", "insufficient_depth", "depth_discontinuity"})


def vector3(value) -> np.ndarray:
    result = np.asarray(value, dtype=float)
    if result.shape != (3,) or not np.isfinite(result).all():
        raise ValueError("Position must contain three finite values")
    return result.copy()


@dataclass(frozen=True)
class Intrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    distortion_model: str = "none"
    distortion: tuple[float, ...] = ()

    def __post_init__(self):
        values = (self.fx, self.fy, self.cx, self.cy, *self.distortion)
        if (self.width <= 0 or self.height <= 0 or self.fx <= 0 or self.fy <= 0
                or not np.isfinite(values).all()):
            raise ValueError("Invalid camera intrinsics")


@dataclass(frozen=True)
class RGBDFrame:
    frame_id: int
    timestamp_s: float
    color_rgb: np.ndarray
    depth_m: np.ndarray
    intrinsics: Intrinsics
    # Live calibrated deprojection; recordings retain full calibration instead.
    deproject: Callable[[float, float, float], np.ndarray] | None = field(
        default=None, compare=False, repr=False)
    host_pair_delta_s: float | None = None
    depth_frame_index: int | None = None
    depth_timestamp_us: int | None = None

    def __post_init__(self):
        shape = (self.intrinsics.height, self.intrinsics.width)
        if (self.color_rgb.shape != (*shape, 3) or self.color_rgb.dtype != np.uint8
                or self.depth_m.shape != shape or self.depth_m.dtype.kind != "f"):
            raise ValueError("Aligned RGB/depth dimensions or dtypes do not match intrinsics")
        if self.frame_id < 0 or not np.isfinite(self.timestamp_s) or self.timestamp_s < 0:
            raise ValueError("Invalid frame identity or timestamp")
        if self.host_pair_delta_s is not None and (
                isinstance(self.host_pair_delta_s, bool) or not np.isfinite(self.host_pair_delta_s)
                or self.host_pair_delta_s < 0):
            raise ValueError("Invalid host color/depth delivery interval")
        if any(value is not None and (type(value) is not int or value < 0)
               for value in (self.depth_frame_index, self.depth_timestamp_us)):
            raise ValueError("Invalid native depth frame identity or timestamp")


@dataclass(frozen=True)
class Landmark:
    u: float
    v: float
    confidence: float


@dataclass(frozen=True)
class Joint3D:
    position: np.ndarray | None
    confidence: float = 0.0
    invalid_reason: str | None = None
    provenance: str = "observed"
    depth_quality: float = 1.0
    age_s: float = 0.0

    def __post_init__(self):
        if self.provenance not in ("observed", "depth_patch", "hand_surface", "predicted"):
            raise ValueError("Unknown joint provenance")
        if (not np.isfinite((self.depth_quality, self.age_s)).all()
                or not 0 <= self.depth_quality <= 1 or self.age_s < 0):
            raise ValueError("Invalid joint quality or age")
        if not np.isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError("Joint confidence must be in [0, 1]")
        if self.invalid_reason is not None and (
                not isinstance(self.invalid_reason, str) or not 0 < len(self.invalid_reason) <= 128
                or self.position is not None):
            raise ValueError("Invalid reason is only allowed on an invalid joint")
        if self.position is not None:
            object.__setattr__(self, "position", vector3(self.position))

    @property
    def is_observed(self):
        return self.position is not None and self.provenance != "predicted"


FIST_ANCHOR_MAX_AGE_S = .15


@dataclass(frozen=True)
class FistAnchor:
    """Delayed hand-surface measurement or independently identified wrist."""

    frame_id: int
    timestamp_s: float
    center_m: tuple[float, float, float] | None
    wrist_m: tuple[float, float, float] | None = None
    elbow_m: tuple[float, float, float] | None = None
    crossing_verified: bool = False
    wrist_independent: bool = False

    def __post_init__(self):
        if type(self.frame_id) is not int or self.frame_id < 0 or not np.isfinite(self.timestamp_s) or self.timestamp_s < 0:
            raise ValueError("Invalid fist anchor identity or timestamp")
        if type(self.crossing_verified) is not bool or (self.crossing_verified and self.wrist_m is None):
            raise ValueError("Verified crossing anchors require a measured wrist")
        if type(self.wrist_independent) is not bool or (self.wrist_independent and
                (self.wrist_m is None or self.elbow_m is None)):
            raise ValueError("Independent wrist anchors require a verified wrist and elbow")
        if self.center_m is None and not (self.crossing_verified or self.wrist_independent):
            raise ValueError("An anchor without a fist center requires a verified wrist")
        for name in ("center_m", "wrist_m", "elbow_m"):
            point = getattr(self, name)
            if point is not None:
                object.__setattr__(self, name, tuple(map(float, vector3(point))))


@dataclass(frozen=True)
class SkeletonFrame:
    frame_id: int
    timestamp_s: float
    joints: dict[str, Joint3D]
    fist_anchors: dict[str, FistAnchor] = field(default_factory=dict)
    nearby_wrist_depth_m: dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        if self.frame_id < 0 or not np.isfinite(self.timestamp_s) or self.timestamp_s < 0:
            raise ValueError("Invalid skeleton identity or timestamp")
        if (not isinstance(self.nearby_wrist_depth_m, dict) or self.nearby_wrist_depth_m.keys() - {"left", "right"}
                or any(type(depth) not in (int, float) or not np.isfinite(depth) or depth <= 0
                       for depth in self.nearby_wrist_depth_m.values())):
            raise ValueError("Invalid nearby wrist depth")


ARM_JOINT_NAMES = tuple(f"{side}_{joint}" for side in ("left", "right")
                        for joint in ("shoulder", "elbow", "wrist"))


@dataclass(frozen=True)
class ArmJointObservation:
    uv: tuple[float, float] | None
    xyz_m: tuple[float, float, float] | None
    valid_xyz: tuple[bool, bool, bool]
    image_confidence: float
    depth_quality: float
    identity_confidence: float | None
    source: str | None
    provenance: str | None
    reason: str | None


@dataclass(frozen=True)
class ArmObservationFrame:
    frame_id: int
    timestamp_s: float
    intrinsics: Intrinsics | None
    joints: dict[str, ArmJointObservation]
    break_before: bool
    host_pair_delta_s: float | None = None
    fist_centers_m: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    fist_anchors: dict[str, FistAnchor] = field(default_factory=dict)
    nearby_wrist_depth_m: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class HitEvent:
    timestamp_s: float
    hand: str
    target_id: int
    attack_id: int
    points: int


@dataclass(frozen=True)
class Target:
    target_id: int
    hand: str
    center: np.ndarray
    radius: float
    active: bool
    flash: bool = False
    preview: bool = False


@dataclass(frozen=True)
class WristReading:
    landmark: Landmark | None
    depth_joint: Joint3D | None
    detector: str | None = None


@dataclass(frozen=True)
class ReachHoldProgress:
    held_s: float | None
    forward_m: float | None
    restarted_after_motion: bool


@dataclass(frozen=True)
class SceneState:
    skeleton: SkeletonFrame | None
    targets: tuple[Target, ...]
    score: int
    hits: int
    remaining_s: float
    events: tuple[HitEvent, ...]
    status: str
    phases: dict[str, str] = field(default_factory=dict)
    guidance: GuidanceState | None = None
    fists: dict[str, Joint3D] = field(default_factory=dict)
    feedback: dict[str, HandFeedback] = field(default_factory=dict)
    diagnostics: dict[str, str] = field(default_factory=dict)
    challenge: dict | None = None
    display_joints: dict[str, Joint3D] = field(default_factory=dict)
    intercept: dict | None = None
    intrinsics: Intrinsics | None = None
    wrist_readings: dict[str, WristReading] = field(default_factory=dict)
    arm_display: dict | None = None
    timeout_reason: str | None = None
    next_target_in_s: float | None = None
    reach_progress: dict[str, ReachHoldProgress] = field(default_factory=dict)
    wrist_visual: dict[str, Joint3D] = field(default_factory=dict)
    hand_axes: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    depth_warnings: dict[str, str] = field(default_factory=dict)
    intercept_guidance_hand: str | None = None
    strike_guide: dict | None = None

    @property
    def presentation_joints(self):
        return {**self.display_joints, **{f"{hand}_wrist": joint for hand, joint in self.wrist_visual.items()}}


class FrameTimeout(TimeoutError):
    """Temporary live input loss, not EOF."""

    def __init__(self, *args, reason="unspecified"):
        super().__init__(*args)
        self.reason = reason


class DepthStrikeError(RuntimeError):
    """Actionable runtime failure at an external boundary."""
