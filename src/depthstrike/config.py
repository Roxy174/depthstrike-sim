"""Validated engineering parameters, not measured accuracy claims."""
from dataclasses import asdict, dataclass, fields
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class AppConfig:
    # Keep historical record defaults; load_config selects direct live play.
    interaction_mode: str = "guided"
    avatar_style: str = "skeleton"
    direct_target_forward_m: float = .38
    direct_target_reference: str = "shoulder"
    camera_target_depth_m: float = 1.5
    direct_targets_per_hand: int = 1  # Historical recordings keep their two targets.
    hit_mode: str = "punch"  # Historical recordings retain their attack rules.
    overlap_depth_m: float = .02
    fist_offset_m: float = .06
    forearm_min_length_m: float = .02
    reach_hold_s: float = .35
    return_guard_s: float = .20
    reach_min_increment_m: float = .10
    target_reach_ratio: float = .85
    target_layout: str = "shoulder"
    countdown_s: float = 2.0
    hand_radius_m: float = .06
    target_radius_m: float = .08
    confidence_threshold: float = .6
    pose_confidence_threshold: float = 0.  # Zero inherits the historical joint threshold.
    segmentation_threshold: float = 0.  # Pixel membership is separate from landmark confidence.
    depth_surface_mode: str = "strict"
    depth_recovery_s: float = 0.
    depth_recovery_requires_continuity: bool = False
    max_track_gap_s: float = .2
    round_duration_s: float = 60.0
    min_depth_m: float = .25
    max_depth_m: float = 5.0
    depth_window_px: int = 5
    depth_min_valid_ratio: float = .6
    depth_max_spread_m: float = .12
    wrist_surface_recovery: bool = False
    depth_foreground_recovery: bool = False
    motion_wrist_depth_recovery: bool = False
    guide_wrist_depth_gaps: bool = False
    independent_fist_wrist_anchors: bool = False
    prioritize_lost_wrist: bool = False
    resample_tracked_wrist_depth: bool = False
    smoothing_tau_s: float = .035
    punch_speed_m_s: float = .65
    punch_min_travel_m: float = .08
    guard_extension_m: float = .22
    attack_extension_m: float = .28
    max_attack_duration_s: float = .8
    calibration_duration_s: float = .6
    calibration_motion_m: float = .06
    calibration_grace_s: float = 0.0
    intercept_hand_selection: str = "first_visible"  # Preserve historical replay calibration.
    intercept_compact_calibration: bool = False  # Preserve calibration in earlier recordings.
    intercept_guard_min_depth_m: float | None = None
    intercept_stable_upper_body: bool = False  # Preserve tracking in earlier recordings.
    intercept_rgb_preview: bool = False
    intercept_finger_bridge: bool = False
    intercept_practice: bool = False
    intercept_dual_hand: bool = False
    intercept_wave_profile: str = "classic"  # Preserve the choreography in historical recordings.
    intercept_bird_seed: int | None = None  # A recorded seed enables the lateral-bird schedule.
    intercept_bird_forward_m: float = 0.0  # Older recordings use the original reach anchors.
    intercept_bird_collision_volume_scale: float = 1.
    intercept_bird_collision_area_scale: float = 1.
    intercept_bird_collision_vertical_scale: float = 1.
    intercept_bird_guard_height: bool = False
    intercept_bird_shoulder_height: bool = False
    intercept_bird_height_range_m: float = 0.
    intercept_bird_round_trip: bool = False
    intercept_product_round: bool = False
    intercept_strike_round: bool = False  # Earlier product recordings also scored passive blocks.
    intercept_strike_pacing: bool = False  # Historical strike recordings use the original timing.
    intercept_strike_guidance: bool = False
    intercept_strike_guide_forward_m: float = 0.
    intercept_min_approach_s: float = 0.
    intercept_short_reach: bool = False  # Old recordings retain their original opening criteria.
    intercept_incoming_balls: bool = False
    intercept_long_approach: bool = False  # Historical incoming recordings used the shorter cubic flight.
    intercept_body_reach: bool = False  # Earlier incoming recordings were fixed to their calibration station.
    intercept_chest_height: bool = False  # Earlier rounds inherited their height from the calibration wrist.
    intercept_follow_body: bool = False
    intercept_require_tracking_at_expiry: bool = False
    intercept_double_bomb_wave: bool = False
    intercept_check_shoulder_drift: bool = False
    target_forward_m: float = .5
    target_height_m: float = .04
    hit_flash_s: float = .25
    frame_sync_tolerance_s: float = .035
    camera_timeout_ms: int = 150
    stream_timeout_s: float = 5.0
    model_path: str = "models/pose_landmarker_lite.task"
    legacy_sdk_distortion_model: str = "unknown"
    fusion_mode: str = "conservative"
    fist_mode: str = "forearm"
    filter_mode: str = "exponential"
    partial_tracking: bool = False
    reject_tracking_outliers: bool = False
    reject_wrist_label_swaps: bool = False
    reject_displaced_upper_body: bool = False
    confirm_wrist_depth_reentry: bool = False
    confirm_wrist_outlier_reentry: bool = False
    confirm_wrist_depth_jumps: bool = False
    guard_occluded_wrists: bool = False
    tracking_outlier_slack_m: float = .08
    tracking_body_speed_m_s: float = 2.0
    tracking_hand_speed_m_s: float = 10.0
    preview_targets: bool = False  # Accepted for old records; no targets before reach is measured.
    depth_occlusion: bool = False
    spatial_layout: bool = False
    prediction_horizon_s: float = .12
    one_euro_min_cutoff: float = 1.5
    one_euro_beta: float = 1.0
    responsive_wrist_filter: bool = False
    intercept_game_form_score: bool = False
    intercept_form_profile: dict | None = None

    def __post_init__(self):
        for item in fields(self):
            value = getattr(self, item.name)
            if item.name == "intercept_guard_min_depth_m" and value is None:
                continue
            if item.name == "intercept_form_profile":
                if value is not None:
                    from .strike_form import validate_template_profile

                    if (not isinstance(value, dict) or set(value) != {"template", "calibrations"}
                            or not isinstance(value["template"], dict) or not isinstance(value["calibrations"], dict)):
                        raise ValueError("The action profile requires template and calibrations")
                    validate_template_profile(value["template"], value["calibrations"])
                    if value["template"]["evidence"] == "validated" and set(value["calibrations"]) != {"left", "right"}:
                        raise ValueError("Scored action challenges require both hand calibrations")
                continue
            if item.name == "direct_targets_per_hand":
                if type(value) is not int or not 1 <= value <= 4:
                    raise ValueError("direct_targets_per_hand must be an integer from 1 to 4")
                continue
            if item.name == "intercept_bird_seed":
                if value is not None and (type(value) is not int or not 0 <= value < 2**32):
                    raise ValueError("intercept_bird_seed must be a 32-bit unsigned integer or null")
                continue
            choices = {"target_layout": ("shoulder", "measured_path"),
                       "avatar_style": ("skeleton", "cartoon"),
                       "direct_target_reference": ("shoulder", "camera"),
                       "hit_mode": ("punch", "overlap"),
                       "depth_surface_mode": ("strict", "center_cluster"),
                       "fusion_mode": ("conservative", "masked"), "fist_mode": ("forearm", "hand", "wrist"),
                       "filter_mode": ("exponential", "one_euro", "kalman"),
                       "intercept_hand_selection": ("first_visible", "completed_reach"),
                       "intercept_wave_profile": ("classic", "staged")}
            if item.name in choices:
                if value not in choices[item.name]: raise ValueError(f"Unsupported {item.name}")
                continue
            if item.name in ("partial_tracking", "preview_targets", "depth_occlusion", "spatial_layout",
                             "reject_tracking_outliers", "depth_recovery_requires_continuity", "wrist_surface_recovery",
                             "motion_wrist_depth_recovery", "depth_foreground_recovery", "guide_wrist_depth_gaps",
                             "independent_fist_wrist_anchors", "prioritize_lost_wrist", "resample_tracked_wrist_depth",
                             "confirm_wrist_depth_reentry", "confirm_wrist_outlier_reentry", "confirm_wrist_depth_jumps",
                             "guard_occluded_wrists", "reject_displaced_upper_body",
                             "intercept_require_tracking_at_expiry", "intercept_double_bomb_wave",
                             "intercept_check_shoulder_drift", "intercept_follow_body", "reject_wrist_label_swaps",
                             "intercept_compact_calibration", "intercept_stable_upper_body", "intercept_practice",
                             "intercept_rgb_preview", "intercept_finger_bridge", "intercept_dual_hand", "intercept_bird_round_trip", "intercept_product_round",
                             "intercept_incoming_balls", "intercept_long_approach", "intercept_body_reach", "intercept_strike_round",
                             "intercept_chest_height", "intercept_strike_pacing", "intercept_strike_guidance",
                             "intercept_bird_guard_height", "intercept_bird_shoulder_height",
                             "intercept_short_reach",
                             "intercept_game_form_score",
                             "responsive_wrist_filter"):
                if type(value) is not bool: raise ValueError(f"{item.name} must be boolean")
                continue
            if item.name == "interaction_mode":
                if value not in ("direct", "guided", "legacy"):
                    raise ValueError("interaction_mode must be direct, guided or legacy")
                continue
            if item.name == "legacy_sdk_distortion_model":
                if value not in ("unknown", "brown_conrady", "none"):
                    raise ValueError("Unsupported legacy_sdk_distortion_model")
                continue
            if item.name == "model_path":
                if not isinstance(value, str) or not value:
                    raise ValueError("model_path must be a non-empty string")
                continue
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
                raise ValueError(f"{item.name} must be finite and numeric")
            if value < 0 or (value == 0 and item.name not in {"smoothing_tau_s", "calibration_duration_s", "target_height_m", "fist_offset_m", "calibration_grace_s", "pose_confidence_threshold", "segmentation_threshold", "depth_recovery_s", "intercept_bird_forward_m", "intercept_min_approach_s", "intercept_strike_guide_forward_m", "intercept_bird_height_range_m"}):
                raise ValueError(f"{item.name} must be positive")
        if not 0 < self.target_reach_ratio < 1:
            raise ValueError("target_reach_ratio must be in (0, 1)")
        for name in ("confidence_threshold", "depth_min_valid_ratio", "pose_confidence_threshold", "segmentation_threshold"):
            if getattr(self, name) > 1:
                raise ValueError(f"{name} must be in (0, 1]")
        if self.min_depth_m >= self.max_depth_m:
            raise ValueError("min_depth_m must be smaller than max_depth_m")
        if self.intercept_guard_min_depth_m is not None and not (
            self.min_depth_m <= self.intercept_guard_min_depth_m < self.max_depth_m
        ):
            raise ValueError("intercept_guard_min_depth_m must be inside the depth range")
        if (self.interaction_mode == "direct" and self.direct_target_reference == "camera"
                and not self.min_depth_m + self.target_radius_m <= self.camera_target_depth_m
                <= self.max_depth_m - self.target_radius_m):
            raise ValueError("camera_target_depth_m must place the entire target inside min_depth_m/max_depth_m")
        if self.guard_extension_m >= self.attack_extension_m:
            raise ValueError("Guard must be closer to shoulder than attack threshold")
        if self.hit_mode == "overlap":
            if self.interaction_mode != "direct":
                raise ValueError("overlap hit_mode requires direct interaction_mode")
            if self.overlap_depth_m >= 2 * min(self.hand_radius_m, self.target_radius_m):
                raise ValueError("overlap_depth_m must be smaller than the hand and target diameters")
        if not isinstance(self.depth_window_px, int) or self.depth_window_px % 2 != 1:
            raise ValueError("depth_window_px must be an odd integer")
        if not isinstance(self.camera_timeout_ms, int):
            raise ValueError("camera_timeout_ms must be an integer")

    @property
    def intercept_bird_level_flight(self):
        return self.intercept_bird_guard_height or self.intercept_bird_shoulder_height

    def to_dict(self):
        result = asdict(self)
        if self.intercept_form_profile is None:
            del result["intercept_form_profile"]
        if not self.intercept_game_form_score:
            del result["intercept_game_form_score"]
        if self.intercept_guard_min_depth_m is None:
            del result["intercept_guard_min_depth_m"]
        return result


def load_config(path: Path | None = None) -> AppConfig:
    values = {} if path is None else json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        raise ValueError("Configuration must be a JSON object")
    unknown = set(values) - {f.name for f in fields(AppConfig)}
    if unknown:
        raise ValueError(f"Unknown configuration fields: {', '.join(sorted(unknown))}")
    defaults = ({"interaction_mode": "direct", "fist_mode": "wrist", "partial_tracking": True,
                 "hit_mode": "overlap", "avatar_style": "cartoon",
                 "direct_target_forward_m": .30, "direct_targets_per_hand": 3,
                 "model_path": "models/pose_landmarker_full.task", "pose_confidence_threshold": .5,
                 "segmentation_threshold": .35, "depth_surface_mode": "center_cluster", "depth_recovery_s": .2}
                if values.get("interaction_mode", "direct") == "direct" else {})
    return AppConfig(**(defaults | values))
