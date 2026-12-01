"""Metric reach calibration and moving target contact for the intercept round."""
from dataclasses import asdict, dataclass, field, replace
from collections import deque
import math
import random

import numpy as np

from .arm_display import ArmDisplayController
from .arm_observations import ArmObservationStream
from .feedback import HandFeedback
from .geometry import segment_sphere_intersection
from .intercept_body import TorsoFollower
from .intercept_depth import WristDepthGuide
from .intercept_opening import NaturalReach, RapidReach, ShortReach
from .interaction_center import HandContactCenter
from .intercept_practice import reference_markers, wrist_states
from .spatial import project
from .strike_guidance import StrikeGuide
from .tracking import SkeletonTracker
from .types import HitEvent, Joint3D, ReachHoldProgress, SceneState, Target
from .wrist_display import WristDisplay


MIN_REACH_M = .08
COMPACT_MIN_REACH_M = .05
COMPACT_MAX_WRIST_GAP_S = .25
WRIST_HANDS = ("left", "right")
LATERAL_BIRD_SPEED_M_S = .05
ROUND_TRIP_SPAN_M = .24
# Use linear chords for exact sweeps against each pair of wrist samples.
# At 12 cm amplitude they approximate a sine to within 0.6 mm.
_FLIGHT_PHASES = tuple(math.sin(2 * math.pi * i / 32) for i in range(32)) + (0.,)
# A smooth release at the far end and a slower, catchable final approach.
# Tabulating the curve keeps rendering and continuous collision on identical chords.
_LONG_FLIGHT_REMAINING = tuple((1 - i / 32) ** 4 * (1 + 4 * i / 32) for i in range(33))
GUIDANCE_HAND_TIMEOUT_S = .15
INCOMING_BIRD_SPEED_M_S = .22


def incoming_lane_at_station(cue, station, layout, calibrated_shoulders, config, intrinsics):
    """Place a single new incoming flight. The landing lane never tracks a moving fist."""
    origin = np.mean(calibrated_shoulders, axis=0)
    lane = cue.strike_plane if cue.uniform else cue.end
    end = lane + station - origin
    # Let the bird travel through the forward punching zone to a guard-height plane.
    # Preserve the measured near/far difference for two-layer courses.
    layer_offset = layout.near[2] - lane[2]
    end[2] = max(config.min_depth_m + config.target_radius_m,
                 station[2] - .12 - layer_offset)
    runout = min(cue.runout_z_m, max(0., min(station[2] - .035, config.max_depth_m - config.target_radius_m) - end[2]))
    if runout:
        end *= (end[2] + runout) / end[2]
    level = config.intercept_bird_level_flight and cue.kind != "bomb"
    if level:
        end[1] = cue.end[1]
    if end[2] > min(station[2] - .035, config.max_depth_m - config.target_radius_m):
        return cue
    if intrinsics is not None:
        edges = end + config.target_radius_m * np.array([[-1, -1, -1], [1, 1, -1]])
        pixels = project(edges, intrinsics)
        if not np.all((pixels >= 0) & (pixels < [intrinsics.width, intrinsics.height])):
            return cue
    if cue.uniform:
        distance = np.linalg.norm(cue.end - cue.start)
        speed = distance / (cue.end_s - cue.start_s)
        ray = end[[0, 2]] if level else end
        start_z = max(.12, end[2] - distance * end[2] / np.linalg.norm(ray))
        start = end * (start_z / end[2])
        if level:
            start[1] = end[1]
        if cue.min_approach_s:
            # A shorter runway slows the flight instead of shortening its approach.
            return replace(cue, start=start, end=end, runout_z_m=runout)
        end_s = cue.start_s + np.linalg.norm(end - start) / speed
        return replace(cue, start=start, end=end, end_s=min(cue.end_s, end_s), runout_z_m=runout)
    start_z = max(.12, end[2] - (cue.end[2] - cue.start[2]))
    start = end * (start_z / end[2])
    if level:
        start[1] = end[1]
    return replace(cue, start=start, end=end)


def contact_fraction(hand_start, hand_end, target_start, target_end, radius, depth_band, *, disk=False, vertical_ratio=1.):
    """First contact with a moving sphere or disk inside a relative Z slab."""
    if not math.isfinite(depth_band) or depth_band <= 0:
        raise ValueError("Depth band must be finite and positive")
    start = np.asarray(hand_start) - np.asarray(target_start)
    end = np.asarray(hand_end) - np.asarray(target_end)
    direction = end - start
    low, high = 0., 1.
    if abs(direction[2]) < 1e-12:
        if abs(start[2]) > depth_band:
            return None
    else:
        enter, leave = sorted(((-depth_band - start[2]) / direction[2],
                               (depth_band - start[2]) / direction[2]))
        low, high = max(low, enter), min(high, leave)
        if low > high:
            return None
    entry, exit = start + low * direction, start + high * direction
    if disk:
        entry[2] = exit[2] = 0.
        entry[1] /= vertical_ratio
        exit[1] /= vertical_ratio
    local = segment_sphere_intersection(entry, exit, (0., 0., 0.), radius)
    return None if local is None else low + (high - low) * local


def flight_contact_fraction(hand_start, hand_end, bird_start, bird_end, radius, band, knots, *,
                            disk=False, vertical_ratio=1.):
    if not knots:
        return contact_fraction(hand_start, hand_end, bird_start, bird_end, radius, band,
                                disk=disk, vertical_ratio=vertical_ratio)
    origin = np.asarray(hand_start)
    motion = np.asarray(hand_end) - origin
    t0, bird0, hand0 = 0., bird_start, origin
    for t1, bird1 in (*knots, (1., bird_end)):
        hand1 = origin + t1 * motion
        hit = contact_fraction(hand0, hand1, bird0, bird1, radius, band, disk=disk, vertical_ratio=vertical_ratio)
        if hit is not None:
            return t0 + hit * (t1 - t0)
        t0, bird0, hand0 = t1, bird1, hand1
    return None


@dataclass(frozen=True)
class ReachLayout:
    near: np.ndarray
    far: np.ndarray | None
    depth_band: float
    jitter_m: float
    single_layer_reason: str | None = None
    single_layer_depth_anchors: tuple[np.ndarray, np.ndarray] | None = None


def _visible_reach_shift(limit, fits):
    """Use the largest forward fraction that keeps the existing layout usable."""
    if limit <= 0. or fits(limit):
        return limit
    low, high = 0., limit
    for _ in range(12):
        mid = .5 * (low + high)
        if fits(mid):
            low = mid
        else:
            high = mid
    return low


def reach_layout(neutral_samples, reach_samples, config, intrinsics=None, *, compact=False, study=None, single_reason=None):
    neutral, reach = np.median(neutral_samples, axis=0), np.median(reach_samples, axis=0)
    jitter = max(float(np.quantile(np.abs(samples[:, 2] - center[2]), .95))
                 for samples, center in ((np.asarray(neutral_samples), neutral),
                                         (np.asarray(reach_samples), reach)))
    band = max(.035, min(.065, 2 * jitter))
    ray = (neutral / neutral[2] + reach / reach[2]) / 2
    distance = neutral[2] - reach[2]
    requested = config.intercept_bird_forward_m / distance if study is None and distance > 0. else 0.
    near, far = (ray * (neutral[2] - distance * fraction) for fraction in (.28, .80))
    size = config.target_radius_m
    room = max(.05, 2 * jitter)

    def visible(point, depth_margin=size):
        if not config.min_depth_m + depth_margin <= point[2] <= config.max_depth_m - depth_margin:
            return False
        if intrinsics is None:
            return True
        bounds = point + size * np.array([[-1, -1, -1], [-1, 1, -1], [1, -1, -1], [1, 1, -1], [0, 0, 1]])
        pixels = project(bounds, intrinsics)
        return bool(np.all(pixels >= 0) and np.all(pixels < (intrinsics.width, intrinsics.height)))

    near_ref = neutral + .28 * (reach - neutral)
    far_ref = neutral + .80 * (reach - neutral)
    if single_reason is not None:
        reason = single_reason
    elif jitter > .04:
        reason = "unstable_depth"
    elif distance <= 0 or near[2] - far[2] <= 2 * (band + jitter):
        reason = "depth_separation"
    elif not visible(near) or not visible(far):
        reason = "visible_range"
    elif np.linalg.norm(near - near_ref) > room or np.linalg.norm(far - far_ref) > room:
        reason = "reach_alignment"
    else:
        if requested:
            ray_step = -distance * ray
            hand_step = reach - neutral
            def fits(fraction):
                offset = fraction * ray_step
                error = fraction * (ray_step - hand_step)
                return (visible(near + offset) and visible(far + offset) and
                        np.linalg.norm(near - near_ref + error) <= room and
                        np.linalg.norm(far - far_ref + error) <= room)

            # The far anchor starts at 80% of the reach. Leave 5% in reserve.
            offset = _visible_reach_shift(min(.15, requested), fits) * ray_step
            near, far = near + offset, far + offset
        return ReachLayout(near, far, band, jitter)
    midpoint = (neutral + reach) / 2
    min_reach = COMPACT_MIN_REACH_M if compact else MIN_REACH_M
    # A single target can straddle the sensor's depth boundary if its center lies on the measured reach.
    margin = 0. if compact else size
    if np.linalg.norm(neutral - reach) < min_reach or not visible(midpoint, margin):
        return None
    fraction = min(.20, .60 * band / max(1e-9, abs(distance)))
    offset = fraction * (reach - neutral)
    front, back = midpoint - offset, midpoint + offset
    anchors = (front if visible(front, margin) else midpoint, back if visible(back, margin) else midpoint)
    if requested:
        direction = reach - neutral
        def fits(shift):
            return all(visible(point + shift * direction, margin) for point in anchors)

        # With up to 20% random variation around the midpoint, the farthest
        # bird can move another 25% and stay within 95% of the measured reach.
        shift = _visible_reach_shift(min(.25, requested), fits) * direction
        midpoint = midpoint + shift
        anchors = tuple(point + shift for point in anchors)
    return ReachLayout(midpoint, None, band, jitter, reason, anchors)


@dataclass
class _WristHold:
    samples: list[np.ndarray] = field(default_factory=list)
    shoulders: list[np.ndarray] = field(default_factory=list)
    started_s: float | None = None
    last_sample_s: float | None = None
    observed_s: float = 0.
    neutral_samples: np.ndarray | None = None
    neutral_depth_m: float | None = None
    neutral_shoulder: np.ndarray | None = None
    restarted_after_motion: bool = False

    def clear(self):
        self.samples.clear()
        self.shoulders.clear()
        self.started_s = None
        self.last_sample_s = None
        self.observed_s = 0.
        self.restarted_after_motion = False

    def expire(self, stamp, gap_s):
        if self.last_sample_s is not None and stamp - self.last_sample_s > gap_s + 1e-9:
            self.clear()

    def add(self, point, stamp, dt, config, shoulder=None, *, compact=False):
        if compact:
            self.expire(stamp, COMPACT_MAX_WRIST_GAP_S)
        moved = bool(self.samples and np.linalg.norm(point - self.samples[0]) > config.calibration_motion_m)
        if dt <= 0 or moved:
            self.clear()
            self.restarted_after_motion = moved and dt > 0
        if self.started_s is None:
            self.started_s = stamp
        if self.last_sample_s is not None and stamp - self.last_sample_s <= dt + 1e-9:
            self.observed_s += dt
        self.last_sample_s = stamp
        self.samples.append(point)
        if shoulder is not None:
            self.shoulders.append(shoulder)
        if stamp - self.started_s < config.calibration_duration_s or len(self.samples) < 3:
            return None
        if compact and self.observed_s < .5 * config.calibration_duration_s:
            return None
        result = np.asarray(self.samples)
        shoulder_center = np.median(self.shoulders, axis=0) if 2 * len(self.shoulders) >= len(self.samples) else None
        self.clear()
        return result, shoulder_center

    def set_neutral(self, samples, shoulder=None):
        self.neutral_samples = samples
        self.neutral_depth_m = float(np.median(samples[:, 2]))
        self.neutral_shoulder = shoulder


@dataclass(frozen=True)
class Cue:
    target_id: int
    kind: str
    layer: str
    start_s: float
    end_s: float
    start: np.ndarray
    end: np.ndarray
    wave: str | None = None
    lateral_amplitude_m: float = 0.
    opportunity_side: str | None = None
    incoming: bool = False
    long_approach: bool = False
    uniform: bool = False
    runout_z_m: float = 0.
    min_approach_s: float = 0.

    @property
    def earliest_strike_s(self):
        return self.start_s + self.min_approach_s

    @property
    def strike_plane(self):
        """Calibrated lane center passed before a constant-speed bird leaves play."""
        plane = self.end * ((self.end[2] - self.runout_z_m) / self.end[2])
        if self.start[1] == self.end[1]:
            plane[1] = self.end[1]
        return plane

    def at_height(self, height):
        start, end = self.start.copy(), self.end.copy()
        start[1] = end[1] = height
        return replace(self, start=start, end=end)

    @property
    def planned_strike_time_s(self):
        """Course timing for a punch while the bird approaches its calibrated lane."""
        duration = self.end_s - self.start_s
        if self.uniform:
            preferred = self.end_s - min(.75, .30 * duration)
            if self.min_approach_s:
                return max(preferred, self.earliest_strike_s + .20)
            return preferred
        return self.start_s + .48 * duration

    def position(self, elapsed):
        fraction = np.clip((elapsed - self.start_s) / (self.end_s - self.start_s), 0, 1)
        if not self.uniform and (self.lateral_amplitude_m or self.incoming):
            phase = fraction * (len(_FLIGHT_PHASES) - 1)
            index = min(int(phase), len(_FLIGHT_PHASES) - 2)
            value = _FLIGHT_PHASES[index] + (phase - index) * (_FLIGHT_PHASES[index + 1] - _FLIGHT_PHASES[index])
            origin = self.start
            if self.incoming:
                # Slow near the player's reach. Position and swept contact use identical chords.
                if self.long_approach:
                    a, b = _LONG_FLIGHT_REMAINING[index:index + 2]
                else:
                    a, b = (1 - index / 32) ** 3, (1 - (index + 1) / 32) ** 3
                remaining = a + (phase - index) * (b - a)
                origin = self.end + remaining * (self.start - self.end)
            return origin + (self.lateral_amplitude_m * value, 0., 0.)
        return self.start + fraction * (self.end - self.start)

    def motion_knots(self, start_s, end_s):
        """Interior changes in velocity during this interval in round time."""
        if not self.uniform and (self.lateral_amplitude_m or self.incoming) and start_s < end_s:
            step = (self.end_s - self.start_s) / (len(_FLIGHT_PHASES) - 1)
            first = max(1, math.floor((start_s - self.start_s) / step))
            last = min(len(_FLIGHT_PHASES) - 2, math.ceil((end_s - self.start_s) / step))
            for index in range(first, last + 1):
                t = self.start_s + index * step
                if start_s < t < end_s:
                    yield t


@dataclass(frozen=True)
class GuideStudy:
    participant: int
    TRIALS_PER_BLOCK = 6
    TRIAL_COUNT = 2 * TRIALS_PER_BLOCK
    TARGET_S = 4.
    RETURN_S = 1.5
    BLOCK_S = TRIALS_PER_BLOCK * (TARGET_S + RETURN_S)
    BREAK_S = 6.
    HOME_TOLERANCE_M = .025
    HOME_LATERAL_M = .05

    def __post_init__(self):
        if type(self.participant) is not int or self.participant < 1:
            raise ValueError("Guide study participant must be a positive integer")

    def _blocks(self):
        assignment = (self.participant - 1) % 4
        sequences = ("X", "Y") if assignment < 2 else ("Y", "X")
        conditions = ("off", "on") if assignment % 2 == 0 else ("on", "off")
        return tuple(zip(conditions, sequences))

    @property
    def duration_s(self):
        return 2 * self.BLOCK_S + self.BREAK_S

    def trial(self, target_id):
        if target_id is None:
            return {"trial": None}
        block, index = divmod(target_id - 1, self.TRIALS_PER_BLOCK)
        condition, sequence = self._blocks()[block]
        near_in_x = index in (0, 3, 4)
        layer = "near" if near_in_x == (sequence == "X") else "far"
        start = block * (self.BLOCK_S + self.BREAK_S) + index * (self.TARGET_S + self.RETURN_S) + self.RETURN_S
        return {"trial": target_id, "block": block + 1, "condition": condition,
                "sequence": sequence, "layer": layer, "start_s": start, "end_s": start + self.TARGET_S}

    def schedule(self, layout):
        if layout.far is None:
            raise ValueError("Guide study requires two calibrated depths")
        depths = {"near": layout.near, "far": layout.far}
        cues = []
        for target_id in range(1, self.TRIAL_COUNT + 1):
            trial = self.trial(target_id)
            layer = trial["layer"]
            cues.append(Cue(target_id, "red", layer, trial["start_s"], trial["end_s"], depths[layer], depths[layer]))
        return tuple(cues)

    @classmethod
    def home_supported(cls, layout):
        return (layout.far is not None
                and layout.near[2] - layout.far[2] > 2 * (layout.depth_band + cls.HOME_TOLERANCE_M))


def _horizontal_shift(center, shift, intrinsics, radius):
    if intrinsics is None or shift == 0.:
        return shift
    edge_points = center + np.array(((-shift-radius, 0, 0), (shift+radius, 0, 0)))
    u = project(edge_points, intrinsics)[:, 0]
    return shift if np.all((0 <= u) & (u < intrinsics.width)) else 0.


# Start, end, kind, and motion in each part of the 66-second round.
STAGED_WAVES = (
    ("warmup", (
        (.65, 4.35, "red", "near"),
        (5.05, 9.1, "blue", "far"),
        (9.85, 13.25, "red", "near"),
    )),
    ("crosswind", (
        (14.0, 17.65, "yellow", "cross_near"),
        (18.35, 21.65, "yellow", "cross_far"),
        (23.05, 25.35, "bomb", "cross_near"),
        (26.0, 29.25, "blue", "far"),
    )),
    ("depth", (
        (32.0, 36.25, "yellow", "approach"),
        (36.95, 39.95, "blue", "retreat"),
        (41.35, 43.5, "bomb", "near"),
        (44.15, 47.5, "yellow", "approach"),
    )),
    ("finale", (
        (49.1, 51.95, "red", "cross_near"),
        (52.45, 54.15, "blue", "far"),
        (55.55, 57.4, "bomb", "cross_far"),
        (57.95, 60.25, "red", "near"),
        (60.65, 63.0, "blue", "cross_far"),
        (63.4, 65.8, "yellow", "approach"),
    )),
)


def _staged_schedule(layout, duration, intrinsics, radius):
    near = layout.near
    dual_layer = layout.far is not None
    far = layout.far if dual_layer else near
    time_scale = duration / 66.
    cues = []
    for wave, beats in STAGED_WAVES:
        for start_s, end_s, kind, motion in beats:
            target_id = len(cues) + 1
            if motion in ("approach", "retreat") and dual_layer:
                start, end = (far, near) if motion == "approach" else (near, far)
                layer = motion
            else:
                at_far = motion in ("far", "cross_far") and dual_layer
                center = far if at_far else near
                moving = motion not in ("near", "far")
                shift = _horizontal_shift(center, .08 if moving else 0., intrinsics, radius)
                delta = np.array((shift if target_id % 2 else -shift, 0., 0.))
                start, end = center - delta, center + delta
                layer = "far" if at_far else "near"
                if shift:
                    layer = "moving"
            if kind == "bomb":
                layer = "avoid"
            cues.append(Cue(target_id, kind, layer, start_s * time_scale, end_s * time_scale, start, end, wave))
    return tuple(cues)


def _classic_schedule(layout, duration, intrinsics, radius, double_bomb_wave):
    far = layout.far if layout.far is not None else layout.near
    tutorial = ((layout.near, "red", "near"), (far, "blue", "far"),
                (far, "yellow", "moving"), (layout.near, "bomb", "avoid"),
                (layout.near, "blue", "moving"), (far, "red", "far"))
    waves = ((far, "yellow", "moving"), (layout.near, "red", "near"),
             (far, "bomb", "avoid"), (far, "blue", "far"),
             (layout.near, "yellow", "moving"), (far, "red", "moving"))
    lineup = tutorial + waves if duration >= 60 else tutorial
    slot = duration / len(lineup)
    cues = []
    for index, (center, kind, layer) in enumerate(lineup):
        shift = _horizontal_shift(center, .09 if layer in ("moving", "avoid") else 0., intrinsics, radius)
        delta = np.array((shift * (-1 if index % 2 == 0 else 1), 0., 0.))
        cues.append(Cue(index + 1, kind, layer if layout.far is not None or layer != "far" else "near",
                        index * slot, min(duration, (index + 1) * slot), center - delta, center + delta))
    if double_bomb_wave and duration >= 60:
        # Use the existing mixed-wave hazard slot and keep the other cue IDs and times.
        index = next(i for i in range(len(tutorial), len(cues)) if cues[i].kind == "bomb")
        bomb = cues[index]
        midpoint = (bomb.start_s + bomb.end_s) / 2
        cues[index] = replace(bomb, end_s=midpoint, end=bomb.position(midpoint))
        cues.insert(index + 1, Cue(len(cues) + 1, "bomb", "avoid", midpoint, bomb.end_s,
                                   layout.near, layout.near))
    return tuple(cues)


def _lateral_span(center, distance, intrinsics, radius):
    if intrinsics is None:
        return -distance / 2, distance / 2

    edges = center + np.array([[-radius, 0., -radius], [radius, 0., -radius]])

    def available(direction):
        def fits(step):
            u = project(edges + (direction * step, 0., 0.), intrinsics)[:, 0]
            return np.all((0. <= u) & (u < intrinsics.width))

        if fits(distance):
            return distance
        low, high = 0., distance
        for _ in range(12):
            midpoint = (low + high) / 2
            if fits(midpoint):
                low = midpoint
            else:
                high = midpoint
        return low

    left, right = available(-1), available(1)
    distance = min(distance, left + right)
    start = min(max(-distance / 2, -left), right - distance)
    return start, start + distance


def _lateral_schedule(cues, layout, intrinsics, radius, seed, round_number, round_trip):
    rng = random.Random(((seed or 0) << 32) + round_number)
    forward = rng.choice((False, True))
    result = []
    for index, cue in enumerate(cues):
        # Shuffle each pair of depth bands so short rounds exercise both distances.
        at_far = rng.choice((False, True)) if index % 2 == 0 else not at_far
        center = layout.near
        layer = "near"
        if layout.far is not None:
            anchor, other = (layout.far, layout.near) if at_far else (layout.near, layout.far)
            delta = other - anchor
            # Stay close enough to the anchor for the existing keyboard depth controls.
            fraction = min(.25, .60 * layout.depth_band / max(1e-9, abs(delta[2])))
            center = anchor + rng.random() * fraction * delta
            layer = "far" if at_far else "near"
        elif layout.single_layer_depth_anchors is not None:
            first, second = layout.single_layer_depth_anchors
            center = first + rng.random() * (second - first)
        distance = ROUND_TRIP_SPAN_M if round_trip else LATERAL_BIRD_SPEED_M_S * (cue.end_s - cue.start_s)
        left, right = _lateral_span(center, distance, intrinsics, radius)
        start, end = (left, right) if forward else (right, left)
        amplitude = (end - start) / 2 if round_trip else 0.
        if round_trip:
            start = end = (start + end) / 2
        result.append(replace(cue, layer="avoid" if cue.kind == "bomb" else layer,
                              start=center + (start, 0., 0.), end=center + (end, 0., 0.),
                              lateral_amplitude_m=amplitude))
        forward = not forward
    return tuple(result)


# Each entry assigns a reachable lane. Either hand may still intercept the bird.
# The second wave repeats the same screen path on two distinct depth planes.
_PRODUCT_WAVES = (
    ("warmup", (("left", "near", "red"), ("right", "near", "blue"), ("left", "near", "red"))),
    ("depth", (("right", "near", "yellow"), ("right", "far", "blue"),
               ("left", "near", "yellow"), ("left", "far", "red"))),
    ("crosswind", (("right", "near", "yellow"), ("left", "far", "blue"),
                   ("left", "near", "bomb"), ("right", "far", "yellow"))),
    ("finale", (("left", "far", "blue"), ("right", "near", "bomb"), ("right", "near", "red"),
                ("left", "near", "bomb"), ("left", "near", "red"), ("right", "far", "yellow"))),
)

# Release and exit times for the 66-second incoming strike course, in cue order.
# Longer opening flights teach the approach. Later cues arrive closer together,
# with extra recovery before each bomb and a short break before each new wave.
_STRIKE_CUE_TIMES = (
    (.90, 5.45), (6.20, 10.55), (11.30, 15.45),
    (16.30, 20.05), (20.55, 24.25), (24.80, 28.45), (28.95, 32.55),
    (33.45, 36.60), (37.00, 40.00), (41.20, 43.45), (44.10, 47.15),
    (48.20, 51.05), (51.95, 53.55), (53.90, 56.75),
    (57.65, 59.25), (59.60, 62.45), (62.80, 65.55),
)


def product_schedule(layout, duration, shoulders, calibration_hand, intrinsics, radius, seed, round_number,
                     chest_height=False, single_shoulder_y=None, *, strike_pacing=False):
    """Place alternating opportunities with the same projected path for each near/far teaching pair."""
    near = layout.near
    two_layers = layout.far is not None and near[2] - layout.far[2] > 2 * layout.depth_band
    if shoulders is None:
        # Half-body tracking can start with only one shoulder or wrist. Estimate a compact
        # pair of lanes around that measured hand until a new calibration is requested.
        mid_x = near[0] + (-.10 if calibration_hand == "left" else .10)
        shoulder_x = {"left": mid_x + .15, "right": mid_x - .15}
    else:
        mid_x = (shoulders[0][0] + shoulders[1][0]) * .5
        shoulder_x = {side: point[0] for side, point in zip(WRIST_HANDS, shoulders)}
    lanes = {}
    z_values = [near[2]]
    if two_layers:
        z_values.append(layout.far[2])
    elif layout.single_layer_depth_anchors is not None:
        z_values.extend(point[2] for point in layout.single_layer_depth_anchors)
    # Fit each angular lane at its closest (largest apparent radius) depth once.
    # Clipping each cue separately would break the same-projection teaching pair at a frame edge.
    closest = min(z_values)
    chest_rays = {}
    if chest_height and shoulders is not None:
        # Metric camera Y increases downward. A hanging calibration wrist measures
        # reach in depth, but makes a poor estimate of the height of a boxing guard.
        width = abs(shoulders[0][0] - shoulders[1][0])
        chest = np.clip(.30 * width, .085, .105)
        for side, shoulder in zip(WRIST_HANDS, shoulders):
            drop = np.clip(near[1] - shoulder[1], chest - .018, chest + .018)
            chest_rays[side] = (shoulder[1] + drop) / near[2]
    elif chest_height and single_shoulder_y is not None:
        # A partial upper body still gives a measured height, even when its
        # shoulder width and the height difference between sides are unknown.
        drop = np.clip(near[1] - single_shoulder_y, .07, .11)
        chest_rays = dict.fromkeys(WRIST_HANDS, (single_shoulder_y + drop) / near[2])
    for side in WRIST_HANDS:
        offset = np.clip(.83 * (shoulder_x[side] - mid_x), -.18, .18)
        amplitude = min(.12, .8 * abs(offset)) * closest / near[2]
        origin = near * (closest / near[2])
        center = origin.copy()
        shift = (mid_x + offset) * closest / near[2] - origin[0]
        if intrinsics is not None:
            def in_frame(fraction):
                edge = origin + (fraction * shift, 0., 0.)
                pixels = project(edge + [[-radius, 0, -radius], [radius, 0, -radius]], intrinsics)
                return np.all((0 <= pixels[:, 0]) & (pixels[:, 0] < intrinsics.width))
            shift *= _visible_reach_shift(1., in_frame)
        center[0] += shift
        left, right = _lateral_span(center, 2 * amplitude, intrinsics, radius)
        center[0] += (left + right) * .5
        direction = 1 if shoulder_x[side] >= mid_x else -1
        lanes[side] = (center[0] / closest, direction * (right - left) * .5 / closest)
    rng = random.Random(((seed or 0) << 32) + round_number)
    legacy_timing = ((start, end) for _, beats in STAGED_WAVES for start, end, _, _ in beats)
    timing = iter(_STRIKE_CUE_TIMES if strike_pacing else legacy_timing)
    cues = []
    for wave, opportunities in _PRODUCT_WAVES:
        for side, plane, kind in opportunities:
            start, end = next(timing)
            layer = plane if two_layers else "near"
            z = (layout.far if layer == "far" else near)[2]
            if wave not in ("warmup", "depth"):
                if two_layers:
                    separation = near[2] - layout.far[2]
                    jitter = rng.random() * min(.015, .2 * (separation - 2 * layout.depth_band))
                    z += -jitter if layer == "near" else jitter
                elif layout.single_layer_depth_anchors is not None:
                    back, front = layout.single_layer_depth_anchors
                    z = rng.uniform(back[2], front[2])
            ray_x, angular_span = lanes[side]
            center = np.array([ray_x * z, near[1] / near[2] * z, z])
            if side in chest_rays and kind != "bomb":
                # Both members of the depth teaching pair share a ray. Other beats
                # vary slightly in height without publishing targets above the shoulder.
                rise = (0., -.018, .014)[len(cues) % 3] if wave not in ("warmup", "depth") else 0.
                ray_y = chest_rays[side] + rise / near[2]
                if intrinsics is not None:
                    def visible_height(fraction):
                        y = near[1] / near[2] + fraction * (ray_y - near[1] / near[2])
                        edges = np.array([ray_x * closest, y * closest, closest]) + [
                            [0., -radius, -radius], [0., radius, -radius]]
                        pixels = project(edges, intrinsics)[:, 1]
                        return np.all((pixels >= 0) & (pixels < intrinsics.height))
                    ray_y = near[1] / near[2] + _visible_reach_shift(1., visible_height) * (ray_y - near[1] / near[2])
                center[1] = ray_y * z
            amplitude = angular_span * z
            name = "crosswind" if wave == "depth" and not two_layers else wave
            cues.append(Cue(len(cues) + 1, kind, "avoid" if kind == "bomb" else layer,
                            start * duration / 66., end * duration / 66., center, center, name, amplitude, side))
    return tuple(cues)


def _reserve_approach_time(cues, min_approach_s):
    # One input-gap allowance keeps the full lead visible between sampled frames.
    lead = min_approach_s + .12
    delay = 0.
    for cue in cues:
        span = cue.end_s - cue.start_s
        opening = 0. if cue.kind == "bomb" else lead
        extra = max(0., opening + 1.10 - span) if opening else 0.
        yield replace(cue, start_s=cue.start_s + delay, end_s=cue.end_s + delay + extra,
                      min_approach_s=opening)
        delay += extra


def build_schedule(layout, duration, intrinsics=None, radius=.08, *, study=None, double_bomb_wave=False,
                   wave_profile="classic", lateral_seed=None, round_number=1, round_trip=False,
                   product_round=False, shoulders=None, calibration_hand=None, incoming_balls=False,
                   long_approach=False, strike_round=False, chest_height=False, single_shoulder_y=None,
                   strike_pacing=False, min_approach_s=0.):
    if study is not None:
        return study.schedule(layout)
    if product_round or incoming_balls:
        paced = strike_pacing and strike_round and incoming_balls
        cues = product_schedule(layout, duration, shoulders, calibration_hand, intrinsics, radius, lateral_seed, round_number,
                                chest_height=chest_height, single_shoulder_y=single_shoulder_y, strike_pacing=paced)
        if incoming_balls:
            longer_course = strike_round and min_approach_s > 0.
            if longer_course:
                cues = _reserve_approach_time(cues, min_approach_s)
            rng = random.Random(((lateral_seed or 0) << 32) + round_number)
            incoming = []
            for cue in cues:
                # A real player faces the RGB-D sensor; increasing capture-camera Z
                # moves the ball from beyond the reach envelope toward the body.
                end = cue.start
                distance = rng.uniform(.32, .45)
                extended = long_approach and cue.kind != "bomb"
                start_s = cue.start_s
                if extended:
                    distance += .80
                if extended and not paced and not longer_course:
                    # Borrow only idle time. Keep a gap after every previous bird or hazard.
                    previous_end = incoming[-1].end_s if incoming else 0.
                    start_s = max(previous_end + .22 * duration / 66., start_s - .90 * duration / 66.)
                start_z = max(.12, end[2] - distance)
                uniform = strike_round and cue.kind != "bomb"
                runout = 0.
                if uniform:
                    # Cross the calibrated lane instead of expiring at its center.
                    # Narrow two-layer depth gates keep their spatial discrimination.
                    runout = min(layout.depth_band, .065)
                    speed = INCOMING_BIRD_SPEED_M_S
                    if layout.far is not None:
                        speed = min(speed, (runout + layout.depth_band) / .50)
                    end = end * ((end[2] + runout) / end[2])
                    ray_z = end[2] / np.linalg.norm(end)
                    available_s = (end[2] - .12) / (ray_z * speed)
                    if not cue.min_approach_s:
                        start_s = max(start_s, cue.end_s - available_s)
                    start_z = end[2] - ray_z * speed * (cue.end_s - start_s)
                    if cue.min_approach_s:
                        start_z = max(.12, start_z)
                start = end * (start_z / end[2])
                incoming.append(replace(cue, start=start, end=end, start_s=start_s, incoming=True,
                                        long_approach=extended, uniform=uniform, runout_z_m=runout,
                                        lateral_amplitude_m=cue.lateral_amplitude_m * .23))
            return tuple(incoming)
        return cues
    if wave_profile == "staged":
        cues = _staged_schedule(layout, duration, intrinsics, radius)
    else:
        cues = _classic_schedule(layout, duration, intrinsics, radius, double_bomb_wave)
    if lateral_seed is None and not round_trip:
        return cues
    return _lateral_schedule(cues, layout, intrinsics, radius, lateral_seed, round_number, round_trip)


@dataclass
class _WristPath:
    previous: np.ndarray | None = None
    must_exit: bool = True
    history: deque = field(default_factory=deque)


class InterceptRound:
    """Use observed wrists for scoring, and prediction only for presentation."""

    def __init__(self, config, *, study=None, arm_predictor=None):
        if config.intercept_practice and study is not None:
            raise ValueError("Practice mode cannot run the depth-guide study")
        if config.intercept_dual_hand and (config.intercept_practice or study is not None):
            raise ValueError("Dual-hand scoring requires a timed intercept round outside the depth-guide study")
        self._form_profile = config.intercept_form_profile
        self._form_enabled = self._form_profile is not None or config.intercept_game_form_score
        if self._form_profile is not None and not (
            config.intercept_incoming_balls and config.intercept_dual_hand and config.intercept_strike_round
        ):
            raise ValueError("Action assessment requires the two-hand incoming-bird strike round")
        self.config = config
        self.study = study
        self.tracker = SkeletonTracker(config)
        self.depth_guide = WristDepthGuide(config)
        self.arm_stream = ArmObservationStream(config)
        self.arm_display = ArmDisplayController(arm_predictor) if arm_predictor is not None and study is None else None
        self.wrist_display = WristDisplay(config) if config.intercept_rgb_preview and study is None else None
        self.intrinsics = None
        self.reset()

    def observe_input(self, frame, rgbd, landmarks, actions=(), host_pair_delta_s=None, *, intrinsics=None,
                      wrist_sources=None):
        self.host_pair_delta_s = host_pair_delta_s
        self.frame_actions = tuple(actions)
        self.raw_frame = frame
        self.landmarks = landmarks
        self.wrist_sources = wrist_sources
        self.intrinsics = rgbd.intrinsics if rgbd is not None else intrinsics

    @property
    def _guided_opening(self):
        return (self.config.intercept_product_round and self.config.intercept_dual_hand
                and self.config.intercept_hand_selection == "completed_reach" and self.study is None)

    def reset(self):
        saved = None
        if self._guided_opening and getattr(self, "layout", None) is not None and self._station_shoulders:
            saved = self.hand, self.layout, self._station_shoulders, self._product_shoulders
        self.recalibrate()
        if saved is not None:
            self._restart_station = saved
            self.phase = "verify_stance"

    def recalibrate(self):
        self.tracker.reset()
        self.depth_guide.reset()
        self.arm_stream.reset()
        self._hand_centers = {side: HandContactCenter() for side in WRIST_HANDS}
        self.arm_observation = None
        if self.arm_display is not None:
            self.arm_display.reset()
        if self.wrist_display is not None:
            self.wrist_display.reset()
        self.body = TorsoFollower(self.config) if self.config.intercept_follow_body and self.study is None else None
        self.paused = False
        self.hand = None
        self._legacy_hold = _WristHold()
        self._hand_holds = ({hand: _WristHold() for hand in ("left", "right")}
                            if self.config.intercept_hand_selection == "completed_reach" else {})
        self._calibration_hands = {}
        self._natural_reaches = {hand: NaturalReach() for hand in WRIST_HANDS} if self._guided_opening else {}
        self._rapid_reaches = {hand: RapidReach() for hand in self._natural_reaches}
        self._short_reaches = {(hand, part): ShortReach() for hand in self._natural_reaches
                               for part in ("fist_center", "wrist") if self.config.intercept_short_reach}
        self._opening_since = None
        self._station_shoulders = {}
        self._restart_station = None
        self._restart_since = None
        self._stance_observed_s = 0.
        self._reach_progress = {}
        self.layout = None
        self.cues = ()
        self.elapsed = 0.
        self._round_end_s = self.config.round_duration_s
        self.active_cue = None
        self._guidance_hand = None
        self._guidance_missing_since = None
        self.previous_time = self.previous_id = None
        self._wrist_paths = {hand: _WristPath() for hand in WRIST_HANDS}
        self.score = self.hits = self.combo = 0
        self.product_round = ((self.config.intercept_product_round or self.config.intercept_incoming_balls)
                              and self.config.intercept_dual_hand and self.study is None)
        self.strike_guide = (StrikeGuide(self.config.max_track_gap_s,
                                       forward_m=self.config.intercept_strike_guide_forward_m,
                                       minimum_depth_m=self.config.min_depth_m)
                             if self.product_round and self.config.intercept_incoming_balls
                             and self.config.intercept_strike_round and self.config.intercept_strike_guidance else None)
        self._product_shoulders = None
        self._preparation_heights = deque(maxlen=7)
        self._preparation_shoulder_heights = deque(maxlen=12)
        self._station_samples = deque()
        self._station_offset = None
        self.active_hits = 0
        self.course_finished = False
        self._shown = set()
        self._observable = set()
        self._intercepted = set()
        self.hearts = 3
        self.resolved = set()
        self.phase = "neutral"
        self._form_frames = deque(maxlen=256)
        self._form_result = None
        self._form_evaluated = self._form_reward = self._form_total_quality = 0
        self._form_subscore_totals = dict.fromkeys(("elbow_angle", "elbow_height", "fist_trajectory"), 0.)
        self._form_subscore_counts = dict.fromkeys(self._form_subscore_totals, 0)
        self._form_event_frame = -1
        self._practice_markers = None
        self._warmup_destination = None
        self._warmup_forward = False
        self.lost_s = 0.
        self._expiry_held = False
        self.round_number = getattr(self, "round_number", 0) + 1

    def invalidate_tracking(self):
        self.tracker.reset()
        self.depth_guide.reset()
        self.arm_stream.invalidate()
        if self.strike_guide is not None:
            self.strike_guide.clear_observations()
        self._hand_centers = {side: HandContactCenter() for side in WRIST_HANDS}
        self.arm_observation = None
        if self.wrist_display is not None:
            self.wrist_display.reset()
        self._wrist_paths = {hand: _WristPath() for hand in WRIST_HANDS}
        self._station_samples.clear()
        self.previous_time = self.previous_id = None
        self.lost_s = 0.
        self._guidance_missing_since = None
        self.request_reach_capture()

    def set_paused(self, paused):
        self.paused = paused
        self.invalidate_tracking()

    def request_reach_capture(self):
        self._legacy_hold.clear()
        for hold in self._hand_holds.values():
            hold.clear()
        for reach in self._natural_reaches.values():
            reach.clear()
        for reach in self._rapid_reaches.values():
            reach.clear()
        for reach in self._short_reaches.values():
            reach.clear()
        self._stance_observed_s = 0.

    def _wrist(self, frame, hand):
        joint = frame.joints.get(f"{hand}_wrist", Joint3D(None, invalid_reason="missing_joint"))
        if joint.is_observed and joint.confidence >= self.config.confidence_threshold:
            if self.config.min_depth_m <= joint.position[2] <= self.config.max_depth_m:
                return joint
            return Joint3D(None, invalid_reason="invalid_depth")
        return Joint3D(None, invalid_reason=joint.invalid_reason or "low_confidence")

    def _calibrate(self, frame, dt, raw_frame):
        if self._guided_opening:
            self._station_shoulders = {}
            for side in WRIST_HANDS:
                joint = frame.joints.get(f"{side}_shoulder")
                if (joint is not None and joint.is_observed and joint.confidence >= self.config.confidence_threshold
                        and self.config.min_depth_m <= joint.position[2] <= self.config.max_depth_m):
                    self._station_shoulders[side] = joint.position
            if self._restart_station is not None and self._verify_restart(frame, dt):
                return
        if self._hand_holds:
            self._calibrate_completed_reach(frame, dt, raw_frame)
        else:
            self._calibrate_first_visible(frame, dt)

    def _verify_restart(self, frame, dt):
        hand, layout, baseline, saved_pair = self._restart_station
        if self._restart_since is None:
            self._restart_since = frame.timestamp_s
        common = baseline.keys() & self._station_shoulders.keys()
        matching = common and all(np.linalg.norm(self._station_shoulders[k] - baseline[k]) <= .10 for k in common)
        ready = matching and any(self._wrist(frame, k).is_observed for k in WRIST_HANDS)
        self._stance_observed_s = self._stance_observed_s + dt if ready and dt > 0 else 0.
        if self._stance_observed_s >= .22:
            self._restart_station = None
            if self._product_shoulders is None:
                self._product_shoulders = saved_pair
            self._start_play(hand, layout)
            return True
        if frame.timestamp_s - self._restart_since < 1.0:
            return True
        self._restart_station = None
        self.phase = "neutral"
        return False

    def _opening_practice(self, wrists, dt):
        # Place a reachable preview in front of a measured hand. Keep it fixed
        # during the reach so that contact is meaningful even before calibration.
        measured = {k: w for k, w in wrists.items() if w.is_observed and w.depth_quality >= .60}
        if self._warmup_destination is None and measured:
            wrist = max(measured.values(), key=lambda w: w.depth_quality)
            # Lateral contact stays possible when a newcomer stands right at the
            # near limit. An 8 cm offset starts just outside the marker radius.
            inward = -.08 if wrist.position[0] >= 0. else .08
            self._warmup_destination = wrist.position + (inward, 0., 0.)
        if not self._warmup_forward:
            ready = [w for k, w in measured.items() if self._hand_holds[k].neutral_samples is not None
                     and w.position[2] >= self.config.min_depth_m + .10]
            if ready:
                wrist = max(ready, key=lambda w: w.depth_quality)
                self._warmup_destination = wrist.position + (0., 0., -.085)
                self._warmup_forward = True
        if self._practice_markers is None:
            point = np.array((0., .08, 1.10))
            if self._station_shoulders:
                point = np.mean(list(self._station_shoulders.values()), axis=0) + (0., .08, -.12)
                point[2] = np.clip(point[2], self.config.min_depth_m + .04, self.config.max_depth_m)
            self._practice_markers = [{"name": "warmup", "position": point.tolist()}]
        markers = self._practice_markers
        if self._warmup_destination is not None:
            current = np.array(markers[0]["position"])
            delta = self._warmup_destination - current
            fraction = min(1., .6 * min(max(dt, 0.), .12) / max(np.linalg.norm(delta), 1e-8))
            markers = self._practice_markers = [{"name": "warmup", "position": (current + fraction * delta).tolist()}]
        hands = wrist_states(wrists, getattr(self, "landmarks", {}), markers, self.config.confidence_threshold)
        return {"markers": markers, "hands": hands}

    def _usable_layout(self, layout):
        return layout is not None and (self.study is None or self.study.home_supported(layout))

    def _apply_bird_heights(self, layout):
        center = float(np.median(self._preparation_heights)) if self._preparation_heights else layout.near[1]
        spread = min(self.config.intercept_bird_height_range_m, .12)
        if spread or self.config.intercept_bird_shoulder_height:
            if self._preparation_shoulder_heights:
                shoulder_y = float(np.median(self._preparation_shoulder_heights))
            else:
                shoulders = self._product_shoulders or tuple(self._station_shoulders.values())
                shoulder_y = float(np.mean([p[1] for p in shoulders])) if shoulders else layout.near[1] - .12
            if self.config.intercept_bird_shoulder_height:
                center, spread = shoulder_y, 0.
            else:
                center = float(np.clip(center, shoulder_y + .06 + .5 * spread, shoulder_y + .18 - .5 * spread))
        seed = ((self.config.intercept_bird_seed or 0) << 32) + self.round_number
        rng = random.Random(seed)
        self.cues = tuple(c.at_height(center + rng.uniform(-.5 * spread, .5 * spread))
                          if c.kind != "bomb" else c for c in self.cues)

    def _start_play(self, hand, layout):
        self.hand = hand
        self.layout = layout
        if self.product_round:
            self.cues = build_schedule(layout, self.config.round_duration_s, self.intrinsics, self.config.target_radius_m,
                                       product_round=True, incoming_balls=self.config.intercept_incoming_balls,
                                       long_approach=self.config.intercept_long_approach,
                                       strike_round=self.config.intercept_strike_round,
                                       strike_pacing=self.config.intercept_strike_pacing,
                                       min_approach_s=self.config.intercept_min_approach_s,
                                       chest_height=self.config.intercept_chest_height,
                                       single_shoulder_y=(next(iter(self._station_shoulders.values()))[1]
                                                          if len(self._station_shoulders) == 1 else None),
                                       shoulders=self._product_shoulders, calibration_hand=hand,
                                       lateral_seed=self.config.intercept_bird_seed, round_number=self.round_number)
            if self.config.intercept_bird_level_flight and self.config.intercept_incoming_balls:
                self._apply_bird_heights(layout)
            if any(cue.min_approach_s for cue in self.cues):
                self._round_end_s = max(self._round_end_s, self.cues[-1].end_s + .20)
            self.course_references = {}
            for layer in ("near", "far"):
                if any(cue.layer == layer for cue in self.cues[:7]):
                    # Use each lane once; extra warm-up birds must not bias the centre.
                    anchors = [next(c.end for c in self.cues if c.layer == layer and c.opportunity_side == side)
                               for side in WRIST_HANDS]
                    self.course_references[f"reference_{layer}_m"] = np.mean(anchors, axis=0).tolist()
            self.phase = "play"
            return
        self.cues = build_schedule(layout, self.config.round_duration_s,
                                   self.intrinsics, self.config.target_radius_m, study=self.study,
                                   double_bomb_wave=self.config.intercept_double_bomb_wave,
                                   wave_profile=self.config.intercept_wave_profile,
                                   lateral_seed=self.config.intercept_bird_seed, round_number=self.round_number,
                                   round_trip=self.config.intercept_bird_round_trip)
        self.phase = "play"

    def _calibrate_first_visible(self, frame, dt):
        hold = self._legacy_hold
        hands = ("left", "right") if self.hand is None else (self.hand,)
        for hand in hands:
            wrist = self._wrist(frame, hand)
            if wrist.is_observed:
                self.hand = hand
                break
        else:
            hold.clear()
            if hold.neutral_samples is None:
                self.hand = None
            return
        current = wrist.position
        if hold.neutral_samples is not None:
            neutral = np.median(hold.neutral_samples, axis=0)
            if np.linalg.norm(neutral - current) < MIN_REACH_M:
                hold.clear()
                return
        result = hold.add(current, frame.timestamp_s, dt, self.config)
        if result is None:
            return
        samples, _ = result
        if hold.neutral_samples is None:
            hold.set_neutral(samples)
            self.phase = "extend"
        else:
            layout = reach_layout(hold.neutral_samples, samples, self.config, self.intrinsics, study=self.study)
            if self._usable_layout(layout):
                self._start_play(hand, layout)
            else:
                self.layout = None
                self.phase = "study_retry" if self.study is not None else "retry_reach"

    def _short_reach_layout(self, hand, frame, raw):
        def position(part):
            key = hand + "_" + part
            sample, checked = raw.joints.get(key), frame.joints.get(key)
            if (sample is not None and sample.provenance == "observed" and sample.position is not None
                    and sample.confidence >= (.72 if part == "shoulder" else .58) and sample.depth_quality >= .76
                    and self.config.min_depth_m + .025 <= sample.position[2] <= self.config.max_depth_m
                    and checked is not None and checked.is_observed):
                return sample.position
            return None

        shoulder = position("shoulder")
        for part in ("fist_center", "wrist"):
            point = position(part)
            if (part == "fist_center" and (self.arm_observation is None
                    or hand not in self.arm_observation.fist_centers_m)):
                point = None
            if point is not None and shoulder is not None and not .05 <= np.linalg.norm(point - shoulder) <= .80:
                point = None
            knuckles = None
            if point is not None and part == "wrist":
                digits = [position(name) for name in ("index", "pinky", "thumb")]
                nearby = [p for p in digits if p is not None and np.linalg.norm(p - point) <= .125]
                if len(nearby) >= 2:
                    knuckles = np.median(nearby, axis=0)
            motion = self._short_reaches[hand, part].update(frame.timestamp_s, point, shoulder, knuckles)
            if motion is not None:
                layout = reach_layout(*motion, self.config, self.intrinsics, compact=True,
                                      single_reason="short_observed_" + part)
                if layout is not None:
                    return layout
        return None

    def _calibrate_completed_reach(self, frame, dt, raw_frame):
        candidates = []
        compact = self.config.intercept_compact_calibration and self.study is None
        min_reach = COMPACT_MIN_REACH_M if compact else MIN_REACH_M
        guard_depth = self.config.intercept_guard_min_depth_m or self.config.min_depth_m
        if self._opening_since is None:
            self._opening_since = frame.timestamp_s
        for hand, hold in self._hand_holds.items():
            wrist = self._wrist(frame, hand)
            shoulder = frame.joints.get(f"{hand}_shoulder") if self.config.intercept_check_shoulder_drift else None
            reference = shoulder.position if shoulder is not None and shoulder.provenance == "observed" else None
            status = "missing"
            if self._guided_opening:
                raw_wrist = raw_frame.joints.get(hand + "_wrist")
                motion = self._natural_reaches[hand].update(frame.timestamp_s, wrist, shoulder, raw_wrist)
                rapid = self._rapid_reaches[hand].update(frame.timestamp_s, wrist, raw_wrist,
                                                        raw_frame.joints.get(hand + "_shoulder"))
                if motion is None:
                    motion = rapid
                if motion is not None:
                    layout = reach_layout(*motion, self.config, self.intrinsics, compact=compact)
                    if self._usable_layout(layout):
                        delta = np.median(motion[0][:, 2]) - np.median(motion[1][:, 2])
                        candidates.append((hand, layout, delta))
                if self._short_reaches and frame.timestamp_s - self._opening_since >= 4.:
                    candidate = self._short_reach_layout(hand, frame, raw_frame)
                    if candidate is not None:
                        candidates.append((hand, candidate, 0.))
            if not wrist.is_observed:
                hold.expire(frame.timestamp_s, COMPACT_MAX_WRIST_GAP_S if compact else 0.)
            elif (self._guided_opening and hold.neutral_samples is None
                  and wrist.position[2] < guard_depth + min_reach):
                hold.clear()
                status = "move_back"
            elif hold.neutral_samples is None or wrist.position[2] - hold.neutral_depth_m >= min_reach:
                status = "neutral"
                result = hold.add(wrist.position, frame.timestamp_s, dt, self.config, reference, compact=compact)
                if result is not None:
                    hold.set_neutral(*result)
                    status = "ready"
            elif hold.neutral_depth_m - wrist.position[2] < min_reach:
                status = "ready"
                hold.clear()
            else:
                status = "extend"
                result = hold.add(wrist.position, frame.timestamp_s, dt, self.config, reference, compact=compact)
                if result is not None:
                    samples, extended_shoulder = result
                    drift_limit = max(MIN_REACH_M, 2 * self.config.calibration_motion_m)
                    if (hold.neutral_shoulder is not None and extended_shoulder is not None
                            and np.linalg.norm(extended_shoulder - hold.neutral_shoulder) > drift_limit):
                        hold = self._hand_holds[hand] = _WristHold()
                        status = "stance"
                    else:
                        layout = reach_layout(hold.neutral_samples, samples, self.config, self.intrinsics,
                                              compact=compact, study=self.study)
                        if self._usable_layout(layout):
                            forward = hold.neutral_depth_m - float(np.median(samples[:, 2]))
                            candidates.append((hand, layout, forward))
                        else:
                            status = "retry"
            self._calibration_hands[hand] = status
            forward_m = None
            if status in ("ready", "extend", "retry"):
                forward_m = hold.neutral_depth_m - float(wrist.position[2])
            held_s = None
            if hold.started_s is not None:
                held_s = hold.last_sample_s - hold.started_s
                if compact:
                    held_s = min(held_s, 2 * hold.observed_s)
            self._reach_progress[hand] = ReachHoldProgress(held_s, forward_m, hold.restarted_after_motion)

        if candidates:
            hand, layout, _ = max(candidates, key=lambda item: (item[1].far is not None, -item[1].jitter_m, item[2]))
            self._start_play(hand, layout)
        elif "stance" in self._calibration_hands.values():
            self.phase = "retry_stance"
        elif "retry" in self._calibration_hands.values():
            self.phase = "study_retry" if self.study is not None else "retry_reach"
        elif self._guided_opening and not any(hold.neutral_samples is not None for hold in self._hand_holds.values()):
            self.phase = "move_back" if "move_back" in self._calibration_hands.values() else "neutral"
        elif self.phase in ("neutral", "retry_stance", "move_back") and any(hold.neutral_samples is not None for hold in self._hand_holds.values()):
            self.phase = "extend"

    def _disk_contact(self, cue):
        return cue is not None and cue.kind != "bomb" and self.config.intercept_bird_collision_area_scale != 1.

    def _contact_radius(self, cue):
        bird_radius = self.config.target_radius_m
        if self._disk_contact(cue):
            bird_radius *= math.sqrt(self.config.intercept_bird_collision_area_scale)
        elif cue is not None and cue.kind != "bomb":
            bird_radius *= self.config.intercept_bird_collision_volume_scale ** (1. / 3.)
        return self.config.hand_radius_m + bird_radius - self.config.overlap_depth_m

    def _contact_vertical_ratio(self, cue, radius):
        if not self._disk_contact(cue):
            return 1.
        margin = self.config.hand_radius_m - self.config.overlap_depth_m
        return 1. + (self.config.intercept_bird_collision_vertical_scale - 1.) * (radius - margin) / radius

    def _contact_band(self, cue):
        if self._disk_contact(cue):
            disk_depth = .5 * self.config.target_radius_m + self.config.hand_radius_m - self.config.overlap_depth_m
            return min(disk_depth, self.layout.depth_band) if self.layout.far is not None else disk_depth
        if (cue is not None and self.layout.far is None
                and (cue.uniform or (cue.long_approach and self.config.intercept_body_reach))):
            # With no second scoring plane, the two collision volumes define contact.
            return self._contact_radius(cue)
        return self.layout.depth_band

    def _inside(self, wrist, center, cue=None):
        radius = self._contact_radius(cue)
        delta = wrist - center
        distance = (math.hypot(delta[0], delta[1] / self._contact_vertical_ratio(cue, radius))
                    if self._disk_contact(cue) else np.linalg.norm(delta))
        return abs(delta[2]) <= self._contact_band(cue) and distance <= radius

    def _observe_station(self, tracked):
        stamp = tracked.timestamp_s
        while self._station_samples and stamp - self._station_samples[0][0] > 2.:
            self._station_samples.popleft()
        def point(name):
            j = tracked.joints.get(name)
            if (j is not None and j.is_observed and j.provenance == "observed" and j.depth_quality >= .7
                    and j.confidence >= self.config.confidence_threshold
                    and self.config.min_depth_m <= j.position[2] <= self.config.max_depth_m):
                return j.position
            return None

        pair = [point(side + "_shoulder") for side in WRIST_HANDS]
        nose = point("nose")
        if all(p is not None for p in pair):
            span = np.abs(pair[0] - pair[1])
            if .14 <= span[0] <= .65 and span[1] <= .17 and span[2] <= .20:
                center = (pair[0] + pair[1]) * .5
                if nose is None or abs(center[2] - (nose[2] + .06)) < .16:
                    self._station_samples.append((stamp, center))
                    return
        # A punching arm may cover one shoulder. A measured face plus the other
        # shoulder can still place the chest; never infer station from a hand.
        if nose is None or self._product_shoulders is None:
            return
        offset = np.mean(self._product_shoulders, axis=0) - self._product_shoulders
        for i, p in enumerate(pair):
            if (p is not None and .035 <= abs(p[0] - nose[0]) <= .38 and -.03 <= p[1] - nose[1] <= .38
                    and abs(p[2] - (nose[2] + .06)) < .13):
                center = p.copy()
                center[:2] += offset[i, :2]
                self._station_samples.append((stamp, center))
                return

    def _place_incoming(self, cue, stamp):
        if self._product_shoulders is None:
            return cue
        samples = self._station_samples
        if (len(samples) < 4 or samples[-1][0] - samples[0][0] < .15
                or stamp - samples[-1][0] > 1.2):
            return cue
        centers = np.array([position for _, position in samples])
        median = np.median(centers[-9:], axis=0)
        reliable = np.linalg.norm(centers - median, axis=1) <= .11
        if reliable.sum() < 4:
            return cue
        return incoming_lane_at_station(cue, np.median(centers[reliable], axis=0), self.layout,
                                        self._product_shoulders, self.config, self.intrinsics)

    def _contact(self, cue, wrist, path, old_elapsed):
        if path.must_exit or path.previous is None or self.elapsed <= old_elapsed:
            path.must_exit = self._inside(wrist, cue.position(self.elapsed), cue)
            return None
        elapsed_start = max(old_elapsed, cue.earliest_strike_s) if cue.min_approach_s else old_elapsed
        elapsed_end = min(cue.end_s, self.elapsed)
        if elapsed_end <= elapsed_start:
            return None
        duration = self.elapsed - old_elapsed
        first = (elapsed_start - old_elapsed) / duration
        last = (elapsed_end - old_elapsed) / duration
        motion = wrist - path.previous
        wrist_start = path.previous if first == 0. else path.previous + motion * first
        wrist_end = path.previous + motion * last
        radius = self._contact_radius(cue)
        knots = tuple(((t - elapsed_start) / (elapsed_end - elapsed_start), cue.position(t))
                      for t in cue.motion_knots(elapsed_start, elapsed_end))
        fraction = flight_contact_fraction(wrist_start, wrist_end, cue.position(elapsed_start),
                                           cue.position(elapsed_end), radius, self._contact_band(cue), knots,
                                           disk=self._disk_contact(cue), vertical_ratio=self._contact_vertical_ratio(cue, radius))
        if fraction is None or (elapsed_end == cue.end_s and fraction >= 1.):
            return None
        return first + fraction * (last - first)

    def _select_guidance_hand(self, preferred, measured, timestamp_s):
        if self._guidance_hand is None or self._guidance_hand in measured:
            self._guidance_hand = self._guidance_hand or preferred
            self._guidance_missing_since = None
        elif self._guidance_missing_since is None:
            self._guidance_missing_since = timestamp_s
        elif timestamp_s + 1.e-9 >= self._guidance_missing_since + GUIDANCE_HAND_TIMEOUT_S:
            self._guidance_hand = preferred
            self._guidance_missing_since = None
        return self._guidance_hand

    def _hand_closes_on_bird(self, cue, path, wrist, fraction, old_elapsed, old_time, stamp):
        contact_elapsed = old_elapsed + fraction * (self.elapsed - old_elapsed)
        center = cue.position(contact_elapsed)
        movement = wrist - path.previous
        to_bird = center - path.previous
        dt = stamp - old_time
        # Parked hands and hands withdrawing with the bird cannot initiate a strike.
        # A hook can approach from the side while remaining at the same depth.
        if movement[2] > .001 + .05 * dt or movement @ to_bird <= .08 * dt * np.linalg.norm(to_bird):
            return False
        contact = path.previous + fraction * movement
        distance = np.linalg.norm(contact - center)
        event_time = old_time + fraction * dt
        stroke = max(.035, 2 * self.layout.jitter_m)
        for elapsed, previous_stamp, hand in reversed(path.history):
            if elapsed < cue.start_s or event_time - previous_stamp > .32:
                break
            if (contact[2] <= hand[2] + .012 and np.linalg.norm(hand - center) >= distance + stroke
                    and np.linalg.norm(hand - cue.position(elapsed)) >= distance + .018):
                return True
        return False

    def _strike_fraction(self, cue, path, wrist, entry, old_elapsed, old_time, stamp):
        if self._hand_closes_on_bird(cue, path, wrist, entry, old_elapsed, old_time, stamp):
            return entry
        # A bird can reach a guard before the player reacts. Look through the
        # overlap for the subsequent stroke, without accepting the initial block.
        span = min(1., (cue.end_s - old_elapsed) / (self.elapsed - old_elapsed))
        start_delta = path.previous - cue.position(old_elapsed)
        relative_step = (wrist - path.previous) * span - (cue.position(old_elapsed + span * (self.elapsed - old_elapsed))
                                                          - cue.position(old_elapsed))
        length_sq = relative_step @ relative_step
        if length_sq <= 1e-12:
            return None
        closest = float(np.clip(-(start_delta @ relative_step) / length_sq, 0., 1.)) * span
        if closest <= entry or (old_elapsed + closest * (self.elapsed - old_elapsed)) >= cue.end_s:
            return None
        hand = path.previous + closest * (wrist - path.previous)
        center = cue.position(old_elapsed + closest * (self.elapsed - old_elapsed))
        if (self._inside(hand, center, cue)
                and self._hand_closes_on_bird(cue, path, wrist, closest, old_elapsed, old_time, stamp)):
            return closest
        return None

    def _remember_form_frame(self, frame, status, wrists, measured, sources):
        cutoff = frame.timestamp_s - 1.
        while self._form_frames and self._form_frames[0]["timestamp_s"] < cutoff:
            self._form_frames.popleft()

        def point(joint):
            return {"position": joint.position.tolist() if joint.position is not None else None,
                    "confidence": joint.confidence, "provenance": joint.provenance,
                    "depth_quality": joint.depth_quality, "invalid_reason": joint.invalid_reason,
                    "age_s": joint.age_s}

        shot = {"round": self.round_number, "phase": self.phase,
                "interaction_centers": {side: position.tolist() for side, position in measured.items()},
                "interaction_sources": sources}
        row = {"frame_id": frame.frame_id, "timestamp_s": frame.timestamp_s, "status": status,
               "actions": getattr(self, "frame_actions", ()), "round": shot, "events": [],
               "raw_joints": {name: point(joint) for name, joint in frame.joints.items()},
               "observed": {side: point(joint) for side, joint in wrists.items()}}
        if frame.fist_anchors:
            row["fist_anchors"] = {side: asdict(anchor) for side, anchor in frame.fist_anchors.items()}
        self._form_frames.append(row)

    def _form_points(self, frame, cue, hand, timestamp, contact_position):
        from .strike_form import assess_hit, score_game_hit

        event = {"timestamp_s": timestamp, "hand": hand, "target_id": cue.target_id, "attack_id": cue.target_id,
                 "points": 15, "round": self.round_number, "frame_id": frame.frame_id, "kind": "hit",
                 "incoming": True, "active": True, "contact_position_m": contact_position.tolist()}
        profile = self._form_profile or {}
        assessor = score_game_hit if self.config.intercept_game_form_score else assess_hit
        result = assessor(tuple(self._form_frames), event, template=profile.get("template"),
                          calibrations=profile.get("calibrations"), max_gap_s=self.config.max_track_gap_s)
        self._form_event_frame = frame.frame_id
        self._form_result = result
        if result["score"] is not None:
            self._form_evaluated += 1
            self._form_total_quality += result["score"]
            for name, value in result["subscores"].items():
                self._form_subscore_totals[name] += value
                self._form_subscore_counts[name] += 1
        points = result["total_points"]
        self._form_reward += result["bonus_points"] or 0
        result["recorded_points"] = points
        return points

    def _form_summary(self, frame_id):
        profile = self._form_profile
        form = {"scored": bool(profile and profile["template"]["evidence"] == "validated"),
                "evaluated": self._form_evaluated, "total_strikes": self.active_hits, "bonus": self._form_reward}
        if self.config.intercept_game_form_score:
            form.update(game_score=True, mean_quality=0.)
        if self._form_evaluated:
            form["mean_quality"] = self._form_total_quality / self._form_evaluated
            breakdown = dict.fromkeys(self._form_subscore_totals, -1.) if self.config.intercept_game_form_score else {}
            for name, count in self._form_subscore_counts.items():
                if count:
                    breakdown[name] = self._form_subscore_totals[name] / count
            form["mean_subscores"] = breakdown
        if self._form_event_frame == frame_id:
            form["assessment"] = self._form_result
        return form

    def _resolve(self, cue, hand, fraction, old_elapsed, old_time, frame, wrist):
        self.resolved.add(cue.target_id)
        event_time = old_time + fraction * (frame.timestamp_s - old_time)
        collision_time = old_elapsed + fraction * (self.elapsed - old_elapsed)
        center = cue.position(collision_time)
        if cue.kind == "bomb":
            self.hearts -= 1
            self.combo = 0
            points, kind = 0, "bomb_hit"
        else:
            self.combo += 1
            self.hits += 1
            points, kind = 10, "hit"
            if self.product_round:
                path = self._wrist_paths[hand]
                at_contact = path.previous + fraction * (wrist - path.previous)
                # Compare hand travel toward a fixed contact location. A moving bird
                # approaching a stationary hand therefore earns only a basic block.
                distance = np.linalg.norm(at_contact - center)
                threshold = max(.035, 2 * self.layout.jitter_m)
                active = self.config.intercept_strike_round or any(stamp >= event_time - .50 and elapsed >= cue.start_s
                             and np.linalg.norm(point - center) - distance >= threshold
                             for elapsed, stamp, point in path.history)
                self._intercepted.add(cue.target_id)
                if active:
                    self.active_hits += 1
                    points = (self._form_points(frame, cue, hand, event_time, center)
                              if self._form_enabled else 15)
            self.score += points
        self._wrist_paths[hand].must_exit = True
        event = HitEvent(event_time, hand, cue.target_id, cue.target_id, points)
        if self._form_enabled:
            self._form_frames[-1]["events"].append(asdict(event))
        return event, kind, center.tolist()

    def _practice_step(self, tracked, dt, wrist_visual, arm_display, depth_warnings):
        if self._practice_markers is None:
            shoulders = [tracked.joints.get(f"{side}_shoulder") for side in ("left", "right")]
            if all(joint is not None and joint.is_observed and self.config.min_depth_m <= joint.position[2]
                   <= self.config.max_depth_m for joint in shoulders):
                depth = sum(float(joint.position[2]) for joint in shoulders) * .5
                self._practice_markers = reference_markers(self.config, depth)
        markers = self._practice_markers or reference_markers(self.config)
        fists = {hand: self._wrist(tracked, hand) for hand in ("left", "right")}
        hands = wrist_states(fists, getattr(self, "landmarks", {}), markers, self.config.confidence_threshold)
        detail = {"phase": "practice", "round": self.round_number, "hand": None, "hearts": 3, "combo": 0,
                  "practice": {"markers": markers, "hands": hands}}
        if self.body is not None:
            if self.paused:
                detail["body_motion"] = self.body.snapshot("held")
            else:
                if self.body.shoulder_origin is None:
                    self.body.calibrate(tracked, dt)
                detail["body_motion"] = self.body.update(tracked, dt)
        diagnostics = {hand: joint.invalid_reason for hand, joint in fists.items() if not joint.is_observed}
        return SceneState(tracked, (), 0, 0, 0., (), "PAUSED" if self.paused else "PRACTICE",
                          fists=fists, diagnostics=diagnostics, display_joints=self.tracker.display_joints,
                          intercept=detail, wrist_visual=wrist_visual, arm_display=arm_display,
                          depth_warnings=depth_warnings)

    def step(self, frame):
        old_time = self.previous_time
        dt = frame.timestamp_s - old_time if old_time is not None else 0.
        # Flight time is shared by both hands. A short skipped capture ID invalidates
        # swept contacts, but its timestamp is still a valid measure of flight time.
        strike_clock = self.product_round and self.config.intercept_strike_round
        clock_continues = (old_time is not None and frame.frame_id > self.previous_id
                           and 0 < dt <= self.config.max_track_gap_s
                           and any(path.previous is not None for path in self._wrist_paths.values()))
        contiguous = (old_time is not None and frame.frame_id == self.previous_id + 1
                      and 0 < dt <= self.config.max_track_gap_s)
        if not contiguous:
            self.invalidate_tracking()
        self.previous_time, self.previous_id = frame.timestamp_s, frame.frame_id
        tracked = self.tracker.update(frame)
        place_from_body = (self.product_round and self.config.intercept_incoming_balls
                           and self.config.intercept_body_reach)
        if place_from_body and not self.paused:
            self._observe_station(tracked)
        depth_warnings = self.depth_guide.update(frame, tracked) if not self.paused and self.study is None else {}
        arm_display = None
        if getattr(self, "raw_frame", None) is frame and not self.paused:
            self.arm_observation = self.arm_stream.update(
                frame, self.landmarks, self.intrinsics, validated=tracked, actions=self.frame_actions,
                host_pair_delta_s=self.host_pair_delta_s, wrist_sources=self.wrist_sources,
            )
            if (self.arm_observation is not None
                    and (self.config.intercept_strike_round or self.arm_observation.fist_centers_m
                         or self.arm_observation.fist_anchors)
                    and self.arm_display is None and self.study is None):
                self.arm_display = ArmDisplayController(None)
            if self.arm_display is not None and self.arm_observation is not None:
                arm_display = self.arm_display.update(self.arm_observation, measured_joints=tracked.joints)
        wrist_visual = {}
        if self.wrist_display is not None and not self.paused and getattr(self, "raw_frame", None) is frame:
            wrist_visual = self.wrist_display.update(tracked, self.landmarks, self.intrinsics)
        if self.config.intercept_practice:
            return self._practice_step(tracked, dt if contiguous else 0., wrist_visual, arm_display, depth_warnings)
        wrist = self._wrist(tracked, self.hand)
        dual_hand = self.config.intercept_dual_hand
        wrists = ({hand: self._wrist(tracked, hand) for hand in WRIST_HANDS} if dual_hand
                  else {self.hand: wrist} if self.hand else {})
        center_sources = {}
        if self.config.intercept_product_round and dual_hand and self.study is None and not self.paused:
            for side, joint in wrists.items():
                wrists[side], center_sources[side] = self._hand_centers[side].update(
                    side, joint, frame, self.arm_observation, dt if contiguous else 0.,
                    tracked=tracked if self.phase == "play" and self.config.intercept_finger_bridge else None,
                    depth_limits=(self.config.min_depth_m, self.config.max_depth_m))
        measured = {hand: joint.position for hand, joint in wrists.items() if joint.is_observed}
        guide = self.strike_guide
        if guide is not None and not self.cues and not self.paused:
            guide.measure_warmup(frame.timestamp_s, {hand: point for hand, point in measured.items()
                                                       if wrists[hand].depth_quality >= .65})
        paths = self._wrist_paths
        for hand, path in paths.items():
            if hand not in measured:
                path.previous = None
                path.must_exit = True
                path.history.clear()
                if guide is not None:
                    guide.lose_hand(hand)
        events = ()
        old_elapsed = self.elapsed
        before = self.active_cue
        result = None
        boundaries = {}
        missed = []
        if self.product_round and self.course_finished:
            status = "FINISHED"
        elif self.paused:
            status = "PAUSED"
        elif not self.cues:
            old_phase = self.phase
            if self.config.intercept_bird_guard_height and measured:
                self._preparation_heights.append(float(np.median([point[1] for point in measured.values()])))
            if self.product_round:
                pair = [tracked.joints.get(side + "_shoulder") for side in WRIST_HANDS]
                if (all(joint is not None and joint.is_observed and joint.confidence >= self.config.confidence_threshold
                        for joint in pair) and .14 <= abs(pair[0].position[0] - pair[1].position[0]) <= .65):
                    self._product_shoulders = tuple(joint.position.copy() for joint in pair)
                    if abs(pair[0].position[1] - pair[1].position[1]) <= .16:
                        self._preparation_shoulder_heights.append(
                            float((pair[0].position[1] + pair[1].position[1]) * .5))
            if self.body is not None and old_phase in ("neutral", "retry_stance", "move_back", "verify_stance"):
                self.body.calibrate(tracked, dt if contiguous else 0.)
            self._calibrate(tracked, dt if contiguous else 0., frame)
            if self.body is not None and self.phase == "retry_stance" and old_phase != self.phase:
                self.body = TorsoFollower(self.config)
            status = "CALIBRATING"
        elif not measured:
            self.lost_s += dt if contiguous else 0.
            if not strike_clock and not self._expiry_held and self.lost_s <= self.config.calibration_grace_s and contiguous:
                next_elapsed = min(self._round_end_s, self.elapsed + dt)
                # Once the next step would expire this cue, keep its remaining time until reacquisition.
                self._expiry_held = (self.config.intercept_require_tracking_at_expiry and before is not None
                                     and before.target_id not in self.resolved and next_elapsed + 1e-9 >= before.end_s)
                if not self._expiry_held:
                    self.elapsed = next_elapsed
            status = "TRACKING LOST"
        else:
            self.lost_s = 0.
            self._expiry_held = False
            advance = clock_continues if strike_clock else (
                contiguous and any(paths[hand].previous is not None for hand in measured))
            if advance:
                self.elapsed = min(self._round_end_s, self.elapsed + dt)
            status = "RUNNING"
        active = next((cue for cue in self.cues if cue.start_s <= self.elapsed < cue.end_s), None)
        if place_from_body and active is not None and active is not before:
            self._station_offset = None
            if active.long_approach:
                placed = self._place_incoming(active, frame.timestamp_s)
                if placed is not active:
                    self._station_offset = placed.end - active.end
                    self.cues = tuple(placed if cue is active else cue for cue in self.cues)
                    active = placed
        if self._form_enabled:
            self._remember_form_frame(frame, status, wrists, measured, center_sources)
        if status == "RUNNING":
            contacts = []
            for hand, position in measured.items():
                path = paths[hand]
                if before is not None and old_elapsed < before.end_s <= self.elapsed and path.previous is not None:
                    # Keep each outgoing trajectory at the target's exclusive end.
                    last_active = np.nextafter(before.end_s, old_elapsed)
                    fraction = (last_active - old_elapsed) / (self.elapsed - old_elapsed)
                    last_wrist = path.previous + (position - path.previous) * fraction
                    boundaries[hand] = {"id": before.target_id, "timestamp_s": old_time + dt * fraction,
                                        "bird": before.position(last_active).tolist(), "wrist": last_wrist.tolist()}
                if before is not None and before.target_id not in self.resolved:
                    if guide is not None and guide.cue is before:
                        guide.observe_stroke(hand, path.previous, position, min(self.elapsed, before.end_s), dt)
                    fraction = self._contact(before, position, path, old_elapsed)
                    if fraction is not None:
                        if self.product_round and self.config.intercept_strike_round and before.kind != "bomb":
                            fraction = self._strike_fraction(before, path, position, fraction, old_elapsed,
                                                             old_time, frame.timestamp_s)
                            if fraction is None and guide is not None:
                                guide.overlap_rejected(before.target_id)
                        if fraction is not None:
                            contacts.append((fraction, hand))
            if contacts:
                fraction, winner = min(contacts)
                result = self._resolve(before, winner, fraction, old_elapsed, old_time, frame, measured[winner])
                events = (result[0],)
                if guide is not None:
                    guide.finish(before.target_id, self.elapsed, hit=True)
            if active is not None and active is not before:
                for hand, position in measured.items():
                    paths[hand].must_exit = self._inside(position, active.position(self.elapsed), active)
        self.active_cue = active
        if self.elapsed > old_elapsed:
            for cue in self.cues:
                if old_elapsed < cue.end_s <= self.elapsed and cue.target_id not in self.resolved:
                    self.resolved.add(cue.target_id)
                    if cue.kind != "bomb":
                        self.combo = 0
                        missed.append(cue.target_id)
                        if guide is not None:
                            guide.finish(cue.target_id, self.elapsed, hit=False)
        for hand, path in paths.items():
            path.previous = measured.get(hand) if status == "RUNNING" else None
            if self.product_round and path.previous is not None:
                while path.history and path.history[0][1] < frame.timestamp_s - .50:
                    path.history.popleft()
                path.history.append((self.elapsed, frame.timestamp_s, path.previous))
        if self.hearts == 0 or self.elapsed >= self._round_end_s:
            status = "FINISHED"
            self.course_finished = self.product_round
        visible = active is not None and active.target_id not in self.resolved and status != "FINISHED"
        strike_presentation = None
        if guide is not None:
            radius = self._contact_radius(active if visible else None)
            if visible:
                guide.activate(active, radius, self._contact_band(active), self.config.target_radius_m,
                               contact_fraction, disk=self._disk_contact(active),
                               vertical_ratio=self._contact_vertical_ratio(active, radius))
            else:
                guide.activate(None, radius, radius, self.config.target_radius_m, contact_fraction)
            if status == "RUNNING":
                strike_presentation = guide.snapshot(self.elapsed)
        focus = self.hand
        if dual_hand and measured and visible:
            center = active.position(self.elapsed)
            focus = min(measured, key=lambda hand: np.linalg.norm(measured[hand] - center))
        guided = dual_hand and visible and active.kind != "bomb"
        if not guided or active is not before:
            self._guidance_hand = self._guidance_missing_since = None
        guidance_hand = None
        if guided and status == "RUNNING":
            guidance_hand = self._select_guidance_hand(focus, measured, frame.timestamp_s)
        else:
            self._guidance_missing_since = None
        targets = ((Target(active.target_id, guidance_hand or focus, active.position(self.elapsed),
                           self.config.target_radius_m, True),) if visible else ())
        next_target_in_s = None
        upcoming = None
        if status == "RUNNING" and not visible and self.study is None:
            upcoming = next((cue for cue in self.cues if cue.start_s > self.elapsed), None)
            if upcoming is not None:
                next_target_in_s = upcoming.start_s - self.elapsed
        feedback = {}
        feedback_hand = guidance_hand or focus
        if visible and status == "RUNNING" and feedback_hand in measured and active.kind != "bomb":
            delta = measured[feedback_hand] - targets[0].center
            lateral = float(np.linalg.norm(delta[:2]))
            depth = float(delta[2])
            radius = self._contact_radius(active)
            band = self._contact_band(active)
            plane_distance = math.hypot(delta[0], delta[1] / self._contact_vertical_ratio(active, radius))
            surface_gap = (max(plane_distance - radius, abs(depth) - band) if self._disk_contact(active)
                           else float(np.linalg.norm(delta)) - radius)
            if paths[feedback_hand].must_exit and surface_gap <= 0 and abs(depth) <= band:
                reason = "leave_target"
            elif active.long_approach and self.config.intercept_body_reach and surface_gap > 0:
                reason = "off_axis" if lateral >= abs(depth) else ("extend" if depth > 0 else "retract")
            else:
                reason = ("off_axis" if plane_distance > radius else "extend" if depth > band
                          else "retract" if depth < -band else "aligned")
            feedback[feedback_hand] = HandFeedback(reason, surface_gap, depth, lateral)
        if not dual_hand:
            wrists = {self.hand: wrist} if self.hand else {}
        diagnostics = {hand: joint.invalid_reason for hand, joint in wrists.items() if not joint.is_observed}
        detail = {"phase": self.phase, "round": self.round_number, "elapsed_s": self.elapsed,
                  "hearts": self.hearts, "combo": self.combo, "hand": focus,
                  "kind": active.kind if visible else None, "layer": active.layer if visible else None,
                  "depth_band_m": self._contact_band(active) if self.layout else None,
                  "depth_jitter_m": self.layout.jitter_m if self.layout else None,
                  "levels": (2 if self.layout.far is not None else 1) if self.layout else 0,
                  "missed": missed, "boundary_sample": None if dual_hand else boundaries.get(self.hand),
                  "event_kind": result[1] if result else None,
                  "contact_position": result[2] if result else None}
        if dual_hand:
            detail.update(dual_hand=True, calibration_hand=self.hand, boundary_samples=boundaries)
        if self.product_round:
            if visible and active.kind != "bomb":
                self._shown.add(active.target_id)
                if active.opportunity_side in measured and status == "RUNNING":
                    self._observable.add(active.target_id)
            result_name = "playing"
            if status == "FINISHED":
                result_name = "out_of_hearts" if not self.hearts else "qualified" if self.active_hits else "completed"
            detail.update(product_round=True, active_hits=self.active_hits, blocks=self.hits - self.active_hits,
                          bombs_hit=3 - self.hearts, result=result_name,
                          opportunity_side=active.opportunity_side if visible else None)
            if self.config.intercept_incoming_balls:
                detail["incoming_balls"] = True
            if self.config.intercept_strike_round:
                detail["strike_required"] = True
                if visible and active.uniform and (self.config.intercept_strike_pacing or active.min_approach_s):
                    # Indicate the calibrated lane window independently of the player's fist position.
                    in_lane = self._inside(active.strike_plane, targets[0].center, active)
                    detail["strike_phase"] = "ready" if in_lane and self.elapsed >= active.earliest_strike_s else "approach"
            opportunities = {}
            for side in WRIST_HANDS:
                assigned = {cue.target_id for cue in self.cues if cue.opportunity_side == side and cue.kind != "bomb"}
                opportunities[side] = {"assigned": len(assigned), "shown": len(assigned & self._shown),
                                       "observable": len(assigned & self._observable),
                                       "intercepted": len(assigned & self._intercepted)}
            detail["opportunities"] = opportunities
            if self.cues:
                references = getattr(self, "course_references", {})
                if self._station_offset is not None:
                    references = {key: (point + self._station_offset).tolist() for key, point in references.items()}
                detail.update(references)
        if center_sources:
            detail["interaction_centers"] = {side: point.tolist() for side, point in measured.items()}
            detail["interaction_sources"] = center_sources
        if self._form_enabled:
            detail["strike_form"] = self._form_summary(frame.frame_id)
        if self.body is not None:
            if status == "CALIBRATING":
                detail["body_motion"] = self.body.snapshot("calibrating")
            elif status in ("PAUSED", "FINISHED"):
                detail["body_motion"] = self.body.snapshot("held")
            else:
                detail["body_motion"] = self.body.update(tracked, dt if contiguous else 0.)
        if self.cues and self.cues[0].wave is not None:
            current_beat = next((cue for cue in reversed(self.cues) if cue.start_s <= self.elapsed), self.cues[0])
            detail["wave"] = current_beat.wave
            detail["next_kind"] = upcoming.kind if upcoming else None
        if self._hand_holds and status == "CALIBRATING":
            detail["calibration_hands"] = dict(self._calibration_hands)
            if self._guided_opening:
                detail["practice"] = self._opening_practice(wrists, dt)
        if self.layout is not None and self.layout.single_layer_reason is not None:
            detail["single_layer_reason"] = self.layout.single_layer_reason
        if self.study is not None:
            study = self.study.trial(active.target_id if active else None)
            if self.layout is not None:
                home = (self.layout.near + self.layout.far) / 2
                study["home_m"] = home.tolist()
                if wrist.is_observed:
                    delta = wrist.position - home
                    if np.linalg.norm(delta[:2]) > self.study.HOME_LATERAL_M:
                        study["home_state"] = "off_axis"
                    elif delta[2] > self.study.HOME_TOLERANCE_M:
                        study["home_state"] = "extend"
                    elif delta[2] < -self.study.HOME_TOLERANCE_M:
                        study["home_state"] = "retract"
                    else:
                        study["home_state"] = "ready"
            detail["study"] = study
        if status == "FINISHED" or (visible and active.kind == "bomb"):
            depth_warnings = {}
        elif self.cues and not dual_hand:
            depth_warnings = {side: warning for side, warning in depth_warnings.items() if side == self.hand}
        return SceneState(tracked, targets, self.score, self.hits,
                          max(0., self._round_end_s - self.elapsed), events, status,
                          fists=wrists, feedback=feedback,
                          diagnostics=diagnostics, display_joints=self.tracker.display_joints, intercept=detail,
                          next_target_in_s=next_target_in_s,
                          reach_progress=dict(self._reach_progress) if status == "CALIBRATING" else {},
                          wrist_visual=wrist_visual, arm_display=arm_display,
                          depth_warnings=depth_warnings, intercept_guidance_hand=guidance_hand,
                          strike_guide=strike_presentation)
