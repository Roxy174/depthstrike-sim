"""Camera-space upper-body geometry shared by training and game playback."""

from collections import deque
from dataclasses import dataclass
from math import exp

import numpy as np

from .types import ArmObservationFrame, vector3


SIDES = ("left", "right")
DEFAULT_LENGTHS_M = (.28, .25)
_DOWN = np.array([0., 1., 0.])
_EPSILON = 1.e-6


def fit_arm_lengths(samples):
    """Fit a person's two segment lengths from (timestamp, upper, lower) observations."""
    values = np.asarray(samples, dtype=float)
    if values.size == 0:
        return None
    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError("Expected (timestamp, upper length, lower length) samples")
    valid = (np.isfinite(values).all(axis=1)
             & ((values[:, 1:] >= .13) & (values[:, 1:] <= .55)).all(axis=1))
    lengths = values[valid]
    if len(lengths) < 12 or np.ptp(lengths[:, 0]) < .6 or len(np.unique(lengths[:, 0])) < 12:
        return None
    median = np.median(lengths[:, 1:], axis=0)
    # A single erroneous depth surface must not set a player's segment length.
    deviation = np.median(np.abs(lengths[:, 1:] - median), axis=0)
    if np.any(deviation > .045):
        return None
    return tuple(float(value) for value in median)


@dataclass(frozen=True)
class ArmChain:
    shoulder_m: np.ndarray
    elbow_m: np.ndarray
    wrist_m: np.ndarray
    pole: np.ndarray
    elbow_angle_deg: float
    reach_residual_m: float
    elbow_source: str


def _orthogonal_component(vector, axis):
    return vector - np.dot(vector, axis) * axis


def solve_arm_chain(shoulder, wrist, lengths_m, *, elbow=None, previous_pole=None, fallback_pole=_DOWN):
    """Solve the elbow on a fixed-length chain and retain the measured wrist."""
    shoulder, wrist = vector3(shoulder), vector3(wrist)
    upper, lower = lengths_m
    if not (np.isfinite(lengths_m).all() and upper > 0 and lower > 0):
        raise ValueError("Arm segment lengths must be positive and finite")
    direction = wrist - shoulder
    span = float(np.linalg.norm(direction))
    axis = direction / span if span > _EPSILON else np.array([0., 0., -1.])
    reachable = float(np.clip(span, max(_EPSILON, abs(upper - lower)), upper + lower))

    measured = _orthogonal_component(vector3(elbow) - shoulder, axis) if elbow is not None else None
    # Near extension very small depth errors can make a measured elbow cross the arm axis.
    if measured is not None and np.linalg.norm(measured) >= .018:
        pole, source = measured, "measured_direction"
    else:
        pole = _orthogonal_component(previous_pole if previous_pole is not None else fallback_pole, axis)
        source = "retained_direction" if previous_pole is not None else "default_direction"
        if np.linalg.norm(pole) < _EPSILON:
            pole = _orthogonal_component(np.eye(3)[np.argmin(np.abs(axis))], axis)
    pole = pole / np.linalg.norm(pole)
    along = (upper**2 - lower**2 + reachable**2) / (2 * reachable)
    radial = np.sqrt(max(0., upper**2 - along**2))
    elbow_out = shoulder + along * axis + radial * pole
    angle = np.degrees(np.arccos(np.clip((upper**2 + lower**2 - reachable**2) / (2 * upper * lower), -1., 1.)))
    return ArmChain(shoulder, elbow_out, wrist, pole, float(angle), abs(reachable - span), source)


def refine_wrist_from_elbow(wrist, elbow, forearm_length, depth_quality, variance, *,
                            ray=None, reference_depth=None):
    """Refine a candidate with measured elbow evidence, when the geometry supports it."""
    wrist = np.asarray(wrist, dtype=float)
    if depth_quality < .80:
        return None
    elbow = np.asarray(elbow, dtype=float)
    supported_ray = ray is not None and reference_depth is not None and depth_quality >= .94
    if ray is not None:
        ray = np.asarray(ray, dtype=float)
        a = float(np.dot(ray, ray))
        projection = float(np.dot(ray, elbow)) / a
        perpendicular = elbow - projection * ray
        height_sq = forearm_length**2 - np.dot(perpendicular, perpendicular)
        if height_sq < 0:
            return None
        extent = np.sqrt(height_sq / a)
        possible = (projection - extent, projection + extent)
        if supported_ray:
            z = min(possible, key=lambda depth: abs(depth - reference_depth) + .25 * abs(depth - wrist[2]))
        else:
            z = min(possible, key=lambda depth: abs(depth - wrist[2]))
        if z <= 0:
            return None
        candidate = z * ray
        model_variance = variance[2]
    else:
        vector = wrist - elbow
        distance = np.linalg.norm(vector)
        if distance < .04:
            return None
        axis = vector / distance
        candidate = elbow + forearm_length * axis
        model_variance = np.dot(np.square(axis), variance)
    correction = candidate - wrist
    if np.linalg.norm(correction) > (.32 if supported_ray else .12):
        return None
    elbow_variance = ((.018 if supported_ray else .035) + .055 * (1. - depth_quality)) ** 2
    return wrist + correction * model_variance / (model_variance + elbow_variance)


@dataclass(frozen=True)
class ArmGeometryFrame:
    torso_origin_m: np.ndarray | None
    torso_axes: np.ndarray | None
    torso_source: str
    lengths_m: dict[str, tuple[float, float]]
    lengths_source: dict[str, str]
    arms: dict[str, ArmChain]
    wrist_torso_m: dict[str, np.ndarray]


class ArmGeometryTracker:
    """Track a stable torso basis and per-side segment lengths without predicting wrists."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.samples = {side: deque(maxlen=120) for side in SIDES}
        self.lengths = dict.fromkeys(SIDES, DEFAULT_LENGTHS_M)
        self.calibrated = set()
        self._reset_continuity()

    def _reset_continuity(self):
        self.last_t = None
        self.shoulder_pair = None
        self.poles = {}
        for samples in self.samples.values():
            samples.clear()

    def reference_lengths(self, side):
        if side in self.calibrated:
            return self.lengths[side]
        peer = "right" if side == "left" else "left"
        return self.lengths[peer] if peer in self.calibrated else None

    def _calibrate_lengths(self, side, t, dt, shoulder, elbow, wrist):
        upper = np.linalg.norm(elbow - shoulder)
        lower = np.linalg.norm(wrist - elbow)
        if np.linalg.norm(wrist - shoulder) < .45 * (upper + lower):
            return  # Depth from an overlapping limb is unreliable for calibration.
        peer = "right" if side == "left" else "left"
        if peer in self.calibrated and any(
            abs(value - reference) > max(.065, .28 * reference)
            for value, reference in zip((upper, lower), self.lengths[peer])
        ):
            return
        samples = self.samples[side]
        samples.append((t, upper, lower))
        fit = fit_arm_lengths(samples)
        if fit is not None:
            weight = 1. - exp(-dt / .22)
            old = self.lengths[side]
            self.lengths[side] = tuple(a + weight * (b - a) for a, b in zip(old, fit))
            self.calibrated.add(side)

    def _torso(self, points, t, dt):
        left, right = points["left_shoulder"], points["right_shoulder"]
        if left is not None and right is not None:
            direction = left - right
            width = np.linalg.norm(direction)
            if .18 <= width <= .62 and abs(direction[1]) < .22:
                x = direction / width
                previous = self.shoulder_pair
                if previous is not None and t - previous[0] <= .30:
                    new_weight = 1. - exp(-dt / .09)
                    x = (1. - new_weight) * previous[3][:, 0] + new_weight * x
                    x /= np.linalg.norm(x)
                    width = float((1. - new_weight) * previous[2] + new_weight * width)
                down = _orthogonal_component(_DOWN, x)
                down /= np.linalg.norm(down)
                axes = np.column_stack((x, down, np.cross(x, down)))
                center = (left + right) * .5
                self.shoulder_pair = (t, center, width, axes)
                return center, axes, width, "both_shoulders"
        if self.shoulder_pair is not None:
            stamp, center, width, axes = self.shoulder_pair
            if t - stamp <= .30:
                if left is not None and right is None:
                    return left - axes[:, 0] * width * .5, axes, width, "one_shoulder"
                if right is not None and left is None:
                    return right + axes[:, 0] * width * .5, axes, width, "one_shoulder"
                return center, axes, width, "held"
        return None, None, None, "unavailable"

    def update(self, observation: ArmObservationFrame) -> ArmGeometryFrame:
        if observation.break_before:
            self._reset_continuity()
        t = observation.timestamp_s
        dt = 0. if self.last_t is None else max(0., t - self.last_t)
        self.last_t = t
        points = {name: np.asarray(joint.xyz_m) if all(joint.valid_xyz) else None
                  for name, joint in observation.joints.items()}
        center, axes, width, torso_source = self._torso(points, t, dt)
        arms, torso_wrists = {}, {}
        for side, sign in zip(SIDES, (1., -1.)):
            names = [f"{side}_{joint}" for joint in ("shoulder", "elbow", "wrist")]
            shoulder, elbow, wrist = [points[name] for name in names]
            if (all(point is not None for point in (shoulder, elbow, wrist)) and
                    all(observation.joints[name].depth_quality >= .65 for name in names)):
                self._calibrate_lengths(side, t, dt, shoulder, elbow, wrist)
            if wrist is None:
                continue
            if center is not None:
                torso_wrists[side] = axes.T @ (wrist - center)
                if shoulder is None:
                    shoulder = center + sign * width * .5 * axes[:, 0]
            if shoulder is not None:
                previous = self.poles.get(side)
                pole = None if previous is None or t - previous[0] > .30 else previous[1]
                chain = solve_arm_chain(shoulder, wrist, self.lengths[side], elbow=elbow, previous_pole=pole)
                arms[side] = chain
                if chain.elbow_source == "measured_direction":
                    self.poles[side] = (t, chain.pole)
        return ArmGeometryFrame(center, axes, torso_source, dict(self.lengths),
                                {side: "participant" if side in self.calibrated else "prior" for side in SIDES},
                                arms, torso_wrists)
