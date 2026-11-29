"""Metric sequence fixtures and timestamped masking for causal arm prediction."""

from dataclasses import dataclass, replace

import numpy as np

from .types import ARM_JOINT_NAMES


@dataclass(frozen=True)
class ArmMotionSequence:
    subject: str
    sequence: str
    split: str
    t_s: np.ndarray
    positions_m: np.ndarray


def synthetic_arm_sequences(*, seed, subjects, sequences_per_subject, duration_s=5., arm_speed=1.):
    """Generate varied reach, return, crossing and torso translation with exact segment lengths."""
    if subjects < 8 or sequences_per_subject < 1 or duration_s < 2.:
        raise ValueError("Use at least 8 synthetic subjects, one sequence each and 2 seconds per sequence")
    if not np.isfinite(arm_speed) or not .25 <= arm_speed <= 3.:
        raise ValueError("Use a finite arm speed scale between 0.25 and 3")
    rng = np.random.default_rng(seed)
    validation_start, test_start = int(.7 * subjects), int(.85 * subjects)
    for identity in range(subjects):
        split = "train" if identity < validation_start else "validation" if identity < test_start else "test"
        subject = f"synthetic-{seed:08x}-{identity:04d}"
        width = rng.uniform(.28, .44)
        lengths = rng.uniform([.24, .21], [.35, .32], (2, 2))
        for index in range(sequences_per_subject):
            cadence = rng.uniform(17., 31.)
            t = np.r_[0., np.cumsum(rng.uniform(.75, 1.25, int(duration_s * cadence)) / cadence)]
            t = t[t <= duration_s]
            phase = rng.uniform(0., 2. * np.pi, 3)
            center = np.column_stack((
                rng.uniform(.01, .13) * np.sin(t * 1.4 + phase[0]),
                rng.uniform(.01, .065) * np.sin(t * 2.2 + phase[1]),
                rng.uniform(1.15, 1.60) + rng.uniform(.01, .12) * np.sin(t * 1.7 + phase[2]),
            ))
            yaw = rng.uniform(.0, .48) * np.sin(t * 1.8 + phase[1]) + rng.uniform(-.45, .45)
            lateral = np.column_stack((np.cos(yaw), np.zeros_like(yaw), np.sin(yaw)))
            positions = np.empty((len(t), len(ARM_JOINT_NAMES), 3))
            arm_time = t * arm_speed
            for side, sign in enumerate((1., -1.)):
                shoulder = center + .5 * sign * width * lateral
                upper, fore = lengths[side]
                frequency = rng.uniform(.58, 1.35) * 2 * np.pi
                offset = rng.uniform(0., 2 * np.pi)
                cycle = frequency * arm_time + offset + .42 * np.sin(arm_time + offset)
                extension = (.5 + .5 * np.sin(cycle)) ** rng.uniform(1.6, 5.)
                reach = .22 + extension * (upper + fore - .235)
                direction = np.column_stack((
                    sign * .18 + rng.uniform(.15, .75) * np.sin(arm_time * 2.9 + offset),
                    .25 + rng.uniform(.14, .40) * np.sin(arm_time * 2.2 - offset),
                    -np.ones(len(t)),
                ))
                direction /= np.linalg.norm(direction, axis=1, keepdims=True)
                wrist = shoulder + reach[:, None] * direction
                pole = np.array([sign * .46, 1., .18])
                normal = pole - (direction @ pole)[:, None] * direction
                normal /= np.linalg.norm(normal, axis=1, keepdims=True)
                axial = (upper**2 - fore**2 + reach**2) / (2. * reach)
                height = np.sqrt(np.maximum(0., upper**2 - axial**2))
                elbow = shoulder + axial[:, None] * direction + height[:, None] * normal
                positions[:, side * 3:side * 3 + 3] = np.stack((shoulder, elbow, wrist), axis=1)
            yield ArmMotionSequence(subject, f"{subject}/{index:03d}", split, t, positions)


@dataclass(frozen=True)
class GapCase:
    joint: str
    start_index: int
    end_index: int
    horizon_ms: int
    elapsed_ms: float
    direction: str


def find_gap_cases(observations, *, horizons_ms=(50, 100, 150, 200),
                   joints=("left_wrist", "right_wrist", "left_elbow", "right_elbow")):
    """Freeze non-overlapping measured gaps per joint and requested horizon."""
    times = np.array([sample.timestamp_s if sample is not None else np.nan for sample in observations])
    cases = []
    for name in joints:
        usable = np.array([
            frame is not None and not frame.break_before and all(frame.joints[name].valid_xyz)
            and frame.joints[name].depth_quality >= .65 for frame in observations
        ])
        for horizon in horizons_ms:
            next_start = 0
            for start in range(len(times) - 2):
                if start < next_start or not usable[start]:
                    continue
                # At the original sample cadence the span can terminate within 15 ms of its target.
                best = None
                for end in range(start + 1, len(times) - 1):
                    elapsed = 1000. * (times[end] - times[start])
                    if not usable[end] or elapsed > horizon + 15.:
                        break
                    if elapsed < horizon - 15. or not usable[end + 1]:
                        continue
                    if best is None or abs(elapsed - horizon) < abs(best[1] - horizon):
                        best = (end, elapsed)
                if best is None:
                    continue
                end, elapsed = best
                start_z = observations[start].joints[name].xyz_m[2]
                change = observations[end].joints[name].xyz_m[2] - start_z
                direction = "lateral_or_static"
                if abs(change) >= .025:
                    direction = "toward_camera" if change < 0. else "away_from_camera"
                cases.append(GapCase(name, start, end, horizon, float(elapsed), direction))
                next_start = end + 1
    return cases


def hide_observation(observation, name, *, keep_image):
    """Mask every 3D channel for one joint before giving the frame to the model."""
    joint = observation.joints[name]
    hidden = replace(
        joint, uv=joint.uv if keep_image else None, xyz_m=None, valid_xyz=(False, False, False),
        image_confidence=joint.image_confidence if keep_image else 0., depth_quality=0.,
        identity_confidence=None, source=None, provenance=None,
        reason="insufficient_depth" if keep_image and joint.uv is not None else "occluded",
    )
    fists = observation.fist_centers_m
    anchors = observation.fist_anchors
    depth_hints = observation.nearby_wrist_depth_m
    if name.endswith(("_wrist", "_elbow")):
        side = name.split("_", 1)[0]
        if name.endswith("_wrist"):
            fists = {hand: xyz for hand, xyz in fists.items() if hand != side}
            depth_hints = {hand: depth for hand, depth in depth_hints.items() if hand != side}
        anchors = {hand: anchor for hand, anchor in anchors.items() if hand != side}
    return replace(observation, joints={**observation.joints, name: hidden},
                   fist_centers_m=fists, fist_anchors=anchors, nearby_wrist_depth_m=depth_hints)
