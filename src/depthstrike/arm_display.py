"""Independent arm presentation with short prediction and measured re-entry."""

from copy import copy, deepcopy
from dataclasses import dataclass, replace

import numpy as np

from .arm_kinematics import ArmGeometryTracker, SIDES, refine_wrist_from_elbow, solve_arm_chain
from .fusion import deproject_pixel
from .hand import OTHER_WRIST_CLEARANCE
from .types import DEPTH_ONLY_REASONS, FIST_ANCHOR_MAX_AGE_S, WRIST_DEPTH_HOLE_REASONS, DepthStrikeError, FistAnchor


FORECAST_LIMIT_S = .15
HOLD_LIMIT_S = .25
GUARD_AT_S = .50
FIST_OFFSET_AGE_S = .50
PREFER_INDEPENDENT_WRIST_S = .10
SHORT_DEPTH_GAP_REASONS = DEPTH_ONLY_REASONS - {
    "below_depth_range", "above_depth_range", "depth_reacquire_unconfirmed", "missing_mask",
}


@dataclass
class _Hand:
    measured_at: float = -np.inf
    last_measurement: np.ndarray | None = None
    measured_velocity: np.ndarray | None = None
    raw_depth_sample: tuple[int, float] | None = None
    nearby_depth_motion: tuple[int, float, float, float, tuple[float, float]] | None = None
    depth_gap_frames: int | None = 0
    shoulder: np.ndarray | None = None
    wrist: np.ndarray | None = None
    pole: np.ndarray | None = None
    pending: tuple[float, np.ndarray] | None = None
    guard_start: np.ndarray | None = None
    model_bias: np.ndarray | None = None
    blending: bool = False
    fist_offset: np.ndarray | None = None
    fist_offset_at: float = -np.inf
    fist_measured_at: float = -np.inf
    fist_center: np.ndarray | None = None
    fist_anchor: FistAnchor | None = None
    elbow_at: float = -np.inf
    elbow_sample: np.ndarray | None = None
    elbow_speed: float = 0.
    elbow_anchors: tuple = (None, None)
    elbow_pending: tuple[float, np.ndarray] | None = None


class ArmDisplayController:
    def __init__(self, predictor):
        self.predictor = predictor
        self.geometry = ArmGeometryTracker()
        self.failure = None
        self.reset()

    def reset(self):
        self.geometry.reset()
        self.predictor_state = None
        self.selected_mode = None
        self.previous_time = None
        self.hands = {side: _Hand() for side in SIDES}

    def fork(self):
        """Copy a playback checkpoint for an independently masked branch."""
        branch = copy(self)
        branch.geometry = deepcopy(self.geometry)
        branch.predictor_state = deepcopy(self.predictor_state)
        branch.hands = deepcopy(self.hands)
        return branch

    def _screen_elbows(self, observation):
        """Reject isolated contradictory depth points before they enter calibration or network history."""
        joints = dict(observation.joints)
        t = observation.timestamp_s
        for side, hand in self.hands.items():
            name = side + "_elbow"
            joint = joints[name]
            if joint.xyz_m is None:
                hand.elbow_pending = None
                continue
            point = np.asarray(joint.xyz_m)
            anchors = [joints[side + "_" + kind] for kind in ("shoulder", "wrist")]
            anchors = tuple(np.asarray(a.xyz_m) if a.xyz_m is not None and a.depth_quality >= .60 else None
                            for a in anchors)
            reference = self.geometry.reference_lengths(side)
            lengths = reference if reference is not None else self.geometry.lengths[side]
            reliable = joint.depth_quality >= .65 and joint.identity_confidence != 0.
            if all(anchor is None for anchor in anchors):
                # A lone elbow can continue a nearby track, but cannot establish
                # a new depth surface without either end of the arm.
                reliable &= (hand.elbow_sample is not None and t - hand.elbow_at <= .18
                             and np.linalg.norm(point - hand.elbow_sample) <= .06)
            for segment, (anchor, length) in enumerate(zip(anchors, lengths)):
                if anchor is not None:
                    distance = np.linalg.norm(point - anchor)
                    fits = .10 <= distance <= .54
                    if reference is not None:
                        fits &= abs(distance - length) <= max(.10, .40 * length)
                    # A wrist on the wrong depth surface should not dislodge a
                    # stationary elbow independently supported by the shoulder.
                    if (segment == 1 and not fits and anchors[0] is not None and reliable
                            and hand.elbow_sample is not None and t - hand.elbow_at <= .12
                            and np.linalg.norm(point - hand.elbow_sample) <= .025):
                        continue
                    reliable &= fits
            if not reliable:
                hand.elbow_pending = None
            elif hand.elbow_sample is not None and t > hand.elbow_at:
                dt = t - hand.elbow_at
                motion = max((np.linalg.norm(a - b) for a, b in zip(anchors, hand.elbow_anchors)
                              if a is not None and b is not None), default=0.)
                # Shoulder travel or a fast wrist can corroborate a rapid swing.
                # Independent elbow rotation can also be confirmed by its next sample.
                limit = (.035 + 1.3 * dt) if dt <= .18 else .12
                if np.linalg.norm(point - hand.elbow_sample) > limit + min(.15, motion):
                    pending = hand.elbow_pending
                    reliable = (pending is not None and 0. < t - pending[0] <= .11
                                and np.linalg.norm(point - pending[1]) <= .035 + 2.5 * (t - pending[0]))
                    hand.elbow_pending = (t, point)
            if reliable:
                dt = t - hand.elbow_at
                hand.elbow_speed = (float(np.linalg.norm(point - hand.elbow_sample)) / dt
                                    if hand.elbow_sample is not None and .012 <= dt <= .12 else 0.)
                hand.elbow_at, hand.elbow_sample, hand.elbow_anchors = t, point, anchors
                hand.elbow_pending = None
            else:
                joints[name] = replace(joint, xyz_m=None, valid_xyz=(False,) * 3, depth_quality=0.,
                                       provenance=None, reason="elbow_observation_inconsistent")
        return replace(observation, joints=joints)

    def _forecast(self, observation):
        if self.predictor is None or self.failure is not None:
            return None
        try:
            forecast, self.predictor_state = self.predictor.predict_step(observation, self.predictor_state)
        except (DepthStrikeError, RuntimeError, ValueError) as exc:
            self.failure = str(exc)
            return None
        positions, variance, weights = forecast.positions_m[0], forecast.variance_m2[0], forecast.weights[0]
        cost = -np.log(np.maximum(weights, 1.e-6))
        for offset, (side, hand) in zip((2, 5), self.hands.items()):
            age = observation.timestamp_s - hand.measured_at
            if hand.last_measurement is not None and 0. < age <= FORECAST_LIMIT_S:
                reference = observation.joints[f"{side}_wrist"].xyz_m
                if reference is None:
                    reference = hand.last_measurement
                    if hand.measured_velocity is not None:
                        reference = reference + hand.measured_velocity * min(age, .08)
                bias = 0. if hand.model_bias is None else hand.model_bias
                delta_sq = np.square(positions[:, offset] - bias - reference).sum(axis=-1)
                cost += np.minimum(2., delta_sq / .10**2)
        if self.selected_mode is not None:
            cost[self.selected_mode] -= .12
        self.selected_mode = int(np.argmin(cost))
        return positions, variance[self.selected_mode]

    @staticmethod
    def _nearby_depth_wrist(observation, side, joint, hand):
        previous = hand.nearby_depth_motion
        hand.nearby_depth_motion = None
        depth = observation.nearby_wrist_depth_m.get(side)
        if depth is None and previous is None:
            return None
        camera = observation.intrinsics
        if (joint.reason not in WRIST_DEPTH_HOLE_REASONS or joint.identity_confidence == 0.
                or joint.uv is None or joint.image_confidence < .93 or camera is None):
            return None
        other = observation.joints["right_wrist" if side == "left" else "left_wrist"]
        if (other.uv is not None and other.image_confidence >= .70
                and np.linalg.norm(np.subtract(joint.uv, other.uv)) < OTHER_WRIST_CLEARANCE):
            return None
        i, now = observation.frame_id, observation.timestamp_s
        if depth is not None and hand.raw_depth_sample is not None:
            old_id, old_depth = hand.raw_depth_sample
            dt = now - hand.measured_at
            if not (i == old_id + 1 and .015 <= dt <= .065 and .018 <= old_depth - depth <= .14):
                return None
            hand.nearby_depth_motion = (i, now, depth, (depth - old_depth) / dt, joint.uv)
        elif previous is not None:
            prior_id, prior_time, prior_depth, speed, uv = previous
            dt = now - prior_time
            if (not (i == prior_id + 1 and .015 <= dt <= .065 and -3.5 <= speed <= -.60)
                    or np.linalg.norm(np.subtract(joint.uv, uv)) > .075):
                return None
            depth = prior_depth + max(-.055, speed * dt)
            if depth < .25:
                return None
        else:
            return None
        u, v = joint.uv
        return deproject_pixel(camera.width * u, camera.height * v, depth, camera)

    def _predict_wrist(self, observation, estimate, index, joint, hand, elbow, forearm_length):
        guided = self._nearby_depth_wrist(observation, "left" if index == 2 else "right", joint, hand)
        if guided is not None:
            return guided, "ray_guided"
        age = observation.timestamp_s - hand.measured_at
        if (estimate is None or not 0. < age <= FORECAST_LIMIT_S + 1.e-9
                or joint.identity_confidence == 0. or hand.last_measurement is None):
            return None, None
        candidates, variance = estimate
        target = candidates[self.selected_mode, index].astype(float)
        if hand.model_bias is not None:
            target -= hand.model_bias[self.selected_mode]
        if target[2] <= .25:
            return None, None
        ray = None
        if joint.uv is not None and observation.intrinsics is not None and joint.image_confidence >= .7:
            i = observation.intrinsics
            u, v = joint.uv
            ray = deproject_pixel(i.width * u, i.height * v, 1., i)
            target = target[2] * ray
        supported_ray = (ray is not None and elbow.xyz_m is not None and forearm_length is not None
                         and elbow.depth_quality >= .94)
        if np.max(variance[index]) > .095**2 and not supported_ray:
            return None, None
        if elbow.xyz_m is not None and forearm_length is not None:
            reference_depth = hand.last_measurement[2]
            if hand.measured_velocity is not None:
                reference_depth += min(age, .10) * hand.measured_velocity[2]
            refined = refine_wrist_from_elbow(target, elbow.xyz_m, forearm_length, elbow.depth_quality,
                                               variance[index], ray=ray, reference_depth=reference_depth)
            if refined is not None:
                target = refined
            elif np.max(variance[index]) > .095**2:
                return None, None
        if np.linalg.norm(target - hand.last_measurement) > min(.38, .06 + 5. * age):
            return None, None
        return target, "ray_guided" if ray is not None else "predicted"

    @staticmethod
    def _guide_held_wrist(observation, side, wrist, elbow, hand, dt):
        age = observation.timestamp_s - hand.measured_at
        depth = observation.nearby_wrist_depth_m.get(side)
        camera = observation.intrinsics
        other_side = "right" if side == "left" else "left"
        other = observation.joints[f"{other_side}_wrist"]
        if (depth is None or not HOLD_LIMIT_S <= age <= .55 or hand.last_measurement is None or hand.wrist is None
                or camera is None or wrist.reason != "wrist_surface_ambiguous" or wrist.uv is None or elbow.xyz_m is None
                or other.uv is None or other.image_confidence < .75
                or np.linalg.norm(np.subtract(wrist.uv, other.uv)) < OTHER_WRIST_CLEARANCE):
            return None
        u, v = wrist.uv
        position = deproject_pixel(camera.width * u, camera.height * v, depth, camera)
        delta = position - hand.wrist
        distance = np.linalg.norm(delta)
        if distance > .23 or not .10 <= np.linalg.norm(position - elbow.xyz_m) <= .48:
            return None
        # Releasing a held pose must not shift the whole sleeve to the next sample at once.
        weight = min(-np.expm1(-dt/.045), 1.7 * dt / max(distance, .001))
        return hand.wrist + weight * delta

    @staticmethod
    def _return_is_supported(hand, target, elbow, shoulder, lengths, t):
        if hand.wrist is None or t - hand.measured_at <= FORECAST_LIMIT_S or np.linalg.norm(target - hand.wrist) < .24:
            return True
        if elbow is not None and shoulder is not None:
            measured_lengths = (np.linalg.norm(elbow - shoulder), np.linalg.norm(target - elbow))
            if np.max(np.abs(np.subtract(measured_lengths, lengths))) <= .085:
                return True
        if hand.pending is not None:
            at, position = hand.pending
            if 0. < t - at <= .13 and np.linalg.norm(target - position) <= .12:
                return True
        return False

    @staticmethod
    def _wrist_from_fist(hand, fist, elbow, t):
        if fist is None:
            return None
        offset = hand.fist_offset if t - hand.fist_offset_at <= FIST_OFFSET_AGE_S else None
        if offset is None:
            if elbow is None:
                return None
            axis = fist - elbow
            distance = np.linalg.norm(axis)
            if not .13 <= distance <= .60:
                return None
            offset = .07 * axis / distance
        target = fist - offset
        if target[2] <= .25 or (elbow is not None and not .07 <= np.linalg.norm(target - elbow) <= .53):
            return None
        return target

    @staticmethod
    def _remember_fist_anchor(hand, anchor):
        if anchor is None or (hand.fist_anchor is not None and anchor.timestamp_s <= hand.fist_anchor.timestamp_s):
            return
        hand.fist_anchor = anchor
        if anchor.center_m is not None and anchor.wrist_m is not None and anchor.timestamp_s > hand.fist_offset_at:
            offset = np.asarray(anchor.center_m) - anchor.wrist_m
            if .022 <= np.linalg.norm(offset) <= .18:
                hand.fist_offset, hand.fist_offset_at = offset, anchor.timestamp_s
                hand.fist_measured_at = max(hand.fist_measured_at, anchor.timestamp_s)

    def _delayed_fist_pose(self, observation, side, hand, wrist, elbow):
        anchor, t = hand.fist_anchor, observation.timestamp_s
        if (anchor is None or wrist.identity_confidence == 0.
                or not 0 < t - anchor.timestamp_s <= FIST_ANCHOR_MAX_AGE_S + 1.e-9):
            return None, None
        if anchor.crossing_verified and wrist.reason == "hand_crossing_identity":
            # Elbow tracking also gets confused at a crossing. Use its motion only
            # while the measured displacement is small enough to corroborate it.
            translation = elbow - anchor.elbow_m if elbow is not None and anchor.elbow_m is not None else 0.
            if np.linalg.norm(translation) > .06:
                translation = 0.
            center = None if anchor.center_m is None else np.asarray(anchor.center_m) + translation
            return np.asarray(anchor.wrist_m) + translation, center
        if elbow is None or anchor.elbow_m is None:
            return None, None
        translation = elbow - anchor.elbow_m
        if np.linalg.norm(translation) > .12:
            return None, None
        center = None if anchor.center_m is None else np.asarray(anchor.center_m) + translation
        if anchor.wrist_independent:
            if (wrist.reason not in SHORT_DEPTH_GAP_REASONS or wrist.uv is None
                    or wrist.image_confidence < .70 or observation.intrinsics is None):
                return None, None
            if center is None:
                other = observation.joints["right_wrist" if side == "left" else "left_wrist"]
                if (t - anchor.timestamp_s > PREFER_INDEPENDENT_WRIST_S + 1.e-9
                        or (other.uv is not None and other.image_confidence >= .70
                            and np.linalg.norm(np.subtract(wrist.uv, other.uv)) < OTHER_WRIST_CLEARANCE)):
                    return None, None
            target = np.asarray(anchor.wrist_m) + translation
        else:
            if center is None:
                return None, None
            target = self._wrist_from_fist(hand, center, elbow, t)
        if target is None:
            return None, None
        if wrist.uv is not None and observation.intrinsics is not None:
            camera = observation.intrinsics
            ray = deproject_pixel(wrist.uv[0] * camera.width, wrist.uv[1] * camera.height, target[2], camera)
            if np.linalg.norm(ray - target) > .065:
                return None, None
        elif hand.wrist is None or np.linalg.norm(target - hand.wrist) > .12:
            return None, None
        return target, center

    @staticmethod
    def _fist_presentation(hand, fist, delayed_fist, wrist, wrist_state, t):
        if fist is not None:
            hand.fist_center, hand.fist_measured_at = fist, t
            state = "measured"
        elif delayed_fist is not None:
            hand.fist_center = delayed_fist
            state = "delayed_fist_guided"
        elif (hand.fist_offset is not None and 0. < t - hand.fist_measured_at <= FORECAST_LIMIT_S + 1.e-9
              and wrist_state in {"measured", "predicted", "ray_guided"}):
            hand.fist_center = wrist + hand.fist_offset
            state = "wrist_guided" if wrist_state == "measured" else "predicted"
        else:
            state = "held"
        if hand.fist_center is None:
            return {}
        return {"fist_center_m": hand.fist_center.tolist(), "fist_center_state": state}

    @staticmethod
    def _folded_elbow_weight(shoulder, elbow, wrist, lengths):
        reach = np.linalg.norm(wrist - shoulder) / sum(lengths)
        fold = float(np.clip((.40 - reach) / .16, 0., 1.))
        if fold <= 0.:
            return 0.
        observed_lengths = (np.linalg.norm(elbow - shoulder), np.linalg.norm(wrist - elbow))
        disagreement = np.max(np.abs(np.subtract(observed_lengths, lengths)))
        support = float(np.clip((.065 - disagreement) / .030, 0., 1.))
        return fold**2 * (3. - 2. * fold) * support**2 * (3. - 2. * support)

    def _arm(self, observation, geometry, estimate, side, sign, index, dt, measured_joints):
        t = observation.timestamp_s
        hand = self.hands[side]
        joints = observation.joints
        shoulder_xyz, elbow_xyz, wrist = [joints[f"{side}_{name}"] for name in ("shoulder", "elbow", "wrist")]
        def measured(name, joint):
            if joint.xyz_m is None:
                return None
            filtered = measured_joints.get(f"{side}_{name}")
            return filtered.position if filtered is not None and filtered.is_observed else np.asarray(joint.xyz_m)

        shoulder = measured("shoulder", shoulder_xyz)
        elbow = measured("elbow", elbow_xyz)
        shoulder_state = "measured"
        if shoulder is None:
            shoulder_state = "held"
            center, axes = geometry.torso_origin_m, geometry.torso_axes
            if center is not None and hand.shoulder is not None:
                lateral_offset = np.dot(hand.shoulder - center, axes[:, 0])
                lateral_offset = sign * np.clip(sign * lateral_offset, .11, .25)
                shoulder = center + lateral_offset * axes[:, 0]
            else:
                shoulder = hand.shoulder
        if shoulder is None:
            return None
        hand.shoulder = shoulder
        target = measured("wrist", wrist)
        fist = observation.fist_centers_m.get(side)
        fist = np.asarray(fist) if fist is not None else None
        self._remember_fist_anchor(hand, observation.fist_anchors.get(side))
        delayed_fist = None
        short_depth_return = False
        lengths = geometry.lengths_m[side]
        if target is not None and self._return_is_supported(hand, target, elbow, shoulder, lengths, t):
            measured_interval = t - hand.measured_at
            # Compare against the most recent display tick so even a single missed
            # camera sample cannot teleport a predicted wrist to a returning measurement.
            began_return = hand.wrist is not None and measured_interval > dt + 1.e-9
            short_depth_return = (
                began_return and hand.depth_gap_frames in (1, 2) and measured_interval <= .13
                and wrist.provenance == "observed" and wrist.depth_quality >= .75
                and wrist.uv is not None and wrist.image_confidence >= .70
                and hand.last_measurement is not None
                and np.linalg.norm(target - hand.last_measurement) <= 6.5 * measured_interval
            )
            hand.blending |= began_return
            hand.pending = hand.guard_start = None
            hand.measured_velocity = None
            if hand.last_measurement is not None and .012 <= measured_interval <= .085:
                velocity = (target - hand.last_measurement) / measured_interval
                hand.measured_velocity = velocity * min(1., 5. / max(.001, np.linalg.norm(velocity)))
            hand.last_measurement, hand.measured_at = target, t
            hand.raw_depth_sample = (observation.frame_id, wrist.xyz_m[2])
            hand.nearby_depth_motion = None
            if fist is not None:
                offset = fist - target
                if .022 <= np.linalg.norm(offset) <= .18:
                    hand.fist_offset, hand.fist_offset_at = offset, t
            if estimate is not None:
                positions, _ = estimate
                residual = positions[:, index] - np.asarray(wrist.xyz_m)
                # Correct local calibration from measured data available before the missing frame.
                scale = np.minimum(1., .08 / np.maximum(np.linalg.norm(residual, axis=-1), .001))
                hand.model_bias = residual * scale[:, None] * .8
            state = "measured"
        elif (supported := self._wrist_from_fist(hand, fist, elbow, t)) is not None:
            hand.pending = hand.guard_start = None
            target, state = supported, "fist_guided"
        elif target is not None:
            hand.pending = (t, target)
            target, state = hand.wrist, "reacquiring"
        else:
            hand.pending = None
            measured_forearm = lengths[1] if geometry.lengths_source[side] == "participant" else None
            state = None
            anchor = hand.fist_anchor
            prefer_measurement = (anchor is not None and anchor.wrist_independent
                                  and t - anchor.timestamp_s <= PREFER_INDEPENDENT_WRIST_S + 1.e-9)
            if wrist.reason == "hand_crossing_identity" or prefer_measurement:
                target, delayed_fist = self._delayed_fist_pose(observation, side, hand, wrist, elbow)
            if target is None:
                target, state = self._predict_wrist(observation, estimate, index, wrist, hand, elbow_xyz, measured_forearm)
            if target is None:
                target, delayed_fist = self._delayed_fist_pose(observation, side, hand, wrist, elbow)
            if target is None:
                target = self._guide_held_wrist(observation, side, wrist, elbow_xyz, hand, dt)
            delayed = target is not None and state is None
            if delayed:
                hand.guard_start = None
                state = "delayed_fist_guided" if delayed_fist is not None else "delayed_wrist_guided"
            age = t - hand.measured_at
            if target is None and hand.wrist is not None:
                target, state = hand.wrist, "held"
            if target is None or (age >= HOLD_LIMIT_S and not delayed):
                ideal = shoulder + np.array([sign * .035, .25, -.24])
                if hand.guard_start is None:
                    hand.guard_start = target if target is not None else ideal
                blend = np.clip((age - HOLD_LIMIT_S) / (GUARD_AT_S - HOLD_LIMIT_S), 0., 1.)
                target = hand.guard_start + blend * blend * (3. - 2. * blend) * (ideal - hand.guard_start)
                state = "guard"
        if state == "measured":
            hand.depth_gap_frames = 0
        elif (hand.depth_gap_frames in (0, 1) and wrist.reason in SHORT_DEPTH_GAP_REASONS
              and wrist.uv is not None and wrist.image_confidence >= .70):
            hand.depth_gap_frames += 1
        else:
            hand.depth_gap_frames = None
        if hand.wrist is not None and (hand.blending or state in {
                "predicted", "ray_guided", "fist_guided", "delayed_fist_guided", "delayed_wrist_guided"}):
            unsmoothed = target
            delta = target - hand.wrist
            distance = np.linalg.norm(delta)
            limit = (4.0 if hand.blending else 6.0) * dt
            if distance > limit and distance > 0:
                target = hand.wrist + delta * (limit / distance)
            else:
                hand.blending = False
            if delayed_fist is not None:
                delayed_fist = delayed_fist + (target - unsmoothed)
        hand.wrist = target
        elbow_state = "measured" if elbow is not None else "estimated"
        observed_elbow = elbow_xyz.xyz_m
        prediction = None
        age = t - hand.elbow_at
        if (elbow is None and estimate is not None and 0. < age <= FORECAST_LIMIT_S
                and state in {"measured", "predicted", "ray_guided", "fist_guided"}):
            positions, variance = estimate
            candidate = positions[self.selected_mode, index - 1]
            anchors = (shoulder_xyz.xyz_m, wrist.xyz_m)
            support = max((np.linalg.norm(np.subtract(current, previous))
                           for current, previous in zip(anchors, hand.elbow_anchors)
                           if current is not None and previous is not None), default=0.)
            if (np.max(variance[index - 1]) < .075**2 and np.isfinite(candidate).all()
                    and np.linalg.norm(candidate - hand.elbow_sample) <= .035 + 2.8 * age
                    and .10 <= np.linalg.norm(candidate - shoulder) <= .54
                    and .09 <= np.linalg.norm(candidate - target) <= .54
                    and (support > .018 or hand.elbow_speed > .35)):
                elbow, elbow_state, prediction = candidate, "predicted", candidate.tolist()
        chain = solve_arm_chain(shoulder, target, lengths, elbow=elbow, previous_pole=hand.pole)
        goal_pole = chain.pole
        if state == "measured" and hand.blending:
            # Unity uses the confirmed wrist as its goal during measured re-entry.
            goal_pole = solve_arm_chain(shoulder, hand.last_measurement, lengths, elbow=elbow,
                                        previous_pole=hand.pole).pole
        if chain.elbow_source == "measured_direction":
            hand.pole = chain.pole
        elbow_weight = 0.
        if (state == "measured" and observed_elbow is not None
                and min(shoulder_xyz.depth_quality, elbow_xyz.depth_quality) >= .70):
            # A short shoulder-to-wrist axis can rotate sharply even while the
            # elbow stays put. Use the measured hinge if its link lengths agree.
            elbow_weight = self._folded_elbow_weight(shoulder, elbow, hand.last_measurement, lengths)
        elbow_target = elbow if elbow_weight > 0. else chain.elbow_m
        measured_age = t - hand.measured_at
        standard_error = (np.sqrt(estimate[1][index]).tolist()
                          if estimate is not None and state in {"predicted", "ray_guided"} else None)
        return {"shoulder_m": shoulder.tolist(), "elbow_m": elbow_target.tolist(), "wrist_m": target.tolist(),
                "arm_lengths_m": list(lengths), "elbow_bend_dir": goal_pole.tolist(),
                **({"elbow_anchor_weight": elbow_weight} if elbow_weight > 0. else {}),
                "shoulder_state": shoulder_state, "elbow_state": elbow_state,
                **({"observed_elbow_m": list(observed_elbow)} if observed_elbow is not None else {}),
                **({"predicted_elbow_m": prediction} if prediction is not None else {}),
                "wrist_state": state, "wrist_reason": wrist.reason,
                "wrist_model_std_m": standard_error,
                **({"short_depth_return": True} if short_depth_return else {}),
                **self._fist_presentation(hand, fist, delayed_fist, target, state, t),
                "measured_age_s": measured_age if np.isfinite(measured_age) else -1.,
                "frame_id": observation.frame_id, "reach_residual_m": chain.reach_residual_m}

    def update(self, observation, *, measured_joints=None):
        t = observation.timestamp_s
        if self.previous_time is not None and t < self.previous_time:
            self.reset()
        dt = 0. if self.previous_time is None else float(np.clip(t - self.previous_time, 0., .08))
        self.previous_time = t
        if observation.break_before:
            self.predictor_state = self.selected_mode = None
            for hand in self.hands.values():
                # Retain the visible pose and hold clock, but require a fresh motion anchor.
                hand.last_measurement = hand.measured_velocity = hand.model_bias = hand.pending = None
                hand.raw_depth_sample = hand.nearby_depth_motion = None
                hand.depth_gap_frames = 0
                hand.fist_offset = hand.fist_anchor = None
                hand.elbow_at, hand.elbow_sample, hand.elbow_pending = -np.inf, None, None
                hand.elbow_anchors = (None, None)
                hand.elbow_speed = 0.
        observation = self._screen_elbows(observation)
        geometry = self.geometry.update(observation)
        estimate = self._forecast(observation)
        display = {}
        # Keep the network's input domain intact while presenting confirmed
        # joints through the same filter as the game's measured wrist stream.
        measured_joints = measured_joints or {}
        for side, sign, index in zip(SIDES, (1., -1.), (2, 5)):
            arm = self._arm(observation, geometry, estimate, side, sign, index, dt, measured_joints)
            if arm is not None:
                display[side] = arm
        if geometry.torso_origin_m is not None and geometry.torso_source != "held":
            display["torso_m"] = geometry.torso_origin_m.tolist()
        if self.failure is not None:
            display["model_failure"] = self.failure
        return display
