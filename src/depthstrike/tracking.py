"""Time-aware filtering that never keeps invalid interaction points alive."""
import math
from collections import Counter
from dataclasses import replace

import numpy as np

from .config import AppConfig
from .types import DEPTH_ONLY_REASONS, Joint3D, SkeletonFrame


WRIST_NAMES = ("left_wrist", "right_wrist")
SWAP_MAX_RESIDUAL_M = .06
SWAP_MIN_MARGIN_M = .08
ARM_LIMITS_M = {"elbow": .53, "wrist": .93}
ARM_BEHIND_SHOULDER_M = .32
WRIST_BEHIND_INDIRECT_TORSO_M = .80
WRIST_CONFIRM_WINDOW_S = .12
CROSSING_DEPTH_REFERENCE_S = .20
WRIST_RETREAT_TRIGGER_M = .18
WRIST_DEPTH_AGREEMENT_M = .095
WRIST_STABLE_DEPTH_DELTA_M = .04
WRIST_STABLE_RAY_DELTA = .024
WRIST_DEPTH_JUMP_SPEED_M_S = 4.
TORSO_DEPTH_NAMES = ("nose", "left_shoulder", "right_shoulder", "left_hip", "right_hip")
# Generous front/back margins outside the observed torso-depth envelope, in metres.
LIMB_DEPTH_MARGINS = {"shoulder": (.50, .50), "elbow": (.70, .58), "wrist": (1.0, .85)}


def arm_outside_body(config, joints, name, position, *, previous_shoulder=None):
    side, _, joint_name = name.partition("_")
    if joint_name not in ARM_LIMITS_M:
        return False
    shoulder = joints.get(f"{side}_shoulder")
    if (shoulder is not None and shoulder.provenance == "observed" and shoulder.is_observed
            and shoulder.confidence >= config.confidence_threshold):
        reference = shoulder.position
    elif previous_shoulder is not None:
        reference = previous_shoulder
    else:
        if joint_name != "wrist":
            return False
        opposite = "right" if side == "left" else "left"
        head, other = joints.get("nose"), joints.get(f"{opposite}_shoulder")
        if any(anchor is None or not anchor.is_observed or anchor.provenance != "observed"
               or anchor.confidence < config.confidence_threshold or anchor.depth_quality < .75
               for anchor in (head, other)):
            return False
        # These joints only locate the person broadly. Use a wider depth bound
        # than the same-side shoulder and abstain if the references disagree.
        return (np.linalg.norm(head.position - other.position) <= .45
                and position[2] > max(head.position[2], other.position[2]) + WRIST_BEHIND_INDIRECT_TORSO_M)
    displacement = position - reference
    return displacement[2] > ARM_BEHIND_SHOULDER_M or np.linalg.norm(displacement) > ARM_LIMITS_M[joint_name]


class SkeletonTracker:
    def __init__(self, config: AppConfig):
        self.config = config
        self._quality_frames = 0
        self._hand_quality = {h: Counter() for h in ('left', 'right')}
        self.reset()

    def quality_summary(self):
        return {'frames': self._quality_frames, 'scope': 'filtered_wrist_availability_not_accuracy',
                'hands': {h: dict(c) for h, c in self._hand_quality.items()}}

    def _observe_quality(self, frame):
        self._quality_frames += 1
        for hand, counts in self._hand_quality.items():
            joint = frame.joints.get(f'{hand}_wrist')
            reason = ('measured_3d' if joint is not None and joint.is_observed else
                      (joint.invalid_reason or 'missing_joint') if joint is not None else 'missing_joint')
            counts[reason] += 1
        return frame

    def reset(self):
        self._previous = None
        self._velocities = {}
        self._wrist_motion = {}
        self._kalman = {}
        self._display_history = {}
        self._raw_history = {}
        self._pending_wrist_depth = {}
        self._stable_wrist_depth_frame = {}
        self._swap_reference = None
        self._torso_consensus = None
        self.display_joints = {}

    def _without_displaced_limbs(self, frame):
        # A wrist and its same-side shoulder can lock onto the same background surface.
        # Look for a majority at one depth, sampling at least two anatomical regions.
        anchors = sorted((float(j.position[2]), name.rsplit("_", 1)[-1]) for name in TORSO_DEPTH_NAMES
                         if (j := frame.joints.get(name)) is not None and j.is_observed and
                         j.provenance == "observed" and j.confidence >= self.config.confidence_threshold
                         and j.depth_quality >= .75)
        groups = []
        for i, (near, _) in enumerate(anchors):
            group = [a for a in anchors[i:] if a[0] - near <= .34]
            if len(group) > len(anchors) // 2 and len({region for _, region in group}) >= 2:
                groups.append(group)
        if not groups:
            return frame
        best = max(groups, key=len)
        # If overlapping groups disagree about which depths are part of the torso,
        # use the outer envelope of all equally supported groups.
        peers = [g for g in groups if len(g) == len(best)]
        low, high = min(g[0][0] for g in peers), max(g[-1][0] for g in peers)
        center = (low + high) / 2
        if len(best) >= 3:
            self._torso_consensus = frame.timestamp_s, center
        elif (self._torso_consensus is None or frame.timestamp_s - self._torso_consensus[0] > .30
              or abs(self._torso_consensus[1] - center) > .20):
            return frame
        rejected = {}
        for name, joint in frame.joints.items():
            part = name.rsplit("_", 1)[-1]
            if not joint.is_observed or part not in LIMB_DEPTH_MARGINS:
                continue
            # Only depth is bounded: wide shoulders, side steps and crossing the
            # image center do not imply a broken skeleton. Allow a full forward reach.
            front, back = LIMB_DEPTH_MARGINS[part]
            if joint.position[2] < low - front or joint.position[2] > high + back:
                rejected[name] = Joint3D(None, invalid_reason="displaced_upper_body")
        return replace(frame, joints={**frame.joints, **rejected}) if rejected else frame

    def _wrist_labels_swapped(self, frame):
        pair = [frame.joints.get(name) for name in WRIST_NAMES]
        if any(joint is None or not joint.is_observed or joint.confidence < self.config.confidence_threshold
               for joint in pair):
            self._swap_reference = None
            return False
        reference = self._swap_reference
        if reference is None:
            left, right = (self._raw_history.get(name) for name in WRIST_NAMES)
            if left is None or right is None or left[0] != right[0]:
                return False
            if not 0 < frame.timestamp_s - left[0] <= self.config.max_track_gap_s:
                return False
            reference = np.stack((left[1], right[1]))
        points = np.stack([joint.position for joint in pair])
        labelled = np.linalg.norm(points - reference, axis=1)
        exchanged = np.linalg.norm(points - reference[::-1], axis=1)
        # Both measurements must closely match their opposite anchors and disagree with their own.
        ambiguous = bool(np.all(exchanged <= SWAP_MAX_RESIDUAL_M)
                         and np.all(labelled - exchanged >= SWAP_MIN_MARGIN_M))
        self._swap_reference = reference if ambiguous else None
        return ambiguous

    def _arm_outside_body(self, frame, name, position):
        side = name.split("_", 1)[0]
        recent = self._raw_history.get(f"{side}_shoulder")
        previous = recent[1] if recent is not None and frame.timestamp_s - recent[0] <= self.config.max_track_gap_s else None
        return arm_outside_body(self.config, frame.joints, name, position, previous_shoulder=previous)

    def _withhold_wrist_overlaps(self, frame, previous):
        if previous is None or frame.frame_id != previous.frame_id + 1:
            return frame
        withheld = {}
        for side, name in zip(("left", "right"), WRIST_NAMES):
            elbow_name = f"{side}_elbow"
            previous_wrist = previous.joints.get(name)
            wrist, elbow = frame.joints.get(name), frame.joints.get(elbow_name)
            last_wrist, last_elbow = self._raw_history.get(name), self._raw_history.get(elbow_name)
            if ((previous_wrist is not None and previous_wrist.is_observed)
                    or wrist is None or elbow is None or not wrist.is_observed or not elbow.is_observed
                    or wrist.provenance != "observed" or min(wrist.depth_quality, elbow.depth_quality) < .70
                    or last_wrist is None or last_elbow is None):
                continue
            t = frame.timestamp_s
            if (not .015 <= t - last_wrist[0] <= .10 or not .015 <= t - last_elbow[0] <= .065
                    or np.linalg.norm(elbow.position - last_elbow[1]) > .035
                    or np.linalg.norm(last_wrist[1] - last_elbow[1]) < .10
                    or np.linalg.norm(wrist.position - last_wrist[1]) < .08
                    or np.linalg.norm(wrist.position - elbow.position) > .065):
                continue
            # A disappearing wrist can be relocalized on its own stable sleeve.
            withheld[name] = Joint3D(None, invalid_reason="wrist_overlaps_elbow")
        return replace(frame, joints={**frame.joints, **withheld}) if withheld else frame

    def _needs_depth_confirmation(self, name, joint, anchor, old, frame):
        stamp = frame.timestamp_s
        window = min(self.config.max_track_gap_s, WRIST_CONFIRM_WINDOW_S)
        pending = self._pending_wrist_depth.pop(name, None)
        z = joint.position[2]
        if pending is not None and stamp-pending[0] <= window and abs(z-pending[1]) <= WRIST_DEPTH_AGREEMENT_M:
            return False
        # The same image ray can briefly change from the wrist to a farther surface.
        if (self.config.confirm_wrist_depth_jumps and anchor is not None and old is not None and old.is_observed
                and self._stable_wrist_depth_frame.get(name) == frame.frame_id - 1 == self._previous.frame_id
                and anchor[0] == self._previous.timestamp_s and .015 <= stamp - anchor[0] <= .065
                and joint.provenance == "observed"
                and z - anchor[1][2] >= max(WRIST_RETREAT_TRIGGER_M, WRIST_DEPTH_JUMP_SPEED_M_S * (stamp - anchor[0]))):
            previous_position = anchor[1]
            ray_delta = joint.position[:2] / z - previous_position[:2] / previous_position[2]
            if np.linalg.norm(ray_delta) <= WRIST_STABLE_RAY_DELTA:
                self._pending_wrist_depth[name] = (stamp, z)
                return True
        if not self.config.confirm_wrist_depth_reentry:
            return False
        if (anchor is not None and old is not None and old.invalid_reason == "low_confidence"
                and self._return_conflicts_with_recent_fist(name, joint, anchor, frame)):
            self._pending_wrist_depth[name] = (stamp, z)
            return True
        # A farther surface after a hole or rejected jump can be the
        # background. An independently returning near sample can enter immediately.
        interrupted = old is not None and (old.invalid_reason in DEPTH_ONLY_REASONS or
            (self.config.confirm_wrist_outlier_reentry and old.invalid_reason == "motion_outlier"))
        if self._uses_crossing_depth_reference(name, old):
            interrupted = True
            window = CROSSING_DEPTH_REFERENCE_S
        if (anchor is not None and stamp-anchor[0] <= window
                and interrupted
                and z-anchor[1][2] >= WRIST_RETREAT_TRIGGER_M):
            self._pending_wrist_depth[name] = (stamp, z)
            return True
        return False

    def _return_conflicts_with_recent_fist(self, name, joint, anchor, frame):
        if (joint.provenance != "observed" or joint.depth_quality >= .75
                or not .030 <= frame.timestamp_s - anchor[0] <= .105
                or self._previous.frame_id != frame.frame_id - 1):
            return False
        fist = frame.fist_anchors.get(name.split("_", 1)[0])
        if (fist is None or fist.crossing_verified or fist.center_m is None or fist.elbow_m is None
                or fist.frame_id != self._previous.frame_id or fist.timestamp_s != self._previous.timestamp_s
                or not .015 <= frame.timestamp_s - fist.timestamp_s <= .065):
            return False
        # A weak return behind both the last accepted wrist and a measured near fist
        # needs another depth sample before it can affect scoring or pose history.
        z = joint.position[2]
        return (z - anchor[1][2] >= .145 and z - fist.center_m[2] >= .16
                and np.linalg.norm(np.subtract(fist.center_m, anchor[1])) <= .11
                and .13 <= np.linalg.norm(np.subtract(fist.center_m, fist.elbow_m)) <= .58)

    def _uses_crossing_depth_reference(self, name, old):
        return (name in WRIST_NAMES and self.config.confirm_wrist_depth_reentry
                and self.config.confirm_wrist_outlier_reentry and old is not None
                and old.invalid_reason == "hand_crossing_identity")

    def update(self, frame: SkeletonFrame) -> SkeletonFrame:
        previous = self._previous
        dt = frame.timestamp_s-previous.timestamp_s if previous else None
        if dt is not None and dt <= 0:
            self.reset()
            return self._observe_quality(SkeletonFrame(frame.frame_id, frame.timestamp_s,
                                 {name: Joint3D(None, invalid_reason="timestamp_invalid") for name in frame.joints}))
        connected = dt is not None and dt <= self.config.max_track_gap_s
        if not connected:
            self._torso_consensus = None
            self._velocities = {}
            self._kalman = {}
            self._display_history = {}
            self._raw_history = {}
            self._pending_wrist_depth = {}
            self._stable_wrist_depth_frame = {}
            self._swap_reference = None
        if self.config.reject_displaced_upper_body:
            frame = self._without_displaced_limbs(frame)
        if self.config.reject_wrist_label_swaps and self._wrist_labels_swapped(frame):
            frame = replace(frame, joints={**frame.joints, **{
                name: Joint3D(None, invalid_reason="wrist_identity_ambiguous") for name in WRIST_NAMES
            }})
        if self.config.guard_occluded_wrists and connected:
            frame = self._withhold_wrist_overlaps(frame, previous)
        alpha = 1-math.exp(-dt/self.config.smoothing_tau_s) if connected and self.config.smoothing_tau_s else 1.
        joints = {}
        names = dict.fromkeys((*frame.joints, *self._kalman, *self._display_history, *self._raw_history))
        for name in names:
            joint = frame.joints.get(name, Joint3D(None, invalid_reason="missing_joint"))
            old = previous.joints.get(name) if connected else None
            anchor = depth_reference = self._raw_history.get(name)
            if anchor is not None and frame.timestamp_s-anchor[0] > self.config.max_track_gap_s:
                if (not self._uses_crossing_depth_reference(name, old)
                        or frame.timestamp_s-anchor[0] > CROSSING_DEPTH_REFERENCE_S):
                    self._raw_history.pop(name, None)
                    depth_reference = None
                anchor = None
            if not joint.is_observed or joint.confidence < self.config.confidence_threshold:
                if joint.invalid_reason not in DEPTH_ONLY_REASONS:
                    self._pending_wrist_depth.pop(name, None)
                self._kalman.pop(name, None)
                joints[name] = Joint3D(None, invalid_reason=joint.invalid_reason or
                                       ("low_confidence" if joint.position is not None else "missing_joint"))
                continue
            if self.config.intercept_stable_upper_body and self._arm_outside_body(frame, name, joint.position):
                self._pending_wrist_depth.pop(name, None)
                self._kalman.pop(name, None)
                self._velocities.pop(name, None)
                joints[name] = Joint3D(None, invalid_reason="arm_geometry")
                continue
            if self.config.reject_tracking_outliers:
                if anchor is not None:
                    body = name == "nose" or name.endswith(("_shoulder", "_hip"))
                    speed_limit = self.config.tracking_body_speed_m_s if body else self.config.tracking_hand_speed_m_s
                    allowance = self.config.tracking_outlier_slack_m + speed_limit*(frame.timestamp_s-anchor[0])
                    if np.linalg.norm(joint.position-anchor[1]) > allowance:
                        # Do not teach a filter or the next gate a rejected jump.
                        self._pending_wrist_depth.pop(name, None)
                        self._kalman.pop(name, None)
                        self._velocities.pop(name, None)
                        joints[name] = Joint3D(None, invalid_reason="motion_outlier")
                        continue
            wrist = name in WRIST_NAMES
            confirm_jumps = wrist and self.config.confirm_wrist_depth_jumps
            confirm_depth = wrist and (self.config.confirm_wrist_depth_reentry or confirm_jumps)
            if confirm_depth and self._needs_depth_confirmation(name, joint, depth_reference, old, frame):
                self._kalman.pop(name, None)
                self._velocities.pop(name, None)
                joints[name] = Joint3D(None, invalid_reason="depth_reacquire_unconfirmed")
                continue
            responsive = wrist and self.config.responsive_wrist_filter and self.config.filter_mode == "one_euro"
            if confirm_jumps:
                self._stable_wrist_depth_frame.pop(name, None)
                if (anchor is not None and old is not None and old.is_observed and anchor[0] == previous.timestamp_s
                        and frame.frame_id == previous.frame_id + 1 and .015 <= dt <= .065
                        and all(sample.provenance == "observed" and sample.depth_quality >= .65
                                for sample in (old, joint))
                        and min(joint.position[2], anchor[1][2]) > 0
                        and abs(joint.position[2] - anchor[1][2]) <= WRIST_STABLE_DEPTH_DELTA_M):
                    self._stable_wrist_depth_frame[name] = frame.frame_id
            if (self.config.reject_tracking_outliers or (wrist and self.config.reject_wrist_label_swaps)
                    or confirm_depth or responsive
                    or (self.config.guard_occluded_wrists and (wrist or name.endswith("_elbow")))):
                self._raw_history[name] = (frame.timestamp_s, joint.position.copy())
            position = joint.position
            if self.config.filter_mode == "kalman":
                position = self._kalman_update(name, joint, dt if connected else None)
            elif old is not None and old.position is not None:
                weight = alpha
                if self.config.filter_mode == "one_euro":
                    raw_velocity = (position-old.position)/dt
                    derivative_weight = 1/(1+1/(2*math.pi*dt))
                    velocity = self._velocities.get(name, np.zeros(3))
                    velocity = velocity+derivative_weight*(raw_velocity-velocity)
                    self._velocities[name] = velocity
                    cutoff = self.config.one_euro_min_cutoff+self.config.one_euro_beta*np.linalg.norm(velocity)
                    weight = 1/(1+1/(2*math.pi*cutoff*dt))
                    if responsive:
                        weight = self._responsive_wrist_weight(name, frame, joint, old, anchor, dt, weight)
                position = old.position + weight*(position-old.position)
            else:
                self._velocities.pop(name, None)
            joints[name] = replace(joint, position=position)
        result = SkeletonFrame(frame.frame_id, frame.timestamp_s, joints)
        self.display_joints = {}
        if self.config.partial_tracking:
            for name, joint in joints.items():
                history = self._display_history.get(name)
                if joint.is_observed:
                    velocity = np.zeros(3)
                    if history is not None and previous is not None and previous.joints.get(name, Joint3D(None)).is_observed:
                        velocity = (joint.position-history[1].position)/(frame.timestamp_s-history[0])
                        speed_limit = min(5., self.config.tracking_body_speed_m_s) if name == "nose" or name.endswith(("_shoulder", "_hip")) else 5.
                        velocity *= min(1., speed_limit/max(1e-9, np.linalg.norm(velocity)))
                    self._display_history[name] = (frame.timestamp_s, joint, velocity)
                elif history is not None:
                    age = frame.timestamp_s-history[0]
                    if 0 < age <= self.config.prediction_horizon_s:
                        ratio = 1-age/self.config.prediction_horizon_s
                        self.display_joints[name] = Joint3D(history[1].position+age*history[2],
                            history[1].confidence*ratio, provenance="predicted",
                            depth_quality=history[1].depth_quality*ratio, age_s=age)
                    else:
                        self._display_history.pop(name, None)
        self._previous = result
        return self._observe_quality(result)

    def _responsive_wrist_weight(self, name, frame, measurement, previous_joint, anchor, dt, weight):
        previous = self._previous
        motion = self._wrist_motion.pop(name, None)
        if (anchor is None or anchor[0] != previous.timestamp_s or frame.frame_id != previous.frame_id+1
                or not .015 <= dt <= .08 or any(
                    joint.provenance != "observed" or joint.depth_quality < .75 or joint.confidence < .82
                    for joint in (measurement, previous_joint))):
            return weight
        delta = measurement.position - anchor[1]
        distance = np.linalg.norm(delta)
        if not .45 <= distance/dt <= 6.:
            return weight
        direction = delta/distance
        self._wrist_motion[name] = (frame.timestamp_s, direction)
        if motion is None or motion[0] != previous.timestamp_s or np.dot(direction, motion[1]) < .70:
            return weight
        # Use the faster cutoff after two agreeing measured displacements. Bound
        # the extra movement relative to the usual update and never overshoot the input.
        fast_weight = 1/(1+1/(2*math.pi*9.*dt))
        separation = np.linalg.norm(measurement.position-previous_joint.position)
        return max(weight, min(fast_weight, weight + .045/max(.001, separation)))

    def _kalman_update(self, name, joint, dt):
        prior = self._kalman.get(name)
        if prior is None or dt is None:
            state = np.concatenate((joint.position, np.zeros(3)))
            covariance = np.diag((.01, .01, .01, 1., 1., 1.))
        else:
            state, covariance = prior
            transition = np.eye(6)
            transition[:3, 3:] = np.eye(3)*dt
            acceleration = np.vstack((np.eye(3)*dt*dt/2, np.eye(3)*dt))
            state = transition@state
            covariance = transition@covariance@transition.T+4.*acceleration@acceleration.T
            # Quality is an engineering weight, not a calibrated probability.
            sigma = .015/max(.05, joint.confidence*joint.depth_quality)
            residual_covariance = covariance[:3, :3]+np.eye(3)*sigma*sigma
            gain = np.linalg.solve(residual_covariance, covariance[:3, :]).T
            state = state+gain@(joint.position-state[:3])
            residual = np.eye(6)
            residual[:, :3] -= gain
            covariance = residual@covariance@residual.T+gain@(np.eye(3)*sigma*sigma)@gain.T
        self._kalman[name] = state, covariance
        return state[:3]
