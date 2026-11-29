"""A common contact point for a measured hand and its first-person sphere."""
from dataclasses import replace

import numpy as np

from .types import FIST_ANCHOR_MAX_AGE_S, Joint3D


class HandContactCenter:
    """Filter only wrist-to-knuckles offsets; never delay the underlying wrist motion."""

    def __init__(self):
        self.offset = np.zeros(3)
        self.last_evidence_s = None
        self.last_position = None
        self.contact_reference = None

    def _finger_contact(self, side, raw, tracked):
        # Retain the offset from the same fingers on the last wrist-confirmed frame.
        # Two agreeing current depths and an observed elbow are required throughout the bridge.
        previous, previous_point = self.contact_reference
        age = raw.timestamp_s - previous.timestamp_s
        if not 0 < age <= .12 or not 1 <= raw.frame_id - previous.frame_id <= 4:
            return None
        elbow = tracked.joints.get(side + "_elbow")
        if elbow is None or not elbow.is_observed or elbow.depth_quality < .65 or elbow.confidence < .65:
            return None
        old_points, new_points = [], []
        for finger in ("index", "pinky", "thumb"):
            key = side + "_" + finger
            pair = (previous.joints.get(key), raw.joints.get(key))
            if all(j is not None and j.provenance == "observed" and j.is_observed and
                   j.confidence >= .65 and j.depth_quality >= .60 for j in pair):
                old_points.append(pair[0].position)
                new_points.append(pair[1].position)
        if len(new_points) < 2:
            return None
        old_points, new_points = np.asarray(old_points), np.asarray(new_points)
        offset = previous_point - old_points.mean(axis=0)
        step = new_points - old_points
        if (np.linalg.norm(offset) > .11 or np.linalg.norm(np.ptp(new_points, axis=0)) > .09 or
                np.linalg.norm(np.ptp(step, axis=0)) > .04 or np.linalg.norm(step.mean(axis=0)) > min(.13, .02 + age * 2.5)):
            return None
        point = new_points.mean(axis=0) + offset
        if not .15 <= np.linalg.norm(elbow.position - point) <= .48:
            return None
        opposite = "right" if side == "left" else "left"
        for name in ("wrist", "index", "pinky"):
            other = raw.joints.get(opposite + "_" + name)
            if other is not None and other.is_observed and np.linalg.norm(point - other.position) < .12:
                return None
        return Joint3D(point, elbow.confidence, provenance="hand_surface", depth_quality=.60)

    def update(self, side, wrist, raw, observation, dt, *, tracked=None, depth_limits=None):
        if not wrist.is_observed:
            sample = raw.joints.get(side + "_wrist")
            if (tracked is not None and dt > 0 and self.contact_reference is not None
                    and sample is not None and sample.invalid_reason == wrist.invalid_reason
                    and wrist.invalid_reason in {"insufficient_depth", "invalid_depth", "depth_discontinuity"}):
                hand = self._finger_contact(side, raw, tracked)
                if hand is not None and depth_limits is not None and depth_limits[0] <= hand.position[2] <= depth_limits[1]:
                    return hand, "finger_cluster"
            self.contact_reference = None
            self.offset.fill(0.)
            self.last_evidence_s = None
            self.last_position = None
            return wrist, "unavailable"

        stamp = raw.timestamp_s
        desired = None
        source = "wrist"
        lead = np.zeros(3)
        sample = raw.joints.get(side + "_wrist")
        if observation is not None and observation.frame_id == raw.frame_id:
            center = observation.fist_centers_m.get(side)
            if center is not None and sample is not None and sample.is_observed:
                desired = np.asarray(center) - sample.position
                source, evidence_s = "knuckles", stamp
            else:
                anchor = observation.fist_anchors.get(side)
                if anchor is not None and anchor.center_m is not None and anchor.wrist_m is not None:
                    desired = np.subtract(anchor.center_m, anchor.wrist_m)
                    source, evidence_s = "paired_offset", anchor.timestamp_s
        if desired is not None and .012 <= np.linalg.norm(desired) <= .12:
            self.last_evidence_s = evidence_s
            if source == "knuckles":
                # Only a separately located, current-frame knuckle cluster can
                # compensate for lag of the smoothed wrist during a fast reach.
                innovation = sample.position - wrist.position
                lead = innovation * min(1., .045 / max(1e-8, np.linalg.norm(innovation)))
        elif self.last_evidence_s is not None and stamp - self.last_evidence_s <= FIST_ANCHOR_MAX_AGE_S:
            desired, source = self.offset, "recent_offset"
        else:
            desired, source = np.zeros(3), "wrist"
            finger_tips = [raw.joints.get(side + "_" + name) for name in ("index", "pinky")]
            if sample is not None and sample.is_observed and all(
                    j is not None and j.is_observed and j.depth_quality >= .55 for j in finger_tips):
                tips = np.array([j.position for j in finger_tips])
                toward_hand = tips.mean(axis=0) - sample.position
                length = np.linalg.norm(toward_hand)
                if .018 <= length <= .16 and np.linalg.norm(tips[0] - tips[1]) <= .10:
                    desired = toward_hand * min(.8, .06 / length)
                    source = "pose_hand"

        elbow = raw.joints.get(side + "_elbow")
        if (source not in ("knuckles", "paired_offset") and self.last_position is not None
                and sample is not None and sample.is_observed and elbow is not None and elbow.is_observed
                and np.linalg.norm(sample.position - elbow.position) < .13
                and np.linalg.norm(wrist.position - self.last_position) > .09):
            # One wrong elbow-depth patch can otherwise sweep the fist across
            # an entire bird. A following valid sample must re-enter to score.
            self.contact_reference = None
            return Joint3D(None, invalid_reason="uncertain_hand_contact"), "unavailable"

        delta = desired - self.offset
        distance = np.linalg.norm(delta)
        if distance > 0:
            self.offset += delta * min(1., .35 * max(dt, 0.) / distance)
        if source == "wrist" and np.linalg.norm(self.offset) > .001:
            source = "return_to_wrist"
        point = wrist.position + self.offset + lead
        self.last_position = wrist.position
        self.contact_reference = (raw, point) if tracked is not None and wrist.provenance == "observed" else None
        return replace(wrist, position=point), source
