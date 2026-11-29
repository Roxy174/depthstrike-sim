"""Resample sensor depth at independently gated candidate wrist locations."""

from collections import Counter
from contextlib import nullcontext
from dataclasses import replace

import numpy as np

from .fusion import estimate_joint
from .hand import WRISTS
from .masks import person_mask_2d
from .spatial import project
from .types import WRIST_DEPTH_HOLE_REASONS, Landmark


TAP_WINDOW_S = .32
EDGE_RETRY_S = .20
TAP_RETRY_REASONS = WRIST_DEPTH_HOLE_REASONS | {"low_confidence"}


def _pixel(point, size, confidence):
    if (point is None or not confidence <= point.confidence <= 1
            or not (0 <= point.u < 1 and 0 <= point.v < 1)):
        return None
    return np.asarray((point.u, point.v)) * size


def _measured(joints, name):
    joint = joints.get(name)
    return joint.position if joint is not None and joint.is_observed else None


class RecognitionCandidates:
    def __init__(self, config, *, point_model=None, mask_model=None):
        if config.fusion_mode != "masked":
            raise ValueError("Recognition candidates require masked RGB-D fusion")
        self.config = config
        self.models = {name: model for name, model in
                       (("tapnextpp", point_model), ("edgetam", mask_model)) if model is not None}
        self.errors = {}
        self.counts = {name: Counter() for name in self.models}
        self.reset()

    def reset(self):
        self._last_frame = None
        self._tap_state = None
        self._tap_seed_t = None
        self._tap_forearms = {}
        self._edge_last_t = -np.inf

    def close(self):
        self.reset()
        self.models.clear()

    def describe(self):
        return {name: model.metadata for name, model in self.models.items()}

    def summary(self):
        return {name: {**counts, **({"error": self.errors[name]} if name in self.errors else {})}
                for name, counts in self.counts.items()}

    def _infer(self, name, func, metrics, *args):
        self.counts[name]["calls"] += 1
        try:
            with metrics.measure(name) if metrics else nullcontext():
                return func(*args)
        except (RuntimeError, ValueError, OSError) as exc:
            self.errors[name] = f"{type(exc).__name__}: {exc}"
            if name == "tapnextpp":
                self._tap_state = None
            return None

    def recover(self, frame, pose, mask, skeleton, wrist_usable, metrics):
        if self._last_frame is not None:
            index, timestamp, intrinsics = self._last_frame
            if (frame.frame_id != index + 1 or intrinsics != frame.intrinsics
                    or not 0 < frame.timestamp_s - timestamp <= self.config.max_track_gap_s):
                self.reset()
        self._last_frame = frame.frame_id, frame.timestamp_s, frame.intrinsics
        mask = person_mask_2d(mask, frame.depth_m.shape)
        size = np.array((frame.intrinsics.width, frame.intrinsics.height))
        joints = skeleton.joints
        missing = {name for name in WRISTS if not wrist_usable(joints, name)}
        results = {}
        if "tapnextpp" in self.models and "tapnextpp" not in self.errors:
            results.update(self._tap(frame, pose, mask, joints, missing, size, wrist_usable, metrics))
        if "edgetam" in self.models and "edgetam" not in self.errors:
            results.update(self._edge(frame, pose, mask, joints, missing - results.keys(), size, wrist_usable, metrics))
        for _, _, method in results.values():
            self.counts[method]["recovered"] += 1
        return results

    def _tap(self, frame, pose, mask, joints, missing, size, wrist_usable, metrics):
        model = self.models["tapnextpp"]
        counts = self.counts["tapnextpp"]
        query = None
        if self._tap_seed_t is not None and frame.timestamp_s - self._tap_seed_t > TAP_WINDOW_S:
            self._tap_state = None
            self._tap_seed_t = None
        if self._tap_state is None:
            seed_rays = [_pixel(pose.get(name), size, .75) for name in WRISTS]
            if missing or mask is None or any(ray is None for ray in seed_rays):
                return {}
            # Seed only at primary observed depth, with a current elbow and an unambiguous wrist pair.
            if np.linalg.norm((seed_rays[0] - seed_rays[1]) / size) < .12:
                return {}
            lengths = {}
            for name, ray in zip(WRISTS, seed_rays, strict=True):
                wrist = joints[name]
                elbow = _measured(joints, name.replace("wrist", "elbow"))
                if (elbow is None or wrist.provenance != "observed" or wrist.depth_quality < .35
                        or np.linalg.norm((project([wrist.position], frame.intrinsics)[0] - ray) / size) > .025):
                    return {}
                length = float(np.linalg.norm(wrist.position - elbow))
                if not .12 <= length <= .42:
                    return {}
                lengths[name] = length
            self._tap_seed_t = frame.timestamp_s
            self._tap_forearms = lengths
            query = np.asarray(seed_rays, dtype=np.float32)
            counts["seeds"] += 1
        prediction = self._infer("tapnextpp", model.step, metrics, frame.color_rgb, query, self._tap_state)
        if prediction is None:
            return {}
        points, visible, self._tap_state = prediction
        if (mask is None or len(missing) != 1 or self._tap_state is None
                or np.shape(points) != (len(WRISTS), 2) or np.shape(visible) != (len(WRISTS),)):
            return {}
        name = next(iter(missing))
        index = WRISTS.index(name)
        rough = _pixel(pose.get(name), size, .40)
        if name not in joints or joints[name].invalid_reason not in TAP_RETRY_REASONS or rough is None:
            return {}
        counts["eligible_losses"] += 1
        if not all(visible):
            counts["visibility_rejected"] += 1
            return {}
        xy, other_xy = points[index], points[1 - index]
        other_pos = joints[WRISTS[1 - index]].position
        other_ray = project([other_pos], frame.intrinsics)[0]
        if (not np.isfinite((xy, other_xy)).all() or not np.all((0 <= xy) & (xy < size))
                or np.linalg.norm((xy - rough) / size) > .065
                or np.linalg.norm((other_xy - other_ray) / size) > .065
                or np.linalg.norm((xy - other_ray) / size) < .085
                or np.linalg.norm((xy - other_xy) / size) < .085):
            counts["identity_rejected"] += 1
            return {}
        ray = Landmark(*(xy / size), max(.72, self.config.confidence_threshold))
        measured = self._measure(frame, joints, name, ray, mask, wrist_usable, counts, self._tap_forearms[name])
        return {name: (measured, ray, "tapnextpp")} if measured is not None else {}

    def _edge(self, frame, pose, mask, joints, missing, size, wrist_usable, metrics):
        if mask is None or frame.timestamp_s - self._edge_last_t < EDGE_RETRY_S:
            return {}
        rays = {}
        for name in WRISTS:
            joint, point = joints.get(name), pose.get(name)
            if (name in missing and joint is not None and joint.invalid_reason == "outside_person"
                    and _pixel(point, size, max(.70, self.config.confidence_threshold)) is not None):
                rays[name] = point
        if not rays:
            return {}
        counts = self.counts["edgetam"]
        base = mask >= (self.config.segmentation_threshold or self.config.confidence_threshold)
        shoulders = [_pixel(pose.get(f"{side}_shoulder"), size, .75) for side in ("left", "right")]
        if any(point is None for point in shoulders):
            return {}
        prompts = np.asarray([*shoulders, np.mean(shoulders, axis=0)], dtype=np.float32)
        px, py = prompts.astype(int).T
        if not base[py, px].all():
            return {}
        self._edge_last_t = frame.timestamp_s
        model = self.models["edgetam"]
        prediction = self._infer("edgetam", model.predict, metrics, frame.color_rgb, prompts)
        if prediction is None:
            return {}
        proposed, score = prediction
        if np.shape(proposed) != base.shape or not .65 <= score <= 1.:
            counts["mask_score_rejected"] += 1
            return {}
        import cv2
        _, labels = cv2.connectedComponents(np.asarray(proposed, dtype=np.uint8))
        person_label = labels[py[-1], px[-1]]
        if not person_label or not (labels[py, px] == person_label).all():
            counts["mask_torso_rejected"] += 1
            return {}
        person = labels == person_label
        base_area = np.count_nonzero(base)
        if (np.count_nonzero(person & base) < .65 * base_area
                or np.count_nonzero(person & ~base) > .35 * base_area):
            counts["mask_support_rejected"] += 1
            return {}
        refined = base | person
        results = {}
        for name, ray in rays.items():
            x, y = np.minimum(np.rint([ray.u * size[0], ray.v * size[1]]).astype(int), size - 1)
            if not person[y, x]:
                counts["wrist_outside_mask"] += 1
                continue
            other = _pixel(pose.get(WRISTS[1 - WRISTS.index(name)]), size, .45)
            if other is None or np.linalg.norm((np.array([x, y]) - other) / size) < .085:
                counts["identity_rejected"] += 1
                continue
            measured = self._measure(frame, joints, name, ray, refined, wrist_usable, counts)
            if measured is not None:
                results[name] = measured, ray, "edgetam"
        return results

    def _measure(self, frame, joints, name, ray, mask, wrist_usable, counts, reference_length=None):
        elbow = _measured(joints, name.replace("wrist", "elbow"))
        shoulder = _measured(joints, name.replace("wrist", "shoulder"))
        if elbow is None or shoulder is None:
            counts["arm_anchor_missing"] += 1
            return None
        joint = estimate_joint(ray, frame, self.config, mask=mask)
        if not joint.is_observed or joint.depth_quality < .35:
            counts["depth_rejected"] += 1
            return None
        length = float(np.linalg.norm(joint.position - elbow))
        if (not .12 <= length <= .42 or np.linalg.norm(joint.position - shoulder) > .72
                or (reference_length is not None and abs(length - reference_length) > .08)
                or not wrist_usable({**joints, name: joint}, name)):
            counts["geometry_rejected"] += 1
            return None
        return replace(joint, provenance="hand_surface")
