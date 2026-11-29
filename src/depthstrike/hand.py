"""Optional image-space wrist measurements from MediaPipe Hand Landmarker."""
from dataclasses import dataclass
import hashlib
from itertools import product
from math import ceil, floor, hypot, isfinite
from pathlib import Path

import numpy as np

from .pose import video_timestamp_ms
from .spatial import project
from .types import DepthStrikeError, Landmark


WRISTS = ("left_wrist", "right_wrist")
MAX_ANCHOR_DISTANCE = .18
AMBIGUITY_MARGIN = .035
OTHER_WRIST_CLEARANCE = .065


@dataclass(frozen=True)
class HandCandidate:
    wrist: Landmark
    side: str
    palm: tuple[Landmark, ...] = ()
    knuckles: tuple[Landmark, ...] = ()


@dataclass(frozen=True)
class ForearmSearch:
    elbow: Landmark
    u: float
    v: float
    radius: float


def usable(point, confidence):
    return (point is not None and isfinite(point.confidence) and confidence <= point.confidence <= 1.
            and 0 <= point.u < 1 and 0 <= point.v < 1)


def wrist_anchor_distance(anchor, point, confidence):
    if not usable(anchor, confidence):
        return None
    distance = hypot(anchor.u - point.u, anchor.v - point.v)
    return distance if distance <= MAX_ANCHOR_DISTANCE else None


def matches_wrist_ray(point, own, competing):
    distance = wrist_anchor_distance(own, point, .75)
    if distance is None or distance > .075:
        return False
    other = wrist_anchor_distance(competing, point, .65)
    return other is None or other > max(OTHER_WRIST_CLEARANCE, distance + AMBIGUITY_MARGIN)


def track_hand_pair(previous, current, wrist_and_fist):
    """Relocate two independently identified hand regions in the new RGB image."""
    import cv2

    intrinsics = current.intrinsics
    size = np.array([intrinsics.width, intrinsics.height])
    original = project(wrist_and_fist, intrinsics).astype(np.float32)
    if not np.all(np.isfinite(original) & (original >= 0) & (original < size)):
        return None
    # Allow the full search displacement and the coarsest pyramid's patch radius.
    padding = 84
    first = np.maximum(0, (np.floor(original.min(axis=0)).astype(int) - padding) // 4 * 4)
    last = np.minimum(size, np.ceil(original.max(axis=0)).astype(int) + padding + 1)
    region = np.s_[first[1]:last[1], first[0]:last[0]]
    original -= first.astype(np.float32)
    old = cv2.cvtColor(previous.color_rgb[region], cv2.COLOR_RGB2GRAY)
    new = cv2.cvtColor(current.color_rgb[region], cv2.COLOR_RGB2GRAY)
    options = {"winSize": (17, 17), "maxLevel": 2}
    points, status, appearance = cv2.calcOpticalFlowPyrLK(old, new, original, None, **options)
    if (points is None or not np.all(status) or not np.all(appearance <= 20)
            or not np.all(np.isfinite(points) & (points >= 0) & (points < last - first))
            or np.any(np.linalg.norm(points - original, axis=1) > 45)):
        return None
    reverse, found, _ = cv2.calcOpticalFlowPyrLK(new, old, points, None, **options)
    if reverse is None or not np.all(found) or not np.all(np.linalg.norm(reverse - original, axis=1) <= 1.5):
        return None
    return tuple(Landmark(float(u), float(v), .90) for u, v in (points + first) / size)


def forearm_search(shoulder, elbow, min_confidence):
    if not (usable(shoulder, min_confidence) and usable(elbow, min_confidence)):
        return None
    du, dv = elbow.u - shoulder.u, elbow.v - shoulder.v
    upper_length = hypot(du, dv)
    if not .025 <= upper_length <= .32:
        return None
    # Favor the projected arm direction, with a search radius that allows elbow flexion.
    return ForearmSearch(elbow, elbow.u + .8 * du, elbow.v + .8 * dv,
                         min(.22, max(.065, 1.45 * upper_length)))


def hand_search_region(frame, wrist, forearm):
    """Return a square pixel crop, clipped at the image boundary."""
    if wrist is None and forearm is None:
        return None
    height, width = frame.color_rgb.shape[:2]
    if wrist is not None:
        u, v = wrist.u, wrist.v
        radius = .175 * width
    else:
        u = min(1., max(0., forearm.u))
        v = min(1., max(0., forearm.v))
        offset = max(abs(u - forearm.elbow.u) * width, abs(v - forearm.elbow.v) * height)
        radius = max(.14 * width, forearm.radius * width, offset + .06 * width)
    x, y = u * width, v * height
    return (max(0, floor(x - radius)), max(0, floor(y - radius)),
            min(width, ceil(x + radius)), min(height, ceil(y + radius)))


def _crossing_geometry(pose, confidence):
    shoulders = [pose.get(f"{side}_shoulder") for side in ("left", "right")]
    wrists = [pose.get(name) for name in WRISTS]
    if not all(usable(point, confidence) for point in (*shoulders, *wrists)):
        return None
    left, right = shoulders
    laterality = left.u - right.u
    if not .075 <= abs(laterality) <= .50:
        return None
    direction = 1. if laterality > 0. else -1.
    if abs(wrists[0].u - wrists[1].u) > abs(laterality) * 1.05:
        return None
    return shoulders, wrists, direction


def crossing_search_region(frame, pose, confidence):
    geometry = _crossing_geometry(pose, confidence)
    if geometry is None:
        return None
    shoulders, wrists, _ = geometry
    center_u = (shoulders[0].u + shoulders[1].u) * .5
    radius_u = max(.19, abs(shoulders[0].u - shoulders[1].u) * 1.6)
    height, width = frame.color_rgb.shape[:2]
    return (max(0, floor((center_u - radius_u) * width)),
            max(0, floor((min(point.v for point in (*shoulders, *wrists)) - .24) * height)),
            min(width, ceil((center_u + radius_u) * width)),
            min(height, ceil((max(point.v for point in (*shoulders, *wrists)) + .19) * height)))


def crossed_hand_candidates(candidates, pose, confidence):
    """Require two distinct strong hands for a contradictory anatomical assignment."""
    geometry = _crossing_geometry(pose, confidence)
    if geometry is None:
        return {}
    shoulders, wrists, direction = geometry
    if (wrists[0].u - wrists[1].u) * direction < 0.:
        return {}
    credible = [item for item in candidates if usable(item.wrist, max(.83, confidence))]
    if len(credible) != 2 or {item.side for item in credible} != {"left", "right"}:
        return {}
    labelled = {item.side: item for item in credible}
    left, right = (labelled[side].wrist for side in ("left", "right"))
    center_u = (shoulders[0].u + shoulders[1].u) * .5
    if min((center_u - left.u) * direction, (right.u - center_u) * direction) < .03:
        return {}
    # At least one visible hand must corroborate the opposite pose endpoint.
    # A torso-side reversal in the hand model alone is insufficient.
    evidence = []
    for point, same, other in zip((left, right), wrists, reversed(wrists)):
        near = hypot(other.u - point.u, other.v - point.v)
        own = hypot(same.u - point.u, same.v - point.v)
        evidence.append(near <= .095 and own - near >= .04)
    return {f"{side}_wrist": item for side, item in labelled.items()} if any(evidence) else {}


def match_hand_candidates(candidates, pose, recent, min_confidence, *, forearms=None):
    """Find a one-to-one spatial match, withholding identities near a tie."""
    candidates = [item for item in candidates if usable(item.wrist, min_confidence)]
    anchors = {name: pose[name] if usable(pose.get(name), min_confidence) else recent.get(name)
               for name in WRISTS}
    forearms = forearms or {}
    possibilities = []
    for name, other in zip(WRISTS, reversed(WRISTS)):
        anchor = anchors[name]
        competing_wrist = anchors[other]
        search = forearms.get(name)
        valid = {-1: 0.}
        for i, item in enumerate(candidates):
            u, v = item.wrist.u, item.wrist.v
            # Mirroring and the model's handedness can be wrong during a crossing.
            side_penalty = 0. if name.startswith(item.side + "_") else .008
            distance = wrist_anchor_distance(anchor, item.wrist, min_confidence)
            if distance is not None:
                valid[i] = distance + side_penalty
            elif search is not None and hypot(search.elbow.u - u, search.elbow.v - v) <= search.radius:
                if (usable(competing_wrist, min_confidence)
                        and hypot(competing_wrist.u - u, competing_wrist.v - v) <= OTHER_WRIST_CLEARANCE):
                    continue
                valid[i] = hypot(search.u - u, search.v - v) + AMBIGUITY_MARGIN + side_penalty
        possibilities.append(valid)

    left_cost, right_cost = possibilities
    matches = [(sum(i >= 0 for i in (left, right)), left_cost[left] + right_cost[right], (left, right))
               for left, right in product(left_cost, right_cost) if left != right or left < 0]
    best_count, best_cost, best = min(matches, key=lambda match: (-match[0], match[1]))
    plausible = [pair for count, cost, pair in matches if count == best_count and cost <= best_cost + AMBIGUITY_MARGIN]
    return {name: candidates[index] for side, (name, index) in enumerate(zip(WRISTS, best))
            if index >= 0 and all(pair[side] == index for pair in plausible)}


class HandEstimator:
    def __init__(self, model_path):
        path = Path(model_path)
        if not path.is_file():
            raise DepthStrikeError(f"Hand Landmarker model not found: {path}. See models/README.md.")
        self.roi_detector = None
        try:
            import mediapipe as mp

            self.mp = mp
            data = path.read_bytes()
            self._model_data = data
            self.metadata = {"filename": path.name, "sha256": hashlib.sha256(data).hexdigest(),
                             "mediapipe_version": mp.__version__, "num_hands": 2}
            tasks = mp.tasks.vision
            self.detector = tasks.HandLandmarker.create_from_options(tasks.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_buffer=data),
                running_mode=tasks.RunningMode.VIDEO, num_hands=2))
        except Exception as exc:
            raise DepthStrikeError(f"Hand Landmarker initialization failed: {exc}") from exc
        self._last_ms = -1
        self._closed = False

    def detect(self, frame):
        stamp = video_timestamp_ms(frame.timestamp_s, self._last_ms)
        result = self.detector.detect_for_video(self._image(frame.color_rgb), stamp)
        self._last_ms = stamp
        return self._candidates(result, (0., 0., 1., 1.))

    def _image(self, rgb):
        return self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))

    def detect_regions(self, frame, regions):
        if not regions:
            return []
        if self.roi_detector is None:
            tasks = self.mp.tasks.vision
            self.roi_detector = tasks.HandLandmarker.create_from_options(tasks.HandLandmarkerOptions(
                base_options=self.mp.tasks.BaseOptions(model_asset_buffer=self._model_data),
                running_mode=tasks.RunningMode.IMAGE, num_hands=2))
        height, width = frame.color_rgb.shape[:2]
        candidates = []
        for x0, y0, x1, y1 in dict.fromkeys(regions):
            crop = frame.color_rgb[y0:y1, x0:x1]
            result = self.roi_detector.detect(self._image(crop))
            candidates.extend(self._candidates(result, (x0 / width, y0 / height,
                                                         (x1 - x0) / width, (y1 - y0) / height)))
        unique = []
        for candidate in sorted(candidates, key=lambda item: -item.wrist.confidence):
            wrist = candidate.wrist
            if all(hypot(wrist.u - item.wrist.u, wrist.v - item.wrist.v) > .025 for item in unique):
                unique.append(candidate)
        return unique

    @staticmethod
    def _candidates(result, region):
        x, y, width, height = region

        def remap(point, confidence):
            return Landmark(x + width * point.x, y + height * point.y, confidence)

        candidates = []
        for points, labels in zip(result.hand_landmarks, result.handedness):
            if points and labels:
                wrist, side = points[0], labels[0]
                # The public API exposes handedness scores, not wrist localization scores.
                # Treat this value as a conservative candidate weight; spatial matching and
                # same-frame depth still gate whether the measurement can enter the game.
                score = float(side.score)
                if isfinite(score):
                    confidence = min(.9, score)
                    palm = tuple(remap(points[i], confidence) for i in (5, 17)) if len(points) > 17 else ()
                    knuckles = tuple(remap(points[i], confidence) for i in (5, 9, 13, 17)) if palm else ()
                    candidates.append(HandCandidate(remap(wrist, confidence),
                                                    (side.category_name or "").lower(), palm, knuckles))
        return candidates

    def close(self):
        if not self._closed:
            self._closed = True
            try:
                self.detector.close()
            finally:
                if self.roi_detector is not None:
                    self.roi_detector.close()
