"""Offline and once-per-hit assessment of the virtual incoming-bird task."""
from bisect import bisect_right
from collections import Counter, deque
from collections.abc import Mapping
from contextlib import closing
from math import isfinite

import numpy as np

from .intercept_log import TRACK_BREAK_ACTIONS, read_log


FORM_VERSION = "incoming-strike-form.v1"
_PHASES = (0., .25, .50, .75, 1.)
_BAND_SIZES = {"angle_deg": 5, "angle_change_deg": 1, "elbow_height": 5, "progress": 5, "deviation": 5}
_EVIDENCE = {"validated", "personal_reference", "synthetic_reference", "unvalidated"}
_HANDS = {"left", "right"}
_LOOKBACK_S = .60
_BUFFER_S = .80
_MAX_TERMINAL_AGE_S = .08
_MIN_COVERAGE = .70


def _number(value):
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool) and isfinite(value)


def _point(value):
    if isinstance(value, np.ndarray) and value.shape != (3,):
        return None
    if isinstance(value, (list, tuple, np.ndarray)) and len(value) == 3 and all(_number(v) for v in value):
        return np.asarray(value, dtype=float)
    return None


def _unit(vector):
    size = np.linalg.norm(vector)
    return vector / size if size > 1e-8 else None


def _ordered_pair(values):
    return isinstance(values, (list, tuple)) and len(values) == 2 and all(map(_number, values)) and values[0] <= values[1]


def validate_template_profile(template, calibrations):
    """Validate the explicit game template and per-side calibration settings."""
    if calibrations is not None:
        if not isinstance(calibrations, Mapping) or set(calibrations) - _HANDS:
            raise ValueError("Strike form calibration keys must be left and/or right")
        for hand, calibration in calibrations.items():
            if not isinstance(calibration, Mapping):
                raise ValueError(f"Strike form calibration for {hand} must be a mapping")
            for key in ("upper_arm_m", "forearm_m", "reach_m"):
                value = calibration.get(key)
                if not _number(value) or value <= 0:
                    raise ValueError(f"Strike form calibration {hand}.{key} must be positive")
            if calibration.get("up") is not None:
                up = _point(calibration["up"])
                if up is None or _unit(up) is None:
                    raise ValueError(f"Strike form calibration {hand}.up must be a finite nonzero 3D vector")
    if template is None:
        return
    if not isinstance(template, Mapping):
        raise ValueError("Strike form template must be a mapping")
    for key in ("version", "tolerance_source"):
        if not isinstance(template.get(key), str) or not template[key].strip():
            raise ValueError(f"Strike form template requires {key}")
    evidence = template.get("evidence")
    if not isinstance(evidence, str) or evidence not in _EVIDENCE:
        raise ValueError("Strike form template requires explicit evidence")
    for key in ("target_height_range", "target_distance_range"):
        if not _ordered_pair(template.get(key)):
            raise ValueError(f"Strike form template requires ordered {key}")
    bands = template.get("bands")
    if not isinstance(bands, Mapping):
        raise ValueError("Strike form template requires tolerance bands")
    for key, count in _BAND_SIZES.items():
        band = bands.get(key)
        if not isinstance(band, Mapping):
            raise ValueError(f"Strike form template requires band {key}")
        lower, upper, falloff = (band.get(field) for field in ("lower", "upper", "falloff"))
        if (not isinstance(lower, (list, tuple)) or not isinstance(upper, (list, tuple))
                or len(lower) != count or len(upper) != count
                or not all(_ordered_pair(pair) for pair in zip(lower, upper))
                or not _number(falloff) or falloff <= 0):
            raise ValueError(f"Invalid tolerance band {key}")


def _observed(joint):
    if (not joint or joint.get("provenance") != "observed" or joint.get("invalid_reason") is not None
            or joint.get("age_s", 0.) != 0.):
        return None
    confidence, depth_quality = joint.get("confidence"), joint.get("depth_quality")
    if not _number(confidence) or confidence < .55 or not _number(depth_quality) or depth_quality < .55:
        return None
    return _point(joint.get("position"))


def _body_basis(joints, hand, shoulder, calibration):
    other = "right" if hand == "left" else "left"
    opposite_shoulder = _observed(joints.get(f"{other}_shoulder"))
    up = _point(calibration.get("up"))
    if up is None and shoulder is not None and opposite_shoulder is not None:
        hip = _observed(joints.get(f"{hand}_hip"))
        opposite_hip = _observed(joints.get(f"{other}_hip"))
        if hip is not None and opposite_hip is not None:
            up = .5 * (shoulder + opposite_shoulder - hip - opposite_hip)
    up = _unit(up) if up is not None else None
    if shoulder is None or opposite_shoulder is None or up is None:
        return up, None
    outward = shoulder - opposite_shoulder
    across = _unit(outward - np.dot(outward, up) * up)
    if across is None:
        return up, None
    # Camera depth grows away from the lens. Mirroring the hitting side
    # changes the lateral sign and preserves the direction toward the camera.
    forward = np.cross(across, up) * (1. if hand == "left" else -1.)
    if forward[2] > 0.:
        forward = -forward
    return up, np.stack((across, up, forward))


def _fist(row, hand, joints, wrist, calibration):
    detail = row.get("round", {})
    source = detail.get("interaction_sources", {}).get(hand)
    recorded = _point(detail.get("interaction_centers", {}).get(hand))
    supported = _observed(row.get("observed", {}).get(hand))
    if wrist is None or supported is None or recorded is None:
        return None, source, "fist_not_observed"
    if source == "pose_hand" and any(_observed(joints.get(f"{hand}_{name}")) is None for name in ("index", "pinky")):
        return None, source, "fist_source_unverified"
    if source == "paired_offset":
        anchor = row.get("fist_anchors", {}).get(hand, {})
        if (anchor.get("frame_id") != row["frame_id"] or not anchor.get("wrist_independent")
                or _point(anchor.get("center_m")) is None or _point(anchor.get("wrist_m")) is None):
            return None, source, "fist_source_unverified"
    elif source not in {"knuckles", "pose_hand", "wrist"}:
        return None, source, "fist_source_unverified"
    offset_limit = calibration.get("reach_m", .50) * (.22 if source == "wrist" else .34)
    if not np.allclose(supported, recorded, rtol=0., atol=1e-6) or np.linalg.norm(recorded - wrist) > offset_limit:
        return None, source, "fist_offset_inconsistent"
    return recorded, source, None


def _arm_sample(row, hand, calibration):
    joints = row.get("raw_joints", {})
    names = ("shoulder", "elbow", "wrist")
    points = [_observed(joints.get(f"{hand}_{name}")) for name in names]
    shoulder, elbow, wrist = points
    issues = [f"{name}_not_observed" for name, point in zip(names, points) if point is None]
    angle, height, normalized_height, motion = None, None, None, None
    up, basis = _body_basis(joints, hand, shoulder, calibration)
    if up is None:
        issues.append("body_up_unavailable")
    elif basis is None:
        issues.append("body_basis_unavailable")
    if all(point is not None for point in points):
        upper, forearm = shoulder - elbow, wrist - elbow
        upper_length, forearm_length = np.linalg.norm(upper), np.linalg.norm(forearm)
        nominal_upper = calibration.get("upper_arm_m")
        nominal_forearm = calibration.get("forearm_m")

        def plausible(length, nominal):
            return (.05 <= length <= .65) if nominal is None else (.50 * nominal <= length <= 1.55 * nominal)

        if plausible(upper_length, nominal_upper) and plausible(forearm_length, nominal_forearm):
            cosine = np.dot(upper / upper_length, forearm / forearm_length)
            angle = float(np.degrees(np.arccos(np.clip(cosine, -1., 1.))))
            if up is not None:
                height = float(np.dot(elbow - shoulder, up))
                if nominal_upper is not None:
                    normalized_height = height / nominal_upper
        else:
            issues.append("implausible_arm_length")
    fist, source, fist_issue = _fist(row, hand, joints, wrist, calibration)
    if fist_issue:
        issues.append(fist_issue)
    elif basis is not None:
        motion = basis @ (fist - shoulder)
    return {
        "frame_id": row["frame_id"], "timestamp_s": float(row["timestamp_s"]),
        "shoulder_m": None if shoulder is None else shoulder.tolist(),
        "elbow_m": None if elbow is None else elbow.tolist(),
        "wrist_m": None if wrist is None else wrist.tolist(),
        "fist_m": None if fist is None else fist.tolist(), "fist_source": source,
        "elbow_angle_deg": angle, "elbow_height_m": height, "elbow_height": normalized_height, "issues": issues,
    }, motion, basis


def _history(rows, event, max_gap_s):
    impact = event["timestamp_s"]
    frames = []
    start = impact - _BUFFER_S
    for row in rows:
        stamp = row["timestamp_s"]
        if not start <= stamp < impact:
            continue
        detail = row.get("round", {})
        if (detail.get("round") != event["round"] or row.get("status") != "RUNNING"
                or detail.get("phase") != "play"):
            frames.clear()
            continue
        if (TRACK_BREAK_ACTIONS.intersection(row.get("actions", ())) or frames and (
                not 0 < stamp - frames[-1]["timestamp_s"] <= max_gap_s
                or row["frame_id"] != frames[-1]["frame_id"] + 1)):
            frames.clear()
        boundary = max((prior["timestamp_s"] for prior in row.get("events", ())
                        if prior.get("hand") == event["hand"] and prior.get("target_id") != event["target_id"]
                        and _number(prior.get("timestamp_s")) and prior["timestamp_s"] < impact), default=None)
        if boundary is not None:
            frames = [frame for frame in frames if frame["timestamp_s"] >= boundary]
        frames.append(row)
    return frames


def _suppress_depth_jumps(samples, motion, scale, max_gap_s):
    previous = None
    for index, sample in enumerate(samples):
        if sample["elbow_angle_deg"] is None:
            continue
        shoulder_depth = sample["shoulder_m"][2]
        depth = np.array((sample["elbow_m"][2] - shoulder_depth, sample["wrist_m"][2] - shoulder_depth))
        if previous is not None:
            stamp, previous_depth = previous
            step = sample["timestamp_s"] - stamp
            if 0 < step <= max_gap_s and np.max(np.abs(depth - previous_depth)) > scale * (.12 + 16 * step):
                sample["issues"].append("depth_jump")
                sample["elbow_angle_deg"] = sample["elbow_height_m"] = sample["elbow_height"] = None
                motion[index] = None
                continue
        previous = sample["timestamp_s"], depth


def _onset(samples, motion, target, impact, reach, max_gap_s):
    distances = [None if point is None else np.linalg.norm(target - point) for point in motion]
    speeds = []
    for index in range(1, len(samples)):
        a, b = distances[index - 1:index + 1]
        dt = samples[index]["timestamp_s"] - samples[index - 1]["timestamp_s"]
        speeds.append((a - b) / dt if a is not None and b is not None and 0 < dt <= max_gap_s else None)
    # Estimate jitter from the quietest interactions in the history buffer.
    slow = [abs(v) for v in speeds if v is not None and abs(v) < .35 * reach]
    threshold = max(.35 * reach, 2.5 * float(np.median(slow))) if slow else .35 * reach
    candidates = []
    start = None
    for index, speed in enumerate([*speeds, None]):
        if speed is not None and speed >= threshold:
            if start is None:
                start = index
            continue
        if start is not None:
            begin, end = samples[start]["timestamp_s"], samples[index]["timestamp_s"]
            preceding = speeds[max(0, start - 2):start]
            baseline = len(preceding) == 2 and all(value is not None and value < .8 * threshold for value in preceding)
            if (baseline and begin >= impact - _LOOKBACK_S and end - begin >= .045
                    and distances[start] - distances[index] >= .07 * reach):
                candidates.append((start, index))
        start = None
    # Require evidence near contact; earlier game gestures stay out of this action.
    if not candidates or impact - samples[candidates[-1][1]]["timestamp_s"] > .15:
        return None
    start, _ = candidates[-1]
    return start


def _event_key(event):
    return event["round"], event["target_id"]


def _active_bird(event):
    active = event.get("active", event.get("points") == 15)
    return event.get("kind") == "hit" and event.get("incoming") is True and active is True


def _base_assessment(event, template):
    award = bool(template and template["evidence"] == "validated")
    contact = _point(event.get("contact_position_m"))
    return {
        **{key: event.get(key) for key in ("round", "frame_id", "target_id", "attack_id", "hand")},
        "version": FORM_VERSION, "impact_s": float(event["timestamp_s"]),
        "contact_position_m": None if contact is None else contact.tolist(),
        "template_version": template["version"] if template else None,
        "template_evidence": template["evidence"] if template else None,
        "status": "unavailable", "reason": None, "onset_s": None,
        "last_observation_s": None, "terminal_age_s": None,
        "score": None, "subscores": None, "coverage": 0., "joint_coverage": 0., "phase_samples": [], "samples": [],
        "quality_rejections": {}, "recorded_points": event.get("points"),
        "hit_points": 10 if award else None, "bonus_points": None,
        "total_points": 10 if award else event.get("points"),
    }


def _phase_data(samples, motion, start, target, impact, reach, max_gap_s):
    origin = motion[start]
    direction = _unit(target - origin)
    evidence = []
    if direction is None:
        return [], 0., "missing_motion_direction", None
    for sample, point in zip(samples[start:], motion[start:]):
        features = None
        if point is not None and sample["elbow_angle_deg"] is not None and sample["elbow_height_m"] is not None:
            delta = point - origin
            advance = np.dot(delta, direction)
            features = np.array((sample["elbow_angle_deg"], sample["elbow_height_m"], advance / reach,
                                 np.linalg.norm(delta - advance * direction) / reach))
        evidence.append((sample["timestamp_s"], features))
    valid = [(stamp, features) for stamp, features in evidence if features is not None]
    if not valid:
        return [], 0., "insufficient_arm_observations", None
    begin, last = evidence[0][0], valid[-1][0]
    # A known invalid frame never supplies the endpoints of a scoring interval.
    pairs = [(a, b, x, y) for (a, x), (b, y) in zip(evidence, evidence[1:])
             if x is not None and y is not None and 0 < b - a <= max_gap_s]
    coverage = sum(b - a for a, b, _, _ in pairs) / (impact - begin)
    if impact - last > _MAX_TERMINAL_AGE_S:
        return [], coverage, "stale_terminal_observation", last
    if coverage < _MIN_COVERAGE:
        return [], coverage, "insufficient_observation_coverage", last
    phases = []
    for phase in _PHASES:
        stamp = begin + phase * (last - begin)
        feature = next((x for a, x in valid if abs(stamp - a) < 1e-9), None)
        if feature is None:
            feature = next((x + (y - x) * ((stamp - a) / (b - a)) for a, b, x, y in pairs if a < stamp < b), None)
        if feature is None:
            return [], coverage, "missing_phase_observation", last
        phases.append({"phase": phase, "timestamp_s": stamp, "elbow_angle_deg": float(feature[0]),
                       "elbow_height_m": float(feature[1]), "progress": float(feature[2]),
                       "deviation": float(feature[3])})
    return phases, coverage, None, last


def _phase_features(phases, upper_arm_m):
    angles = [phase["elbow_angle_deg"] for phase in phases]
    return {
        "angle_deg": angles,
        "angle_change_deg": [angles[-1] - angles[0]],
        "elbow_height": [phase["elbow_height_m"] / upper_arm_m for phase in phases],
        "progress": [phase["progress"] for phase in phases],
        "deviation": [phase["deviation"] for phase in phases],
    }


def _score(phases, template, calibration):
    bands = template["bands"]
    features = _phase_features(phases, calibration["upper_arm_m"])

    def band_score(key):
        band = bands[key]
        values = features[key]
        deviation = np.maximum(np.maximum(np.subtract(band["lower"], values),
                                         np.subtract(values, band["upper"])), 0.)
        return 100. * float(np.mean(np.clip(1. - deviation / band["falloff"], 0., 1.)))

    angle = .8 * band_score("angle_deg") + .2 * band_score("angle_change_deg")
    height = band_score("elbow_height")
    trajectory = .5 * sum(map(band_score, ("progress", "deviation")))
    score = .4 * angle + .3 * height + .3 * trajectory
    return score, {"elbow_angle": angle, "elbow_height": height, "fist_trajectory": trajectory}


def assess_hit(rows, event, *, template=None, calibrations=None, max_gap_s=.12, include_geometry=False):
    """Assess the hit hand using source-time rows strictly before contact."""
    validate_template_profile(template, calibrations)
    if not _number(max_gap_s) or max_gap_s <= 0:
        raise ValueError("Strike form tracking gap must be positive")
    if not _number(event.get("timestamp_s")):
        raise ValueError("Strike form impact time must be finite")
    result = _base_assessment(event, template)
    hand, impact = event["hand"], event["timestamp_s"]
    if hand not in _HANDS or not _active_bird(event):
        result.update(reason="ineligible_hit", hit_points=None, total_points=event.get("points"))
        return result

    calibration = (calibrations or {}).get(hand, {})
    scale = calibration.get("reach_m", .50)
    frames = _history(rows, event, max_gap_s)
    readings = [_arm_sample(row, hand, calibration) for row in frames]
    samples = [sample for sample, _, _ in readings]
    motion = [point for _, point, _ in readings]
    _suppress_depth_jumps(samples, motion, scale, max_gap_s)
    window = [sample for sample in samples if sample["timestamp_s"] >= impact - _LOOKBACK_S]
    result.update(samples=window,
                  quality_rejections=dict(Counter(issue for sample in window for issue in sample["issues"])))
    if not window:
        result["reason"] = "no_preimpact_observations"
        return result
    angular_intervals = (b["timestamp_s"] - a["timestamp_s"] for a, b in zip(window, window[1:])
                         if a["elbow_angle_deg"] is not None and b["elbow_angle_deg"] is not None)
    result["joint_coverage"] = sum(dt for dt in angular_intervals if 0 < dt <= max_gap_s) / _LOOKBACK_S
    contact = _point(result["contact_position_m"])
    target = next((basis @ (contact - sample["shoulder_m"])
                   for (sample, _, basis), point in zip(reversed(readings), reversed(motion))
                   if point is not None), None) if contact is not None else None
    allowed_template = template and template["evidence"] != "unvalidated"
    start = _onset(samples, motion, target, impact, scale, max_gap_s) if target is not None else None
    if start is None:
        last = next((sample["timestamp_s"] for sample, point in zip(reversed(samples), reversed(motion))
                     if point is not None and sample["elbow_angle_deg"] is not None
                     and sample["elbow_height_m"] is not None), None)
        result.update(last_observation_s=last, terminal_age_s=None if last is None else impact - last)
        if contact is None:
            result["reason"] = "missing_contact_position"
        elif result["quality_rejections"].get("body_up_unavailable") == len(window):
            result["reason"] = "body_up_unavailable"
        elif result["quality_rejections"].get("body_basis_unavailable") == len(window):
            result["reason"] = "body_basis_unavailable"
        elif last is None:
            result["reason"] = "insufficient_arm_observations"
        elif impact - last > _MAX_TERMINAL_AGE_S:
            result["reason"] = "stale_terminal_observation"
        else:
            result["reason"] = "onset_unconfirmed"
        return result
    phases, coverage, reason, last = _phase_data(samples, motion, start, target, impact, scale, max_gap_s)
    result.update(onset_s=samples[start]["timestamp_s"], last_observation_s=last,
                  terminal_age_s=None if last is None else impact - last, coverage=coverage,
                  reason=reason, phase_samples=phases)
    if include_geometry and reason is None and calibration:
        result["target_height_ratio"] = float(target[1] / calibration["upper_arm_m"])
        result["target_distance_ratio"] = float(np.linalg.norm(target) / scale)
    if not allowed_template:
        if reason is None:
            result.update(status="descriptive", reason="no_validated_template")
        return result
    if reason is not None:
        return result
    if not calibration:
        result.update(status="descriptive", reason="missing_calibration")
        return result
    height = target[1] / calibration["upper_arm_m"]
    distance = np.linalg.norm(target) / scale
    height_range, distance_range = template["target_height_range"], template["target_distance_range"]
    if not (height_range[0] <= height <= height_range[1] and distance_range[0] <= distance <= distance_range[1]):
        result["reason"] = "target_outside_template"
        return result

    score, subscores = _score(phases, template, calibration)
    if template["evidence"] == "validated":
        bonus = bisect_right((40, 55, 70, 80, 90), score)
        result.update(status="scored", bonus_points=bonus, total_points=10 + bonus)
    else:
        result["status"] = "reference_similarity"
    result.update(score=score, subscores=subscores)
    return result


def score_game_hit(rows, event, *, template=None, calibrations=None, max_gap_s=.12):
    """Give a confirmed hit a game-specific 0–100 grade, independent of round points."""
    calibrated = None
    if template is not None:
        calibrated = assess_hit(rows, event, template=template, calibrations=calibrations, max_gap_s=max_gap_s)
        if calibrated["score"] is not None:
            return {**calibrated, "score_basis": "template"}

    result = calibrated or _base_assessment(event, None)
    hand, impact = event["hand"], event["timestamp_s"]
    frames = [row for row in _history(rows, event, max_gap_s) if row["timestamp_s"] >= impact - .36]
    path = []
    for row in frames:
        center = _point(row["round"]["interaction_centers"].get(hand))
        evidence = _observed(row["observed"].get(hand))
        if center is None or evidence is None or np.linalg.norm(center - evidence) > .002:
            path.clear()
            continue
        if path and np.linalg.norm(center - path[-1][1]) > 6. * (row["timestamp_s"] - path[-1][0]):
            path.clear()
        path.append((row["timestamp_s"], center))

    subscores = {}
    contact = _point(event.get("contact_position_m"))
    if len(path) >= 3 and impact - path[-1][0] <= max_gap_s:
        start, end = path[0][1], path[-1][1]
        travel = np.linalg.norm(end - start)
        length = sum(np.linalg.norm(b - a) for (_, a), (_, b) in zip(path, path[1:]))
        if travel >= .025:
            aim = _unit(contact - start) if contact is not None else None
            alignment = 1. if aim is None else np.clip(np.dot((end - start) / travel, aim), 0., 1.)
            subscores["fist_trajectory"] = float(100. * (.65 * min(1., travel / length) + .35 * alignment))

    samples = [_arm_sample(row, hand, {})[0] for row in frames]
    angles = [sample["elbow_angle_deg"] for sample in samples if sample["elbow_angle_deg"] is not None]
    if len(angles) >= 3 and samples and samples[-1]["elbow_angle_deg"] is not None:
        subscores["elbow_angle"] = float(100. * np.clip((angles[-1] - min(angles)) / 35., 0., 1.))
    weights = {"fist_trajectory": .75, "elbow_angle": .25}
    bonus = sum(value * weights[name] for name, value in subscores.items())
    weighted = 0. if not subscores else bonus / sum(weights[name] for name in subscores)
    basis = "trajectory" if "fist_trajectory" in subscores else "elbow" if subscores else "contact"
    result.update(status="game_scored", reason=None, score=60. + .4 * weighted, score_basis=basis,
                  subscores=subscores, samples=samples if calibrated is None else calibrated["samples"])
    return result


def _events(row):
    detail = row.get("round", {})
    recorded_assessment = (detail.get("strike_form") or {}).get("assessment")
    for event in row.get("events", ()):
        scored = (recorded_assessment
                  and recorded_assessment.get("frame_id") == row["frame_id"]
                  and recorded_assessment.get("target_id") == event["target_id"]
                  and recorded_assessment.get("hand") == event["hand"])
        yield {
            "round": detail.get("round"), "frame_id": row["frame_id"], "kind": detail.get("event_kind"),
            "incoming": detail.get("incoming_balls", False), "contact_position_m": detail.get("contact_position"),
            "active": bool(scored) or event.get("points") == 15,
            **event,
        }


def analyze_strike_frames(rows, *, template=None, calibrations=None, max_gap_s=.12, include_geometry=False,
                          game_scores=False):
    """Evaluate each unique active virtual bird hit in a raw intercept log."""
    validate_template_profile(template, calibrations)
    if not _number(max_gap_s) or max_gap_s <= 0:
        raise ValueError("Strike form tracking gap must be positive")
    history, results, seen = deque(), [], set()
    for row in rows:
        stamp = row["timestamp_s"]
        while history and history[0]["timestamp_s"] < stamp - _BUFFER_S - max_gap_s:
            history.popleft()
        for event in _events(row):
            eligible = (event["kind"] == "hit" and event["active"] is True) if game_scores else _active_bird(event)
            if not eligible or _event_key(event) in seen:
                continue
            seen.add(_event_key(event))
            if game_scores:
                stored = (row["round"].get("strike_form") or {}).get("assessment")
                if (stored and stored.get("frame_id") == event["frame_id"]
                        and stored.get("target_id") == event["target_id"] and stored.get("hand") == event["hand"]
                        and _number(stored.get("score"))):
                    results.append(stored)
                else:
                    results.append(score_game_hit(history, event, template=template, calibrations=calibrations,
                                                  max_gap_s=max_gap_s))
            else:
                results.append(assess_hit(history, event, template=template, calibrations=calibrations,
                                          max_gap_s=max_gap_s, include_geometry=include_geometry))
        history.append(row)

    scores = [result["score"] for result in results if result["score"] is not None]
    summary = {
        "active_hits": len(results), "scored_hits": len(scores),
        "recorded_points": sum(result["recorded_points"] for result in results),
        "mean_score": sum(scores) / len(scores) if scores else None,
        "bonus_points": sum(result["bonus_points"] or 0 for result in results),
        "reasons_by_hand": {
            hand: dict(Counter(result["reason"] for result in results if result["hand"] == hand and result["reason"]))
            for hand in sorted(_HANDS)
        },
    }
    return {"version": FORM_VERSION, "summary": summary, "assessments": results}


def analyze_strike_log(path, *, template=None, calibrations=None, allow_incomplete_tail=False, include_geometry=False,
                       game_scores=False):
    """Read the camera's original joint evidence and logged collision times."""
    with closing(read_log(path, allow_incomplete_tail=allow_incomplete_tail)) as rows:
        config = next(rows).get("config", {})
        profile = config.get("intercept_form_profile")
        if profile is not None and template is None and calibrations is None:
            template, calibrations = profile["template"], profile["calibrations"]
        return analyze_strike_frames(rows, template=template, calibrations=calibrations,
                                     max_gap_s=config.get("max_track_gap_s", .12), include_geometry=include_geometry,
                                     game_scores=game_scores)
