"""Non-scoring reference points for inspecting independent wrist control."""
import numpy as np

from .hand import usable


PRACTICE_RADIUS_M = .065


def reference_markers(config, shoulder_depth=1.25):
    span = config.max_depth_m - config.min_depth_m
    margin = min(.025, .1 * span)
    lower, upper = config.min_depth_m + margin, config.max_depth_m - margin
    near = float(np.clip(shoulder_depth - .10, lower, upper))
    far = max(lower, near - .20)
    # The capture camera faces the player, so its positive X is the player's left.
    points = [("left", .19, near), ("right", -.19, near), ("near", 0., near)]
    if near - far >= 2 * PRACTICE_RADIUS_M:
        points.append(("far", 0., far))
    return [{"name": name, "position": [angle * depth, .09 * depth, depth]} for name, angle, depth in points]


def wrist_states(wrists, landmarks, markers, confidence_threshold):
    result = {}
    for hand, joint in wrists.items():
        if joint.is_observed:
            closest = min(markers, key=lambda marker: np.linalg.norm(joint.position - marker["position"]))
            distance = np.linalg.norm(joint.position - closest["position"])
            result[hand] = {"state": "measured", "depth_m": float(joint.position[2]),
                            "marker": closest["name"] if distance <= PRACTICE_RADIUS_M else None}
        else:
            point = landmarks.get(f"{hand}_wrist")
            result[hand] = {"state": "rgb_only" if usable(point, confidence_threshold) else "missing",
                            "depth_m": None, "marker": None}
    return result
