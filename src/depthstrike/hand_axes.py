"""Visual hand orientation in camera axes, independent of metric hit testing."""

import numpy as np

from .types import vector3


def decode_hand_axes(payload):
    if payload is None:
        return {}
    if not isinstance(payload, dict):
        raise ValueError("Hand axes must be keyed by hand")
    result = {}
    for hand, pair in payload.items():
        if hand not in ("left", "right") or not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError("Invalid recorded hand axes")
        result[hand] = tuple(vector3(axis) for axis in pair)
    return result


def encode_hand_axes(axes):
    return {hand: [axis.tolist() for axis in pair] for hand, pair in decode_hand_axes(axes).items()}


def palm_axes(wrist, index, pinky, side):
    wrist, index, pinky = np.asarray((wrist, index, pinky), dtype=float)
    forward = (index + pinky) * .5 - wrist
    across = index - pinky
    length = np.linalg.norm(forward)
    width = np.linalg.norm(across)
    if not (.022 <= length <= .21 and .020 <= width <= .18):
        return None
    dorsal = np.cross(index - wrist, pinky - wrist)
    area = np.linalg.norm(dorsal)
    if area < .25 * length * width:
        return None
    return forward / length, dorsal * (-1. if side == "left" else 1.) / area
