"""Per-hand display cues driven by current, accepted metric depth."""

from collections import deque
from dataclasses import dataclass, field
from math import inf


_ENTRY_MARGIN_M = .08
_EXIT_MARGIN_M = .11
_APPROACH_LOOKAHEAD_S = .12
_BELOW_HOLD_S = .25
_UNUSABLE_CONTEXT = {"out_of_frame", "wrist_identity_ambiguous", "above_depth_range", "outside_person"}


@dataclass
class _History:
    depths: deque = field(default_factory=lambda: deque(maxlen=3))
    below_at: float = -inf
    near: bool = False


class WristDepthGuide:
    def __init__(self, config):
        self.config = config
        self.reset()

    def reset(self):
        self.hands = {side: _History() for side in ("left", "right")}

    def update(self, raw, validated):
        warnings = {}
        for side, history in self.hands.items():
            name = f"{side}_wrist"
            warning = self._reading(history, raw.joints.get(name), validated.joints.get(name), raw.timestamp_s)
            if warning is not None:
                warnings[side] = warning
        return warnings

    def _reading(self, history, raw, checked, t):
        reason = checked.invalid_reason if checked is not None else None
        if reason in _UNUSABLE_CONTEXT:
            history.below_at = -inf
        if reason == "below_depth_range":
            history.below_at = t
        if (raw is None or not raw.is_observed or checked is None or not checked.is_observed
                or raw.confidence < self.config.confidence_threshold or raw.depth_quality < .55):
            history.depths.clear()
            history.near = False
            return "below_depth_range" if t - history.below_at <= _BELOW_HOLD_S else None

        depth = float(raw.position[2])
        if not self.config.min_depth_m <= depth <= self.config.max_depth_m:
            history.depths.clear()
            history.near = False
            history.below_at = t if depth < self.config.min_depth_m else -inf
            return "below_depth_range" if history.below_at == t else None

        clearance = depth - self.config.min_depth_m
        history.below_at = -inf
        history.depths.append((t, clearance))
        threshold = _EXIT_MARGIN_M if history.near else _ENTRY_MARGIN_M
        if len(history.depths) == 3:
            (start, old), (_, middle), _ = history.depths
            # Require two consistent steps before showing a motion-based tip.
            if old - middle >= .008 and middle - clearance >= .008 and .025 <= t - start <= .24:
                threshold = max(threshold, min(.18, (old - clearance) * _APPROACH_LOOKAHEAD_S / (t - start)))
        history.near = clearance <= threshold
        return "near_limit" if history.near else None
