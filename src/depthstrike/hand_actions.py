"""Compare wrist observability within independently labelled capture intervals."""
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .intercept_preflight import summarize_continuity

HANDS = ("left", "right")
HIDDEN = ("occluded", "out_of_frame", "out_of_range")
VISIBILITY_CHOICES = (*HIDDEN, "visible", "unknown")
PAIRS = (("every-frame", "pose-only"), ("on-demand", "pose-only"), ("on-demand", "every-frame"),
         ("fist-centers", "pose-only"), ("fist-centers", "on-demand"))
TARGET_VISIBLE_FRACTION = .90
TARGET_LONG_GAPS_PER_MIN = 2.
SHORT_OCCLUSION_S = .60
TARGET_RECOVERY_S = .25


@dataclass(frozen=True)
class ActionWindow:
    name: str
    first: int
    last: int
    visibility: dict[str, str]


def parse_action_labels(data):
    if not isinstance(data, list) or not data:
        raise ValueError("Action labels must be a nonempty JSON array")
    windows = []
    names = set()
    for entry in data:
        if not isinstance(entry, dict) or not isinstance(entry.get("action"), str) or not entry["action"].strip():
            raise ValueError("Every action label must have a nonempty action name")
        name = entry["action"].strip()
        if name in names:
            raise ValueError(f"Duplicate action name: {name}")
        names.add(name)
        first, last = entry.get("first_frame"), entry.get("last_frame")
        if type(first) is not int or type(last) is not int or not 0 <= first <= last:
            raise ValueError(f"Invalid frame bounds for action {name}")
        visibility = {hand: entry.get(hand) for hand in HANDS}
        if any(value not in VISIBILITY_CHOICES for value in visibility.values()):
            raise ValueError(f"Both hands require a valid visibility label for action {name}")
        windows.append(ActionWindow(name, first, last, visibility))
    windows.sort(key=lambda window: window.first)
    if any(next_window.first <= window.last for window, next_window in zip(windows, windows[1:])):
        raise ValueError("Action label windows must not overlap")
    return windows


def slice_action_windows(timeline, windows):
    indices = {frame_id: index for index, (frame_id, _) in enumerate(timeline)}
    slices = []
    for window in windows:
        if window.first not in indices or window.last not in indices:
            raise ValueError(f"Action {window.name} has an endpoint outside the matched input")
        slices.append((window, indices[window.first], indices[window.last] + 1))
    return slices


def paired_changes(observations, frames=None):
    if frames is not None:
        observations = {mode: {hand: available & frames for hand, available in hands.items()}
                        for mode, hands in observations.items()}
    return {f"{mode}_vs_{baseline}": {
        hand: {"gained": len(observations[mode][hand] - observations[baseline][hand]),
               "lost": len(observations[baseline][hand] - observations[mode][hand])}
        for hand in HANDS} for mode, baseline in PAIRS if mode in observations and baseline in observations}


def _spans(timeline, slices, hand):
    spans = []
    for window, begin, end in slices:
        visibility = window.visibility[hand]
        contiguous = bool(spans and timeline[spans[-1][1]-1][0] + 1 == window.first)
        if contiguous and spans[-1][2] == visibility:
            spans[-1] = spans[-1][0], end, visibility
        else:
            spans.append((begin, end, visibility))
    return spans


def _hand_summary(timeline, spans, observed, period, max_gap):
    visible_frames = measured = long_disconnects = capture_gaps = 0
    visible_s = longest = 0.
    unexpected = Counter()
    reentries = []
    prior = None
    for begin, end, visibility in spans:
        segment = timeline[begin:end]
        duration = segment[-1][1] - segment[0][1] + period
        samples = [(frame_id, stamp, frame_id in observed) for frame_id, stamp in segment]
        available = sum(value for _, _, value in samples)
        if visibility == "visible":
            visible_frames += len(samples)
            measured += available
            visible_s += duration
            continuity = summarize_continuity(samples, max_track_gap_s=max_gap, nominal_period_s=period)
            long_disconnects += continuity["long_disconnects"]
            capture_gaps += continuity["capture_gap_intervals"]
            longest = max(longest, continuity["longest_disconnect_s"])
            start = segment[0][1]
            if (prior is not None and prior[0] == begin and prior[1] in HIDDEN
                    and timeline[begin-1][0] + 1 == segment[0][0] and start-timeline[begin-1][1] <= max_gap):
                delay = next((stamp-start for _, stamp, valid in samples if valid), None)
                reentries.append({"condition": prior[1], "prior_lost_s": prior[2], "first_frame": segment[0][0],
                                  "observed_window_s": duration, "last_checked_delay_s": segment[-1][1]-start,
                                  "delay_s": delay})
        elif visibility in HIDDEN and available:
            unexpected[visibility] += available
        prior = (end, visibility, duration)
    short_events = [event for event in reentries if event["condition"] == "occluded"
                    and event["prior_lost_s"] <= SHORT_OCCLUSION_S + 1e-9]
    completed = [event["delay_s"] for event in short_events if event["delay_s"] is not None]
    censored = [event for event in short_events if event["delay_s"] is None]
    p95 = float(np.quantile(completed, .95)) if completed else None
    recovery_target = None
    if (p95 is not None and p95 > TARGET_RECOVERY_S + 1e-9
            or any(event["last_checked_delay_s"] >= TARGET_RECOVERY_S - 1e-9 for event in censored)):
        recovery_target = False
    elif p95 is not None and not censored:
        recovery_target = True
    fraction = measured/visible_frames if visible_frames else None
    rate = 60*long_disconnects/visible_s if visible_s else None
    return {"visible_frames": visible_frames, "visible_measured_frames": measured, "visible_metric_fraction": fraction,
            "visible_seconds": visible_s, "capture_gap_intervals_in_visible": capture_gaps,
            "long_disconnects": long_disconnects, "long_disconnects_per_minute": rate, "longest_disconnect_s": longest,
            "unexpected_measured_frames": dict(unexpected), "reentries": reentries,
            "short_occlusion_events": len(short_events), "short_occlusion_censored_events": len(censored),
            "short_occlusion_recovery_p95_s": p95,
            "threshold_checks": {
                "visible_metric_fraction": fraction >= TARGET_VISIBLE_FRACTION if fraction is not None else None,
                "long_disconnects_per_minute": rate <= TARGET_LONG_GAPS_PER_MIN if rate is not None else None,
                "short_occlusion_recovery": recovery_target,
            }}


def summarize_actions(timeline, slices, observations, *, max_track_gap_s):
    intervals = [b[1]-a[1] for a, b in zip(timeline, timeline[1:])
                 if b[0] == a[0] + 1 and 0 < b[1]-a[1] <= max_track_gap_s]
    period = float(np.median(intervals)) if intervals else 0.
    windows = []
    for window, begin, end in slices:
        frames = {frame_id for frame_id, _ in timeline[begin:end]}
        counts = {mode: {hand: len(hands[hand] & frames) for hand in HANDS} for mode, hands in observations.items()}
        windows.append({"action": window.name, "first_frame": window.first, "last_frame": window.last,
                        "visibility": window.visibility, "delivered_frames": len(frames),
                        "measured_frames": counts, "changes": paired_changes(observations, frames)})
    spans = {hand: _spans(timeline, slices, hand) for hand in HANDS}
    return {
        "scope": "Same input frames with independent visibility labels. Tests observability, not identity or spatial accuracy.",
        "nominal_frame_period_s": period or None,
        "labelled_frames": sum(window["delivered_frames"] for window in windows),
        "windows": windows,
        "thresholds": {"visible_metric_fraction_min": TARGET_VISIBLE_FRACTION,
                       "long_disconnects_per_minute_max": TARGET_LONG_GAPS_PER_MIN,
                       "short_occlusion_duration_s_max": SHORT_OCCLUSION_S,
                       "short_occlusion_recovery_p95_s_max": TARGET_RECOVERY_S},
        "modes": {mode: {hand: _hand_summary(timeline, spans[hand], hands[hand], period, max_track_gap_s)
                         for hand in HANDS} for mode, hands in observations.items()},
    }
