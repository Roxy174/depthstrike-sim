"""Guarded readout for the first stationary or movement trial with Astra."""
import argparse
from collections import Counter
import json
import sys

import numpy as np

from .intercept_log import read_log


def summarize_continuity(samples, *, max_track_gap_s, nominal_period_s=None):
    """Estimate missing intervals on the input clock, with explicit window censoring."""
    frame_ids, times, valid = zip(*samples)
    intervals = np.diff(times)
    skipped = np.diff(frame_ids) - 1
    capture_breaks = (skipped > 0) | (intervals > max_track_gap_s)
    ordinary = intervals[~capture_breaks]
    nominal = (float(np.median(ordinary)) if len(ordinary) else 0.) if nominal_period_s is None else nominal_period_s
    ends = []
    recoveries = []
    censored = 0
    start = None
    for i, (stamp, observed) in enumerate(zip(times, valid)):
        if i and capture_breaks[i - 1] and start is None:
            start = min(stamp, times[i - 1] + nominal)
        if not observed:
            if start is None:
                start = stamp
        elif start is not None:
            duration = stamp - start
            if duration > 1e-9:
                ends.append(duration)
                if start == times[0]:
                    censored += 1
                else:
                    recoveries.append(duration)
            start = None
    if start is not None:
        ends.append(times[-1] + nominal - start)
        censored += 1
    long = sum(duration > .15 + 1e-9 for duration in ends)
    duration = times[-1] - times[0] + nominal
    return {"capture_gap_intervals": int(capture_breaks.sum()), "missing_frame_ids": int(skipped.sum()),
            "nominal_frame_period_s": nominal if nominal else None,
            "disconnects": len(ends), "long_disconnects": long, "long_disconnect_threshold_s": .15,
            "long_disconnects_per_minute": 60 * long / duration if duration else None,
            "longest_disconnect_s": max(ends, default=0.), "censored_disconnects": censored,
            "recovery_p95_s": float(np.quantile(recoveries, .95)) if recoveries else None}


def summarize(path, hand, *, first_frame=None, last_frame=None, allow_incomplete_tail=False):
    stream = iter(read_log(path, allow_incomplete_tail=allow_incomplete_tail))
    header = next(stream)
    label = f"{hand}_wrist"
    configuration = header["config"]
    reasons = Counter()
    depth = []
    times = []
    samples = []
    pair_delays = []
    detectors = Counter()
    neutral_hold_completed = None
    for row in stream:
        if first_frame is not None and row["frame_id"] < first_frame:
            continue
        if last_frame is not None and row["frame_id"] > last_frame:
            break
        times.append(row["timestamp_s"])
        calibration_state = (row.get("round") or {}).get("calibration_hands", {}).get(hand)
        if calibration_state is not None:
            neutral_hold_completed = bool(neutral_hold_completed or calibration_state in ("ready", "extend", "retry"))
        pair_delta = row.get("host_pair_delta_s")
        if pair_delta is not None:
            pair_delays.append(pair_delta)
        wrist = row["raw_joints"].get(label) or {}
        landmark = row["landmarks"].get(label)
        position = wrist.get("position")
        detector = ((row.get("wrist_inputs") or {}).get(hand) or {}).get("detector")
        if detector:
            detectors[detector] += 1
        observed = False
        if landmark is None and position is None:
            reasons["rgb_wrist_missing"] += 1
        elif landmark is not None and not (0 <= landmark["u"] < 1 and 0 <= landmark["v"] < 1):
            reasons["rgb_wrist_out_of_frame"] += 1
        elif landmark is not None and landmark["confidence"] < configuration["confidence_threshold"]:
            reasons["rgb_wrist_low_confidence"] += 1
        elif position is None or wrist.get("provenance") == "predicted":
            reasons[wrist.get("invalid_reason") or "depth_unavailable"] += 1
        else:
            reasons["metric_wrist_observed"] += 1
            depth.append(position[2])
            observed = True
        samples.append((row["frame_id"], row["timestamp_s"], observed))
    count = len(times)
    if not count:
        raise ValueError("No frames available for preflight")
    if not np.isfinite(times).all():
        raise ValueError("Non-finite input frame timestamp")
    gaps = np.diff(times)
    nonmonotonic = int(np.sum(gaps <= 0))
    rate = (count - 1) / (times[-1] - times[0]) if len(gaps) and not nonmonotonic else None
    measured_fraction = len(depth) / count
    return {"hand": hand, "source": header["source"], "frames": count,
            "frame_bounds": [samples[0][0], samples[-1][0]], "detectors": dict(detectors),
            "observability": dict(reasons), "measured_frames": len(depth), "measured_fraction": measured_fraction,
            "continuity": summarize_continuity(samples, max_track_gap_s=configuration["max_track_gap_s"]) if not nonmonotonic else None,
            "accepted_frame_rate_hz": rate,
            "observed_wrist_rate_hz": rate * measured_fraction if rate is not None else None,
            "neutral_hold_completed": neutral_hold_completed,
            "depth_m_p05_p50_p95": np.quantile(depth, (.05, .50, .95)).tolist() if depth else None,
            "frame_interval_s_p50": float(np.median(gaps)) if len(gaps) else None,
            "frame_interval_s_p95": float(np.quantile(gaps, .95)) if len(gaps) else None,
            "nonmonotonic_intervals": nonmonotonic,
            "over_tracking_gap": int(np.sum(gaps > configuration["max_track_gap_s"])),
            "accepted_pair_host_delta_s_p95": float(np.quantile(pair_delays, .95)) if pair_delays else None,
            "scope": "observability and host delivery only; does not measure sensor synchronization or accuracy"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log")
    parser.add_argument("--hand", choices=("left", "right", "both"), default="left")
    parser.add_argument("--first-frame", type=int, help="first included input frame")
    parser.add_argument("--last-frame", type=int, help="last included input frame")
    parser.add_argument("--allow-incomplete-tail", action="store_true", help="read a log still being written")
    args = parser.parse_args(argv)
    try:
        options = {"first_frame": args.first_frame, "last_frame": args.last_frame,
                   "allow_incomplete_tail": args.allow_incomplete_tail}
        report = ({hand: summarize(args.log, hand, **options) for hand in ("left", "right")}
                  if args.hand == "both" else summarize(args.log, args.hand, **options))
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0
    except (ValueError, OSError, KeyError, TypeError, StopIteration) as exc:
        print(f"Intercept preflight: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    main()
