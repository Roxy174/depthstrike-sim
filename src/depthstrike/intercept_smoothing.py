"""Measure wrist filter jitter and motion timing on the same recorded inputs."""
import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import sys

import numpy as np

from .config import AppConfig
from .intercept import GuideStudy, InterceptRound
from .intercept_log import TRACK_BREAK_ACTIONS, logged_frame, read_log, replay_frame
from .motion_challenge import file_sha256, write_json_exclusive


MODES = ("unfiltered", "configured")


def _finite_number(value):
    return type(value) in (float, int) and math.isfinite(value)


def _validate_windows(windows):
    if not isinstance(windows, list) or not windows:
        raise ValueError("Windows must be a nonempty JSON array")
    names = set()
    for window in windows:
        name, hand, kind = (window[key] for key in ("name", "hand", "kind"))
        start, end = window["start_s"], window["end_s"]
        if (not isinstance(name, str) or not name.strip() or name in names or hand not in ("left", "right")
                or kind not in ("stationary", "motion") or not _finite_number(start) or not _finite_number(end)
                or not 0 <= start < end):
            raise ValueError("Each window requires a unique name, wrist side, kind and increasing times")
        if kind == "motion":
            plane = window.get("plane_m")
            if not _finite_number(plane) or plane <= 0 or window.get("direction") not in ("extend", "retract"):
                raise ValueError("Motion windows require a positive plane_m and an extend or retract direction")
        names.add(name)


def _position(joint):
    return joint.position.tolist() if joint is not None and joint.is_observed else None


def _static_metrics(samples):
    if len(samples) < 3:
        return {"xyz_p95_p05_m": None, "radial_p95_m": None}
    xyz = np.asarray(samples)
    center = np.median(xyz, axis=0)
    return {"xyz_p95_p05_m": (np.quantile(xyz, .95, axis=0) - np.quantile(xyz, .05, axis=0)).tolist(),
            "radial_p95_m": float(np.quantile(np.linalg.norm(xyz - center, axis=1), .95))}


def _crossing(signed_plane_distances, times, breaks, has_start):
    if not len(times) or not has_start or signed_plane_distances[0] is None:
        return None, "observation_gap"
    if signed_plane_distances[0] >= 0:
        return None, "starts_at_or_beyond_plane"
    for index in range(1, len(times)):
        previous, distance = signed_plane_distances[index-1:index+1]
        if distance is None or breaks[index]:
            return None, "observation_gap"
        if distance >= 0:
            fraction = -previous / (distance - previous)
            return times[index-1] + fraction * (times[index] - times[index-1]), None
    return None, "no_crossing"


def _motion_metrics(trace, mode, window, max_gap):
    direction = -1 if window["direction"] == "extend" else 1
    times = [row["timestamp_s"] for row in trace]
    depth = [None if row[f"{mode}_m"] is None else row[f"{mode}_m"][2] for row in trace]
    distance = [None if z is None else direction * (z - window["plane_m"]) for z in depth]
    breaks = [row["break_before"] for row in trace]
    has_start = bool(times) and times[0] - window["start_s"] <= max_gap
    has_end = bool(times) and window["end_s"] - times[-1] <= max_gap
    crossing, reason = _crossing(distance, times, breaks, has_start)
    if reason == "no_crossing" and not has_end:
        reason = "observation_gap"
    peak_time = peak_depth = None
    peak_reason = "observation_gap"
    if len(trace) >= 3 and has_start and has_end and None not in distance and not any(breaks[1:]):
        peak = int(np.argmax(distance))
        peak_reason = "peak_outside_or_unbracketed"
        if 0 < peak < len(depth) - 1 and distance[-1] < distance[peak]:
            peak_time, peak_depth, peak_reason = times[peak], depth[peak], None
    return {"crossing_s": crossing, "crossing_reason": reason,
            "peak_s": peak_time, "peak_depth_m": peak_depth, "peak_reason": peak_reason}


def compare_smoothing(path, windows):
    _validate_windows(windows)
    stream = iter(read_log(path))
    header = next(stream)
    config = AppConfig(**header["config"])
    study = GuideStudy(header["guide_study"]) if "guide_study" in header else None
    configurations = {"unfiltered": replace(config, filter_mode="exponential", smoothing_tau_s=0.),
                      "configured": config}
    simulations = {name: InterceptRound(cfg, study=study) for name, cfg in configurations.items()}
    traces = [[] for _ in windows]
    frame_count = 0
    previous = None
    for row in stream:
        frame, intrinsics, landmarks = logged_frame(row)
        actions = row["actions"]
        states = {name: replay_frame(sim, actions, frame, intrinsics, landmarks) for name, sim in simulations.items()}
        stamp = frame.timestamp_s
        broken = (previous is None or frame.frame_id != previous.frame_id + 1
                  or not 0 < stamp - previous.timestamp_s <= config.max_track_gap_s
                  or not TRACK_BREAK_ACTIONS.isdisjoint(actions))
        for window, trace in zip(windows, traces):
            if window["start_s"] <= stamp <= window["end_s"]:
                joint = f"{window['hand']}_wrist"
                prediction = states["configured"].display_joints.get(joint)
                trace.append({"frame_id": frame.frame_id, "timestamp_s": stamp, "break_before": broken,
                              "input_m": _position(frame.joints.get(joint)),
                              **{f"{name}_m": _position(state.skeleton.joints.get(joint))
                                 for name, state in states.items()},
                              "display_prediction_m": prediction.position.tolist() if prediction is not None else None})
        frame_count += 1
        previous = frame
    if not frame_count:
        raise ValueError("No recorded frames")

    results = []
    for window, trace in zip(windows, traces):
        paired = [row for row in trace if all(row[f"{name}_m"] is not None for name in MODES)]
        result = {"window": window, "trace": trace, "frames": len(trace), "paired_frames": len(paired),
                  "observed_by_mode": {mode: sum(row[f"{mode}_m"] is not None for row in trace) for mode in MODES}}
        if window["kind"] == "stationary":
            result["stationary"] = {mode: _static_metrics([row[f"{mode}_m"] for row in paired]) for mode in MODES}
        else:
            motion = {mode: _motion_metrics(trace, mode, window, config.max_track_gap_s) for mode in MODES}
            for field in ("crossing", "peak"):
                before, after = [motion[mode][f"{field}_s"] for mode in MODES]
                motion[f"{field}_shift_s"] = after - before if before is not None and after is not None else None
            result["motion"] = motion
        results.append(result)
    filter_fields = ("filter_mode", "smoothing_tau_s", "one_euro_min_cutoff", "one_euro_beta", "max_track_gap_s")
    return {"source": header["source"], "input_clock": header.get("source_clock", "input"),
            "input_sha256": file_sha256(path), "frames_replayed": frame_count,
            "configurations": {name: {key: getattr(cfg, key) for key in filter_fields}
                               for name, cfg in configurations.items()},
            "scope": "paired tracker replay; plane entry and sampled peak times on the recorded input clock",
            "windows": results}


def draw_smoothing(report, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    selected = {}
    for result in report["windows"]:
        if result["frames"]:
            selected.setdefault(result["window"]["kind"], result)
    if not selected:
        raise ValueError("No labelled samples to plot")
    figure, panels = plt.subplots(1, len(selected), figsize=(5.7 * len(selected), 4.8), squeeze=False,
                                 layout="constrained")
    evidence = report["source"].get("evidence", "unverified")
    figure.suptitle(f"Wrist filter comparison · {evidence} · input clock")
    for axis, result in zip(panels[0], selected.values()):
        trace, window = result["trace"], result["window"]
        for field, label, color in (("unfiltered_m", "Gated, no smoothing", "#af6336"),
                                    ("configured_m", "Configured filter", "#1b6c86")):
            times, depth = [], []
            for row in trace:
                time = row["timestamp_s"]
                if row["break_before"]:
                    times.append(time)
                    depth.append(np.nan)
                point = row[field]
                times.append(time)
                depth.append(point[2] if point is not None else np.nan)
            axis.plot(times, depth, ".-", color=color, label=label)
        predictions = [(row["timestamp_s"], row["display_prediction_m"][2]) for row in trace
                       if row["display_prediction_m"] is not None]
        if predictions:
            axis.scatter(*zip(*predictions), color="#7b7e8c", marker="x", label="Display prediction")
        if window["kind"] == "motion":
            axis.axhline(window["plane_m"], color="#7b7e8c", linestyle="--", label="Fixed test plane")
        axis.set(title=f"{window['name']} · {window['hand']} wrist", xlabel="Input time (s)", ylabel="Depth Z (m)")
        axis.grid(alpha=.25)
        axis.legend(fontsize=8)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            figure.savefig(stream, format="png", dpi=160)
    finally:
        plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("windows", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image", type=Path)
    args = parser.parse_args(argv)
    try:
        outputs = [path for path in (args.output, args.image) if path is not None]
        if len({path.resolve() for path in outputs}) != len(outputs) or any(path.exists() for path in outputs):
            raise ValueError("Choose distinct, new output paths")
        report = compare_smoothing(args.log, json.loads(args.windows.read_text(encoding="utf-8-sig")))
        if args.image is not None:
            draw_smoothing(report, args.image)
        write_json_exclusive(args.output, report)
    except (OSError, StopIteration, ValueError, TypeError, KeyError, ImportError) as exc:
        print(f"Wrist smoothing review: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
