"""Summarize paired depth-guide sessions from validated intercept logs."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median
import sys

import numpy as np

from .intercept import GuideStudy
from .intercept_review import compare_log
from .motion_challenge import file_sha256, write_json_exclusive


DIRECTION_THRESHOLD_M = .03


def first_direction(rows, home, max_gap):
    if not rows:
        return None, "not_presented"
    position = rows[0]["wrist"]
    if position is None:
        return None, "tracking_gap"
    if (abs(position[2] - home[2]) > GuideStudy.HOME_TOLERANCE_M
            or np.linalg.norm(np.asarray(position[:2]) - home[:2]) > GuideStudy.HOME_LATERAL_M):
        return None, "started_away_from_home"
    for previous, current in zip(rows, rows[1:]):
        dt = current["timestamp_s"] - previous["timestamp_s"]
        if current["wrist"] is None or current["frame_id"] != previous["frame_id"] + 1 or not 0 < dt <= max_gap:
            return None, "tracking_gap"
        delta = current["wrist"][2] - position[2]
        if abs(delta) >= DIRECTION_THRESHOLD_M:
            return "extend" if delta < 0 else "retract", None
    return None, "no_resolved_motion"


def _conditions(trials):
    summaries = {}
    for condition in ("off", "on"):
        rows = [row for row in trials if row["condition"] == condition]
        times = [row["completion_s"] for row in rows if row["completion_s"] is not None]
        successes = sum(row["outcome"] == "hit" for row in rows)
        timeouts = sum(row["outcome"] == "timeout" for row in rows)
        observed = sum(row["first_direction"] is not None for row in rows)
        correct = sum(row["first_direction"] == row["expected_direction"] for row in rows)
        summaries[condition] = {
            "sequence": rows[0]["sequence"], "assigned": len(rows), "successes": successes,
            "timeouts": timeouts, "unfinished": len(rows) - successes - timeouts,
            "completion_fraction": successes / len(rows) if successes + timeouts == len(rows) else None,
            "direction_observed": observed, "direction_correct": correct,
            "direction_fraction": correct / observed if observed else None,
            "successful_time_samples": len(times), "median_success_s": median(times) if times else None,
        }
    return summaries


def _review_session(path, report):
    study = GuideStudy(report["guide_study"])
    if len(report["study_rounds"]) != 1:
        raise ValueError("Use one round per study log and preserve each repeat in its own file")
    finished = next(iter(report["study_rounds"].values()))
    traces = defaultdict(list)
    for sample in report["trace"]:
        if not sample["interpolated"]:
            traces[sample["target_id"]].append(sample)
    events = {row["target_id"]: row for row in report["events"]}
    missed = {row["target_id"] for row in report["misses"]}

    trials = []
    for target_id in range(1, study.TRIAL_COUNT + 1):
        trial = study.trial(target_id)
        samples, event = traces[target_id], events.get(target_id)
        completion_s = None
        if event is not None and samples and event["timestamp_s"] >= samples[0]["timestamp_s"]:
            completion_s = event["timestamp_s"] - samples[0]["timestamp_s"]
        direction_samples = [row for row in samples if event is None or row["frame_id"] <= event["frame_id"]]
        home = samples[0]["home_m"] if samples else None
        direction, reason = first_direction(direction_samples, home, report["max_track_gap_s"])
        interruptions = sorted({row["status"] for row in direction_samples if row["status"] != "RUNNING"})
        trials.append({**trial, "outcome": "hit" if event else "timeout" if target_id in missed else "unfinished",
                       "expected_direction": "extend" if trial["layer"] == "far" else "retract",
                       "first_direction": direction, "direction_unavailable_reason": reason,
                       "first_frame_id": samples[0]["frame_id"] if samples else None,
                       "home_m": home, "initial_wrist_m": samples[0]["wrist"] if samples else None,
                       "target_m": samples[0]["bird"] if samples else None, "interruptions": interruptions,
                       "hit_timestamp_s": event["timestamp_s"] if event else None, "completion_s": completion_s})
    return {"participant": study.participant, "source": report["source"], "finished": finished,
            "input": str(Path(path).resolve()), "input_sha256": file_sha256(path),
            "trials": trials, "conditions": _conditions(trials)}


def review_guide_study(paths):
    sessions = {}
    sources = set()
    for path in paths:
        report = compare_log(path)
        if "guide_study" not in report:
            raise ValueError(f"Expected a guide-study log: {path}")
        participant = report["guide_study"]
        if participant in sessions:
            raise ValueError(f"Participant {participant} has multiple logs")
        sources.add(report["source"].get("evidence", "unverified"))
        sessions[participant] = _review_session(path, report)
    if len(sources) != 1:
        raise ValueError("Review one evidence source class at a time")
    return {"evidence": sources.pop(), "participants": [sessions[key] for key in sorted(sessions)],
            "direction_threshold_m": DIRECTION_THRESHOLD_M,
            "time_basis": "first sampled target frame to scoring event; input clock, seconds"}


def draw_pairs(report, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = (("direction_fraction", "Correct first direction"),
               ("completion_fraction", "Targets hit / assigned"),
               ("median_success_s", "Median successful time (s)"))
    figure, axes = plt.subplots(1, 3, figsize=(10.2, 3.65), layout="constrained")
    complete = [session for session in report["participants"] if session["finished"]]
    figure.suptitle(f"Depth guide · {report['evidence']} · {len(complete)}/{len(report['participants'])} complete sessions")
    for axis, (key, label) in zip(axes, metrics):
        count = 0
        for session in complete:
            values = [session["conditions"][condition][key] for condition in ("off", "on")]
            if None not in values:
                axis.plot((0, 1), values, "o-", alpha=.65, label=f"P{session['participant']:02d}")
                count += 1
        axis.set(title=f"{label}\n{count} paired sessions", xlim=(-.2, 1.2),
                 xticks=(0, 1), xticklabels=("Guide off", "Guide on"))
        if key == "median_success_s":
            axis.set_ylim(0., max(GuideStudy.TARGET_S, axis.get_ylim()[1]))
        else:
            axis.set_ylim(-.04, 1.04)
        axis.grid(axis="y", alpha=.25)
    if len(complete) <= 8 and axes[-1].lines:
        axes[-1].legend(fontsize=8, loc="best")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as output:
            figure.savefig(output, format="png", dpi=160)
    finally:
        plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--paired-plot", type=Path)
    args = parser.parse_args(argv)
    try:
        report = review_guide_study(args.logs)
        if args.paired_plot:
            draw_pairs(report, args.paired_plot)
        write_json_exclusive(args.output, report)
    except (OSError, KeyError, TypeError, ValueError, ImportError) as exc:
        print(f"Guide study: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
