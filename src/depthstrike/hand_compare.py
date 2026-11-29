"""Evaluate wrist recovery and fist fusion on one local RGB-D recording."""
import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import sys

from .config import load_config
from .hand import usable
from .hand_actions import HANDS, paired_changes, parse_action_labels, slice_action_windows, summarize_actions
from .intercept import InterceptRound
from .intercept_log import replay_frame
from .intercept_preflight import summarize_continuity
from .metrics import StageMetrics
from .motion_challenge import file_sha256, write_json_exclusive
from .recording import RGBDReplaySource
from .sources import CameraPoseSource
from .types import DepthStrikeError


MODES = ("pose-only", "every-frame", "on-demand")


def _profile(path, config, hand_model, mode, limit):
    config = replace(config, intercept_practice=True)
    simulation = InterceptRound(config)
    timings = StageMetrics()
    timeline = []
    samples = {hand: [] for hand in HANDS}
    image_points = dict.fromkeys(HANDS, 0)
    measure_fist = mode == "fist-centers"
    fist_states = {hand: Counter() for hand in HANDS}
    fist_frames = dict.fromkeys(HANDS, 0)
    fist_without_wrist = dict.fromkeys(HANDS, 0)
    options = {}
    if measure_fist:
        options = {"hand_model": hand_model, "measure_fist_centers": True}
    elif mode != "pose-only":
        options = {"hand_model": hand_model, "hand_schedule": mode}
    with RGBDReplaySource(path) as capture, CameraPoseSource(config, capture=capture, metrics=timings, **options) as source:
        while limit is None or len(timeline) < limit:
            started = timings.clock()
            frame = source.read()
            if frame is None:
                break
            timings.record("sample_read", timings.clock() - started)
            frame_id, stamp = frame.frame_id, frame.timestamp_s
            timeline.append((frame_id, stamp))
            with timings.measure("tracking"):
                state = replay_frame(simulation, source.actions, frame, source.last_rgbd.intrinsics,
                                     source.last_landmarks, host_pair_delta_s=source.last_rgbd.host_pair_delta_s,
                                     wrist_sources=source.last_wrist_sources)
            for hand in HANDS:
                point = source.last_landmarks.get(f"{hand}_wrist")
                image_points[hand] += int(usable(point, config.confidence_threshold))
                wrist_observed = state.fists[hand].is_observed
                samples[hand].append((frame_id, stamp, wrist_observed))
                if measure_fist:
                    fist = frame.joints.get(f"{hand}_fist_center")
                    if fist is not None and fist.is_observed:
                        fist_frames[hand] += 1
                        fist_without_wrist[hand] += int(not wrist_observed)
                    display = (state.arm_display or {}).get(hand, {})
                    fist_states[hand][display.get("fist_center_state", "missing")] += 1
        metadata = source.describe()
        quality = source.quality_summary()
    if not timeline:
        raise ValueError("RGB-D recording has no frames in the requested interval")

    observed = {hand: {frame_id for frame_id, _, available in track if available} for hand, track in samples.items()}
    return tuple(timeline), observed, {
        "source": metadata, "before_motion_filter": quality, "timings": timings.snapshot(),
        "hands": {hand: {"image_wrist_frames": image_points[hand], "metric_wrist_frames": len(observed[hand]),
                          "metric_fraction": len(observed[hand]) / len(timeline),
                          "continuity": summarize_continuity(samples[hand], max_track_gap_s=config.max_track_gap_s),
                          **({"fist_depth_frames": fist_frames[hand],
                              "fist_depth_without_metric_wrist_frames": fist_without_wrist[hand],
                              "fist_display_states": dict(fist_states[hand])} if measure_fist else {})}
                  for hand in HANDS}}


def compare(path, config, hand_model, *, limit=None, action_labels=None, include_fist_centers=False):
    path = Path(path)
    manifest = path / "frames.jsonl"
    fingerprint = file_sha256(manifest)
    if limit is not None and limit <= 0:
        raise ValueError("Frame limit must be positive")
    windows = parse_action_labels(action_labels) if action_labels is not None else None
    reference = action_slices = None
    observations, profiles = {}, {}
    modes = (*MODES, "fist-centers") if include_fist_centers else MODES
    for mode in modes:
        timeline, observations[mode], profiles[mode] = _profile(path, config, hand_model, mode, limit)
        if reference is None:
            reference = timeline
            action_slices = slice_action_windows(reference, windows) if windows is not None else None
        if timeline != reference:
            raise ValueError("Comparison modes did not process the same input frames and timestamps")
    if file_sha256(manifest) != fingerprint:
        raise ValueError("RGB-D recording manifest changed during comparison")

    result = {"scope": "observability on matched RGB-D frames; software timings include replay I/O",
              "manifest_sha256": fingerprint, "frames": len(reference), "first_frame": reference[0][0],
              "last_frame": reference[-1][0], "config": config.to_dict(),
              "modes": profiles, "changes": paired_changes(observations)}
    if action_slices is not None:
        result["action_report"] = summarize_actions(reference, action_slices, observations,
                                                     max_track_gap_s=config.max_track_gap_s)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--hand-model", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/intercept.json"))
    parser.add_argument("--frames", type=int, help="limit all modes to the same initial frame count")
    parser.add_argument("--fist-centers", action="store_true", help="also test the game's offline fist-fusion mode")
    parser.add_argument("--actions", type=Path, help="JSON array of frame bounds and per-hand visibility labels")
    parser.add_argument("--output", type=Path, help="new JSON report file")
    args = parser.parse_args(argv)
    try:
        labels = json.loads(args.actions.read_text(encoding="utf-8-sig")) if args.actions is not None else None
        if args.actions is not None and labels is None:
            raise ValueError("Action labels must be a nonempty JSON array")
        result = compare(args.recording, load_config(args.config), args.hand_model, limit=args.frames,
                         action_labels=labels, include_fist_centers=args.fist_centers)
        if args.output is not None:
            write_json_exclusive(args.output, result)
        else:
            print(json.dumps(result, indent=2, allow_nan=False))
    except (DepthStrikeError, OSError, ValueError) as exc:
        print(f"Hand comparison: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
