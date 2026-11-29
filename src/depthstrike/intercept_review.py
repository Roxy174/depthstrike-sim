"""Deterministic comparisons and visual review of the intercept round."""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from hashlib import file_digest
import json
import math
from operator import itemgetter
import os
from pathlib import Path
import sys

import numpy as np

from .config import AppConfig
from .hand_axes import decode_hand_axes
from .intercept import Cue, GuideStudy, InterceptRound, ReachLayout, contact_fraction, flight_contact_fraction
from .intercept_log import TRACK_BREAK_ACTIONS, logged_frame, read_log, replay_frame, round_snapshot
from .motion_challenge import write_json_exclusive
from .presentation_theme import DANGER, EDGE, GOLD, HIT, IVORY, MUTED, PANEL, PLOT, TARGET, WRIST
from .spatial import project
from .types import DepthStrikeError, Joint3D, SkeletonFrame
from .ui_text import EVIDENCE, HANDS, OUTCOMES, _font_path


DEPTH_PROOF_TARGET_M = .80
DEPTH_PROOF_BAND_M = .05
_DEPTH_PROOF_CONFIG = AppConfig(overlap_depth_m=.01, smoothing_tau_s=0.)
DEPTH_PROJECTION_RADIUS = (_DEPTH_PROOF_CONFIG.hand_radius_m + _DEPTH_PROOF_CONFIG.target_radius_m
                           - _DEPTH_PROOF_CONFIG.overlap_depth_m) / DEPTH_PROOF_TARGET_M


@dataclass(frozen=True)
class DepthTrial:
    projected_uv: tuple[tuple[float, float], ...]
    screen_overlap: tuple[bool, ...]
    scores: tuple[int, ...]
    hit_times_s: tuple[float, ...]
    endpoint_contact: bool


def simulate_depth_trial(z):
    """Submit matched image paths at chosen depths to the measured scoring path."""
    if not math.isfinite(z) or not .65 <= z <= 1.20:
        raise ValueError("Depth demo expects a hand depth between 0.65 and 1.20 m")
    center = np.array((0., 0., DEPTH_PROOF_TARGET_M))
    game = InterceptRound(_DEPTH_PROOF_CONFIG)
    game.hand = "left"
    game.phase = "play"
    game.layout = ReachLayout(center, None, DEPTH_PROOF_BAND_M, 0.)
    game.cues = (Cue(1, "red", "near", 0., 2., center, center),)
    projected, scored, image_hits, times = [], [], [], []
    for tick, u in enumerate(np.linspace(-.25, 0., 31)):
        point = np.array((float(u) * z, 0., z))
        frame = SkeletonFrame(tick, tick / 30., {"left_wrist": Joint3D(point, .98)})
        state = game.step(frame)
        uv = float(point[0] / point[2]), 0.
        projected.append(uv)
        image_hits.append(math.hypot(*uv) <= DEPTH_PROJECTION_RADIUS)
        scored.append(state.score)
        times.extend(event.timestamp_s for event in state.events)
    return DepthTrial(tuple(projected), tuple(image_hits), tuple(scored), tuple(times), bool(game._inside(point, center)))


def synthetic_comparison():
    radius, band = .13, .05
    trials = []
    paths = []
    for label, z, expected in (
        ("reaches_target_depth", DEPTH_PROOF_TARGET_M, True),
        ("stops_at_wrong_depth", 1.05, False),
    ):
        trial = simulate_depth_trial(z)
        paths.append(trial.projected_uv)
        trials.append({"trial": label, "projected_u": [trial.projected_uv[0][0], trial.projected_uv[-1][0]],
                       "hand_depth_m": z, "target_depth_m": DEPTH_PROOF_TARGET_M, "expected": expected,
                       "screen_overlap": trial.screen_overlap[-1], "metric_discrete": trial.endpoint_contact,
                       "metric_continuous": bool(trial.hit_times_s), "game_score": trial.scores[-1],
                       "game_hits": len(trial.hit_times_s), "game_hit_times_s": trial.hit_times_s})
    start, end = np.array((-.15, 0., .8)), np.array((.15, 0., .8))
    bird_a, bird_b = np.array((.05, 0., .8)), np.array((-.05, 0., .8))
    fraction = contact_fraction(start, end, bird_a, bird_b, radius, band)
    return {"evidence": "synthetic", "scope": "controlled geometry, no sensor or player performance claims",
            "depth_trials": trials,
            "projection_path_max_difference": float(np.max(np.abs(np.subtract(*paths)))),
            "moving": {"expected_fraction": .175, "actual_fraction": fraction,
                       "metric_discrete": bool(np.linalg.norm(end - bird_b) <= radius),
                       "metric_continuous": fraction is not None, "interpolate_missing_observation": False}}


def _rgb_pixels(landmark, center, intrinsics, threshold):
    if (intrinsics is None or landmark is None or not threshold <= landmark.confidence <= 1.
            or not (0 <= landmark.u < 1 and 0 <= landmark.v < 1)):
        return None
    image_size = np.array((intrinsics.width, intrinsics.height))
    target = project(center, intrinsics)[0]
    if not np.all((0 <= target) & (target < image_size)):
        return None
    wrist = np.array((landmark.u, landmark.v)) * image_size
    return {"wrist": wrist.tolist(), "target": target.tolist(), "image_size": image_size.tolist()}


def compare_log(path, *, include_rgb=False, allow_incomplete_tail=False):
    stream = iter(read_log(path, allow_incomplete_tail=allow_incomplete_tail))
    header = next(stream)
    study = GuideStudy(header["guide_study"]) if "guide_study" in header else None
    simulation = InterceptRound(AppConfig(**header["config"]), study=study)
    frames = 0
    events = []
    misses = []
    trace = []
    outcomes = {}
    study_rounds = {}
    calibration_hands = {}
    dual_hand = simulation.config.intercept_dual_hand
    for row in stream:
        frame, intrinsics, landmarks = logged_frame(row)
        before, old_elapsed, old_time = simulation.active_cue, simulation.elapsed, simulation.previous_time
        state = replay_frame(simulation, row["actions"], frame, intrinsics, landmarks,
                             hand_axes=decode_hand_axes(row.get("hand_axes")))
        frames += 1
        snapshot = round_snapshot(simulation, state)
        info = snapshot.pop("round")
        different = [key for key, value in snapshot.items() if key not in row or row[key] != value]
        recorded_info = row.get("round")
        if isinstance(recorded_info, dict):
            different.extend(f"round.{key}" for key, value in info.items()
                             if key not in recorded_info or recorded_info[key] != value)
        else:
            different.append("round")
        if different:
            raise ValueError(f"Recorded and recomputed round differ at frame {frame.frame_id}: {', '.join(different)}")
        if "practice" in info:
            continue
        round_number = info["round"]
        if dual_hand and info["calibration_hand"] is not None:
            calibration_hands[round_number] = info["calibration_hand"]
        if study is not None:
            study_rounds[round_number] = state.status == "FINISHED"
        for event in snapshot["events"]:
            events.append({**event, "round": round_number, "kind": info["event_kind"],
                           "frame_id": frame.frame_id, "position": info["contact_position"]})
            outcomes[(round_number, event["target_id"])] = info["event_kind"]
        for target_id in info["missed"]:
            misses.append({"target_id": target_id, "round": round_number, "frame_id": frame.frame_id})
            outcomes[(round_number, target_id)] = "miss"
        target = snapshot["active_target"]
        radius = simulation.config.hand_radius_m + simulation.config.target_radius_m - simulation.config.overlap_depth_m
        hands = state.fists if dual_hand else (info["hand"],)
        for hand in hands:
            wrist = state.fists.get(hand)
            valid = wrist is not None and wrist.is_observed and state.status == "RUNNING"
            candidates = []
            boundary = info["boundary_samples"].get(hand) if dual_hand else info["boundary_sample"]
            if boundary is not None:
                candidates.append((boundary["id"], boundary["timestamp_s"], boundary["bird"], boundary["wrist"], True))
            if target is not None and hand and state.status != "CALIBRATING":
                candidates.append((target["id"], frame.timestamp_s, target["position"],
                                   wrist.position.tolist() if valid else None, False))
            for target_id, timestamp, center, xyz, interpolated in candidates:
                delta = np.asarray(xyz) - center if xyz is not None else None
                sample = {"frame_id": frame.frame_id, "timestamp_s": timestamp, "round": round_number,
                          "target_id": target_id, "bird": center, "hand": hand,
                          "break_before": not TRACK_BREAK_ACTIONS.isdisjoint(row["actions"]),
                          "wrist": xyz, "interpolated": interpolated,
                          "depth_delta_m": None if delta is None else float(delta[2]),
                          "center_distance_m": None if delta is None else float(np.linalg.norm(delta)),
                          "depth_band_m": info["depth_band_m"], "radius_m": radius,
                          "depth_jitter_m": info["depth_jitter_m"]}
                if (before is not None and before.target_id == target_id and old_time is not None
                        and simulation.elapsed > old_elapsed and not sample["break_before"]):
                    clock_scale = (frame.timestamp_s - old_time) / (simulation.elapsed - old_elapsed)
                    knots = [[old_time + (t - old_elapsed) * clock_scale, before.position(t).tolist()]
                             for t in before.motion_knots(old_elapsed, simulation.elapsed)]
                    if knots:
                        sample["bird_knots"] = knots
                if interpolated:
                    sample["frame_span"] = [frame.frame_id - 1, frame.frame_id]
                if include_rgb and not interpolated and state.status in ("RUNNING", "TRACKING LOST"):
                    sample["rgb_pixels"] = _rgb_pixels(landmarks.get(f"{hand}_wrist"), center, intrinsics,
                                                        simulation.config.confidence_threshold)
                if study is not None:
                    sample["home_m"] = info["study"]["home_m"]
                    sample["status"] = state.status
                trace.append(sample)
    if not frames:
        raise ValueError("Intercept log has no frames")
    for entry in trace:
        entry["outcome"] = outcomes.get((entry["round"], entry["target_id"]), "unresolved")
    report = {"source": header["source"], "frames_recomputed": frames,
              "max_track_gap_s": simulation.config.max_track_gap_s,
              "events": events, "misses": misses, "trace": trace}
    if dual_hand:
        winners = {(event["round"], event["target_id"]): event["hand"] for event in events}
        report["hand_traces"] = {hand: [row for row in trace if row["hand"] == hand] for hand in ("left", "right")}
        # Existing single-trajectory clips show the scoring wrist or the calibrated wrist for missed cues.
        report["trace"] = [row for row in trace if row["hand"] == winners.get(
            (row["round"], row["target_id"]), calibration_hands.get(row["round"]))]
        report["trace_basis"] = "winning wrist by target; calibration wrist for unresolved or missed targets"
    if study is not None:
        report["guide_study"] = study.participant
        report["study_rounds"] = study_rounds
    return report


TRIAL_METHODS = ("projection", "metric_discrete", "metric_continuous")
RGB_METHOD = "rgb_wrist"
TRIAL_OUTCOMES = ("tp", "tn", "fp", "fn", "unknown", "excluded")
PROJECTION_RADIUS = .10
RECORDED_PROJECTION_FORMAT = "depthstrike.recorded-projection.v1"


def _projection_offset(hand, bird):
    return hand[:2] / hand[2] - bird[:2] / bird[2]


def _preceding_frame(first, second, max_gap):
    return (not second.get("break_before") and second["frame_id"] == first["frame_id"] + 1
            and 0 < second["timestamp_s"] - first["timestamp_s"] <= max_gap)


def _has_gap(rows, start, end, max_gap):
    return (len(rows) < 2 or rows[0]["timestamp_s"] - start > max_gap
            or end - rows[-1]["timestamp_s"] > max_gap
            or any(not _preceding_frame(a, b, max_gap) for a, b in zip(rows, rows[1:])))


def _continuous_window_covered(rows, start, end, max_gap):
    # The label may start or end between frames. Require measured endpoints
    # on both sides of each contributing portion, all for the same target.
    covered_until = start
    for first, second in zip(rows, rows[1:]):
        if second["timestamp_s"] <= covered_until:
            continue
        if first["timestamp_s"] > covered_until:
            return False
        if first["wrist"] is None or second["wrist"] is None or not _preceding_frame(first, second, max_gap):
            return False
        covered_until = second["timestamp_s"]
        if covered_until >= end:
            return True
    return False


def _without_duplicate_expiry(rows):
    # An interpolated expiry can round to the last measured timestamp.
    if (len(rows) >= 2 and rows[-1].get("interpolated")
            and rows[-1]["timestamp_s"] == rows[-2]["timestamp_s"]):
        return rows[:-1]
    return rows


def _entries(rows, max_gap):
    contacts = {method: [] for method in TRIAL_METHODS}
    previous = None
    previous_projection = previous_metric = None
    for index, row in enumerate(rows):
        if row["wrist"] is None:
            previous = None
            continue
        time = row["timestamp_s"]
        hand, bird = np.asarray(row["wrist"]), np.asarray(row["bird"])
        radius, band = row["radius_m"], row["depth_band_m"]
        # Fixed normalized image tolerance on the same measurements.
        projected = np.linalg.norm(_projection_offset(hand, bird)) <= PROJECTION_RADIUS
        metric = abs(hand[2] - bird[2]) <= band and np.linalg.norm(hand - bird) <= radius
        contiguous = previous is not None and _preceding_frame(previous, row, max_gap)
        # An initial in-volume sample is evidence of overlap. After a break,
        # an observed exit is needed before crediting a new entry.
        initial = index == 0 and not row.get("break_before")
        if not row.get("interpolated"):
            if projected and (initial or contiguous and not previous_projection):
                contacts["projection"].append(time)
            if metric and (initial or contiguous and not previous_metric):
                contacts["metric_discrete"].append(time)
        if contiguous and not previous_metric:
            fraction = flight_contact_fraction(previous["wrist"], hand, previous["bird"], bird, radius, band,
                                               _bird_knots(previous, row))
            if fraction is not None:
                contacts["metric_continuous"].append(previous["timestamp_s"] +
                                                      fraction * (time - previous["timestamp_s"]))
        elif initial and metric and not row.get("interpolated"):
            contacts["metric_continuous"].append(time)
        previous = row
        previous_projection, previous_metric = projected, metric
    return contacts


def _recorded_projection_sample(row):
    bird = np.asarray(row["bird"])
    sample = {"frame_id": row["frame_id"], "timestamp_s": row["timestamp_s"],
              "bird_z_m": float(bird[2]), "hand_z_m": None, "projection_uv": None,
              "projection_overlap": None, "metric_contact": None, "depth_delta_m": None,
              "depth_limit_m": min(row["depth_band_m"], row["radius_m"])}
    if row["wrist"] is not None:
        hand = np.asarray(row["wrist"])
        uv = _projection_offset(hand, bird)
        sample.update(hand_z_m=float(hand[2]), projection_uv=uv.tolist(),
                      projection_overlap=bool(np.linalg.norm(uv) <= PROJECTION_RADIUS),
                      metric_contact=bool(abs(hand[2] - bird[2]) <= row["depth_band_m"]
                                          and np.linalg.norm(hand - bird) <= row["radius_m"]),
                      depth_delta_m=float(hand[2] - bird[2]))
    return sample


def recorded_projection_case(report):
    """Extract a measured example of screen alignment with clear axial separation."""
    traces = report.get("hand_traces", {"": report["trace"]})
    by_target = defaultdict(list)
    for trace in traces.values():
        for row in trace:
            if row["outcome"] == "miss" and row["hand"] in HANDS and not row.get("interpolated"):
                by_target[row["round"], row["target_id"], row["hand"]].append(row)

    best = None
    max_gap = report["max_track_gap_s"]
    for key, rows in sorted(by_target.items()):
        rows.sort(key=itemgetter("frame_id"))
        for before, row, after in zip(rows, rows[1:], rows[2:]):
            if (any(frame["wrist"] is None for frame in (before, row, after))
                    or not (_preceding_frame(before, row, max_gap) and _preceding_frame(row, after, max_gap))):
                continue
            sample = _recorded_projection_sample(row)
            noise_margin = max(.01, 2 * (row.get("depth_jitter_m") or 0.))
            lateral = math.dist(row["wrist"][:2], row["bird"][:2])
            if (sample["projection_overlap"] and lateral <= row["radius_m"]
                    and abs(sample["depth_delta_m"]) > sample["depth_limit_m"] + noise_margin):
                score = math.hypot(*sample["projection_uv"])
                if best is None or score < best[0]:
                    best = (score, key, row, rows)
    if best is None:
        raise ValueError("No measured projection-aligned, depth-separated frame in a missed trial")
    _, (number, target_id, hand), focus, rows = best
    samples = [_recorded_projection_sample(row) for row in rows
               if abs(row["timestamp_s"] - focus["timestamp_s"]) <= .18]
    source = report["source"]
    return {"format": RECORDED_PROJECTION_FORMAT, "round": number, "target_id": target_id, "hand": hand,
            "outcome": focus["outcome"], "focus_frame_id": focus["frame_id"], "samples": samples,
            "projection_radius": PROJECTION_RADIUS, "frames_recomputed": report["frames_recomputed"],
            "capture_backend": source.get("capture_backend"), "capture_evidence": source.get("evidence")}


def _file_hash(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_recorded_projection(case_path, recording):
    with case_path.open(encoding="utf8") as stream:
        case = json.load(stream)
    if (not isinstance(case, dict) or case.get("format") != RECORDED_PROJECTION_FORMAT
            or case.get("capture_backend") != "openni2_astra_uvc"
            or case.get("recording_sha256") != _file_hash(recording)):
        raise ValueError("The stored projection example does not match this Astra recording")
    return case


def _rgb_entries(samples, max_gap, radius_px):
    contacts = []
    previous = None
    previous_inside = False
    for index, row in enumerate(samples):
        pixels = row.get("rgb_pixels")
        if pixels is None:
            previous = None
            continue
        stamp = row["timestamp_s"]
        inside = math.dist(pixels["wrist"], pixels["target"]) <= radius_px
        initial = index == 0 and not row.get("break_before")
        entered = previous is not None and _preceding_frame(previous, row, max_gap) and not previous_inside
        if inside and (initial or entered):
            contacts.append(stamp)
        previous, previous_inside = row, inside
    return contacts


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _label_window(trial, intervals, *, dual_hand=False):
    key = (trial["round"], trial["target_id"])
    if dual_hand:
        if trial.get("hand") not in ("left", "right"):
            raise ValueError("Dual-hand trial labels require the independently labelled hand")
        key += (trial["hand"],)
    start, end, expected = trial["start_s"], trial["end_s"], trial["expected_contact"]
    reference = trial["reference"]
    if (not _number(start) or not _number(end) or not 0 <= start < end
            or not isinstance(reference, str) or not reference.strip()
            or (expected is not None and type(expected) is not bool)):
        raise ValueError("Trial needs an increasing time window, independent reference and Boolean or null contact label")
    if expected is None:
        reason = trial.get("exclusion_reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("A null label needs an exclusion_reason")
    for field in ("participant", "condition"):
        if field in trial and (not isinstance(trial[field], str) or not trial[field].strip()):
            raise ValueError(f"{field} must be a nonempty string when provided")
    if "reference_s" in trial or "tolerance_s" in trial:
        time, tolerance = trial.get("reference_s"), trial.get("tolerance_s")
        if (expected is not True or not _number(time) or not start <= time <= end
                or not _number(tolerance) or tolerance <= 0):
            raise ValueError("Timed positive trials require reference_s within the window and positive tolerance_s")
    previous = intervals[key]
    if any(start <= finish and end >= begin for begin, finish in previous):
        raise ValueError("Overlapping label windows for one target")
    previous.append((start, end))
    return key, start, end


def _outcome(expected, has_contact, missing_observation):
    if expected is None:
        return "excluded"
    if not has_contact and missing_observation:
        return "unknown"
    if expected:
        return "tp" if has_contact else "fn"
    return "fp" if has_contact else "tn"


def _group_quality(rows):
    samples = sum(row["samples"] for row in rows)
    invalid = samples - sum(row["observed"] for row in rows)
    return {"trials": len(rows), "samples": samples, "invalid_samples": invalid,
            "invalid_sample_fraction": invalid / samples if samples else None,
            "gap_trials": sum(row["has_gap"] for row in rows),
            "missing_observation_trials": sum(row["missing_observation"] for row in rows)}


def _group_trials(trials, method_names):
    grouped = {("all", None, None): trials}
    for trial in trials:
        participant, condition = (trial["label"].get(field) for field in ("participant", "condition"))
        if participant:
            grouped.setdefault(("participant", participant, None), []).append(trial)
        if condition:
            grouped.setdefault(("condition", None, condition), []).append(trial)
        if participant and condition:
            grouped.setdefault(("participant_condition", participant, condition), []).append(trial)

    summaries = []
    for (group, participant, condition), rows in grouped.items():
        methods = {}
        for method in method_names:
            counts = Counter(row["outcomes"][method] for row in rows)
            labelled = len(rows) - counts["excluded"]
            methods[method] = {
                **{name: counts[name] for name in TRIAL_OUTCOMES},
                "labelled_trials": labelled,
                "adjudicable_trials": labelled - counts["unknown"],
                "abstention_fraction": counts["unknown"] / labelled if labelled else None,
                "repeat_contacts": sum(row["repeat_contacts"][method] for row in rows
                                       if row["outcomes"][method] != "excluded"),
                "timed_reference_trials": sum("reference_s" in row["label"] for row in rows),
                "timed_matches": sum(row["matched_contact_s"][method] is not None for row in rows),
            }
        summary = {"group": group, "participant": participant, "condition": condition,
                   "quality": _group_quality(rows),
                   "continuous_quality": _group_quality([row["continuous_quality"] for row in rows]),
                   "methods": methods}
        if RGB_METHOD in methods:
            summary["rgb_quality"] = _group_quality([row["rgb_quality"] for row in rows])
        summaries.append(summary)
    return summaries


def evaluate_trials(report, labels, *, rgb_radius_px=None):
    """Compare geometric contact entries within independently labelled trial windows."""
    if not isinstance(labels, list) or not labels:
        raise ValueError("Labels must be a nonempty JSON array")
    tracks = report.get("hand_traces")
    dual_hand = tracks is not None
    trace = [row for track in tracks.values() for row in track] if dual_hand else report["trace"]
    method_names = TRIAL_METHODS
    if rgb_radius_px is not None:
        if not _number(rgb_radius_px) or rgb_radius_px <= 0:
            raise ValueError("RGB tolerance must be positive finite pixels")
        sizes = {tuple(row["rgb_pixels"]["image_size"]) for row in trace if row.get("rgb_pixels")}
        if len(sizes) > 1:
            raise ValueError("RGB wrist evaluation needs a fixed image resolution")
        method_names += (RGB_METHOD,)
    by_target = defaultdict(list)
    for row in trace:
        key = (row["round"], row["target_id"])
        by_target[key + (row["hand"],) if dual_hand else key].append(row)
    max_gap = report["max_track_gap_s"]
    intervals = defaultdict(list)
    entries_by_target = {}
    trials = []
    for label in labels:
        key, start, end = _label_window(label, intervals, dual_hand=dual_hand)
        trajectory = _without_duplicate_expiry(by_target[key])
        if key not in entries_by_target:
            entries = _entries(trajectory, max_gap)
            if rgb_radius_px is not None:
                rgb_samples = [row for row in trajectory if not row.get("interpolated")]
                entries[RGB_METHOD] = _rgb_entries(rgb_samples, max_gap, rgb_radius_px)
            entries_by_target[key] = entries
        contacts = {method: [stamp for stamp in entries if start <= stamp <= end]
                    for method, entries in entries_by_target[key].items()}
        rows = [row for row in trajectory if start <= row["timestamp_s"] <= end]
        has_gap = _has_gap(rows, start, end, max_gap)
        samples = [row for row in rows if not row.get("interpolated")]
        valid = sum(row["wrist"] is not None for row in samples)
        missing = has_gap or valid != len(samples)
        bracketed = missing and _continuous_window_covered(trajectory, start, end, max_gap)
        continuous_quality = {"samples": len(samples), "observed": valid, "has_gap": has_gap and not bracketed,
                              "missing_observation": missing and not bracketed}
        missing_by_method = dict.fromkeys(TRIAL_METHODS, missing)
        missing_by_method["metric_continuous"] = continuous_quality["missing_observation"]
        if rgb_radius_px is not None:
            observed_rgb = sum(row.get("rgb_pixels") is not None for row in samples)
            rgb_gap = _has_gap(samples, start, end, max_gap)
            rgb_quality = {"samples": len(samples), "observed": observed_rgb, "has_gap": rgb_gap,
                           "missing_observation": rgb_gap or observed_rgb != len(samples)}
            missing_by_method[RGB_METHOD] = rgb_quality["missing_observation"]
        matched = dict.fromkeys(method_names)
        if "reference_s" in label:
            reference, tolerance = label["reference_s"], label["tolerance_s"]
            for method, times in contacts.items():
                nearest = min(times, key=lambda t: abs(t - reference), default=None)
                if nearest is not None and abs(nearest - reference) <= tolerance:
                    matched[method] = nearest
        trials.append({"label": label, "samples": len(samples), "observed": valid, "has_gap": has_gap,
                       "missing_observation": missing, "continuous_quality": continuous_quality,
                       "outcomes": {method: _outcome(label["expected_contact"], bool(times), missing_by_method[method])
                                    for method, times in contacts.items()},
                       "contact_times_s": contacts,
                       "first_contact_s": {method: times[0] if times else None for method, times in contacts.items()},
                       "repeat_contacts": {method: max(0, len(times) - 1) for method, times in contacts.items()},
                       "matched_contact_s": matched})
        if rgb_radius_px is not None:
            trials[-1]["rgb_quality"] = rgb_quality
    groups = _group_trials(trials, method_names)
    methods = {method: {code: counts[code] for code in TRIAL_OUTCOMES if code != "excluded"}
               for method, counts in groups[0]["methods"].items()}
    result = {"methods": methods, "trials": trials, "groups": groups,
              "scope": "same-observation geometry ablation; repeated entries are not game scores"}
    if dual_hand:
        result["trial_basis"] = "independently labelled wrist"
    if rgb_radius_px is not None:
        result["rgb_baseline"] = {
            "radius_px": rgb_radius_px, "image_size": next(iter(sizes), None),
            "scope": "raw RGB wrist landmarks with a given projected target and fixed pixel tolerance",
        }
    return result


def _write_table(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_trial_tables(directory, comparison, source):
    evidence = source.get("evidence", "unverified")
    trial_rows = []
    label_cols = ("participant", "condition", "round", "target_id", "start_s", "end_s",
                  "expected_contact", "reference", "reference_s", "tolerance_s", "exclusion_reason")
    if comparison.get("trial_basis") == "independently labelled wrist":
        label_cols += ("hand",)
    quality_keys = {"metric_continuous": "continuous_quality", RGB_METHOD: "rgb_quality"}
    for index, trial in enumerate(comparison["trials"], start=1):
        for method in trial["outcomes"]:
            quality = trial.get(quality_keys.get(method), trial)
            trial_rows.append({
                "evidence": evidence, "trial": index, **{col: trial["label"].get(col) for col in label_cols},
                "method": method, "outcome": trial["outcomes"][method],
                "samples": quality["samples"], "observed_samples": quality["observed"],
                "has_gap": quality["has_gap"], "missing_observation": quality["missing_observation"],
                "first_contact_s": trial["first_contact_s"][method],
                "matched_contact_s": trial["matched_contact_s"][method],
                "repeat_contacts": trial["repeat_contacts"][method],
                "contact_times_s": json.dumps(trial["contact_times_s"][method]),
            })
    summary_rows = [
        {"evidence": evidence, "group": group["group"], "participant": group["participant"],
         "condition": group["condition"], "method": method,
        **group.get(quality_keys.get(method), group["quality"]), **counts}
        for group in comparison["groups"] for method, counts in group["methods"].items()
    ]
    directory.mkdir(parents=True)
    _write_table(directory / "trials.csv", trial_rows)
    _write_table(directory / "summary.csv", summary_rows)


def _bird_knots(a, b):
    t0, t1 = a["timestamp_s"], b["timestamp_s"]
    return [((stamp - t0) / (t1 - t0), point) for stamp, point in b.get("bird_knots", ()) if t0 < stamp < t1]


def _position_between(a, b, key, fraction):
    if a[key] is None or b[key] is None:
        return None
    start, end = a[key], b[key]
    if key == "bird" and b.get("bird_knots"):
        low, high = 0., 1.
        for knot, point in _bird_knots(a, b):
            if knot >= fraction:
                high, end = knot, point
                break
            low, start = knot, point
        fraction = (fraction - low) / (high - low)
    start, end = np.asarray(start), np.asarray(end)
    return (start + fraction * (end - start)).tolist()


def _sample_rows(rows, time, max_gap):
    index = bisect_left(rows, time, key=itemgetter("timestamp_s"))
    if index == len(rows):
        return rows[-1]
    after = rows[index]
    if index == 0 or time == after["timestamp_s"]:
        return after
    before = rows[index - 1]
    if not _preceding_frame(before, after, max_gap):
        return {**before, "timestamp_s": time, "wrist": None, "bird": None, "frame_id": None, "frame_span": None}
    fraction = (time - before["timestamp_s"]) / (after["timestamp_s"] - before["timestamp_s"])
    return {**after, "timestamp_s": time, "interpolated": True,
            "frame_span": [before["frame_id"], after["frame_id"]], "segment_fraction": fraction,
            **{key: _position_between(before, after, key, fraction) for key in ("wrist", "bird")}}


def _contact_gap(lateral, depth, radius, band):
    distance = math.hypot(lateral, depth)
    sphere_gap, depth_gap = distance - radius, depth - band
    if sphere_gap <= 0 and depth_gap <= 0:
        # Nearest way out of either constraint from a point inside both.
        return max(sphere_gap, depth_gap)
    if sphere_gap > 0 and radius * depth / distance <= band:
        return sphere_gap
    # Nearest point on the cap disk, including its circular rim.
    cap_radius = math.sqrt(max(0., radius**2 - band**2))
    return math.hypot(max(0., lateral - cap_radius), max(0., depth_gap))


def _clearance(row):
    dx, dy, dz = map(float, np.asarray(row["wrist"]) - row["bird"])
    lateral, depth = math.hypot(dx, dy), abs(dz)
    distance = math.hypot(lateral, depth)
    radius, band = row["radius_m"], row["depth_band_m"]
    return {**row, "frame_span": row.get("frame_span", [row["frame_id"], row["frame_id"]]),
            "center_distance_m": distance, "lateral_distance_m": lateral,
            "depth_delta_m": dz, "sphere_gap_m": distance - radius,
            "depth_gap_m": depth - band, "acceptance_gap_m": _contact_gap(lateral, depth, radius, band)}


def _minimum_contact_gap_fraction(start, direction, radius, band):
    x, y, z = map(float, start)
    dx, dy, dz = map(float, direction)

    def gap(fraction):
        lateral = math.hypot(x + fraction * dx, y + fraction * dy)
        return _contact_gap(lateral, abs(z + fraction * dz), radius, band)

    # Signed distance to the convex contact region is convex along this segment.
    # Forty iterations shrink the search interval below 1e-7 of the segment.
    low, high = 0., 1.
    for _ in range(40):
        third = (high - low) / 3
        left, right = low + third, high - third
        if gap(left) <= gap(right):
            high = right
        else:
            low = left
    return (low + high) / 2


def _closest_approach(rows, max_gap):
    candidates = [_clearance(row) for row in rows if row["wrist"] is not None and row["bird"] is not None]
    for first, second in zip(rows, rows[1:]):
        if first["wrist"] is None or second["wrist"] is None or not _preceding_frame(first, second, max_gap):
            continue
        fractions = [u for u, _ in _bird_knots(first, second)]
        boundaries = [0., *fractions, 1.]
        for lo, hi in zip(boundaries, boundaries[1:]):
            start = np.subtract(_position_between(first, second, "wrist", lo), _position_between(first, second, "bird", lo))
            end = np.subtract(_position_between(first, second, "wrist", hi), _position_between(first, second, "bird", hi))
            direction = end - start
            square = float(direction @ direction)
            if square > np.finfo(float).eps:
                center = float(-start @ direction / square)
                gap = _minimum_contact_gap_fraction(start, direction, second["radius_m"], second["depth_band_m"])
                fractions.extend(lo + u * (hi - lo) for u in (center, gap) if 0 < u < 1)
        for fraction in fractions:
            time = first["timestamp_s"] + fraction * (second["timestamp_s"] - first["timestamp_s"])
            point = {**second, "timestamp_s": time, "interpolated": True,
                     "frame_span": [first["frame_id"], second["frame_id"]], "segment_fraction": fraction,
                     **{key: _position_between(first, second, key, fraction) for key in ("wrist", "bird")}}
            candidates.append(_clearance(point))
    return min(candidates, key=lambda row: (round(row["acceptance_gap_m"], 12), row["center_distance_m"],
                                          row["timestamp_s"]), default=None)


def build_trial_clip(report, round_number, target_id, *, hand=None):
    """Locate the nearest approach to the contact region at a shared instant."""
    trace = report["trace"] if hand is None else report.get("hand_traces", {}).get(hand)
    if trace is None:
        raise ValueError(f"No independent wrist trace for {hand}")
    rows = _without_duplicate_expiry([row for row in trace
                                      if (row["round"], row["target_id"]) == (round_number, target_id)])
    if not rows:
        raise ValueError(f"No review samples for round {round_number}, bird {target_id}")
    rows = sorted(rows, key=itemgetter("timestamp_s"))
    max_gap = report["max_track_gap_s"]
    event = next((event for event in report["events"]
                  if (event["round"], event["target_id"]) == (round_number, target_id)), None)
    shown_hand = next((row["hand"] for row in rows if row.get("hand")), event["hand"] if event else None)
    active = rows
    if event is not None:
        stamp = event["timestamp_s"]
        active = [row for row in rows if row["timestamp_s"] <= stamp]
        if active and active[-1]["timestamp_s"] < stamp < rows[-1]["timestamp_s"]:
            # Resolve the exact last instant while the target was in play.
            active.append(_sample_rows(rows, stamp, max_gap))
    observed = [row for row in active if row["wrist"] is not None]
    complete = len(active) >= 2 and len(observed) == len(active) and all(
        _preceding_frame(a, b, max_gap) for a, b in zip(active, active[1:])
    )
    coverage = "complete" if complete else "partial" if observed else "unobserved"
    closest = _closest_approach(active, max_gap)
    if event is not None:
        center_s = event["timestamp_s"]
        action = "recorded_contact" if shown_hand == event["hand"] else "other_wrist_contact"
    elif closest is not None:
        center_s = closest["timestamp_s"]
        margin = max(.01, 2 * (closest.get("depth_jitter_m") or 0.))
        if not complete:
            action = "insufficient_evidence"
        elif abs(closest["acceptance_gap_m"]) <= margin:
            action = "near_boundary"
        elif closest["lateral_distance_m"] <= closest["radius_m"] and closest["depth_gap_m"] > margin:
            action = "depth_gap"
        elif closest["acceptance_gap_m"] > margin:
            action = "spatial_gap"
        else:
            action = "inspect_rule_state"
    else:
        center_s = (rows[0]["timestamp_s"] + rows[-1]["timestamp_s"]) / 2
        action = "insufficient_evidence"
    samples = [row for row in rows if abs(row["timestamp_s"] - center_s) <= 1.]
    if not samples:
        samples = [min(rows, key=lambda row: abs(row["timestamp_s"] - center_s))]
    return {"round": round_number, "target_id": target_id, "hand": shown_hand, "event": event,
            "outcome": rows[-1]["outcome"], "coverage": coverage, "interpretation": action,
            "measured_samples": sum(not row.get("interpolated") for row in observed),
            "evidence": report["source"].get("evidence", "unverified"), "max_track_gap_s": max_gap,
            "closest": closest, "samples": samples}


def sample_trial_clip(clip, time):
    row = _sample_rows(clip["samples"], time, clip["max_track_gap_s"])
    event = clip["event"]
    if event is not None and time > event["timestamp_s"]:
        row = {**row, "bird": None}
    if row["wrist"] is not None and row["bird"] is not None:
        return _clearance(row)
    return {**row, "center_distance_m": None, "depth_delta_m": None}


def _annotated_series(clip, key, index):
    points = []
    previous = None
    for row in clip["samples"]:
        if previous is not None and not _preceding_frame(previous, row, clip["max_track_gap_s"]):
            points.append((np.nan, np.nan))
        resolved = clip["event"] is not None and row["timestamp_s"] > clip["event"]["timestamp_s"]
        point = row[key] if key != "bird" or not resolved else None
        points.append((point[0], point[index]) if point is not None else (np.nan, np.nan))
        previous = row
    return np.asarray(points)


def trial_figure(clip, *, chinese=False):
    """Build the twin review panels used for screen and image export."""
    from matplotlib.figure import Figure
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import Circle

    font = None
    if chinese:
        try:
            font = _font_path(os.environ.get("DEPTHSTRIKE_FONT"), False)
        except DepthStrikeError:
            chinese = False
    typography = {"fontproperties": FontProperties(fname=font)} if chinese else {}
    figure = Figure(figsize=(9.2, 4.55), facecolor=PANEL, layout="constrained")
    axes = figure.subplots(1, 2)
    closest = clip["closest"]
    label = f"Round {clip['round']} · Bird {clip['target_id']} · {clip['hand'] or 'unknown'} wrist"
    subtitle = f"{clip['outcome']} · {clip['coverage']} coverage · {clip['evidence']}"
    if chinese:
        label = f"第 {clip['round']} 局 · 目标 {clip['target_id']} · {HANDS.get(clip['hand'], '未知手别')}"
        coverage = {"complete": "完整观测", "partial": "部分观测", "unobserved": "无有效观测"}
        subtitle = (f"{OUTCOMES.get(clip['outcome'], '未结算')} · {coverage.get(clip['coverage'], '覆盖状态未知')}"
                    f" · {EVIDENCE.get(clip['evidence'], '待核验')}")
    figure.suptitle(label, x=.035, y=.98, ha="left", color=IVORY, fontsize=15, fontweight="bold", **typography)
    figure.text(.035, .888, subtitle, va="top", color=MUTED, fontsize=10, **typography)
    if closest is not None:
        gap, center, depth = ("判定边界差", "中心距", "深度偏差") if chinese else ("Contact gap", "Center distance", "Depth")
        metrics = (f"{gap} {closest['acceptance_gap_m']*100:+.1f} cm"
                   f"    {center} {closest['center_distance_m']*100:.1f} cm"
                   f"    {depth} {closest['depth_delta_m']*100:+.1f} cm")
        figure.text(.035, .82, metrics, va="top", color=GOLD, fontsize=10, **typography)
    # Reserve the header inside the figure so the exported image retains its evidence labels.
    figure.get_layout_engine().set(rect=(.01, .01, .98, .745 if closest is not None else .82))
    views = ("正视  XY", "俯视  XZ") if chinese else ("Front (XY)", "Side (XZ)")
    bird_legend, wrist_legend = ("目标中心", "实测腕点") if chinese else ("Bird center", "Observed wrist")
    legend_font = FontProperties(fname=font, size=8) if chinese else FontProperties(size=8)
    for axis, index, label in zip(axes, (1, 2), views):
        axis.set_facecolor(PLOT)
        axis.set_axisbelow(True)
        for key, color, legend in (("bird", TARGET, bird_legend), ("wrist", WRIST, wrist_legend)):
            line = _annotated_series(clip, key, index)
            axis.plot(*line.T, ".-", color=color, label=legend, markersize=3, linewidth=1.5)
            start = next((point for point in line if np.isfinite(point).all()), None)
            if start is not None:
                axis.scatter(*start, facecolors="none", edgecolors=color, s=42, zorder=4)
            for before, after in zip(line, line[1:]):
                if np.isfinite((before, after)).all() and np.linalg.norm(after - before) >= .005:
                    axis.annotate("", xy=after, xytext=before,
                                  arrowprops={"arrowstyle": "->", "color": color, "linewidth": 1.3})
                    break
        if closest is not None:
            bird, wrist = closest["bird"], closest["wrist"]
            axis.add_patch(Circle((bird[0], bird[index]), closest["radius_m"],
                                 ec=TARGET, fc="none", linestyle="--", lw=1.15, alpha=.75))
            axis.plot((bird[0], wrist[0]), (bird[index], wrist[index]), ":",
                      color=MUTED, linewidth=1.65)
            axis.scatter(wrist[0], wrist[index], marker="x", s=48, color=IVORY, zorder=5)
            if index == 2:
                for boundary in (bird[2] - closest["depth_band_m"], bird[2] + closest["depth_band_m"]):
                    axis.axhline(boundary, color=TARGET, ls=":", lw=1., alpha=.65)
        event = clip["event"]
        if event and event["position"]:
            point = event["position"]
            event_type = "Bomb contact" if event["kind"] == "bomb_hit" else "Hit"
            event_label = f"{event_type} by {event['hand']} wrist"
            if chinese:
                event_type = "触雷" if event["kind"] == "bomb_hit" else "命中"
                event_label = f"{HANDS.get(event['hand'], '')}{event_type}"
            color = DANGER if event["kind"] == "bomb_hit" else HIT
            axis.scatter(point[0], point[index], marker="*", color=color, edgecolor=PLOT, linewidth=.6,
                         s=95, label=event_label, zorder=6)
        axis.set_title(label, loc="left", color=IVORY, fontweight="bold", fontsize=11, pad=8, **typography)
        camera = "相机" if chinese else "Camera"
        axis.set_xlabel(f"{camera} X (m)", color=MUTED, fontsize=9, **typography)
        axis.set_ylabel(f"{camera} {'YZ'[index-1]} (m)", color=MUTED, fontsize=9, **typography)
        axis.tick_params(axis="both", colors=MUTED, labelsize=8)
        for spine in axis.spines.values():
            spine.set_color(EDGE)
        axis.set_aspect("equal", adjustable="datalim")
        axis.invert_yaxis()
        axis.legend(loc="best", prop=legend_font, facecolor=PANEL, edgecolor=EDGE,
                    labelcolor=IVORY, framealpha=.93, fancybox=False)
        axis.grid(color=EDGE, linewidth=.65, alpha=.85)
    return figure, axes


def draw_trial_clip(clip, path):
    figure, _ = trial_figure(clip)
    with Path(path).open("xb") as output:
        figure.savefig(output, format="png", dpi=160)


def draw_trial(report, path, round_number, target_id):
    draw_trial_clip(build_trial_clip(report, round_number, target_id), path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--why-3d", action="store_true")
    source.add_argument("--log", type=Path)
    source.add_argument("--recorded-case", type=Path, help="strictly replay a sealed log and extract a projection comparison")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--labels", type=Path, help="independent trial labels JSON; requires --log")
    parser.add_argument("--rgb-radius-px", type=float, help="add raw RGB wrist comparison with a fixed pixel tolerance")
    parser.add_argument("--tables-dir", type=Path, help="new directory for trial and summary CSVs; requires --labels")
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--target", type=int, default=2)
    args = parser.parse_args(argv)
    if (args.image or args.labels) and not args.log:
        parser.error("--image and --labels require --log")
    if args.tables_dir and not args.labels:
        parser.error("--tables-dir requires --labels")
    if args.rgb_radius_px is not None and (not args.labels or not _number(args.rgb_radius_px) or args.rgb_radius_px <= 0):
        parser.error("--rgb-radius-px requires --labels and a positive finite pixel tolerance")
    try:
        if args.recorded_case:
            revision = _file_hash(args.recorded_case)
            report = recorded_projection_case(compare_log(args.recorded_case))
            if revision != _file_hash(args.recorded_case):
                raise ValueError("The recording changed during replay")
            report["recording_sha256"] = revision
        else:
            report = synthetic_comparison() if args.why_3d else compare_log(args.log, include_rgb=args.rgb_radius_px is not None)
        if args.labels:
            report["comparison"] = evaluate_trials(report, json.loads(args.labels.read_text(encoding="utf-8-sig")),
                                                   rgb_radius_px=args.rgb_radius_px)
        if args.image:
            args.image.parent.mkdir(parents=True, exist_ok=True)
            draw_trial(report, args.image, args.round, args.target)
        if args.tables_dir:
            write_trial_tables(args.tables_dir, report["comparison"], report["source"])
        write_json_exclusive(args.output, report)
        return 0
    except (OSError, KeyError, TypeError, ValueError, ImportError) as exc:
        print(f"Intercept review: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
