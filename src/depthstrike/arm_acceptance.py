"""Run masked Astra replay and quantify the wrist pose actually sent to Unity."""

from collections import Counter, defaultdict
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np

from .arm_display import ArmDisplayController, FORECAST_LIMIT_S
from .arm_observations import ArmObservationStream
from .arm_sequences import find_gap_cases, hide_observation
from .config import AppConfig
from .recording import decode_intrinsics
from .types import ARM_JOINT_NAMES, Joint3D, Landmark, SkeletonFrame


MODES = ("all_channels", "depth_only")
_DYNAMIC_WRIST_STATES = {"predicted", "ray_guided"}


def _json_sha256(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _wrist_overrun(arm):
    return (arm is not None and arm["wrist_state"] in _DYNAMIC_WRIST_STATES
            and arm["measured_age_s"] > FORECAST_LIMIT_S + 1.e-9)


def _selected_cases(cases, limit):
    groups = defaultdict(list)
    for row in cases:
        groups[row["joint"], row["horizon_ms"], row["direction"]].append(row)
    starts = defaultdict(list)
    for group in groups.values():
        ids = np.linspace(0, len(group) - 1, min(len(group), limit), dtype=int)
        for index in ids:
            row = group[index]
            starts[row["start_frame_id"]].append(row)
    return starts


def _elbow_angle(shoulder, elbow, wrist):
    if shoulder is None or elbow is None or wrist is None:
        return None
    upper, lower = np.subtract(shoulder, elbow), np.subtract(wrist, elbow)
    denominator = np.linalg.norm(upper) * np.linalg.norm(lower)
    if denominator < 1.e-6:
        return None
    return float(np.degrees(np.arccos(np.clip(np.dot(upper, lower) / denominator, -1., 1.))))


def _probe_gap(controller, case, original, mode, initial_display):
    branch = controller.fork()
    target_name = case["joint"]
    side, joint = target_name.split("_", 1)
    initial_arm = initial_display.get(side)
    final_frame = case["end_frame_id"]
    overruns = []
    for frame_id in range(case["start_frame_id"] + 1, final_frame + 1):
        obs = hide_observation(original[frame_id], target_name, keep_image=mode == "depth_only")
        rendered = branch.update(obs).get(side)
        if _wrist_overrun(rendered):
            overruns.append({"frame_id": frame_id, "wrist_state": rendered["wrist_state"],
                             "wrist_measured_age_s": rendered["measured_age_s"]})
    reference = original[final_frame].joints
    truth = reference[target_name]
    state = rendered[f"{joint}_state"] if rendered else "unavailable"
    error = None if rendered is None else np.subtract(rendered[f"{joint}_m"], truth.xyz_m)
    supported = state in (_DYNAMIC_WRIST_STATES if joint == "wrist" else {"estimated"})
    angle_error = None
    half_interval = interval_hits = None
    if rendered is not None:
        parts = ("shoulder", "elbow", "wrist")
        actual_angle = _elbow_angle(*(rendered[f"{part}_m"] for part in parts))
        truth_angle = _elbow_angle(*(reference[f"{side}_{part}"].xyz_m for part in parts))
        if actual_angle is not None and truth_angle is not None:
            angle_error = abs(actual_angle - truth_angle)
        if joint == "wrist" and rendered["wrist_model_std_m"] is not None:
            interval = 1.645 * np.asarray(rendered["wrist_model_std_m"])
            half_interval = interval.tolist()
            interval_hits = (np.abs(error) <= interval).tolist()
    return {**case, "mask": mode, "state": state, "supported": supported,
            "distance_m": float(np.linalg.norm(error)) if error is not None else None,
            "absolute_z_m": float(abs(error[2])) if error is not None else None,
            "elbow_angle_error_deg": angle_error,
            "model_90pct_half_interval_xyz_m": half_interval,
            "model_90pct_interval_matches_xyz": interval_hits,
            "initial_wrist_state": initial_arm["wrist_state"] if initial_arm else "unavailable",
            "initial_wrist_measured_age_s": initial_arm["measured_age_s"] if initial_arm else None,
            "final_wrist_measured_age_s": rendered["measured_age_s"] if rendered else None,
            "masked_prediction_overruns": overruns, "masked_inference_error": branch.failure}


def _masked_diagnostics(cases, predictor, limit_per_group):
    selection_fields = ("sequence", "joint", "mask", "start_frame_id", "end_frame_id", "horizon_ms",
                        "elapsed_ms", "direction")
    selection = [{field: case[field] for field in selection_fields if field in case} for case in cases]
    overruns = [{**selected, **overrun} for selected, case in zip(selection, cases)
                for overrun in case["masked_prediction_overruns"]]
    return {
        "model_metadata_sha256": getattr(predictor, "metadata_hash", None),
        "cases_per_group": limit_per_group,
        "selected_cases_sha256": _json_sha256(selection),
        "masked_prediction_past_150ms": len(overruns),
        "masked_prediction_overruns": overruns,
        "masked_nonmeasured_wrist_start_cases": sum(
            case["joint"].endswith("_wrist") and case["initial_wrist_state"] != "measured"
            for case in cases
        ),
        "masked_inference_errors": sorted({case["masked_inference_error"] for case in cases
                                           if case["masked_inference_error"] is not None}),
    }


def _metrics(cases, *, directional=False):
    joints = defaultdict(list)
    for case in cases:
        direction = case["direction"] if directional else "all"
        joints[case["joint"], case["mask"], case["horizon_ms"], direction].append(case)
    result = []
    for (joint, mode, horizon, direction), values in sorted(joints.items()):
        eligible = [item for item in values if item["elapsed_ms"] <= FORECAST_LIMIT_S * 1000 + 1.e-6]
        positive = [item for item in eligible if item["supported"]]
        rendered_errors = [item["distance_m"] for item in eligible if item["distance_m"] is not None]
        thresholds = {100: (.90, .05), 150: (.75, .08)}.get(horizon) if joint.endswith("_wrist") else None
        coverage = len(positive) / len(eligible) if eligible else None
        error = float(np.quantile([item["distance_m"] for item in positive], .9)) if positive else None
        passed = None
        within_error = None
        if thresholds is not None:
            within_error = sum(item["distance_m"] <= thresholds[1] for item in positive)
        if thresholds is not None and len(eligible) >= 20:
            coverage_limit, error_limit = thresholds
            passed = coverage >= coverage_limit and error is not None and error <= error_limit
        elbow_errors = [item["elbow_angle_error_deg"] for item in positive if item["elbow_angle_error_deg"] is not None]
        depth_errors = [item["absolute_z_m"] for item in positive]
        intervals = [item["model_90pct_interval_matches_xyz"] for item in positive
                     if item["model_90pct_interval_matches_xyz"] is not None]
        widths = [item["model_90pct_half_interval_xyz_m"] for item in positive
                  if item["model_90pct_half_interval_xyz_m"] is not None]
        result.append({"joint": joint, "mask": mode, "horizon_ms": horizon, "direction": direction, "samples": len(values),
                       "within_predictive_window": len(eligible), "supported": len(positive),
                       "coverage": coverage, "position_error_p90_m": error,
                       "rendered_endpoints": len(rendered_errors),
                       "rendered_endpoint_error_p90_m": float(np.quantile(rendered_errors, .9)) if rendered_errors else None,
                       "supported_within_error_threshold": within_error,
                       "supported_within_error_threshold_rate": (within_error / len(eligible)
                                                                 if within_error is not None and eligible else None),
                       "endpoint_states": dict(Counter(item["state"] for item in eligible)),
                       "wrist_error_p90_m": error if joint.endswith("_wrist") else None,
                       "absolute_z_error_p90_m": float(np.quantile(depth_errors, .9)) if depth_errors else None,
                       "elbow_reference_samples": len(elbow_errors),
                       "elbow_angle_error_p95_deg": float(np.quantile(elbow_errors, .95)) if elbow_errors else None,
                       "model_90pct_interval_coverage_xyz": np.mean(intervals, axis=0).tolist() if intervals else None,
                       "model_90pct_interval_half_width_p50_xyz_m": np.median(widths, axis=0).tolist() if widths else None,
                       "passed": passed})
    return result


def _write_csv(path, rows, *, exclude=()):
    fields = [key for key in rows[0] if key not in exclude] if rows else ()
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def accept_arm_tracking(replay, predictor, gap_clip, output, *, limit_per_group=24, assembly_sha256=None):
    if gap_clip["input_hashes"] != replay.hashes:
        raise ValueError(f"{replay.clip_id}: gap manifest was generated from a different recording")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    sequence = {obs.frame_id: obs for _, obs in replay.observations() if obs is not None}
    starts = _selected_cases(gap_clip["cases"], limit_per_group)
    controller = ArmDisplayController(predictor)
    rows, masked, reacquired = [], [], []
    first_return = {}
    histogram = Counter()
    predicted_beyond_horizon = 0
    for frame_id, observation in sequence.items():
        display = controller.update(observation)
        for side in ("left", "right"):
            arm = display.get(side)
            wrist = observation.joints[f"{side}_wrist"]
            state = arm["wrist_state"] if arm else "unavailable"
            histogram[side, state] += 1
            if _wrist_overrun(arm):
                predicted_beyond_horizon += 1
            rows.append({"frame_id": frame_id, "timestamp_s": observation.timestamp_s, "side": side,
                         "wrist_state": state, "depth_reason": wrist.reason,
                         "measured_xyz_m": wrist.xyz_m, "display_xyz_m": arm["wrist_m"] if arm else None,
                         "shoulder_xyz_m": arm["shoulder_m"] if arm else None,
                         "elbow_xyz_m": arm["elbow_m"] if arm else None,
                         "measured_age_s": arm["measured_age_s"] if arm else None})
            if wrist.xyz_m is not None and state == "reacquiring":
                first_return.setdefault(side, (frame_id, observation.timestamp_s))
            elif side in first_return:
                first_frame, timestamp = first_return.pop(side)
                reacquired.append({"side": side, "candidate_frame_id": first_frame,
                                   "end_frame_id": frame_id,
                                   "confirmation_ms": 1000. * (observation.timestamp_s - timestamp),
                                   "confirmed": state == "measured"})
        for case in starts.get(frame_id, ()):
            for mode in MODES:
                hidden = sequence[case["end_frame_id"]].joints[case["joint"]]
                if mode == "depth_only" and hidden.uv is None:
                    continue
                masked.append(_probe_gap(controller, case, sequence, mode, display))
    metrics = _metrics(masked)
    scope = "Historic Astra wrist positions are known only at accepted measurement frames."
    summary = {"clip": replay.clip_id, "source": scope, "input_hashes": replay.hashes,
               "model_sha256": predictor.model_hash, "frames": len(sequence), "masked_cases": len(masked),
               "gap_manifest_sha256": _json_sha256(gap_clip),
               "unity_assembly_sha256": assembly_sha256,
               "config_sha256": hashlib.sha256(json.dumps(replay.config.to_dict(), sort_keys=True).encode()).hexdigest(),
               "states": {f"{side}/{state}": count for (side, state), count in sorted(histogram.items())},
               "prediction_past_150ms": predicted_beyond_horizon, "accuracy": metrics,
               "directional_accuracy": _metrics(masked, directional=True),
               "failed_gates": [row for row in metrics if row["passed"] is False],
               "failure_frames": sorted({row["end_frame_id"] for row in masked
                                         if row["joint"].endswith("_wrist") and row["supported"]
                                         and row["horizon_ms"] in (100, 150)
                                         and row["distance_m"] > {100: .05, 150: .08}[row["horizon_ms"]]}),
               "reacquisition_events": len(reacquired),
               "inference_error": controller.failure}
    summary.update(_masked_diagnostics(masked, predictor, limit_per_group))
    _write_csv(output / f"{replay.clip_id}-joints.csv", rows)
    _write_csv(output / f"{replay.clip_id}-gaps.csv", masked, exclude=("retained_joint_names",))
    _write_csv(output / f"{replay.clip_id}-reacquisition.csv", reacquired)
    (output / f"{replay.clip_id}-report.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return {key: summary[key] for key in ("clip", "frames", "masked_cases", "prediction_past_150ms",
                                         "masked_prediction_past_150ms", "masked_nonmeasured_wrist_start_cases",
                                         "failed_gates")}


def _rapid_reference(times, positions, uv, intrinsics):
    stream = ArmObservationStream(AppConfig(min_depth_m=.65))
    result = {}
    for i, (stamp, samples, pixels) in enumerate(zip(times, positions, uv)):
        points, landmarks = {}, {}
        for name, xyz, (u, v) in zip(ARM_JOINT_NAMES, samples, pixels):
            if 0 <= u < 1 and 0 <= v < 1:
                landmarks[name] = Landmark(float(u), float(v), .99)
                if xyz[2] >= .65:
                    points[name] = Joint3D(xyz, .99, depth_quality=.99)
        frame = SkeletonFrame(i, float(stamp), points)
        result[i] = stream.update(frame, landmarks, intrinsics)
    return result


def _rapid_cases(observations, times, positions):
    dt = np.diff(times)
    candidates = []
    for instance in find_gap_cases(list(observations.values()), horizons_ms=(50, 100, 150),
                                   joints=("left_wrist", "right_wrist")):
        joint_index = ARM_JOINT_NAMES.index(instance.joint)
        start, end = instance.start_index, instance.end_index
        delta = np.diff(positions[start:end + 1, joint_index], axis=0) / dt[start:end, None]
        peak = float(np.max(np.linalg.norm(delta, axis=-1)))
        reversed_z = np.min(delta[:, 2]) < -.45 and np.max(delta[:, 2]) > .45
        if peak < 1.5 and not reversed_z:
            continue
        case = asdict(instance)
        case["start_frame_id"] = case.pop("start_index")
        case["end_frame_id"] = case.pop("end_index")
        case["peak_reference_speed_m_s"] = peak
        case["depth_direction_reversed"] = bool(reversed_z)
        candidates.append(case)
    return candidates


def accept_rapid_arms(manifest, predictor, output, *, limit_per_group=12):
    path = Path(manifest)
    manifest_bytes = path.read_bytes()
    data = json.loads(manifest_bytes)
    names = tuple(data["joints"])
    speed = data.get("synthetic_arm_speed")
    if (names != ARM_JOINT_NAMES or data["unit"] != "m" or
            not isinstance(speed, (int, float)) or not np.isfinite(speed) or speed <= 1):
        raise ValueError("Rapid arm validation expects a metric synthetic motion manifest with arm speed above 1")
    camera = decode_intrinsics(data["intrinsics"])
    rows, speeds = [], []
    test_clips = [entry for entry in data["clips"] if entry["split"] == "test"]
    for entry in test_clips:
        raw_file = path.parent / entry["file"]
        if hashlib.sha256(raw_file.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Rapid arm sequence digest mismatch: {raw_file.name}")
        with np.load(raw_file, allow_pickle=False) as npz:
            times, positions, uv = npz["t_s"], npz["positions_m"], npz["uv"]
        speeds.extend((np.linalg.norm(np.diff(positions[:, (2, 5)], axis=0), axis=-1) / np.diff(times)[:, None]).ravel())
        observations = _rapid_reference(times, positions, uv, camera)
        starts = _selected_cases(_rapid_cases(observations, times, positions), limit_per_group)
        controller = ArmDisplayController(predictor)
        for index, observation in observations.items():
            display = controller.update(observation)
            for case in starts.get(index, ()):
                for mode in MODES:
                    result = _probe_gap(controller, case, observations, mode, display)
                    rows.append({"sequence": entry["sequence"], **result})
    if not rows:
        raise ValueError("The frozen test set contains no fast wrist gaps")
    report = {"scope": "Analytic metric ground truth with fast wrist reaches and direction changes",
              "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(), "model_sha256": predictor.model_hash,
              "arm_speed_scale": speed, "clips": len(test_clips), "masked_cases": len(rows),
              "wrist_speed_p95_m_s": float(np.quantile(speeds, .95)),
              "wrist_speed_max_m_s": float(max(speeds)),
              "direction_reversals_within_gap": sum(row["depth_direction_reversed"] for row in rows),
              "depth_reversal_accuracy": _metrics([row for row in rows if row["depth_direction_reversed"]]),
              "no_depth_reversal_accuracy": _metrics([row for row in rows if not row["depth_direction_reversed"]]),
              "accuracy": _metrics(rows)}
    report.update(_masked_diagnostics(rows, predictor, limit_per_group))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "rapid-gaps.csv", rows)
    (output / "rapid-report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report
