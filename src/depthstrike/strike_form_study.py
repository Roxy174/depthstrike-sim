"""Fit and audit an incoming-bird action template on separately labelled rounds."""

import argparse
from collections import Counter
from contextlib import closing
from hashlib import file_digest
import json
from pathlib import Path
import sys

import numpy as np

from .intercept_log import TRACK_BREAK_ACTIONS, read_log
from .motion_challenge import write_json_exclusive
from .strike_form import (_number, _observed, _ordered_pair, _phase_features, _point, _score, _unit,
                          analyze_strike_log, validate_template_profile)


LABELS = {"close", "deviation", "unclear"}
HANDS = {"left", "right"}


def _key(row):
    return row["round"], row["target_id"], row["hand"]


def _sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def review_catalog(path):
    """Identify review clips without exposing points, features or predicted grades."""
    revision = _sha(path)
    rows = analyze_strike_log(path)["assessments"]
    if revision != _sha(path):
        raise ValueError("Recording changed during review")
    return {"recording_sha256": revision, "trials": [
        {"round": row["round"], "target_id": row["target_id"], "hand": row["hand"],
         "frame_id": row["frame_id"], "contact_s": row["impact_s"],
         "review_start_s": max(0., row["impact_s"] - .60), "review_end_s": row["impact_s"] + .30,
         "ratings": [None, None]}
        for row in rows
    ]}


def calibrate_guard(path, first, last, reaches, *, up=None):
    """Measure each arm in an explicitly selected stable standing frame interval."""
    if first < 0 or last <= first or not reaches or set(reaches) - HANDS:
        raise ValueError("Select an inclusive static frame interval and at least one measured reach")
    if any(not _number(value) or value <= 0 for value in reaches.values()):
        raise ValueError("Comfortable shoulder-to-wrist reach must be positive in metres")
    revision = _sha(path)
    rows = []
    with closing(read_log(path)) as stream:
        max_gap = next(stream).get("config", {}).get("max_track_gap_s", .12)
        for row in stream:
            if row["frame_id"] > last:
                break
            if row["frame_id"] >= first:
                rows.append(row)
    if (len(rows) < 5 or rows[0]["frame_id"] != first or rows[-1]["frame_id"] != last
            or len(rows) != last - first + 1):
        raise ValueError("Select at least five consecutive original guard frames")
    if (any(not _number(row.get("timestamp_s")) for row in rows)
            or any(not 0 < b["timestamp_s"] - a["timestamp_s"] <= max_gap
                   or not TRACK_BREAK_ACTIONS.isdisjoint(b.get("actions", ())) for a, b in zip(rows, rows[1:]))):
        raise ValueError("The guard interval crosses a timestamp or input break")
    if revision != _sha(path):
        raise ValueError("Recording changed during calibration")
    if up is not None:
        point = _point(up)
        vertical = _unit(point) if point is not None else None
        vertical_source = "supplied_reference"
    else:
        names = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")
        torso = []
        for row in rows:
            joints = [_observed(row.get("raw_joints", {}).get(name)) for name in names]
            if all(joint is not None for joint in joints):
                direction = _unit(joints[0] + joints[1] - joints[2] - joints[3])
                if direction is not None:
                    torso.append(direction)
        vertical = _unit(np.median(torso, axis=0)) if len(torso) >= max(5, .70 * len(rows)) else None
        if vertical is not None and np.quantile(np.dot(torso, vertical), .10) < np.cos(np.deg2rad(12)):
            vertical = None
        vertical_source = "observed_shoulders_and_hips"
    if vertical is None:
        raise ValueError("No stable body-up reference in the guard frames. Supply an independently measured up vector.")
    calibrations, observed = {}, {}
    for hand, reach in sorted(reaches.items()):
        positions = []
        for row in rows:
            raw = row.get("raw_joints", {})
            joints = [_observed(raw.get(f"{hand}_{name}")) for name in ("shoulder", "elbow", "wrist")]
            if all(joint is not None for joint in joints):
                positions.append(joints)
        if len(positions) < max(5, .70 * len(rows)):
            raise ValueError(f"Too few observed {hand} shoulder, elbow and wrist samples in guard frames")
        points = np.asarray(positions)
        spread = np.linalg.norm(points - np.median(points, axis=0), axis=-1)
        if np.max(np.quantile(spread, .90, axis=0)) > .04:
            raise ValueError(f"The {hand} arm moved during the guard interval")
        lengths = np.linalg.norm(np.diff(points, axis=1), axis=-1)
        upper, forearm = np.median(lengths, axis=0)
        if not (.05 <= upper <= .65 and .05 <= forearm <= .65):
            raise ValueError(f"Implausible measured {hand} arm lengths in guard frames")
        # A shoulder-to-wrist chord cannot exceed the two arm segments.
        # Allow 2 cm for locating the landmarks with the camera and by hand.
        if reach > upper + forearm + .02:
            raise ValueError(f"Measured {hand} reach exceeds the observed arm segments. Check elbow and wrist placement.")
        calibrations[hand] = {"upper_arm_m": float(upper), "forearm_m": float(forearm),
                              "reach_m": reach, "up": vertical.tolist()}
        observed[hand] = len(positions)
    return {"recording_sha256": revision, "frame_interval": [first, last], "up_source": vertical_source,
            "observed_frames": observed, "calibrations": calibrations}


def _read_sessions(manifest, directory):
    sessions = manifest["sessions"]
    scope = manifest["scope"]
    if scope not in ("personal", "cohort") or not isinstance(sessions, list) or not sessions:
        raise ValueError("Declare a personal or cohort study with whole fit and holdout rounds")
    seen_ids, seen_hashes = set(), set()
    people = {"fit": set(), "holdout": set()}
    prepared = []
    for item in sessions:
        session, participant, split = (item[key] for key in ("id", "participant", "split"))
        if (not isinstance(session, str) or not session.strip() or session in seen_ids
                or not isinstance(participant, str) or not participant.strip() or split not in people):
            raise ValueError("Each session needs a unique ID, participant and fit/holdout split")
        seen_ids.add(session)
        people[split].add(participant)
        entry = directory / item["recording"]
        revision = _sha(entry)
        if revision in seen_hashes:
            raise ValueError("A recording, including a copied recording, can appear only once")
        seen_hashes.add(revision)
        if item.get("recording_sha256") != revision:
            raise ValueError(f"Review labels do not match the frozen recording for {session}")
        calibrations = item["calibrations"]
        if isinstance(calibrations, str):
            guard = json.loads((directory / calibrations).read_text(encoding="utf-8-sig"))
            if guard["recording_sha256"] != revision:
                raise ValueError(f"Guard calibration does not match the frozen recording for {session}")
            calibrations = guard["calibrations"]
        if not isinstance(calibrations, dict):
            raise ValueError(f"Calibration for {session} must be a mapping or a guard record")
        validate_template_profile(None, calibrations)
        labels = {}
        for label in item["trials"]:
            ratings = label["ratings"]
            key = _key(label)
            if (type(key[0]) is not int or type(key[1]) is not int or key[2] not in HANDS or key in labels
                    or not isinstance(ratings, list) or len(ratings) != 2
                    or any(value is not None and value not in LABELS for value in ratings)):
                raise ValueError(f"Invalid or duplicate trial labels in {session}")
            labels[key] = ratings
        prepared.append((session, participant, split, entry, revision, calibrations, labels))
    if not all(people.values()):
        raise ValueError("Specify separate fit and holdout recordings")
    if scope == "personal" and len(people["fit"] | people["holdout"]) != 1:
        raise ValueError("A personal template uses separate recordings of one participant")
    if scope == "cohort" and people["fit"] & people["holdout"]:
        raise ValueError("Cohort participants must be disjoint across fit and holdout")
    return prepared


def _reference(ratings):
    if None in ratings:
        return None, "unlabelled"
    if ratings[0] != ratings[1]:
        return None, "disagreement"
    return (None, "unclear") if ratings[0] == "unclear" else (ratings[0], "agreed")


def _criteria(manifest):
    values = manifest["criteria"]
    personal = manifest["scope"] == "personal"
    criteria = {"near_score_min": values["near_score_min"],
                "coverage_min": values.get("coverage_min", .80), "agreement_min": values.get("agreement_min", .80),
                "holdout_people_min": values.get("holdout_people_min", 1 if personal else 3),
                "per_label_per_person_min": values.get("per_label_per_person_min", 1 if personal else 5)}
    for key, maximum in (("near_score_min", 100.), ("coverage_min", 1.), ("agreement_min", 1.)):
        value = criteria[key]
        if not _number(value) or not 0 < value <= maximum:
            raise ValueError(f"Invalid prespecified {key}")
    for key in ("holdout_people_min", "per_label_per_person_min"):
        if type(criteria[key]) is not int or criteria[key] < 1:
            raise ValueError(f"Invalid prespecified {key}")
    return criteria


def _fit_template(manifest, training, *, all_astra):
    bounds = {key: manifest[key] for key in ("target_height_range", "target_distance_range")}
    if not training:
        return None
    bands = {}
    for key in training[0]:
        noise, falloff = manifest["noise_half_width"][key], manifest["falloff"][key]
        if not _number(noise) or noise <= 0 or not _number(falloff) or falloff <= 0:
            raise ValueError(f"Positive noise floor and falloff required for {key}")
        low, center, high = np.quantile([trial[key] for trial in training], [.10, .50, .90], axis=0)
        bands[key] = {"lower": np.minimum(low, center - noise).tolist(),
                      "upper": np.maximum(high, center + noise).tolist(), "falloff": falloff}
    template = {"version": manifest["version"], "evidence": "personal_reference" if all_astra else "synthetic_reference",
                "tolerance_source": "fit close consensus q10–q90 widened to the declared noise floor",
                "bands": bands, **bounds}
    validate_template_profile(template, None)
    return template


def _trace_session(manifest, prepared):
    session, participant, split, path, revision, calibrations, labels = prepared
    with closing(read_log(path)) as source:
        capture = next(source).get("source", {}).get("capture_backend")
    assessed = analyze_strike_log(path, calibrations=calibrations, include_geometry=True)["assessments"]
    if revision != _sha(path):
        raise ValueError(f"Recording changed during study for {session}")
    if set(labels) - {_key(row) for row in assessed}:
        raise ValueError(f"At least one labelled trial is missing from {session}")
    cases = []
    for row in assessed:
        round_number, target, hand = _key(row)
        reference, label_status = _reference(labels.get(_key(row), [None, None]))
        height, distance = row.get("target_height_ratio"), row.get("target_distance_ratio")
        calibration = (calibrations or {}).get(hand)
        phases = row["phase_samples"]
        reason = None
        if not phases:
            reason = row["reason"]
        elif calibration is None or height is None or distance is None:
            reason = "missing_calibration"
        elif not (manifest["target_height_range"][0] <= height <= manifest["target_height_range"][1]
                  and manifest["target_distance_range"][0] <= distance <= manifest["target_distance_range"][1]):
            reason = "target_outside_template"
        trial = {"session": session, "participant": participant, "split": split,
                 "round": round_number, "target_id": target, "hand": hand,
                 "frame_id": row["frame_id"], "contact_s": row["impact_s"], "label_status": label_status,
                 "reference": reference, "reason": reason}
        cases.append((trial, phases, calibration))
    source = {"session": session, "participant": participant, "split": split, "recording_sha256": revision,
              "capture_backend": capture, "calibrations": calibrations}
    return source, cases


def evaluate_study(manifest, directory):
    """Freeze bands on fit sessions, then compare predictions with blinded holdout ratings."""
    prepared = _read_sessions(manifest, directory)
    criteria = _criteria(manifest)
    for key in ("target_height_range", "target_distance_range"):
        if not _ordered_pair(manifest[key]):
            raise ValueError(f"Declare an ordered {key} before fitting")
    sources, cases, training = [], [], []
    for session in prepared:
        source, trials = _trace_session(manifest, session)
        sources.append(source)
        cases.extend(trials)
        training.extend(_phase_features(phases, calibration["upper_arm_m"])
                        for row, phases, calibration in trials
                        if row["split"] == "fit" and row["reference"] == "close" and row["reason"] is None)
    all_astra = all(source["capture_backend"] == "openni2_astra_uvc" for source in sources)
    template = _fit_template(manifest, training, all_astra=all_astra)
    holdout = [row for row, _, _ in cases if row["split"] == "holdout"]
    labels = Counter(row["label_status"] for row in holdout)
    rated = [row for row in holdout if row["reference"] is not None]
    graded = []
    for row, phases, calibration in cases:
        if row["split"] == "holdout" and row["reason"] is None:
            if template is None:
                row["reason"] = "no_fitted_template"
                continue
            score, _ = _score(phases, template, calibration)
            row["score"] = score
            row["predicted"] = "close" if score >= criteria["near_score_min"] else "deviation"
            if row["reference"] is not None:
                graded.append(row)
    coverage = len(graded) / len(rated) if rated else None
    agreement = sum(row["reference"] == row["predicted"] for row in graded) / len(graded) if graded else None
    people = sorted({source["participant"] for source in sources if source["split"] == "holdout"})
    counts = Counter((row["participant"], row["reference"]) for row in rated)
    enough = len(people) >= criteria["holdout_people_min"] and all(
        counts[person, label] >= criteria["per_label_per_person_min"]
        for person in people for label in ("close", "deviation"))
    passed = (enough and coverage is not None and coverage >= criteria["coverage_min"]
              and agreement is not None and agreement >= criteria["agreement_min"])
    if passed and all_astra and manifest["scope"] == "cohort":
        template["evidence"] = "validated"
    return {"scope": manifest["scope"], "criteria": criteria, "sources": sources, "template": template,
            "fit_close_trials": len(training), "holdout": {
                "trials": len(holdout), "label_status": dict(labels), "rated": len(rated), "graded": len(graded),
                "coverage": coverage, "agreement": agreement, "minimum_sample_counts_met": enough,
                "criteria_passed": passed, "counts_by_person": {person: {label: counts[person, label]
                    for label in ("close", "deviation")} for person in people},
                "confusion": {label: {guess: sum(row["reference"] == label and row["predicted"] == guess
                    for row in graded) for guess in ("close", "deviation")} for label in ("close", "deviation")},
                "unscorable_by_hand": {hand: dict(Counter(row["reason"] for row in rated
                    if row["hand"] == hand and row["reason"])) for hand in sorted(HANDS)},
            }, "trials": [row for row, _, _ in cases]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    catalog = subcommands.add_parser("catalog", help="export anonymous clip references for two independent raters")
    catalog.add_argument("recording", type=Path)
    catalog.add_argument("--output", type=Path, required=True)
    guard = subcommands.add_parser("calibrate", help="measure arm lengths from a recorded stable standing interval")
    guard.add_argument("recording", type=Path)
    guard.add_argument("--first-frame", type=int, required=True)
    guard.add_argument("--last-frame", type=int, required=True)
    guard.add_argument("--left-reach", type=float, help="measured comfortable shoulder-to-wrist distance in metres")
    guard.add_argument("--right-reach", type=float, help="measured comfortable shoulder-to-wrist distance in metres")
    guard.add_argument("--up", type=float, nargs=3, help="use an independent camera-space up direction if hips are cropped")
    guard.add_argument("--output", type=Path, required=True)
    study = subcommands.add_parser("study", help="fit and evaluate a sealed session manifest")
    study.add_argument("manifest", type=Path)
    study.add_argument("--output", type=Path, required=True)
    study.add_argument("--profile-for", help="session ID supplying the active player's calibration")
    study.add_argument("--profile-output", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "catalog":
            write_json_exclusive(args.output, review_catalog(args.recording))
            return 0
        if args.command == "calibrate":
            reaches = {hand: value for hand, value in (("left", args.left_reach), ("right", args.right_reach))
                       if value is not None}
            result = calibrate_guard(args.recording, args.first_frame, args.last_frame, reaches, up=args.up)
            write_json_exclusive(args.output, result)
            return 0
        if bool(args.profile_for) != bool(args.profile_output):
            raise ValueError("Use --profile-for and --profile-output together")
        manifest = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
        report = evaluate_study(manifest, args.manifest.parent)
        write_json_exclusive(args.output, report)
        if args.profile_for:
            session = next((row for row in report["sources"] if row["session"] == args.profile_for), None)
            if session is None or report["template"] is None or not session["calibrations"]:
                raise ValueError("Profile export needs a fitted template and a calibrated session")
            write_json_exclusive(args.profile_output, {"template": report["template"],
                                                        "calibrations": session["calibrations"]})
        return 0
    except (KeyError, TypeError, ValueError, OSError) as exc:
        print(f"Strike form study: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
