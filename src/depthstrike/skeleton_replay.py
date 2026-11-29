"""Export the recorded upper body and outcomes for Unity's 3D replay viewer."""

import argparse
from contextlib import closing
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

from .config import AppConfig
from .intercept_log import TRACK_BREAK_ACTIONS, read_log
from .strike_form import analyze_strike_frames


HANDS = ("left", "right")
JOINTS = ("shoulder", "elbow", "wrist")
UNTRACKED_STATUSES = {"PAUSED", "TRACKING LOST", "WAITING FOR CAMERA"}
INVISIBLE_STATUSES = {"CALIBRATING", "PRACTICE", "FINISHED", "WAITING FOR CAMERA"}
MISSING_STATES = {"missing", "unavailable", "lost"}


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _position(value):
    if isinstance(value, list) and len(value) == 3 and all(map(_number, value)):
        return value
    return None


def _point(value, state):
    position = _position(value)
    if position is None or state in MISSING_STATES:
        return None
    return {"p": position, "state": state}


def _raw_point(joint):
    state = joint.get("provenance") or "observed"
    if state == "predicted" or joint.get("invalid_reason"):
        return None
    return _point(joint.get("position"), state)


def _arms(row, detail):
    raw_joints = row.get("raw_joints") or {}
    arm_display = row.get("arm_display") or {}
    scored = row.get("observed") or {}
    arms, observed, centers = {}, {}, {}
    for side in HANDS:
        displayed = arm_display.get(side) or {}
        raw_arm = observed[side] = {}
        display_arm = arms[side] = {}
        scored_point = _raw_point(scored.get(side) or {})
        for joint in JOINTS:
            name = f"{side}_{joint}"
            state_field, point_field = f"{joint}_state", f"{joint}_m"
            raw_arm[joint] = _raw_point(raw_joints.get(name) or {})
            if joint == "wrist" and name not in raw_joints and "interaction_centers" not in detail:
                raw_arm[joint] = scored_point
            display_arm[joint] = raw_arm[joint]
            if point_field in displayed or state_field in displayed:
                display_arm[joint] = _point(displayed.get(point_field), displayed.get(state_field) or "estimated")

        anchor = (row.get("fist_anchors") or {}).get(side) or {}
        raw_arm["fist"] = (_point(anchor.get("center_m"), "hand_surface")
                           if anchor.get("frame_id") == row["frame_id"] else None)
        if "interaction_centers" in detail:
            center = (detail.get("interaction_centers") or {}).get(side)
            source = (detail.get("interaction_sources") or {}).get(side) or "observed"
            interaction = _point(center, source)
        else:
            interaction = scored_point
        centers[side] = interaction["p"] if interaction is not None else None
        # Legacy logs can record the wrist as their only measured point.
        display_arm["fist"] = interaction if "interaction_centers" in detail else None
    return arms, observed, centers


def _bird(row, status, radius, resolved):
    target = row.get("active_target")
    if not target or status in INVISIBLE_STATUSES or target.get("id") in resolved:
        return None
    position = _position(target.get("position"))
    if position is None or type(target.get("id")) is not int:
        return None
    return {"p": position, "radius": radius, "id": target["id"], "kind": target.get("kind") or "red"}


def _lerp(a, b, fraction):
    return [x + fraction * (y - x) for x, y in zip(a, b)]


def _nearest_sample(current, previous=None):
    time, hand, bird, fist = current
    if previous is not None:
        old_time, _, old_bird, old_fist = previous
        start = [w - p for w, p in zip(old_fist, old_bird)]
        step = [w - p - d for w, p, d in zip(fist, bird, start)]
        speed_sq = sum(value * value for value in step)
        if speed_sq > 0:
            fraction = max(0., min(1., -sum(a * b for a, b in zip(start, step)) / speed_sq))
            time = old_time + fraction * (time - old_time)
            bird = _lerp(old_bird, bird, fraction)
            fist = _lerp(old_fist, fist, fraction)
    return (math.dist(bird, fist), time, hand, bird, fist)


def _entry(t, number, target_id, kind, hand, position, fist):
    return {"t": t, "round": number, "target_id": target_id, "kind": kind,
            "hand": hand, "position": position, "fist": fist}


def _form_key(value):
    return (value.get("round"), value.get("frame_id"), value.get("target_id"), value.get("hand"))


def _elbow_height(sample):
    height = sample.get("elbow_height")
    if _number(height):
        return height
    if _number(sample.get("elbow_height_m")):
        shoulder, elbow = _position(sample.get("shoulder_m")), _position(sample.get("elbow_m"))
        length = math.dist(shoulder, elbow) if shoulder and elbow else 0.
        if length > 0.:
            return sample["elbow_height_m"] / length
    return None


def _curve_points(samples, values, impact, max_gap):
    points, previous = [], None
    for sample, value in zip(samples, values):
        stamp = sample.get("timestamp_s")
        if not (_number(stamp) and stamp < impact and _number(value)):
            previous = None
            continue
        points.append({"before_s": impact - stamp, "value": value,
                       "connected": previous is not None and 0. < stamp - previous <= max_gap})
        previous = stamp
    return points


def _form_payload(assessment, max_gap):
    status = assessment["status"]
    score = assessment.get("score")
    coverage = assessment.get("coverage")
    samples = assessment.get("samples") or ()
    phases = assessment.get("phase_samples") or ()
    angles = [sample.get("elbow_angle_deg") for sample in samples]
    heights = [_elbow_height(sample) for sample in samples]
    deviations = [sample.get("deviation") for sample in phases]
    payload = {
        "eligible": status != "unavailable",
        "status": status,
        "reason": assessment.get("reason") or "",
        "quality_score": round(score) if _number(score) else -1,
        "bonus": assessment.get("bonus_points") or 0,
        "elbow_angle_deg": [value for value in angles if _number(value)],
        "elbow_height_ratio": [value for value in heights if _number(value)],
        "path_deviation_ratio": [value for value in deviations if _number(value)],
        "coverage": coverage if _number(coverage) else 0.,
        "subscores": assessment.get("subscores"),
    }
    impact = assessment.get("impact_s")
    if _number(impact):
        onset = assessment.get("onset_s")
        joint_coverage = assessment.get("joint_coverage")
        curve = {
            "angles": _curve_points(samples, angles, impact, max_gap),
            "heights": _curve_points(samples, heights, impact, max_gap),
            # The path feature is evaluated at discrete scoring phases.
            "deviations": _curve_points(phases, deviations, impact, 0.),
            "onset_before_s": impact - onset if _number(onset) and onset < impact else 0.,
            "joint_coverage": joint_coverage if _number(joint_coverage) else 0.,
        }
        if curve["angles"] or curve["heights"] or curve["deviations"]:
            payload["curve"] = curve
    return payload


def _hit(row, event, detail, frame, previous, centers, prior_centers, source_t):
    target_id = event["target_id"]
    bird = previous["bird"] if previous and not frame["break_before"] else None
    hand = event.get("hand")
    stamp = event.get("timestamp_s")
    offset = stamp - source_t if _number(stamp) else 0.
    t = max(0., min(frame["t"], frame["t"] + offset))
    fist = None
    if (bird is not None and bird["id"] == target_id and previous["status"] == "RUNNING"
            and frame["status"] in ("RUNNING", "FINISHED") and previous["t"] <= t
            and centers.get(hand) is not None and prior_centers.get(hand) is not None):
        fraction = (t - previous["t"]) / (frame["t"] - previous["t"])
        fist = _lerp(prior_centers[hand], centers[hand], fraction)
    active = row.get("active_target") or {}
    known_bomb = ((active.get("id") == target_id and active.get("kind") == "bomb")
                  or (bird is not None and bird["id"] == target_id and bird["kind"] == "bomb"))
    kind = detail.get("event_kind") or event.get("kind") or ("bomb_hit" if known_bomb else "hit")
    return _entry(t, frame["round"], target_id, kind, hand, _position(detail.get("contact_position")), fist)


def _miss(detail, frame, previous, prior_centers, closest, target_id, source_t):
    sample = closest.get(target_id)
    boundaries = detail.get("boundary_samples") or {detail.get("hand"): detail.get("boundary_sample")}
    for hand, boundary in boundaries.items():
        if hand not in HANDS or not boundary or boundary.get("id") != target_id:
            continue
        bird = _position(boundary.get("bird"))
        fist = _position(boundary.get("wrist"))
        stamp = boundary.get("timestamp_s")
        if bird is None or fist is None or not _number(stamp):
            continue
        t = frame["t"] + (stamp - source_t)
        if frame["break_before"] or not previous["t"] < t <= frame["t"]:
            continue
        prior = previous["bird"]
        start = ((previous["t"], hand, prior["p"], prior_centers[hand])
                 if prior and prior["id"] == target_id and prior_centers[hand] is not None else None)
        candidate = _nearest_sample((t, hand, bird, fist), start)
        if sample is None or candidate[:2] < sample[:2]:
            sample = candidate
    if sample is None:
        sample = (None, frame["t"], detail.get("hand"), None, None)
    _, t, hand, bird, fist = sample
    return _entry(t, frame["round"], target_id, "miss", hand, bird, fist)


def load_skeleton_replay(path):
    """Read a complete recorded prefix and preserve camera-space metres and source frame IDs."""
    frames, events, rows = [], [], []
    pending_forms = {}
    resolved, closest = set(), {}
    number, previous, previous_stamp, prior_centers = 1, None, None, None
    t = 0.
    with closing(read_log(path, allow_incomplete_tail=True)) as stream:
        config = next(stream).get("config") or {}
        max_gap = config.get("max_track_gap_s", AppConfig.max_track_gap_s)
        radius = config.get("target_radius_m", AppConfig.target_radius_m)
        if not (_number(max_gap) and max_gap > 0 and _number(radius) and radius > 0):
            raise ValueError("Invalid intercept replay gap or target radius")
        for row in stream:
            stamp = row.get("timestamp_s")
            if not _number(stamp):
                raise ValueError(f"Invalid input timestamp at frame {row['frame_id']}")
            dt = stamp - previous_stamp if previous_stamp is not None else 0.
            # Rebase a source clock rollback at the last displayed instant.
            t += max(0., dt)
            detail = row.get("round") or {}
            actions = row.get("actions") or ()
            status = row.get("status") or "UNKNOWN"
            reset = "reset" in actions or "recalibrate" in actions
            number = detail.get("round", number + (reset and previous is not None))
            if type(number) is not int:
                raise ValueError(f"Invalid round number at frame {row['frame_id']}")
            new_round = previous is None or number != previous["round"] or reset
            if new_round:
                resolved.clear()
                closest.clear()
            split = (new_round or not 0. < dt <= max_gap or row["frame_id"] != previous["id"] + 1
                     or not TRACK_BREAK_ACTIONS.isdisjoint(actions)
                     or (status != previous["status"]
                         and (status in UNTRACKED_STATUSES or previous["status"] in UNTRACKED_STATUSES)))
            arms, observed, centers = _arms(row, detail)
            bird = _bird(row, status, radius, resolved)
            frame = {"t": t, "round": number, "id": row["frame_id"], "break_before": split,
                     "status": status, "arms": arms, "observed": observed, "bird": bird}
            recorded_events = row.get("events") or ()
            assessment = (detail.get("strike_form") or {}).get("assessment")
            for event in recorded_events:
                target_id = event["target_id"]
                if target_id not in resolved:
                    hit = _hit(row, event, detail, frame, previous, centers, prior_centers, stamp)
                    hit["radius"] = radius
                    key = (number, frame["id"], target_id, hit["hand"])
                    if hit["kind"] == "hit":
                        if assessment and _form_key(assessment) == key:
                            hit["form"] = _form_payload(assessment, max_gap)
                        elif detail.get("incoming_balls"):
                            pending_forms[key] = hit
                    events.append(hit)
                    resolved.add(target_id)
            for target_id in detail.get("missed") or ():
                if target_id not in resolved:
                    events.append(_miss(detail, frame, previous, prior_centers, closest, target_id, stamp))
                    resolved.add(target_id)
            if bird is not None and bird["id"] in resolved:
                frame["bird"] = None
            elif bird is not None and status == "RUNNING":
                target_id = bird["id"]
                prior = previous["bird"] if not split and previous["status"] == "RUNNING" else None
                for hand, fist in centers.items():
                    if fist is None:
                        continue
                    start = ((previous["t"], hand, prior["p"], prior_centers[hand])
                             if prior and prior["id"] == target_id and prior_centers[hand] is not None else None)
                    sample = _nearest_sample((t, hand, bird["p"], fist), start)
                    if target_id not in closest or sample[:2] < closest[target_id][:2]:
                        closest[target_id] = sample
            frames.append(frame)
            rows.append({**row, "round": detail, "events": recorded_events})
            previous, previous_stamp, prior_centers = frame, stamp, centers
    if not frames:
        raise ValueError("Intercept replay has no complete frames")
    if pending_forms:
        analysis = analyze_strike_frames(rows, max_gap_s=max_gap)
        for assessment in analysis["assessments"]:
            hit = pending_forms.get(_form_key(assessment))
            if hit is not None:
                hit["form"] = _form_payload(assessment, max_gap)
    events.sort(key=lambda event: event["t"])
    return {"version": 1, "frames": frames, "events": events, "duration": t, "max_gap_s": max_gap}


def export_skeleton_replay(source, destination):
    if source.resolve() == destination.resolve() or (destination.exists() and source.samefile(destination)):
        raise ValueError("The replay destination must differ from the source log")
    replay = load_skeleton_replay(source)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(json.dumps(replay, allow_nan=False, separators=(",", ":")))
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Camera-space round.jsonl log")
    parser.add_argument("output", type=Path, help="Destination replay JSON")
    args = parser.parse_args(argv)
    try:
        export_skeleton_replay(args.input, args.output)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Three-dimensional replay: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
