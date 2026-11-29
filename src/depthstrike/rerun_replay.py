"""Export an Astra replay index or round log to a standalone Rerun recording."""

import argparse
from collections import defaultdict, deque
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

from .skeleton_replay import HANDS, JOINTS, _position, load_skeleton_replay


TIMELINE = "Source time"
COLORS = {
    "Measured": (61, 220, 228),
    "Predicted": (255, 181, 86),
    "Held": (181, 155, 255),
    "Raw observations": (247, 247, 255),
}
MEASURED = {
    "", None, "observed", "measured", "raw", "tracked", "filtered", "depth_patch",
    "interaction_center", "judged", "hand_surface", "wrist_proxy",
}
HELD = {"held", "hold", "holding", "stale", "last_good", "held_reference"}
MISSING = {"missing", "invalid", "unavailable", "lost"}
LAYERS = ("Measured", "Predicted", "Held")
HAND_COLORS = {"left": (61, 220, 228), "right": (255, 142, 172)}
JOINT_RADII = {"shoulder": .022, "elbow": .019, "wrist": .014, "fist": .028}
LINKS = (
    (("left", "shoulder"), ("right", "shoulder")),
    *(
        ((side, joint), (side, next_joint))
        for side in HANDS
        for joint, next_joint in zip(JOINTS, (*JOINTS[1:], "fist"))
    ),
)
PLOTS = {
    "elbow_angle": "Observed elbow angle (°)",
    "elbow_height": "Elbow relative to shoulder (camera up, cm)",
}


def _provenance(point):
    if not point or _position(point.get("p")) is None or point.get("state") in MISSING:
        return None
    state = point.get("state")
    if state in MEASURED:
        return "Measured"
    return "Held" if state in HELD else "Predicted"


def observed_elbow_metrics(arm):
    """Return a descriptive joint angle and camera-up height from raw observations."""
    shoulder, elbow, wrist = [
        point["p"] if _provenance(point) == "Measured" else None
        for point in (arm.get(joint) for joint in JOINTS)
    ]
    if shoulder is None or elbow is None:
        return None, None
    height_cm = (shoulder[1] - elbow[1]) * 100.0
    if wrist is None:
        return None, height_cm
    upper = [a - b for a, b in zip(shoulder, elbow)]
    forearm = [a - b for a, b in zip(wrist, elbow)]
    denominator = math.hypot(*upper) * math.hypot(*forearm)
    if denominator == 0.:
        return None, height_cm
    cosine = sum(a * b for a, b in zip(upper, forearm)) / denominator
    return math.degrees(math.acos(max(-1., min(1., cosine)))), height_cm


def update_fist_trail(history, stamp, point, *, discontinuity):
    """Keep the current 300 ms section of one contiguous fist source."""
    state = _provenance(point)
    if discontinuity or (history and history[-1][2] != (point or {}).get("state")):
        history.clear()
    if state in (None, "Held"):
        history.clear()
        return []
    history.append((stamp, point["p"], point.get("state")))
    while stamp - history[0][0] > .30:
        history.popleft()
    return [position for _, position, _ in history] if len(history) >= 2 else []


def _skeleton(rr, arms, *, raw=False):
    points, segments = defaultdict(list), defaultdict(list)
    valid = {}
    for side in HANDS:
        for joint, point in arms.get(side, {}).items():
            state = _provenance(point)
            if state is None or (raw and state != "Measured"):
                continue
            valid[side, joint] = (state, point["p"])
            layer = "Raw observations" if raw else state
            radius = .009 if raw else JOINT_RADII[joint]
            points[layer].append((point["p"], radius, f"{side} {joint} · {point.get('state') or 'observed'}"))
    for start, end in LINKS:
        if start in valid and end in valid:
            a, b = valid[start], valid[end]
            layer = "Raw observations" if raw else max((a[0], b[0]), key=LAYERS.index)
            segments[layer].append((a[1], b[1]))
    for layer, batch in points.items():
        positions, radii, labels = zip(*batch)
        yield rr.new_entity_path(["world", layer, "Joints"]), rr.Points3D(
            positions, radii=radii, colors=COLORS[layer], labels=labels, show_labels=False,
        )
    for layer, strips in segments.items():
        yield rr.new_entity_path(["world", layer, "Bones"]), rr.LineStrips3D(
            strips, radii=.002 if raw else .008, colors=COLORS[layer],
        )


def _scene(rr, frame, trails, discontinuity):
    arms, observed = frame["arms"], frame["observed"]
    yield from _skeleton(rr, arms)
    yield from _skeleton(rr, observed, raw=True)
    for side in HANDS:
        point = arms.get(side, {}).get("fist")
        trail = update_fist_trail(trails[side], frame["t"], point, discontinuity=discontinuity)
        if trail:
            yield rr.new_entity_path(["world", "Fist history", side.title()]), rr.LineStrips3D(
                [trail], radii=.005, colors=COLORS[_provenance(point)],
            )
    bird = frame.get("bird")
    if bird and _position(bird.get("p")):
        prefix = f"Target {bird['id']}"
        if bird["kind"] == "bomb":
            yield "/world/Target/Box", rr.Boxes3D(
                centers=bird["p"], half_sizes=[bird["radius"]] * 3,
                colors=(255, 116, 94), labels=prefix + " · bomb", show_labels=False,
            )
        else:
            yield "/world/Target/Sphere", rr.Ellipsoids3D(
                centers=bird["p"], radii=[bird["radius"]], line_radii=.002,
                colors=(255, 116, 94), labels=prefix, show_labels=False,
            )


def _blueprint(rr, rrb, initial_time):
    source_window = rrb.VisibleTimeRange(
        TIMELINE,
        start=rrb.TimeRangeBoundary.cursor_relative(seconds=-1.1),
        end=rrb.TimeRangeBoundary.cursor_relative(seconds=.25),
    )
    charts = [
        rrb.TimeSeriesView(origin=f"/metrics/{path}", name=title, time_ranges=[source_window])
        for path, title in PLOTS.items()
    ]
    world = rrb.Spatial3DView(
        origin="/world", name="3D replay · 10 cm grid",
        background=(21, 27, 36),
        line_grid=rrb.LineGrid3D(visible=True, spacing=.1, color=(86, 105, 128, 140)),
        overrides={rr.new_entity_path(["world", "Raw observations"]): rrb.EntityBehavior(visible=False)},
    )
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Vertical(
                world,
                rrb.Tabs(
                    rrb.TextLogView(origin="/outcomes", name="Events · click source time to jump"),
                    rrb.TextDocumentView(origin="/evidence", name="Legend"),
                ),
                row_shares=[.74, .26],
            ),
            rrb.Vertical(*charts),
            column_shares=[.65, .35],
        ),
        rrb.BlueprintPanel(state="collapsed"),
        rrb.SelectionPanel(state="collapsed"),
        rrb.TimePanel(state="collapsed", timeline=TIMELINE, duration_cursor=initial_time),
    )


def _log_frames(rr, recording, frames, max_gap):
    last_stamp = None
    last_values = set()
    last_geometry = set()
    trails = {hand: deque() for hand in HANDS}
    clear = rr.Clear.flat()
    for frame in frames:
        stamp = frame["t"]
        discontinuity = frame["break_before"] or (
            last_stamp is not None and not 0. < stamp - last_stamp <= max_gap
        )
        if discontinuity and last_stamp is not None and stamp > last_stamp:
            # An explicit interval marker prevents the viewer from joining two disconnected measurements.
            gap_start = min((last_stamp + stamp) / 2, last_stamp + max_gap)
            recording.set_time(TIMELINE, duration=gap_start)
            for path in last_values | last_geometry:
                recording.log(path, clear)
            last_values.clear()
            last_geometry.clear()
        recording.set_time(TIMELINE, duration=stamp)
        recording.log("/source_frame", rr.AnyValues(
            frame_id=frame["id"], round_number=frame["round"], status=frame["status"],
        ))
        geometry = dict(_scene(rr, frame, trails, discontinuity))
        for path in last_geometry - geometry.keys():
            recording.log(path, clear)
        for path, archetype in geometry.items():
            recording.log(path, archetype)
        last_geometry = set(geometry)
        values = {}
        for hand in HANDS:
            arm = frame["observed"].get(hand, {})
            for plot, value in zip(PLOTS, observed_elbow_metrics(arm)):
                if value is not None:
                    values[f"/metrics/{plot}/{hand}"] = value
        for path in last_values - values.keys():
            recording.log(path, clear)
        for path, value in values.items():
            recording.log(path, rr.Scalars(value))
        last_values = set(values)
        last_stamp = stamp


def _log_events(rr, recording, events, duration):
    clear = rr.Clear.flat()
    for index, event in enumerate(events):
        stamp = event["t"]
        kind = event["kind"].replace("_", " ").upper()
        hand = event.get("hand") or "unknown hand"
        form = event.get("form") or {}
        score = form.get("quality_score", -1)
        assessment = f"form {score}" if score >= 0 else "form unavailable"
        outcome = f"#{index + 1:02d}  {kind}  ·  target {event['target_id']}  ·  {hand}"
        recording.set_time(TIMELINE, duration=stamp)
        recording.log("/outcomes", rr.TextLog(f"{outcome}  ·  round {event['round']}  ·  {assessment}"))
        color = (255, 194, 87) if "MISS" in kind else (131, 250, 154)
        position, fist = _position(event.get("position")), _position(event.get("fist"))
        highlights = {}
        if position is not None:
            label = "closest approach" if "MISS" in kind else "contact"
            highlights["Target position"] = rr.Points3D(
                [position], radii=.023, colors=color, labels=[f"{kind} · {label}"],
            )
        if fist is not None:
            highlights["Fist position"] = rr.Points3D([fist], radii=.015, colors=color)
        if position is not None and fist is not None:
            highlights["Separation"] = rr.LineStrips3D([[fist, position]], radii=.003, colors=color)
        root = ["world", "Outcomes", f"Event {index + 1:02d}"]
        for path, archetype in highlights.items():
            recording.log(rr.new_entity_path([*root, path]), archetype)
        if stamp + .22 < duration:
            recording.set_time(TIMELINE, duration=stamp + .22)
            for path in highlights:
                recording.log(rr.new_entity_path([*root, path]), clear)


def export_recording(replay, output, event_index=None, *, name="DepthStrike replay"):
    if replay.get("version") != 1 or not replay.get("frames"):
        raise ValueError("Expected a version 1 skeleton replay index with at least one frame")
    events = sorted(replay["events"], key=lambda event: event["t"])
    if event_index is not None and not 0 <= event_index < len(events):
        raise ValueError(f"Event index {event_index} is outside the {len(events)} recorded events")
    try:
        import rerun as rr
        import rerun.blueprint as rrb
    except ModuleNotFoundError as exc:
        raise ValueError("Install the optional Rerun replay runtime (rerun-sdk==0.26.2)") from exc

    initial_time = events[event_index or 0]["t"] if events else replay["frames"][0]["t"]
    blueprint = _blueprint(rr, rrb, initial_time)
    recording = rr.RecordingStream("DepthStrike skeleton replay")
    temporary = None
    try:
        with NamedTemporaryFile(dir=output.parent, suffix=".rrd", delete=False) as stream:
            temporary = Path(stream.name)
        recording.save(temporary)
        recording.send_recording_name(name)
        recording.log("/world", rr.ViewCoordinates.RDF, static=True)
        recording.log("/evidence", rr.TextDocument(
            "**Skeleton**  \n"
            "Cyan: measured. Amber: predicted or estimated. Violet: held.  \n"
            "Missing joints and interrupted segments are omitted. Fist history spans up to 300 ms.\n\n"
            "**Charts**  \n"
            "The elbow angle and shoulder-relative camera height come from observed joints. "
            "Saved form assessment availability appears in Events.\n\n"
            "**Events**  \n"
            "Hit times mark contact. Miss times mark closest approach when that sample is available.",
            media_type="text/markdown",
        ), static=True)
        for plot in PLOTS:
            for hand in HANDS:
                recording.log(
                    f"/metrics/{plot}/{hand}",
                    rr.SeriesLines(colors=HAND_COLORS[hand], names=hand.title(), widths=1.5),
                    static=True,
                )
        _log_frames(rr, recording, replay["frames"], replay["max_gap_s"])
        _log_events(rr, recording, events, replay["duration"])
        # The Viewer needs the source timeline before it activates the initial cursor.
        recording.flush()
        recording.send_blueprint(blueprint)
        recording.flush()
        recording.disconnect()
        temporary.replace(output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Replay index JSON or source round JSONL")
    parser.add_argument("output", type=Path, help="Destination Rerun .rrd file")
    parser.add_argument("--event", type=int, help="Open at this zero-based chronological event index")
    args = parser.parse_args(argv)
    try:
        if args.input.resolve() == args.output.resolve() or (
            args.output.exists() and args.input.samefile(args.output)
        ):
            raise ValueError("The recording destination must differ from the replay source")
        if args.input.suffix.lower() == ".jsonl":
            replay = load_skeleton_replay(args.input)
        else:
            replay = json.loads(args.input.read_text(encoding="utf-8"))
        export_recording(replay, args.output, args.event, name=args.input.stem)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Rerun replay: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
