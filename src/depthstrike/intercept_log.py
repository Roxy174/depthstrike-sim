"""Structured, evidence-labelled logs for intercept trials and replay."""
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np

from .config import AppConfig
from .hand_axes import decode_hand_axes, encode_hand_axes
from .recording import decode_fist_anchors, decode_intrinsics
from .types import Joint3D, Landmark, SkeletonFrame

FORMAT = "depthstrike.intercept.v1"
TRACK_BREAK_ACTIONS = {"reset", "recalibrate", "pause", "tracking_lost"}
INTERRUPTION_MARKER = "capture.interrupted"


def _point(joint):
    return {**asdict(joint), "position": None if joint.position is None else joint.position.tolist()}


def _wrist_inputs(readings, rgbd, config):
    data = {}
    for hand, reading in readings.items():
        point = reading.landmark
        values = data[hand] = {"detector": reading.detector}
        if point is None or not (0 <= point.u < 1 and 0 <= point.v < 1):
            continue
        depth = rgbd.depth_m
        height, width = depth.shape
        x = min(round(point.u * width), width - 1)
        y = min(round(point.v * height), height - 1)
        radius = config.depth_window_px // 2
        patch = depth[max(0, y-radius):y+radius+1, max(0, x-radius):x+radius+1]
        finite = np.isfinite(patch)
        valid = patch[finite & (patch >= config.min_depth_m) & (patch <= config.max_depth_m)]
        center = float(depth[y, x])
        values.update(roi_pixels=patch.size,
                      nonzero_pixels=int(np.count_nonzero(finite & (patch > 0))),
                      in_range_pixels=valid.size,
                      center_depth_m=center if np.isfinite(center) and center > 0 else None,
                      in_range_median_m=float(np.median(valid)) if valid.size else None)
        if config.wrist_surface_recovery:
            values.update(below_range_pixels=int(np.count_nonzero(finite & (patch > 0) & (patch < config.min_depth_m))),
                          above_range_pixels=int(np.count_nonzero(finite & (patch > config.max_depth_m))))
    return data


def round_snapshot(simulation, state):
    cue = simulation.active_cue
    target = None if cue is None else {
        "id": cue.target_id, "kind": cue.kind, "position": cue.position(simulation.elapsed).tolist(),
    }
    result = {"status": state.status, "score": state.score, "hits": state.hits, "remaining_s": state.remaining_s,
            "observed": {hand: _point(joint) for hand, joint in state.fists.items()}, "active_target": target,
            "round": state.intercept, "events": [asdict(event) for event in state.events]}
    if simulation.config.intercept_rgb_preview:
        result["wrist_visual"] = {hand: _point(joint) for hand, joint in state.wrist_visual.items()}
    return result


class InterceptLogView:
    def __init__(self, view, path, simulation, metadata, *, guide, on_round_finished=None):
        self.view = view
        self.keep_open_on_finish = getattr(view, "keep_open_on_finish", False)
        self.simulation = simulation
        self.last_frame = None
        self.last_finished_round = None
        self.on_round_finished = on_round_finished
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = path.open("x", encoding="utf-8", buffering=1)
        try:
            header = {"format": FORMAT, "source": metadata, "guide": guide,
                      "config": simulation.config.to_dict(), "unit": "m", "source_clock": "input"}
            if simulation.study is not None:
                header["guide_study"] = simulation.study.participant
            self._write(header)
        except BaseException:
            self.stream.close()
            raise

    def _write(self, row):
        self.stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")

    def poll_actions(self):
        return self.view.poll_actions()

    def set_playback_paused(self, paused):
        set_paused = getattr(self.view, "set_playback_paused", None)
        if set_paused is not None:
            set_paused(paused)

    def render(self, state, rgbd_frame):
        frame = state.skeleton
        if frame is not None and frame.frame_id != self.last_frame:
            self.last_frame = frame.frame_id
            sim = self.simulation
            raw = sim.raw_frame
            pose = {name: asdict(point) for name, point in sim.landmarks.items()
                    if name.endswith(("_wrist", "_elbow", "_shoulder"))}
            pose = {name: {k: float(v) for k, v in values.items()} for name, values in pose.items()
                    if all(v == v and abs(v) != float("inf") for v in values.values())}
            row = {"frame_id": frame.frame_id, "timestamp_s": frame.timestamp_s,
                         "host_pair_delta_s": sim.host_pair_delta_s,
                         "raw_joints": {k: _point(v) for k, v in raw.joints.items()},
                         "landmarks": pose, "intrinsics": asdict(sim.intrinsics) if sim.intrinsics else None,
                         "actions": list(sim.frame_actions), **round_snapshot(sim, state)}
            if rgbd_frame is not None and state.wrist_readings:
                row["wrist_inputs"] = _wrist_inputs(state.wrist_readings, rgbd_frame, sim.config)
            if state.hand_axes:
                row["hand_axes"] = encode_hand_axes(state.hand_axes)
            if rgbd_frame is not None and rgbd_frame.depth_frame_index is not None:
                row["depth_frame_index"] = rgbd_frame.depth_frame_index
                row["depth_timestamp_us"] = rgbd_frame.depth_timestamp_us
            if raw.fist_anchors:
                row["fist_anchors"] = {side: asdict(anchor) for side, anchor in raw.fist_anchors.items()}
            if raw.nearby_wrist_depth_m:
                row["nearby_wrist_depth_m"] = raw.nearby_wrist_depth_m
            if state.arm_display is not None:
                row["arm_display"] = state.arm_display
            if state.depth_warnings:
                row["depth_warnings"] = state.depth_warnings
            if state.strike_guide is not None:
                row["strike_guide"] = state.strike_guide
            self._write(row)
            if self.on_round_finished is not None and state.status == "FINISHED":
                round_number = state.intercept["round"]
                if round_number != self.last_finished_round:
                    self.last_finished_round = round_number
                    self.on_round_finished(round_number)
        self.view.render(state, rgbd_frame)

    def close(self):
        try:
            self.stream.close()
        finally:
            self.view.close()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()


def read_log(path, *, allow_incomplete_tail=False):
    with Path(path).open("rb") as stream:
        header_bytes = stream.readline()
        if allow_incomplete_tail and not header_bytes.endswith(b"\n"):
            raise ValueError("Interrupted intercept log has no complete header")
        header = json.loads(header_bytes.decode("utf-8"))
        if header.get("format") != FORMAT or header.get("unit") != "m":
            raise ValueError("Unsupported intercept log")
        yield header
        last_frame = -1
        for line in stream:
            if allow_incomplete_tail and not line.endswith(b"\n"):
                break
            row = json.loads(line.decode("utf-8"))
            if row["frame_id"] <= last_frame:
                raise ValueError("Intercept frames are out of order")
            last_frame = row["frame_id"]
            yield row


def logged_frame(row):
    frame = SkeletonFrame(row["frame_id"], row["timestamp_s"],
                          {name: Joint3D(**data) for name, data in row["raw_joints"].items()},
                          decode_fist_anchors(row), row.get("nearby_wrist_depth_m", {}))
    data = row["intrinsics"]
    intrinsics = decode_intrinsics(data) if data else None
    landmarks = {name: Landmark(**data) for name, data in row["landmarks"].items()}
    return frame, intrinsics, landmarks


class InterceptLogReplaySource:
    """Replay the input embedded in the round log when no pose recording survived."""

    def __init__(self, path):
        self.rows = read_log(path)
        try:
            header = next(self.rows)
            self.config = AppConfig(**header["config"])
            self.metadata = {**header["source"], "multi_round": True}
            if "guide_study" in header:
                self.metadata["guide_study"] = header["guide_study"]
        except (KeyError, TypeError) as exc:
            self.close()
            raise ValueError("Malformed intercept replay header") from exc
        except BaseException:
            self.close()
            raise

    def read(self):
        row = next(self.rows, None)
        if row is None:
            return None
        try:
            frame, self.intrinsics, self.last_landmarks = logged_frame(row)
            self.actions = row["actions"]
            self.last_hand_axes = decode_hand_axes(row.get("hand_axes"))
            self.host_pair_delta_s = row.get("host_pair_delta_s")
            self.last_arm_display = row.get("arm_display")
        except (KeyError, TypeError) as exc:
            raise ValueError("Malformed intercept replay frame") from exc
        return frame

    def close(self):
        self.rows.close()


def replay_frame(simulation, actions, frame, intrinsics, landmarks, *, hand_axes=None, host_pair_delta_s=None,
                 wrist_sources=None):
    for action in actions:
        if action == "reset":
            simulation.reset()
        elif action == "recalibrate":
            simulation.recalibrate()
        elif action == "pause":
            simulation.set_paused(not simulation.paused)
        elif action == "tracking_lost":
            simulation.invalidate_tracking()
        elif action == "capture_reach":
            simulation.request_reach_capture()
    simulation.observe_input(frame, None, landmarks, actions, host_pair_delta_s, intrinsics=intrinsics,
                             wrist_sources=wrist_sources)
    state = simulation.step(frame)
    return replace(state, hand_axes=hand_axes) if hand_axes else state
