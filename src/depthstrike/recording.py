"""Versioned, streaming replay formats. No pickle and no silent overwrites."""
from dataclasses import asdict
import json
import math
import os
from pathlib import Path

import numpy as np

from . import __version__
from .config import AppConfig
from .hand_axes import decode_hand_axes, encode_hand_axes
from .types import FistAnchor, HitEvent, Intrinsics, Joint3D, RGBDFrame, SkeletonFrame

COORDINATES = "camera_x_right_y_down_z_forward"
ACTIONS = {"pause", "reset", "recalibrate", "tracking_lost", "capture_reach"}


def _dump(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":"))+"\n"


def decode_fist_anchors(row):
    data = row.get("fist_anchors", {})
    if not isinstance(data, dict) or data.keys() - {"left", "right"}:
        raise ValueError("Invalid fist anchors")
    return {side: FistAnchor(**value) for side, value in data.items()}


def _header(kind, config, metadata):
    return {"format": kind, "version": 2, "unit": "m", "timestamp_unit": "s",
            "coordinates": COORDINATES, "program_version": __version__,
            "config": config.to_dict(), "metadata": metadata or {}}


def decode_intrinsics(values):
    values = dict(values)
    values["distortion"] = tuple(values.get("distortion", ()))
    return Intrinsics(**values)


class _Resource:
    def __enter__(self): return self
    def __exit__(self, *args): self.close()


class _Reader(_Resource):
    def __init__(self, path, kind):
        self.stream = Path(path).open("r", encoding="utf-8")
        self.last_t = -1.
        self.last_id = -1
        self.actions = []
        try:
            header = self._row()
            if (not header or header.get("format") != kind or type(header.get("version")) is not int
                    or header.get("version") not in (1, 2)
                    or header.get("unit") != "m" or header.get("timestamp_unit") != "s"
                    or header.get("coordinates") != COORDINATES):
                raise ValueError("Unsupported recording header, units or format version")
            self.metadata = header.get("metadata", {})
            if not isinstance(self.metadata, dict):
                raise ValueError("Recording metadata must be a JSON object")
            self.format_version = header["version"]
            try:
                if not isinstance(header.get("config"), dict):
                    raise ValueError("Recording config must be a JSON object")
                values = dict(header["config"])
                if self.format_version == 1:
                    values.setdefault("interaction_mode", "legacy")
                    values.setdefault("fist_offset_m", 0)
                elif "interaction_mode" not in values:
                    raise ValueError("Version 2 recording config requires interaction_mode")
                self.config = AppConfig(**values)
            except TypeError as exc:
                raise ValueError(f"Invalid recording config: {exc}") from exc
        except BaseException:
            self.close()
            raise

    def _row(self):
        line = self.stream.readline(2*1024*1024+1)
        if not line:
            return None
        if len(line) > 2*1024*1024:
            raise ValueError("Recording line too large")
        def invalid(value): raise ValueError(f"Non-finite JSON value {value}")
        try:
            row = json.loads(line, parse_constant=invalid)
            if not isinstance(row, dict): raise ValueError("Expected JSON object")
            return row
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError("Corrupt recording JSON line") from exc

    def _identity(self, row):
        try:
            timestamp, frame_id = row["timestamp_s"], row["frame_id"]
            if (isinstance(timestamp, bool) or not isinstance(timestamp, (int, float))
                    or not np.isfinite(timestamp) or timestamp <= self.last_t
                    or type(frame_id) is not int or frame_id <= self.last_id):
                raise ValueError("Recording timestamps and frame ids must increase strictly")
            actions = row.get("actions", [])
            if not isinstance(actions, list) or any(a not in ACTIONS for a in actions):
                raise ValueError("Unsupported replay action")
        except (KeyError, TypeError) as exc:
            raise ValueError("Recording frame identity missing or malformed") from exc
        self.last_t, self.last_id, self.actions = timestamp, frame_id, actions

    def close(self): self.stream.close()


class PoseRecorder(_Resource):
    def __init__(self, path, config, metadata=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = path.open("x", encoding="utf-8")
        self.stream.write(_dump(_header("depthstrike.pose", config, metadata)))

    def write(self, frame, events, actions=(), *, intrinsics=None, hand_axes=None):
        row = {"frame_id": frame.frame_id, "timestamp_s": frame.timestamp_s,
            "joints": {name: {"position": j.position.tolist() if j.position is not None else None,
                               "confidence": j.confidence, "invalid_reason": j.invalid_reason,
                               "provenance": j.provenance, "depth_quality": j.depth_quality, "age_s": j.age_s}
                       for name, j in frame.joints.items()},
            "events": [asdict(e) for e in events], "actions": list(actions)}
        if intrinsics is not None:
            row["intrinsics"] = asdict(intrinsics)
        if hand_axes:
            row["hand_axes"] = encode_hand_axes(hand_axes)
        if frame.fist_anchors:
            row["fist_anchors"] = {side: asdict(anchor) for side, anchor in frame.fist_anchors.items()}
        if frame.nearby_wrist_depth_m:
            row["nearby_wrist_depth_m"] = frame.nearby_wrist_depth_m
        self.stream.write(_dump(row))

    def close(self): self.stream.close()


class PoseReplaySource(_Reader):
    def __init__(self, path):
        super().__init__(path, "depthstrike.pose")
        self.last_rgbd = None
        self.advance_after_finish = self.metadata.get("multi_round") is True
        self.intrinsics = None
        self.last_hand_axes = {}
        defaults = self.metadata.get("intrinsics")
        try:
            self._camera_intrinsics = decode_intrinsics(defaults) if isinstance(defaults, dict) else None
        except (TypeError, ValueError) as exc:
            self.close()
            raise ValueError("Malformed recording camera intrinsics") from exc

    def read(self):
        row = self._row()
        if row is None: return None
        self._identity(row)
        try:
            if not isinstance(row["joints"], dict) or len(row["joints"]) > 100:
                raise ValueError("Invalid joint map")
            joints = {name: Joint3D(j["position"], j["confidence"], j.get("invalid_reason"),
                                   j.get("provenance", "observed"), j.get("depth_quality", 1.), j.get("age_s", 0.))
                      for name, j in row["joints"].items()}
            self.recorded_events = tuple(HitEvent(**e) for e in row.get("events", []))
            self.last_hand_axes = decode_hand_axes(row.get("hand_axes"))
            values = row.get("intrinsics")
            self.intrinsics = decode_intrinsics(values) if values is not None else self._camera_intrinsics
            return SkeletonFrame(row["frame_id"], row["timestamp_s"], joints, decode_fist_anchors(row),
                                 row.get("nearby_wrist_depth_m", {}))
        except (KeyError, TypeError) as exc:
            raise ValueError("Malformed pose frame") from exc


def open_pose_replay(path, *, intercept=False):
    if intercept:
        from .intercept_log import FORMAT, InterceptLogReplaySource

        with Path(path).open(encoding="utf-8") as stream:
            header = json.loads(stream.readline(2*1024*1024+1))
        if isinstance(header, dict) and header.get("format") == FORMAT:
            return InterceptLogReplaySource(path)
    return PoseReplaySource(path)


class RGBDRecorder(_Resource):
    def __init__(self, directory, config, metadata=None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.stream = (self.directory/"frames.jsonl").open("x", encoding="utf-8")
        self.stream.write(_dump(_header("depthstrike.rgbd", config, metadata)))
        self.index = 0

    def write(self, frame, actions=()):
        if frame.deproject is not None:
            raise ValueError("Custom deprojection cannot be serialized; retain explicit supported calibration")
        if not np.isfinite(frame.depth_m).all():
            raise ValueError("Recording depth contains non-finite values; encode invalid depth as zero")
        prefix = f"{self.index:06d}"
        color, depth = prefix+"_rgb.npy", prefix+"_depth.npy"
        # Fresh exclusive directory, unique indices; never overwrite user files.
        for name, array in ((color, frame.color_rgb), (depth, frame.depth_m)):
            with (self.directory/name).open("xb") as stream:
                np.save(stream, array, allow_pickle=False)
        row = {"frame_id": frame.frame_id, "timestamp_s": frame.timestamp_s,
            "intrinsics": asdict(frame.intrinsics), "color": color, "depth": depth,
            "actions": list(actions)}
        if frame.host_pair_delta_s is not None:
            row["host_pair_delta_s"] = frame.host_pair_delta_s
        for name in ("depth_frame_index", "depth_timestamp_us"):
            value = getattr(frame, name)
            if value is not None:
                row[name] = value
        self.stream.write(_dump(row))
        self.index += 1

    def close(self): self.stream.close()


class RGBDReplaySource(_Reader):
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        super().__init__(self.directory/"frames.jsonl", "depthstrike.rgbd")

    def describe(self):
        return {"source": "rgbd-replay", "evidence": self.metadata.get("evidence", "unverified"),
                "recording_metadata": dict(self.metadata)}

    def _array(self, name, shape, *, color=False):
        if not isinstance(name, str): raise ValueError("Invalid array filename")
        candidate = (self.directory/name).resolve()
        if not candidate.is_relative_to(self.directory) or candidate.suffix != ".npy":
            raise ValueError("Array path escapes recording directory")
        try:
            # Validate the declared allocation, not only a potentially tiny file.
            with candidate.open("rb") as stream:
                size = os.fstat(stream.fileno()).st_size
                if size > 128*1024*1024:
                    raise ValueError("Recording array file too large")
                version = np.lib.format.read_magic(stream)
                if version == (1, 0):
                    declared, _, dtype = np.lib.format.read_array_header_1_0(stream, max_header_size=10000)
                elif version == (2, 0):
                    declared, _, dtype = np.lib.format.read_array_header_2_0(stream, max_header_size=10000)
                else:
                    raise ValueError("Unsupported NPY version")
                if any(type(n) is not int or n <= 0 for n in declared) or tuple(declared) != tuple(shape):
                    raise ValueError("Recording array shape disagrees with image intrinsics")
                if dtype.hasobject or (dtype != np.dtype("uint8") if color else dtype.kind != "f" or dtype.itemsize > 8):
                    raise ValueError("Unsupported recording array dtype")
                byte_count = math.prod(declared)*dtype.itemsize
                if byte_count > 128*1024*1024 or stream.tell()+byte_count != size:
                    raise ValueError("Recording array declared size/bytes invalid or truncated")
                stream.seek(0)
                return np.load(stream, allow_pickle=False)
        except (OSError, TypeError, ValueError, EOFError) as exc:
            raise ValueError(f"Cannot load recording array {name}: {exc}") from exc

    def read(self):
        row = self._row()
        if row is None: return None
        self._identity(row)
        try:
            intrinsics = decode_intrinsics(row["intrinsics"])
            shape = (intrinsics.height, intrinsics.width)
            color = self._array(row["color"], (*shape, 3), color=True)
            depth = self._array(row["depth"], shape)
            if not np.isfinite(depth).all():
                raise ValueError("Recording depth contains non-finite values")
            return RGBDFrame(row["frame_id"], row["timestamp_s"], color, depth, intrinsics,
                             host_pair_delta_s=row.get("host_pair_delta_s"),
                             depth_frame_index=row.get("depth_frame_index"), depth_timestamp_us=row.get("depth_timestamp_us"))
        except (KeyError, TypeError) as exc:
            raise ValueError("Malformed RGB-D frame") from exc
