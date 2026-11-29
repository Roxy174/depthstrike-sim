"""Read a verified prefix of paired Astra logs with the original cadence."""

from dataclasses import dataclass
import hashlib
from itertools import islice
import json
from pathlib import Path
import re

from .arm_observations import ArmObservationStream
from .intercept_log import logged_frame, read_log
from .recording import COORDINATES, PoseReplaySource
from .tracking import SkeletonTracker
from .types import ARM_JOINT_NAMES, Intrinsics, Landmark, SkeletonFrame


WRIST_INPUT_FIELDS = frozenset((
    "detector", "roi_pixels", "nonzero_pixels", "in_range_pixels",
    "center_depth_m", "in_range_median_m", "below_range_pixels", "above_range_pixels",
))


@dataclass(frozen=True)
class ArmReplaySample:
    frame: SkeletonFrame
    intrinsics: Intrinsics | None
    landmarks: dict[str, Landmark]
    actions: tuple[str, ...]
    host_pair_delta_s: float | None
    wrist_inputs: dict
    emit: bool


def _verify_prefix(path, count, expected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for line_number in range(count + 1):
            line = stream.readline(2 * 1024 * 1024 + 1)
            if not line.endswith(b"\n") or len(line) > 2 * 1024 * 1024:
                raise ValueError(f"incomplete or oversized line {line_number + 1}")
            digest.update(line.rstrip(b"\r\n") + b"\n")
    if digest.hexdigest() != expected:
        raise ValueError("SHA-256 mismatch")


class FrozenArmReplay:
    def __init__(self, manifest, clip_id, *, root):
        data = json.loads(Path(manifest).read_text(encoding="utf-8"))
        if (data["schema_version"] != 1 or data["unit"] != "m" or
                data["coordinate_frame"] != COORDINATES):
            raise ValueError("Unsupported arm replay manifest")
        clips = [clip for clip in data["clips"] if clip["id"] == clip_id]
        if len(clips) != 1:
            raise ValueError(f"{clip_id}: expected exactly one manifest entry")
        clip = clips[0]
        self.clip_id = clip_id
        self.first, self.last, self.count = (clip[k] for k in ("start_frame_id", "end_frame_id", "data_rows"))
        if (any(type(value) is not int for value in (self.first, self.last, self.count)) or
                not 0 <= self.first <= self.last or self.count != self.last - self.first + 1):
            raise ValueError(f"{clip_id}: invalid frame range")
        root = Path(root).resolve()
        session = (root / clip["session"]).resolve()
        if not session.is_relative_to(root):
            raise ValueError(f"{clip_id}: session must be within replay root")
        self.pose_path, self.round_path = session / "pose.jsonl", session / "round.jsonl"
        self.source = data["source"]
        self.hashes = {}
        for kind, path in (("pose", self.pose_path), ("round", self.round_path)):
            try:
                digest = clip[f"{kind}_sha256"]
                if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                    raise ValueError("invalid SHA-256 in manifest")
                _verify_prefix(path, self.count, digest)
                self.hashes[kind] = digest
            except (KeyError, OSError, ValueError) as exc:
                raise ValueError(f"{clip_id}: {kind}: {exc}") from exc
        with PoseReplaySource(self.pose_path) as pose:
            self.config = pose.config

    def samples(self, *, first=None, last=None):
        first = self.first if first is None else first
        last = self.last if last is None else last
        if not self.first <= first <= last <= self.last:
            raise ValueError(f"{self.clip_id}: requested frames outside frozen range")
        rows = read_log(self.round_path)
        with PoseReplaySource(self.pose_path) as pose:
            try:
                header = next(rows)
                if header.get("source", {}).get("capture_backend") != self.source:
                    raise ValueError("unexpected capture backend")
                # Read exactly the frozen prefix, even if the original session is still writing.
                for frame_id in range(self.first, last + 1):
                    try:
                        matched = pose.read()
                        row = next(rows)
                        if matched is None or matched.frame_id != frame_id or row["frame_id"] != frame_id:
                            raise ValueError("unexpected frame ID in paired logs")
                        if row["timestamp_s"] != matched.timestamp_s:
                            raise ValueError("paired timestamps differ")
                        if list(row["actions"]) != pose.actions:
                            raise ValueError("paired actions differ")
                        frame, intrinsics, landmarks = logged_frame(row)
                        wrist_inputs = {
                            side: {k: v for k, v in row["wrist_inputs"][side].items() if k in WRIST_INPUT_FIELDS}
                            for side in ("left", "right") if side in row.get("wrist_inputs", {})
                        }
                        yield ArmReplaySample(
                            SkeletonFrame(frame_id, frame.timestamp_s,
                                          {name: frame.joints[name] for name in ARM_JOINT_NAMES
                                           if name in frame.joints}),
                            intrinsics or pose.intrinsics,
                            {name: landmarks[name] for name in ARM_JOINT_NAMES if name in landmarks},
                            tuple(pose.actions), row.get("host_pair_delta_s"), wrist_inputs,
                            frame_id >= first,
                        )
                    except (KeyError, StopIteration, ValueError, TypeError) as exc:
                        raise ValueError(f"{self.clip_id}: frame {frame_id}: {exc}") from exc
            finally:
                rows.close()

    def observations(self, *, first=None, last=None):
        tracker = SkeletonTracker(self.config)
        stream = ArmObservationStream(self.config)
        paused = False
        for sample in self.samples(first=first, last=last):
            for action in sample.actions:
                if action in ("reset", "recalibrate"):
                    paused = False
                    stream.reset()
                elif action == "pause":
                    paused = not paused
            if {"reset", "recalibrate", "pause", "tracking_lost"}.intersection(sample.actions):
                tracker.reset()
                stream.invalidate()
            if paused:
                yield sample, None
                continue
            tracked = tracker.update(sample.frame)
            sources = {side: values.get("detector") for side, values in sample.wrist_inputs.items()}
            observation = stream.update(
                sample.frame, sample.landmarks, sample.intrinsics, validated=tracked,
                actions=sample.actions, host_pair_delta_s=sample.host_pair_delta_s, wrist_sources=sources,
            )
            yield sample, observation


def frozen_replays(manifest, clip_id, *, root):
    if clip_id == "all":
        data = json.loads(Path(manifest).read_text(encoding="utf-8"))
        ids = [clip["id"] for clip in data["clips"]]
    else:
        ids = [clip_id]
    return (FrozenArmReplay(manifest, name, root=root) for name in ids)
