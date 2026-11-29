"""Synchronous MediaPipe VIDEO pose inference on the exact paired RGB frame."""
from pathlib import Path
import hashlib

import numpy as np

from .config import AppConfig
from .hand_axes import palm_axes
from .masks import person_mask_2d
from .types import DepthStrikeError, FrameTimeout, Landmark, RGBDFrame

JOINT_INDICES = {"nose": 0, "left_shoulder": 11, "right_shoulder": 12,
                 "left_elbow": 13, "right_elbow": 14, "left_wrist": 15,
                 "right_wrist": 16, "left_pinky": 17, "right_pinky": 18,
                 "left_index": 19, "right_index": 20, "left_thumb": 21, "right_thumb": 22,
                 "left_hip": 23, "right_hip": 24}


def video_timestamp_ms(timestamp_s, previous_ms):
    timestamp = round(timestamp_s*1000.)
    if timestamp <= previous_ms:
        raise FrameTimeout("Pose VIDEO input timestamps must increase strictly", reason="frame_order")
    return timestamp


def landmarks_from_result(result, width, height) -> dict[str, Landmark]:
    if not result.pose_landmarks:
        return {}
    points = result.pose_landmarks[0]
    landmarks = {}
    for name, index in JOINT_INDICES.items():
        point = points[index]
        confidence = min(float(point.visibility or 0), float(point.presence or 0))
        # Segmentation describes pixels, not landmark visibility. A boundary or
        # one bad mask pixel must not cancel an otherwise reliable pose point.
        # Person/depth support is checked over a local patch during fusion.
        landmarks[name] = Landmark(point.x, point.y, confidence)
    return landmarks


class PoseEstimator:
    def __init__(self, config: AppConfig):
        path = Path(config.model_path)
        if not path.is_file():
            variant = next((v for v in ('full', 'heavy', 'lite') if path.name == f'pose_landmarker_{v}.task'), 'lite')
            raise DepthStrikeError(f'Pose model missing: {path}. Run: python scripts/download_pose_model.py --variant {variant} --output "{path}"')
        try:
            import mediapipe as mp
            self.mp = mp
            model_data = path.read_bytes()
            self.metadata = {"filename": path.name, "sha256": hashlib.sha256(model_data).hexdigest(),
                             "mediapipe_version": mp.__version__}
            pose_threshold = config.pose_confidence_threshold or config.confidence_threshold
            self.metadata['pose_confidence_threshold'] = pose_threshold
            options = mp.tasks.vision.PoseLandmarkerOptions(
                # Native fopen in some Windows builds cannot open non-ASCII paths.
                base_options=mp.tasks.BaseOptions(model_asset_buffer=model_data),
                running_mode=mp.tasks.vision.RunningMode.VIDEO, num_poses=1,
                min_pose_detection_confidence=pose_threshold,
                min_pose_presence_confidence=pose_threshold,
                min_tracking_confidence=pose_threshold,
                output_segmentation_masks=True)
            self.detector = mp.tasks.vision.PoseLandmarker.create_from_options(options)
        except Exception as exc:
            raise DepthStrikeError(f"MediaPipe/model initialization failed: {exc}. Install the pinned camera dependencies and verify the model.") from exc
        self._last_ms = -1
        self._closed = False
        self.last_mask = None
        self.last_hand_axes = {}

    def detect(self, frame: RGBDFrame) -> dict[str, Landmark]:
        timestamp = video_timestamp_ms(frame.timestamp_s, self._last_ms)
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame.color_rgb))
        result = self.detector.detect_for_video(image, timestamp)
        mask = person_mask_2d(result.segmentation_masks[0].numpy_view(), frame.depth_m.shape) if result.segmentation_masks else None
        self.last_mask = mask.copy() if mask is not None else None
        self._last_ms = timestamp
        landmarks = landmarks_from_result(result, frame.intrinsics.width, frame.intrinsics.height)
        self.last_hand_axes = {}
        world = getattr(result, "pose_world_landmarks", None)
        if world and landmarks:
            for side in ("left", "right"):
                labels = [f"{side}_{name}" for name in ("wrist", "index", "pinky")]
                if not all(landmarks[name].confidence >= .5 for name in labels):
                    continue
                points = [world[0][JOINT_INDICES[name]] for name in labels]
                axes = palm_axes(*[(point.x, point.y, point.z) for point in points], side)
                if axes is not None:
                    self.last_hand_axes[side] = axes
        return landmarks

    def close(self):
        if not self._closed:
            self._closed = True
            self.detector.close()

    def __enter__(self): return self
    def __exit__(self, *args): self.close()
