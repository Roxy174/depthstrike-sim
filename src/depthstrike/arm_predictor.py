"""Causal input features and metric trajectory distribution for arm recovery."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .fusion import deproject_pixel
from .types import ARM_JOINT_NAMES, ArmObservationFrame, DepthStrikeError


HORIZONS_S = (0., .05, .10, .15)
JOINT_COUNT = len(ARM_JOINT_NAMES)
FEATURE_SIZE = 24
HISTORY_FRAMES = 32
HISTORY_S = .80
TRAJECTORIES = 3
INPUTS = ("features", "base", "timestamp", "state", "state_times")
OUTPUTS = ("positions", "variance", "weights", "next_state", "next_state_times")
_REST_OFFSETS = np.array([
    [.18, 0., 0.], [.22, .23, -.10], [.20, .12, -.25],
    [-.18, 0., 0.], [-.22, .23, -.10], [-.20, .12, -.25],
], dtype=np.float32)


class ArmFeatureHistory:
    """Use only present and past measured joints to construct every input row."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.previous_time = None
        self.last_measured = np.full(JOINT_COUNT, -np.inf)
        self.measured_position = np.zeros((JOINT_COUNT, 3), dtype=np.float32)
        self.velocity = np.zeros_like(self.measured_position)
        self.root = np.array([0., 0., 1.25], dtype=np.float32)
        self.shoulder_axis = np.array([1., 0., 0.], dtype=np.float32)

    def measurement_age(self, timestamp_s):
        return timestamp_s - self.last_measured

    def update(self, observation: ArmObservationFrame):
        if observation.break_before:
            self.reset()
        t = observation.timestamp_s
        dt = 0. if self.previous_time is None else t - self.previous_time
        if self.previous_time is not None and dt <= 0:
            raise ValueError("Causal arm features require increasing time between resets")
        self.previous_time = t
        joints = [observation.joints[name] for name in ARM_JOINT_NAMES]
        left, right = [joints[index].xyz_m for index in (0, 3)]
        if left is not None and right is not None:
            delta = np.subtract(left, right)
            width = np.linalg.norm(delta)
            if .18 <= width <= .62:
                self.shoulder_axis[:] = delta / width
                self.root[:] = np.add(left, right) * .5
        features = np.zeros((JOINT_COUNT, FEATURE_SIZE), dtype=np.float32)
        intrinsics = observation.intrinsics
        for index, joint in enumerate(joints):
            xyz = joint.xyz_m
            elapsed = t - self.last_measured[index]
            if xyz is not None and all(joint.valid_xyz):
                if 0. < elapsed <= .15:
                    self.velocity[index] = np.clip((np.asarray(xyz) - self.measured_position[index]) / elapsed, -6., 6.)
                else:
                    self.velocity[index] = 0.
                self.measured_position[index] = xyz
                self.last_measured[index] = t
                features[index, :3] = self.measured_position[index] - self.root
                features[index, 3:6] = joint.valid_xyz
            if joint.uv is not None:
                u, v = joint.uv
                if intrinsics is None:
                    ray = (u - .5, v - .5)
                else:
                    ray = deproject_pixel(u * intrinsics.width, v * intrinsics.height, 1., intrinsics)[:2]
                features[index, 6:9] = (*ray, 1.)
            features[index, 9:12] = (
                joint.image_confidence, joint.depth_quality,
                -1. if joint.identity_confidence is None else joint.identity_confidence,
            )
        ages = self.measurement_age(t)
        recent = ages <= .30
        features[recent, 12:15] = self.measured_position[recent] - self.root
        features[recent, 15:18] = self.velocity[recent]
        features[:, 18] = np.minimum(1., ages)
        features[:, 19] = recent
        features[:, 20] = min(3., dt / .05)
        features[:, 21:24] = self.shoulder_axis

        # The network predicts a residual from this measured reference, including when depth is absent.
        base = self.root + _REST_OFFSETS
        extrapolation = np.minimum(ages[recent], .10)[:, None] * self.velocity[recent]
        base[recent] = self.measured_position[recent] + np.clip(extrapolation, -.18, .18)
        ray_guided = recent & (ages > 0) & (features[:, 8] > 0)
        base[ray_guided, :2] = features[ray_guided, 6:8] * base[ray_guided, 2:3]
        return features, base


@dataclass(frozen=True)
class ArmForecast:
    positions_m: np.ndarray  # [horizon, trajectory, joint, xyz]
    variance_m2: np.ndarray
    weights: np.ndarray
    timestamp_s: float
    inference_ms: float


@dataclass
class ArmPredictorState:
    features: ArmFeatureHistory
    keys_values: np.ndarray
    times: np.ndarray
    started_at_s: float


class ArmPredictor:
    """Keep one CPU inference session and explicit, resetting causal history."""

    def __init__(self, directory):
        directory = Path(directory)
        try:
            import onnxruntime as ort

            metadata = (directory / "model.json").read_bytes()
            data = json.loads(metadata)
            path = directory / "arm-motion.onnx"
            if (data["version"] != 1 or tuple(data["horizons_s"]) != HORIZONS_S or
                    data["onnx"]["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()):
                raise ValueError("ONNX model does not match its certified metadata")
            self.model_hash = data["onnx"]["sha256"]
            self.metadata_hash = hashlib.sha256(metadata).hexdigest()
            calibration = np.asarray(data["validation"]["interval_ratio_p90_xyz"], dtype=np.float32)
            if calibration.shape != (3,) or not np.isfinite(calibration).all() or np.any(calibration <= 0):
                raise ValueError("Invalid held-out interval calibration")
            self.variance_scale = (calibration / 1.645) ** 2
            options = ort.SessionOptions()
            options.intra_op_num_threads = options.inter_op_num_threads = 1
            try:
                self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
            except Exception as exc:
                raise ValueError(f"ONNX Runtime rejected the model: {exc}") from exc
            inputs = self.session.get_inputs()
            if tuple(item.name for item in inputs) != INPUTS or tuple(item.name for item in self.session.get_outputs()) != OUTPUTS:
                raise ValueError("Unexpected ONNX arm model input or output order")
            self.cache_shape = tuple(inputs[3].shape)
            if (tuple(inputs[0].shape) != (1, JOINT_COUNT, FEATURE_SIZE)
                    or tuple(inputs[4].shape) != (1, HISTORY_FRAMES)
                    or len(self.cache_shape) != 7 or self.cache_shape[1:4] != (2, 1, JOINT_COUNT)):
                raise ValueError("Unexpected ONNX arm model state dimensions")
            self._run((np.zeros((1, JOINT_COUNT, FEATURE_SIZE), dtype=np.float32),
                       np.zeros((1, JOINT_COUNT, 3), dtype=np.float32), np.zeros(1, dtype=np.float32),
                       np.zeros(self.cache_shape, dtype=np.float32),
                       np.full((1, HISTORY_FRAMES), -1.e6, dtype=np.float32)))
        except (OSError, ValueError, KeyError, TypeError, ImportError, RuntimeError) as exc:
            raise DepthStrikeError(f"Arm motion model could not load from {directory}: {exc}") from exc

    def _run(self, input_values):
        try:
            return self.session.run(OUTPUTS, dict(zip(INPUTS, input_values)))
        except Exception as exc:
            raise DepthStrikeError(f"ONNX arm inference failed: {exc}") from exc

    def predict_step(self, observation: ArmObservationFrame, state: ArmPredictorState | None):
        if state is None or observation.break_before:
            state = ArmPredictorState(ArmFeatureHistory(), np.zeros(self.cache_shape, dtype=np.float32),
                                      np.full((1, HISTORY_FRAMES), -1.e6, dtype=np.float32),
                                      observation.timestamp_s)
        features, base = state.features.update(observation)
        time_s = np.array([observation.timestamp_s - state.started_at_s], dtype=np.float32)
        input_values = (features[None], base[None], time_s, state.keys_values, state.times)
        started = perf_counter()
        positions, raw_variance, weights, keys_values, times = self._run(input_values)
        elapsed_ms = 1000. * (perf_counter() - started)
        if not all(np.isfinite(value).all() for value in (positions, raw_variance, weights)):
            raise DepthStrikeError("Arm motion model returned non-finite trajectories")
        state.keys_values, state.times = keys_values, times
        forecast = ArmForecast(positions[0], raw_variance[0] * self.variance_scale, weights[0],
                               observation.timestamp_s, elapsed_ms)
        return forecast, state
