"""Shared options for starting a DepthStrike game session."""
import os
from pathlib import Path
import sys


RGBD_SAMPLE_FRAMES = 600
ARM_MODEL_DIR = Path("models/astra_arm_motion")
ELBOW_MODEL_DIR = Path("models/astra_elbow_motion")
REVIEW_REQUEST = "review-3d.request"


def _unity_base_port():
    configured = os.environ.get("DEPTHSTRIKE_UNITY_PORT", "")
    if configured.isascii() and configured.isdecimal() and len(configured) <= 5:
        port = int(configured)
        if 1024 <= port <= 65534:
            return port
    return 9000


UNITY_PORT = _unity_base_port()


def _arm_model(root):
    for directory in (ELBOW_MODEL_DIR, ARM_MODEL_DIR):
        if all((root / directory / name).is_file() for name in ("arm-motion.onnx", "model.json")):
            return root / directory
    return None


def _launch_error(line):
    for cause, message in (
        ("depth device; found 0.", "未找到 Astra 深度接口。请检查 USB 连接和 Astra 驱动后重试。"),
        ("color interface; found 0.", "未找到 Astra 彩色接口。请重新连接相机后重试。"),
        ("Astra color interface could not open", "无法打开 Astra 彩色接口。请关闭占用相机的程序后重试。"),
        ("Waiting for Astra depth", "Astra 已连接，但收不到深度画面。请重新插拔或换到另一个直连 USB 口，再点「开始游戏」。"),
        ("Waiting for Astra color", "Astra 已连接，但收不到彩色画面。请关闭其他相机程序后，再点「开始游戏」。"),
    ):
        if cause in line:
            return message
    return line


def game_options(root, source, run, *, full, use_unity, replay_path=None, practice=False, hand_recovery=False,
                 dual_hand=False, unity_timing=False, arm_model=None, measure_fist_centers=False, record_rgbd=False,
                 incoming_balls=False, unity_port=UNITY_PORT):
    cmd = ["--intercept", "--source", source,
           "--intercept-log", str(run / "round.jsonl"), "--metrics", str(run / "metrics.json"),
           "--stop-file", str(run / "stop.request")]
    if replay_path is not None:
        cmd.extend(("--input", str(replay_path)))
        if source == "rgbd-replay":
            cmd.extend(("--config", str(root / "configs" / "intercept.json"), "--record", str(run / "pose.jsonl")))
    else:
        cmd.extend(("--record", str(run / "pose.jsonl")))
        if not practice:
            cmd.append("--incoming-balls" if incoming_balls else "--horizontal-birds")
            if full:
                cmd.append("--full-round")
    if practice:
        cmd.append("--practice")
    if dual_hand:
        cmd.append("--dual-hand")
    if use_unity:
        cmd.extend(("--unity-port", str(unity_port)))
        if arm_model is not None and source in {"astra-camera", "replay", "rgbd-replay"}:
            cmd.extend(("--arm-model", str(arm_model)))
        if unity_timing and source == "astra-camera":
            cmd.append("--unity-timing")
    if source in {"astra-camera", "rgbd-replay"}:
        if hand_recovery or measure_fist_centers:
            cmd.extend(("--hand-model", str(root / "models" / "hand_landmarker.task")))
        if measure_fist_centers:
            cmd.append("--measure-fist-centers")
    if source == "astra-camera":
        if record_rgbd:
            cmd.extend(("--record-rgbd", str(run / "rgbd"), "--frames", str(RGBD_SAMPLE_FRAMES)))
        runtime = root / ".cache" / "openni2"
        if (runtime / "OpenNI2.dll").is_file():
            cmd.extend(("--openni-dir", str(runtime)))
    return cmd


def game_command(root, source, run, **options):
    return [sys.executable, "-X", "utf8", "-m", "depthstrike", *game_options(root, source, run, **options)]
