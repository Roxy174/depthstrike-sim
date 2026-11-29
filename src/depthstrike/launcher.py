"""Single-machine launcher for playing, demonstrating and reviewing the project."""
import argparse
from contextlib import closing
from datetime import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
from tempfile import NamedTemporaryFile
import time

from . import presentation_theme as theme
from .game_runtime import (
    ARM_MODEL_DIR,
    ELBOW_MODEL_DIR,
    REVIEW_REQUEST,
    RGBD_SAMPLE_FRAMES,
    UNITY_PORT,
    _arm_model,
    _launch_error,
    game_command,
)


STOP_GRACE_S = 5.
UNITY_START_GRACE_S = 30.
PRODUCT_PLAYER = Path("outputs/product-player/main/AngryGroupmates.exe")
VERIFIED_PLAYER = Path("outputs/product-player/verified-chest-clear/AngryGroupmates.exe")
ARCHIVED_ASTRA_ROUND = Path("outputs/defense-delivery/astra-recorded-round/round.jsonl")
ARCHIVED_PROJECTION_CASE = Path("outputs/defense-delivery/why-3d-astra-case.json")
RERUN_REQUEST = "review-rerun.request"


def _rerun_runtime(root):
    """Resolve the optional local viewer, including a checkout-local pip target."""
    name = "rerun.exe" if os.name == "nt" else "rerun"
    runtime = root / ".cache" / "rerun-runtime"
    for source in (runtime / "rerun_sdk", runtime):
        executable = source / "rerun_cli" / name
        if executable.is_file() and (source / "rerun" / "__main__.py").is_file():
            paths = (str(source), str(runtime)) if source != runtime else (str(runtime),)
            return paths, executable
    installed = importlib.util.find_spec("rerun_cli")
    if installed is not None and installed.origin:
        executable = Path(installed.origin).with_name(name)
        if executable.is_file():
            return (), executable
    return None


def _occupied_unity_port(ports=(UNITY_PORT, UNITY_PORT + 1)):
    for port in ports:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            exclusive = getattr(socket, "SO_EXCLUSIVEADDRUSE", None)
            if exclusive is not None:
                probe.setsockopt(socket.SOL_SOCKET, exclusive, 1)
            try:
                probe.bind(("0.0.0.0", port))
            except OSError:
                return port
    return None


def _unity_ready(log):
    try:
        messages = log.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    return (f"UDP snapshot receiver listening on port {UNITY_PORT}." in messages
            and f"Camera preview receiver listening on port {UNITY_PORT + 1}." in messages)


def _integrated_unity_player(root):
    outputs = root / "outputs"
    candidates = []
    selector = root / ".cache" / "launcher-unity-player.txt"
    selections = [os.environ.get("DEPTHSTRIKE_PREVIEW_PLAYER"), str(PRODUCT_PLAYER), str(VERIFIED_PLAYER)]
    try:
        selections.append(selector.read_text(encoding="utf-8-sig").strip())
    except (OSError, UnicodeError):
        pass
    for entry in filter(None, selections):
        selection = Path(entry)
        if selection.is_absolute() or selection.name != "AngryGroupmates.exe":
            continue
        try:
            selected = (root / selection).resolve()
            if selected.is_relative_to(outputs.resolve()) and selected.name == selection.name:
                candidates.append(selected)
        except (OSError, RuntimeError, ValueError):
            continue
    candidates.append(outputs / "unity-player" / "AngryGroupmates.exe")
    for player in candidates:
        if player.is_file() and player.with_name("AngryGroupmates_Data").is_dir():
            return player
    return None


def _product_player(root):
    player = root / PRODUCT_PLAYER
    assembly = player.with_name("AngryGroupmates_Data") / "Managed/Assembly-CSharp.dll"
    return player if player.is_file() and assembly.is_file() else None


def _write_session_manifest(root, run, source, cmd, player):
    assembly = player.with_name("AngryGroupmates_Data") / "Managed/Assembly-CSharp.dll" if player else None
    digest = hashlib.sha256()
    for path in sorted((root / "src/depthstrike").rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0" + path.read_bytes())
    manifest = {"source": source, "dual_hand": "--dual-hand" in cmd, "command": cmd,
                "python_source_sha256": digest.hexdigest(),
                "unity_player": str(player) if player else None,
                "unity_assembly_sha256": hashlib.sha256(assembly.read_bytes()).hexdigest()
                if assembly and assembly.is_file() else None,
                "round_log": "round.jsonl", "metrics": "metrics.json"}
    if "--arm-model" in cmd:
        model_dir = root / Path(cmd[cmd.index("--arm-model") + 1])
        weights = model_dir / "arm-motion.onnx"
        if weights.is_file():
            manifest["arm_model_sha256"] = hashlib.sha256(weights.read_bytes()).hexdigest()
    (run / "session.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def unity_player(root):
    local_build = _integrated_unity_player(root)
    if local_build is not None:
        return local_build
    try:
        common = subprocess.check_output(
            ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=root,
            encoding="utf-8", stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    for location in (root, Path(common).parent):
        matches = sorted(location.glob("builds/*/*_Data"))
        for folder in matches:
            player = folder.with_name(folder.name.removesuffix("_Data") + ".exe")
            if player.is_file():
                return player
    return None


def _launcher_runs(root):
    runs = []
    for run in (root / "outputs" / "launcher").glob("*"):
        stamp = run.name.rsplit("-", 3)[1:]
        if run.is_dir() and [len(part) for part in stamp] == [8, 6, 6] and all(part.isdigit() for part in stamp):
            runs.append((stamp, run))
    return [run for _, run in sorted(runs, key=lambda item: item[0], reverse=True)]


def _replay_cache_path(root, recording):
    """Address a replay by its input bytes and the exact exporter and scoring code."""
    with recording.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256")
    for module in ("skeleton_replay.py", "strike_form.py", "config.py", "intercept_log.py"):
        path = Path(__file__).with_name(module)
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return root / ".cache" / "skeleton-replay" / (digest.hexdigest() + ".json")


def _publish_replay_cache(root, recording, replay, cache_path):
    """Publish only complete exports of the source revision selected by the launcher."""
    if _replay_cache_path(root, recording) != cache_path:
        return
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=cache_path.parent, delete=False) as stream:
            temporary = Path(stream.name)
        shutil.copyfile(replay, temporary)
        temporary.replace(cache_path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _round_log_status(run, *, interrupted=False):
    from .intercept_log import read_log

    statuses = set()
    latest = None
    has_targets = False
    with closing(read_log(run / "round.jsonl", allow_incomplete_tail=interrupted)) as stream:
        next(stream)
        for row in stream:
            latest = row["status"]
            statuses.add(latest)
            has_targets |= row["active_target"] is not None and latest != "CALIBRATING"
    return statuses, latest, has_targets


def _find_recording(root):
    """Prefer a finished round and return its session and usable input path."""
    from .recording import PoseReplaySource

    recent_partial = None
    for run in _launcher_runs(root):
        try:
            try:
                metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))["metadata"]
                finalized = metrics["status"] == "ok" and metrics["summary"]["frames"] > 0
            except FileNotFoundError:
                finalized = False
            if run.name.rsplit("-", 3)[0] in ("replay", "rgbd-replay"):
                continue
            statuses, last_status, _ = _round_log_status(run)
            pose_path = run / "pose.jsonl"
            if finalized:
                try:
                    with PoseReplaySource(pose_path) as pose:
                        if pose.read() is not None:
                            if "FINISHED" in statuses:
                                return run, pose_path
                            if recent_partial is None and "RUNNING" in statuses:
                                recent_partial = run, pose_path
                except (OSError, ValueError):
                    pass
            # A terminal round is written before the launcher exits or writes its metrics.
            if last_status == "FINISHED":
                return run, run / "round.jsonl"
        except (OSError, KeyError, TypeError, ValueError, StopIteration):
            continue
    return recent_partial


def latest_recording(root):
    selection = _find_recording(root)
    return selection[0] if selection is not None else None


def latest_rgbd_recording(root):
    """Find a finalized capture with a readable first color/depth pair."""
    from .recording import RGBDReplaySource

    for run in _launcher_runs(root):
        clip = run / "rgbd"
        if not clip.is_dir():
            continue
        try:
            metadata = json.loads((run / "metrics.json").read_text(encoding="utf-8"))["metadata"]
            if metadata["status"] != "ok" or metadata["summary"]["frames"] <= 0:
                continue
            with RGBDReplaySource(clip) as recording:
                if recording.read() is not None:
                    return clip
        except (OSError, KeyError, TypeError, ValueError):
            continue
    return None


def latest_review_run(root):
    """Select the newest original game with saved target samples."""
    from .intercept_log import INTERRUPTION_MARKER

    for run in _launcher_runs(root):
        if run.name.rsplit("-", 3)[0] in ("replay", "rgbd-replay"):
            # A playback may have been closed before reaching the original results.
            continue
        try:
            interrupted = (run / INTERRUPTION_MARKER).is_file()
            closed = False
            if not interrupted:
                try:
                    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))["metadata"]
                    closed = metrics["status"] in ("ok", "partial")
                except FileNotFoundError:
                    pass
            _, last_status, has_targets = _round_log_status(run, interrupted=interrupted)
            if has_targets and (closed or interrupted or last_status == "FINISHED"):
                return run
        except (OSError, KeyError, TypeError, ValueError, StopIteration):
            continue
    return None


def _startup_report(root, deck):
    from .config import load_config

    issues = {}
    try:
        load_config(root / "configs/intercept.json")
    except (OSError, TypeError, ValueError) as exc:
        issues["demo_config"] = str(exc)

    try:
        import tkinter as tk
        from tkinter import ttk
    except (ImportError, OSError) as exc:
        issues["tkinter"] = str(exc)
    else:
        try:
            window = tk.Tk()
            try:
                window.withdraw()
                ttk.Frame(window).pack()
                window.update_idletasks()
            finally:
                window.destroy()
        except tk.TclError as exc:
            issues["tkinter"] = str(exc)

    backend = None
    if os.environ.get("DEPTHSTRIKE_NO_DISPLAY"):
        issues["opencv"] = "DEPTHSTRIKE_NO_DISPLAY disables the game window."
    else:
        try:
            import cv2

            backend = cv2.currentUIFramework()
            if not backend:
                issues["opencv"] = "OpenCV has no window backend. Install the display dependencies."
        except (AttributeError, ImportError, OSError) as exc:
            issues["opencv"] = str(exc)

    openni = root / ".cache/openni2"
    return {"demo_config": "demo_config" not in issues, "tkinter": "tkinter" not in issues,
            "opencv": "opencv" not in issues, "opencv_ui_backend": backend,
            "mediapipe": importlib.util.find_spec("mediapipe") is not None,
            "lite_pose_model": (root / "models/pose_landmarker_lite.task").is_file(),
            "hand_landmarker_model": (root / "models/hand_landmarker.task").is_file(),
            "arm_forecast_weights": _arm_model(root) is not None,
            "arm_forecast_model": str(_arm_model(root) or ""),
            "arm_forecast_runtime": importlib.util.find_spec("onnxruntime") is not None,
            "astra_openni_runtime": ((openni / "OpenNI2.dll").is_file()
                                     and (openni / "OpenNI2/Drivers/orbbec.dll").is_file()),
            "unity_player": bool(unity_player(root)), "product_player": str(_product_player(root) or ""),
            "rerun_viewer": _rerun_runtime(root) is not None,
            "defense_deck": deck.is_file(), "issues": issues}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    diagnostics = parser.add_mutually_exclusive_group()
    diagnostics.add_argument("--check", action="store_true")
    diagnostics.add_argument("--list-cameras", action="store_true", help="enumerate cameras without opening capture")
    diagnostics.add_argument("--play", action="store_true", help="open the formal Astra two-hand game")
    diagnostics.add_argument("--demo", action="store_true", help="open the same Unity build with synthetic input")
    diagnostics.add_argument("--catch", action="store_true", help="intercept incoming birds in first person with Astra")
    diagnostics.add_argument("--catch-demo", action="store_true", help="demonstrate the first-person incoming birds round")
    diagnostics.add_argument("--review-3d", action="store_true", help="review the local Astra sample or latest round in Unity")
    diagnostics.add_argument("--review-rerun", action="store_true", help="review the local Astra sample or latest round in Rerun")
    args = parser.parse_args(argv)
    if args.list_cameras:
        from .cli import main as game_main

        return game_main(["--list-cameras"])
    root = Path.cwd()
    deck = root / "outputs" / "defense-delivery" / "飞鸟拦截答辩-本机版.pptx"
    if args.check:
        report = _startup_report(root, deck)
        print(json.dumps(report, indent=2))
        return int(bool(report["issues"]))

    import tkinter as tk
    from tkinter import ttk

    app = tk.Tk()
    app.title("愤怒的群友")
    theme.style_review(app)
    panel = tk.Frame(app, bg=theme.INK, padx=30, pady=26)
    panel.pack(fill="both", expand=True)
    panel.columnconfigure(0, weight=1)
    panel.rowconfigure(3, weight=1)
    title = tk.Label(panel, text="愤怒的群友", bg=theme.INK, fg=theme.IVORY,
                     font=(theme.UI_FONT, 26, "bold"), anchor="w")
    title.grid(row=0, column=0, sticky="ew")
    ttk.Label(panel, text="Astra 双手体感拳击", style="Review.Note.TLabel").grid(
        row=1, column=0, sticky="w", pady=(3, 23))

    integrated_player = _integrated_unity_player(root)
    use_unity = integrated_player is not None
    arm_model_dir = _arm_model(root)
    have_arm_model = arm_model_dir is not None and importlib.util.find_spec("onnxruntime") is not None
    official = _product_player(root)
    hand_mode = "fist" if official and (root / "models/hand_landmarker.task").is_file() else "pose"
    status = tk.StringVar()
    state = {"child": None, "unity": None, "pending": None, "review": None,
             "game_dir": None, "player": None, "strict_player": False, "stop_requested": False,
             "stop_deadline": None, "forced_stop": False, "closing": False, "timing": False, "start_failure": None}
    env = {**os.environ, "PYTHONPATH": str(root / "src"), "PYTHONUTF8": "1"}
    rerun_paths, rerun_executable = _rerun_runtime(root) or ((), None)
    rerun_env = {**env, "PYTHONPATH": os.pathsep.join((env["PYTHONPATH"], *rerun_paths))}
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    def new_run(prefix):
        path = root / "outputs" / "launcher" / (prefix + "-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
        path.mkdir(parents=True)
        return path

    def read_error(path, prefix="DepthStrike: "):
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return ""
        return next((line for line in reversed(lines) if line.startswith(prefix)), "")

    def stop_unity():
        player = state["unity"]
        if player is not None and player.poll() is None:
            player.terminate()
        state["unity"] = None

    def stop_review(review):
        for key in ("exporter", "job"):
            if key == "job" and review.get("embedded"):
                continue
            process = review.get(key)
            if process is not None and process.poll() is None:
                try:
                    process.terminate()
                except OSError as exc:
                    if process.poll() is None:
                        print(f"Could not stop the replay {key}. {exc}", file=sys.stderr)

    def busy():
        return state["child"] is not None or state["pending"] is not None

    def cancel_unity_start(message):
        state["pending"] = None
        stop_unity()
        if state["child"] is None:
            state["game_dir"] = None
        else:
            state["start_failure"] = message
            if not stop_game():
                state.update(stop_requested=True, stop_deadline=time.monotonic())
        status.set(message)

    def launch_game(run, source, replay_path, *, companion=False, message=None, practice=False, recover=False,
                    dual_hand=False, timing=False, measure_fist_centers=False, record_rgbd=False, incoming_balls=False,
                    gate=None):
        model = arm_model_dir if not record_rgbd and have_arm_model and official is not None else None
        cmd = game_command(root, source, run, full=True, use_unity=companion, replay_path=replay_path,
                           practice=practice, hand_recovery=recover, dual_hand=dual_hand, unity_timing=timing,
                           arm_model=model,
                           measure_fist_centers=measure_fist_centers, record_rgbd=record_rgbd, incoming_balls=incoming_balls)
        if companion and state["strict_player"]:
            cmd.append("--unity-only")
            if dual_hand and not practice and source in {"astra-camera", "demo"}:
                cmd.append("--game-form-score")
        if gate is not None:
            cmd.extend(("--unity-launch-gate", str(gate)))
        _write_session_manifest(root, run, source, cmd, state["player"] if companion else None)
        with (run / "session.log").open("wb") as log:
            state["child"] = subprocess.Popen(cmd, cwd=root, env=env, stdout=log,
                                              stderr=subprocess.STDOUT, creationflags=creationflags)
        state["game_dir"] = run
        state["timing"] = "--unity-timing" in cmd
        if record_rgbd and message is None:
            message = f"正在录制彩深 · 保存至本机，最多 {RGBD_SAMPLE_FRAMES} 帧"
        if source == "rgbd-replay" and message is None:
            message = "正在使用当前识别设置重测已录制的彩深片段"
        if practice and message is None:
            message = "已启动双手练习 · 两只手可分别跟随"
        if dual_hand and message is None:
            message = "已启动 Astra 双手试打" if source == "astra-camera" else "已启动双手自动演示"
        if state["strict_player"] and companion and gate is None:
            mode = "第一人称迎面飞鸟" if incoming_balls else "第一人称横飞鸟"
            message = f"{mode}已开始。稍后可在结算页复盘。"
        status.set(message or ("Unity 画面已连接 · 已启动回合" if companion else "已启动回合 · 游戏窗口内按 Q 返回"))

    def advance_unity_start():
        pending = state["pending"]
        run = pending["run"]
        gate = pending["gate"]
        if gate is not None:
            if state["child"].poll() is not None:
                state["pending"] = None
                return
            if state["unity"] is None:
                if not gate.with_suffix(".capture-ready").is_file():
                    if time.monotonic() >= pending["deadline"]:
                        cancel_unity_start("Astra 初始化超时。请检查 USB 连接后重试。")
                    return
                try:
                    occupied = _occupied_unity_port()
                    if occupied is not None:
                        cancel_unity_start(f"端口 {occupied} 正被使用 · 请关闭旧游戏后重试。")
                        return
                    state["unity"] = subprocess.Popen(pending["command"], cwd=state["player"].parent)
                except OSError as exc:
                    cancel_unity_start(f"正式 Unity 无法启动 · {exc}")
                    return
                pending["deadline"] = time.monotonic() + UNITY_START_GRACE_S
                status.set("Astra 彩深已接入，正在打开飞鸟场景…")
        companion = state["strict_player"] or use_unity
        message = None
        if companion:
            exit_code = state["unity"].poll()
            if exit_code == 0:
                cancel_unity_start("Unity 在标题页已关闭 · 已取消启动。")
                return
            if exit_code is not None:
                if state["strict_player"]:
                    cancel_unity_start(f"游戏启动失败（退出码 {exit_code}）。请重试。")
                    return
                companion = False
                message = f"Unity 启动失败（退出码 {exit_code}） · 已启动本机游戏。"
            elif not _unity_ready(run / "unity.log"):
                if time.monotonic() < pending["deadline"]:
                    return
                if state["strict_player"]:
                    cancel_unity_start("游戏启动超时。请重试。")
                    return
                companion = False
                message = "Unity 启动超时 · 已启动本机游戏。"
        if not companion:
            stop_unity()
        state["pending"] = None
        try:
            if gate is not None:
                gate.touch(exist_ok=False)
                mode = "迎面飞鸟" if pending["options"]["incoming_balls"] else "横飞鸟"
                status.set(f"Astra 彩深已接入 · 第一人称{mode}")
            else:
                launch_game(run, pending["source"], pending["replay_path"], companion=companion, message=message,
                            **pending["options"])
        except OSError as exc:
            cancel_unity_start(str(exc))

    def poll():
        if state["pending"] is not None:
            advance_unity_start()
        job = state["child"]
        deadline = state["stop_deadline"]
        if job is not None and job.poll() is None and deadline is not None and time.monotonic() >= deadline:
            state["stop_deadline"] = None
            try:
                job.terminate()
                state["forced_stop"] = True
            except OSError as exc:
                if job.poll() is None:
                    state["stop_requested"] = False
                    state["closing"] = False
                    status.set(f"无法结束回合 · {exc}")
                    refresh_controls()
        if job is not None and job.poll() is not None:
            state["child"] = None
            stop_unity()
            run = state["game_dir"]
            error = read_error(run / "session.log")
            if (state["forced_stop"] or job.returncode) and (run / "round.jsonl").is_file():
                from .intercept_log import INTERRUPTION_MARKER

                try:
                    (run / INTERRUPTION_MARKER).touch()
                except OSError as exc:
                    print(f"DepthStrike could not mark the interrupted recording. {exc}", file=sys.stderr)
            if state["start_failure"] is not None:
                status.set(state["start_failure"])
            elif state["forced_stop"]:
                status.set(f"回合无响应，已结束进程 · 已写入的日志位于 {run.name}")
            else:
                if job.returncode:
                    status.set(_launch_error(error) or f"回合已退出 · {run.name}")
                else:
                    message = f"已保存记录 · {run.name}"
                    if state["timing"]:
                        from .motion_challenge import write_json_exclusive
                        from .unity_timing import summarize_timing
                        try:
                            write_json_exclusive(run / "latency.json", summarize_timing(run / "unity.log"))
                        except (OSError, ValueError, KeyError, TypeError):
                            message += " · 帧时报告未生成，可查看 Unity 日志"
                        else:
                            message += " · 已保存帧时报告"
                    status.set(message)
            state.update(game_dir=None, stop_requested=False, stop_deadline=None,
                         forced_stop=False, timing=False, start_failure=None)
        elif job is not None and state["unity"] is not None and state["unity"].poll() is not None:
            state["unity"] = None
            if not state["stop_requested"]:
                if state["strict_player"]:
                    stop_game()
                else:
                    status.set("Unity 显示已退出 · 本机游戏继续。请在本机游戏窗口操作。")
        review = state["review"]
        if review is not None and review.get("embedded") and (review["run"] / "replay.closed").is_file():
            stop_review(review)
            state["review"] = review = None
            status.set("已返回回合结算。")
        if state["game_dir"] is not None:
            request = state["game_dir"] / REVIEW_REQUEST
            if request.is_file():
                try:
                    request.unlink()
                    if not state["closing"] and review is None:
                        game = state["unity"]
                        capability = "[SkeletonReplay] Embedded replay available."
                        if game is not None and game.poll() is None and read_error(request.parent / "unity.log", prefix=capability):
                            review_skeleton(request.parent / "round.jsonl", embedded=game)
                        else:
                            review_skeleton(request.parent / "round.jsonl")
                        review = state["review"]
                except OSError as exc:
                    status.set(f"无法读取复盘请求 · {exc}")
            external_request = state["game_dir"] / RERUN_REQUEST
            if external_request.is_file():
                try:
                    external_request.unlink()
                    if not state["closing"] and review is None:
                        review_rerun(external_request.parent / "round.jsonl")
                        review = state["review"]
                except OSError as exc:
                    status.set(f"无法读取 Rerun 复盘请求 · {exc}")
        if state["closing"] and state["child"] is None:
            if review is not None:
                stop_review(review)
            app.destroy()
            return
        if review is not None and review.get("rerun_stage"):
            advance_rerun(review)
        elif review is not None:
            code = review["job"].poll()
            if code is not None:
                stop_review(review)
                state["review"] = None
                if code and (not busy() or review.get("scene_player") is not None):
                    prefix = "Three-dimensional replay: " if review.get("scene_player") is not None else "Replay gallery: "
                    error = read_error(review["run"] / "session.log", prefix=prefix)
                    status.set(error or "复盘打开失败 · 可查看记录目录中的 session.log")
                elif not review["ready"] and review.get("scene_player") is not None:
                    status.set("已关闭三维复盘。")
            elif review.get("scene_player") is not None:
                advance_replay_scene(review)
        refresh_controls()
        app.after(250, poll)

    def start(source, replay_path=None, *, practice=False, dual_hand=False, record_rgbd=False, product=False,
              local_only=False, incoming_balls=False):
        nonlocal use_unity
        if busy():
            status.set("请先结束当前回合或取消启动。")
            return
        try:
            player = None
            if product:
                player = _product_player(root)
            elif use_unity and not local_only:
                player = unity_player(root)
            if product and player is None:
                status.set("找不到游戏文件。请检查 outputs/product-player 后重试。")
                return
            state.update(player=player, strict_player=product)
            tracking = hand_mode if source in {"astra-camera", "rgbd-replay"} and not record_rgbd else "pose"
            options = {"practice": practice, "dual_hand": dual_hand, "incoming_balls": incoming_balls,
                       "record_rgbd": record_rgbd,
                       "recover": tracking == "wrist", "measure_fist_centers": tracking == "fist",
                       "timing": (source == "astra-camera" and sys.platform == "win32"
                                  and player is not None and (product or player == integrated_player) and official is not None)}
            prefix = "practice-" if practice and source != "rgbd-replay" else "dual-" if dual_hand else ""
            if incoming_balls:
                prefix = "incoming-"
            run = new_run(prefix + source)
            if player is None:
                message = None
                if use_unity and not local_only:
                    use_unity = False
                    message = "未找到 Unity 成品 · 已启动本机游戏。"
                launch_game(run, source, replay_path, message=message, **options)
                return
            occupied = _occupied_unity_port()
            if occupied is not None:
                if product:
                    status.set(f"端口 {occupied} 正被使用 · 请关闭旧游戏后重试。")
                    return
                launch_game(run, source, replay_path,
                            message=f"Unity 端口 {occupied} 已被占用 · 已启动本机{'练习' if practice else '游戏'}。",
                            **options)
                return
            command = [str(player), "-screen-fullscreen", "0", "-logFile", str(run / "unity.log")]
            if product and source in {"astra-camera", "demo"}:
                command.extend(("--depthstrike-review-request", str(run / REVIEW_REQUEST)))
                if rerun_executable is not None:
                    command.extend(("--depthstrike-rerun-request", str(run / RERUN_REQUEST)))
            if product or player == integrated_player:
                command.append("--depthstrike-mute")
            pending = {"run": run, "source": source, "replay_path": replay_path, "options": options,
                       "deadline": time.monotonic() + UNITY_START_GRACE_S, "gate": None, "command": command}
            if product and source == "astra-camera":
                pending["gate"] = run / "unity.launch"
                launch_game(run, source, replay_path, companion=True, gate=pending["gate"],
                            message="正在连接 Astra 彩深相机…", **options)
                state["pending"] = pending
                return
            try:
                state["unity"] = subprocess.Popen(command, cwd=player.parent)
            except OSError as exc:
                if product:
                    status.set(f"正式 Unity 无法启动 · {exc}")
                    return
                launch_game(run, source, replay_path,
                            message=f"Unity 无法启动 · 已启动本机{'练习' if practice else '游戏'}。",
                            **options)
                return
            state.update(pending=pending, game_dir=run)
            status.set("正在打开正式双手飞鸟场景…" if product else "正在打开游戏窗口…")
        except OSError as exc:
            if state["child"] is None:
                stop_unity()
            status.set(str(exc))

    def stop_game():
        if state["pending"] is not None:
            cancel_unity_start("已取消启动。")
            return True
        run = state["game_dir"]
        if run is None or state["stop_requested"]:
            return True
        try:
            (run / "stop.request").touch()
        except OSError as exc:
            status.set(f"无法请求结束回合 · {exc}")
            return False
        state["stop_requested"] = True
        state["stop_deadline"] = time.monotonic() + STOP_GRACE_S
        status.set("正在结束回合并保存记录。")
        refresh_controls()
        return True

    def advance_replay_scene(review):
        run = review["run"]
        index = run / "replay.json"
        exporter = review.get("exporter")
        if exporter is not None and (code := exporter.poll()) is not None:
            review["exporter"] = None
            if code or not index.is_file():
                error = read_error(run / "session.log", prefix="Three-dimensional replay: ")
                detail = error.removeprefix("Three-dimensional replay: ") or "未生成可读取的复盘索引。"
                try:
                    index.with_suffix(".error.txt").write_text(detail, encoding="utf-8")
                except OSError:
                    stop_review(review)
                    state["review"] = None
                status.set(f"三维复盘整理失败 · {detail}")
                return
            try:
                _publish_replay_cache(root, review["recording"], index, review["cache"])
            except OSError as exc:
                print(f"Could not cache the 3D replay. {exc}", file=sys.stderr)
        if review["embedded"]:
            loaded = index.with_suffix(".loaded").is_file()
        else:
            loaded = not review["ready"] and read_error(run / "unity.log", prefix="[SkeletonReplay] Loaded ")
        if not review["ready"] and loaded:
            review["ready"] = True
            status.set(f"已打开 {review['source'].name} 的三维复盘")

    def review_source():
        sample = root / ARCHIVED_ASTRA_ROUND
        latest = None if sample.is_file() else latest_review_run(root)
        return latest / "round.jsonl" if latest else sample

    def start_rerun_job(run, command):
        with (run / "session.log").open("ab") as log:
            return subprocess.Popen(command, cwd=root, env=rerun_env, stdout=log, stderr=subprocess.STDOUT,
                                    creationflags=creationflags)

    def advance_rerun(review):
        code = review["job"].poll()
        if code is None:
            return
        run, replay = review["run"], review["file"]
        if review["rerun_stage"] == "export" and code == 0 and replay.is_file():
            try:
                review["job"] = start_rerun_job(
                    run, [str(rerun_executable), "--bind", "127.0.0.1", "--port", "0", str(replay)]
                )
            except OSError as exc:
                state["review"] = None
                status.set(f"无法打开 Rerun 三维复盘 · {exc}")
                return
            review["rerun_stage"] = "viewer"
            status.set(f"正在打开 Rerun · {review['source'].name}")
            return
        state["review"] = None
        if code or review["rerun_stage"] == "export":
            error = read_error(run / "session.log", prefix="Rerun replay: ")
            status.set(error or f"Rerun 复盘未能打开 · 详见 {run.name} 的 session.log")
        else:
            status.set("已关闭 Rerun 三维复盘。")

    def review_rerun(recording=None):
        if state["review"] is not None:
            status.set("已有复盘窗口，请关闭后再打开另一份。")
            return
        if rerun_executable is None:
            status.set("Rerun 尚未安装 · 可用 Setup-Demo.ps1 -Rerun 安装。")
            return
        recording = review_source() if recording is None else recording
        if not recording.is_file():
            status.set("找不到可用的回合记录，请先完成一局或选择历史回合。")
            return
        try:
            run = new_run("review-rerun")
            replay = run / "replay.rrd"
            cache = _replay_cache_path(root, recording)
            source = cache if cache.is_file() else recording
            job = start_rerun_job(run, [sys.executable, "-m", "depthstrike.rerun_replay", str(source), str(replay)])
            state["review"] = {"job": job, "run": run, "source": recording.parent,
                               "file": replay, "rerun_stage": "export"}
            status.set("正在整理三维骨架、命中事件和动作曲线…")
        except OSError as exc:
            status.set(f"无法启动 Rerun 复盘 · {exc}")

    def review_skeleton(recording=None, *, embedded=None):
        if state["review"] is not None:
            status.set("已有复盘窗口，请关闭后再打开另一份。")
            return
        if official is None:
            status.set("三维复盘需要当前 Unity 成品，请先构建正式版。")
            return
        if recording is None:
            recording = review_source()
        if not recording.is_file():
            status.set("找不到可用的回合记录，请先完成一局或选择历史回合。")
            return
        try:
            run = new_run("review-3d")
            cache = _replay_cache_path(root, recording)
            review = {"run": run, "source": recording.parent, "ready": False, "scene_player": official,
                      "recording": recording, "cache": cache, "embedded": embedded is not None}
            index = run / "replay.json"
            cache_hit = False
            if cache.is_file():
                try:
                    shutil.copyfile(cache, index)
                except OSError:
                    index.unlink(missing_ok=True)
                else:
                    (run / "session.log").write_text("3D replay index cache hit.\n", encoding="utf-8")
                    cache_hit = True
            if embedded is not None:
                review["job"] = embedded
            else:
                graphics = ["-force-d3d11"] if sys.platform == "win32" else []
                waiting = [] if cache_hit else ["--depthstrike-replay-wait"]
                review["job"] = subprocess.Popen(
                    [str(official), *graphics, "-screen-fullscreen", "0", "--depthstrike-replay", str(index),
                     *waiting, "-logFile", str(run / "unity.log")], cwd=official.parent, env=env)
            state["review"] = review
            try:
                if not cache_hit:
                    with (run / "session.log").open("wb") as log:
                        review["exporter"] = subprocess.Popen(
                            [sys.executable, "-m", "depthstrike.skeleton_replay", str(recording), str(index)],
                            cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, creationflags=creationflags)
                if embedded is not None:
                    request = recording.parent / REVIEW_REQUEST
                    pending = request.with_suffix(".pending")
                    pending.write_text(str(index), encoding="utf-8")
                    pending.replace(request.with_suffix(".open"))
            except OSError:
                stop_review(review)
                state["review"] = None
                raise
            status.set("正在整理三维骨架与命中片段…")
        except OSError as exc:
            status.set(f"无法启动三维复盘 · {exc}")

    def start_astra():
        start("astra-camera", dual_hand=True, product=True, incoming_balls=True)
        refresh_controls()

    start_button = ttk.Button(panel, text="开始游戏", style="Review.Primary.TButton", command=start_astra)
    start_button.grid(row=2, column=0, sticky="ew", ipady=7)

    footer = tk.Frame(panel, bg=theme.INK)
    footer.grid(row=3, column=0, sticky="sew", pady=(18, 0))
    footer.columnconfigure(0, weight=1)
    footer.rowconfigure(0, minsize=42)
    status_line = ttk.Label(footer, wraplength=330, textvariable=status, style="Review.Note.TLabel")
    status_line.grid(row=0, column=0, sticky="ew")
    stop_button = ttk.Button(footer, text="结束回合", command=stop_game, style="Review.TButton")
    stop_button.grid(row=0, column=1, padx=(10, 0))
    stop_button.grid_remove()
    footer.bind("<Configure>", lambda event: status_line.configure(
        wraplength=max(120, event.width - (stop_button.winfo_reqwidth() + 10 if busy() else 0))))
    app.update_idletasks()
    app.minsize(410, max(235, panel.winfo_reqheight()))
    app.geometry(f"500x{max(248, panel.winfo_reqheight())}")

    def refresh_controls():
        active = busy()
        ready = not active and not state["closing"]
        start_button.state(["!disabled" if ready else "disabled"])
        if active:
            stop_button.grid()
            stop_button.state(["disabled" if state["stop_requested"] or state["closing"] else "!disabled"])
        else:
            stop_button.grid_remove()

    def close_window():
        if not state["closing"] and stop_game():
            state["closing"] = True
            refresh_controls()

    app.protocol("WM_DELETE_WINDOW", close_window)
    if args.play or args.demo or args.catch or args.catch_demo:
        app.after_idle(lambda: start("astra-camera" if args.play or args.catch else "demo",
                                     product=True, dual_hand=True, incoming_balls=args.catch or args.catch_demo))
    elif args.review_3d:
        app.after_idle(review_skeleton)
    elif args.review_rerun:
        app.after_idle(review_rerun)
    poll()
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
