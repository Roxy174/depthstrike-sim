"""Run the tracking, gameplay, and replay backend for one Unity game window."""

import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import importlib.util
import os
from pathlib import Path
from queue import Empty, SimpleQueue
from tempfile import mkdtemp
import threading

from . import cli, strike_report
from .game_runtime import REVIEW_REQUEST, _arm_model, _launch_error, game_options
from .skeleton_replay import export_skeleton_replay


def _service_game_exports(session, done, reports):
    request = session / REVIEW_REQUEST
    command = request.with_suffix(".open")
    while True:
        try:
            strike_report.publish_round_report(session / "round.jsonl", reports.get_nowait())
            continue
        except Empty:
            if done.wait(.1):
                if reports.empty():
                    return
                continue
        if not request.is_file():
            continue
        try:
            request.unlink()
            if command.exists():
                continue
            folder = Path(mkdtemp(prefix="review-3d-", dir=session.parent))
            index = folder / "replay.json"
            try:
                export_skeleton_replay(session / "round.jsonl", index)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                index.with_suffix(".error.txt").write_text(str(exc), encoding="utf-8")
            pending = command.with_suffix(".pending")
            pending.write_text(str(index), encoding="utf-8")
            pending.replace(command)
        except OSError as exc:
            print(f"Three-dimensional replay: {exc}")


@contextmanager
def _owner_lifetime(pid, stop, done):
    if pid is None:
        yield
        return

    import ctypes
    from ctypes import wintypes

    win = ctypes.WinDLL("kernel32", use_last_error=True)
    win.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    win.OpenProcess.restype = wintypes.HANDLE
    win.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    win.WaitForSingleObject.restype = wintypes.DWORD
    win.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = win.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())

    def watch():
        while not done.is_set():
            if win.WaitForSingleObject(handle, 100) == 0:
                try:
                    stop.touch()
                finally:
                    if not done.wait(7.):
                        os._exit(130)
                return

    monitor = threading.Thread(target=watch, daemon=True)
    monitor.start()
    try:
        yield
    finally:
        done.set()
        monitor.join()
        win.CloseHandle(handle)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True, type=Path)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--owner-pid", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--source", choices=("astra-camera", "demo"), default="astra-camera")
    args = parser.parse_args(argv)
    if not 1024 <= args.port <= 65534:
        parser.error("--port must leave room for the adjacent preview port")
    if args.owner_pid is not None and (os.name != "nt" or args.owner_pid <= 0):
        parser.error("--owner-pid requires a Windows game process")

    root = Path.cwd()
    session = args.session.resolve()
    session.mkdir(parents=True, exist_ok=True)
    stop = session / "stop.request"
    astra = args.source == "astra-camera"
    model = _arm_model(root) if astra and importlib.util.find_spec("onnxruntime") else None
    measure = astra and (root / "models/hand_landmarker.task").is_file()
    options = game_options(root, args.source, session, full=True, use_unity=True, dual_hand=True, unity_timing=astra,
                           arm_model=model, measure_fist_centers=measure, incoming_balls=True, unity_port=args.port)
    done = threading.Event()
    reports = SimpleQueue()
    exporter = threading.Thread(target=_service_game_exports, args=(session, done, reports), daemon=True)
    log = session / "session.log"
    with log.open("x", encoding="utf-8", buffering=1) as stream, redirect_stdout(stream), redirect_stderr(stream):
        try:
            with _owner_lifetime(args.owner_pid, stop, done):
                exporter.start()
                try:
                    code = 0 if stop.exists() else cli.main([*options, "--unity-only", "--game-form-score"],
                                                           on_round_finished=reports.put)
                finally:
                    done.set()
                    exporter.join(timeout=3.)
        except OSError as exc:
            print(f"DepthStrike: {exc}")
            code = 1
    if code:
        error = next((line for line in reversed(log.read_text(encoding="utf-8").splitlines())
                      if line.startswith("DepthStrike: ")), "")
        (session / "launch-error.txt").write_text(_launch_error(error) or "游戏引擎已退出。请重试。", encoding="utf-8")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
