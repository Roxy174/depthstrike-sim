"""Short, local Astra observability check for the defense launcher."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from .astra_preview import FRAMING_LIMIT_S
from .intercept_preflight import summarize
from .ui_text import CAPTURE_TIMEOUTS


CAPTURE_DEADLINE_S = 35


def collect_report(run, capture_exit, frames_requested):
    log = run / "stationary.jsonl"
    metrics_path = run / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else {}
    session = metrics.get("session", {})
    metadata = metrics.get("metadata", {})
    camera = metadata.get("tracking_quality", {})
    tracked = metadata.get("tracked_hand_quality", {})
    stages = metrics.get("stages", {})
    report = {
        "capture_exit": capture_exit,
        "frames_requested": frames_requested,
        "frames_received": session.get("frames", 0),
        "timeouts": session.get("timeouts", 0),
        "timeout_reasons": session.get("timeout_reasons", {}),
        "software_stages": {stage: stages[stage] for stage in
                            ("capture", "pose", "fusion", "simulation", "render", "completed_frame") if stage in stages},
        "hands": {},
    }
    termination = metadata.get("summary", {}).get("termination")
    if capture_exit == 0 and termination in ("quit", "framing_timeout"):
        report["state"] = "cancelled" if termination == "quit" else "framing_timeout"
        return report
    if log.is_file():
        for hand in ("left", "right"):
            try:
                data = summarize(log, hand)
                camera_counts = camera.get("hands", {}).get(hand)
                if camera_counts is not None and camera.get("frames") == data["frames"]:
                    seen = camera_counts.get("pose_confident", 0)
                    data["rgb"] = {"observed_frames": seen, "observed_fraction": seen / data["frames"]}
                counts = tracked.get("hands", {}).get(hand)
                if counts is not None and tracked.get("frames") == data["frames"]:
                    observed = counts.get("measured_3d", 0)
                    fraction = observed / data["frames"]
                    rate = data["accepted_frame_rate_hz"]
                    data["filtered"] = {"observed_frames": observed, "observed_fraction": fraction,
                                        "observed_wrist_rate_hz": rate * fraction if rate is not None else None,
                                        "observability": counts}
                report["hands"][hand] = data
            except (OSError, ValueError, KeyError, TypeError, StopIteration) as exc:
                report["error"] = str(exc)
                break
    if capture_exit != 0:
        report["state"] = "capture_error"
        error = metadata.get("error")
        if error:
            report["error"] = error
    elif log.is_file() and "error" in report:
        report["state"] = "log_error"
    elif not report["hands"] or report["frames_received"] < frames_requested:
        report["state"] = "incomplete"
    else:
        report["state"] = "sampled"
    return report


def describe_report(report):
    state = report["state"]
    reasons = report.get("timeout_reasons", {})
    dominant = max(reasons, key=reasons.get, default=None)
    detail = ""
    if dominant in CAPTURE_TIMEOUTS:
        detail = f" · 超时 {report['timeouts']} 次，{CAPTURE_TIMEOUTS[dominant]} {reasons[dominant]} 次"
    if state == "cancelled":
        return f"已取消 Astra 首测 · 已保存 {report['frames_received']} 帧记录。"
    if state == "framing_timeout":
        return "Astra 取景已结束。重新打开首测后，确认手腕入镜并按空格开始。"
    if state == "capture_error":
        return "Astra 采集失败 · " + report.get("error", "请检查设备连接和会话日志。") + detail
    if state == "capture_timeout":
        return f"Astra 采集超时 · 已结束本次采集（{report['timeout_s']:g} 秒）。请检查相机连接后重试。"
    if state == "log_error":
        return "Astra 记录读取失败 · " + report["error"]
    if state == "incomplete":
        return f"采集未完成 · {report['frames_received']}/{report['frames_requested']} 帧" + detail
    hands = report["hands"]
    labels = {"left": "左腕", "right": "右腕"}
    fractions = {hand: data.get("filtered", {}).get("observed_fraction", data["measured_fraction"])
                 for hand, data in hands.items()}
    rates = []
    for hand, label in labels.items():
        data = hands[hand]
        rgb = data.get("rgb")
        if rgb is not None and "filtered" in data:
            rates.append(f"{label} 二维 {rgb['observed_fraction']:.0%} / 融合 {data['measured_fraction']:.0%} / 滤后 {fractions[hand]:.0%}")
        else:
            rates.append(f"{label}有效 {fractions[hand]:.0%}")
    best_hand = max(fractions, key=fractions.get)
    best = hands[best_hand]
    ready = [labels[hand] for hand, data in hands.items()
             if fractions[hand] >= .90 and data.get("neutral_hold_completed")]
    if best["over_tracking_gap"] or best.get("nonmonotonic_intervals") or report["timeouts"]:
        finding = "检查帧间隔与采集超时后再开局。"
    elif fractions[best_hand] < .90:
        if best["measured_fraction"] >= .90:
            finding = "滤后腕点有效率偏低，请查看位置跳变或左右腕点归属。"
        elif best.get("rgb", {}).get("observed_fraction", 0.) >= .90:
            finding = "融合深度有效率偏低，请查看人体掩膜、深度空洞和对齐。"
        else:
            finding = "先调整取景、袖口和手腕遮挡。"
    elif ready:
        finding = f"{'、'.join(ready)}完成近身保持。试玩时先近身保持，再舒适前伸。"
    elif any(data.get("neutral_hold_completed") is False for data in hands.values()):
        finding = "尚未完成近身保持。请让手腕持续入镜并稳住，再测一次。"
    else:
        finding = "游戏内先近身保持，再向相机前伸。"
    rate = best.get("accepted_frame_rate_hz")
    cadence = f"，输入 {rate:.1f} 帧/秒" if rate is not None else ""
    return f"Astra 观察 · {report['frames_received']} 帧{cadence}。{'，'.join(rates)}。{finding}{detail}"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=150)
    parser.add_argument("--openni-dir", type=Path)
    parser.add_argument("--preview", action="store_true", help="show camera framing and wait for Space before sampling")
    args = parser.parse_args(argv)
    if args.frames <= 0:
        parser.error("--frames must be positive")
    run = args.output
    run.mkdir(parents=True, exist_ok=True)
    report_path = run / "preflight.json"
    if any((run / name).exists() for name in ("preflight.json", "stationary.jsonl", "metrics.json")):
        parser.error("Choose a new output directory to preserve existing observations.")
    capture = [sys.executable, "-X", "utf8", "-u", "-m", "depthstrike",
               "--intercept", "--source", "astra-camera", "--preflight-preview" if args.preview else "--headless",
               "--frames", str(args.frames),
               "--max-seconds", "25", "--intercept-log", str(run / "stationary.jsonl"),
               "--metrics", str(run / "metrics.json"), "--stop-file", str(run / "stop.request")]
    if args.openni_dir is not None:
        capture.extend(("--openni-dir", str(args.openni_dir)))
    capture_deadline = CAPTURE_DEADLINE_S + (FRAMING_LIMIT_S if args.preview else 0)
    try:
        # A native driver may block inside capture and never reach the loop's time check.
        exit_code = subprocess.run(capture, timeout=capture_deadline, check=False).returncode
    except subprocess.TimeoutExpired:
        exit_code = 124
        report = {"state": "capture_timeout", "capture_exit": exit_code,
                  "frames_requested": args.frames, "frames_received": None, "timeouts": None,
                  "hands": {}, "timeout_s": capture_deadline}
    except OSError as exc:
        exit_code = 1
        report = {"state": "capture_error", "capture_exit": exit_code,
                  "frames_requested": args.frames, "frames_received": 0, "timeouts": 0,
                  "hands": {}, "error": str(exc)}
    else:
        report = collect_report(run, exit_code, args.frames)
    report["preview"] = args.preview
    with report_path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(describe_report(report))
    return exit_code if exit_code else int(report["state"] not in ("sampled", "cancelled"))


if __name__ == "__main__":
    raise SystemExit(main())
