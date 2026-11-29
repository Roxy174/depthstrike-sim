"""Export and inspect short, time-aligned intercept replays."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

from .intercept_log import INTERRUPTION_MARKER
from .intercept_review import (build_trial_clip, compare_log, draw_trial_clip, sample_trial_clip,
                               trial_figure)
from .motion_challenge import write_json_exclusive
from .presentation_theme import INK, PANEL, TARGET, WRIST, style_review
from .ui_text import HANDS


def _trial_choices(report):
    outcomes = {"hit": "命中", "miss": "错过", "bomb_hit": "触碰炸弹", "unresolved": "未结算"}
    targets = {(row["round"], row["target_id"]): row["outcome"] for row in report["trace"]}
    return [((round_number, target_id), f"第 {round_number} 局 · 目标 {target_id} · {outcomes[outcome]}")
            for (round_number, target_id), outcome in targets.items()]


def _frame_reference(row):
    if row["frame_id"] is None:
        return "无连续观测"
    span = row.get("frame_span")
    if span and span[0] != span[1]:
        return f"输入帧 {span[0]}–{span[1]} 插值"
    return f"输入帧 {row['frame_id']}"


def _select_clip(report, candidates):
    available = {(row["round"], row["target_id"]) for row in report["trace"]}
    fallback = None
    for candidate in candidates:
        key = (candidate["round"], candidate["target_id"])
        if key in available:
            clip = build_trial_clip(report, *key)
            if clip["coverage"] == "complete":
                return clip
            if fallback is None or clip["measured_samples"] > fallback["measured_samples"]:
                fallback = clip
    return fallback


def _export_clips(report, directory):
    candidates = {
        "hit": (row for row in report["events"] if row["kind"] == "hit"),
        "miss": report["misses"],
    }
    paths = {}
    for name, options in candidates.items():
        clip = _select_clip(report, options)
        if clip is None:
            continue
        path = directory / f"{name}.png"
        draw_trial_clip(clip, path)
        write_json_exclusive(directory / f"{name}-clip.json", clip)
        paths[name] = path
    write_json_exclusive(directory / "review.json", report)
    return paths


def export_gallery(log, directory):
    log = Path(log)
    if log.with_name(INTERRUPTION_MARKER).is_file():
        report = compare_log(log, allow_incomplete_tail=True)
        report["capture_interrupted"] = True
    else:
        report = compare_log(log)
    directory.mkdir(parents=True, exist_ok=False)
    return _export_clips(report, directory)


def export_example(directory):
    from .app import run_session
    from .config import load_config
    from .intercept import InterceptRound
    from .intercept_demo import InterceptDemoSource
    from .intercept_log import InterceptLogView
    from .visualization import NullView

    directory.mkdir(parents=True, exist_ok=False)
    config = replace(load_config(Path("configs/intercept.json")), round_duration_s=30.)
    source = InterceptDemoSource(config, acceptance=True)
    simulation = InterceptRound(config)
    log = directory / "example-round.jsonl"
    view = InterceptLogView(NullView(), log, simulation, source.describe(), guide=True)
    summary = run_session(source, simulation, view, max_frames=1200)
    if (summary.termination, summary.hits, summary.score) != ("round_finished", 4, 40):
        raise ValueError("The scripted review round did not produce the expected score")
    paths = _export_clips(compare_log(log), directory)
    if set(paths) != {"hit", "miss"}:
        raise ValueError("The scripted review round must contain one hit and one miss clip")
    return paths


def playback_panel(parent, clip):
    import tkinter as tk
    from tkinter import ttk
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

    figure, axes = trial_figure(clip, chinese=True)
    canvas = FigureCanvasTkAgg(figure, master=parent)
    canvas_widget = canvas.get_tk_widget()
    canvas_widget.configure(background=PANEL, borderwidth=0, highlightthickness=0)
    parent.columnconfigure(0, weight=1)
    parent.rowconfigure(0, weight=1)
    canvas_widget.grid(row=0, column=0, sticky="nsew")
    markers = {
        key: [axis.plot([], [], marker="o", markersize=7, color=color, markeredgecolor=INK,
                        markeredgewidth=1.2, zorder=8)[0] for axis in axes]
        for key, color in (("wrist", WRIST), ("bird", TARGET))
    }
    explanation = {
        "recorded_contact": "已复算计分事件",
        "insufficient_evidence": "存在观测缺口，无法确定错过原因",
        "near_boundary": "最接近时位于判定边界附近",
        "depth_gap": "最接近时横向已对准，深度仍超出容差",
        "spatial_gap": "最接近时仍在接触体积之外",
        "inspect_rule_state": "几何和计分可能受到目标窗口或恢复状态影响",
    }
    closest = clip["closest"]
    bomb_contact = clip["event"] is not None and clip["event"]["kind"] == "bomb_hit"
    event_hand = HANDS.get(clip["event"]["hand"], "另一手") if clip["event"] else None
    if clip["outcome"] == "unresolved":
        result = "目标尚未结算"
    elif clip["interpretation"] == "other_wrist_contact":
        result = f"{event_hand}触碰了炸弹" if bomb_contact else f"本目标由{event_hand}命中"
    elif bomb_contact:
        result = "已复算炸弹接触"
    else:
        result = explanation[clip["interpretation"]]
    description = f"{HANDS.get(clip['hand'], '手别未知')} · {result}"
    if closest is not None:
        description += (f"　球面差 {closest['sphere_gap_m']*100:+.1f} cm"
                        f"　轴向差 {closest['depth_gap_m']*100:+.1f} cm")
    controls = ttk.Frame(parent, padding=(12, 6, 12, 4), style="Review.TFrame")
    controls.grid(row=1, column=0, sticky="ew")
    caption = ttk.Label(controls, text=description, style="Review.TLabel")
    caption.pack(fill="x", pady=(0, 4))
    caption.bind("<Configure>", lambda event: caption.configure(wraplength=event.width))
    first, last = (clip["samples"][index]["timestamp_s"] for index in (0, -1))
    cursor = tk.DoubleVar(master=parent, value=first)
    status = tk.StringVar(master=parent)
    started = None
    timer = None

    def stop_playback():
        nonlocal started, timer
        started = None
        if timer is not None:
            parent.after_cancel(timer)
            timer = None

    def render(value):
        stamp = min(last, max(first, float(value)))
        row = sample_trial_clip(clip, stamp)
        for key, artists in markers.items():
            for artist, coordinate in zip(artists, (1, 2)):
                point = row[key]
                positions = ([point[0]], [point[coordinate]]) if point is not None else ([], [])
                artist.set_data(*positions)
        if row["wrist"] is None:
            detail = "手腕缺测"
        elif row["bird"] is None:
            detail = "目标已消失" if clip["event"] and stamp > clip["event"]["timestamp_s"] else "目标缺测"
        else:
            detail = (f"深度差 {row['depth_delta_m']*100:+.1f} cm"
                      f"　接触边界差 {row['acceptance_gap_m']*100:+.1f} cm")
        status.set(f"{stamp-first:.2f} / {last-first:.2f} 秒　{_frame_reference(row)}　{detail}")
        canvas.draw_idle()

    def seek(stamp):
        stop_playback()
        cursor.set(stamp)
        render(stamp)

    def tick():
        nonlocal timer
        timer = None
        if started is None:
            return
        stamp = min(last, first + time.monotonic() - started)
        cursor.set(stamp)
        render(stamp)
        if stamp < last:
            timer = parent.after(33, tick)

    def play():
        nonlocal started
        stop_playback()
        started = time.monotonic()
        tick()

    def on_destroy(_event):
        stop_playback()
        # Embedded canvases have no FigureManagerTk to cancel queued redraws.
        pending_draw = getattr(canvas, "_idle_draw_id", None)
        if pending_draw is not None:
            canvas_widget.after_cancel(pending_draw)

    canvas_widget.bind("<Destroy>", on_destroy, add="+")

    slider = ttk.Scale(controls, from_=first, to=last, variable=cursor, command=lambda value: seek(float(value)),
                       style="Review.Horizontal.TScale")
    slider.pack(fill="x", pady=(4, 5))
    if first == last:
        slider.state(["disabled"])
    ttk.Label(controls, textvariable=status, style="Review.Muted.TLabel").pack(anchor="w", pady=(0, 9))
    buttons = ttk.Frame(controls, style="Review.TFrame")
    buttons.pack(anchor="w")
    ttk.Button(buttons, text="播放片段", style="Review.Primary.TButton", command=play).pack(side="left")
    if closest is not None:
        ttk.Button(buttons, text="跳到最近点", style="Review.TButton",
                   command=lambda: seek(closest["timestamp_s"])).pack(side="left", padx=(7, 0))
    if clip["event"]:
        label = "跳到触碰" if bomb_contact else "跳到命中"
        if clip["interpretation"] == "other_wrist_contact":
            label = f"{label}（{event_hand}）"
        ttk.Button(buttons, text=label, style="Review.TButton",
                   command=lambda: seek(clip["event"]["timestamp_s"])).pack(side="left", padx=(7, 0))
    render(first)


def _trial_browser(parent, report):
    from tkinter import ttk

    choices = _trial_choices(report)
    controls = ttk.Frame(parent, style="Review.TFrame")
    controls.pack(fill="x", padx=12, pady=(2, 8))
    selector = ttk.Combobox(controls, values=[label for _, label in choices], state="readonly",
                            width=32, style="Review.TCombobox")
    selector.pack(side="left", fill="x", expand=True)
    hand_selector = None
    if "hand_traces" in report:
        ttk.Label(controls, text="查看", style="Review.Muted.TLabel").pack(side="left", padx=(12, 6))
        hand_selector = ttk.Combobox(controls, values=("默认手腕", "左手", "右手"), state="readonly",
                                     width=12, style="Review.TCombobox")
        hand_selector.pack(side="left")
        hand_selector.current(0)
    body = ttk.Frame(parent, style="Review.TFrame")
    body.pack(fill="both", expand=True)

    def select(_event=None):
        key, _ = choices[selector.current()]
        hand = (None, "left", "right")[hand_selector.current()] if hand_selector is not None else None
        clip = build_trial_clip(report, *key, hand=hand)
        for child in body.winfo_children():
            child.destroy()
        pane = ttk.Frame(body, style="Review.TFrame")
        pane.pack(fill="both", expand=True)
        playback_panel(pane, clip)

    selector.bind("<<ComboboxSelected>>", select)
    if hand_selector is not None:
        hand_selector.bind("<<ComboboxSelected>>", select)
    selector.current(0)
    select()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", nargs="?", type=Path)
    parser.add_argument("output", nargs="?", type=Path)
    parser.add_argument("--example", type=Path, help="generate the scripted hit and miss in a new directory")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args(argv)
    if args.example is not None:
        if args.log is not None or args.output is not None:
            parser.error("--example replaces the log and output arguments")
    elif args.log is None or args.output is None:
        parser.error("supply a log and an output directory or use --example")
    try:
        images = export_example(args.example) if args.example is not None else export_gallery(args.log, args.output)
        if args.show:
            directory = args.example if args.example is not None else args.output
            report = json.loads((directory / "review.json").read_text(encoding="utf-8"))
    except (ImportError, OSError, RuntimeError, TypeError, ValueError, KeyError) as exc:
        print(f"Replay gallery: {exc}", file=sys.stderr)
        return 1
    if args.show:
        import tkinter as tk
        from tkinter import ttk
        root = tk.Tk()
        style_review(root)
        title = "合成示例" if args.log is None else args.log.parent.name
        if report.get("capture_interrupted"):
            title += " · 采集中断，已读取完整帧"
        root.title(f"愤怒的群友 · 拦截复盘 · {title}")
        body = ttk.Frame(root, padding=(20, 14, 20, 18), style="Review.Page.TFrame")
        body.pack(fill="both", expand=True)
        ttk.Label(body, text="命中与错过", style="Review.Title.TLabel").pack(anchor="w")
        ttk.Label(body, text=title, style="Review.Note.TLabel").pack(anchor="w", pady=(2, 12))
        if not report["trace"]:
            ttk.Label(body, text="这份记录尚无可复核的目标片段。", style="Review.Note.TLabel").pack(anchor="w")
            root.mainloop()
            return 0
        root.geometry("1020x650")
        root.minsize(760, 570)
        notes = ttk.Notebook(body, style="Review.TNotebook")
        notes.pack(fill="both", expand=True)
        notes.enable_traversal()
        for name, image in images.items():
            pane = ttk.Frame(notes, padding=8, style="Review.TFrame")
            notes.add(pane, text={"hit": "命中", "miss": "错过"}[name])
            clip = json.loads(image.with_name(f"{name}-clip.json").read_text(encoding="utf-8"))
            playback_panel(pane, clip)
        browser = ttk.Frame(notes, padding=8, style="Review.TFrame")
        notes.add(browser, text="全部目标")
        _trial_browser(browser, report)
        root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
