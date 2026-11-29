"""Interactive, local demonstration of projection and relative motion."""
import tkinter as tk
from tkinter import ttk

import numpy as np

from .intercept import contact_fraction
from .intercept_review import DEPTH_PROJECTION_RADIUS, DEPTH_PROOF_BAND_M, DEPTH_PROOF_TARGET_M, simulate_depth_trial
from .presentation_theme import EDGE, GOLD, HIT, INK, IVORY, MUTED, PANEL, PLOT, TARGET, UI_FONT, WINE, WRIST, style_review
from .ui_text import HANDS


RADIUS = .13
DEPTH_BAND = .05


def depth_case(z):
    trial = simulate_depth_trial(z)
    return {"projection": trial.screen_overlap[-1], "metric": bool(trial.hit_times_s),
            "depth_error_m": z - DEPTH_PROOF_TARGET_M}


def open_proof(parent, *, recorded_case=None):
    sheet = tk.Toplevel(parent)
    sheet.title("Why 3D · 答辩展示")
    sheet.geometry("1000x620")
    sheet.minsize(800, 535)
    style_review(sheet)
    body = ttk.Frame(sheet, padding=(22, 16, 22, 20), style="Review.Page.TFrame")
    body.pack(fill="both", expand=True)
    ttk.Label(body, text="同一画面位置，两种空间结果", style="Review.Title.TLabel").pack(anchor="w")
    caption = tk.StringVar(master=sheet, value="合成示例 · 在同一条投影轨迹上改变手的深度")
    ttk.Label(body, textvariable=caption,
              style="Review.Note.TLabel").pack(anchor="w", pady=(4, 14))
    notebook = ttk.Notebook(body, style="Review.TNotebook")
    notebook.pack(fill="both", expand=True)
    depth_panel = ttk.Frame(notebook, padding=12, style="Review.TFrame")
    motion_panel = ttk.Frame(notebook, padding=12, style="Review.TFrame")
    notebook.add(depth_panel, text="深度决定计分")
    notebook.add(motion_panel, text="两帧之间也能接触")
    notebook.enable_traversal()

    plot_title = (UI_FONT, 13, "bold")
    plot_label = (UI_FONT, 10)
    verdict_font = (UI_FONT, 13, "bold")

    def plot_area(canvas):
        canvas.delete("all")
        width = canvas.winfo_width()
        height = canvas.winfo_height()
        return (width if width > 1 else canvas.winfo_reqwidth(),
                height if height > 1 else canvas.winfo_reqheight())

    def plot_panel(canvas, left, right, height, title):
        canvas.create_rectangle(left, 1, right, height - 2, outline=EDGE, fill=PLOT)
        canvas.create_line(left, 1, left + 62, 1, fill=GOLD, width=2)
        canvas.create_text(left + 18, 24, anchor="w", text=title, fill=IVORY, font=plot_title)
        canvas.create_rectangle(left + 1, height - 52, right - 1, height - 3, outline="", fill=WINE)

    depth = tk.DoubleVar(value=1.05)
    depth_plot = tk.Canvas(depth_panel, width=880, height=320, bg=PANEL, highlightthickness=0)
    depth_controls = ttk.Frame(depth_panel, style="Review.TFrame")
    depth_controls.pack(side="bottom", fill="x", pady=(12, 0))
    depth_plot.pack(fill="both", expand=True)
    trial = simulate_depth_trial(depth.get())
    tick = len(trial.scores) - 1
    play_job = None

    def draw_depth(_event=None):
        z = depth.get()
        u, _ = trial.projected_uv[tick]
        screen_overlap = trial.screen_overlap[tick]
        score = trial.scores[tick]
        c = depth_plot
        width, height = plot_area(c)
        left_end, right_start = width / 2 - 6, width / 2 + 6
        y_center = (height - 5) / 2
        plot_panel(c, 1, left_end, height, "正视 · 固定投影轨迹")
        plot_panel(c, right_start, width - 2, height, "侧视 · 沿相机深度轴")

        x_center = left_end * .56
        scale = min(left_end * 1.2, (height - 102) * 2.2)
        r = DEPTH_PROJECTION_RADIUS * scale
        c.create_line(20, y_center, left_end - 20, y_center, fill=EDGE, dash=(4, 6))
        c.create_line(x_center, y_center - r - 16, x_center, y_center + r + 16, fill=EDGE, dash=(4, 6))
        c.create_oval(x_center-r, y_center-r, x_center+r, y_center+r, outline=TARGET, width=2)
        start = x_center + trial.projected_uv[0][0] * scale
        c.create_line(start, y_center, x_center, y_center, fill=MUTED, width=2, arrow="last")
        c.create_oval(start-3, y_center-3, start+3, y_center+3, outline=WRIST)
        cursor = x_center + u * scale
        c.create_oval(cursor-7, y_center-7, cursor+7, y_center+7, fill=WRIST, outline=INK, width=2)
        c.create_text(18, height - 26, anchor="w", text="二维规则 · " + ("命中" if screen_overlap else "未中"),
                      fill=WRIST if screen_overlap else MUTED, font=verdict_font)

        def depth_x(metres):
            return right_start + 38 + (metres - .65) / .55 * (width - right_start - 76)

        target, band = DEPTH_PROOF_TARGET_M, DEPTH_PROOF_BAND_M
        c.create_rectangle(depth_x(target-band), y_center-36, depth_x(target+band), y_center+25,
                           fill=WINE, outline=TARGET, dash=(4, 3))
        c.create_line(depth_x(.65) - 12, y_center, depth_x(1.20) + 13, y_center, fill=MUTED, width=2, arrow="last")
        for metres in (.65, .80, 1.00, 1.20):
            tick_x = depth_x(metres)
            c.create_line(tick_x, y_center - 4, tick_x, y_center + 6, fill=MUTED)
            c.create_text(tick_x, y_center + 36, text=f"{metres:.2f}", fill=MUTED, font=plot_label)
        c.create_text(depth_x(target), y_center - 56, text=f"目标 {target:.2f} m  ±{band:.2f} m",
                      fill=TARGET, font=plot_label)
        hand_x = depth_x(z)
        c.create_line(hand_x, y_center - 22, hand_x, y_center + 15, fill=WRIST, width=3)
        c.create_oval(hand_x-6, y_center-6, hand_x+6, y_center+6, fill=WRIST, outline=INK, width=2)
        label_x = min(max(hand_x, right_start + 50), width - 50)
        c.create_text(label_x, y_center - 28, anchor="s", text=f"手 {z:.2f} m", fill=WRIST, font=plot_label)
        c.create_text(right_start + 18, height - 26, anchor="w",
                      text=f"实际游戏规则 · {'命中' if score else '未中'} · {score} 分",
                      fill=HIT if score else TARGET, font=verdict_font)

    def stop_trial():
        nonlocal play_job
        if play_job is not None:
            sheet.after_cancel(play_job)
            play_job = None

    def choose_depth(_value=None):
        nonlocal trial, tick
        stop_trial()
        trial = simulate_depth_trial(depth.get())
        tick = len(trial.scores) - 1
        draw_depth()

    def next_tick():
        nonlocal tick, play_job
        tick += 1
        draw_depth()
        play_job = sheet.after(33, next_tick) if tick + 1 < len(trial.scores) else None

    def play_trial():
        nonlocal tick, play_job
        stop_trial()
        tick = 0
        draw_depth()
        play_job = sheet.after(33, next_tick)

    ttk.Scale(depth_controls, from_=.65, to=1.20, variable=depth, command=choose_depth,
              style="Review.Horizontal.TScale").pack(fill="x", pady=(0, 8))
    choices = ttk.Frame(depth_controls, style="Review.TFrame")
    choices.pack(fill="x")
    for title, value in (("对准但未触达", 1.05), ("进入目标深度", .80)):
        ttk.Button(choices, text=title, style="Review.TButton",
                   command=lambda value=value: (depth.set(value), choose_depth())).pack(side="left", padx=(0, 8))
    ttk.Button(choices, text="播放轨迹", style="Review.Primary.TButton", command=play_trial).pack(side="left")
    sheet.bind("<Destroy>", lambda event: stop_trial() if event.widget is sheet else None)
    depth_plot.bind("<Configure>", draw_depth)
    draw_depth()

    h0, h1 = np.array((-.15, 0., .8)), np.array((.15, 0., .8))
    b0, b1 = np.array((.05, 0., .8)), np.array((-.05, 0., .8))
    first = contact_fraction(h0, h1, b0, b1, RADIUS, DEPTH_BAND)
    time_between = tk.DoubleVar(value=0.)
    movement = tk.Canvas(motion_panel, width=880, height=320, bg=PANEL, highlightthickness=0)
    motion_controls = ttk.Frame(motion_panel, style="Review.TFrame")
    motion_controls.pack(side="bottom", fill="x", pady=(12, 0))
    movement.pack(fill="both", expand=True)

    def draw_motion(_value=None):
        t = time_between.get()
        h, b = (h0 + (h1 - h0) * t)[0], (b0 + (b1 - b0) * t)[0]
        c = movement
        width, height = plot_area(c)
        plot_panel(c, 1, width - 2, height, "第 1 帧和第 2 帧均未接触 · 拖动看中间时刻")
        y_center = (height - 12) / 2
        scale = min((width - 120) / .6, (height - 112) / .15)

        def motion_x(metres):
            return width / 2 + metres * scale

        c.create_line(motion_x(-.27), y_center, motion_x(.27), y_center, fill=EDGE, width=2)
        c.create_text(width - 88, 24, text="目标", fill=TARGET, font=plot_label)
        c.create_text(width - 38, 24, text="手", fill=WRIST, font=plot_label)
        for metres, radius, color, dash in ((b, .07, TARGET, ()), (h, .06, WRIST, (5, 3))):
            center, r = motion_x(metres), radius * scale
            c.create_oval(center-r, y_center-r, center+r, y_center+r, outline=color, width=2, dash=dash)
            c.create_oval(center-4, y_center-4, center+4, y_center+4, fill=color, outline=INK)
        touching = abs(h-b) <= RADIUS
        c.create_text(18, height - 26, anchor="w",
                      text=f"当前 {t:.1%} · 首次接触 {first:.1%} · {'体积相交' if touching else '两者分离'}",
                      fill=HIT if touching else IVORY, font=verdict_font)

    ttk.Scale(motion_controls, from_=0, to=1, variable=time_between, command=draw_motion,
              style="Review.Horizontal.TScale").pack(fill="x", pady=(0, 8))
    ttk.Button(motion_controls, text="跳到首次接触", style="Review.Primary.TButton",
               command=lambda: (time_between.set(first), draw_motion())).pack(anchor="w")
    movement.bind("<Configure>", draw_motion)
    draw_motion()

    if recorded_case is not None:
        recorded_panel = ttk.Frame(notebook, padding=12, style="Review.TFrame")
        notebook.add(recorded_panel, text="Astra 实录")
        samples = recorded_case["samples"]
        focus = next(index for index, row in enumerate(samples) if row["frame_id"] == recorded_case["focus_frame_id"])
        chosen = tk.DoubleVar(master=sheet, value=focus)
        info = tk.StringVar(master=sheet)
        recorded = tk.Canvas(recorded_panel, width=880, height=300, bg=PANEL, highlightthickness=0)
        controls = ttk.Frame(recorded_panel, style="Review.TFrame")
        controls.pack(side="bottom", fill="x", pady=(8, 0))
        recorded.pack(fill="both", expand=True)
        radius = recorded_case["projection_radius"]
        extent = max(radius, *(max(abs(u) for u in row["projection_uv"])
                               for row in samples if row["projection_uv"] is not None))
        depths = [row["hand_z_m"] for row in samples if row["hand_z_m"] is not None]
        z_min = min(*depths, *(row["bird_z_m"] - row["depth_limit_m"] for row in samples)) - .03
        z_max = max(*depths, *(row["bird_z_m"] + row["depth_limit_m"] for row in samples)) + .03

        def draw_recorded(_event=None):
            row = samples[round(chosen.get())]
            width, height = plot_area(recorded)
            left, right = width / 2 - 6, width / 2 + 6
            y = (height - 24) / 2
            plot_panel(recorded, 1, left, height, "正视 · 归一化图像投影")
            plot_panel(recorded, right, width - 2, height, "侧视 · 相机深度轴")

            x = left / 2
            scale = max(1., min((left - 40) / (2 * extent), (height - 134) / (2 * extent)))
            r = radius * scale
            recorded.create_line(20, y, left - 20, y, fill=EDGE, dash=(4, 5))
            recorded.create_line(x, y - r - 12, x, y + r + 12, fill=EDGE, dash=(4, 5))
            recorded.create_oval(x - r, y - r, x + r, y + r, outline=TARGET, width=2)
            recorded.create_oval(x - 5, y - 5, x + 5, y + 5, outline=TARGET, width=2)

            def depth_x(z):
                return right + 26 + (z - z_min) / (z_max - z_min) * (width - right - 52)

            bird, limit = row["bird_z_m"], row["depth_limit_m"]
            bird_x = depth_x(bird)
            recorded.create_rectangle(depth_x(bird - limit), y - 18, depth_x(bird + limit), y + 18,
                                      fill=WINE, outline=TARGET, dash=(4, 3))
            recorded.create_line(right + 18, y, width - 16, y, fill=MUTED, width=1, arrow="last")
            recorded.create_line(bird_x, y - 26, bird_x, y + 11, fill=TARGET, width=2)
            recorded.create_text(bird_x, y - 43, text=f"鸟心 {bird:.2f} m", fill=TARGET, font=plot_label)
            uv = row["projection_uv"]
            if uv is not None:
                hand_x, hand_y = x + uv[0] * scale, y + uv[1] * scale
                recorded.create_oval(hand_x - 4, hand_y - 4, hand_x + 4, hand_y + 4, fill=WRIST, outline=INK)
                recorded.create_text(18, height - 68, anchor="w", fill=MUTED, font=plot_label,
                                     text=f"投影偏差 {np.linalg.norm(uv):.4f} / 上限 {radius:.2f}")
                hand_depth = row["hand_z_m"]
                hand_x = depth_x(hand_depth)
                recorded.create_oval(hand_x - 5, y - 5, hand_x + 5, y + 5, fill=WRIST, outline=INK)
                label_x = min(max(hand_x, right + 62), width - 62)
                recorded.create_text(label_x, y + 29, text=f"拳心 {hand_depth:.2f} m", fill=WRIST, font=plot_label)
                recorded.create_text(right + 18, height - 68, anchor="w", fill=MUTED, font=plot_label,
                                     text=f"深度差 {abs(row['depth_delta_m']) * 100:.1f} cm / 上限 {limit * 100:.1f} cm")
            projected = "缺少观测" if uv is None else "落在圈内" if row["projection_overlap"] else "落在圈外"
            if uv is None:
                metric = "缺少观测"
            elif abs(row["depth_delta_m"]) > limit:
                metric = "深度分离"
            else:
                metric = "体积相交" if row["metric_contact"] else "体积分离"
            recorded.create_text(18, height - 26, anchor="w", text=f"二维投影 · {projected}",
                                 fill=WRIST if row["projection_overlap"] else MUTED, font=verdict_font)
            recorded.create_text(right + 18, height - 26, anchor="w", text=f"三维几何 · {metric}",
                                 fill=HIT if row["metric_contact"] else TARGET, font=verdict_font)
            info.set(f"第 {recorded_case['target_id']} 靶   {HANDS[recorded_case['hand']]}   源帧 {row['frame_id']}")

        def select_recorded(index):
            chosen.set(min(max(0, index), len(samples) - 1))
            draw_recorded()

        ttk.Scale(controls, from_=0, to=len(samples) - 1, variable=chosen, command=draw_recorded,
                  style="Review.Horizontal.TScale").pack(fill="x", pady=(0, 6))
        actions = ttk.Frame(controls, style="Review.TFrame")
        actions.pack(fill="x")
        for offset, title in ((-1, "上一帧"), (1, "下一帧")):
            ttk.Button(actions, text=title, style="Review.TButton",
                       command=lambda offset=offset: select_recorded(round(chosen.get()) + offset)).pack(
                           side="left", padx=(0, 6))
        ttk.Button(actions, text="定位对照帧", style="Review.Primary.TButton",
                   command=lambda: select_recorded(focus)).pack(side="left")
        ttk.Label(actions, textvariable=info, style="Review.Muted.TLabel").pack(side="right")
        ttk.Label(controls, text="上图比较单帧几何。此靶的回合结果为错过。",
                  style="Review.Muted.TLabel").pack(anchor="w", pady=(6, 0))
        recorded.bind("<Configure>", draw_recorded)
        draw_recorded()

        def describe_tab(_event):
            current = notebook.select()
            if current == str(recorded_panel):
                caption.set("Astra 回合记录 · 同一拳心分别比较图像投影和相机深度")
            elif current == str(motion_panel):
                caption.set("合成示例 · 检查连续轨迹能否发现两帧之间的接触")
            else:
                caption.set("合成示例 · 在同一条投影轨迹上改变手的深度")

        notebook.bind("<<NotebookTabChanged>>", describe_tab)
    return sheet
