"""Sensor-first OpenCV overlay, optionally paired with an Open3D debug arena."""
from collections import deque
from dataclasses import replace
import os
from time import monotonic

import numpy as np

from .arena import ArenaRenderer, BONES, COLORS, display_position
from .audio import AudioFeedback
from .avatar import build_avatar, draw_avatar
from .feedback import ScoreFeedback
from .intercept import COMPACT_MIN_REACH_M, MIN_REACH_M
from . import presentation_theme as theme
from .types import DepthStrikeError, Intrinsics
from .ui_text import (CAPTURE_TIMEOUTS, EVIDENCE, HANDS, MAIN_TITLE, PHASES, SOURCES, STAGES, STATUSES,
                      draw_text, set_window_title)

GUIDANCE = {
    "hold_guard": "将双手收至肩前，保持准备姿势",
    "reach_left": "请朝摄像头方向伸出蓝色左手并保持",
    "reach_right": "请朝摄像头方向伸出橙色右手并保持",
    "return_left": "请收拳回到准备位置",
    "return_right": "请收拳回到准备位置",
    "extend_comfortably": "请朝摄像头方向舒适前伸并保持，观察前伸读数",
    "wrong_hand": "请使用当前提示的手朝摄像头方向前伸",
    "hold_reach": "正在记录舒适前伸范围，请保持当前姿势",
    "return_guard": "请将双手收回准备位置",
    "restore_position": "请让双肩回到校准时的位置",
    "adjust_distance": "请调整与相机的距离，然后按 R 重新校准",
    "reach_too_small": "前伸距离不足，请舒适地重试或按 R 重新校准",
    "target_unreachable": "请检查目标高度和前伸方向，按 R 重新校准",
    "missing_body": "请让双肩、双肘和双腕保持入镜",
    "reacquiring": "追踪短暂中断，校准进度已保留，请保持当前姿势",
    "timestamp_invalid": "正在等待连续、稳定的采集数据",
    "practice_left": "左手试击：用左拳击打蓝色目标球",
    "practice_right": "右手试击：用右拳击打橙色目标球",
    "countdown": "保持收拳姿势，回合即将开始",
    "running": "请朝相机方向左右交替出直拳",
    "workspace_blocked": "目标路径存在遮挡，请调整站位并按 R 重新校准",
    "workspace_unknown": "目标路径的深度不完整，请调整取景并按 R 重新校准",
}
RESTART_BOX = (480, 378, 625, 407)
PREVIEW_WIDTH, PREVIEW_HEIGHT = 700, 500
# OpenCV uses BGR ordering.
BACKGROUND = theme.bgr(theme.INK)
PANEL = theme.bgr(theme.PANEL)
EDGE = theme.bgr(theme.EDGE)
IVORY = theme.bgr(theme.IVORY)
GOLD = theme.bgr(theme.GOLD)
MUTED = theme.bgr(theme.MUTED)
TEAL = theme.bgr(theme.HIT)
PLOT = theme.bgr(theme.PLOT)
HAND_LABEL_COLORS = {"left": (249, 197, 126), "right": (127, 187, 247)}
KEYBOARD_BUTTONS = (
    ("近身", "reach_near", (744, 486, 800, 510)),
    ("伸远", "reach_far", (810, 486, 866, 510)),
    ("收手", "reach_neutral", (876, 486, 932, 510)),
    ("左", "aim_left", (744, 520, 788, 544)),
    ("上", "aim_up", (792, 520, 836, 544)),
    ("下", "aim_down", (840, 520, 884, 544)),
    ("右", "aim_right", (888, 520, 932, 544)),
)


def _on_button(x, y, box):
    left, top, right, bottom = box
    return left <= x <= right and top <= y <= bottom


REASONS = {"depth_gap": "前后距离尚未到达目标", "off_axis": "请朝目标球的方向出拳",
           "overlap_gap": "请再靠近一些，让手与目标球充分重叠",
           "overlap_ready": "已达到重叠要求", "leave_target": "此球已命中，请先将手移开",
           "adjust_distance": "请调整与相机的距离",
           "low_speed": "向前出拳的速度不足", "insufficient_travel": "请增加前伸距离",
           "return_guard": "请收拳复位", "ready": "可以出拳", "inactive_hand": "请使用提示的另一只手",
           "invalid_tracking": "人体追踪暂不可用", "invalid_depth": "暂未获得有效手部深度",
           "low_confidence": "关键点置信度不足", "missing_joint": "关节未进入有效视野",
           "degenerate_forearm": "暂时无法确定前臂方向", "depth_discontinuity": "已排除深度边缘干扰",
           "insufficient_depth": "有效深度数据不足", "out_of_frame": "请回到相机视野内",
           "below_depth_range": "手离镜头太近，请稍收回",
           "near_limit": "接近测深下限，请稍收回",
           "above_depth_range": "手超出测深距离，请稍靠近",
           "wrist_surface_ambiguous": "手与身体重叠，请稍分开",
           "missing_mask": "暂未获得人体分割结果", "outside_person": "关键点不在有效人体区域内",
           "timestamp_invalid": "采集数据不连续，请保持稳定", "attacking": "正在有效出拳",
           "motion_outlier": "已排除瞬时位置跳变，请保持稳定",
           "arm_geometry": "已排除不符合手臂位置的深度点",
           "wrist_identity_ambiguous": "左右腕点疑似交换",
           "calibrating": "请按照校准引导完成动作", "paused": "已暂停", "finished": "回合结束"}


def _pixel(position, intrinsics):
    p = np.asarray(position, dtype=float)
    if p.shape != (3,) or not np.isfinite(p).all() or p[2] <= 0:
        return None
    x, y, z = p
    i = intrinsics
    if i.distortion_model == "brown_conrady":
        import cv2
        matrix = np.array([[i.fx, 0, i.cx], [0, i.fy, i.cy], [0, 0, 1.]])
        projected, _ = cv2.projectPoints(p.reshape(1, 3), np.zeros(3), np.zeros(3), matrix, np.asarray(i.distortion))
        u, v = projected.reshape(2)
    elif i.distortion_model in ("none", "pinhole_approximation"):
        u, v = i.fx*x/z+i.cx, i.fy*y/z+i.cy
    else:
        return None
    if not np.isfinite((u, v)).all() or abs(u) > 100000 or abs(v) > 100000:
        return None
    return int(u), int(v)


def _bgr(hand):
    return tuple(round(c * 255) for c in COLORS[hand][::-1])


def _draw_target(image, target, intrinsics, *, depth_frame=None, numbered=False, kind=None):
    """Blend and depth-test only the pixels touched by this target."""
    import cv2
    p = _pixel(target.center, intrinsics)
    if p is None: return
    radius = max(3, min(200, round(intrinsics.fx * target.radius / target.center[2])))
    # Include anti-aliasing and the number, including partially offscreen balls.
    margin = radius + 8
    x0, y0 = max(0, p[0]-margin), max(0, p[1]-margin)
    x1, y1 = min(image.shape[1], p[0]+margin+1), min(image.shape[0], p[1]+margin+1)
    color = (93, 138, 43) if target.flash else (_bgr(target.hand) if target.active else (182, 169, 154))
    if kind == "bomb":
        color = (43, 42, 178)
    if x1 > x0 and y1 > y0:
        region = image[y0:y1, x0:x1]
        before = region.copy() if depth_frame is not None else None
        local = (p[0]-x0, p[1]-y0)
        layer = region.copy()
        cv2.circle(layer, local, radius, color, -1, cv2.LINE_AA)
        cv2.addWeighted(layer, .18 if target.active else .08, region, .82 if target.active else .92, 0, region)
        cv2.circle(region, local, radius, color, 3 if target.active else 1, cv2.LINE_AA)
        cv2.ellipse(region, local, (radius, max(2, radius//3)), 0, 0, 360, color, 1, cv2.LINE_AA)
        cv2.circle(region, (local[0]-radius//3, local[1]-radius//3), max(2, radius//7), (255, 255, 255), -1, cv2.LINE_AA)
        if numbered:
            draw_text(region, str(target.target_id + 1), (local[0]-5, local[1]+5), .42, color)
        if kind == "bomb":
            draw_text(region, "!", (local[0]-5, local[1]+6), .65, color, 2)
        if before is not None:
            from .spatial import target_visibility_mask
            visible = target_visibility_mask(depth_frame, target.center, target.radius,
                                             region=(x0, y0, x1, y1))
            region[~visible] = before[~visible]
    if target.preview:
        draw_text(image, "预览", (p[0]-12, p[1]-radius-8), .4, color)


def _landmark_in_view(landmark):
    return landmark is not None and 0 <= landmark.u < 1 and 0 <= landmark.v < 1


def _scoring_wrist(state, hand):
    wrist = state.fists.get(hand)
    return wrist if state.status == "RUNNING" and wrist is not None and wrist.is_observed else None


def _draw_wrist_marks(image, state, intrinsics):
    import cv2

    for hand, reading in state.wrist_readings.items():
        landmark = reading.landmark
        if _landmark_in_view(landmark):
            point = (int(landmark.u * intrinsics.width), int(landmark.v * intrinsics.height))
            cv2.circle(image, point, 7, (65, 187, 47), 2, cv2.LINE_AA)
        scoring = _scoring_wrist(state, hand)
        if scoring is not None:
            point = _pixel(scoring.position, intrinsics)
            if point is not None:
                cv2.drawMarker(image, point, (34, 164, 253), cv2.MARKER_CROSS, 19, 2, cv2.LINE_AA)


def _wrist_diagnostic_lines(reading, filtered, scoring, threshold):
    landmark = reading.landmark
    if landmark is None:
        rgb = "二维腕点未检出"
    elif (not np.isfinite((landmark.u, landmark.v, landmark.confidence)).all()
          or not 0 <= landmark.confidence <= 1):
        rgb = "二维腕点无效"
    elif not _landmark_in_view(landmark):
        rgb = "二维腕点出画"
    elif landmark.confidence < threshold:
        rgb = f"二维置信不足 {landmark.confidence:.2f}"
    else:
        rgb = f"二维可见 {landmark.confidence:.2f}"

    source_labels = {"observed": "直接测深", "depth_patch": "邻域补偿", "hand_surface": "手部表面"}
    joint = reading.depth_joint
    if joint is not None and joint.is_observed:
        depth = f"融合深度 {joint.position[2]:.3f} 米"
        quality = f"质量 {joint.depth_quality:.2f} · {source_labels[joint.provenance]}"
    else:
        depth = "融合无有效深度"
        quality = REASONS.get(joint.invalid_reason, "等待可用深度") if joint is not None else "等待可用深度"
    if filtered is not None and filtered.is_observed:
        tracking = f"滤后腕点 {filtered.position[2]:.3f} 米"
    elif filtered is not None and joint is not None and joint.is_observed:
        tracking = f"滤后拒绝 · {REASONS.get(filtered.invalid_reason, '追踪无效')}"
    else:
        tracking = "滤后无有效腕点"
    accepted = f"计分腕点 {scoring.position[2]:.3f} 米" if scoring is not None else "计分腕点不可用"
    return rgb, depth, quality, tracking, accepted


def _reach_progress_lines(progress, config, intercept):
    hold_s = config.calibration_duration_s
    if progress.held_s is not None and hold_s > 0:
        yield f"保持 {min(progress.held_s, hold_s):.2f} / {hold_s:.2f} 秒"
    if progress.forward_m is not None:
        min_reach = COMPACT_MIN_REACH_M if config.intercept_compact_calibration and not intercept.get("study") else MIN_REACH_M
        yield f"前伸 {progress.forward_m*100:.1f} / {min_reach*100:.1f} 厘米"


def _draw_wrist_panel(canvas, state, config):
    import cv2

    cv2.rectangle(canvas, (735, 96), (948, 532), PANEL, -1)
    ink = IVORY
    draw_text(canvas, "腕点诊断", (744, 118), .68, ink, 2)
    if not state.wrist_readings:
        draw_text(canvas, "等待彩色与深度帧", (744, 153), .48, ink)
        return
    joints = state.skeleton.joints if state.skeleton is not None else {}
    for index, (hand, reading) in enumerate(state.wrist_readings.items()):
        y = 153 + index * 115
        draw_text(canvas, HANDS[hand], (744, y), .54, HAND_LABEL_COLORS[hand], 2)
        lines = _wrist_diagnostic_lines(reading, joints.get(f"{hand}_wrist"), _scoring_wrist(state, hand),
                                       config.confidence_threshold)
        for offset, line in enumerate(lines, start=1):
            draw_text(canvas, line, (744, y + 20 * offset), .44, ink, max_width=198)
    target = next((item for item in state.targets if item.active), None)
    band = state.intercept["depth_band_m"]
    if target is not None and band is not None:
        z = target.center[2]
        draw_text(canvas, f"靶心深度 {z:.3f} 米", (744, 394), .46, ink)
        draw_text(canvas, f"有效 Z {z-band:.3f} 至 {z+band:.3f} 米", (744, 415), .44, ink, max_width=198)
    elif state.reach_progress:
        lines = [f"{HANDS[hand]} {line}" for hand, progress in state.reach_progress.items()
                 for line in _reach_progress_lines(progress, config, state.intercept)]
        for index, line in enumerate(lines):
            draw_text(canvas, line, (744, 389 + index * 17), .42, ink, max_width=198)
    draw_text(canvas, "绿圈 二维腕点", (744, 462), .44, ink)
    draw_text(canvas, "橙十字 计分腕点", (744, 482), .44, ink)


def render_hud(state, rgbd_frame, config, mode="demo", trails=None, *, hit_notice=None, avatar_style=None,
               depth_guide=True, playback=False, input_diagnostics=False):
    import cv2
    avatar_style = avatar_style or config.avatar_style
    show_inputs = input_diagnostics and state.intercept is not None
    practice = state.intercept.get("practice") if state.intercept else None
    overlap = config.hit_mode == "overlap" and not state.challenge
    canvas = np.empty((800, 960, 3), np.uint8)
    canvas[:] = BACKGROUND
    ink, muted, teal = IVORY, MUTED, TEAL

    def text(value, at, size=.55, color=ink, weight=1, **kwargs):
        draw_text(canvas, value, at, size, color, weight, **kwargs)

    cv2.line(canvas, (20, 79), (947, 79), EDGE, 1)
    cv2.line(canvas, (20, 79), (118, 79), GOLD, 2)
    cv2.rectangle(canvas, (20, 94), (719, 597), PLOT, -1)
    cv2.rectangle(canvas, (19, 93), (720, 598), EDGE, 1)
    cv2.rectangle(canvas, (734, 93), (948, 631), PANEL, -1)
    cv2.rectangle(canvas, (734, 93), (948, 631), EDGE, 1)
    practice_only = practice is not None and state.intercept.get("phase", "practice") == "practice"
    title = "双手练习" if practice_only else "前后排飞鸟拦截" if state.intercept else "深度拳击"
    text(title, (25, 36), .95, IVORY, 2)
    source_label = "合成动作演示｜无需摄像头" if mode == "demo" else f"三维体感击球｜{SOURCES.get(mode, '交互输入')}"
    if mode == "keyboard":
        source_label = "键盘交互｜模拟腕点"
    if mode == "replay" and state.intrinsics is not None:
        source_label = "骨架回放｜录制相机视野"
    if state.challenge:
        source_label = f"动作关卡｜{SOURCES.get(mode, '交互输入')}｜{EVIDENCE.get(state.challenge['content_evidence'], '待核验内容')}"
    if mode == "opencv-experience" or (rgbd_frame is not None and rgbd_frame.intrinsics.distortion_model == "pinhole_approximation"):
        source_label = "相机体验模式｜主机计时｜近似空间计算"
    if mode == "astra-experience":
        source_label = "奥比中光相机体验｜主机计时｜出厂深度对齐"
    if mode == "gemini-camera":
        source_label = "奥比中光双目相机｜设备计时｜软件深度对齐"
    text(source_label, (26, 61), .48, muted)
    recovering = state.guidance is not None and state.guidance.message_code == "reacquiring"
    if state.status != "PRACTICE":
        text("追踪恢复中" if recovering else STATUSES.get(state.status, "状态更新中"),
             (660, 43), .62, GOLD if recovering else teal, 2)
    if rgbd_frame is None:
        intrinsics = state.intrinsics or (Intrinsics(640, 360, 485, 485, 320, 165) if practice is not None else
                                         Intrinsics(640, 360, 600, 600, 320, 150))
        scale = min(1., PREVIEW_WIDTH / intrinsics.width, PREVIEW_HEIGHT / intrinsics.height)
        width, height = max(1, round(intrinsics.width * scale)), max(1, round(intrinsics.height * scale))
        intrinsics = replace(intrinsics, width=width, height=height, fx=intrinsics.fx * scale,
                             fy=intrinsics.fy * scale, cx=intrinsics.cx * scale, cy=intrinsics.cy * scale)
        image = np.empty((height, width, 3), np.uint8)
        image[:] = PANEL
        for u in range(0, width, 40): cv2.line(image, (u, 0), (u, height - 1), EDGE, 1)
        for v in range(0, height, 40): cv2.line(image, (0, v), (width - 1, v), EDGE, 1)
    else:
        image = cv2.cvtColor(rgbd_frame.color_rgb, cv2.COLOR_RGB2BGR)
        intrinsics = rgbd_frame.intrinsics
    points = {}
    if state.skeleton is not None:
        if avatar_style == 'cartoon':
            draw_avatar(image, build_avatar(state, config), intrinsics)
        elif avatar_style == 'skeleton':
            points = {name: _pixel(joint.position, intrinsics) for name, joint in state.skeleton.joints.items()
                      if joint.position is not None}
            for a, b in BONES:
                if points.get(a) is not None and points.get(b) is not None:
                    cv2.line(image, points[a], points[b], (176, 170, 157), 2, cv2.LINE_AA)
            for name, point in points.items():
                if point is not None:
                    color = _bgr("left" if name.startswith("left") else "right")
                    cv2.circle(image, point, 4, color, -1, cv2.LINE_AA)
            for joint in state.presentation_joints.values():
                p = _pixel(joint.position, intrinsics)
                if p is not None:
                    cv2.circle(image, p, 8, (160, 160, 160), 1, cv2.LINE_AA)
        for hand, joint in state.fists.items():
            if joint.position is None: continue
            p = _pixel(joint.position, intrinsics)
            if p is None: continue
            if trails:
                prior = [_pixel(v, intrinsics) for v in trails.get(hand, ())]
                for a, b in zip(prior[:-1], prior[1:]):
                    if a is not None and b is not None: cv2.line(image, a, b, _bgr(hand), 2, cv2.LINE_AA)
            wrist = points.get(f"{hand}_wrist")
            if wrist is not None and avatar_style == 'skeleton': cv2.line(image, wrist, p, _bgr(hand), 2, cv2.LINE_AA)
            r = max(4, min(100, round(intrinsics.fx * config.hand_radius_m / joint.position[2])))
            cv2.circle(image, p, r, _bgr(hand), 2, cv2.LINE_AA)
            cv2.circle(image, p, 4, _bgr(hand), -1, cv2.LINE_AA)
            if state.guidance and state.guidance.stage.startswith("REACH_"):
                draw_text(image, f"{HANDS[hand]}位置", (p[0]-22, p[1]-r-8), .4, _bgr(hand))
        if not show_inputs:
            for hand in state.reach_progress:
                wrist = state.skeleton.joints.get(f"{hand}_wrist")
                if wrist is not None and wrist.is_observed:
                    point = _pixel(wrist.position, intrinsics)
                    if point is not None:
                        cv2.circle(image, point, 8, _bgr(hand), 2, cv2.LINE_AA)
    for target in state.targets:
        _draw_target(image, target, intrinsics, **({"kind": state.intercept["kind"]} if state.intercept else {}),
                     depth_frame=rgbd_frame if config.depth_occlusion else None,
                     numbered=len(state.targets) > 2)
    if show_inputs:
        _draw_wrist_marks(image, state, intrinsics)
    practice_labels = {"left": "左位", "right": "右位", "near": "中心近位", "far": "中心远位", "warmup": "练习鸟"}
    if practice is not None:
        touched = {item["marker"] for item in practice["hands"].values()}
        for marker in practice["markers"]:
            name = marker["name"]
            point = _pixel(marker["position"], intrinsics)
            if point is None:
                continue
            radius = {"near": 16, "far": 27}.get(name, 20)
            color = ((124, 244, 91) if name in touched else (255, 217, 85) if name == "far" else (107, 220, 255))
            cv2.circle(image, point, radius, BACKGROUND, 6, cv2.LINE_AA)
            cv2.circle(image, point, radius, color, 3, cv2.LINE_AA)
            label_y = point[1] - radius - 5 if name == "far" else point[1] + radius + 18
            offset = 33 if name in ("near", "far") else 20
            label_x = point[0] - offset
            cv2.rectangle(image, (label_x - 4, label_y - 16), (point[0] + offset + 4, label_y + 3), BACKGROUND, -1)
            draw_text(image, practice_labels[name], (label_x, label_y), .43, color)
    study = state.intercept.get("study") if state.intercept else None
    if study is not None and state.status == "RUNNING" and not state.targets:
        home = _pixel(study["home_m"], intrinsics)
        if home is not None:
            cv2.circle(image, home, 16, teal, 2, cv2.LINE_AA)
    scale = min(PREVIEW_WIDTH / image.shape[1], PREVIEW_HEIGHT / image.shape[0])
    w, h = round(image.shape[1] * scale), round(image.shape[0] * scale)
    x, y = 20 + (PREVIEW_WIDTH-w)//2, 98 + (PREVIEW_HEIGHT-h)//2
    canvas[y:y+h, x:x+w] = cv2.resize(image, (w, h))
    if practice_only:
        text("腕点观测", (744, 116), .68, weight=2)
        labels = {"measured": "三维已观测", "rgb_only": "有二维点 · 等待深度", "missing": "等待入镜"}
        for index, (hand, reading) in enumerate(practice["hands"].items()):
            top = 174 + 98 * index
            text(HANDS[hand], (744, top), .61, _bgr(hand), 2)
            reason = state.depth_warnings.get(hand) or state.diagnostics.get(hand)
            if reason in ("near_limit", "below_depth_range", "above_depth_range", "wrist_surface_ambiguous"):
                label = REASONS[reason]
            else:
                label = "画面跟随 · 等待深度" if hand in state.wrist_visual else labels[reading["state"]]
            text(label, (744, top + 28), .49, max_width=188)
            if reading["depth_m"] is not None:
                marker = practice_labels.get(reading["marker"], "")
                text(f"{reading['depth_m']:.2f} 米  {marker}", (744, top + 53), .47, teal, max_width=188)
        text("左右移动，再向中心前伸", (744, 405), .46, muted, max_width=188)
        text("空格暂停 · R 重置", (744, 481), .44, muted, max_width=188)
        text("Q 退出", (744, 506), .44, muted)
        return canvas
    if hit_notice is not None:
        cv2.rectangle(canvas, (34, 105), (437, 149), (65, 78, 40), -1)
        cv2.line(canvas, (34, 105), (34, 149), teal, 3)
        text(f"命中！+{hit_notice.hits} 次   +{hit_notice.points} 分", (50, 135), .68,
             IVORY, 2, max_width=372)
    if state.status == "FINISHED":
        cv2.rectangle(canvas, (80, 230), (660, 420), PANEL, -1)
        cv2.rectangle(canvas, (80, 230), (660, 420), EDGE, 1)
        cv2.line(canvas, (80, 230), (660, 230), GOLD, 2)
        title = ("生命耗尽" if state.intercept and state.intercept["hearts"] == 0 else
                 "关卡完成" if state.challenge else "回合结束")
        text(title, (110, 271), .9, GOLD, 2)
        text(f"击中小球 {state.hits} 次", (110, 328), 1.12, ink, 2, max_width=520)
        text(f"本轮积分 {state.score} 分", (110, 369), .7, ink, 2, max_width=520)
        if playback:
            text("Q / Esc 退出回放", (110, 402), .46, muted)
        else:
            text("按 R 重新开始，Q / Esc 退出" if config.interaction_mode == "direct" else
                 "按 R 重新校准，Q / Esc 退出", (110, 402), .46, muted)
        if state.intercept and not playback:
            left, top, right, bottom = RESTART_BOX
            cv2.rectangle(canvas, (left, top), (right, bottom), GOLD, -1)
            text("再玩一局", (left + 35, bottom - 8), .52, BACKGROUND, 2)
    active = next((t.hand for t in state.targets if t.active), None)
    if active is None and state.intercept:
        active = state.intercept["hand"]
    if state.challenge and active is None: active = state.challenge["hand"]
    if active is None and state.guidance:
        if state.guidance.stage.endswith("LEFT"): active = "left"
        elif state.guidance.stage.endswith("RIGHT"): active = "right"
    text("校准引导" if state.guidance and state.guidance.stage != "RUNNING" else "回合信息", (744, 116), .68, weight=2)
    stage = state.guidance.stage if state.guidance else state.status
    text(STAGES.get(stage, "状态更新中"), (744, 155), .64, teal, 2, max_width=188)
    measurements = getattr(state.guidance, "measurements", None) or {}
    if stage.startswith("REACH_") and measurements:
        forward = measurements.get("forward_m") if state.status not in ("WAITING FOR CAMERA", "PAUSED", "FINISHED") else None
        if forward is None:
            text("前伸：等待有效追踪", (744, 185), .4, muted, max_width=188)
        else:
            required = measurements.get("required_forward_m", config.reach_min_increment_m)
            text(f"前伸 {forward*100:+.1f} / {required*100:.1f} 厘米", (744, 185), .4, muted, max_width=188)
        elapsed = measurements.get("hold_s", 0.)
        required_hold = measurements.get("required_hold_s", config.reach_hold_s)
        text(f"保持 {elapsed:.2f} / {required_hold:.2f} 秒", (744, 208), .4, muted, max_width=188)
        text("C：确认当前前伸姿势", (744, 505), .43, muted, max_width=188)
        text("无需触碰目标", (744, 528), .43, muted, max_width=188)
    elif stage == "HOLD_GUARD" or stage.startswith(("REACH_", "RETURN_")):
        text("正在记录动作范围", (744, 185), .43, muted, max_width=188)
        text("无需触碰目标", (744, 208), .43, muted, max_width=188)
    if (config.interaction_mode == "direct" and config.direct_target_reference == "camera"
            and state.intercept is None and not state.challenge):
        text(f"目标深度 {config.camera_target_depth_m:.2f} 米", (744, 185), .43, muted, max_width=188)
    if config.interaction_mode == 'direct':
        text('卡通角色｜V 切换' if avatar_style == 'cartoon' else '人物骨架｜V 切换',
             (744, 208), .43, muted, max_width=188)
    if state.guidance:
        progress = state.guidance.progress
        cv2.rectangle(canvas, (744, 231), (932, 237), EDGE, -1)
        cv2.rectangle(canvas, (744, 231), (744+round(188*progress), 237), teal, -1)
    calibration_hands = state.intercept.get("calibration_hands", {}) if state.intercept else {}
    dual_hand = state.intercept.get("dual_hand") if state.intercept else False
    text("当前使用", (744, 280), .48, muted)
    pending_hand = "校准中" if calibration_hands or config.interaction_mode != "direct" else "等待人物"
    text("双手" if dual_hand else HANDS.get(active, pending_hand),
         (744, 311), .78, HAND_LABEL_COLORS[active] if active in HAND_LABEL_COLORS and not dual_hand else ink, 2)
    if len(state.targets) > 2 and not state.challenge:
        current_target = next((t for t in state.targets if t.active), None)
        if current_target is not None:
            text(f"目标 {current_target.target_id + 1} / {len(state.targets)}", (744, 337), .43, muted)
    hand_spacing = 92 if state.reach_progress else 75
    for n, hand in enumerate(("left", "right")):
        y = 365 + n * hand_spacing
        text(HANDS[hand], (744, y), .55, HAND_LABEL_COLORS[hand], 2)
        if calibration_hands:
            labels = {"missing": "等待有效腕点", "neutral": "保持近身", "ready": "近身已记录",
                      "extend": "保持前伸", "retry": "请调整位置", "stance": "站位变化", "move_back": "收手或后退"}
            label = labels[calibration_hands[hand]]
        elif state.intercept:
            label = ("未参与" if not dual_hand and hand != state.intercept["hand"] else
                     "等待追踪" if state.status == "WAITING FOR CAMERA" or hand in state.diagnostics else "已观测")
        else:
            label = PHASES.get(state.phases.get(hand), "暂不可用")
        progress = state.reach_progress.get(hand)
        if progress is not None and progress.restarted_after_motion:
            label = "腕点移动，保持重新计时"
        text(label, (744, y + 26), .43, muted)
        if progress is not None:
            for offset, line in enumerate(_reach_progress_lines(progress, config, state.intercept)):
                text(line, (744, y + 44 + 18*offset), .42, teal, max_width=188)
    if mode == "keyboard" and state.intercept and state.status == "RUNNING":
        for label, _, (left, top, right, bottom) in KEYBOARD_BUTTONS:
            cv2.rectangle(canvas, (left, top), (right, bottom), EDGE, 1)
            text(label, (left+8, bottom-6), .43, ink)
    text("空格：暂停／继续", (744, 557), .44, muted)
    if not playback:
        text("R：重新开始" if config.interaction_mode == "direct" else "R：重新校准", (744, 579), .44, muted)
    text("Q / Esc：退出", (744, 601), .44, muted)
    if config.partial_tracking:
        observed = sum(j.is_observed for j in state.skeleton.joints.values()) if state.skeleton else 0
        text(f"已观测 {observed} 个点｜预测 {len(state.display_joints)} 个点", (24, 611), .42, muted)
    guidance = None if state.status == "WAITING FOR CAMERA" else state.guidance
    if state.status == "WAITING FOR CAMERA":
        label = CAPTURE_TIMEOUTS.get(state.timeout_reason, "正在等待彩色与深度画面")
        hint = label + "，交互已暂停"
    elif state.status == "PAUSED": hint = "已暂停，按空格继续"
    elif state.status == "FINISHED":
        if playback:
            hint = "回放到达本局结算"
        else:
            hint = "回合结束，按 R 重新开始" if config.interaction_mode == "direct" else "回合结束，按 R 重新校准并开始"
    elif state.status == "WAITING FOR PLAYER": hint = "请让双肩和手腕进入画面，识别后自动放置目标"
    elif state.status == "ADJUST DISTANCE": hint = "请远离相机一些，让目标处于有效深度范围"
    elif state.status == "TRACKING LOST" and overlap: hint = "请让当前提示手的手腕保持入镜"
    elif state.status == "TRACKING LOST" and config.interaction_mode == "direct": hint = "请让当前出拳手的肩部和手腕保持入镜"
    elif overlap and guidance is None: hint = "请按编号触碰高亮球，手与球充分重叠即可命中"
    else:
        hint = GUIDANCE.get(guidance.message_code, "请按照画面引导完成动作") if guidance else "请朝相机方向左右交替出直拳"
        if guidance and guidance.stage.startswith("REACH_") and guidance.message_code in ("extend_comfortably", "hold_reach"):
            hand = "left" if guidance.stage.endswith("LEFT") else "right"
            hint = f"{HANDS[hand]}：{hint}"
    if guidance and guidance.message_code == "wrong_hand":
        hand = "left" if guidance.stage.endswith("LEFT") else "right"
        other = "right" if hand == "left" else "left"
        color = "蓝色" if hand == "left" else "橙色"
        hint = f"检测到{HANDS[other]}前伸，请伸出{color}{HANDS[hand]}朝向摄像头"
    elif guidance and guidance.message_code == "hold_reach" and measurements.get("hold_reset_reason") == "position_motion":
        hint = "前伸已达标，位置变化使保持重新计时；可保持当前姿势按 C 确认"
    elif guidance and guidance.message_code == "missing_body" and measurements.get("blocked_joint"):
        side, _, part = measurements["blocked_joint"].partition("_")
        label = HANDS.get(side, "当前手") + {"wrist": "腕点", "shoulder": "肩部", "hand": "交互点"}.get(part, "关节")
        reason = REASONS.get(measurements.get("blocked_reason"), "追踪暂不可用")
        hint = f"{label}：{reason}，请调整取景并保持可见"
    elif config.partial_tracking and guidance and guidance.message_code == "missing_body":
        side = "左手、左肩及手臂" if guidance.stage.endswith("LEFT") else ("右手、右肩及手臂" if guidance.stage.endswith("RIGHT") else "双手、双肩及手臂")
        hint = f"请让{side}保持入镜"
    if state.challenge and state.status not in ("PAUSED", "WAITING FOR CAMERA", "TRACKING LOST"):
        c = state.challenge
        hint = f"第 {c['cue_index']} / {c['total']} 靶：{HANDS.get(c['hand'], '指定手')}。"
        hint += f"请准备，{c['until_window_s']:.2f} 秒后开始" if c["until_window_s"] > 0 else "请在当前时间窗内出拳"
        if state.status == "FINISHED": hint = "关卡完成，可打开动作复盘查看各靶结果"
    if state.intercept:
        info = state.intercept
        hand_label = HANDS.get(info["hand"], "一只手")
        if state.status == "CALIBRATING":
            messages = {"neutral": "将手腕放在近身的舒适位置，保持片刻",
                        "extend": "沿同一方向向相机轻轻前伸，保持片刻",
                        "move_back": "手离相机太近，请收手或稍微后退，再轻轻前伸",
                        "verify_stance": "站在原位抬手，马上开始下一局",
                        "retry_reach": "触达区不足，请让手腕保持入镜并重新前伸",
                        "retry_stance": "肩部位置变化较大，请站稳后重新保持近身",
                        "study_retry": "这组测试需要两个深度，请调整站位后重新前伸"}
            if calibration_hands:
                poses = set(calibration_hands.values())
                if poses == {"missing"}:
                    hint = "让要用的手腕入镜，等画面收到有效深度"
                elif info["phase"] in ("retry_reach", "retry_stance", "study_retry", "move_back", "verify_stance"):
                    hint = messages[info["phase"]]
                elif "extend" in poses:
                    hint = "保持当前前伸的位置，等飞鸟出现"
                elif "ready" in poses:
                    hint = ("这只手已就位，缓慢前伸也可以" if config.intercept_product_round and dual_hand else
                            "用近身已记录的那只手向相机轻轻前伸，并保持片刻")
                else:
                    hint = messages["neutral"]
            else:
                hint = f"{hand_label}：{messages.get(info['phase'], '校准完成，准备接鸟')}"
        elif state.status == "TRACKING LOST":
            reason = state.diagnostics.get(info["hand"], "")
            if reason == "wrist_identity_ambiguous":
                hint = "左右腕点归属不清，请先把两手分开"
            else:
                hint = ("手部深度暂不可用，请避开遮挡" if "depth" in reason or "mask" in reason
                        else "手部追踪中断，请让当前手腕重新入镜")
        elif state.status == "RUNNING":
            guidance_hand = state.intercept_guidance_hand if depth_guide else None
            hand_feedback = state.feedback.get(guidance_hand or info["hand"])
            if guidance_hand is not None and hand_feedback is None:
                hint = f"{HANDS[guidance_hand]} · 等待深度"
            elif hand_feedback is not None and hand_feedback.reason == "leave_target":
                prefix = f"{HANDS[guidance_hand]} · " if guidance_hand is not None else ""
                hint = prefix + "请先把手移出飞鸟，再触碰一次"
            elif study is not None:
                if state.targets:
                    hint = f"第 {study['trial']} / 12 次　用{hand_label}触碰飞鸟"
                else:
                    home_label = {"extend": "向前一点", "retract": "收回一点", "off_axis": "移向圆心",
                                  "ready": "已到起点，等下一只飞鸟"}
                    hint = f"{hand_label}回到起点　{home_label.get(study.get('home_state'), '请将手腕保持入镜')}"
            elif not state.targets:
                next_target = state.next_target_in_s
                hint = (f"下一只飞鸟将在 {next_target:.1f} 秒后出现" if next_target is not None
                        else "最后一只飞鸟已结束，等待回合结算")
                if info.get("next_kind") == "bomb" and next_target is not None and next_target <= 1.25:
                    hint = "炸弹将至，请收手"
            else:
                layer_text = {"near": "近身", "far": "伸远", "moving": "移动", "avoid": "炸弹",
                              "approach": "迎面飞来", "retreat": "飞向远处"}
                hint = "请避开炸弹" if info["kind"] == "bomb" else "用当前手触碰飞鸟"
                if info["layer"] == "approach":
                    hint = "向前拦截，或等飞鸟靠近"
                mode_text = "双层" if info["levels"] == 2 else "单层"
                reasons = {"unstable_depth": "腕点波动较大", "depth_separation": "两层间距不足",
                           "visible_range": "部分靶位超出有效范围", "reach_alignment": "前伸方向偏离"}
                reason = reasons.get(info.get("single_layer_reason"))
                if reason:
                    mode_text += f"（{reason}）"
                layer_name = layer_text.get(info["layer"], "")
                hint = f"{hand_label} · {mode_text} {layer_name}　{hint}"
            wave_name = {"warmup": "热身", "crosswind": "横向飞行", "depth": "纵深拦截", "finale": "最后一波"}
            if info.get("wave") in wave_name:
                hint = f"{wave_name[info['wave']]}　{hint}"
    if state.depth_warnings:
        warned = [hand for hand in ("left", "right") if hand in state.depth_warnings]
        if len(warned) == 2:
            hint = "双手接近镜头，请站远一点"
        else:
            hand = warned[0]
            hint = f"{HANDS[hand]} · {REASONS[state.depth_warnings[hand]]}"
    text(hint, (24, 637), .52, ink, 1)
    cv2.line(canvas, (24, 652), (934, 652), EDGE, 1)
    cv2.rectangle(canvas, (20, 663), (192, 751), PANEL, -1)
    cv2.rectangle(canvas, (20, 663), (23, 751), GOLD, -1)
    text("累计拦截" if state.intercept else "累计击中小球", (34, 684), .5, muted)
    text(state.hits, (34, 740), 1.65, teal if hit_notice else ink, 2, max_width=105)
    text("次", (151, 738), .7, muted)
    text("积分", (212, 684), .48, muted)
    text(f"{state.score} 分", (212, 719), .86, ink, 2, max_width=118)
    text("剩余时间", (350, 684), .48, muted)
    text(f"{state.remaining_s:04.1f} 秒", (350, 719), .82, ink, 2, max_width=124)
    guidance_hand = state.intercept_guidance_hand
    feedback = state.feedback.get(guidance_hand or active)
    if guidance_hand in state.depth_warnings:
        feedback = None
    fields = None if feedback is None else (feedback.surface_gap_m, feedback.depth_delta_m, feedback.lateral_m)
    if state.intercept:
        detail = state.intercept
        if "study" in detail:
            depth_guide = detail["study"].get("condition") == "on"
        text(f"生命 {detail['hearts']}　连击 {detail['combo']}", (490, 690), .62, ink, 2)
        if depth_guide and feedback and feedback.reason in ("extend", "retract", "aligned"):
            delta = feedback.depth_delta_m
            label = {"extend": "再伸一点", "retract": "收回一点", "aligned": "深度已到位"}[feedback.reason]
            if guidance_hand is not None:
                label = f"{HANDS[guidance_hand]} · {label}"
            text(label, (492, 720), .56, teal, 2)
            cv2.line(canvas, (667, 718), (924, 718), EDGE, 2)
            center = 795
            half_width = max(3, round(min(.20, detail["depth_band_m"]) * 600))
            cv2.rectangle(canvas, (center-half_width, 707), (center+half_width, 729), teal, 2)
            cv2.circle(canvas, (center+round(float(np.clip(delta, -.20, .20))*600), 718), 6, ink, -1)
        elif depth_guide and feedback and feedback.reason == "off_axis":
            prefix = f"{HANDS[guidance_hand]} · " if guidance_hand is not None else ""
            text(prefix + "将手移向飞鸟", (490, 720), .52, teal)
    elif fields is None or any(v is None for v in fields):
        text("空间反馈暂不可用", (490, 688), .5, muted)
    else:
        text(f"表面间距 {fields[0]:+.2f} 米　深度差 {fields[1]:+.2f} 米", (490, 686), .49, teal)
        text(f"横向偏差 {fields[2]:.2f} 米", (490, 713), .49, muted)
        amount = float(np.clip(1-max(0., fields[0])/.5, 0, 1))
        cv2.rectangle(canvas, (492, 733), (931, 739), EDGE, -1)
        cv2.rectangle(canvas, (492, 733), (492+round(439*amount), 739), teal, -1)
    missing_hint = ("请让手腕保持入镜" if overlap else
                    "请让肩部和手腕保持入镜" if config.fist_mode == "wrist" else "请让肩、肘和手腕保持入镜")
    reason = REASONS.get(feedback.reason, "请调整站位并保持稳定") if feedback else missing_hint
    if overlap and feedback and feedback.reason == "off_axis": reason = "请将手移向高亮目标球"
    if state.intercept:
        if playback:
            controls = "空格暂停／继续　Q 退出回放"
        elif mode == "keyboard":
            controls = "WASD 瞄准　1 近身　2 伸远　3 收手　R 重开　空格暂停　Q 退出"
        else:
            controls = "R 重新校准并开局　空格暂停　Q 退出"
        text(controls, (24, 778), .46, muted)
    else:
        text(reason, (24, 778), .5, muted)
        text("手与目标球在三维空间充分重叠即可命中" if overlap else "以三维交互点的空间接触判定命中", (540, 778), .43, muted)
    if show_inputs:
        _draw_wrist_panel(canvas, state, config)
    if state.wrist_readings or show_inputs:
        text("I：腕点诊断", (744, 621), .43, muted)
    return canvas


class NullView:
    def render(self, state, rgbd_frame): pass
    def poll_actions(self): return []
    def close(self): pass


class SceneView:
    keep_open_on_finish = True
    window_title = MAIN_TITLE

    def __init__(self, config, mode="demo", layout="overlay", sound=False, *, hud_interval_s=0.):
        self.config, self.mode = config, mode
        self.depth_guide = True
        self.playback = False
        self.input_diagnostics = False
        self._last_hud = None
        self._hud_interval_s = hud_interval_s
        self._next_hud_at = float("-inf")
        self._last_hud_state = None
        self.avatar_style = config.avatar_style
        self._closed = False
        self._restart_visible = self._restart_clicked = False
        self._keyboard_click = None
        self._keyboard_live = False
        self.arena = None
        self.cv2 = None
        self.audio = AudioFeedback(sound)
        self.score_feedback = ScoreFeedback()
        self._last_t = None
        self._trails = {h: deque(maxlen=16) for h in COLORS}
        self.hud_name = f"DepthStrikeHUD-{os.getpid()}"
        if layout not in ("overlay", "dual"):
            raise ValueError("view layout must be overlay or dual")
        if os.environ.get("DEPTHSTRIKE_NO_DISPLAY") or (os.name != "nt" and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY")):
            raise DepthStrikeError("当前没有可用的显示环境，请使用 --headless --frames 600")
        try:
            import cv2
            self.cv2 = cv2
            cv2.namedWindow(self.hud_name, cv2.WINDOW_AUTOSIZE)
            set_window_title(cv2, self.hud_name, self.window_title)
            cv2.moveWindow(self.hud_name, 25, 40)
            if layout == "dual": self.arena = ArenaRenderer(config)
        except BaseException as exc:
            self.close()
            if isinstance(exc, DepthStrikeError): raise
            raise DepthStrikeError(f"显示界面初始化失败：{exc}。请安装 .[display] 依赖或使用 --headless") from exc

    @property
    def vis(self):
        return self.arena.vis if self.arena else None

    def enable_intercept_controls(self):
        self.cv2.setMouseCallback(self.hud_name, self._mouse)

    def _mouse(self, event, x, y, _flags, _data):
        if event != self.cv2.EVENT_LBUTTONDOWN:
            return
        if self._restart_visible and _on_button(x, y, RESTART_BOX):
            self._restart_clicked = True
        elif getattr(self, "_keyboard_live", False):
            self._keyboard_click = next((action for _, action, box in KEYBOARD_BUTTONS
                                         if _on_button(x, y, box)), None)

    def _hud_due(self, state):
        if not self._hud_interval_s:
            return True
        result = state.intercept or {}
        important_status = state.status if state.status in ("PAUSED", "WAITING FOR CAMERA", "FINISHED") else None
        hud_state = (important_status, state.timeout_reason, state.score, result.get("hearts"), result.get("round"),
                     self.input_diagnostics, self.avatar_style, tuple(state.depth_warnings.items()))
        now = monotonic()
        if hud_state == self._last_hud_state and now < self._next_hud_at:
            return False
        self._next_hud_at = now + self._hud_interval_s
        self._last_hud_state = hud_state
        return True

    def render(self, state, rgbd_frame):
        if self._closed: return
        self._restart_visible = state.intercept is not None and state.status == "FINISHED" and not self.playback
        self._keyboard_live = self.mode == "keyboard" and state.status == "RUNNING"
        frame = state.skeleton
        broken = frame is None or self._last_t is not None and not 0 < frame.timestamp_s-self._last_t <= self.config.max_track_gap_s + 1e-9
        self._last_t = frame.timestamp_s if frame else None
        for hand, trail in self._trails.items():
            joint = state.fists.get(hand)
            if broken or joint is None or joint.position is None or state.status in ("PAUSED", "CALIBRATING", "TRACKING LOST"):
                trail.clear()
            if frame is not None and joint is not None and joint.position is not None:
                trail.append(joint.position.copy())
        if self.arena:
            self.arena.avatar_style = self.avatar_style
            self.arena.render(state)
        feedback_state = state
        if state.intercept is not None:
            feedback_state = replace(state, events=tuple(event for event in state.events if event.points > 0))
        notice = self.score_feedback.update(feedback_state)
        self.audio.notify(feedback_state.events)
        if not self._hud_due(state):
            return
        image = render_hud(state, rgbd_frame, self.config, self.mode, self._trails,
                           hit_notice=notice,
                           avatar_style=self.avatar_style, depth_guide=self.depth_guide, playback=self.playback,
                           input_diagnostics=self.input_diagnostics)
        if self.playback:
            self._last_hud = image
        self.cv2.imshow(self.hud_name, image)

    def set_playback_paused(self, paused):
        if self._last_hud is None or self._closed:
            return
        image = self._last_hud.copy() if paused else self._last_hud
        if paused:
            self.cv2.rectangle(image, (632, 0), (959, 77), BACKGROUND, -1)
            draw_text(image, "回放已暂停", (660, 43), .62, GOLD, 2)
        self.cv2.imshow(self.hud_name, image)

    def poll_actions(self):
        if self._closed: return ["quit"]
        actions = self.arena.poll_actions() if self.arena else []
        if "quit" in actions: return ["quit"]
        try:
            if self.cv2.getWindowProperty(self.hud_name, self.cv2.WND_PROP_VISIBLE) < 1: return ["quit"]
            key = self.cv2.waitKey(1) & 0xff
            # waitKey pumps native window events. Detect a close before
            # imshow has a chance to recreate the just-closed window.
            if self.cv2.getWindowProperty(self.hud_name, self.cv2.WND_PROP_VISIBLE) < 1:
                return ["quit"]
        except self.cv2.error:
            return ["quit"]
        action = {32: "pause", ord("c"): "capture_reach", ord("C"): "capture_reach",
                  ord("r"): "reset", ord("q"): "quit", 27: "quit"}.get(key)
        movement_key = chr(key).lower()
        if action == "capture_reach" and getattr(getattr(self, "config", None), "intercept_product_round", False):
            action = "recalibrate"
        if movement_key == "i":
            self.input_diagnostics = not self.input_diagnostics
        keys = {"a": "aim_left", "d": "aim_right", "w": "aim_up", "s": "aim_down",
                "1": "reach_near", "2": "reach_far", "3": "reach_neutral"}
        if movement_key in keys and self.mode == "keyboard":
            action = keys[movement_key]
        if getattr(self, "_restart_clicked", False):
            self._restart_clicked = False
            self._restart_visible = False
            if "reset" not in actions:
                actions.append("reset")
        if getattr(self, "_keyboard_click", None):
            if self._keyboard_click not in actions:
                actions.append(self._keyboard_click)
            self._keyboard_click = None
        if action and action not in actions: actions.append(action)
        if key in (ord('v'), ord('V')) or 'toggle_avatar' in actions:
            self.avatar_style = 'skeleton' if self.avatar_style == 'cartoon' else 'cartoon'
            actions = [a for a in actions if a != 'toggle_avatar']
        return actions

    def close(self):
        if self._closed: return
        try:
            if self.arena: self.arena.close()
        finally:
            self.audio.close()
            if self.cv2 is not None:
                try: self.cv2.destroyWindow(self.hud_name)
                except self.cv2.error: pass
            self._closed = True

    def __enter__(self): return self
    def __exit__(self, *args): self.close()
