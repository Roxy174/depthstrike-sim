"""Live camera framing for the optional visual Astra first check."""
from math import ceil
import time

import numpy as np

from .tracking import SkeletonTracker
from .types import DepthStrikeError, FrameTimeout, WristReading
from .ui_text import CAPTURE_TIMEOUTS, HANDS, draw_text
from .visualization import (BACKGROUND, EDGE, GOLD, IVORY, MUTED, PANEL, TEAL, SceneView,
                            _landmark_in_view, _wrist_diagnostic_lines)


FRAMING_LIMIT_S = 30


class AstraFirstCheckView(SceneView):
    keep_open_on_finish = False
    window_title = "Astra 静止首测"

    def __init__(self, config, frame_target):
        super().__init__(config, "astra-experience")
        self.frame_target = frame_target
        self.sampled = 0

    def prepare(self, source, stop_requested, *, clock=time.monotonic):
        """Preview the same open camera until Space, cancellation or timeout."""
        last_frame_time = clock()
        deadline = last_frame_time + FRAMING_LIMIT_S
        has_frame = False
        tracker = SkeletonTracker(self.config)
        self._draw(None, {}, "等待彩色与深度画面", "Q 退出")
        while (now := clock()) < deadline:
            if stop_requested is not None and stop_requested():
                return "quit"
            actions = super().poll_actions()
            if "quit" in actions:
                return "quit"
            if has_frame and "pause" in actions:
                return None
            try:
                frame = source.read()
            except FrameTimeout as exc:
                has_frame = False
                tracker.reset()
                self._draw(None, {}, CAPTURE_TIMEOUTS.get(exc.reason, "等待相机"), "Q 退出")
                if clock() - last_frame_time >= self.config.stream_timeout_s:
                    raise DepthStrikeError(f"Astra 取景时持续收不到彩深帧。请检查 USB 和相机占用。{exc}") from exc
                continue
            if frame is None or source.last_rgbd is None:
                raise DepthStrikeError("Astra 取景结束，未收到新的彩深帧。")
            last_frame_time = clock()
            has_frame = True
            readings = {hand: WristReading(source.last_landmarks.get(f"{hand}_wrist"),
                                           frame.joints.get(f"{hand}_wrist")) for hand in HANDS}
            self._draw(source.last_rgbd, readings, f"调整站位和手腕位置 · {ceil(deadline - now)} 秒",
                       "空格开始采样 · Q 退出", filtered_joints=tracker.update(frame).joints)
        return "framing_timeout"

    def poll_actions(self):
        return [action for action in super().poll_actions() if action == "quit"]

    def render(self, state, rgbd_frame):
        if rgbd_frame is not None:
            self.sampled += 1
        status = CAPTURE_TIMEOUTS.get(state.timeout_reason, "保持手腕静止")
        self._draw(rgbd_frame, state.wrist_readings, status, f"采样 {self.sampled}/{self.frame_target} 帧 · Q 退出",
                   filtered_joints=state.skeleton.joints if state.skeleton is not None else None)

    def _draw(self, rgbd, readings, status, controls, *, filtered_joints=None):
        cv = self.cv2
        canvas = np.full((544, 960, 3), BACKGROUND, dtype=np.uint8)
        cv.rectangle(canvas, (11, 51), (652, 532), EDGE, 1)
        cv.rectangle(canvas, (663, 51), (948, 532), PANEL, -1)
        cv.line(canvas, (663, 51), (948, 51), EDGE, 1)
        cv.line(canvas, (663, 51), (723, 51), GOLD, 2)
        cv.line(canvas, (675, 134), (936, 134), EDGE, 1)
        panel = canvas[52:532, 12:652]
        if rgbd is None:
            panel[:] = PANEL
            draw_text(panel, status, (24, 246), .62, MUTED)
        else:
            panel[:] = cv.resize(cv.cvtColor(rgbd.color_rgb, cv.COLOR_RGB2BGR), (640, 480))
        draw_text(canvas, "Astra 静止首测", (14, 34), .8, IVORY, 2)
        draw_text(canvas, status, (675, 81), .58, IVORY, max_width=260)
        draw_text(canvas, controls, (675, 116), .56, GOLD, max_width=260)
        filtered_joints = filtered_joints or {}
        for index, (hand, reading) in enumerate(readings.items()):
            joint = filtered_joints.get(f"{hand}_wrist")
            color = TEAL if joint is not None and joint.is_observed else GOLD
            landmark = reading.landmark
            if rgbd is not None and _landmark_in_view(landmark):
                cv.circle(panel, (int(640 * landmark.u), int(480 * landmark.v)), 9, color, 2, cv.LINE_AA)
            y = 181 + 130*index
            draw_text(canvas, HANDS[hand], (675, y), .67, color, 2)
            lines = _wrist_diagnostic_lines(reading, joint, None, self.config.confidence_threshold)
            for offset, line in enumerate(lines[:-1], start=1):
                draw_text(canvas, line, (675, y + 23*offset), .53, MUTED, max_width=260)
        cv.imshow(self.hud_name, canvas)
