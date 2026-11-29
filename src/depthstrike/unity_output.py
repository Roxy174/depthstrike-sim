"""Loopback presentation adapter for the existing Unity v2 player."""
from collections import deque
from contextlib import ExitStack
from dataclasses import replace
from functools import lru_cache
import json
import socket
import struct
import time

from .hand_axes import palm_axes
from .types import DepthStrikeError


PROJECTILE_KINDS = {"red": "red_bird", "blue": "blue_bird", "yellow": "yellow_bird", "bomb": "black_bird"}
ROUND_CONTROLS = {b"control:pause": "pause", b"control:reset": "reset", b"control:recalibrate": "recalibrate"}
KEYBOARD_CONTROLS = {b"control:" + action.encode(): action for action in (
    "aim_left", "aim_right", "aim_up", "aim_down", "reach_near", "reach_far", "reach_neutral")}


def _intercept_guidance(state, round_data, depth_guide):
    hand = round_data.get("hand")
    feedback_hand = state.intercept_guidance_hand
    feedback = state.feedback.get(feedback_hand or hand)
    study = round_data.get("study") or {}
    show_depth = depth_guide and study.get("condition") != "off"
    show_direction = show_depth and feedback_hand not in state.depth_warnings
    poses = set(round_data.get("calibration_hands", {}).values())
    calibration = next((pose for pose in ("extend", "ready") if pose in poses), None)
    if poses == {"missing"}:
        calibration = "missing"
    guidance = {"status": state.status, "phase": round_data.get("phase"),
            "hand": "both" if round_data.get("dual_hand") else hand,
            "kind": round_data.get("kind"), "layer": round_data.get("layer"),
            "levels": round_data.get("levels", 0),
            "feedback": feedback.reason if feedback and show_direction else None,
            "tracking_reason": state.diagnostics.get(hand),
            "next_target_s": state.next_target_in_s if state.next_target_in_s is not None else -1.,
            "calibration": calibration}
    if show_depth and feedback_hand is not None:
        guidance["feedback_hand"] = feedback_hand
    if "interaction_centers" in round_data:
        guidance["interaction_centers"] = round_data["interaction_centers"]
    if show_depth and state.status == "RUNNING" and state.strike_guide is not None:
        guidance["strike_guide"] = dict(state.strike_guide)
    form = round_data.get("strike_form")
    if form is not None:
        guidance["strike_form"] = {"enabled": True, **{key: value for key, value in form.items() if key != "assessment"}}
    if round_data.get("wave") is not None:
        guidance.update(wave=round_data["wave"], next_kind=round_data.get("next_kind"))
    if round_data.get("product_round"):
        guidance["round_number"] = round_data.get("round", 0)
        for key in ("product_round", "active_hits", "blocks", "bombs_hit", "result", "opportunity_side",
                    "reference_near_m", "reference_far_m", "incoming_balls", "strike_required", "strike_phase"):
            if key in round_data:
                guidance[key] = round_data[key]
    body = round_data.get("body_motion")
    if body is not None:
        guidance.update(body_offset_m=body["offset_m"], body_tracking=body["mode"])
    practice = round_data.get("practice")
    if practice is not None:
        hands = {name: dict(reading) for name, reading in practice["hands"].items()}
        for name, reading in hands.items():
            reason = state.diagnostics.get(name)
            if reason is not None:
                reading["reason"] = reason
        guidance["practice"] = {"markers": practice["markers"], **hands}
    if state.arm_display is not None:
        guidance["arm_display"] = dict(state.arm_display)
        if state.skeleton is not None:
            for side in ("left", "right"):
                arm = state.arm_display.get(side)
                wrist = state.skeleton.joints.get(f"{side}_wrist")
                if arm is not None and arm.get("wrist_state") == "measured" and wrist is not None and wrist.is_observed:
                    # Unity applies its own bounded approach on each render tick.
                    # Feeding a second moving target here adds lag at reacquisition.
                    guidance["arm_display"][side] = {**arm, "wrist_m": wrist.position.tolist()}
    for hand, warning in state.depth_warnings.items():
        guidance[f"{hand}_depth_warning"] = warning
    if state.skeleton is not None and state.status != "WAITING FOR CAMERA":
        target = next((candidate for candidate in state.targets if candidate.active), None)
        for side in ("left", "right"):
            for name in ("wrist", "elbow", "shoulder"):
                label = f"{side}_{name}"
                joint = state.skeleton.joints.get(label)
                if joint is not None and joint.is_observed:
                    guidance[label + "_m"] = joint.position.tolist()
            wrist = state.skeleton.joints.get(f"{side}_wrist")
            if wrist is not None and wrist.is_observed:
                axes = state.hand_axes.get(side)
                if axes is None:
                    fingers = [state.skeleton.joints.get(f"{side}_{name}") for name in ("index", "pinky")]
                    if all(finger is not None and finger.is_observed for finger in fingers):
                        axes = palm_axes(wrist.position, *(finger.position for finger in fingers), side)
                if axes is not None:
                    guidance[f"{side}_hand_forward"] = axes[0].tolist()
                    guidance[f"{side}_hand_dorsal"] = axes[1].tolist()
            if show_direction and target is not None and feedback_hand in (None, side):
                point = round_data.get("interaction_centers", {}).get(side)
                if point is None and not round_data.get("product_round") and wrist is not None and wrist.is_observed:
                    point = wrist.position
                if point is not None:
                    guidance[f"{side}_target_depth_delta_m"] = [float(point[2] - target.center[2])]
            preview = state.wrist_visual.get(side)
            if preview is not None:
                guidance[f"{side}_wrist_visual_m"] = preview.position.tolist()
    return guidance


def snapshot_packet(state, frame_id, evidence, recent_events=(), *, last_input_time_s=0., control_mode=None,
                    depth_guide=True):
    frame = state.skeleton
    round_data = state.intercept or {}
    ended = state.status == "FINISHED"
    hearts = round_data.get("hearts", 3)
    game = {"state": ("lost" if hearts == 0 else "won") if ended else "playing",
            "hearts": hearts, "score": state.score, "combo": round_data.get("combo", 0),
            "remaining_s": state.remaining_s}
    if ended and round_data.get("product_round"):
        game["state"] = "won" if round_data.get("result") == "qualified" else "lost"
    joints = dict(frame.joints) if frame else {}
    joints.update(state.display_joints)
    packet = {"schema_version": 2, "frame_id": frame_id,
            "timestamp_s": frame.timestamp_s if frame else last_input_time_s, "unit": "m",
            "coordinates": "camera_x_right_y_down_z_forward", "evidence": evidence,
            "joints": [{"name": name, "position": joint.position.tolist(), "confidence": joint.confidence}
                       for name, joint in joints.items() if joint.position is not None],
            "projectiles": [{"id": target.target_id, "kind": PROJECTILE_KINDS[round_data.get("kind") or "red"],
                             "position": target.center.tolist(), "radius_m": target.radius, "alive": True}
                            for target in state.targets if target.active],
            "game": game, "events": list(recent_events)}
    if state.intercept is not None or control_mode is not None:
        guidance = _intercept_guidance(state, round_data, depth_guide)
        if control_mode is not None:
            guidance["control_mode"] = control_mode
        if state.status == "WAITING FOR CAMERA" and state.timeout_reason:
            guidance["timeout_reason"] = state.timeout_reason
        packet["intercept"] = guidance
    return packet


def _open_sender(port):
    # Leave both ports free when the player has yet to start. Keep conflicting
    # bindings open while retrying so Windows cannot assign them again.
    with ExitStack() as conflicts:
        while True:
            sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                sender.bind(("127.0.0.1", 0))
                if sender.getsockname()[1] not in (port, port + 1):
                    sender.setblocking(False)
                    return sender
            except OSError:
                sender.close()
                raise
            conflicts.callback(sender.close)


def _preview_jpeg(image):
    import cv2

    ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 72])
    return jpeg.tobytes() if ok and jpeg.nbytes < 65000 else None


@lru_cache(maxsize=1)
def _waiting_preview():
    import cv2
    import numpy as np

    from .ui_text import draw_text

    image = np.full((240, 320, 3), (45, 37, 24), dtype=np.uint8)
    ink = (224, 237, 243)
    try:
        draw_text(image, "等待相机", (105, 115), .90, ink, 2)
        draw_text(image, "回合暂停", (126, 146), .57, ink)
    except (DepthStrikeError, OSError):
        cv2.putText(image, "Waiting for camera", (50, 115), cv2.FONT_HERSHEY_SIMPLEX, .73, ink, 2, cv2.LINE_AA)
    return _preview_jpeg(image)


class UnityView:
    """The local view still handles keyboard, diagnostics, and fallback rendering."""

    def __init__(self, view, evidence, port=9000, *, playback=False, control_mode=None, depth_guide=True,
                 trace_timing=False, capture_host_stamp=None):
        self.view = view
        self.evidence = evidence
        self.playback = playback
        self.depth_guide = depth_guide
        self.trace_timing = trace_timing
        self.capture_host_stamp = capture_host_stamp
        self.last_timed_source_frame = -1
        self.prepared_target = None
        self.control_mode = None if playback else control_mode
        self.last_playback_state = None
        self.playback_paused = False
        self.next_paused_snapshot = 0.
        self.endpoint = ("127.0.0.1", port)
        self.preview_endpoint = ("127.0.0.1", port+1) if port < 65535 else None
        self.preview_frame = None
        self.preview_ns = 0
        self.preview_stamp_ms = -1
        self.preview_waiting = False
        self.socket = _open_sender(port)
        self.sequence = self.event_id = 0
        self.recent = deque()
        self.last_source_frame = -1
        self.last_input_time_s = 0.
        self.last_emitted = None
        self.last_round = None
        self.finished = False
        self.keep_open_on_finish = getattr(view, "keep_open_on_finish", False)

    def poll_actions(self):
        actions = list(self.view.poll_actions())
        if self.playback_paused and self.last_playback_state is not None:
            now = time.monotonic()
            if now >= self.next_paused_snapshot:
                self._send_snapshot(self.last_playback_state)
                self.next_paused_snapshot = now + .2
        while True:
            try:
                # Winsock raises WSAEMSGSIZE on a truncated datagram. Read the
                # whole message so unexpected packets simply fail the reset check.
                data, sender = self.socket.recvfrom(65535)
            except (BlockingIOError, ConnectionResetError):
                break
            if self.playback or sender[0] != self.endpoint[0]:
                continue
            action = None
            # The original player sends this end-of-round command from a temporary socket.
            if self.finished and data == b"reset":
                action = "reset"
            elif self.control_mode is not None and sender == self.endpoint:
                action = ROUND_CONTROLS.get(data)
                if action is None and self.control_mode == "keyboard":
                    action = KEYBOARD_CONTROLS.get(data)
            if action is not None and action not in actions:
                actions.append(action)
        if ("reset" in actions or "recalibrate" in actions) and not self.playback:
            self.finished = False
            self.recent.clear()
            self.prepared_target = None
        return actions

    def set_playback_paused(self, paused):
        self.playback_paused = self.playback and paused
        self.next_paused_snapshot = 0.
        set_paused = getattr(self.view, "set_playback_paused", None)
        if set_paused is not None:
            set_paused(paused)

    def render(self, state, rgbd_frame):
        frame = state.skeleton
        if frame is not None:
            if frame.frame_id < self.last_source_frame:
                self._send_preview(rgbd_frame)
                return
            self.last_source_frame = frame.frame_id
            self.last_input_time_s = frame.timestamp_s
        self.finished = state.status == "FINISHED"
        now = time.monotonic()
        marker = frame.frame_id if frame else None
        result = state.intercept or {}
        round_number = result.get("round")
        if round_number is not None and round_number != self.last_round:
            self.recent.clear()
            self.last_round = round_number
        if (state.events or result.get("missed")) and marker != self.last_emitted:
            for event in state.events:
                self.event_id += 1
                self.recent.append((now, {
                    "id": self.event_id, "type": result.get("event_kind") or "hit",
                    "position": result.get("contact_position") or [0., 0., 0.],
                    "hand": event.hand, "target_id": event.target_id, "points": event.points}))
            for target_id in result.get("missed", ()):
                self.event_id += 1
                self.recent.append((now, {"id": self.event_id, "type": "miss",
                                        "position": [0., 0., 0.], "hand": result.get("hand"),
                                        "target_id": target_id, "points": 0}))
            self.last_emitted = marker
        while self.recent and now - self.recent[0][0] > .3:
            self.recent.popleft()
        if self.playback:
            status = state.status if self.finished else "PAUSED"
            self.last_playback_state = replace(state, status=status)
        self._send_snapshot(state, (event for _, event in self.recent))
        camera_wait = (rgbd_frame is None and state.status == "WAITING FOR CAMERA"
                       and (self.preview_frame is not None or self.evidence == "live"))
        self._send_preview(rgbd_frame, waiting=camera_wait)
        self.view.render(state, rgbd_frame)

    def _send_snapshot(self, state, events=()):
        self.sequence += 1
        payload = snapshot_packet(state, self.sequence, self.evidence, events,
                                  last_input_time_s=self.last_input_time_s, control_mode=self.control_mode,
                                  depth_guide=self.depth_guide)
        transport = 0.
        if self.trace_timing:
            frame = state.skeleton
            timing = {"sent_host_s": time.perf_counter(), "source_frame_id": frame.frame_id if frame else -1}
            if frame is not None and self.capture_host_stamp is not None and frame.frame_id > self.last_timed_source_frame:
                captured = self.capture_host_stamp(frame.frame_id)
                if captured is not None:
                    timing["capture_host_s"] = captured
                    transport = max(0., min(.16, timing["sent_host_s"] - captured)) + 1. / 60
                self.last_timed_source_frame = frame.frame_id
            payload["timing"] = timing
        guidance = payload.get("intercept", {})
        strike = guidance.get("strike_guide")
        if self.trace_timing and strike is not None and strike.get("phase") == "approach":
            target = guidance.get("round_number"), strike["target_id"]
            if target == self.prepared_target or strike["time_to_open_s"] <= strike["motion_lead_s"] + transport:
                strike["phase"] = "prepare"
                self.prepared_target = target
        self._send(json.dumps(payload, allow_nan=False, separators=(",", ":")).encode(), self.endpoint)

    def _send(self, data, endpoint):
        try:
            self.socket.sendto(data, endpoint)
        except (BlockingIOError, ConnectionResetError):
            # The companion can start late or temporarily fall behind. The next
            # packet carries current totals and still-recent event IDs.
            pass

    def _send_preview(self, frame, *, waiting=False):
        if self.preview_endpoint is None:
            return
        if not waiting and (frame is None or self.preview_frame is not None and frame.frame_id <= self.preview_frame):
            return
        now = time.monotonic_ns()
        if waiting == self.preview_waiting and now - self.preview_ns < 83_333_333:
            return
        if waiting:
            jpeg = _waiting_preview()
        else:
            import cv2

            image = cv2.resize(frame.color_rgb[..., ::-1], (320, 240), interpolation=cv2.INTER_AREA)
            jpeg = _preview_jpeg(image)
            self.preview_frame = frame.frame_id
        if jpeg is not None:
            # Use the host clock across sessions and order sub-millisecond transitions.
            self.preview_stamp_ms = max(now // 1_000_000, self.preview_stamp_ms + 1)
            packet = struct.pack("<4sI", b"AGPV", self.preview_stamp_ms & 0xffffffff) + jpeg
            self._send(packet, self.preview_endpoint)
        self.preview_waiting = waiting
        self.preview_ns = now

    def close(self):
        try:
            self.socket.close()
        finally:
            self.view.close()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()
