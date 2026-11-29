"""Single-thread orchestration with independent input and profiling clocks."""
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, replace
import time

from .recording import ACTIONS
from .types import DepthStrikeError, FrameTimeout, SceneState, WristReading


@dataclass(frozen=True)
class SessionSummary:
    frames: int
    score: int
    hits: int
    remaining_s: float
    timeouts: int
    processing_s: float
    termination: str = "eof"


def run_session(source, simulation, view, recorder=None, max_frames=None, *,
                rgbd_recorder=None, realtime=False, clock=time.monotonic, metrics=None,
                max_duration_s=None, stop_requested=None, playback=False) -> SessionSummary:
    started = last_success = clock()
    count = timeouts = 0
    initial_status = "WAITING FOR PLAYER" if simulation.config.interaction_mode == "direct" else "CALIBRATING"
    initial_state = SceneState(None, (), 0, 0, simulation.config.round_duration_s, (), initial_status)
    state = initial_state
    pending = []
    first_t = first_wall = None
    paused_at = None
    settled_at = None
    termination = "frame_limit"
    advance_after_finish = getattr(source, "advance_after_finish", False)
    accept_tracked_wrists = getattr(source, "accept_tracked_wrists", None)
    sync_round_clock = getattr(source, "sync_round_clock", None)

    def span(name):
        return metrics.measure(name) if metrics else nullcontext()

    def poll_actions():
        if stop_requested is not None and stop_requested():
            return ["quit"]
        return view.poll_actions()

    def apply(actions, *, notify_source=False):
        nonlocal state
        for action in actions:
            if action == "pause": simulation.set_paused(not simulation.paused)
            elif action in ("reset", "recalibrate"):
                if action == "recalibrate" and hasattr(simulation, "recalibrate"):
                    simulation.recalibrate()
                else:
                    simulation.reset()
                state = initial_state
            elif action == "tracking_lost": simulation.invalidate_tracking()
            elif action == "capture_reach": simulation.request_reach_capture()
            if notify_source and hasattr(source, "handle_action"):
                source.handle_action("reset" if action == "recalibrate" else action, paused=simulation.paused)

    def handle_view_actions():
        nonlocal first_wall, paused_at
        actions = poll_actions()
        if "quit" in actions:
            return actions
        if not playback:
            apply(actions, notify_source=True)
            pending.extend(action for action in actions if action in ACTIONS)
            return actions
        if "pause" in actions:
            now = clock()
            if paused_at is None:
                paused_at = now
            else:
                if first_wall is not None:
                    first_wall += now - paused_at
                paused_at = None
            set_paused = getattr(view, "set_playback_paused", None)
            if set_paused is not None:
                set_paused(paused_at is not None)
        # The recording's own actions are dispatched with their frames below.
        return []

    def wait_for_frame(offset=None):
        while True:
            actions = handle_view_actions()
            if "quit" in actions:
                return actions
            if paused_at is not None:
                time.sleep(.05)
                continue
            remaining = first_wall + offset - clock() if offset is not None else 0.
            if remaining <= 0:
                return actions
            time.sleep(min(.05, remaining))

    with ExitStack() as resources:
        for resource in (source, view, recorder, rgbd_recorder):
            if resource is not None: resources.callback(resource.close)
        while max_frames is None or count < max_frames:
            if max_duration_s is not None and clock() - started >= max_duration_s:
                termination = "duration_limit"
                break
            actions = wait_for_frame()
            if "quit" in actions:
                termination = "quit"
                break
            if (state.status == "FINISHED" and getattr(view, "keep_open_on_finish", False)
                    and not advance_after_finish and not playback):
                # Keep final totals readable without capturing or inferring new
                # camera frames. R starts a fresh round; quit releases resources.
                if first_wall is not None and settled_at is None:
                    settled_at = clock()
                with span("render"):
                    view.render(state, getattr(source, "last_rgbd", None))
                time.sleep(.02)
                continue
            if settled_at is not None:
                first_wall += clock() - settled_at
                settled_at = None
            frame_started = metrics.clock() if metrics else 0.
            wait_s = 0.
            include_total = True
            completed = False
            try:
                try:
                    with span("read"):
                        frame = source.read()
                except FrameTimeout as exc:
                    timeouts += 1
                    if metrics: metrics.record_timeout(exc.reason)
                    simulation.invalidate_tracking()
                    if not pending or pending[-1] != "tracking_lost": pending.append("tracking_lost")
                    intercept = state.intercept
                    targets = state.targets
                    if intercept is not None:
                        # Preserve the round totals but withdraw the expired frame's geometry and events.
                        intercept = {**intercept, "kind": None, "layer": None, "missed": [],
                                     "boundary_sample": None, "event_kind": None, "contact_position": None}
                        if "boundary_samples" in intercept:
                            intercept["boundary_samples"] = {}
                        if "interaction_centers" in intercept:
                            intercept["interaction_centers"] = {}
                            intercept["interaction_sources"] = {"left": "unavailable", "right": "unavailable"}
                        if "calibration_hands" in intercept:
                            intercept["calibration_hands"] = dict.fromkeys(intercept["calibration_hands"], "missing")
                        if "body_motion" in intercept:
                            intercept["body_motion"] = {**intercept["body_motion"], "mode": "held"}
                        if "practice" in intercept:
                            intercept["practice"] = {"markers": [], "hands": {
                                hand: {"state": "missing", "depth_m": None, "marker": None} for hand in ("left", "right")}}
                        targets = ()
                    state = replace(state, skeleton=None, events=(), status="WAITING FOR CAMERA", phases={},
                                    fists={}, feedback={}, diagnostics={}, display_joints={}, wrist_visual={},
                                    targets=targets, intercept=intercept, wrist_readings={}, guidance=None, arm_display=None,
                                    timeout_reason=exc.reason, next_target_in_s=None, reach_progress={}, depth_warnings={})
                    with span("render"):
                        view.render(state, None)
                    if clock()-last_success >= simulation.config.stream_timeout_s:
                        raise DepthStrikeError(f"No valid RGB-D frames for {simulation.config.stream_timeout_s:g} s. "
                                               f"Latest frame failure: {exc}. Check USB and reconnect the camera.") from exc
                    continue
                if frame is None:
                    include_total = False
                    termination = "eof"
                    break
                last_success = clock()
                if realtime:
                    if first_t is None: first_t, first_wall = frame.timestamp_s, clock()
                    offset = frame.timestamp_s - first_t
                    wait_started = metrics.clock() if metrics else 0.
                    wait_actions = wait_for_frame(offset) if first_wall + offset > clock() else ()
                    if metrics: wait_s = max(0., metrics.clock()-wait_started)
                    if "quit" in wait_actions:
                        termination = "quit"
                        break
                replay_actions = list(getattr(source, "actions", ()))
                apply(replay_actions)
                pending.extend(replay_actions)
                rgbd = getattr(source, "last_rgbd", None)
                intrinsics = rgbd.intrinsics if rgbd is not None else getattr(source, "intrinsics", None)
                landmarks = getattr(source, "last_landmarks", {})
                if (simulation.config.interaction_mode == "guided" and
                        simulation.config.spatial_layout and rgbd is not None and
                        hasattr(simulation, "set_workspace")):
                    from .spatial import DepthWorkspace
                    simulation.set_workspace(DepthWorkspace(rgbd))
                if hasattr(simulation, "observe_input"):
                    host_pair_delta_s = (rgbd.host_pair_delta_s if rgbd is not None
                                         else getattr(source, "host_pair_delta_s", None))
                    simulation.observe_input(frame, rgbd, landmarks,
                                             pending, host_pair_delta_s,
                                             intrinsics=intrinsics,
                                             wrist_sources=getattr(source, "last_wrist_sources", None))
                with span("simulation"):
                    state = simulation.step(frame)
                    if sync_round_clock is not None and state.intercept:
                        sync_round_clock(state.intercept)
                    if accept_tracked_wrists is not None and not simulation.paused:
                        accept_tracked_wrists(state.skeleton)
                    hand_axes = getattr(source, "last_hand_axes", {})
                    if state.intercept is not None and hand_axes:
                        state = replace(state, hand_axes=hand_axes)
                    recorded_arm = getattr(source, "last_arm_display", None)
                    if recorded_arm is not None:
                        state = replace(state, arm_display=recorded_arm)
                    if intrinsics is not None:
                        wrist_readings = {}
                        if rgbd is not None and state.intercept is not None:
                            wrist_sources = getattr(source, "last_wrist_sources", {})
                            for hand in ("left", "right"):
                                name = f"{hand}_wrist"
                                wrist_readings[hand] = WristReading(landmarks.get(name), frame.joints.get(name),
                                                                    wrist_sources.get(hand))
                        state = replace(state, intrinsics=intrinsics, wrist_readings=wrist_readings)
                rgbd = getattr(source, "last_rgbd", None)
                with span("record"):
                    if recorder is not None:
                        recorder.write(frame, state.events, actions=pending, intrinsics=intrinsics,
                                       hand_axes=state.hand_axes)
                    if rgbd_recorder is not None:
                        if rgbd is None: raise DepthStrikeError("RGB-D recording requires a paired RGB-D source")
                        rgbd_recorder.write(rgbd, actions=pending)
                pending = []
                with span("render"):
                    view.render(state, rgbd)
                count += 1
                completed = True
                if metrics: metrics.session["frames"] = count
                if (state.status == "FINISHED" and not advance_after_finish
                        and not getattr(view, "keep_open_on_finish", False)):
                    termination = "round_finished"
                    break
            finally:
                if metrics and include_total:
                    duration = max(0., metrics.clock() - frame_started - wait_s)
                    metrics.record("frame_total", duration, failed=not completed)
                    if completed:
                        metrics.record("completed_frame", duration)
    return SessionSummary(count, state.score, state.hits, state.remaining_s,
                          timeouts, max(0., clock()-started), termination)
