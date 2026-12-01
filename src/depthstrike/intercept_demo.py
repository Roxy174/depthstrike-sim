"""Deterministic intercept input for tutorials and regression runs."""
import numpy as np

from .intercept import build_schedule, incoming_lane_at_station, reach_layout
from .intercept_practice import reference_markers
from .types import Joint3D, SkeletonFrame


class InterceptDemoSource:
    def __init__(self, config, *, acceptance=False, study=None):
        self.config = config
        self.fps = 30.
        self.frame_id = 0
        self.position = 0
        self.paused = False
        self.actions = ()
        self.last_rgbd = None
        self.acceptance = acceptance
        # A person facing Astra has anatomical left on the sensor's positive X side.
        # Older single-hand demos and studies keep their original fixture coordinates.
        product = config.intercept_dual_hand and (config.intercept_product_round or config.intercept_incoming_balls)
        self.left_x_sign = 1 if product and study is None else -1
        self.left_ray = np.array((self.left_x_sign * .14, .02, 1.))
        self.shoulders = ((self.left_x_sign * .22, 0., 1.32), (-self.left_x_sign * .22, 0., 1.32))
        self.resting_right = (-self.left_x_sign * .24, .34, 1.29)
        self.neutral = self.left_ray * 1.15
        reach = self.left_ray * .75
        self.layout = reach_layout([self.neutral] * 3, [reach] * 3, config, study=study)
        self.study = study
        self.play_clock = None
        self.bird_height = None
        self.round_number = 1
        self.schedule = self._schedule()
        self.home = (self.layout.near + self.layout.far) / 2 if study is not None else self.neutral

    def _schedule(self):
        cues = build_schedule(self.layout, self.config.round_duration_s, study=self.study,
                              product_round=self.config.intercept_product_round and self.config.intercept_dual_hand,
                              incoming_balls=self.config.intercept_incoming_balls and self.config.intercept_dual_hand,
                              long_approach=self.config.intercept_long_approach,
                              strike_round=self.config.intercept_strike_round,
                              strike_pacing=self.config.intercept_strike_pacing,
                              min_approach_s=self.config.intercept_min_approach_s,
                              chest_height=self.config.intercept_chest_height,
                              shoulders=self.shoulders, calibration_hand="left",
                              double_bomb_wave=self.config.intercept_double_bomb_wave,
                              wave_profile=self.config.intercept_wave_profile,
                              lateral_seed=self.config.intercept_bird_seed, round_number=self.round_number,
                              round_trip=self.config.intercept_bird_round_trip)
        self.body_step_s = 29.3
        if any(cue.min_approach_s for cue in cues):
            before, _ = max(zip(cues, cues[1:]), key=lambda pair: pair[1].start_s - pair[0].end_s)
            self.body_step_s = before.end_s
        if self.config.intercept_body_reach:
            station = np.mean(self.shoulders, axis=0)
            return tuple(incoming_lane_at_station(cue, station, self.layout, self.shoulders, self.config, None)
                         if cue.long_approach else cue for cue in cues)
        return cues

    def describe(self):
        return {"source": "dual-hand-intercept-demo" if self.config.intercept_dual_hand else "intercept-demo",
                "evidence": "synthetic",
                "timestamp_source": "analytic_30_hz"}

    def sync_round_clock(self, detail):
        # Rematches reuse calibration and can begin before the scripted warm-up ends.
        if detail.get("product_round") and detail["phase"] == "play":
            self.play_clock = detail["elapsed_s"] + 1 / self.fps
            reference = detail.get("reference_near_m")
            if self.config.intercept_bird_level_flight and reference is not None:
                self.bird_height = reference[1]

    def read(self):
        t = self.position / self.fps
        hold = self.config.calibration_duration_s + .35
        start = 2 * hold + .55
        if self.play_clock is not None:
            t = start + self.play_clock
        if t < hold:
            z = 1.15
        elif t < hold + .45:
            z = 1.15 - .4 * (t - hold) / .45
        elif t < start:
            z = .75
        else:
            time_s = min(t - start, max(self.config.round_duration_s, self.schedule[-1].end_s))
            cue = next((cue for cue in self.schedule if time_s < cue.end_s), self.schedule[-1])
            if self.bird_height is not None and cue.kind != "bomb":
                cue = cue.at_height(self.bird_height)
            phase = np.clip((time_s - cue.start_s) / (cue.end_s - cue.start_s), 0, 1)
            progress = max(0., 1. - abs(phase - .48) / .34)
            if cue.opportunity_side:
                # A short contact dwell keeps a fast cue reachable between camera samples.
                progress = min(1., max(0., (phase - .10) / .31), max(0., (.88 - phase) / .31))
            play_target = cue.kind != "bomb"
            if self.acceptance:
                hazard = 10 if cue.opportunity_side else 4
                play_target = cue.target_id != 3 and (cue.kind != "bomb" or cue.target_id == hazard)
            # Lead moving targets during the synthetic hand's reach and tracking delay.
            lead_s = .45 if cue.layer == "retreat" else 0.
            if cue.lateral_amplitude_m:
                lead_s = .35
            if cue.opportunity_side:
                lead_s = min(.15, .07 * (cue.end_s - cue.start_s))
            center = cue.position(time_s + lead_s)
            right = self.config.intercept_dual_hand and (cue.opportunity_side == "right" if cue.opportunity_side
                                                         else cue.target_id % 2 == 1)
            home = self.home * (-1, 1, 1) if right else self.home
            guard = home if self.config.intercept_dual_hand else self.neutral
            peak = center if play_target else guard
            if cue.long_approach and play_target:
                # Wait for the bird, then reach to its calibrated landing lane.
                # Following the virtual spawn point would stretch a human arm beyond its reach.
                if self.config.intercept_body_reach:
                    peak = cue.position(cue.start_s + .60 * (cue.end_s - cue.start_s))
                    home = home.copy()
                    home[1] += .12
                    progress = np.clip((phase - .41) / .21, 0., 1.) * np.clip((.93 - phase) / .15, 0., 1.)
                else:
                    progress = np.clip((phase - .52) / .20, 0., 1.) * np.clip((1. - phase) / .13, 0., 1.)
                    peak = cue.end.copy()
                    peak[0] += center[0] - (cue.end[0] * center[2] / cue.end[2])
            if self.config.intercept_strike_round and cue.opportunity_side and play_target:
                # Aim a short stroke at the future intercept point and return to guard.
                # Chasing the current target would conflate target motion with a punch.
                span = cue.end_s - cue.start_s
                strike_time = cue.planned_strike_time_s
                peak = cue.position(strike_time)
                home = home.copy()
                home[1] += .11
                home[2] = max(home[2], peak[2] + .18)
                travel = min(.34, .2 * span)
                progress = min(np.clip(1. + (time_s - strike_time) / travel, 0., 1.),
                               np.clip(1. - (time_s - strike_time - .08) / travel, 0., 1.))
            xyz = home + progress * (peak - home)
            shift = None
            if self.config.intercept_follow_body and self.config.intercept_wave_profile == "staged" and not self.acceptance:
                # The player shifts sideways and back during the break between the middle waves.
                step = np.clip((time_s - self.body_step_s) / 2., 0., 1.)
                shift = np.array((.23, 0., .14)) * np.sin(np.pi * step) ** 2
            idle_right = self.neutral * (-1, 1, 1) if cue.opportunity_side else self.resting_right
            return self._frame(self.neutral if right else xyz, shift=shift, right_xyz=xyz if right else idle_right)
        return self._frame(self.left_ray * z)

    def _frame(self, xyz, *, shift=None, right_xyz=None):
        left = self.left_x_sign
        joints = {name: Joint3D(point if shift is None else np.asarray(point) + shift, 1.0) for name, point in {
            "nose": (0., -.20, 1.32), "left_shoulder": self.shoulders[0],
            "right_shoulder": self.shoulders[1], "left_elbow": (left * .27, .20, 1.15),
            "left_wrist": xyz, "right_elbow": (-left * .26, .24, 1.31),
            "right_wrist": self.resting_right if right_xyz is None else right_xyz,
            "left_hip": (left * .17, .45, 1.35), "right_hip": (-left * .17, .45, 1.35)}.items()}
        frame = SkeletonFrame(self.frame_id, self.frame_id / self.fps, joints)
        self.frame_id += 1
        if not self.paused:
            self.position += 1
        return frame

    def handle_action(self, action, *, paused=False):
        if action == "reset":
            self.position = 0
            self.play_clock = None
            self.bird_height = None
            if self.config.intercept_bird_seed is not None or self.config.intercept_bird_round_trip:
                self.round_number += 1
                self.schedule = self._schedule()
        self.paused = paused

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()


class KeyboardInterceptSource(InterceptDemoSource):
    """Use the same round logic with a human-controlled synthetic wrist."""

    def __init__(self, config):
        super().__init__(config)
        self.pointer = np.zeros(2)
        self.warmup_complete = False
        self.wrist = self.neutral.copy()
        self.selected_depth = float(self.neutral[2])

    def describe(self):
        return {"source": "keyboard", "evidence": "synthetic", "timestamp_source": "analytic_30_hz"}

    def read(self):
        setup_time = 2 * (self.config.calibration_duration_s + .35) + .55
        if self.position / self.fps < setup_time:
            frame = super().read()
            self.wrist = frame.joints["left_wrist"].position.copy()
            return frame
        if not self.warmup_complete:
            # Calibration uses a scripted reach. Start keyboard play from
            # guard with a broken trajectory, so the scripted hand earns no points.
            self.warmup_complete = True
            self.wrist = self.neutral.copy()
            frame = self._frame(self.wrist)
            return SkeletonFrame(frame.frame_id, frame.timestamp_s,
                                 {**frame.joints, "left_wrist": Joint3D(None, invalid_reason="keyboard_handoff")})
        ray = self.neutral[:2] / self.neutral[2] + self.pointer
        desired = np.array((*tuple(ray * self.selected_depth), self.selected_depth))
        offset = desired - self.wrist
        self.wrist += offset * min(1., .045 / max(1e-9, np.linalg.norm(offset)))
        return self._frame(self.wrist)

    def handle_action(self, action, *, paused=False):
        super().handle_action(action, paused=paused)
        if action == "reset":
            self.pointer.fill(0)
            self.warmup_complete = False
            self.wrist = self.neutral.copy()
            self.selected_depth = float(self.neutral[2])
        if paused:
            return
        motion = {"aim_left": (-.045, 0.), "aim_right": (.045, 0.),
                  "aim_up": (0., -.04), "aim_down": (0., .04)}
        far = self.layout.far if self.layout.far is not None else self.layout.near
        heights = {"reach_neutral": self.neutral[2], "reach_near": self.layout.near[2], "reach_far": far[2]}
        if action in motion:
            self.pointer = np.clip(self.pointer + motion[action], -.2, .2)
        if action in heights:
            self.selected_depth = float(heights[action])


class PracticeDemoSource(InterceptDemoSource):
    def describe(self):
        return {**super().describe(), "source": "dual-hand-practice-demo"}

    def read(self):
        t = (self.position / self.fps) % 12.
        labels = {item["name"]: np.array(item["position"]) for item in reference_markers(self.config, 1.32)}
        left, right = labels["left"], labels["right"]
        center = labels["near"] if t < 4 else labels.get("far", labels["near"])
        reach = .5 - .5 * np.cos(2 * np.pi * t / 4.)
        left_goal = left + reach * (center - left) if t < 8 else left
        right_goal = right if t < 8 else right + reach * (center - right)
        frame = self._frame(left_goal)
        # Match anatomical laterality for a camera looking toward the player.
        joints = {}
        for name, joint in frame.joints.items():
            point = joint.position
            joints[name] = Joint3D((-point[0], point[1], point[2]), joint.confidence)
        joints["left_wrist"] = Joint3D(left_goal, 1.) if not 2.8 <= t < 3.24 else Joint3D(None, invalid_reason="synthetic_occlusion")
        joints["right_wrist"] = Joint3D(right_goal, 1.) if not 9.1 <= t < 9.53 else Joint3D(None, invalid_reason="synthetic_occlusion")
        return SkeletonFrame(frame.frame_id, frame.timestamp_s, joints)
