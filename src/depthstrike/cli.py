"""Public command line for demo, live RGB-D, and two distinct replay levels."""
import argparse
from contextlib import ExitStack, redirect_stdout
from dataclasses import asdict, replace
import json
from math import isfinite
from pathlib import Path
from secrets import randbits
import sys
import time

from . import __version__
from .app import SessionSummary, run_session
from .astra_capture import AstraSource
from .boxing import BoxingSimulation
from .camera_selection import AutoCameraSource, discover_cameras
from .config import load_config
from .intercept import GuideStudy, InterceptRound
from .metrics import StageMetrics
from .motion_challenge import ChallengeRecipe, file_sha256, write_json_exclusive
from .opencv_capture import OpenCVSource
from .recording import PoseRecorder, RGBDRecorder, RGBDReplaySource, open_pose_replay
from .sources import HAND_SCHEDULES, CameraPoseSource, DemoPoseSource
from .types import DepthStrikeError
from .visualization import NullView, SceneView

LIVE_SOURCES = ("camera", "gemini-camera", "auto-camera", "opencv-camera", "astra-camera")


def _pose_model_config(config, variant):
    return replace(config, model_path=f'models/pose_landmarker_{variant}.task') if variant else config


def _opencv_experience_origin(metadata):
    seen = set()
    while isinstance(metadata, dict) and id(metadata) not in seen:
        if metadata.get("capture_backend") == "opencv_obsensor": return True
        seen.add(id(metadata))
        metadata = metadata.get("recording_metadata")
    return False


def _astra_experience_origin(metadata):
    seen = set()
    while isinstance(metadata, dict) and id(metadata) not in seen:
        if metadata.get("capture_backend") == "openni2_astra_uvc": return True
        seen.add(id(metadata))
        metadata = metadata.get("recording_metadata")
    return False


def _gemini_origin(metadata):
    seen = set()
    while isinstance(metadata, dict) and id(metadata) not in seen:
        if metadata.get("capture_backend") == "orbbec_sdk_gemini2": return True
        seen.add(id(metadata))
        metadata = metadata.get("recording_metadata")
    return False


def _wait_for_unity_launch(gate, stop_requested):
    gate.with_suffix(".capture-ready").touch(exist_ok=False)
    while not stop_requested():
        if gate.is_file():
            return True
        time.sleep(.03)
    return False


def main(argv=None, *, on_round_finished=None) -> int:
    parser = argparse.ArgumentParser(description="DepthStrike: RGB-D skeleton-guided target boxing")
    parser.add_argument("--source", choices=("demo", "keyboard", *LIVE_SOURCES, "replay", "rgbd-replay"), default="demo")
    parser.add_argument("--list-cameras", action="store_true", help="list supported connected cameras without starting streams")
    parser.add_argument("--openni-dir", type=Path, help="Astra OpenNI2.dll directory; default: .cache/openni2")
    parser.add_argument("--input", type=Path, help="pose JSONL file or RGB-D recording directory")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--unity-only", action="store_true", help="use the interactive Unity window as the sole game view")
    parser.add_argument("--unity-launch-gate", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--preflight-preview", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--view", choices=("overlay", "dual"), default="overlay")
    parser.add_argument("--avatar", choices=("cartoon", "skeleton"), help="character display style; V toggles in the window")
    parser.add_argument("--sound", action="store_true", help="optional asynchronous Windows hit sound")
    parser.add_argument("--frames", type=int, help="positive frame limit; headless default: 600")
    parser.add_argument("--max-seconds", type=float, help="limit a headless session by elapsed host time")
    parser.add_argument("--stop-file", type=Path, help="exit cleanly when this launcher request file appears")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--form-profile", type=Path, help="opt in to calibrated incoming-bird action assessment")
    parser.add_argument("--game-form-score", action="store_true", help="grade confirmed game punches on a 100-point scale")
    parser.add_argument("--intercept", action="store_true", help="play the depth-layer intercept round")
    parser.add_argument("--practice", action="store_true", help="dual-hand follow and depth references without scoring")
    parser.add_argument("--dual-hand", action="store_true", help="enable first-contact scoring for both wrists")
    parser.add_argument("--full-round", action="store_true", help="enable a 66-second multi-wave intercept round")
    parser.add_argument("--horizontal-birds", action="store_true", help="fly birds sideways at randomized calibrated depths")
    parser.add_argument("--incoming-balls", action="store_true", help="intercept birds flying toward you in first person")
    parser.add_argument("--intercept-log", type=Path, help="new JSONL file of intercept observations and events")
    parser.add_argument("--no-depth-guide", action="store_true", help="hide the actionable depth cues")
    parser.add_argument("--guide-study", type=int, help="run the two-block depth-guide study for an anonymous participant number")
    parser.add_argument("--unity-port", type=int, help="send v2 snapshots to a local Unity player (normally 9000)")
    parser.add_argument("--unity-timing", action="store_true",
                        help="record local Windows clock timing in the Unity log")
    parser.add_argument("--pose-model", choices=('lite', 'full', 'heavy'), help="override the pose model for live or RGB-D input")
    parser.add_argument("--hand-model", type=Path, help="experimental Hand Landmarker .task for live or RGB-D input")
    parser.add_argument("--tapnext-checkpoint", type=Path, help="opt in to TAPNext++ wrist reacquisition")
    parser.add_argument("--edgetam-checkpoint", type=Path, help="opt in to EdgeTAM wrist mask repair")
    parser.add_argument("--recognition-device", choices=("cpu", "cuda"), help="optional model inference device (default: cpu)")
    parser.add_argument("--hand-schedule", choices=HAND_SCHEDULES, help="Hand Landmarker policy; default: on-demand")
    parser.add_argument("--measure-fist-centers", action="store_true",
                        help="capture optional metric fist centers using Hand Landmarker and current depth")
    parser.add_argument("--arm-model", type=Path, help="experimental directory with the streaming ONNX arm model")
    parser.add_argument("--record", type=Path, help="new trajectory JSONL file")
    parser.add_argument("--record-rgbd", type=Path, help="new RGB-D directory; contains identifiable images")
    parser.add_argument("--metrics", type=Path, help="new software-stage timing JSON; never sensor latency")
    parser.add_argument("--challenge", type=Path, help="body-relative Motion Studio challenge JSON")
    parser.add_argument("--review-output", type=Path, help="new per-cue motion review JSON; requires --challenge")
    try:
        args = parser.parse_args(argv)
        if args.unity_only and (args.unity_port is None or args.headless or args.preflight_preview or args.list_cameras):
            parser.error("--unity-only requires an interactive Unity game with --unity-port")
        if args.unity_launch_gate is not None and (not args.unity_only or args.stop_file is None):
            parser.error("--unity-launch-gate requires --unity-only and --stop-file")
        if args.incoming_balls:
            if (not args.intercept or args.list_cameras or args.practice or args.horizontal_birds
                    or args.guide_study is not None or args.source in ("keyboard", "replay", "rgbd-replay")):
                parser.error("--incoming-balls requires a new two-hand intercept game or demo")
            args.dual_hand = True
        if args.form_profile and not args.incoming_balls:
            parser.error("--form-profile requires --incoming-balls")
        if args.game_form_score and (not args.intercept or args.practice or args.list_cameras or args.guide_study is not None):
            parser.error("--game-form-score requires a timed intercept round")
        recognition_requested = bool(args.tapnext_checkpoint or args.edgetam_checkpoint)
        if recognition_requested and (args.list_cameras or args.source not in ("astra-camera", "rgbd-replay")):
            parser.error("Recognition checkpoints require --source astra-camera or rgbd-replay")
        if args.recognition_device and not recognition_requested:
            parser.error("--recognition-device requires a recognition checkpoint")
        if args.list_cameras:
            if (args.source != "demo" or any((args.input, args.config, args.record, args.record_rgbd,
                    args.metrics, args.challenge, args.review_output, args.stop_file,
                    args.headless, args.preflight_preview, args.sound, args.pose_model, args.hand_model,
                    args.hand_schedule, args.measure_fist_centers, args.avatar,
                    args.intercept, args.practice, args.dual_hand, args.full_round, args.intercept_log, args.no_depth_guide,
                    args.unity_port, args.unity_timing, args.arm_model)) or args.frames is not None
                    or args.guide_study is not None
                    or args.max_seconds is not None or args.view != "overlay"):
                parser.error("--list-cameras only accepts --openni-dir")
            with redirect_stdout(sys.stderr):
                inventory = discover_cameras(args.openni_dir)
            print(json.dumps(inventory, ensure_ascii=False, allow_nan=False))
            return 0
        if args.intercept and args.challenge:
            parser.error("--intercept and --challenge select different game modes")
        if not args.intercept and (args.intercept_log or args.no_depth_guide or args.unity_port is not None
                                   or args.practice or args.dual_hand or args.full_round or args.horizontal_birds
                                   or args.arm_model is not None
                                   or args.source == "keyboard" or args.guide_study is not None):
            parser.error("intercept options require --intercept")
        if args.practice and (args.full_round or args.guide_study is not None or args.source == "keyboard" or args.preflight_preview):
            parser.error("--practice requires a camera, demo or replay without a timed round or study")
        if args.dual_hand and (args.practice or args.source == "keyboard" or args.guide_study is not None or args.preflight_preview):
            parser.error("--dual-hand requires a timed demo, camera round, or replay outside the depth-guide study")
        if args.guide_study is not None:
            if args.guide_study < 1 or args.intercept_log is None:
                parser.error("--guide-study requires a positive participant number and --intercept-log")
            if args.source not in ("demo", *LIVE_SOURCES):
                parser.error("--guide-study requires demo or a live camera; replay uses its recorded assignment")
            if args.no_depth_guide or args.full_round or args.unity_port is not None:
                parser.error("--guide-study controls both blocks and cannot use --no-depth-guide, --full-round or --unity-port")
        if args.source == "keyboard" and args.headless:
            parser.error("keyboard mode requires a display")
        if args.full_round and args.source in ("replay", "rgbd-replay"):
            parser.error("replay uses its recorded round duration")
        if args.horizontal_birds and (args.practice or args.guide_study is not None or args.preflight_preview
                                      or args.source in ("replay", "rgbd-replay")):
            parser.error("--horizontal-birds requires a new timed round")
        if args.unity_port is not None and not 1 <= args.unity_port <= 65535:
            parser.error("--unity-port must be between 1 and 65535")
        if args.unity_timing and (args.unity_port is None or sys.platform != "win32"
                                  or "QueryPerformanceCounter" not in time.get_clock_info("perf_counter").implementation):
            parser.error("--unity-timing requires --unity-port on a Windows QPC clock")
        if args.headless and args.sound: parser.error("--sound requires a display; remove --headless or --sound")
        if args.pose_model and args.source not in (*LIVE_SOURCES, 'rgbd-replay'):
            parser.error('--pose-model requires a camera or rgbd-replay; pose replay contains no images')
        if args.hand_model and args.source not in (*LIVE_SOURCES, 'rgbd-replay'):
            parser.error('--hand-model requires a camera or rgbd-replay; pose replay contains no images')
        if args.hand_schedule and not args.hand_model:
            parser.error('--hand-schedule requires --hand-model')
        if args.measure_fist_centers and not args.hand_model:
            parser.error('--measure-fist-centers requires --hand-model')
        outputs = [p.resolve() for p in (args.record, args.record_rgbd, args.metrics, args.review_output, args.intercept_log) if p is not None]
        if len(outputs) != len(set(outputs)): parser.error("Output paths must differ")
        if args.review_output and not args.challenge: parser.error("--review-output requires --challenge")
        if args.challenge and args.challenge.resolve() in outputs: parser.error("Challenge input and output paths must differ")
        if args.frames is not None and args.frames <= 0: parser.error("--frames must be positive")
        if args.preflight_preview and (
                args.source != "astra-camera" or not args.intercept or args.headless or args.frames is None
                or args.max_seconds is None or args.unity_port is not None or args.record or args.record_rgbd):
            parser.error("Use depthstrike.astra_firstcheck --preview for the Astra framing window")
        if args.max_seconds is not None and (
                not (args.headless or args.preflight_preview) or not isfinite(args.max_seconds) or args.max_seconds <= 0):
            parser.error("--max-seconds requires a positive finite limit for a headless run or Astra first check")
        if args.source in ("replay", "rgbd-replay") and args.input is None: parser.error("--input required for replay")
        if args.source in (*LIVE_SOURCES, "demo", "keyboard") and args.input is not None: parser.error("--input only applies to replay")
        if args.openni_dir is not None and args.source not in ("astra-camera", "auto-camera"): parser.error("--openni-dir only applies to astra-camera or auto-camera")
        if args.record_rgbd and args.source not in (*LIVE_SOURCES, "rgbd-replay"): parser.error("--record-rgbd requires a camera or rgbd-replay")
    except SystemExit as exc:
        return int(exc.code)
    metrics = None
    summary = None
    simulation = None
    source = None
    report_executor = None
    stop_requested = args.stop_file.is_file if args.stop_file is not None else None
    source_metadata = {}
    metadata = {"source": args.source, "status": "partial", "evidence": "unverified"}
    code = 0
    try:
        if args.review_output is not None and args.review_output.exists():
            raise FileExistsError(f"Review output already exists: {args.review_output}")
        challenge = ChallengeRecipe.load(args.challenge) if args.challenge else None
        if args.metrics is not None:
            if args.metrics.exists(): raise FileExistsError(f"Metrics output already exists: {args.metrics}")
            metrics = StageMetrics()
        config_path = args.config
        if args.intercept and config_path is None:
            config_path = Path("configs/intercept.json")
        config = _pose_model_config(load_config(config_path), args.pose_model)
        if args.practice:
            config = replace(config, intercept_practice=True)
        if args.dual_hand:
            config = replace(config, intercept_dual_hand=True)
        if args.incoming_balls:
            config = replace(config, intercept_product_round=True, intercept_incoming_balls=True)
        if args.form_profile:
            config = replace(config, intercept_form_profile=json.loads(args.form_profile.read_text(encoding="utf-8")))
        study = GuideStudy(args.guide_study) if args.guide_study is not None else None
        if args.full_round:
            config = replace(config, round_duration_s=66., intercept_wave_profile="staged")
        if (args.horizontal_birds or args.incoming_balls) and config.intercept_bird_seed is None:
            config = replace(config, intercept_bird_seed=20261127 if args.source == "demo" else randbits(32))
        if study is not None:
            config = replace(config, round_duration_s=study.duration_s)
        metadata["config"] = config.to_dict()
        hand_options = ({"hand_model": args.hand_model, "hand_schedule": args.hand_schedule or "on-demand"}
                        if args.hand_model else {})
        if args.measure_fist_centers:
            hand_options["measure_fist_centers"] = True
            hand_options["background_fist_centers"] = args.source in LIVE_SOURCES

        def recognition_options(source_config):
            if not recognition_requested:
                return {}
            if source_config.fusion_mode != "masked":
                raise ValueError("Recognition checkpoints require fusion_mode=masked")
            from .recognition_candidates import RecognitionCandidates
            from .recognition_models import EdgeTamModel, TapNextModel
            device = args.recognition_device or "cpu"
            return {"recognition": RecognitionCandidates(
                source_config,
                point_model=TapNextModel(args.tapnext_checkpoint, device) if args.tapnext_checkpoint else None,
                mask_model=EdgeTamModel(args.edgetam_checkpoint, device) if args.edgetam_checkpoint else None,
            )}

        with ExitStack() as setup:
            if args.source == "demo":
                if args.intercept:
                    from .intercept_demo import InterceptDemoSource, PracticeDemoSource
                    demo = PracticeDemoSource if config.intercept_practice else InterceptDemoSource
                    source = setup.enter_context(demo(config, study=study))
                else:
                    source = setup.enter_context(DemoPoseSource(config=config))
            elif args.source == "keyboard":
                if config.intercept_dual_hand:
                    raise ValueError("Keyboard mode controls one wrist")
                from .intercept_demo import KeyboardInterceptSource
                source = setup.enter_context(KeyboardInterceptSource(config))
            elif args.source == "replay":
                source = open_pose_replay(args.input, intercept=args.intercept)
                setup.callback(source.close)
                if args.config is None: config = source.config
                if args.practice: config = replace(config, intercept_practice=True)
                if args.dual_hand: config = replace(config, intercept_dual_hand=True)
                replay_metadata = source.metadata
                if args.intercept and "guide_study" in replay_metadata:
                    study = GuideStudy(replay_metadata["guide_study"])
            elif args.source == "rgbd-replay":
                capture = setup.enter_context(RGBDReplaySource(args.input))
                if args.config is None: config = capture.config
                if args.practice: config = replace(config, intercept_practice=True)
                if args.dual_hand: config = replace(config, intercept_dual_hand=True)
                config = _pose_model_config(config, args.pose_model)
                source = setup.enter_context(CameraPoseSource(config, capture=capture, metrics=metrics,
                                                              **hand_options, **recognition_options(config)))
                if args.intercept and "guide_study" in capture.metadata:
                    study = GuideStudy(capture.metadata["guide_study"])
            elif args.source == "opencv-camera":
                capture = setup.enter_context(OpenCVSource(config))
                source = setup.enter_context(CameraPoseSource(config, capture=capture, metrics=metrics, **hand_options))
            elif args.source == "astra-camera":
                recognition = recognition_options(config)
                trace_options = {"trace_clock": time.perf_counter} if args.unity_timing else {}
                capture = setup.enter_context(AstraSource(config, args.openni_dir, **trace_options))
                source = setup.enter_context(CameraPoseSource(config, capture=capture,
                                                              metrics=None if args.preflight_preview else metrics,
                                                              **hand_options, **recognition))
            elif args.source == "auto-camera":
                with redirect_stdout(sys.stderr):
                    capture = setup.enter_context(AutoCameraSource(config, args.openni_dir))
                    source = setup.enter_context(CameraPoseSource(config, capture=capture, metrics=metrics, **hand_options))
            else:
                with redirect_stdout(sys.stderr):
                    source = setup.enter_context(CameraPoseSource(config, metrics=metrics, **hand_options))
            if args.game_form_score:
                config = replace(config, intercept_product_round=True, intercept_game_form_score=True)
                metadata["config"] = config.to_dict()
            if args.avatar is not None: config = replace(config, avatar_style=args.avatar)
            if args.intercept:
                if study is not None:
                    if args.no_depth_guide or args.unity_port is not None:
                        raise ValueError("Guide-study replay controls the display and requires the local HUD")
                    config = replace(config, round_duration_s=study.duration_s)
                predictor = None
                if args.arm_model is not None and study is None:
                    from .arm_predictor import ArmPredictor

                    try:
                        predictor = ArmPredictor(args.arm_model)
                    except DepthStrikeError as exc:
                        print(f"Using observation-based arm display. {exc}", file=sys.stderr)
                simulation = InterceptRound(config, study=study, arm_predictor=predictor)
            else:
                simulation = BoxingSimulation(config, challenge=challenge)
            source_metadata = source.describe() if hasattr(source, "describe") else getattr(source, "metadata", {"source": args.source})
            if args.arm_model is not None and simulation.arm_display is not None:
                source_metadata = {**source_metadata, "arm_model_sha256": predictor.model_hash}
            if study is not None:
                source_metadata = {**source_metadata, "guide_study": study.participant}
            view_mode = source_metadata.get("selected_camera_source", args.source)
            if _opencv_experience_origin(source_metadata):
                view_mode = "opencv-experience"
                print("OpenCV EXPERIENCE: host read time; RGB-D synchronization unverified; approximate pinhole geometry. Not a precision or latency evaluation.", file=sys.stderr)
            elif _astra_experience_origin(source_metadata):
                view_mode = "astra-experience"
                print("ASTRA EXPERIENCE: independent OpenNI depth and UVC color; host read time; exposure synchronization and spatial accuracy unverified.", file=sys.stderr)
            elif _gemini_origin(source_metadata):
                view_mode = "gemini-camera"
                print("CAMERA: Gemini 2; SDK frame synchronization, software depth-to-color alignment and device timestamps.", file=sys.stderr)
            framing_exit = None
            if args.preflight_preview:
                from .astra_preview import AstraFirstCheckView

                view = setup.enter_context(AstraFirstCheckView(config, args.frames))
                try:
                    framing_exit = view.prepare(source, stop_requested)
                finally:
                    source.begin_sample(metrics)
            elif args.headless or args.unity_only:
                view = NullView()
                view.keep_open_on_finish = args.unity_only
            else:
                # Unity gets every wrist sample. Slow only the extra Astra diagnostic drawing.
                companion_hud = args.unity_port is not None and args.source == "astra-camera" and args.view == "overlay"
                view = setup.enter_context(SceneView(config, view_mode, layout=args.view, sound=args.sound,
                                                     hud_interval_s=1/12 if companion_hud else 0.))
            playback = args.intercept and not args.headless and args.source in ("replay", "rgbd-replay")
            metadata.update({"config": config.to_dict(), "source_metadata": source_metadata,
                             "evidence": source_metadata.get("evidence", "unverified"),
                             "program_version": __version__})
            recording_metadata = {**source_metadata, "multi_round": True} if args.intercept and not args.headless else source_metadata
            recorder = setup.enter_context(PoseRecorder(args.record, config, recording_metadata)) if args.record else None
            rgbd_recorder = setup.enter_context(RGBDRecorder(args.record_rgbd, config, source_metadata)) if args.record_rgbd else None
            if args.intercept and not (args.headless or args.preflight_preview or args.unity_only):
                view.depth_guide = not args.no_depth_guide
                view.playback = playback
                view.enable_intercept_controls()
            if args.intercept_log and framing_exit is None:
                from .intercept_log import InterceptLogView
                if args.game_form_score and on_round_finished is None:
                    from concurrent.futures import ThreadPoolExecutor
                    from .strike_report import publish_round_report

                    report_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="boxing-report")

                    def on_round_finished(number):
                        report_executor.submit(publish_round_report, args.intercept_log, number)

                view = setup.enter_context(InterceptLogView(view, args.intercept_log, simulation, source_metadata,
                                                            guide=not args.no_depth_guide,
                                                            on_round_finished=on_round_finished))
            if args.unity_port is not None:
                from .unity_output import UnityView
                evidence = source_metadata.get("evidence", "unverified")
                if args.source in LIVE_SOURCES:
                    evidence = "live"
                elif args.source in ("replay", "rgbd-replay") and evidence != "synthetic":
                    evidence = "recorded"
                control_mode = None
                if args.intercept and not playback:
                    control_mode = "live" if args.source in LIVE_SOURCES else args.source
                capture_stamp = capture.capture_host_stamp if args.unity_timing and args.source == "astra-camera" else None
                view = setup.enter_context(UnityView(view, evidence, port=args.unity_port, playback=playback,
                                                     control_mode=control_mode, depth_guide=not args.no_depth_guide,
                                                     trace_timing=args.unity_timing, capture_host_stamp=capture_stamp))
            if args.unity_launch_gate is not None and not _wait_for_unity_launch(args.unity_launch_gate, stop_requested):
                framing_exit = "quit"
            if framing_exit is not None:
                summary = SessionSummary(0, 0, 0, config.round_duration_s, 0, 0., framing_exit)
            else:
                # From here run_session owns resources, including every failure path.
                setup.pop_all()
                summary = run_session(source, simulation, view, recorder,
                    args.frames if args.frames is not None else ((int(config.round_duration_s * 30) + 300 if args.intercept else 600)
                         if args.headless and args.source in ("demo", *LIVE_SOURCES) else None),
                    rgbd_recorder=rgbd_recorder, realtime=not args.headless and args.source not in LIVE_SOURCES,
                    metrics=metrics, max_duration_s=args.max_seconds, stop_requested=stop_requested,
                    playback=playback)
        metadata.update(status="ok", summary=asdict(summary))
    except KeyboardInterrupt:
        print("DepthStrike interrupted; resources closed.", file=sys.stderr)
        code = 130
    except (DepthStrikeError, OSError, ValueError, RuntimeError) as exc:
        print(f"DepthStrike: {exc}", file=sys.stderr)
        code = 1
        metadata["error"] = str(exc)
    finally:
        if report_executor is not None:
            report_executor.shutdown(wait=True)
        if args.review_output is not None and simulation is not None and simulation.challenge is not None:
            try:
                report = simulation.challenge.report(source_metadata)
                report.update(termination=summary.termination if summary else "error",
                              execution_status="ok" if code == 0 else "partial")
                if args.input is not None: report["input_sha256"] = file_sha256(args.input/"frames.jsonl" if args.source == "rgbd-replay" else args.input)
                if "error" in metadata: report["error"] = metadata["error"]
                write_json_exclusive(args.review_output, report)
            except (OSError, ValueError, RuntimeError) as exc:
                print(f"DepthStrike review: {exc}", file=sys.stderr)
                if code == 0: code = 1
        if metrics is not None:
            try:
                if callable(getattr(source, 'quality_summary', None)):
                    metadata['tracking_quality'] = source.quality_summary()
                if simulation is not None:
                    metadata['tracked_hand_quality'] = simulation.tracker.quality_summary()
                metrics.write_exclusive(args.metrics, metadata)
            except (OSError, ValueError, RuntimeError) as exc:
                print(f"DepthStrike metrics: {exc}", file=sys.stderr)
                if code == 0: code = 1
    if code == 0:
        print(json.dumps({"source": args.source, **asdict(summary)}, allow_nan=False))
    return code
