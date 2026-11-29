"""Capture planar RGB-D targets and compare depth to independent references."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

from .astra_capture import AstraSource
from .config import load_config
from .motion_challenge import write_json_exclusive
from .recording import RGBDRecorder, RGBDReplaySource
from .types import DepthStrikeError, FrameTimeout


BOARD_TOLERANCE_M = .05
BACKGROUND_SEPARATION_M = .10
MIN_COLOR_EDGE_CONTRAST = 32
MAX_MOTION_SAMPLE_GAP_S = .12
MIN_DIRECTION_FRAMES = 5


def _edge_fields(edge):
    axis, pixel, span, side = (edge[key] for key in ("axis", "color_px", "span_px", "board_side"))
    search = edge.get("search_px", 12)
    if (axis not in ("x", "y") or side not in ("low", "high") or type(pixel) is not int
            or type(search) is not int or not 2 <= search <= 64 or len(span) != 2
            or any(type(value) is not int for value in span) or not 0 <= span[0] <= span[1] - 5):
        raise ValueError("Edge requires an axis, color pixel, span of at least five scanlines, and board side")
    return {"axis": axis, "color_px": pixel, "span_px": span, "board_side": side, "search_px": search}


def _edge_scanlines(depth, edge, board_m):
    image = depth if edge["axis"] == "x" else depth.T
    height, width = image.shape
    pixel = edge["color_px"]
    first, last = edge["span_px"]
    if not (2 <= pixel <= width - 2 and last <= height):
        raise ValueError("Color edge and scanline span must be inside the aligned image")
    if board_m is None:
        return np.empty(0, dtype=int)

    search = edge["search_px"]
    candidates = np.arange(max(2, pixel - search), min(width - 2, pixel + search) + 1)
    scanlines = image[first:last]
    low = scanlines[:, candidates - 2], scanlines[:, candidates - 1]
    high = scanlines[:, candidates], scanlines[:, candidates + 1]
    board, background = (low, high) if edge["board_side"] == "low" else (high, low)
    # Require two supported pixels on each side of the same boundary. Missing
    # pixels and scanlines with two possible boundaries provide no evidence.
    near = np.logical_and.reduce([(np.isfinite(z) & (z > 0) & (np.abs(z - board_m) <= BOARD_TOLERANCE_M))
                                  for z in board])
    far = np.logical_and.reduce([(np.isfinite(z) & (z >= board_m + BACKGROUND_SEPARATION_M)) for z in background])
    matches = near & far
    unique = np.count_nonzero(matches, axis=1) == 1
    return candidates[np.argmax(matches[unique], axis=1)]


def _motion_edge_fields(motion):
    sweep = motion["sweep_px"]
    if (len(sweep) != 2 or any(type(value) is not int for value in sweep)
            or not 2 <= sweep[0] <= sweep[1] - 5):
        raise ValueError("sweep_px must be an ordered range of at least six color pixels")
    edge = _edge_fields({**motion, "color_px": sum(sweep) // 2})
    polarity = motion.get("color_polarity", "bright")
    speed = motion.get("min_speed_px_s", 35.)
    if polarity not in ("bright", "dark") or type(speed) not in (int, float) or not np.isfinite(speed) or speed <= 0:
        raise ValueError("Motion edge requires bright or dark board contrast and a positive speed threshold")
    return {**edge, "sweep_px": list(sweep), "color_polarity": polarity, "min_speed_px_s": speed}


def _color_edge_scanlines(color, edge):
    image = color if edge["axis"] == "x" else color.transpose(1, 0, 2)
    first, last = edge["span_px"]
    low, high = edge["sweep_px"]
    if last > image.shape[0] or high > image.shape[1] - 2:
        raise ValueError("Motion sweep and scanline span must be inside the aligned image")
    region = image[first:last, low - 1:high + 1]
    sign = -1 if edge["board_side"] == "low" else 1
    if edge["color_polarity"] == "dark":
        sign *= -1
    contrast = sign * np.diff(region.mean(axis=2), axis=1)
    strongest = np.argmax(contrast, axis=1)
    peaks = np.max(contrast, axis=1)
    elsewhere = np.abs(np.arange(contrast.shape[1]) - strongest[:, None]) > 2
    competing = np.any(elsewhere & (contrast >= np.maximum(.75 * peaks, MIN_COLOR_EDGE_CONTRAST)[:, None]), axis=1)
    evident = strongest[(peaks >= MIN_COLOR_EDGE_CONTRAST) & ~competing]
    if not evident.size:
        return np.empty(0, dtype=int)
    return low + evident[np.abs(evident - np.median(evident)) <= 2]


def _motion_direction(before, current, after, min_speed):
    neighbours = (before, current, after)
    if any(row["color_px"] is None for row in neighbours):
        return "unclassified", None
    velocities = []
    for a, b in zip(neighbours, neighbours[1:]):
        interval = b["timestamp_s"] - a["timestamp_s"]
        if b["frame_id"] != a["frame_id"] + 1 or not 0 < interval <= MAX_MOTION_SAMPLE_GAP_S:
            return "unclassified", None
        velocities.append((b["color_px"] - a["color_px"]) / interval)
    speed = sum(velocities) / 2
    if max(abs(value) for value in velocities) < min_speed / 2:
        return "steady", speed
    if min(velocities) >= min_speed:
        return "toward_high", speed
    if max(velocities) <= -min_speed:
        return "toward_low", speed
    return "unclassified", speed


def measure_motion_edge(frames, reference_m, motion, limit=180):
    """Compare independently detected color/depth edge positions across motion directions."""
    if not np.isfinite(reference_m) or reference_m <= 0 or limit < 1:
        raise ValueError("Reference distance and frame limit must be positive")
    edge = _motion_edge_fields(motion)
    span = edge["span_px"][1] - edge["span_px"][0]
    trace = []
    for _ in range(limit):
        frame = frames.read()
        if frame is None:
            break
        color = _color_edge_scanlines(frame.color_rgb, edge)
        color_px = float(np.median(color)) if len(color) * 2 >= span else None
        depth = (_edge_scanlines(frame.depth_m, {**edge, "color_px": round(color_px)}, reference_m)
                 if color_px is not None else ())
        depth_px = float(np.median(depth)) if len(depth) * 2 >= span else None
        offset = depth_px - color_px if depth_px is not None else None
        trace.append({"frame_id": frame.frame_id, "timestamp_s": frame.timestamp_s,
                      "color_px": color_px, "depth_px": depth_px, "offset_px": offset,
                      "color_scanlines": len(color), "depth_scanlines": len(depth),
                      "direction": "unclassified", "color_speed_px_s": None})
    if not trace:
        raise ValueError("The selected recording contains no frames")
    for before, current, after in zip(trace, trace[1:], trace[2:]):
        direction, speed = _motion_direction(before, current, after, edge["min_speed_px_s"])
        current.update(direction=direction, color_speed_px_s=speed)
    groups = {group: [] for group in ("steady", "toward_low", "toward_high", "unclassified")}
    for row in trace:
        groups[row["direction"]].append(row)
    by_direction = {}
    for group, rows in groups.items():
        paired = [row for row in rows if row["offset_px"] is not None]
        offsets = [row["offset_px"] for row in paired]
        speeds = [row["color_speed_px_s"] for row in paired if row["color_speed_px_s"] is not None]
        by_direction[group] = {"frames": len(rows), "paired_frames": len(paired),
                               "offset_px": float(np.median(offsets)) if offsets else None,
                               "p95_minus_p05_px": float(np.quantile(offsets, .95) - np.quantile(offsets, .05)) if offsets else None,
                               "color_speed_px_s": float(np.median(speeds)) if speeds else None}
    low, high = by_direction["toward_low"], by_direction["toward_high"]
    delta = high["offset_px"] - low["offset_px"] if min(low["paired_frames"], high["paired_frames"]) >= MIN_DIRECTION_FRAMES else None
    settings = {key: value for key, value in edge.items() if key != "color_px"}
    return {**settings, "frames": len(trace), "paired_frames": sum(group["paired_frames"] for group in by_direction.values()),
            "by_direction": by_direction, "high_minus_low_offset_px": delta, "trace": trace}


def _draw_alignment(path, frame, roi, edge, depth_edge, evidence):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    depth = np.ma.masked_invalid(np.ma.masked_less_equal(frame.depth_m, 0))
    color_map = plt.get_cmap("viridis").with_extremes(bad="#545b65")
    figure, (color, aligned) = plt.subplots(1, 2, figsize=(10.4, 4.7), layout="constrained")
    color.imshow(frame.color_rgb, interpolation="nearest")
    shown = aligned.imshow(depth, cmap=color_map, interpolation="nearest")
    figure.colorbar(shown, ax=aligned, label="Depth (m)", shrink=.80)
    x0, y0, x1, y1 = roi
    a, b = edge["span_px"]
    lines = [(edge["color_px"], "#ffba4b", "--", "Color edge")]
    if depth_edge is not None:
        lines.append((depth_edge, "#58dcf4", "-", "Depth edge"))
    for axis, title in ((color, "Color image and independent reference"), (aligned, "Aligned depth and detected boundary")):
        axis.set(title=title, xlabel="x (px)", ylabel="y (px)")
        axis.add_patch(Rectangle((x0-.5, y0-.5), x1-x0, y1-y0, fill=False, ec="white", lw=1.2, ls=":"))
        for pixel, shade, style, label in lines:
            coords = ([pixel-.5] * 2, [a-.5, b-.5])
            axis.plot(*(coords if edge["axis"] == "x" else coords[::-1]), color=shade,
                      linestyle=style, linewidth=1.7, label=label)
        axis.legend(loc="upper right", fontsize=8)
    offset = (f"representative offset {depth_edge - edge['color_px']:+.1f} px"
              if depth_edge is not None else "edge estimate unavailable")
    figure.suptitle(f"Frame {frame.frame_id} · {offset} · {evidence}")
    try:
        with path.open("xb") as stream:
            figure.savefig(stream, format="png", dpi=150)
    finally:
        plt.close(figure)


def measure_region(frames, roi, reference_m, limit=120, *, edge=None, alignment_image=None):
    if not np.isfinite(reference_m) or reference_m <= 0 or limit < 1:
        raise ValueError("Reference distance and frame limit must be positive")
    if edge is not None:
        edge = _edge_fields(edge)
    x0, y0, x1, y1 = roi
    medians = []
    count = valid = total = 0
    edge_offsets = []
    usable_scanlines = 0
    representative = None
    representative_edge = None
    while count < limit:
        frame = frames.read()
        if frame is None:
            break
        height, width = frame.depth_m.shape
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError("ROI must be a nonempty rectangle inside the depth image")
        patch = frame.depth_m[y0:y1, x0:x1]
        measured = patch[np.isfinite(patch) & (patch > 0)]
        count += 1
        total += patch.size
        valid += measured.size
        board_m = float(np.median(measured)) if len(measured) >= patch.size / 2 else None
        if board_m is not None:
            medians.append(board_m)
        if edge is not None:
            if representative is None:
                representative = frame
            observed = _edge_scanlines(frame.depth_m, edge, board_m)
            usable_scanlines += len(observed)
            if len(observed) * 2 >= edge["span_px"][1] - edge["span_px"][0]:
                detected = float(np.median(observed))
                edge_offsets.append(detected - edge["color_px"])
                if representative_edge is None:
                    representative, representative_edge = frame, detected
    if count == 0:
        raise ValueError("The selected recording contains no frames")
    median = float(np.median(medians)) if medians else None
    result = {"roi": list(roi), "reference_m": reference_m, "frames": count,
              "valid_pixel_fraction": valid / total, "qualified_frames": len(medians),
              "measured_m": median, "bias_m": median - reference_m if median is not None else None,
              "p95_minus_p05_m": float(np.quantile(medians, .95) - np.quantile(medians, .05)) if medians else None}
    if edge is not None:
        scanlines = count * (edge["span_px"][1] - edge["span_px"][0])
        alignment = {**edge, "total_frames": count, "qualified_frames": len(edge_offsets),
                     "offset_px": float(np.median(edge_offsets)) if edge_offsets else None,
                     "p95_minus_p05_px": float(np.quantile(edge_offsets, .95) - np.quantile(edge_offsets, .05))
                     if edge_offsets else None, "usable_scanline_fraction": usable_scanlines / scanlines,
                     "representative_frame_id": representative.frame_id}
        if alignment_image is not None:
            evidence = getattr(frames, "metadata", {}).get("evidence", "unverified")
            _draw_alignment(alignment_image, representative, roi, edge, representative_edge, evidence)
            alignment["image"] = alignment_image.name
        result["alignment"] = alignment
    return result


def _add_spacing_comparisons(samples, tasks):
    for sample, task in zip(samples, tasks):
        if "compare_to" not in task:
            continue
        name = task["compare_to"]
        matches = [reference for reference in samples if reference["name"] == name]
        if len(matches) != 1 or matches[0] is sample:
            raise ValueError(f"compare_to must name one other plane sample: {name!r}")
        baseline = matches[0]
        if "measured_m" not in baseline:
            raise ValueError(f"compare_to must name a static plane sample: {name!r}")
        reference_delta = sample["reference_m"] - baseline["reference_m"]
        measured_delta = (sample["measured_m"] - baseline["measured_m"]
                          if sample["measured_m"] is not None and baseline["measured_m"] is not None else None)
        sample["relative_depth"] = {"compare_to": name, "reference_delta_m": reference_delta,
                                    "measured_delta_m": measured_delta,
                                    "bias_m": measured_delta - reference_delta if measured_delta is not None else None}


def _write_preview(path, color):
    import cv2
    ok, encoded = cv2.imencode(".png", color[:, :, ::-1])
    if not ok:
        raise ValueError("Could not encode the color preview")
    with path.open("xb") as stream:
        stream.write(encoded.tobytes())


def capture_plane(path, config, openni_dir, frames):
    if path.exists():
        raise FileExistsError(f"Plane recording already exists: {path}")
    captured = timeouts = 0
    error = None
    with AstraSource(config, openni_dir) as camera:
        metadata = camera.describe()
        with RGBDRecorder(path, config, metadata) as recording:
            deadline = time.monotonic() + 25.
            while captured < frames and time.monotonic() < deadline:
                try:
                    frame = camera.read()
                except FrameTimeout:
                    timeouts += 1
                    continue
                except DepthStrikeError as exc:
                    error = str(exc)
                    break
                recording.write(frame)
                if not captured:
                    _write_preview(path / "preview.png", frame.color_rgb)
                captured += 1
    report = {"source": metadata, "frames_captured": captured, "frames_requested": frames, "timeouts": timeouts}
    if error is not None:
        report["error"] = error
    write_json_exclusive(path / "capture.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", nargs="?", type=Path,
                        help="JSON sample array with recording, reference_m, and either roi (optional edge) or motion_edge")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--alignment-dir", type=Path, help="new directory for color/depth comparisons")
    parser.add_argument("--capture", type=Path, help="capture raw Astra RGB-D to a new directory")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--openni-dir", type=Path)
    parser.add_argument("--frames", type=int, help="capture frame count, default 45")
    args = parser.parse_args(argv)
    if args.capture is not None:
        if args.manifest or args.output or args.alignment_dir or args.frames is not None and args.frames <= 0:
            parser.error("--capture takes a positive frame count and is separate from manifest review")
    elif args.manifest is None or args.output is None or any((args.config, args.openni_dir, args.frames is not None)):
        parser.error("Review requires a manifest and --output; capture options require --capture")
    try:
        if args.capture is not None:
            report = capture_plane(args.capture, load_config(args.config or Path("configs/intercept.json")),
                                   args.openni_dir, args.frames if args.frames is not None else 45)
            print(json.dumps(report, ensure_ascii=False))
            return int(report["frames_captured"] != report["frames_requested"])
        tasks = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
        if not isinstance(tasks, list) or not tasks:
            raise ValueError("Manifest must contain at least one sample")
        if args.output.exists():
            raise FileExistsError(f"Plane review already exists: {args.output}")
        if args.alignment_dir is not None:
            args.alignment_dir.mkdir(parents=True)
        output = []
        for number, item in enumerate(tasks, start=1):
            source = args.manifest.parent / item["recording"]
            edge = item.get("edge")
            motion = item.get("motion_edge")
            if motion is not None and (edge is not None or "compare_to" in item):
                raise ValueError("A motion edge must use its own sample without a static edge or spacing comparison")
            image = args.alignment_dir / f"{number:02d}-edge.png" if args.alignment_dir and edge is not None else None
            uncertainty = item.get("reference_uncertainty_m")
            if uncertainty is not None and (type(uncertainty) not in (float, int) or not np.isfinite(uncertainty)
                                            or uncertainty < 0):
                raise ValueError("Reference uncertainty must be a finite nonnegative value in meters")
            with RGBDReplaySource(source) as recording:
                if motion is None:
                    data = measure_region(recording, tuple(item["roi"]), item["reference_m"], edge=edge, alignment_image=image)
                else:
                    data = {"reference_m": item["reference_m"],
                            "motion_alignment": measure_motion_edge(recording, item["reference_m"], motion)}
                output.append({**data, "name": item.get("name", source.name), "reference_uncertainty_m": uncertainty,
                               "reference_basis": item.get("reference_basis"), "source": recording.describe()})
        _add_spacing_comparisons(output, tasks)
        write_json_exclusive(args.output, {"scope": "static plane depth and local static or moving edge offset; exposure synchronization unverified",
                                          "samples": output})
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, ImportError) as exc:
        print(f"Astra depth measurement: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
