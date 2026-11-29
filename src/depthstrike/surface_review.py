"""Compare wrist, hand proxy and visible hand surface on labelled RGB-D frames."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

from .motion_challenge import write_json_exclusive
from .recording import RGBDReplaySource
from .surface_contact import visible_hand_contact
from .types import vector3


def _sphere(center, point, radius, band):
    if point is None:
        return "unknown"
    delta = vector3(point) - center
    return "contact" if abs(delta[2]) <= band and np.linalg.norm(delta) <= radius else "clear"


def compare_frame(frame, mask, item):
    center = vector3(item["target_m"])
    radius, band = float(item["radius_m"]), float(item.get("depth_band_m", .05))
    wrist_radius = float(item.get("hand_proxy_radius_m", .06))
    if not np.isfinite((radius, band, wrist_radius)).all() or min(radius, band, wrist_radius) <= 0:
        raise ValueError("Positive target, depth and hand proxy distances required")
    expected = item["expected_contact"]
    if type(expected) is not bool or not isinstance(item.get("reference"), str) or not item["reference"].strip():
        raise ValueError("An independent Boolean contact annotation and reference are required")
    start = time.perf_counter()
    measured = visible_hand_contact(frame, mask, tuple(item["roi"]), center, radius, depth_band=band,
                                    seed_px=item.get("seed_px"), min_support_area_m2=item.get("min_support_area_m2"))
    return {"name": item.get("name", f"frame {frame.frame_id}"), "frame_id": frame.frame_id,
            "reference": item["reference"], "expected_contact": expected,
            "predictions": {
                "wrist": _sphere(center, item.get("wrist_m"), radius + wrist_radius, band),
                "hand_proxy": _sphere(center, item.get("hand_proxy_m"), radius + wrist_radius, band),
                "hand_surface": measured.status},
            "surface_ms": (time.perf_counter() - start) * 1000,
            "observed_pixels": measured.sampled_pixels, "hand_component_pixels": measured.component_pixels,
            "support_pixels": measured.support_pixels, "support_projected_area_m2": measured.support_projected_area_m2,
            "surface_reason": measured.reason,
            "point_cloud_contact_m": measured.contact_points_m}


def evaluate(path):
    manifest = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(manifest, list) or not manifest:
        raise ValueError("Surface annotation file must be a nonempty JSON list")
    counts = {method: dict(tp=0, tn=0, fp=0, fn=0, unknown=0)
              for method in ("wrist", "hand_proxy", "hand_surface")}
    cases = []
    for item in manifest:
        with RGBDReplaySource(path.parent / item["recording"]) as source:
            frame_id = item["frame_id"]
            while (frame := source.read()) is not None and frame.frame_id < frame_id:
                pass
            if frame is None or frame.frame_id != frame_id:
                raise ValueError(f"Recorded frame {frame_id} was not found")
            mask = np.load(path.parent / item["mask_npy"], allow_pickle=False) if item.get("mask_npy") else None
            result = compare_frame(frame, mask, item)
            cases.append({**result, "source": source.describe()})
        for method, prediction in result["predictions"].items():
            if prediction == "unknown":
                counts[method]["unknown"] += 1
            elif result["expected_contact"]:
                counts[method]["tp" if prediction == "contact" else "fn"] += 1
            else:
                counts[method]["fp" if prediction == "contact" else "tn"] += 1
    return {"scope": "offline contact on supplied labelled visible hand regions", "cases": cases, "counts": counts,
            "surface_processing_ms_p95": float(np.quantile([case["surface_ms"] for case in cases], .95))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        write_json_exclusive(args.output, evaluate(args.manifest))
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        print(f"Surface review: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
