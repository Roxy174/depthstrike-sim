"""Explicit download from the official versioned Google model endpoint."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
HAND_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"


def download_model(destination: Path, *, variant="lite", opener=urlopen) -> dict:
    if variant not in ("lite", "full", "heavy"):
        raise ValueError("Unsupported pose model variant")
    url = f"https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_{variant}/float16/1/pose_landmarker_{variant}.task"
    return _download(destination, url, f"Pose Landmarker {variant.title()}", variant, opener)


def _download(destination, url, model, variant, opener):
    destination = Path(destination)
    sidecar = destination.with_suffix(".task.json")
    for output in (destination, sidecar):
        if output.exists():
            raise FileExistsError(f"Refusing to overwrite {output}; verify or rename it first")
    with opener(url, timeout=60) as response:
        data = response.read(50*1024*1024+1)
    if not data or len(data) > 50*1024*1024:
        raise ValueError("Empty or oversized model response")
    metadata = {"url": url, "model": model, "variant": variant, "version": 1,
                "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Recheck atomically through exclusive creation, including a sidecar that
    # might appear during download. Never truncate either user's existing file.
    with sidecar.open("x", encoding="utf-8") as metadata_stream:
        with destination.open("xb") as stream:
            stream.write(data)
        metadata_stream.write(json.dumps(metadata, indent=2)+"\n")
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("lite", "full", "heavy"), default="lite")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--astra", action="store_true", help="prepare missing pose and hand models for the game")
    args = parser.parse_args()
    try:
        if args.astra:
            pose = Path("models/pose_landmarker_lite.task")
            hand = Path("models/hand_landmarker.task")
            if not pose.is_file():
                print(json.dumps(download_model(pose)))
            if not hand.is_file():
                print(json.dumps(_download(hand, HAND_URL, "Hand Landmarker", "full", urlopen)))
            return
        destination = args.output or Path(f"models/pose_landmarker_{args.variant}.task")
        print(json.dumps(download_model(destination, variant=args.variant), indent=2))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Model download failed: {exc}\n")


if __name__ == "__main__":
    main()
