"""Summarize opt-in Unity glove timing from one local Windows Player log."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys

import numpy as np

from .motion_challenge import write_json_exclusive


PREFIX = "DEPTHSTRIKE_TIMING "
STREAM_PREFIX = "DEPTHSTRIKE_STREAM "
HANDS = ("left", "right")
STATES = {"measured", "outside_view", "preview", "held", "guard", "ray_guided", "predicted", "reacquiring",
          "fist_guided", "delayed_fist_guided", "delayed_wrist_guided"}


def _stats(values):
    p50, p95 = np.quantile(values, (.5, .95)).tolist() if values else (None, None)
    return {"samples": len(values), "p50": p50, "p95": p95}


def summarize_timing(path):
    stages = defaultdict(list)
    states = {hand: Counter() for hand in HANDS}
    errors = {hand: [] for hand in HANDS}
    stream_health = []
    rows = unreported = unsynchronized = 0
    last_sequence = None
    keys = ("sent", "received", "applied", "glove", "capture")
    with Path(path).open(encoding="utf-8-sig", errors="replace") as stream:
        for line in stream:
            if line.startswith(STREAM_PREFIX):
                sample = json.loads(line[len(STREAM_PREFIX):])
                if not all(math.isfinite(sample[field]) for field in ("unity_elapsed_s", "udp_age_s", "preview_age_s")):
                    raise ValueError("Unity stream health requires finite elapsed time and frame ages")
                stream_health.append(sample)
                continue
            if not line.startswith(PREFIX):
                continue
            data = json.loads(line[len(PREFIX):])
            sequence = data["sequence"]
            if type(sequence) is not int or sequence < 0 or last_sequence is not None and sequence <= last_sequence:
                raise ValueError("Timing requires one Player session with increasing packet sequences")
            if last_sequence is not None:
                unreported += sequence - last_sequence - 1
            last_sequence = sequence
            rows += 1
            sent, received, applied, glove, captured = (data[f"{key}_host_s"] for key in keys)
            if not all(math.isfinite(value) for value in (sent, received, applied, glove, captured)):
                raise ValueError("Timing stamps must be finite")
            if not 0 < received <= applied <= glove:
                raise ValueError("Unity timing stamps are out of order")
            stages["receive_to_apply_ms"].append((applied - received) * 1000)
            stages["apply_to_glove_ms"].append((glove - applied) * 1000)
            if not 0 < sent <= received <= sent + 60:
                unsynchronized += 1
            else:
                stages["send_to_receive_ms"].append((received - sent) * 1000)
                stages["send_to_glove_ms"].append((glove - sent) * 1000)
                if 0 < captured <= sent:
                    stages["host_pair_to_send_ms"].append((sent - captured) * 1000)
                    stages["host_pair_to_glove_ms"].append((glove - captured) * 1000)
            for hand in HANDS:
                state = data[hand]["state"]
                error = data[hand]["target_error_m"]
                if state not in STATES or not math.isfinite(error):
                    raise ValueError("Invalid glove state or display error")
                states[hand][state] += 1
                if state in ("measured", "preview") and error >= 0:
                    errors[hand].append(error)
    if not rows and not stream_health:
        raise ValueError("No diagnostic rows in the Unity log. Use the timing-enabled player and --unity-timing.")
    names = ("host_pair_to_send_ms", "send_to_receive_ms", "receive_to_apply_ms", "apply_to_glove_ms",
             "send_to_glove_ms", "host_pair_to_glove_ms")
    return {"scope": "Local host pair delivery to Unity transform update; excludes exposure and display scan-out",
            "rows": rows, "unreported_sequences": unreported, "unsynchronized_rows": unsynchronized,
            "stream_health": stream_health,
            "stages": {name: _stats(stages[name]) for name in names},
            "hands": {hand: {"states": dict(states[hand]), "target_error_m": _stats(errors[hand])} for hand in HANDS}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        write_json_exclusive(args.output, summarize_timing(args.log))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Unity timing: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
