"""Generate the virtual boxing assessment from one completed recorded round."""

import argparse
from contextlib import closing
import json
from pathlib import Path
from statistics import mean
import sys

from .intercept_log import read_log
from .strike_form import analyze_strike_frames


HANDS = {"left": "左手", "right": "右手"}
BASES = {"template": "校准模板", "trajectory": "拳心轨迹", "elbow": "肘部伸展", "contact": "有效命中"}
COACHING_SOURCE = (
    "[England Boxing 教练手册 · 直拳与护架](https://www.englandboxing.org/wp-content/uploads/"
    "2026/02/EB_Boxing-Coaching-Handbook-Part-1_09_02_26.pdf#page=73)"
)


def build_report(path, *, round_number=None):
    with closing(read_log(path, allow_incomplete_tail=True)) as stream:
        header = next(stream)
        rows = list(stream)
    finished = [row for row in rows if row["status"] == "FINISHED"
                and (round_number is None or row["round"]["round"] == round_number)]
    if not finished:
        raise ValueError("找不到已结算的回合。")
    final = finished[-1]
    number = final["round"]["round"]
    config = header["config"]
    profile = config.get("intercept_form_profile") or {}
    analysis = analyze_strike_frames(
        (row for row in rows if row["round"]["round"] == number),
        max_gap_s=config.get("max_track_gap_s", .12), game_scores=True,
        template=profile.get("template"), calibrations=profile.get("calibrations"),
    )
    assessment = analysis["assessments"]
    quality = round(mean(hit["score"] for hit in assessment)) if assessment else 0
    evaluation = []
    comparable = {}
    for code, name in HANDS.items():
        hand_hits = [hit for hit in assessment if hit["hand"] == code]
        if hand_hits:
            hand_average = mean(hit["score"] for hit in hand_hits)
            evaluation.append(f"{name}击破 {len(hand_hits)} 次，动作均分 {hand_average:.1f}。")
        tracked_hits = [hit["score"] for hit in hand_hits if hit.get("score_basis") == "trajectory"]
        if len(tracked_hits) >= 2:
            comparable[code] = mean(tracked_hits)
    trackable_hits = [hit for hit in assessment if hit.get("score_basis") == "trajectory"]
    trajectory = [hit["subscores"]["fist_trajectory"] for hit in trackable_hits]
    focus = min(trackable_hits, key=lambda hit: hit["subscores"]["fist_trajectory"], default=None)
    contact_only = sum(hit.get("score_basis") == "contact" for hit in assessment)
    if trajectory:
        evaluation.append(f"{len(trajectory)} 次击中的拳心轨迹可用于比较，拳路分均值 {mean(trajectory):.1f}。")
    if contact_only:
        evaluation.append(f"{contact_only} 次采用有效命中基础分 60。基础分反映打中目标。")
    if len(comparable) == 2:
        evaluation.append(f"只比较拳心轨迹评分时，左手均分 {comparable['left']:.1f}，右手 {comparable['right']:.1f}。")
    if focus is not None:
        hand = HANDS[focus["hand"]]
        path_score = focus["subscores"]["fist_trajectory"]
        evaluation.append(f"第 {focus['target_id']} 只鸟用{hand}击中，拳路分 {path_score:.1f}，是本局拳路的优先练习项。")
    if not assessment:
        evaluation.append("本局有效击破为 0，动作分为 0。")

    first_hand = f"先练{HANDS[focus['hand']]}。" if focus is not None else ""
    practice = [
        {"heading": "直线出拳", "detail": f"{first_hand}从脸侧护架直接把拳送向目标，肩放松，手腕与前臂保持一线。想象拳头沿一条窄通道前进，肘随拳自然向前。"},
        {"heading": "击中即回", "detail": "触到目标后，出拳手沿原路回到脸侧，另一只手留在下巴侧。每次站稳回到护架，再出下一拳。"},
        {"heading": "先练稳定，再加快", "detail": "左右手各做两组，每组五次轻松空击。观察拳路是否直、收拳是否干脆、另一手是否一直护住脸侧。五次都能做到后，再逐渐加快。"},
    ]
    hits = [{"target_id": hit["target_id"], "hand": HANDS.get(hit["hand"], "—"), "score": round(hit["score"]),
             "basis": BASES.get(hit.get("score_basis"), "已记录评分")} for hit in assessment]
    return {"version": 1, "round_number": number, "action_score": quality, "round_points": final["score"],
            "synthetic": header["source"].get("evidence") == "synthetic", "evaluation": evaluation,
            "practice_intro": "" if assessment else "先选自然伸手就能碰到的目标，练好一次完整的出拳和收拳。",
            "practice": practice, "hits": hits,
            "scope": "动作分主要反映击中前的拳路和可评估的伸肘动作。收拳与护架用于练习自检。"}


def format_report(report):
    lines = ["# 拳击动作评估", "",
             f"第 {report['round_number']} 局动作分 **{report['action_score']}/100**。"
             f"关卡积分 {report['round_points']}，有效击破 {len(report['hits'])} 次。"]
    if report["synthetic"]:
        lines.extend(("", "本局使用合成动作。"))
    lines.extend(("", "## 评估", ""))
    lines.extend(f"- {line}" for line in report["evaluation"])
    lines.extend(("", "## 拳击练习建议", ""))
    if report["practice_intro"]:
        lines.extend((report["practice_intro"], ""))
    for number, item in enumerate(report["practice"], start=1):
        lines.append(f"{number}. **{item['heading']}。** {item['detail']}")
    lines.extend(("", f"直拳与回到护架的动作要点见 {COACHING_SOURCE}"))
    if report["hits"]:
        lines.extend(("", "## 逐次得分", "", "| 目标 | 手 | 动作分 | 评分依据 |",
                      "| --- | --- | ---: | --- |"))
        for hit in report["hits"]:
            lines.append(f"| {hit['target_id']} | {hit['hand']} | {hit['score']} | {hit['basis']} |")
    lines.extend(("", report["scope"], ""))
    return "\n".join(lines)


def render_report(path, *, round_number=None):
    return format_report(build_report(path, round_number=round_number))


def publish_round_report(log, number):
    try:
        report = build_report(log, round_number=number)
        for extension, content in (("json", json.dumps(report, ensure_ascii=False)), ("md", format_report(report))):
            destination = log.with_name(f"boxing-report-round-{number}.{extension}")
            temporary = destination.with_name(destination.name + ".pending")
            temporary.write_text(content, encoding="utf-8")
            temporary.replace(destination)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Boxing report: {exc}", file=sys.stderr)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--round", type=int)
    args = parser.parse_args(argv)
    report = render_report(args.recording, round_number=args.round)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
