"""Render manuscript figures from the archived Scene-level evaluation."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from plot_multiview_conditions import AMBER, BLUE, DARK, GRAY, GREEN, _configure


def _save(fig, output, name):
    fig.savefig(output / f"{name}.png", dpi=240)
    fig.savefig(output / f"{name}.pdf")


def _plot_results(plt, summary, scenes, output):
    fig, (outcomes, disturbance) = plt.subplots(1, 2, figsize=(9.1, 3.6), layout="constrained")
    success = summary["success"]
    near = summary["conditions"]["clearance_at_least_90"] - success
    other = summary["scenes"] - success - near
    counts = np.array([success, near, other])
    values = counts * 100 / summary["scenes"]
    outcomes.bar([0, 1, 2], values, color=[GREEN, AMBER, GRAY], width=.65)
    outcomes.set(xticks=[0, 1, 2], xticklabels=["유효 확보", "90% 이상 개선\n미확보", "90% 미만\n미확보"],
                 ylim=(0, 75), ylabel="전체 유효 Scene 중 비율 (%)", title="(a) 8초 시행 결과")
    for x, value, count in zip(range(3), values, counts):
        outcomes.text(x, value + 2, f"{count} ({value:.1f}%)", ha="center", fontsize=9)
    success_rows = [row for row in scenes if row["status"] == "success"]
    for key, label, color in (
        ("target_end_mm", "Target 변위 (Blocker 도착 시)", GREEN),
        ("background_end_mean_mm", "주변 물체 평균 변위 (도착 시)", BLUE),
        ("background_peak_max_mm", "도착 전 개별 주변 물체 최대", AMBER),
    ):
        vals = np.sort([float(row[key]) for row in success_rows if row[key]])
        disturbance.step(vals, np.arange(1, len(vals) + 1) * 100 / len(vals), where="post", color=color,
                         linewidth=1.6, label=label)
    disturbance.set(xscale="symlog", xlim=(0, None), ylim=(0, 104), xlabel="초기 위치 대비 XY 변위 (mm)",
                    ylabel="성공 Scene 누적 비율 (%)", title=f"(b) 도착까지의 배치 변화 · n={success}")
    disturbance.legend(loc="lower right", frameon=False, fontsize=8)
    _save(fig, output, "fig01_relocation_performance")
    plt.close(fig)


def _plot_limitations(plt, summary, components, output):
    fig, (direction, hold, follow_up) = plt.subplots(1, 3, figsize=(12.4, 3.8), layout="constrained")
    by_side = {row["nearest"]: row for row in summary["by_nearest_side"]}
    totals = np.array([by_side[key]["total"] for key in ("left", "right")])
    offset = np.zeros(2)
    for case, label, color in (("left", "왼쪽 도착", BLUE), ("right", "오른쪽 도착", AMBER), ("failure", "미확보", GRAY)):
        counts = np.array([by_side[side]["exit_sides"].get(case, 0) for side in ("left", "right")])
        width = 100 * counts / totals
        direction.bar([0, 1], width, bottom=offset, width=.58, color=color, label=label)
        for x, (bottom, height, count) in enumerate(zip(offset, width, counts)):
            if height > 5:
                direction.text(x, bottom + .5 * height, str(count), ha="center", va="center",
                               color="white" if case != "failure" else DARK)
            elif count:
                direction.annotate(str(count), xy=(x + .29, bottom + .5 * height), xytext=(x + .40, bottom + 7),
                                   va="center", arrowprops=dict(arrowstyle="-", color=color))
        offset += width
    direction.set(xticks=[0, 1], xticklabels=[f"왼쪽\nn={totals[0]}", f"오른쪽\nn={totals[1]}"],
                  xlabel="Blocker에서 더 가까운 경계", ylabel="Scene 비율 (%)", ylim=(0, 104),
                  xlim=(-.5, 1.55), title="(a) 초기 경계와 실제 도착 방향")
    direction.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.24), ncols=3)

    hold_types = ("held", "lost", "censored")
    vals = [summary["hold"]["1"].get(key, 0) for key in hold_types]
    hold.bar([0, 1, 2], vals, color=[GREEN, AMBER, GRAY], width=.64)
    hold.set(xticks=[0, 1, 2], xticklabels=["유지", "위반 관측", "관측 종료"], ylim=(0, max(vals) * 1.18),
             xlabel="최초 유효 확보 후 1초", ylabel="Scene 수", title="(b) 확보 이후 조건 유지")
    for x, val in enumerate(vals):
        hold.text(x, val + 3, str(val), ha="center")

    paired = [row for row in components if row["largest_background_peak_after_1_s_mm"]]
    before = [float(row["largest_background_peak_at_arrival_mm"]) for row in paired]
    after = [float(row["largest_background_peak_after_1_s_mm"]) for row in paired]
    limit = max(after) * 1.05
    follow_up.scatter(before, after, s=11, alpha=.62, color=GREEN, linewidths=0)
    follow_up.plot([0, limit], [0, limit], color=GRAY, ls="--", lw=.9)
    follow_up.set(xlim=(0, limit), ylim=(0, limit), xlabel="도착까지 (mm)", ylabel="도착 후 1초까지 (mm)",
                  title=f"(c) 개별 주변 물체 최대 변위 · n={len(paired)}")
    _save(fig, output, "fig02_direction_and_post_arrival")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--discussion", type=Path, required=True, help="Directory containing the condition analysis.")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or args.discussion / "manuscript_figures"
    output.mkdir(parents=True, exist_ok=True)
    summary = json.loads((args.discussion / "condition_summary.json").read_text(encoding="utf-8"))
    with (args.discussion / "scene_comparisons.csv").open(newline="", encoding="utf-8") as file:
        scenes = list(csv.DictReader(file))
    with (args.discussion / "scene_metric_components.csv").open(newline="", encoding="utf-8") as file:
        components = list(csv.DictReader(file))
    plt = _configure()
    plt.rcParams["pdf.fonttype"] = 42
    _plot_results(plt, summary, scenes, output)
    _plot_limitations(plt, summary, components, output)
    print(output)


if __name__ == "__main__":
    main()
