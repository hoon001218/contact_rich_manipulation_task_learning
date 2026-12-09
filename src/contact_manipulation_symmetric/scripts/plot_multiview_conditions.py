"""Render report figures from multi-view condition measurements and saved poses."""

import numpy as np

from evaluate_multiview_archive import _open_recording


BLUE = "#285c96"
GREEN = "#167067"
AMBER = "#b66526"
GRAY = "#b5bdc8"
DARK = "#213648"


def _configure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": ["NanumGothic", "DejaVu Sans"], "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False, "axes.labelcolor": DARK,
        "axes.edgecolor": "#b8c4cf", "axes.titleweight": "bold", "axes.titlecolor": DARK,
        "text.color": DARK, "grid.color": "#dee5ec", "figure.dpi": 130,
    })
    return plt


def _annotated_rates(ax, labels, counts, total, color=BLUE):
    x = np.arange(len(labels))
    values = np.asarray(counts) * 100 / total
    ax.bar(x, values, color=color, width=.63, zorder=3)
    ax.set_xticks(x, labels)
    ax.set(ylim=(0, 105), ylabel="평가 대상 Scene 중 비율 (%)")
    ax.grid(axis="y", zorder=0)
    for index, (value, n) in enumerate(zip(values, counts)):
        ax.text(index, value + 3, f"{n}", ha="center", va="bottom", fontsize=9)


def _plot_conditions(plt, summary, rows, output):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    signal, total = summary["conditions"], summary["scenes"]
    access = (25, 50, 75, 90, 95, 99, 100)
    _annotated_rates(axes[0, 0], access, [signal[f"clearance_at_least_{n}"] for n in access], total)
    axes[0, 0].set(title="Access 개선 기준", xlabel="초기 겹침 대비 최소 제거율 (%)")
    failed = [r.get("best_improvement_pct") or 0. for r in rows if r["status"] == "failure"]
    bins = np.histogram(failed, bins=[0, 5, 50, 90, 100.000001])[0]
    positions = np.arange(len(bins))
    ax = axes[0, 1]
    ax.bar(positions, bins, color=AMBER, width=.63, zorder=3)
    ax.set(xticks=positions, xticklabels=["5% 미만", "5–50%", "50–90%", "90% 이상"],
           ylim=(0, max(1, max(bins)) * 1.2), title="실패 Scene의 최대 유효 개선",
           xlabel="초기 겹침 대비 제거율", ylabel="Scene 수")
    ax.grid(axis="y", zorder=0)
    for position, count in zip(positions, bins):
        ax.annotate(str(count), (position, count), xytext=(0, 4), textcoords="offset points", ha="center")
    caps = (5, 10, 20, 30)
    _annotated_rates(axes[1, 0], [*caps, "현행"], [*(signal[f"background_peak_cap_{n}_mm"] for n in caps),
                                                summary["success"]], total, GREEN)
    axes[1, 0].set(title="주변 물체 보존 기준", xlabel="도착 전 개별 주변 물체의 최대 XY 변위 상한 (mm)")
    hold = summary["hold"]
    lengths = np.arange(len(hold))
    baseline = np.zeros(len(hold))
    for name, label, color in (("held", "유지", GREEN), ("lost", "유지 실패", AMBER), ("censored", "관측 종료", GRAY)):
        values = [group.get(name, 0) for group in hold.values()]
        axes[1, 1].bar(lengths, values, width=.62, bottom=baseline, label=label, color=color)
        for x, y, value in zip(lengths, baseline, values):
            if value:
                axes[1, 1].text(x, y + value / 2, str(value), ha="center", va="center", color="white" if name != "censored" else DARK)
        baseline += values
    axes[1, 1].set(xticks=lengths, xticklabels=list(hold), ylim=(0, summary["success"] * 1.18),
                  title="첫 도착 후 같은 에피소드의 상태", xlabel="도착 이후 시간 (s)", ylabel="Scene 수")
    axes[1, 1].legend(frameon=False, loc="upper center", ncols=3)
    fig.suptitle(f"평가 조건에 따른 재배치 결과  |  평가 가능 {total} Scene", weight="bold", fontsize=15)
    fig.savefig(output / "condition_sensitivity.png", dpi=170)
    plt.close(fig)


def _plot_geometry(plt, summary, rows, output):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), layout="constrained")
    signs = summary["by_nearest_side"]
    ref = summary["reference_to_actual_exit"]
    split = [[g["exit_sides"].get(x, 0) for x in ("left", "right", "failure")] for g in signs]
    ref_split = [[ref.get(f"{side}_to_{x}", 0) for x in ("left", "right", "failure")] for side in ("left", "right")]
    for ax, matrix, ylabel, title in (
        (axes[0, 0], split, "초기에 더 가까운 경계", "초기 경계와 도착 방향"),
        (axes[0, 1], ref_split, "참조 경로가 선택한 방향", "참조 경로와 실제 도착 방향"),
    ):
        matrix = np.asarray(matrix)
        baseline = np.zeros(2)
        for values, label, color in zip(matrix.T, ("왼쪽 도착", "오른쪽 도착", "실패"), (BLUE, AMBER, GRAY)):
            if not values.any():
                continue
            ax.barh([0, 1], values, left=baseline, height=.51, color=color, label=label)
            for i, (start, n) in enumerate(zip(baseline, values)):
                if n >= 12:
                    ax.text(start + n / 2, i, str(n), ha="center", va="center", color="white" if label != "실패" else DARK)
                elif n:
                    ax.annotate(str(n), (start + n / 2, i + .25), (start + n / 2, i + .46),
                                ha="center", arrowprops={"arrowstyle": "-", "color": color})
            baseline += values
        ax.set(yticks=[0, 1], yticklabels=["왼쪽", "오른쪽"], ylim=(1.62, -.86),
               title=title, xlabel="Scene 수", ylabel=ylabel)
        ax.legend(frameon=False, loc="upper right", fontsize=8)
    paired = [r for r in rows if "path_ratio" in r]
    for differs, color, label in ((False, BLUE, "도착 방향 동일"), (True, AMBER, "도착 방향 다름")):
        group = [r for r in paired if (r["exit_side"] != r["reference_side"]) == differs]
        axes[1, 0].scatter([r["reference_mm"] for r in group], [r["path_ratio"] for r in group], s=15,
                           alpha=.7, linewidths=0, color=color, label=f"{label}  n={len(group)}")
    axes[1, 0].axhline(1, color=GRAY, ls="--", lw=1)
    axes[1, 0].set(xscale="log", yscale="log", title="참조 길이와 실제/참조 비율",
                  xlabel="참조 길이 (mm)", ylabel="실제/참조 길이 비율")
    axes[1, 0].legend(frameon=False, fontsize=8)
    successful = [r for r in rows if r["status"] == "success"]
    for key, label, color in (("background_end_mean_mm", "도착 시 주변 평균", BLUE),
                              ("background_peak_max_mm", "도착 전 단일 물체 최대", AMBER),
                              ("target_end_mm", "도착 시 Target", GREEN)):
        ordered = np.sort([r[key] for r in successful if r[key] is not None])
        axes[1, 1].step(ordered, np.arange(1, len(ordered) + 1) / len(ordered) * 100, where="post",
                        label=label, color=color, lw=1.8)
    axes[1, 1].set(title="성공 Scene의 배치 보존 지표", xlabel="XY 변위 (mm)", ylabel="누적 비율 (%)",
                  xscale="symlog", xlim=(0, None))
    axes[1, 1].legend(frameon=False, fontsize=8)
    fig.suptitle("도착 방향, 참조 경로, 주변 배치 변화", weight="bold", fontsize=15)
    fig.savefig(output / "direction_efficiency_preservation.png", dpi=170)
    plt.close(fig)


def _plot_examples(plt, rows, recordings, archived, geometry, output):
    examples = [
        (42, 107, "성공 · 참조 길이와 유사"), (42, 130, "성공 · 먼 왼쪽 선택"),
        (1273, 4, "실패 · 접촉 후 경계 안에 잔류"), (42, 169, "실패 · 팔 과속으로 리셋"),
        (8828, 1, "실패 · 접촉해도 겹침 증가"), (8355, 19, "실패 · 주변 물체가 먼저 이탈"),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(11.5, 8.4), layout="constrained")
    fig.legend(handles=[plt.Line2D([], [], color=BLUE, label="Access 겹침 개선율"),
                        plt.Line2D([], [], color=GREEN, label="Blocker 접촉 패드"),
                        plt.Line2D([], [], color=GRAY, ls="--", label="첫 성공 또는 최고 유효 개선"),
                        plt.Line2D([], [], color=AMBER, alpha=.4, lw=5, label="주변 물체 이탈 이후")],
               loc="outside lower center", ncols=4, frameon=False)
    index = {(r["seed"], r["scene"]): r for r in rows}
    for ax, (seed, number, label) in zip(axes.flat, examples):
        record = index.get((seed, number))
        if record is None or record["endpoint_frame"] is None:
            ax.set_visible(False)
            continue
        with _open_recording(recordings / record["recording"]) as (h5, metadata, _):
            scene = next(s for s in metadata["cameras"]["scenes"] if s["scene_generation"] == number)
            first, count = scene["first_frame"], scene["frame_count"]
            end = first + record.get("relaxed_footprint_arrival_frame", record["endpoint_frame"])
            episode = int(h5["episode_index"][end])
            clip_frames = np.flatnonzero(h5["episode_index"][first:first + count] == episode) + first
            frames = slice(int(clip_frames[0]), int(clip_frames[-1] + 1))
            ids = np.flatnonzero(h5["object_active"][first])
            blocker = np.flatnonzero(h5["object_blocker"][first, ids])[0]
            target = np.flatnonzero(h5["object_target"][first, ids])[0]
            _, reset, _, _, access, _ = archived.scene(h5, scene, metadata, ids, target)
            a0 = geometry.overlap(reset[blocker:blocker + 1], access)[0]
            area = geometry.overlap(h5["object_obb_corners_w"][frames, ids[blocker]], access)
            pads = h5["tactile_blocker_contact"][frames].sum(axis=1).astype(float)
            pads[~h5["tactile_blocker_valid"][frames].all(axis=1)] = np.nan
            time = h5["episode_elapsed_s"][frames]
            selected = first + record["endpoint_frame"]
            improvement = (1 - area / a0) * 100
            ax.plot(time, improvement, color=BLUE, lw=1.7)
            ax.axhline(100, color=GRAY, lw=1, linestyle=":")
            if selected in clip_frames:
                at = selected - clip_frames[0]
                ax.axvline(time[at], color=GRAY, lw=1, ls="--")
                ax.scatter([time[at]], [improvement[at]], color=BLUE, s=20, zorder=5)
            loss = record.get("footprint_loss_frame")
            if loss is not None and first + loss in clip_frames:
                ax.axvspan(time[first + loss - clip_frames[0]], time[-1], color=AMBER, alpha=.12)
            ax.set(ylim=(min(-3, float(improvement.min()) - 5), 109), xlabel="에피소드 시간 (s)",
                   ylabel="겹침 개선율 (%)", title=f"{seed} / {number:04d}   {label}")
            twin = ax.twinx()
            twin.plot(time, pads, color=GREEN, alpha=.7, lw=1.15)
            twin.set(ylim=(0, 17), yticks=[0, 5, 10, 15], ylabel="접촉 패드 수")
            twin.tick_params(axis="y", labelcolor=GREEN)
    fig.suptitle("대표 Scene의 조작 진행과 접촉", weight="bold", fontsize=15)
    fig.savefig(output / "case_timelines.png", dpi=170)
    plt.close(fig)


def write_figures(summary, rows, recordings, archived, geometry, output):
    plt = _configure()
    _plot_conditions(plt, summary, rows, output)
    _plot_geometry(plt, summary, rows, output)
    _plot_examples(plt, rows, recordings, archived, geometry, output)
