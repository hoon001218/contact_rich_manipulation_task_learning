"""Plot stage transitions and tactile comparisons from saved Scene summaries."""

import numpy as np

from plot_multiview_conditions import AMBER, BLUE, GRAY, GREEN, _configure


def _save(plt, fig, output, name):
    for extension in ("png", "pdf"):
        fig.savefig(output / f"{name}.{extension}", dpi=180)
    plt.close(fig)


def _stage_rates(ax, summary):
    labels = ["15 mm 이내 접근", "Blocker 접촉 검출", "3패드 이상\n0.10초 연속",
              "접촉 후\n20 mm 이상 이동", "접촉 후 겹침\n50% 이상 제거"]
    positions = np.arange(len(labels))
    records = [summary["stages"][field] for field in
               ("approached", "touched", "sustained_contact", "moved_20_mm_after_touch", "cleared_half_after_touch")]
    success = summary["scenes"]["success"]
    failure = summary["scenes"]["n"] - success
    for offset, counts, n, color, label in (
        (-.18, [r["success"] for r in records], success, BLUE, "성공"),
        (.18, [r["n"] - r["success"] for r in records], failure, AMBER, "실패"),
    ):
        values = np.asarray(counts) * 100 / n
        ax.bar(positions + offset, values, width=.32, color=color, zorder=3, label=f"{label} (n={n})")
        for position, value, count in zip(positions + offset, values, counts):
            ax.text(position, value + 2.5, f"{count}/{n}", ha="center", fontsize=9)
    ax.set(xticks=positions, xticklabels=labels, ylim=(0, 121), yticks=[0, 25, 50, 75, 100],
           ylabel="각 결과군의 Scene 비율 (%)", title="(a) 접근·접촉·조작 지표")
    ax.grid(axis="y")
    ax.legend(frameon=False, loc="upper right", ncols=2)


def _direction_intervals(ax, rows, field, title, xlabel):
    rng = np.random.default_rng(1)
    for index, (side, outcome, color) in enumerate(
        (("left", True, BLUE), ("left", False, AMBER), ("right", True, BLUE), ("right", False, AMBER))
    ):
        position = index + (index >= 2) * .5
        values = [r[field] for r in rows if r["first_touch_window"] == "eligible"
                  and r["near_side"] == side and r["success"] == outcome]
        jitter = rng.uniform(-.22, .22, len(values))
        ax.scatter(values, position + jitter, alpha=.28, s=11, linewidths=0, color=color)
        q1, median, q3 = np.percentile(values, [25, 50, 75])
        ax.hlines(position, q1, q3, color=color, lw=3)
        ax.scatter(median, position, color=color, edgecolors="white", s=43, zorder=5)
    ax.axvline(0, color=GRAY, ls="--", lw=1)
    ax.axhline(1.75, color=GRAY, lw=.7)
    ax.set(yticks=[0, 1, 2.5, 3.5], yticklabels=["왼쪽 가까움 · 성공", "왼쪽 가까움 · 실패",
                                                "오른쪽 가까움 · 성공", "오른쪽 가까움 · 실패"],
           ylim=(4.1, -.6), xlabel=xlabel, title=title)
    ax.grid(axis="x", alpha=.5)


def _plot_stages(plt, summary, rows, output):
    fig = plt.figure(figsize=(12, 7.1), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 1.13])
    _stage_rates(fig.add_subplot(grid[0, :]), summary)
    _direction_intervals(fig.add_subplot(grid[1, 0]), rows, "first_touch_clearance_gain_pp",
                         "(b) 첫 접촉 후 0.20초의 겹침 변화", "초기 겹침 대비 제거율의 변화 (%p)")
    _direction_intervals(fig.add_subplot(grid[1, 1]), rows, "first_touch_delta_y_mm",
                         "(c) 첫 접촉 후 0.20초의 측면 이동", "Blocker 측면 순변위 (mm) · 음수는 왼쪽")
    _save(plt, fig, output, "stage_progression")


def _rate_panel(ax, labels, counts, title, xlabel, color):
    positions = np.arange(len(labels))
    rates = [100 * row["success"] / row["n"] if row["n"] else 0 for row in counts]
    ax.bar(positions, rates, width=.66, color=color, zorder=3)
    for index, (rate, row) in enumerate(zip(rates, counts)):
        ax.text(index, rate + 2.6, f"{row['success']}/{row['n']}", ha="center", fontsize=9)
    ax.set(xticks=positions, xticklabels=labels, ylim=(0, 119), yticks=[0, 25, 50, 75, 100],
           ylabel="이후 성공률 (%)", xlabel=xlabel, title=title)
    ax.grid(axis="y")


def _plot_contact_shape(plt, summary, output):
    fig, axes = plt.subplots(1, 3, figsize=(13.3, 4.0), layout="constrained")
    first_second = summary["landmarks"]["1"]
    _rate_panel(axes[0], ["0", "1–2", "3–4", "5 이상"], list(first_second["max_pads"].values()),
                "(a) 첫 1초의 동시 접촉", "최대 동시 접촉 패드 수", BLUE)
    _rate_panel(axes[1], ["접촉 없음", "0.02–0.08", "0.10–0.18", "0.20 이상"], list(first_second["hold_frames"].values()),
                "(b) 첫 1초의 연속 접촉", "가장 긴 연속 접촉 (s)", GREEN)
    ax = axes[2]
    for offset, key, label, color in ((-.18, "round", "근사 축대칭", BLUE), (.18, "nonround", "비축대칭", AMBER)):
        for index, side in enumerate(("left", "right")):
            row = summary["round_by_near_side"][side][key]
            rate = 100 * row["success"] / row["n"] if row["n"] else 0
            ax.bar(index + offset, rate, width=.33, color=color, zorder=3, label=label if index == 0 else None)
            ax.text(index + offset, rate + 2.6, f"{row['success']}/{row['n']}", ha="center", fontsize=9)
    ax.set(xticks=[0, 1], xticklabels=["왼쪽", "오른쪽"], ylim=(0, 119), yticks=[0, 25, 50, 75, 100],
           title="(c) Blocker 형상과 가까운 경계", ylabel="Scene 성공률 (%)", xlabel="초기에 가까운 Access 경계")
    ax.legend(frameon=False, ncols=2, loc="upper center", fontsize=9)
    ax.grid(axis="y")
    _save(plt, fig, output, "contact_and_shape")


def write_stage_figures(summary, rows, output):
    plt = _configure()
    figures = output / "manuscript_figures"
    figures.mkdir(parents=True, exist_ok=True)
    _plot_stages(plt, summary, rows, figures)
    _plot_contact_shape(plt, summary, figures)
