"""Plot observed movement up to the first valid Blocker relocation."""

import numpy as np
from matplotlib.ticker import NullFormatter, NullLocator

from plot_multiview_conditions import AMBER, BLUE, GREEN, _configure


def write_displacement_figure(rows, events, output):
    """Show pooled phase shares and peak displacement per affected neighbor."""
    plt = _configure()
    fig, (ax_share, ax_peak, ax_window) = plt.subplots(1, 3, figsize=(17.5, 4.7), layout="constrained")
    phases = ("approach", "contact", "move")
    positions = np.arange(len(phases))
    for offset, field, label, color in (
        (-.25, "s", "소요 시간", "#71808c"),
        (0, "target_path_mm", "Target 이동 거리", GREEN),
        (.25, "neighbor_sum_path_mm", "주변 물체 이동 거리", BLUE),
    ):
        totals = np.array([sum(float(row[f"{phase}_{field}"]) for row in rows) for phase in phases])
        if not totals.sum():
            continue
        shares = totals / totals.sum() * 100
        bars = ax_share.bar(positions + offset, shares, width=.23, color=color, label=label, zorder=3)
        ax_share.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
    ax_share.set(xticks=positions, xticklabels=["접근", "접촉 형성", "Blocker 조작"],
                 ylim=(0, 105), yticks=[0, 25, 50, 75, 100], ylabel="전체 합계 중 단계별 비중 (%)",
                 title=f"(a) 성공 {len(rows)}개에서 최초 확보까지")
    ax_share.grid(axis="y")
    ax_share.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.12), ncols=3, fontsize=9)

    phases_at_onset = (("before", "Blocker 이동 전", BLUE, "-"),
                       ("transition", "이동 시작 전후", "#74818d", ":"),
                       ("after", "이동 시작 후", AMBER, "--"))
    upper = max((float(event["peak_to_arrival_mm"]) for event in events), default=10.0)
    upper = max(upper, 20)
    for group, label, color, linestyle in phases_at_onset:
        values = np.sort([float(event["peak_to_arrival_mm"]) for event in events if event["onset_group"] == group])
        if len(values):
            percent = np.arange(1, len(values) + 1) * 100 / len(values)
            ax_peak.step(np.r_[10, values, upper], np.r_[0, percent, 100], where="post", lw=2,
                         color=color, ls=linestyle, label=f"{label} (n={len(values)})", zorder=3)
    ticks = 10 * 2 ** np.arange(int(np.log2(upper / 10)) + 1)
    ax_peak.set(xscale="log", xticks=ticks, xticklabels=[str(value) for value in ticks], xlim=(10, upper * 1.04),
                ylim=(0, 105), yticks=[0, 25, 50, 75, 100],
                title="(b) 10 mm 이상 움직인 주변 물체의 변위",
                xlabel="최초 확보까지의 최대 XY 변위 (mm, 로그 축)", ylabel="누적 물체 비율 (%)")
    ax_peak.xaxis.set_minor_locator(NullLocator())
    ax_peak.xaxis.set_minor_formatter(NullFormatter())
    ax_peak.grid()
    if events:
        ax_peak.legend(frameon=False, loc="lower right", fontsize=9)

    fields = ("peak_first_100_ms_mm", "peak_to_arrival_mm")
    for group, offset, label, color in (("before", -.18, "Blocker 이동 전", BLUE),
                                        ("after", .18, "Blocker 이동 후", AMBER)):
        group_events = [event for event in events if event["onset_group"] == group]
        for index, field in enumerate(fields):
            values = [float(event[field]) for event in group_events if event[field] not in (None, "")]
            if values:
                median = np.median(values)
                bars = ax_window.bar(index + offset, median, width=.33, color=color, zorder=3,
                                     label=label if index == 1 else None)
                ax_window.bar_label(bars, labels=[f"{median:.1f}\n(n={len(values)})"], padding=3, fontsize=9)
    ax_window.margins(y=.33)
    ax_window.set(xticks=(0, 1),
                  xticklabels=["이동 개시 후 0.10초\n(개시 직전 위치 기준)", "최초 확보까지\n(리셋 위치 기준)"],
                  ylabel="최대 XY 변위의 중앙값 (mm)", title="(c) 관측 구간별 변위 크기")
    ax_window.grid(axis="y")
    if events:
        ax_window.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.18), ncols=2, fontsize=9)

    directory = output / "manuscript_figures"
    directory.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(directory / f"displacement_by_phase.{extension}", dpi=180)
    plt.close(fig)
