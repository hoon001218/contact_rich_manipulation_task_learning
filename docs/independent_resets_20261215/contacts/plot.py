"""Rebuild the resource comparison from the published summary CSVs."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / name).open() as f:
        return list(csv.DictReader(f))


def plot():
    runs = {r["run"]: r for r in read("../capacity_speed.csv")}
    rows = [runs[name] for name in ("current", "offset5")] + read("speed.csv")
    labels = ["50개     20 mm     32개", "50개       5 mm     32개", "40개       5 mm     32개",
              "40개       5 mm       8개", "40개       5 mm       4개", "40개       5 mm       1개"]
    colors = ["#35485d", "#1b658d", "#1b658d", "#067d70", "#617589", "#b45328"]
    ink = "#1b334a"
    plt.rcParams.update({"font.family": "NanumGothic", "font.size": 12, "text.color": ink,
                         "xtick.color": ink, "ytick.color": ink})
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.85), sharey=True)
    for ax, title, field in zip(axes, ("리셋 포함 제어 시간 (ms)", "GPU 사용량 (MiB)"),
                                ("reset_ms", "used_mib")):
        ax.set_title(title, fontsize=14, pad=14, fontweight="bold")
        for i, (r, color) in enumerate(zip(rows, colors)):
            name = "control_reset_ms" if i < 2 and field == "reset_ms" else field
            v = float(r[name])
            if i == 3:
                ax.axhspan(i - .46, i + .46, color="#e8f6f2", lw=0)
            if field == "reset_ms":
                err = float(r[name + "_sd"])
                ax.errorbar(v, i, xerr=err, color=color, fmt="o", capsize=4, lw=2, ms=8)
                ax.text(v + err + 6, i, f"{v:.1f}", va="center", color=color, weight="bold")
            else:
                ax.barh(i, v, height=.45, color=color)
                ax.text(v + 200, i, f"{v:,.0f}", va="center", color=color, weight="bold")
        ax.set_ylim(5.55, -.55)
        ax.set_yticks(np.arange(6), labels)
        ax.tick_params(length=0, pad=8)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dae2eb", lw=.8)
        ax.spines[:].set_visible(False)
    axes[0].set_xlim(208, 378)
    axes[0].set_xticks([220, 260, 300, 340])
    axes[0].text(-.03, 1.065, "풀     오프셋    볼록체", ha="right", transform=axes[0].transAxes,
                 fontsize=12, fontweight="bold")
    axes[1].set_xlim(0, 11000)
    axes[1].set_xticks([0, 3000, 6000, 9000])
    fig.subplots_adjust(left=.23, bottom=.13, right=.99, top=.84, wspace=.07)
    fig.savefig(ROOT / "resources.png", dpi=200, bbox_inches="tight", pad_inches=.15)
    plt.close(fig)


def release():
    rows = read("release.csv")
    plt.rcParams.update({"font.family": "NanumGothic", "font.size": 12, "text.color": "#1b334a"})
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.85), sharey=True, sharex=True)
    for ax, mm in zip(axes, ["45", "60", "75"]):
        subset = [r for r in rows if r["along_mm"] == mm]
        ids = sorted({int(r["env"]) for r in subset})
        assert len(ids) == 2
        ax.set_title(f"{mm} mm", weight="bold", pad=11)
        ax.axvspan(8, 9.5, color="#edf1f5", lw=0)
        ax.text(8.75, 92, "손 펼침", color="#54667a", ha="center", size=10)
        for n,color in [("32", "#244d74"), ("8", "#d45d24")]:
            for idx,env in enumerate(ids):
                data = [(float(r["time_s"]), float(r["tilt_deg"])) for r in subset
                        if r["hulls"] == n and int(r["env"]) == env]
                x,y = zip(*data)
                ax.plot(x, y, color=color, lw=2, ls="-" if idx==0 else (0,(3,2)),
                        label=f"볼록체 {n}개" if idx==0 else None)
        ax.set_xlim(7,10.3)
        ax.set_ylim(-3,101)
        ax.set_xticks([7, 8, 9, 10])
        ax.set_yticks([0,30,60,90])
        ax.spines[:].set_visible(False)
        ax.grid(axis="y",color="#cbd6e0",lw=.6)
        ax.tick_params(length=0, pad=7)
    axes[0].set_ylabel("수직 기준 기울기 (°)")
    axes[0].legend(loc="upper left",frameon=False,fontsize=10,bbox_to_anchor=(-.03,.85))
    axes[1].set_xlabel("시간 (s)")
    fig.subplots_adjust(left=.08, bottom=.19, right=.99, top=.88,wspace=.10)
    fig.savefig(ROOT / "release.png", dpi=200, bbox_inches="tight", pad_inches=.12)
    plt.close(fig)


if __name__ == "__main__":
    plot()
    release()
