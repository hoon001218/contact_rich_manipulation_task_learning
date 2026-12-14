"""Inspect free-space partitions using only the archived initial vision masks.

Run after visualize_initial_free_space.py. No simulator or checkpoint is needed.
The input labels are 0 unknown, 1 withheld, 2 free and 3 visible surface.
"""

import argparse
import csv
from pathlib import Path
import sys

import matplotlib as mpl
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from contact_manipulation_symmetric.initial_free_space import ShelfGrid, partition_free_space


PITCH_MM = ShelfGrid().pitch * 1000
MASK_COLORS = ["#eff2f6", "#dce3eb", "#bbebe3", "#354d62"]
COLORS = ["#218677", "#4376bb", "#e7b15e", "#9075b8", "#cf776e", "#77b5cf"]


def dimensions(tile):
    return (tile.right - tile.left) * PITCH_MM, (tile.front - tile.back) * PITCH_MM


def verify(free, tiles):
    coverage = np.zeros(free.shape, dtype=int)
    for back, left, front, right in tiles:
        coverage[back:front, left:right] += 1
    np.testing.assert_array_equal(coverage, free.astype(int))
    width = free.shape[1]
    mirrored = partition_free_space(free[:, ::-1])
    if tiles != sorted((b, width - r, f, width - l) for b, l, f, r in mirrored):
        raise AssertionError("Partition changes under left/right reflection")


def figure(key, labels, tiles):
    # Display order only. Every tile is exported, including the narrow strips.
    ordered = sorted(tiles, key=lambda t: -t.cells)
    group, index = key.rsplit("_", 1)
    fig = Figure(figsize=(12, 7.5))
    fig.text(.03, .93, "빈 공간의 중복 없는 분할", size=21, weight="bold")
    scene = "초기 배치" if group == "sparse" else "물체 추가 후"
    fig.text(.97, .93, f"장면 {index}   ·   {scene}   ·   아래쪽이 선반 앞", ha="right", size=13)
    count = int(np.count_nonzero(labels == 2))
    panels = ["검출된 빈 공간", "가장 큰 직사각형 A", "남은 공간의 직사각형 B", "전체 분할"]
    for i, title in enumerate(panels):
        ax = fig.add_axes([.03 + .49 * (i % 2), .513 - .392 * (i // 2), .45, .317])
        ax.set_axis_off()
        h, w = labels.shape
        ax.imshow(labels, cmap=ListedColormap(MASK_COLORS), vmin=0, vmax=3,
                  extent=(0, w, h, 0), interpolation="nearest", origin="upper")
        ax.set_xlim(0, w)
        ax.set_ylim(h, 0)
        detail = f"{count:,}칸"
        if i == 3:
            detail = f"{len(tiles)}조각  ·  {count:,}칸"
        elif i:
            if len(tiles) < i:
                title, detail = "분할 완료", ""
            else:
                width, depth = dimensions(ordered[i - 1])
                detail = f"{width:g} × {depth:g} mm"
        ax.set_title(title, loc="left", fontsize=15, pad=10, weight="bold")
        ax.set_title(detail, loc="right", fontsize=13, pad=10)
        for j, (b, l, f, r) in enumerate(ordered if i == 3 else ordered[:i]):
            ax.add_patch(Rectangle((l, b), r-l, f-b, facecolor=COLORS[j % len(COLORS)],
                                   edgecolor="#ffffff", linewidth=.55))
            if j < 2 and r-l >= 12 and f-b >= 10:
                ax.text((l+r)/2, (b+f)/2, "AB"[j], ha="center", va="center",
                        color="white", size=16, weight="bold")
    handles = [Patch(facecolor=color, label=label) for color, label in zip(
        MASK_COLORS, ("미확인", "경계 보류", "분할 전 빈 칸", "관측 표면"), strict=True)]
    fig.legend(handles=handles, ncol=4, loc="lower center", frameon=False, fontsize=13,
               bbox_to_anchor=(.5, .007))
    return fig


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("masks", type=Path, help="masks.npz from visualize_initial_free_space.py")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.masks.parent / "partition"
    output.mkdir(exist_ok=True, parents=True)
    mpl.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["NanumBarunGothic", "Noto Sans CJK KR", "DejaVu Sans"],
                         "text.color": "#14314a", "pdf.fonttype": 42})
    stats, pieces = [], []
    with np.load(args.masks, allow_pickle=False) as archive, PdfPages(output / "partitions.pdf") as pdf:
        for key in sorted(archive.files, key=lambda s: (s.rsplit("_", 1)[1], s.startswith("dense"))):
            labels = archive[key]
            free = labels == 2
            tiles = partition_free_space(free)
            verify(free, tiles)
            thin_cells = 0
            for i, tile in enumerate(tiles):
                width, depth = dimensions(tile)
                if min(width, depth) == PITCH_MM:
                    thin_cells += tile.cells
                pieces.append(dict(scene=key, tile=i, **tile._asdict(), width_mm=width,
                                   depth_mm=depth, cells=tile.cells))
            stats.append(dict(scene=key, free_cells=int(free.sum()), rectangles=len(tiles),
                              partition_cells=sum(t.cells for t in tiles), thin_cells=thin_cells))
            fig = figure(key, labels, tiles)
            pdf.savefig(fig)
            if key == "sparse_0001":
                fig.savefig(output / "scene_0001.png", dpi=200)
            fig.clear()
    if stats:
        write_rows(output / "scenes.csv", stats)
    if pieces:
        write_rows(output / "rectangles.csv", pieces)
    print(f"Verified {len(stats)} masks, {len(pieces)} rectangles, "
          f"{sum(row['free_cells'] for row in stats)} free cells.")


if __name__ == "__main__":
    main()
