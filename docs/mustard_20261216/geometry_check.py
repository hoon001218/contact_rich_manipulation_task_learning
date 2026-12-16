"""Compare native PhysX hulls, in mm relative to the authored mesh bottom.

Run without arguments to use the archived hulls. To validate a new extraction
and refresh the archive, pass --cooked outputs/mustard_1216/cooked.npz.
The directional expansion is a planar support difference at a fixed height,
not contact penetration, a Euclidean surface distance or a tipping estimate.
"""
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import ConvexHull

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "independent_resets_20261215" / "mustard"
sys.path.insert(0, str(PREVIOUS))
from geometry import cast, oriented_hull, summarize, write_csv


COUNTS = (32, 24, 20, 16, 12, 8, 4)
HEIGHTS = np.arange(1384, 1914) / 10
ANGLES = np.deg2rad(np.arange(360))
AXES = np.stack([np.cos(ANGLES), np.sin(ANGLES)])


def read_hulls(cooked):
    archive = HERE / "added_hulls.npz"
    with np.load(PREVIOUS / "mesh_inputs.npz") as old, np.load(cooked or archive) as new:
        if cooked:
            np.testing.assert_array_equal(new["source"], old["source"])
            for n in (32, 8, 4):
                for i in range(n):
                    key = f"hull{n}_{i}"
                    np.testing.assert_array_equal(new[key], old[key])
            np.savez_compressed(archive, **{k: new[k] for k in new if k.startswith("hull") and k not in old})
        origin = np.array([0., 0., old["source"][:, 2].min()])
        return {n: [((old if n in (32, 8, 4) else new)[f"hull{n}_{i}"] - origin) * 1000
                    for i in range(n)] for n in COUNTS}


def cuts(vertices, heights):
    """Yield horizontal sections of a convex part from its triangle edges."""
    faces = ConvexHull(vertices).simplices
    edges = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    pairs = vertices[np.unique(np.sort(edges, axis=1), axis=0)]
    pairs = pairs[pairs[:, 0, 2] != pairs[:, 1, 2]]
    start, end = pairs[:, 0], pairs[:, 1]
    for j in np.flatnonzero((heights >= vertices[:, 2].min()) & (heights <= vertices[:, 2].max())):
        t = (heights[j] - start[:, 2]) / (end[:, 2] - start[:, 2])
        within = (0 <= t) & (t <= 1)
        yield j, (start + t[:, None] * (end - start))[within, :2]


def support(parts):
    values = np.full((len(HEIGHTS), len(ANGLES)), -np.inf)
    for v in parts:
        for j, points in cuts(v, HEIGHTS):
            values[j] = np.maximum(values[j], (points @ AXES).max(axis=0))
    assert np.isfinite(values).all()
    return values


def xy_hull(points):
    xy = np.unique(points[:, :2], axis=0)
    return xy[np.sort(ConvexHull(xy).vertices)]


def compare(models):
    # Integrate the union of the cooked convex hulls, counting overlaps once.
    spacing = .125
    y = np.arange(-40, 40, spacing) + spacing / 2 + .000003
    z = np.arange(-5, 200, spacing) + spacing / 2 + .000011
    reference = np.vstack(models[32])
    base = reference[reference[:, 2] == reference[:, 2].min()]
    ref_xy = xy_hull(reference)
    body = [v for v in models[32] if v[:, 2].min() < 138.35]
    assert len(body) == 2
    rows = []
    for n in COUNTS:
        parts = models[n]
        vertices = np.vstack(parts)
        bottom = vertices[:, 2].min()
        foot = vertices[vertices[:, 2] == bottom]
        assert vertices[:, 1].min() > y.min() and vertices[:, 1].max() < y.max()
        assert bottom > z.min() and vertices[:, 2].max() < z.max()
        ray = cast(np.vstack([oriented_hull(v) for v in parts]), y, z)
        bounds = support(parts)
        if n == 32:
            ref_ray, ref_bounds = ray, bounds
        volume = summarize(ref_ray, ray, y, z)
        delta = bounds - ref_bounds
        more = np.maximum(delta, 0.)
        i, j = np.unravel_index(more.argmax(), more.shape)
        width, depth, height = np.ptp(vertices, axis=0)
        row = dict(hulls=n, width_mm=width, depth_mm=depth, height_mm=height,
                   min_z_mm=bottom, mesh_gap_for_1mm_mm=1 - bottom,
                   bottom_vertices=len(foot), base_area_mm2=ConvexHull(foot[:, :2]).volume,
                   same_base=np.array_equal(np.unique(foot, axis=0), np.unique(base, axis=0)),
                   same_body_pieces=all(any(np.array_equal(b, v) for v in parts) for b in body),
                   same_full_xy_outline=np.array_equal(xy_hull(vertices), ref_xy),
                   iou_to_32_pct=100. if n == 32 else volume["iou_pct"], added_to_32_cm3=volume["extra_cm3"],
                   lost_from_32_cm3=volume["miss_cm3"], upper_p95_expansion_mm=np.percentile(more, 95),
                   upper_max_expansion_mm=more.max(), upper_max_recession_mm=max(0., -delta.min()),
                   upper_fraction_over_1mm_pct=np.mean(more > 1.) * 100,
                   peak_z_mm=HEIGHTS[i] if n != 32 else None, peak_direction_deg=j if n != 32 else None)
        for label, mask in (("shoulder", HEIGHTS < 157), ("neck", (HEIGHTS >= 157) & (HEIGHTS < 175)),
                            ("cap", HEIGHTS >= 175)):
            row[label + "_max_expansion_mm"] = more[mask].max()
        rows.append(row)
    return rows


def plot(models, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.path import Path as Polygon
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    ink, teal, orange, blue = "#173450", "#008075", "#D85624", "#3681C2"
    plt.rcParams.update({"font.size": 11, "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": ink, "ytick.color": ink, "axes.edgecolor": "#CBD6E1",
                         "axes.spines.top": False, "axes.spines.right": False})
    z = next(r["peak_z_mm"] for r in rows if r["hulls"] == 16)
    edges = np.linspace(-24, 24, 961)
    centers = .5 * (edges[1:] + edges[:-1])
    grid = np.stack(np.meshgrid(centers, centers), axis=-1).reshape(-1, 2)

    def section(n):
        inside = np.zeros(len(grid), dtype=bool)
        for v in models[n]:
            for _, xy in cuts(v, np.array([z])):
                assert np.max(np.abs(xy)) < edges[-1]
                inside |= Polygon(xy[ConvexHull(xy).vertices]).contains_points(grid)
        return inside.reshape(len(centers), len(centers))

    fig = plt.figure(figsize=(13.3, 5.4), facecolor="white")
    fig.text(.04, .91, "Mustard bottle   /   Collision shape sensitivity", weight="bold", size=19)
    fig.text(.04, .845, f"Sections vs. 32 hulls at {z:.1f} mm, the peak expansion height for 16 hulls", size=11)
    ref = section(32)
    colors = ListedColormap(["white", blue, orange, ink])
    for left, n in ((.06, 16), (.31, 8)):
        ax = fig.add_axes([left, .235, .214, .535])
        ax.imshow(ref.astype(int) + 2 * section(n), extent=(-24, 24, -24, 24),
                  origin="lower", cmap=colors, vmin=0, vmax=3, interpolation="nearest")
        ax.set(title=f"{n} hulls", xticks=[-20, 0, 20], yticks=[-20, 0, 20], xlabel="X (mm)")
        if n == 16:
            ax.set_ylabel("Y (mm)")
    fig.legend(handles=[Patch(color=c, label=t) for c, t in
                        [(ink, "Shared"), (orange, "Added"), (blue, "Removed")]],
               frameon=False, loc="center", bbox_to_anchor=(.28, .074), ncol=3)
    ax = fig.add_axes([.603, .235, .36, .535])
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E1E7ED")
    ax.set_title("Upper profile expansion vs. 32 hulls", pad=12)
    for i, row in enumerate(rows[1:]):
        p, m = row["upper_p95_expansion_mm"], row["upper_max_expansion_mm"]
        ax.plot([p, m], [i, i], color="#B9C9D6", lw=2)
        for x, c, dx, align in ((p, teal, -9, "right"), (m, orange, 9, "left")):
            ax.scatter(x, i, color=c, s=55, zorder=3)
            ax.annotate(f"{x:.2f}", (x, i), xytext=(dx, 0), va="center", ha=align,
                        textcoords="offset points", color=c, fontsize=10)
    ax.set(xlim=(-.8, 8.45), ylim=(5.55, -.55), yticks=np.arange(6),
           yticklabels=[f"{n} hulls" for n in COUNTS[1:]], xlabel="Outward extension (mm)")
    fig.text(.607, .077, "95th percentile", color=teal, weight="bold")
    fig.text(.757, .077, "Maximum", color=orange, weight="bold")
    fig.text(.607, .032, "138.4–191.3 mm height range   •   360 directions per slice", fontsize=10)
    fig.savefig(HERE / "geometry.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cooked", type=Path)
    hulls = read_hulls(parser.parse_args().cooked)
    metrics = compare(hulls)
    write_csv(HERE / "geometry.csv", metrics)
    plot(hulls, metrics)
