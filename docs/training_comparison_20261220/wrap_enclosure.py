"""Offline comparison of inner-contact and geometric enclosure on model_88700.
Run in env_isaaclab with OPENBLAS_NUM_THREADS=1. No physics or training imports.
"""
import json
import sys
from functools import lru_cache

import numpy as np
from scipy.spatial import ConvexHull
from scipy.stats import qmc

from assess_wrap import HERE, ROOT, save
from finger_wrap import collect, measure, rotate

sys.path.insert(0, str(HERE.parent / "training_comparison_20261218"))
from alignment_near import offset


def surfaces():
    """Equal-area sampling of the archived source triangles in the OBB frame.
    Authored parts can have internal faces. No cooked geometry is assumed.
    """
    u, v, w = qmc.Sobol(3, seed=42).random_base2(11).T
    weights = np.column_stack((1-np.sqrt(v), np.sqrt(v)*(1-w), np.sqrt(v)*w))
    result = {}
    with np.load(ROOT/"collider_meshes.npz", allow_pickle=False) as f:
        manifest = json.loads(f["manifest_json"].item())
        assert manifest["coordinate_frame"] == "canonical_upright_obb_center" and manifest["units"] == "m"
        for name, asset in manifest["assets"].items():
            triangles = np.concatenate([f[p["vertices_key"]][f[p["triangles_key"]]] for p in asset["parts"]])
            a, b, c = triangles.transpose(1, 0, 2)
            cum = np.linalg.norm(np.cross(b-a, c-a), axis=-1).cumsum(dtype=float)
            chosen = triangles[np.searchsorted(cum, u*cum[-1], side="right")]
            result[name] = (chosen * weights[..., None]).sum(1)
    return result


def inside(points, samples):
    planes = ConvexHull(points).equations
    return (samples @ planes[:, :3].T <= 1.e-10 - planes[:, 3]).all(1)


@lru_cache(None)
def pad_offsets(names):
    return np.stack([offset(name) for name in names])


def sustained(series):
    return np.minimum(series, np.r_[0., series[:-1]])


def pocket(points, planes):
    """How far the pad-to-tip chord enters the object's convex approximation.
    Use a conservative plane depth and discount any preexisting endpoint depth.
    This measures a virtual segment, not a penetrating finger.
    """
    proximal = points[:, [1, 5, 8, 11, 14]]
    tip = points[:, [4, 7, 10, 13, 16]]
    segment = proximal[:, :, None, :] + (tip-proximal)[:, :, None, :] * np.linspace(0.,1.,5)[:,None]
    depth = np.maximum(0, -np.max(segment.reshape(-1, 3) @ planes[:, :3].T + planes[:, 3], axis=1))
    depth = depth.reshape(len(points), 5, 5)*1000
    return depth.max(2) - depth[:, :, [0,-1]].max(2)


def closure(points, center, inv, half, links, angles, pads, gap):
    """A geometric straight-link comparison. The counterfactual is not a command."""
    # RH56E2 right URDF. Thumb joints 3 and 4, then joint 2 of the remaining digits.
    axes = np.array([[.17365, 0., -.98481]]*2 + [[0., 0., -1.]]*4)
    axis = rotate(links[..., 3:], axes / np.linalg.norm(axes, axis=1, keepdims=True))
    theta = -.5 * angles[..., None]
    unbend = np.concatenate((np.cos(theta), axis*np.sin(theta)), axis=2)
    i = np.array([1, 2, 5, 8, 11, 14])
    j = i+1
    origin = links[..., :3]
    p = points[:, j]
    virtual = origin + rotate(unbend, p - origin)
    virtual_gap = np.linalg.norm(np.maximum(abs(rotate(inv, virtual-center)) - half, 0), axis=-1)*1000
    pair = (pads[:, i] | pads[:, j]) * np.exp(-np.maximum(gap[:, i], gap[:, j])/20.)

    def score(difference):
        pair_score = pair * (-np.expm1(-np.maximum(difference, 0)/10.))
        digit = np.column_stack((pair_score[:, :2].max(1), pair_score[:, 2:]))
        return np.minimum(digit, np.vstack([np.zeros_like(digit[:1]), digit[:-1]])).mean(1)

    return score(virtual_gap-gap[:, j]), score(np.linalg.norm(virtual-p, axis=2)*1000)


def evaluate():
    surfaces_by_asset = surfaces()
    planes = {k:ConvexHull(v).equations for k,v in surfaces_by_asset.items()}
    scenes, frames = [], []
    for row, data in collect(with_geometry=True):
        pose, center, inv, half, pads, curl, peak, names, links, angles = data
        points = pose[:, :, :3] + rotate(pose[:, :, 3:], pad_offsets(tuple(names)))
        local = rotate(inv, points - center)
        gap = np.linalg.norm(np.maximum(abs(local)-half, 0), axis=-1)*1000
        digit, held, _ = measure(pads, gap)
        W = held.mean(1)
        V, bending = closure(points, center, inv, half, links, angles, pads, gap)
        assert (V <= bending+1e-5).all() and (bending <= W+1.e-9).all()
        samples = surfaces_by_asset[row["asset"]]
        assert (np.abs(samples) <= half[0]+1e-5).all()
        n = pads.sum(1)
        tips_only = ~pads[:, [0,1,2,3,5,6,8,9,11,12,14,15]].any(1) & (n>0)
        H = np.zeros(len(n))
        small, no_thumb = H.copy(), H.copy()
        for t in np.flatnonzero(n):
            enclosed = inside(local[t], samples)
            H[t] = enclosed.mean()
            small[t] = enclosed[:512].mean()
            no_thumb[t] = inside(local[t, [0, *range(5,17)]], samples).mean()
        assert np.all(no_thumb <= H)
        # Two consecutive observations of any Blocker contact for H.
        # W already requires a real inner contact on the same finger at both observations.
        hull = sustained(H)
        depth = np.zeros_like(digit)
        depth[n>0] = pocket(local[n>0], planes[row["asset"]])
        pocket_digit = digit * depth / (depth + 2.)
        turn = np.minimum(pocket_digit, np.vstack([np.zeros_like(pocket_digit[:1]), pocket_digit[:-1]])).mean(1)
        scores = dict(inner=W, hull=hull, hull512=sustained(small), hull_no_thumb=sustained(no_thumb),
                      turn=turn, blend=(W+turn)/2, closer=V, bend=bending, wrap=(W+V)/2,
                      hybrid=W * (.5 + .5 * hull / (.05 + hull)))
        common = {k:row[k] for k in ("scope","recording","scene","seed","asset","group")}
        summary = {**common, "peak_pads":int(n.max()), "peak_neighbor_mm":peak[-1]}
        for name, score in scores.items():
            assert (0 <= score).all() and (score <= 1).all()
            summary[name] = score.max()
            if name in ("inner", "hybrid", "turn", "blend", "closer", "wrap"):
                inc = np.diff(np.maximum.accumulate(score), prepend=0)
                assert np.isclose(inc.sum(), score.max())
                summary[name+"_protected"] = .30 * (inc @ np.exp2(-peak/10))
        summary["V_weight35"] = .70 * summary["closer"]
        summary["V_weight35_protected"] = (35/15) * summary["closer_protected"]
        assert 0 <= summary["V_weight35_protected"] <= summary["V_weight35"] + 1.e-9
        assert not V[tips_only].any()
        scenes.append(summary)
        if row["scope"]=="success":
            for t in np.flatnonzero(n):
                frames.append(dict(**common, step=t, n=n[t], tips_only=int(tips_only[t]),
                                   thumb=int(pads[t, 1:5].any()), mean_curl=curl[t],
                                   neighbor_mm=peak[t], hull_raw=H[t], raw_inner=digit[t].mean(),
                                   **{k:v[t] for k,v in scores.items()}))
    assert len(scenes)==397 and len(frames)==3848
    assert len({(r["scope"],r["recording"],r["scene"]) for r in scenes}) == len(scenes)
    save("wrap_enclosure_scenes.csv", scenes)
    save("wrap_enclosure_contact.csv", frames)
    narrow = [r for r in frames if r["n"] in (3, 4)]
    groups = {
        "first200": [r for r in scenes if r["scope"]=="first200"],
        "first200_close": [r for r in scenes if r["group"]=="close"],
        "first200_open": [r for r in scenes if r["group"]=="open"],
        "first200_mixed": [r for r in scenes if r["group"]=="mixed"],
        "success": [r for r in scenes if r["scope"]=="success"],
        "tips_34": [r for r in narrow if r["tips_only"]],
        "inner_34": [r for r in narrow if not r["tips_only"]],
        "inner_34_no_thumb": [r for r in narrow if not r["tips_only"] and not r["thumb"]],
        "low_curl_34": [r for r in narrow if r["mean_curl"]<.2],
        "low_curl_all": [r for r in frames if r["mean_curl"]<.2],
    }
    table = []
    for group, rows in groups.items():
        unit = "scene" if "V_weight35" in rows[0] else "contact_sample"
        for key in ("inner", "hull", "hull_no_thumb", "hybrid", "turn", "blend", "bend",
                    "closer", "wrap", "inner_protected", "V_weight35", "V_weight35_protected"):
            if key not in rows[0]:
                continue
            values = np.array([r[key] for r in rows])
            clean = np.array([r["peak_neighbor_mm"]<10 for r in rows]) if unit=="scene" else None
            table.append(dict(group=group, unit=unit, metric=key, count=len(rows),
                              scenes=len({(r["recording"],r["scene"]) for r in rows}),
                              positive=np.count_nonzero(values), mean=values.mean(), median=np.median(values),
                              maximum=values.max(), below_10mm_count=clean.sum() if clean is not None else "",
                              below_10mm_share=values[clean].sum()/values.sum()
                              if clean is not None and values.sum()>0 else ""))
    save("wrap_enclosure_summary.csv", table)


if __name__=="__main__":
    evaluate()
