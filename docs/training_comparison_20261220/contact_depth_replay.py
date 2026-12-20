"""CPU replay of depth-dependent Blocker rewards. Does not load any policy or simulator."""
import json

import h5py
import numpy as np

from assess_wrap import HERE, ROOT, read, save


DT = .02
WEIGHT = np.array([1.5, 1.25, 1.125, 1., 0.] + [1.25, 1., 0.] * 4)
FINGERS = (slice(1, 5), slice(5, 8), slice(8, 11), slice(11, 14), slice(14, 17))


def grouped(mask):
    """Keep the palm and the highest-weight pad per finger separately."""
    values = mask * WEIGHT
    return np.column_stack([values[:, 0], *(values[:, col].max(1) for col in FINGERS)])


def contacts(prev, now):
    overlap = prev & now
    held, new = overlap.sum(1), (now & ~prev).sum(1)
    parts = grouped(overlap)
    # Alternative eligibility: keep the weaker of two successive best pads per finger.
    roll = np.minimum(grouped(prev), grouped(now)).sum(1)
    b = parts.sum(1)
    assert np.all((b <= roll) & (b <= 1.5 * held) & (b <= 7.75))
    return held, new, b, roll, (parts[:, 1:] > 0).sum(1), parts[:, 0]


def checks():
    def active(*ids):
        return np.isin(np.arange(17), ids)[None, :]

    for prev, now, counts in (
        (active(), active(0), (0, 1, 0, 0)),
        (active(0), active(), (0, 0, 0, 0)),
        (active(6), active(5), (0, 1, 0, 1)),
        (active(5, 6), active(5, 6), (2, 0, 1.25, 1.25)),
        (active(5, 8, 0), active(5, 8, 0), (3, 0, 4, 4)),
        (active(2), active(2), (1, 0, 1.125, 1.125)),
        (active(*range(17)), active(*range(17)), (17, 0, 7.75, 7.75)),
    ):
        assert tuple(v.item() for v in contacts(prev, now)[:4]) == counts
    # Exhaust the 2^17 stable masks, including zero contact.
    masks = ((np.arange(1 << 17)[:, None] >> np.arange(17)) & 1).astype(bool)
    held, new, b, roll, _, _ = contacts(masks, masks)
    assert np.all((new == 0) & (b == roll) & (held == masks.sum(1)))


def replay():
    stage = read(ROOT / "evaluation_discussion/stage_scene_comparisons.csv")
    win = read(ROOT / "evaluation_discussion/displacement_phase_scenes.csv")
    early = read(HERE / "inner_digit_scenes.csv")
    previous = read(HERE / "wrap_scenes.csv")
    for rec in sorted({k[0] for k in stage}):
        meta = json.loads((ROOT / rec / "metadata.json").read_text())
        info = meta["telemetry"]
        assert meta["iteration"] == 88700 and meta["step_dt_s"] == DT and meta["steps_per_scene"] == 400
        assert info["tactile_pad_names"] == ["right_plam_force_sensor"] + [
            f"right_{finger}_force_sensor_{i}" for finger in ("thumb","index","middle","ring","little")
            for i in range(1, 5 if finger == "thumb" else 4)]
        cols = [info["reward_term_names"].index(k)
                for k in ("blocker_contact_hold", "clearance", "blocker_relocation")]
        with h5py.File(ROOT / rec / "telemetry.h5", "r") as f:
            origin = int(f["scene_generation"][0])
            for key, r in stage.items():
                if rec != key[0]:
                    continue
                start = (int(key[1]) - origin) * 400
                sl = slice(start, start + 400)
                assert (f["scene_generation"][sl] == int(key[1])).all() and f["tactile_blocker_valid"][sl].all()
                ep = f["episode_index"][sl]
                now = f["tactile_blocker_contact"][sl].astype(bool)
                prev = np.vstack((np.zeros_like(now[:1]), now[:-1]))
                prev[np.r_[True, ep[1:] != ep[:-1]]] = False
                held, new, b, roll, flat, palm = contacts(prev, now)
                n = held + new
                logged_h, c, rel = f["reward_contributions"][sl][:, cols].astype(float).T
                h = DT * 3 * (held + .5*new)
                mismatch = ~np.isclose(h, logged_h, atol=1.e-6)
                assert not (mismatch & ~f["done"][sl].astype(bool)).any()
                assert np.all(c >= 0) and np.all(rel >= 0) and not (c+rel)[n == 0].any()
                cuts = {}
                if key in early:
                    i = round(float(r["first_contact_s"])/DT) - 1
                    window = slice(i, i+10)
                    assert (ep[window] == ep[i]).all() and not now[:i][ep[:i] == ep[i]].any()
                    np.testing.assert_allclose([h[window].sum(), (c+rel)[window].sum()],
                                               [float(early[key][k]) for k in ("base_hold","base_progress")])
                    assert int(previous[key]["eligible"])
                    cuts["first10"] = window
                if key in win:
                    k = int(r["arrival_frame"])
                    cuts["through_arrival"] = slice(0, k+1)
                    if k >= 9 and k+10 < len(ep) and (ep[k-9:k+11] == ep[k]).all():
                        cuts["before10"] = slice(k-9, k+1)
                        cuts["after10"] = slice(k+1, k+11)
                    after = (np.arange(400)>k) & (ep == ep[k])
                    if after.any():
                        cuts["after"] = after
                else:
                    cuts["failure"] = slice(None)
                for scope, m in cuts.items():
                    out = dict(scope=scope, recording=rec, scene=key[1], seed=r["seed"], asset=r["object"],
                               logged_hold_mismatch=mismatch[m].sum(),
                               samples=len(b[m]), contact=(n[m]>0).sum(), bonus_steps=(b[m]>0).sum(),
                               roll_diff=(roll[m]>b[m]).sum(), roll_extra=(roll[m]-b[m]).sum(),
                               palm_steps=(palm[m]>0).sum(), hold=h[m].sum(), hold_add=DT*b[m].sum(),
                               hold_flat_add=DT*flat[m].sum(), hold_palm_add=DT*palm[m].sum(),
                               hold_add_zero_move=DT*b[m][(c+rel)[m] == 0].sum())
                    # Restrict progress sums to the previously screened first-touch windows.
                    # Original logs used 30/30. E reprices that same geometry as 30/42.
                    for name, original in (("clearance", c), ("reloc_D", rel), ("reloc_E", 1.4*rel)):
                        for suffix, multiplier in (("", 1.), ("_add", .5*b/np.maximum(n,1)),
                                                   ("_flat_add", .5*flat/np.maximum(n,1))):
                            out[name+suffix] = (original*multiplier)[m].sum() if scope=="first10" else ""
                    yield out


if __name__ == "__main__":
    checks()
    scenes = list(replay())
    save("contact_depth_windows.csv", scenes)
    summary = []
    for name in ("first10", "through_arrival", "failure", "before10", "after10", "after"):
        group = [s for s in scenes if s["scope"] == name]
        row = dict(scope=name, windows=len(group))
        for key in list(group[0])[5:]:
            row[key] = sum(s[key] for s in group) if group[0][key] != "" else ""
        summary.append(row)
    assert [s["windows"] for s in summary[:3]] == [180, 210, 114]
    assert summary[3]["samples"] == summary[4]["samples"]
    assert np.isclose(summary[1]["hold_add"], 269.41)
    assert np.isclose(summary[5]["hold_palm_add"], 25.56)
    save("contact_depth_summary.csv", summary)
