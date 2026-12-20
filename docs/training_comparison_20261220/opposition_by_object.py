"""Check the proposed contact score from the successful reset to first clearance."""
import json

import h5py
import numpy as np

from assess_wrap import ROOT, read, save


def measure():
    src = ROOT / "evaluation_discussion"
    phases = read(src / "displacement_phase_scenes.csv")
    scenes = read(src / "scene_comparisons.csv")
    assert phases.keys() == {k for k, s in scenes.items() if s["status"] == "success"}
    for rec in sorted({k[0] for k in phases}):
        meta = json.loads((ROOT / rec / "metadata.json").read_text())
        assert meta["iteration"] == 88700 and meta["step_dt_s"] == .02
        names = meta["telemetry"]["tactile_pad_names"]
        digit = np.array([n.split("_")[1] for n in names])
        tips = np.array([n.endswith("_4" if "thumb" in n else "_3") for n in names])
        assert len(set(digit)) == 6 and tips.sum() == 5
        i, j = np.where(np.triu(digit[:, None] != digit[None, :], 1))
        inside = ~(tips[i] & tips[j])
        no_thumb = (digit[i] != "thumb") & (digit[j] != "thumb")
        with h5py.File(ROOT / rec / "telemetry.h5", "r") as f:
            first = int(f["scene_generation"][0])
            for k, p in phases.items():
                if k[0] != rec:
                    continue
                s = scenes[k]
                assert int(s["endpoint_frame"]) == int(p["arrival_frame"])
                origin = (int(k[1])-first)*meta["steps_per_scene"]
                start = origin + int(p["episode_start_frame"])
                stop = origin + int(p["arrival_frame"]) + 1
                sl = slice(start, stop)
                assert f["episode_step"][start] == 1
                assert (f["episode_index"][sl] == f["episode_index"][start]).all()
                assert (f["scene_generation"][sl] == int(k[1])).all()
                assert f["tactile_blocker_valid"][sl].all()
                pads = f["tactile_blocker_contact"][sl].astype(bool)
                n = pads.sum(1)
                assert np.flatnonzero(n)[0] == int(p["contact_step"])
                forces = f["tactile_blocker_force_w"][sl].astype(float)
                assert np.isfinite(forces).all()
                u = forces / np.maximum(1e-9, np.linalg.norm(forces, axis=-1, keepdims=True))
                opposition = np.clip(-(u[:, i]*u[:, j]).sum(-1), 0, 1) * (pads[:, i] & pads[:, j])
                same_pair = np.minimum(opposition[:-1], opposition[1:])
                q = same_pair[:, inside].max(1)
                yield dict(recording=rec, seed=s['seed'], scene=k[1], blocker=s['blocker'],
                           neighbor_peak_mm=float(s['background_peak_max_mm']),
                           first_contact_to_arrival_ms=(stop-1-start-int(p["contact_step"]))*20,
                           max_pads=n.max(), inner_touched=int(pads[:, ~tips].any()),
                           thumb_touched=int(pads[:, digit == "thumb"].any()),
                           q_peak=q.max(initial=0), q_steps=int((q>0).sum()),
                           q_without_thumb=same_pair[:, inside & no_thumb].max(initial=0),
                           q_allow_two_tips=same_pair.max(initial=0),
                           any_angle_over_90=int((opposition>0).any()))


def summarize(rows):
    for label in ["all", *sorted({r["blocker"] for r in rows})]:
        group = [r for r in rows if label in ("all", r["blocker"])]
        for mm in [None, 5, 10, 20]:
            part = [r for r in group if mm is None or r["neighbor_peak_mm"] < mm]
            yield dict(blocker=label, neighbor_limit_mm=mm, successes=len(part),
                       with_q=sum(r["q_peak"] > 0 for r in part),
                       without_q=sum(r["q_peak"] == 0 for r in part),
                       without_q_at_least_200ms=sum(r["q_peak"] == 0 and r["first_contact_to_arrival_ms"] >= 200 for r in part),
                       with_q_no_thumb=sum(r["q_without_thumb"] > 0 for r in part),
                       without_any_angle_over_90=sum(not r["any_angle_over_90"] for r in part),
                       no_thumb_contact=sum(not r["thumb_touched"] for r in part),
                       tips_only=sum(not r["inner_touched"] for r in part))


if __name__ == "__main__":
    rows = list(measure())
    assert len(rows) == 210
    save("opposition_successes.csv", rows)
    save("opposition_by_object.csv", list(summarize(rows)))
