"""Reprice matched first-contact windows from model_88700 on CPU, without training."""
import json

import h5py
import numpy as np

from assess_wrap import HERE, ROOT, read, save


# Freeze the Dec 20 experiment so later training config edits don't affect the comparison.
WEIGHTS = np.array([1.6, 1.4, 1.3, 1.2, 1.] + [1.4, 1.2, 1.] * 4)
NAMES = ["right_plam_force_sensor"] + [
    f"right_{finger}_force_sensor_{i}"
    for finger in ("thumb", "index", "middle", "ring", "little")
    for i in range(1, 5 if finger == "thumb" else 4)
]


def replay():
    stages = read(ROOT / "evaluation_discussion/stage_scene_comparisons.csv")
    windows = read(HERE / "inner_digit_scenes.csv")
    for rec in sorted({k[0] for k in windows}):
        meta = json.loads((ROOT / rec / "metadata.json").read_text())
        assert meta["iteration"] == 88700 and meta["step_dt_s"] == .02
        assert meta["telemetry"]["tactile_pad_names"] == NAMES
        cols = [meta["telemetry"]["reward_term_names"].index(k)
                for k in ("blocker_contact_hold", "clearance", "blocker_relocation")]
        with h5py.File(ROOT / rec / "telemetry.h5", "r") as f:
            origin = int(f["scene_generation"][0])
            for key, old in windows.items():
                if key[0] != rec:
                    continue
                t = round(float(stages[key]["first_contact_s"]) / .02) - 1
                start = (int(key[1]) - origin) * meta["steps_per_scene"] + t
                sl = slice(start, start + 10)
                history = slice(start - 1, start + 10)
                assert (f["scene_generation"][history] == int(key[1])).all()
                assert (f["episode_index"][history] == f["episode_index"][start]).all()
                assert f["tactile_blocker_valid"][history].all()
                pads = f["tactile_blocker_contact"][history].astype(bool)
                assert not pads[0].any() and pads[1].any()
                prev, now = pads[:-1], pads[1:]
                held = now & prev
                n = now.sum(1)
                hold, clear, reloc = f["reward_contributions"][sl][:, cols].astype(float).T
                np.testing.assert_allclose(hold, .03 * (n + held.sum(1)), atol=1.e-6)
                assert np.isclose((clear + reloc).sum(), float(old["base_progress"]))
                assert not (clear + reloc)[n == 0].any()
                reloc *= 42 / 30  # Historical log 30/30, local E 30/42.
                progress = clear + reloc
                # The logged progress already includes n. Replace that factor once.
                denom = np.maximum(n, 1)
                weighted = (now @ WEIGHTS) / denom
                hold_units = (.5 * (now.astype(float) + held)) @ WEIGHTS
                held_extra = (held @ (WEIGHTS - 1)) / denom
                yield dict(recording=rec, scene=key[1], seed=old["seed"],
                           kept_success=int(int(old["arrived"]) and float(old["arrival_mm"]) < 10),
                           early_shift_50=int(float(old["early_mm"]) >= 50),
                           hold=hold.sum(), hold_weighted=.06 * hold_units.sum(),
                           clearance=clear.sum(), clearance_weighted=clear @ weighted,
                           relocation=reloc.sum(), relocation_weighted=reloc @ weighted,
                           progress=progress.sum(), progress_weighted=progress @ weighted,
                           progress_extra_held=progress @ held_extra,
                           progress_half_new=progress @ (hold_units / denom))


if __name__ == "__main__":
    rows = list(replay())
    assert len(rows) == 180
    save("pad_weight_windows.csv", rows)
    for group in ("all", "kept_success", "early_shift_50"):
        subset = [r for r in rows if group == "all" or r[group]]
        print(group, len(subset), {k: round(sum(r[k] for r in subset), 5) for k in list(rows[0])[5:]})
