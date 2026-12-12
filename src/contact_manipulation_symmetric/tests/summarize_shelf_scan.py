"""Summarize seed-42 noncontact resets. No simulator or training imports.

The 450 old scenes contribute only their first 200 ms after a full reset.
New files use the same window. Each scene × environment counts once, even if
many objects fell together. Snapshot the files present at start and re-run to
include later scenes. For a separate intervention use --scan DIR --skip-warmup.

Vertical is a drop >30 mm with <=1 mm XY motion through threshold crossing.
Free fall additionally matches the gravity-only trajectory to 0.1 mm through
80 ms. Repeats are conditioned on an initial anomaly, never added as exposure.
Previous-scene counts compare consecutive files in the same archive by
environment ID and physical slot, not by object role. A restart of the
simulator between files can interrupt actual physical continuity.
Same-bucket controls are other clones with the same active slot and friction
bucket at the same generation. Their world origins and prior physics differ.
The one-sided Fisher comparison uses distinct environment IDs with at least one
vertical event. Interpret only the extension as a check of the pilot pattern,
conditional on IDs being exchangeable. A fixed grid confounds IDs and origins.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from math import comb
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parents[3] / "outputs/contact_manipulation_symmetric"
STEPS = np.arange(21)
GRAVITY_MM = 0.4905 * STEPS * (STEPS + 1)  # dt=.01 s, v updated before x
PILOT_IDS = {0, 16, 144}
ENV_METRICS = ("over10", "over30", "vertical", "freefall", "under1040", "policy_under1040",
               "shelf_shift_over10", "shelf_drop_over30", "vertical_with_shelf_stable")
KINDS = ("new_only", "retained_only", "both", "none", "unknown")


def stage(scene):
    return "warmup" if scene < 450 else "ramp" if scene < 1350 else "dense"


def cohorts(scene):
    return (stage(scene), "all") if scene < 450 else (stage(scene), "extension", "all")


def require(ok, context):
    if not ok:
        raise ValueError(context)


def old_scenes(root, n):
    """Warm-up rows with movement traces only for envs meeting either detector."""
    records = defaultdict(list)
    with (root / "scenes.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if row["phase"] == "full":
                records[int(row["generation"])].append(row)
    require(set(records) == set(range(450)), "Expected generations 0 through 449")
    prev = set()
    for gen, rows in sorted(records.items()):
        rows.sort(key=lambda r: r["role"], reverse=True)
        require([r["role"] for r in rows] == ["target", "blocker"] and all(int(r["n"]) == n for r in rows),
                f"Invalid warm-up rows at {gen}")
        slots = np.array([int(r["slot"]) for r in rows])
        new = [int(s) not in prev for s in slots] if gen else [None, None]
        prev = set(slots)
        trace = dict(bad_env=np.empty(0, dtype=int))
        if any(int(r["descent_over_10mm"]) or int(r["under_1040mm"]) for r in rows):
            with np.load(root / f"trace_{gen:04d}_full.npz") as f:
                require(np.array_equal(slots, f["slots"]), f"Wrong archived role order in {gen}")
                trace = dict(bad_env=f["env"], expected=f["expected"], xyz=f["xyz"])
        yield dict(generation=gen, slots=slots, new=new, assets=[r["asset"] for r in rows],
                   roles=[r["role"] for r in rows], old=rows,
                   pose_error=max(float(r["initial_error_mm"]) for r in rows) / 1000, **trace)


def inputs(args):
    manifest = args.scan / "manifest.json"
    if manifest.is_file():
        meta = json.loads(manifest.read_text())
        require(meta["envs"] == args.envs and meta["dt"] == .01 and meta["steps"] == 20
                and meta["period"] == 400 and meta["rollout"] == 36, f"Check scan parameters in {manifest}")
        if not args.skip_warmup:
            require(meta["seed"] == 42, "Changing seed requires a separate report with --skip-warmup")
    files = sorted((args.scan / "scenes").glob("*.npz"))
    files = [p for p in files if p.stem.isdecimal() and args.start <= int(p.stem) < args.stop]
    if not args.skip_warmup:
        require(all(int(p.stem) >= 450 for p in files), "Overlap with warm-up. Use --skip-warmup")
        yield from old_scenes(args.warmup, args.envs)
    for path in files:
        with np.load(path, allow_pickle=False) as f:
            gen = int(f["generation"])
            require(gen == int(path.stem), f"Filename and generation disagree in {path}")
            data = {k: f[k] for k in ("slots", "assets", "roles", "new", "pose_error", "bad_env",
                                       "min_z", "max_drop", "peak_xy", "shelf_drop", "shelf_shift",
                                       "friction", "buckets", "layout_difficulty")}
            if data["bad_env"].size:
                data.update({k: f[k] for k in ("origin", "xyz", "shelf", "expected",
                                                "repeat_xyz", "repeat_shelf", "shelf_expected")})
            yield dict(generation=gen, scan_start=int(f["scan_start"]) if "scan_start" in f else 450, **data)


class Tables:
    """Write potentially large event tables while processing one file at a time."""

    def __init__(self, root):
        self.root, self.sinks = root, {}

    def put(self, name, row):
        if name not in self.sinks:
            f = (self.root / f"{name}.csv").open("w", newline="")
            writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
            writer.writeheader()
            self.sinks[name] = (f, writer)
        self.sinks[name][1].writerow(row)

    def close(self):
        for f, _ in self.sinks.values():
            f.close()


def first(mask):
    steps = np.flatnonzero(mask)
    return int(steps[0] * 10) if len(steps) else None


def shelf_local_z(world, shelf):
    """World link positions expressed on the shelf's current +Z axis (xyzw)."""
    q = shelf[:, 3:7].astype(float)
    x, y, z, w = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    normal = np.column_stack((2*(x*z+w*y), 2*(y*z-w*x), 1-2*(x*x+y*y)))
    return ((world - shelf[:, :3]) * normal).sum(-1)


def profile(xyz, expected):
    dz = expected[None, :, 2] - xyz[..., 2]
    xy = np.linalg.norm(xyz[..., :2] - expected[None, :, :2], axis=-1) * 1000
    below = xyz[..., 2] < 1.04
    over = dz > .030
    stop = np.where(over.any(0), over.argmax(0), 20)
    lateral = np.where(STEPS[:, None] <= stop, xy, 0.).max(0)
    vertical = over.any(0) & (lateral <= 1.)
    residual = np.abs(dz[:9] * 1000 - GRAVITY_MM[:9, None]).max(0)
    masks = dict(over10=dz.max(0) > .010, over30=over.any(0), vertical=vertical,
                 freefall=vertical & (residual <= .1),
                 under1040=below.any(0), policy_under1040=below[::2].any(0))
    return masks, dz, xy, lateral, residual, below


def kind(fell, new, retained):
    """Classify the falling slots by the *original* scene transition."""
    if not fell.any():
        return "none"
    if np.any(fell & ~(new | retained)):
        return "unknown"
    if np.any(fell & new):
        return "both" if np.any(fell & retained) else "new_only"
    return "retained_only"


def check_scene(data, n, tables, friction, matched, previous):
    """Full reset only. Compare the first 80 ms against a contact-free trajectory."""
    gen = data["generation"]
    slots = data["slots"]
    k = len(slots)
    old = "old" in data
    ids = data["bad_env"].astype(int)
    require(len(set(slots)) == k and k == len(data["roles"]) == len(data["assets"]) == len(data["new"]),
            f"{gen} — slot metadata mismatch")
    require(len(set(ids)) == len(ids) and np.all((ids >= 0) & (ids < n)), f"{gen} — invalid env IDs")
    if len(ids):
        require(data["xyz"].shape == (21, len(ids), k, 3) and data["expected"].shape == (len(ids), k, 3),
                f"{gen} — trace shape mismatch")
    if old:
        rows = data["old"]
        peak_drop = max(float(r["max_descent_mm"]) for r in rows)
        counts = [np.array([int(r[key]) for r in rows])
                  for key in ("descent_over_10mm", "descent_over_30mm", "under_1040mm")]
        shelf_shift = shelf_drop = None
    else:
        dz, height = data["max_drop"], data["min_z"]
        shelf_shift, shelf_drop = data["shelf_shift"], data["shelf_drop"]
        require(dz.shape == height.shape == data["peak_xy"].shape == (n, k)
                and shelf_shift.shape == shelf_drop.shape == (n,), f"{gen} — statistics shape mismatch")
        require(all(np.isfinite(arr).all() for arr in (dz, height, data["peak_xy"], shelf_shift, shelf_drop)),
                f"{gen} — nonfinite observations")
        above10, above30, below = dz > .010, dz > .030, height < 1.04
        counts = [a.sum(0) for a in (above10, above30, below)]
        need = (above10 | below).any(1) | (shelf_shift > .010) | (shelf_drop > .010)
        require(np.isin(np.flatnonzero(need), ids).all(), f"{gen} — missing event traces")
        peak_drop = float(dz.max()) * 1000
    base = dict(scene=gen, iteration=gen*400//36, stage=stage(gen), active_objects=k,
                scan_start=data.get("scan_start", 0))
    per_env = {name: np.zeros(n, dtype=bool) for name in ENV_METRICS}
    if not old:
        per_env["shelf_shift_over10"] = shelf_shift > .010
        per_env["shelf_drop_over30"] = shelf_drop > .030
    per_slot = {name: np.zeros(k, dtype=int) for name in ENV_METRICS[:6]}
    repeat_by_slot = np.zeros(k, dtype=int)
    new = np.array([value is not None and bool(value) for value in data["new"]])
    retained = np.array([value is not None and not value for value in data["new"]])
    mixed = bool(new.any() and retained.any())
    # Keep only affected environment-slot pairs. On the next scene a pair
    # counts as exposed to recurrence only if that slot remains in the scene.
    active = set(slots)
    previous_falls = {i: s & active for i, s in previous[0].items()}
    previous_repeats = {i: s & active for i, s in previous[1].items()}
    current, repeats = {}, {}
    metrics = dict(scenes=1, env_trials=n, object_trials=n*k, shelf_observed_trials=0 if old else n,
                   flagged_trials=len(ids), mixed_exposures=n if mixed else 0,
                   new_exposures=int(new.sum())*n, retained_exposures=int(retained.sum())*n,
                   new_vertical_objects=0, retained_vertical_objects=0, multiple_vertical_objects_trials=0,
                   exact_new_vertical_trials=0, any_retained_vertical_trials=0, paired_vertical_trials=0,
                   paired_vertical_objects=0, repeat_any_vertical_trials=0, repeat_same_vertical_objects=0,
                   repeat_other_vertical_objects=0, repeat_exact_vertical_trials=0,
                   repeat_with_same_slot_trials=0, repeat_only_fall_trials=0,
                   previous_fall_env_trials=len(previous_falls), consecutive_fall_env_trials=0,
                   previous_fall_retained_exposures=sum(map(len, previous_falls.values())),
                   consecutive_same_slot_objects=0, consecutive_same_slot_trials=0,
                   previous_repeat_retained_exposures=sum(map(len, previous_repeats.values())),
                   consecutive_after_repeat_objects=0)
    for label in KINDS:
        metrics[f"flagged_{label}_trials"] = 0
        metrics[f"mixed_flagged_{label}_trials"] = 0
    if not old:
        # 0.25 to 0.40, in 0.025-wide intervals, indexed by actual coefficient.
        coeff = data["friction"][data["buckets"]]
        require(coeff.shape == (n, k) and np.isfinite(coeff).all(), f"{gen} — bad friction")
        bins = np.clip(np.floor((coeff.astype(float)-.25)*40).astype(int), 0, 5)
        friction[:, 0] += np.bincount(bins.ravel(), minlength=6)
    for b, env in enumerate(ids):
        xyz, exp = data["xyz"][:, b], data["expected"][b]
        masks, dz, xy, lateral, residual, below = profile(xyz, exp)
        for key, flag in masks.items():
            per_env[key][env] = flag.any()
            per_slot[key] += flag
        fell = masks["vertical"]
        prior = previous_falls.get(env, set())
        prior_repeat = previous_repeats.get(env, set())
        dropped = set(slots[fell])
        if dropped:
            current[env] = dropped
            metrics["consecutive_fall_env_trials"] += int(env in previous_falls)
            metrics["consecutive_same_slot_trials"] += int(bool(dropped & prior))
            metrics["consecutive_same_slot_objects"] += len(dropped & prior)
            metrics["consecutive_after_repeat_objects"] += len(dropped & prior_repeat)
        label = kind(fell, new, retained)
        metrics[f"flagged_{label}_trials"] += 1
        metrics[f"mixed_flagged_{label}_trials"] += int(mixed)
        new_count = int((fell & new).sum())
        retained_count = int((fell & retained).sum())
        exact = bool(fell.any() and np.array_equal(fell, new))
        metrics["new_vertical_objects"] += new_count
        metrics["retained_vertical_objects"] += retained_count
        metrics["multiple_vertical_objects_trials"] += int(fell.sum() > 1)
        metrics["exact_new_vertical_trials"] += int(exact)
        metrics["any_retained_vertical_trials"] += int(retained_count > 0)
        repeat_label = "unobserved"
        repeat_error = None
        assets = np.asarray(data["assets"])
        same_asset = np.isin(assets, assets[retained & ~fell])
        if not old:
            shelf = data["shelf"][:, b]
            per_env["vertical_with_shelf_stable"][env] = fell.any() and shelf_shift[env] <= .001
            repeat, repeat_dz, *_ = profile(data["repeat_xyz"][:, b], exp)
            repeat_error = np.linalg.norm(data["repeat_xyz"][0, b] - exp, axis=1).max() * 1000
            repeat_shift = np.linalg.norm(data["repeat_shelf"][:, b, :3]-data["shelf_expected"][b, :3], axis=1).max()
            again = repeat["vertical"]
            if again.any():
                repeats[env] = set(slots[again])
            repeat_by_slot += fell & again
            repeat_label = kind(again, new, retained)
            metrics["repeat_only_fall_trials"] += int(again.any() and not fell.any())
            if fell.any():
                metrics["paired_vertical_trials"] += 1
                metrics["paired_vertical_objects"] += int(fell.sum())
                metrics["repeat_any_vertical_trials"] += int(again.any())
                metrics["repeat_same_vertical_objects"] += int((fell & again).sum())
                metrics["repeat_with_same_slot_trials"] += int((fell & again).any())
                metrics["repeat_other_vertical_objects"] += int((~fell & again).sum())
                metrics["repeat_exact_vertical_trials"] += int(np.array_equal(fell, again))
            friction[:, 1] += np.bincount(bins[env, fell], minlength=6)
        for cohort in cohorts(gen):
            matched[cohort, mixed, label, repeat_label] += 1
        summary = dict(**base, env=int(env), mod16=int(env % 16),
                       origin_x_m=None if old else float(data["origin"][b, 0]),
                       origin_y_m=None if old else float(data["origin"][b, 1]),
                       shelf_shift_mm=None if old else float(shelf_shift[env])*1000,
                       shelf_drop_mm=None if old else float(shelf_drop[env])*1000,
                       shelf_descent_at_80ms_mm=None if old else float(shelf[0, 2]-shelf[8, 2])*1000)
        tables.put("trials", dict(**summary, **{key: int(flag.sum()) for key, flag in masks.items()},
                                 mixed_slots=mixed, initial_kind=label, repeat_kind=repeat_label,
                                 new_slots=int(new.sum()), newly_active_vertical=new_count,
                                 retained_vertical=retained_count, exact_new_vertical=int(exact),
                                 new_fall_with_stable_retained_same_asset=int((new & fell & same_asset).sum()),
                                 previous_fall_env=int(env in previous_falls),
                                 consecutive_same_slot_objects=len(dropped & prior),
                                 consecutive_after_repeat_objects=None if old else len(dropped & prior_repeat),
                                 first_drop30_ms=first((dz > .030).any(1)),
                                 first_policy_below_ms=first(below.any(1) & (STEPS % 2 == 0)),
                                 repeat_vertical=None if old else int(again.sum()),
                                 repeat_matched=None if old else int((again & fell).sum()),
                                 repeat_initial_error_mm=repeat_error,
                                 repeat_shelf_shift_mm=None if old else 1000 * repeat_shift))
        # Also keep unfailing slots in flagged environments for within-trial comparisons.
        for j in range(k):
            local_z = None if old else shelf_local_z(xyz[:, j], shelf)
            controls, worst = None, None
            if not old and fell[j]:
                peers = data["buckets"][:, j] == data["buckets"][env, j]
                peers[env] = False
                controls = int(peers.sum())
                if controls:
                    worst = float(data["max_drop"][peers, j].max()) * 1000
            tables.put("objects", dict(**summary, slot=int(slots[j]), role=data["roles"][j], asset=data["assets"][j],
                      newly_active=data["new"][j], **{name: int(mask[j]) for name, mask in masks.items()},
                      previous_same_slot_vertical=int(slots[j] in prior),
                      previous_repeat_same_slot_vertical=None if old else int(slots[j] in prior_repeat),
                      static_friction=None if old else coeff[env, j],
                      other_envs_same_bucket=controls, same_bucket_max_drop_mm=worst,
                      max_drop_mm=float(dz[:, j].max())*1000, min_z_m=float(xyz[:, j, 2].min()),
                      horizontal_until_30_mm=float(lateral[j]), peak_xy_mm=float(xy[:, j].max()),
                      first_drop30_ms=first(dz[:, j] > .030), first_below_ms=first(below[:, j]),
                      first_policy_below_ms=first(below[:, j] & (STEPS % 2 == 0)),
                      drop_at_80ms_mm=float(dz[8, j])*1000, drop_at_200ms_mm=float(dz[-1, j])*1000,
                      max_gravity_residual_0_80ms_mm=float(residual[j]),
                      shelf_relative_drop_at_80ms_mm=None if old else (local_z[0] - local_z[8])*1000,
                      repeat_vertical=None if old else int(again[j]),
                      repeat_drop_mm=None if old else float(repeat_dz[:, j].max())*1000))
    for name, reference in zip(("over10", "over30", "under1040"), counts):
        require(np.array_equal(per_slot[name], reference), f"{gen} — {name} event count disagrees with summary")
    for key, flags in per_env.items():
        metrics[key + "_scenes"] = int(flags.any())
        metrics[key + "_trials"] = int(flags.sum())
    for key, counts_by_slot in per_slot.items():
        metrics[key + "_objects"] = int(counts_by_slot.sum())
    # Keep the denominator restricted to objects observed falling in the
    # initial run, then paired with a second reset of exactly that same slot.
    paired = np.zeros(k, dtype=int) if old else per_slot["vertical"]
    per_slot["paired_vertical"] = paired
    per_slot["repeat_same_vertical"] = repeat_by_slot
    tables.put("scenes", dict(**base, layout_difficulty=int(data.get("layout_difficulty", 0)),
                max_initial_error_mm=float(data["pose_error"])*1000,
                max_drop_mm=peak_drop, max_shelf_shift_mm=None if old else float(shelf_shift.max())*1000,
                **metrics))
    return metrics, per_env, per_slot, (current, repeats)


def fisher_id_tail(total, eligible, affected, hit):
    """P(X >= hit) conditional on which IDs ever failed being exchangeable."""
    if not affected or not eligible or eligible == total:
        return None
    return sum(comb(eligible, i)*comb(total-eligible, affected-i)
               for i in range(hit, min(affected, eligible)+1)) / comb(total, affected)


def rate(num, denom):
    return num * 1e6 / denom if denom else None


def summarize(args):
    out = args.output or args.scan / "summary"
    out.mkdir(parents=True, exist_ok=True)
    tables = Tables(out)
    n = args.envs
    metrics = defaultdict(Counter)
    hits = defaultdict(lambda: {k: np.zeros(n, dtype=np.int64) for k in ENV_METRICS})
    objects = defaultdict(Counter)
    covered = defaultdict(list)
    friction = np.zeros((6, 2), dtype=np.int64)
    matched = Counter()
    prev = set()
    last = -1
    previous = ({}, {})
    try:
        for data in inputs(args):
            gen = data["generation"]
            require(gen > last, f"Duplicate or out of order generation {gen}")
            if last >= 0 and last == gen-1:
                require(np.array_equal(data["new"], [i not in prev for i in data["slots"]]),
                        f"{gen} — activation flags differ from previous scene")
            if last != gen-1 or gen == data.get("scan_start", 0):
                # A resumed scan replays the previous mask but starts a new physics session.
                previous = ({}, {})
            last, prev = gen, set(data["slots"])
            row, per_env, per_slot, previous = check_scene(data, n, tables, friction, matched, previous)
            for cohort in cohorts(gen):
                covered[cohort].append(gen)
                metrics[cohort].update(row)
                for name, flags in per_env.items():
                    hits[cohort][name] += flags
            for j, slot in enumerate(data["slots"]):
                label = "unknown" if data["new"][j] is None else ("new" if data["new"][j] else "retained")
                group = dict(activation=label, slot=int(slot), asset=data["assets"][j], role=data["roles"][j])
                tally = {"object_trials": n, **{key: int(value[j]) for key, value in per_slot.items()}}
                for key, category in group.items():
                    objects[stage(gen), key, category].update(tally)
        require(last >= 0, "No complete scenes found")
        env_ids = np.arange(n)
        for (cohort, mixed, initial_kind, repeat_kind), count in sorted(matched.items()):
            tables.put("matched", dict(cohort=cohort, mixed_slots=mixed, initial_kind=initial_kind,
                                        repeat_kind=repeat_kind, trials=count))
        for index, (exposed, affected) in enumerate(friction):
            tables.put("friction", dict(lower=(10+index)/40, upper=(11+index)/40, object_trials=exposed,
                       vertical_objects=affected, vertical_per_million=rate(affected, exposed)))
        for (phase, key, category), tally in objects.items():
            tables.put("by_object", dict(stage=phase, feature=key, category=category, **tally,
                       vertical_per_million_objects=rate(tally["vertical"], tally["object_trials"])))
        for cohort, m in metrics.items():
            ids = covered[cohort]
            gaps = ids[-1] - ids[0] + 1 - len(ids)
            h = hits[cohort]
            vertical = h["vertical"]
            totals = dict(cohort=cohort, first=ids[0], last=ids[-1], missing_between=gaps, **m,
                          affected_env_ids=int(np.count_nonzero(vertical)),
                          vertical_per_million_env_trials=rate(m["vertical_trials"], m["env_trials"]),
                          vertical_per_million_objects=rate(m["vertical_objects"], m["object_trials"]))
            tables.put("summary", totals)
            for i in range(n):
                tables.put("by_env", dict(cohort=cohort, env=i, mod16=i%16, exposures=len(ids),
                           **{k: int(f[i]) for k, f in h.items()}))
            for mod in range(16):
                mask = env_ids % 16 == mod
                denom = int(mask.sum()) * len(ids)
                tables.put("by_mod16", dict(cohort=cohort, mod16=mod, exposures=denom,
                           affected_ids=int(np.count_nonzero(vertical[mask])),
                           **{k: int(f[mask].sum()) for k, f in h.items()},
                           vertical_per_million=rate(vertical[mask].sum(), denom)))
            for exclude in (False, True):
                mask = ~np.isin(env_ids, list(PILOT_IDS)) if exclude else np.ones(n, dtype=bool)
                zero = mask & (env_ids % 16 == 0)
                other = mask & ~zero
                pos = int(np.count_nonzero(vertical[zero]))
                neg = int(np.count_nonzero(vertical[other]))
                tables.put("mod16_test", dict(cohort=cohort, exclude_pilot_ids=exclude,
                    mod0_ids=int(zero.sum()), other_ids=int(other.sum()), affected_mod0_ids=pos, affected_other_ids=neg,
                    mod0_exposures=int(zero.sum())*len(ids), other_exposures=int(other.sum())*len(ids),
                    mod0_trials=int(vertical[zero].sum()), other_trials=int(vertical[other].sum()),
                    one_sided_fisher_p=fisher_id_tail(int(mask.sum()), int(zero.sum()), pos+neg, pos)))
            top = [(int(i), int(vertical[i])) for i in np.argsort(-vertical, kind="stable")[:10] if vertical[i]]
            print(f"{cohort}: {len(ids)} scenes ({gaps} gaps), {m['vertical_scenes']} affected, "
                  f"{m['vertical_trials']}/{m['env_trials']} env trials, {m['vertical_objects']}/{m['object_trials']} "
                  f"objects, {m['freefall_objects']} free falls, "
                  f"{m['shelf_shift_over10_trials']}/{m['shelf_observed_trials']} shelf shifts, "
                  f"{int(vertical[env_ids%16 != 0].sum())} trials outside mod16=0. Top IDs {top}")
    finally:
        tables.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--warmup", type=Path, default=BASE / "warmup_drop_seed42")
    p.add_argument("--scan", type=Path, default=BASE / "drop_scan_seed42")
    p.add_argument("--output", type=Path)
    p.add_argument("--skip-warmup", action="store_true")
    p.add_argument("--start", type=int, default=0, help="First generation from --scan to include")
    p.add_argument("--stop", type=int, default=1500, help="First generation from --scan to exclude")
    p.add_argument("--envs", type=int, default=1024)
    summarize(p.parse_args())
