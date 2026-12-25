"""CPU check of the training distance and proposed shared relocation record."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src/contact_manipulation_symmetric/tests"))
from test_mdp import task, rewards
from compare_progress import episodes, progress, ref, save


def record_rewards(q, d, n):
    """Run the training record update and both reward terms on time-major traces."""
    q, d, n = (torch.as_tensor(x, dtype=torch.float64) for x in (q, d, n))
    records = rewards.ProgressRecords(d[0])
    records.reset(torch.arange(d.shape[1]), d[0])
    state = SimpleNamespace(progress_records=records)
    env = SimpleNamespace(step_dt=.02)
    values = []
    with patch.object(rewards, "_wrap_state", return_value=state):
        for quality, distance, factor in zip(q[1:], d[1:], n):
            valid = torch.isfinite(factor)
            records.advance(quality, distance, valid, valid)
            state.wrap_factor = torch.nan_to_num(factor)
            values.append(.02 * (30 * rewards.clearance_wrap_improvement(env)
                                 + 42 * rewards.blocker_relocation_wrap_improvement(env)))
    return torch.stack(values).numpy()


def recorded_episodes():
    data = list(episodes())
    shape = (max(len(row[3]) for row in data), len(data))
    q = np.zeros((shape[0] + 1, shape[1]))
    d = np.full_like(q, np.inf)
    n = np.full(shape, np.nan)
    expected = np.zeros(shape)
    for j, (_, _, _, f, _, _, _, distance) in enumerate(data):
        k = len(f)
        q[1:k + 1, j] = f[:, 2]
        d[:k + 1, j] = distance
        n[:k, j] = f[:, 3] * f[:, 4]
        expected[:k, j] = progress(q[:k + 1, j], distance, n[:k, j])[1]
    actual = record_rewards(q, d, n)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1.e-10)
    print(f"Checked {len(data)} episodes, {np.isfinite(n).sum()} transitions, "
          f"max absolute reward error {np.abs(actual - expected).max():.3g}.")


def toy_case():
    # Both pockets are 100 mm from the starting center. Each transition is 10 mm.
    limits = [0, -80, 0, 80, 90, 100, 0, -100]
    y = np.concatenate([np.arange(a, b, 10 if b > a else -10)
                        for a, b in zip(limits, limits[1:])] + [[limits[-1]]])
    p = torch.tensor(np.stack([np.zeros_like(y), y, np.zeros_like(y)], -1), dtype=torch.float64) / 1000
    state = SimpleNamespace(progress_records=None, blocker_center=p[1:], previous_blocker_center=p[:-1],
                            wrap_factor=torch.full_like(p[1:, 0], 5.))
    rect = torch.tensor([[[-.05, -.18], [.05, -.18], [.05, -.1], [-.05, -.1]],
                         [[-.05, .1], [.05, .1], [.05, .18], [-.05, .18]]], dtype=p.dtype)
    polygons = rect.expand(len(p), -1, -1, -1)
    counts = torch.full((len(p), 2), 4)
    valid = torch.ones_like(counts, dtype=torch.bool)
    d = rewards.relocation_distance(p[:, :2], polygons, counts, valid).numpy()
    np.testing.assert_allclose(d * 1000, 100 - np.abs(y), atol=1e-9)
    state.relocation_regions = polygons[1:]
    state.relocation_vertex_counts = counts[1:]
    state.relocation_valid = valid[1:]
    with patch.object(task, "get_task_state", return_value=state), patch.object(rewards, "_wrap_state", return_value=state):
        native = rewards.blocker_relocation_wrap_improvement(SimpleNamespace(step_dt=.02)) * 42 * .02
    base, record, _ = progress(np.zeros_like(d), d, state.wrap_factor.numpy())
    np.testing.assert_allclose(native.numpy(), base, atol=1e-12)
    actual = record_rewards(np.zeros_like(d[:, None]), d[:, None], state.wrap_factor[:, None])
    np.testing.assert_allclose(actual[:, 0], record, atol=1e-12)
    cuts = np.abs(np.diff(limits)).cumsum() // 10
    rows = []
    for b, e in zip(np.r_[0, cuts[:-1]], cuts):
        rows.append(dict(start_y_mm=y[b], end_y_mm=y[e], d_end_mm=round(d[e] * 1000, 6),
                         base_mm=round(base[b:e].sum() / (.84 * 5) * 80, 6),
                         shared_mm=round(record[b:e].sum() / (.84 * 5) * 80, 6),
                         base_reward=round(base[b:e].sum(), 8), shared_reward=round(record[b:e].sum(), 8)))
    assert [r["base_mm"] for r in rows] == [80, 0, 80, 10, 10, 0, 100]
    assert [r["shared_mm"] for r in rows] == [80, 0, 0, 10, 10, 0, 0]
    save("side_switch.csv", rows)


def real_layouts():
    # For each recorded two-pocket layout, traverse each pocket center in turn.
    # These are synthetic geometric probes of the scorer, not policy trajectories.
    geos, rules = ref.catalog()
    cache = ref.LayoutGeometryCache()
    checked = 0
    for seed in range(2886, 2890):
        trace = dict(np.load(ref.TRACE / f"trace_{seed}.npz"))
        layouts = json.loads((ref.TRACE / f"layouts_{seed}.json").read_text())
        samples, starts = [], []
        for i, row in enumerate(layouts):
            layout = tuple(row[f"layout_{key}"] for key in ("near_side", "near_status", "far_status"))
            sample = ref.m.sample_sequential_scene(geos, rules, seed=int(trace["episode_seed"][i]),
                                                   layout=layout, geometry_cache=cache)
            if len(sample.reserved_regions) == 2:
                samples.append(sample)
                starts.append(trace["start"][i, :2])
        if not samples:
            continue
        polygons, counts, valid = task._independent_relocation(samples, rules, True, device="cpu", dtype=torch.float32)
        assert valid.all()
        start = torch.as_tensor(np.asarray(starts))
        a, b = polygons[:, :2].mean(dim=2).unbind(1)
        assert (((a[:,1] - start[:,1]) * (b[:,1] - start[:,1])) < 0).all()
        for first, second in ((a, b), (b, a)):
            nodes = [start, first, start, second]
            points = torch.cat([torch.lerp(x[None], y[None], torch.arange(16)[:,None,None]/16)
                                for x, y in zip(nodes, nodes[1:])] + [second[None]])
            d = rewards.relocation_distance(points.flatten(0, 1), polygons.repeat(len(points), 1, 1, 1),
                                            counts.repeat(len(points), 1), valid.repeat(len(points), 1))
            d = d.reshape(len(points), len(samples)).T.numpy()
            assert np.all(d[:, 0] > 0) and np.all(d[:, [16, -1]] == 0)
            paid = record_rewards(np.zeros_like(d.T), d.T, np.full_like(d.T[1:], 5.))
            assert np.all(paid[16:] == 0)
            for distances in d:
                base, record, _ = progress(np.zeros_like(distances), distances, np.full(len(distances)-1, 5.))
                assert base[32:].sum() > 0 and record[16:].sum() == 0
                checked += 1
    assert checked > 0
    print(f"Checked {checked // 2} layouts and {checked} direction orders.")


if __name__ == "__main__":
    toy_case()
    real_layouts()
    recorded_episodes()
