"""Read the short PPO run and the Mustard shelf check without starting Isaac Sim."""
from pathlib import Path
import csv
import re
import statistics

HERE = Path(__file__).resolve().parent
RAW = HERE.parents[2] / "outputs" / "ppo_2048_20261215"


def read_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write_rows(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def iteration_times(folder, label):
    log = (folder / "train.log").read_text()
    log_dir, = (folder/"logs/rsl_rl/contact_manipulation_symmetric").iterdir()
    env = (log_dir/"params/env.yaml").read_text()
    agent = (log_dir/"params/agent.yaml").read_text()
    assert "num_envs: 2048" in env and "dt: 0.005" in env and "decimation: 4" in env
    assert env.count("contact_offset: 0.005\n") == 16
    assert "num_steps_per_env: 36" in agent and "num_mini_batches: 4" in agent
    assert "num_learning_epochs: 8" in agent and agent.count("compile_model: true") == 2
    rows = []
    for i, part in enumerate(log.split("Learning iteration ")[1:]):
        if "Iteration time:" not in part:
            continue
        def field(name):
            return float(re.search(re.escape(name) + r":\s*([-+.\d]+)", part)[1])
        collection, update = field("Collection time"), field("Learning time")
        total = collection + update
        assert (log_dir / f"model_{i}.pt").stat().st_size > 0
        assert field("Total steps") == 2048 * 36 * (i + 1)
        assert abs(total - field("Iteration time")) < .011
        rows.append(dict(attempt=label,iteration=i, collection_s=collection, update_s=update,
                         total_s=round(total,3), transitions=2048 * 36,
                         steps_s=int(field("Steps per second")),
                         mean_episode_length=field("Mean episode length"),
                         hand_velocity=field("Episode_Termination/hand_velocity"),
                         mean_objects=field("Reset/scene_object_count"),
                         time_penalty=field("Episode_Reward/time_penalty")))
    if "Training time:" in log:
        assert len(rows) == 2
    else:
        assert "illegal memory access" in log or "CUDA error" in log
    print(rows)
    memory = read_rows(folder/"memory.csv")
    print(label,"Peak process MiB",max(int(row["process_mib"]) for row in memory))
    write_rows(HERE/f"memory_{label}.csv",memory)
    return rows


def shelf_gaps():
    rows = read_rows(RAW/"support.support.csv")
    prev = read_rows(HERE.parent/"contacts/support.csv")
    initial = {(r["env"],r["slot"]) for r in prev if r["tick"]=="1"}
    assert len(rows)==40*len(initial)
    summary = []
    for tick in range(1,41):
        data = [r for r in rows if int(r["tick"])==tick]
        assert {(r["env"],r["slot"]) for r in data} == initial
        gap = [float(r["min_gap_mm"]) for r in data if r["min_gap_mm"]]
        record = dict(tick=tick, time_ms=tick*5, bottles=len(data),
                      pairs_with_points=len(gap), overlapping=sum(x < 0 for x in gap),
                      min_gap_mm=min(gap, default=None),
                      median_gap_mm=statistics.median(gap) if gap else None,
                      median_dz_mm=statistics.median(float(r["dz_mm"]) for r in data),
                      max_xy_mm=max(float(r["xy_mm"]) for r in data))
        summary.append(record)
    print("First three ticks",summary[:3],"Last tick",summary[-1])
    print("Lowest separation (mm)",min(float(r["min_gap_mm"]) for r in rows if r["min_gap_mm"]))
    write_rows(HERE/"support_summary.csv",summary)
    write_rows(HERE/"support_samples.csv",[r for r in rows if r["tick"] in {"1","2","3","40"}])


if __name__=="__main__":
    runs = iteration_times(RAW, "first")
    runs.extend(iteration_times(RAW / "repeat", "repeat"))
    write_rows(HERE/"iterations.csv", runs)
    shelf_gaps()
