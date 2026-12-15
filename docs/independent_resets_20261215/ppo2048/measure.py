"""Measure two native training iterations in an isolated directory."""
from pathlib import Path
import argparse
import csv
import os
import subprocess
import sys
import time

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--repeat", action="store_true", help="Keep the first run intact in the original directory.")
args = parser.parse_args()
root = Path(__file__).resolve().parents[3]
where = root / "outputs/ppo_2048_20261215"
if args.repeat:
    where /= "repeat"
where.mkdir(parents=True, exist_ok=True)
script = root / "src/contact_manipulation_symmetric/scripts/train.py"
env = dict(os.environ, PYTHONUNBUFFERED="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
for name in ("CONTACT_MANIPULATION_NUM_OBJECTS", "CONTACT_MANIPULATION_POOL_COPIES", "CONTACT_MANIPULATION_YCB_CONTACT_MM"):
    env.pop(name, None)
cmd = [sys.executable, str(script), "--headless", "--num_envs", "2048", "--seed", "42",
       "--device", "cuda:0", "--max_iterations", "2", "env.time_penalty_start_fraction=1.0"]
start = time.monotonic()
with (where/"train.log").open("x") as log, (where/"memory.csv").open("x") as raw:
    proc = subprocess.Popen(cmd, cwd=where, env=env, stdout=log, stderr=subprocess.STDOUT)
    print("Trainer PID", proc.pid, flush=True)
    writer = csv.writer(raw,lineterminator="\n")
    writer.writerow(("elapsed_s","process_mib"))
    while proc.poll() is None:
        query = subprocess.run(["nvidia-smi","--query-compute-apps=pid,used_gpu_memory",
                                "--format=csv,noheader,nounits"], stdout=subprocess.PIPE, text=True)
        for line in query.stdout.splitlines():
            pid,_,value = line.partition(",")
            if pid.strip()==str(proc.pid):
                writer.writerow((round(time.monotonic()-start,2),value.strip()))
                raw.flush()
        try:
            proc.wait(timeout=1)
        except subprocess.TimeoutExpired:
            pass
print("Total wall time", round(time.monotonic()-start,3), "return code", proc.returncode, flush=True)
sys.exit(proc.returncode)
