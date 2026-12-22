"""The big test: 50 random patients in 6 situations, with the two methods. Saves results.csv."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from control import run, score
from scene import Patient

PATIENTS = 50
CASES = ["exactly as planned", "too high or too low", "breathing", "hidden bump", "softer or harder skin", "everything together"]


def patient(case, seed):
    rng = np.random.default_rng(seed)
    height, breath, bump = rng.uniform(-0.010, 0.010), rng.uniform(0.004, 0.010), rng.uniform(0.005, 0.012)
    where, stiff, phase = rng.uniform(-0.06, 0.06), rng.uniform(300, 1200), rng.uniform(0, 2 * np.pi)
    all_ = case == "everything together"
    return Patient(height_error=height if all_ or case == "too high or too low" else 0,
                   breathing=breath if all_ or case == "breathing" else 0,
                   bump=bump if all_ or case == "hidden bump" else 0, bump_y=where,
                   stiffness=stiff if all_ or case == "softer or harder skin" else 600, phase=phase)


def one(job):
    case, mode, seed = job
    return case, mode, score(run(patient(case, seed), mode, seed))


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else PATIENTS
    jobs = [(c, m, 5000 + s) for c in CASES for m in ("fixed", "feel") for s in range(n)]
    with Pool() as pool:
        done = pool.map(one, jobs, chunksize=5)
    with open("results.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["situation", "method", "average error (N)", "hardest push of all (N)", "time within 1 N (%)", "time without contact (%)"])
        for c in CASES:
            for m in ("fixed", "feel"):
                s = [r for a, b, r in done if (a, b) == (c, m)]
                row = [c, m, round(np.mean([r["error"] for r in s]), 2), round(max(r["hardest"] for r in s), 1),
                       round(np.mean([r["good"] for r in s])), round(np.mean([r["lost"] for r in s]))]
                out.writerow(row)
                print(*row, sep="   ")
