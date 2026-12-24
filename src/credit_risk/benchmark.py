"""Phase 3c: how much training time does parallelism save?

Run `python -m credit_risk.benchmark` on an otherwise idle machine. Serial and parallel runs
alternate, so slow drift such as CPU heating affects both equally. Every model uses one thread, so
the only difference is how many models train at once.
"""

from __future__ import annotations

import os
import platform
import time

import numpy as np
from joblib import Parallel, delayed
from sklearn.base import clone

from credit_risk.baseline import make_folds
from credit_risk.data import frame_hash, load_splits, xy
from credit_risk.models import tuned_boosters
from credit_risk.runs import save_run

N_RUNS = 3


def fit(model, X, y) -> None:
    clone(model).fit(X, y)


def timed(jobs: list, n_jobs: int) -> float:
    start = time.perf_counter()
    Parallel(n_jobs=n_jobs)(delayed(fit)(*job) for job in jobs)
    return time.perf_counter() - start


def benchmark(jobs: list, n_runs: int = N_RUNS, n_jobs: int = -1) -> dict:
    timed(jobs, n_jobs)  # warm-up, so worker start-up is not counted
    serial, parallel = [], []
    for _ in range(n_runs):
        serial.append(timed(jobs, 1))
        parallel.append(timed(jobs, n_jobs))
    saved = 1 - np.array(parallel) / np.array(serial)
    return {"serial_s": serial, "parallel_s": parallel, "time_saved": saved.tolist()}


def main() -> None:
    train = load_splits()["train"]
    X, y = xy(train)
    boosters = tuned_boosters()
    workloads = {
        "Train the 3 boosters once": [(m, X, y) for m in boosters.values()],
        "5-fold CV of LightGBM": [
            (boosters["lightgbm"], X.iloc[tr], y.iloc[tr]) for tr, _ in make_folds().split(X, y)
        ],
    }
    machine = f"{platform.machine()}, {os.cpu_count()} cores"
    print(f"{N_RUNS} alternating runs on {machine}\n")
    print("| Workload | n_jobs=1 (s) | n_jobs=-1 (s) | Time saved |\n| --- | --- | --- | --- |")
    for name, jobs in workloads.items():
        r = benchmark(jobs)
        cells = [f"{np.mean(r[k]):.1f} ± {np.std(r[k], ddof=1):.1f}" for k in ("serial_s", "parallel_s")]
        print(f"| {name} | {cells[0]} | {cells[1]} | {np.mean(r['time_saved']):.0%} |", flush=True)
        save_run("benchmark", {"workload": name, "machine": machine}, frame_hash(train), r)


if __name__ == "__main__":
    main()
