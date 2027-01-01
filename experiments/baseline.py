"""Baselines for Protocol-Sync. Run from the repo root: python -m experiments.baseline"""
import csv
import itertools
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from core.parser import OpenAPIParser
from envs.api_fuzz_env import APIFuzzEnv
from harness.runner import HarnessRunner
from target.app import app

ENDPOINTS = [("/order/create", "POST"), ("/users/{user_id}/profile", "PUT"), ("/transfer", "POST")]
BUDGET, SEEDS, EPISODE = 1000, range(10), 10
OUT = Path("results")


def make_env(path, method):
    # Match this to the parser fixture in tests/test_phase2.py if it differs.
    parser = OpenAPIParser(json.loads(Path("target/openapi.json").read_text()))
    runner = HarnessRunner(app)
    return APIFuzzEnv(parser, runner, path, method, max_steps=EPISODE), runner

BUG = {"app.py:98": "bug1", "app.py:175": "bug3", "app.py:176": "bug3",
       "app.py:181": "bug4", "app.py:189": "bug5", "app.py:193": "bug6",
       "app.py:268": "bug7", "app.py:274": "bug8", "app.py:277": "bug8",
       "app.py:278": "bug9"}

def record(info, runner, crashes, arcs):
    if info["status_code"] == 500:
        # Fail loudly: without a signature, deduplication is not working.
        assert info["exception_type"] and info["exception_trace"], f"500 with no signature: {info}"
        trace = str(info["exception_trace"])
        crashes.add(BUG.get(trace, "framework " + trace))
    arcs |= runner.accumulated_branches


def random_run(path, method, seed):
    env, runner = make_env(path, method)
    env.action_space.seed(seed)
    env.reset(seed=seed)
    crashes, arcs, rows = set(), set(), []
    for i in range(1, BUDGET + 1):
        *_, truncated, info = env.step(env.action_space.sample())
        record(info, runner, crashes, arcs)
        rows.append((i, len(crashes), len(arcs)))
        if i % 100 == 0:
            print(f"{path} seed={seed} request={i} crashes={len(crashes)}", flush=True)
        if truncated:
            env.reset()
    return rows, crashes


def single_mutation_run(path, method):
    """Every (field, operator, value) once, each from a fresh baseline."""
    env, runner = make_env(path, method)
    crashes, arcs, n = set(), set(), 0
    for action in itertools.product(*(range(k) for k in env.action_space.nvec)):
        env.reset()
        *_, info = env.step(action)
        record(info, runner, crashes, arcs)
        n += 1
    return n, crashes, len(arcs)


def main():
    OUT.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, len(ENDPOINTS), figsize=(13, 4))
    with open(OUT / "random.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["endpoint", "seed", "request", "unique_crashes", "branches"])
        for ax, (path, method) in zip(axes, ENDPOINTS):
            curves, found = [], set()
            for seed in SEEDS:
                rows, crashes = random_run(path, method, seed)
                writer.writerows((path, seed, *r) for r in rows)
                curves.append([r[1] for r in rows])
                found |= crashes
            curves = np.array(curves)
            x = np.arange(1, BUDGET + 1)
            ax.plot(x, curves.mean(axis=0), label="random (mean)")
            ax.fill_between(x, curves.min(axis=0), curves.max(axis=0), alpha=0.2, label="min to max")
            ax.set(title=path, xlabel="requests", ylabel="unique bugs")
            ax.legend()

            n, single, branches = single_mutation_run(path, method)
            ax.axhline(len(single), ls="--", color="black", label="sweep (final)")
            ax.legend()
            print(f"\n{path}")
            print(f"  random: median final signatures = {np.median(curves[:, -1])}")
            print(f"  single mutation: {len(single)} signatures, {branches} arcs, {n} requests")
            print("  random only:", found - single)
            print("  sweep only:", single - found)
            for sig in sorted(found | single):
                print("   ", sig)
    fig.tight_layout()
    fig.savefig(OUT / "baselines.png", dpi=200)


if __name__ == "__main__":
    main()
