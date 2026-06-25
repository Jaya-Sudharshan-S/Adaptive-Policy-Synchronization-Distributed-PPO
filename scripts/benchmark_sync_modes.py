#!/usr/bin/env python3
"""Compare sync strategies and export benchmark results."""

from __future__ import annotations

import argparse
import copy
import csv
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np
import ray

from common.config import Config, load_config
from transport.ray_backend import (
    create_learner,
    create_workers,
    init_ray,
    launch_workers,
    shutdown_ray,
)


def run_experiment(
    base_config: Config,
    sync_mode: str,
    kl_threshold: float | None = None,
    periodic_interval: int | None = None,
) -> dict:
    config = copy.deepcopy(base_config)
    config.sync_mode = sync_mode
    config.total_timesteps = config.benchmark_timesteps
    if kl_threshold is not None:
        config.kl_threshold = kl_threshold
    if periodic_interval is not None:
        config.periodic_interval = periodic_interval

    run_name = f"bench_{sync_mode}"
    if kl_threshold is not None:
        run_name += f"_kl{kl_threshold}"
    if periodic_interval is not None:
        run_name += f"_p{periodic_interval}"

    if ray.is_initialized():
        shutdown_ray()
    init_ray(config)

    learner = create_learner(config, run_name=run_name)
    workers = create_workers(config, learner)
    futures = launch_workers(workers, max_steps=config.benchmark_timesteps // config.n_workers)

    n_updates = config.num_updates()
    rewards_curve: list[float] = []
    start = time.time()
    target_reached = None

    for update in range(n_updates):
        ray.get(learner.run_update.remote())
        metrics = ray.get(learner.get_metrics.remote())
        reward = metrics["episode_reward_mean"]
        rewards_curve.append(reward)
        if target_reached is None and reward >= config.target_reward:
            target_reached = time.time() - start

    stats = ray.get([w.get_stats.remote() for w in workers])
    total_syncs = sum(s["sync_count"] for s in stats)
    elapsed = time.time() - start
    steps = metrics["global_step"]
    steps_per_sec = steps / max(elapsed, 1e-6)

    for w in workers:
        w.stop.remote()
    ray.get(learner.shutdown.remote())
    shutdown_ray()

    label = sync_mode
    if kl_threshold is not None:
        label = f"aps_kl={kl_threshold}"
    elif periodic_interval is not None:
        label = f"periodic_{periodic_interval}"

    return {
        "mode": label,
        "sync_mode": sync_mode,
        "kl_threshold": kl_threshold or "",
        "periodic_interval": periodic_interval or "",
        "final_reward": rewards_curve[-1] if rewards_curve else 0.0,
        "max_reward": max(rewards_curve) if rewards_curve else 0.0,
        "total_syncs": total_syncs,
        "steps_per_sec": steps_per_sec,
        "time_to_target": target_reached if target_reached is not None else elapsed,
        "elapsed": elapsed,
        "rewards_curve": rewards_curve,
    }


def main(config_path: str) -> None:
    config = load_config(config_path)
    results = []

    print("Running synchronous baseline...")
    results.append(run_experiment(config, "sync"))

    for interval in [1, 5, 10]:
        print(f"Running periodic interval={interval}...")
        results.append(run_experiment(config, "periodic", periodic_interval=interval))

    for delta in [0.001, 0.01, 0.05, 0.1, 0.2, 0.5]:
        print(f"Running APS kl_threshold={delta}...")
        results.append(run_experiment(config, "aps", kl_threshold=delta))

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    csv_path = results_dir / "benchmark.csv"

    fieldnames = [
        "mode",
        "sync_mode",
        "kl_threshold",
        "periodic_interval",
        "final_reward",
        "max_reward",
        "total_syncs",
        "steps_per_sec",
        "time_to_target",
        "elapsed",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r[k] for k in fieldnames})

    print(f"Wrote {csv_path}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sync_counts = [r["total_syncs"] for r in results]
    max_rewards = [r["max_reward"] for r in results]
    labels = [r["mode"] for r in results]

    axes[0].bar(range(len(results)), max_rewards)
    axes[0].set_xticks(range(len(results)))
    axes[0].set_xticklabels(labels, rotation=45, ha="right")
    axes[0].set_ylabel("Max Reward")
    axes[0].set_title("Reward by Sync Mode")

    axes[1].scatter(sync_counts, max_rewards)
    for i, label in enumerate(labels):
        axes[1].annotate(label, (sync_counts[i], max_rewards[i]), fontsize=7)
    axes[1].set_xlabel("Total Syncs")
    axes[1].set_ylabel("Max Reward")
    axes[1].set_title("Reward vs Sync Count Tradeoff")

    plt.tight_layout()
    png_path = results_dir / "benchmark.png"
    plt.savefig(png_path, dpi=120)
    print(f"Wrote {png_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/cartpole.yaml")
    args = parser.parse_args()
    main(args.config)
