#!/usr/bin/env python3
"""Launch distributed PPO training locally with Ray."""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import ray

from common.config import Config, load_config
from transport.ray_backend import create_learner, create_workers, init_ray, launch_workers


def print_progress(update: int, metrics: dict) -> None:
    print(
        f"[update {update:5d}] "
        f"step={metrics.get('global_step', 0):>8d} "
        f"ver={metrics.get('policy_version', 0):>4d} "
        f"reward={metrics.get('episode_reward_mean', 0.0):>8.2f} "
        f"queue={metrics.get('queue_size', 0)}",
        flush=True,
    )


def save_checkpoint(learner, update: int, checkpoint_dir: Path) -> None:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    path = checkpoint_dir / f"checkpoint_{update:06d}.pt"
    ray.get(learner.save_checkpoint.remote(str(path)))
    print(f"Saved checkpoint: {path}", flush=True)


def main(config_path: str, resume: str | None = None) -> None:
    config = load_config(config_path)
    run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    checkpoint_dir = Path("results/checkpoints") / run_name

    init_ray(config)
    print("Ray initialized. Creating learner...", flush=True)
    learner = create_learner(config, run_name=run_name)

    if resume:
        ray.get(learner.load_checkpoint.remote(resume))
        print(f"Resumed from {resume}", flush=True)

    print("Creating workers...", flush=True)
    workers = create_workers(config, learner)
    worker_futures = launch_workers(workers)
    print(f"Launched {len(workers)} workers. Starting update loop...", flush=True)

    n_updates = config.num_updates()
    start = time.time()

    try:
        update = 0
        pending_update = None  # outstanding run_update future

        while update < n_updates:
            # Fire a new run_update only when we don't have one in flight.
            # This keeps the learner actor free to process submit_batch calls
            # from workers in between update requests.
            if pending_update is None:
                pending_update = learner.run_update.remote()

            # Poll with a short timeout so the learner can service worker
            # submit_batch calls that are queued up in Ray's mailbox.
            done, _ = ray.wait([pending_update], timeout=0.5)

            if not done:
                # Learner is still computing or the queue was empty last call;
                # yield control so worker submit_batch requests get processed.
                continue

            result = ray.get(done[0])
            pending_update = None

            if not result.get("updated", False):
                # Queue was empty - let workers accumulate more rollouts.
                time.sleep(0.2)
                continue

            if update % config.log_interval == 0:
                metrics = ray.get(learner.get_metrics.remote())
                print_progress(update, metrics)

            if update % config.checkpoint_interval == 0 and update > 0:
                save_checkpoint(learner, update, checkpoint_dir)

            stale = ray.get(learner.get_stale_workers.remote())
            for wid in stale:
                print(f"Worker {wid} stale - restarting", flush=True)
                workers[wid] = type(workers[0]).remote(wid, config, learner)
                worker_futures[wid] = workers[wid].run.remote()

            update += 1

    except KeyboardInterrupt:
        print("Interrupted - shutting down", flush=True)
    finally:
        for w in workers:
            w.stop.remote()
        ray.get(learner.shutdown.remote())
        elapsed = time.time() - start
        metrics = ray.get(learner.get_metrics.remote())
        print(
            f"Done in {elapsed:.1f}s | "
            f"steps={metrics['global_step']} | "
            f"reward={metrics['episode_reward_mean']:.2f}",
            flush=True,
        )
        shutdown = __import__(
            "transport.ray_backend", fromlist=["shutdown_ray"]
        ).shutdown_ray
        shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train adaptive-sync-rl")
    parser.add_argument("--config", type=str, default="configs/cartpole.yaml")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path")
    args = parser.parse_args()
    main(args.config, args.resume)
