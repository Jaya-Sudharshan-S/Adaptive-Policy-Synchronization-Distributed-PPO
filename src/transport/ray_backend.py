"""Ray-based learner/worker communication."""

from __future__ import annotations

from typing import Any, List

import ray

from common.config import Config
from learner.learner import LearnerActor
from worker.worker import WorkerActor


def init_ray(config: Config) -> None:
    if not ray.is_initialized():
        import os
        from pathlib import Path

        # Resolve the project root (two levels up from this file: src/transport/ -> root)
        project_root = Path(__file__).resolve().parents[2]
        src_dir = str(project_root / "src")

        # Build PYTHONPATH: prepend src/ to whatever the OS already has, so that
        # Ray worker processes can resolve `common`, `learner`, `worker`, `transport`
        # without any sys.path manipulation at import time.
        existing_pypath = os.environ.get("PYTHONPATH", "")
        new_pypath = src_dir if not existing_pypath else f"{src_dir}{os.pathsep}{existing_pypath}"

        runtime_env = {
            # Propagates src/ onto sys.path in every Ray worker/actor subprocess.
            # working_dir is NOT used here — all actor processes run on the same
            # machine and share the filesystem, so shipping the project zip is
            # unnecessary overhead and can cause slow actor startup on Windows.
            "env_vars": {"PYTHONPATH": new_pypath},
        }

        ray.init(
            ignore_reinit_error=True,
            num_cpus=config.n_workers + 2,
            runtime_env=runtime_env,
        )


def create_learner(config: Config, run_name: str = "learner") -> Any:
    return LearnerActor.remote(config, run_name=run_name)


def create_workers(
    config: Config, learner_ref: Any
) -> List[Any]:
    return [
        WorkerActor.remote(i, config, learner_ref) for i in range(config.n_workers)
    ]


def launch_workers(workers: List[Any], max_steps: int | None = None) -> list:
    return [w.run.remote(max_steps) for w in workers]


def shutdown_ray() -> None:
    if ray.is_initialized():
        ray.shutdown()
