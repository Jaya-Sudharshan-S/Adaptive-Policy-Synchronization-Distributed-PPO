"""Multiprocessing.Queue fallback backend."""

from __future__ import annotations

import multiprocessing as mp
import time
from typing import Any, List, Optional

from common.config import Config
from learner.learner import _LearnerCore
from worker.worker import _WorkerCore


class LearnerProxy:
    """In-process learner exposing Ray-like remote interface."""

    def __init__(self, config: Config, run_name: str = "learner"):
        self._core = _LearnerCore(config, run_name=run_name)

    def submit_batch(self, batch):
        return self._core.submit_batch(batch)

    def run_update(self):
        return self._core.run_update()

    def get_weights(self, version=None):
        return self._core.get_weights(version)

    def get_version(self):
        return self._core.get_version()

    def get_metrics(self):
        return self._core.get_metrics()

    def heartbeat(self, worker_id: int):
        return self._core.heartbeat(worker_id)

    def log_worker_sync(self, worker_id, sync_count, mean_kl, stale_age):
        return self._core.log_worker_sync(worker_id, sync_count, mean_kl, stale_age)

    def log_episode_stats(self, worker_id, rewards, lengths):
        return self._core.log_episode_stats(worker_id, rewards, lengths)

    def get_policy_logits(self, obs):
        return self._core.get_policy_logits(obs)

    def save_checkpoint(self, path):
        return self._core.save_checkpoint(path)

    def load_checkpoint(self, path):
        return self._core.load_checkpoint(path)

    def shutdown(self):
        return self._core.shutdown()

    @property
    def core(self) -> _LearnerCore:
        return self._core


def _worker_process(
    worker_id: int,
    config: Config,
    batch_queue: mp.Queue,
    cmd_queue: mp.Queue,
    result_queue: mp.Queue,
    learner_proxy: LearnerProxy,
    max_steps: Optional[int],
):
    worker = _WorkerCore(worker_id, config, learner_proxy)
    worker.run(max_steps)
    result_queue.put(worker.get_stats())


class MPBackend:
    """Simple multiprocessing backend using shared learner in main process."""

    def __init__(self, config: Config):
        self.config = config
        self.learner = LearnerProxy(config)

    def run_training(self, n_updates: int, max_steps: Optional[int] = None) -> None:
        workers: List[_WorkerCore] = []
        for i in range(self.config.n_workers):
            w = _WorkerCore(i, self.config, self.learner)
            workers.append(w)

        import threading

        def worker_loop(w: _WorkerCore):
            w.run(max_steps)

        threads = [
            threading.Thread(target=worker_loop, args=(w,), daemon=True)
            for w in workers
        ]
        for t in threads:
            t.start()

        for update in range(n_updates):
            self.learner.run_update()
            time.sleep(0.01)

        for w in workers:
            w.stop()
        for t in threads:
            t.join(timeout=5)

        self.learner.shutdown()
