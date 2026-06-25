"""TensorBoard metrics logging wrapper."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from torch.utils.tensorboard import SummaryWriter


class MetricsLogger:
    def __init__(self, log_dir: str | Path, run_name: str = "run"):
        path = Path(log_dir) / run_name
        path.mkdir(parents=True, exist_ok=True)
        self.log_dir = path
        self.writer = SummaryWriter(log_dir=str(path))
        self._closed = False

    def log_scalar(self, tag: str, value: float, step: int) -> None:
        self.writer.add_scalar(tag, value, step)

    def log_dict(self, metrics: dict[str, float], step: int) -> None:
        for tag, value in metrics.items():
            if value is not None:
                self.log_scalar(tag, float(value), step)

    def close(self) -> None:
        if not self._closed:
            self.writer.close()
            self._closed = True

    def __enter__(self) -> MetricsLogger:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
