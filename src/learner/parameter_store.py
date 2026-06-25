"""Thread-safe versioned weight snapshots."""

from __future__ import annotations

import threading
from typing import Optional

from common.utils import deserialize_state_dict, serialize_state_dict


class ParameterStore:
    """Stores immutable serialized state_dicts keyed by version."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._versions: dict[int, bytes] = {}
        self._latest_version: int = 0

    def publish(self, version: int, state_dict: dict) -> None:
        """Publish weights only after a complete optimizer step."""
        data = serialize_state_dict(state_dict)
        with self._lock:
            self._versions[version] = data
            self._latest_version = max(self._latest_version, version)

    def get_latest(self) -> tuple[int, bytes]:
        with self._lock:
            version = self._latest_version
            data = self._versions.get(version)
            if data is None:
                raise RuntimeError("No weights published yet")
            return version, data

    def get_version(self, version: int) -> Optional[bytes]:
        with self._lock:
            return self._versions.get(version)

    def current_version(self) -> int:
        with self._lock:
            return self._latest_version

    def load_state_dict(self, version: int | None = None) -> tuple[int, dict]:
        with self._lock:
            if version is None:
                version = self._latest_version
            data = self._versions.get(version)
            if data is None:
                raise KeyError(f"Version {version} not found")
            return version, deserialize_state_dict(data)
