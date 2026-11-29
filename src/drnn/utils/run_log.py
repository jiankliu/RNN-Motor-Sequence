"""Tee process stdout and stderr into a training run log."""

from __future__ import annotations

import sys
from datetime import UTC, datetime
from pathlib import Path


class _Tee:
    def __init__(self, *streams: object) -> None:
        self._streams = streams

    def write(self, data: str) -> None:
        for stream in self._streams:
            stream.write(data)

    def flush(self) -> None:
        for stream in self._streams:
            stream.flush()

    def isatty(self) -> bool:
        first = self._streams[0] if self._streams else None
        return bool(getattr(first, "isatty", lambda: False)())


def attach_run_log(run_dir: Path) -> None:
    """Append stdout and stderr to ``run_dir/train.log``."""
    log_path = run_dir / "train.log"
    log_file = log_path.open("a", encoding="utf-8", buffering=1)
    stamp = f"# --- {datetime.now(UTC).isoformat()} ---\n"
    if log_path.stat().st_size > 0:
        log_file.write("\n" + stamp)
    else:
        log_file.write(stamp)
    log_file.flush()
    sys.stdout = _Tee(sys.stdout, log_file)
    sys.stderr = _Tee(sys.stderr, log_file)
