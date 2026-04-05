from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from typing import Any, Callable

from access_mvp.config import PERCO_FEED_URL, PERCO_POLL_SECONDS


class PercoPoller:
    """Generic polling adapter for a normalized JSON feed."""

    def __init__(self, on_event: Callable[[dict[str, Any]], None], on_error: Callable[[str], None]) -> None:
        self.on_event = on_event
        self.on_error = on_error
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if not PERCO_FEED_URL:
            return
        self._thread = threading.Thread(target=self._loop, name="perco-poller", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)

    def _loop(self) -> None:
        while not self._stop.wait(PERCO_POLL_SECONDS):
            try:
                request = urllib.request.Request(PERCO_FEED_URL, headers={"Accept": "application/json"})
                with urllib.request.urlopen(request, timeout=5) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                if not isinstance(payload, list):
                    raise ValueError("PERCO feed must return a JSON list")
                for item in payload:
                    if isinstance(item, dict):
                        self.on_event(item)
            except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
                self.on_error(str(exc))
