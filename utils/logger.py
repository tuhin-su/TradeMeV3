"""
utils/logger.py
===============
Async-safe, config-aware logger with Rich console output and file persistence.

Log levels (LOG_LEVEL env):
  1 = ERROR only
  2 = ERROR + WARNING
  3 = ERROR + WARNING + INFO
  4 = ERROR + WARNING + INFO + SUCCESS (default)
  5 = DEBUG (everything)
"""

from __future__ import annotations

import os
import queue
import threading
from datetime import datetime
from typing import Literal

from rich.console import Console

# Lazy import to avoid circular dependency with config at startup
_console = Console()

# Level hierarchy: higher number = more verbose
LEVELS = {"DEBUG": 5, "SUCCESS": 4, "INFO": 3, "WARNING": 2, "ERROR": 1}
COLORS = {
    "DEBUG":   "dim white",
    "SUCCESS": "bold green",
    "INFO":    "cyan",
    "WARNING": "bold yellow",
    "ERROR":   "bold red",
}


class Logger:
    _log_queue: queue.Queue = queue.Queue()
    _worker_started: bool = False
    _lock = threading.Lock()

    # Read config lazily to avoid import-time circular issues
    _log_save: bool | None = None
    _log_level: int | None = None

    def __init__(self, module_name: str):
        self.module = module_name
        self._date_str = datetime.now().strftime("%Y-%m-%d")
        self._log_dir = os.path.join("logs", self._date_str)

        with Logger._lock:
            if not Logger._worker_started:
                Logger._start_worker()

    # ── Config (lazy) ─────────────────────────────────────────────────────────

    @classmethod
    def _get_log_save(cls) -> bool:
        if cls._log_save is None:
            try:
                from config import cfg
                cls._log_save = cfg.app.log_save
            except Exception:
                cls._log_save = True
        return cls._log_save

    @classmethod
    def _get_log_level(cls) -> int:
        if cls._log_level is None:
            try:
                from config import cfg
                cls._log_level = cfg.app.log_level
            except Exception:
                cls._log_level = 3
        return cls._log_level

    # ── Background file writer ────────────────────────────────────────────────

    @classmethod
    def _start_worker(cls):
        def _worker():
            while True:
                try:
                    file_path, line = cls._log_queue.get(timeout=1)
                    if file_path and line:
                        os.makedirs(os.path.dirname(file_path), exist_ok=True)
                        with open(file_path, "a", encoding="utf-8") as fh:
                            fh.write(line)
                    cls._log_queue.task_done()
                except queue.Empty:
                    continue
                except Exception:
                    cls._log_queue.task_done()

        t = threading.Thread(target=_worker, daemon=True, name="logger-worker")
        t.start()
        cls._worker_started = True

    # ── Core write ────────────────────────────────────────────────────────────

    def _write(self, level: str, message: str):
        required_level = LEVELS.get(level, 3)
        if required_level > self._get_log_level():
            return

        now = datetime.now()
        time_str = now.strftime("%H:%M:%S.%f")[:-3]
        color = COLORS.get(level, "white")

        # Console (always)
        _console.print(
            f"[dim]{time_str}[/dim]  "
            f"[bold]{self.module:<16}[/bold]  "
            f"[{color}]{level:<7}[/{color}]  "
            f"{message}"
        )

        # File (if enabled)
        if self._get_log_save():
            date_str = now.strftime("%Y-%m-%d")
            log_dir = os.path.join("logs", date_str)
            file_path = os.path.join(log_dir, f"{self.module}.log")
            plain_line = f"[{now.isoformat()}] [{level}] {message}\n"
            Logger._log_queue.put((file_path, plain_line))

    # ── Public API ────────────────────────────────────────────────────────────

    def debug(self, message: str):   self._write("DEBUG",   message)
    def info(self, message: str):    self._write("INFO",    message)
    def success(self, message: str): self._write("SUCCESS", message)
    def warning(self, message: str): self._write("WARNING", message)
    def error(self, message: str):   self._write("ERROR",   message)
