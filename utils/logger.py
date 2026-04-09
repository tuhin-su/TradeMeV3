import os
import threading
import queue
from datetime import datetime
from rich import print


class Logger:
    _log_queue = queue.Queue()
    _worker_started = False

    def __init__(self, module_name: str):
        self.module = module_name

        # 📅 Date folder
        self.date_str = datetime.now().strftime("%Y-%m-%d")
        self.base_path = os.path.join("logs", self.date_str)
        os.makedirs(self.base_path, exist_ok=True)

        self.file_path = os.path.join(self.base_path, f"{self.module}.log")

        # 🚀 Start worker once
        if not Logger._worker_started:
            Logger._start_worker()

    # -------------------------------------------------
    # 🔥 Background worker (NON-BLOCKING)
    # -------------------------------------------------
    @classmethod
    def _start_worker(cls):
        def worker():
            while True:
                file_path, log_line = cls._log_queue.get()
                try:
                    # ✅ Resilience: Recreate directory if missing (handles sudo rm -rf logs)
                    os.makedirs(os.path.dirname(file_path), exist_ok=True)
                    with open(file_path, "a") as f:
                        f.write(log_line)
                except Exception as e:
                    print(f"[LOGGER ERROR] Failed to write to {file_path}: {e}")
                finally:
                    cls._log_queue.task_done()

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        cls._worker_started = True

    # -------------------------------------------------
    # 🔥 Core write (NON-BLOCKING)
    # -------------------------------------------------
    def _write(self, level: str, message: str):
        time_str = datetime.now().strftime("%H:%M:%S")
        log_line = f"[{time_str}] [{self.module}] [{level}] {message}\n"

        # ✅ push to queue (instant, non-blocking)
        Logger._log_queue.put((self.file_path, log_line))

        # ✅ console output (fast)
        print(f"[{time_str}] [{self.module}] [{level}] {message}")

    # -------------------------------------------------
    # ✅ Log levels
    # -------------------------------------------------
    def info(self, message: str):
        self._write("INFO", message)

    def success(self, message: str):
        self._write("SUCCESS", message)

    def warning(self, message: str):
        self._write("WARNING", message)

    def error(self, message: str):
        self._write("ERROR", message)