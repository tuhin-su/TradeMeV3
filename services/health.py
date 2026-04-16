"""
services/health.py
==================
Simple health check service for TradeMeV3.
Provides monitoring for DB, MQ, and Engine state.
"""

import threading
import time
import json
from datetime import datetime, timezone
from http.server import HTTPServer, BaseHTTPRequestHandler
from typing import Optional

from config import cfg
from utils.logger import Logger

_log = Logger("Health")

class HealthStatus:
    def __init__(self):
        self.db_ok = False
        self.mq_ok = False
        self.engine_ok = False
        self.last_update = ""
        self.error: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "status": "OK" if (self.db_ok and self.mq_ok and self.engine_ok) else "DEGRADED",
            "db": "CONNECTED" if self.db_ok else "DISCONNECTED",
            "mq": "CONNECTED" if self.mq_ok else "DISCONNECTED",
            "engine": "READY" if self.engine_ok else "NOT_READY",
            "last_update": self.last_update,
            "error": self.error
        }

class HealthHandler(BaseHTTPRequestHandler):
    status_provider = None

    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.send_header("Content-type", "application/json")
            self.end_headers()
            
            status = self.status_provider.get_status() if self.status_provider else {}
            self.wfile.write(json.dumps(status).encode())
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):
        # Suppress logging for health checks to keep console clean
        pass

class HealthService:
    """
    Background monitor that periodically checks system health and exposes
    a simple HTTP endpoint.
    """
    def __init__(self, engine=None, db=None, mq=None, port: int = None):
        self.engine = engine
        self.db = db
        self.mq = mq
        self.port = port or cfg.app.health_port
        
        self._status = HealthStatus()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._server: Optional[HTTPServer] = None

    def get_status(self) -> dict:
        return self._status.to_dict()

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._monitor_loop, daemon=True, name="health-monitor")
        self._thread.start()
        
        # Start HTTP server in another thread
        def run_server():
            HealthHandler.status_provider = self
            self._server = HTTPServer(("0.0.0.0", self.port), HealthHandler)
            _log.info(f"Health check endpoint: http://localhost:{self.port}/health")
            self._server.serve_forever()

        server_thread = threading.Thread(target=run_server, daemon=True, name="health-server")
        server_thread.start()

    def _monitor_loop(self):
        while self._running:
            try:
                # 1. Check DB
                if self.db:
                    self._status.db_ok = self.db.health_check()
                else:
                    self._status.db_ok = True # Skip if not using DB
                
                # 2. Check MQ
                # Simple check: try to get parameters
                try:
                    from adapters.mq import _build_params
                    _build_params()
                    self._status.mq_ok = True
                except Exception:
                    self._status.mq_ok = False

                # 3. Check Engine
                if self.engine:
                    self._status.engine_ok = self.engine.ready
                else:
                    self._status.engine_ok = False

                self._status.last_update = datetime.now(timezone.utc).isoformat()
                self._status.error = None
            except Exception as exc:
                self._status.error = str(exc)
                _log.warning(f"Health monitor error: {exc}")

            time.sleep(10)

    def stop(self):
        self._running = False
        if self._server:
            self._server.shutdown()
