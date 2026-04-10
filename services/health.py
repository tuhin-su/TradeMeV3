"""
services/health.py
==================
Lightweight HTTP health-check server.
Exposes:
  GET /health     — liveness probe  (always 200 if process is alive)
  GET /ready      — readiness probe (checks DB + MQ connectivity)
  GET /status     — JSON status of all subsystems

Runs in a daemon thread so it doesn't block the main trading loop.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from datetime import datetime, timezone

from config import cfg
from utils.logger import Logger

_log = Logger("Health")

_START_TIME = datetime.now(timezone.utc).isoformat()


def _check_db() -> dict:
    try:
        from adapters.database import Database
        ok = Database().health_check()
        return {"ok": ok, "detail": "connected" if ok else "query failed"}
    except Exception as exc:
        return {"ok": False, "detail": str(exc)}


def _check_mq() -> dict:
    try:
        import pika
        params = pika.ConnectionParameters(
            host=cfg.mq.host, port=cfg.mq.port,
            credentials=pika.PlainCredentials(cfg.mq.user, cfg.mq.password),
            connection_attempts=1, socket_timeout=3,
        )
        conn = pika.BlockingConnection(params)
        conn.close()
        return {"ok": True, "detail": "connected"}
    except Exception as exc:
        return {"ok": False, "detail": str(exc)}


def _full_status() -> dict:
    db = _check_db()
    mq = _check_mq()
    return {
        "service":    "trademe",
        "started_at": _START_TIME,
        "now":        datetime.now(timezone.utc).isoformat(),
        "subsystems": {
            "database": db,
            "rabbitmq": mq,
        },
        "ready": db["ok"] and mq["ok"],
    }


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass   # suppress access logs from health pings

    def _respond(self, code: int, body: dict):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            self._respond(200, {"status": "alive", "ts": datetime.now(timezone.utc).isoformat()})

        elif self.path == "/ready":
            status = _full_status()
            code   = 200 if status["ready"] else 503
            self._respond(code, status)

        elif self.path == "/status":
            self._respond(200, _full_status())

        else:
            self._respond(404, {"error": "not found"})


def start(port: int = None, block: bool = False):
    """Start the health server.  Non-blocking by default (daemon thread)."""
    port = port or cfg.app.health_port
    server = HTTPServer(("0.0.0.0", port), _Handler)
    _log.info(f"Health server listening on :{port}")

    if block:
        server.serve_forever()
    else:
        t = threading.Thread(target=server.serve_forever, daemon=True, name="health-server")
        t.start()


if __name__ == "__main__":
    start(block=True)
