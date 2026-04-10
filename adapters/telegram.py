"""
adapters/telegram.py
====================
Lightweight Telegram Bot API adapter using `requests`.
No heavy dependencies like python-telegram-bot.

Supports:
  • Sending text messages (Markdown)
  • Sending documents (logs, models)
  • Automatic Chat ID discovery via username
"""

import os
import time
import requests
from typing import Optional
from config import cfg
from utils.logger import Logger

_log = Logger("Telegram")

class TelegramAdapter:
    _chat_id_cache: Optional[int] = None

    def __init__(self):
        self.token    = cfg.telegram.bot_token
        self.username = cfg.telegram.username.strip("@")
        self.base_url = f"https://api.telegram.org/bot{self.token}"

    def send_message(self, text: str) -> bool:
        """Send a markdown message to the configured user."""
        chat_id = self._get_chat_id()
        if not chat_id:
            return False

        try:
            url = f"{self.base_url}/sendMessage"
            resp = requests.post(url, json={
                "chat_id": chat_id,
                "text": text,
                "parse_mode": "Markdown"
            }, timeout=10)
            resp.raise_for_status()
            return True
        except Exception as exc:
            _log.error(f"Failed to send Telegram message: {exc}")
            return False

    def send_document(self, file_path: str, caption: Optional[str] = None) -> bool:
        """Upload and send a file to the configured user."""
        chat_id = self._get_chat_id()
        if not chat_id:
            return False

        if not os.path.exists(file_path):
            _log.error(f"File not found for Telegram upload: {file_path}")
            return False

        try:
            url = f"{self.base_url}/sendDocument"
            with open(file_path, "rb") as fh:
                files = {"document": fh}
                data  = {"chat_id": chat_id}
                if caption:
                    data["caption"] = caption
                
                resp = requests.post(url, data=data, files=files, timeout=30)
                resp.raise_for_status()
            return True
        except Exception as exc:
            _log.error(f"Failed to send Telegram document ({os.path.basename(file_path)}): {exc}")
            return False

    def _get_chat_id(self) -> Optional[int]:
        """
        Resolve the numeric Chat ID for the configured username.
        Polls the bot's latest updates to find a message from the user.
        """
        if self._chat_id_cache:
            return self._chat_id_cache

        # Check if username is already a numeric ID
        if self.username.isdigit():
            self._chat_id_cache = int(self.username)
            return self._chat_id_cache

        _log.info(f"Discovering Chat ID for username '@{self.username}' ...")
        try:
            url = f"{self.base_url}/getUpdates"
            resp = requests.get(url, timeout=10)
            resp.raise_for_status()
            updates = resp.json().get("result", [])

            for upd in reversed(updates):
                msg = upd.get("message") or upd.get("edited_message")
                if not msg: continue
                
                user = msg.get("from", {})
                if user.get("username") == self.username:
                    chat_id = msg["chat"]["id"]
                    _log.success(f"Resolved Chat ID for @{self.username} -> {chat_id}")
                    self._chat_id_cache = chat_id
                    return chat_id

            _log.warning(f"Could not find Chat ID for @{self.username}. Please send a message to your bot first!")
            return None
        except Exception as exc:
            _log.error(f"Chat ID discovery failed: {exc}")
            return None

# Singleton instance
_adapter: Optional[TelegramAdapter] = None

def get_telegram() -> TelegramAdapter:
    global _adapter
    if _adapter is None:
        _adapter = TelegramAdapter()
    return _adapter
