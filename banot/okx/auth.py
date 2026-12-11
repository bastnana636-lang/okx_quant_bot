"""OKX v5 HMAC-SHA256 authentication for REST and Private WebSocket."""

from __future__ import annotations

import base64
import datetime
import hashlib
import hmac
import time
from typing import Any, Dict, List, Optional
from urllib.parse import urlencode

from banot.okx import constants as C


class OKXAuth:
    """Signs OKX v5 private REST requests and WebSocket login frames."""

    def __init__(
        self,
        api_key: str,
        secret_key: str,
        passphrase: str,
        *,
        is_demo: bool = False,
    ):
        self.api_key = api_key
        self.secret_key = secret_key
        self.passphrase = passphrase
        self.is_demo = is_demo
        self.time_offset_s: float = 0.0

    def synced_time(self) -> float:
        return time.time() + self.time_offset_s

    def update_server_time(self, server_time_ms: int) -> None:
        self.time_offset_s = (server_time_ms / 1000.0) - time.time()

    def _sign(self, timestamp: str, method: str, request_path: str, body: Optional[str] = None) -> str:
        payload = f"{timestamp}{method.upper()}{request_path}"
        if body:
            payload += body
        digest = hmac.new(
            self.secret_key.encode("utf-8"),
            payload.encode("utf-8"),
            hashlib.sha256,
        ).digest()
        return base64.b64encode(digest).decode("utf-8")

    def rest_headers(
        self,
        method: str,
        path: str,
        params: Optional[Dict[str, Any]] = None,
        body: Optional[str] = None,
    ) -> Dict[str, str]:
        ts = (
            datetime.datetime.fromtimestamp(self.synced_time(), datetime.timezone.utc)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z")
        )
        request_path = path
        if params:
            qs = urlencode(params).replace("%2C", ",")
            request_path = f"{path}?{qs}"
        headers = {
            "OK-ACCESS-KEY": self.api_key,
            "OK-ACCESS-SIGN": self._sign(ts, method, request_path, body),
            "OK-ACCESS-TIMESTAMP": ts,
            "OK-ACCESS-PASSPHRASE": self.passphrase,
            "Content-Type": "application/json",
        }
        if self.is_demo:
            headers["x-simulated-trading"] = "1"
        return headers

    def ws_login_args(self) -> List[Dict[str, Any]]:
        ts = str(int(self.synced_time()))
        sign = self._sign(ts, "GET", C.WS_LOGIN_PATH)
        return [
            {
                "apiKey": self.api_key,
                "passphrase": self.passphrase,
                "timestamp": ts,
                "sign": sign,
            }
        ]
