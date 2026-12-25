"""Typed OKX REST errors so callers can tell rejected requests apart from ones with an unknown outcome."""

from __future__ import annotations

from typing import Optional


class OKXRequestError(IOError):
    """OKX REST request failed. ``code`` is the OKX top-level code (or ``HTTP <status>``) when known."""

    def __init__(self, message: str, *, code: Optional[str] = None, http_status: Optional[int] = None):
        super().__init__(message)
        self.code = code
        self.http_status = http_status


class OKXAmbiguousError(OKXRequestError):
    """The request may or may not have been processed by OKX (timeout, dropped connection, 5xx, system busy).

    For writes (place/cancel) the caller MUST query the exchange before assuming the request failed.
    """
