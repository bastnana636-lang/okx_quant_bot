"""Deterministic, reduce-only Event Risk Guard for Nabot (V12 Track 4).

Designed as a strict safety overlay:
- NEVER opens new positions or increases absolute exposure.
- Can flag, block new entries, enforce reduce-only, flatten a single symbol,
  or apply global deleveraging when a critical event (hack, depeg, delisting,
  basis blowout, wide spread) is active.
- Events carry a TTL (``expires_at``) and auto-expire.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Union


class RiskSeverity(str, Enum):
    WARN = "WARN"
    BLOCK_ENTRY = "BLOCK_ENTRY"
    REDUCE_ONLY = "REDUCE_ONLY"
    FLATTEN_SYMBOL = "FLATTEN_SYMBOL"
    GLOBAL_DELEVERAGE = "GLOBAL_DELEVERAGE"


_SEVERITY_RANK: Dict[RiskSeverity, int] = {
    RiskSeverity.WARN: 1,
    RiskSeverity.BLOCK_ENTRY: 2,
    RiskSeverity.REDUCE_ONLY: 3,
    RiskSeverity.FLATTEN_SYMBOL: 4,
    RiskSeverity.GLOBAL_DELEVERAGE: 5,
}


@dataclass(frozen=True)
class RiskEvent:
    symbol: str  # e.g. "SOL-USDT" or "*" for global
    severity: RiskSeverity
    reason: str
    source: str = "manual"
    created_at: float = field(default_factory=time.time)
    expires_at: Optional[float] = None
    scale_factor: float = 0.5  # used for GLOBAL_DELEVERAGE (clamped to [0, 1])

    def is_active(self, now: Optional[float] = None) -> bool:
        t = time.time() if now is None else float(now)
        return self.expires_at is None or t < float(self.expires_at)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["severity"] = self.severity.value
        return d

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "RiskEvent":
        return cls(
            symbol=str(raw["symbol"]).upper(),
            severity=RiskSeverity(str(raw["severity"]).upper()),
            reason=str(raw.get("reason", "")),
            source=str(raw.get("source", "manual")),
            created_at=float(raw.get("created_at", time.time())),
            expires_at=float(raw["expires_at"]) if raw.get("expires_at") is not None else None,
            scale_factor=max(0.0, min(1.0, float(raw.get("scale_factor", 0.5)))),
        )


class EventRiskGuard:
    """Reduce-only event & anomaly safety filter."""

    def __init__(
        self,
        *,
        basis_blowout_bps: float = 150.0,
        spread_blowout_bps: float = 80.0,
        default_ttl_s: float = 3600.0,
        events_path: Optional[Union[str, Path]] = None,
    ) -> None:
        self.basis_blowout_bps = float(basis_blowout_bps)
        self.spread_blowout_bps = float(spread_blowout_bps)
        self.default_ttl_s = float(default_ttl_s)
        self.events_path = Path(events_path) if events_path else None
        self._events: List[RiskEvent] = []
        if self.events_path and self.events_path.exists():
            self.load()

    def add_event(self, event: RiskEvent) -> None:
        self._events.append(event)

    def purge_expired(self, now: Optional[float] = None) -> int:
        before = len(self._events)
        self._events = [e for e in self._events if e.is_active(now)]
        return before - len(self._events)

    def active_events(self, symbol: Optional[str] = None, now: Optional[float] = None) -> List[RiskEvent]:
        self.purge_expired(now)
        if symbol is None:
            return list(self._events)
        sym = symbol.upper()
        return [e for e in self._events if e.symbol in (sym, "*")]

    def check_market_anomalies(
        self,
        *,
        symbol: str,
        mark_px: Optional[float] = None,
        index_px: Optional[float] = None,
        spread_bps: Optional[float] = None,
        inst_state: Optional[str] = None,
        now: Optional[float] = None,
    ) -> List[RiskEvent]:
        """Inspect live telemetry and auto-register reduce-only events on anomalies."""
        t = time.time() if now is None else float(now)
        sym = symbol.upper()
        found: List[RiskEvent] = []

        if inst_state is not None and str(inst_state).lower() not in ("live", "normal", "trading", ""):
            ev = RiskEvent(
                symbol=sym,
                severity=RiskSeverity.FLATTEN_SYMBOL,
                reason=f"inst_state={inst_state}",
                source="market_anomaly",
                created_at=t,
                expires_at=t + self.default_ttl_s,
            )
            found.append(ev)

        if mark_px is not None and index_px is not None and index_px > 0:
            basis_bps = abs(float(mark_px) - float(index_px)) / float(index_px) * 10000.0
            if basis_bps >= self.basis_blowout_bps:
                found.append(
                    RiskEvent(
                        symbol=sym,
                        severity=RiskSeverity.REDUCE_ONLY,
                        reason=f"basis_blowout={basis_bps:.1f}bps",
                        source="market_anomaly",
                        created_at=t,
                        expires_at=t + self.default_ttl_s,
                    )
                )

        if spread_bps is not None and float(spread_bps) >= self.spread_blowout_bps:
            found.append(
                RiskEvent(
                    symbol=sym,
                    severity=RiskSeverity.BLOCK_ENTRY,
                    reason=f"spread_blowout={float(spread_bps):.1f}bps",
                    source="market_anomaly",
                    created_at=t,
                    expires_at=t + self.default_ttl_s,
                )
            )

        self._events.extend(found)
        return found

    def filter_targets(
        self,
        target_usd: Dict[str, float],
        current_usd: Optional[Dict[str, float]] = None,
        now: Optional[float] = None,
    ) -> Dict[str, float]:
        """Strictly clamp/reduce target notionals. NEVER increases exposure magnitude."""
        self.purge_expired(now)
        cur = current_usd or {}
        out: Dict[str, float] = {}

        # Global deleverage multiplier (take most conservative active global scale)
        global_scale = 1.0
        for e in self._events:
            if e.symbol == "*" and e.severity == RiskSeverity.GLOBAL_DELEVERAGE:
                global_scale = min(global_scale, max(0.0, min(1.0, e.scale_factor)))

        for sym, tgt in target_usd.items():
            sym_u = sym.upper()
            orig_t = float(tgt)
            t = orig_t * global_scale
            c = float(cur.get(sym, cur.get(sym_u, 0.0)))

            evs = self.active_events(sym_u, now=now)
            if evs:
                worst = max(evs, key=lambda x: _SEVERITY_RANK[x.severity]).severity
                if worst == RiskSeverity.FLATTEN_SYMBOL:
                    t = 0.0
                elif worst == RiskSeverity.REDUCE_ONLY:
                    # Only allow closing/reducing current position; never flip or grow
                    if c == 0.0:
                        t = 0.0
                    elif c > 0.0:
                        t = max(0.0, min(t, c))
                    else:
                        t = min(0.0, max(t, c))
                elif worst == RiskSeverity.BLOCK_ENTRY:
                    if c == 0.0:
                        t = 0.0
                    elif c > 0.0 and t > c:
                        t = c
                    elif c < 0.0 and t < c:
                        t = c

            # Hard invariant: never increase magnitude beyond original target
            if abs(t) > abs(orig_t):
                t = orig_t
            out[sym] = t
        return out

    def save(self, path: Optional[Union[str, Path]] = None) -> Path:
        p = Path(path) if path else self.events_path
        if p is None:
            raise ValueError("No events_path configured")
        p.parent.mkdir(parents=True, exist_ok=True)
        self.purge_expired()
        p.write_text(json.dumps([e.to_dict() for e in self._events], indent=2), encoding="utf-8")
        return p

    def load(self, path: Optional[Union[str, Path]] = None) -> int:
        p = Path(path) if path else self.events_path
        if p is None or not p.exists():
            return 0
        raw = json.loads(p.read_text(encoding="utf-8"))
        self._events = [RiskEvent.from_dict(x) for x in raw]
        self.purge_expired()
        return len(self._events)
