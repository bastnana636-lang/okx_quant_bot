"""Deterministic Event Risk Guard (reduce-only / block-entry safety layer, V12 Track 4)."""

from .event_guard import EventRiskGuard, RiskEvent, RiskSeverity

__all__ = ["EventRiskGuard", "RiskEvent", "RiskSeverity"]
