"""Strictly causal V3.1_VT35_Fixed 1H orthogonal alpha engines & EWMA vol-targeting.

Pure numpy/pandas math with zero network I/O and resolution-independent UTC epoch hours
(never uses ``DatetimeIndex.asi8`` so behavior is identical across pandas 2.x and 3.x).

Components:
  - ``Xsec4TrancheEngine``: 4-tranche (00/06/12/18 UTC) BTC-beta- & dollar-neutral multi-factor.
  - ``TsmomLongOnlyEngine``: 3-speed EMA/ATR vol-normalized long-only trend sleeve on CORE_11.
  - ``DeltaNeutralCarryEngine``: Spot Long + Perp Short funding carry sleeve.
  - ``EwmaVolTargetController``: Causal 20d-halflife EWMA vol targeting with hard 3.0x gross cap.
"""

from __future__ import annotations

import logging
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

CORE_11_PAIRS: Tuple[str, ...] = (
    "BTC-USDT", "ETH-USDT", "SOL-USDT", "DOGE-USDT", "XRP-USDT",
    "ADA-USDT", "SUI-USDT", "LINK-USDT", "LTC-USDT", "AVAX-USDT", "ZEC-USDT",
)


def _zscore_rows(df: pd.DataFrame) -> pd.DataFrame:
    mu = df.mean(axis=1)
    sd = df.std(axis=1, ddof=0).replace(0.0, np.nan)
    return df.sub(mu, axis=0).div(sd, axis=0).clip(-3.5, 3.5)


def _utc_hours_from_index(idx: pd.DatetimeIndex) -> np.ndarray:
    """Resolution-independent integer UTC hours since Unix epoch."""
    if len(idx) == 0:
        return np.empty(0, dtype=np.int64)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    return ((idx - epoch) // pd.Timedelta(hours=1)).to_numpy(dtype=np.int64)


DEFAULT_LEGACY_XSEC_FACTORS: Dict[str, float] = {
    "mom_120": 1.0,
    "rev_12": 1.0,
    "fund_24": 1.0,
}

SUPPORTED_XSEC_FACTORS = frozenset({
    "mom_120",
    "rev_12",
    "fund_24",
    "fund_72",
    "basis_24",
    "neg_max14d",
    "low_idiovol",
    "adr_act",
})

SUPPORTED_XSEC_BLEND_MODES = frozenset({"standard", "dual", "blend"})


def _apply_dual_projection(w_t: np.ndarray, beta_row: np.ndarray) -> np.ndarray:
    """Project active non-zero weights to dollar-neutral AND BTC-beta-neutral, preserving gross."""
    mask = np.abs(w_t) > 1e-12
    if int(mask.sum()) <= 2:
        return w_t
    b = beta_row[mask].astype(np.float64)
    u = w_t[mask].astype(np.float64)
    gross = float(np.abs(u).sum())
    if gross <= 1e-12:
        return w_t
    u = u - np.mean(u)
    b = b - np.mean(b)
    denom = float(b @ b)
    if denom > 1e-12:
        u = u - b * (float(b @ u) / denom)
    new_gross = float(np.abs(u).sum())
    if new_gross > 1e-12:
        out = np.zeros_like(w_t, dtype=np.float64)
        out[mask] = u * (gross / new_gross)
        return out
    return w_t


def _equal_group_weights(fw: Dict[str, float]) -> Dict[str, float]:
    """Match V7 eqg branch: scale fund_* and basis_* weights to 1/3 each."""
    return {k: (1.0 / 3.0 if k.startswith(("fund", "basis")) else v) for k, v in fw.items()}


class Xsec4TrancheEngine:
    """4-tranche staggered (00/06/12/18 UTC) BTC-beta- & dollar-neutral cross-sectional engine."""

    def __init__(
        self,
        *,
        max_univ: int = 28,
        top_k: int = 5,
        buffer_mult: float = 1.5,
        rebal_hours: int = 24,
        phases: Sequence[int] = (0, 6, 12, 18),
        gross_lev: float = 1.0,
        factor_weights: Optional[Dict[str, float]] = None,
        blend_mode: str = "standard",
    ) -> None:
        self.max_univ = int(max_univ)
        self.top_k = max(1, int(top_k))
        self.buffer_mult = float(buffer_mult)
        self.rebal_hours = max(1, int(rebal_hours))
        self.phases: Tuple[int, ...] = tuple(int(p) for p in phases)
        self.gross_lev = float(gross_lev)
        self.blend_mode = str(blend_mode).strip().lower()
        if self.blend_mode not in SUPPORTED_XSEC_BLEND_MODES:
            raise ValueError(f"Unsupported blend_mode '{blend_mode}' (allowed: {sorted(SUPPORTED_XSEC_BLEND_MODES)})")
        if factor_weights is None:
            self.factor_weights: Dict[str, float] = dict(DEFAULT_LEGACY_XSEC_FACTORS)
        else:
            cleaned = {str(k): float(v) for k, v in factor_weights.items() if float(v) > 0.0}
            if not cleaned:
                raise ValueError("factor_weights must contain at least one positive weight")
            unknown = sorted(set(cleaned.keys()) - SUPPORTED_XSEC_FACTORS)
            if unknown:
                raise ValueError(f"Unsupported XSEC factor(s): {unknown}")
            self.factor_weights = cleaned

        # Per-tranche live state
        self._cur_long: Dict[int, Set[str]] = {p: set() for p in self.phases}
        self._cur_short: Dict[int, Set[str]] = {p: set() for p in self.phases}
        self._last_w: Dict[int, Dict[str, float]] = {p: {} for p in self.phases}
        self._last_hour_processed: Dict[int, Optional[int]] = {p: None for p in self.phases}
        self._avg_weights: Dict[str, float] = {}

        # Secondary equal-group branch used ONLY when blend_mode == "blend"
        self._eqg_engine: Optional[Xsec4TrancheEngine] = None
        if self.blend_mode == "blend":
            self._eqg_engine = Xsec4TrancheEngine(
                max_univ=self.max_univ,
                top_k=self.top_k,
                buffer_mult=self.buffer_mult,
                rebal_hours=self.rebal_hours,
                phases=self.phases,
                gross_lev=self.gross_lev,
                factor_weights=_equal_group_weights(self.factor_weights),
                blend_mode="standard",
            )

    def _config_sig(self) -> str:
        fw_items = ",".join(f"{k}:{self.factor_weights[k]:.6g}" for k in sorted(self.factor_weights.keys()))
        ph_str = ",".join(str(p) for p in self.phases)
        return (
            f"u={self.max_univ}|k={self.top_k}|b={self.buffer_mult:.4g}|"
            f"r={self.rebal_hours}|p={ph_str}|m={self.blend_mode}|fw={fw_items}"
        )

    @property
    def _is_legacy_factors(self) -> bool:
        return self.factor_weights == DEFAULT_LEGACY_XSEC_FACTORS

    @property
    def current_weights(self) -> Dict[str, float]:
        return dict(self._avg_weights)

    def _rebalance_tranche_row(
        self,
        ph: int,
        cols: List[str],
        sc_row: np.ndarray,
        vol_row: np.ndarray,
        beta_row: np.ndarray,
        elig_row: np.ndarray,
    ) -> None:
        k_eff = self.top_k
        buf_k = max(k_eff + 1, int(round(k_eff * self.buffer_mult)))
        ok_idx = np.where(elig_row & np.isfinite(sc_row) & np.isfinite(vol_row))[0]
        if len(ok_idx) < max(4, 2 * k_eff):
            self._cur_long[ph] = set()
            self._cur_short[ph] = set()
            self._last_w[ph] = {}
            return

        order = ok_idx[np.argsort(-sc_row[ok_idx])]
        top_buf = set(order[: min(buf_k, len(order))])
        bot_buf = set(order[-min(buf_k, len(order)):])

        prev_l = self._cur_long[ph]
        prev_s = self._cur_short[ph]
        prev_w_map = self._last_w[ph]

        new_long = [j for j in order if cols[j] in prev_l and j in top_buf][:k_eff]
        for j in order:
            if len(new_long) >= k_eff:
                break
            if j not in new_long:
                new_long.append(j)

        new_short = [j for j in order[::-1] if cols[j] in prev_s and j in bot_buf and j not in new_long][:k_eff]
        for j in order[::-1]:
            if len(new_short) >= k_eff:
                break
            if j not in new_short and j not in new_long:
                new_short.append(j)

        self._cur_long[ph] = {cols[j] for j in new_long}
        self._cur_short[ph] = {cols[j] for j in new_short}

        n_c = len(cols)
        w_t = np.zeros(n_c, dtype=np.float64)
        inv_l = np.array([1.0 / max(vol_row[j], 1e-4) for j in new_long], dtype=np.float64)
        inv_s = np.array([1.0 / max(vol_row[j], 1e-4) for j in new_short], dtype=np.float64)
        inv_l /= np.sum(inv_l)
        inv_s /= np.sum(inv_s)

        for j, wj in zip(new_long, inv_l):
            w_t[j] = 0.5 * self.gross_lev * wj
        for j, wj in zip(new_short, inv_s):
            w_t[j] = -0.5 * self.gross_lev * wj

        b_l = float(np.sum([w_t[j] * beta_row[j] for j in new_long]))
        b_s = float(np.sum([-w_t[j] * beta_row[j] for j in new_short]))
        if b_l > 1e-6 and b_s > 1e-6:
            adj = float(np.clip(np.sqrt(b_l / b_s), 0.75, 1.33))
            for j in new_long:
                w_t[j] /= adj
            for j in new_short:
                w_t[j] *= adj
            g_sum = float(np.sum(np.abs(w_t)))
            if g_sum > 1e-9:
                w_t *= (self.gross_lev / g_sum)

        last_vec = np.array([prev_w_map.get(c, 0.0) for c in cols], dtype=np.float64)
        same_sign = (w_t * last_vec) > 0
        keep_old = same_sign & (np.abs(w_t - last_vec) < 0.25 * np.maximum(np.abs(last_vec), 1e-6))
        w_t = np.where(keep_old, last_vec, w_t)

        if self.blend_mode in ("dual", "blend"):
            w_t = _apply_dual_projection(w_t, beta_row)

        self._last_w[ph] = {cols[j]: float(w_t[j]) for j in range(n_c) if abs(w_t[j]) > 1e-12}

    def update(self, panel: Dict[str, Any], *, allowed_pairs: Optional[Sequence[str]] = None) -> Dict[str, float]:
        """Update tranche weights from a strictly causal completed-1H-bar panel."""
        ret: pd.DataFrame = panel["ret"]
        qvol: pd.DataFrame = panel["qvol"]
        fund_rate: pd.DataFrame = panel["fund_rate"]
        idx: pd.DatetimeIndex = panel["index"]
        if len(idx) < 721 or "BTC-USDT" not in ret.columns:
            return dict(self._avg_weights)

        cols = [p for p in (allowed_pairs if allowed_pairs is not None else list(ret.columns)) if p in ret.columns]
        if len(cols) < max(4, 2 * self.top_k):
            return dict(self._avg_weights)

        R = ret[cols]
        QV = qvol[cols]
        FR = fund_rate[cols]

        r_btc = ret["BTC-USDT"].fillna(0.0)
        var_btc_14d = r_btc.rolling(336, min_periods=120).var(ddof=0).clip(lower=1e-8)
        beta_dict: Dict[str, pd.Series] = {}
        for c in cols:
            if c == "BTC-USDT":
                beta_dict[c] = pd.Series(1.0, index=idx, dtype=np.float64)
            else:
                cov_c = R[c].rolling(336, min_periods=120).cov(r_btc)
                beta_dict[c] = (cov_c / var_btc_14d).clip(0.0, 2.5).fillna(1.0)
        beta_df = pd.DataFrame(beta_dict, index=idx)[cols]

        eps = R.sub(beta_df.mul(r_btc, axis=0))
        eps_std_120 = eps.rolling(120, min_periods=72).std(ddof=0).clip(lower=1e-5)
        eps_std_336 = eps.rolling(336, min_periods=120).std(ddof=0).clip(lower=1e-5)
        vol_14d = R.rolling(336, min_periods=120).std(ddof=0).clip(lower=1e-4)
        qv_30d = QV.rolling(720, min_periods=600).mean()
        valid_liq = qv_30d.notna() & vol_14d.notna() & eps_std_120.notna()

        if allowed_pairs is None:
            rk_liq = qv_30d.rank(axis=1, ascending=False, method="first")
            elig = valid_liq & (rk_liq <= self.max_univ)
        else:
            elig = valid_liq

        prem_raw = panel.get("prem")
        PR = (
            prem_raw[cols]
            if (isinstance(prem_raw, pd.DataFrame) and all(c in prem_raw.columns for c in cols))
            else pd.DataFrame(np.nan, index=idx, columns=cols)
        )

        w_tot = sum(abs(v) for v in self.factor_weights.values())
        score_acc = pd.DataFrame(0.0, index=idx, columns=cols)
        for fk, wt in self.factor_weights.items():
            if fk == "mom_120":
                raw_f = eps.rolling(120, min_periods=72).sum() / (eps_std_120 * np.sqrt(120.0))
            elif fk == "rev_12":
                raw_f = -(eps.rolling(12, min_periods=8).sum() / (eps_std_120 * np.sqrt(12.0)))
            elif fk == "fund_24":
                raw_f = -FR.rolling(24, min_periods=12).mean() * 1e4
            elif fk == "fund_72":
                raw_f = -FR.rolling(72, min_periods=24).mean() * 1e4
            elif fk == "basis_24":
                raw_f = -PR.rolling(24, min_periods=12).mean() * 1e4
            elif fk == "neg_max14d":
                raw_f = -eps.rolling(336, min_periods=120).max()
            elif fk == "low_idiovol":
                raw_f = -np.log(eps_std_336)
            elif fk == "adr_act":
                adr_raw = panel.get("adr_act_14d")
                if isinstance(adr_raw, pd.DataFrame) and len(adr_raw) > 0:
                    raw_f = adr_raw.reindex(index=idx, columns=cols)
                else:
                    raw_f = pd.DataFrame(np.nan, index=idx, columns=cols)
            else:
                raise ValueError(f"Unsupported XSEC factor: {fk}")
            z_f = _zscore_rows(raw_f.where(elig))
            score_acc = score_acc + z_f.fillna(0.0) * (wt / w_tot)
        score = score_acc.where(elig)

        score_v = score.to_numpy(dtype=np.float64)
        vol_v = vol_14d.to_numpy(dtype=np.float64)
        beta_v = beta_df.to_numpy(dtype=np.float64)
        elig_v = elig.to_numpy(dtype=bool)
        utc_hours = _utc_hours_from_index(idx)
        n_t = len(idx)

        for ph in self.phases:
            last_h = self._last_hour_processed[ph]
            if last_h is None:
                start_t = 720
            else:
                # Only step strictly newer completed bars
                start_t = int(np.searchsorted(utc_hours, last_h, side="right"))
            for t in range(max(720, start_t), n_t):
                h_t = int(utc_hours[t])
                if (h_t - ph) % self.rebal_hours == 0:
                    self._rebalance_tranche_row(ph, cols, score_v[t], vol_v[t], beta_v[t], elig_v[t])
                self._last_hour_processed[ph] = h_t

        # Average equally across all staggered tranches
        n_ph = float(len(self.phases))
        combined: Dict[str, float] = {}
        for ph in self.phases:
            for pair, w in self._last_w[ph].items():
                combined[pair] = combined.get(pair, 0.0) + w / n_ph
        primary_avg = {p: w for p, w in combined.items() if abs(w) > 1e-12}

        if self._eqg_engine is not None:
            eqg_avg = self._eqg_engine.update(panel, allowed_pairs=allowed_pairs)
            all_keys = set(primary_avg.keys()) | set(eqg_avg.keys())
            blended = {p: 0.5 * primary_avg.get(p, 0.0) + 0.5 * eqg_avg.get(p, 0.0) for p in all_keys}
            self._avg_weights = {p: w for p, w in blended.items() if abs(w) > 1e-12}
        else:
            self._avg_weights = primary_avg
        return dict(self._avg_weights)

    def export_state(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "config_sig": self._config_sig(),
            "cur_long": {str(p): sorted(v) for p, v in self._cur_long.items()},
            "cur_short": {str(p): sorted(v) for p, v in self._cur_short.items()},
            "last_w": {str(p): dict(v) for p, v in self._last_w.items()},
            "last_hour_processed": {str(p): v for p, v in self._last_hour_processed.items()},
            "avg_weights": dict(self._avg_weights),
        }
        if self._eqg_engine is not None:
            out["eqg_state"] = self._eqg_engine.export_state()
        return out

    def import_state(self, state: Dict[str, Any]) -> None:
        if not state:
            return
        cur_sig = self._config_sig()
        saved_sig = state.get("config_sig")
        if (saved_sig is not None and saved_sig != cur_sig) or (saved_sig is None and not self._is_legacy_factors):
            logger.info(
                "Xsec4TrancheEngine config changed (saved=%s -> cur=%s); discarding stale tranche state for clean replay",
                saved_sig, cur_sig,
            )
            return
        for ph in self.phases:
            ks = str(ph)
            if ks in (state.get("cur_long") or {}):
                self._cur_long[ph] = set(state["cur_long"][ks])
            if ks in (state.get("cur_short") or {}):
                self._cur_short[ph] = set(state["cur_short"][ks])
            if ks in (state.get("last_w") or {}):
                self._last_w[ph] = {str(k): float(v) for k, v in state["last_w"][ks].items()}
            if ks in (state.get("last_hour_processed") or {}):
                val = state["last_hour_processed"][ks]
                self._last_hour_processed[ph] = int(val) if val is not None else None
        if self._eqg_engine is not None and isinstance(state.get("eqg_state"), dict):
            self._eqg_engine.import_state(state["eqg_state"])
        if isinstance(state.get("avg_weights"), dict):
            self._avg_weights = {str(k): float(v) for k, v in state["avg_weights"].items()}


class TsmomLongOnlyEngine:
    """3-speed EMA/ATR volatility-normalized long-only TSMOM on 1H bars."""

    def __init__(
        self,
        *,
        allowed_pairs: Sequence[str] = CORE_11_PAIRS,
        target_vol: float = 0.22,
        max_gross_lev: float = 1.5,
        rebal_hours: int = 4,
        deadband: float = 0.20,
    ) -> None:
        self.allowed_pairs: Tuple[str, ...] = tuple(allowed_pairs)
        self.target_vol = float(target_vol)
        self.max_gross_lev = float(max_gross_lev)
        self.rebal_hours = max(1, int(rebal_hours))
        self.deadband = float(deadband)
        self._cur_w: Dict[str, float] = {}
        self._last_hour_processed: Optional[int] = None

    @property
    def current_weights(self) -> Dict[str, float]:
        return dict(self._cur_w)

    def update(self, panel: Dict[str, Any]) -> Dict[str, float]:
        close: pd.DataFrame = panel["close"]
        high: pd.DataFrame = panel["high"]
        low: pd.DataFrame = panel["low"]
        ret: pd.DataFrame = panel["ret"]
        idx: pd.DatetimeIndex = panel["index"]
        if len(idx) < 337:
            return dict(self._cur_w)

        cols = [p for p in self.allowed_pairs if p in close.columns]
        if not cols:
            return dict(self._cur_w)

        C = close[cols]
        H = high[cols]
        L = low[cols]
        R = ret[cols]

        prev_c = C.shift(1)
        tr = np.maximum(H - L, np.maximum((H - prev_c).abs(), (L - prev_c).abs()))
        atr48 = tr.ewm(alpha=1.0 / 48.0, adjust=False).mean().clip(lower=1e-9)

        sig_sum = pd.DataFrame(0.0, index=idx, columns=cols)
        for fast, slow in ((12, 48), (24, 96), (48, 192)):
            spread = (C.ewm(span=fast, adjust=False).mean() - C.ewm(span=slow, adjust=False).mean()) / atr48
            sig_sum = sig_sum + np.tanh(spread / 1.5)
        sig = (sig_sum / 3.0).clip(lower=0.0)

        ann_vol = (R.rolling(336, min_periods=120).std(ddof=0) * np.sqrt(8760.0)).clip(lower=0.20)
        per_asset_budget = self.target_vol / np.sqrt(max(len(cols), 1))
        raw_w = (sig * (per_asset_budget / ann_vol)).fillna(0.0)
        gross = raw_w.abs().sum(axis=1).clip(lower=1e-9)
        cap_mult = (self.max_gross_lev / gross).clip(upper=1.0)
        raw_w = raw_w.mul(cap_mult, axis=0)

        rw = raw_w.to_numpy(dtype=np.float64)
        utc_hours = _utc_hours_from_index(idx)
        n_t = len(idx)
        ref_scale = per_asset_budget / 0.70
        thresh = self.deadband * max(ref_scale, 0.02)

        cur_vec = np.array([self._cur_w.get(c, 0.0) for c in cols], dtype=np.float64)
        if self._last_hour_processed is None:
            start_t = 336
        else:
            start_t = int(np.searchsorted(utc_hours, self._last_hour_processed, side="right"))

        for t in range(max(336, start_t), n_t):
            h_t = int(utc_hours[t])
            if h_t % self.rebal_hours == 0:
                tgt = rw[t]
                diff = np.abs(tgt - cur_vec)
                upd = diff > thresh
                cur_vec = np.where(upd, tgt, cur_vec)
            self._last_hour_processed = h_t

        self._cur_w = {cols[j]: float(cur_vec[j]) for j in range(len(cols)) if abs(cur_vec[j]) > 1e-12}
        return dict(self._cur_w)

    def export_state(self) -> Dict[str, Any]:
        return {
            "cur_w": dict(self._cur_w),
            "last_hour_processed": self._last_hour_processed,
        }

    def import_state(self, state: Dict[str, Any]) -> None:
        if not state:
            return
        if isinstance(state.get("cur_w"), dict):
            self._cur_w = {str(k): float(v) for k, v in state["cur_w"].items()}
        val = state.get("last_hour_processed")
        self._last_hour_processed = int(val) if val is not None else None


class DeltaNeutralCarryEngine:
    """Cash-and-Carry (Spot Long + Perp Short) rotating on 8H funding boundaries."""

    def __init__(
        self,
        *,
        max_univ: int = 20,
        max_pairs: int = 5,
        enter_fr: float = 0.00015,
        exit_fr: float = 0.00003,
        min_prem: float = -0.0010,
        gross_lev: float = 1.0,
    ) -> None:
        self.max_univ = int(max_univ)
        self.max_pairs = max(1, int(max_pairs))
        self.enter_fr = float(enter_fr)
        self.exit_fr = float(exit_fr)
        self.min_prem = float(min_prem)
        self.gross_lev = float(gross_lev)
        self._held: Set[str] = set()
        self._last_hour_processed: Optional[int] = None

    @property
    def held_pairs(self) -> Set[str]:
        return set(self._held)

    def current_weights(self) -> Tuple[Dict[str, float], Dict[str, float]]:
        """Return ``(spot_weights, perp_weights)`` with ``spot > 0`` and ``perp < 0``."""
        w_each = self.gross_lev / float(self.max_pairs)
        spot_w = {p: w_each for p in self._held}
        perp_w = {p: -w_each for p in self._held}
        return spot_w, perp_w

    def update(
        self,
        panel: Dict[str, Any],
        *,
        eligible_pairs: Optional[Sequence[str]] = None,
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        qvol: pd.DataFrame = panel["qvol"]
        fr: pd.DataFrame = panel["fund_rate"]
        prem: pd.DataFrame = panel["prem"]
        idx: pd.DatetimeIndex = panel["index"]
        if len(idx) < 721:
            return self.current_weights()

        cols = [p for p in (eligible_pairs if eligible_pairs is not None else list(fr.columns)) if p in fr.columns]
        if not cols:
            return self.current_weights()

        qv30 = qvol[cols].rolling(720, min_periods=720).mean()
        rk_liq = qv30.rank(axis=1, ascending=False, method="first")
        elig = qv30.notna() & (rk_liq <= self.max_univ)
        fr_24h = fr[cols].rolling(24, min_periods=16).mean()
        pr_8h = prem[cols].rolling(8, min_periods=4).mean()

        fr_v = fr_24h.to_numpy(dtype=np.float64)
        pr_v = pr_8h.to_numpy(dtype=np.float64)
        el_v = elig.to_numpy(dtype=bool)
        utc_hours = _utc_hours_from_index(idx)
        col_to_j = {c: j for j, c in enumerate(cols)}
        n_t = len(idx)

        if self._last_hour_processed is None:
            start_t = 720
        else:
            start_t = int(np.searchsorted(utc_hours, self._last_hour_processed, side="right"))

        for t in range(max(720, start_t), n_t):
            h_t = int(utc_hours[t])
            if h_t % 8 == 7:
                # Exits first
                for pair in list(self._held):
                    j = col_to_j.get(pair)
                    if j is None or (not np.isfinite(fr_v[t, j])) or fr_v[t, j] <= self.exit_fr:
                        self._held.discard(pair)
                # Entries sorted by highest 24h mean funding rate
                if len(self._held) < self.max_pairs:
                    cands: List[Tuple[float, str]] = []
                    for j, pair in enumerate(cols):
                        if pair in self._held or not el_v[t, j]:
                            continue
                        fr_val = fr_v[t, j]
                        pr_val = pr_v[t, j]
                        if (
                            np.isfinite(fr_val)
                            and fr_val >= self.enter_fr
                            and (not np.isfinite(pr_val) or pr_val >= self.min_prem)
                        ):
                            cands.append((float(fr_val), pair))
                    cands.sort(reverse=True)
                    for _, pair in cands:
                        if len(self._held) >= self.max_pairs:
                            break
                        self._held.add(pair)
            self._last_hour_processed = h_t

        return self.current_weights()

    def export_state(self) -> Dict[str, Any]:
        return {
            "held": sorted(self._held),
            "last_hour_processed": self._last_hour_processed,
        }

    def import_state(self, state: Dict[str, Any]) -> None:
        if not state:
            return
        if isinstance(state.get("held"), list):
            self._held = {str(p) for p in state["held"]}
        val = state.get("last_hour_processed")
        self._last_hour_processed = int(val) if val is not None else None


class EwmaVolTargetController:
    """Strictly causal EWMA / Downside Semi-Vol portfolio volatility targeting with hard gross cap."""

    def __init__(
        self,
        *,
        mode: str = "full_ewma",
        target_vol: float = 0.35,
        halflife_days: float = 20.0,
        min_scale: float = 0.45,
        max_scale: float = 1.35,
        max_gross_lev: float = 3.0,
        rebal_hours: int = 1,
        min_periods: int = 72,
        max_history: int = 2000,
    ) -> None:
        if mode not in ("full_ewma", "downside_ewma", "none"):
            raise ValueError(f"Unsupported vol_target mode: {mode}")
        self.mode = str(mode)
        self.target_vol = float(target_vol)
        self.halflife_hours = max(24.0, float(halflife_days) * 24.0)
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)
        self.max_gross_lev = float(max_gross_lev)
        self.rebal_hours = max(1, int(rebal_hours))
        self.min_periods = int(min_periods)
        self._history: Deque[Tuple[int, float]] = deque(maxlen=max_history)
        self._last_scale: float = 1.0
        self._last_est_ann_vol: Optional[float] = None
        self._cached_vol_scale: float = 1.0
        self._last_vol_scale_bucket: Optional[int] = None

    def record_hourly_equity(self, now_s: float, equity_usd: float) -> bool:
        """Record one equity observation per UTC hour. Returns True if newly recorded or updated."""
        if not np.isfinite(equity_usd) or equity_usd <= 0.0:
            return False
        hour_ts = (int(now_s) // 3600) * 3600
        if self._history and self._history[-1][0] == hour_ts:
            # Update current hour equity snapshot only when it changes materially
            return False
        if self._history and hour_ts < self._history[-1][0]:
            return False
        self._history.append((hour_ts, float(equity_usd)))
        return True

    def adjust_for_cashflow(self, delta_flow_usd: float) -> None:
        """Shift historical equity observations by external deposit/withdrawal flow so vol-targeting isn't distorted."""
        if not self._history or not np.isfinite(delta_flow_usd) or abs(delta_flow_usd) < 1e-9:
            return
        last_eq = self._history[-1][1]
        if last_eq <= 0.0:
            return
        # Multiplicatively rescale prior history so pre-transfer returns stay identical and the
        # post-transfer equity observation produces 0% fake return from the transfer itself.
        new_base = max(1e-6, last_eq + float(delta_flow_usd))
        factor = new_base / last_eq
        self._history = deque(((ts, max(1e-6, eq * factor)) for ts, eq in self._history), maxlen=self._history.maxlen)

    def estimate_annualized_vol(self) -> Optional[float]:
        """Compute strictly lagged EWMA annualized vol (or downside semi-vol) from completed hourly returns."""
        if self.mode == "none":
            return None
        if len(self._history) < self.min_periods + 1:
            return None
        ts_vals = np.array([t for t, _ in self._history], dtype=np.float64)
        eq_vals = np.array([e for _, e in self._history], dtype=np.float64)
        raw_rets = np.diff(eq_vals) / np.maximum(eq_vals[:-1], 1e-9)
        # Normalize multi-hour downtime/restart gaps to 1h-equivalent returns (r / sqrt(dt_hours))
        dt_hours = np.maximum(1.0, np.diff(ts_vals) / 3600.0)
        rets = raw_rets / np.sqrt(dt_hours)
        if len(rets) < self.min_periods:
            return None
        if self.mode == "downside_ewma":
            # Downside-only semi-variance: 2 * E[min(r, 0)^2] matches variance under symmetry, never punishes upside
            neg_sq = pd.Series(np.minimum(rets, 0.0) ** 2, dtype=np.float64)
            ewma_var = 2.0 * neg_sq.ewm(halflife=self.halflife_hours, min_periods=self.min_periods).mean().iloc[-1]
        else:
            ret_sq = pd.Series(rets ** 2, dtype=np.float64)
            ewma_var = ret_sq.ewm(halflife=self.halflife_hours, min_periods=self.min_periods).mean().iloc[-1]
        if not np.isfinite(ewma_var):
            return None
        ann_vol = float(np.sqrt(max(ewma_var, 1e-10) * 8760.0))
        self._last_est_ann_vol = ann_vol
        return ann_vol

    def compute_scale(self, raw_gross_lev: float, now_s: Optional[float] = None) -> float:
        """Return causal multiplier clamped to ``[min_scale, max_scale]`` AND ``max_gross_lev / raw_gross_lev``."""
        if self.mode == "none" or self.target_vol <= 0.0:
            raw_scale = 1.0
        elif self.rebal_hours > 1 and now_s is not None:
            bucket = int(now_s) // (self.rebal_hours * 3600)
            if self._last_vol_scale_bucket != bucket:
                est_vol = self.estimate_annualized_vol()
                self._cached_vol_scale = (
                    float(np.clip(self.target_vol / est_vol, self.min_scale, self.max_scale))
                    if est_vol is not None
                    else 1.0
                )
                self._last_vol_scale_bucket = bucket
            raw_scale = self._cached_vol_scale
        else:
            est_vol = self.estimate_annualized_vol()
            raw_scale = (
                float(np.clip(self.target_vol / est_vol, self.min_scale, self.max_scale))
                if est_vol is not None
                else 1.0
            )

        if raw_gross_lev > 1e-9 and self.max_gross_lev > 0.0:
            lev_cap_mult = min(1.0, self.max_gross_lev / raw_gross_lev)
            scale = min(raw_scale, lev_cap_mult)
        else:
            scale = raw_scale

        self._last_scale = float(scale)
        return float(scale)

    @property
    def last_scale(self) -> float:
        return self._last_scale

    @property
    def last_est_ann_vol(self) -> Optional[float]:
        return self._last_est_ann_vol

    def export_state(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "history": [[int(t), float(e)] for t, e in self._history],
            "last_scale": float(self._last_scale),
            "last_est_ann_vol": self._last_est_ann_vol,
            "cached_vol_scale": float(self._cached_vol_scale),
            "last_vol_scale_bucket": self._last_vol_scale_bucket,
        }

    def import_state(self, state: Dict[str, Any]) -> None:
        if not state:
            return
        hist = state.get("history") or []
        self._history.clear()
        for row in hist:
            if isinstance(row, (list, tuple)) and len(row) == 2:
                try:
                    t_i, e_f = int(row[0]), float(row[1])
                    if e_f > 0.0 and np.isfinite(e_f):
                        self._history.append((t_i, e_f))
                except (TypeError, ValueError):
                    continue
        saved_mode = state.get("mode", "full_ewma")
        if saved_mode != self.mode:
            logger.info(
                "EwmaVolTargetController mode changed (saved=%s -> cur=%s); preserving %d equity samples and resetting cached scale",
                saved_mode, self.mode, len(self._history),
            )
            self._cached_vol_scale = 1.0
            self._last_vol_scale_bucket = None
            self._last_est_ann_vol = None
            self._last_scale = 1.0
            return
        if state.get("last_scale") is not None:
            self._last_scale = float(state["last_scale"])
        if state.get("last_est_ann_vol") is not None:
            self._last_est_ann_vol = float(state["last_est_ann_vol"])
        if state.get("cached_vol_scale") is not None:
            self._cached_vol_scale = float(state["cached_vol_scale"])
        if state.get("last_vol_scale_bucket") is not None:
            self._last_vol_scale_bucket = int(state["last_vol_scale_bucket"])


V10_STRUCT_SLOW_FACTORS: Dict[str, float] = {
    "mom_240": 1.0,
    "bab": 0.8,
    "neg_skew_168": 0.6,
    "low_downvol_336": 0.8,
    "fund_168": 0.8,
    "adr_act": 0.8,
}

V10_PERP_CARRY_FACTORS: Dict[str, float] = {
    "fund_72": 0.45,
    "fund_24": 0.25,
    "basis_24": 0.30,
}

V10_CROWD_CONTRA_FACTORS: Dict[str, float] = {
    "crowd_glob_168": 0.5,
    "crowd_top_72": 0.5,
}

SUPPORTED_CONTINUOUS_XSEC_FACTORS = frozenset({
    "mom_240",
    "bab",
    "neg_skew_168",
    "low_downvol_336",
    "fund_168",
    "fund_72",
    "fund_24",
    "basis_24",
    "adr_act",
    "crowd_glob_168",
    "crowd_top_72",
})


class ContinuousXsecEngine:
    """Strictly causal continuous soft-rank dual-neutral staggered XSEC engine.

    Matches the exact math of ``_continuous_xsec_tranches`` used in V8/V10 research:
      - 14d BTC beta clipped to [0.0, 2.5], residual ``eps = r - beta * r_btc``
      - Top/bottom ``k = min(top_n, len(order)//2)`` eligible coins per tranche
      - Soft weights ``max(|z|, 0.15) / vol_14d`` normalized to ``0.5 * gross_lev`` per side
      - Exact dollar-neutral & BTC-beta-neutral projection (``_apply_dual_projection``)
      - Per-tranche deadband hysteresis (``same_sign & |raw - cur| < deadband * max(|cur|, 1e-6)``)
      - Equal average across all staggered tranches
    """

    def __init__(
        self,
        *,
        factor_weights: Dict[str, float],
        max_univ: int = 28,
        top_n: int = 8,
        deadband: float = 0.25,
        rebal_hours: int = 24,
        phases: Sequence[int] = (0, 6, 12, 18),
        gross_lev: float = 1.0,
    ) -> None:
        cleaned = {str(k): float(v) for k, v in factor_weights.items() if float(v) > 0.0}
        if not cleaned:
            raise ValueError("factor_weights must contain at least one positive weight")
        unknown = sorted(set(cleaned.keys()) - SUPPORTED_CONTINUOUS_XSEC_FACTORS)
        if unknown:
            raise ValueError(f"Unsupported ContinuousXsecEngine factor(s): {unknown}")
        self.factor_weights: Dict[str, float] = cleaned
        self.max_univ = int(max_univ)
        self.top_n = max(1, int(top_n))
        self.deadband = float(deadband)
        self.rebal_hours = max(1, int(rebal_hours))
        self.phases: Tuple[int, ...] = tuple(int(p) for p in phases)
        self.gross_lev = float(gross_lev)

        # Per-tranche live state
        self._last_w: Dict[int, Dict[str, float]] = {p: {} for p in self.phases}
        self._last_hour_processed: Dict[int, Optional[int]] = {p: None for p in self.phases}
        self._avg_weights: Dict[str, float] = {}

    def _config_sig(self) -> str:
        fw_items = ",".join(f"{k}:{self.factor_weights[k]:.6g}" for k in sorted(self.factor_weights.keys()))
        ph_str = ",".join(str(p) for p in self.phases)
        return (
            f"c|u={self.max_univ}|n={self.top_n}|db={self.deadband:.4g}|"
            f"r={self.rebal_hours}|p={ph_str}|g={self.gross_lev:.4g}|fw={fw_items}"
        )

    @property
    def current_weights(self) -> Dict[str, float]:
        return dict(self._avg_weights)

    def clear_weights(self) -> None:
        self._avg_weights = {}

    def _rebalance_tranche_row(
        self,
        ph: int,
        cols: List[str],
        sc_row: np.ndarray,
        vol_row: np.ndarray,
        beta_row: np.ndarray,
        elig_row: np.ndarray,
    ) -> None:
        ok_idx = np.where(elig_row & np.isfinite(sc_row) & np.isfinite(vol_row))[0]
        n_c = len(cols)
        prev_w_map = self._last_w[ph]
        cur = np.array([prev_w_map.get(c, 0.0) for c in cols], dtype=np.float64)

        if len(ok_idx) < max(6, self.top_n):
            self._last_w[ph] = {}
            return

        order = ok_idx[np.argsort(-sc_row[ok_idx])]
        k = min(self.top_n, len(order) // 2)
        long_i = order[:k]
        short_i = order[-k:]

        raw = np.zeros(n_c, dtype=np.float64)
        z_l = np.maximum(sc_row[long_i], 0.15)
        z_s = np.maximum(-sc_row[short_i], 0.15)
        iv_l = 1.0 / np.maximum(vol_row[long_i], 1e-4)
        iv_s = 1.0 / np.maximum(vol_row[short_i], 1e-4)
        wl = z_l * iv_l
        ws = z_s * iv_s
        wl /= max(float(wl.sum()), 1e-12)
        ws /= max(float(ws.sum()), 1e-12)
        raw[long_i] = 0.5 * self.gross_lev * wl
        raw[short_i] = -0.5 * self.gross_lev * ws

        raw = _apply_dual_projection(raw, beta_row)
        same_sign = (raw * cur) > 0
        keep_old = same_sign & (np.abs(raw - cur) < self.deadband * np.maximum(np.abs(cur), 1e-6))
        new_w = np.where(keep_old, cur, raw)
        self._last_w[ph] = {cols[j]: float(new_w[j]) for j in range(n_c) if abs(new_w[j]) > 1e-12}

    def update(self, panel: Dict[str, Any], *, allowed_pairs: Optional[Sequence[str]] = None) -> Dict[str, float]:
        """Update tranche weights from a strictly causal completed-1H-bar panel."""
        ret: pd.DataFrame = panel["ret"]
        qvol: pd.DataFrame = panel["qvol"]
        fund_rate: pd.DataFrame = panel["fund_rate"]
        idx: pd.DatetimeIndex = panel["index"]
        if len(idx) < 721 or "BTC-USDT" not in ret.columns:
            return dict(self._avg_weights)

        cols = [p for p in (allowed_pairs if allowed_pairs is not None else list(ret.columns)) if p in ret.columns]
        if len(cols) < max(6, self.top_n):
            return dict(self._avg_weights)

        R = ret[cols].fillna(0.0)
        QV = qvol[cols]
        FR = fund_rate[cols].fillna(0.0)

        r_btc = ret["BTC-USDT"].fillna(0.0)
        var_btc_14d = r_btc.rolling(336, min_periods=120).var(ddof=0).clip(lower=1e-8)
        beta_dict: Dict[str, pd.Series] = {}
        for c in cols:
            if c == "BTC-USDT":
                beta_dict[c] = pd.Series(1.0, index=idx, dtype=np.float64)
            else:
                cov_c = R[c].rolling(336, min_periods=120).cov(r_btc)
                beta_dict[c] = (cov_c / var_btc_14d).clip(0.0, 2.5).fillna(1.0)
        beta_df = pd.DataFrame(beta_dict, index=idx)[cols]

        eps = R.sub(beta_df.mul(r_btc, axis=0))
        eps_std_120 = eps.rolling(120, min_periods=72).std(ddof=0).clip(lower=1e-5)
        eps_std_336 = eps.rolling(336, min_periods=120).std(ddof=0).clip(lower=1e-5)
        vol_14d = R.rolling(336, min_periods=120).std(ddof=0).clip(lower=1e-4)
        qv_30d = QV.rolling(720, min_periods=600).mean()
        valid_liq = qv_30d.notna() & vol_14d.notna() & eps_std_120.notna()

        if allowed_pairs is None:
            rk_liq = qv_30d.rank(axis=1, ascending=False, method="first")
            elig = valid_liq & (rk_liq <= self.max_univ)
        else:
            elig = valid_liq

        prem_raw = panel.get("prem")
        PR = (
            prem_raw[cols]
            if (isinstance(prem_raw, pd.DataFrame) and all(c in prem_raw.columns for c in cols))
            else pd.DataFrame(np.nan, index=idx, columns=cols)
        )

        # Check if crowd factors are requested but crowd matrices are empty/stale
        needs_crowd = any(k.startswith("crowd_") for k in self.factor_weights)
        if needs_crowd:
            cg_raw = panel.get("crowd_glob_ls")
            ct_raw = panel.get("crowd_top_acc_ls")
            has_cg = isinstance(cg_raw, pd.DataFrame) and len(cg_raw) > 0 and cg_raw.reindex(index=idx, columns=cols).notna().any().any()
            has_ct = isinstance(ct_raw, pd.DataFrame) and len(ct_raw) > 0 and ct_raw.reindex(index=idx, columns=cols).notna().any().any()
            if not (has_cg or has_ct):
                self._avg_weights = {}
                return {}

        w_tot = sum(abs(v) for v in self.factor_weights.values())
        score_acc = pd.DataFrame(0.0, index=idx, columns=cols)
        for fk, wt in self.factor_weights.items():
            if fk == "mom_240":
                raw_f = eps.rolling(240, min_periods=120).sum() / (eps_std_336 * np.sqrt(240.0))
            elif fk == "bab":
                raw_f = -beta_df
            elif fk == "neg_skew_168":
                raw_f = -eps.rolling(168, min_periods=72).skew()
            elif fk == "low_downvol_336":
                down_vol = np.sqrt(eps.clip(upper=0.0).pow(2).rolling(336, min_periods=120).mean()).clip(lower=1e-5)
                raw_f = -np.log(down_vol)
            elif fk == "fund_168":
                raw_f = -FR.rolling(168, min_periods=72).mean() * 1e4
            elif fk == "fund_72":
                raw_f = -FR.rolling(72, min_periods=24).mean() * 1e4
            elif fk == "fund_24":
                raw_f = -FR.rolling(24, min_periods=12).mean() * 1e4
            elif fk == "basis_24":
                raw_f = -PR.rolling(24, min_periods=12).mean() * 1e4
            elif fk == "adr_act":
                adr_raw = panel.get("adr_act_14d")
                raw_f = (
                    adr_raw.reindex(index=idx, columns=cols)
                    if (isinstance(adr_raw, pd.DataFrame) and len(adr_raw) > 0)
                    else pd.DataFrame(np.nan, index=idx, columns=cols)
                )
            elif fk == "crowd_glob_168":
                cg_raw = panel.get("crowd_glob_ls")
                if isinstance(cg_raw, pd.DataFrame) and len(cg_raw) > 0:
                    gl = cg_raw.reindex(index=idx, columns=cols).clip(lower=1e-4)
                    raw_f = (-np.log(gl)).rolling(168, min_periods=84).mean()
                else:
                    raw_f = pd.DataFrame(np.nan, index=idx, columns=cols)
            elif fk == "crowd_top_72":
                ct_raw = panel.get("crowd_top_acc_ls")
                if isinstance(ct_raw, pd.DataFrame) and len(ct_raw) > 0:
                    ta = ct_raw.reindex(index=idx, columns=cols).clip(lower=1e-4)
                    raw_f = (-np.log(ta)).rolling(72, min_periods=36).mean()
                else:
                    raw_f = pd.DataFrame(np.nan, index=idx, columns=cols)
            else:
                raise ValueError(f"Unsupported ContinuousXsecEngine factor: {fk}")
            z_f = _zscore_rows(raw_f.where(elig))
            score_acc = score_acc + z_f.fillna(0.0) * (wt / w_tot)
        score = score_acc.where(elig)

        score_v = score.to_numpy(dtype=np.float64)
        vol_v = vol_14d.to_numpy(dtype=np.float64)
        beta_v = beta_df.to_numpy(dtype=np.float64)
        elig_v = elig.to_numpy(dtype=bool)
        utc_hours = _utc_hours_from_index(idx)
        n_t = len(idx)

        for ph in self.phases:
            last_h = self._last_hour_processed[ph]
            start_t = 720 if last_h is None else int(np.searchsorted(utc_hours, last_h, side="right"))
            for t in range(max(720, start_t), n_t):
                h_t = int(utc_hours[t])
                if (h_t - ph) % self.rebal_hours == 0:
                    self._rebalance_tranche_row(ph, cols, score_v[t], vol_v[t], beta_v[t], elig_v[t])
                self._last_hour_processed[ph] = h_t

        n_ph = float(len(self.phases))
        combined: Dict[str, float] = {}
        for ph in self.phases:
            for pair, w in self._last_w[ph].items():
                combined[pair] = combined.get(pair, 0.0) + w / n_ph
        self._avg_weights = {p: w for p, w in combined.items() if abs(w) > 1e-12}
        return dict(self._avg_weights)

    def export_state(self) -> Dict[str, Any]:
        return {
            "config_sig": self._config_sig(),
            "last_w": {str(p): dict(v) for p, v in self._last_w.items()},
            "last_hour_processed": {str(p): v for p, v in self._last_hour_processed.items()},
            "avg_weights": dict(self._avg_weights),
        }

    def import_state(self, state: Dict[str, Any]) -> None:
        if not state:
            return
        cur_sig = self._config_sig()
        saved_sig = state.get("config_sig")
        if saved_sig != cur_sig:
            logger.info(
                "ContinuousXsecEngine config changed (saved=%s -> cur=%s); discarding stale tranche state for clean replay",
                saved_sig, cur_sig,
            )
            return
        for ph in self.phases:
            ks = str(ph)
            if ks in (state.get("last_w") or {}):
                self._last_w[ph] = {str(k): float(v) for k, v in state["last_w"][ks].items()}
            if ks in (state.get("last_hour_processed") or {}):
                val = state["last_hour_processed"][ks]
                self._last_hour_processed[ph] = int(val) if val is not None else None
        if isinstance(state.get("avg_weights"), dict):
            self._avg_weights = {str(k): float(v) for k, v in state["avg_weights"].items()}


class ErcRiskParityController:
    """Strictly causal 45d downside-EWMA Equal Risk Contribution (ERC) sleeve allocator.

    Matches ``scripts/exp_v10/r2_v10_portfolio.py``:
      - Tracks hourly returns per sleeve (append-only, ``shift(1)`` causal).
      - Annualized downside EWMA volatility:
        ``dv = sqrt(2.0 * EWM(min(r, 0)^2, halflife=max(24, halflife_days*24)) * 8760)``
      - Active sleeves (``dv > active_vol_thresh`` and ``>= min_periods`` obs) get
        ``inv_v = 1 / max(dv, vol_floor)`` normalized by active mean, clipped to ``[min_mult, max_mult]``.
      - Inactive / warming-up sleeves keep multiplier ``1.0``.
      - Multipliers update strictly on ``utc_hour % rebal_hours == 0``.
    """

    def __init__(
        self,
        sleeves: Sequence[str],
        *,
        halflife_days: float = 45.0,
        rebal_hours: int = 24,
        min_periods: int = 72,
        min_mult: float = 0.5,
        max_mult: float = 1.8,
        vol_floor: float = 0.02,
        active_vol_thresh: float = 0.015,
    ) -> None:
        self.sleeves: List[str] = list(dict.fromkeys(str(s) for s in sleeves))
        self.halflife_days = float(halflife_days)
        self.rebal_hours = max(1, int(rebal_hours))
        self.min_periods = max(1, int(min_periods))
        self.min_mult = float(min_mult)
        self.max_mult = float(max_mult)
        self.vol_floor = float(vol_floor)
        self.active_vol_thresh = float(active_vol_thresh)

        self._halflife_h = max(24.0, self.halflife_days * 24.0)
        self._alpha = 1.0 - float(np.exp(-np.log(2.0) / self._halflife_h))
        # Per-sleeve EWM variance state computed strictly from past completed hours
        self._down_var: Dict[str, float] = {s: 0.0 for s in self.sleeves}
        self._obs_count: Dict[str, int] = {s: 0 for s in self.sleeves}
        self._down_vol: Dict[str, Optional[float]] = {s: None for s in self.sleeves}
        self._multipliers: Dict[str, float] = {s: 1.0 for s in self.sleeves}
        self._last_hour: Optional[int] = None

    @property
    def multipliers(self) -> Dict[str, float]:
        return dict(self._multipliers)

    @property
    def downside_vols(self) -> Dict[str, Optional[float]]:
        return dict(self._down_vol)

    def _compute_target_multipliers(self) -> Dict[str, float]:
        inv_v: Dict[str, float] = {}
        for s in self.sleeves:
            n = self._obs_count.get(s, 0)
            dv = self._down_vol.get(s)
            if n >= self.min_periods and dv is not None and dv > self.active_vol_thresh:
                inv_v[s] = 1.0 / max(dv, self.vol_floor)
        if not inv_v:
            return {s: 1.0 for s in self.sleeves}
        mean_inv = float(np.mean(list(inv_v.values())))
        if mean_inv <= 0.0 or not np.isfinite(mean_inv):
            return {s: 1.0 for s in self.sleeves}
        out: Dict[str, float] = {}
        for s in self.sleeves:
            if s in inv_v:
                raw = inv_v[s] / mean_inv
                out[s] = float(np.clip(raw, self.min_mult, self.max_mult))
            else:
                out[s] = 1.0
        return out

    def record_hourly_returns(self, utc_hour: int, sleeve_returns: Dict[str, float]) -> Dict[str, float]:
        """Update multipliers strictly causally using prior hours, then ingest ``utc_hour`` returns."""
        h = int(utc_hour)
        if self._last_hour is not None and h <= self._last_hour:
            return dict(self._multipliers)

        # Step 1 (shift(1) causal): rebalance multipliers using ONLY observations prior to utc_hour
        if (h % self.rebal_hours) == 0:
            self._multipliers = self._compute_target_multipliers()

        # Step 2: ingest completed hour's returns into downside EWMA variance state
        a = self._alpha
        for s in self.sleeves:
            r = float(sleeve_returns.get(s, 0.0))
            if not np.isfinite(r):
                r = 0.0
            d2 = 2.0 * (min(r, 0.0) ** 2)
            prev_n = self._obs_count.get(s, 0)
            if prev_n == 0:
                new_var = d2
            else:
                new_var = (1.0 - a) * self._down_var.get(s, 0.0) + a * d2
            self._down_var[s] = float(new_var)
            self._obs_count[s] = prev_n + 1
            self._down_vol[s] = float(np.sqrt(max(0.0, new_var) * 8760.0))

        self._last_hour = h
        return dict(self._multipliers)

    def export_state(self) -> Dict[str, Any]:
        return {
            "last_hour": self._last_hour,
            "down_var": {s: float(self._down_var.get(s, 0.0)) for s in self.sleeves},
            "obs_count": {s: int(self._obs_count.get(s, 0)) for s in self.sleeves},
            "down_vol": {s: self._down_vol.get(s) for s in self.sleeves},
            "multipliers": {s: float(self._multipliers.get(s, 1.0)) for s in self.sleeves},
        }

    def import_state(self, state: Dict[str, Any]) -> None:
        if not isinstance(state, dict):
            return
        lh = state.get("last_hour")
        self._last_hour = int(lh) if lh is not None else None
        for s in self.sleeves:
            if s in (state.get("down_var") or {}):
                self._down_var[s] = float(state["down_var"][s])
            if s in (state.get("obs_count") or {}):
                self._obs_count[s] = int(state["obs_count"][s])
            if s in (state.get("down_vol") or {}):
                dv = state["down_vol"][s]
                self._down_vol[s] = float(dv) if dv is not None else None
            if s in (state.get("multipliers") or {}):
                self._multipliers[s] = float(np.clip(float(state["multipliers"][s]), self.min_mult, self.max_mult))
