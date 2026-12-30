"""Standardized quantitative research, causality audit, and bootstrap toolkit.

Provides:
- ``assert_causal_truncation``: strict zero-lookahead check via input truncation.
- ``compute_perf_metrics``: annualized return/risk/drawdown/monthly stats.
- ``block_bootstrap_compare``: stationary/block paired bootstrap comparing Sharpe & Calmar.
- ``ExperimentRegistry``: append-only JSONL registry for reproducible research runs.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd


def assert_causal_truncation(
    signal_fn: Callable[[pd.DataFrame], Union[pd.Series, pd.DataFrame]],
    df: pd.DataFrame,
    cut_idx: Optional[int] = None,
    atol: float = 1e-10,
) -> float:
    """Assert that ``signal_fn`` has zero lookahead bias at ``cut_idx``.

    Computes ``full = signal_fn(df)`` and ``trunc = signal_fn(df.iloc[:cut_idx])``,
    then verifies ``max(|full[:cut_idx] - trunc|) <= atol`` (treating paired NaNs
    as equal).

    Returns:
        The maximum absolute difference observed across the truncated prefix.

    Raises:
        AssertionError: If shapes mismatch, NaN masks differ, or ``max_diff > atol``.
    """
    if cut_idx is None:
        cut_idx = max(1, int(len(df) * 0.7))
    if cut_idx <= 0 or cut_idx > len(df):
        raise ValueError(f"cut_idx must be in [1, {len(df)}], got {cut_idx}")

    full = signal_fn(df)
    trunc = signal_fn(df.iloc[:cut_idx].copy())

    full_slice = full.iloc[:cut_idx]
    if isinstance(full_slice, pd.Series) and isinstance(trunc, pd.Series):
        a = full_slice.to_numpy(dtype=np.float64, na_value=np.nan)
        b = trunc.to_numpy(dtype=np.float64, na_value=np.nan)
    elif isinstance(full_slice, pd.DataFrame) and isinstance(trunc, pd.DataFrame):
        if list(full_slice.columns) != list(trunc.columns):
            raise AssertionError(
                f"Column mismatch under truncation: {list(full_slice.columns)} != {list(trunc.columns)}"
            )
        a = full_slice.to_numpy(dtype=np.float64, na_value=np.nan)
        b = trunc.to_numpy(dtype=np.float64, na_value=np.nan)
    else:
        raise TypeError("signal_fn must consistently return a pandas Series or DataFrame")

    if a.shape != b.shape:
        raise AssertionError(f"Shape mismatch under truncation: {a.shape} != {b.shape}")

    nan_a = np.isnan(a)
    nan_b = np.isnan(b)
    if not np.array_equal(nan_a, nan_b):
        diff_cnt = int(np.sum(nan_a != nan_b))
        raise AssertionError(f"Lookahead detected: NaN mask differs at {diff_cnt} positions before cut_idx={cut_idx}")

    valid = ~nan_a
    if not np.any(valid):
        return 0.0
    max_diff = float(np.max(np.abs(a[valid] - b[valid])))
    if max_diff > atol:
        raise AssertionError(
            f"Lookahead detected: max_diff={max_diff:.3e} > atol={atol:.3e} (cut_idx={cut_idx})"
        )
    return max_diff


def compute_perf_metrics(
    returns: pd.Series,
    periods_per_year: float = 365.0,
) -> Dict[str, Any]:
    """Compute standardized performance metrics from a periodic simple-return series."""
    r = pd.Series(returns).dropna().astype(np.float64)
    if len(r) < 2:
        return {
            "n_obs": int(len(r)),
            "cagr": 0.0,
            "ann_vol": 0.0,
            "sharpe": 0.0,
            "sortino": 0.0,
            "max_dd": 0.0,
            "calmar": 0.0,
            "total_return": 0.0,
            "monthly_win_rate": 0.0,
            "worst_month": 0.0,
            "ret_2022": None,
        }

    arr = r.to_numpy(dtype=np.float64)
    eq = np.cumprod(1.0 + np.clip(arr, -0.9999, None))
    total_ret = float(eq[-1] - 1.0)
    years = max(len(arr) / float(periods_per_year), 1e-9)
    cagr = float(eq[-1] ** (1.0 / years) - 1.0) if eq[-1] > 0 else -1.0

    mean_r = float(np.mean(arr))
    std_r = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    ann_vol = float(std_r * math.sqrt(periods_per_year))
    sharpe = float((mean_r / std_r) * math.sqrt(periods_per_year)) if std_r > 1e-12 else 0.0

    down = np.minimum(arr, 0.0)
    down_std = float(math.sqrt(np.mean(down * down)))
    sortino = float((mean_r / down_std) * math.sqrt(periods_per_year)) if down_std > 1e-12 else 0.0

    peak = np.maximum.accumulate(np.insert(eq, 0, 1.0))[1:]
    dd = (peak - eq) / np.maximum(peak, 1e-12)
    max_dd = float(np.max(dd)) if len(dd) else 0.0
    calmar = float(cagr / max_dd) if max_dd > 1e-12 else 0.0

    monthly_win_rate = 0.0
    worst_month = 0.0
    ret_2022: Optional[float] = None
    if isinstance(r.index, pd.DatetimeIndex):
        m_ret = (1.0 + r).resample("ME").prod() - 1.0
        m_ret = m_ret.dropna()
        if len(m_ret) > 0:
            monthly_win_rate = float((m_ret > 0).mean())
            worst_month = float(m_ret.min())
        r_2022 = r[r.index.year == 2022]
        if len(r_2022) >= 20:
            ret_2022 = float(np.prod(1.0 + r_2022.to_numpy(dtype=np.float64)) - 1.0)

    return {
        "n_obs": int(len(r)),
        "total_return": round(total_ret, 6),
        "cagr": round(cagr, 6),
        "ann_vol": round(ann_vol, 6),
        "sharpe": round(sharpe, 4),
        "sortino": round(sortino, 4),
        "max_dd": round(max_dd, 6),
        "calmar": round(calmar, 4),
        "monthly_win_rate": round(monthly_win_rate, 4),
        "worst_month": round(worst_month, 6),
        "ret_2022": round(ret_2022, 6) if ret_2022 is not None else None,
    }


def _vec_sharpe(mat: np.ndarray, periods_per_year: float) -> np.ndarray:
    mean = np.mean(mat, axis=1)
    std = np.std(mat, axis=1, ddof=1)
    out = np.zeros_like(mean)
    ok = std > 1e-12
    out[ok] = (mean[ok] / std[ok]) * math.sqrt(periods_per_year)
    return out


def _vec_calmar(mat: np.ndarray, periods_per_year: float) -> np.ndarray:
    n_obs = mat.shape[1]
    years = max(n_obs / float(periods_per_year), 1e-9)
    eq = np.cumprod(1.0 + np.clip(mat, -0.9999, None), axis=1)
    cagr = np.power(np.maximum(eq[:, -1], 1e-12), 1.0 / years) - 1.0
    peaks = np.maximum.accumulate(eq, axis=1)
    peaks = np.maximum(peaks, 1.0)
    dd = (peaks - eq) / peaks
    max_dd = np.max(dd, axis=1)
    out = np.zeros_like(cagr)
    ok = max_dd > 1e-12
    out[ok] = cagr[ok] / max_dd[ok]
    return out


def block_bootstrap_compare(
    cand: pd.Series,
    base: pd.Series,
    block_size: int = 28,
    n_boot: int = 5000,
    seed: int = 42,
    periods_per_year: float = 365.0,
) -> Dict[str, Any]:
    """Paired circular block bootstrap comparing ``cand`` vs ``base`` returns."""
    aligned = pd.concat(
        [pd.Series(cand, name="cand").astype(np.float64), pd.Series(base, name="base").astype(np.float64)],
        axis=1,
    ).dropna()
    n = len(aligned)
    if n < max(10, block_size):
        raise ValueError(f"Insufficient aligned observations for block bootstrap: n={n}, block_size={block_size}")

    c = aligned["cand"].to_numpy(dtype=np.float64)
    b = aligned["base"].to_numpy(dtype=np.float64)

    rng = np.random.default_rng(seed)
    n_blocks = int(math.ceil(n / float(block_size)))
    offsets = np.arange(block_size, dtype=np.int64)

    batch_size = min(n_boot, 1000)
    d_sr_parts: List[np.ndarray] = []
    d_cal_parts: List[np.ndarray] = []
    done = 0
    while done < n_boot:
        m = min(batch_size, n_boot - done)
        starts = rng.integers(0, n, size=(m, n_blocks))
        idx = (starts[:, :, None] + offsets[None, None, :]) % n
        idx = idx.reshape(m, n_blocks * block_size)[:, :n]
        c_mat = c[idx]
        b_mat = b[idx]
        d_sr_parts.append(_vec_sharpe(c_mat, periods_per_year) - _vec_sharpe(b_mat, periods_per_year))
        d_cal_parts.append(_vec_calmar(c_mat, periods_per_year) - _vec_calmar(b_mat, periods_per_year))
        done += m

    d_sr = np.concatenate(d_sr_parts)
    d_cal = np.concatenate(d_cal_parts)
    lo, hi = np.percentile(d_sr, [2.5, 97.5])
    return {
        "n_obs": int(n),
        "block_size": int(block_size),
        "n_boot": int(n_boot),
        "p_beat_sharpe": round(float(np.mean(d_sr > 0.0)), 4),
        "delta_sr_mean": round(float(np.mean(d_sr)), 4),
        "delta_sr_ci95": [round(float(lo), 4), round(float(hi), 4)],
        "p_beat_calmar": round(float(np.mean(d_cal > 0.0)), 4),
    }


class ExperimentRegistry:
    """Append-only JSONL registry for reproducible quant experiments."""

    def __init__(self, path: Union[str, Path] = "data/exp_v12/registry.jsonl") -> None:
        self.path = Path(path)

    def log(
        self,
        *,
        name: str,
        track: str,
        metrics: Dict[str, Any],
        params: Optional[Dict[str, Any]] = None,
        status: str = "completed",
        notes: str = "",
        causal_max_diff: Optional[float] = None,
    ) -> Dict[str, Any]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        record: Dict[str, Any] = {
            "ts": round(time.time(), 3),
            "name": str(name),
            "track": str(track),
            "status": str(status),
            "causal_max_diff": causal_max_diff,
            "params": params or {},
            "metrics": metrics,
            "notes": str(notes),
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def load_all(self, track: Optional[str] = None) -> List[Dict[str, Any]]:
        if not self.path.exists():
            return []
        rows: List[Dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if track is None or obj.get("track") == track:
                    rows.append(obj)
        return rows
