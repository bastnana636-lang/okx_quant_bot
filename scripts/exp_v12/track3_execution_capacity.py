"""Track 3 (V12): Capacity Wall Audit (35 wide_universe coins) & Local SQLite Execution TCA.

Reads:
- data/exp_v5/public/*-1h-*.zip (last 6 months per coin for realistic liquidity snapshot)
- data/conf_okx_multi.sqlite (real historical TradeFill, FundingPayment, Order, OrderStatus)

Saves:
- data/exp_v12/track3_results.json
- scripts/exp_v12/track3_capacity.png
"""

from __future__ import annotations

import io
import json
import sqlite3
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nabot.execution.smart_tca import CapacityModel

D12 = ROOT / "data/exp_v12"
D12.mkdir(parents=True, exist_ok=True)
OUT_JSON = D12 / "track3_results.json"
OUT_PNG = ROOT / "scripts/exp_v12/track3_capacity.png"


def scan_universe_adv() -> Dict[str, Dict[str, float]]:
    """Compute recent 30d-median daily quote volume (USD) across wide_universe 1h zips."""
    pub = ROOT / "data/exp_v5/public"
    by_sym: Dict[str, List[Path]] = defaultdict(list)
    for p in sorted(pub.glob("*-1h-*.zip")):
        if p.name.startswith("future-"):
            continue
        sym = p.name.split("-1h-")[0]
        by_sym[sym].append(p)

    stats: Dict[str, Dict[str, float]] = {}
    for sym, paths in sorted(by_sym.items()):
        # Use monthly zips (last 6 months) to avoid tiny 1-day zips dominating median
        monthly = [p for p in paths if len(p.stem.split("-1h-")[-1]) == 7]
        recent = monthly[-3:] if monthly else paths[-30:]
        daily_vols: Dict[int, float] = defaultdict(float)
        closes: List[float] = []
        for zp in recent:
            try:
                with zipfile.ZipFile(zp) as zf:
                    name = zf.namelist()[0]
                    raw = zf.read(name).decode("utf-8", errors="ignore")
                    for line in raw.splitlines():
                        if not line or not line[0].isdigit():
                            continue
                        parts = line.split(",")
                        if len(parts) < 8:
                            continue
                        ts_raw = int(parts[0])
                        ts_ms = ts_raw // 1000 if ts_raw > 10**14 else ts_raw
                        day_key = ts_ms // 86_400_000
                        qvol = float(parts[7])
                        daily_vols[day_key] += qvol
                        closes.append(float(parts[4]))
            except Exception:
                continue
        if not daily_vols:
            continue
        vals = sorted(daily_vols.values())
        med_adv = float(np.median(vals))
        p10_adv = float(np.percentile(vals, 10))
        dvol_pct = 0.045
        if len(closes) >= 48:
            c_arr = np.array(closes[::24], dtype=np.float64)
            if len(c_arr) >= 5 and np.all(c_arr > 0):
                rets = np.diff(c_arr) / c_arr[:-1]
                dvol_pct = float(np.clip(np.std(rets), 0.015, 0.15))
        stats[sym] = {
            "median_adv_usd": round(med_adv, 0),
            "p10_adv_usd": round(p10_adv, 0),
            "est_daily_vol_pct": round(dvol_pct, 4),
        }
    return stats


def audit_local_sqlite() -> Dict[str, Any]:
    db_path = ROOT / "data/conf_okx_multi.sqlite"
    if not db_path.exists():
        return {"exists": False}
    con = sqlite3.connect(str(db_path))
    try:
        fills = con.execute(
            'SELECT symbol, trade_type, amount, price, trade_fee_in_quote FROM "TradeFill"'
        ).fetchall()
        total_vol = 0.0
        total_fee = 0.0
        by_sym: Dict[str, Dict[str, float]] = defaultdict(lambda: {"vol": 0.0, "fee": 0.0, "n": 0})
        scale = 1e6  # SQLite BIGINT fixed-point scale (1e6)
        for sym_name, _tt, amt, px, fee in fills:
            a = float(amt or 0.0) / scale
            p = float(px or 0.0) / scale
            f = float(fee or 0.0) / scale
            v = abs(a * p)
            total_vol += v
            total_fee += f
            s = by_sym[str(sym_name)]
            s["vol"] += v
            s["fee"] += f
            s["n"] += 1

        orders_total = con.execute('SELECT COUNT(*) FROM "Order"').fetchone()[0]
        order_statuses = dict(
            con.execute('SELECT status, COUNT(*) FROM "OrderStatus" GROUP BY status').fetchall()
        )
        funding_rows = con.execute(
            'SELECT COUNT(*), COALESCE(SUM(amount), 0.0) FROM "FundingPayment"'
        ).fetchone()

        fee_bps = (total_fee / total_vol * 10000.0) if total_vol > 0 else 0.0
        sym_list = []
        for sym, d in by_sym.items():
            sym_list.append({
                "symbol": sym,
                "fills": int(d["n"]),
                "volume_usd": round(d["vol"], 2),
                "fee_usd": round(d["fee"], 4),
                "eff_fee_bps": round(d["fee"] / d["vol"] * 10000.0, 2) if d["vol"] > 0 else 0.0,
            })
        sym_list.sort(key=lambda x: x["volume_usd"], reverse=True)

        return {
            "exists": True,
            "fills_count": len(fills),
            "total_volume_usd": round(total_vol, 2),
            "total_fee_usd": round(total_fee, 4),
            "effective_fee_bps": round(fee_bps, 2),
            "orders_total": int(orders_total),
            "order_statuses": order_statuses,
            "funding_count": int(funding_rows[0] or 0),
            "funding_net_usd": round(float(funding_rows[1] or 0.0), 4),
            "top_symbols": sym_list[:10],
        }
    finally:
        con.close()


def main() -> None:
    adv_stats = scan_universe_adv()
    adv_map = {k: v["median_adv_usd"] for k, v in adv_stats.items()}
    cm = CapacityModel(impact_coeff_k=0.25, default_daily_vol_pct=0.045, half_spread_bps=1.5)
    tiers = [10_000, 50_000, 100_000, 250_000, 500_000, 1_000_000, 2_500_000, 5_000_000]
    cap_rows = cm.evaluate_aum_tiers(
        adv_by_symbol=adv_map,
        aum_tiers_usd=tiers,
        xsec_gross_lev=1.30,
        daily_turnover_mult=0.35,
    )

    # Identify bottom-10 bottleneck coins by median ADV
    sorted_coins = sorted(adv_stats.items(), key=lambda kv: kv[1]["median_adv_usd"])
    bottlenecks = [{"symbol": k, **v} for k, v in sorted_coins[:10]]
    most_liquid = [{"symbol": k, **v} for k, v in sorted_coins[-5:][::-1]]

    # Find conservative AUM ceiling where avg slippage <= 5 bps or annual drag <= 10%
    rec_ceiling_usd = max(
        (r["aum_usd"] for r in cap_rows if r["avg_slippage_bps"] <= 5.0),
        default=tiers[0],
    )

    sqlite_audit = audit_local_sqlite()
    out = {
        "universe_count": len(adv_stats),
        "recommended_ceiling_5bps_usd": rec_ceiling_usd,
        "aum_tiers": cap_rows,
        "bottleneck_coins": bottlenecks,
        "most_liquid_coins": most_liquid,
        "local_sqlite_audit": sqlite_audit,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    # Chart
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    fig.patch.set_facecolor("#0f172a")
    for ax in axes:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#cbd5e1")
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.grid(True, color="#334155", alpha=0.4)

    xs = [r["aum_usd"] / 1000.0 for r in cap_rows]
    ys_avg = [r["avg_slippage_bps"] for r in cap_rows]
    ys_worst = [r["worst_slippage_bps"] for r in cap_rows]
    axes[0].plot(xs, ys_avg, marker="o", color="#38bdf8", label="Avg slippage (bps)")
    axes[0].plot(xs, ys_worst, marker="s", color="#f59e0b", label="Worst coin slippage (bps)")
    axes[0].axhline(5.0, color="#ef4444", linestyle="--", linewidth=1, label="5 bps stress ref")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("AUM ($k, log scale)", color="#cbd5e1")
    axes[0].set_ylabel("Est. Slippage (bps)", color="#cbd5e1")
    axes[0].set_title("V10 XSEC Capacity Wall (Square-Root Impact)", color="#f8fafc")
    axes[0].legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)

    bn_names = [b["symbol"].replace("USDT", "") for b in bottlenecks]
    bn_vals = [b["median_adv_usd"] / 1e6 for b in bottlenecks]
    axes[1].barh(bn_names, bn_vals, color="#f97316")
    axes[1].set_xlabel("Median Daily Quote Vol ($M)", color="#cbd5e1")
    axes[1].set_title("10 Lowest-Liquidity Bottleneck Coins", color="#f8fafc")

    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)

    print(f"=== TRACK 3 CAPACITY ({len(adv_stats)} coins) ===")
    print(f"Recommended AUM ceiling (avg slip <= 5bps): ${rec_ceiling_usd:,.0f}")
    for r in cap_rows:
        print(f"  AUM=${r['aum_usd']:>10,.0f} | order/coin=${r['per_coin_daily_order_usd']:>9,.2f} | avg={r['avg_slippage_bps']:>5.2f}bp | worst={r['worst_symbol']} {r['worst_slippage_bps']:>5.2f}bp | drag={r['est_annual_impact_drag_pct']:>5.2f}%/yr")
    print("\n=== BOTTLENECK COINS ===")
    for b in bottlenecks[:6]:
        print(f"  {b['symbol']:<12} med_ADV=${b['median_adv_usd']/1e6:>6.1f}M | p10=${b['p10_adv_usd']/1e6:>5.1f}M")
    print("\n=== LOCAL SQLITE AUDIT ===")
    print(json.dumps(sqlite_audit, indent=2))


if __name__ == "__main__":
    main()
