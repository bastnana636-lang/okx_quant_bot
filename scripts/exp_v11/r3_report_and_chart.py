"""Generate V11 executive comparison chart and markdown report (strictly isolated)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
D11 = ROOT / "data/exp_v11"
HERE = Path(__file__).resolve().parent


def main() -> int:
    r1 = json.loads((D11 / "r1_micro_dev.json").read_text(encoding="utf-8"))
    r1b = json.loads((D11 / "r1b_micro_dev.json").read_text(encoding="utf-8"))
    r2 = json.loads((D11 / "r2_cross_market.json").read_text(encoding="utf-8"))
    df = pd.read_csv(D11 / "r2_cross_market_daily.csv", index_col=0, parse_dates=True)
    df.index = pd.to_datetime(df.index, utc=True).normalize()

    # Build publication-quality 2x2 figure
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=140)
    fig.patch.set_facecolor("#0f1419")
    for ax in axes.flat:
        ax.set_facecolor("#161d26")
        ax.tick_params(colors="#cbd5e1", labelsize=9)
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.grid(True, color="#263140", alpha=0.6, linewidth=0.6)

    curves = [
        ("v10_mix_35x", "V10_Mix35x (Live)", "#94a3b8", "--", 1.5),
        ("v10_erc_35x", "V10_ERC35x (Baseline)", "#38bdf8", "-", 2.0),
        ("TW_75Crypto_25MA", "TW 75/25 (Low-DD)", "#22c55e", "-", 1.8),
        ("TW_85Crypto_45MA_VM", "TW 85/45 VM (SR 3.50)", "#f59e0b", "-", 2.2),
        ("TW_100Crypto_100MA_Ov", "TW 100/100 Overlay", "#e879f9", "-", 2.0),
    ]

    # (0,0) Log Equity Curves
    ax = axes[0, 0]
    for col, lbl, clr, ls, lw in curves:
        eq = (1.0 + df[col].fillna(0.0)).cumprod()
        ax.plot(df.index, eq, label=lbl, color=clr, linestyle=ls, linewidth=lw)
    ax.set_yscale("log")
    ax.set_title("5Y Total-Wealth Equity Curves (Log, 2022–2026)", color="#f8fafc", fontsize=11, fontweight="bold")
    ax.set_ylabel("Growth of $1 (log)", color="#cbd5e1")
    ax.legend(facecolor="#0f1419", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8, loc="upper left")

    # (0,1) Underwater Drawdown Curves
    ax = axes[0, 1]
    for col, lbl, clr, ls, lw in curves:
        eq = (1.0 + df[col].fillna(0.0)).cumprod()
        dd = (eq / eq.cummax() - 1.0) * 100.0
        ax.plot(df.index, dd, label=lbl, color=clr, linestyle=ls, linewidth=lw)
    ax.set_title("5Y Underwater Drawdowns (%)", color="#f8fafc", fontsize=11, fontweight="bold")
    ax.set_ylabel("Drawdown (%)", color="#cbd5e1")
    ax.axhline(-20.0, color="#ef4444", linestyle=":", linewidth=0.9, alpha=0.7)

    # (1,0) Correlation vs V10_ERC35x across regimes
    ax = axes[1, 0]
    corr_full = r2["correlations"]["full_5y"]["v10_erc_35x"]
    corr_22 = r2["correlations"]["bear_2022"]["v10_erc_35x"]
    corr_tail = r2["correlations"]["crypto_tail_10pct"]["v10_erc_35x"]
    keys = ["MA_TSMOM", "MA_Def_LO", "MA_Comp", "SPY"]
    x = np.arange(len(keys))
    w = 0.25
    ax.bar(x - w, [corr_full[k] for k in keys], width=w, color="#38bdf8", label="Full 5Y")
    ax.bar(x, [corr_22[k] for k in keys], width=w, color="#f97316", label="2022 Bear")
    ax.bar(x + w, [corr_tail[k] for k in keys], width=w, color="#ef4444", label="Crypto Tail 10%")
    ax.axhline(0.0, color="#e2e8f0", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(keys, color="#e2e8f0")
    ax.set_ylim(-0.20, 0.08)
    ax.set_title("Daily Correlation vs V10_ERC35x (Negative in ALL Regimes!)", color="#f8fafc", fontsize=11, fontweight="bold")
    ax.set_ylabel("Pearson Correlation", color="#cbd5e1")
    ax.legend(facecolor="#0f1419", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)

    # (1,1) Sharpe vs MaxDD Pareto Frontier
    ax = axes[1, 1]
    tw = r2["total_wealth_5y"]
    pts = [
        ("v10_mix_35x", "V10_Mix35x\n(Live)", "#94a3b8", (-8, -18)),
        ("v10_erc_35x", "V10_ERC35x", "#38bdf8", (-10, 8)),
        ("TW_75Crypto_25MA", "TW 75/25", "#22c55e", (-8, 8)),
        ("TW_60Crypto_40MA", "TW 60/40", "#4ade80", (6, -4)),
        ("TW_DownsideERC_1x", "ERC 1x\n(DD 5%)", "#2dd4bf", (6, -4)),
        ("TW_85Crypto_45MA_VM", "TW 85/45 VM\n(SR 3.50!)", "#f59e0b", (-28, 10)),
        ("TW_100Crypto_100MA_Ov", "TW 100/100\nOverlay", "#e879f9", (-34, -22)),
    ]
    for k, lbl, clr, offset in pts:
        st = tw[k]["total_5y"]
        ax.scatter(st["max_dd_pct"], st["sharpe"], s=110, color=clr, edgecolors="#f8fafc", linewidth=0.8, zorder=5)
        ax.annotate(lbl, (st["max_dd_pct"], st["sharpe"]), xytext=offset, textcoords="offset points", color="#e2e8f0", fontsize=8)
    ax.set_xlabel("5Y Max Drawdown (%)", color="#cbd5e1")
    ax.set_ylabel("5Y Sharpe Ratio", color="#cbd5e1")
    ax.set_title("5Y Risk–Reward Pareto Frontier (Top-Left = Better)", color="#f8fafc", fontsize=11, fontweight="bold")
    ax.set_xlim(2, 26)
    ax.set_ylim(2.95, 3.60)

    fig.suptitle(
        "V11 Cross-Market Research: Crypto V10_ERC35x + Global Multi-Asset ETFs (2016–2026 Causal)",
        color="#f8fafc", fontsize=14, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out_png = HERE / "comparison_v11.png"
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)

    # Write REPORT.md
    lines = [
        "# V11 双方向隔离研究简报（微观结构证伪 + 跨市场多元分散突破）",
        "",
        "> **研究日期**：2026-12-28  ",
        "> **严格隔离**：全部代码与数据位于 `scripts/exp_v11/` 与 `data/exp_v11/`，**零改动任何生产代码、未提交 Git**。现役加密货币实盘 `V10_Mix35x_Clean` 已在 GCloud 上线稳定运行（Commit `88659cc`），等待 2~4 周实盘样本。  ",
        "> **零未来函数核验**：全部 1H / 1D 因子通过截断因果测试（`max_diff = 0.00e+00 <= 1e-10`），Binance `metrics` 额外 `shift(1)`（总 `shift(2)`），5m 强平反抽按下一根 K 线开盘价成交，ETF 按 `shift(1)` 日频执行并计双边交易成本。",
        "",
        "![V11 跨市场组合净值、回撤、相关性与帕累托前沿](comparison_v11.png)",
        "",
        "---",
        "",
        "## 一、核心结论",
        "",
        "1. **Track 1（加密微观结构 / 订单流 / 5m 强平反抽）—— 诚实证伪**：",
        "   - 1H `taker_ls`（主动买卖比）与 OHLCV `CLV` 订单流失衡在**顺势和逆向两个方向、快慢窗口上全部扣费为负**，本质是高换手噪声（`128× ~ 585×`）。",
        "   - 5m 极端强平反抽（`v11_5m_liq_cascade`）确实存在**随冲击极端程度单调递增的毛边际**（`z≥3.0: +1.04bp` → `z≥4.0: +5.17bp` → `z≥4.5: +6.74bp`），与 V10 几乎零相关（`+0.035 ~ +0.101`），但在 Taker 5bp 费率下仍被吃光，**仅在纯 Maker 低费/返佣 + WebSocket 实时强平流下才具实战价值**。",
        "2. **Track 2（全球跨市场 20 ETFs 10 年分散组合）—— 统计学极显著突破！**：",
        "   - 仅用经典零调参的多资产趋势 + 财债金防卫轮动（`MA_Composite`，**2017–2021 FIT SR `+0.83` → 2022–2026 OOS SR `+0.80`，2022 股债双杀 `+1.0%`**）。",
        "   - 与 `v10_erc_35x` 的日收益相关性在**所有市场状态下均为负**：全 5 年 **`-0.114`**、2022 熊市 **`-0.034`**、币圈最差 10% 尾部日 **`-0.070`**。",
        "   - 叠加后，**所有配比方案在 28 天分块配对 Bootstrap（`N=5000`）上均以 `P = 97.9% ~ 99.7%` 显著击败单独 `v10_erc_35x`**：",
        "     - **降回撤旗舰 `TW_75Crypto_25MA`**：`MaxDD` **`22.38% → 17.30%`**，夏普 **`3.29 → 3.36`**，月胜率 **`81.7% → 83.3%`**（**`P(beat) = 99.7%`**）。",
        "     - **最高夏普旗舰 `TW_85Crypto_45MA_VM`**：`MaxDD` **`22.38% → 19.64%`**，夏普 **`3.29 → 3.50`**，月胜率 **`81.7% → 85.0%`**（**`P(beat) = 97.9%`**）。",
        "     - **收益回撤双优 `TW_100Crypto_100MA_Ov`**（期货/保证金资本效率叠加）：`CAGR` **`+184.8% → +200.9%`**，`MaxDD` **`22.59%`** 几乎不变，夏普 **`3.29 → 3.46`**，`Calmar` **`8.26 → 8.89`**，2022 熊市 **`+40.2%`**，月胜率 **`85.0%`**（**`P(beat) = 98.8%`**）。",
        "",
        "---",
        "",
        "## 二、Track 1：微观结构 / 订单流 DEV 实测汇总（全透明，零剪枝美化）",
        "",
        "| 阶段 / 候选因子 | FIT SR | VAL SR | DEV SR | 2×Fee SR | CAGR | MaxDD | TO | 毛/净边际 | 结论 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for row in r1["candidates"] + r1b["candidates"]:
        nm = row["name"]
        if "n_trades" in row:
            lines.append(
                f"| `{nm}` | `{row.get('fit_sr', 0):+.2f}` | `{row.get('val_sr', 0):+.2f}` | "
                f"`{row.get('dev_sr', 0):+.2f}` | `{row.get('dev_2x_sr', 0):+.2f}` | "
                f"`{row.get('dev_cagr_pct', 0):+.1f}%` | `{row.get('dev_max_dd_pct', 0):.1f}%` | "
                f"`n={row['n_trades']}` | `{row.get('avg_gross_bps', 0):+.2f}/{row.get('avg_net_bps', 0):+.2f}bp` | FAIL |"
            )
        else:
            lines.append(
                f"| `{nm}` | `{row['fit_sr']:+.2f}` | `{row['val_sr']:+.2f}` | "
                f"`{row['dev_sr']:+.2f}` | `{row['dev_2x_sr']:+.2f}` | "
                f"`{row['dev_cagr_pct']:+.1f}%` | `{row['dev_max_dd_pct']:.1f}%` | "
                f"`{row['annual_turnover_x']:.0f}x` | `--` | FAIL |"
            )

    lines.extend([
        "",
        "---",
        "",
        "## 三、Track 2A：全球多资产 10 年独立表现（2017–2026，交易日年化）",
        "",
        "| 策略 / 基准 | 10Y SR | 10Y CAGR | MaxDD | FIT (17–21) SR | OOS (22–26) SR | 2022 股债双杀 | 年换手 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for nm, blk in r2["standalone_10y"].items():
        f10, ft, oo, b22 = blk["full_10y"], blk["fit_17_21"], blk["oos_22_26"], blk["bear_2022"]
        lines.append(
            f"| `{nm}` | `{f10['sharpe']:+.2f}` | `{f10['cagr_pct']:+.1f}%` | `{f10['max_dd_pct']:.1f}%` | "
            f"`{ft['sharpe']:+.2f}` | `{oo['sharpe']:+.2f}` | `{b22['cagr_pct']:+.1f}%` | `{blk['ann_to']:.1f}x` |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 四、Track 2B：总财富 5 年拼接组合（Crypto V10 + Global Multi-Asset，2022–2026）",
        "",
        "| 组合方案 | 5Y CAGR | MaxDD | Sharpe | Calmar | 月胜率 | 2022 | P(胜 V10_ERC) | ΔSR 95% CI |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for nm, blk in r2["total_wealth_5y"].items():
        t5, b22, bt = blk["total_5y"], blk["bear_2022"], blk.get("vs_v10_erc") or {}
        pb = f"`{bt['p_beat_sharpe']*100:.1f}%`" if bt else "baseline"
        ci = f"`[{bt['d_sharpe_ci95'][0]:+.3f}, {bt['d_sharpe_ci95'][1]:+.3f}]`" if bt else "`--`"
        lines.append(
            f"| `{nm}` | `{t5['cagr_pct']:+.1f}%` | `{t5['max_dd_pct']:.2f}%` | **`{t5['sharpe']:.2f}`** | "
            f"`{t5['calmar']:.2f}` | `{t5['win_mo_pct']:.1f}%` | `{b22['cagr_pct']:+.1f}%` | {pb} | {ci} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 五、关键文件索引（均未提交 Git）",
        "- Track 1 源码与结果：[r1_microstructure.py](r1_microstructure.py) · [r1b_taker_contra_check.py](r1b_taker_contra_check.py) · `data/exp_v11/r1_micro_dev.json` · `data/exp_v11/r1b_micro_dev.json`",
        "- Track 2 源码与结果：[r2_cross_market.py](r2_cross_market.py) · `data/exp_v11/global_etf_daily.pkl` · `data/exp_v11/r2_cross_market.json` · `data/exp_v11/r2_cross_market_daily.csv`",
        "- 报告与图表：[REPORT.md](REPORT.md) · [comparison_v11.png](comparison_v11.png)",
    ])

    out_md = HERE / "REPORT.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_png} and {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
