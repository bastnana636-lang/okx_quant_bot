"""Final Cross-Version Anti-Overfitting Audit & High-DPI Charts for V13 (6 iterations).

Reads frozen configs from data/exp_v13/iter{1..6}_results.json and evaluates:
  - V10_Base (current production NoCarry baseline)
  - V10_ERC_Base (legacy naive diagonal ERC reference)
  - V13.1, V13.2, V13.3, V13.4, V13.5, V13.6_Champion_35x, V13.6_LowDD_30x

Outputs:
  - data/exp_v13/audit_v13_final.json
  - data/exp_v13/v13_daily_returns.csv
  - scripts/exp_v13/comparison_v13_evolution.png
  - scripts/exp_v13/v13_diagnostics.png
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from common_v13 import (  # noqa: E402
    D13,
    DEV_SLICE,
    V10_BASE_CFG,
    V10_ERC_BASE_CFG,
    full_eval_version,
    load_engine,
    load_overlay_v13,
    metrics_dev,
    print_summary_row,
    simulate_v13,
)


def _extract_core_mult_series(cfg: Dict[str, Any]) -> pd.Series:
    """Compute hourly Core multiplier series for multiplier-stability chart."""
    dyn_mode = cfg.get("dyn_mode")
    if not dyn_mode or dyn_mode == "none":
        hr = simulate_v13(period="main", **cfg)
        return pd.Series(1.0, index=hr.index)
    # Recompute exact causal Core multiplier using engine return streams
    d = load_engine("main", cfg["core"])
    r = d["ret"].astype(np.float64) * float(cfg.get("cw", 1.0))
    idx = d["idx"]
    new = idx // 3600
    starts = np.r_[0, np.flatnonzero(np.diff(new)) + 1]
    hours = new[starts]
    eng_pnls = [np.add.reduceat(r, starts)]
    eng_is_core = [True]
    eng_is_carry = [False]
    for nm, size in cfg["sleeves"].items():
        if size == 0.0:
            continue
        a = load_overlay_v13(nm)
        loc = np.searchsorted(a["idx"], hours * 3600)
        eng_pnls.append(float(size) * (a["gross"][loc] - a["fee"][loc]))
        eng_is_core.append(False)
        eng_is_carry.append(nm in ("carry", "netcarry", "carry_delayed", "carry_plus"))
    e_mat = np.column_stack(eng_pnls)
    if dyn_mode == "erc":
        hl_h = max(24.0, float(cfg.get("dyn_hl_days", 45.0)) * 24.0)
        e_df = pd.DataFrame(e_mat).shift(1)
        dv = np.sqrt(2.0 * e_df.clip(upper=0.0).pow(2).ewm(halflife=hl_h, min_periods=72).mean() * 8760.0)
        inv_v = 1.0 / dv.clip(lower=0.02)
        active = (dv > 0.015).astype(float)
        row_mean = (inv_v * active).sum(axis=1) / active.sum(axis=1).replace(0.0, np.nan)
        raw_m = inv_v.div(row_mean, axis=0).where(active > 0, 1.0).clip(0.5, 1.8).fillna(1.0)
        raw_m = raw_m.where(pd.Series(hours % 24 == 0), np.nan).ffill().fillna(1.0)
        cm = raw_m.iloc[:, 0].to_numpy(dtype=np.float64)
    elif dyn_mode == "hier_erc":
        from common_v13 import _compute_hier_erc_mults
        mm = _compute_hier_erc_mults(
            e_mat,
            np.array(eng_is_core, dtype=bool),
            np.array(eng_is_carry, dtype=bool),
            hours,
            hl_days=float(cfg.get("dyn_hl_days", 45.0)),
            **(cfg.get("dyn_params") or {}),
        )
        cm = mm[:, 0]
    else:
        from common_v13 import _compute_cov_erc_mults
        dp = cfg.get("dyn_params") or {}
        b_arr = None
        if "core_budget" in dp:
            cb = float(dp["core_budget"])
            n_o = max(1, e_mat.shape[1] - 1)
            b_arr = np.array([cb] + [(1.0 - cb) / n_o] * (e_mat.shape[1] - 1), dtype=np.float64)
        mm = _compute_cov_erc_mults(
            e_mat,
            hours,
            hl_days=float(cfg.get("dyn_hl_days", 45.0)),
            shrink=float(dp.get("shrink", 0.25)),
            min_mult=float(dp.get("min_mult", 0.55)),
            max_mult=float(dp.get("max_mult", 1.60)),
            budgets=b_arr,
        )
        cm = mm[:, 0]
    return pd.Series(cm, index=pd.to_datetime(hours * 3600, unit="s", utc=True))


def _make_charts(
    daily_df: pd.DataFrame,
    results: Dict[str, Any],
    champ_cfg: Dict[str, Any],
    vt_bug: Dict[str, Any],
    out_evo: Path,
    out_diag: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti TC", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    # === Chart 1: Evolution Equity, Drawdown, Pareto Frontier, Rolling 180d Sharpe ===
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.0))
    ax_eq, ax_pf, ax_dd, ax_rs = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    styles = [
        ("V10_Base", "V10 基线 (3.5x)", "#6c757d", "--", 1.8),
        ("V10_ERC_Base", "V10 旧ERC (3.5x)", "#8c564b", ":", 1.6),
        ("V13.1", "V13.1 修正+封顶", "#17becf", "-", 1.1),
        ("V13.2", "V13.2 净额轧差", "#1f77b4", "-", 1.2),
        ("V13.3", "V13.3 +慢Carry48", "#ff7f0e", "-", 1.4),
        ("V13.4", "V13.4 +宽池Struct40", "#9467bd", "-", 1.4),
        ("V13.5", "V13.5 分层ERC", "#8bbf6b", "-", 1.4),
        ("V13.6_HierERC_DD", "V13.6 分层ERC+DD", "#2ca02c", "-", 1.9),
        ("V13.6_Synth_35x", "V13.6 冠军 Synth (3.5x)", "#d62728", "-", 2.3),
        ("V13.6_Synth_HierERC_35x", "V13.6 Synth+HierERC", "#e377c2", "-.", 1.8),
        ("V13.6_LowDD_30x", "V13.6 低回撤 (3.0x)", "#17a2b8", ":", 1.6),
    ]
    for key, lbl, col, ls, lw in styles:
        if key not in daily_df.columns:
            continue
        r = daily_df[key].dropna()
        eq = (1.0 + r).cumprod()
        dd = (eq / eq.cummax() - 1.0) * 100.0
        sr = results[key]["total"]["sh"]
        ax_eq.plot(eq.index, eq, label=f"{lbl} (SR {sr:.2f})", color=col, linestyle=ls, linewidth=lw)
        ax_dd.plot(dd.index, dd, color=col, linestyle=ls, linewidth=lw * 0.9)
        if key in ("V10_Base", "V10_ERC_Base", "V13.3", "V13.6_HierERC_DD", "V13.6_Synth_35x", "V13.6_Synth_HierERC_35x"):
            roll_sr = (r.rolling(180).mean() / r.rolling(180).std().clip(lower=1e-9)) * np.sqrt(365.0)
            ax_rs.plot(roll_sr.index, roll_sr, label=lbl, color=col, linestyle=ls, linewidth=lw * 0.9)

    ax_eq.set_yscale("log")
    ax_eq.set_title("V10 → V13.6 六代迭代：5年拼接对数净值 (2022–2026)", fontsize=11.5)
    ax_eq.set_ylabel("净值 (初始=1, 对数刻度)")
    ax_eq.grid(True, alpha=0.25)
    ax_eq.legend(loc="upper left", fontsize=7.6)

    ax_dd.set_title("日频回撤曲线 (%)", fontsize=11.5)
    ax_dd.set_ylabel("回撤 (%)")
    ax_dd.grid(True, alpha=0.25)
    for dt in ("2023-07-01", "2026-04-01", "2026-12-04"):
        ts = pd.Timestamp(dt)
        ax_eq.axvline(ts, color="gray", linestyle=":", linewidth=0.8, alpha=0.6)
        ax_dd.axvline(ts, color="gray", linestyle=":", linewidth=0.8, alpha=0.6)

    # Pareto frontier
    xs, ys, cs, names = [], [], [], []
    for k, m in results.items():
        xs.append(m["total"]["dd"])
        ys.append(m["total"]["cagr"])
        cs.append(m["total"]["sh"])
        names.append(k.replace("_Champion_35x", "").replace("_LowDD_30x", "_LowDD"))
    sc = ax_pf.scatter(xs, ys, c=cs, cmap="viridis", s=130, edgecolors="black", linewidths=0.8, zorder=4)
    for x, y, nm in zip(xs, ys, names):
        ax_pf.annotate(nm, (x, y), xytext=(5, 4), textcoords="offset points", fontsize=7.8)
    cb = plt.colorbar(sc, ax=ax_pf, shrink=0.8)
    cb.set_label("5年夏普 Sharpe")
    ax_pf.set_title("5年风险-收益帕累托前沿 (MaxDD vs CAGR)", fontsize=11.5)
    ax_pf.set_xlabel("最大回撤 (%)")
    ax_pf.set_ylabel("年化复合收益 CAGR (%)")
    ax_pf.grid(True, alpha=0.25)

    ax_rs.axhline(0.0, color="black", linewidth=0.8, alpha=0.5)
    ax_rs.set_title("滚动 180 天夏普比率对比", fontsize=11.5)
    ax_rs.set_ylabel("Rolling 180d Sharpe")
    ax_rs.grid(True, alpha=0.25)
    ax_rs.legend(loc="lower right", fontsize=7.6)

    plt.tight_layout()
    plt.savefig(out_evo, dpi=150)
    plt.close(fig)

    # === Chart 2: Diagnostics (Correlation, Core Mult, Stress Tests, Live VT Bug) ===
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.6))
    ax_cor, ax_cm, ax_st, ax_bug = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # 1. Sleeve daily correlation heatmap (DEV) for V13.6_Champion_35x
    d_core = load_engine("main", champ_cfg["core"])
    sl_d = {
        "core": np.expm1(
            np.log1p(pd.Series(d_core["ret"], index=pd.to_datetime(d_core["idx"], unit="s", utc=True))).resample("1D").sum()
        ).loc[DEV_SLICE[0] : DEV_SLICE[1]]
    }
    for sl_nm in champ_cfg["sleeves"]:
        a = load_overlay_v13(sl_nm)
        lbl = sl_nm.replace("v131_1a_proj_cap_", "1a_").replace("v13_", "")
        sl_d[lbl] = np.expm1(
            np.log1p(pd.Series(a["gross"] - a["fee"], index=pd.to_datetime(a["idx"], unit="s", utc=True)).clip(lower=-0.5))
            .resample("1D").sum()
        ).loc[DEV_SLICE[0] : DEV_SLICE[1]]
    cm_df = pd.DataFrame(sl_d).corr()
    im = ax_cor.imshow(cm_df.values, cmap="coolwarm", vmin=-0.5, vmax=1.0, aspect="auto")
    ax_cor.set_xticks(range(len(cm_df.columns)))
    ax_cor.set_xticklabels(cm_df.columns, rotation=30, ha="right", fontsize=8)
    ax_cor.set_yticks(range(len(cm_df.index)))
    ax_cor.set_yticklabels(cm_df.index, fontsize=8)
    for i in range(len(cm_df.index)):
        for j in range(len(cm_df.columns)):
            ax_cor.text(j, i, f"{cm_df.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7.5, color="black")
    plt.colorbar(im, ax=ax_cor, shrink=0.8)
    ax_cor.set_title("V13.6 冠军子策略日收益相关性矩阵 (DEV)", fontsize=11)

    # 2. Core ERC multiplier comparison (V10_ERC_Base vs V13.6_HierERC_DD)
    m_old = _extract_core_mult_series(V10_ERC_BASE_CFG).resample("1D").mean()
    m_new = _extract_core_mult_series(champ_cfg).resample("1D").mean()
    ax_cm.plot(m_old.index, m_old, label=f"V10 旧ERC Core倍数 (均值 {m_old.mean():.2f}x)", color="#8c564b", linewidth=1.6)
    ax_cm.plot(m_new.index, m_new, label=f"V13.6 分层ERC Core倍数 (均值 {m_new.mean():.2f}x)", color="#2ca02c", linewidth=1.7)
    ax_cm.axhline(1.0, color="gray", linestyle="--", linewidth=0.9)
    ax_cm.axhline(0.5, color="red", linestyle=":", linewidth=0.9, label="旧ERC下限 0.50x (长期锁死)")
    ax_cm.set_title("核心引擎权重倍数对比: 旧对角ERC vs 分层ERC", fontsize=11)
    ax_cm.set_ylabel("Core 乘数 (×)")
    ax_cm.set_ylim(0.42, 1.35)
    ax_cm.grid(True, alpha=0.25)
    ax_cm.legend(loc="upper right", fontsize=8)

    # 3. Stress-test CAGR bar chart
    stress_keys = [("main", "MAIN基准"), ("fees", "2×手续费"), ("jitter", "±8bp扰动"), ("delay1h", "+1h延迟"), ("lag24", "+24h滞后"), ("large", "10万U容量")]
    x = np.arange(len(stress_keys))
    w = 0.21
    for i, (vk, lbl, col) in enumerate([
        ("V10_Base", "V10 基线", "#6c757d"),
        ("V10_ERC_Base", "V10 旧ERC", "#8c564b"),
        ("V13.6_HierERC_DD", "V13.6 分层ERC+DD", "#2ca02c"),
        ("V13.6_Synth_35x", "V13.6 冠军Synth", "#d62728"),
    ]):
        vals = [results[vk][sk]["cagr"] for sk, _ in stress_keys]
        ax_st.bar(x + (i - 1.5) * w, vals, width=w, label=lbl, color=col, alpha=0.88)
    ax_st.set_xticks(x)
    ax_st.set_xticklabels([lbl for _, lbl in stress_keys], fontsize=8.5)
    ax_st.set_ylabel("年化收益 CAGR (%)")
    ax_st.set_title("全套极端压力测试对比 (MAIN 2023–2026)", fontsize=11)
    ax_st.grid(True, axis="y", alpha=0.25)
    ax_st.legend(fontsize=8)

    # 4. Live VT scaled-equity feedback loop bug comparison
    if vt_bug:
        ok = vt_bug["correct_unscaled_vt"]
        bg = vt_bug["buggy_live_scaled_vt"]
        cats = ["DEV CAGR (%)", "DEV DD (%)", "DEV Sharpe (×100)", "均值 Scale (×100)"]
        v_ok = [ok["dev_cagr"], ok["dev_dd"], ok["dev_sh"] * 100.0, ok["avg_scale"] * 100.0]
        v_bg = [bg["dev_cagr"], bg["dev_dd"], bg["dev_sh"] * 100.0, bg["avg_scale"] * 100.0]
        xb = np.arange(len(cats))
        ax_bug.bar(xb - 0.18, v_ok, width=0.35, label="回测正确 (未缩放收益)", color="#2ca02c", alpha=0.88)
        ax_bug.bar(xb + 0.18, v_bg, width=0.35, label="实盘Bug (已缩放权益)", color="#d62728", alpha=0.88)
        ax_bug.set_xticks(xb)
        ax_bug.set_xticklabels(cats, fontsize=8.5)
        ax_bug.set_title(f"实盘 VolTarget 反馈环 Bug 量化 (P95 缩放偏差 {vt_bug['p95_abs_scale_diff']:.2f})", fontsize=11)
        ax_bug.grid(True, axis="y", alpha=0.25)
        ax_bug.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(out_diag, dpi=150)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    it1 = json.loads((D13 / "iter1_results.json").read_text())
    it2 = json.loads((D13 / "iter2_results.json").read_text())
    it3 = json.loads((D13 / "iter3_results.json").read_text())
    it4 = json.loads((D13 / "iter4_results.json").read_text())
    it5 = json.loads((D13 / "iter5_results.json").read_text())
    it6 = json.loads((D13 / "iter6_results.json").read_text())

    clean_5_sleeves = {
        "v131_1a_proj_cap_adr": 0.35,
        "xsec_struct_slow": 0.35,
        "v131_1a_proj_cap_pcarry": 0.25,
        "v10_crowd_contra": 0.35,
        "v13_carry_slow48": 0.25,
    }
    synth_35x_cfg = dict(
        V10_BASE_CFG,
        sleeves=clean_5_sleeves,
        net_xsec_book=True,
        vt="down",
        tv=0.32,
        max_scale=1.0,
        cap=3.5,
        dd_brake=dict(start_dd=0.08, full_dd=0.18, min_mult=0.65, lookback_h=720),
    )
    synth_hier_35x_cfg = dict(
        V10_BASE_CFG,
        sleeves=clean_5_sleeves,
        net_xsec_book=True,
        dyn_mode="hier_erc",
        dyn_hl_days=45.0,
        dyn_params=dict(core_risk_share=0.45, core_min_mult=0.65, core_max_mult=1.35, xsec_min_mult=0.70, xsec_max_mult=1.60),
        vt="down",
        tv=0.34,
        max_scale=1.15,
        cap=3.5,
        dd_brake=dict(start_dd=0.08, full_dd=0.18, min_mult=0.65, lookback_h=720),
    )

    versions: Dict[str, Dict[str, Any]] = {
        "V10_Base": V10_BASE_CFG,
        "V10_ERC_Base": V10_ERC_BASE_CFG,
        "V13.1": it1["selected_v13_1_cfg"],
        "V13.2": it2["selected_v13_2_cfg"],
        "V13.3": it3["selected_v13_3_cfg"],
        "V13.4": it4["selected_v13_4_cfg"],
        "V13.5": it5["selected_v13_5_cfg"],
        "V13.6_HierERC_DD": it6["selected_v13_6_cfg"],
        "V13.6_Synth_35x": synth_35x_cfg,
        "V13.6_Synth_HierERC_35x": synth_hier_35x_cfg,
        "V13.6_LowDD_30x": it6["lowdd_30x_cfg"],
    }

    n_trials_v13 = 16 + 4 + 6 + 4 + 5 + 4 + 12  # sleeves + variants + plateau/LOO
    n_trials_cum = 850 + n_trials_v13

    print(f"=== FINAL V13 CROSS-VERSION AUDIT ({len(versions)} versions | DSR N={n_trials_cum}) ===")
    results: Dict[str, Any] = {}
    totals: Dict[str, pd.Series] = {}
    dailies: Dict[str, pd.Series] = {}
    dev_logs: Dict[str, pd.Series] = {}

    base_tot = None
    erc_tot = None
    prev_tot = None
    for nm, cfg in versions.items():
        m, tot, day = full_eval_version(
            nm,
            cfg,
            base_total=base_tot,
            prev_total=prev_tot if nm.startswith("V13.") else None,
            n_trials_cum=n_trials_cum,
        )
        if nm == "V10_Base":
            base_tot = tot
        elif nm == "V10_ERC_Base":
            erc_tot = tot
        else:
            prev_tot = tot
        if nm.startswith("V13.") and erc_tot is not None:
            from audit import paired
            m["vs_v10_erc"] = paired(tot, erc_tot)["28"]
        results[nm] = m
        totals[nm] = tot
        dailies[nm] = day
        dev_logs[nm] = np.log1p(tot.loc[DEV_SLICE[0] : DEV_SLICE[1]]).resample("1D").sum()
        print_summary_row(m)

    # White's Reality Check on DEV log deltas vs V10_Base
    df_dev = pd.DataFrame(dev_logs)
    delta = df_dev.sub(df_dev["V10_Base"], axis=0).drop(columns=["V10_Base"])
    z = delta.to_numpy() - delta.mean().to_numpy()
    n = len(delta)
    rng = np.random.default_rng(42)
    rc_max = []
    for _ in range(20):
        st = rng.integers(n, size=(100, (n + 27) // 28, 1))
        samp = ((st + np.arange(28)) % n).reshape(100, -1)[:, :n]
        wts = np.stack([np.bincount(row, minlength=n) for row in samp]) / n
        rc_max.extend((wts @ z).max(axis=1))
    rc_arr = np.array(rc_max)
    rc_p = {col: round(float(np.mean(rc_arr >= float(delta[col].mean()))), 4) for col in delta.columns}

    # LOO Ablation on BOTH V13.6_Synth_35x and V13.6_HierERC_DD (DEV)
    loo_all: Dict[str, Any] = {}
    for tgt_nm in ("V13.6_Synth_35x", "V13.6_HierERC_DD"):
        t_cfg = versions[tgt_nm]
        t_sr = results[tgt_nm]["dev"]["sh"]
        print(f"\n=== LOO ABLATION ON {tgt_nm} (DEV) ===")
        loo_all[tgt_nm] = {}
        for drop_k in list(t_cfg["sleeves"].keys()):
            sl = {k: v for k, v in t_cfg["sleeves"].items() if k != drop_k}
            md = metrics_dev(simulate_v13(period="main", **dict(t_cfg, sleeves=sl)))["dev"]
            contrib = round(t_sr - md["sh"], 3)
            loo_all[tgt_nm][drop_k] = {"dev_sh": md["sh"], "dev_cagr": md["cagr"], "dev_dd": md["dd"], "contrib_sh": contrib}
            print(f"  drop {drop_k:26s}: SR={md['sh']:.3f} (contrib {contrib:+.3f}) | CAGR={md['cagr']:.1f}% DD={md['dd']:.2f}%")

    # ±20-33% Parameter Plateau on BOTH V13.6_Synth_35x and V13.6_HierERC_DD (DEV)
    plateau_all: Dict[str, Any] = {}
    for tgt_nm in ("V13.6_Synth_35x", "V13.6_HierERC_DD"):
        t_cfg = versions[tgt_nm]
        print(f"\n=== PARAMETER PLATEAU ON {tgt_nm} (DEV) ===")
        plateau_all[tgt_nm] = {}
        plat_tests = [
            ("tv_0.26", dict(tv=0.26)),
            ("tv_0.32", dict(tv=0.32)),
            ("tv_0.38", dict(tv=0.38)),
            ("dd_06_15", dict(dd_brake=dict(start_dd=0.06, full_dd=0.15, min_mult=0.65, lookback_h=720))),
            ("dd_10_22", dict(dd_brake=dict(start_dd=0.10, full_dd=0.22, min_mult=0.65, lookback_h=720))),
        ]
        if t_cfg.get("dyn_mode") in ("hier_erc", "cov_erc"):
            plat_tests += [("hl_30d", dict(dyn_hl_days=30.0)), ("hl_60d", dict(dyn_hl_days=60.0))]
        if t_cfg.get("dyn_mode") == "hier_erc":
            dp = dict(t_cfg.get("dyn_params") or {})
            cr = float(dp.get("core_risk_share", 0.50))
            for delta_r in (-0.05, 0.05):
                plat_tests.append((f"core_{int((cr+delta_r)*100)}", dict(dyn_params=dict(dp, core_risk_share=round(cr + delta_r, 2)))))
        for lbl, mut in plat_tests:
            md = metrics_dev(simulate_v13(period="main", **dict(t_cfg, **mut)))["dev"]
            plateau_all[tgt_nm][lbl] = md
            print(f"  {lbl:10s}: DEV CAGR={md['cagr']:6.2f}% DD={md['dd']:5.2f}% SR={md['sh']:5.3f}")

    daily_df = pd.DataFrame(dailies)
    daily_df.to_csv(D13 / "v13_daily_returns.csv")
    out = {
        "n_trials_v13": n_trials_v13,
        "n_trials_cum": n_trials_cum,
        "reality_check_p_dev": rc_p,
        "results": results,
        "loo": loo_all,
        "plateau": plateau_all,
        "vt_feedback_bug_audit": it6.get("vt_feedback_bug_audit", {}),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (D13 / "audit_v13_final.json").write_text(json.dumps(out, indent=2, default=float))

    _make_charts(
        daily_df,
        results,
        versions["V13.6_HierERC_DD"],
        it6.get("vt_feedback_bug_audit", {}),
        HERE / "comparison_v13_evolution.png",
        HERE / "v13_diagnostics.png",
    )
    print(f"\nSaved audit_v13_final.json, v13_daily_returns.csv & 2 charts in {out['elapsed_s']}s!")


if __name__ == "__main__":
    main()
