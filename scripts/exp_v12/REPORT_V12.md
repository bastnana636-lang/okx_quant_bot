# V12 五线并行研究与工程交付总报告

> **分支**：`feat/v12-five-tracks`（100% 本地完成，**零触碰 GCloud 实盘**，**未改动**用户本地未暂存的 `conf/scripts/conf_okx_multi.yml`）  
> **日期**：2026-12-31  
> **因果核验**：全部新策略因子均通过 `nabot/research/factor_lab.py::assert_causal_truncation`（`max_diff = 0.00e+00 <= 1e-10`）。  
> **测试结果**：`test/nabot/test_v12_*.py` **13/13 PASS**；全量 `test/nabot/` **136 passed, 4 failed**（4 个失败均为本地未暂存的 `conf_okx_multi.yml` 既有断言，**零新增回归**）。

---

## 核心发现速览（含 3 个重要证伪 + 3 个可落地突破）

1. **【证伪 · Track 1 杠杆叠加】** V11 中看似完美的 `TW_100Crypto_100MA_Ov`（`SR=3.46, P(beat)=96.8%`）**在计入真实融资成本（`SHY + 50bp/yr`）后被彻底证伪** → `SR=3.07, CAGR +164.0%, P(beat)=1.5%`！高利率时期（2022–2026）借钱叠加年化 `+5.7%` 的多资产策略是在为券商打工。
   - **真正显著的赢家是「无杠杆总财富配置」**：`TW_75Crypto_25MA_V12`（`MaxDD 22.4% → 17.3%`, **`SR 3.29 → 3.37`**, **`P(beat)=99.3%`**）与 `TW_60Crypto_40MA_V12`（`MaxDD 22.4% → 14.1%`, **`SR 3.29 → 3.42`**, **`P(beat)=98.6%`**）。
2. **【证伪 · Track 2 期权卖方 / 买 Put 保险 / 双向资金费率】** 使用 **真实 Deribit BTC DVOL（2023-05-25 ~ 2026-12-03, `n=1,289` 天）** 实测：
   - 币圈确实存在正 VRP（`DVOL 48.49%` vs `RV30 43.58%`，均值 `+4.91 vol pts`，`75.95%` 天数为正）；
   - **但扣除真实价差（4%）与每日 perp delta 对冲费（4bps）后，系统化 Short Strangle 全面亏损**（`SR = -0.79 ~ -1.23`）；
   - 付费 OTM Put 尾部保险对 V10 无显著改善（`P(beat) = 15.6% ~ 50.0%`），因为 V10 自带趋势凸性与下行 EWMA 波动率控仓；
   - Core 11 币种双向资金费率套利扣费后为负（`-0.18` base / `-7.87` at 2×Fee）。
   - **唯一零复杂度纯增益**：**闲置保证金 T-Bill / Earn 收益**（4.0% APY × 60% 闲置资金 = **`+2.43%/yr`**，`SR 3.83 → 3.90`）。
3. **【突破 · Track 3 真实执行与容量墙审计】**：
   - 本地历史 `data/conf_okx_multi.sqlite`（`338` 笔成交，`$22,945.69` 成交额）：实际均费率 **`3.28 bps`**（约 57% Maker / 43% Taker），撤单率 `44.9%`（182/405），失败率 `5.4%`（22/405），资金费净拖累仅 `-$0.56`。
   - 35 币种 `wide_universe` 容量上限（`avg slip <= 5bps`）：**`$250,000`**（`avg=4.24bp, drag=7.04%/yr`）。**核心流动性瓶颈币**：`MANA` (`$0.4M` ADV)、`DYDX` (`$0.7M`)、`COMP` (`$0.7M`)、`VET` (`$1.1M`)、`GALA` (`$1.3M`)。剔除尾部 4 币可将容量轻松翻倍。
4. **【工程交付 · Track 4 & Track 5】**：
   - **混沌测试抓出 1 个真实生产 Bug**：`nabot/execution/virtual_router.py:842` 的 `_ref_swap_price()` 在 WS 断连导致 `mid=None` 时会抛出 `AttributeError: 'NoneType' object has no attribute 'is_finite'`，已最小化修复（`mid is not None and ...`）并由混沌测试覆盖验证。

---

## 一、Track 1：跨市场多资产 V12（`scripts/exp_v12/track1_multi_asset_v12.py`）

- 10Y 独立表现（2017–2026）：
  - `MA_Defensive_LO_V11`: `SR +0.81` (`FIT +0.87 / OOS +0.75`), `MaxDD 14.5%`, `2022 -3.3%`
  - `MA_V12_CorrRegime`（60d 股债相关性 > 0.20 切换避险资产）: `SR +0.82` (`FIT +0.87 / OOS +0.76`), `CAGR +6.6%`（轻微稳健改进）
  - `MA_V12_Composite`: `SR +0.81` (`FIT +0.86 / OOS +0.77`), `MaxDD 9.6%`, `2022 +0.4%`
  - 压力测试：`2xFee SR +0.72`，`+1dDelay SR +0.72`
- 与 `v10_erc_35x` 相关性：全 5Y **`-0.1215`**、2022 熊市 **`-0.0451`**、尾部最差 10% 日 **`-0.0744`**。
- 总财富 5Y（2022–2026，28 天分块配对 Bootstrap `N=5000`）：

| 组合 | Sharpe | CAGR | MaxDD | Calmar | 2022 | P(beat V10_ERC) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v10_erc_35x` (基准) | 3.29 | +184.8% | 22.4% | 8.26 | +38.8% | -- |
| **`TW_75Crypto_25MA_V12`** | **3.37** | +124.7% | **17.3%** | 7.22 | +29.0% | **99.3%** |
| **`TW_60Crypto_40MA_V12`** | **3.42** | +94.2% | **14.1%** | 6.70 | +23.1% | **98.6%** |
| `TW_DownsideERC_V12` | 3.38 | +37.2% | 5.0% | 7.41 | +10.7% | 64.1% |
| `TW_100Crypto_100MA_V11_Raw` (无融资费幻觉) | 3.46 | +201.0% | 22.5% | 8.93 | +39.4% | 96.8% |
| `TW_100Crypto_100MA_V12_Fin` (含 SHY+50bp) | **3.08** | +164.2% | 23.8% | 6.91 | +22.9% | **1.5%** |

- 新增生产模块：`nabot/portfolio/multi_asset.py`（`MultiAssetEngine` + `TotalWealthOrchestrator`）。

---

## 二、Track 2：加密原生新 Alpha（真实 Deribit DVOL, `scripts/exp_v12/track2_crypto_native.py`）

- 真实重叠窗口：`2023-05-25 ~ 2026-12-03`（`n=1,289` 天）：`dvol_mean=48.49%`, `rv30_mean=43.58%`, `vrp_mean=+4.91 vol pts` (`75.95%` 正)。
- **2A 滚动 OTM Put 尾部保险**：`put_12d_2pct_always` `P(beat)=50.0%`、`put_15d_2pct_volgated` `P(beat)=15.6%` —— **中性略负，不建议上线**。
- **2B 系统化 Delta 对冲 Short Strangle**：
  - `vrp_strangle_30d_20d_35pct`: 独立 `SR=-0.79, CAGR=-2.8%, DD=11.4%, corr=-0.293`；叠加后 `blend SR=3.85, P(beat)=62.5%`（统计不显著）。
  - `vrp_strangle_14d_20d_35pct`: 独立 `SR=-1.23, CAGR=-5.1%`。
  - **结论：诚实证伪，不建议做零售期权卖方**。
- **2C 资金费率套利与闲置收益**：
  - `spot_perp_pos_carry`: `SR=-3.17, CAGR=-1.58%`
  - `bidir_funding_base / 2xfee`: `SR=-0.18 / -7.87`
  - `idle_margin_yield` (4% APY × 60% buffer): **`+2.43%/yr` 无回撤增益**，`v10_plus_idle_yield SR 3.83 → 3.90`。

---

## 三、Track 3：执行 Alpha、容量墙与周报自动化（`scripts/exp_v12/track3_execution_capacity.py`）

- 新增模块：`nabot/execution/smart_tca.py`（`AdaptiveExecutionAdvisor` 基于 OBI/价差/深度/紧急度选择执行模式；`CapacityModel` 平方根冲击模型）。
- 增强 `scripts/audit_live_parity.py`：新增 `--telegram-html` 纯格式化周报输出（无网络发送）。
- 建议 AUM 上限（均滑点 ≤ 5bps）：**`$250,000`**；瓶颈币 `MANA`、`DYDX`、`COMP`、`VET`、`GALA`、`SAND`。

---

## 四、Track 4：AI / 量化副驾驶基础设施

- `nabot/research/factor_lab.py`：统一因果截断测试、绩效指标、配对分块 Bootstrap 与 `ExperimentRegistry` JSONL 注册表。
- `nabot/risk/event_guard.py`：确定性 **只减不加** 黑天鹅事件风控护栏（支持 TTL、基差爆裂/点差爆裂/停牌检测、全局降杠杆）。
- `nabot/runtime/tg_qa.py`：离线自然语言 SQLite 账本问答助手（零外部 LLM API 依赖，支持中英文查询 sleeve 归因、滑点、ERC Shadow 对照、费用与资金费）。

---

## 五、Track 5：反脆弱混沌测试与本地只读 Web 驾驶舱

- `test/nabot/test_v12_chaos.py`：覆盖 WS 断连 `mid=None`、HTTP 429 限流、冷启动状态持久化幂等、`-25%` 闪崩事件护栏；**实测发现并修复 `nabot/execution/virtual_router.py:842` 的 `NoneType.is_finite()` 崩溃隐患**。
- `nabot/web/dashboard.py`：纯 Python `aiohttp.web` 本地只读驾驶舱（仅绑定 `127.0.0.1`，内联 SVG 图表，展示净值曲线、Sleeve 归因、TCA 与 V12 总财富研究对比）。

---

## 交付文件清单

- 共享研究框架：`nabot/research/__init__.py` · `nabot/research/factor_lab.py`
- Track 1：`nabot/portfolio/__init__.py` · `nabot/portfolio/multi_asset.py` · `scripts/exp_v12/track1_multi_asset_v12.py` · `test/nabot/test_v12_multi_asset.py`
- Track 2：`scripts/exp_v12/track2_crypto_native.py`
- Track 3：`nabot/execution/smart_tca.py` · `scripts/exp_v12/track3_execution_capacity.py` · `scripts/audit_live_parity.py` · `test/nabot/test_v12_smart_tca.py`
- Track 4：`nabot/risk/__init__.py` · `nabot/risk/event_guard.py` · `nabot/runtime/tg_qa.py` · `test/nabot/test_v12_copilot_and_lab.py`
- Track 5：`nabot/execution/virtual_router.py`（1 行 bug 修复）· `nabot/web/__init__.py` · `nabot/web/dashboard.py` · `test/nabot/test_v12_chaos.py` · `test/nabot/test_v12_dashboard.py`
- 图表与数据：`scripts/exp_v12/track1_multi_asset.png` · `track2_crypto_native.png` · `track3_capacity.png` · `data/exp_v12/*.json`
