# nabot — OKX 多引擎组合量化交易系统

基于纯 Python 自研轻量引擎 **Nabot Native 2.0** 打造的本地 / 服务器 OKX 永续合约多币种量化交易系统（**零 Hummingbot 依赖、零 Cython / C++ 编译、无需 Docker Desktop**，直接运行于本机 Python `.venv`）。

系统采用严格零未来函数（Zero Lookahead）的因果时序设计，当前实盘默认运行 **`V10_110u_NoCarry30x_SubAcct`** 多引擎组合架构（独立小资金子账户，关闭现货 `Carry`）：以 **Core 11 币种 5m 多策略引擎 (`1.00`)** 为底座，通过 **虚拟子账本与统一净额路由** 正交叠加 **4 套 34 币种截面策略（总计 `1.30x`：`xsec_adr 0.35` + `xsec_struct 0.35` + `xsec_pcarry 0.25` + `xsec_crowd 0.35`）** 与 **外部链上/拥挤度 Feed（`OnChainDataFeed` + `CrowdMetricsFeed`，后者内置 OKX Rubik 备源）**，并由 **Downside EWMA 波动率目标 (`VT32`, 硬杠杆上限 `3.0x`)** 与可选 **45d 下行风险平价 (`ErcRiskParityController`, 默认 Shadow 模式)** 统一控盘；当资金充足且 `acctLv >= 3` 时，可开启 **Delta 中性期现套利 (`Carry 0.50`)** 切换为 **`V10_Mix35x_Clean` (`3.5x`)** 满血模式。配套全真历史因果回测模拟器、小时级归因与滑点 TCA、应急制动（`pause`/`resume`/`flatten`）、Linux `systemd` 部署与一键 GCloud 发布脚本、macOS/Windows 原生安装包与完整单元测试套件。

---

## 目录

- [核心架构与策略引擎 (`V10 多引擎组合`)](#核心架构与策略引擎-v10-多引擎组合)
- [项目结构](#项目结构)
- [支持交易对与实盘默认配置](#支持交易对与实盘默认配置)
- [快速开始](#快速开始)
- [常用命令 (Makefile / CLI / 原生启动器)](#常用命令-makefile--cli--原生启动器)
- [本地因果回测 (`okx_human_trader.py`)](#本地因果回测-okx_human_traderpy)
- [风控与执行保护机制](#风控与执行保护机制)
- [单元测试](#单元测试)
- [安全提示](#安全提示)

---

## 核心架构与策略引擎 (`V10 多引擎组合`)

实盘编排由 [`conf/scripts/conf_okx_multi.yml`](conf/scripts/conf_okx_multi.yml) 与 11 个 Core 品种配置驱动，在 [`nabot/strategy/coordinator.py`](nabot/strategy/coordinator.py) 与 [`nabot/execution/virtual_router.py`](nabot/execution/virtual_router.py) 中分为两层协同运行：

### 一、Core 11 多策略底座（5m / 15m / 1h / 4h）

核心信号模块位于 [`controllers/market_making/human_swing.py`](controllers/market_making/human_swing.py)（默认 `signal_mode: human_swing`，亦保留 `reversion` 与 `momentum` 备用模式）：

1. **主波段引擎 (`SWING` / `human_swing`)**
   - **因果多周期体制过滤**：仅读取已收盘的高周期 K 线（`4h`、`1h`、`15m`、`5m`）。做多需满足本币种 `4H Close > EMA20 > EMA50` 且 `EMA20` 上行、BTC 4H 同向共振（`require_btc_4h: true`）、11 币种全市场广度 `>= 60%`、12h 截面中位收益同向及体制存续 `>= 4h`（广度 `>= 85%` 时豁免）；亦支持 BTC 独立强趋势模式（`btc_solo_trend: true`）。
   - **5m 顺势回踩动能入场**：在趋势体制放行后捕捉 5m K 线顺势回踩 `EMA12 / EMA36` 企稳信号，结合 `MACD` 与 `RSI(9)` 动能过滤；并根据 4H 路径效率（`er4h < 0.22` 半仓）、资金费率拥挤度（`swing_crowd_fr_thresh: 0.0001` 半仓）、逆宏观多头、欧盘时段及低波环境动态缩容。
   - **三段阶梯止盈与结构追踪**：15m Wilder ATR(14) 止损 `max(2.0 * ATR_15m, 0.8%)`（上限 `15%`）；**TP1 `+2.0%` 平 `40%`** 并锁损 `+0.5%`、解锁 `1.5 * ATR_1h` 实时结构追踪（`chand_1h_live`，底线 `+0.5%`）；**TP2 `+4.5%` 平 `30%`** 并锁损 `+1.5%`；终极止盈 `50%`，最长持仓 `72 小时`（`259,200s`）。

2. **特质突破引擎 (`IDIO_SWING`)**
   - 默认启用（`enable_idio_swing: true`），捕捉单币种 12h 强相对收益与放量突破（`idio_trigger_mode: breakout`、`idio_breakout_bars: 144`、`idio_er_min: 0.35`、`idio_rs12_min: 0.020`、`idio_rvol_min: 1.25`），单笔风险 `0.75%`，最多并发 `2` 个标的。

3. **4H 核心趋势引擎 (`CORE_TREND`)**
   - 默认启用（`enable_core_trend: true`、`core_long_only: true`），以 `3x` 低杠杆与 `0.8%` 单笔风险捕捉中长线 4H 趋势（`3.0x ATR` 止损、最长持仓 `14 天`、最多 `4` 个仓位），并支持向高确定性主波段让位（`core_yield_to_swing: true`）。

4. **震荡均值回归 (`CHOP_MR`) 与资金费率逆向 Carry (`CHOP_B3`)**
   - 仅在非单边震荡期（`regime_dir == 0` 且 BTC 4H 非单边）触发：`CHOP_MR` 基于 5m 滚动 Z-Score 双向回归（`chop_mr_allow_short: true`、独立保证金比例 `8%`、净边际成本过滤 `>= 30 bps`）；`CHOP_B3` 结合实时与历史资金费率 Z-Score 做空极值正费率拥挤。
   - **C_V4 交接与确认离场**：趋势恢复时支持同向仓位无损交接（`chop_mr_same_dir_handoff: true`、`b3_handoff_same_dir: true`），逆向仓位则在趋势体制确认后离场（`chop_mr_confirmed_regime_exit: true`、`chop_b3_confirmed_regime_exit: true`）。

### 二、V10 组合叠加层与统一净额路由 (`portfolio_v31`)

由 [`nabot/strategy/v31_overlays.py`](nabot/strategy/v31_overlays.py)、[`nabot/market/wide_feed.py`](nabot/market/wide_feed.py)、[`nabot/market/onchain_feed.py`](nabot/market/onchain_feed.py)、[`nabot/market/crowd_feed.py`](nabot/market/crowd_feed.py) 与 [`nabot/execution/virtual_router.py`](nabot/execution/virtual_router.py) 实现：

1. **虚拟子账本与净额撮合 (`virtual_books: true`)**
   - Core 5m 各子策略与 1H 叠加层在各自的虚拟子账本中独立计算目标敞口，由 `V31PortfolioRouter` 汇总后**仅向 OKX 发送净 Delta 订单**，消除多策略对敲与冗余手续费。非紧急调仓优先 Maker 挂单（价差 `>= 4bps` 时自动被动优化 1 tick，`maker_reprice_s: 6` 追单一次，`maker_timeout_s: 12` 超时转市价），硬止损直接市价执行。

2. **4 套截面策略 (`1.30x` 总权重，美元 + BTC Beta 双中性)**
   - **`xsec_adr` (`0.35`)**：AQR 6 因子 + `adr_act` 链上活跃地址 4 分批截面。
   - **`xsec_struct` (`0.35`)**：慢结构低波/偏度/动量/BAB 截面（`V10_STRUCT_SLOW_FACTORS`）。
   - **`xsec_pcarry` (`0.25`)**：双向永续资金费率与基差截面（`V10_PERP_CARRY_FACTORS`）。
   - **`xsec_crowd` (`0.35`)**：账户拥挤逆向 Alpha（`V10_CROWD_CONTRA_FACTORS`），数据源由 `CrowdMetricsFeed` 拉取 Binance 公开多空账户比并在异常时自动回退至 OKX Rubik。

3. **Delta 中性期现套利 (`Carry`, 独立小资金默认关闭)**
   - 现货做多 + 永续做空赚取正资金费率（`carry_enter_fr: 0.00015`、`carry_exit_fr: 0.00003`、`carry_min_prem: -0.0010`，最多 `5` 对）；内置 OKX 账户模式校验（要求 `acctLv >= 3` 跨币种保证金模式方可开仓）。当前 `V10_110u_NoCarry30x_SubAcct` 配置默认 `carry_enabled: false`（`carry_weight: 0.00`）；当独立账户资金 `>= 500 USDT` 且 `acctLv >= 3` 时可开启 `carry_weight: 0.50`。

4. **Downside EWMA 波动率目标、45d ERC 与风控护栏**
   - 每 4 小时基于 `20 天` 半衰期下行 EWMA 波动率动态调节全局缩放系数（`target_vol: 0.32`、区间 `0.45x ~ 1.00x`），硬总杠杆上限 **`3.0x`**（开启 Carry 时为 `3.5x`），配置绝对/百分比双重回撤熔断（`max_global_drawdown_quote: 25`、`max_global_drawdown_pct: 0.15`）与 `20%` 灾难止损线。
   - 内置 `ErcRiskParityController`（`erc_shadow_enabled: true`, `erc_enabled: false`），默认以 Shadow 模式记录 45d 下行风险平价归因对照，稳定后可一键切换为实盘。

5. **实盘可观测性与应急控制（P0/P1）**
   - SQLite 自动持久化小时级权益曲线（`EquitySnapshot`）、分 Sleeve 归因（`SleeveAttribution`，含 `erc_shadow`）和逐单执行 TCA（`ExecutionTca`：Maker 成交率、超时率、滑点 bps、延迟）。
   - 支持 CLI：`nabot tca --days 7`、`nabot attribution --days 7`、`nabot pause`、`nabot resume`、`nabot flatten --yes`。
   - 支持对齐审计：`python -m scripts.audit_live_parity --db data/conf_okx_multi.sqlite --days 14`。
   - 支持一键发布：`./scripts/deploy_gcloud.sh --dry-run`。

---

## 项目结构

```text
quant_okx_trader/
├── nabot/                        # 纯 Python 轻量级核心交易引擎（0 Cython）
│   ├── types.py                  # 核心枚举与不可变领域模型
│   ├── config/                   # Pydantic v2 配置（含 PortfolioV31Config）与本地加密密钥库
│   ├── okx/                      # OKX v5 永续/现货 REST & WS 客户端、鉴权、限流与订单追踪
│   ├── market/                   # Business/Public WS 喂价 + Wide1HDataFeed (34 币种 1H 宽标的池)
│   ├── execution/                # OKXPositionManager (三段止盈/追踪) + V31PortfolioRouter (虚拟子账本净额路由)
│   ├── strategy/                 # StrategyCoordinator (Core 5m) + v31_overlays.py (XSEC/TSMOM/Carry/EWMA VT)
│   ├── storage/                  # 精简 SQLAlchemy 账本（SQLite 持久化与重启恢复）
│   ├── runtime/                  # 1s asyncio 守护引擎、status.json 快照、告警分发与 systemd 集成
│   └── cli/                      # Typer CLI (start/run/stop/status/logs/balance/history/validate/doctor/smoke-v31)
├── bin/                          # CLI 入口 (nabot, hbot, hbot-host)
├── certs/                        # 证书目录 (受 .gitignore 保护)
├── conf/                         # 策略与运行时配置
│   ├── .gitignore                # 保护加密凭据与密码校验文件
│   ├── connectors/               # 交易所连接器凭据 (初始化后生成 okx_perpetual.yml)
│   ├── controllers/              # 11 个 Core OKX 永续控制器配置 (conf_okx_pmm_*.yml)
│   └── scripts/                  # 组合编排入口 (conf_okx_multi.yml，含 portfolio_v31 与 wide_universe)
├── controllers/                  # 无状态因果信号与定仓模块
│   └── market_making/
│       ├── human_swing.py        # Core 5 支柱 (SWING / IDIO / CORE_TREND / CHOP_MR / CHOP_B3) 因果信号与定仓
│       ├── mean_reversion.py     # MeanReversionSettings 参数校验与基础均值回归计算
│       └── momentum.py           # 动量突破信号与定仓
├── data/                         # 运行时 SQLite、净值/状态快照及本地历史 K 线缓存 (okx_candles/)
├── deploy/                       # Linux 服务器运维与 systemd 部署脚本
│   ├── nabot.service             # systemd 守护单元模板（支持 LoadCredential 注入密钥）
│   ├── heartbeat.sh              # 进程与快照健康巡检脚本
│   ├── backup-sqlite.sh          # SQLite 在线备份脚本
│   └── cutover-from-hummingbot.sh # 从旧版容器迁移至原生 systemd 的切换脚本
├── docs/                         # 架构演进与去 Hummingbot 计划文档 (DE_HUMMINGBOT_PLAN.md)
├── logs/                         # 滚动运行日志
├── native/                       # 原生跨平台启动器与安装包脚本
│   ├── launcher.py               # macOS / Windows 统一本地启动入口 (无需 Docker)
│   ├── macos/                    # macOS DMG 构建脚本与交互式菜单 (build_dmg.sh, menu.sh)
│   └── windows/                  # Windows NSIS 安装脚本与快捷命令 (installer.nsi, *.cmd)
├── scripts/                      # 运维、校验与数据拉取脚本
│   ├── ensure_setup.py           # 首次运行交互写入本机密码、代理与加密 OKX API
│   ├── write_okx_keys.py         # 在本地加密写入 OKX API 密钥
│   ├── validate_mean_reversion.py # 只读校验控制器与组合配置合法性
│   ├── wait_for_bot_ready.py     # 轮询连接器、K 线喂价与杠杆设置就绪状态
│   ├── download_all_candles.py   # 全量无重合 5m K 线与历史资金费率下载器
│   └── hbot_control.sh           # 幂等停止与状态检查脚本
├── setup/                        # 纯 Python 依赖清单 (requirements.txt, requirements-prod.txt)
├── test/                         # 单元测试套件 (test/nabot/ 与 test/strategy_unit/)
├── okx_human_trader.py           # 多引擎全真因果回测模拟器 (含手续费/滑点/资金费/强平建模)
├── regime_engine.py              # 无未来函数 4H 结构 + BTC 共振 + 多币种广度研判引擎
├── chop_strategies.py            # 因果 CHOP_B3 资金费率逆向 Carry 组合管理模块
├── Makefile                      # 本地/生产环境安装、校验、测试与运维命令入口
└── start.cmd                     # Windows 源码一键启动脚本
```

---

## 支持交易对与实盘默认配置

### Core 11 永续合约配置 (`conf/controllers/conf_okx_pmm_*.yml`)

全部默认 `ONEWAY` 单向持仓、`signal_mode: human_swing`，统一启用 `IDIO_SWING`、`CORE_TREND`、`CHOP_MR` 与 `CHOP_B3`：

| 交易对 | 控制器配置 | 最大名义上限 (USDT) | 默认杠杆 | 单笔风险 (`risk_frac`) | 止盈架构 | ATR 止损倍数 |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| **BTC-USDT** | `conf_okx_pmm_btc.yml` | 300,000 | 5x | 1.5% | TP1 2.0%(40%) / TP2 4.5%(30%) / 1h Chandelier / 50% | 2.0x (15m ATR, 0.8%~15%) |
| **ETH-USDT** | `conf_okx_pmm_eth.yml` | 300,000 | 5x | 1.5% | TP1 2.0%(40%) / TP2 4.5%(30%) / 1h Chandelier / 50% | 2.0x (15m ATR, 0.8%~15%) |
| **SOL-USDT** | `conf_okx_pmm_sol.yml` | 200,000 | 5x | 1.5% | TP1 2.0%(40%) / TP2 4.5%(30%) / 1h Chandelier / 50% | 2.0x (15m ATR, 0.8%~15%) |
| **DOGE-USDT** | `conf_okx_pmm_doge.yml` | 200,000 | 5x | 1.5% | TP1 2.0%(40%) / TP2 4.5%(30%) / 1h Chandelier / 50% | 2.0x (15m ATR, 0.8%~15%) |
| **XRP-USDT** | `conf_okx_pmm_xrp.yml` | 200,000 | 5x | 1.5% | TP1 2.0%(40%) / TP2 4.5%(30%) / 1h Chandelier / 50% | 2.0x (15m ATR, 0.8%~15%) |
| **ADA-USDT** | `conf_okx_pmm_ada.yml` | 200,000 | 5x | 1.5% | TP1 2.0%(40%) / TP2 4.5%(30%) / 1h Chandelier / 50% | 2.0x (15m ATR, 0.8%~15%) |
| **SUI-USDT** | `conf_okx_pmm_sui.yml` | 200,000 | 5x | 1.5% | TP1 2.0%(40%) / TP2 4.5%(30%) / 1h Chandelier / 50% | 2.0x (15m ATR, 0.8%~15%) |
| **LINK-USDT** | `conf_okx_pmm_link.yml` | 200,000 | 5x | 1.5% | TP1 2.0%(40%) / TP2 4.5%(30%) / 1h Chandelier / 50% | 2.0x (15m ATR, 0.8%~15%) |
| **LTC-USDT** | `conf_okx_pmm_ltc.yml` | 200,000 | 5x | 1.5% | TP1 2.0%(40%) / TP2 4.5%(30%) / 1h Chandelier / 50% | 2.0x (15m ATR, 0.8%~15%) |
| **AVAX-USDT** | `conf_okx_pmm_avax.yml` | 200,000 | 5x | 1.5% | TP1 2.0%(40%) / TP2 4.5%(30%) / 1h Chandelier / 50% | 2.0x (15m ATR, 0.8%~15%) |
| **ZEC-USDT** | `conf_okx_pmm_zec.yml` | 200,000 | 5x | 1.5% | TP1 2.0%(40%) / TP2 4.5%(30%) / 1h Chandelier / 50% | 2.0x (15m ATR, 0.8%~15%) |

### 统一核心与组合参数
- **Core 仓位与风控**：`margin_ratio: 0.30`、`max_margin_cap: null`、`max_positions: 3`（TP1 锁利槽位可回收，总上限 `max_total_swing_positions: 6`）、`max_open_risk_pct: 0.032`、`corr_risk_budget: true`、`daily_loss_limit: 0.02`、`unprot_2nd_scale: 0.60`、`unprot_3rd_scale: 0.40`、`dd_derisk_thresh: 0.08`、`dd_derisk_scale: 0.50`、`eq_ma_days: 30`、`long_only: false`。
- **冷却与时效**：`executor_refresh_time: 300`（5 分钟未成交重报）、`cooldown_time: 3600`（1h）、`stop_loss_cooldown_time: 43200`（12h）、`time_limit: 259200`（72h）。
- **宽标的池 (`wide_universe`, 34 币种)**：除上述 Core 11 外，还包括 `AAVE, ALGO, APT, ARB, ATOM, BCH, BNB, COMP, CRV, DOT, DYDX, ETC, FIL, GALA, ICP, INJ, LDO, MANA, NEAR, OP, SAND, TRX, UNI`（均对 `USDT`），供 `XSEC` 与 `Carry` 叠加层使用。

### 资金规模相关参数与扩容恢复清单

当前 `conf/scripts/conf_okx_multi.yml` 针对约 **110 USDT** 独立子账户做了小资金适配。**后续追加资金后，请按下方清单及时改回大资金/满血配置：**

| 参数路径 (`conf/scripts/conf_okx_multi.yml`) | 当前值 (~110U) | 调整原因 | 扩容建议值 |
| :--- | :---: | :--- | :--- |
| `portfolio_v31.small_cap_allocator_enabled` | `true` | 小资金下剔除不可成交腿、同方向重分配权重并贪心校准美元中性 | 权益 `>= 1,500 USDT` 时改回 `false`（自然满足最小张数） |
| `portfolio_v31.xsec_tranche_phases` | `[0, 12]` | 由 4 层缩减为 2 层，使单币目标名义翻倍、减少碎单 | 权益 `>= 1,500 USDT` 时改回 `[0, 6, 12, 18]`（对齐 V10 完整回测） |
| `portfolio_v31.min_rebal_notional_usd` | `2.0` | 放行 27/34 个 OKX 最小 1 张 `<= 1.75 U` 的币种，提高执行率 | 权益 `>= 1,500 USDT` 时调回 `5.0 ~ 15.0`，减少无效碎单换手 |
| `portfolio_v31.xsec_top_k` | `3` | 小资金下提高单腿集中度，避免名义金额被过度摊薄 | 权益 `>= 1,500 USDT` 时恢复 `5` |
| `portfolio_v31.carry_enabled` / `carry_weight` / `max_gross_lev` | `false` / `0.00` / `3.0` | 110U 独立子账户关闭现货 `Carry` | 权益 `>= 500 USDT` 且 OKX `acctLv >= 3` 时可开启 `true` / `0.50` / `3.5`（`V10_Mix35x_Clean`） |
| `max_global_drawdown_quote` / `max_controller_drawdown_quote` | `25` / `15` | 按 ~110U 权益配合 `max_global_drawdown_pct: 0.15` 设定 | 追加资金后按权益同比例上调，或设为 `null` 仅保留百分比熔断 |

> 改回 `xsec_tranche_phases: [0, 6, 12, 18]` 后，请同步更新 `test/nabot/test_v31_vt35_production.py` 中的 `assert v.xsec_tranche_phases == ...` 断言。

> 修改 `conf/controllers/` 或 `conf/scripts/conf_okx_multi.yml` 后，需执行 `make stop && make start`（或重启 systemd 服务 / 启动器）使新配置生效。

---

## 快速开始

### 方式一：原生安装包（macOS / Windows）

从 [Releases](https://github.com/bastnana636-lang/okx_quant_bot/releases/latest) 下载对应安装包：

- **macOS 12+（Apple Silicon / Universal）**：下载 `nabot-*-macOS-Universal.dmg`，拖入“应用程序”并启动（打开终端交互菜单，支持启动、停止、查看状态、实时日志与更新 API 凭据）。
- **Windows 10/11 x64**：下载 `nabot-*-Windows-x64-Setup.exe`，安装后通过桌面或开始菜单快捷方式操作。

本机配置与运行时数据独立保存在用户目录，升级或卸载不会自动删除：

| 平台 | 本机数据目录 |
| :--- | :--- |
| macOS | `~/Library/Application Support/nabot` |
| Windows | `%LOCALAPPDATA%\nabot` |

---

### 方式二：从源码直接运行（推荐）

#### 1. 安装纯 Python 环境
- 仅需 Python 3.10+（推荐 Python 3.12；安装 `uv` 可显著加速环境创建），**无需 Xcode Command Line Tools / MSVC / Cython**。
- 准备 OKX API Key、Secret Key 与 Passphrase（需开启合约读取与交易权限；若启用 `Carry` 需账户处于跨币种保证金模式 `acctLv >= 3`）。
- 如需代理访问 OKX，准备本机 HTTP 代理地址（例如 `http://127.0.0.1:7897`）；留空表示直连。

```bash
# 开发 / 完整环境（含回测与测试依赖）
make install

# 生产最小依赖环境（服务器推荐）
make install-prod

# 可选：将 nabot / hbot 命令链接到 PATH
make link-cli
```

#### 2. 首次配置与启动
在仓库根目录执行对应平台启动命令：

```powershell
# Windows 10/11
.\start.cmd
```

```bash
# macOS / Linux (Makefile)
make start

# 或使用原生启动器
python3 native/launcher.py start
```

首次运行将在终端交互收集一次配置（后续启动自动读取，不会重复询问）：
1. 密钥库密码（用于加密保存 OKX API 凭据）；
2. OKX API Key、Secret Key、Passphrase；
3. 可选本地 HTTP 代理（写入 `OKX_HTTP_PROXY`）。

本机生成的敏感文件均已加入 `.gitignore` / `conf/.gitignore`：

| 内容 | 存储位置 |
| :--- | :--- |
| 密钥库密码与代理配置 | `.compose.env` |
| 密钥库密码校验 | `conf/.password_verification` |
| 加密后的 OKX API 凭据 | `conf/connectors/okx_perpetual.yml` |

#### 3. 启动自动化流程
`make start` / 启动器会自动完成：
1. 加载本机密码与代理环境变量；
2. 运行 `python -m scripts.validate_mean_reversion --config conf_okx_multi.yml` 校验全部控制器与组合参数；
3. 执行 `python -m nabot.cli.main start conf_okx_multi.yml --replace` 后台拉起纯 Python `asyncio` 守护引擎（加 `--demo` 可切换至 OKX 模拟盘）；
4. 运行 `python -m scripts.wait_for_bot_ready --config conf_okx_multi.yml` 轮询 Core 11 与宽标的池 K 线、OKX 账户 WS 及杠杆就绪状态。

如需更换已保存的 OKX API 凭据：

```bash
python3 native/launcher.py replace-keys
# 或
python3 scripts/ensure_setup.py --replace-keys
```

---

### 方式三：Linux 服务器 `systemd` 部署

仓库 `deploy/` 目录提供生产级 Linux 守护与巡检模板：
- **`deploy/nabot.service`**：`systemd` 单元模板，支持通过 `LoadCredential` 从 `/etc/nabot/password` 安全注入密钥库密码、从 `/etc/nabot/env` 加载告警 Webhook / Telegram 等环境变量；
- **`deploy/heartbeat.sh`**：配合 cron/timer 巡检进程存活与 `status.json` 新鲜度；
- **`deploy/backup-sqlite.sh`**：在线热备运行时 SQLite 账本。

### Telegram 机器人报警配置

支持通过 Telegram Bot API 实时推送启停、崩溃、WebSocket 断连/恢复、REST 对账连续失败/恢复、下单失败、回撤熔断、未托管持仓、Carry 自动降级以及平仓盈亏通知（自动走 `OKX_HTTP_PROXY` 代理，日志与错误信息自动脱敏 Token）；同时也内置只读命令监听（仅响应 `NABOT_TELEGRAM_CHAT_ID` 白名单会话）：
- `/pos`：查看当前净持仓、名义敞口、浮盈亏、Carry 现货与虚拟子账本
- `/status`：查看总权益、可用 USDT、运行时间、WS/对账健康状态、`SL Guards`、`OnChain Gate`、回撤保护与组合概览
- `/pnl`：查看今日（北京时间）/ 近 7 天 / 累计成交笔数、成交额、手续费、资金费与回撤
- `/logs [all] [条数]`：查看最近 `WARNING`/`ERROR` 日志（默认 15 条，自动脱敏 Token）
- `/help`：显示命令列表

```bash
# 交互式配置（支持留空 Chat ID 自动通过 getUpdates 检测，并自动发送测试消息）
nabot setup --telegram

# 手动测试推送与排查（未配置或发送失败返回非 0）
nabot alert-test
nabot alert-test -m "自定义测试消息"
nabot alert-test --daily-report
```

也可以直接将环境变量写入本机 `.compose.env` 或服务器 `/etc/nabot/env`：
- `NABOT_TELEGRAM_BOT_TOKEN`：@BotFather 颁发的 Bot Token
- `NABOT_TELEGRAM_CHAT_ID`：接收报警与允许查询的个人 / 群组 Chat ID
- `NABOT_TELEGRAM_THREAD_ID`：（可选）群组 Topic Thread ID
- `NABOT_TELEGRAM_COMMANDS`：（可选，默认 `1`）设为 `0` 可关闭 `/pos`、`/status` 命令监听
- `NABOT_DAILY_REPORT_TIME`：（可选，默认 `23:00`）每日持仓日报推送时间（`HH:MM`），设为 `0` / `off` 可关闭
- `NABOT_DAILY_REPORT_TZ`：（可选，默认 `Asia/Shanghai`，即北京时间 UTC+8）日报时区
- `NABOT_ALERT_MIN_LEVEL`：（可选，默认 `INFO`）最低推送级别（`INFO` / `WARNING` / `ERROR` / `CRITICAL`）
- `NABOT_ALERT_TRADE_EVENTS`：（可选，默认 `1`）设为 `0` 可关闭平仓盈亏推送，仅保留运维告警
- `NABOT_ALERT_REBAL_EVENTS`：（可选，默认 `1`）设为 `0` 可关闭调仓合并摘要推送
- `NABOT_ALERT_EQUITY_DROP_1H_PCT`：（可选，默认 `5.0`）单小时权益自高点回撤报警阈值（%），设为 `0` 关闭

---

## 常用命令 (Makefile / CLI / 原生启动器)

| Makefile 命令 | 原生启动器 / CLI 等价命令 | 说明 |
| :--- | :--- | :--- |
| `make install` | — | 创建 `.venv` 并安装纯 Python 完整依赖（无 Cython 编译） |
| `make install-prod` | — | 仅安装生产运行所需的最小依赖 (`setup/requirements-prod.txt`) |
| `make start` | `python3 native/launcher.py start` | 完成本机配置、校验参数、后台启动引擎并等待就绪 |
| `make stop` | `python3 native/launcher.py stop` | 优雅停止策略（幂等处理，不强行撤销交易所保护单） |
| `make status` | `python3 native/launcher.py status` | 终端渲染 Core 11 信号、虚拟子账本与 V10 组合持仓/盈亏 |
| `make logs` | `python3 native/launcher.py logs` | 实时跟踪策略进程滚动日志 |
| `make wait-ready` | — | 手动等待 K 线订阅与 OKX 连接就绪（支持 `READY_TIMEOUT=120`） |
| `make validate` | `nabot validate` | 只读校验所有控制器与组合配置合法性 |
| `make doctor` | `nabot doctor` | 运行环境、配置、密钥库与连通性自检 |
| `make test` | — | 使用 `coverage` 运行完整单元测试套件 (`test/nabot/` + `test/strategy_unit/`) |
| `make link-cli` | — | 将 `bin/hbot-host` 软链接到 `PATH`，在终端直接使用 `nabot` / `hbot` |
| — | `nabot balance` / `nabot history` | 查询 OKX 账户实时余额与本地账本历史成交 |
| — | `nabot tca --days 7` / `nabot attribution --days 7` | 查看执行 TCA（Maker 成交率/滑点）与分 Sleeve 收益归因 |
| — | `nabot pause` / `nabot resume` / `nabot flatten --yes` | 暂停新开仓、恢复交易、或应急撤单并市价平仓停机 |
| — | `nabot smoke-v31` | 对 V10 宽标的池与叠加层执行只读联调冒烟检查 |
| — | `nabot reset-drawdown` | 手动重置净值回撤降仓状态 |
| — | `nabot setup --telegram` / `nabot alert-test` | 交互式配置并测试 Telegram 机器人报警推送 |
| — | `python3 native/launcher.py replace-keys` | 重新输入并加密覆盖本机 OKX API 凭据 |

---

## 本地因果回测 (`okx_human_trader.py`)

仓库根目录提供与实盘 Core 信号高度对齐的 **无未来函数全真回测引擎**（[`okx_human_trader.py`](okx_human_trader.py) + [`regime_engine.py`](regime_engine.py) + [`chop_strategies.py`](chop_strategies.py)）：
- 严格遵循第 $i$ 根 5m K 线收盘计算信号、第 $i+1$ 根开盘撮合成交；
- 按实盘摩擦建模：Maker 入场 `0.02%`（零滑点）、主动止损/追踪/时间离场按 Taker `0.05% + 0.02%` 滑点、目标止盈按 Maker `0.02%`、每 8 小时结算真实历史资金费率、逐仓强平线校验，并内置单日回撤熔断（`--daily-loss-limit`）、同向未浮盈并发降仓与横截面候选排序（`--signal-ranking`）。

常用回测示例：

```bash
# 重新下载全量无重合 5m K 线与历史资金费率（默认从 2023-05-05 至今，并清理旧重叠切片）
python3 scripts/download_all_candles.py

# 使用预设周期（可选：all, 2years, prev_year, 1year, 6months, last_month；默认 all）
python3 okx_human_trader.py --period all

# 指定任意 UTC 日期范围（自动从 OKX API 补充本地 data/okx_candles/ 缺口并缓存）
python3 okx_human_trader.py --start-date 2025-01-01 --end-date 2025-06-30

# 仅使用本地缓存回测、不联网拉取，并关闭某项震荡子引擎进行消融对比
python3 okx_human_trader.py --period 1year --no-fetch --no-chop-b3
```

运行完成后将在 `data/` 下生成：
- 逐笔交易台账：`data/okx_human_trades_log.csv`
- 完整 Markdown 绩效报告：`data/okx_human_trades_log.md`
- 净值与回撤四联图：`data/okx_human_trading_performance.png`

---

## 风控与执行保护机制

1. **组合级波动率目标、总杠杆封顶与熔断自动平仓**：`EwmaVolTargetController` 每 4 小时基于 20 天下行 EWMA 波动率动态缩放组合敞口（目标波动率 `32%`），并强制限制总名义杠杆不超过 `3.0x`（开启 Carry 时 `3.5x`），叠加 `20%` 灾难止损线；触发全局回撤熔断（`max_global_drawdown_quote` / `max_global_drawdown_pct`）时自动调用 `emergency_flatten()` 市价平仓、核对残余持仓并以退出码 `10` 停机告警。
2. **相关性风险预算与单日回撤熔断**：Core 引擎启用 7 天 BTC 相关性单因子风险预算（`max_open_risk_pct: 0.032`）、未保护并发仓位递减缩放（第 2/3 笔分别按 `0.60x / 0.40x`）、单日回撤熔断（`daily_loss_limit: 0.02`）以及净值曲线自适应降仓（回撤 `>= 8%` 且低于 30 日均线时自动降仓至 `0.50x`）。
3. **账户实盘状态同步与账户模式门控**：启动及运行期间持续与 OKX 账户持仓、挂单和 SQLite 账本对账；`Carry` 模块在下单前强制检查 `acctLv >= 3`（跨币种保证金），未满足时自动跳过并告警。
4. **盘口点差保护与 Maker 优先执行**：下单前校验盘口有效性与点差上限（`max_bid_ask_spread_pct: 0.002`），按合约最小步长量化价格与张数；非紧急离场与净额调仓优先 Maker 挂单 `12s` 超时回退市价，硬止损直接市价执行。
5. **未成交订单超时刷新与 Kill Switch**：Core 挂单超过 `executor_refresh_time`（默认 `300s`）或信号翻转时自动撤单释放额度；任一控制器设置 `manual_kill_switch: true` 时，`StrategyCoordinator` 会停止该品种开仓并触发清理。

---

## 单元测试

测试套件分为 `test/nabot/`（纯 Python 引擎基础、OKX 客户端与宽标的池喂价、持仓管理与虚拟路由、C12-F2 与 V3.1/V4 生产组合回归、运维加固与 CLI）与 `test/strategy_unit/`（因果无未来函数校验、体制引擎、`CHOP_MR / CHOP_B3`、执行策略与原生启动器）：

```bash
# 快速运行全部单元测试
.venv/bin/python -m pytest -q test/nabot test/strategy_unit

# 运行完整测试套件并收集覆盖率
make test
```

---

## 安全提示

- **API 凭证隔离**：OKX API 经密钥库密码加密后保存在 `conf/connectors/okx_perpetual.yml`，密钥库密码与代理配置保存在 `.compose.env`，两者均被 Git 忽略。**切勿手动提交或泄露这两个文件**。
- **本机密码等效于启动钥匙**：`.compose.env` 中的 `HBOT_PASSWORD`（或服务器上的 `/etc/nabot/password`）用于免交互启动策略进程，请确保文件权限为 `0600`。
- **实盘前验证**：调整杠杆、组合权重、波动率目标或子引擎开关前，建议先运行 `make validate`、`nabot smoke-v31` 与回测验证，并在 `--demo` 模拟盘或小资金下观察运行。
