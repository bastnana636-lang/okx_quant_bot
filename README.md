# banot — OKX 多引擎永续合约量化交易系统

基于纯 Python 自研轻量引擎 **Banot Native 2.0** 打造的本地 OKX 永续合约多币种量化交易系统（**零 Hummingbot 依赖、零 Cython / C++ 编译、无需 Docker Desktop**，直接运行于本机 Python `.venv`）。采用严格零未来函数（Zero Lookahead）的因果时序设计，实盘默认以 **4H 多周期结构 + BTC 共振 + 11 币种全市场广度过滤** 的双向顺势波段引擎（`human_swing`）为核心，并在非单边震荡期正交叠加 **局部均值回归 (`CHOP_MR`)** 与 **资金费率极值逆向 Carry (`CHOP_B3`)** 引擎；配套全真历史回测模拟器、macOS/Windows 原生安装包与完整单元测试套件。

---

## 目录

- [核心特性与策略引擎](#核心特性与策略引擎)
- [项目结构](#项目结构)
- [支持交易对与实盘默认配置](#支持交易对与实盘默认配置)
- [快速开始](#快速开始)
- [常用命令 (Makefile 与原生启动器)](#常用命令-makefile-与原生启动器)
- [本地因果回测 (`okx_human_trader.py`)](#本地因果回测-okx_human_traderpy)
- [风控与执行保护机制](#风控与执行保护机制)
- [单元测试](#单元测试)
- [安全提示](#安全提示)

---

## 核心特性与策略引擎

实盘核心控制器 [`PMMSimpleController`](controllers/market_making/pmm_simple.py) 支持三种信号模式（`signal_mode`: `human_swing`、`reversion`、`momentum`）。当前 [`conf/scripts/conf_okx_multi.yml`](conf/scripts/conf_okx_multi.yml) 与 11 个品种配置全部默认运行 **`human_swing` 多引擎正交组合**：

1. **主引擎：多周期共振双向波段 (`SWING` / `human_swing`)**
   - **因果多周期体制过滤**：仅读取已收盘的高周期 K 线（`4h`、`1h`、`15m`、`5m`），跨控制器共享缓存市场状态。做多需同时满足本币种 `4H Close > EMA20 > EMA50` 且 `EMA20` 上行、BTC 4H 同向共振（`require_btc_4h: true`）、11 币种全市场广度 `>= 60%`（`Close_1h > EMA20_1h` 且 `Close_4h > EMA20_4h`）及 12h 截面中位收益为正（做空反之）。
   - **5m 顺势回踩动能入场**：在趋势体制放行后，捕捉 5m K 线在 `EMA144 / EMA288` 趋势排列下回踩 `EMA12 / EMA36` 企稳收阳（或承压收阴）、配合 `MACD` 柱线与 `RSI(9)` 动能的信号，通过 `LIMIT_MAKER` 挂单入场（可选 `max_dist_e144_atr15` 防追尾过滤，C5 实盘默认设为 `0` 关闭，避免误杀慢牛与深回踩趋势单）。
   - **等风险定仓、相关性风险预算与动态降仓**：单笔风险预算为可用权益的 `1.5%`（`risk_frac: 0.015`），单笔保证金按纯权益 `20%` 比例动态放大（取消固定 `$2,500` 上限，释放复利空间）；启用 7 天 BTC 相关性单因子风险预算（`max_open_risk_pct: 0.032`、`corr_risk_budget: true`）与净值曲线自适应降仓（当回撤 `>= 8%` 且低于 `30d` 权益均线时自动降仓至 `0.50x`，恢复后自动回升）；当 4H 72h 路径效率 `er4h < 0.22` 时自动半仓缩容（`0.5x`）。
   - **自适应 ATR 止损与两阶梯复合离场 (`分批 TP1 + 1h Chandelier`)**：15m Wilder ATR(14) 止损 `max(2.0 * ATR_15m, 0.8%)`（上限 `15%`）；达 `+2.0%` 时限价平掉 `50%` 仓位锁利并将尾仓止损上移至 `+0.5%`，同时解锁 `1.5 * ATR_1h` 结构追踪（`chand_1h_live`，底线 `+0.5%`）；最终目标止盈 `+8.0%`，最长持仓 `72 小时`（`259,200s`）（可选前置 `SoftBE` 默认关闭以避免回踩扫损）。

2. **震荡引擎 A：局部均值回归 (`CHOP_MR`)**
   - 严格隔离于非单边震荡窗口（`regime_dir == 0`、BTC 4H 非单边、且本币种与 BTC 的 `4H ER < 0.18`）。
   - 基于 96 根 5m K 线滚动 Z-Score 与 `EMA288` 过滤：做多 `-4.0 <= Z <= -1.8` 且 `Close > EMA288`；做空 `2.5 <= Z <= 4.0` 且 `Close < EMA288`。
   - 独立小仓低杠杆隔离（默认 `3x` 杠杆、单笔保证金上限 `min(权益 5%, 800 USDT)`、`5.0 * ATR_15m` 止损并限制在 `1.5% ~ 8%`、最长持仓 `8 小时`）；一旦趋势体制恢复（`regime_dir != 0`），立即主动平仓让位。

3. **震荡引擎 B：资金费率极值逆向 Carry (`CHOP_B3`)**
   - 仅在非单边震荡期触发（`regime_dir == 0`、BTC 4H 非单边、`er4h < 0.25`）。
   - 结合 OKX 实时资金费率与近 90 期历史费率滚动 Z-Score，当正费率拥挤且短线超买衰竭时（`fr >= 0.00015` 或 `fr >= 0.00008` 且 `fr_z >= 1.4`，同时满足 `Close > EMA144`、`RSI(9) >= 58` 且收阴线）做空逆向 Carry（仅做空，止盈 `3.0%`、`4.0 * ATR_15m` 止损范围 `1.5% ~ 6%`、最长持仓 `24 小时`；趋势恢复即主动清仓）。

4. **兼容备用模式 (`reversion` / `momentum`)**
   - 控制器亦保留基础 Z-Score 均值回归（`reversion`，支持 `take_profit_quote` 现金止盈与 `fixed_unrealized_tp_quote` 固定未实现止盈）及短线动量（`momentum`）模式，可在 `conf/controllers/*.yml` 中通过修改 `signal_mode` 切换。

---

## 项目结构

```text
quant_okx_trader/
├── banot/                        # 纯 Python 轻量级核心交易引擎（0 Cython）
│   ├── types.py                  # 核心枚举与不可变领域模型
│   ├── config/                   # Pydantic v2 配置与本地加密密钥库（兼容既有 keystore）
│   ├── okx/                      # OKX v5 永续合约 REST/WS 客户端、鉴权、限流与订单追踪
│   ├── market/                   # 单路 Business WS 复用 44 条 K 线 + Public WS BBO/Mark/资金费率
│   ├── execution/                # 策略原生 OKXPositionManager（C6 完整离场 + SQLite 重启恢复）
│   ├── strategy/                 # StrategyCoordinator（原封不动接入 human_swing/regime/chop）
│   ├── storage/                  # 精简 SQLAlchemy 账本（兼容既有 sqlite 历史库）
│   ├── runtime/                  # 标准 asyncio 1s 守护引擎、status.json 快照与滚动日志
│   └── cli/                      # 精简 Typer CLI（start/stop/status/logs/balance/history/validate/doctor/setup）
├── bin/                          # CLI 入口 (banot, hbot, hbot-host)
├── certs/                        # 证书目录 (受 .gitignore 保护)
├── conf/                         # 策略与运行时配置
│   ├── .gitignore                # 保护加密凭据与密码校验文件
│   ├── conf_client.yml           # banot 客户端基础配置
│   ├── conf_fee_overrides.yml    # 交易所费率覆盖配置
│   ├── hummingbot_logs.yml       # 日志级别与文件滚动配置
│   ├── connectors/               # 交易所连接器凭据 (初始化后生成 okx_perpetual.yml)
│   ├── controllers/              # 11 个 OKX 永续交易对控制器配置 (conf_okx_pmm_*.yml)
│   └── scripts/                  # 多控制器编排入口 (conf_okx_multi.yml)
├── controllers/                  # V2 策略控制器与无状态因果信号模块
│   └── market_making/
│       ├── pmm_simple.py         # 主控制器 (协调 human_swing / CHOP_MR / CHOP_B3 / reversion / momentum)
│       ├── human_swing.py        # human_swing、CHOP_MR、CHOP_B3 因果信号与等风险定仓
│       ├── mean_reversion.py     # MeanReversionSettings 参数校验与基础均值回归计算
│       └── momentum.py           # 动量突破信号与定仓
├── data/                         # 运行时数据 (sqlite、bot 快照) 及本地历史 K 线缓存 (okx_candles/)
├── docs/                         # 架构与重构计划文档 (DE_HUMMINGBOT_PLAN.md)
├── logs/                         # 策略运行日志
├── native/                       # 原生跨平台启动器与安装包脚本 (banot)
│   ├── launcher.py               # macOS / Windows 统一本地启动入口 (无需 Docker)
│   ├── macos/                    # macOS DMG 构建脚本与交互式菜单 (build_dmg.sh, menu.sh)
│   └── windows/                  # Windows NSIS 安装脚本与快捷命令 (installer.nsi, *.cmd)
├── scripts/                      # 运维与启动校验脚本
│   ├── ensure_setup.py           # 首次运行交互写入本机密码、代理与加密 OKX API
│   ├── write_okx_keys.py         # 在本地加密写入 OKX API 密钥
│   ├── validate_mean_reversion.py # 只读校验控制器配置、参数边界与离场 Schema
│   ├── wait_for_bot_ready.py     # 轮询连接器、K 线喂价与杠杆设置就绪状态
│   └── hbot_control.sh           # 幂等停止与状态检查脚本
├── setup/                        # 纯 Python 依赖清单 (requirements.txt)
├── test/                         # 单元测试套件 (test/banot/ 与 test/strategy_unit/)
├── okx_human_trader.py           # 多引擎全真因果回测模拟器 (含手续费/滑点/资金费/强平建模)
├── regime_engine.py              # 无未来函数 4H 结构 + BTC 共振 + 多币种广度研判引擎
├── chop_strategies.py            # 因果 CHOP_B3 资金费率逆向 Carry 组合管理模块
├── Makefile                      # 本地环境安装、编译扩展与运维统一命令入口
└── start.cmd                     # Windows 源码一键启动脚本
```

---

## 支持交易对与实盘默认配置

默认通过 `conf/scripts/conf_okx_multi.yml` 并发调度 **11 组 OKX 永续合约**（全部为 `ONEWAY` 单向持仓，`signal_mode: human_swing`，并启用 `chop_mr_enabled: true` 与 `chop_funding_enabled: true`）：

| 交易对 | 控制器配置 | 最大名义上限 (USDT) | 杠杆 | 单笔风险 (`risk_frac`) | 止盈与离场架构 | ATR 止损倍数 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **BTC-USDT** | `conf_okx_pmm_btc.yml` | 300,000 | 15x | 1.5% | TP1 2%(50%->+0.5%) / 1h Chandelier / TP2 8% | 2.0x (15m ATR, 0.8%~15%) |
| **ETH-USDT** | `conf_okx_pmm_eth.yml` | 300,000 | 15x | 1.5% | TP1 2%(50%->+0.5%) / 1h Chandelier / TP2 8% | 2.0x (15m ATR, 0.8%~15%) |
| **SOL-USDT** | `conf_okx_pmm_sol.yml` | 200,000 | 10x | 1.5% | TP1 2%(50%->+0.5%) / 1h Chandelier / TP2 8% | 2.0x (15m ATR, 0.8%~15%) |
| **DOGE-USDT** | `conf_okx_pmm_doge.yml` | 200,000 | 10x | 1.5% | TP1 2%(50%->+0.5%) / 1h Chandelier / TP2 8% | 2.0x (15m ATR, 0.8%~15%) |
| **XRP-USDT** | `conf_okx_pmm_xrp.yml` | 200,000 | 10x | 1.5% | TP1 2%(50%->+0.5%) / 1h Chandelier / TP2 8% | 2.0x (15m ATR, 0.8%~15%) |
| **ADA-USDT** | `conf_okx_pmm_ada.yml` | 200,000 | 10x | 1.5% | TP1 2%(50%->+0.5%) / 1h Chandelier / TP2 8% | 2.0x (15m ATR, 0.8%~15%) |
| **SUI-USDT** | `conf_okx_pmm_sui.yml` | 200,000 | 10x | 1.5% | TP1 2%(50%->+0.5%) / 1h Chandelier / TP2 8% | 2.0x (15m ATR, 0.8%~15%) |
| **LINK-USDT** | `conf_okx_pmm_link.yml` | 200,000 | 10x | 1.5% | TP1 2%(50%->+0.5%) / 1h Chandelier / TP2 8% | 2.0x (15m ATR, 0.8%~15%) |
| **LTC-USDT** | `conf_okx_pmm_ltc.yml` | 200,000 | 10x | 1.5% | TP1 2%(50%->+0.5%) / 1h Chandelier / TP2 8% | 2.0x (15m ATR, 0.8%~15%) |
| **AVAX-USDT** | `conf_okx_pmm_avax.yml` | 200,000 | 10x | 1.5% | TP1 2%(50%->+0.5%) / 1h Chandelier / TP2 8% | 2.0x (15m ATR, 0.8%~15%) |
| **ZEC-USDT** | `conf_okx_pmm_zec.yml` | 200,000 | 10x | 1.5% | TP1 2%(50%->+0.5%) / 1h Chandelier / TP2 8% | 2.0x (15m ATR, 0.8%~15%) |

其它统一核心参数（位于 `conf/controllers/conf_okx_pmm_*.yml`）：
- **仓位与风险预算**：`max_positions: 3`、`margin_ratio: 0.20`、`max_margin_cap: null`（纯权益比例）、`max_open_risk_pct: 0.032`、`corr_risk_budget: true`、`dd_derisk_thresh: 0.08`、`dd_derisk_scale: 0.50`、`eq_ma_days: 30`、`long_only: false`
- **冷却与时效**：`executor_refresh_time: 300`（5 分钟未成交重报）、`cooldown_time: 3600`、`stop_loss_cooldown_time: 3600`、`time_limit: 259200`（72h）
- **广度与阶梯离场细节**：`min_breadth_frac: 0.60`、`er4h_soft_thresh: 0.22`、`er4h_soft_scale: 0.50`、`max_dist_e144_atr15: 0`、`soft_be_trig_pct: 0.0`、`soft_be_lock_atr15_mult: -99.0`、`tp1_frac: 0.50`、`tp1_pct: 0.020`、`tp1_be_lock_pct: 0.005`、`swing_trail_mode: chand_1h_live`、`trail_arm_mode: tp1`、`trail_atr_pb_mult: 1.5`、`trail_floor_pct: 0.005`

> 修改 `conf/controllers/` 下的实盘配置后，需要执行 `make stop && make start`（或通过启动器停止并重启）才会重新加载生效。

---

## 快速开始

### 方式一：原生安装包

从 [Releases](https://github.com/bastnana636-lang/okx_quant_bot/releases/latest) 下载对应安装包：

- **macOS 12+（Apple Silicon / Universal）**：下载 `banot-*-macOS-Universal.dmg`，打开后将 `banot` 拖入“应用程序”并启动（打开终端交互菜单，支持启动、停止、查看状态、实时日志与更新 API 凭据）。
- **Windows 10/11 x64**：下载 `banot-*-Windows-x64-Setup.exe`，安装后可通过桌面或开始菜单中的快捷方式操作。

无需安装 Docker Desktop。本机配置与运行时数据独立保存在用户目录，升级或卸载不会自动删除：

| 平台 | 本机数据目录 |
| :--- | :--- |
| macOS | `~/Library/Application Support/banot` |
| Windows | `%LOCALAPPDATA%\banot` |

---

### 方式二：从源码直接运行（推荐）

#### 1. 安装纯 Python 环境（无需 C++ 编译工具链）
- 仅需本机安装 Python 3.10+（推荐 Python 3.12；推荐安装 `uv` 加速环境创建），**无需 Xcode Command Line Tools / MSVC / Cython**。
- 准备 OKX API Key、Secret Key 与 Passphrase（需开启合约读取与交易权限）。
- 若需代理访问 OKX，请填写本机代理地址（例如 `http://127.0.0.1:7897`）；留空表示直连。

```bash
# 创建 .venv 并安装纯 Python 依赖
make install

# 可选：将 banot / hbot 命令链接到 PATH
make link-cli
```

#### 2. 首次配置与启动
在仓库根目录执行对应平台的启动命令：

```powershell
# Windows 10/11
.\start.cmd
```

```bash
# macOS / Linux (使用原生启动器)
python3 native/launcher.py start

# 或使用 Makefile (Linux / macOS)
make start
```

首次运行将在终端交互收集一次配置（后续启动自动读取，不会重复询问）：
1. 密钥库密码（用于加密保存 OKX API 凭据）；
2. OKX API Key、Secret Key、Passphrase；
3. 可选本地 HTTP 代理（写入 `OKX_HTTP_PROXY`）。

本机生成的敏感文件及路径均已加入 `.gitignore` / `conf/.gitignore`：

| 内容 | 存储位置 |
| :--- | :--- |
| 密钥库密码与代理配置 | `.compose.env` |
| 密钥库密码校验 | `conf/.password_verification` |
| 加密后的 OKX API 凭据 | `conf/connectors/okx_perpetual.yml` |

#### 3. 启动自动化流程
配置完成后，启动器 / `make start` 会自动执行：
1. 导出本机密码与代理环境变量；
2. 运行 `python -m scripts.validate_mean_reversion --config conf_okx_multi.yml` 校验所有控制器配置与参数合法性；
3. 执行 `python -m banot.cli.main start conf_okx_multi.yml --replace` 在本地后台拉起纯 Python `asyncio` 策略引擎（加 `--demo` 可切换至 OKX 模拟盘）；
4. 运行 `python -m scripts.wait_for_bot_ready --config conf_okx_multi.yml` 轮询各品种 K 线、OKX 账户 WebSocket 与杠杆配置就绪状态。

如需更换已保存的 OKX API 凭据：

```bash
python3 native/launcher.py replace-keys
# 或
python3 scripts/ensure_setup.py --replace-keys
```

---

## 常用命令 (Makefile 与原生启动器)

| Makefile 命令 | 原生启动器等价命令 | 说明 |
| :--- | :--- | :--- |
| `make install` | — | 创建 `.venv`、安装精简依赖并编译本机 Cython 扩展 |
| `make build-ext` | — | 仅重新编译本地 `.pyx` Cython 扩展 |
| `make start` | `python3 native/launcher.py start` | 首次完成本机配置，校验参数并本地启动策略，等待数据就绪 |
| `make stop` | `python3 native/launcher.py stop` | 优雅停止策略（幂等处理，不强行撤销交易所保护单） |
| `make status` | `python3 native/launcher.py status` | 终端打印各交易对实时信号、持仓与盈亏状态 |
| `make logs` | `python3 native/launcher.py logs` | 实时跟踪策略进程输出日志 |
| `make wait-ready` | — | 手动检查各交易对 K 线订阅与 OKX 连接就绪进度（可通过 `READY_TIMEOUT=120` 调整超时） |
| `make test` | — | 使用 `coverage` 运行完整测试集（策略单测 + OKX 连接器 + V2 控制器/执行器 + CLI） |
| `make link-cli` | — | 将 `bin/hbot-host` 软链接到 `PATH`，在终端直接使用 `banot` / `hbot` |
| — | `python3 native/launcher.py replace-keys` | 重新输入并加密覆盖本机 OKX API 凭据 |

---

## 本地因果回测 (`okx_human_trader.py`)

仓库根目录提供了与实盘核心信号高度对齐的 **无未来函数全真回测引擎**（[`okx_human_trader.py`](okx_human_trader.py) + [`regime_engine.py`](regime_engine.py) + [`chop_strategies.py`](chop_strategies.py)）：
- 严格遵循第 $i$ 根 5m K 线收盘计算信号、第 $i+1$ 根开盘撮合成交；
- 默认按实盘摩擦建模：Maker 入场 `0.02%`（零滑点）、主动止损/追踪/时间离场按 Taker `0.05% + 0.02%` 滑点、目标止盈按 Maker `0.02%`、每 8 小时结算资金费率（支持读取历史真实资金费率 CSV）、逐仓强平线校验，并内置单日回撤熔断（`--daily-loss-limit`）、同向未浮盈并发降仓与横截面候选排序（`--signal-ranking`）。

常用回测示例：

```bash
# 重新下载全量无重合 5m K线与历史资金费率（默认从 2023-05-05 至今，并清理旧重叠切片）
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

1. **禁止同向叠加与外部仓位保护**：开仓前检查活跃执行器、控制器内部持仓以及交易所账户实时持仓（`connector.account_positions`），存在未完成订单或已有持仓时严格禁止重复开仓；全市场同时最多持有 `max_positions`（默认 3）个标的。
2. **挂单价差与点差保护**：下单前检查盘口买一/卖一价有效性与实时点差（`max_bid_ask_spread_pct: 0.002`），按交易规则量化价格与数量并确保 Post-Only 挂单不会直接吃单穿盘。
3. **未成交订单超时刷新**：入场挂单超出 `executor_refresh_time`（`human_swing` 模式默认 `300s`）或信号方向翻转时，自动撤销空单释放额度；已部分成交的仓位不会按空单逻辑误撤。
4. **震荡策略趋势让位机制**：一旦 `4H + BTC + 全市场广度` 重新确认单边趋势（`regime_dir != 0`），运行中的 `CHOP_MR` 与 `CHOP_B3` 执行器会立即收到平仓指令主动退出。
5. **Kill Switch 支持**：任一控制器配置 `manual_kill_switch: true` 时，`v2_with_controllers.py` 会停止该控制器并平掉其活跃执行器。

---

## 单元测试

`test/strategy_unit/` 提供了针对执行策略、因果无未来函数校验、体制引擎、`CHOP_MR / CHOP_B3`、配置边界、原生启动器及生命周期管理的独立单元测试套件；运行 `make test` 则会覆盖全量策略单测、OKX 永续连接器、Strategy V2 控制器/执行器与 `banot` CLI 测试：

```bash
# 快速运行策略单元测试
.venv/bin/python -m pytest -q test/strategy_unit

# 运行完整测试套件（含连接器与 CLI）
make test
```

---

## 安全提示

- **API 凭证隔离**：OKX API 经密钥库密码加密后保存在 `conf/connectors/okx_perpetual.yml`，密钥库密码与代理配置保存在 `.compose.env`，两者均被 Git 忽略。**切勿手动提交或泄露这两个文件**。
- **本机密码等效于启动钥匙**：`.compose.env` 中的 `HBOT_PASSWORD` 用于免交互启动策略进程，请确保本机文件权限安全（`ensure_setup.py` 默认设置为 `0600`）。
- **实盘前验证**：在调整杠杆、风险比例（`risk_frac`）或启用/关闭子引擎前，建议先通过 `okx_human_trader.py` 回测并与小额名义本金实盘观察验证。
