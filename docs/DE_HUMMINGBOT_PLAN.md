# 去 Hummingbot 化架构重构计划（Banot Native 2.0）

> **核心策略：彻底去框架、不重复造轮子、100% 纯 Python（零 Cython）**
>
> 不是把 `hummingbot` 字面改名，也不是从零重写已经踩过坑的 OKX 协议细节，更不是再造一个缩小版 Hummingbot V2 通用框架；而是采用 **「核心原语直接搬运复用 + 框架胶水替换为极简纯 Python 原生实现」** 的务实路线：
>
> 1. **直接搬运复用（低风险、零重踩坑）**：把 `hummingbot/` 中经过实盘验证的 OKX v5 签名/下单/撤单/`ctVal` 精度/WS 解析、OKX K 线拉取与对齐、`ETHKeyFileSecretManger` 加密、最小 SQLAlchemy 落盘模型、以及 `cli/bot.py + cli/engine.py` 的 `status.json` 守护进程模式**剥离父类继承后直接抽出**（涉及源码合计仅 ~3,800 行，且原本就是 100% 纯 Python）；
> 2. **轻量纯 Python 替换框架胶水（彻底摆脱 Cython 与多层抽象）**：用标准 `asyncio` 1 秒调度循环替代 `Clock.pyx + HummingbotApplication + TradingCore + StrategyV2Base`；用专为本策略定制的 `PositionManager` 替代通用 `ExecutorOrchestrator + PositionExecutor`；
> 3. **策略内核零改动接入**：`human_swing.py`、`regime_engine.py`、`chop_strategies.py`、`ml_meta_filter.py` 100% 原封不动接入，确保实盘与 `okx_human_trader.py` 回测零偏差。

---

## 1. 现状审计：真正有用的代码不到 8%

在 `feat/slim-banot`（commit `4feb7de`）删掉 29 万行非 OKX / Docker / Gateway 代码后，当前 `hummingbot/` 目录依然残留 **336 个文件、51,194 行代码、61 个 Cython 文件（28 个 `.pyx` + `.pxd`）**：

| 模块 | 当前文件数 | 当前行数 | Cython | 处置方式 |
| :--- | :---: | :---: | :---: | :--- |
| `hummingbot/connector/derivative/okx_perpetual/` | 11 | 2,593 | 0 | **搬运核心逻辑**（鉴权、下单/撤单构造、`ctVal` 精度、WS 解析、资金费率、历史稳定性补丁），剥离 5 层连接器基类 |
| `hummingbot/data_feed/candles_feed/okx_perpetual_candles/` | 3 | 179 | 0 | **搬运核心逻辑**（REST 预热参数、`before/after` 时间对齐、WS 推送解析），改为单 WS 复用 44 路订阅 |
| `hummingbot/client/config/config_crypt.py` | 1 | 184 | 0 | **整文件直接搬运**（`ETHKeyFileSecretManger`，100% 兼容存量密钥库，仅解耦路径常量） |
| `hummingbot/model/`（仅 `order` / `trade_fill` / `funding_payment` / `sql_connection_manager`） | 4 / 17 | 439 / 1,139 | 0 | **直接搬运 4 个核心文件**，100% 兼容现有 `data/conf_okx_multi.sqlite` 与历史统计；其余 13 个无用表/迁移脚本删除 |
| `hummingbot/cli/bot.py` & `engine.py` & 核心子命令 | ~10 / 23 | ~1,200 / 3,858 | 0 | **复用守护进程模式**（`data/bot/{meta,status}.json`、`bot.pid`、`SIGUSR1`/`SIGTERM`）与精简 `typer` 子命令 |
| `hummingbot/connector/` 基础层 + `test_support` + `utilities` | 42 | 11,891 | 12 | **全部删除**（摆脱 `ConnectorBase.pyx` / `ExchangeBase.pyx` / `PerpetualDerivativePyBase` / `BudgetChecker`） |
| `hummingbot/core/`（`clock.pyx`、`order_book.pyx`、`pubsub.pyx`、`web_assistant`、`rate_oracle` 等） | 96 | 8,973 | 33 | **全部删除**（用原生 `asyncio` + `aiohttp` + 轻令牌桶 + BBO 字典替代） |
| `hummingbot/strategy/` + `strategy_v2/`（含 `backtesting/`、`PositionExecutor`） | 52 | 10,721 | 16 | **全部删除**（用策略专属 `PositionManager` 替代通用 V2 执行器体系；回测已有 `okx_human_trader.py`） |
| `hummingbot/client/`（`ui/` TUI、`command/`、`config/` 反射树、`HummingbotApplication`） | 45 | 9,177 | 0 | **全部删除**（不再依赖 `prompt_toolkit` 与交互式客户端） |
| **总计** | **336** | **51,194** | **61** | **重构后收口至 ~22 个纯 Python 文件 / ~3,800–4,200 行，0 Cython** |

### 核心收益

- **彻底告别 Cython / C++ 编译**：删除全部 28 个 `.pyx` 与 `setup.py build_ext`，安装不再需要 Xcode Command Line Tools / MSVC，macOS DMG / Windows 安装包不再拷贝 `.so`，跨 Python 版本零折腾。
- **调用链从 10+ 层压平到 3 层**：`CLI → TradingEngine (asyncio 1s loop) → OKXClient / MarketData / SignalEngine / PositionManager`，每一行实盘逻辑尽在掌握。
- **连接与内存开销骤降**：去掉 11 个 400 档 Cython 深度订单簿（改用轻量 `bbo-tbt`），44 个独立 K 线连接合并为 1 条 OKX Business WS 复用订阅。
- **零重踩坑 & 存量无感升级**：OKX 细节、加密密钥文件、SQLite 历史库、11 份 `conf/controllers/conf_okx_pmm_*.yml` 全部直接兼容。

---

## 2. 架构对比与“搬运 vs 重写”精确边界

### 2.1 新旧架构对照

```mermaid
flowchart TB
    subgraph OLD["现状：Hummingbot 框架束缚 (~51,000 行 + 61 Cython)"]
        direction TB
        O1["banot CLI / launcher"] --> O2["HummingbotApplication + TradingCore + Runner"]
        O2 --> O3["Clock.pyx + PubSub.pyx + NetworkIterator.pyx"]
        O3 --> O4["V2WithControllers + StrategyV2Base"]
        O4 --> O5["11x PMMSimpleController"]
        O5 --> O6["44x CandlesFeed + 11x 400档 OrderBook.pyx"]
        O4 --> O7["ExecutorOrchestrator + PositionHold + PositionExecutor"]
        O7 --> O8["5层 ConnectorBase.pyx 继承链 + WebAssistant"]
        O7 --> O9["SQLAlchemy 17表 + db_migration"]
    end

    subgraph NEW["目标：Banot Native 2.0 (~4,000 行纯 Python / 0 Cython)"]
        direction TB
        N1["banot CLI / native launcher"] --> N2["TradingEngine (标准 asyncio 1s 循环 + status.json 进程模型)"]
        N2 --> N3["OKXMarketData (复用 okx_perpetual_candles 对齐逻辑，1条 Business WS 44路K线 + 1条 Public WS BBO/Mark/FR)"]
        N2 --> N4["SignalCoordinator (100% 原封不动调用 human_swing / regime_engine / chop_strategies / ml_meta_filter)"]
        N4 --> N5["OKXPositionManager (策略原生状态机: Maker入场 → TP1 50% → 保本+0.5% → 1h Chandelier → TP2 8% / SL / 72h超时)"]
        N5 --> N6["OKXClient (直接搬运 okx_perpetual 签名/下单/撤单/ctVal/WS/费率逻辑 + aiohttp)"]
        N5 --> N7["SQLite Ledger (复用精简 SQLAlchemy 3-4张核心表，零迁移兼容旧库)"]
    end
```

### 2.2 源码级「搬运复用」清单（直接抽出，去框架基类）

| 原文件路径 | 原行数 | 抽取内容 | 剥离的 Hummingbot 依赖 | 目标位置 |
| :--- | :---: | :--- | :--- | :--- |
| `hummingbot/connector/derivative/okx_perpetual/okx_perpetual_auth.py` | 132 | OKX v5 HMAC-SHA256 REST 签名 + WS Login payload | 去掉 `AuthBase`/`RESTRequest`/`WSRequest` 包装，改为返回标准 headers dict | `banot/okx/auth.py` |
| `hummingbot/connector/derivative/okx_perpetual/okx_perpetual_constants.py` | 188 | REST/WSS URL（含 `DEFAULT`/`AWS`/`DEMO`）、全部 endpoint 常量、状态映射、错误码、限流配置 | 去掉 `hummingbot.core.data_type` 枚举引用，改引 `banot.types` | `banot/okx/constants.py` |
| `hummingbot/connector/derivative/okx_perpetual/okx_perpetual_derivative.py` | 1,047 | 下单/撤单/查单参数构造、`instruments` 规则与 `ctVal` 精确换算（无取整 bug）、余额/持仓解析、批量 `/trade/fills`、合并 `/market/tickers`、杠杆与 `net_mode` 设置 | 剥离 `PerpetualDerivativePyBase` 5 层继承链与 Cython 事件发射，直接用 `aiohttp.ClientSession` + 轻量 `TokenBucket` | `banot/okx/client.py` |
| `hummingbot/connector/derivative/okx_perpetual/okx_perpetual_user_stream_data_source.py` + `okx_perpetual_api_order_book_data_source.py` | 751 | Private WS（`account`/`positions`/`orders`）订阅登录解析 + Public WS（`bbo-tbt`/`mark-price`/`funding-rate`）订阅解析 + 25s `ping`/`pong` 保活 | 去掉 400 档 `OrderBook` 差分快照逻辑与 `WSAssistant` 工厂，改为直接基于 `aiohttp.ClientWebSocketResponse` | `banot/okx/ws.py` |
| `hummingbot/data_feed/candles_feed/okx_perpetual_candles/okx_perpetual_candles.py` + `constants.py` | 176 | REST K 线翻页参数（`before`/`after` 毫秒换算）、倒序解析、WS `candle*` 消息解析与秒级时间戳对齐 | 剥离 `CandlesBase` / `NetworkIterator`，由单条 Business WS 统一复用订阅 11 币种 × 4 周期（44 路） | `banot/market/candles.py` |
| `hummingbot/client/config/config_crypt.py` | 184 | `ETHKeyFileSecretManger`、`store_password_verification`、`validate_password`（PBKDF2/scrypt + AES-128-CTR + Keccak256 MAC） | 仅替换第 12 行 `CONF_DIR_PATH` 导入；**100% 兼容用户已有 `conf/.password_verification` 与 `conf/connectors/okx_perpetual.yml`** | `banot/config/secrets.py` |
| `hummingbot/model/{order,trade_fill,funding_payment,sql_connection_manager}.py` | 439 | `Order`、`TradeFill`、`FundingPayment` SQLAlchemy ORM 表定义与 SQLite 连接管理 | 删除其余 13 张无用表（LP/RangePosition/MarketState/InventoryCost）及 `db_migration`；新增 1 张 `active_positions` 表用于重启恢复；**100% 兼容现有 `data/conf_okx_multi.sqlite`** | `banot/storage/db.py` |
| `hummingbot/cli/bot.py` + `engine.py` | 504 | `data/bot/{meta,status}.json` 原子写入、`bot.pid` 进程校验、`SIGUSR1` 按需刷新、`SIGTERM`/`SIGINT` 优雅退出、`tail_lines` | 剥离 `HummingbotApplication` / `TradingCore` / `wait_for_gateway_ready`，直接驱动 `banot.runtime.engine.TradingEngine` | `banot/runtime/daemon.py` & `state.py` |

> **说明（关于 SQLAlchemy vs 标准库 `sqlite3`）**：由于 SQLAlchemy 是纯 Python 库（无编译负担），直接搬运上述 4 个文件（439 行）可以零风险兼容历史 `data/conf_okx_multi.sqlite` 与 `banot history` 统计逻辑，大幅缩短迁移周期。如后续追求极致精简依赖，可在 Phase 6 之后随时将 `banot/storage/db.py` 内部替换为标准库 `sqlite3`，对外接口保持不变。

### 2.3 轻量纯 Python 替换框架胶水的设计

#### (1) 标准 `asyncio` 1 秒调度引擎（替代 `Clock.pyx` + `HummingbotApplication` + `StrategyV2Base` + `V2WithControllers`）

不再维护 Cython `TimeIterator` 树和复杂的异步事件总线上报，主引擎只有一个清晰、可单步调试的 1 秒循环：

```python
# 伪代码示意：banot/runtime/engine.py 核心主循环（约 150-200 行）
while not stop_event.is_set():
    now = time.time()
    # 1. 推进所有活跃仓位状态机（检查入场挂单刷新/TP1/Chandelier/TP2/SL/超时/外部强平对账）
    await position_manager.on_tick(now)

    # 2. 若风控未熔断，计算 11 币种共享体制缓存（BTC 4H + 广度 + 7d 相关性）并评估各币种入场/平仓信号
    if not risk_guard.halted:
        regime_ctx = market_data.compute_shared_regime(now)  # 复用 human_swing / regime_engine
        for pair_cfg in bot_config.pairs:
            await signal_coordinator.evaluate_pair(pair_cfg, regime_ctx, now)

    # 3. 定时 REST 兜底对账（如每 30s 同步一次余额/持仓/fills，防止 WS 漏包）与 2s status.json 快照
    await reconciler.maybe_sync(now)
    await asyncio.sleep(max(0.0, 1.0 - (time.time() - now)))
```

#### (2) 策略专属 `OKXPositionManager`（替代 `ExecutorOrchestrator` + `PositionHold` + 通用 `PositionExecutor`）

通用 `PositionExecutor` 之所以晦涩（近千行代码 + 大量打补丁的 `getattr` 钩子），是因为它既要兼容现货/合约/对冲/多执行器叠加，又要在外部用 `PMMSimpleController` 通过私有属性反向读写它的状态。

重写为策略原生 `OKXPositionManager` 后，每个交易对对应一个结构清晰、类型安全的 `ManagedPosition` 状态机：

```text
[OPENING]  LIMIT_MAKER (post_only) 挂单入场
    │  ├─ 超过 executor_refresh_time (300s) 未成交 → 撤单结束（或触发下根 K 线重评）
    │  ├─ post_only 拒单 / 被撤单且 0 成交 → 结束（保留已部分成交转入 ACTIVE）
    │  └─ 成交（或部分成交后撤余单）
    ▼
[ACTIVE]   持仓管理（按毛收益率 gross_pnl_pct 与回测严格对齐）
    │  ├─ SWING 模式：
    │  │    1. (可选) SoftBE 触发 → 抬高 effective_sl_floor
    │  │    2. 挂 TP1 (+2.0%, 50% 仓位 LIMIT)；若半仓 < minSz 则标记 tp1_skipped_small
    │  │    3. TP1 成交 → 尾仓 effective_sl_floor 上移至 +0.5% + 标记 tp1_protected=True（自动释放槽位 recycle_tp1_slots）
    │  │    4. 解锁 1h Chandelier 实时追踪（peak - 1.5 * ATR_1h，底线 +0.5%）
    │  │    5. 维护 TP2 (+8.0%, 剩余仓位 LIMIT；仓位变动自动撤单重挂对齐数量)
    │  │    6. 任一触发 [触及 effective_sl_floor / 触及 Chandelier 止损线 / 超过 72h] → 撤掉所有挂单 + 市价全平
    │  ├─ CHOP_MR / CHOP_B3 模式：
    │  │    1. 维护固定 TP 限价单
    │  │    2. 任一触发 [ATR 止损 / 超时 (8h or 24h) / 趋势体制恢复 (regime_dir != 0)] → 撤单 + 市价全平
    │  └─ 备用 reversion / momentum 模式：
    │       通过同一 ExitPlan 参数化（take_profit_quote / fixed_unrealized_tp_quote / trailing_stop）
    ▼
[CLOSING]  等待平仓单完全成交（若撤单/部分成交，严格累加 cum_close_filled，剩余量继续市价兜底）
    ▼
[CLOSED]   写入 SQLite (orders / fills / funding_payments)，触发冷却期计时（普通冷却 / 止损冷却），清理活跃状态
```

**顺带解决原 Hummingbot 的两个长期痛点**：
1. **重启不丢状态**：`ManagedPosition` 每次状态跃迁（入场价、`tp1_done`、`effective_sl_floor`、`peak_gross_pnl`、开仓时间、策略模式 `SWING`/`CHOP_MR`/`CHOP_B3`）同步持久化到 SQLite `active_positions` 表；进程重启时自动与 OKX 实际持仓核对并恢复接管，不再丢失 TP1 与 Chandelier 状态。
2. **消除同步阻塞与私有属性 Hack**：把原来 `pmm_simple.py` 里的同步 `requests.get` 资金费率历史改为 `OKXMarketData` 异步缓存；把动态挂在 `MarketDataProvider` 上的 `_human_swing_regime_cache`、`_human_swing_open_risk_meta`、`_human_swing_equity_state` 变成显式强类型字段，11 个币种共享同一份干净状态。

#### (3) 策略内核 100% 原封不动接入

以下 4 个核心研究/信号文件**不改算法、不改参数、不破坏与回测的逐行一致性**：
- `controllers/market_making/human_swing.py`（迁入或直接 import）
- `regime_engine.py`（保持顶层独立，实盘与回测共用）
- `chop_strategies.py`（保持顶层独立，实盘与回测共用）
- `ml_meta_filter.py`（保持顶层独立，实盘与回测共用）
- `controllers/market_making/mean_reversion.py` & `momentum.py`（保持参数 Schema 与备用模式兼容）

---

## 3. 目标目录结构

```text
quant_okx_trader/
├── banot/                          # 纯 Python 轻量交易引擎（~4,000 行，0 Cython）
│   ├── __init__.py
│   ├── types.py                    # Side, OrderType, OrderState, PositionMode, CloseType, TradingRule, Order, Position, FundingInfo
│   ├── config/
│   │   ├── settings.py             # Pydantic v2 配置模型（完全兼容现有 conf/controllers/conf_okx_pmm_*.yml）
│   │   └── secrets.py              # [搬运] ETHKeyFileSecretManger（100% 兼容存量密钥库）
│   ├── okx/
│   │   ├── constants.py            # [搬运] OKX v5 URL / endpoint / 状态码 / 限流表（支持 DEFAULT/AWS/DEMO）
│   │   ├── auth.py                 # [搬运] OKX v5 HMAC-SHA256 REST & WS Login 签名
│   │   ├── rate_limiter.py         # 极简异步令牌桶限流器（~80 行）
│   │   ├── ws.py                   # [搬运+精简] Public / Business / Private 三通道 WS（aiohttp，25s ping/pong，断线重连）
│   │   ├── order_tracker.py        # 单调订单状态机 + clOrdId 幂等追踪
│   │   └── client.py               # [搬运+去基类] OKXPerpClient（下单/撤单/ctVal 精度/余额/持仓/批量 fills/合并 tickers/杠杆）
│   ├── market/
│   │   ├── candles.py              # [搬运+整合] OKX K 线 REST 预热 + 单条 Business WS 复用 44 路订阅
│   │   ├── ticker.py               # 轻量 BBO (bbo-tbt) + MarkPrice + FundingRate + 异步历史资金费率缓存
│   │   └── store.py                # MarketDataStore（统一对外行情视图 + 显式共享 RegimeCache / 7d 相关性 / 开放风险账本）
│   ├── execution/
│   │   ├── models.py               # ExitPlan / ManagedPosition 数据模型
│   │   └── position_manager.py     # 策略原生 OKXPositionManager（C6 完整离场 + 部分成交对齐 + SQLite 重启恢复）
│   ├── strategy/
│   │   ├── coordinator.py          # 替代 pmm_simple.py 中的编排胶水（直接调用 human_swing / regime_engine / chop_strategies）
│   │   ├── human_swing.py          # 原封不动接入（仅解耦类型导入）
│   │   ├── mean_reversion.py       # 原封不动接入
│   │   └── momentum.py             # 原封不动接入
│   ├── storage/
│   │   └── db.py                   # [搬运+精简] SQLAlchemy 核心 4 表（Order / TradeFill / FundingPayment / ActivePosition）
│   ├── runtime/
│   │   ├── state.py                # [搬运] data/bot/{meta,status}.json & bot.pid 原子读写与进程校验
│   │   ├── logging_setup.py        # 滚动结构化日志（logs/logs_<name>.log）
│   │   └── engine.py               # 标准 asyncio 1s 主循环 + 2s 快照 + SIGUSR1/SIGTERM 优雅停机 + 全局风控熔断
│   └── cli/
│       └── main.py                 # 精简 Typer CLI（start / stop / status / logs / balance / history / validate / doctor / setup）
├── conf/                           # 保持完全兼容：conf/scripts/conf_okx_multi.yml、conf/controllers/*.yml、conf/connectors/okx_perpetual.yml
├── native/                         # macOS / Windows 原生启动器与打包脚本（去掉 .so 复制逻辑）
├── scripts/                        # 仅保留 download_all_candles.py 等独立辅助脚本
├── okx_human_trader.py             # 历史回测引擎（零依赖，继续作为一致性黄金基准）
├── regime_engine.py                # 4H 体制与广度引擎（原封不动）
├── chop_strategies.py              # CHOP_B3 资金费率 Carry 引擎（原封不动）
├── ml_meta_filter.py               # ML 元过滤模块（原封不动）
└── test/                           # 策略单测 + 搬运模块单测 + Mock OKX 端到端集成测试
```

---

## 4. 必须保留的历史实盘修复清单（防倒退基线）

以下均已在历史 commit（`22a723e`、`482cbce`、`8dcbc16`、`9b2b60f`）中踩坑验证过，搬运与重写时必须全部保留并有对应单测覆盖：

1. **OKX 持仓张数精度（`ctVal`）**：`Decimal(pos) * Decimal(ctVal)` 严禁取整截断（对应 `test_okx_position_amount_no_integer_rounding`）。
2. **OKX API 限流防炸**：
   - 批量 `GET /api/v5/trade/fills?instType=SWAP` 代替 11 币种逐个请求；
   - `get_last_traded_prices()` 合并并发 in-flight Task，避免并发打爆 `/api/v5/market/tickers`；
   - 启动期健康检查去重节流，44 路 K 线不再各自独立连 WS 和轮询 `/api/v5/public/time`；
   - OKX WS 使用 443 端口 + 25s 应用层 `ping`/`pong` 保活 + `OKX_HTTP_PROXY` 透传。
3. **部分成交与撤单累计账本**：入场或平仓单被撤销/部分成交时，精确累加 `cum_open_filled` / `cum_close_filled`，且 `TP2` 限价单在仓位变化时自动撤单重挂匹配剩余数量（对应 `test_review_fixes.py`）。
4. **C6 完整离场与风控一致性**：
   - 毛收益触发（`use_gross_pnl_triggers=True`）；
   - `TP1` 半仓低于最小下单量自动跳过并标记；
   - `TP1` 成交后立即释放新开仓槽位（`recycle_tp1_slots`）并解锁 `1h Chandelier`（`1.5 * ATR_1h`，底线 `+0.5%`）；
   - 7d BTC 相关性风险预算、净值曲线 8% 回撤 + 30d MA 动态降仓、4H ER 软缩容、BTC 广度降权 / Solo 趋势 / 特质突破、CHOP_MR / CHOP_B3 震荡隔离与趋势恢复立即清仓。
5. **自定义 `clOrdId` 前缀**：去掉写死的 Hummingbot Broker ID（`93027a12dac34fBC`），改用干净可配置前缀（如 `bnt`），仍满足 OKX ≤32 位字母数字规则。

---

## 5. 分阶段实施路线图（渐进式替换，每阶段可独立验证与回滚）

在 Phase 5 模拟盘/小资金实盘灰度验证通过前，**不删除 `hummingbot/`**，保证随时可一键回切旧版本。

### Phase 0：冻结基线与 OKX 报文 Fixtures（0.5 天）
- 从 `feat/slim-banot` 切出开发分支 `feat/banot-native`，打备份 tag `pre-banot-native`。
- 运行 `make test` 记录基线通过情况。
- 整理一组脱敏的 OKX v5 REST/WS JSON 响应样本存入 `test/fixtures/okx/`（覆盖 11 币种 `instruments`、`balance`、`positions`、`orders`、`fills`、`candles`、`bbo-tbt`、`funding-rate`、`funding-rate-history`）。
- **验收**：基线测试 100% 通过，离线 Fixtures 就绪。

### Phase 1：直接搬运核心基础模块 — 类型、配置、加密、SQLAlchemy 落盘与进程状态（1 天）
- 创建 `banot/types.py` 与 `banot/config/settings.py`（兼容加载全部 11 份现有 `conf/controllers/conf_okx_pmm_*.yml` 与 `conf/scripts/conf_okx_multi.yml`）。
- **直接搬运** `config_crypt.py` → `banot/config/secrets.py`（保留 `ETHKeyFileSecretManger`，仅替换路径常量）。
- **直接搬运并精简** `order.py` / `trade_fill.py` / `funding_payment.py` / `sql_connection_manager.py` → `banot/storage/db.py`，新增 `ActivePosition` 表用于重启恢复。
- **直接搬运** `cli/bot.py` → `banot/runtime/state.py` + `logging_setup.py`。
- **验收**：新增单测验证能够无报错解密现有 `conf/connectors/okx_perpetual.yml`、读取现有 `data/conf_okx_multi.sqlite` 并校验全部 11 个实盘 YAML。

### Phase 2：搬运 OKX 核心逻辑并整合单 WS 行情层（2 天）
- **搬运去基类**：从 `okx_perpetual/` 抽取签名、常量、下单/撤单参数、`ctVal` 量化、余额/持仓解析、批量 fills、合并 tickers 与 WS 解析 → 落盘为 `banot/okx/{constants,auth,rate_limiter,ws,order_tracker,client}.py`。
- **搬运并整合 K 线**：从 `okx_perpetual_candles/` 抽取 REST 预热与对齐逻辑，用 **1 条 Business WS 复用 44 路订阅**替代 44 个独立连接 → `banot/market/candles.py`。
- 实现 `banot/market/{ticker,store}.py`：1 条 Public WS 订阅 11 币种 `bbo-tbt`/`mark-price`/`funding-rate` + 异步 `funding-rate-history` 缓存 + 显式共享体制/相关性/开放风险状态。
- **验收**：
  - `aioresponses` + 本地 Mock WS 覆盖断线重连、25s ping/pong 超时重连、Post-Only 拒单、11 币种 `ctVal` 精度量化等全部单测；
  - 在 OKX Demo 盘（`--demo` / `x-simulated-trading: 1`）跑通冒烟脚本：44 路 K 线拉满 + BBO 实时更新 + 设杠杆 + 下 Post-Only 单 + 撤单 + 市价开平仓闭环。

### Phase 3：实现策略专属 `OKXPositionManager`（1.5–2 天）
- 编写 `banot/execution/{models,position_manager}.py`，原生实现：
  - `SWING` 完整状态机（`LIMIT_MAKER` 300s 刷新 → `SoftBE` → `TP1 50%` → 保本 `+0.5%` + 槽位回收 → `1h Chandelier` → `TP2 8%` / `ATR SL` / `72h` 超时）；
  - `CHOP_MR` / `CHOP_B3` 固定 TP + ATR SL + 超时 + 体制反转即平；
  - 备用 `reversion` / `momentum` 模式支持；
  - 每次状态变更持久化至 `active_positions` 表，启动时自动与交易所真实持仓对账恢复。
- 将原 `test_execution_policy.py`、`test_exit_architecture.py`、`test_review_fixes.py` 从 `ast.parse("hummingbot/...")` 改造为直接测试 `OKXPositionManager` 的真实单元测试。
- **验收**：所有执行/离场/部分成交/TP1 跳过小单/重启恢复单测 100% 通过。

### Phase 4：原封不动接入策略内核并校验回测一致性（1 天）
- 编写薄胶水 `banot/strategy/coordinator.py`（取代 `pmm_simple.py` 中与 Hummingbot 交互的壳子），直接调用未改动的 `human_swing.py`、`regime_engine.py`、`chop_strategies.py`、`ml_meta_filter.py`（以及备用 `mean_reversion.py`、`momentum.py`）。
- 彻底移除 `requests.get` 同步拉资金费率与 `MarketDataProvider` 动态私有属性挂载。
- **验收**：`test_human_swing_perf_and_parity.py`、`test_c6_champion_and_ml_causality.py`、`test_chop_strategies.py`、`test_regime_engine.py` 全绿；历史 K 线回放核对新引擎信号、定仓、离场与 `okx_human_trader.py` 100% 一致。

### Phase 5：纯 Python `asyncio` 主引擎、精简 CLI 与灰度验证（1.5 天）
- 实现 `banot/runtime/engine.py`（1s `asyncio` 主循环 + 2s 定时/`SIGUSR1` 写 `status.json` + `SIGTERM` 优雅停机撤未成交挂单 + 全局/单币种回撤与 `manual_kill_switch`）。
- 实现精简 `banot/cli/main.py`（`start` / `stop` / `status` / `logs` / `balance` / `history` / `validate` / `doctor` / `setup`，保留 `--json` 输出与绩效矩阵表格）。
- 切换 `native/launcher.py`、`Makefile`、`scripts/hbot_control.sh`、`scripts/wait_for_bot_ready.py`、`bin/banot` 指向 `python -m banot.cli`。
- **灰度验证**：OKX Demo 盘连续跑 24h（覆盖断网/重连/重启接管） → 小资金实盘观察 48–72h。
- **验收**：`test_bot_lifecycle.py`、`test_native_launcher.py` 全绿；端到端实盘行为与预期一致。

### Phase 6：物理清零 `hummingbot/` 与 Cython 构建链（0.5–1 天）
- 删除整个 `hummingbot/`、`test/hummingbot/`、`test/mock/`、`scripts/v2_with_controllers.py`、`bin/hummingbot*.py`、`bin/conf_migration_script.py`、`compile`、`compile.bat` 及 `setup.py` 中的 Cython 构建逻辑。
- 切换为纯 Python `pyproject.toml`（PEP 621），瘦身 `setup/requirements.txt` 与 `Makefile`（删掉 `build-ext`）。
- 更新 `native/macos/build_dmg.sh`（去掉 `.so` 拷贝）、`native/windows/installer.nsi`、`README.md`、`GCLOUD.md`。
- **验收**：全局无任何 `hummingbot` 导入残留；干净环境无 C++ 编译器 30 秒内完成 `make install`；全量 `pytest` 通过；macOS DMG / Windows 安装包构建并启动成功。

---

## 6. 依赖瘦身清单

| 类别 | 可直接移除的依赖 | 保留的核心运行时依赖（100% 纯 Python / 官方 wheel） |
| :--- | :--- | :--- |
| **编译工具链** | `cython`、Xcode CLT / MSVC、`setup.py build_ext` | **无** |
| **TUI / 杂项** | `prompt_toolkit`、`pyperclip`、`six`、`bidict`、`cachetools`、`tqdm`、`async-timeout`、`Brotli`、`pyjwt`、`ruamel.yaml`、`base58`、`ujson`、`requests`（主引擎移除） | `aiohttp`、`pydantic`、`PyYAML`、`typer`、`psutil`、`tabulate` |
| **加密与落盘** | — | `cryptography`、`pycryptodome`（复用 `ETHKeyFileSecretManger` Keccak256 兼容存量密钥）、`sqlalchemy`（复用核心 4 表兼容存量 SQLite；未来可随时换标准库 `sqlite3`） |
| **策略与回测** | — | `numpy`、`pandas`（`scipy` / `numba` / `matplotlib` / `scikit-learn` 放在可选 `[research]` 组） |

---

## 7. 关键风险与验证门禁

| 风险 | 门禁措施 |
| :--- | :--- |
| **OKX 精度 / `ctVal` 换算出错** | 直接复用已验证的 `ctVal` 逻辑 + 11 币种真实 `instruments` 单测 + OKX Demo 盘逐币种下单实测 |
| **代理环境下 WSS 假死/丢包** | 25s 应用层 `ping`/`pong` 超时强制重连 + K 线陈旧检测自动 REST 补洞 + Private WS 重连后立即全量 REST 对账 |
| **Post-Only 瞬间撤单与状态竞态** | `OrderTracker` 单调终态不可回退 + `clOrdId` 幂等键 + 局部持仓锁 |
| **重启后孤儿仓位失去止损/TP1 状态** | `ActivePosition` 状态落盘至 SQLite，启动时自动与 OKX 实际持仓核对并恢复接管 |
| **与回测引擎发生信号漂移** | `human_swing.py` / `regime_engine.py` / `chop_strategies.py` 零改动；每阶段必过 `test_human_swing_perf_and_parity.py` |
| **灰度异常需要紧急回退** | Phase 6 前完整保留 `hummingbot/` 与 `pre-banot-native` Git Tag，随时 1 条命令切回旧引擎 |

---

## 8. 下一步立即可执行动作

确认本计划后，建议立即按以下顺序开工：

1. 打备份 tag `pre-banot-native` 并切出 `feat/banot-native` 分支；
2. 完成 **Phase 0 + Phase 1**（跑通当前基线测试，搬运 `secrets.py`、`db.py`、`state.py` 并搭建 `banot/types.py` & `banot/config/settings.py`）；
3. 随后集中推进 **Phase 2（OKX 搬运 + 单 WS 44 路 K 线）** 并在 OKX Demo 盘跑通闭环验证。
