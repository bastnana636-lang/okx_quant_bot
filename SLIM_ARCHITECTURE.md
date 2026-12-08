# 轻量去容器化改造方案（裁剪版 Hummingbot 路线）

## 1. 目标与核心思路

**目标**：保留现有策略、OKX 永续连接器、V2 控制器编排及运维稳定性，**脱离 Docker Desktop 与官方全量 Hummingbot 镜像**，将本项目瘦身为可直接在本机 Python 环境运行与打包的独立交易系统。

**核心思路（路线 1：裁剪底座，不重写执行引擎）**：
- **策略与研究层不动**：完整保留 `controllers/market_making/`、`regime_engine.py`、`chop_strategies.py`、`ml_meta_filter.py`、`okx_human_trader.py` 及 `test/strategy_unit/`。
- **底座做“减法”**：只保留 Hummingbot 支撑 **OKX 永续合约 + Strategy V2 + CLI Engine** 所需的最小核心子集，清除其他 40+ 交易所、Gateway/DEX、旧策略模板及链上重依赖。
- **运行方式去 Docker 化**：用本地编译的核心 Cython 扩展 + 精简 `venv`/原生打包替代 `docker-compose.yml` 中的镜像挂载模式。

---

## 2. 模块保留与裁剪清单

### 2.1 保留部分（核心资产）
| 模块 | 对应路径 | 作用 |
| :--- | :--- | :--- |
| **策略与风控大脑** | `controllers/market_making/`、`regime_engine.py`、`chop_strategies.py` | `human_swing` / `CHOP_MR` / `CHOP_B3` 因果信号与定仓 |
| **V2 编排与状态机** | `scripts/v2_with_controllers.py`、`hummingbot/strategy/strategy_v2_base.py`、`hummingbot/strategy_v2/executors/position_executor/`、`executor_orchestrator.py` | 多币种调度、已魔改的 TP1 / 保本 / Chandelier 执行器 |
| **OKX 连接器与喂价** | `hummingbot/connector/derivative/okx_perpetual/`、`hummingbot/data_feed/candles_feed/okx_perpetual_candles/`、`market_data_provider.py` | OKX V5 WS/REST、规则精度、`5m/15m/1h/4h` K 线喂价 |
| **底座核心运行时** | `hummingbot/core/`、`hummingbot/connector/` 基础类、`hummingbot/model/`、`markets_recorder.py` | `Clock`、限频、订单追踪、SQLite 成交落盘 |
| **凭据与无头运维壳** | `hummingbot/cli/engine.py`、`commands/start.py` & `status.py`、`hummingbot/client/config/config_crypt.py`、`scripts/` | `hbot start/stop/status`、`status.json` 快照、密钥加密 |

### 2.2 裁剪部分（移除对象）
1. **其他交易所与 Gateway**：删除 `hummingbot/connector/exchange/`、`hummingbot/connector/gateway/`、`hummingbot/connector/derivative/` 下除 `okx_perpetual` 外的所有连接器（保留 `test_support` 中单测所需 mock）。
2. **多余 K 线喂价与执行器**：`hummingbot/data_feed/candles_feed/` 仅保留 `okx_perpetual_candles` 与基类；`hummingbot/strategy_v2/executors/` 仅保留 `position_executor`、`executor_orchestrator.py`、`executor_base.py`、`data_types.py`。
3. **旧 V1 策略与 TUI/MQTT**：删除 `hummingbot/strategy/` 下 `amm_arb`、`pure_market_making`、`avellaneda_market_making` 等 V1 策略；弱化或剥离交互式 TUI 与 `remote_iface/mqtt.py`（实盘仅用 `cli/engine.py` 无头模式）。
4. **重型三方依赖**：精简 `setup.py`，移除 `web3`、`eth-account`（若保留 `ETHKeyFileSecretManger` 需评估是否保留轻量依赖或替换为纯 `cryptography`）、`solders`、`aptos-sdk`、`injective-py`、`xrpl-py`、`lighter-sdk`、`decibel-python-sdk`、`aiomqtt` 等非 OKX 必需库。

---

## 3. 关键技术点（为什么能跑通 & 要注意什么）

1. **核心 `.pyx` 保留编译**
   - `okx_perpetual` 和 `StrategyV2Base` 依赖 `Clock.pyx`、`ConnectorBase.pyx`、`ExchangeBase.pyx`、`OrderBook.pyx`、`TradingRule.pyx` 等 Cython 模块。
   - 裁剪 `setup.py` 后，只编译保留下来的少量 `.pyx`（编译时间与体积会大幅下降），输出本地 `.so` / `.pyd` 即可直接运行，无需再依赖 Docker 镜像里的环境。
2. **静态注册表解耦**
   - 清理 `AllConnectorSettings`、`CandlesFactory`、`ExecutorOrchestrator` 中对已删交易所/执行器的硬编码引用或动态发现逻辑，确保启动与 `validate_mean_reversion.py` 不报 `ImportError`。
3. **原生启动器切换**
   - 将 `native/launcher.py`、`Makefile` 从 `docker compose up / docker exec hbot ...` 改为直接拉起本地 `venv`（或打包后的可执行文件）执行 `hbot start conf_okx_multi.yml --v2-script`。
   - 原先 `docker-compose.yml` 里以 `:ro` 挂载的 18 个补丁文件直接“转正”为本地源码唯一版本，消除双份同步问题。

---

## 4. 分阶段推进顺序

1. **阶段一：本地直跑验证（先不断臂）**
   - 先不删代码，仅精简依赖并本机编译核心 `.pyx`，跑通 `pytest` 与本地 `hbot start`（连 OKX 模拟盘），验证脱离 Docker 可直接运行。
2. **阶段二：清理非 OKX 模块与依赖**
   - 按“裁剪清单”移除无关连接器、旧策略、Gateway 与链上 SDK，清理 `AllConnectorSettings` / `CandlesFactory` 引用并补齐回归测试。
3. **阶段三：统一打包与运维入口**
   - 调整 `native/launcher.py`、`native/macos/`、`native/windows/` 脱离 Docker Desktop，直接分发本地 Python 运行时或单包应用，更新 `Makefile` 与 `README.md`。
