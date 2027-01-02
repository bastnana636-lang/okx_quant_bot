"""OKX v5 Perpetual Swap constants, endpoints, and protocol mappings."""

from __future__ import annotations

from nabot.types import OrderState, OrderType, PositionMode

EXCHANGE_NAME = "okx_perpetual"
REST_API_VERSION = "v5"
CLIENT_ID_PREFIX = "bnt"
MAX_ID_LEN = 32

DEFAULT_DOMAIN = "okx_perpetual"
AWS_DOMAIN = "okx_perpetual_aws"
DEMO_DOMAIN = "okx_perpetual_demo"

REST_URLS = {
    DEFAULT_DOMAIN: "https://www.okx.com",
    AWS_DOMAIN: "https://aws.okx.com",
    DEMO_DOMAIN: "https://www.okx.com",
}

WSS_PUBLIC_URLS = {
    DEFAULT_DOMAIN: f"wss://ws.okx.com/ws/{REST_API_VERSION}/public",
    AWS_DOMAIN: f"wss://wsaws.okx.com/ws/{REST_API_VERSION}/public",
    DEMO_DOMAIN: f"wss://wspap.okx.com/ws/{REST_API_VERSION}/public?brokerId=9999",
}

WSS_PRIVATE_URLS = {
    DEFAULT_DOMAIN: f"wss://ws.okx.com/ws/{REST_API_VERSION}/private",
    AWS_DOMAIN: f"wss://wsaws.okx.com/ws/{REST_API_VERSION}/private",
    DEMO_DOMAIN: f"wss://wspap.okx.com/ws/{REST_API_VERSION}/private?brokerId=9999",
}

WSS_BUSINESS_URLS = {
    DEFAULT_DOMAIN: f"wss://ws.okx.com/ws/{REST_API_VERSION}/business",
    AWS_DOMAIN: f"wss://wsaws.okx.com/ws/{REST_API_VERSION}/business",
    DEMO_DOMAIN: f"wss://wspap.okx.com/ws/{REST_API_VERSION}/business?brokerId=9999",
}

WS_PING_INTERVAL_S = 25.0
WS_PING_TEXT = "ping"
WS_PONG_TEXT = "pong"
WS_LOGIN_PATH = "/users/self/verify"

POSITION_MODE_MAP = {
    PositionMode.ONEWAY: "net_mode",
    PositionMode.HEDGE: "long_short_mode",
}
POSITION_MODE_REVERSE = {v: k for k, v in POSITION_MODE_MAP.items()}

ORDER_TYPE_MAP = {
    OrderType.LIMIT: "limit",
    OrderType.MARKET: "market",
    OrderType.LIMIT_MAKER: "post_only",
}
ORDER_TYPE_REVERSE = {v: k for k, v in ORDER_TYPE_MAP.items()}

ORDER_STATE_MAP = {
    "live": OrderState.OPEN,
    "filled": OrderState.FILLED,
    "partially_filled": OrderState.PARTIALLY_FILLED,
    "canceled": OrderState.CANCELED,
    "mmp_canceled": OrderState.CANCELED,
}

# REST endpoints
EP_SERVER_TIME = "/api/v5/public/time"
EP_INSTRUMENTS = "/api/v5/public/instruments"
EP_MARK_PRICE = "/api/v5/public/mark-price"
EP_FUNDING_RATE = "/api/v5/public/funding-rate"
EP_FUNDING_RATE_HISTORY = "/api/v5/public/funding-rate-history"
EP_TICKERS = "/api/v5/market/tickers"
EP_INDEX_TICKERS = "/api/v5/market/index-tickers"
EP_BOOKS = "/api/v5/market/books"
EP_CANDLES = "/api/v5/market/candles"
EP_MARK_PRICE_CANDLES = "/api/v5/market/mark-price-candles"
EP_INDEX_CANDLES = "/api/v5/market/index-candles"

# OKX Unified Account levels (GET /api/v5/account/config -> acctLv)
ACCT_LV_SIMPLE = 1
ACCT_LV_SINGLE_CCY = 2
ACCT_LV_MULTI_CCY = 3
ACCT_LV_PORTFOLIO = 4

EP_ACCOUNT_BALANCE = "/api/v5/account/balance"
EP_ACCOUNT_CONFIG = "/api/v5/account/config"
EP_SET_POSITION_MODE = "/api/v5/account/set-position-mode"
EP_SET_LEVERAGE = "/api/v5/account/set-leverage"
EP_POSITIONS = "/api/v5/account/positions"
EP_BILLS = "/api/v5/account/bills"

EP_PLACE_ORDER = "/api/v5/trade/order"
EP_CANCEL_ORDER = "/api/v5/trade/cancel-order"
EP_ORDER_INFO = "/api/v5/trade/order"
EP_OPEN_ORDERS = "/api/v5/trade/orders-pending"
EP_FILLS = "/api/v5/trade/fills"
EP_PLACE_ALGO = "/api/v5/trade/order-algo"
EP_CANCEL_ALGOS = "/api/v5/trade/cancel-algos"
EP_ALGO_PENDING = "/api/v5/trade/orders-algo-pending"
EP_ALGO_HISTORY = "/api/v5/trade/orders-algo-history"

# Client id prefix for exchange-side disaster stop (algo) orders
DISASTER_ALGO_PREFIX = "bnds"

# Return / sub-error codes
RET_CODE_OK = "0"
RET_CODE_ORDER_NOT_EXISTS = "51400"
RET_CODE_ORDER_ALREADY_CANCELED = "51401"
RET_CODE_ORDER_NOT_EXIST_QUERY = "51603"
RET_CODE_POSITION_SIDE_ERROR = "51000"

# Top-level codes where OKX rejected the request before processing it (safe to retry, even for POST)
RET_CODES_RATE_LIMITED = frozenset({"50011", "50061"})
RET_CODE_TIMESTAMP_EXPIRED = "50102"
# Transient system errors: the request outcome is unknown for writes, retryable for reads
RET_CODES_SYSTEM_BUSY = frozenset({"50001", "50004", "50013", "50026"})

TRANSFER_BILL_TYPE = "1"
FUNDING_PAYMENT_TYPE = "8"

# Candle intervals (nabot internal -> OKX bar string)
CANDLE_INTERVALS = {
    "1m": "1m",
    "3m": "3m",
    "5m": "5m",
    "15m": "15m",
    "30m": "30m",
    "1h": "1H",
    "2h": "2H",
    "4h": "4H",
    "6h": "6H",
    "12h": "12H",
    "1d": "1D",
    "1d_utc": "1Dutc",
}

INTERVAL_SECONDS = {
    "1m": 60,
    "3m": 180,
    "5m": 300,
    "15m": 900,
    "30m": 1800,
    "1h": 3600,
    "2h": 7200,
    "4h": 14400,
    "6h": 21600,
    "12h": 43200,
    "1d": 86400,
    "1d_utc": 86400,
}

MAX_CANDLES_PER_REST = 100
