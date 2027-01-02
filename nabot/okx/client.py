"""Pure-Python OKX v5 Perpetual Swap client (REST + Private WS + OrderTracker).

Directly lifts battle-tested OKX v5 signing, contract-size (ctVal) conversion, order/cancel
payload construction, batch fills/positions/bills queries, and WS message parsing from
hummingbot/connector/derivative/okx_perpetual without any Cython or multi-exchange base classes.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from decimal import ROUND_DOWN, Decimal, InvalidOperation
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import aiohttp

from nabot.okx import constants as C
from nabot.okx.auth import OKXAuth
from nabot.okx.errors import OKXAmbiguousError, OKXRequestError
from nabot.okx.order_tracker import OrderTracker, make_client_order_id
from nabot.okx.rate_limiter import AsyncRateLimiter
from nabot.okx.ws import OKXWebSocketStream, resolve_http_proxy
from nabot.types import (
    BookTicker,
    ExchangePosition,
    OrderState,
    OrderType,
    PositionAction,
    PositionMode,
    PositionSide,
    TrackedOrder,
    TradeFillEvent,
    TradeType,
    TradingRule,
)

logger = logging.getLogger(__name__)

s_decimal_0 = Decimal("0")


def _safe_decimal(val: Any, default: Decimal = s_decimal_0) -> Decimal:
    """Safely parse OKX numeric strings (handles None, empty string, whitespace, bad tokens)."""
    if val is None or isinstance(val, bool):
        return default
    if isinstance(val, Decimal):
        return val if val.is_finite() else default
    text = str(val).strip()
    if not text:
        return default
    try:
        dec = Decimal(text)
        return dec if dec.is_finite() else default
    except (InvalidOperation, ValueError):
        return default

DEFAULT_READ_RETRIES = 2
DEFAULT_WRITE_RETRIES = 0
# Rejected-before-processing errors (429 / 50011 / 50102) are always safe to retry this many times
DEFAULT_REJECTED_RETRIES = 2
TIME_SYNC_INTERVAL_S = 600.0
AMBIGUOUS_QUERY_ATTEMPTS = 3
PENDING_CREATE_GRACE_S = 10.0


def pair_to_inst_id(trading_pair: str) -> str:
    return trading_pair if trading_pair.endswith("-SWAP") else f"{trading_pair}-SWAP"


def inst_id_to_pair(inst_id: str) -> str:
    return inst_id.removesuffix("-SWAP")


def _format_decimal_plain(value: Decimal) -> str:
    """Format a Decimal without scientific notation (e.g. 20 -> '20', 1250 -> '1250', 0.0100 -> '0.01').

    OKX v5 rejects scientific notation like '2E+1' or '1.25E+3' with 'Parameter sz error'.
    """
    txt = format(Decimal(str(value)).normalize(), "f")
    if "." in txt:
        txt = txt.rstrip("0").rstrip(".")
    return txt or "0"


def is_valid_linear_swap(instrument: Dict[str, Any]) -> bool:
    return (
        instrument.get("instType") == "SWAP"
        and instrument.get("ctType") == "linear"
        and instrument.get("state") == "live"
    )


def get_position_side(position_msg: Dict[str, Any]) -> PositionSide:
    if position_msg.get("posSide") == "net":
        return PositionSide.LONG if _safe_decimal(position_msg.get("pos"), s_decimal_0) > s_decimal_0 else PositionSide.SHORT
    return PositionSide.LONG if position_msg.get("posSide") == "long" else PositionSide.SHORT


def get_position_amount(
    position_msg: Dict[str, Any],
    contract_sizes: Optional[Dict[str, Decimal]] = None,
    trading_pair: Optional[str] = None,
) -> Decimal:
    """Exact base-asset position size: abs(pos) * ctVal with zero integer truncation."""
    pos_raw = position_msg.get("pos")
    if pos_raw is not None and str(pos_raw).strip() != "":
        try:
            pos_qty = abs(Decimal(str(pos_raw)))
            if pos_qty == s_decimal_0:
                return s_decimal_0
            ct_val = None
            if position_msg.get("ctVal"):
                try:
                    ct_val = Decimal(str(position_msg["ctVal"]))
                except Exception:
                    ct_val = None
            if ct_val is None and trading_pair and contract_sizes and trading_pair in contract_sizes:
                ct_val = contract_sizes[trading_pair]
            if ct_val is not None and ct_val > s_decimal_0:
                return pos_qty * ct_val
        except Exception:
            pass

    if position_msg.get("notionalUsd"):
        notional_usd = abs(Decimal(str(position_msg["notionalUsd"])))
        px_val = position_msg.get("markPx") or position_msg.get("avgPx")
        if px_val and Decimal(str(px_val)) != s_decimal_0:
            return notional_usd / abs(Decimal(str(px_val)))

    if pos_raw is not None:
        try:
            return abs(Decimal(str(pos_raw)))
        except Exception:
            pass
    return s_decimal_0


class OKXPerpClient:
    """Flat, async OKX v5 linear perpetual swap client."""

    def __init__(
        self,
        *,
        api_key: str,
        secret_key: str,
        passphrase: str,
        trading_pairs: Sequence[str],
        domain: str = C.DEFAULT_DOMAIN,
        position_mode: PositionMode = PositionMode.ONEWAY,
        on_order_update: Optional[Callable[[TrackedOrder], None]] = None,
        on_trade_fill: Optional[Callable[[TrackedOrder, TradeFillEvent], None]] = None,
        on_funding_payment: Optional[Callable[[str, Decimal, Decimal, float], None]] = None,
        session: Optional[aiohttp.ClientSession] = None,
    ):
        self.name = C.EXCHANGE_NAME
        self.domain = domain
        self.is_demo = domain == C.DEMO_DOMAIN
        self.rest_base_url = C.REST_URLS.get(domain, C.REST_URLS[C.DEFAULT_DOMAIN])
        self.trading_pairs: List[str] = list(dict.fromkeys(trading_pairs))
        self.position_mode: PositionMode = position_mode

        self.auth = OKXAuth(api_key, secret_key, passphrase, is_demo=self.is_demo)
        # Buckets are keyed by "METHOD path": OKX limits place-order (POST) and order-info (GET) on the
        # same path independently, so they must not share one budget.
        self.rate_limiter = AsyncRateLimiter(
            limits={
                f"POST {C.EP_PLACE_ORDER}": (50, 2.0),
                f"POST {C.EP_CANCEL_ORDER}": (50, 2.0),
                f"GET {C.EP_ORDER_INFO}": (50, 2.0),
                f"GET {C.EP_OPEN_ORDERS}": (20, 2.0),
                f"GET {C.EP_POSITIONS}": (8, 2.0),
                f"GET {C.EP_ACCOUNT_BALANCE}": (8, 2.0),
                f"GET {C.EP_FILLS}": (50, 2.0),
                f"GET {C.EP_BILLS}": (5, 1.0),
                f"GET {C.EP_CANDLES}": (30, 2.0),
                f"GET {C.EP_MARK_PRICE_CANDLES}": (18, 2.0),
                f"GET {C.EP_INDEX_CANDLES}": (18, 2.0),
                f"GET {C.EP_TICKERS}": (18, 2.0),
                f"GET {C.EP_INDEX_TICKERS}": (18, 2.0),
                f"GET {C.EP_MARK_PRICE}": (18, 2.0),
                f"GET {C.EP_FUNDING_RATE}": (18, 2.0),
                f"GET {C.EP_FUNDING_RATE_HISTORY}": (18, 2.0),
                f"GET {C.EP_INSTRUMENTS}": (18, 2.0),
                f"POST {C.EP_PLACE_ALGO}": (16, 2.0),
                f"POST {C.EP_CANCEL_ALGOS}": (16, 2.0),
                f"GET {C.EP_ALGO_PENDING}": (16, 2.0),
                f"GET {C.EP_ALGO_HISTORY}": (16, 2.0),
                f"GET {C.EP_SERVER_TIME}": (8, 2.0),
            }
        )
        self.order_tracker = OrderTracker(
            on_order_update=on_order_update,
            on_trade_fill=on_trade_fill,
        )
        self._on_funding_payment = on_funding_payment

        self._external_session = session
        self._session: Optional[aiohttp.ClientSession] = session
        self._private_ws: Optional[OKXWebSocketStream] = None

        # Cached exchange state
        self.trading_rules: Dict[str, TradingRule] = {}
        self.spot_trading_rules: Dict[str, TradingRule] = {}
        self._contract_sizes: Dict[str, Decimal] = {}
        self._account_balances: Dict[str, Decimal] = {}
        self._account_available_balances: Dict[str, Decimal] = {}
        self._total_eq_usd: Decimal = s_decimal_0
        self._account_level: Optional[int] = None
        self._spot_order_ids: set[str] = set()
        self.account_positions: Dict[str, ExchangePosition] = {}
        self._ws_pos_update_ts: Dict[str, float] = {}
        self._leverage_by_pair: Dict[str, int] = {}
        self._last_fills_ts_ms: Optional[int] = None
        self._seen_funding_ts: Dict[str, int] = {}
        self._seen_transfer_ts_ms: int = int(time.time() * 1000)
        self._seen_transfer_ids: set[str] = set()
        self._tickers_inflight: Optional[asyncio.Task[Dict[str, Decimal]]] = None
        self._last_time_sync: float = 0.0
        self.time_sync_interval_s: float = TIME_SYNC_INTERVAL_S
        self.ambiguous_retry_delay_s: float = 1.0
        self.rest_retry_base_delay_s: float = 0.5
        self._ready_flags: Dict[str, bool] = {
            "trading_rules": False,
            "balances": False,
            "positions": False,
            "private_ws": False,
        }

    # --- Properties & Compatibility Helpers ---

    @property
    def in_flight_orders(self) -> Dict[str, TrackedOrder]:
        return self.order_tracker.in_flight_orders

    @property
    def ready(self) -> bool:
        return (
            self._ready_flags["trading_rules"]
            and self._ready_flags["balances"]
            and self._ready_flags["positions"]
            and (self._private_ws is not None and self._private_ws.is_connected)
        )

    @property
    def status_dict(self) -> Dict[str, bool]:
        return {
            **self._ready_flags,
            "private_ws": bool(self._private_ws is not None and self._private_ws.is_connected),
        }

    def get_balance(self, asset: str = "USDT") -> Decimal:
        return self._account_balances.get(asset, s_decimal_0)

    def get_available_balance(self, asset: str = "USDT") -> Decimal:
        return self._account_available_balances.get(asset, s_decimal_0)

    def get_all_balances(self) -> Dict[str, Decimal]:
        return dict(self._account_balances)

    def get_total_equity_usd(self) -> Decimal:
        """Total USD-equivalent unified account equity reported by OKX (falls back to USDT balance)."""
        if self._total_eq_usd > s_decimal_0:
            return self._total_eq_usd
        return self.get_balance("USDT")

    def get_spot_trading_rule(self, trading_pair: str) -> TradingRule:
        rule = self.spot_trading_rules.get(trading_pair)
        if rule is None:
            raise KeyError(f"Spot trading rule unavailable for {trading_pair}")
        return rule

    def quantize_spot_price(self, trading_pair: str, price: Decimal) -> Decimal:
        rule = self.spot_trading_rules.get(trading_pair)
        if rule is None or rule.min_price_increment <= s_decimal_0:
            return Decimal(str(price))
        step = rule.min_price_increment
        return (Decimal(str(price)) / step).to_integral_value(rounding=ROUND_DOWN) * step

    def quantize_spot_amount(self, trading_pair: str, amount: Decimal) -> Decimal:
        rule = self.spot_trading_rules.get(trading_pair)
        amt = Decimal(str(amount))
        if amt <= s_decimal_0:
            return s_decimal_0
        if rule is None or rule.min_base_amount_increment <= s_decimal_0:
            return amt
        step = rule.min_base_amount_increment
        quantized = (amt / step).to_integral_value(rounding=ROUND_DOWN) * step
        if quantized < rule.min_order_size:
            return s_decimal_0
        return quantized

    def get_leverage(self, trading_pair: str) -> int:
        return self._leverage_by_pair.get(trading_pair, 1)

    def get_position(self, trading_pair: str) -> Optional[ExchangePosition]:
        for pos in self.account_positions.values():
            if pos.trading_pair == trading_pair and pos.amount != s_decimal_0:
                return pos
        return None

    def get_trading_rule(self, trading_pair: str) -> TradingRule:
        rule = self.trading_rules.get(trading_pair)
        if rule is None:
            raise KeyError(f"Trading rule unavailable for {trading_pair}")
        return rule

    # --- Quantization & OKX Contract Conversion ---

    def quantize_order_price(self, trading_pair: str, price: Decimal) -> Decimal:
        rule = self.trading_rules.get(trading_pair)
        if rule is None or rule.min_price_increment <= s_decimal_0:
            return Decimal(str(price))
        step = rule.min_price_increment
        return (Decimal(str(price)) / step).to_integral_value(rounding=ROUND_DOWN) * step

    def quantize_order_amount(self, trading_pair: str, amount: Decimal) -> Decimal:
        rule = self.trading_rules.get(trading_pair)
        amt = Decimal(str(amount))
        if amt <= s_decimal_0:
            return s_decimal_0
        if rule is None or rule.min_base_amount_increment <= s_decimal_0:
            return amt
        step = rule.min_base_amount_increment
        quantized = (amt / step).to_integral_value(rounding=ROUND_DOWN) * step
        if quantized < rule.min_order_size:
            return s_decimal_0
        return quantized

    def format_amount_to_size(self, trading_pair: str, amount_base: Decimal) -> Decimal:
        ct_val = self._contract_sizes.get(trading_pair)
        if ct_val is None or ct_val <= s_decimal_0:
            return Decimal(str(amount_base))
        contracts = Decimal(str(amount_base)) / ct_val
        return contracts.normalize()

    def format_size_to_amount(self, trading_pair: str, size_contracts: Decimal) -> Decimal:
        ct_val = self._contract_sizes.get(trading_pair)
        if ct_val is None or ct_val <= s_decimal_0:
            return Decimal(str(size_contracts))
        return Decimal(str(size_contracts)) * ct_val

    # --- Lifecycle ---

    async def _ensure_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=15.0, sock_connect=10.0, sock_read=15.0)
            self._session = aiohttp.ClientSession(timeout=timeout, trust_env=True)
        return self._session

    async def start(self, *, start_private_ws: bool = True) -> None:
        await self._ensure_session()
        await self.sync_server_time()
        await self.load_trading_rules()
        await self.fetch_balances()
        await self.fetch_positions()

        if start_private_ws:
            ws_url = C.WSS_PRIVATE_URLS.get(self.domain, C.WSS_PRIVATE_URLS[C.DEFAULT_DOMAIN])
            subs = [
                {"channel": "positions", "instType": "SWAP"},
                {"channel": "orders", "instType": "SWAP"},
                {"channel": "account"},
            ]
            self._private_ws = OKXWebSocketStream(
                name="okx-private",
                url=ws_url,
                subscriptions=subs,
                on_message=self._handle_private_ws_message,
                auth=self.auth,
                on_reconnect=self.reconcile_state,
                before_auth=lambda: self.sync_server_time(force=True),
                session=self._session,
            )
            self._private_ws.start()

    async def stop(self) -> None:
        if self._private_ws is not None:
            await self._private_ws.stop()
            self._private_ws = None
        if self._external_session is None and self._session is not None and not self._session.closed:
            await self._session.close()
            self._session = None

    # --- Core REST Transport ---

    async def rest_request(
        self,
        method: str,
        endpoint: str,
        *,
        params: Optional[Dict[str, Any]] = None,
        data: Optional[Any] = None,
        auth_required: bool = False,
        retries: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Send one OKX REST request with classified retries.

        * Rejected-before-processing errors (HTTP 429, codes 50011/50061, 50102 timestamp expired) are
          retried for every method because OKX did not act on the request.
        * Unknown-outcome errors (timeouts, dropped connections, HTTP 5xx, system busy) are retried only
          for GET; for writes they surface as :class:`OKXAmbiguousError` so the caller can query first.
        """
        method_u = method.upper()
        is_read = method_u == "GET"
        max_retries = retries if retries is not None else (DEFAULT_READ_RETRIES if is_read else DEFAULT_WRITE_RETRIES)
        attempt = 0
        while True:
            try:
                return await self._rest_request_once(method_u, endpoint, params=params, data=data, auth_required=auth_required)
            except OKXAmbiguousError as exc:
                if not is_read or attempt >= max_retries:
                    raise
                reason = exc
            except OKXRequestError as exc:
                if exc.code == C.RET_CODE_TIMESTAMP_EXPIRED and endpoint != C.EP_SERVER_TIME:
                    logger.warning("OKX rejected request timestamp (50102); resyncing server time")
                    await self.sync_server_time(force=True)
                elif not (exc.http_status == 429 or exc.code in C.RET_CODES_RATE_LIMITED):
                    raise
                if attempt >= max(max_retries, DEFAULT_REJECTED_RETRIES):
                    raise
                reason = exc
            attempt += 1
            delay = self.rest_retry_base_delay_s * (2 ** (attempt - 1))
            logger.info("Retrying OKX %s %s in %.2fs (attempt %d): %s", method_u, endpoint, delay, attempt, reason)
            await asyncio.sleep(delay)

    async def _rest_request_once(
        self,
        method: str,
        endpoint: str,
        *,
        params: Optional[Dict[str, Any]] = None,
        data: Optional[Any] = None,
        auth_required: bool = False,
    ) -> Dict[str, Any]:
        await self.rate_limiter.acquire(f"{method} {endpoint}")
        session = await self._ensure_session()
        url = f"{self.rest_base_url}{endpoint}"
        body_str = json.dumps(data, separators=(",", ":")) if data is not None else None
        headers: Dict[str, str] = {"Content-Type": "application/json"}
        if auth_required:
            headers.update(self.auth.rest_headers(method, endpoint, params=params, body=body_str))
        elif self.is_demo:
            headers["x-simulated-trading"] = "1"

        proxy = resolve_http_proxy()
        try:
            async with session.request(
                method=method,
                url=url,
                params=params,
                data=body_str,
                headers=headers,
                proxy=proxy,
            ) as resp:
                text = await resp.text()
                status = resp.status
        except asyncio.CancelledError:
            raise
        except (asyncio.TimeoutError, aiohttp.ClientError, ConnectionError) as exc:
            raise OKXAmbiguousError(f"OKX REST {method} {endpoint} transport error: {exc!r}") from exc

        if status == 429:
            raise OKXRequestError(f"OKX REST {method} {endpoint} HTTP 429: {text[:300]}", code="HTTP 429", http_status=429)
        if status >= 500:
            raise OKXAmbiguousError(f"OKX REST {method} {endpoint} HTTP {status}: {text[:300]}", code=f"HTTP {status}", http_status=status)
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            if status >= 400:
                raise OKXRequestError(f"OKX REST {method} {endpoint} HTTP {status}: {text[:300]}", http_status=status) from exc
            raise OKXAmbiguousError(f"OKX REST {method} {endpoint} returned non-JSON body: {text[:200]}") from exc

        code = str(payload.get("code")) if isinstance(payload, dict) and payload.get("code") is not None else None
        if status >= 400:
            raise OKXRequestError(
                f"OKX REST {method} {endpoint} HTTP {status} code={code} msg={payload.get('msg') if isinstance(payload, dict) else ''}",
                code=code,
                http_status=status,
            )
        if code is not None and code != C.RET_CODE_OK:
            msg = f"OKX REST {method} {endpoint} code={code} msg={payload.get('msg')}"
            if code in C.RET_CODES_RATE_LIMITED or code == C.RET_CODE_TIMESTAMP_EXPIRED:
                raise OKXRequestError(msg, code=code)
            if code in C.RET_CODES_SYSTEM_BUSY and not payload.get("data"):
                raise OKXAmbiguousError(msg, code=code)
            # Return payload for callers that inspect sCode/code (e.g. place/cancel/leverage),
            # unless it's a top-level auth/system error without data.
            if not payload.get("data"):
                raise OKXRequestError(msg, code=code)
        return payload

    # --- Public & Account REST Operations ---

    async def sync_server_time(self, *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and self._last_time_sync and now - self._last_time_sync < 5.0:
            return
        try:
            t0 = time.time()
            resp = await self._rest_request_once("GET", C.EP_SERVER_TIME)
            t1 = time.time()
            rows = resp.get("data") or []
            if rows and rows[0].get("ts"):
                # Compensate for half the round trip so the offset reflects the server clock at t1.
                server_ms = int(rows[0]["ts"]) + int((t1 - t0) * 500)
                prev = self.auth.time_offset_s
                self.auth.update_server_time(server_ms)
                self._last_time_sync = now
                if abs(self.auth.time_offset_s) > 1.0:
                    logger.warning(
                        "Local clock differs from OKX by %.3fs (prev offset %.3fs); check NTP/chrony on this host",
                        self.auth.time_offset_s,
                        prev,
                    )
        except Exception as exc:
            logger.warning("Failed to sync OKX server time: %s", exc)

    async def maybe_resync_server_time(self) -> None:
        """Periodic clock resync so long-running sessions never drift into 50102 timestamp errors."""
        if time.monotonic() - self._last_time_sync >= self.time_sync_interval_s:
            await self.sync_server_time(force=True)

    async def load_trading_rules(self) -> Dict[str, TradingRule]:
        resp = await self.rest_request("GET", C.EP_INSTRUMENTS, params={"instType": "SWAP"})
        rules: Dict[str, TradingRule] = {}
        for item in resp.get("data") or []:
            if not is_valid_linear_swap(item):
                continue
            try:
                pair = f"{item['ctValCcy']}-{item['settleCcy']}"
                ct_val = Decimal(str(item["ctVal"]))
                min_sz = Decimal(str(item["minSz"]))
                lot_sz = Decimal(str(item["lotSz"]))
                tick_sz = Decimal(str(item["tickSz"]))
                self._contract_sizes[pair] = ct_val
                rules[pair] = TradingRule(
                    trading_pair=pair,
                    inst_id=item["instId"],
                    contract_size=ct_val,
                    min_order_size=min_sz * ct_val,
                    min_price_increment=tick_sz,
                    min_base_amount_increment=lot_sz * ct_val,
                )
            except Exception:
                logger.exception("Error parsing OKX instrument rule: %s", item)
        self.trading_rules = rules
        self._ready_flags["trading_rules"] = bool(rules)
        return rules

    async def load_spot_trading_rules(self) -> Dict[str, TradingRule]:
        resp = await self.rest_request("GET", C.EP_INSTRUMENTS, params={"instType": "SPOT"})
        rules: Dict[str, TradingRule] = {}
        for item in resp.get("data") or []:
            if item.get("instType") != "SPOT" or item.get("state") != "live":
                continue
            if item.get("quoteCcy") != "USDT":
                continue
            try:
                pair = str(item["instId"])
                min_sz = Decimal(str(item["minSz"]))
                lot_sz = Decimal(str(item["lotSz"]))
                tick_sz = Decimal(str(item["tickSz"]))
                rules[pair] = TradingRule(
                    trading_pair=pair,
                    inst_id=pair,
                    contract_size=Decimal("1"),
                    min_order_size=min_sz,
                    min_price_increment=tick_sz,
                    min_base_amount_increment=lot_sz,
                )
            except Exception:
                logger.exception("Error parsing OKX SPOT instrument rule: %s", item)
        self.spot_trading_rules = rules
        return rules

    async def get_account_level(self) -> Optional[int]:
        """Fetch OKX Unified Account level (1=Simple, 2=SingleCcy, 3=MultiCcy, 4=Portfolio)."""
        resp = await self.rest_request("GET", C.EP_ACCOUNT_CONFIG, auth_required=True)
        rows = resp.get("data") or []
        if rows and rows[0].get("acctLv") is not None:
            try:
                lv = int(str(rows[0]["acctLv"]))
                self._account_level = lv
                return lv
            except ValueError:
                return None
        return None

    async def fetch_balances(self, *, include_all_ccys: bool = False) -> Dict[str, Decimal]:
        params = None if include_all_ccys else {"ccy": "USDT,USDC"}
        resp = await self.rest_request(
            "GET",
            C.EP_ACCOUNT_BALANCE,
            params=params,
            auth_required=True,
        )
        data = resp.get("data") or []
        if data:
            total_eq_raw = _safe_decimal(data[0].get("totalEq"), s_decimal_0)
            if total_eq_raw > s_decimal_0:
                self._total_eq_usd = total_eq_raw
        details = data[0].get("details", []) if data else []
        self._account_balances.clear()
        self._account_available_balances.clear()
        for detail in details:
            self._update_balance_from_detail(detail)
        self._ready_flags["balances"] = True
        return dict(self._account_balances)

    async def fetch_spot_tickers(self) -> Dict[str, BookTicker]:
        """Fetch all live OKX SPOT USDT tickers."""
        resp = await self.rest_request("GET", C.EP_TICKERS, params={"instType": "SPOT"})
        now = time.time()
        out: Dict[str, BookTicker] = {}
        for row in resp.get("data") or []:
            inst_id = str(row.get("instId") or "")
            if not inst_id.endswith("-USDT"):
                continue
            bid = _safe_decimal(row.get("bidPx"))
            ask = _safe_decimal(row.get("askPx"))
            last = _safe_decimal(row.get("last"))
            out[inst_id] = BookTicker(
                trading_pair=inst_id,
                best_bid=bid if bid > s_decimal_0 else last,
                best_ask=ask if ask > s_decimal_0 else last,
                best_bid_size=_safe_decimal(row.get("bidSz")),
                best_ask_size=_safe_decimal(row.get("askSz")),
                last_price=last if last > s_decimal_0 else None,
                updated_at=now,
            )
        return out

    async def fetch_swap_tickers_all(self) -> Dict[str, BookTicker]:
        """Fetch all live OKX linear SWAP USDT tickers."""
        resp = await self.rest_request("GET", C.EP_TICKERS, params={"instType": "SWAP"})
        now = time.time()
        out: Dict[str, BookTicker] = {}
        for row in resp.get("data") or []:
            inst_id = str(row.get("instId") or "")
            if not inst_id.endswith("-USDT-SWAP"):
                continue
            pair = inst_id_to_pair(inst_id)
            bid = _safe_decimal(row.get("bidPx"))
            ask = _safe_decimal(row.get("askPx"))
            last = _safe_decimal(row.get("last"))
            out[pair] = BookTicker(
                trading_pair=pair,
                best_bid=bid if bid > s_decimal_0 else last,
                best_ask=ask if ask > s_decimal_0 else last,
                best_bid_size=_safe_decimal(row.get("bidSz")),
                best_ask_size=_safe_decimal(row.get("askSz")),
                last_price=last if last > s_decimal_0 else None,
                updated_at=now,
            )
        return out

    async def fetch_mark_and_index_premiums(self) -> Dict[str, float]:
        """Compute live perp mark-to-index basis premium ``(mark - index) / index`` across USDT SWAPs."""
        mark_resp, idx_resp = await asyncio.gather(
            self.rest_request("GET", C.EP_MARK_PRICE, params={"instType": "SWAP"}),
            self.rest_request("GET", C.EP_INDEX_TICKERS, params={"quoteCcy": "USDT"}),
        )
        marks: Dict[str, float] = {}
        for row in mark_resp.get("data") or []:
            inst_id = str(row.get("instId") or "")
            if not inst_id.endswith("-USDT-SWAP"):
                continue
            mp = _safe_decimal(row.get("markPx"), s_decimal_0)
            if mp > s_decimal_0:
                marks[inst_id_to_pair(inst_id)] = float(mp)
        out: Dict[str, float] = {}
        for row in idx_resp.get("data") or []:
            pair = str(row.get("instId") or "")
            ip = _safe_decimal(row.get("idxPx"), s_decimal_0)
            mp_f = marks.get(pair)
            if mp_f is not None and ip > s_decimal_0:
                ip_f = float(ip)
                out[pair] = (mp_f - ip_f) / ip_f
        return out

    def _update_balance_from_detail(self, detail: Dict[str, Any]) -> None:
        ccy = detail.get("ccy")
        if not ccy:
            return
        eq_text = detail.get("eq")
        avail_eq_text = detail.get("availEq")
        if eq_text and avail_eq_text:
            total = Decimal(str(eq_text))
            available = Decimal(str(avail_eq_text))
        else:
            available = Decimal(str(detail.get("availBal") or "0"))
            frozen = Decimal(str(detail.get("frozenBal") or "0"))
            total = available + frozen
        self._account_balances[ccy] = total
        self._account_available_balances[ccy] = available

    async def fetch_positions(self) -> Dict[str, ExchangePosition]:
        req_started = time.time()
        resp = await self.rest_request(
            "GET",
            C.EP_POSITIONS,
            params={"instType": "SWAP"},
            auth_required=True,
        )
        entries = resp.get("data") or []
        seen_keys: set[str] = set()
        for entry in entries:
            inst_id = entry.get("instId")
            if inst_id:
                pair = inst_id_to_pair(inst_id)
                if self._ws_pos_update_ts.get(pair, 0.0) >= req_started:
                    # A fresher WS position update arrived while this REST call was in flight.
                    for existing_key, existing_pos in self.account_positions.items():
                        if existing_pos.trading_pair == pair:
                            seen_keys.add(existing_key)
                    continue
            key = self._apply_position_payload(entry)
            if key is not None:
                seen_keys.add(key)

        # Clear stale cached positions no longer open on OKX (preserve fresher WS updates)
        for existing_key in list(self.account_positions.keys()):
            if existing_key not in seen_keys:
                existing_pos = self.account_positions.get(existing_key)
                if existing_pos is not None and self._ws_pos_update_ts.get(existing_pos.trading_pair, 0.0) >= req_started:
                    continue
                self.account_positions.pop(existing_key, None)

        self._ready_flags["positions"] = True
        return dict(self.account_positions)

    def _apply_position_payload(self, msg: Dict[str, Any], *, from_ws: bool = False) -> Optional[str]:
        inst_id = msg.get("instId")
        if not inst_id:
            return None
        pair = inst_id_to_pair(inst_id)
        if from_ws:
            self._ws_pos_update_ts[pair] = time.time()
        side = get_position_side(msg)
        pos_key = f"{pair}:{side.value}"
        amount_abs = get_position_amount(msg, self._contract_sizes, pair)
        if amount_abs == s_decimal_0:
            self.account_positions.pop(pos_key, None)
            # In net mode, also clear opposite side key if position flipped/closed
            opp = PositionSide.SHORT if side == PositionSide.LONG else PositionSide.LONG
            self.account_positions.pop(f"{pair}:{opp.value}", None)
            return None

        signed_amount = -amount_abs if side == PositionSide.SHORT else amount_abs
        entry_px = Decimal(str(msg["avgPx"])) if msg.get("avgPx") else s_decimal_0
        upl = Decimal(str(msg["upl"])) if msg.get("upl") else s_decimal_0
        lever = Decimal(str(msg["lever"])) if msg.get("lever") else Decimal("1")
        mark_px = Decimal(str(msg["markPx"])) if msg.get("markPx") else s_decimal_0
        # In ONEWAY/net mode, clear opposite side key before writing
        if msg.get("posSide") == "net":
            opp = PositionSide.SHORT if side == PositionSide.LONG else PositionSide.LONG
            self.account_positions.pop(f"{pair}:{opp.value}", None)
        self.account_positions[pos_key] = ExchangePosition(
            trading_pair=pair,
            position_side=side,
            amount=signed_amount,
            entry_price=entry_px,
            unrealized_pnl=upl,
            leverage=lever,
            mark_price=mark_px,
            updated_at=time.time(),
        )
        return pos_key

    async def get_account_position_mode(self) -> Optional[PositionMode]:
        resp = await self.rest_request("GET", C.EP_ACCOUNT_CONFIG, auth_required=True)
        rows = resp.get("data") or []
        if rows:
            return C.POSITION_MODE_REVERSE.get(rows[0].get("posMode"))
        return None

    async def set_position_mode(self, mode: PositionMode) -> Tuple[bool, str]:
        current = await self.get_account_position_mode()
        if current == mode:
            self.position_mode = mode
            return True, "already_set"
        resp = await self.rest_request(
            "POST",
            C.EP_SET_POSITION_MODE,
            data={"posMode": C.POSITION_MODE_MAP[mode]},
            auth_required=True,
        )
        if resp.get("code") == C.RET_CODE_OK:
            self.position_mode = mode
            return True, ""
        return False, str(resp.get("msg", "unknown_error"))

    async def set_leverage(self, trading_pair: str, leverage: int) -> Tuple[bool, str]:
        try:
            resp = await self.rest_request(
                "POST",
                C.EP_SET_LEVERAGE,
                data={
                    "instId": pair_to_inst_id(trading_pair),
                    "lever": str(int(leverage)),
                    "mgnMode": "cross",
                },
                auth_required=True,
            )
        except OKXRequestError as exc:
            return False, str(exc)
        if resp.get("code") == C.RET_CODE_OK:
            self._leverage_by_pair[trading_pair] = int(leverage)
            return True, ""
        return False, f"ret_code <{resp.get('code')}> - {resp.get('msg')}"

    async def get_last_traded_prices(self) -> Dict[str, Decimal]:
        """Deduplicated concurrent fetch of all SWAP last traded prices."""
        if self._tickers_inflight is None:
            task = asyncio.create_task(self._fetch_all_swap_tickers())
            self._tickers_inflight = task
            try:
                return await task
            finally:
                if self._tickers_inflight is task:
                    self._tickers_inflight = None
        return await self._tickers_inflight

    async def _fetch_all_swap_tickers(self) -> Dict[str, Decimal]:
        resp = await self.rest_request("GET", C.EP_TICKERS, params={"instType": "SWAP"})
        out: Dict[str, Decimal] = {}
        for t in resp.get("data") or []:
            inst_id = t.get("instId")
            raw_last = t.get("last")
            if not inst_id or raw_last in (None, ""):
                continue
            dec = _safe_decimal(raw_last, s_decimal_0)
            if dec > s_decimal_0:
                out[inst_id_to_pair(inst_id)] = dec
        return out

    # --- Trading Operations (Place / Cancel / Sync) ---

    async def place_order(
        self,
        *,
        trading_pair: str,
        side: TradeType,
        order_type: OrderType,
        amount: Decimal,
        price: Optional[Decimal] = None,
        position_action: PositionAction = PositionAction.OPEN,
        leverage: Optional[int] = None,
        reduce_only: bool = False,
        client_order_id: Optional[str] = None,
    ) -> TrackedOrder:
        cid = client_order_id or make_client_order_id()
        q_amount = self.quantize_order_amount(trading_pair, amount)
        if q_amount <= s_decimal_0:
            raise ValueError(f"Order amount {amount} below minimum for {trading_pair}")

        q_price = s_decimal_0
        if order_type.is_limit_type():
            if price is None or price <= s_decimal_0:
                raise ValueError(f"Limit order requires positive price for {trading_pair}")
            q_price = self.quantize_order_price(trading_pair, price)

        now = time.time()
        tracked = TrackedOrder(
            client_order_id=cid,
            trading_pair=trading_pair,
            trade_type=side,
            order_type=order_type,
            amount=q_amount,
            price=q_price,
            position_action=position_action,
            leverage=leverage or self._leverage_by_pair.get(trading_pair, 1),
            state=OrderState.PENDING_CREATE,
            created_at=now,
            updated_at=now,
        )
        self.order_tracker.start_tracking(tracked)

        payload: Dict[str, Any] = {
            "clOrdId": cid,
            "tdMode": "cross",
            "ordType": C.ORDER_TYPE_MAP[order_type],
            "instId": pair_to_inst_id(trading_pair),
            "side": "buy" if side == TradeType.BUY else "sell",
            "sz": _format_decimal_plain(self.format_amount_to_size(trading_pair, q_amount)),
        }
        if order_type.is_limit_type():
            payload["px"] = _format_decimal_plain(q_price)
        if self.position_mode == PositionMode.HEDGE:
            if position_action == PositionAction.OPEN:
                payload["posSide"] = "long" if side == TradeType.BUY else "short"
            else:
                payload["posSide"] = "short" if side == TradeType.BUY else "long"
        else:
            payload["posSide"] = "net"
            if reduce_only:
                payload["reduceOnly"] = True

        try:
            resp = await self.rest_request("POST", C.EP_PLACE_ORDER, data=payload, auth_required=True)
            rows = resp.get("data") or []
            if not rows or rows[0].get("sCode") != C.RET_CODE_OK:
                err_msg = rows[0].get("sMsg") if rows else resp.get("msg", "unknown order error")
                self.order_tracker.update_state(cid, OrderState.FAILED, error=str(err_msg))
                raise OKXRequestError(
                    f"Error submitting order {cid} ({trading_pair}): {err_msg}",
                    code=str(rows[0].get("sCode")) if rows else resp.get("code"),
                )
            ex_ord_id = str(rows[0]["ordId"])
            self.order_tracker.update_state(cid, OrderState.OPEN, exchange_order_id=ex_ord_id)
            return tracked
        except OKXAmbiguousError as exc:
            # The order may already be live on OKX. Never report FAILED without asking the exchange,
            # otherwise the strategy can re-enter and double the position.
            logger.warning("Order %s (%s) outcome unknown (%s); querying OKX by clOrdId", cid, trading_pair, exc)
            return await self._resolve_ambiguous_order(tracked, exc)
        except Exception as exc:
            if not tracked.is_done:
                self.order_tracker.update_state(cid, OrderState.FAILED, error=str(exc))
            raise

    async def place_spot_order(
        self,
        *,
        trading_pair: str,
        side: TradeType,
        order_type: OrderType,
        amount: Decimal,
        price: Optional[Decimal] = None,
        td_mode: str = "cash",
        client_order_id: Optional[str] = None,
    ) -> TrackedOrder:
        """Place an OKX v5 SPOT order (no ``-SWAP`` suffix, ``tgtCcy='base_ccy'`` on MARKET)."""
        cid = client_order_id or make_client_order_id()
        q_amount = self.quantize_spot_amount(trading_pair, amount)
        if q_amount <= s_decimal_0:
            raise ValueError(f"Spot order amount {amount} below minimum for {trading_pair}")

        q_price = s_decimal_0
        if order_type.is_limit_type():
            if price is None or price <= s_decimal_0:
                raise ValueError(f"Spot limit order requires positive price for {trading_pair}")
            q_price = self.quantize_spot_price(trading_pair, price)

        now = time.time()
        tracked = TrackedOrder(
            client_order_id=cid,
            trading_pair=trading_pair,
            trade_type=side,
            order_type=order_type,
            amount=q_amount,
            price=q_price,
            position_action=PositionAction.OPEN if side == TradeType.BUY else PositionAction.CLOSE,
            leverage=1,
            state=OrderState.PENDING_CREATE,
            created_at=now,
            updated_at=now,
        )
        self._spot_order_ids.add(cid)
        self.order_tracker.start_tracking(tracked)

        payload: Dict[str, Any] = {
            "clOrdId": cid,
            "tdMode": td_mode,
            "ordType": C.ORDER_TYPE_MAP[order_type],
            "instId": trading_pair,  # SPOT instId has NO -SWAP suffix
            "side": "buy" if side == TradeType.BUY else "sell",
            "sz": _format_decimal_plain(q_amount),
        }
        if order_type == OrderType.MARKET:
            # Critical OKX v5 rule: force base_ccy so BUY market sz is always base asset qty
            payload["tgtCcy"] = "base_ccy"
        elif order_type.is_limit_type():
            payload["px"] = _format_decimal_plain(q_price)

        try:
            resp = await self.rest_request("POST", C.EP_PLACE_ORDER, data=payload, auth_required=True)
            rows = resp.get("data") or []
            if not rows or rows[0].get("sCode") != C.RET_CODE_OK:
                err_msg = rows[0].get("sMsg") if rows else resp.get("msg", "unknown spot order error")
                self.order_tracker.update_state(cid, OrderState.FAILED, error=str(err_msg))
                raise OKXRequestError(
                    f"Error submitting spot order {cid} ({trading_pair}): {err_msg}",
                    code=str(rows[0].get("sCode")) if rows else resp.get("code"),
                )
            ex_ord_id = str(rows[0]["ordId"])
            self.order_tracker.update_state(cid, OrderState.OPEN, exchange_order_id=ex_ord_id)
            return tracked
        except OKXAmbiguousError as exc:
            logger.warning("Spot order %s (%s) outcome unknown (%s); querying OKX by clOrdId", cid, trading_pair, exc)
            return await self._resolve_ambiguous_order(tracked, exc)
        except Exception as exc:
            if not tracked.is_done:
                self.order_tracker.update_state(cid, OrderState.FAILED, error=str(exc))
            raise

    async def cancel_spot_order(self, trading_pair: str, client_order_id: str) -> bool:
        """Cancel an OKX v5 SPOT order (using SPOT instId without ``-SWAP``)."""
        tracked = self.order_tracker.get(client_order_id)
        data: Dict[str, Any] = {"instId": trading_pair, "clOrdId": client_order_id}
        if tracked and tracked.exchange_order_id:
            data["ordId"] = tracked.exchange_order_id
        if tracked and not tracked.is_done:
            self.order_tracker.update_state(client_order_id, OrderState.PENDING_CANCEL)
        try:
            resp = await self.rest_request("POST", C.EP_CANCEL_ORDER, data=data, auth_required=True)
        except OKXAmbiguousError:
            await asyncio.sleep(self.ambiguous_retry_delay_s)
            resp = await self.rest_request("POST", C.EP_CANCEL_ORDER, data=data, auth_required=True)
        rows = resp.get("data") or []
        if not rows:
            raise IOError(f"Empty spot cancel response for {client_order_id}: {resp}")
        s_code = str(rows[0].get("sCode", ""))
        if s_code in (C.RET_CODE_OK, C.RET_CODE_ORDER_NOT_EXISTS, C.RET_CODE_ORDER_ALREADY_CANCELED):
            if s_code == C.RET_CODE_ORDER_ALREADY_CANCELED:
                self.order_tracker.update_state(client_order_id, OrderState.CANCELED)
            elif s_code == C.RET_CODE_ORDER_NOT_EXISTS and tracked and not tracked.is_done:
                await self.refresh_order_status(tracked)
            # For sCode == "0", OKX accepted the async cancel request; leave order in PENDING_CANCEL
            # until WS orders channel or REST refresh confirms CANCELED/FILLED (prevents double orders).
            return True
        raise IOError(f"Error cancelling spot order {client_order_id}: {rows[0]}")

    async def _resolve_ambiguous_order(self, tracked: TrackedOrder, cause: Exception) -> TrackedOrder:
        """Resolve an order whose submission outcome is unknown by querying it via clOrdId.

        Returns the tracked order when it exists on OKX (state synced) or when its state cannot be
        determined yet (left PENDING_CREATE so periodic reconcile keeps polling it). Raises only when
        OKX positively confirms that the order does not exist.
        """
        cid = tracked.client_order_id
        is_spot = cid in self._spot_order_ids
        inst_id = tracked.trading_pair if is_spot else pair_to_inst_id(tracked.trading_pair)
        params = {"instId": inst_id, "clOrdId": cid}
        for attempt in range(AMBIGUOUS_QUERY_ATTEMPTS):
            await asyncio.sleep(self.ambiguous_retry_delay_s * (attempt + 1))
            try:
                resp = await self.rest_request("GET", C.EP_ORDER_INFO, params=params, auth_required=True)
            except OKXRequestError as exc:
                if exc.code == C.RET_CODE_ORDER_NOT_EXIST_QUERY:
                    if attempt + 1 < AMBIGUOUS_QUERY_ATTEMPTS:
                        continue  # OKX can lag briefly before a new order is queryable
                    self.order_tracker.update_state(cid, OrderState.FAILED, error=f"not found after ambiguous submit: {cause}")
                    raise OKXRequestError(f"Order {cid} ({tracked.trading_pair}) was not accepted by OKX: {cause}", code=exc.code) from cause
                logger.warning("Query for ambiguous order %s failed (attempt %d): %s", cid, attempt + 1, exc)
                continue
            rows = resp.get("data") or []
            if rows:
                self._process_order_message(rows[0])
                if tracked.state == OrderState.PENDING_CREATE:
                    self.order_tracker.update_state(cid, OrderState.OPEN, exchange_order_id=str(rows[0].get("ordId") or ""))
                logger.warning("Order %s (%s) exists on OKX after ambiguous submit (state=%s)", cid, tracked.trading_pair, tracked.state.name)
                return tracked
        logger.error(
            "Order %s (%s) state still unknown after ambiguous submit; leaving PENDING_CREATE for reconcile",
            cid,
            tracked.trading_pair,
        )
        tracked.last_error = f"ambiguous submit: {cause}"
        return tracked

    async def cancel_order(self, trading_pair: str, client_order_id: str) -> bool:
        tracked = self.order_tracker.get(client_order_id)
        data: Dict[str, Any] = {
            "instId": pair_to_inst_id(trading_pair),
            "clOrdId": client_order_id,
        }
        if tracked and tracked.exchange_order_id:
            data["ordId"] = tracked.exchange_order_id

        if tracked and not tracked.is_done:
            self.order_tracker.update_state(client_order_id, OrderState.PENDING_CANCEL)

        # Cancels are idempotent (51400/51401 on repeat), so unknown-outcome errors are safe to retry.
        try:
            resp = await self.rest_request("POST", C.EP_CANCEL_ORDER, data=data, auth_required=True)
        except OKXAmbiguousError:
            await asyncio.sleep(self.ambiguous_retry_delay_s)
            resp = await self.rest_request("POST", C.EP_CANCEL_ORDER, data=data, auth_required=True)
        rows = resp.get("data") or []
        if not rows:
            raise IOError(f"Empty cancel response for {client_order_id}: {resp}")
        s_code = str(rows[0].get("sCode", ""))
        if s_code in (C.RET_CODE_OK, C.RET_CODE_ORDER_NOT_EXISTS, C.RET_CODE_ORDER_ALREADY_CANCELED):
            if s_code == C.RET_CODE_ORDER_ALREADY_CANCELED:
                self.order_tracker.update_state(client_order_id, OrderState.CANCELED)
            elif s_code == C.RET_CODE_ORDER_NOT_EXISTS and tracked and not tracked.is_done:
                # Could be already filled or canceled; query status to resolve accurately
                await self.refresh_order_status(tracked)
            # For sCode == "0", leave order in PENDING_CANCEL until WS or REST refresh confirms final state.
            return True
        raise IOError(f"Error cancelling order {client_order_id}: {rows[0]}")

    async def cancel_all_open_orders(self, trading_pair: Optional[str] = None) -> int:
        cancelled = 0
        for order in list(self.order_tracker.active_orders.values()):
            if trading_pair and order.trading_pair != trading_pair:
                continue
            if order.is_done:
                continue
            try:
                if await self.cancel_order(order.trading_pair, order.client_order_id):
                    cancelled += 1
            except Exception as exc:
                logger.warning("Failed to cancel order %s: %s", order.client_order_id, exc)
        return cancelled

    async def fetch_open_orders(
        self,
        trading_pair: Optional[str] = None,
        *,
        nabot_only: bool = True,
    ) -> List[Dict[str, Any]]:
        """Query pending SWAP orders on OKX (optionally scoped to one pair and/or Nabot clOrdId prefix)."""
        params: Dict[str, Any] = {"instType": "SWAP"}
        if trading_pair:
            params["instId"] = pair_to_inst_id(trading_pair)
        resp = await self.rest_request("GET", C.EP_OPEN_ORDERS, params=params, auth_required=True)
        rows = resp.get("data") or []
        if not nabot_only:
            return list(rows)
        return [
            row
            for row in rows
            if str(row.get("clOrdId") or "").startswith(C.CLIENT_ID_PREFIX)
        ]

    async def refresh_order_status(
        self,
        order: TrackedOrder,
        *,
        _try_sync_fills: bool = True,
    ) -> Optional[TrackedOrder]:
        is_spot = order.client_order_id in self._spot_order_ids
        inst_id = order.trading_pair if is_spot else pair_to_inst_id(order.trading_pair)
        params: Dict[str, Any] = {
            "instId": inst_id,
            "clOrdId": order.client_order_id,
        }
        if order.exchange_order_id:
            params["ordId"] = order.exchange_order_id
        try:
            resp = await self.rest_request("GET", C.EP_ORDER_INFO, params=params, auth_required=True)
        except OKXRequestError as exc:
            if exc.code == C.RET_CODE_ORDER_NOT_EXIST_QUERY:
                # Give freshly-submitted orders a grace window before declaring them non-existent.
                if order.state == OrderState.PENDING_CREATE and time.time() - order.created_at < PENDING_CREATE_GRACE_S:
                    return order
                if _try_sync_fills and not is_spot:
                    try:
                        await self.sync_recent_fills()
                    except Exception:
                        pass
                if order.is_done:
                    return order
                final_state = (
                    OrderState.FILLED
                    if order.amount > s_decimal_0 and order.executed_amount_base >= order.amount
                    else OrderState.CANCELED
                )
                self.order_tracker.update_state(order.client_order_id, final_state)
                return order
            raise
        rows = resp.get("data") or []
        if rows:
            msg = rows[0]
            acc_raw = _safe_decimal(msg.get("accFillSz"), s_decimal_0)
            if _try_sync_fills and acc_raw > s_decimal_0:
                acc_base = abs(acc_raw if is_spot else self.format_size_to_amount(order.trading_pair, acc_raw))
                if acc_base > order.executed_amount_base:
                    try:
                        await self.sync_recent_fills()
                    except Exception as exc:
                        logger.debug("Pre-synth fill sync failed for %s: %s", order.client_order_id, exc)
            self._process_order_message(msg)
        return order

    async def sync_recent_fills(self) -> int:
        """Single batch GET /api/v5/trade/fills?instType=SWAP across all pairs."""
        params: Dict[str, Any] = {"instType": "SWAP", "limit": "100"}
        if self._last_fills_ts_ms is not None:
            params["begin"] = str(self._last_fills_ts_ms)
        resp = await self.rest_request("GET", C.EP_FILLS, params=params, auth_required=True)
        entries = resp.get("data") or []
        count = 0
        max_ts = self._last_fills_ts_ms or 0
        for entry in reversed(entries):
            ts_ms = int(entry.get("ts", 0) or 0)
            if ts_ms > max_ts:
                max_ts = ts_ms
            if self._process_fill_message(entry):
                count += 1
        if max_ts > 0:
            self._last_fills_ts_ms = max_ts
        return count

    async def sync_funding_payments(self) -> int:
        """Single batch GET /api/v5/account/bills?instType=SWAP&type=8."""
        resp = await self.rest_request(
            "GET",
            C.EP_BILLS,
            params={"instType": "SWAP", "type": C.FUNDING_PAYMENT_TYPE},
            auth_required=True,
        )
        entries = resp.get("data") or []
        recorded = 0
        # OKX returns bills newest-first; iterate oldest-first so _seen_funding_ts advances monotonically.
        for bill in reversed(entries):
            if str(bill.get("type")) != C.FUNDING_PAYMENT_TYPE:
                continue
            inst_id = bill.get("instId", "")
            if not inst_id:
                continue
            pair = inst_id_to_pair(inst_id)
            ts_ms = int(bill.get("ts", 0) or 0)
            if ts_ms <= self._seen_funding_ts.get(pair, 0):
                continue
            self._seen_funding_ts[pair] = ts_ms
            pnl = Decimal(str(bill.get("pnl", "0") or "0"))
            if self._on_funding_payment:
                self._on_funding_payment(pair, Decimal("0"), pnl, ts_ms / 1000.0)
            recorded += 1
        return recorded

    async def sync_transfer_flows(self) -> Decimal:
        """Query OKX account bills (type=1 Transfer) and return net USDT/USD external transfer flow since last check.

        Positive = deposit/transfer-in to trading account; Negative = withdrawal/transfer-out.
        Initialized to engine start timestamp so historical pre-start transfers are ignored.
        """
        resp = await self.rest_request(
            "GET",
            C.EP_BILLS,
            params={"type": C.TRANSFER_BILL_TYPE, "limit": "50"},
            auth_required=True,
        )
        entries = resp.get("data") or []
        net_flow = s_decimal_0
        max_ts = self._seen_transfer_ts_ms
        for bill in reversed(entries):
            if str(bill.get("type")) != C.TRANSFER_BILL_TYPE:
                continue
            bill_id = str(bill.get("billId") or "")
            ts_ms = int(bill.get("ts", 0) or 0)
            if ts_ms < self._seen_transfer_ts_ms:
                continue
            if bill_id and bill_id in self._seen_transfer_ids:
                continue
            ccy = str(bill.get("ccy") or "").upper()
            bal_chg = _safe_decimal(bill.get("balChg"), s_decimal_0)
            if bal_chg == s_decimal_0:
                continue
            # Convert USD stablecoins 1:1; non-USDT transfers valued via cached swap ticker if available
            if ccy in ("USDT", "USDC", "USD"):
                usd_chg = bal_chg
            else:
                usd_chg = s_decimal_0
            if bill_id:
                self._seen_transfer_ids.add(bill_id)
                if len(self._seen_transfer_ids) > 500:
                    self._seen_transfer_ids = set(list(self._seen_transfer_ids)[-250:])
            if ts_ms > max_ts:
                max_ts = ts_ms
            net_flow += usd_chg
        self._seen_transfer_ts_ms = max_ts
        return net_flow

    # --- Exchange-side protective (algo) orders ---

    async def place_disaster_stop(
        self,
        *,
        trading_pair: str,
        position_side: TradeType,
        trigger_price: Decimal,
        algo_client_id: Optional[str] = None,
    ) -> str:
        """Place a full-position, mark-price-triggered market stop on OKX; returns the algoId.

        ``closeFraction=1`` makes OKX close whatever size the position has when triggered, so the
        order never needs resizing after partial take-profits.
        """
        close_side = "sell" if position_side == TradeType.BUY else "buy"
        px = self.quantize_order_price(trading_pair, trigger_price)
        if px <= s_decimal_0:
            raise ValueError(f"Invalid disaster stop trigger price {trigger_price} for {trading_pair}")
        payload: Dict[str, Any] = {
            "instId": pair_to_inst_id(trading_pair),
            "tdMode": "cross",
            "side": close_side,
            "ordType": "conditional",
            "slTriggerPx": format(px, "f"),
            "slOrdPx": "-1",
            "slTriggerPxType": "mark",
            "closeFraction": "1",
            "algoClOrdId": algo_client_id or make_client_order_id(C.DISASTER_ALGO_PREFIX),
        }
        if self.position_mode == PositionMode.HEDGE:
            payload["posSide"] = "long" if position_side == TradeType.BUY else "short"
        else:
            payload["posSide"] = "net"
            payload["reduceOnly"] = True
        resp = await self.rest_request("POST", C.EP_PLACE_ALGO, data=payload, auth_required=True)
        rows = resp.get("data") or []
        if not rows or str(rows[0].get("sCode", C.RET_CODE_OK)) != C.RET_CODE_OK or not rows[0].get("algoId"):
            err = rows[0].get("sMsg") if rows else resp.get("msg")
            raise OKXRequestError(
                f"Disaster stop rejected for {trading_pair}: {err}",
                code=str(rows[0].get("sCode")) if rows else resp.get("code"),
            )
        return str(rows[0]["algoId"])

    async def cancel_algo_orders(self, orders: Sequence[Tuple[str, str]]) -> set[str]:
        """Cancel algo orders given ``(trading_pair, algo_id)`` tuples (max 10 per OKX request).

        Returns the set of ``algo_id``s confirmed cancelled (or already gone on OKX).
        """
        items = [{"algoId": algo_id, "instId": pair_to_inst_id(pair)} for pair, algo_id in orders]
        confirmed: set[str] = set()
        for idx in range(0, len(items), 10):
            batch = items[idx : idx + 10]
            resp = await self.rest_request("POST", C.EP_CANCEL_ALGOS, data=batch, auth_required=True)
            rows = resp.get("data") or [] if isinstance(resp, dict) else []
            if not rows:
                for it in batch:
                    confirmed.add(it["algoId"])
                continue
            for row in rows:
                aid = str(row.get("algoId") or "")
                s_code = str(row.get("sCode", C.RET_CODE_OK))
                # 0=ok, 51400/51401/51203=already cancelled/filled/not found
                if s_code in (C.RET_CODE_OK, C.RET_CODE_ORDER_NOT_EXISTS, C.RET_CODE_ORDER_ALREADY_CANCELED, "51203"):
                    if aid:
                        confirmed.add(aid)
                else:
                    logger.warning(
                        "OKX cancel_algo_orders rejected algoId=%s sCode=%s sMsg=%s",
                        aid,
                        s_code,
                        row.get("sMsg"),
                    )
        return confirmed

    async def fetch_algo_history(
        self,
        trading_pair: Optional[str] = None,
        *,
        state: str = "effective",
        ord_type: str = "conditional",
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        """Query recent historical algo orders (e.g. triggered/effective catastrophe stops)."""
        params: Dict[str, Any] = {
            "ordType": ord_type,
            "instType": "SWAP",
            "state": state,
            "limit": str(limit),
        }
        if trading_pair:
            params["instId"] = pair_to_inst_id(trading_pair)
        resp = await self.rest_request("GET", C.EP_ALGO_HISTORY, params=params, auth_required=True)
        out: List[Dict[str, Any]] = []
        for row in resp.get("data") or []:
            out.append(
                {
                    "algo_id": str(row.get("algoId") or ""),
                    "trading_pair": inst_id_to_pair(str(row.get("instId") or "")),
                    "state": str(row.get("state") or ""),
                    "algo_client_id": str(row.get("algoClOrdId") or ""),
                    "trigger_price": Decimal(str(row.get("slTriggerPx") or "0")),
                    "actual_px": Decimal(str(row.get("actualPx") or "0")),
                    "u_time_ms": int(row.get("uTime", 0) or 0),
                }
            )
        return out

    async def fetch_pending_disaster_stops(
        self,
        *,
        include_all_close_fraction: bool = False,
    ) -> List[Dict[str, Any]]:
        """Return pending conditional algo orders on OKX SWAP.

        By default returns only nabot-owned stops (matching ``DISASTER_ALGO_PREFIX``).
        When ``include_all_close_fraction=True``, also includes external full-position
        (``closeFraction == '1'``) conditional orders with ``is_nabot=False`` so routers
        can adopt them and avoid OKX's 'only place 1 TP/SL order' rejection loop.
        """
        resp = await self.rest_request(
            "GET",
            C.EP_ALGO_PENDING,
            params={"ordType": "conditional", "instType": "SWAP"},
            auth_required=True,
        )
        out = []
        for row in resp.get("data") or []:
            cl_id = str(row.get("algoClOrdId") or "")
            is_nabot = cl_id.startswith(C.DISASTER_ALGO_PREFIX)
            is_full_close = str(row.get("closeFraction") or "") == "1"
            if is_nabot or (include_all_close_fraction and is_full_close):
                out.append(
                    {
                        "algo_id": str(row.get("algoId")),
                        "trading_pair": inst_id_to_pair(str(row.get("instId") or "")),
                        "trigger_price": Decimal(str(row.get("slTriggerPx") or "0")),
                        "algo_client_id": cl_id,
                        "is_nabot": is_nabot,
                        "side": str(row.get("side") or "").lower(),
                    }
                )
        return out

    async def reconcile_state(self) -> None:
        """Full REST reconciliation (clock, balances, positions, active orders, recent fills)."""
        await self.maybe_resync_server_time()
        await self.fetch_balances()
        await self.fetch_positions()
        await self.sync_recent_fills()
        for order in list(self.order_tracker.active_orders.values()):
            if not order.is_done:
                try:
                    await self.refresh_order_status(order)
                except Exception as exc:
                    logger.warning("Reconcile order %s failed: %s", order.client_order_id, exc)

    # --- Private WS & Fill Parsing ---

    async def _handle_private_ws_message(self, payload: Dict[str, Any]) -> None:
        arg = payload.get("arg") or {}
        channel = arg.get("channel")
        data = payload.get("data") or []
        if channel == "account":
            for wallet_msg in data:
                for detail in wallet_msg.get("details") or []:
                    self._update_balance_from_detail(detail)
            self._ready_flags["balances"] = True
        elif channel == "positions":
            for pos_msg in data:
                self._apply_position_payload(pos_msg, from_ws=True)
            self._ready_flags["positions"] = True
        elif channel == "orders":
            for ord_msg in data:
                self._process_order_message(ord_msg)

    def _process_order_message(self, msg: Dict[str, Any]) -> None:
        cid = str(msg.get("clOrdId") or "")
        if not cid:
            return
        tracked = self.order_tracker.get(cid)
        if tracked is None:
            return
        raw_state = msg.get("state", "")
        new_state = C.ORDER_STATE_MAP.get(raw_state)
        ord_id = str(msg.get("ordId") or "")
        u_time_s = int(msg.get("uTime", 0) or 0) / 1000.0

        # If this message carries an incremental fill (fillSz > 0 and tradeId present), apply fill first
        is_spot = cid in self._spot_order_ids
        fill_sz_raw = msg.get("fillSz")
        trade_id = str(msg.get("tradeId") or "")
        if fill_sz_raw and trade_id and Decimal(str(fill_sz_raw)) > s_decimal_0:
            fill_base = abs(Decimal(str(fill_sz_raw)) if is_spot else self.format_size_to_amount(tracked.trading_pair, Decimal(str(fill_sz_raw))))
            fill_px = Decimal(str(msg.get("fillPx") or msg.get("avgPx") or "0"))
            fee_raw = msg.get("fillFee") or "0"
            fee_quote = -Decimal(str(fee_raw))
            fee_ccy = str(msg.get("fillFeeCcy") or "USDT")
            fill_ts = int(msg.get("fillTime") or msg.get("uTime") or int(time.time() * 1000)) / 1000.0
            fill = TradeFillEvent(
                trade_id=trade_id,
                client_order_id=cid,
                exchange_order_id=ord_id or (tracked.exchange_order_id or ""),
                trading_pair=tracked.trading_pair,
                trade_type=tracked.trade_type,
                order_type=tracked.order_type,
                fill_price=fill_px,
                fill_base_amount=fill_base,
                fill_quote_amount=fill_base * fill_px,
                fee_quote=fee_quote,
                fee_asset=fee_ccy,
                timestamp=fill_ts,
                position_action=tracked.position_action,
            )
            self.order_tracker.apply_fill(fill)
        elif msg.get("accFillSz") and Decimal(str(msg["accFillSz"])) > s_decimal_0:
            # REST order query returns cumulative accFillSz without individual tradeId.
            acc_raw = Decimal(str(msg["accFillSz"]))
            acc_base = abs(acc_raw if is_spot else self.format_size_to_amount(tracked.trading_pair, acc_raw))
            if acc_base > tracked.executed_amount_base:
                delta_base = acc_base - tracked.executed_amount_base
                avg_px = Decimal(str(msg.get("avgPx") or tracked.price or "0"))
                fee_total = -Decimal(str(msg.get("fee") or "0"))
                delta_fee = max(s_decimal_0, fee_total - tracked.cumulative_fee_paid_quote)
                synth_trade_id = f"rest_sync_{ord_id}_{acc_base}"
                fill = TradeFillEvent(
                    trade_id=synth_trade_id,
                    client_order_id=cid,
                    exchange_order_id=ord_id or (tracked.exchange_order_id or ""),
                    trading_pair=tracked.trading_pair,
                    trade_type=tracked.trade_type,
                    order_type=tracked.order_type,
                    fill_price=avg_px,
                    fill_base_amount=delta_base,
                    fill_quote_amount=delta_base * avg_px,
                    fee_quote=delta_fee,
                    fee_asset=str(msg.get("feeCcy") or "USDT"),
                    timestamp=u_time_s or time.time(),
                    position_action=tracked.position_action,
                )
                self.order_tracker.apply_fill(fill)

        if new_state is not None:
            self.order_tracker.update_state(cid, new_state, exchange_order_id=ord_id, timestamp=u_time_s)

    def _process_fill_message(self, msg: Dict[str, Any]) -> bool:
        cid = str(msg.get("clOrdId") or "")
        if not cid:
            return False
        tracked = self.order_tracker.get(cid)
        if tracked is None:
            return False
        trade_id = str(msg.get("tradeId") or "")
        fill_sz_raw = msg.get("fillSz")
        if not trade_id or not fill_sz_raw:
            return False
        is_spot = cid in self._spot_order_ids
        fill_base = abs(Decimal(str(fill_sz_raw)) if is_spot else self.format_size_to_amount(tracked.trading_pair, Decimal(str(fill_sz_raw))))
        fill_px = Decimal(str(msg.get("fillPx") or "0"))
        fee_quote = -Decimal(str(msg.get("fee") or "0"))
        fill = TradeFillEvent(
            trade_id=trade_id,
            client_order_id=cid,
            exchange_order_id=str(msg.get("ordId") or ""),
            trading_pair=tracked.trading_pair,
            trade_type=tracked.trade_type,
            order_type=tracked.order_type,
            fill_price=fill_px,
            fill_base_amount=fill_base,
            fill_quote_amount=fill_base * fill_px,
            fee_quote=fee_quote,
            fee_asset=str(msg.get("feeCcy") or "USDT"),
            timestamp=int(msg.get("ts", 0) or 0) / 1000.0,
            position_action=tracked.position_action,
        )
        before = len(tracked.processed_trade_ids)
        self.order_tracker.apply_fill(fill)
        return len(tracked.processed_trade_ids) > before
