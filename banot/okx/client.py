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
from decimal import ROUND_DOWN, Decimal
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import aiohttp

from banot.okx import constants as C
from banot.okx.auth import OKXAuth
from banot.okx.order_tracker import OrderTracker, make_client_order_id
from banot.okx.rate_limiter import AsyncRateLimiter
from banot.okx.ws import OKXWebSocketStream, resolve_http_proxy
from banot.types import (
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


def pair_to_inst_id(trading_pair: str) -> str:
    return trading_pair if trading_pair.endswith("-SWAP") else f"{trading_pair}-SWAP"


def inst_id_to_pair(inst_id: str) -> str:
    return inst_id.removesuffix("-SWAP")


def is_valid_linear_swap(instrument: Dict[str, Any]) -> bool:
    return (
        instrument.get("instType") == "SWAP"
        and instrument.get("ctType") == "linear"
        and instrument.get("state") == "live"
    )


def get_position_side(position_msg: Dict[str, Any]) -> PositionSide:
    if position_msg.get("posSide") == "net":
        return PositionSide.LONG if Decimal(str(position_msg.get("pos", "0"))) > 0 else PositionSide.SHORT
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
        self.rate_limiter = AsyncRateLimiter(
            limits={
                C.EP_PLACE_ORDER: (50, 2.0),
                C.EP_CANCEL_ORDER: (50, 2.0),
                C.EP_ORDER_INFO: (50, 2.0),
                C.EP_POSITIONS: (8, 2.0),
                C.EP_ACCOUNT_BALANCE: (8, 2.0),
                C.EP_FILLS: (50, 2.0),
                C.EP_BILLS: (5, 1.0),
                C.EP_CANDLES: (30, 2.0),
                C.EP_TICKERS: (18, 2.0),
                C.EP_INSTRUMENTS: (18, 2.0),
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
        self._contract_sizes: Dict[str, Decimal] = {}
        self._account_balances: Dict[str, Decimal] = {}
        self._account_available_balances: Dict[str, Decimal] = {}
        self.account_positions: Dict[str, ExchangePosition] = {}
        self._leverage_by_pair: Dict[str, int] = {}
        self._last_fills_ts_ms: Optional[int] = None
        self._seen_funding_ts: Dict[str, int] = {}
        self._tickers_inflight: Optional[asyncio.Task[Dict[str, Decimal]]] = None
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
            timeout = aiohttp.ClientTimeout(total=15.0)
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
        data: Optional[Dict[str, Any]] = None,
        auth_required: bool = False,
    ) -> Dict[str, Any]:
        await self.rate_limiter.acquire(endpoint)
        session = await self._ensure_session()
        url = f"{self.rest_base_url}{endpoint}"
        body_str = json.dumps(data, separators=(",", ":")) if data is not None else None
        headers: Dict[str, str] = {"Content-Type": "application/json"}
        if auth_required:
            headers.update(self.auth.rest_headers(method, endpoint, params=params, body=body_str))
        elif self.is_demo:
            headers["x-simulated-trading"] = "1"

        proxy = resolve_http_proxy()
        async with session.request(
            method=method.upper(),
            url=url,
            params=params,
            data=body_str,
            headers=headers,
            proxy=proxy,
        ) as resp:
            text = await resp.text()
            if resp.status >= 400:
                raise IOError(f"OKX REST {method} {endpoint} HTTP {resp.status}: {text[:300]}")
            payload = json.loads(text)
            if isinstance(payload, dict) and payload.get("code") not in (None, C.RET_CODE_OK):
                # Return payload for callers that inspect sCode/code (e.g. place/cancel/leverage),
                # unless it's a top-level auth/system error without data.
                if not payload.get("data"):
                    raise IOError(f"OKX REST {method} {endpoint} code={payload.get('code')} msg={payload.get('msg')}")
            return payload

    # --- Public & Account REST Operations ---

    async def sync_server_time(self) -> None:
        try:
            resp = await self.rest_request("GET", C.EP_SERVER_TIME)
            rows = resp.get("data") or []
            if rows and rows[0].get("ts"):
                self.auth.update_server_time(int(rows[0]["ts"]))
        except Exception as exc:
            logger.warning("Failed to sync OKX server time: %s", exc)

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

    async def fetch_balances(self) -> Dict[str, Decimal]:
        resp = await self.rest_request(
            "GET",
            C.EP_ACCOUNT_BALANCE,
            params={"ccy": "USDT,USDC"},
            auth_required=True,
        )
        data = resp.get("data") or []
        details = data[0].get("details", []) if data else []
        self._account_balances.clear()
        self._account_available_balances.clear()
        for detail in details:
            self._update_balance_from_detail(detail)
        self._ready_flags["balances"] = True
        return dict(self._account_balances)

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
        resp = await self.rest_request(
            "GET",
            C.EP_POSITIONS,
            params={"instType": "SWAP"},
            auth_required=True,
        )
        entries = resp.get("data") or []
        seen_keys: set[str] = set()
        for entry in entries:
            key = self._apply_position_payload(entry)
            if key is not None:
                seen_keys.add(key)

        # Clear stale cached positions no longer open on OKX
        for existing_key in list(self.account_positions.keys()):
            if existing_key not in seen_keys:
                self.account_positions.pop(existing_key, None)

        self._ready_flags["positions"] = True
        return dict(self.account_positions)

    def _apply_position_payload(self, msg: Dict[str, Any]) -> Optional[str]:
        inst_id = msg.get("instId")
        if not inst_id:
            return None
        pair = inst_id_to_pair(inst_id)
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
        return {
            inst_id_to_pair(t["instId"]): Decimal(str(t["last"]))
            for t in (resp.get("data") or [])
            if t.get("instId") and t.get("last")
        }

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
            "sz": str(self.format_amount_to_size(trading_pair, q_amount)),
        }
        if order_type.is_limit_type():
            payload["px"] = str(q_price)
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
                raise IOError(f"Error submitting order {cid} ({trading_pair}): {err_msg}")
            ex_ord_id = str(rows[0]["ordId"])
            self.order_tracker.update_state(cid, OrderState.OPEN, exchange_order_id=ex_ord_id)
            return tracked
        except Exception as exc:
            if not tracked.is_done:
                self.order_tracker.update_state(cid, OrderState.FAILED, error=str(exc))
            raise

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
            else:
                self.order_tracker.update_state(client_order_id, OrderState.CANCELED)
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

    async def refresh_order_status(self, order: TrackedOrder) -> Optional[TrackedOrder]:
        params: Dict[str, Any] = {
            "instId": pair_to_inst_id(order.trading_pair),
            "clOrdId": order.client_order_id,
        }
        if order.exchange_order_id:
            params["ordId"] = order.exchange_order_id
        try:
            resp = await self.rest_request("GET", C.EP_ORDER_INFO, params=params, auth_required=True)
        except IOError as exc:
            if C.RET_CODE_ORDER_NOT_EXIST_QUERY in str(exc):
                self.order_tracker.update_state(order.client_order_id, OrderState.CANCELED)
                return order
            raise
        rows = resp.get("data") or []
        if rows:
            self._process_order_message(rows[0])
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
        for bill in entries:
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

    async def reconcile_state(self) -> None:
        """Full REST reconciliation (balances, positions, active orders, recent fills)."""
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
                self._apply_position_payload(pos_msg)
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
        fill_sz_raw = msg.get("fillSz")
        trade_id = str(msg.get("tradeId") or "")
        if fill_sz_raw and trade_id and Decimal(str(fill_sz_raw)) > s_decimal_0:
            fill_base = abs(self.format_size_to_amount(tracked.trading_pair, Decimal(str(fill_sz_raw))))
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
            acc_base = abs(self.format_size_to_amount(tracked.trading_pair, Decimal(str(msg["accFillSz"]))))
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
        fill_base = abs(self.format_size_to_amount(tracked.trading_pair, Decimal(str(fill_sz_raw))))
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
