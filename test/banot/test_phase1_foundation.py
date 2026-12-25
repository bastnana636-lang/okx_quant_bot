"""Phase 1 unit tests: core types, config loading, keystore secrets, SQLite ledger, runtime state."""

from __future__ import annotations

import binascii
import json
from decimal import Decimal
from pathlib import Path

import pytest

from banot.config.secrets import (
    ETHKeyFileSecretManger,
    _create_v3_keyfile_json,
    load_okx_credentials,
    save_okx_credentials,
    store_password_verification,
    validate_password,
)
from banot.config.settings import load_bot_config
from banot.runtime import state
from banot.storage.db import LedgerDB
from banot.types import (
    OrderState,
    OrderType,
    PositionAction,
    PositionMode,
    TrackedOrder,
    TradeFillEvent,
    TradeType,
)


def test_load_real_multi_pair_bot_config():
    cfg = load_bot_config("conf_okx_multi.yml")
    assert cfg.name == "conf_okx_multi"
    assert len(cfg.pairs) == 11
    pairs = set(cfg.trading_pairs)
    assert {"BTC-USDT", "ETH-USDT", "SOL-USDT", "DOGE-USDT", "XRP-USDT"} <= pairs
    btc = next(p for p in cfg.pairs if p.trading_pair == "BTC-USDT")
    assert btc.leverage == 5
    assert btc.margin_ratio == Decimal("0.30")
    assert btc.position_mode == PositionMode.ONEWAY
    assert btc.signal_mode == "human_swing"
    assert btc.tp1_pct == Decimal("0.020")
    assert btc.tp1_frac == Decimal("0.40")
    assert btc.tp2_pct == Decimal("0.045")
    assert btc.tp2_frac == Decimal("0.30")
    assert btc.tp2_lock_pct == Decimal("0.015")
    assert btc.swing_tp_pct == Decimal("0.50")
    assert btc.core_long_only is True
    assert btc.idio_full_guards is True
    assert btc.idio_max_rvol_1h == Decimal("2.2")
    assert btc.core_yield_to_swing is True
    assert btc.non_emerg_maker_exit_timeout_s == 12
    assert btc.counter_macro_long_scale == Decimal("0.50")
    assert btc.max_rvol_1h == Decimal("1.45")
    assert btc.rvol_climax_scale == Decimal("0")
    assert btc.breadth_contract_scale == Decimal("0.75")
    assert btc.breadth_edge_thresh == Decimal("0.75")
    assert btc.eu_session_scale == Decimal("0.50")
    assert btc.vr_low_thresh == Decimal("0.80")
    assert btc.vr_low_scale == Decimal("0.50")
    assert btc.b3_handoff_same_dir is True
    assert btc.enable_xsec_mom is False
    assert btc.stop_loss_cooldown_time == 43200
    assert btc.soft_mult_floor == Decimal("0.30")
    assert btc.mr_min_net_edge_bps == Decimal("30.0")
    assert btc.max_nominal_equity_mult == Decimal("1.5")
    assert btc.swing_crowd_fr_thresh == Decimal("0.0001")
    assert btc.swing_crowd_fr_scale == Decimal("0.5")
    assert btc.long_require_er_min == Decimal("0.25")
    assert btc.idio_trigger_mode == "breakout"
    assert btc.enable_core_trend is True


def test_secrets_roundtrip_and_scrypt_compat(tmp_path: Path):
    conf_dir = tmp_path / "conf"
    save_okx_credentials("super-secret-pass", "key-123", "sec-456", "pass-789", conf_dir=conf_dir)

    creds = load_okx_credentials("super-secret-pass", conf_dir=conf_dir)
    assert creds.api_key == "key-123"
    assert creds.secret_key == "sec-456"
    assert creds.passphrase == "pass-789"

    with pytest.raises(ValueError, match="Invalid keystore password"):
        load_okx_credentials("wrong-pass", conf_dir=conf_dir)

    # Verify scrypt V3 keyfile compatibility as well
    sm = ETHKeyFileSecretManger("scrypt-pw")
    keyfile = _create_v3_keyfile_json(b"hello-okx", b"scrypt-pw", kdf="scrypt", work_factor=16384)
    enc = binascii.hexlify(json.dumps(keyfile).encode()).decode()
    assert sm.decrypt_secret_value("k", enc) == "hello-okx"

    store_password_verification(sm, conf_dir=tmp_path / "conf2")
    assert validate_password(sm, conf_dir=tmp_path / "conf2") is True
    assert validate_password(ETHKeyFileSecretManger("bad"), conf_dir=tmp_path / "conf2") is False


def test_tracked_order_monotonic_and_idempotent_fills():
    order = TrackedOrder(
        client_order_id="bnt_1",
        trading_pair="BTC-USDT",
        trade_type=TradeType.BUY,
        order_type=OrderType.LIMIT_MAKER,
        amount=Decimal("0.5"),
        price=Decimal("100000"),
        created_at=1000.0,
    )
    assert order.transition_state(OrderState.OPEN, 1001.0)
    fill1 = TradeFillEvent(
        trade_id="t1",
        client_order_id="bnt_1",
        exchange_order_id="ex1",
        trading_pair="BTC-USDT",
        trade_type=TradeType.BUY,
        order_type=OrderType.LIMIT_MAKER,
        fill_price=Decimal("100000"),
        fill_base_amount=Decimal("0.2"),
        fill_quote_amount=Decimal("20000"),
        fee_quote=Decimal("4"),
        fee_asset="USDT",
        timestamp=1002.0,
    )
    assert order.apply_fill(fill1) is True
    assert order.apply_fill(fill1) is False  # idempotent
    assert order.state == OrderState.PARTIALLY_FILLED
    assert order.executed_amount_base == Decimal("0.2")

    fill2 = TradeFillEvent(
        trade_id="t2",
        client_order_id="bnt_1",
        exchange_order_id="ex1",
        trading_pair="BTC-USDT",
        trade_type=TradeType.BUY,
        order_type=OrderType.LIMIT_MAKER,
        fill_price=Decimal("100100"),
        fill_base_amount=Decimal("0.3"),
        fill_quote_amount=Decimal("30030"),
        fee_quote=Decimal("6"),
        fee_asset="USDT",
        timestamp=1003.0,
    )
    assert order.apply_fill(fill2) is True
    assert order.state == OrderState.FILLED
    # Terminal state cannot regress to OPEN or CANCELED
    assert order.transition_state(OrderState.OPEN, 1004.0) is False
    assert order.transition_state(OrderState.CANCELED, 1005.0) is False
    assert order.state == OrderState.FILLED


def test_ledger_db_crud_and_active_positions(tmp_path: Path):
    db = LedgerDB(db_path=tmp_path / "trades.sqlite")
    try:
        order = TrackedOrder(
            client_order_id="bnt_order_1",
            trading_pair="ETH-USDT",
            trade_type=TradeType.BUY,
            order_type=OrderType.LIMIT_MAKER,
            amount=Decimal("1.25"),
            price=Decimal("3000.5"),
            leverage=15,
            position_action=PositionAction.OPEN,
            created_at=1700000000.0,
            updated_at=1700000001.0,
            state=OrderState.FILLED,
            exchange_order_id="okx_999",
        )
        db.record_order(order)
        fill = TradeFillEvent(
            trade_id="trade_1",
            client_order_id="bnt_order_1",
            exchange_order_id="okx_999",
            trading_pair="ETH-USDT",
            trade_type=TradeType.BUY,
            order_type=OrderType.LIMIT_MAKER,
            fill_price=Decimal("3000.5"),
            fill_base_amount=Decimal("1.25"),
            fill_quote_amount=Decimal("3750.625"),
            fee_quote=Decimal("0.75"),
            fee_asset="USDT",
            timestamp=1700000002.0,
            position_action=PositionAction.OPEN,
        )
        db.record_fill(fill, leverage=15)
        db.record_fill(fill, leverage=15)  # duplicate ignored

        trades = db.get_trades(trading_pair="ETH-USDT")
        assert len(trades) == 1
        assert trades[0].price == Decimal("3000.5")
        assert trades[0].amount == Decimal("1.25")

        db.save_active_position("ETH-USDT", "pos-1", {"tp1_done": True, "entry_price": "3000.5"})
        loaded = db.load_active_positions()
        assert loaded["ETH-USDT"]["tp1_done"] is True
        db.delete_active_position("ETH-USDT")
        assert "ETH-USDT" not in db.load_active_positions()
    finally:
        db.close()


def test_ledger_reads_existing_sqlite_if_present():
    existing = Path("data/conf_okx_multi.sqlite")
    if not existing.is_file():
        pytest.skip("No existing sqlite DB in workspace")
    db = LedgerDB(db_path=existing)
    try:
        trades = db.get_trades()
        assert isinstance(trades, list)
    finally:
        db.close()


def test_runtime_state_atomic_io(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("OKX_TRADER_ROOT", str(tmp_path))
    state.write_meta({"name": "test_bot", "file": "conf_okx_multi.yml"})
    assert state.read_meta()["name"] == "test_bot"
    state.write_status({"running": True, "updated_at": 123.4})
    assert state.read_status()["running"] is True
    log_p = tmp_path / "sample.log"
    log_p.write_text("\n".join(f"line-{i}" for i in range(50)), encoding="utf-8")
    assert state.tail_lines(log_p, 3) == ["line-47", "line-48", "line-49"]
