"""Read-only startup check for the active controller configs and exit-barrier schema."""

import argparse

from banot.config.settings import load_bot_config
from banot.execution.models import TripleBarrierConfig
from banot.execution.position_manager import OKXPositionManager  # noqa: F401
from controllers.market_making.human_swing import core_trend_snapshot, human_swing_notional, human_swing_snapshot  # noqa: F401
from controllers.market_making.momentum import momentum_notional, momentum_snapshot  # noqa: F401


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="conf_okx_multi.yml")
    args = parser.parse_args()
    bot_cfg = load_bot_config(args.config)
    for config in bot_cfg.pairs:
        barriers = TripleBarrierConfig(
            take_profit_quote=config.take_profit_quote if config.signal_mode == "reversion" else None,
            take_profit=config.swing_tp_pct if config.signal_mode == "human_swing" else None,
            soft_be_trigger_pct=(
                config.soft_be_trig_pct
                if (config.signal_mode == "human_swing" and config.soft_be_trig_pct > 0)
                else None
            ),
            tp1_take_profit=(
                config.tp1_pct
                if (config.signal_mode == "human_swing" and config.tp1_frac > 0 and config.tp1_pct > 0)
                else None
            ),
            tp1_close_pct=(
                config.tp1_frac
                if (config.signal_mode == "human_swing" and config.tp1_frac > 0 and config.tp1_pct > 0)
                else None
            ),
            tp1_be_stop_loss_pct=config.tp1_be_lock_pct if config.signal_mode == "human_swing" else None,
            tp2_take_profit=(
                config.tp2_pct
                if (config.signal_mode == "human_swing" and config.tp2_frac > 0 and config.tp2_pct > 0)
                else None
            ),
            tp2_close_pct=(
                config.tp2_frac
                if (config.signal_mode == "human_swing" and config.tp2_frac > 0 and config.tp2_pct > 0)
                else None
            ),
            tp2_be_stop_loss_pct=config.tp2_lock_pct if config.signal_mode == "human_swing" else None,
            trailing_arm_on_tp1=(
                config.signal_mode == "human_swing"
                and config.trail_arm_mode == "tp1"
                and config.tp1_frac > 0
                and config.tp1_pct > 0
            ),
            trailing_floor_pct=config.trail_floor_pct if config.signal_mode == "human_swing" else None,
            chandelier_atr1h_mult=(
                config.trail_atr_pb_mult
                if (config.signal_mode == "human_swing" and config.swing_trail_mode == "chand_1h_live")
                else None
            ),
        )
        assert barriers is not None
        print(
            f"{config.trading_pair}: mode={config.signal_mode}; lev={config.leverage}x; "
            f"cap={config.total_amount_quote} USDT; risk_frac={config.risk_frac}; "
            f"tp={config.swing_tp_pct}; trail={config.swing_trail_mode}; "
            f"tp1={config.tp1_pct}@{config.tp1_frac}; tp2={config.tp2_pct}@{config.tp2_frac}; core={config.enable_core_trend}"
        )
    print("Strategy imports and configuration validated. No exchange orders were submitted.")


if __name__ == "__main__":
    main()
