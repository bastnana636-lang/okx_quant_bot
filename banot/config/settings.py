"""Pydantic v2 strategy and bot configuration models compatible with existing conf/ YAML files."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import List, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from banot import conf_path
from banot.types import PositionMode, parse_enum
from controllers.market_making.mean_reversion import MeanReversionSettings


class PairConfig(MeanReversionSettings):
    """Per-trading-pair configuration, backward-compatible with conf/controllers/conf_okx_pmm_*.yml."""

    model_config = ConfigDict(extra="forbid", validate_default=True, allow_inf_nan=False)

    id: str = Field(default="okx_pmm_btc")
    controller_name: Literal["pmm_simple"] = "pmm_simple"
    controller_type: Literal["market_making"] = "market_making"
    connector_name: Literal["okx_perpetual"] = "okx_perpetual"
    trading_pair: str = Field(default="BTC-USDT", pattern=r"^[A-Z0-9]+-USDT$")
    total_amount_quote: Decimal = Field(default=Decimal("50"), gt=0)
    leverage: int = Field(default=3, ge=1, le=20)
    position_mode: PositionMode = PositionMode.ONEWAY
    take_profit_quote: Decimal = Field(default=Decimal("0.3"), gt=0)
    fixed_unrealized_tp_quote: Optional[Decimal] = Field(default=None, gt=1)
    manual_kill_switch: bool = False

    @field_validator("fixed_unrealized_tp_quote", mode="before")
    @classmethod
    def _validate_fixed_unrealized_tp(cls, value):
        if value is None or value == "" or value == "null" or value == "None":
            return None
        val = Decimal(str(value))
        if val <= 1:
            raise ValueError("fixed_unrealized_tp_quote must be greater than 1")
        return val

    @field_validator("position_mode", mode="before")
    @classmethod
    def _validate_position_mode(cls, value):
        return parse_enum(PositionMode, value, "position_mode")


class BotConfig(BaseModel):
    """Top-level multi-pair bot config loaded from conf/scripts/conf_okx_multi.yml."""

    model_config = ConfigDict(extra="ignore")

    script_file_name: str = "v2_with_controllers.py"
    controllers_config: List[str] = Field(default_factory=list)
    max_global_drawdown_quote: Optional[float] = None
    max_controller_drawdown_quote: Optional[float] = None
    disaster_stop_multiplier: float = Field(default=1.5, ge=0.0, le=5.0)
    disaster_stop_fallback_pct: float = Field(default=0.15, gt=0.0, lt=0.8)
    pairs: List[PairConfig] = Field(default_factory=list)
    config_file_name: str = "conf_okx_multi.yml"

    @property
    def name(self) -> str:
        return Path(self.config_file_name).stem

    @property
    def trading_pairs(self) -> List[str]:
        return [p.trading_pair for p in self.pairs]


def resolve_bot_config_path(config_name: str, conf_dir: Optional[Path] = None) -> Path:
    """Resolve a bot config name (e.g. conf_okx_multi.yml) against conf/scripts/ or direct path."""
    direct = Path(config_name)
    if direct.is_file():
        return direct.resolve()
    base = conf_dir or conf_path()
    candidates = [
        base / "scripts" / config_name,
        base / config_name,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"Bot config file not found: {config_name} (searched {candidates})")


def load_bot_config(config_name: str = "conf_okx_multi.yml", conf_dir: Optional[Path] = None) -> BotConfig:
    """Load and validate a multi-pair bot configuration and all referenced controller YAMLs."""
    base = conf_dir or conf_path()
    script_path = resolve_bot_config_path(config_name, conf_dir=base)
    raw = yaml.safe_load(script_path.read_text(encoding="utf-8")) or {}
    controllers_list = raw.get("controllers_config") or []
    if isinstance(controllers_list, str):
        controllers_list = [item.strip() for item in controllers_list.split(",") if item.strip()]

    pairs: List[PairConfig] = []
    for ctrl_file in controllers_list:
        ctrl_path = Path(ctrl_file)
        if not ctrl_path.is_file():
            ctrl_path = base / "controllers" / ctrl_file
        if not ctrl_path.is_file():
            raise FileNotFoundError(f"Controller config not found: {ctrl_file} ({ctrl_path})")
        ctrl_raw = yaml.safe_load(ctrl_path.read_text(encoding="utf-8")) or {}
        pairs.append(PairConfig(**ctrl_raw))

    if not pairs:
        raise ValueError(f"No pair controllers configured in {script_path}")
    if len({p.id for p in pairs}) != len(pairs):
        raise ValueError("Duplicate controller ids configured")
    if len({p.trading_pair for p in pairs}) != len(pairs):
        raise ValueError("Only one controller per trading pair is supported")

    return BotConfig(
        script_file_name=str(raw.get("script_file_name", "v2_with_controllers.py")),
        controllers_config=list(controllers_list),
        max_global_drawdown_quote=raw.get("max_global_drawdown_quote"),
        max_controller_drawdown_quote=raw.get("max_controller_drawdown_quote"),
        disaster_stop_multiplier=float(raw.get("disaster_stop_multiplier", 1.5)),
        disaster_stop_fallback_pct=float(raw.get("disaster_stop_fallback_pct", 0.15)),
        pairs=pairs,
        config_file_name=script_path.name,
    )
