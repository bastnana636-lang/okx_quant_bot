"""Pydantic v2 strategy and bot configuration models compatible with existing conf/ YAML files."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Dict, List, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from nabot import conf_path
from nabot.types import PositionMode, parse_enum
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


DEFAULT_V31_WIDE_UNIVERSE: List[str] = [
    "BTC-USDT", "ETH-USDT", "SOL-USDT", "DOGE-USDT", "XRP-USDT",
    "ADA-USDT", "SUI-USDT", "LINK-USDT", "LTC-USDT", "AVAX-USDT", "ZEC-USDT",
    "AAVE-USDT", "ALGO-USDT", "APT-USDT", "ARB-USDT", "ATOM-USDT",
    "BCH-USDT", "BNB-USDT", "COMP-USDT", "CRV-USDT", "DOT-USDT",
    "DYDX-USDT", "ETC-USDT", "FIL-USDT", "GALA-USDT", "ICP-USDT",
    "INJ-USDT", "LDO-USDT", "MANA-USDT", "NEAR-USDT", "OP-USDT",
    "SAND-USDT", "TRX-USDT", "UNI-USDT", "VET-USDT",
]


class PortfolioV31Config(BaseModel):
    """V3.1_VT35_Fixed unified portfolio overlay & virtual sub-book configuration."""

    model_config = ConfigDict(extra="forbid", validate_default=True, allow_inf_nan=False)

    enabled: bool = False
    version: str = "V3.1_VT35_Fixed"
    virtual_books: bool = True
    core_weight: float = Field(default=1.00, ge=0.0, le=2.0)
    xsec_4tr_weight: float = Field(default=0.30, ge=0.0, le=2.0)
    xsec_struct_weight: float = Field(default=0.00, ge=0.0, le=2.0)
    xsec_perp_carry_weight: float = Field(default=0.00, ge=0.0, le=2.0)
    xsec_crowd_weight: float = Field(default=0.00, ge=0.0, le=2.0)
    carry_weight: float = Field(default=0.30, ge=0.0, le=2.0)
    tsmom_lo_weight: float = Field(default=0.20, ge=0.0, le=2.0)
    vol_target_mode: Literal["full_ewma", "downside_ewma", "none"] = "full_ewma"
    vol_rebal_hours: int = Field(default=1, ge=1, le=24)
    target_vol: float = Field(default=0.35, ge=0.0, le=2.0)
    vol_halflife_days: float = Field(default=20.0, ge=1.0, le=180.0)
    min_vol_scale: float = Field(default=0.45, gt=0.0, le=1.0)
    max_vol_scale: float = Field(default=1.35, ge=1.0, le=3.0)
    max_gross_lev: float = Field(default=3.0, gt=0.0, le=10.0)
    wide_universe: List[str] = Field(default_factory=lambda: list(DEFAULT_V31_WIDE_UNIVERSE))
    xsec_max_univ: int = Field(default=28, ge=4, le=100)
    xsec_top_k: int = Field(default=5, ge=1, le=20)
    xsec_buffer_mult: float = Field(default=1.5, ge=1.0, le=4.0)
    xsec_rebal_hours: int = Field(default=24, ge=4, le=168)
    xsec_tranche_phases: List[int] = Field(default_factory=lambda: [0, 6, 12, 18])
    xsec_factor_weights: Optional[Dict[str, float]] = None
    xsec_blend_mode: str = Field(default="standard")
    onchain_enabled: bool = Field(default=False)
    onchain_cex_veto_enabled: bool = Field(default=False)
    onchain_refresh_hours: int = Field(default=6, ge=1, le=24)
    crowd_enabled: bool = Field(default=False)
    crowd_refresh_hours: int = Field(default=1, ge=1, le=24)

    @property
    def total_xsec_weight(self) -> float:
        return round(
            float(self.xsec_4tr_weight)
            + float(self.xsec_struct_weight)
            + float(self.xsec_perp_carry_weight)
            + float(self.xsec_crowd_weight),
            4,
        )
    tsmom_target_vol: float = Field(default=0.22, ge=0.01, le=2.0)
    tsmom_max_gross_lev: float = Field(default=1.5, gt=0.0, le=5.0)
    tsmom_rebal_hours: int = Field(default=4, ge=1, le=24)
    tsmom_deadband: float = Field(default=0.20, ge=0.0, le=1.0)
    carry_enabled: bool = True
    carry_max_univ: int = Field(default=20, ge=2, le=100)
    carry_max_pairs: int = Field(default=5, ge=1, le=20)
    carry_enter_fr: float = Field(default=0.00015, ge=0.0, le=0.01)
    carry_exit_fr: float = Field(default=0.00003, ge=-0.01, le=0.01)
    carry_min_prem: float = Field(default=-0.0010, ge=-0.05, le=0.05)
    overlay_leverage: int = Field(default=3, ge=1, le=10)
    min_rebal_notional_usd: float = Field(default=15.0, ge=1.0)
    small_cap_allocator_enabled: bool = Field(default=False)
    maker_timeout_s: int = Field(default=12, ge=0, le=60)
    maker_reprice_s: int = Field(default=6, ge=0, le=30)
    maker_improve_spread_bps: float = Field(default=4.0, ge=0.0, le=100.0)
    catastrophe_stop_pct: float = Field(default=0.20, gt=0.02, lt=0.75)
    erc_enabled: bool = False
    erc_shadow_enabled: bool = True
    erc_halflife_days: float = Field(default=45.0, ge=7.0, le=180.0)
    erc_rebal_hours: int = Field(default=24, ge=1, le=168)
    erc_min_mult: float = Field(default=0.5, gt=0.0, le=1.0)
    erc_max_mult: float = Field(default=1.8, ge=1.0, le=3.0)

    @field_validator("wide_universe")
    @classmethod
    def _validate_wide_universe(cls, value: List[str]) -> List[str]:
        out = list(dict.fromkeys(str(p).strip().upper() for p in value if str(p).strip()))
        if not out:
            raise ValueError("wide_universe cannot be empty")
        return out

    @field_validator("xsec_tranche_phases")
    @classmethod
    def _validate_phases(cls, value: List[int]) -> List[int]:
        if not value:
            raise ValueError("xsec_tranche_phases cannot be empty")
        return [int(p) for p in value]

    @field_validator("xsec_blend_mode")
    @classmethod
    def _validate_xsec_blend_mode(cls, value: str) -> str:
        val = str(value).strip().lower()
        allowed = {"standard", "dual", "blend"}
        if val not in allowed:
            raise ValueError(f"Unsupported xsec_blend_mode '{value}' (allowed: {sorted(allowed)})")
        return val

    @field_validator("xsec_factor_weights")
    @classmethod
    def _validate_xsec_factor_weights(cls, value: Optional[Dict[str, float]]) -> Optional[Dict[str, float]]:
        if value is None:
            return None
        allowed = {"mom_120", "rev_12", "fund_24", "fund_72", "basis_24", "neg_max14d", "low_idiovol", "adr_act"}
        cleaned: Dict[str, float] = {}
        for k, v in value.items():
            ks = str(k).strip()
            vf = float(v)
            if ks not in allowed:
                raise ValueError(f"Unsupported XSEC factor '{ks}' (allowed: {sorted(allowed)})")
            if vf < 0.0:
                raise ValueError(f"XSEC factor weight for '{ks}' must be >= 0")
            if vf > 0.0:
                cleaned[ks] = vf
        if not cleaned:
            raise ValueError("xsec_factor_weights must contain at least one positive weight")
        return cleaned


class BotConfig(BaseModel):
    """Top-level multi-pair bot config loaded from conf/scripts/conf_okx_multi.yml."""

    model_config = ConfigDict(extra="ignore")

    script_file_name: str = "v2_with_controllers.py"
    controllers_config: List[str] = Field(default_factory=list)
    max_global_drawdown_quote: Optional[float] = None
    max_controller_drawdown_quote: Optional[float] = None
    max_global_drawdown_pct: Optional[float] = Field(default=None, gt=0.0, lt=1.0)
    max_controller_drawdown_pct: Optional[float] = Field(default=None, gt=0.0, lt=1.0)
    disaster_stop_multiplier: float = Field(default=1.5, ge=0.0, le=5.0)
    disaster_stop_fallback_pct: float = Field(default=0.15, gt=0.0, lt=0.8)
    portfolio_v31: Optional[PortfolioV31Config] = None
    pairs: List[PairConfig] = Field(default_factory=list)
    config_file_name: str = "conf_okx_multi.yml"

    @property
    def name(self) -> str:
        return Path(self.config_file_name).stem

    @property
    def trading_pairs(self) -> List[str]:
        return [p.trading_pair for p in self.pairs]

    @property
    def all_swap_pairs(self) -> List[str]:
        base = list(self.trading_pairs)
        if self.portfolio_v31 is not None and self.portfolio_v31.enabled:
            return list(dict.fromkeys(base + list(self.portfolio_v31.wide_universe)))
        return base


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

    raw_v31 = raw.get("portfolio_v31")
    portfolio_v31 = PortfolioV31Config(**raw_v31) if isinstance(raw_v31, dict) else None

    return BotConfig(
        script_file_name=str(raw.get("script_file_name", "v2_with_controllers.py")),
        controllers_config=list(controllers_list),
        max_global_drawdown_quote=raw.get("max_global_drawdown_quote"),
        max_controller_drawdown_quote=raw.get("max_controller_drawdown_quote"),
        max_global_drawdown_pct=raw.get("max_global_drawdown_pct"),
        max_controller_drawdown_pct=raw.get("max_controller_drawdown_pct"),
        disaster_stop_multiplier=float(raw.get("disaster_stop_multiplier", 1.5)),
        disaster_stop_fallback_pct=float(raw.get("disaster_stop_fallback_pct", 0.15)),
        portfolio_v31=portfolio_v31,
        pairs=pairs,
        config_file_name=script_path.name,
    )
