from decimal import Decimal
from typing import TYPE_CHECKING, Dict, Optional

from hummingbot.connector.derivative.okx_perpetual import okx_perpetual_constants as CONSTANTS
from hummingbot.core.rate_oracle.sources.rate_source_base import RateSourceBase
from hummingbot.core.utils import async_ttl_cache

if TYPE_CHECKING:
    from hummingbot.connector.derivative.okx_perpetual.okx_perpetual_derivative import OkxPerpetualDerivative


class OKXPerpetualRateSource(RateSourceBase):
    """Rate oracle source backed by OKX V5 public market tickers."""

    def __init__(self):
        super().__init__()
        self._exchange: Optional["OkxPerpetualDerivative"] = None

    @property
    def name(self) -> str:
        return "okx_perpetual"

    @async_ttl_cache(ttl=30, maxsize=1)
    async def get_prices(self, quote_token: Optional[str] = None) -> Dict[str, Decimal]:
        self._ensure_exchange()
        results: Dict[str, Decimal] = {}
        try:
            for inst_type in ("SWAP", "SPOT"):
                resp_json = await self._exchange._api_get(
                    path_url=CONSTANTS.REST_LATEST_SYMBOL_INFORMATION[CONSTANTS.ENDPOINT],
                    params={"instType": inst_type},
                    limit_id=CONSTANTS.REST_LATEST_SYMBOL_INFORMATION[CONSTANTS.ENDPOINT],
                )
                for record in resp_json.get("data", []):
                    inst_id = record.get("instId", "")
                    pair = inst_id[:-5] if inst_id.endswith("-SWAP") else inst_id
                    if "-" not in pair or pair in results:
                        continue
                    bid_str = str(record.get("bidPx") or "")
                    ask_str = str(record.get("askPx") or "")
                    last_str = str(record.get("last") or "")
                    if bid_str and ask_str:
                        bid = Decimal(bid_str)
                        ask = Decimal(ask_str)
                        if bid > 0 and ask > 0:
                            results[pair] = (bid + ask) / Decimal("2")
                            continue
                    if last_str:
                        last = Decimal(last_str)
                        if last > 0:
                            results[pair] = last
        except Exception:
            self.logger().exception(
                msg="Unexpected error while retrieving rates from OKX. Check the log file for more info.",
            )
        return results

    def _ensure_exchange(self):
        if self._exchange is None:
            self._exchange = self._build_okx_connector_without_private_keys()

    @staticmethod
    def _build_okx_connector_without_private_keys() -> "OkxPerpetualDerivative":
        from hummingbot.connector.derivative.okx_perpetual.okx_perpetual_derivative import OkxPerpetualDerivative

        return OkxPerpetualDerivative(
            okx_perpetual_api_key="",
            okx_perpetual_secret_key="",
            okx_perpetual_passphrase="",
            trading_pairs=[],
            trading_required=False,
        )
