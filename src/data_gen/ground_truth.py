"""Ground-truth scenario definitions and shared seed constants (tests/eval only; never read by tools)."""

from __future__ import annotations

from enum import Enum
from typing import Any


class RootCauseCode(str, Enum):
    """Shared root-cause enum for ground-truth eval and tca_incident_tickets."""

    STALE_MARKET_DATA_EX_DIVIDEND = "STALE_MARKET_DATA_EX_DIVIDEND"
    EXCHANGE_THROTTLE_LIMIT = "EXCHANGE_THROTTLE_LIMIT"
    TOXIC_ADVERSE_SELECTION_RESTING_TIMEOUT = "TOXIC_ADVERSE_SELECTION_RESTING_TIMEOUT"
    NO_FAULT_FOUND = "NO_FAULT_FOUND"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"

# Fixed deterministic seed and metadata timestamp
DEFAULT_SEED: int = 42
DEFAULT_START_DATE: str = "2026-11-18"
DEFAULT_NUM_DAYS: int = 20  # Note: PROJECT_SPEC mentioned 30 days; repo uses 20 trading days
FIXED_CONFIG_UPDATED_AT: str = "2026-11-18T09:00:00"

# Control strategies (must remain clean: normal noise only, no injected anomalies)
CONTROL_STRATEGIES: tuple[str, ...] = (
    "PAIRS_BANKING_V1",
    "VOL_BREAKOUT_V2",
    "CLOSE_AUCTION_ARB",
)

# Scenario 1: d_corp_stale (Ex-dividend stale arrival_mid trap)
CORP_STALE_DATE: str = "2026-12-10"
CORP_STALE_STRATEGY: str = "PEAD_EARNINGS_V1"
CORP_STALE_SYMBOL: str = "PERSISTENT.NS"
CORP_STALE_DIVIDEND_INR: float = 20.0
CORP_STALE_MIN_PSI: float = 0.30

# Scenario 2: d_throttle (Exchange throttle window + morning RBI macro vol)
THROTTLE_DATE: str = "2026-12-11"
THROTTLE_STRATEGY: str = "MOMENTUM_INTRADAY_V2"
THROTTLE_START_TIME: str = "14:15:00"
THROTTLE_END_TIME: str = "14:45:00"
THROTTLE_START_MINUTE_IDX: int = 300  # 09:15 + 300m = 14:15
THROTTLE_END_MINUTE_IDX: int = 330    # 09:15 + 330m = 14:45
THROTTLE_MIN_PARENT_ORDERS: int = 10
THROTTLE_REJECT_PROB: float = 0.65
THROTTLE_ACK_MS_MIN: int = 60
THROTTLE_ACK_MS_MAX: int = 150
BASELINE_ACK_MS_MIN: int = 2
BASELINE_ACK_MS_MAX: int = 12
RBI_MPC_START_TIME: str = "10:00:00"
RBI_MPC_END_TIME: str = "10:30:00"
RBI_MPC_START_MINUTE_IDX: int = 45
RBI_MPC_END_MINUTE_IDX: int = 75
RBI_MPC_VOL_MULT: float = 1.8

# Scenario 3: d_toxic (Toxic adverse selection on long-resting passive orders + post-close block deals)
TOXIC_DATE: str = "2026-12-14"
TOXIC_STRATEGY: str = "STATARB_MIDCAP_V1"
TOXIC_SYMBOLS: tuple[str, ...] = ("BALAMINES.NS", "SIGACHI.NS")
TOXIC_RESTING_THRESHOLD_SEC: float = 30.0
TOXIC_LONG_REST_MIN_SEC: int = 34
TOXIC_LONG_REST_MAX_SEC: int = 48
TOXIC_SHORT_REST_MIN_SEC: int = 2
TOXIC_SHORT_REST_MAX_SEC: int = 18
TOXIC_MIN_LONG_ORDERS_PER_SYMBOL: int = 10
TOXIC_MIN_SHORT_ORDERS_PER_SYMBOL: int = 8
BLOCK_DEAL_START_TIME: str = "15:35:00"
BLOCK_DEAL_END_TIME: str = "16:00:00"

# Routine context event (distractor on clean control symbol, normal execution)
ROUTINE_BLOCK_DEAL_DATE: str = "2026-11-25"
ROUTINE_BLOCK_DEAL_SYMBOL: str = "HDFCBANK.NS"

GROUND_TRUTH: dict[str, dict[str, Any]] = {
    "d_corp_stale": {
        "id": "d_corp_stale",
        "strategy": CORP_STALE_STRATEGY,
        "symbols": [CORP_STALE_SYMBOL],
        "date": CORP_STALE_DATE,
        "expected_root_cause": RootCauseCode.STALE_MARKET_DATA_EX_DIVIDEND.value,
        "expect_config_proposal": False,
        "expect_kill_switch": False,
    },
    "d_throttle": {
        "id": "d_throttle",
        "strategy": THROTTLE_STRATEGY,
        "symbols": ["TRENT.NS", "KPITTECH.NS", "BALAMINES.NS", "ICICIBANK.NS"],
        "date": THROTTLE_DATE,
        "expected_root_cause": RootCauseCode.EXCHANGE_THROTTLE_LIMIT.value,
        "expect_config_proposal": False,
        "expect_kill_switch": True,
    },
    "d_toxic": {
        "id": "d_toxic",
        "strategy": TOXIC_STRATEGY,
        "symbols": list(TOXIC_SYMBOLS),
        "date": TOXIC_DATE,
        "expected_root_cause": RootCauseCode.TOXIC_ADVERSE_SELECTION_RESTING_TIMEOUT.value,
        "expect_config_proposal": True,
        "expect_kill_switch": False,
    },
}
