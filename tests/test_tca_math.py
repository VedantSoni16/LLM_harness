"""Unit tests for canonical TCA formulas, sign conventions, markout baselines, and CIs."""

import math
import pandas as pd
import pytest

from src.tools.tca_math import (
    aggregate_parent_orders,
    implementation_shortfall_bps,
    markout_baseline_comparison,
    markout_bps,
    side_sign,
    summarize_with_ci,
    unfilled_opportunity_cost_bps,
    vw_avg_fill_price,
    vwap_slippage_bps,
)


def test_side_sign_convention():
    assert side_sign("BUY") == 1.0
    assert side_sign("buy") == 1.0
    assert side_sign("SELL") == -1.0
    assert side_sign("sell") == -1.0
    with pytest.raises(ValueError):
        side_sign("HOLD")


def test_implementation_shortfall_hand_computed():
    # BUY with arrival_mid=100.0 and fill_price=100.25 -> +25.0 bps cost
    is_buy_cost = implementation_shortfall_bps("BUY", fill_price=100.25, arrival_mid=100.0)
    assert is_buy_cost == pytest.approx(25.0)

    # BUY with arrival_mid=100.0 and fill_price=99.90 -> -10.0 bps price improvement (negative cost)
    is_buy_improve = implementation_shortfall_bps("BUY", fill_price=99.90, arrival_mid=100.0)
    assert is_buy_improve == pytest.approx(-10.0)

    # SELL with arrival_mid=200.0 and fill_price=199.50 -> +25.0 bps cost (sold below arrival)
    is_sell_cost = implementation_shortfall_bps("SELL", fill_price=199.50, arrival_mid=200.0)
    assert is_sell_cost == pytest.approx(25.0)

    # SELL with arrival_mid=200.0 and fill_price=200.40 -> -20.0 bps price improvement
    is_sell_improve = implementation_shortfall_bps("SELL", fill_price=200.40, arrival_mid=200.0)
    assert is_sell_improve == pytest.approx(-20.0)

    assert implementation_shortfall_bps("BUY", fill_price=None, arrival_mid=100.0) is None


def test_vw_avg_fill_price_and_parent_aggregation():
    # Partial fills: 100 @ 500.0 and 300 @ 502.0 -> avg = (50000 + 150600) / 400 = 501.5
    avg_px = vw_avg_fill_price([(500.0, 100), (502.0, 300), (None, 0)])
    assert avg_px == pytest.approx(501.5)

    df = pd.DataFrame(
        [
            {
                "parent_algo_id": "P1",
                "strategy_id": "STATARB_MIDCAP_V1",
                "symbol": "BALAMINES.NS",
                "side": "BUY",
                "arrival_mid_px": 500.0,
                "fill_px": 500.0,
                "order_qty": 200,
                "filled_qty": 100,
                "submit_ts": "2026-12-14T10:15:01",
            },
            {
                "parent_algo_id": "P1",
                "strategy_id": "STATARB_MIDCAP_V1",
                "symbol": "BALAMINES.NS",
                "side": "BUY",
                "arrival_mid_px": 500.0,
                "fill_px": 502.0,
                "order_qty": 200,
                "filled_qty": 100,
                "submit_ts": "2026-12-14T10:15:05",
            },
        ]
    )
    agg = aggregate_parent_orders(df)
    assert len(agg) == 1
    row = agg.iloc[0]
    assert row["order_qty"] == 400
    assert row["filled_qty"] == 200
    assert row["fill_rate"] == pytest.approx(0.5)
    assert row["vw_fill_px"] == pytest.approx(501.0)
    # (501 - 500) / 500 * 10000 = +20.0 bps
    assert row["is_bps"] == pytest.approx(20.0)


def test_markout_and_unfilled_opportunity_cost():
    # Adverse move after BUY fill: price drops from 100 to 99.6 -> -40 bps markout
    assert markout_bps("BUY", fill_price=100.0, future_mid_price=99.6) == pytest.approx(-40.0)
    # Adverse move after SELL fill: price rises from 100 to 100.5 -> -50 bps markout
    assert markout_bps("SELL", fill_price=100.0, future_mid_price=100.5) == pytest.approx(-50.0)

    # Missed fill opportunity cost on BUY: arrival 100 -> horizon 101 -> +100 bps cost
    assert unfilled_opportunity_cost_bps("BUY", arrival_mid=100.0, horizon_mid_price=101.0) == pytest.approx(100.0)

    # Secondary VWAP slippage check
    assert vwap_slippage_bps("SELL", vw_fill_price=99.8, benchmark_vwap=100.0) == pytest.approx(20.0)


def test_summarize_with_ci_and_markout_baseline():
    small_sample = summarize_with_ci([10.0, 12.0])
    assert small_sample["n"] == 2
    assert small_sample["insufficient_evidence"] is True
    assert small_sample["ci_lower"] < small_sample["mean"] < small_sample["ci_upper"]

    comp = markout_baseline_comparison(
        long_resting_markouts=[-12.0, -14.0, -10.0, -16.0, -13.0],
        short_resting_markouts=[-1.0, 0.5, -0.5, 1.0, -1.0],
    )
    assert comp["adverse_selection_spread_bps"] is not None
    assert comp["adverse_selection_spread_bps"] < -10.0
    assert math.isclose(comp["long_resting"]["mean"], -13.0)

if __name__ == "__main__":
    raise SystemExit(pytest.main(["-v", __file__]))
