"""
Unit tests for the ticker screener (strategy/ticker_screener.py).

Every test here corresponds to a filter that was configured, reported in the
daily JSON as if it were active, and doing nothing. With a $50k budget the
screener has to produce a handful of genuinely tradeable names rather than the
ten most actively traded ones, so silently-inert limits stop being cosmetic.
"""

import pytest
from unittest.mock import patch

from strategy.ticker_screener import (
    _SCORE_WEIGHTS_OPTIONCHARTS,
    _SCORE_WEIGHTS_YFINANCE,
    _budget_price_ceiling,
    _compute_scores,
    _select_top,
    _select_with_ladder,
    TickerScore,
)

pytestmark = pytest.mark.unit


def _score(ticker, score=0.0, sector="Tech", price=100.0, opt_vol=100_000,
           dol_vol=1e9, oi=0, spread=-1.0, iv=0.0):
    return TickerScore(
        ticker=ticker, score=score, sector=sector, price=price,
        avg_volume_5d=10_000_000, dollar_volume=dol_vol,
        option_volume=opt_vol, option_oi=oi, spread_pct=spread, iv_percentile=iv,
    )


class TestBudgetPriceCeiling:
    """The price ceiling must follow the capital budget, not a static number."""

    def test_ceiling_matches_the_shipped_configuration(self):
        # $50,000 x 0.25 = $12,500 -> $125 strike -> $134.4 spot, intersected
        # with the schema's own 134. The schema is marginally tighter, so it
        # wins — which is the intended direction.
        assert _budget_price_ceiling() == pytest.approx(134, abs=0.5)

    def test_a_looser_schema_value_cannot_exceed_the_derived_ceiling(self):
        """The optimizer may tighten the limit. It may not raise it past the budget.

        This is what stops a $1,000 name reaching an engine that can only
        secure a $125 strike.
        """
        def fake_param(name, default):
            return {"wheel_max_capital": 50_000.0,
                    "wheel_max_position_pct": 0.25,
                    "wheel_max_stock_price": 2000}.get(name, default)

        with patch("strategy.ticker_screener._schema_param", side_effect=fake_param):
            assert _budget_price_ceiling() == pytest.approx(134.4, abs=0.1)

    def test_a_tighter_schema_value_wins(self):
        def fake_param(name, default):
            return {"wheel_max_capital": 50_000.0,
                    "wheel_max_position_pct": 0.25,
                    "wheel_max_stock_price": 60}.get(name, default)

        with patch("strategy.ticker_screener._schema_param", side_effect=fake_param):
            assert _budget_price_ceiling() == 60

    def test_a_bigger_budget_raises_the_ceiling(self):
        def fake_param(name, default):
            return {"wheel_max_capital": 200_000.0,
                    "wheel_max_position_pct": 0.25,
                    "wheel_max_stock_price": 2000}.get(name, default)

        with patch("strategy.ticker_screener._schema_param", side_effect=fake_param):
            # $50,000 per position -> $500 strike -> ~$537 spot.
            assert _budget_price_ceiling() == pytest.approx(537.6, abs=0.5)


class TestScoreWeights:
    def test_both_weight_sets_sum_to_one(self):
        assert sum(_SCORE_WEIGHTS_YFINANCE.values()) == pytest.approx(1.0)
        assert sum(_SCORE_WEIGHTS_OPTIONCHARTS.values()) == pytest.approx(1.0)

    def test_the_optioncharts_path_drops_the_metrics_it_cannot_measure(self):
        """oi, spread and iv are hardcoded placeholders on that path.

        Weighting them gave every ticker a neutral 0.5 across 35% of the score,
        which compressed the spread between good and bad candidates and made
        min_score mean something different depending on the data source.
        """
        for dead in ("oi", "spread", "iv"):
            assert dead not in _SCORE_WEIGHTS_OPTIONCHARTS

    def test_price_subscore_is_populated(self):
        """`price_score` was declared, serialised into every daily JSON, and
        never once assigned — it read 0.0 for every ticker, forever."""
        cheap = _score("F", price=15.0)
        dear = _score("MSFT", price=130.0)
        _compute_scores([cheap, dear], source="optioncharts", max_spot=134.0)

        assert cheap.price_score > dear.price_score
        assert 0.0 < cheap.price_score <= 1.0

    def test_price_subscore_is_neutral_without_a_ceiling(self):
        t = _score("F", price=15.0)
        _compute_scores([t], source="yfinance", max_spot=None)
        assert t.price_score == 0.5

    def test_a_price_at_the_ceiling_scores_zero_fit(self):
        t = _score("X", price=134.0)
        _compute_scores([t], source="optioncharts", max_spot=134.0)
        assert t.price_score == pytest.approx(0.0)


class TestSelectTop:
    """`_select_top` was always correct. The fill pass that followed it was not."""

    def test_min_score_is_enforced(self):
        candidates = [
            _score("A", score=0.50, sector="Tech"),
            _score("B", score=0.20, sector="Energy"),
        ]
        selected = _select_top(candidates, top_n=10, max_per_sector=2, min_score=0.30)

        assert [s.ticker for s in selected] == ["A"]

    def test_sector_cap_is_enforced(self):
        candidates = [
            _score("A", score=0.9, sector="Tech"),
            _score("B", score=0.8, sector="Tech"),
            _score("C", score=0.7, sector="Tech"),
            _score("D", score=0.6, sector="Energy"),
        ]
        selected = _select_top(candidates, top_n=10, max_per_sector=2, min_score=0.30)

        tickers = [s.ticker for s in selected]
        assert tickers == ["A", "B", "D"]
        assert "C" not in tickers

    def test_top_n_bounds_the_result(self):
        candidates = [_score(f"T{i}", score=0.9, sector=f"S{i}") for i in range(20)]
        selected = _select_top(candidates, top_n=10, max_per_sector=2, min_score=0.30)

        assert len(selected) == 10

    def test_below_threshold_and_over_cap_yields_nothing(self):
        """The state the old fill pass papered over by appending anyway.

        That produced names scoring under the configured minimum while the JSON still
        reported max_per_sector=2 and min_score=0.3.
        """
        candidates = [_score(f"T{i}", score=0.1, sector="Tech") for i in range(5)]
        selected = _select_top(candidates, top_n=10, max_per_sector=2, min_score=0.30)

        assert selected == []


class TestOptionChartsIsABonusNotAGate:
    """Leaderboard membership ranks a name up; absence does not exclude it.

    The endpoint serves a 20-row "most active today" list, so requiring
    membership meant requiring a name to be top-20 in the entire US options
    market — for a one-contract position. The lowest name on that list trades
    ~310,000 contracts a day, so the nominal _MIN_OPTION_VOLUME threshold of
    10,000 never fired: the rank was the whole filter.
    """

    def test_a_measured_name_outranks_an_unmeasured_one(self):
        measured = _score("INTC", opt_vol=753_245, price=91.0)
        unmeasured = _score("KO", opt_vol=0, price=91.0)
        _compute_scores([measured, unmeasured], source="optioncharts", max_spot=134.0)

        assert measured.opt_vol_score > unmeasured.opt_vol_score
        assert measured.score > unmeasured.score

    def test_measured_names_occupy_the_top_half_of_the_subscore(self):
        """A modest measured name must still read as 'proven liquid'.

        Normalising both populations together put the weakest measured name at
        ~0.18 against 0.0 for unmeasured — too small a gap to carry the meaning.
        """
        strong = _score("NVDA", opt_vol=2_843_648)
        weak = _score("SNDK", opt_vol=310_094)
        unmeasured = _score("KO", opt_vol=0)
        _compute_scores([strong, weak, unmeasured], source="optioncharts", max_spot=134.0)

        assert strong.opt_vol_score == pytest.approx(1.0)
        assert weak.opt_vol_score >= 0.5
        assert unmeasured.opt_vol_score == 0.0

    def test_an_unmeasured_name_still_scores_on_its_other_merits(self):
        """It is kept as a candidate, not zeroed out entirely."""
        unmeasured = _score("KO", opt_vol=0, price=40.0, dol_vol=5e9)
        _compute_scores([unmeasured], source="optioncharts", max_spot=134.0)

        assert unmeasured.score > 0.0

    def test_all_unmeasured_is_not_a_crash(self):
        """The day OptionCharts returns nothing usable."""
        names = [_score(f"T{i}", opt_vol=0, price=50.0) for i in range(3)]
        _compute_scores(names, source="optioncharts", max_spot=134.0)

        assert all(n.opt_vol_score == 0.0 for n in names)
        assert all(n.score >= 0.0 for n in names)


class TestRelaxationLadder:
    """Bounded, recorded loosening — and enough bench for the engine.

    The screener is not the last filter. Earnings blackout, open positions,
    assigned shares and T+1 cooldown are all applied afterwards by the engine,
    so a watchlist exactly the size of the slot count leaves no slack.
    """

    def test_strict_selection_is_returned_separately(self):
        """The caller has to be able to tell a proven pick from bench depth."""
        candidates = [
            _score("A", score=0.9, sector="Tech"),
            _score("B", score=0.8, sector="Tech"),
            _score("C", score=0.2, sector="Energy"),
        ]
        selected, strict, _ = _select_with_ladder(candidates, 10, 2, 0.30)

        assert [s.ticker for s in strict] == ["A", "B"]
        assert "C" in [s.ticker for s in selected]

    def test_the_ladder_fills_toward_top_n_not_just_a_minimum(self):
        """Stopping at min_pool left the engine with no slack."""
        candidates = [_score(f"T{i}", score=0.9 - i * 0.1, sector="Tech")
                      for i in range(6)]
        selected, strict, relaxations = _select_with_ladder(candidates, 6, 2, 0.30)

        assert len(strict) == 2                # sector cap binds at 2
        assert len(selected) > len(strict)     # bench was filled
        assert "sector_cap=3" in relaxations

    def test_relaxations_are_recorded_in_order(self):
        candidates = (
            [_score(f"T{i}", score=0.9, sector="Tech") for i in range(4)]
            + [_score(f"L{i}", score=0.20, sector=f"S{i}") for i in range(4)]
        )
        _, _, relaxations = _select_with_ladder(candidates, 10, 2, 0.30)

        assert relaxations == ["sector_cap=3", "min_score=0.150"]

    def test_the_ladder_never_relaxes_below_half_min_score(self):
        """A hard floor. Bench depth is not worth admitting anything at all."""
        candidates = [_score(f"T{i}", score=0.05, sector=f"S{i}") for i in range(10)]
        selected, strict, _ = _select_with_ladder(candidates, 10, 2, 0.30)

        assert strict == []
        assert selected == []      # 0.05 is below the 0.15 floor

    def test_no_relaxation_is_recorded_when_strictness_already_fills_top_n(self):
        candidates = [_score(f"T{i}", score=0.9, sector=f"S{i}") for i in range(10)]
        selected, strict, relaxations = _select_with_ladder(candidates, 10, 2, 0.30)

        assert len(selected) == 10
        assert selected == strict
        assert relaxations == []

    def test_a_bench_name_never_outranks_a_measured_one_on_score(self):
        """Bench sits below the proven names, so it is reached only when they
        are unavailable — which is the entire point of keeping it."""
        measured = _score("INTC", opt_vol=753_245, price=91.0, sector="Tech")
        unmeasured = _score("F", opt_vol=0, price=15.0, sector="Consumer")
        _compute_scores([measured, unmeasured], source="optioncharts", max_spot=134.0)

        assert measured.score > unmeasured.score
