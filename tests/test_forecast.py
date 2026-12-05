"""Tests for the Predbat-style forecast planner."""
from datetime import datetime, timezone

import numpy as np
import pytest

from custom_components.battery_sim_dev import SimulatedBatteryHandle
from custom_components.battery_sim_dev.const import OVERRIDE_CHARGING
from custom_components.battery_sim_dev.forecast import (
    UsageHistory,
    prices_known_until,
    repeat_published,
)
from custom_components.battery_sim_dev.planner import PlanInputs
from custom_components.battery_sim_dev.replay import ReplayError, async_replay
from custom_components.battery_sim_dev.strategy import (
    FORECAST_OPTIONS,
    ForecastStrategy,
    StrategyError,
    is_dynamic_tariff,
    parse_strategy,
)

from .common import base_config, config_with_fixed_tariffs
from .test_replay import START, START_TS, hourly_rows, patch_fetch

HALF = 1800
DAY = 86400


@pytest.fixture
async def london(hass):
    await hass.config.async_set_time_zone("Europe/London")


def history(net_by_bucket, days=7, seconds=HALF, solar=None):
    count = len(net_by_bucket)
    starts = START_TS + np.arange(count) * seconds
    return UsageHistory(
        starts,
        np.full(count, float(seconds)),
        np.array(net_by_bucket, dtype=float),
        np.array(solar if solar is not None else [0.0] * count, dtype=float),
        days,
    )


def by_day(values):
    """Half-hourly net use where every slot of day d holds values[d]."""
    return [value for value in values for _ in range(48)]


class TestUsageHistory:
    def test_average_of_the_same_slot_on_previous_days(self):
        usage = history(by_day([1.0, 2.0, 3.0]))
        now = START_TS + 3 * DAY

        net, _solar = usage.forecast(now, np.array([now + 26 * HALF]), np.array([HALF]))

        assert net == pytest.approx([2.0])

    def test_only_the_most_recent_days_are_used(self):
        usage = history(by_day([1.0, 2.0, 3.0]), days=2)
        now = START_TS + 3 * DAY

        net, _solar = usage.forecast(now, np.array([now]), np.array([HALF]))

        assert net == pytest.approx([2.5])

    def test_nothing_after_now_is_used(self):
        usage = history(by_day([1.0, 2.0, 3.0]), days=1)
        now = START_TS + 2 * DAY + 24 * HALF  # 12:00 on day 3

        net, _solar = usage.forecast(
            now,
            np.array([now + 2 * HALF, now + DAY + 2 * HALF]),
            np.array([HALF, HALF]),
        )

        # 13:00 today comes from yesterday; 13:00 tomorrow from two days back,
        # since today's 13:00 has not happened yet.
        assert net == pytest.approx([2.0, 2.0])

    def test_gaps_are_skipped(self):
        usage = history(by_day([1.0, 2.0, 3.0]), days=2)
        usage.valid[48:96] = False  # day 2 was not recorded
        now = START_TS + 3 * DAY

        net, _solar = usage.forecast(now, np.array([now]), np.array([HALF]))

        assert net == pytest.approx([2.0])  # days 3 and 1

    def test_no_history_forecasts_zero(self):
        usage = history(by_day([5.0]))

        net, solar = usage.forecast(START_TS, np.array([START_TS]), np.array([HALF]))

        assert net == pytest.approx([0.0])
        assert solar == pytest.approx([0.0])

    def test_scales_to_the_bucket_length(self):
        usage = history(by_day([1.2, 1.2]))
        now = START_TS + 2 * DAY

        net, _solar = usage.forecast(
            now, np.array([now, now + 300, now + 2 * HALF]), np.array([300, 300, 3600])
        )

        # A 5-minute bucket gets a sixth of the half-hour; an hour gets two.
        assert net == pytest.approx([0.2, 0.2, 2.4])

    def test_five_minute_history_is_added_up_per_half_hour(self):
        usage = history([0.1] * 12 * 24, seconds=300)
        now = START_TS + DAY

        net, _solar = usage.forecast(now, np.array([now]), np.array([HALF]))

        assert net == pytest.approx([0.6])

    def test_solar_is_forecast_too(self):
        usage = history(by_day([0.0, 0.0]), solar=by_day([1.0, 3.0]))
        now = START_TS + 2 * DAY

        _net, solar = usage.forecast(now, np.array([now]), np.array([HALF]))

        assert solar == pytest.approx([2.0])


def local_ts(hass_tz_day, hour, minute=0):
    return datetime(2024, 1, hass_tz_day, hour, minute, tzinfo=timezone.utc).timestamp()


class TestPricesKnownUntil:
    async def test_before_publication_prices_run_to_23_today(self, hass, london):
        assert prices_known_until(local_ts(1, 10), 16) == local_ts(1, 23)

    async def test_after_publication_prices_run_to_23_tomorrow(self, hass, london):
        assert prices_known_until(local_ts(1, 16), 16) == local_ts(2, 23)

    async def test_after_23_the_next_day_is_already_known(self, hass, london):
        assert prices_known_until(local_ts(1, 23, 30), 16) == local_ts(2, 23)

    async def test_summer_time_uses_uk_local_hours(self, hass, london):
        noon_bst = datetime(2024, 7, 1, 11, tzinfo=timezone.utc).timestamp()
        # 23:00 BST is 22:00 UTC.
        assert prices_known_until(noon_bst, 16) == (
            datetime(2024, 7, 1, 22, tzinfo=timezone.utc).timestamp()
        )

    def test_none_means_every_price_is_known(self):
        assert prices_known_until(START_TS, None) == float("inf")


class TestParseForecast:
    def test_defaults(self):
        strategy = parse_strategy({"planner": "forecast"})

        assert isinstance(strategy, ForecastStrategy)
        assert strategy.describe() == {
            "planner": "forecast",
            "min_soc": None,
            "cycle_cost_p": 6.0,
            "soc_step_kwh": 0.1,
            "usage": "history",
            "history_days": 7,
            "publish_hour": 16,
            "replan_minutes": 30,
            "plan_hours": 48,
            "dynamic_prices": "auto",
            "replans": 0,
        }

    def test_options_are_applied(self):
        strategy = parse_strategy(
            {
                "planner": "forecast",
                "min_soc": 20,
                "cycle_cost_p": 0,
                "soc_step_kwh": 0.2,
                "usage": "actual",
                "history_days": 3,
                "publish_hour": None,
                "replan_minutes": 60,
                "plan_hours": 24,
                "dynamic_prices": "both",
            }
        )

        described = strategy.describe()
        assert described["min_soc"] == 20.0
        assert described["cycle_cost_p"] == 0.0
        assert described["usage"] == "actual"
        assert described["history_days"] == 3
        assert described["publish_hour"] is None
        assert described["replan_minutes"] == 60
        assert described["plan_hours"] == 24
        assert described["dynamic_prices"] == "both"

    def test_unknown_options_list_the_supported_ones(self):
        with pytest.raises(StrategyError) as err:
            parse_strategy({"planner": "forecast", "charge_hours": [1]})

        message = str(err.value)
        assert "forecast planner" in message
        assert all(option in message for option in FORECAST_OPTIONS)

    @pytest.mark.parametrize(
        ("raw", "message"),
        [
            ({"usage": "guess"}, "usage must be one of"),
            ({"history_days": 0}, "1 to 28"),
            ({"history_days": 2.5}, "whole number"),
            ({"publish_hour": 24}, "0 to 23"),
            ({"replan_minutes": 7}, "multiple of 5"),
            ({"replan_minutes": 0}, "5 to 1440"),
            ({"cycle_cost_p": -1}, "0 or more"),
            ({"plan_hours": 0}, "1 to 168"),
            ({"dynamic_prices": "agile"}, "dynamic_prices must be one of"),
        ],
    )
    def test_invalid_options_are_rejected(self, raw, message):
        with pytest.raises(StrategyError, match=message):
            parse_strategy({"planner": "forecast", **raw})


def two_days(import_price, export_price):
    count = len(import_price)
    starts = START_TS + np.arange(count) * HALF
    return PlanInputs(
        seconds=np.full(count, float(HALF)),
        imports=np.zeros(count),
        exports=np.zeros(count),
        solar=np.zeros(count),
        import_price=np.array(import_price, dtype=float),
        export_price=np.array(export_price, dtype=float),
        starts=starts,
    )


def prepared(hass, raw, inputs, soc_kwh=1.0):
    battery = SimulatedBatteryHandle(config_with_fixed_tariffs(), hass, detached=True)
    battery._charge_state = soc_kwh
    strategy = parse_strategy(
        {"planner": "forecast", "usage": "actual", "dynamic_prices": "export", **raw}
    )
    strategy.prepare(battery, inputs, soc_kwh)
    return strategy, battery


class TestRepeatPublished:
    def test_nothing_unpublished_is_unchanged(self):
        starts = START_TS + np.arange(4) * HALF
        prices = np.array([1.0, 2.0, 3.0, 4.0])

        seen = repeat_published(starts, starts + HALF, prices, slice(1, 4), np.inf)

        assert list(seen) == [2.0, 3.0, 4.0]

    def test_unknown_without_an_earlier_day(self):
        starts = START_TS + np.arange(4) * HALF
        prices = np.array([1.0, 2.0, 3.0, 4.0])

        seen = repeat_published(
            starts, starts + HALF, prices, slice(0, 4), START_TS + 2 * HALF
        )

        assert seen[:2] == pytest.approx([1.0, 2.0])
        assert np.isnan(seen[2:]).all()

    def test_looks_back_whole_days_until_published(self):
        starts = START_TS + np.arange(48 * 3) * HALF
        prices = np.arange(48 * 3, dtype=float)
        known_until = START_TS + 10 * HALF

        seen = repeat_published(
            starts, starts + HALF, prices, slice(48 * 2 + 5, 48 * 2 + 6), known_until
        )

        # Day 3 slot 5 -> day 2 slot 5 is still unpublished -> day 1 slot 5.
        assert list(seen) == [5.0]


class TestDynamicTariffs:
    @pytest.mark.parametrize(
        ("code", "dynamic"),
        [
            ("E-1R-AGILE-OUTGOING-19-05-13-A", True),
            ("E-1R-AGILE-24-10-01-A", True),
            ("E-1R-COSY-22-12-08-A", False),
            (None, False),
        ],
    )
    def test_agile_codes_are_dynamic(self, code, dynamic):
        assert is_dynamic_tariff(code) is dynamic

    def test_auto_follows_the_tariff_codes(self):
        strategy = parse_strategy({"planner": "forecast"})

        strategy.resolve_dynamic("E-1R-COSY-22-12-08-A", "E-1R-AGILE-OUTGOING-19-05-13-A")

        assert (strategy.import_dynamic, strategy.export_dynamic) == (False, True)
        assert strategy.describe()["dynamic_prices"] == "export"

    def test_an_explicit_choice_is_kept(self):
        strategy = parse_strategy({"planner": "forecast", "dynamic_prices": "none"})

        strategy.resolve_dynamic(None, "E-1R-AGILE-OUTGOING-19-05-13-A")

        assert strategy.export_dynamic is False


class TestForecastStrategy:
    async def test_plans_over_the_look_ahead(self, hass, london):
        strategy, battery = prepared(
            hass, {"plan_hours": 24}, two_days([30.0] * 96, [5.0] * 96)
        )

        strategy.choose(0, 0, battery, None)
        assert len(strategy.plan.inputs.seconds) == 48
        strategy.choose(80, 16, battery, None)
        assert len(strategy.plan.inputs.seconds) == 16  # the data ends first
        assert strategy.replans == 2

    async def test_unpublished_export_prices_repeat_the_last_day(self, hass, london):
        import_price = list(np.arange(144.0))
        export_price = list(np.arange(144.0) + 1000)
        strategy, battery = prepared(hass, {}, two_days(import_price, export_price))

        strategy.choose(50, 1, battery, None)  # 01:00 on day 2
        horizon = strategy.plan.inputs

        # Exports are known to 23:00 tonight (index 94), then repeat the day
        # before; imports (a fixed tariff here) are known throughout.
        assert horizon.export_price[94 - 50 - 1] == 1093.0
        assert horizon.export_price[94 - 50] == 1094.0 - 48
        # 23:30 on day 3 is two days on from the last published day.
        assert horizon.export_price[-1] == 1143.0 - 96
        assert list(horizon.import_price) == import_price[50:144]

    async def test_dynamic_imports_can_be_limited_too(self, hass, london):
        prices = list(np.arange(144.0))
        strategy, battery = prepared(
            hass, {"dynamic_prices": "import"}, two_days(prices, prices)
        )

        strategy.choose(50, 1, battery, None)

        assert strategy.plan.inputs.import_price[94 - 50] == 94.0 - 48
        assert strategy.plan.inputs.export_price[94 - 50] == 94.0

    async def test_replans_on_the_half_hour(self, hass, london):
        strategy, battery = prepared(
            hass, {"replan_minutes": 60}, two_days([30.0] * 96, [5.0] * 96)
        )

        for index in range(4):
            strategy.choose(index, 0, battery, None)

        assert strategy.replans == 2

    async def test_cannot_act_on_prices_not_yet_published(self, hass, london):
        import_price = [30.0] * 96
        import_price[4] = 2.0  # cheap at 02:00 today
        export_price = [0.0] * 96
        export_price[48 + 36] = 40.0  # a spike at 18:00 tomorrow

        hindsight, battery = prepared(
            hass, {"publish_hour": None}, two_days(import_price, export_price)
        )
        live, _ = prepared(hass, {}, two_days(import_price, export_price))

        assert hindsight.choose(4, 2, battery, None) == OVERRIDE_CHARGING
        assert live.choose(4, 2, battery, None) != OVERRIDE_CHARGING

    async def test_stored_value_is_reported_inside_the_plan(self, hass, london):
        strategy, battery = prepared(
            hass, {"plan_hours": 24}, two_days([30.0] * 96, [5.0] * 96)
        )

        assert strategy.stored_value(0, 1.0) is None
        strategy.choose(0, 0, battery, None)
        assert strategy.stored_value(0, 1.0) is not None
        assert strategy.stored_value(60, 1.0) is None


async def run(hass, config, monkeypatch, hourly=None, five=None, **kwargs):
    patch_fetch(monkeypatch, hourly, five)
    battery = SimulatedBatteryHandle(config, hass, detached=True)
    return await async_replay(
        hass,
        battery,
        kwargs.pop("start", START),
        kwargs.pop("end", datetime(2024, 1, 2, tzinfo=timezone.utc)),
        **kwargs,
    )


class TestReplayWithForecastPlanner:
    async def test_perfect_knowledge_matches_the_optimal_planner(
        self, hass, london, monkeypatch
    ):
        hourly = hourly_rows([0.0, 3.0, 0.5, 2.0] * 3, [2.0, 0.0, 1.0, 0.0] * 3)
        common = {"cycle_cost_p": 0, "soc_step_kwh": 0.05}
        optimal = await run(
            hass, config_with_fixed_tariffs(), monkeypatch, hourly=hourly,
            starting_soc=10,
            strategy=parse_strategy({"planner": "optimal", **common}),
        )
        forecast = await run(
            hass, config_with_fixed_tariffs(), monkeypatch, hourly=hourly,
            starting_soc=10,
            strategy=parse_strategy(
                {
                    "planner": "forecast",
                    "usage": "actual",
                    "publish_hour": None,
                    **common,
                }
            ),
        )

        assert forecast["total_money_saved"] == pytest.approx(
            optimal["total_money_saved"], abs=1e-3
        )

    async def test_history_forecast_runs_and_is_noted(
        self, hass, london, monkeypatch
    ):
        result = await run(
            hass,
            config_with_fixed_tariffs(),
            monkeypatch,
            hourly=hourly_rows([0.5] * 48, [0.2] * 48),
            end=datetime(2024, 1, 3, tzinfo=timezone.utc),
            strategy=parse_strategy({"planner": "forecast"}),
            hourly_buckets="split",
        )

        assert result["success"] is True
        assert result["strategy"]["planner"] == "forecast"
        # 96 half-hours, re-planned on every one of them.
        assert result["strategy"]["replans"] == 96
        # No Agile tariff code, so every price counts as known.
        assert result["strategy"]["dynamic_prices"] == "none"
        assert any("48-hour look-ahead with every price" in n for n in result["notes"])
        assert result["wear"]["wear_cost_p"] == 6.0
        assert any("re-planned every 30 minutes" in n for n in result["notes"])
        assert any("fewer days" in n for n in result["notes"])

    async def test_needs_a_tariff(self, hass, monkeypatch):
        with pytest.raises(ReplayError, match="forecast planner needs a tariff"):
            await run(
                hass,
                base_config(),
                monkeypatch,
                hourly=hourly_rows([1.0], [0.0]),
                strategy=parse_strategy({"planner": "forecast"}),
            )
