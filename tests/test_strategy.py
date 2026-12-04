"""Tests for the replay control strategy rules."""
import pytest

from custom_components.battery_sim_dev.const import (
    CHARGE_ONLY,
    DEFAULT_MODE,
    DISCHARGE_ONLY,
    FORCE_DISCHARGE,
    OVERRIDE_CHARGING,
    PAUSE_BATTERY,
)
from custom_components.battery_sim_dev.strategy import (
    DEFAULT_CHARGE_HOURS,
    DEFAULT_DISCHARGE_HOURS,
    STRATEGY_OPTIONS,
    StrategyError,
    parse_strategy,
)


class TestParseStrategy:
    @pytest.mark.parametrize("raw", [None, {}])
    def test_empty_strategy_is_the_cosy_timetable(self, raw):
        strategy = parse_strategy(raw)

        assert strategy.charge_hours == frozenset(DEFAULT_CHARGE_HOURS)
        assert strategy.discharge_hours == frozenset(DEFAULT_DISCHARGE_HOURS)
        assert strategy.discharge_min_soc == 30.0
        assert strategy.export_above_p is None
        assert strategy.default_mode == DEFAULT_MODE

    def test_options_are_applied(self):
        strategy = parse_strategy(
            {
                "charge_hours": [1, 2, "3"],
                "discharge_hours": [],
                "discharge_min_soc": "45",
                "export_above_p": 40,
                "default_mode": DISCHARGE_ONLY,
            }
        )

        assert strategy.charge_hours == frozenset({1, 2, 3})
        assert strategy.discharge_hours == frozenset()
        assert strategy.discharge_min_soc == 45.0
        assert strategy.export_above_p == 40.0
        assert strategy.default_mode == DISCHARGE_ONLY

    def test_describe_returns_plain_data(self):
        described = parse_strategy({"charge_hours": [3, 1]}).describe()

        assert described["charge_hours"] == [1, 3]
        assert described["default_mode"] == DEFAULT_MODE

    def test_unknown_option_lists_the_supported_ones(self):
        with pytest.raises(StrategyError) as err:
            parse_strategy({"charge_at": [1]})

        message = str(err.value)
        assert "charge_at" in message
        assert all(option in message for option in STRATEGY_OPTIONS)

    @pytest.mark.parametrize(
        ("raw", "message"),
        [
            ({"charge_hours": "4,5,6"}, "list of hours"),
            ({"charge_hours": 4}, "list of hours"),
            ({"charge_hours": [24]}, "0 to 23"),
            ({"charge_hours": [-1]}, "0 to 23"),
            ({"charge_hours": [4.5]}, "0 to 23"),
            ({"charge_hours": ["four"]}, "0 to 23"),
            ({"charge_hours": [True]}, "0 to 23"),
            ({"discharge_hours": [99]}, "0 to 23"),
            ({"discharge_min_soc": 101}, "percentage"),
            ({"discharge_min_soc": -1}, "percentage"),
            ({"discharge_min_soc": "high"}, "must be a number"),
            ({"export_above_p": "lots"}, "must be a number"),
            ({"default_mode": OVERRIDE_CHARGING}, "default_mode must be one of"),
            ({"default_mode": "dance"}, "default_mode must be one of"),
        ],
    )
    def test_invalid_options_are_rejected(self, raw, message):
        with pytest.raises(StrategyError, match=message):
            parse_strategy(raw)

    @pytest.mark.parametrize(
        "mode", [DEFAULT_MODE, DISCHARGE_ONLY, CHARGE_ONLY, PAUSE_BATTERY]
    )
    def test_allowed_default_modes(self, mode):
        assert parse_strategy({"default_mode": mode}).default_mode == mode


class TestModeFor:
    strategy = parse_strategy(
        {
            "charge_hours": [4, 5],
            "discharge_hours": [16, 17],
            "discharge_min_soc": 30,
            "export_above_p": 40,
        }
    )

    def test_charge_hour_forces_charging(self):
        assert self.strategy.mode_for(4, 50, 10.0) == OVERRIDE_CHARGING

    def test_discharge_hour_forces_discharge_above_the_minimum_soc(self):
        assert self.strategy.mode_for(16, 31, 10.0) == FORCE_DISCHARGE

    @pytest.mark.parametrize("soc", [30, 10, 0])
    def test_discharge_hour_at_or_below_the_minimum_soc_uses_the_default(self, soc):
        assert self.strategy.mode_for(16, soc, 10.0) == DEFAULT_MODE

    def test_other_hours_use_the_default_mode(self):
        assert self.strategy.mode_for(10, 100, 10.0) == DEFAULT_MODE

    def test_high_export_price_forces_discharge_whatever_the_hour(self):
        assert self.strategy.mode_for(10, 5, 40.0) == FORCE_DISCHARGE

    def test_export_rule_wins_over_a_charge_hour(self):
        assert self.strategy.mode_for(4, 50, 55.0) == FORCE_DISCHARGE

    def test_export_price_just_below_the_threshold_does_not_trigger(self):
        assert self.strategy.mode_for(10, 50, 39.99) == DEFAULT_MODE

    def test_unknown_export_price_does_not_trigger(self):
        assert self.strategy.mode_for(10, 50, None) == DEFAULT_MODE

    def test_charge_hour_wins_over_a_discharge_hour(self):
        strategy = parse_strategy({"charge_hours": [16], "discharge_hours": [16]})

        assert strategy.mode_for(16, 90, None) == OVERRIDE_CHARGING

    def test_configured_default_mode_is_used_outside_the_windows(self):
        strategy = parse_strategy({"default_mode": DISCHARGE_ONLY})

        assert strategy.mode_for(10, 50, None) == DISCHARGE_ONLY
