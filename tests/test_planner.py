"""Tests for the hindsight-optimal replay planner."""
from datetime import datetime, timezone

import numpy as np
import pytest

from custom_components.battery_sim_dev import SimulatedBatteryHandle
from custom_components.battery_sim_dev.const import (
    ATTR_MONEY_SAVED,
    CHARGE_ONLY,
    CONF_BATTERY_CHARGE_EFFICIENCY,
    CONF_BATTERY_DISCHARGE_EFFICIENCY,
    DEFAULT_MODE,
    DISCHARGE_ONLY,
    FORCE_DISCHARGE,
    OVERRIDE_CHARGING,
)
from custom_components.battery_sim_dev.planner import (
    ACTIONS,
    BatteryModel,
    Plan,
    PlanInputs,
)
from custom_components.battery_sim_dev.replay import (
    Bucket,
    ReplayError,
    async_replay,
    split_hourly_buckets,
)
from custom_components.battery_sim_dev.strategy import (
    OPTIMAL_OPTIONS,
    OptimalStrategy,
    StrategyError,
    parse_strategy,
    leftover_value,
)

from .common import (
    EXPORT_SENSOR_ID,
    IMPORT_SENSOR_ID,
    base_config,
    config_with_fixed_tariffs,
    config_with_solar,
)
from .test_replay import START, START_TS, hourly_rows, patch_fetch

HOUR = 3600
HALF = 1800
FIVE = 300


def model(**overrides) -> BatteryModel:
    values = {
        "capacity_kwh": 2.0,
        "floor_kwh": 0.0,
        "ceiling_kwh": 2.0,
        "max_charge_kw": 4.0,
        "max_discharge_kw": 4.0,
        "charge_curve": ((0.0, 1.0),),
        "discharge_curve": ((0.0, 1.0),),
        "has_solar": False,
        "inverter_kw": None,
    }
    values.update(overrides)
    return BatteryModel(**values)


def inputs(import_price, export_price, imports=None, exports=None, seconds=HALF):
    count = len(import_price)
    return PlanInputs(
        seconds=np.full(count, float(seconds)),
        imports=np.array(imports or [0.0] * count, dtype=float),
        exports=np.array(exports or [0.0] * count, dtype=float),
        solar=np.zeros(count),
        import_price=np.array(import_price, dtype=float),
        export_price=np.array(export_price, dtype=float),
    )


def plan(battery, plan_inputs, start=2.0, end_value=0.0, cycle_cost=0.0, step=0.1):
    return Plan(battery, plan_inputs, start, end_value, cycle_cost, step)


def option_outcome(the_plan, index, charge, action):
    """Return (money, charge after) the planner predicts for one action."""
    position = ACTIONS.index(action)
    state = np.array([charge])
    money = the_plan._options(index, state, np.zeros_like(the_plan.grid))[position, 0]
    after = the_plan._options(index, state, the_plan.grid)[position, 0] - money
    return money, after


class TestModelMatchesTheBattery:
    """The planner's energy and money maths must match update_battery."""

    @pytest.mark.parametrize("action", ACTIONS)
    @pytest.mark.parametrize("charge", [0.0, 1.3, 5.0, 9.7, 10.0])
    @pytest.mark.parametrize(
        ("seconds", "imports", "exports", "solar"),
        [
            (FIVE, 0.2, 0.0, 0.0),
            (FIVE, 0.0, 0.3, 0.0),
            (HALF, 0.7, 0.4, 0.0),
            (HOUR, 3.0, 2.5, 0.0),
            (HALF, 0.0, 0.0, 0.0),
        ],
    )
    @pytest.mark.parametrize("solar_config", [False, True])
    async def test_one_bucket(
        self, hass, action, charge, seconds, imports, exports, solar, solar_config
    ):
        config = (
            config_with_solar(nominal_inverter_power=4.5)
            if solar_config
            else base_config()
        )
        config[CONF_BATTERY_CHARGE_EFFICIENCY] = "0:0.8, 2:0.95, 4:0.9"
        config[CONF_BATTERY_DISCHARGE_EFFICIENCY] = "0:0.85, 3:0.97"
        if solar_config:
            solar = 0.6 * seconds / HOUR
        battery = SimulatedBatteryHandle(config, hass, detached=True)
        battery._minimum_soc = 10
        battery._maximum_soc = 95
        battery._charge_state = charge
        import_price, export_price = 30.0, 12.0

        the_plan = Plan(
            BatteryModel.from_battery(battery),
            PlanInputs(
                seconds=np.array([float(seconds)]),
                imports=np.array([imports]),
                exports=np.array([exports]),
                solar=np.array([solar]),
                import_price=np.array([import_price]),
                export_price=np.array([export_price]),
            ),
            charge,
            0.0,
            0.0,
            0.1,
        )
        money, after = option_outcome(the_plan, 0, charge, action)

        battery._battery_mode = action
        battery._last_battery_update_time = START_TS
        battery.update_battery(
            imports,
            exports,
            solar,
            now=START_TS + seconds,
            import_tariff=import_price,
            export_tariff=export_price,
            notify=False,
        )

        assert money == pytest.approx(battery._sensors[ATTR_MONEY_SAVED], abs=1e-5)
        assert after == pytest.approx(battery._charge_state, abs=1e-5)


class TestPlan:
    def test_exports_in_the_highest_priced_slot(self):
        the_plan = plan(model(), inputs([15, 15, 15], [10, 60, 30]))

        assert the_plan.choose(0, 2.0) != FORCE_DISCHARGE
        assert the_plan.choose(1, 2.0) == FORCE_DISCHARGE
        assert the_plan.planned_value == pytest.approx(120.0)

    def test_keeps_energy_for_the_house_when_that_saves_more(self):
        the_plan = plan(
            model(), inputs([15, 40], [30, 0], imports=[0.0, 2.0])
        )

        assert the_plan.choose(0, 2.0) != FORCE_DISCHARGE
        assert the_plan.choose(1, 2.0) in (DEFAULT_MODE, DISCHARGE_ONLY, FORCE_DISCHARGE)
        assert the_plan.planned_value == pytest.approx(80.0)

    def test_exports_when_that_earns_more_than_covering_the_house(self):
        the_plan = plan(
            model(), inputs([15, 40], [50, 0], imports=[0.0, 2.0])
        )

        assert the_plan.choose(0, 2.0) == FORCE_DISCHARGE
        assert the_plan.planned_value == pytest.approx(100.0)

    def test_charges_from_the_grid_when_cheap(self):
        the_plan = plan(
            model(), inputs([5, 40], [0, 0], imports=[0.0, 2.0]), start=0.0
        )

        assert the_plan.choose(0, 0.0) == OVERRIDE_CHARGING
        assert the_plan.planned_value == pytest.approx(-10.0 + 80.0)

    def test_charges_from_solar_surplus_instead_of_exporting_it(self):
        the_plan = plan(
            model(), inputs([30, 30], [5, 5], imports=[0.0, 2.0], exports=[2.0, 0.0]),
            start=0.0,
        )

        assert the_plan.choose(0, 0.0) in (DEFAULT_MODE, CHARGE_ONLY, OVERRIDE_CHARGING)
        assert the_plan.planned_value == pytest.approx(-10.0 + 60.0)

    def test_end_value_keeps_energy_worth_more_than_its_sale(self):
        the_plan = plan(model(), inputs([15], [5]), end_value=10.0)

        assert the_plan.choose(0, 2.0) != FORCE_DISCHARGE
        assert the_plan.planned_value == pytest.approx(0.0)

    def test_end_value_counts_the_change_from_the_start(self):
        the_plan = plan(model(), inputs([15], [20]), start=1.0, end_value=10.0)

        # Selling the 1 kWh earns 20p and loses 10p of stored value.
        assert the_plan.choose(0, 1.0) == FORCE_DISCHARGE
        assert the_plan.planned_value == pytest.approx(10.0)

    def test_cycle_cost_stops_marginal_cycling(self):
        prices = inputs([10, 10], [0, 12])
        without = plan(model(), prices, start=0.0)
        with_cost = plan(model(), prices, start=0.0, cycle_cost=3.0)

        assert without.choose(0, 0.0) == OVERRIDE_CHARGING
        assert without.planned_value == pytest.approx(4.0)
        assert with_cost.choose(0, 0.0) != OVERRIDE_CHARGING
        assert with_cost.planned_value == pytest.approx(0.0)

    def test_unknown_prices_earn_nothing(self):
        the_plan = plan(model(), inputs([np.nan], [np.nan]))

        assert the_plan.planned_value == pytest.approx(0.0)
        assert the_plan.choose(0, 2.0) == DEFAULT_MODE

    def test_ties_fall_to_the_default_mode(self):
        the_plan = plan(model(), inputs([15], [5]), end_value=5.0)

        assert the_plan.choose(0, 1.0) == DEFAULT_MODE

    def test_stored_value_is_the_best_later_use(self):
        the_plan = plan(model(), inputs([15, 15], [10, 60]), start=1.0)

        assert the_plan.stored_value(0, 1.0) == pytest.approx(60.0)

    def test_respects_the_floor(self):
        the_plan = plan(model(floor_kwh=1.5), inputs([15], [60]))

        assert the_plan.planned_value == pytest.approx(30.0)

    def test_refuses_an_oversized_table(self):
        with pytest.raises(Exception, match="soc_step_kwh"):
            plan(model(capacity_kwh=5000.0, ceiling_kwh=5000.0), inputs([1] * 2000, [1] * 2000), step=0.01)


class TestParseOptimal:
    def test_defaults(self):
        strategy = parse_strategy({"planner": "optimal"})

        assert isinstance(strategy, OptimalStrategy)
        assert strategy.min_soc is None
        assert strategy.cycle_cost_p == 0
        assert strategy.soc_step_kwh == 0.1

    def test_options_are_applied(self):
        strategy = parse_strategy(
            {
                "planner": "optimal",
                "min_soc": "20",
                "cycle_cost_p": 4,
                "soc_step_kwh": 0.25,
            }
        )

        assert strategy.min_soc == 20.0
        assert strategy.cycle_cost_p == 4.0
        assert strategy.soc_step_kwh == 0.25

    def test_timetable_options_are_rejected(self):
        with pytest.raises(StrategyError) as err:
            parse_strategy({"planner": "optimal", "charge_hours": [1]})

        message = str(err.value)
        assert "charge_hours" in message
        assert "optimal planner" in message
        assert all(option in message for option in OPTIMAL_OPTIONS)

    def test_optimal_options_are_rejected_by_the_timetable(self):
        with pytest.raises(StrategyError, match="timetable planner"):
            parse_strategy({"cycle_cost_p": 4})

    def test_timetable_is_the_default_planner(self):
        assert parse_strategy({"planner": "timetable"}).describe()["planner"] == (
            "timetable"
        )

    @pytest.mark.parametrize(
        ("raw", "message"),
        [
            ({"planner": "predbat"}, "planner must be one of"),
            ({"planner": "optimal", "min_soc": 101}, "percentage"),
            ({"planner": "optimal", "cycle_cost_p": -1}, "0 or more"),
            ({"planner": "optimal", "cycle_cost_p": "free"}, "must be a number"),
            ({"planner": "optimal", "end_value_p": 10}, "Unsupported"),
            ({"planner": "optimal", "soc_step_kwh": 0}, "0.01 to 5"),
        ],
    )
    def test_invalid_options_are_rejected(self, raw, message):
        with pytest.raises(StrategyError, match=message):
            parse_strategy(raw)


@pytest.fixture
async def london(hass):
    await hass.config.async_set_time_zone("Europe/London")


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


class TestReplayWithOptimalPlanner:
    async def test_replay_matches_the_plan(self, hass, london, monkeypatch):
        result = await run(
            hass,
            config_with_fixed_tariffs(),
            monkeypatch,
            hourly=hourly_rows([0.0, 3.0, 0.5, 2.0], [2.0, 0.0, 1.0, 0.0]),
            starting_soc=10,
            strategy=parse_strategy({"planner": "optimal", "soc_step_kwh": 0.05}),
            hourly_buckets="split",
        )

        strategy = result["strategy"]
        assert strategy["planner"] == "optimal"
        # Flat 0.30 import: using a kWh saves 0.30 * 0.9, less than the
        # 0.30 / 0.8 it would cost to refill.
        assert strategy["leftover_kwh_value_p"] == pytest.approx(0.30 * 0.9)
        change = result["ending_charge_kwh"] - result["starting_charge_kwh"]
        assert result["total_money_saved"] + change * strategy[
            "leftover_kwh_value_p"
        ] == pytest.approx(strategy["planned_total"], abs=1e-3)
        assert any("ceiling" in note for note in result["notes"])

    async def test_beats_or_matches_the_default_mode(self, hass, london, monkeypatch):
        hourly = hourly_rows([0.0, 3.0, 0.5, 2.0] * 6, [2.0, 0.0, 1.0, 0.0] * 6)
        default = await run(
            hass, config_with_fixed_tariffs(), monkeypatch, hourly=hourly,
            starting_soc=10,
        )
        optimal = await run(
            hass, config_with_fixed_tariffs(), monkeypatch, hourly=hourly,
            starting_soc=10, strategy=parse_strategy({"planner": "optimal"}),
        )

        # On the objective the planner maximises, nothing can beat it.
        value = optimal["strategy"]["leftover_kwh_value_p"]

        def objective(result):
            change = result["ending_charge_kwh"] - result["starting_charge_kwh"]
            return result["total_money_saved"] + change * value

        assert objective(optimal) >= objective(default) - 1e-3

    async def test_min_soc_is_a_hard_floor(self, hass, london, monkeypatch):
        result = await run(
            hass,
            config_with_fixed_tariffs(),
            monkeypatch,
            hourly=hourly_rows([5.0] * 4, [0.0] * 4),
            starting_soc=80,
            strategy=parse_strategy({"planner": "optimal", "min_soc": 50}),
        )

        assert result["ending_soc_percent"] == 50

    async def test_needs_a_tariff(self, hass, monkeypatch):
        with pytest.raises(ReplayError, match="needs a tariff"):
            await run(
                hass,
                base_config(),
                monkeypatch,
                hourly=hourly_rows([1.0], [0.0]),
                strategy=parse_strategy({"planner": "optimal"}),
            )

    async def test_trace_shows_the_stored_energy_value(
        self, hass, london, monkeypatch
    ):
        result = await run(
            hass,
            config_with_fixed_tariffs(),
            monkeypatch,
            hourly=hourly_rows([0.0, 3.0], [2.0, 0.0]),
            starting_soc=10,
            strategy=parse_strategy({"planner": "optimal"}),
            trace=True,
        )

        columns = result["trace_columns"].split()
        rows = [dict(zip(columns, line.split())) for line in result["trace"]]
        assert float(rows[0]["stored_kwh_value_p"]) > 0
        assert rows[-1]["stored_kwh_value_p"] != "-"

    async def test_timetable_trace_has_no_stored_value(
        self, hass, london, monkeypatch
    ):
        result = await run(
            hass,
            config_with_fixed_tariffs(),
            monkeypatch,
            hourly=hourly_rows([0.0], [0.0]),
            strategy=parse_strategy({}),
            trace=True,
        )

        columns = result["trace_columns"].split()
        (row,) = [dict(zip(columns, line.split())) for line in result["trace"]]
        assert row["stored_kwh_value_p"] == "-"


class TestLeftoverValue:
    def test_refill_cost_when_cheaper_than_using_it(self):
        value = leftover_value(
            model(charge_curve=((0.0, 0.8), (4.0, 0.9)), discharge_curve=((0.0, 0.9),)),
            inputs([28.8, np.nan, 14.13], [0, 0, 0]),
        )

        assert value == pytest.approx(14.13 / 0.9)

    def test_use_value_when_refilling_costs_more(self):
        value = leftover_value(
            model(charge_curve=((0.0, 0.8),), discharge_curve=((0.0, 0.9),)),
            inputs([30, 30], [0, 0]),
        )

        assert value == pytest.approx(30 * 0.9)

    def test_zero_without_import_prices(self):
        assert leftover_value(model(), inputs([np.nan], [5])) == 0.0


class TestEndOfPeriod:
    async def test_leftover_energy_counts_at_its_book_value(
        self, hass, london, monkeypatch
    ):
        # Store 2 kWh of surplus (giving up 0.10 export each), then use none.
        result = await run(
            hass,
            config_with_fixed_tariffs(),
            monkeypatch,
            hourly=hourly_rows([0.0], [2.0]),
            starting_soc=0,
        )

        end = result["end_of_period"]
        assert result["total_money_saved"] == pytest.approx(-0.20)
        assert end["stored_energy_change_kwh"] == pytest.approx(1.6)
        assert end["stored_energy_book_value"] == pytest.approx(0.20)
        assert end["average_cost_per_kwh"] == pytest.approx(0.20 / 1.6)
        # Unused energy neither earns nor costs anything.
        assert end["total_money_saved_with_stored_energy"] == pytest.approx(0.0)

    async def test_total_is_the_profit_on_energy_used(
        self, hass, london, monkeypatch
    ):
        # Store 2 kWh of surplus, then cover 0.72 kWh of imports at 0.30.
        result = await run(
            hass,
            config_with_fixed_tariffs(),
            monkeypatch,
            hourly=hourly_rows([0.0, 0.72], [2.0, 0.0]),
            starting_soc=0,
        )

        # 0.8 kWh of the 1.6 stored was used (0.72 delivered at 90%): it cost
        # half of the 0.20 given up, and saved 0.72 * 0.30.
        assert result["end_of_period"][
            "total_money_saved_with_stored_energy"
        ] == pytest.approx(0.72 * 0.30 - 0.10)

    async def test_starting_above_the_minimum_is_noted(
        self, hass, london, monkeypatch
    ):
        result = await run(
            hass,
            config_with_fixed_tariffs(),
            monkeypatch,
            hourly=hourly_rows([0.0], [0.0]),
            starting_soc=50,
        )

        assert any("no recorded cost" in note for note in result["notes"])

    async def test_left_out_without_a_tariff(self, hass, monkeypatch):
        result = await run(
            hass, base_config(), monkeypatch, hourly=hourly_rows([0.0], [2.0])
        )

        assert result["end_of_period"] is None


class TestHourlyBuckets:
    def test_split_halves_the_energy(self):
        buckets = split_hourly_buckets(
            [
                Bucket(START_TS, HOUR, {IMPORT_SENSOR_ID: 2.0}, {EXPORT_SENSOR_ID}),
                Bucket(START_TS + HOUR, FIVE, {IMPORT_SENSOR_ID: 0.1}),
            ]
        )

        assert [(b.start, b.seconds) for b in buckets] == [
            (START_TS, HALF),
            (START_TS + HALF, HALF),
            (START_TS + HOUR, FIVE),
        ]
        assert buckets[0].values[IMPORT_SENSOR_ID] == 1.0
        assert buckets[1].missing == {EXPORT_SENSOR_ID}
        assert buckets[2].values[IMPORT_SENSOR_ID] == 0.1

    async def test_replay_splits_hours(self, hass, london, monkeypatch):
        result = await run(
            hass,
            config_with_fixed_tariffs(),
            monkeypatch,
            hourly=hourly_rows([0.0, 3.0], [2.0, 0.0]),
            starting_soc=10,
            hourly_buckets="split",
            trace=True,
        )

        assert result["hourly_buckets"] == "split"
        assert result["buckets"] == {"5minute": 0, "hour": 2}
        times = [line.split()[0] for line in result["trace"]]
        assert times == [
            "2024-01-01_00:00",
            "2024-01-01_00:30",
            "2024-01-01_01:00",
            "2024-01-01_01:30",
        ]
        assert result["real_grid_import_kwh"] == pytest.approx(3.0)
        assert any("split into two half-hours" in note for note in result["notes"])

    async def test_unknown_choice_is_rejected(self, hass, monkeypatch):
        with pytest.raises(ReplayError, match="hourly_buckets"):
            await run(
                hass, base_config(), monkeypatch, hourly=hourly_rows([0.0], [0.0]),
                hourly_buckets="thirds",
            )

    async def test_five_minute_data_can_be_ignored(self, hass, monkeypatch):
        hourly = hourly_rows([12.0], [0.0])
        five = {
            IMPORT_SENSOR_ID: [
                {"start": START_TS + i * FIVE, "change": 1.0} for i in range(12)
            ],
            EXPORT_SENSOR_ID: [
                {"start": START_TS + i * FIVE, "change": 0.0} for i in range(12)
            ],
        }

        with_five = await run(
            hass, base_config(), monkeypatch, hourly=hourly, five=five
        )
        without = await run(
            hass, base_config(), monkeypatch, hourly=hourly, five=five,
            five_minute_data=False,
        )

        assert with_five["buckets"] == {"5minute": 12, "hour": 0}
        assert without["buckets"] == {"5minute": 0, "hour": 1}
        assert without["five_minute_data"] is False
