"""Control strategies for a replayed battery.

Two planners are available, chosen with the ``planner`` option:

* ``timetable`` (the default): fixed time and price rules, below.
* ``optimal``: the hindsight-optimal control found by ``planner.Plan``. It
  knows every price and every bucket's energy flows in advance, so its result
  is a ceiling on what any controller could have earned.

The timetable rules follow the same order as a typical "battery sim strategy"
automation, evaluated once per replay bucket:

1. If an export price threshold is set and the export price is at or above it,
   force discharge (a stand-in for a planner such as Predbat choosing to export).
2. Else, in a charge hour, force charge from the grid.
3. Else, in a discharge hour while the state of charge is above a minimum,
   force discharge.
4. Else, use the default mode.

Hours are local clock hours (0-23).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from .const import (
    CHARGE_ONLY,
    DEFAULT_MODE,
    DISCHARGE_ONLY,
    FORCE_DISCHARGE,
    OVERRIDE_CHARGING,
    PAUSE_BATTERY,
)
from .planner import BatteryModel, Plan, PlanInputs, PlannerError, efficiency

TIMETABLE = "timetable"
OPTIMAL = "optimal"
PLANNERS = (TIMETABLE, OPTIMAL)

# Cosy Octopus: cheap 04:00-07:00, 13:00-16:00 and 22:00-00:00, peak 16:00-19:00.
DEFAULT_CHARGE_HOURS = (4, 5, 6, 13, 14, 15, 22, 23)
DEFAULT_DISCHARGE_HOURS = (16, 17, 18)
DEFAULT_DISCHARGE_MIN_SOC = 30.0

# Modes allowed outside the charge and discharge hours.
DEFAULT_MODE_CHOICES = (DEFAULT_MODE, DISCHARGE_ONLY, CHARGE_ONLY, PAUSE_BATTERY)

STRATEGY_OPTIONS = (
    "charge_hours",
    "discharge_hours",
    "discharge_min_soc",
    "export_above_p",
    "default_mode",
)
OPTIMAL_OPTIONS = (
    "min_soc",
    "cycle_cost_p",
    "soc_step_kwh",
)
DEFAULT_SOC_STEP_KWH = 0.1


class StrategyError(Exception):
    """Raised when a strategy definition is not valid."""


def _hours(option: str, value: Any) -> frozenset[int]:
    if isinstance(value, (str, bytes)) or not hasattr(value, "__iter__"):
        raise StrategyError(f"{option} must be a list of hours, such as [4, 5, 6].")
    hours = set()
    for item in value:
        if isinstance(item, bool) or isinstance(item, float) and not item.is_integer():
            raise StrategyError(f"{option} must contain whole hours from 0 to 23.")
        try:
            hour = int(item)
        except (TypeError, ValueError) as err:
            raise StrategyError(
                f"{option} must contain whole hours from 0 to 23."
            ) from err
        if not 0 <= hour <= 23:
            raise StrategyError(f"{option} must contain whole hours from 0 to 23.")
        hours.add(hour)
    return frozenset(hours)


def _number(option: str, value: Any) -> float:
    if isinstance(value, bool):
        raise StrategyError(f"{option} must be a number.")
    try:
        return float(value)
    except (TypeError, ValueError) as err:
        raise StrategyError(f"{option} must be a number.") from err


@dataclass(frozen=True)
class Strategy:
    """Control rules for a replayed battery."""

    charge_hours: frozenset[int]
    discharge_hours: frozenset[int]
    discharge_min_soc: float
    export_above_p: float | None
    default_mode: str

    planner = TIMETABLE

    @property
    def needs_export_tariff(self) -> bool:
        """Whether the rules read the export price."""
        return self.export_above_p is not None

    def prepare(self, battery, inputs: PlanInputs, start_charge_kwh: float) -> None:
        """Nothing to prepare: the rules only look at the current bucket."""

    def choose(
        self, index: int, local_hour: int, battery, export_price: float | None
    ) -> str:
        """Return the mode for a replay bucket."""
        return self.mode_for(local_hour, battery.charge_percentage, export_price)

    def stored_value(self, index: int, charge_kwh: float) -> float | None:
        """The rules do not value stored energy."""
        return None

    def mode_for(
        self, local_hour: int, soc_percent: float, export_price: float | None
    ) -> str:
        """Return the battery mode to use for a bucket."""
        if (
            self.export_above_p is not None
            and export_price is not None
            and export_price >= self.export_above_p
        ):
            return FORCE_DISCHARGE
        if local_hour in self.charge_hours:
            return OVERRIDE_CHARGING
        if local_hour in self.discharge_hours and soc_percent > self.discharge_min_soc:
            return FORCE_DISCHARGE
        return self.default_mode

    def describe(self) -> dict[str, Any]:
        """Return the strategy as plain data for a response."""
        return {
            "planner": TIMETABLE,
            "charge_hours": sorted(self.charge_hours),
            "discharge_hours": sorted(self.discharge_hours),
            "discharge_min_soc": self.discharge_min_soc,
            "export_above_p": self.export_above_p,
            "default_mode": self.default_mode,
        }


class OptimalStrategy:
    """Hindsight-optimal control: the most the battery could have earned."""

    planner = OPTIMAL
    needs_export_tariff = False

    def __init__(
        self,
        min_soc: float | None,
        cycle_cost_p: float,
        soc_step_kwh: float,
    ) -> None:
        self.min_soc = min_soc
        self.cycle_cost_p = cycle_cost_p
        self.soc_step_kwh = soc_step_kwh
        self.plan: Plan | None = None
        self.leftover_value_p: float | None = None

    def prepare(self, battery, inputs: PlanInputs, start_charge_kwh: float) -> None:
        """Solve the whole replay window. CPU bound: run it in an executor."""
        if self.min_soc is not None:
            # A hard floor: the replayed battery itself will not go below it.
            battery._minimum_soc = max(float(battery._minimum_soc), self.min_soc)
        model = BatteryModel.from_battery(battery)
        # Energy left at the end needs a value, only so the plan neither dumps
        # it nor tops up for nothing in the last hours. The reported result
        # values it at its book cost instead.
        self.leftover_value_p = leftover_value(model, inputs)
        try:
            self.plan = Plan(
                model,
                inputs,
                start_charge_kwh,
                self.leftover_value_p,
                self.cycle_cost_p,
                self.soc_step_kwh,
            )
        except PlannerError as err:
            raise StrategyError(str(err)) from err

    def choose(
        self, index: int, local_hour: int, battery, export_price: float | None
    ) -> str:
        """Return the best mode for a bucket at the battery's actual charge."""
        assert self.plan is not None, "prepare() must run first"
        return self.plan.choose(index, float(battery._charge_state))

    def stored_value(self, index: int, charge_kwh: float) -> float | None:
        """Value in pence of one more stored kWh after a bucket."""
        if self.plan is None:
            return None
        return self.plan.stored_value(index, charge_kwh)

    def describe(self) -> dict[str, Any]:
        """Return the strategy as plain data for a response."""
        described: dict[str, Any] = {
            "planner": OPTIMAL,
            "min_soc": self.min_soc,
            "cycle_cost_p": self.cycle_cost_p,
            "soc_step_kwh": self.soc_step_kwh,
        }
        if self.plan is not None:
            described["leftover_kwh_value_p"] = round(self.leftover_value_p, 4)
            described["planned_total"] = round(self.plan.planned_value, 4)
        return described


def leftover_value(model: BatteryModel, inputs: PlanInputs) -> float:
    """Planning value of one stored kWh at the end of the replay.

    The lesser of what it would cost to put back (the cheapest import price
    over the charge efficiency) and what it saves when used (the average
    import price times the discharge efficiency). Stored energy is never worth
    more than either. 0 when no import price is known.
    """
    known = ~np.isnan(inputs.import_price)
    if not known.any():
        return 0.0
    prices = inputs.import_price[known]
    charge_efficiency = float(efficiency(model.charge_curve, model.max_charge_kw))
    discharge_efficiency = float(
        efficiency(model.discharge_curve, model.max_discharge_kw)
    )
    refill = float(prices.min()) / max(charge_efficiency, 0.000001)
    use = float(np.average(prices, weights=inputs.seconds[known])) * discharge_efficiency
    return max(min(refill, use), 0.0)


def _unknown_options(raw: Mapping[str, Any], supported: tuple[str, ...], planner: str):
    unknown = sorted(set(raw) - set(supported))
    if unknown:
        raise StrategyError(
            "Unsupported strategy option(s) for the "
            + planner
            + " planner: "
            + ", ".join(unknown)
            + ". Supported options: planner, "
            + ", ".join(supported)
            + "."
        )


def _parse_optimal(raw: Mapping[str, Any]) -> OptimalStrategy:
    _unknown_options(raw, OPTIMAL_OPTIONS, OPTIMAL)

    min_soc = raw.get("min_soc")
    if min_soc is not None:
        min_soc = _number("min_soc", min_soc)
        if not 0 <= min_soc <= 100:
            raise StrategyError("min_soc must be a percentage from 0 to 100.")

    cycle_cost_p = _number("cycle_cost_p", raw.get("cycle_cost_p", 0))
    if cycle_cost_p < 0:
        raise StrategyError("cycle_cost_p must be 0 or more.")

    soc_step_kwh = _number("soc_step_kwh", raw.get("soc_step_kwh", DEFAULT_SOC_STEP_KWH))
    if not 0.01 <= soc_step_kwh <= 5:
        raise StrategyError("soc_step_kwh must be from 0.01 to 5.")

    return OptimalStrategy(min_soc, cycle_cost_p, soc_step_kwh)


def parse_strategy(raw: Mapping[str, Any] | None) -> Strategy | OptimalStrategy:
    """Build a strategy from user supplied options, filling in the defaults."""
    raw = dict(raw or {})
    planner = raw.pop("planner", TIMETABLE)
    if planner not in PLANNERS:
        raise StrategyError("planner must be one of: " + ", ".join(PLANNERS) + ".")
    if planner == OPTIMAL:
        return _parse_optimal(raw)
    _unknown_options(raw, STRATEGY_OPTIONS, TIMETABLE)

    charge_hours = _hours("charge_hours", raw.get("charge_hours", DEFAULT_CHARGE_HOURS))
    discharge_hours = _hours(
        "discharge_hours", raw.get("discharge_hours", DEFAULT_DISCHARGE_HOURS)
    )

    discharge_min_soc = _number(
        "discharge_min_soc", raw.get("discharge_min_soc", DEFAULT_DISCHARGE_MIN_SOC)
    )
    if not 0 <= discharge_min_soc <= 100:
        raise StrategyError("discharge_min_soc must be a percentage from 0 to 100.")

    export_above_p = raw.get("export_above_p")
    if export_above_p is not None:
        export_above_p = _number("export_above_p", export_above_p)

    default_mode = raw.get("default_mode", DEFAULT_MODE)
    if default_mode not in DEFAULT_MODE_CHOICES:
        raise StrategyError(
            "default_mode must be one of: " + ", ".join(DEFAULT_MODE_CHOICES) + "."
        )

    return Strategy(
        charge_hours=charge_hours,
        discharge_hours=discharge_hours,
        discharge_min_soc=discharge_min_soc,
        export_above_p=export_above_p,
        default_mode=default_mode,
    )
