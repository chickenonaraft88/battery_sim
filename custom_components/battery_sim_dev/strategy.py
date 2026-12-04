"""Time and price based control rules for a replayed battery.

The rules follow the same order as a typical "battery sim strategy"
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

from .const import (
    CHARGE_ONLY,
    DEFAULT_MODE,
    DISCHARGE_ONLY,
    FORCE_DISCHARGE,
    OVERRIDE_CHARGING,
    PAUSE_BATTERY,
)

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
            "charge_hours": sorted(self.charge_hours),
            "discharge_hours": sorted(self.discharge_hours),
            "discharge_min_soc": self.discharge_min_soc,
            "export_above_p": self.export_above_p,
            "default_mode": self.default_mode,
        }


def parse_strategy(raw: Mapping[str, Any] | None) -> Strategy:
    """Build a strategy from user supplied options, filling in the defaults."""
    raw = dict(raw or {})
    unknown = sorted(set(raw) - set(STRATEGY_OPTIONS))
    if unknown:
        raise StrategyError(
            "Unsupported strategy option(s): "
            + ", ".join(unknown)
            + ". Supported options: "
            + ", ".join(STRATEGY_OPTIONS)
            + "."
        )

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
