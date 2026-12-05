"""Hindsight-optimal battery control for a historical replay.

The replay knows every bucket's energy flows and prices up front, so the best
possible control can be found exactly: for each bucket, pick the battery mode
that maximises the money battery_sim reports over the whole window, plus the
value of the change in stored energy at the end.

It is solved by backward dynamic programming over a grid of charge levels. The
value of every charge level is kept for every bucket, so during the replay the
mode is chosen for the battery's actual charge, not a precomputed route. Small
differences between this model and the battery's own maths therefore never
leave the replay following a stale plan.

The energy maths mirror ``SimulatedBatteryHandle.update_battery``: the same
rate limits, solar and inverter caps, power-dependent efficiency with the same
clipping iteration, and the same money accounting per mode.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .const import (
    CHARGE_ONLY,
    DEFAULT_MODE,
    DISCHARGE_ONLY,
    FORCE_DISCHARGE,
    OVERRIDE_CHARGING,
    PAUSE_BATTERY,
)

# Modes the planner chooses between. When several are worth the same, the
# first in this order wins, so ties fall to ordinary self-consumption.
ACTIONS = (
    DEFAULT_MODE,
    DISCHARGE_ONLY,
    CHARGE_ONLY,
    PAUSE_BATTERY,
    OVERRIDE_CHARGING,
    FORCE_DISCHARGE,
)
# Money differences smaller than this (pence) count as a tie.
TIE_TOLERANCE = 1e-9
# Matches the clipping iteration in update_battery.
CLIP_ITERATIONS = 10
CLIP_TOLERANCE = 0.000001
# Refuse plans whose value table would be unreasonably large.
MAX_TABLE_CELLS = 60_000_000


class PlannerError(Exception):
    """Raised when a plan cannot be made."""


@dataclass(frozen=True)
class BatteryModel:
    """The battery characteristics the planner needs, in kWh and kW."""

    capacity_kwh: float
    floor_kwh: float
    ceiling_kwh: float
    max_charge_kw: float
    max_discharge_kw: float
    charge_curve: tuple[tuple[float, float], ...]
    discharge_curve: tuple[tuple[float, float], ...]
    has_solar: bool
    inverter_kw: float | None

    @classmethod
    def from_battery(cls, battery) -> BatteryModel:
        """Read the model from a ``SimulatedBatteryHandle`` as it stands now."""
        capacity = float(battery.current_max_capacity)
        return cls(
            capacity_kwh=capacity,
            floor_kwh=capacity * float(battery._minimum_soc) / 100,
            ceiling_kwh=capacity * float(battery._maximum_soc) / 100,
            max_charge_kw=min(
                float(battery._max_charge_rate), float(battery._charge_limit)
            ),
            max_discharge_kw=min(
                float(battery._max_discharge_rate), float(battery._discharge_limit)
            ),
            charge_curve=tuple(battery._battery_charge_efficiency_curve),
            discharge_curve=tuple(battery._battery_discharge_efficiency_curve),
            has_solar=battery._solar_entity_id is not None,
            inverter_kw=(
                None
                if battery._nominal_inverter_power is None
                else float(battery._nominal_inverter_power)
            ),
        )


@dataclass(frozen=True)
class PlanInputs:
    """Per-bucket inputs, as arrays of equal length.

    Prices are ``nan`` where no tariff value is known; such buckets earn no
    money, as in the replay.
    """

    seconds: np.ndarray
    imports: np.ndarray
    exports: np.ndarray
    solar: np.ndarray
    import_price: np.ndarray
    export_price: np.ndarray
    # Bucket start times (Unix seconds); only the forecast planner needs them.
    starts: np.ndarray | None = None


def efficiency(curve: tuple[tuple[float, float], ...], power_kw):
    """Vectorised ``interpolate_efficiency``."""
    powers = [point[0] for point in curve]
    values = [point[1] for point in curve]
    return np.interp(power_kw, powers, values, left=values[0], right=values[-1])


def _clip(requested, limit, curve, interval_hours, charging: bool):
    """Clip a requested energy to the room (charging) or energy (discharging).

    Returns the clipped external-side amount and the efficiency it ran at,
    following the iteration in update_battery.
    """
    amount = np.array(np.broadcast_to(requested, limit.shape), dtype=float)
    for _ in range(CLIP_ITERATIONS):
        current = efficiency(curve, amount / interval_hours)
        if charging:
            clipped = np.minimum(amount, limit / np.maximum(current, CLIP_TOLERANCE))
        else:
            clipped = np.minimum(amount, limit * current)
        if np.all(np.abs(clipped - amount) < CLIP_TOLERANCE):
            break
        amount = clipped
    amount = np.maximum(amount, 0.0)
    final = efficiency(curve, np.where(amount > 0, amount / interval_hours, 0.0))
    return amount, np.maximum(final, CLIP_TOLERANCE)


class Plan:
    """The value of every charge level in every bucket, and how to act on it."""

    def __init__(
        self,
        model: BatteryModel,
        inputs: PlanInputs,
        start_charge_kwh: float,
        end_value_p: float,
        cycle_cost_p: float,
        step_kwh: float,
    ) -> None:
        self.model = model
        self.inputs = inputs
        self.end_value_p = end_value_p
        self.cycle_cost_p = cycle_cost_p
        self.start_charge_kwh = start_charge_kwh
        top = max(model.capacity_kwh, start_charge_kwh)
        count = int(np.ceil(top / step_kwh)) + 1
        buckets = len(inputs.seconds)
        if count * (buckets + 1) > MAX_TABLE_CELLS:
            raise PlannerError(
                f"The plan would need {count * (buckets + 1):,} values. Use a "
                "larger soc_step_kwh or a shorter period."
            )
        self.grid = np.linspace(0.0, (count - 1) * step_kwh, count)
        self.values = np.empty((buckets + 1, count), dtype=np.float64)
        self.values[buckets] = end_value_p * (self.grid - start_charge_kwh)
        for index in range(buckets - 1, -1, -1):
            options = self._options(index, self.grid, self.values[index + 1])
            self.values[index] = options.max(axis=0)

    def _options(self, index: int, charge, next_values) -> np.ndarray:
        """Money plus future value for each action, one row per action."""
        model = self.model
        inputs = self.inputs
        seconds = float(inputs.seconds[index])
        interval_hours = max(seconds / 3600, 1 / 3600)
        hours = seconds / 3600
        imports = float(inputs.imports[index])
        exports = float(inputs.exports[index])
        import_price = float(inputs.import_price[index])
        export_price = float(inputs.export_price[index])
        import_price = 0.0 if np.isnan(import_price) else import_price
        export_price = 0.0 if np.isnan(export_price) else export_price

        max_charge = model.max_charge_kw * hours
        max_discharge = model.max_discharge_kw * hours
        if model.has_solar:
            solar = max(float(inputs.solar[index]), 0.0)
            max_charge = min(model.max_charge_kw * hours, solar)
            if model.inverter_kw is not None:
                spare_kw = max(model.inverter_kw - solar / interval_hours, 0.0)
                max_discharge = min(max_discharge, spare_kw * interval_hours)

        room = np.maximum(model.ceiling_kwh - charge, 0.0)
        available = np.maximum(charge - model.floor_kwh, 0.0)
        zero = np.zeros_like(charge)

        def charged(requested):
            return _clip(requested, room, model.charge_curve, interval_hours, True)

        def discharged(requested):
            return _clip(
                requested, available, model.discharge_curve, interval_hours, False
            )

        rows = []
        for action in ACTIONS:
            charge_in, charge_eff = zero, np.ones_like(charge)
            charge_out, discharge_eff = zero, np.ones_like(charge)
            if action == PAUSE_BATTERY:
                money = zero
            elif action == OVERRIDE_CHARGING:
                charge_in, charge_eff = charged(max_charge)
                money = (
                    -np.maximum(charge_in - exports, 0.0) * import_price
                    - np.minimum(charge_in, exports) * export_price
                )
            elif action == FORCE_DISCHARGE:
                charge_out, discharge_eff = discharged(max_discharge)
                money = (
                    np.minimum(charge_out, imports) * import_price
                    + np.maximum(charge_out - imports, 0.0) * export_price
                )
            elif action == CHARGE_ONLY:
                charge_in, charge_eff = charged(min(exports, max_charge))
                money = -charge_in * export_price
            elif action == DISCHARGE_ONLY:
                charge_out, discharge_eff = discharged(min(imports, max_discharge))
                money = charge_out * import_price
            else:
                charge_in, charge_eff = charged(min(exports, max_charge))
                charge_out, discharge_eff = discharged(min(imports, max_discharge))
                money = charge_out * import_price - charge_in * export_price
            after = np.minimum(
                charge + charge_in * charge_eff - charge_out / discharge_eff,
                model.capacity_kwh,
            )
            future = np.interp(after, self.grid, next_values)
            rows.append(money - self.cycle_cost_p * charge_out + future)
        return np.vstack(rows)

    @property
    def planned_value(self) -> float:
        """Money the plan expects, with leftover energy at its planning value."""
        return float(np.interp(self.start_charge_kwh, self.grid, self.values[0]))

    def choose(self, index: int, charge_kwh: float) -> str:
        """Return the best mode for a bucket, given the battery's actual charge."""
        options = self._options(
            index, np.array([float(charge_kwh)]), self.values[index + 1]
        )[:, 0]
        best = options.max()
        for action, value in zip(ACTIONS, options):
            if value >= best - TIE_TOLERANCE:
                return action
        return ACTIONS[0]  # pragma: no cover - options always has a maximum

    def stored_value(self, index: int, charge_kwh: float) -> float:
        """Value in pence of one more kWh stored after a bucket, at this charge."""
        step = self.grid[1] - self.grid[0]
        values = self.values[index + 1]
        low = max(float(charge_kwh) - step, self.grid[0])
        high = min(float(charge_kwh) + step, self.grid[-1])
        if high <= low:
            return 0.0
        return float(
            (np.interp(high, self.grid, values) - np.interp(low, self.grid, values))
            / (high - low)
        )
