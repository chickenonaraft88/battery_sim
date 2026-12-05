"""Replay historical energy statistics through a simulated battery.

Home Assistant's recorder keeps long-term statistics for energy sensors at
5-minute resolution for a short window (the short-term statistics, 10 days by
default) and at hourly resolution indefinitely. This module reads those
statistics for the configured meters and feeds them, bucket by bucket, through
a detached ``SimulatedBatteryHandle``. Nothing here touches live entities.
"""

from __future__ import annotations

import asyncio
from bisect import bisect_right
from collections.abc import Mapping
import copy
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import logging
from typing import Any

import numpy as np

from homeassistant.core import HomeAssistant
from homeassistant.helpers.recorder import get_instance
from homeassistant.util import dt as dt_util

from .const import (
    ATTR_AVERAGE_ENERGY_VALUE,
    ATTR_ENERGY_BATTERY_IN,
    ATTR_ENERGY_BATTERY_OUT,
    ATTR_ENERGY_SAVED,
    ATTR_MONEY_SAVED,
    ATTR_MONEY_SAVED_EXPORT,
    ATTR_MONEY_SAVED_IMPORT,
    BATTERY_CYCLES,
    CONF_BATTERY_CHARGE_EFFICIENCY,
    CONF_BATTERY_DISCHARGE_EFFICIENCY,
    CONF_BATTERY_MAX_CHARGE_RATE,
    CONF_BATTERY_MAX_DISCHARGE_RATE,
    CONF_BATTERY_SIZE,
    CONF_END_OF_LIFE_DEGRADATION,
    CONF_MINIMUM_USER_SELECTABLE_SOC,
    CONF_NOMINAL_INVERTER_POWER,
    CONF_RATED_BATTERY_CYCLES,
    EXPORT,
    FIXED_TARIFF,
    IMPORT,
    SENSOR_ID,
    SENSOR_TYPE,
    TARIFF_SENSOR,
    TARIFF_TYPE,
)

from .helpers import parse_efficiency_curve
from .octopus import OctopusError, RatePeriod, async_fetch_unit_rates
from .planner import PlanInputs
from .strategy import ForecastStrategy, OptimalStrategy, Strategy

_LOGGER = logging.getLogger(__name__)

HOUR_SECONDS = 3600
FIVE_MINUTE_SECONDS = 300
FIVE_MINUTE_BUCKETS_PER_HOUR = HOUR_SECONDS // FIVE_MINUTE_SECONDS
HALF_HOUR_SECONDS = 1800
# How hourly buckets are replayed: split into two half-hours (so half-hourly
# prices apply to each half) or kept whole.
HOURLY_SPLIT = "split"
HOURLY_KEEP = "keep"
HOURLY_BUCKET_CHOICES = (HOURLY_SPLIT, HOURLY_KEEP)
# Give the event loop a chance to run every this many simulated buckets.
YIELD_EVERY = 500
# Readings faster than this are treated as meter glitches (such as a counter
# reset) and dropped. 25 kW is above any single-phase domestic supply.
DEFAULT_MAX_GRID_KW = 25.0
# How many dropped readings to name in the note.
GLITCHES_LISTED = 5


class ReplayError(Exception):
    """Raised when a historical replay cannot be performed."""


# Battery characteristics that a replay may override, by the device's own option
# name. Sensors, tariffs and the update cadence always come from the device.
POSITIVE_OVERRIDES = (
    CONF_BATTERY_SIZE,
    CONF_BATTERY_MAX_CHARGE_RATE,
    CONF_BATTERY_MAX_DISCHARGE_RATE,
    CONF_RATED_BATTERY_CYCLES,
    CONF_NOMINAL_INVERTER_POWER,
)
# 0 <= value < 1
MINIMUM_SOC_OVERRIDES = (CONF_MINIMUM_USER_SELECTABLE_SOC,)
# 0 < value <= 1: the fraction of capacity left at end of life.
DEGRADATION_OVERRIDES = (CONF_END_OF_LIFE_DEGRADATION,)
# A number such as 0.95 or a power curve such as "0:0.88, 5:0.95".
EFFICIENCY_OVERRIDES = (
    CONF_BATTERY_CHARGE_EFFICIENCY,
    CONF_BATTERY_DISCHARGE_EFFICIENCY,
)
OVERRIDABLE_OPTIONS = (
    *POSITIVE_OVERRIDES,
    *MINIMUM_SOC_OVERRIDES,
    *DEGRADATION_OVERRIDES,
    *EFFICIENCY_OVERRIDES,
)


def _number(option: str, value: Any) -> float:
    if isinstance(value, bool):
        raise ReplayError(f"Override {option} must be a number.")
    try:
        return float(value)
    except (TypeError, ValueError) as err:
        raise ReplayError(f"Override {option} must be a number.") from err


def apply_overrides(
    config: Mapping[str, Any], overrides: Mapping[str, Any] | None
) -> dict[str, Any]:
    """Return a copy of a device config with validated overrides applied.

    The original config is never modified.
    """
    effective = copy.deepcopy(dict(config))
    if not overrides:
        return effective

    unknown = sorted(set(overrides) - set(OVERRIDABLE_OPTIONS))
    if unknown:
        raise ReplayError(
            "Unsupported override(s): "
            + ", ".join(unknown)
            + ". Supported options: "
            + ", ".join(OVERRIDABLE_OPTIONS)
            + "."
        )

    for option, value in overrides.items():
        if option in POSITIVE_OVERRIDES:
            number = _number(option, value)
            if number <= 0:
                raise ReplayError(f"Override {option} must be greater than 0.")
            effective[option] = number
        elif option in MINIMUM_SOC_OVERRIDES:
            number = _number(option, value)
            if not 0 <= number < 1:
                raise ReplayError(
                    f"Override {option} must be a fraction from 0 up to (not including) 1."
                )
            effective[option] = number
        elif option in DEGRADATION_OVERRIDES:
            number = _number(option, value)
            if not 0 < number <= 1:
                raise ReplayError(
                    f"Override {option} must be a fraction above 0 and up to 1."
                )
            effective[option] = number
        else:
            try:
                parse_efficiency_curve(value)
            except ValueError as err:
                raise ReplayError(f"Override {option} is not valid: {err}") from err
            effective[option] = value
    return effective


def describe_configuration(config: Mapping[str, Any]) -> dict[str, Any]:
    """Return the overridable battery options a replay ran with."""
    return {
        option: config[option] for option in OVERRIDABLE_OPTIONS if option in config
    }


@dataclass
class Bucket:
    """One interval of historical energy changes, in kWh per statistic id."""

    start: float
    seconds: int
    values: dict[str, float]
    missing: set[str] = field(default_factory=set)


def _index_rows(
    rows_by_id: dict[str, list[dict[str, Any]]],
) -> dict[float, dict[str, float | None]]:
    """Index statistic rows as ``{bucket start: {statistic id: change}}``."""
    indexed: dict[float, dict[str, float | None]] = {}
    for statistic_id, rows in rows_by_id.items():
        for row in rows:
            indexed.setdefault(float(row["start"]), {})[statistic_id] = row.get(
                "change"
            )
    return indexed


def build_buckets(
    statistic_ids: list[str],
    hourly: dict[str, list[dict[str, Any]]],
    five_minute: dict[str, list[dict[str, Any]]],
) -> list[Bucket]:
    """Merge hourly and 5-minute statistics into chronological buckets.

    For every hour, 5-minute buckets are used when every statistic has a full
    set of 12 rows for that hour. Otherwise the hourly row is used. An hour
    with no hourly row at all (typically the hour still in progress) falls back
    to whatever 5-minute rows exist. A statistic that has no value for a bucket
    contributes 0 and is recorded in ``Bucket.missing``.
    """
    hourly_index = _index_rows(hourly)
    five_index = _index_rows(five_minute)

    five_by_hour: dict[float, dict[float, dict[str, float | None]]] = {}
    for start, values in five_index.items():
        hour_start = start - (start % HOUR_SECONDS)
        five_by_hour.setdefault(hour_start, {})[start] = values

    def _make(start: float, seconds: int, values: dict[str, float | None]) -> Bucket:
        missing = {sid for sid in statistic_ids if values.get(sid) is None}
        return Bucket(
            start=start,
            seconds=seconds,
            values={sid: max(float(values.get(sid) or 0.0), 0.0) for sid in statistic_ids},
            missing=missing,
        )

    buckets: list[Bucket] = []
    for hour_start in sorted(set(hourly_index) | set(five_by_hour)):
        five_rows = five_by_hour.get(hour_start, {})
        complete = len(five_rows) == FIVE_MINUTE_BUCKETS_PER_HOUR and all(
            all(values.get(sid) is not None for sid in statistic_ids)
            for values in five_rows.values()
        )
        if complete or hour_start not in hourly_index:
            buckets.extend(
                _make(start, FIVE_MINUTE_SECONDS, five_rows[start])
                for start in sorted(five_rows)
            )
        else:
            buckets.append(_make(hour_start, HOUR_SECONDS, hourly_index[hour_start]))
    return buckets


@dataclass(frozen=True)
class Glitch:
    """A reading dropped because it was faster than the supply could carry."""

    start: float
    statistic_id: str
    kwh: float
    kw: float


def drop_glitches(buckets: list[Bucket], max_kw: float) -> list[Glitch]:
    """Zero every reading whose average power is above ``max_kw``, in place.

    A meter that resets or misreads can record thousands of kWh in one bucket.
    Left in, such a reading swamps the energy totals and any plan built on
    them. ``max_kw`` of 0 turns the check off.
    """
    glitches: list[Glitch] = []
    if max_kw <= 0:
        return glitches
    for bucket in buckets:
        hours = bucket.seconds / HOUR_SECONDS
        for statistic_id, value in bucket.values.items():
            if value > max_kw * hours:
                glitches.append(Glitch(bucket.start, statistic_id, value, value / hours))
                bucket.values[statistic_id] = 0.0
    return glitches


def split_hourly_buckets(buckets: list[Bucket]) -> list[Bucket]:
    """Split every hourly bucket into two half-hours with half the energy each.

    The recorder does not say how energy was spread within the hour, so it is
    shared equally. What this gains is that each half is priced with its own
    half-hourly rate, instead of the average of the two.
    """
    split: list[Bucket] = []
    for bucket in buckets:
        if bucket.seconds != HOUR_SECONDS:
            split.append(bucket)
            continue
        half = {sid: value / 2 for sid, value in bucket.values.items()}
        split.extend(
            Bucket(
                start=bucket.start + offset,
                seconds=HALF_HOUR_SECONDS,
                values=dict(half),
                missing=set(bucket.missing),
            )
            for offset in (0, HALF_HOUR_SECONDS)
        )
    return split


async def async_fetch_statistics(
    hass: HomeAssistant,
    statistic_ids: list[str],
    start: datetime,
    end: datetime,
    period: str,
    types: set[str] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Fetch statistics from the recorder, converting energy to kWh.

    ``types`` defaults to the per-bucket ``change`` used for energy meters.
    """
    try:
        instance = get_instance(hass)
    except KeyError as err:
        raise ReplayError(
            "The recorder is not available, so no history can be read."
        ) from err

    def _fetch() -> dict[str, list[dict[str, Any]]]:
        from homeassistant.components.recorder.statistics import (  # noqa: PLC0415
            statistics_during_period,
        )

        return statistics_during_period(
            hass,
            start,
            end,
            set(statistic_ids),
            period,
            # Keyed by unit class (not statistic id): convert every energy
            # statistic, whether the meter reports Wh, kWh or MWh, to kWh.
            {"energy": "kWh"},
            types or {"change"},
        )

    return await instance.async_add_executor_job(_fetch)


class TariffLookup:
    """Tariff for a replay bucket: a fixed value or a sensor's recorded mean."""

    def __init__(
        self,
        fixed: float | None = None,
        sensor_id: str | None = None,
        hourly: dict[float, float | None] | None = None,
        five_minute: dict[float, float | None] | None = None,
        periods: list[RatePeriod] | None = None,
        tariff_code: str | None = None,
    ) -> None:
        self.fixed = fixed
        self.sensor_id = sensor_id
        self.tariff_code = tariff_code
        self._hourly = hourly or {}
        self._five_minute = five_minute or {}
        self._starts = [period[0] for period in periods or []]
        self._ends = [period[1] for period in periods or []]
        self._rates = [period[2] for period in periods or []]

    @property
    def source(self) -> str | None:
        """Name of the sensor or tariff code the rates come from."""
        return self.sensor_id or self.tariff_code

    @property
    def configured(self) -> bool:
        """Whether this input has any tariff source at all."""
        return (
            self.fixed is not None
            or self.sensor_id is not None
            or self.tariff_code is not None
        )

    def _period_average(self, bucket: Bucket) -> float | None:
        """Time-weighted average rate over a bucket, from published rate periods."""
        bucket_start = bucket.start
        bucket_end = bucket.start + bucket.seconds
        index = max(bisect_right(self._starts, bucket_start) - 1, 0)
        weighted = covered = 0.0
        while index < len(self._starts) and self._starts[index] < bucket_end:
            overlap = min(self._ends[index], bucket_end) - max(
                self._starts[index], bucket_start
            )
            if overlap > 0:
                weighted += overlap * self._rates[index]
                covered += overlap
            index += 1
        return weighted / covered if covered else None

    def at(self, bucket: Bucket) -> float | None:
        """Return the tariff for a bucket, or ``None`` when it is unknown."""
        if self.fixed is not None:
            return self.fixed
        if self.tariff_code is not None:
            return self._period_average(bucket)
        if bucket.seconds == FIVE_MINUTE_SECONDS:
            value = self._five_minute.get(bucket.start)
            if value is not None:
                return value
        # Hourly buckets, and 5-minute buckets whose tariff only has hourly
        # statistics, use the mean for the containing hour.
        return self._hourly.get(bucket.start - (bucket.start % HOUR_SECONDS))


def _tariff_source(
    input_details: dict[str, Any] | None,
) -> tuple[float | None, str | None]:
    """Return ``(fixed value, sensor id)`` for an input's tariff configuration."""
    if input_details is None:
        return None, None
    tariff_type = input_details.get(TARIFF_TYPE)
    if tariff_type == FIXED_TARIFF:
        value = input_details.get(FIXED_TARIFF)
        return (None if value is None else float(value)), None
    if tariff_type == TARIFF_SENSOR:
        sensor_id = input_details.get(TARIFF_SENSOR)
        # Same sanity check as the live lookup in get_tariff_information.
        if isinstance(sensor_id, str) and len(sensor_id) >= 6:
            return None, sensor_id
    return None, None


def _index_means(rows: list[dict[str, Any]]) -> dict[float, float | None]:
    return {float(row["start"]): row.get("mean") for row in rows}


async def _async_build_tariff(
    hass: HomeAssistant,
    input_details: dict[str, Any] | None,
    start: datetime,
    end: datetime,
) -> TariffLookup:
    """Build the tariff lookup for one input, reading sensor history if needed."""
    fixed, sensor_id = _tariff_source(input_details)
    if sensor_id is None:
        return TariffLookup(fixed=fixed)

    hourly = await async_fetch_statistics(
        hass, [sensor_id], start, end, "hour", {"mean"}
    )
    five_minute = await async_fetch_statistics(
        hass, [sensor_id], start, end, "5minute", {"mean"}
    )
    hourly_rows = hourly.get(sensor_id, [])
    five_rows = five_minute.get(sensor_id, [])
    if not hourly_rows and not five_rows:
        raise ReplayError(
            f"No long-term statistics were found for the tariff sensor {sensor_id}. "
            "Its history can only be replayed if the sensor has a state_class "
            "(such as measurement) and recorded history for the requested period."
        )
    return TariffLookup(
        sensor_id=sensor_id,
        hourly=_index_means(hourly_rows),
        five_minute=_index_means(five_rows),
    )


async def _async_octopus_tariff(
    hass: HomeAssistant, tariff_code: str, start: datetime, end: datetime
) -> TariffLookup:
    """Build a tariff lookup from the rates Octopus published for a tariff code."""
    try:
        periods = await async_fetch_unit_rates(
            hass, tariff_code, start - timedelta(days=1), end
        )
    except OctopusError as err:
        raise ReplayError(str(err)) from err
    return TariffLookup(periods=periods, tariff_code=tariff_code)


TRACE_COLUMNS = (
    "local_time mode soc_after_percent real_import_kwh real_export_kwh "
    "battery_in_kwh battery_out_kwh import_price_p export_price_p "
    "import_money_p export_money_p stored_kwh_value_p"
)


def _trace_row(
    bucket: Bucket,
    mode: str,
    soc: float,
    real_import: float,
    real_export: float,
    battery_in: float,
    battery_out: float,
    import_price: float | None,
    export_price: float | None,
    import_money: float,
    export_money: float,
    stored_value: float | None = None,
) -> str:
    """Return one bucket as a compact line, in TRACE_COLUMNS order."""

    def number(value: float | None) -> str:
        return "-" if value is None else f"{value:.3f}".rstrip("0").rstrip(".") or "0"

    local = dt_util.as_local(dt_util.utc_from_timestamp(bucket.start))
    return " ".join(
        (
            local.strftime("%Y-%m-%d_%H:%M"),
            mode,
            number(soc),
            number(real_import),
            number(real_export),
            number(battery_in),
            number(battery_out),
            number(import_price),
            number(export_price),
            number(import_money),
            number(export_money),
            number(stored_value),
        )
    )


async def async_replay(
    hass: HomeAssistant,
    battery,
    start: datetime,
    end: datetime,
    starting_soc: float | None = None,
    import_tariff_code: str | None = None,
    export_tariff_code: str | None = None,
    strategy: Strategy | OptimalStrategy | ForecastStrategy | None = None,
    trace: bool = False,
    hourly_buckets: str = HOURLY_KEEP,
    five_minute_data: bool = True,
    max_grid_kw: float = DEFAULT_MAX_GRID_KW,
    wear_cost_p: float | None = None,
) -> dict[str, Any]:
    """Run historical statistics through ``battery`` and return the totals.

    ``battery`` must be a detached ``SimulatedBatteryHandle``; it is modified.
    ``hourly_buckets`` is ``split`` or ``keep`` (see ``split_hourly_buckets``).
    With ``five_minute_data`` off, only hourly statistics are used, which shows
    how much hourly data changes a result.
    Readings averaging more than ``max_grid_kw`` are dropped as glitches (0
    keeps everything). ``wear_cost_p`` (pence per kWh taken out of the battery)
    adds a wear cost and the totals after it; it defaults to the optimal
    planner's ``cycle_cost_p`` and is otherwise left out.
    """
    if hourly_buckets not in HOURLY_BUCKET_CHOICES:
        raise ReplayError(
            "hourly_buckets must be one of: " + ", ".join(HOURLY_BUCKET_CHOICES) + "."
        )
    start = dt_util.as_utc(start)
    end = dt_util.as_utc(end)
    if end <= start:
        raise ReplayError("The end time must be after the start time.")
    if start > dt_util.utcnow():
        raise ReplayError("The start time is in the future.")

    import_inputs = [i for i in battery._inputs if i[SENSOR_TYPE] == IMPORT]
    export_inputs = [i for i in battery._inputs if i[SENSOR_TYPE] == EXPORT]
    import_ids = [i[SENSOR_ID] for i in import_inputs]
    export_ids = [i[SENSOR_ID] for i in export_inputs]
    solar_id = battery._solar_entity_id
    statistic_ids = list(dict.fromkeys(import_ids + export_ids))
    if solar_id:
        statistic_ids.append(solar_id)

    hourly = await async_fetch_statistics(hass, statistic_ids, start, end, "hour")
    five_minute = (
        await async_fetch_statistics(hass, statistic_ids, start, end, "5minute")
        if five_minute_data
        else {}
    )

    absent = [
        statistic_id
        for statistic_id in statistic_ids
        if not hourly.get(statistic_id) and not five_minute.get(statistic_id)
    ]
    if absent:
        raise ReplayError(
            "No long-term statistics were found for: "
            + ", ".join(absent)
            + ". The sensor needs a state_class (such as total_increasing) and "
            "recorded history for the requested period."
        )

    buckets = build_buckets(statistic_ids, hourly, five_minute)
    if not buckets:
        raise ReplayError("No statistics were found in the requested period.")
    five_minute_count = sum(1 for b in buckets if b.seconds == FIVE_MINUTE_SECONDS)
    hourly_count = len(buckets) - five_minute_count
    glitches = drop_glitches(buckets, max_grid_kw)
    if hourly_buckets == HOURLY_SPLIT:
        buckets = split_hourly_buckets(buckets)

    # Starting state. The usable energy starts at the minimum SoC unless asked.
    if starting_soc is None:
        starting_soc = battery.minimum_user_selectable_soc_percentage
    starting_soc = min(max(float(starting_soc), 0.0), 100.0)
    battery._charge_state = battery._battery_size * starting_soc / 100.0
    starting_charge_state = battery._charge_state

    battery._last_import_reading_sensor_data = import_inputs[0] if import_inputs else None
    battery._last_export_reading_sensor_data = export_inputs[0] if export_inputs else None
    # A tariff code replaces whatever tariff the device itself is set up with.
    if import_tariff_code:
        import_tariffs = await _async_octopus_tariff(
            hass, import_tariff_code, start, end
        )
    else:
        import_tariffs = await _async_build_tariff(
            hass, battery._last_import_reading_sensor_data, start, end
        )
    if export_tariff_code:
        export_tariffs = await _async_octopus_tariff(
            hass, export_tariff_code, start, end
        )
    else:
        export_tariffs = await _async_build_tariff(
            hass, battery._last_export_reading_sensor_data, start, end
        )

    if (
        strategy is not None
        and strategy.needs_export_tariff
        and not export_tariffs.configured
    ):
        raise ReplayError(
            "The strategy option export_above_p needs an export tariff, either on "
            "the device or through export_tariff_code."
        )
    if (
        isinstance(strategy, (OptimalStrategy, ForecastStrategy))
        and not import_tariffs.configured
        and not export_tariffs.configured
    ):
        raise ReplayError(
            f"The {strategy.planner} planner needs a tariff to optimise, either on "
            "the device or through import_tariff_code or export_tariff_code."
        )

    flows = [
        (
            sum(bucket.values[sid] for sid in import_ids),
            sum(bucket.values[sid] for sid in export_ids),
            bucket.values[solar_id] if solar_id else 0.0,
        )
        for bucket in buckets
    ]
    prices = [(import_tariffs.at(bucket), export_tariffs.at(bucket)) for bucket in buckets]
    inputs = PlanInputs(
        seconds=np.array([bucket.seconds for bucket in buckets], dtype=float),
        imports=np.array([flow[0] for flow in flows], dtype=float),
        exports=np.array([flow[1] for flow in flows], dtype=float),
        solar=np.array([flow[2] for flow in flows], dtype=float),
        import_price=np.array(
            [np.nan if price[0] is None else price[0] for price in prices], dtype=float
        ),
        export_price=np.array(
            [np.nan if price[1] is None else price[1] for price in prices], dtype=float
        ),
        starts=np.array([bucket.start for bucket in buckets], dtype=float),
    )
    if isinstance(strategy, ForecastStrategy):
        strategy.resolve_dynamic(import_tariff_code, export_tariff_code)
    if strategy is not None:
        await hass.async_add_executor_job(
            strategy.prepare, battery, inputs, starting_charge_state
        )

    real_import = real_export = 0.0
    bucket_gaps = 0
    import_tariff_gaps = export_tariff_gaps = 0
    by_mode: dict[str, dict[str, float]] = {}
    trace_rows: list[str] = []
    by_month: dict[str, dict[str, float]] = {}

    for index, bucket in enumerate(buckets):
        import_amount, export_amount, solar_amount = flows[index]
        real_import += import_amount
        real_export += export_amount
        if bucket.missing:
            bucket_gaps += 1

        import_tariff, export_tariff = prices[index]
        if import_tariffs.configured and import_tariff is None:
            import_tariff_gaps += 1
        if export_tariffs.configured and export_tariff is None:
            export_tariff_gaps += 1

        # Each bucket is simulated on its own, so a gap in the history is
        # skipped instead of being treated as one long interval.
        if strategy is not None:
            local_hour = dt_util.as_local(
                dt_util.utc_from_timestamp(bucket.start)
            ).hour
            if getattr(strategy, "runs_in_executor", False):
                battery._battery_mode = await hass.async_add_executor_job(
                    strategy.choose, index, local_hour, battery, export_tariff
                )
            else:
                battery._battery_mode = strategy.choose(
                    index, local_hour, battery, export_tariff
                )
        mode = battery._battery_mode
        energy_in_before = battery._sensors[ATTR_ENERGY_BATTERY_IN]
        energy_out_before = battery._sensors[ATTR_ENERGY_BATTERY_OUT]
        money_import_before = battery._sensors[ATTR_MONEY_SAVED_IMPORT]
        money_export_before = battery._sensors[ATTR_MONEY_SAVED_EXPORT]
        money_before = battery._sensors[ATTR_MONEY_SAVED]

        battery._last_battery_update_time = bucket.start
        battery.update_battery(
            import_amount,
            export_amount,
            solar_amount,
            now=bucket.start + bucket.seconds,
            import_tariff=import_tariff,
            export_tariff=export_tariff,
            notify=False,
        )

        mode_totals = by_mode.setdefault(
            mode, {"buckets": 0, "energy_in_kwh": 0.0, "energy_out_kwh": 0.0}
        )
        mode_totals["buckets"] += 1
        mode_totals["energy_in_kwh"] += (
            battery._sensors[ATTR_ENERGY_BATTERY_IN] - energy_in_before
        )
        mode_totals["energy_out_kwh"] += (
            battery._sensors[ATTR_ENERGY_BATTERY_OUT] - energy_out_before
        )
        month = dt_util.as_local(dt_util.utc_from_timestamp(bucket.start)).strftime(
            "%Y-%m"
        )
        month_totals = by_month.setdefault(
            month,
            {
                "energy_in_kwh": 0.0,
                "energy_out_kwh": 0.0,
                "money_saved_on_imports": 0.0,
                "extra_money_earned_on_exports": 0.0,
                "total_money_saved": 0.0,
            },
        )
        month_totals["energy_in_kwh"] += (
            battery._sensors[ATTR_ENERGY_BATTERY_IN] - energy_in_before
        )
        month_totals["energy_out_kwh"] += (
            battery._sensors[ATTR_ENERGY_BATTERY_OUT] - energy_out_before
        )
        month_totals["money_saved_on_imports"] += (
            battery._sensors[ATTR_MONEY_SAVED_IMPORT] - money_import_before
        )
        month_totals["extra_money_earned_on_exports"] += (
            battery._sensors[ATTR_MONEY_SAVED_EXPORT] - money_export_before
        )
        month_totals["total_money_saved"] += (
            battery._sensors[ATTR_MONEY_SAVED] - money_before
        )
        if trace:
            trace_rows.append(
                _trace_row(
                    bucket,
                    mode,
                    battery.charge_percentage,
                    import_amount,
                    export_amount,
                    battery._sensors[ATTR_ENERGY_BATTERY_IN] - energy_in_before,
                    battery._sensors[ATTR_ENERGY_BATTERY_OUT] - energy_out_before,
                    import_tariff,
                    export_tariff,
                    battery._sensors[ATTR_MONEY_SAVED_IMPORT] - money_import_before,
                    battery._sensors[ATTR_MONEY_SAVED_EXPORT] - money_export_before,
                    (
                        strategy.stored_value(index, float(battery._charge_state))
                        if strategy is not None
                        else None
                    ),
                )
            )
        if index % YIELD_EVERY == YIELD_EVERY - 1:
            await asyncio.sleep(0)

    sensors = battery._sensors
    has_import_tariff = import_tariffs.configured
    has_export_tariff = export_tariffs.configured
    has_tariff = has_import_tariff or has_export_tariff
    notes: list[str] = []
    if not has_tariff:
        notes.append(
            "No tariff is configured, so money figures are not available."
        )
    for label, gaps, lookup in (
        ("import", import_tariff_gaps, import_tariffs),
        ("export", export_tariff_gaps, export_tariffs),
    ):
        if gaps:
            notes.append(
                f"The {label} tariff {lookup.source} had no value "
                f"for {gaps} bucket(s); no money was counted for those."
            )
    if import_tariffs.sensor_id or export_tariffs.sensor_id:
        notes.append(
            "Tariff sensor history is a recorded mean per period, so the money "
            "figures are approximate when the price changed within a bucket."
        )
    for label, code in (("import", import_tariff_code), ("export", export_tariff_code)):
        if code:
            notes.append(
                f"The {label} prices come from the Octopus tariff {code}, in pence "
                "per kWh including VAT, so money figures are in pence."
            )
    if isinstance(strategy, OptimalStrategy):
        notes.append(
            "The optimal planner knew every price and the actual house usage in "
            "advance, so this is a ceiling on what any controller could have "
            "earned, not what a real planner such as Predbat would have earned."
        )
        notes.append(
            "The plan uses the battery's capacity at the start; degradation during "
            "the period is still applied by the replay itself."
        )
    elif isinstance(strategy, ForecastStrategy):
        dynamic = {
            "import": "import prices",
            "export": "export prices",
            "both": "import and export prices",
        }.get(strategy.dynamic_sides)
        if strategy.publish_hour is None or dynamic is None:
            horizon = "every price in it, as if all were known in advance"
        else:
            horizon = (
                f"{dynamic} only as published by then (the next day's from "
                f"{strategy.publish_hour}:00, to 23:00), with the rest repeating "
                "the last published day"
            )
        horizon = f"a {strategy.plan_hours}-hour look-ahead with {horizon}"
        usage = (
            "the actual house usage, as if it were forecast perfectly"
            if strategy.usage == "actual"
            else "house usage forecast as the average of the same half-hour on the "
            f"previous {strategy.history_days} day(s)"
        )
        notes.append(
            f"The forecast planner re-planned every {strategy.replan_minutes} "
            f"minutes ({strategy.replans} times) using {horizon} and {usage}. "
            "The battery then ran on the actual usage."
        )
        if strategy.usage != "actual":
            notes.append(
                "Usage before the start of the period is not loaded, so the "
                "first days are forecast from fewer days, and the very first "
                "from none."
            )
    elif strategy is not None:
        notes.append(
            "Control follows the strategy's time and price rules only. A planner's "
            "own decisions (such as Predbat's status or grid events) are not "
            "available historically, so they are not replayed."
        )
    if hourly_count and hourly_buckets == HOURLY_SPLIT:
        notes.append(
            "Each hourly bucket was split into two half-hours with half the energy "
            "in each, so each half is priced with its own rate. How usage was "
            "spread within the hour is not known."
        )
    elif hourly_count and (import_tariff_code or export_tariff_code):
        notes.append(
            "Hourly buckets are priced with the average of the half-hourly rates "
            "inside them, which is approximate when usage was uneven within the hour."
        )
    if hourly_count:
        notes.append(
            f"{hourly_count} hourly bucket(s) were used. Hourly data hides "
            "short-term import/export swings, so savings are likely understated."
        )
    if glitches:
        listed = ", ".join(
            f"{dt_util.as_local(dt_util.utc_from_timestamp(g.start)).strftime('%Y-%m-%d %H:%M')} "
            f"{g.statistic_id} {g.kwh:.2f} kWh"
            for g in glitches[:GLITCHES_LISTED]
        )
        more = (
            f" and {len(glitches) - GLITCHES_LISTED} more"
            if len(glitches) > GLITCHES_LISTED
            else ""
        )
        notes.append(
            f"{len(glitches)} reading(s) averaged more than {max_grid_kw:g} kW, "
            f"which looks like a meter glitch, and were counted as 0: {listed}"
            f"{more}. Raise max_grid_kw if the supply really is that large, or "
            "set it to 0 to keep every reading."
        )
    if bucket_gaps:
        notes.append(
            f"{bucket_gaps} bucket(s) had missing data for at least one sensor "
            "and were treated as zero for that sensor."
        )

    # Energy still in the battery at the end is counted at its book value: what
    # was paid for it (or the export given up to store it). Its cost then
    # cancels out, so the total is the profit on the energy actually used, and
    # runs that end fuller or emptier are comparable.
    end_of_period = None
    if has_tariff:
        book_value = float(battery._stored_energy_value)
        end_of_period = {
            "stored_energy_change_kwh": round(
                float(battery._charge_state) - starting_charge_state, 4
            ),
            "stored_energy_book_value": round(book_value, 4),
            "average_cost_per_kwh": round(sensors[ATTR_AVERAGE_ENERGY_VALUE], 4),
            "total_money_saved_with_stored_energy": round(
                sensors[ATTR_MONEY_SAVED] + book_value, 4
            ),
        }
        if starting_charge_state > battery._minimum_user_selectable_energy() + 1e-6:
            notes.append(
                "The battery started above its minimum charge. That starting energy "
                "has no recorded cost, so whatever of it is left at the end adds "
                "nothing to total_money_saved_with_stored_energy."
            )

    if wear_cost_p is None and isinstance(
        strategy, (OptimalStrategy, ForecastStrategy)
    ):
        wear_cost_p = strategy.cycle_cost_p
    wear = None
    if wear_cost_p is not None and has_tariff:
        wear_cost = wear_cost_p * sensors[ATTR_ENERGY_BATTERY_OUT]
        wear = {
            "wear_cost_p": wear_cost_p,
            "wear_cost": round(wear_cost, 4),
            "total_money_saved_after_wear": round(
                sensors[ATTR_MONEY_SAVED] - wear_cost, 4
            ),
            "total_money_saved_with_stored_energy_after_wear": round(
                end_of_period["total_money_saved_with_stored_energy"] - wear_cost, 4
            ),
        }
        for totals in by_month.values():
            totals["total_money_saved_after_wear"] = (
                totals["total_money_saved"] - wear_cost_p * totals["energy_out_kwh"]
            )

    result = {
        "success": True,
        "battery": battery.name,
        "start": dt_util.as_local(
            dt_util.utc_from_timestamp(buckets[0].start)
        ).isoformat(),
        "end": dt_util.as_local(
            dt_util.utc_from_timestamp(buckets[-1].start + buckets[-1].seconds)
        ).isoformat(),
        "buckets": {"5minute": five_minute_count, "hour": hourly_count},
        "hourly_buckets": hourly_buckets,
        "five_minute_data": five_minute_data,
        "max_grid_kw": max_grid_kw,
        "glitches_dropped": len(glitches),
        "starting_soc_percent": round(starting_soc, 2),
        "ending_soc_percent": battery.charge_percentage,
        "starting_charge_kwh": round(starting_charge_state, 4),
        "ending_charge_kwh": round(float(battery._charge_state), 4),
        "real_grid_import_kwh": round(real_import, 4),
        "real_grid_export_kwh": round(real_export, 4),
        "energy_saved_kwh": round(sensors[ATTR_ENERGY_SAVED], 4),
        "battery_energy_in_kwh": round(sensors[ATTR_ENERGY_BATTERY_IN], 4),
        "battery_energy_out_kwh": round(sensors[ATTR_ENERGY_BATTERY_OUT], 4),
        "battery_cycles": round(sensors[BATTERY_CYCLES], 4),
        "total_money_saved": round(sensors[ATTR_MONEY_SAVED], 4) if has_tariff else None,
        "money_saved_on_imports": (
            round(sensors[ATTR_MONEY_SAVED_IMPORT], 4) if has_import_tariff else None
        ),
        "extra_money_earned_on_exports": (
            round(sensors[ATTR_MONEY_SAVED_EXPORT], 4) if has_export_tariff else None
        ),
        "end_of_period": end_of_period,
        "wear": wear,
        "strategy": strategy.describe() if strategy is not None else None,
        "by_mode": {
            mode: {
                "buckets": int(totals["buckets"]),
                "energy_in_kwh": round(totals["energy_in_kwh"], 4),
                "energy_out_kwh": round(totals["energy_out_kwh"], 4),
            }
            for mode, totals in by_mode.items()
        },
        "by_month": {
            month: {
                key: round(value, 4)
                for key, value in totals.items()
                if has_tariff or not key.startswith(("money", "extra", "total"))
            }
            for month, totals in by_month.items()
        },
        "import_tariff_code": import_tariff_code or None,
        "export_tariff_code": export_tariff_code or None,
        "notes": notes,
    }
    if trace:
        result["trace_columns"] = TRACE_COLUMNS
        result["trace"] = trace_rows
    return result
