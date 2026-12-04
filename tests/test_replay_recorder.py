"""Replay tests that read statistics from a real (in-memory) recorder."""
import annotationlib
from datetime import datetime, timedelta, timezone
import inspect

import pytest

from homeassistant.components.recorder.models import StatisticMeanType
from homeassistant.components.recorder.statistics import async_import_statistics
from pytest_homeassistant_custom_component.components.recorder.common import (
    async_wait_recording_done,
)

from custom_components.battery_sim_dev import SimulatedBatteryHandle
from custom_components.battery_sim_dev.replay import (
    ReplayError,
    async_fetch_statistics,
    async_replay,
)

from .common import (
    EXPORT_SENSOR_ID,
    EXPORT_TARIFF_SENSOR_ID,
    IMPORT_SENSOR_ID,
    IMPORT_TARIFF_SENSOR_ID,
    config_with_fixed_tariffs,
    config_with_tariff_sensors,
)


# The recorder fixture has to be created before ``hass``. The shared autouse
# fixtures in conftest.py request ``hass`` first, and this module never loads the
# integration through Home Assistant, so they are switched off here.
@pytest.fixture(autouse=True)
def tolerate_unresolved_annotations(monkeypatch):
    """Let ``mock.create_autospec`` cope with type-checking-only annotations.

    The test plugin autospecs recorder functions whose annotations name classes
    that Home Assistant only imports for type checking. Python 3.14 evaluates
    annotations lazily, and ``inspect.signature`` raises ``NameError`` for those
    names unless it is asked for forward references. Only this module is
    affected.
    """
    original = inspect.signature

    def signature(obj, **kwargs):
        kwargs.setdefault("annotation_format", annotationlib.Format.FORWARDREF)
        return original(obj, **kwargs)

    monkeypatch.setattr(inspect, "signature", signature)
    yield


@pytest.fixture(autouse=True)
def auto_enable_custom_integrations():
    yield


@pytest.fixture(autouse=True)
def cleanup_battery_sim():
    yield


START = datetime(2024, 1, 1, tzinfo=timezone.utc)
END = datetime(2024, 1, 1, 3, tzinfo=timezone.utc)


def import_energy_statistics(hass, statistic_id, unit, sums):
    """Import one hourly cumulative-sum row per value in ``sums``."""
    async_import_statistics(
        hass,
        {
            "mean_type": StatisticMeanType.NONE,
            "has_sum": True,
            "name": None,
            "source": "recorder",
            "statistic_id": statistic_id,
            "unit_class": "energy",
            "unit_of_measurement": unit,
        },
        [
            {"start": START + timedelta(hours=hour), "sum": total, "state": total}
            for hour, total in enumerate(sums)
        ],
    )


async def test_fetch_converts_units_and_returns_changes(recorder_mock, hass):
    # The export meter reports in Wh, the import meter in kWh.
    import_energy_statistics(hass, EXPORT_SENSOR_ID, "Wh", [0, 2000, 2000])
    import_energy_statistics(hass, IMPORT_SENSOR_ID, "kWh", [0, 0, 1.0])
    await async_wait_recording_done(hass)

    rows = await async_fetch_statistics(
        hass, [IMPORT_SENSOR_ID, EXPORT_SENSOR_ID], START, END, "hour"
    )

    assert [r["change"] for r in rows[EXPORT_SENSOR_ID]] == pytest.approx([0, 2.0, 0])
    assert [r["change"] for r in rows[IMPORT_SENSOR_ID]] == pytest.approx([0, 0, 1.0])


async def test_replay_over_recorded_statistics(recorder_mock, hass):
    import_energy_statistics(hass, EXPORT_SENSOR_ID, "Wh", [0, 2000, 2000])
    import_energy_statistics(hass, IMPORT_SENSOR_ID, "kWh", [0, 0, 1.0])
    await async_wait_recording_done(hass)
    battery = SimulatedBatteryHandle(config_with_fixed_tariffs(), hass, detached=True)

    result = await async_replay(hass, battery, START, END, starting_soc=50)

    assert result["success"] is True
    assert result["buckets"] == {"5minute": 0, "hour": 3}
    assert result["real_grid_export_kwh"] == pytest.approx(2.0)
    assert result["real_grid_import_kwh"] == pytest.approx(1.0)
    assert result["battery_energy_in_kwh"] == pytest.approx(2.0)
    assert result["battery_energy_out_kwh"] == pytest.approx(1.0)
    assert result["total_money_saved"] == pytest.approx(0.10)


async def test_replay_without_recorded_statistics(recorder_mock, hass):
    battery = SimulatedBatteryHandle(config_with_fixed_tariffs(), hass, detached=True)

    with pytest.raises(ReplayError, match="No long-term statistics"):
        await async_replay(hass, battery, START, END)


def import_price_statistics(hass, statistic_id, means):
    """Import hourly ``mean`` statistics for a price sensor."""
    async_import_statistics(
        hass,
        {
            "mean_type": StatisticMeanType.ARITHMETIC,
            "has_sum": False,
            "name": None,
            "source": "recorder",
            "statistic_id": statistic_id,
            "unit_class": None,
            "unit_of_measurement": "GBP/kWh",
        },
        [
            {
                "start": START + timedelta(hours=hour),
                "mean": mean,
                "min": mean,
                "max": mean,
            }
            for hour, mean in enumerate(means)
        ],
    )


async def test_replay_with_tariffs_from_recorded_price_sensors(recorder_mock, hass):
    import_energy_statistics(hass, EXPORT_SENSOR_ID, "Wh", [0, 2000, 2000])
    import_energy_statistics(hass, IMPORT_SENSOR_ID, "kWh", [0, 0, 1.0])
    import_price_statistics(hass, EXPORT_TARIFF_SENSOR_ID, [0.10, 0.10, 0.10])
    import_price_statistics(hass, IMPORT_TARIFF_SENSOR_ID, [0.30, 0.30, 0.60])
    await async_wait_recording_done(hass)
    battery = SimulatedBatteryHandle(config_with_tariff_sensors(), hass, detached=True)

    result = await async_replay(hass, battery, START, END, starting_soc=50)

    # 2 kWh of export forgone at 0.10, then 1 kWh of import avoided at 0.60.
    assert result["extra_money_earned_on_exports"] == pytest.approx(-0.20)
    assert result["money_saved_on_imports"] == pytest.approx(0.60)
    assert result["total_money_saved"] == pytest.approx(0.40)


async def test_replay_refuses_price_sensor_without_statistics(recorder_mock, hass):
    import_energy_statistics(hass, EXPORT_SENSOR_ID, "kWh", [0, 2.0, 2.0])
    import_energy_statistics(hass, IMPORT_SENSOR_ID, "kWh", [0, 0, 1.0])
    await async_wait_recording_done(hass)
    battery = SimulatedBatteryHandle(config_with_tariff_sensors(), hass, detached=True)

    with pytest.raises(ReplayError, match=IMPORT_TARIFF_SENSOR_ID):
        await async_replay(hass, battery, START, END)
