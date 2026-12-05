"""Tests for replaying historical energy statistics through a simulated battery."""
from datetime import datetime, timezone

import pytest
import voluptuous as vol

from homeassistant.helpers import device_registry as dr

from custom_components.battery_sim_dev import SimulatedBatteryHandle
from custom_components.battery_sim_dev.const import DOMAIN
from custom_components.battery_sim_dev.const import (
    CONF_BATTERY_CHARGE_EFFICIENCY,
    CONF_BATTERY_DISCHARGE_EFFICIENCY,
    CONF_BATTERY_MAX_CHARGE_RATE,
    CONF_BATTERY_SIZE,
    CONF_END_OF_LIFE_DEGRADATION,
    CONF_MINIMUM_USER_SELECTABLE_SOC,
)
from custom_components.battery_sim_dev.octopus import OctopusError
from custom_components.battery_sim_dev.strategy import parse_strategy
from custom_components.battery_sim_dev.replay import (
    OVERRIDABLE_OPTIONS,
    Bucket,
    ReplayError,
    TariffLookup,
    apply_overrides,
    async_replay,
    build_buckets,
    drop_glitches,
)

from .common import (
    EXPORT_SENSOR_ID,
    IMPORT_SENSOR_ID,
    SOLAR_SENSOR_ID,
    EXPORT_TARIFF_SENSOR_ID,
    IMPORT_TARIFF_SENSOR_ID,
    base_config,
    config_with_fixed_tariffs,
    config_with_solar,
    config_with_tariff_sensors,
)

IDS = [IMPORT_SENSOR_ID, EXPORT_SENSOR_ID]
START = datetime(2024, 1, 1, tzinfo=timezone.utc)
START_TS = START.timestamp()
HOUR = 3600
FIVE = 300


def row(start, change):
    return {"start": start, "end": start + HOUR, "change": change}


def hourly_rows(import_changes, export_changes):
    return {
        IMPORT_SENSOR_ID: [
            row(START_TS + i * HOUR, c) for i, c in enumerate(import_changes)
        ],
        EXPORT_SENSOR_ID: [
            row(START_TS + i * HOUR, c) for i, c in enumerate(export_changes)
        ],
    }


def five_rows(hour_index, import_change, export_change):
    base = START_TS + hour_index * HOUR
    return {
        IMPORT_SENSOR_ID: [row(base + i * FIVE, import_change) for i in range(12)],
        EXPORT_SENSOR_ID: [row(base + i * FIVE, export_change) for i in range(12)],
    }


def patch_fetch(monkeypatch, hourly=None, five=None):
    """Replace the recorder lookup with fixed statistics."""

    async def fake_fetch(hass, statistic_ids, start, end, period, types=None):
        source = (hourly if period == "hour" else five) or {}
        return {sid: rows for sid, rows in source.items() if sid in statistic_ids}

    monkeypatch.setattr(
        "custom_components.battery_sim_dev.replay.async_fetch_statistics", fake_fetch
    )


class TestBuildBuckets:
    def test_hourly_only(self):
        buckets = build_buckets(IDS, hourly_rows([1.0, 0.0], [0.0, 2.0]), {})

        assert [(b.start, b.seconds) for b in buckets] == [
            (START_TS, HOUR),
            (START_TS + HOUR, HOUR),
        ]
        assert buckets[0].values == {IMPORT_SENSOR_ID: 1.0, EXPORT_SENSOR_ID: 0.0}
        assert buckets[1].values[EXPORT_SENSOR_ID] == 2.0

    def test_complete_five_minute_data_is_preferred(self):
        buckets = build_buckets(
            IDS, hourly_rows([12.0], [0.0]), five_rows(0, 1.0, 0.0)
        )

        assert len(buckets) == 12
        assert {b.seconds for b in buckets} == {FIVE}
        assert sum(b.values[IMPORT_SENSOR_ID] for b in buckets) == pytest.approx(12.0)

    def test_incomplete_five_minute_data_falls_back_to_hour(self):
        five = five_rows(0, 1.0, 0.0)
        five[EXPORT_SENSOR_ID] = five[EXPORT_SENSOR_ID][:11]  # one row missing

        buckets = build_buckets(IDS, hourly_rows([12.0], [0.0]), five)

        assert [(b.start, b.seconds) for b in buckets] == [(START_TS, HOUR)]

    def test_hour_without_hourly_row_uses_partial_five_minute_rows(self):
        five = five_rows(0, 1.0, 0.5)
        for rows in five.values():
            del rows[6:]

        buckets = build_buckets(IDS, {}, five)

        assert len(buckets) == 6
        assert {b.seconds for b in buckets} == {FIVE}

    def test_missing_values_count_as_zero_and_are_flagged(self):
        hourly = hourly_rows([1.0], [0.0])
        del hourly[EXPORT_SENSOR_ID]

        (bucket,) = build_buckets(IDS, hourly, {})

        assert bucket.values[EXPORT_SENSOR_ID] == 0.0
        assert bucket.missing == {EXPORT_SENSOR_ID}

    def test_negative_changes_are_clamped(self):
        (bucket,) = build_buckets(IDS, hourly_rows([-1.0], [0.5]), {})

        assert bucket.values[IMPORT_SENSOR_ID] == 0.0
        assert bucket.values[EXPORT_SENSOR_ID] == 0.5


async def replay(hass, config, monkeypatch, hourly=None, five=None, **kwargs):
    patch_fetch(monkeypatch, hourly, five)
    battery = SimulatedBatteryHandle(config, hass, detached=True)
    return await async_replay(
        hass,
        battery,
        kwargs.pop("start", START),
        kwargs.pop("end", datetime(2024, 1, 2, tzinfo=timezone.utc)),
        **kwargs,
    )


class TestReplay:
    async def test_charge_then_discharge_with_fixed_tariffs(self, hass, monkeypatch):
        result = await replay(
            hass,
            config_with_fixed_tariffs(),
            monkeypatch,
            hourly=hourly_rows([0.0, 1.0], [2.0, 0.0]),
            starting_soc=50,
        )

        assert result["success"] is True
        assert result["buckets"] == {"5minute": 0, "hour": 2}
        assert result["real_grid_import_kwh"] == pytest.approx(1.0)
        assert result["real_grid_export_kwh"] == pytest.approx(2.0)
        assert result["battery_energy_in_kwh"] == pytest.approx(2.0)
        assert result["battery_energy_out_kwh"] == pytest.approx(1.0)
        assert result["energy_saved_kwh"] == pytest.approx(1.0)
        # 5.0 start, +2.0 * 0.8 charge efficiency, -1.0 / 0.9 discharge efficiency.
        assert result["ending_charge_kwh"] == pytest.approx(
            5.0 + 1.6 - 1.0 / 0.9, abs=1e-3
        )
        # Import tariff 0.30 saved on 1 kWh; export tariff 0.10 forgone on 2 kWh.
        assert result["money_saved_on_imports"] == pytest.approx(0.30)
        assert result["extra_money_earned_on_exports"] == pytest.approx(-0.20)
        assert result["total_money_saved"] == pytest.approx(0.10)

    async def test_without_tariffs_money_is_unavailable(self, hass, monkeypatch):
        result = await replay(
            hass,
            base_config(),
            monkeypatch,
            hourly=hourly_rows([0.0], [2.0]),
        )

        assert result["total_money_saved"] is None
        assert any("tariff" in note for note in result["notes"])

    async def test_five_minute_buckets_are_reported(self, hass, monkeypatch):
        result = await replay(
            hass,
            base_config(),
            monkeypatch,
            hourly=hourly_rows([0.0], [1.2]),
            five=five_rows(0, 0.0, 0.1),
        )

        assert result["buckets"] == {"5minute": 12, "hour": 0}
        assert not any("hourly" in note for note in result["notes"])

    async def test_hourly_use_is_noted(self, hass, monkeypatch):
        result = await replay(
            hass, base_config(), monkeypatch, hourly=hourly_rows([0.0], [1.0])
        )

        assert any("hourly" in note for note in result["notes"])

    async def test_starting_soc_defaults_to_minimum(self, hass, monkeypatch):
        result = await replay(
            hass, base_config(), monkeypatch, hourly=hourly_rows([0.0], [0.0])
        )

        assert result["starting_soc_percent"] == pytest.approx(
            SimulatedBatteryHandle(
                base_config(), hass, detached=True
            ).minimum_user_selectable_soc_percentage
        )

    async def test_solar_statistics_are_used_for_the_charge_cap(
        self, hass, monkeypatch
    ):
        hourly = hourly_rows([0.0], [2.0])
        hourly[SOLAR_SENSOR_ID] = [row(START_TS, 0.5)]

        result = await replay(
            hass, config_with_solar(), monkeypatch, hourly=hourly, starting_soc=0
        )

        # Charging is capped by the 0.5 kWh of solar generated in the hour.
        assert result["battery_energy_in_kwh"] == pytest.approx(0.5)

    async def test_rejects_end_before_start(self, hass, monkeypatch):
        with pytest.raises(ReplayError, match="after the start"):
            await replay(
                hass,
                base_config(),
                monkeypatch,
                hourly=hourly_rows([0.0], [0.0]),
                end=START,
            )

    async def test_rejects_future_start(self, hass, monkeypatch):
        with pytest.raises(ReplayError, match="future"):
            await replay(
                hass,
                base_config(),
                monkeypatch,
                hourly=hourly_rows([0.0], [0.0]),
                start=datetime(2999, 1, 1, tzinfo=timezone.utc),
                end=datetime(2999, 1, 2, tzinfo=timezone.utc),
            )

    async def test_missing_statistics_name_the_sensor(self, hass, monkeypatch):
        hourly = hourly_rows([0.0], [1.0])
        del hourly[EXPORT_SENSOR_ID]

        with pytest.raises(ReplayError, match=EXPORT_SENSOR_ID):
            await replay(hass, base_config(), monkeypatch, hourly=hourly)

    async def test_no_statistics_at_all(self, hass, monkeypatch):
        with pytest.raises(ReplayError, match="No long-term statistics"):
            await replay(hass, base_config(), monkeypatch)


def mean_rows(start_ts, means, seconds=HOUR):
    return [
        {"start": start_ts + i * seconds, "end": start_ts + (i + 1) * seconds, "mean": m}
        for i, m in enumerate(means)
    ]


def with_tariffs(rows, import_means=None, export_means=None, seconds=HOUR):
    rows = dict(rows)
    if import_means is not None:
        rows[IMPORT_TARIFF_SENSOR_ID] = mean_rows(START_TS, import_means, seconds)
    if export_means is not None:
        rows[EXPORT_TARIFF_SENSOR_ID] = mean_rows(START_TS, export_means, seconds)
    return rows


class TestTariffSensorHistory:
    async def test_hourly_tariff_means_price_each_bucket(self, hass, monkeypatch):
        hourly = with_tariffs(
            hourly_rows([0.0, 1.0], [2.0, 0.0]),
            import_means=[0.30, 0.50],
            export_means=[0.10, 0.10],
        )

        result = await replay(
            hass, config_with_tariff_sensors(), monkeypatch, hourly=hourly, starting_soc=50
        )

        # Hour 0: 2 kWh of export forgone at 0.10. Hour 1: 1 kWh of import avoided
        # at that hour's price of 0.50, not hour 0's 0.30.
        assert result["extra_money_earned_on_exports"] == pytest.approx(-0.20)
        assert result["money_saved_on_imports"] == pytest.approx(0.50)
        assert result["total_money_saved"] == pytest.approx(0.30)
        assert any("mean per period" in note for note in result["notes"])

    async def test_five_minute_tariff_rows_are_used_for_five_minute_buckets(
        self, hass, monkeypatch
    ):
        hourly = hourly_rows([0.0], [1.2])
        five = five_rows(0, 0.0, 0.1)
        five[EXPORT_TARIFF_SENSOR_ID] = mean_rows(
            START_TS, [0.10] * 6 + [0.20] * 6, FIVE
        )
        five[IMPORT_TARIFF_SENSOR_ID] = mean_rows(START_TS, [0.30] * 12, FIVE)

        result = await replay(
            hass,
            config_with_tariff_sensors(),
            monkeypatch,
            hourly=hourly,
            five=five,
            starting_soc=0,
        )

        assert result["buckets"] == {"5minute": 12, "hour": 0}
        # 0.1 kWh charged per bucket: 6 at 0.10 and 6 at 0.20 forgone.
        assert result["extra_money_earned_on_exports"] == pytest.approx(
            -(0.1 * 0.10 * 6 + 0.1 * 0.20 * 6)
        )

    async def test_hourly_tariff_covers_five_minute_buckets(self, hass, monkeypatch):
        hourly = with_tariffs(
            hourly_rows([0.0], [1.2]), import_means=[0.30], export_means=[0.25]
        )

        result = await replay(
            hass,
            config_with_tariff_sensors(),
            monkeypatch,
            hourly=hourly,
            five=five_rows(0, 0.0, 0.1),
            starting_soc=0,
        )

        assert result["buckets"] == {"5minute": 12, "hour": 0}
        assert result["extra_money_earned_on_exports"] == pytest.approx(-1.2 * 0.25)

    async def test_tariff_sensor_without_statistics_is_refused(self, hass, monkeypatch):
        with pytest.raises(ReplayError, match=EXPORT_TARIFF_SENSOR_ID) as err:
            await replay(
                hass,
                config_with_tariff_sensors(),
                monkeypatch,
                hourly=with_tariffs(
                    hourly_rows([0.0], [1.0]), import_means=[0.30]
                ),
            )

        assert "state_class" in str(err.value)

    async def test_buckets_without_a_tariff_are_counted_and_noted(
        self, hass, monkeypatch
    ):
        # The export tariff has a value for hour 0 only, and a null for hour 1.
        hourly = with_tariffs(
            hourly_rows([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
            import_means=[0.30, 0.30, 0.30],
            export_means=[0.10, None],
        )

        result = await replay(
            hass,
            config_with_tariff_sensors(),
            monkeypatch,
            hourly=hourly,
            starting_soc=0,
            end=datetime(2024, 1, 1, 3, tzinfo=timezone.utc),
        )

        assert result["battery_energy_in_kwh"] == pytest.approx(3.0)
        # Only hour 0 is priced.
        assert result["extra_money_earned_on_exports"] == pytest.approx(-0.10)
        assert any("2 bucket(s)" in note for note in result["notes"])

    async def test_fixed_tariff_has_no_sensor_note(self, hass, monkeypatch):
        result = await replay(
            hass,
            config_with_fixed_tariffs(),
            monkeypatch,
            hourly=hourly_rows([0.0], [1.0]),
        )

        assert not any("mean per period" in note for note in result["notes"])


class TestSimulateHistoryService:
    @staticmethod
    def _device_id(hass, entry):
        device = dr.async_get(hass).async_get_device_by_identifier(
            (DOMAIN, entry.entry_id), entry.entry_id
        )
        return device.id

    async def test_returns_totals_and_leaves_live_battery_untouched(
        self, hass, setup_battery, monkeypatch
    ):
        entry, handle = await setup_battery(config_with_fixed_tariffs())
        patch_fetch(monkeypatch, hourly_rows([0.0, 1.0], [2.0, 0.0]))
        live_charge = handle._charge_state
        live_sensors = dict(handle._sensors)

        response = await hass.services.async_call(
            DOMAIN,
            "simulate_history",
            {
                "device_id": self._device_id(hass, entry),
                "start": "2024-01-01 00:00:00+00:00",
                "end": "2024-01-02 00:00:00+00:00",
                "starting_soc": 50,
            },
            blocking=True,
            return_response=True,
        )

        assert response["success"] is True
        assert response["battery"] == handle.name
        assert response["total_money_saved"] == pytest.approx(0.10)
        assert handle._charge_state == live_charge
        assert handle._sensors == live_sensors

    async def test_replay_error_is_returned_not_raised(
        self, hass, setup_battery, monkeypatch
    ):
        entry, _handle = await setup_battery()
        patch_fetch(monkeypatch)

        response = await hass.services.async_call(
            DOMAIN,
            "simulate_history",
            {
                "device_id": self._device_id(hass, entry),
                "start": "2024-01-01 00:00:00+00:00",
                "end": "2024-01-02 00:00:00+00:00",
            },
            blocking=True,
            return_response=True,
        )

        assert response["success"] is False
        assert "No long-term statistics" in response["error"]

    async def test_unknown_device(self, hass, setup_battery):
        await setup_battery()

        response = await hass.services.async_call(
            DOMAIN,
            "simulate_history",
            {
                "device_id": "no-such-device",
                "start": "2024-01-01 00:00:00+00:00",
                "end": "2024-01-02 00:00:00+00:00",
            },
            blocking=True,
            return_response=True,
        )

        assert response["success"] is False


class TestApplyOverrides:
    def test_no_overrides_returns_an_equal_copy(self):
        config = base_config()

        effective = apply_overrides(config, None)

        assert effective == config
        assert effective is not config
        assert effective["input_list"] is not config["input_list"]

    def test_overrides_are_applied_without_changing_the_original(self):
        config = base_config()
        original = base_config()

        effective = apply_overrides(
            config,
            {
                CONF_BATTERY_SIZE: "13.5",
                CONF_BATTERY_MAX_CHARGE_RATE: 3,
                CONF_BATTERY_CHARGE_EFFICIENCY: "0:0.88, 5:0.95",
                CONF_BATTERY_DISCHARGE_EFFICIENCY: 0.96,
                CONF_END_OF_LIFE_DEGRADATION: 0.7,
                CONF_MINIMUM_USER_SELECTABLE_SOC: 0.1,
            },
        )

        assert effective[CONF_BATTERY_SIZE] == 13.5
        assert effective[CONF_BATTERY_MAX_CHARGE_RATE] == 3.0
        assert effective[CONF_BATTERY_CHARGE_EFFICIENCY] == "0:0.88, 5:0.95"
        assert effective[CONF_BATTERY_DISCHARGE_EFFICIENCY] == 0.96
        assert effective[CONF_END_OF_LIFE_DEGRADATION] == 0.7
        assert effective[CONF_MINIMUM_USER_SELECTABLE_SOC] == 0.1
        assert config == original

    def test_unknown_option_lists_the_supported_ones(self):
        with pytest.raises(ReplayError) as err:
            apply_overrides(base_config(), {"import_sensor": "sensor.other"})

        message = str(err.value)
        assert "import_sensor" in message
        assert all(option in message for option in OVERRIDABLE_OPTIONS)

    @pytest.mark.parametrize(
        ("overrides", "message"),
        [
            ({CONF_BATTERY_SIZE: 0}, "greater than 0"),
            ({CONF_BATTERY_SIZE: -5}, "greater than 0"),
            ({CONF_BATTERY_SIZE: "big"}, "must be a number"),
            ({CONF_BATTERY_SIZE: True}, "must be a number"),
            ({CONF_BATTERY_SIZE: None}, "must be a number"),
            ({CONF_MINIMUM_USER_SELECTABLE_SOC: 1}, "fraction"),
            ({CONF_MINIMUM_USER_SELECTABLE_SOC: -0.1}, "fraction"),
            ({CONF_END_OF_LIFE_DEGRADATION: 0}, "fraction"),
            ({CONF_END_OF_LIFE_DEGRADATION: 1.5}, "fraction"),
            ({CONF_BATTERY_CHARGE_EFFICIENCY: 1.5}, "not valid"),
            ({CONF_BATTERY_DISCHARGE_EFFICIENCY: "high"}, "not valid"),
            ({CONF_BATTERY_DISCHARGE_EFFICIENCY: None}, "not valid"),
        ],
    )
    def test_invalid_values_are_rejected(self, overrides, message):
        with pytest.raises(ReplayError, match=message):
            apply_overrides(base_config(), overrides)


class TestSimulateHistoryOverrides:
    @staticmethod
    async def _call(hass, entry, **extra):
        device = dr.async_get(hass).async_get_device_by_identifier(
            (DOMAIN, entry.entry_id), entry.entry_id
        )
        return await hass.services.async_call(
            DOMAIN,
            "simulate_history",
            {
                "device_id": device.id,
                "start": "2024-01-01 00:00:00+00:00",
                "end": "2024-01-02 00:00:00+00:00",
                "starting_soc": 0,
                **extra,
            },
            blocking=True,
            return_response=True,
        )

    async def test_charge_rate_override_limits_what_is_stored(
        self, hass, setup_battery, monkeypatch
    ):
        entry, _handle = await setup_battery(config_with_fixed_tariffs())
        patch_fetch(monkeypatch, hourly_rows([0.0], [2.0]))

        baseline = await self._call(hass, entry)
        limited = await self._call(
            hass, entry, overrides={CONF_BATTERY_MAX_CHARGE_RATE: 1.0}
        )

        assert baseline["battery_energy_in_kwh"] == pytest.approx(2.0)
        assert limited["battery_energy_in_kwh"] == pytest.approx(1.0)
        assert baseline["overrides"] == {}
        assert limited["overrides"] == {CONF_BATTERY_MAX_CHARGE_RATE: 1.0}
        assert limited["configuration"][CONF_BATTERY_MAX_CHARGE_RATE] == 1.0

    async def test_size_and_efficiency_overrides_change_the_result(
        self, hass, setup_battery, monkeypatch
    ):
        entry, _handle = await setup_battery(config_with_fixed_tariffs())
        patch_fetch(monkeypatch, hourly_rows([0.0], [2.0]))

        result = await self._call(
            hass,
            entry,
            overrides={
                CONF_BATTERY_SIZE: 20,
                CONF_BATTERY_CHARGE_EFFICIENCY: 1.0,
            },
        )

        # With a lossless charge, all 2 kWh ends up stored.
        assert result["ending_charge_kwh"] == pytest.approx(2.0)
        assert result["configuration"][CONF_BATTERY_SIZE] == 20.0

    async def test_overrides_do_not_touch_the_device_or_live_battery(
        self, hass, setup_battery, monkeypatch
    ):
        config = config_with_fixed_tariffs()
        entry, handle = await setup_battery(config)
        patch_fetch(monkeypatch, hourly_rows([0.0], [2.0]))
        stored_config = dict(handle._config)
        live_charge = handle._charge_state
        live_size = handle._battery_size

        await self._call(hass, entry, overrides={CONF_BATTERY_SIZE: 50})

        assert handle._config == stored_config
        assert handle._battery_size == live_size
        assert handle._charge_state == live_charge
        assert dict(entry.data) == config

    async def test_invalid_override_is_returned_as_an_error(
        self, hass, setup_battery, monkeypatch
    ):
        entry, _handle = await setup_battery()
        patch_fetch(monkeypatch, hourly_rows([0.0], [2.0]))

        response = await self._call(hass, entry, overrides={CONF_BATTERY_SIZE: -1})

        assert response["success"] is False
        assert CONF_BATTERY_SIZE in response["error"]

    async def test_unsupported_override_is_returned_as_an_error(
        self, hass, setup_battery, monkeypatch
    ):
        entry, _handle = await setup_battery()
        patch_fetch(monkeypatch, hourly_rows([0.0], [2.0]))

        response = await self._call(hass, entry, overrides={"name": "other"})

        assert response["success"] is False
        assert "Unsupported" in response["error"]


IMPORT_CODE = "E-1R-COSY-22-12-08-A"
EXPORT_CODE = "E-1R-AGILE-OUTGOING-19-05-13-A"
HALF_HOUR = 1800


def periods(*rates, start=START_TS, length=HALF_HOUR):
    """Contiguous rate periods of ``length`` seconds, one per rate."""
    return [
        (start + i * length, start + (i + 1) * length, rate)
        for i, rate in enumerate(rates)
    ]


def bucket(start_offset, seconds):
    return Bucket(start=START_TS + start_offset, seconds=seconds, values={})


class TestTariffLookupPeriods:
    def test_five_minute_bucket_uses_the_half_hour_it_sits_in(self):
        lookup = TariffLookup(periods=periods(10.0, 40.0), tariff_code=IMPORT_CODE)

        assert lookup.at(bucket(0, FIVE)) == pytest.approx(10.0)
        assert lookup.at(bucket(HALF_HOUR + FIVE, FIVE)) == pytest.approx(40.0)

    def test_hourly_bucket_is_the_time_weighted_average(self):
        lookup = TariffLookup(periods=periods(10.0, 40.0), tariff_code=IMPORT_CODE)

        assert lookup.at(bucket(0, HOUR)) == pytest.approx(25.0)

    def test_unequal_period_lengths_are_weighted_by_duration(self):
        # Cheap for the first 15 minutes, then 3 times as expensive for 45.
        lookup = TariffLookup(
            periods=[
                (START_TS, START_TS + 900, 10.0),
                (START_TS + 900, START_TS + HOUR, 30.0),
            ],
            tariff_code=IMPORT_CODE,
        )

        assert lookup.at(bucket(0, HOUR)) == pytest.approx(25.0)

    def test_bucket_outside_the_published_periods_has_no_tariff(self):
        lookup = TariffLookup(periods=periods(10.0), tariff_code=IMPORT_CODE)

        assert lookup.at(bucket(2 * HOUR, HOUR)) is None

    def test_partial_coverage_averages_what_is_covered(self):
        lookup = TariffLookup(periods=periods(10.0), tariff_code=IMPORT_CODE)

        assert lookup.at(bucket(0, HOUR)) == pytest.approx(10.0)

    def test_is_configured_and_names_its_source(self):
        lookup = TariffLookup(periods=periods(10.0), tariff_code=IMPORT_CODE)

        assert lookup.configured
        assert lookup.source == IMPORT_CODE


def patch_rates(monkeypatch, by_code):
    async def fake_rates(hass, tariff_code, start, end):
        value = by_code[tariff_code]
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr(
        "custom_components.battery_sim_dev.replay.async_fetch_unit_rates", fake_rates
    )


class TestReplayWithTariffCodes:
    async def test_prices_come_from_the_tariff_codes(self, hass, monkeypatch):
        patch_rates(
            monkeypatch,
            {
                # Import: 10p in hour 0, 30p in hour 1.
                IMPORT_CODE: periods(10.0, 10.0, 30.0, 30.0),
                # Export: half-hours of 20p and 40p in hour 0, so 30p on average.
                EXPORT_CODE: periods(20.0, 40.0, 5.0, 5.0),
            },
        )

        result = await replay(
            hass,
            base_config(),
            monkeypatch,
            hourly=hourly_rows([0.0, 1.0], [2.0, 0.0]),
            starting_soc=50,
            import_tariff_code=IMPORT_CODE,
            export_tariff_code=EXPORT_CODE,
        )

        # 2 kWh of export forgone at 30p, 1 kWh of import avoided at 30p.
        assert result["extra_money_earned_on_exports"] == pytest.approx(-60.0)
        assert result["money_saved_on_imports"] == pytest.approx(30.0)
        assert result["total_money_saved"] == pytest.approx(-30.0)
        assert result["import_tariff_code"] == IMPORT_CODE
        assert result["export_tariff_code"] == EXPORT_CODE
        assert any("pence" in note for note in result["notes"])
        assert any("half-hourly rates" in note for note in result["notes"])

    async def test_codes_replace_the_devices_own_tariff(self, hass, monkeypatch):
        patch_rates(monkeypatch, {IMPORT_CODE: periods(100.0, 100.0)})

        result = await replay(
            hass,
            config_with_fixed_tariffs(),
            monkeypatch,
            hourly=hourly_rows([1.0], [0.0]),
            starting_soc=50,
            import_tariff_code=IMPORT_CODE,
        )

        # The device's fixed 0.30 import tariff is not used.
        assert result["money_saved_on_imports"] == pytest.approx(100.0)
        # The export side still uses the device's fixed tariff.
        assert result["extra_money_earned_on_exports"] == pytest.approx(0.0)

    async def test_one_code_leaves_the_other_direction_unpriced(
        self, hass, monkeypatch
    ):
        patch_rates(monkeypatch, {IMPORT_CODE: periods(10.0, 10.0)})

        result = await replay(
            hass,
            base_config(),
            monkeypatch,
            hourly=hourly_rows([1.0], [0.0]),
            starting_soc=50,
            import_tariff_code=IMPORT_CODE,
        )

        assert result["money_saved_on_imports"] == pytest.approx(10.0)
        assert result["extra_money_earned_on_exports"] is None
        assert result["export_tariff_code"] is None

    async def test_periods_that_do_not_cover_the_replay_are_counted(
        self, hass, monkeypatch
    ):
        # Rates exist for the first hour only; the second hour is unpriced.
        patch_rates(monkeypatch, {IMPORT_CODE: periods(10.0, 10.0)})

        result = await replay(
            hass,
            base_config(),
            monkeypatch,
            hourly=hourly_rows([1.0, 1.0], [0.0, 0.0]),
            starting_soc=100,
            import_tariff_code=IMPORT_CODE,
        )

        assert any("1 bucket(s)" in note for note in result["notes"])

    async def test_octopus_errors_become_replay_errors(self, hass, monkeypatch):
        patch_rates(monkeypatch, {IMPORT_CODE: OctopusError("Octopus said no")})

        with pytest.raises(ReplayError, match="Octopus said no"):
            await replay(
                hass,
                base_config(),
                monkeypatch,
                hourly=hourly_rows([1.0], [0.0]),
                import_tariff_code=IMPORT_CODE,
            )


class TestSimulateHistoryTariffCodes:
    async def test_service_passes_the_codes_through(
        self, hass, setup_battery, monkeypatch
    ):
        entry, _handle = await setup_battery()
        patch_fetch(monkeypatch, hourly_rows([1.0], [0.0]))
        patch_rates(monkeypatch, {IMPORT_CODE: periods(10.0, 10.0)})
        device = dr.async_get(hass).async_get_device_by_identifier(
            (DOMAIN, entry.entry_id), entry.entry_id
        )

        response = await hass.services.async_call(
            DOMAIN,
            "simulate_history",
            {
                "device_id": device.id,
                "start": "2024-01-01 00:00:00+00:00",
                "end": "2024-01-02 00:00:00+00:00",
                "starting_soc": 50,
                "import_tariff_code": IMPORT_CODE,
            },
            blocking=True,
            return_response=True,
        )

        assert response["success"] is True
        assert response["import_tariff_code"] == IMPORT_CODE
        assert response["money_saved_on_imports"] == pytest.approx(10.0)

    @pytest.mark.parametrize("field", ["import_tariff_code", "export_tariff_code"])
    async def test_malformed_codes_are_rejected(self, hass, setup_battery, field):
        entry, _handle = await setup_battery()
        device = dr.async_get(hass).async_get_device_by_identifier(
            (DOMAIN, entry.entry_id), entry.entry_id
        )

        with pytest.raises(vol.Invalid):
            await hass.services.async_call(
                DOMAIN,
                "simulate_history",
                {
                    "device_id": device.id,
                    "start": "2024-01-01 00:00:00+00:00",
                    "end": "2024-01-02 00:00:00+00:00",
                    field: "COSY-22-12-08",
                },
                blocking=True,
                return_response=True,
            )


@pytest.fixture
async def london(hass):
    """Use London time, which matches UTC in January."""
    await hass.config.async_set_time_zone("Europe/London")


class TestReplayWithStrategy:
    async def test_timetable_force_charges_then_discharges(
        self, hass, london, monkeypatch
    ):
        result = await replay(
            hass,
            config_with_fixed_tariffs(),
            monkeypatch,
            hourly=hourly_rows([0.0, 10.0], [0.0, 0.0]),
            starting_soc=10,
            strategy=parse_strategy(
                {
                    "charge_hours": [0],
                    "discharge_hours": [1],
                    "discharge_min_soc": 0,
                }
            ),
        )

        charge = result["by_mode"]["force_charge"]
        discharge = result["by_mode"]["force_discharge"]
        assert charge["buckets"] == 1
        assert charge["energy_in_kwh"] > 0
        assert discharge["buckets"] == 1
        assert discharge["energy_out_kwh"] > 0
        # Grid charging costs the import tariff. The hour has more import than the
        # battery can deliver, so every kWh discharged saves it.
        assert result["money_saved_on_imports"] == pytest.approx(
            (result["battery_energy_out_kwh"] - result["battery_energy_in_kwh"]) * 0.30
        )

    async def test_discharge_window_respects_the_minimum_soc(
        self, hass, london, monkeypatch
    ):
        strategy = parse_strategy(
            {
                "charge_hours": [],
                "discharge_hours": [1],
                "discharge_min_soc": 90,
                "default_mode": "pause_battery",
            }
        )

        result = await replay(
            hass,
            base_config(),
            monkeypatch,
            hourly=hourly_rows([0.0, 3.0], [0.0, 0.0]),
            starting_soc=50,
            strategy=strategy,
        )

        assert result["battery_energy_out_kwh"] == 0
        assert result["by_mode"] == {
            "pause_battery": {"buckets": 2, "energy_in_kwh": 0.0, "energy_out_kwh": 0.0}
        }

    async def test_discharge_window_runs_above_the_minimum_soc(
        self, hass, london, monkeypatch
    ):
        strategy = parse_strategy(
            {
                "charge_hours": [],
                "discharge_hours": [1],
                "discharge_min_soc": 10,
                "default_mode": "pause_battery",
            }
        )

        result = await replay(
            hass,
            base_config(),
            monkeypatch,
            hourly=hourly_rows([0.0, 3.0], [0.0, 0.0]),
            starting_soc=50,
            strategy=strategy,
        )

        assert result["battery_energy_out_kwh"] > 0
        assert result["by_mode"]["force_discharge"]["buckets"] == 1
        assert result["by_mode"]["pause_battery"]["buckets"] == 1

    async def test_discharge_only_default_does_not_charge_from_export(
        self, hass, london, monkeypatch
    ):
        strategy = parse_strategy(
            {"charge_hours": [], "discharge_hours": [], "default_mode": "discharge_only"}
        )

        result = await replay(
            hass,
            base_config(),
            monkeypatch,
            hourly=hourly_rows([0.0], [2.0]),
            starting_soc=0,
            strategy=strategy,
        )

        assert result["battery_energy_in_kwh"] == 0

    async def test_export_price_threshold_forces_discharge_to_the_grid(
        self, hass, london, monkeypatch
    ):
        # Export pays 10p in hour 0 and 50p in hour 1.
        patch_rates(monkeypatch, {EXPORT_CODE: periods(10.0, 10.0, 50.0, 50.0)})
        strategy = parse_strategy(
            {
                "charge_hours": [],
                "discharge_hours": [],
                "export_above_p": 40,
                "default_mode": "pause_battery",
            }
        )

        result = await replay(
            hass,
            base_config(),
            monkeypatch,
            hourly=hourly_rows([0.0, 0.0], [0.0, 0.0]),
            starting_soc=100,
            export_tariff_code=EXPORT_CODE,
            strategy=strategy,
        )

        assert result["by_mode"]["pause_battery"]["buckets"] == 1
        assert result["by_mode"]["force_discharge"]["buckets"] == 1
        assert result["battery_energy_out_kwh"] > 0
        # Everything discharged went to the grid at the hour-1 export price.
        assert result["extra_money_earned_on_exports"] == pytest.approx(
            result["battery_energy_out_kwh"] * 50.0
        )

    async def test_export_threshold_needs_an_export_tariff(
        self, hass, london, monkeypatch
    ):
        with pytest.raises(ReplayError, match="needs an export tariff"):
            await replay(
                hass,
                base_config(),
                monkeypatch,
                hourly=hourly_rows([0.0], [0.0]),
                strategy=parse_strategy({"export_above_p": 40}),
            )

    async def test_hours_are_local_hours(self, hass, monkeypatch):
        # 00:00 UTC is 09:00 in Tokyo.
        await hass.config.async_set_time_zone("Asia/Tokyo")
        charge_at_nine = parse_strategy({"charge_hours": [9], "discharge_hours": []})
        charge_at_zero = parse_strategy({"charge_hours": [0], "discharge_hours": []})

        nine = await replay(
            hass,
            base_config(),
            monkeypatch,
            hourly=hourly_rows([0.0], [0.0]),
            strategy=charge_at_nine,
        )
        zero = await replay(
            hass,
            base_config(),
            monkeypatch,
            hourly=hourly_rows([0.0], [0.0]),
            strategy=charge_at_zero,
        )

        assert "force_charge" in nine["by_mode"]
        assert "force_charge" not in zero["by_mode"]

    async def test_strategy_is_echoed_and_the_planner_caveat_noted(
        self, hass, london, monkeypatch
    ):
        result = await replay(
            hass,
            base_config(),
            monkeypatch,
            hourly=hourly_rows([0.0], [0.0]),
            strategy=parse_strategy({"charge_hours": [3]}),
        )

        assert result["strategy"]["charge_hours"] == [3]
        assert any("Predbat" in note for note in result["notes"])

    async def test_without_a_strategy_everything_runs_in_the_default_mode(
        self, hass, monkeypatch
    ):
        result = await replay(
            hass, base_config(), monkeypatch, hourly=hourly_rows([0.0, 0.0], [1.0, 1.0])
        )

        assert result["strategy"] is None
        assert list(result["by_mode"]) == ["default_mode"]
        assert result["by_mode"]["default_mode"]["buckets"] == 2
        assert not any("Predbat" in note for note in result["notes"])


class TestSimulateHistoryStrategy:
    @staticmethod
    def _device_id(hass, entry):
        return (
            dr.async_get(hass)
            .async_get_device_by_identifier((DOMAIN, entry.entry_id), entry.entry_id)
            .id
        )

    async def _call(self, hass, entry, **extra):
        return await hass.services.async_call(
            DOMAIN,
            "simulate_history",
            {
                "device_id": self._device_id(hass, entry),
                "start": "2024-01-01 00:00:00+00:00",
                "end": "2024-01-02 00:00:00+00:00",
                "starting_soc": 10,
                **extra,
            },
            blocking=True,
            return_response=True,
        )

    async def test_service_applies_the_strategy(
        self, hass, london, setup_battery, monkeypatch
    ):
        entry, handle = await setup_battery(config_with_fixed_tariffs())
        patch_fetch(monkeypatch, hourly_rows([0.0, 3.0], [0.0, 0.0]))
        live_mode = handle._battery_mode

        response = await self._call(
            hass,
            entry,
            strategy={
                "charge_hours": [0],
                "discharge_hours": [1],
                "discharge_min_soc": 0,
            },
        )

        assert response["success"] is True
        assert response["strategy"]["charge_hours"] == [0]
        # The service splits the hour into two half-hours by default.
        assert response["hourly_buckets"] == "split"
        assert response["by_mode"]["force_charge"]["buckets"] == 2
        # The live battery's mode is not touched by the replay.
        assert handle._battery_mode == live_mode

    async def test_service_can_keep_hourly_buckets_whole(
        self, hass, london, setup_battery, monkeypatch
    ):
        entry, _handle = await setup_battery(config_with_fixed_tariffs())
        patch_fetch(monkeypatch, hourly_rows([0.0, 3.0], [0.0, 0.0]))

        response = await self._call(
            hass,
            entry,
            strategy={"planner": "optimal"},
            hourly_buckets="keep",
            five_minute_data=False,
        )

        assert response["success"] is True
        assert response["hourly_buckets"] == "keep"
        assert response["five_minute_data"] is False
        assert response["strategy"]["planner"] == "optimal"
        assert sum(m["buckets"] for m in response["by_mode"].values()) == 2

    async def test_empty_strategy_means_the_default_timetable(
        self, hass, london, setup_battery, monkeypatch
    ):
        entry, _handle = await setup_battery()
        patch_fetch(monkeypatch, hourly_rows([0.0], [0.0]))

        response = await self._call(hass, entry, strategy={})

        assert response["strategy"]["charge_hours"] == [4, 5, 6, 13, 14, 15, 22, 23]
        assert response["strategy"]["discharge_hours"] == [16, 17, 18]

    async def test_invalid_strategy_is_returned_as_an_error(
        self, hass, setup_battery, monkeypatch
    ):
        entry, _handle = await setup_battery()
        patch_fetch(monkeypatch, hourly_rows([0.0], [0.0]))

        response = await self._call(hass, entry, strategy={"charge_hours": [25]})

        assert response["success"] is False
        assert "0 to 23" in response["error"]


class TestReplayTrace:
    async def test_trace_is_omitted_by_default(self, hass, monkeypatch):
        result = await replay(
            hass, base_config(), monkeypatch, hourly=hourly_rows([0.0], [1.0])
        )

        assert "trace" not in result

    async def test_trace_has_a_line_per_bucket(self, hass, london, monkeypatch):
        result = await replay(
            hass,
            config_with_fixed_tariffs(),
            monkeypatch,
            hourly=hourly_rows([0.0, 3.0], [2.0, 0.0]),
            starting_soc=10,
            trace=True,
        )

        columns = result["trace_columns"].split()
        assert len(result["trace"]) == 2
        rows = [dict(zip(columns, line.split())) for line in result["trace"]]
        assert rows[0]["local_time"] == "2024-01-01_00:00"
        assert rows[1]["local_time"] == "2024-01-01_01:00"
        assert rows[0]["mode"] == "default_mode"
        assert float(rows[0]["battery_in_kwh"]) > 0
        assert float(rows[0]["real_export_kwh"]) == 2.0
        assert float(rows[1]["battery_out_kwh"]) > 0
        assert float(rows[1]["import_price_p"]) == pytest.approx(0.30)

    async def test_trace_shows_the_strategy_mode_and_missing_prices(
        self, hass, london, monkeypatch
    ):
        result = await replay(
            hass,
            base_config(),
            monkeypatch,
            hourly=hourly_rows([0.0], [0.0]),
            strategy=parse_strategy({"charge_hours": [0]}),
            trace=True,
        )

        columns = result["trace_columns"].split()
        (row,) = [dict(zip(columns, line.split())) for line in result["trace"]]
        assert row["mode"] == "force_charge"
        assert row["import_price_p"] == "-"
        assert row["export_price_p"] == "-"


class TestReplayByMonth:
    async def test_totals_are_split_by_local_month(self, hass, london, monkeypatch):
        result = await replay(
            hass,
            config_with_fixed_tariffs(),
            monkeypatch,
            hourly=hourly_rows([0.0, 3.0], [2.0, 0.0]),
            starting_soc=10,
        )

        assert list(result["by_month"]) == ["2024-01"]
        month = result["by_month"]["2024-01"]
        assert month["energy_in_kwh"] == pytest.approx(result["battery_energy_in_kwh"])
        assert month["energy_out_kwh"] == pytest.approx(
            result["battery_energy_out_kwh"]
        )
        assert month["total_money_saved"] == pytest.approx(result["total_money_saved"])

    async def test_months_add_up_to_the_totals(self, hass, london, monkeypatch):
        day = 24
        result = await replay(
            hass,
            config_with_fixed_tariffs(),
            monkeypatch,
            hourly=hourly_rows([0.0] * day * 32, [1.0] * day * 32),
            end=datetime(2024, 2, 5, tzinfo=timezone.utc),
            starting_soc=10,
        )

        assert list(result["by_month"]) == ["2024-01", "2024-02"]
        assert sum(m["total_money_saved"] for m in result["by_month"].values()) == (
            pytest.approx(result["total_money_saved"], rel=1e-3)
        )

    async def test_money_is_left_out_without_a_tariff(
        self, hass, london, monkeypatch
    ):
        result = await replay(
            hass, base_config(), monkeypatch, hourly=hourly_rows([0.0], [1.0])
        )

        assert set(result["by_month"]["2024-01"]) == {"energy_in_kwh", "energy_out_kwh"}


class TestGlitches:
    def test_readings_above_the_limit_are_zeroed(self):
        buckets = build_buckets(IDS, hourly_rows([3816.0, 2.0], [0.5, 3487.0]), {})

        glitches = drop_glitches(buckets, 25.0)

        assert [(g.start, g.statistic_id, g.kwh) for g in glitches] == [
            (START_TS, IMPORT_SENSOR_ID, 3816.0),
            (START_TS + HOUR, EXPORT_SENSOR_ID, 3487.0),
        ]
        assert buckets[0].values == {IMPORT_SENSOR_ID: 0.0, EXPORT_SENSOR_ID: 0.5}
        assert buckets[1].values == {IMPORT_SENSOR_ID: 2.0, EXPORT_SENSOR_ID: 0.0}

    def test_the_limit_is_a_rate_so_short_buckets_allow_less(self):
        # 2.5 kWh in five minutes is 30 kW; 2.5 kWh in an hour is fine.
        five = build_buckets(IDS, {}, five_rows(0, 2.5, 0.0))
        hourly = build_buckets(IDS, hourly_rows([2.5], [0.0]), {})

        assert len(drop_glitches(five, 25.0)) == 12
        assert drop_glitches(hourly, 25.0) == []

    def test_zero_turns_the_check_off(self):
        buckets = build_buckets(IDS, hourly_rows([3816.0], [0.0]), {})

        assert drop_glitches(buckets, 0) == []
        assert buckets[0].values[IMPORT_SENSOR_ID] == 3816.0

    async def test_glitches_are_left_out_of_the_totals_and_noted(
        self, hass, london, monkeypatch
    ):
        result = await replay(
            hass,
            base_config(),
            monkeypatch,
            hourly=hourly_rows([1.0, 3816.0], [0.0, 0.0]),
        )

        assert result["real_grid_import_kwh"] == pytest.approx(1.0)
        assert result["glitches_dropped"] == 1
        assert result["max_grid_kw"] == 25.0
        (note,) = [n for n in result["notes"] if "glitch" in n]
        assert "2024-01-01 01:00" in note
        assert "3816.00 kWh" in note

    async def test_a_higher_limit_keeps_the_reading(self, hass, monkeypatch):
        result = await replay(
            hass,
            base_config(),
            monkeypatch,
            hourly=hourly_rows([30.0], [0.0]),
            max_grid_kw=50,
        )

        assert result["real_grid_import_kwh"] == pytest.approx(30.0)
        assert result["glitches_dropped"] == 0
        assert not any("glitch" in note for note in result["notes"])


class TestWear:
    async def test_no_wear_is_reported_by_default(self, hass, london, monkeypatch):
        result = await replay(
            hass,
            config_with_fixed_tariffs(),
            monkeypatch,
            hourly=hourly_rows([0.0, 1.0], [2.0, 0.0]),
        )

        assert result["wear"] is None
        assert "total_money_saved_after_wear" not in result["by_month"]["2024-01"]

    async def test_wear_is_charged_per_kwh_out(self, hass, london, monkeypatch):
        result = await replay(
            hass,
            config_with_fixed_tariffs(),
            monkeypatch,
            hourly=hourly_rows([0.0, 1.0], [2.0, 0.0]),
            starting_soc=50,
            wear_cost_p=0.05,
        )

        wear = result["wear"]
        out = result["battery_energy_out_kwh"]
        assert wear["wear_cost_p"] == 0.05
        assert wear["wear_cost"] == pytest.approx(0.05 * out)
        assert wear["total_money_saved_after_wear"] == pytest.approx(
            result["total_money_saved"] - 0.05 * out
        )
        assert wear["total_money_saved_with_stored_energy_after_wear"] == (
            pytest.approx(
                result["end_of_period"]["total_money_saved_with_stored_energy"]
                - 0.05 * out
            )
        )
        month = result["by_month"]["2024-01"]
        assert month["total_money_saved_after_wear"] == pytest.approx(
            wear["total_money_saved_after_wear"]
        )

    async def test_optimal_planner_cycle_cost_is_the_default(
        self, hass, monkeypatch
    ):
        result = await replay(
            hass,
            config_with_fixed_tariffs(),
            monkeypatch,
            hourly=hourly_rows([0.0, 1.0], [2.0, 0.0]),
            strategy=parse_strategy({"planner": "optimal", "cycle_cost_p": 0.02}),
        )

        assert result["wear"]["wear_cost_p"] == 0.02

    async def test_an_explicit_wear_cost_overrides_the_planner(
        self, hass, monkeypatch
    ):
        result = await replay(
            hass,
            config_with_fixed_tariffs(),
            monkeypatch,
            hourly=hourly_rows([0.0, 1.0], [2.0, 0.0]),
            strategy=parse_strategy({"planner": "optimal", "cycle_cost_p": 0.02}),
            wear_cost_p=0,
        )

        assert result["wear"]["wear_cost_p"] == 0
        assert result["wear"]["wear_cost"] == 0

    async def test_no_wear_without_a_tariff(self, hass, monkeypatch):
        result = await replay(
            hass,
            base_config(),
            monkeypatch,
            hourly=hourly_rows([0.0], [1.0]),
            wear_cost_p=4,
        )

        assert result["wear"] is None


class TestSimulateHistoryWearAndGlitches:
    _device_id = staticmethod(TestSimulateHistoryStrategy._device_id)
    _call = TestSimulateHistoryStrategy._call

    async def test_service_passes_the_options_through(
        self, hass, london, setup_battery, monkeypatch
    ):
        entry, _handle = await setup_battery(config_with_fixed_tariffs())
        patch_fetch(monkeypatch, hourly_rows([0.0, 30.0], [2.0, 0.0]))

        response = await self._call(hass, entry, max_grid_kw=20, wear_cost_p=0.04)

        assert response["success"] is True
        assert response["max_grid_kw"] == 20
        assert response["glitches_dropped"] == 1
        assert response["wear"]["wear_cost_p"] == 0.04

    async def test_service_defaults_the_glitch_limit(
        self, hass, setup_battery, monkeypatch
    ):
        entry, _handle = await setup_battery()
        patch_fetch(monkeypatch, hourly_rows([0.0], [0.0]))

        response = await self._call(hass, entry)

        assert response["max_grid_kw"] == 25.0
        assert response["wear"] is None

    async def test_negative_options_are_rejected(self, hass, setup_battery):
        entry, _handle = await setup_battery()

        for field in ("max_grid_kw", "wear_cost_p"):
            with pytest.raises(vol.Invalid):
                await self._call(hass, entry, **{field: -1})
