"""Tests for fetching historical unit rates from the Octopus API."""
from datetime import datetime, timedelta, timezone
import re

import aiohttp
import pytest

from homeassistant.util import dt as dt_util

from custom_components.battery_sim_dev.octopus import (
    CACHE_KEY,
    OctopusError,
    async_fetch_unit_rates,
    product_code,
)

CODE = "E-1R-COSY-22-12-08-A"
FIRST_PAGE = re.compile(
    r"https://api\.octopus\.energy/v1/products/COSY-22-12-08/"
    r"electricity-tariffs/E-1R-COSY-22-12-08-A/standard-unit-rates/\?.*"
)
START = datetime(2024, 1, 1, tzinfo=timezone.utc)
END = datetime(2024, 1, 2, tzinfo=timezone.utc)


def rate(valid_from, valid_to, value):
    return {
        "value_exc_vat": value / 1.05,
        "value_inc_vat": value,
        "valid_from": valid_from,
        "valid_to": valid_to,
    }


def ts(text):
    return dt_util.parse_datetime(text).timestamp()


@pytest.mark.parametrize(
    ("code", "product"),
    [
        ("E-1R-COSY-22-12-08-A", "COSY-22-12-08"),
        ("E-1R-AGILE-OUTGOING-19-05-13-C", "AGILE-OUTGOING-19-05-13"),
    ],
)
def test_product_code(code, product):
    assert product_code(code) == product


@pytest.mark.parametrize("code", ["COSY-22-12-08", "E-2R-X-A", "E-1R-COSY-22-12-08-Z"])
def test_product_code_rejects_other_strings(code):
    with pytest.raises(OctopusError):
        product_code(code)


async def test_rates_are_returned_sorted(hass, aioclient_mock):
    aioclient_mock.get(
        FIRST_PAGE,
        json={
            "next": None,
            "results": [
                rate("2024-01-01T12:00:00Z", "2024-01-02T00:00:00Z", 28.82),
                rate("2024-01-01T00:00:00Z", "2024-01-01T12:00:00Z", 14.13),
            ],
        },
    )

    periods = await async_fetch_unit_rates(hass, CODE, START, END)

    assert periods == [
        (ts("2024-01-01T00:00:00Z"), ts("2024-01-01T12:00:00Z"), 14.13),
        (ts("2024-01-01T12:00:00Z"), ts("2024-01-02T00:00:00Z"), 28.82),
    ]


async def test_open_ended_rate_runs_until_the_end_of_the_range(hass, aioclient_mock):
    aioclient_mock.get(
        FIRST_PAGE,
        json={
            "next": None,
            "results": [rate("2024-01-01T00:00:00Z", None, 14.13)],
        },
    )

    ((_, valid_to, _),) = await async_fetch_unit_rates(hass, CODE, START, END)

    assert valid_to == END.timestamp()


async def test_following_pages_are_fetched(hass, aioclient_mock):
    second = "https://api.octopus.energy/v1/second-page"
    aioclient_mock.get(
        FIRST_PAGE,
        json={
            "next": second,
            "results": [rate("2024-01-01T00:00:00Z", "2024-01-01T12:00:00Z", 1.0)],
        },
    )
    aioclient_mock.get(
        second,
        json={
            "next": None,
            "results": [rate("2024-01-01T12:00:00Z", "2024-01-02T00:00:00Z", 2.0)],
        },
    )

    periods = await async_fetch_unit_rates(hass, CODE, START, END)

    assert [p[2] for p in periods] == [1.0, 2.0]
    assert aioclient_mock.call_count == 2


async def test_unknown_tariff_is_reported(hass, aioclient_mock):
    aioclient_mock.get(FIRST_PAGE, status=404)

    with pytest.raises(OctopusError, match="no rates for the tariff code"):
        await async_fetch_unit_rates(hass, CODE, START, END)


async def test_server_error_is_reported(hass, aioclient_mock):
    aioclient_mock.get(FIRST_PAGE, status=500)

    with pytest.raises(OctopusError, match="HTTP 500"):
        await async_fetch_unit_rates(hass, CODE, START, END)


async def test_network_error_is_reported(hass, aioclient_mock):
    aioclient_mock.get(FIRST_PAGE, exc=aiohttp.ClientError("connection reset"))

    with pytest.raises(OctopusError, match="Could not reach the Octopus API"):
        await async_fetch_unit_rates(hass, CODE, START, END)


async def test_empty_result_is_reported(hass, aioclient_mock):
    aioclient_mock.get(FIRST_PAGE, json={"next": None, "results": []})

    with pytest.raises(OctopusError, match="no rates"):
        await async_fetch_unit_rates(hass, CODE, START, END)


async def test_past_ranges_are_cached(hass, aioclient_mock):
    aioclient_mock.get(
        FIRST_PAGE,
        json={
            "next": None,
            "results": [rate("2024-01-01T00:00:00Z", "2024-01-02T00:00:00Z", 14.13)],
        },
    )

    first = await async_fetch_unit_rates(hass, CODE, START, END)
    second = await async_fetch_unit_rates(hass, CODE, START, END)

    assert first == second
    assert aioclient_mock.call_count == 1
    assert len(hass.data[CACHE_KEY]) == 1


async def test_recent_ranges_are_not_cached(hass, aioclient_mock):
    now = dt_util.utcnow()
    aioclient_mock.get(
        FIRST_PAGE,
        json={
            "next": None,
            "results": [rate("2024-01-01T00:00:00Z", None, 14.13)],
        },
    )

    await async_fetch_unit_rates(hass, CODE, now - timedelta(hours=6), now)
    await async_fetch_unit_rates(hass, CODE, now - timedelta(hours=6), now)

    assert aioclient_mock.call_count == 2
    assert not hass.data.get(CACHE_KEY)
