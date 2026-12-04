"""Fetch historical unit rates from Octopus Energy's public product API.

The prices endpoints need no API key. A tariff code looks like
``E-1R-COSY-22-12-08-A``: ``E-1R`` (single-register electricity), the product
code (``COSY-22-12-08``) and a one letter region (``A``).
"""

from __future__ import annotations

from datetime import datetime, timedelta
import logging
import re

import aiohttp

from homeassistant.core import HomeAssistant
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.util import dt as dt_util

from .const import DOMAIN

_LOGGER = logging.getLogger(__name__)

API_BASE = "https://api.octopus.energy/v1"
TARIFF_CODE_PATTERN = r"^E-1R-.+-[A-P]$"
_TARIFF_CODE_RE = re.compile(r"^E-1R-(?P<product>.+)-(?P<region>[A-P])$")

PAGE_SIZE = 1500  # the API maximum
MAX_PAGES = 100
REQUEST_TIMEOUT_SECONDS = 30
# Rates from before this many days ago never change, so they can be cached.
CACHE_AFTER_DAYS = 2

CACHE_KEY = f"{DOMAIN}_octopus_rates"

# (valid_from timestamp, valid_to timestamp, pence per kWh including VAT)
RatePeriod = tuple[float, float, float]


class OctopusError(Exception):
    """Raised when rates cannot be fetched from the Octopus API."""


def product_code(tariff_code: str) -> str:
    """Return the product code contained in a tariff code."""
    match = _TARIFF_CODE_RE.match(tariff_code)
    if match is None:
        raise OctopusError(
            f"{tariff_code!r} is not an Octopus electricity tariff code such as "
            "E-1R-COSY-22-12-08-A."
        )
    return match.group("product")


def _api_time(value: datetime) -> str:
    return dt_util.as_utc(value).strftime("%Y-%m-%dT%H:%M:%SZ")


def _timestamp(value: str) -> float:
    parsed = dt_util.parse_datetime(value)
    if parsed is None:
        raise OctopusError(f"Octopus returned an unreadable time: {value!r}")
    return dt_util.as_utc(parsed).timestamp()


async def async_fetch_unit_rates(
    hass: HomeAssistant, tariff_code: str, start: datetime, end: datetime
) -> list[RatePeriod]:
    """Return the unit rates in force between ``start`` and ``end``.

    Rates are in pence per kWh including VAT, sorted by start time. The final
    open-ended rate (no ``valid_to``) is taken to run until ``end``.
    """
    product = product_code(tariff_code)
    key = (tariff_code, _api_time(start), _api_time(end))
    cache: dict[tuple[str, str, str], list[RatePeriod]] = hass.data.setdefault(
        CACHE_KEY, {}
    )
    if key in cache:
        return cache[key]

    url: str | None = (
        f"{API_BASE}/products/{product}/electricity-tariffs/{tariff_code}"
        f"/standard-unit-rates/?period_from={key[1]}&period_to={key[2]}"
        f"&page_size={PAGE_SIZE}"
    )
    end_timestamp = dt_util.as_utc(end).timestamp()
    session = async_get_clientsession(hass)
    periods: list[RatePeriod] = []

    for _ in range(MAX_PAGES):
        if url is None:
            break
        try:
            async with session.get(
                url, timeout=aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_SECONDS)
            ) as response:
                if response.status == 404:
                    raise OctopusError(
                        f"Octopus has no rates for the tariff code {tariff_code}. "
                        "Check the product and region letter."
                    )
                if response.status != 200:
                    raise OctopusError(
                        f"Octopus returned HTTP {response.status} for {tariff_code}."
                    )
                data = await response.json()
        except (aiohttp.ClientError, TimeoutError) as err:
            raise OctopusError(
                f"Could not reach the Octopus API for {tariff_code}: {err}"
            ) from err

        for result in data.get("results", []):
            valid_from = _timestamp(result["valid_from"])
            valid_to = (
                _timestamp(result["valid_to"])
                if result.get("valid_to")
                else end_timestamp
            )
            periods.append((valid_from, valid_to, float(result["value_inc_vat"])))
        url = data.get("next")
    else:
        raise OctopusError(
            f"Octopus returned more than {MAX_PAGES} pages of rates for {tariff_code}."
        )

    if not periods:
        raise OctopusError(
            f"Octopus returned no rates for {tariff_code} in the requested period."
        )
    periods.sort()

    if end < dt_util.utcnow() - timedelta(days=CACHE_AFTER_DAYS):
        cache[key] = periods
    return periods
