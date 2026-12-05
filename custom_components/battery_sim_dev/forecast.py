"""What a live controller could have known, for the forecast planner.

Two things limit a real planner such as Predbat, and both are modelled here:

* **Usage.** It does not know the house's future import, export and solar. It
  forecasts them from history: for each half-hour, the average of the same
  half-hour on the previous few days, using only data recorded before the
  moment it plans.
* **Prices.** It only knows the dynamic prices published so far. Octopus
  publishes the next day's Agile prices (a day runs 23:00 to 23:00 UK time) at
  about 16:00. Like Predbat, the planner fills the rest of its look-ahead by
  repeating the last published day. Fixed tariffs such as Cosy are known in
  full.
"""

from __future__ import annotations

import math
from datetime import timedelta

import numpy as np

from homeassistant.util import dt as dt_util

SLOT_SECONDS = 1800
DAY_SECONDS = 24 * 3600
SLOTS_PER_DAY = DAY_SECONDS // SLOT_SECONDS
# Octopus Agile days run from 23:00 to 23:00 UK time.
PRICE_DAY_END_HOUR = 23
# How many extra days back to look when a day in the history is missing.
LOOKBACK_FACTOR = 2


def _slot_shares(starts: np.ndarray, seconds: np.ndarray):
    """Split each bucket over the (at most two) half-hour slots it covers.

    Returns the first slot, its share of the bucket's seconds, and the share
    in the following slot. Buckets are 5 minutes, half an hour or an hour, and
    aligned to their length, so no bucket spans more than two slots.
    """
    first = np.floor(starts / SLOT_SECONDS).astype(np.int64)
    first_end = (first + 1) * SLOT_SECONDS
    in_first = np.minimum(starts + seconds, first_end) - starts
    in_second = seconds - in_first
    return first, in_first, in_second


class UsageHistory:
    """Recorded energy per half-hour slot, to forecast from."""

    def __init__(
        self,
        starts: np.ndarray,
        seconds: np.ndarray,
        net: np.ndarray,
        solar: np.ndarray,
        days: int,
    ) -> None:
        self.days = days
        first, in_first, in_second = _slot_shares(starts, seconds)
        self.base = int(first.min())
        size = int(first.max()) - self.base + 2
        self.net = np.zeros(size)
        self.solar = np.zeros(size)
        covered = np.zeros(size)
        rows = first - self.base
        for slots, share in ((rows, in_first), (rows + 1, in_second)):
            fraction = share / seconds
            np.add.at(self.net, slots, net * fraction)
            np.add.at(self.solar, slots, solar * fraction)
            np.add.at(covered, slots, share)
        # Only fully recorded slots are used; gaps in the history are skipped.
        self.valid = covered >= SLOT_SECONDS - 1e-6

    def _slot_forecast(self, slots: np.ndarray, now: float):
        """Average net and solar energy for each slot, from slots before now."""
        known_before = math.floor(now / SLOT_SECONDS)
        # The nearest whole number of days back that lands before now.
        first_day = np.maximum(
            1, np.ceil((slots - known_before + 1) / SLOTS_PER_DAY)
        ).astype(np.int64)
        days_back = first_day[:, None] + np.arange(self.days * LOOKBACK_FACTOR)
        rows = slots[:, None] - days_back * SLOTS_PER_DAY - self.base
        inside = (rows >= 0) & (rows < len(self.valid))
        rows = np.where(inside, rows, 0)
        usable = inside & self.valid[rows]
        usable &= np.cumsum(usable, axis=1) <= self.days
        count = np.maximum(usable.sum(axis=1), 1)
        net = (self.net[rows] * usable).sum(axis=1) / count
        solar = (self.solar[rows] * usable).sum(axis=1) / count
        return net, solar

    def forecast(self, now: float, starts: np.ndarray, seconds: np.ndarray):
        """Forecast net import (negative for export) and solar per bucket."""
        first, in_first, in_second = _slot_shares(starts, seconds)
        slots = np.concatenate([first, first + 1])
        net, solar = self._slot_forecast(slots, now)
        count = len(first)
        first_share = in_first / SLOT_SECONDS
        second_share = in_second / SLOT_SECONDS
        return (
            net[:count] * first_share + net[count:] * second_share,
            solar[:count] * first_share + solar[count:] * second_share,
        )


def prices_known_until(now: float, publish_hour: int | None) -> float:
    """Timestamp up to which prices are published, as seen at ``now``.

    Before ``publish_hour`` (local time) prices run to 23:00 today; from then
    until 23:00 they run to 23:00 tomorrow. ``None`` means every price is
    known.
    """
    if publish_hour is None:
        return math.inf
    local = dt_util.as_local(dt_util.utc_from_timestamp(now))
    day_end = local.replace(
        hour=PRICE_DAY_END_HOUR, minute=0, second=0, microsecond=0
    )
    if local >= day_end or local.hour >= publish_hour:
        day_end += timedelta(days=1)
    return day_end.timestamp()


def repeat_published(
    starts: np.ndarray,
    ends: np.ndarray,
    prices: np.ndarray,
    window: slice,
    known_until: float,
) -> np.ndarray:
    """Prices for ``window`` as seen when only those up to ``known_until`` exist.

    A price not yet published is replaced by the one a whole number of days
    earlier that was published, as Predbat does. Where there is none (before
    the replay starts, or in a gap) the price is unknown (``nan``).
    """
    seen = np.array(prices[window], dtype=float)
    window_ends = ends[window]
    unpublished = window_ends > known_until
    if not unpublished.any():
        return seen
    window_starts = starts[window][unpublished]
    days_back = np.ceil((window_ends[unpublished] - known_until) / DAY_SECONDS)
    middle = (window_starts + window_ends[unpublished]) / 2 - days_back * DAY_SECONDS
    source = np.searchsorted(starts, middle, side="right") - 1
    found = (source >= 0) & (middle < ends[np.maximum(source, 0)])
    seen[unpublished] = np.where(found, prices[np.maximum(source, 0)], np.nan)
    return seen
