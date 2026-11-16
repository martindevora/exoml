"""
Known transits (TOIs, SHERLOCK candidates, published planets) used to mask their transits
and to reject events that coincide with them.

All times are BTJD (BJD - 2457000) and durations are in days.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class KnownTransit:
    """
    Ephemeris of a known transiting signal.

    Attributes
    ----------
    epoch : float
        Mid-transit time (BTJD).
    period : float
        Orbital period in days; NaN or 0 for single-transit signals.
    duration : float
        Transit duration in days.
    name : str
        Identifier, only informative.
    """
    epoch: float
    period: float
    duration: float
    name: str = ''


def nearest_epoch_offset(ts, t0, period):
    """
    Signed time difference between ``ts`` and the closest epoch ``t0 + n * period``.

    Single-transit signals have no period (NaN or 0): the offset is then ``ts - t0``.
    """
    ts = np.asarray(ts, dtype=float)
    if not np.isfinite(period) or period <= 0:
        return ts - t0
    n = np.rint((ts - t0) / period)
    return ts - (t0 + n * period)


def known_transits_mask(time, known_transits, duration_factor=1.0):
    """
    Cadences within ``duration_factor`` transit durations of any known transit (a window of
    ``2 * duration_factor`` durations around each mid-transit).
    """
    mask = np.zeros(len(time), dtype=bool)
    for transit in known_transits:
        mask |= np.abs(nearest_epoch_offset(time, transit.epoch, transit.period)) < duration_factor * transit.duration
    return mask


def close_to_known_transit(t0, known_transits, tolerance_days=0.1, duration_factor=1.0):
    """
    The first known transit closer to ``t0`` than ``max(tolerance_days, duration_factor *
    duration)``, or ``None``.

    The duration term matches :func:`known_transits_mask`, so events inside the masked
    cadences are always caught, while ``tolerance_days`` protects against ephemeris drifts.
    """
    for transit in known_transits:
        offset = nearest_epoch_offset(t0, transit.epoch, transit.period)
        if np.abs(offset) < max(tolerance_days, duration_factor * transit.duration):
            return transit
    return None


def known_transits_from_tois(tois, epoch_offset=2457000):
    """
    Converts rows of the TOI catalog (``Epoch (BJD)``, ``Period (days)``, ``Duration (hours)``
    and ``OI`` columns) to :class:`KnownTransit`.
    """
    return [KnownTransit(epoch=toi['Epoch (BJD)'] - epoch_offset, period=toi['Period (days)'],
                         duration=toi['Duration (hours)'] / 24, name=str(toi.get('OI', '')))
            for _, toi in tois.iterrows()]
