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
    epoch_err, period_err : float
        1-sigma ephemeris uncertainties in days (0 when unknown). Catalog ephemerides
        propagated over many cycles can drift by more than a transit duration.
    depth : float, optional
        Relative transit depth (NaN when unknown), to compare events at phase 0.5 with it.
    tolerance_days : float, optional
        Minimum tolerance of :func:`close_to_known_transit` for this signal, overriding the
        global one: 0 for published planets with reliable ephemerides, so an event is the
        same transit only when the two transits overlap or it lies within the propagated
        ephemeris uncertainty.
    """
    epoch: float
    period: float
    duration: float
    name: str = ''
    epoch_err: float = 0.0
    period_err: float = 0.0
    tolerance_days: float = None
    depth: float = np.nan

    def time_uncertainty(self, ts):
        """1-sigma uncertainty of the predicted mid-transit closest to ``ts``."""
        epoch_err = np.nan_to_num(self.epoch_err)
        if not np.isfinite(self.period) or self.period <= 0:
            return epoch_err
        cycles = np.rint((np.asarray(ts, dtype=float) - self.epoch) / self.period)
        return np.hypot(epoch_err, cycles * np.nan_to_num(self.period_err))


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


def close_to_known_transit(t0, known_transits, tolerance_days=0.1, duration_factor=1.0, n_sigma=3.0):
    """
    The first known transit closer to ``t0`` than ``max(tolerance_days, duration_factor *
    duration, n_sigma * ephemeris uncertainty)``, or ``None``.

    The duration term matches :func:`known_transits_mask`, so events inside the masked
    cadences are always caught, while ``tolerance_days`` and the propagated ephemeris
    uncertainty protect against ephemeris drifts.
    """
    for transit in known_transits:
        offset = nearest_epoch_offset(t0, transit.epoch, transit.period)
        minimum = tolerance_days if transit.tolerance_days is None else transit.tolerance_days
        tolerance = max(minimum, duration_factor * transit.duration, n_sigma * transit.time_uncertainty(t0))
        if np.abs(offset) < tolerance:
            return transit
    return None


def near_known_transit(t0, known_transits, tolerance_days=0.1):
    """
    The first known transit whose mid-time is closer to ``t0`` than ``tolerance_days``, or
    ``None``: for events kept because the signal has its own (smaller) tolerance, a warning
    that they lie next to a known transit.
    """
    for transit in known_transits:
        if np.abs(nearest_epoch_offset(t0, transit.epoch, transit.period)) < tolerance_days:
            return transit
    return None


def near_secondary_eclipse(t0, known_transits, tolerance_days=0.1, duration_factor=1.0, n_sigma=3.0):
    """
    The first periodic known transit whose phase 0.5 (a circular-orbit secondary eclipse) is
    closer to ``t0`` than the :func:`close_to_known_transit` tolerance, or ``None``.
    """
    for transit in known_transits:
        if not np.isfinite(transit.period) or transit.period <= 0:
            continue
        offset = nearest_epoch_offset(t0, transit.epoch + transit.period / 2, transit.period)
        minimum = tolerance_days if transit.tolerance_days is None else transit.tolerance_days
        tolerance = max(minimum, duration_factor * transit.duration, n_sigma * transit.time_uncertainty(t0))
        if np.abs(offset) < tolerance:
            return transit
    return None


def known_transits_from_tois(tois, epoch_offset=2457000):
    """
    Converts rows of the TOI catalog (``Epoch (BJD)``, ``Period (days)``, ``Duration (hours)``
    and ``OI`` columns, plus the optional ``Epoch (BJD) err`` and ``Period (days) err``) to
    :class:`KnownTransit`.
    """
    return [KnownTransit(epoch=toi['Epoch (BJD)'] - epoch_offset, period=toi['Period (days)'],
                         duration=toi['Duration (hours)'] / 24, name=str(toi.get('OI', '')),
                         epoch_err=float(np.nan_to_num(toi.get('Epoch (BJD) err', 0.0))),
                         period_err=float(np.nan_to_num(toi.get('Period (days) err', 0.0))),
                         depth=float(toi.get('Depth (ppm)', np.nan)) / 1e6)
            for _, toi in tois.iterrows()]


def known_transits_from_archive(planets, epoch_offset=2457000):
    """
    Converts rows of the NASA Exoplanet Archive planetary systems tables (``pl_name``,
    ``pl_tranmid``, ``pl_orbper``, ``pl_trandur`` in hours, and the optional ``pl_trandep`` in per
    cent, ``pl_tranmiderr1``,
    ``pl_tranmiderr2``, ``pl_orbpererr1`` and ``pl_orbpererr2``) to :class:`KnownTransit` with
    ``tolerance_days = 0``. Planets without a transit midtime or duration (e.g. planets found
    by radial velocities that do not transit) are skipped.
    """
    def error(row, *keys):
        values = [abs(float(row.get(key, np.nan))) for key in keys]
        values = [value for value in values if np.isfinite(value)]
        return max(values) if values else 0.0
    transits = []
    for _, planet in planets.iterrows():
        if not (np.isfinite(planet.get('pl_tranmid', np.nan)) and np.isfinite(planet.get('pl_trandur', np.nan))):
            continue
        transits.append(KnownTransit(epoch=planet['pl_tranmid'] - epoch_offset, period=planet['pl_orbper'],
                                     duration=planet['pl_trandur'] / 24, name=str(planet.get('pl_name', '')),
                                     epoch_err=error(planet, 'pl_tranmiderr1', 'pl_tranmiderr2'),
                                     period_err=error(planet, 'pl_orbpererr1', 'pl_orbpererr2'), tolerance_days=0.0,
                                     depth=float(planet.get('pl_trandep', np.nan)) / 100))
    return transits
