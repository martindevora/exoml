"""
Selection rules applied to SANTO events before the characterization: missing statistics,
known transits, window inside the light curve, data gaps and momentum dumps.
"""
import numpy as np

from exoml.santo.single_transits.ephemerides import close_to_known_transit

MOMENTUM_DUMP_QUALITY_FLAG = 2 ** 5


def event_window(time, t0, duration_points, half_window_factor=3):
    """
    Index bounds of the window of ``half_window_factor`` event durations at each side.

    Returns
    -------
    tuple
        ``(t0_index, min_index, max_index)`` with ``max_index`` excluded, or ``None`` when
        the window does not fit inside the light curve.
    """
    t0_index = int(np.abs(np.asarray(time) - t0).argmin())
    half_window_points = int(duration_points * half_window_factor)
    min_index = t0_index - half_window_points
    max_index = t0_index + half_window_points + 1
    if min_index < 0 or max_index > len(time):
        return None
    return t0_index, min_index, max_index


def default_max_gap_s(cadence_s):
    """Up to 20 minutes of missing data at short cadences and one missing cadence at long ones."""
    return max(1200.0, 2.0 * cadence_s)


def has_gaps(window_time, cadence_s, max_gap_s=None):
    """
    Whether any time step inside the window exceeds ``max_gap_s`` (default
    :func:`default_max_gap_s`).
    """
    max_gap_s = default_max_gap_s(cadence_s) if max_gap_s is None else max_gap_s
    window_time = np.sort(np.asarray(window_time))
    return len(window_time) > 1 and np.max(np.diff(window_time)) * 86400 > max_gap_s


def momentum_dump_times(time, quality):
    """
    Times flagged with the momentum dump quality bit.
    """
    quality = np.nan_to_num(np.asarray(quality, dtype=float)).astype(int)
    return np.asarray(time)[np.bitwise_and(quality, MOMENTUM_DUMP_QUALITY_FLAG) >= 1]


def has_momentum_dump(window_start, window_end, dump_times):
    """
    Whether any momentum dump falls inside ``[window_start, window_end]``.
    """
    dump_times = np.asarray(dump_times)
    return bool(np.any((dump_times >= window_start) & (dump_times <= window_end)))


def select_event(time, t0, duration_points, cadence_s, known_transits=(), dump_times=None, snr=None,
                 tolerance_days=0.1, half_window_factor=3, max_gap_s=None):
    """
    Applies the selection rules to one event.

    ``time`` must be the light curve with the known transits already removed (see
    ``ephemerides.known_transits_mask``).

    Parameters
    ----------
    time : numpy.ndarray
        Times of the light curve without the known transits (BTJD).
    t0 : float
        Event time.
    duration_points : int
        Event length in cadences.
    cadence_s : float
        Cadence in seconds.
    known_transits : iterable of KnownTransit
        Known signals of the target.
    dump_times : numpy.ndarray, optional
        Momentum dump times; the rule is skipped when ``None``.
    snr : float, optional
        Event S/N from ``regions``; when given and not finite the event is rejected.

    Returns
    -------
    tuple
        ``(reason, window)``: ``reason`` is ``None`` when the event is kept or the first failed rule, in
        this order: ``'known_transit'``, ``'no_stats'``, ``'window'``, ``'gaps'`` and
        ``'momentum_dump'``; ``window`` is the :func:`event_window` result.
    """
    # A known transit is named first: its masked cadences often leave too little baseline for the S/N, and the
    # reason shown to the user must then be the known transit, not the missing S/N (both reject the event).
    if close_to_known_transit(t0, known_transits, tolerance_days) is not None:
        return 'known_transit', None
    if snr is not None and not np.isfinite(snr):
        return 'no_stats', None
    window = event_window(time, t0, duration_points, half_window_factor)
    if window is None:
        return 'window', None
    _, min_index, max_index = window
    if has_gaps(time[min_index:max_index], cadence_s, max_gap_s):
        return 'gaps', window
    if dump_times is not None and has_momentum_dump(time[min_index], time[max_index - 1], dump_times):
        return 'momentum_dump', window
    return None, window
