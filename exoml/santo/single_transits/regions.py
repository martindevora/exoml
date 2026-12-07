"""
SANTO score regions: detection of events in a light curve, local depth and S/N, TP/FN/FP
classification of light curves with tagged transits and the transit extent from the scores.
"""
import numpy as np

STATS_COLUMNS = ['target_file', 'type', 'depth', 'std', 'snr', 't0', 'duration_points', 'max_score']


def boolean_regions(mask):
    """
    Returns the ``(start, end)`` index pairs (end excluded) of the runs of True values.
    """
    mask = np.asarray(mask, dtype=bool)
    edges = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return list(zip(np.where(edges == 1)[0], np.where(edges == -1)[0]))


def local_transit_statistics(time, flux, start, end, window_factor=3, exclude_mask=None, zero_epsilon=1e-7,
                             min_oot_points=10):
    """
    Local depth and S/N of the event occupying the cadences ``start:end``.

    The baseline is a linear fit to the out-of-transit cadences within ``window_factor``
    event durations at each side of the event, which absorbs the smooth variability of
    undetrended light curves. ``sigma`` is the robust scatter (1.4826 MAD) of the
    out-of-transit residuals relative to the baseline, ``depth`` is the in-transit median
    relative flux (so ``1 - depth`` is the transit depth) and
    ``snr = (1 - depth) / sigma * sqrt(n_in)``.

    Parameters
    ----------
    time, flux : numpy.ndarray
        Light curve.
    start, end : int
        Event cadences (end excluded).
    window_factor : float
        Number of event durations used at each side for the baseline.
    exclude_mask : numpy.ndarray, optional
        Cadences never used for the baseline (e.g. other known transits).
    zero_epsilon : float
        Flux values below it are considered missing data.
    min_oot_points : int
        Minimum number of out-of-transit cadences to compute the statistics.

    Returns
    -------
    dict
        ``t0``, ``depth``, ``std``, ``snr``, ``duration_points`` and ``n_in``. Values are
        NaN when there are not enough valid cadences.
    """
    time = np.asarray(time, dtype=float)
    flux = np.asarray(flux, dtype=float)
    t0 = 0.5 * (time[start] + time[end - 1])
    result = {'t0': t0, 'depth': np.nan, 'std': np.nan, 'snr': np.nan, 'duration_points': end - start,
              'n_in': 0}
    valid = np.isfinite(flux) & (flux > zero_epsilon)
    cadence = np.nanmedian(np.diff(time)) if len(time) > 1 else 0
    duration = time[end - 1] - time[start] + cadence
    in_transit = np.zeros(len(time), dtype=bool)
    in_transit[start:end] = True
    window = np.abs(time - t0) <= duration * (window_factor + 0.5)
    oot = window & ~in_transit & valid
    if exclude_mask is not None:
        oot = oot & ~np.asarray(exclude_mask, dtype=bool)
    it = in_transit & valid
    if np.sum(oot) < min_oot_points or np.sum(it) == 0:
        return result
    coefficients = np.polyfit(time[oot] - t0, flux[oot], 1)
    baseline_oot = np.polyval(coefficients, time[oot] - t0)
    baseline_it = np.polyval(coefficients, time[it] - t0)
    residuals = flux[oot] / baseline_oot - 1
    sigma = 1.4826 * np.median(np.abs(residuals - np.median(residuals)))
    depth = np.median(flux[it] / baseline_it)
    result.update({'depth': depth, 'std': sigma, 'n_in': int(np.sum(it)),
                   'snr': (1 - depth) / sigma * np.sqrt(np.sum(it)) if sigma > 0 else np.nan})
    return result


def classify_regions(target_file, time, flux, tags, scores, threshold=0.5, zero_epsilon=1e-7, window_factor=3):
    """
    Labels the tagged transits as TP/FN and the untagged positive regions as FP.

    A tagged transit (``zero_epsilon < tags < 1``) is a TP when any of its cadences has
    ``score >= threshold`` and a FN otherwise. A positive region (consecutive cadences
    with ``score >= threshold``) not touching any tagged transit is a FP.

    Returns
    -------
    list of dict
        One row per TP, FN and FP with the :data:`STATS_COLUMNS` keys.
    """
    tags = np.asarray(tags, dtype=float)
    scores = np.asarray(scores, dtype=float)
    is_dip = (tags < 1) & (tags > zero_epsilon)
    is_positive = scores >= threshold
    rows = []

    def row(region_type, start, end):
        stats = local_transit_statistics(time, flux, start, end, window_factor=window_factor, exclude_mask=is_dip,
                                         zero_epsilon=zero_epsilon)
        return {'target_file': target_file, 'type': region_type, 'depth': stats['depth'], 'std': stats['std'],
                'snr': stats['snr'], 't0': stats['t0'], 'duration_points': end - start,
                'max_score': float(np.max(scores[start:end]))}

    for start, end in boolean_regions(is_dip):
        rows.append(row('tp' if np.any(is_positive[start:end]) else 'fn', start, end))
    for start, end in boolean_regions(is_positive):
        if not np.any(is_dip[start:end]):
            rows.append(row('fp', start, end))
    return rows


def detect_events(time, flux, scores, threshold=0.5, exclude_mask=None, zero_epsilon=1e-7, window_factor=3):
    """
    Events of an untagged light curve: the regions of consecutive cadences with
    ``score >= threshold``, with their local statistics.

    Parameters
    ----------
    time, flux, scores : numpy.ndarray
        Light curve and SANTO scores per cadence.
    threshold : float
        Detection threshold.
    exclude_mask : numpy.ndarray, optional
        Cadences not used for the baselines (e.g. known transits).

    Returns
    -------
    list of dict
        ``t0``, ``duration_points``, ``max_score``, ``depth``, ``std`` and ``snr`` per event
        (``depth`` is the relative in-transit flux, see :func:`local_transit_statistics`).
    """
    scores = np.asarray(scores, dtype=float)
    events = []
    for start, end in boolean_regions(scores >= threshold):
        stats = local_transit_statistics(time, flux, start, end, window_factor=window_factor,
                                         exclude_mask=exclude_mask, zero_epsilon=zero_epsilon)
        events.append({'t0': stats['t0'], 'duration_points': end - start, 'max_score': float(np.max(scores[start:end])),
                       'depth': stats['depth'], 'std': stats['std'], 'snr': stats['snr']})
    return events


def score_extent(time, scores, t0, search_points, threshold=0.2, max_gap_days=None):
    """
    Contiguous region with ``score >= threshold`` around the highest score near ``t0``.

    SANTO scores the transit core above 0.5 and the ingress and egress with lower values, so
    the region above 0.5 underestimates the transit duration (by a median factor of 2.2 and up
    to 9 for the published candidates) while the region above 0.2 matches it (median ratio
    0.97, 10-90% range 0.65-1.46).

    Parameters
    ----------
    time, scores : numpy.ndarray
        Light curve times and SANTO scores per cadence.
    t0 : float
        Event time.
    search_points : int
        The highest score is searched within ``search_points`` cadences of ``t0``.
    threshold : float
        Score threshold.
    max_gap_days : float, optional
        The region does not grow across larger time steps. Default: three cadences.

    Returns
    -------
    tuple or None
        ``(t_center, duration_days)`` of the region, or ``None`` when no score near ``t0``
        reaches the threshold.
    """
    time = np.asarray(time)
    scores = np.asarray(scores)
    cadence = np.nanmedian(np.diff(time))
    max_gap_days = 3 * cadence if max_gap_days is None else max_gap_days
    center = int(np.abs(time - t0).argmin())
    low = max(center - search_points, 0)
    peak = low + int(np.argmax(scores[low:center + search_points + 1]))
    if scores[peak] < threshold:
        return None
    start = peak
    while start > 0 and scores[start - 1] >= threshold and time[start] - time[start - 1] <= max_gap_days:
        start -= 1
    end = peak
    while end < len(scores) - 1 and scores[end + 1] >= threshold and time[end + 1] - time[end] <= max_gap_days:
        end += 1
    return 0.5 * (time[start] + time[end]), time[end] - time[start] + cadence
