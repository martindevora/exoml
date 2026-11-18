"""
Stage 3 of the SANTO (MORIARTY) TOI search: quantitative characterization of the vetted
single-transit events.

For every event:

1. :func:`search_boxes` fits jointly a box transit (integrated over the exposure time) and
   a polynomial baseline in a window around the event, over a grid of mid-times and
   durations (:func:`fit_event`). The best fit gives ``t0``, duration, depth and
   the white-noise S/N; the chi-square profiles give their uncertainties.
2. :func:`null_distribution` repeats the same search at random positions of the same light
   curve, which gives the probability of reaching the event S/N by chance, the expected
   number of such false alarms in the light curve and the red-noise factor ``beta`` (scatter
   of the S/N at fixed positions, 1 for white noise). :func:`false_alarm_statistics` fits a
   GEV distribution to the null S/N maxima because the empirical probability cannot go
   below ``1 / (n + 1)``; a Gumbel (the EMLS choice) is kept as a conservative value.
   :func:`injection_recovery` injects the best-fit box at random positions and refits it:
   the scatter of the recovered values gives the uncertainties. Chi-square profiles are not
   used for them because the box chi-square is step-like in duration and mid-time (a
   cadence enters or leaves the box), so ``delta chi2 = 1`` collapses to one grid point.
3. :func:`sample_periods` draws the circular-orbit periods compatible with the duration
   for uniform impact parameters and the stellar radius and mass uncertainties, and
   :func:`classify_periods` checks every sampled period against the data: if another
   epoch falls on observed data without a compatible transit, the period is excluded; if
   it shows a compatible transit, the event may be periodic.

The box duration lies between T23 and T14, so using it as T14 slightly underestimates the
periods.
"""
import numpy as np
from scipy import stats

G = 6.67430e-11
M_SUN = 1.98847e30
R_SUN = 6.957e8
R_EARTH = 6.371e6
SECONDS_PER_DAY = 86400.0


def box_fractions(time, t0s, durations, exposure_days):
    """
    Fraction of each exposure that falls inside each box.

    Parameters
    ----------
    time : numpy.ndarray
        Mid-exposure times, shape ``(n,)``.
    t0s, durations : numpy.ndarray
        Box mid-times and durations, shape ``(g,)``.
    exposure_days : float
        Exposure time. When 0 the box is sampled at the mid-exposure times.

    Returns
    -------
    numpy.ndarray
        Matrix of shape ``(n, g)`` with values in ``[0, 1]``.
    """
    time = np.asarray(time, dtype=float)[:, None]
    t0s = np.atleast_1d(np.asarray(t0s, dtype=float))[None, :]
    durations = np.atleast_1d(np.asarray(durations, dtype=float))[None, :]
    if exposure_days <= 0:
        return (np.abs(time - t0s) < durations / 2).astype(float)
    overlap = np.minimum(time + exposure_days / 2, t0s + durations / 2) - \
        np.maximum(time - exposure_days / 2, t0s - durations / 2)
    return np.clip(overlap / exposure_days, 0, 1)


def _robust_std(values):
    values = np.asarray(values, dtype=float)
    return 1.4826 * np.median(np.abs(values - np.median(values))) if len(values) > 0 else np.nan


def search_boxes(time, flux, t_ref, half_width, t0s, durations, exposure_days, degree=2, min_in_cadences=3):
    """
    Least-squares fit of ``baseline polynomial + depth * box`` for every ``(t0, duration)``.

    Only the cadences within ``half_width`` of ``t_ref`` are used, so all the boxes share
    the same data and their chi-square values are comparable. The flux is normalized by
    its median in the window, so depths are relative.

    Returns
    -------
    dict or None
        ``depth``, ``ssr`` and ``in_cadences`` per box, the index ``best`` of the deepest
        least-squares solution with positive depth, the white-noise scatter ``sigma`` of
        its residuals and the per-box ``depth_err`` and ``snr``. ``None`` when the window
        has not enough data.
    """
    time = np.asarray(time, dtype=float)
    flux = np.asarray(flux, dtype=float)
    window = np.abs(time - t_ref) <= half_width
    tw, fw = time[window], flux[window]
    if len(tw) < degree + 5:
        return None
    fw = fw / np.median(fw)
    basis = np.vander((tw - t_ref) / half_width, degree + 1)
    q, _ = np.linalg.qr(basis)
    boxes = box_fractions(tw, t0s, durations, exposure_days)
    boxes_perp = boxes - q @ (q.T @ boxes)
    flux_perp = fw - q @ (q.T @ fw)
    numerator = boxes_perp.T @ flux_perp
    denominator = np.sum(boxes_perp ** 2, axis=0)
    in_cadences = np.sum(boxes, axis=0)
    valid = (denominator > 1e-12) & (in_cadences >= min_in_cadences)
    coefficients = np.where(valid, numerator / np.where(valid, denominator, 1), 0)
    ssr = np.where(valid, flux_perp @ flux_perp - coefficients * numerator, np.inf)
    depth = -coefficients
    candidates = valid & (depth > 0)
    if not np.any(candidates):
        return None
    best = int(np.argmin(np.where(candidates, ssr, np.inf)))
    residuals = flux_perp - coefficients[best] * boxes_perp[:, best]
    sigma = _robust_std(residuals)
    depth_err = np.where(valid, sigma / np.sqrt(np.where(valid, denominator, 1)), np.inf)
    return {'depth': depth, 'depth_err': depth_err, 'snr': np.where(valid, depth / depth_err, -np.inf),
            'ssr': ssr, 'in_cadences': in_cadences, 'valid': valid, 'best': best, 'sigma': sigma,
            'n_window': len(tw), 'window_time': tw, 'window_flux': fw,
            'model': fw - residuals}


def profile_interval(values, chi2, threshold):
    """
    Half width of the region where the profiled chi-square is within ``threshold`` of its
    minimum, and whether that region touches the grid edges.
    """
    values = np.asarray(values, dtype=float)
    chi2 = np.asarray(chi2, dtype=float)
    inside = chi2 - np.nanmin(chi2) <= threshold
    step = np.min(np.diff(np.unique(values))) if len(np.unique(values)) > 1 else 0
    half_width = max((values[inside].max() - values[inside].min()) / 2, step / 2)
    at_edge = bool(inside[0] or inside[-1])
    return half_width, at_edge


def fit_event(time, flux, t0_guess, duration_guess, exposure_days, cadence_days, duration_range=(0.5, 3),
              min_max_duration=0.0, n_durations=25, baseline_factor=1.7, degree=2, beta=1.0, max_extensions=3):
    """
    Grid fit of one event around the SANTO estimates.

    ``duration_guess`` should be the extent of the low-score region around the event (see
    ``regions.score_extent``), because the region above the detection threshold
    covers only the transit core. The duration grid goes from ``max(duration_range[0] * duration_guess, 3 cadences)`` to
    ``max(duration_range[1] * duration_guess, min_max_duration)`` (log-spaced). Mid-times
    span ``t0_guess +- max(duration_guess, cadence) / 2`` with the cadence as step. The
    window keeps ``baseline_factor`` times the longest duration of baseline at each side.
    When the best duration is the longest one, the longest duration is doubled and the fit
    repeated, up to ``max_extensions`` times.

    Returns
    -------
    dict or None
        Best ``t0``, ``duration``, ``depth`` with chi-square profile uncertainties
        (threshold ``beta ** 2``; see :func:`injection_recovery` for realistic ones),
        white-noise ``snr``, ``grid_edge`` (best value at the limit of the grid), the grid
        definition and the search.
    """
    t0_span = max(duration_guess, cadence_days)
    min_duration = max(duration_range[0] * duration_guess, 3 * cadence_days)
    max_duration = max(duration_range[1] * duration_guess, min_max_duration, 2 * min_duration)
    for extension in range(max_extensions + 1):
        fit = _fit_event_grid(time, flux, t0_guess, t0_span, cadence_days, min_duration, max_duration, n_durations,
                              baseline_factor, exposure_days, degree, beta)
        if fit is None or fit['durations'][-1] != fit['duration'] or extension == max_extensions:
            return fit
        max_duration = 2 * max_duration


def _fit_event_grid(time, flux, t0_guess, t0_span, cadence_days, min_duration, max_duration, n_durations,
                    baseline_factor, exposure_days, degree, beta):
    t0_offsets = np.arange(-t0_span / 2, t0_span / 2 + cadence_days / 2, cadence_days)
    durations = np.geomspace(min_duration, max_duration, n_durations)
    grid_t0, grid_duration = np.meshgrid(t0_guess + t0_offsets, durations, indexing='ij')
    half_width = max_duration / 2 + t0_span / 2 + baseline_factor * max_duration
    search = search_boxes(time, flux, t0_guess, half_width, grid_t0.ravel(), grid_duration.ravel(),
                          exposure_days, degree)
    if search is None:
        return None
    best = search['best']
    chi2 = (search['ssr'] / search['sigma'] ** 2).reshape(grid_t0.shape)
    t0_err, _ = profile_interval(grid_t0[:, 0], np.min(chi2, axis=1), beta ** 2)
    duration_err, _ = profile_interval(np.log(durations), np.min(chi2, axis=0), beta ** 2)
    best_t0_index, best_duration_index = np.unravel_index(best, grid_t0.shape)
    grid_edge = best_t0_index in (0, grid_t0.shape[0] - 1) or best_duration_index in (0, len(durations) - 1)
    duration = grid_duration.ravel()[best]
    return {'t0': grid_t0.ravel()[best], 't0_err': t0_err, 'duration': duration,
            'duration_err': duration * (np.exp(duration_err) - 1), 'depth': search['depth'][best],
            'depth_err': search['depth_err'][best] * beta, 'snr': search['snr'][best],
            'in_cadences': search['in_cadences'][best], 'sigma': search['sigma'], 'grid_edge': bool(grid_edge),
            't0_offsets': t0_offsets, 'durations': durations, 'half_width': half_width, 'search': search}


def transit_is_complete(time, t0, duration, max_gap_days, margin=0.5, edge_margin=1.0, segment_gap_days=0.25):
    """
    Whether the fitted transit is fully observed: data cover ``[t0 - (1/2 + margin) T,
    t0 + (1/2 + margin) T]`` (the transit and ``margin`` durations of baseline before the
    ingress and after the egress) without any gap longer than ``max_gap_days``, and the
    transit is at least ``edge_margin`` durations away from the edges of its data segment
    (the light curve ends and the gaps longer than ``segment_gap_days``, such as the data
    downlinks), where ramps and scattered light are common. A box fitted against the edge of
    a gap or of the light curve is a step, not a transit.
    """
    time = np.sort(np.asarray(time, dtype=float))

    half = (0.5 + margin) * duration
    start, end = t0 - half, t0 + half
    inside = time[(time >= start) & (time <= end)]
    if len(inside) < 2 or np.max(np.diff(np.concatenate([[start], inside, [end]]))) > max_gap_days:
        return False
    # the data segment of the event: bounded by the light curve ends and the gaps longer than
    # segment_gap_days (shorter holes, e.g. masked known transits, do not end a segment)
    breaks = np.where(np.diff(time) > max(segment_gap_days, max_gap_days))[0]
    starts, ends = np.r_[time[0], time[breaks + 1]], np.r_[time[breaks], time[-1]]
    segment = np.searchsorted(starts, t0, side='right') - 1
    edge_half = (0.5 + edge_margin) * duration
    return bool(segment >= 0 and starts[segment] <= t0 - edge_half + max_gap_days
                and ends[segment] >= t0 + edge_half - max_gap_days)


def window_is_usable(time, center, half_width, cadence_days, max_gap_days, min_coverage=0.8):
    """
    Whether the window has at least ``min_coverage`` of the expected cadences and no gap
    longer than ``max_gap_days``.
    """
    window_time = time[np.abs(time - center) <= half_width]
    if len(window_time) < min_coverage * 2 * half_width / cadence_days:
        return False
    return len(window_time) < 2 or np.max(np.diff(window_time)) <= max_gap_days


def random_positions(time, half_width, cadence_days, max_gap_days, n_positions, excluded_times=(), rng=None,
                     usable_time=None):
    """
    Random window centers of usable data that stay ``2 * half_width`` away from every time in
    ``excluded_times`` (the event itself and other detections).

    ``usable_time`` (default ``time``) are the cadences used to judge gaps and coverage: the
    light curve before masking known transits, so the holes left by the masks of a
    short-period planet do not reject every wide window.
    """
    rng = np.random.default_rng(rng)
    usable_time = time if usable_time is None else np.asarray(usable_time, dtype=float)
    forbidden = np.asarray(excluded_times, dtype=float)
    candidates = time[(time - time.min() > half_width) & (time.max() - time > half_width)]
    if len(forbidden) > 0:
        candidates = candidates[np.all(np.abs(candidates[:, None] - forbidden[None, :]) > 2 * half_width, axis=1)]
    candidates = candidates.copy()
    rng.shuffle(candidates)
    positions = []
    for center in candidates:
        if len(positions) >= n_positions:
            break
        if window_is_usable(usable_time, center, half_width, cadence_days, max_gap_days):
            positions.append(center)
    return np.array(positions)


def _grid(fit):
    grid_t0, grid_duration = np.meshgrid(fit['t0_offsets'], fit['durations'], indexing='ij')
    return grid_t0.ravel(), grid_duration.ravel()


def scan_positions(time, half_width, step, cadence_days, max_gap_days, excluded_times=(), usable_time=None):
    """
    Window centers on a regular grid of ``step`` days covering the whole light curve, with
    usable data (see :func:`window_is_usable`, judged on ``usable_time``) and ``2 * half_width``
    away from every time in ``excluded_times``. Deterministic: unlike
    :func:`random_positions`, the null search does not depend on a random draw.
    """
    time = np.asarray(time, dtype=float)
    usable_time = time if usable_time is None else np.asarray(usable_time, dtype=float)
    start, end = time.min() + half_width, time.max() - half_width
    if not end > start:
        return np.array([])
    centers = np.arange(start, end, step)
    forbidden = np.asarray(excluded_times, dtype=float)
    if len(forbidden) > 0:
        centers = centers[np.all(np.abs(centers[:, None] - forbidden[None, :]) > 2 * half_width, axis=1)]
    return np.array([center for center in centers
                     if window_is_usable(usable_time, center, half_width, cadence_days, max_gap_days)])


def null_distribution(time, flux, fit, exposure_days, cadence_days, max_gap_days, n_positions=300, degree=2,
                      excluded_times=(), rng=None, usable_time=None, scan_step=None):
    """
    Searches at positions of the light curve away from the event with the same grid as the
    event: every ``scan_step`` days when given (:func:`scan_positions`), or ``n_positions``
    random positions otherwise (:func:`random_positions`).

    Returns
    -------
    dict
        ``snr_max`` (best S/N of each local search, comparable with the event S/N),
        ``snr_fixed`` (S/N of the event duration at the window center, whose robust
        scatter is the red-noise factor ``beta``), ``positions`` (sorted when scanned) and
        ``n_positions``.
    """
    offsets, durations = _grid(fit)
    central_index = int(np.argmin(np.abs(fit['t0_offsets']))) * len(fit['durations']) + \
        int(np.argmin(np.abs(fit['durations'] - fit['duration'])))
    excluded = np.concatenate([[fit['t0']], np.asarray(excluded_times, dtype=float)])
    if scan_step is not None:
        positions = scan_positions(time, fit['half_width'], scan_step, cadence_days, max_gap_days, excluded,
                                   usable_time)
    else:
        positions = random_positions(time, fit['half_width'], cadence_days, max_gap_days, n_positions, excluded, rng,
                                     usable_time)
    snr_max, snr_fixed = [], []
    for center in positions:
        search = search_boxes(time, flux, center, fit['half_width'], center + offsets, durations, exposure_days,
                              degree)
        snr_max.append(search['snr'][search['best']] if search is not None else 0.0)
        snr_fixed.append(search['snr'][central_index] if search is not None else 0.0)
    return {'snr_max': np.array(snr_max), 'snr_fixed': np.array(snr_fixed), 'positions': np.asarray(positions),
            'n_positions': len(positions)}


def injection_recovery(time, flux, fit, exposure_days, cadence_days, max_gap_days, n_injections=100, degree=2,
                       excluded_times=(), rng=None, usable_time=None):
    """
    Empirical uncertainties: the best-fit box is injected at random positions of the same
    light curve and recovered with the same grid search.

    The scatter of the recovered values includes the real (white and red) noise of the star,
    the grid resolution and the box degeneracies that a chi-square profile misses.

    Returns
    -------
    dict
        ``t0_err``, ``duration_err`` and ``depth_err`` (robust standard deviations of the
        recovered minus injected values; ``t0_err`` and ``duration_err`` at least half a grid
        step), ``depth_bias`` (median relative depth error) and
        ``n_injections``.
    """
    offsets, durations = _grid(fit)
    positions = random_positions(time, fit['half_width'], cadence_days, max_gap_days, n_injections,
                                 np.concatenate([[fit['t0']], np.asarray(excluded_times, dtype=float)]), rng,
                                 usable_time)
    recovered = []
    for center in positions:
        window = np.abs(time - center) <= fit['half_width']
        injected = flux.copy()
        injected[window] = flux[window] * (1 - fit['depth'] * box_fractions(time[window], [center], [fit['duration']],
                                                                          exposure_days)[:, 0])
        search = search_boxes(time, injected, center, fit['half_width'], center + offsets, durations,
                              exposure_days, degree)
        if search is None:
            continue
        best = search['best']
        recovered.append((offsets[best], np.log(durations[best] / fit['duration']), search['depth'][best]))
    if len(recovered) == 0:
        return {'t0_err': np.nan, 'duration_err': np.nan, 'depth_err': np.nan, 'depth_bias': np.nan,
                'n_injections': 0}
    recovered = np.array(recovered)
    # the recovered durations are grid values: when most injections return the injected one the
    # robust scatter is 0, so it is floored at half a grid step (as t0 at half a cadence)
    log_step = np.log(fit['durations'][1] / fit['durations'][0]) if len(fit['durations']) > 1 else 0.0
    log_duration_err = max(_robust_std(recovered[:, 1]), log_step / 2)
    return {'t0_err': max(_robust_std(recovered[:, 0]), cadence_days / 2),
            'duration_err': fit['duration'] * (np.exp(log_duration_err) - 1),
            'depth_err': _robust_std(recovered[:, 2]),
            'depth_bias': np.median(recovered[:, 2]) / fit['depth'] - 1,
            'n_injections': len(recovered)}


MIN_NULL_FIT = 30
MIN_T_DOF = 3.0
FAP_BOOTSTRAP_SAMPLES = 1000
FAP_UPPER_PERCENTILE = 95


def null_false_alarm(event_snr, null_snrs, bootstrap_samples=FAP_BOOTSTRAP_SAMPLES,
                     upper_percentile=FAP_UPPER_PERCENTILE, rng=0, block_size=1):
    """
    False-alarm probability of ``event_snr`` against the null S/N maxima.

    The maxima of a local grid search follow an extreme-value distribution; with ``n`` nulls
    the empirical probability cannot go below ``1 / (n + 1)``, so a fitted distribution
    extrapolates the tail. ``fap`` uses a generalized extreme-value (GEV) distribution with
    free shape and ``fap_upper`` is its ``upper_percentile`` percentile over bootstrap
    resamples of the nulls (how much the extrapolation depends on the noise realization).
    ``fap_gumbel`` (GEV shape 0, the EMLS choice) is a conservative value: the TESS nulls have
    mostly shorter tails than a Gumbel.

    The nulls of a scan come from overlapping windows: ``block_size`` consecutive nulls
    (one window length) are resampled together (moving-block bootstrap), so the bootstrap
    reflects the number of independent windows instead of the number of positions. A bounded
    GEV gives probability 0 beyond its upper endpoint, which is an extrapolation artefact:
    the resamples whose GEV ends below the event use their Gumbel probability instead, so
    ``fap_upper`` changes continuously when the event approaches the endpoint.

    Returns
    -------
    dict
        ``fap``, ``fap_upper``, ``fap_gumbel``, ``gev_shape``, ``gev_loc``, ``gev_scale``
        (scipy ``genextreme`` parameters; shape > 0 is a bounded tail), ``gev_beyond_endpoint``
        (the event S/N is at or beyond the upper endpoint of the GEV fitted to all the nulls)
        and ``gumbel_rejected``; NaN/None with fewer than ``MIN_NULL_FIT`` nulls.
    """
    nulls = np.asarray(null_snrs, dtype=float)
    nulls = nulls[np.isfinite(nulls)]
    empty = {'fap': np.nan, 'fap_upper': np.nan, 'fap_gumbel': np.nan, 'gev_shape': np.nan, 'gev_loc': np.nan,
             'gev_scale': np.nan, 'gev_beyond_endpoint': None, 'gumbel_rejected': None}
    if len(nulls) < MIN_NULL_FIT or not np.isfinite(event_snr) or np.std(nulls) == 0:
        return empty
    shape, loc, scale = stats.genextreme.fit(nulls)
    gumbel_loc, gumbel_scale = stats.gumbel_r.fit(nulls)
    rng = np.random.default_rng(rng)
    n = len(nulls)
    block_size = int(min(max(1, block_size), n))
    n_blocks = int(np.ceil(n / block_size))
    faps = []
    for _ in range(bootstrap_samples):
        starts = rng.integers(0, n - block_size + 1, n_blocks)
        sample = np.concatenate([nulls[start:start + block_size] for start in starts])[:n]
        if np.std(sample) == 0:
            continue
        # starting from the full-sample fit keeps the bootstrap fast and on the same solution branch
        sample_shape, sample_loc, sample_scale = stats.genextreme.fit(sample, shape, loc=loc, scale=scale)
        if not sample_scale > 0:
            continue
        if sample_shape > 0 and event_snr >= sample_loc + sample_scale / sample_shape:
            faps.append(stats.gumbel_r.sf(event_snr, *stats.gumbel_r.fit(sample)))
        else:
            faps.append(stats.genextreme.sf(event_snr, sample_shape, sample_loc, sample_scale))
    fap = float(stats.genextreme.sf(event_snr, shape, loc, scale))
    try:
        test = stats.anderson(nulls, dist='gumbel_r')
        rejected = bool(test.statistic > test.critical_values[list(test.significance_level).index(5.0)])
    except Exception:
        rejected = None
    fap_gumbel = float(stats.gumbel_r.sf(event_snr, gumbel_loc, gumbel_scale))
    beyond = bool(shape > 0 and event_snr >= loc + scale / shape)
    fap_upper = float(np.percentile(faps, upper_percentile)) if faps else (fap_gumbel if beyond else fap)
    return {'fap': fap, 'fap_upper': fap_upper, 'fap_gumbel': fap_gumbel, 'gev_shape': shape, 'gev_loc': loc,
            'gev_scale': scale, 'gev_beyond_endpoint': beyond, 'gumbel_rejected': rejected}


def false_alarm_statistics(event_snr, null, usable_days, duration_guess, bootstrap_samples=FAP_BOOTSTRAP_SAMPLES,
                           rng=0, block_size=1):
    """
    Significance of the event from its null distribution.

    ``p_value = (1 + #(snr_max >= event_snr)) / (1 + n)`` is the empirical probability that
    one local search on this light curve reaches the event S/N by chance; ``fap`` and
    ``fap_upper`` are the GEV extrapolation and its bootstrap upper value, ``fap_gumbel`` a
    conservative Gumbel value (:func:`null_false_alarm`). ``n_trials = usable_days / duration_guess`` is the number
    of independent local searches in the usable data, ``expected_false = fap_upper *
    n_trials`` the expected number of false alarms as strong as the event in the light curve
    (``p_value * n_trials`` without a Gumbel fit) and ``expected_false_empirical =
    p_value * n_trials``. Null positions where the search failed (S/N 0) are not trials. With
    scanned nulls, ``block_size`` consecutive positions are correlated: the empirical
    probability counts ``n / block_size`` independent windows, and the GEV bootstrap resamples
    blocks (:func:`null_false_alarm`).
    ``beta`` is the robust scatter of ``snr_fixed``, floored at 1.
    """
    snr_max = np.asarray(null['snr_max'], dtype=float)
    valid = np.isfinite(snr_max) & (snr_max != 0)
    n = int(np.sum(valid))
    n_trials = usable_days / duration_guess
    if n == 0:
        return {'p_value': np.nan, 'fap': np.nan, 'fap_upper': np.nan, 'fap_gumbel': np.nan, 'gev_shape': np.nan,
                'gev_loc': np.nan, 'gev_scale': np.nan, 'gev_beyond_endpoint': None, 'gumbel_rejected': None,
                'expected_false': np.nan, 'expected_false_empirical': np.nan,
                'n_trials': n_trials, 'beta': np.nan, 'n_null': 0}
    # scanned nulls overlap: an exceedance spans about block_size positions, and n / block_size
    # windows are independent
    block_size = max(1, int(block_size))
    p_value = (1 + np.sum(snr_max[valid] >= event_snr) / block_size) / (1 + n / block_size)
    tail = null_false_alarm(event_snr, snr_max[valid], bootstrap_samples=bootstrap_samples, rng=rng,
                            block_size=block_size)
    probability = tail['fap_upper'] if np.isfinite(tail['fap_upper']) else p_value
    beta = max(1.0, _robust_std(np.asarray(null['snr_fixed'], dtype=float)[valid]))
    return {'p_value': p_value, **tail, 'expected_false': probability * n_trials,
            'expected_false_empirical': p_value * n_trials, 'n_trials': n_trials, 'beta': beta, 'n_null': n}


def fixed_box_amplitude(time, values, center, duration, half_width, exposure_days, degree=2, min_in_cadences=3,
                        regressors=None):
    """
    Amplitude of a box of fixed mid-time and duration fitted jointly with a polynomial
    baseline (and, optionally, linear terms in the ``regressors`` columns, shape
    ``(len(time), k)``) to ``values`` within ``half_width`` of ``center`` (negative for a
    dip), in the units of ``values``. NaN when the window has not enough data.
    """
    window = np.abs(time - center) <= half_width
    tw, vw = time[window], values[window]
    n_regressors = 0 if regressors is None else regressors.shape[1]
    if len(tw) < degree + 5 + n_regressors:
        return np.nan
    box = box_fractions(tw, [center], [duration], exposure_days)[:, 0]
    if np.sum(box) < min_in_cadences:
        return np.nan
    columns = [np.vander((tw - center) / half_width, degree + 1)]
    if n_regressors > 0:
        window_regressors = regressors[window]
        columns.append(window_regressors - np.median(window_regressors, axis=0))
    design = np.column_stack(columns + [box])
    coefficients, *_ = np.linalg.lstsq(design, vw - np.median(vw), rcond=None)
    return float(coefficients[-1])


def auxiliary_signal(time, values, fit, exposure_days, cadence_days, max_gap_days, n_positions=300, degree=2,
                     excluded_times=(), rng=None, usable_time=None, regressors=None, side='both', scan_step=None,
                     block_size=1):
    """
    Whether an auxiliary series (centroid, pointing or background) changes during the event.

    The box of the event (fitted ``t0`` and duration) is fitted with a polynomial baseline
    to the series (:func:`fixed_box_amplitude`) at the event and at random positions of
    the same series, the same null test as the flux (``usable_time`` as in
    :func:`random_positions`: the series times before masking known transits). ``sigma`` is the event amplitude over
    the robust scatter of the null amplitudes, so it already includes the red noise of the
    series; it is signed (the direction of a centroid shift). ``regressors`` (shape
    ``(len(time), k)``) are fitted as linear terms in every window: the pointing motion for
    a centroid, so only the centroid change that the pointing does not explain remains.

    ``p_value = (1 + #(null >= event)) / (1 + n)`` compares the event with the null
    amplitudes (relative to their median) on the side given by ``side``: ``'both'`` (absolute
    values), ``'greater'`` (a rise) or ``'less'`` (a drop). It is the calibrated measure: the
    null amplitudes have heavier tails than a Gaussian (1.5-6 % beyond 3 robust sigma in the
    TOI search series), so ``sigma`` alone overstates the significance. With ``scan_step`` the
    null positions scan the whole series (:func:`scan_positions`). ``p_empirical`` counts
    ``n / block_size`` independent windows (overlapping windows are not independent, and treating
    them as such gave long events spuriously small probabilities), which cannot go below about
    1/100 in a sector; ``p_value`` is the tail probability of a Student t fitted to the null
    amplitudes, which reproduces their heavy tails and extends below that floor.

    Returns
    -------
    dict
        ``shift`` (amplitude in the units of the series), ``sigma``, ``p_value``, ``p_empirical``
        and ``n_null``.
    """
    time = np.asarray(time, dtype=float)
    values = np.asarray(values, dtype=float)
    valid = np.isfinite(time) & np.isfinite(values)
    if regressors is not None:
        regressors = np.asarray(regressors, dtype=float).reshape(len(time), -1)
        valid &= np.all(np.isfinite(regressors), axis=1)
    time, values = time[valid], values[valid]
    order = np.argsort(time)
    time, values = time[order], values[order]
    if regressors is not None:
        regressors = regressors[valid][order]
    empty = {'shift': np.nan, 'sigma': np.nan, 'p_value': np.nan, 'p_empirical': np.nan, 'n_null': 0}
    if len(time) < degree + 5:
        return empty
    shift = fixed_box_amplitude(time, values, fit['t0'], fit['duration'], fit['half_width'], exposure_days, degree,
                                regressors=regressors)
    if not np.isfinite(shift):
        return empty
    excluded = np.concatenate([[fit['t0']], np.asarray(excluded_times, dtype=float)])
    if scan_step is not None:
        positions = scan_positions(time, fit['half_width'], scan_step, cadence_days, max_gap_days, excluded, usable_time)
    else:
        positions = random_positions(time, fit['half_width'], cadence_days, max_gap_days, n_positions, excluded, rng,
                                     usable_time)
    nulls = np.array([fixed_box_amplitude(time, values, center, fit['duration'], fit['half_width'], exposure_days,
                                          degree, regressors=regressors) for center in positions])
    nulls = nulls[np.isfinite(nulls)]
    scatter = _robust_std(nulls)
    if len(nulls) < MIN_NULL_FIT or not scatter > 0:
        return {'shift': shift, 'sigma': np.nan, 'p_value': np.nan, 'p_empirical': np.nan, 'n_null': len(nulls)}
    center = np.median(nulls)
    sign = {'both': 0, 'greater': 1, 'less': -1}[side]
    event, null_values = (np.abs(values - center) if sign == 0 else sign * (values - center)
                          for values in (shift, nulls))
    block_size = max(1, int(block_size))
    p_empirical = (1 + np.sum(null_values >= event) / block_size) / (1 + len(nulls) / block_size)
    # a single light curve has too few independent windows for small empirical probabilities: a
    # Student t fitted to the nulls models their heavy tails and gives the tail probability
    df, t_loc, t_scale = stats.t.fit(nulls)
    if df < MIN_T_DOF:
        # with few nulls the fit can choose Cauchy-like tails under which no change is ever
        # significant; the measured tails (1.5-6 per cent beyond 3 robust sigma) need finite variance
        df = MIN_T_DOF
        t_loc, t_scale = stats.t.fit(nulls, f0=df)[1:]
    z = (shift - t_loc) / t_scale
    if sign == 0:
        p_value = 2 * stats.t.sf(abs(z), df)
    else:
        p_value = stats.t.sf(sign * z, df)
    return {'shift': shift, 'sigma': (shift - center) / scatter, 'p_value': float(p_value),
            'p_empirical': float(p_empirical), 'n_null': len(nulls)}


def compact_beta(time, flux, fit, exposure_days, cadence_days, max_gap_days, excluded_times=(), usable_time=None,
                 window_durations=2.0, degree=1):
    """
    Red-noise factor from compact windows: the S/N of a box of the event duration fitted with a
    linear baseline within ``window_durations`` durations of regularly scanned centers. For long
    events the windows of the null search (with the baseline of the whole duration grid) do not
    fit between the gaps of the light curve; these shorter ones do. ``beta`` is the robust
    scatter of those S/N values (1 for white noise, floored at 1), NaN without 30 windows.
    """
    duration = fit['duration']
    half_width = window_durations * duration
    step = max(duration / 2, cadence_days)
    excluded = np.concatenate([[fit['t0']], np.asarray(excluded_times, dtype=float)])
    positions = scan_positions(time, half_width, step, cadence_days, max_gap_days, excluded, usable_time)
    snrs = []
    for center in positions:
        window = np.abs(time - center) <= half_width
        tw, fw = time[window], flux[window]
        box = box_fractions(tw, [center], [duration], exposure_days)[:, 0]
        if len(tw) < degree + 5 or np.sum(box) < 3:
            continue
        design = np.column_stack([np.vander((tw - center) / half_width, degree + 1), box])
        coefficients, *_ = np.linalg.lstsq(design, fw / np.median(fw), rcond=None)
        residuals = fw / np.median(fw) - design @ coefficients
        covariance = np.linalg.pinv(design.T @ design)
        error = _robust_std(residuals) * np.sqrt(covariance[-1, -1])
        if error > 0:
            snrs.append(coefficients[-1] / error)
    if len(snrs) < MIN_NULL_FIT:
        return np.nan
    return max(1.0, _robust_std(np.array(snrs)))


def roche_period(star_mass, star_radius, planet_density=5500.0):
    """
    Orbital period in days at the fluid Roche limit ``a = 2.44 R* (rho* / rho_p)^(1/3)``.
    """
    mass = star_mass * M_SUN
    radius = star_radius * R_SUN
    star_density = mass / (4 / 3 * np.pi * radius ** 3)
    a = 2.44 * radius * (star_density / planet_density) ** (1 / 3)
    return 2 * np.pi * np.sqrt(a ** 3 / (G * mass)) / SECONDS_PER_DAY


MAX_COMPANION_RADIUS = 0.2  # solar radii (~2 Jupiter radii): larger companions are not planets


def covered_fraction(k, b):
    """
    Fraction of a uniform stellar disk (radius 1) covered by a disk of radius ``k`` whose
    centre is at a projected distance ``b``: the transit depth without limb darkening.
    """
    k, b = np.broadcast_arrays(np.asarray(k, dtype=float), np.asarray(b, dtype=float))
    fraction = np.zeros(k.shape)
    inside = b <= 1 - k
    fraction[inside] = k[inside] ** 2
    fraction[b <= k - 1] = 1.0
    partial = (b > np.abs(1 - k)) & (b < 1 + k)
    kp, bp = k[partial], b[partial]
    area = (kp ** 2 * np.arccos(np.clip((bp ** 2 + kp ** 2 - 1) / (2 * bp * kp), -1, 1))
            + np.arccos(np.clip((bp ** 2 + 1 - kp ** 2) / (2 * bp), -1, 1))
            - 0.5 * np.sqrt(np.clip((-bp + kp + 1) * (bp + kp - 1) * (bp - kp + 1) * (bp + kp + 1), 0, None)))
    fraction[partial] = area / np.pi
    return fraction


def radius_ratio_from_depth(depth, b, k_max, iterations=60):
    """
    Radius ratio ``k`` that covers the fraction ``depth`` of the stellar disk at impact
    parameter ``b`` (:func:`covered_fraction` grows with ``k``), by bisection up to
    ``k_max``; NaN when even ``k_max`` covers less.
    """
    b = np.asarray(b, dtype=float)
    k_max = np.broadcast_to(np.asarray(k_max, dtype=float), b.shape)
    low, high = np.zeros(b.shape), k_max.copy()
    for _ in range(iterations):
        middle = (low + high) / 2
        too_small = covered_fraction(middle, b) < depth
        low = np.where(too_small, middle, low)
        high = np.where(too_small, high, middle)
    k = (low + high) / 2
    # relative tolerance: k_max = sqrt(depth) must still reproduce the depth at b = 0
    return np.where(covered_fraction(k_max, b) >= depth * (1 - 1e-9), k, np.nan)


def sample_periods(duration, duration_err, depth, star_radius, star_radius_err, star_mass, star_mass_err,
                   b_max=None, n_samples=20000, rng=None, return_impact=False,
                   max_companion_radius=MAX_COMPANION_RADIUS):
    """
    Circular-orbit periods compatible with the transit duration.

    Uses ``T14 = P / pi * R* / a * sqrt((1 + k)^2 - b^2)`` with Kepler's third law and
    Gaussian duration, stellar radius and stellar mass (truncated to positive values).

    The impact parameter is uniform (isotropic orbits) up to ``b_max``, or by default up to
    ``1 + k_max`` with ``k_max = max_companion_radius / R*``: every transiting geometry,
    grazing ones included. For each ``b`` the radius ratio is the one that produces the
    observed depth (:func:`radius_ratio_from_depth`; ``sqrt(depth)`` for a full transit, larger
    for a grazing one), and geometries that would need a companion larger than
    ``max_companion_radius`` are discarded. Without this, a grazing chord close to 0 would
    make any duration compatible with an arbitrarily long period.

    Returns
    -------
    numpy.ndarray or (numpy.ndarray, numpy.ndarray, numpy.ndarray)
        Periods in days of the valid samples (fewer than ``n_samples`` when some are
        discarded), and their impact parameters and radius ratios with ``return_impact``.
    """
    rng = np.random.default_rng(rng)

    def positive_normal(mean, std):
        values = rng.normal(mean, std if np.isfinite(std) and std > 0 else 0, n_samples)
        while np.any(values <= 0):
            bad = values <= 0
            values[bad] = rng.normal(mean, std, np.sum(bad))
        return values

    durations = positive_normal(duration, duration_err) * SECONDS_PER_DAY
    star_radii = positive_normal(star_radius, star_radius_err)
    radii = star_radii * R_SUN
    masses = positive_normal(star_mass, star_mass_err) * M_SUN
    depth = max(depth, 0)
    k_max = np.maximum(max_companion_radius / star_radii, np.sqrt(depth))
    b = rng.uniform(0, 1, n_samples) * ((1 + k_max) if b_max is None else b_max)
    k = radius_ratio_from_depth(depth, b, k_max)
    chord = np.sqrt(np.clip((1 + k) ** 2 - b ** 2, 0, None))
    valid = np.isfinite(k) & (chord > 0)
    period_third = np.pi * durations[valid] / (radii[valid] * chord[valid] *
                                               (4 * np.pi ** 2 / (G * masses[valid])) ** (1 / 3))
    periods = period_third ** 3 / SECONDS_PER_DAY
    return (periods, b[valid], k[valid]) if return_impact else periods


def epoch_grid_fits(time, flux, duration, exposure_days, cadence_days, half_width, step=None, degree=2,
                    min_in_coverage=0.5, min_window_coverage=0.75):
    """
    Fixed-duration box fits on a regular grid of mid-times covering the light curve.

    An epoch is covered when at least ``min_in_coverage`` of its in-transit cadences and
    ``min_window_coverage`` of its window cadences are present, so epochs at the light curve
    edges or next to gaps without enough baseline are not used.

    Returns
    -------
    dict
        ``times``, ``covered``, ``depth`` and ``depth_err`` (white noise) per grid time.
    """
    step = duration / 8 if step is None else step
    times = np.arange(time.min(), time.max() + step, step)
    covered = np.zeros(len(times), dtype=bool)
    depths = np.full(len(times), np.nan)
    depth_errs = np.full(len(times), np.nan)
    expected_in = duration / cadence_days
    expected_window = 2 * half_width / cadence_days
    for index, epoch in enumerate(times):
        in_window = np.abs(time - epoch) <= half_width
        n_in = np.sum(np.abs(time[in_window] - epoch) < duration / 2)
        if n_in < min_in_coverage * expected_in or np.sum(in_window) < min_window_coverage * expected_window:
            continue
        search = search_boxes(time, flux, epoch, half_width, [epoch], [duration], exposure_days, degree,
                              min_in_cadences=1)
        if search is None:
            # no positive-depth solution: the epoch is covered and shows no dip
            covered[index] = True
            depths[index] = 0.0
            window = np.abs(time - epoch) <= half_width
            depth_errs[index] = _robust_std(flux[window] / np.median(flux[window])) / np.sqrt(max(n_in, 1))
            continue
        covered[index] = True
        depths[index] = search['depth'][0]
        depth_errs[index] = search['depth_err'][0]
    return {'times': times, 'covered': covered, 'depth': depths, 'depth_err': depth_errs, 'step': step}


def classify_periods(periods, t0, depth, depth_err, epochs, beta=1.0, n_sigma=3.0):
    """
    Classifies each period by what the data show at its other epochs (``t0 + n P``, n != 0).

    An epoch is *inconsistent* when it is covered and its depth is more than ``n_sigma``
    combined errors (inflated by ``beta``) below the event depth, and *repeating* when it
    is covered, consistent with the event depth and detected at ``n_sigma``.

    Returns
    -------
    numpy.ndarray
        Labels per period: ``'excluded'`` (some inconsistent epoch), ``'repeat'`` (some
        repeating epoch and none inconsistent) or ``'single'`` (no informative epoch).
    """
    periods = np.asarray(periods, dtype=float)
    times = epochs['times']
    excluded = np.zeros(len(periods), dtype=bool)
    repeat = np.zeros(len(periods), dtype=bool)
    max_epochs = int(np.ceil((times[-1] - times[0]) / np.min(periods))) + 1
    for n in range(-max_epochs, max_epochs + 1):
        if n == 0:
            continue
        epoch_times = t0 + n * periods
        inside = (epoch_times >= times[0]) & (epoch_times <= times[-1])
        if not np.any(inside):
            continue
        indexes = np.clip(np.rint((epoch_times[inside] - times[0]) / epochs['step']).astype(int), 0, len(times) - 1)
        covered = epochs['covered'][indexes]
        other_depth = epochs['depth'][indexes]
        combined = beta * np.sqrt(depth_err ** 2 + epochs['depth_err'][indexes] ** 2)
        inconsistent = covered & (depth - other_depth > n_sigma * combined)
        repeating = covered & ~inconsistent & (other_depth > n_sigma * beta * epochs['depth_err'][indexes])
        excluded[np.where(inside)[0][inconsistent]] = True
        repeat[np.where(inside)[0][repeating]] = True
    labels = np.full(len(periods), 'single', dtype=object)
    labels[repeat] = 'repeat'
    labels[excluded] = 'excluded'
    return labels


def period_summary(periods):
    """
    Median and 2.5, 16, 84 and 97.5 percentiles, NaN when there are no periods.
    """
    if len(periods) == 0:
        return {key: np.nan for key in ('period', 'period_p2.5', 'period_p16', 'period_p84', 'period_p97.5')}
    p2, p16, p50, p84, p97 = np.percentile(periods, [2.5, 16, 50, 84, 97.5])
    return {'period': p50, 'period_p2.5': p2, 'period_p16': p16, 'period_p84': p84, 'period_p97.5': p97}


def alternative_models(time, flux, fit, exposure_days, cadence_days, degree=2, beta=1.0,
                       bump_widths=(0.5, 1.0, 2.0), bump_gaps=(0.0, 0.5, 1.0)):
    """
    Compares the box transit with two non-transit explanations of a dip.

    * **Step**: baseline polynomial plus a single flux jump (either sign) at any time within
      one duration of the event. A transit goes down and comes back; when a single jump
      explains the window at least as well as the box (``step_ssr_ratio <= 1``), the dip is
      a long decrease of the baseline.
    * **Adjacent bump**: the box plus a brightening box of 0.5, 1 or 2 durations placed right
      before or after the event (gaps of 0, 0.5 and 1 duration). A significant brightening
      next to the dip, or a transit depth that drops when the brightening is modelled,
      means the dip is the decrease that follows (or precedes) an increase.

    Returns
    -------
    dict
        ``step_ssr_ratio`` (best step SSR over box SSR), ``bump_snr`` (significance of the
        most significant brightening, errors inflated by ``beta``), ``bump_ratio`` (its
        amplitude over the transit depth), ``bump_side`` (``'before'`` or ``'after'``) and
        ``depth_ratio_with_bump`` (transit depth with the brightening over without it).
    """
    t0, duration, half_width = fit['t0'], fit['duration'], fit['half_width']
    window = np.abs(time - t0) <= half_width
    tw, fw = time[window], flux[window] / np.median(flux[window])
    q, _ = np.linalg.qr(np.vander((tw - t0) / half_width, degree + 1))

    def perpendicular(matrix):
        return matrix - q @ (q.T @ matrix)

    flux_perp = perpendicular(fw)
    box_perp = perpendicular(box_fractions(tw, [t0], [duration], exposure_days)[:, 0])
    box_norm = box_perp @ box_perp
    box_coefficient = (box_perp @ flux_perp) / box_norm
    ssr_box = flux_perp @ flux_perp - box_coefficient * (box_perp @ flux_perp)
    depth = -box_coefficient
    step_times = t0 + np.arange(-duration, duration + cadence_days / 2, cadence_days)
    steps_perp = perpendicular((tw[:, None] > step_times[None, :]).astype(float))
    steps_norm = np.sum(steps_perp ** 2, axis=0)
    valid = steps_norm > 1e-12
    steps_projection = steps_perp.T @ flux_perp
    ssr_steps = flux_perp @ flux_perp - np.where(valid, steps_projection ** 2 / np.where(valid, steps_norm, 1), 0)
    result = {'step_ssr_ratio': float(np.min(ssr_steps[valid]) / ssr_box) if np.any(valid) else np.nan,
              'bump_snr': 0.0, 'bump_ratio': 0.0, 'bump_side': '', 'depth_ratio_with_bump': 1.0}
    sigma = fit['sigma'] * beta
    for width_factor in bump_widths:
        width = width_factor * duration
        for gap_factor in bump_gaps:
            offset = duration / 2 + gap_factor * duration + width / 2
            for side, center in (('before', t0 - offset), ('after', t0 + offset)):
                if np.abs(center - t0) + width / 2 > half_width:
                    continue
                bump_perp = perpendicular(box_fractions(tw, [center], [width], exposure_days)[:, 0])
                design = np.stack([box_perp, bump_perp], axis=1)
                normal = design.T @ design
                if np.linalg.cond(normal) > 1e10:
                    continue
                inverse = np.linalg.inv(normal)
                coefficients = inverse @ (design.T @ flux_perp)
                bump_amplitude = coefficients[1]
                bump_snr = bump_amplitude / (sigma * np.sqrt(inverse[1, 1]))
                if bump_snr > result['bump_snr']:
                    result.update({'bump_snr': float(bump_snr),
                                   'bump_ratio': float(bump_amplitude / depth) if depth > 0 else np.nan,
                                   'bump_side': side,
                                   'depth_ratio_with_bump': float(-coefficients[0] / depth) if depth > 0 else np.nan})
    result.update(adjacent_level_change(tw, fw, t0, duration, depth, sigma))
    result.update(window_variability(time, flux, t0, duration, depth, fit['sigma']))
    return result


def window_variability(time, flux, t0, duration, depth, sigma, span_durations=6.0, degree=2, min_bins=6):
    """
    Variability of the star around the event at the scale of its duration: the flux within
    ``span_durations`` durations of the event and outside the transit (one duration at each
    side of the center), with a polynomial of ``degree`` removed (slow trends) and binned to one
    duration. A dip as deep as the oscillations of the star around it (e.g. a pulsator or a
    fast rotator) cannot be told apart from them.

    Returns
    -------
    dict
        ``variability_ratio`` (5-95 percentile range of the binned flux over the depth) and
        ``variability_excess`` (variance of the binned flux over the white-noise variance of a
        bin: about 1 for white noise).
    """
    empty = {'variability_ratio': np.nan, 'variability_excess': np.nan}
    time, flux = np.asarray(time, dtype=float), np.asarray(flux, dtype=float)
    region = np.abs(time - t0) <= span_durations * duration
    outside = region & (np.abs(time - t0) > duration)
    if not depth > 0 or not sigma > 0 or np.sum(outside) < 3 * min_bins:
        return empty
    to, fo = time[outside], flux[outside] / np.median(flux[outside])
    fo = fo - np.polyval(np.polyfit((to - t0) / (span_durations * duration), fo, degree), (to - t0) / (span_durations * duration))
    edges = np.arange(t0 - span_durations * duration, t0 + span_durations * duration + duration, duration)
    index = np.digitize(to, edges)
    bins = [(np.mean(fo[index == i]), np.sum(index == i)) for i in np.unique(index) if np.sum(index == i) >= 3]
    if len(bins) < min_bins:
        return empty
    means = np.array([mean for mean, _ in bins])
    counts = np.array([count for _, count in bins])
    return {'variability_ratio': float((np.percentile(means, 95) - np.percentile(means, 5)) / depth),
            'variability_excess': float(np.var(means) / np.mean(sigma ** 2 / counts))}


def adjacent_level_change(time, flux, t0, duration, depth, sigma):
    """
    The largest change of the flux level right next to the event: the median flux within one
    duration before the ingress and after the egress against the far baseline (between 2 and 6
    durations from the event), and the jump between the two sides. A dip that follows or
    precedes a rise, or sits on a step, of a size similar to its depth is not a transit; the
    polynomial baseline of the fit absorbs part of such changes, so the levels are measured
    on the normalized flux directly.

    Returns
    -------
    dict
        ``level_change_ratio`` (largest change over the depth), ``level_change_snr`` (its
        significance with the white-noise ``sigma`` of a point, already inflated by beta) and
        ``level_change_kind`` (``'before'``, ``'after'`` or ``'step'``).
    """
    empty = {'level_change_ratio': np.nan, 'level_change_snr': np.nan, 'level_change_kind': ''}
    pre = flux[(time >= t0 - 1.5 * duration) & (time < t0 - 0.5 * duration)]
    post = flux[(time > t0 + 0.5 * duration) & (time <= t0 + 1.5 * duration)]
    far = flux[(np.abs(time - t0) > 2 * duration) & (np.abs(time - t0) < 6 * duration)]
    if min(len(pre), len(post), len(far)) < 5 or not depth > 0 or not sigma > 0:
        return empty
    changes = {'before': (np.median(pre) - np.median(far), np.sqrt(1 / len(pre) + 1 / len(far))),
               'after': (np.median(post) - np.median(far), np.sqrt(1 / len(post) + 1 / len(far))),
               'step': (np.median(post) - np.median(pre), np.sqrt(1 / len(post) + 1 / len(pre)))}
    kind, (change, scale) = max(changes.items(), key=lambda item: abs(item[1][0]))
    # medians are 1.25 times noisier than means for Gaussian noise
    return {'level_change_ratio': float(abs(change) / depth), 'level_change_snr': float(abs(change) / (1.25 * sigma * scale)),
            'level_change_kind': kind}


def morphology_flags(alternatives, bump_snr_threshold=5.0, level_change_ratio=1.0, level_change_snr=3.0,
                     variability_ratio=0.75, variability_excess=10.0):
    """
    ``bump_adjacent`` when the brightening next to the event found by
    :func:`alternative_models` is more significant than ``bump_snr_threshold``, or at least as
    large as the dip (``level_change_ratio``) with a significance above ``level_change_snr``, and
    ``level_change`` when the flux level right next to the event changes by at least
    ``level_change_ratio`` times the depth with a significance above ``level_change_snr``
    (:func:`adjacent_level_change`): a dip next to a rise, a fall or on a step of its own size.
    ``variability`` when the star oscillates around the event with a range at least
    ``variability_ratio`` times the depth and the oscillation is real (binned variance at
    least ``variability_excess`` times the white-noise one; :func:`window_variability`). On the
    38 visually accepted events of the previous search the variability excess is at most 7 and
    the rule flags one (already rejected), while the minima of a 5 h pulsator reach 16-78 times
    with a range of 0.8-1.2 depths.
    On the 39 events of the published search accepted visually and fitted here, the
    level-change rule flags only one, already flagged as ``bump_adjacent``.

    Validated against the visual decisions of the published search (51 accepted and 747
    rejected events with vetting sheets): ``bump_snr > 5`` flags 1 of 47 fitted accepted
    events (2%) and 21% of the rejected ones, while the step model and the bump amplitude
    and depth ratios did not separate the two groups (``step_ssr_ratio <= 1`` flagged 15%
    and 17%), so they are only reported.
    """
    # a narrow brightening: very significant, or at least as large as the dip (same size rule as
    # the level changes)
    bump = alternatives['bump_snr'] > bump_snr_threshold or (
        alternatives.get('bump_ratio', np.nan) >= level_change_ratio and alternatives['bump_snr'] > level_change_snr)
    flags = ['bump_adjacent'] if bump else []
    if alternatives.get('level_change_ratio', np.nan) >= level_change_ratio and \
            alternatives.get('level_change_snr', np.nan) > level_change_snr:
        flags.append('level_change')
    if alternatives.get('variability_ratio', np.nan) >= variability_ratio and \
            alternatives.get('variability_excess', np.nan) >= variability_excess:
        flags.append('variability')
    return flags
