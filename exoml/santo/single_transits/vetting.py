"""
Vetting of a fitted single-transit event with the auxiliary series of the same data: the
centroid, the pointing and the background (SPOC ``MOM_CENTR``, ``POS_CORR`` and ``SAP_BKG``,
the ``centroids_x``, ``centroids_y``, ``motion_x``, ``motion_y`` and ``background_flux``
columns of the lcbuilder ``lc_data.csv`` written by SHERLOCK and by the TOI search vet stage).

Two questions per event, both calibrated with random windows of the same light curve:

1. Does a series change during the event? The event box (fitted ``t0`` and duration) is
   fitted with a polynomial baseline to the series (:func:`fit.auxiliary_signal`) and its
   amplitude compared with the same fit at 1000 random positions: an empirical ``<name>_p``.
   The null amplitudes have heavier tails than a Gaussian (1.5-6 % beyond 3 robust sigma in
   the TOI search), so ``<name>_sigma`` is only descriptive. The centroids are fitted with
   the pointing as linear regressors (they follow it, r up to 1.00), so ``centroid_shift`` is
   a centroid change that the pointing does not explain. Flags: ``centroid_shift``,
   ``motion_event``, ``background_event`` (a rise only).
2. Do the pointing or the background make the dip? The flux is fitted again with them as
   linear regressors: when the dip loses half its depth, ``motion_explains_dip`` or ``background_explains_dip`` (the latter only
   for a background rise, the sign of subtracting too much background; a drop is the dimming
   of the target itself leaking into the background pixels).

A centroid shift is expected for a real transit too when other stars contribute flux to the
aperture: it marks events whose pixels must be checked, not false positives. With
``motion_event`` too, the centroid decorrelation is unreliable (the centroid does not follow
a large pointing excursion linearly). These are flags: nothing here changes a status.
"""
import numpy as np
import pandas as pd

from exoml.santo.single_transits import fit as stfit
from exoml.santo.single_transits.ephemerides import known_transits_mask

AUXILIARY_SERIES = ('centroids_x', 'centroids_y', 'motion_x', 'motion_y', 'background_flux')
AUXILIARY_FLAGS = {'centroids_x': 'centroid_shift', 'centroids_y': 'centroid_shift', 'motion_x': 'motion_event',
                   'motion_y': 'motion_event', 'background_flux': 'background_event'}
# series flagged only for a change of one sign (see the module docstring)
AUXILIARY_SIGNS = {'background_flux': 'greater'}
# series fitted with others as linear regressors
AUXILIARY_REGRESSORS = {'centroids_x': ('motion_x', 'motion_y'), 'centroids_y': ('motion_x', 'motion_y')}
# series fitted as linear regressors of the flux, to test whether the dip survives them
FLUX_REGRESSORS = {'motion': ('motion_x', 'motion_y'), 'background': ('background_flux',)}
AUXILIARY_FLAG_NAMES = sorted(set(AUXILIARY_FLAGS.values()) | {f"{key}_explains_dip" for key in FLUX_REGRESSORS}
                              | {'auxiliary_untested'})
# the regressors of the flux keep only their structure at the scale of the transit: slow trends
# (e.g. scattered light already removed from the flux by the SPOC co-trending) would dominate the fit
FLUX_REGRESSOR_HIGH_PASS_DURATIONS = 4.0
# background rise over the depth that explains the dip when the background event is significant
BACKGROUND_EXPLAINS_FRACTION = 0.5
# compact windows for the auxiliary series of long events, whose null windows do not fit
COMPACT_HALF_WIDTH_DURATIONS = 2.0
AUXILIARY_COLUMNS = [f"{name}_{suffix}" for name in AUXILIARY_SERIES for suffix in ('shift', 'sigma', 'p', 'compact')] + \
    [f"{name}_decorrelated" for name in AUXILIARY_REGRESSORS] + ['background_fraction', 'depth_box_p'] + \
    [f"{column}" for key in FLUX_REGRESSORS
     for column in (f"depth_without_{key}_ppt", f"depth_without_{key}_p", f"{key}_depth_fraction")]


def auxiliary_from_lc_data(lc_data):
    """
    Auxiliary series ``{name: (time, values)}`` from an lcbuilder ``lc_data`` table (a pandas
    DataFrame or a dict of arrays with ``time``, ``flux`` and the :data:`AUXILIARY_SERIES`
    columns that exist). The background is divided by the median flux, so its changes are in
    the units of the depth. None when there is no ``time`` column.
    """
    if 'time' not in lc_data:
        return None
    time = np.asarray(lc_data['time'], dtype=float)
    series = {name: (time, np.asarray(lc_data[name], dtype=float)) for name in AUXILIARY_SERIES if name in lc_data}
    if 'background_flux' in series:
        median_flux = np.nanmedian(np.asarray(lc_data['flux'], dtype=float)) if 'flux' in lc_data else np.nan
        if np.isfinite(median_flux) and median_flux > 0:
            series['background_flux'] = (time, series['background_flux'][1] / median_flux)
        else:
            del series['background_flux']
    return series


def matches_times(series_time, reference_time, tolerance):
    """Whether each of ``series_time`` is within ``tolerance`` of a ``reference_time`` (sorted)."""
    series_time = np.asarray(series_time, dtype=float)
    if len(reference_time) == 0:
        return np.zeros(len(series_time), dtype=bool)
    index = np.clip(np.searchsorted(reference_time, series_time), 1, len(reference_time) - 1)
    nearest = np.minimum(np.abs(series_time - reference_time[index - 1]), np.abs(series_time - reference_time[index]))
    return np.isfinite(series_time) & (nearest <= tolerance)


def high_pass(time, values, width_days):
    """
    ``values`` minus their running median over ``width_days`` (the slow component removed).
    Each segment between gaps longer than a quarter of the width is filtered on its own, padded
    with its point reflection at both ends, so a slope survives up to the segment edges.
    """
    time, values = np.asarray(time, dtype=float), np.asarray(values, dtype=float)
    filtered = values.copy()
    if len(time) < 3:
        return filtered
    breaks = np.flatnonzero(np.diff(time) > width_days / 4) + 1
    for segment in np.split(np.arange(len(time)), breaks):
        if len(segment) < 3:
            continue
        step = np.median(np.diff(time[segment]))
        window = int(round(width_days / step)) | 1 if step > 0 else 1
        if window < 3:
            continue
        pad = min(window // 2, len(segment) - 1)
        segment_values = values[segment]
        start, end = segment_values[0], segment_values[-1]
        padded = np.concatenate([2 * start - segment_values[pad:0:-1], segment_values,
                                 2 * end - segment_values[-2:-pad - 2:-1]])
        slow = pd.Series(padded).rolling(window, center=True, min_periods=1).median().to_numpy()
        filtered[segment] = segment_values - slow[pad:pad + len(segment)]
    return filtered


def interpolated_series(auxiliary, names, time, high_pass_days=None, reference_time=None, tolerance=0.0):
    """
    The ``names`` series of ``auxiliary`` interpolated on ``time``, shape ``(len(time), k)``;
    None when any of them is missing or has too few valid values. With ``high_pass_days`` the
    running median of that width is removed from each series first (:func:`high_pass`). With
    ``reference_time`` (sorted) only the series cadences within ``tolerance`` of it are used.
    """
    if not names or not all(name in auxiliary for name in names):
        return None
    columns = []
    for name in names:
        series_time, series_values = (np.asarray(values, dtype=float) for values in auxiliary[name])
        valid = np.isfinite(series_time) & np.isfinite(series_values)
        if reference_time is not None:
            valid &= matches_times(series_time, reference_time, tolerance)
        if np.sum(valid) < 10:
            return None
        order = np.argsort(series_time[valid])
        sorted_time, sorted_values = series_time[valid][order], series_values[valid][order]
        if high_pass_days is not None:
            sorted_values = high_pass(sorted_time, sorted_values, high_pass_days)
        columns.append(np.interp(time, sorted_time, sorted_values))
    return np.column_stack(columns)


def vet_auxiliary(time, flux, fit, auxiliary, exposure_days, cadence_days, max_gap_days, known_transits=(),
                  other_event_times=(), usable_time=None, false_flag_rate=0.01, n_positions=1000, rng=None):
    """
    Auxiliary series checks of one fitted event (see the module docstring).

    Parameters
    ----------
    time, flux : numpy.ndarray
        Light curve used in the fit (normalized flux, known transits already masked).
    fit : dict
        :func:`fit.fit_event` result (``t0``, ``duration``, ``depth``, ``half_width``).
    auxiliary : dict
        ``{name: (time, values)}`` (see :func:`auxiliary_from_lc_data`); the series times
        need not match ``time``.
    known_transits : iterable of KnownTransit
        Masked in the auxiliary series too.
    other_event_times : iterable of float
        Kept away from the null positions.
    usable_time : numpy.ndarray, optional
        Flux times before masking the known transits (see :func:`fit.random_positions`).
    false_flag_rate : float
        Probability that noise alone gives the event each flag: a series flags it when its
        ``p`` is below this rate over the number of series of the flag (two for the centroid
        and the pointing). A dip is explained when it loses half its depth with the
        regressors (a significance threshold instead flags the weak dips that cross it by
        chance: 42 of 451 TOI search candidates, most keeping 70-100 % of their depth).
    n_positions : int
        Unused: the null positions scan the whole series every half duration.

    Returns
    -------
    (dict, list)
        The columns (:data:`AUXILIARY_COLUMNS` that apply) and the flags.
    """
    rng = np.random.default_rng(rng)
    known_transits = list(known_transits)
    # null windows scanned every half duration; boxes closer than two durations share data, so
    # four consecutive windows count as one independent window
    scan_step = max(fit['duration'] / 2, cadence_days)
    block_size = int(np.ceil(2 * fit['duration'] / scan_step))
    columns, flags = {}, []
    # only the cadences of the light curve: the others (NaN or flagged flux, e.g. scattered light)
    # can have backgrounds or centroids tens of times off and dominate the fits
    flux_time = np.sort(np.asarray(usable_time if usable_time is not None else time, dtype=float))
    for name, (series_time, series_values) in auxiliary.items():
        series_time = np.asarray(series_time, dtype=float)
        series_values = np.asarray(series_values, dtype=float)
        valid = np.isfinite(series_time) & np.isfinite(series_values) & \
            matches_times(series_time, flux_time, cadence_days / 2)
        keep = valid & ~known_transits_mask(series_time, known_transits)
        regressors = interpolated_series(auxiliary, AUXILIARY_REGRESSORS.get(name, ()), series_time,
                                         reference_time=flux_time, tolerance=cadence_days / 2)
        if name in AUXILIARY_REGRESSORS:
            columns[f"{name}_decorrelated"] = regressors is not None
        def test(window_fit):
            return stfit.auxiliary_signal(series_time[keep], series_values[keep], window_fit, exposure_days,
                                          cadence_days, max_gap_days, n_positions=n_positions,
                                          excluded_times=other_event_times, rng=rng,
                                          usable_time=np.sort(series_time[valid]),
                                          regressors=None if regressors is None else regressors[keep],
                                          side=AUXILIARY_SIGNS.get(name, 'both'), scan_step=scan_step,
                                          block_size=block_size)
        signal = test(fit)
        compact = False
        if not np.isfinite(signal['p_value']):
            # long events: the null windows with the baseline of the whole duration grid do not fit
            signal = test({**fit, 'half_width': COMPACT_HALF_WIDTH_DURATIONS * fit['duration']})
            compact = True
        if not np.isfinite(signal['p_value']) and 'auxiliary_untested' not in flags:
            flags.append('auxiliary_untested')
        columns.update({f"{name}_shift": signal['shift'], f"{name}_sigma": signal['sigma'],
                        f"{name}_p": signal['p_value'], f"{name}_compact": compact})
        flag = AUXILIARY_FLAGS.get(name, f"{name}_event")
        n_series = sum(AUXILIARY_FLAGS.get(other, f"{other}_event") == flag for other in auxiliary)
        if signal['p_value'] < false_flag_rate / n_series and flag not in flags:
            flags.append(flag)
        if name == 'background_flux':
            columns['background_fraction'] = signal['shift'] / fit['depth']
    plain = None
    for key, names in FLUX_REGRESSORS.items():
        regressors = interpolated_series(auxiliary, names, time,
                                         high_pass_days=FLUX_REGRESSOR_HIGH_PASS_DURATIONS * fit['duration'],
                                         reference_time=flux_time, tolerance=cadence_days / 2)
        if regressors is None:
            continue
        if plain is None:
            plain = stfit.auxiliary_signal(time, flux, fit, exposure_days, cadence_days, max_gap_days,
                                           n_positions=n_positions, excluded_times=other_event_times, rng=rng,
                                           usable_time=usable_time, side='less', scan_step=scan_step,
                                           block_size=block_size)
            columns['depth_box_p'] = plain['p_value']
        if not plain['shift'] < 0:
            continue
        decorrelated = stfit.auxiliary_signal(time, flux, fit, exposure_days, cadence_days, max_gap_days,
                                              n_positions=n_positions, excluded_times=other_event_times, rng=rng,
                                              usable_time=usable_time, regressors=regressors, side='less',
                                              scan_step=scan_step, block_size=block_size)
        fraction = decorrelated['shift'] / plain['shift']
        columns.update({f"depth_without_{key}_ppt": -decorrelated['shift'] * 1e3,
                        f"depth_without_{key}_p": decorrelated['p_value'], f"{key}_depth_fraction": fraction})
        explained = not fraction >= 0.5
        if key == 'background':
            # only a background rise can make a dip
            explained = explained and columns.get('background_flux_shift', np.nan) > 0
        if explained:
            flags.append(f"{key}_explains_dip")
    # a background rise of at least half the depth at the same time as the dip explains it even when
    # the regression cannot separate them (a rise that follows the box shape is collinear with it)
    if ('background_event' in flags and columns.get('background_fraction', np.nan) >= BACKGROUND_EXPLAINS_FRACTION
            and 'background_explains_dip' not in flags):
        flags.append('background_explains_dip')
    return columns, flags
