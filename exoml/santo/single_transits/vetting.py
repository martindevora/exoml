"""
Vetting of a fitted single-transit event with the auxiliary series of the same data: the
centroid, the pointing and the background (SPOC ``MOM_CENTR``, ``POS_CORR`` and ``SAP_BKG``,
the ``centroids_x``, ``centroids_y``, ``motion_x``, ``motion_y`` and ``background_flux``
columns of the lcbuilder ``lc_data.csv`` written by SHERLOCK and by the TOI search vet stage).

Three statistics per event (diagnostics D3-D5 of the vetting calibration, whose thresholds
are fixed by the calibration and applied by :mod:`decision`), plus informative flags:

1. Does a series change during the event? The event box (fitted ``t0`` and duration) is
   fitted with a polynomial baseline to the series (:func:`fit.auxiliary_signal`) and its
   amplitude compared with the same fit at 1000 random positions: an empirical ``<name>_p``.
   The null amplitudes have heavier tails than a Gaussian (1.5-6 % beyond 3 robust sigma in
   the TOI search), so ``<name>_sigma`` is only descriptive. The centroids are fitted with
   the pointing as linear regressors (they follow it, r up to 1.00), so ``centroid_shift`` is
   a centroid change that the pointing does not explain; ``centroid_p`` is the smaller p of
   the two axes (D3). Informative flags at ``p < 0.01`` per flag: ``centroid_shift``,
   ``motion_event``, ``background_event`` (a rise only), and ``auxiliary_untested`` when a
   series cannot be tested.
2. Does the background make the dip? The SPOC background is summed over the aperture, so its
   rise over the median flux is the dip that an over-subtracted background makes:
   ``background_fraction`` is that rise over the depth (D4). A regression of the flux on the
   background cannot replace it: a background rise with the shape of the box is collinear
   with the transit box. The background is always fitted within two durations of the
   mid-time (:data:`COMPACT_SERIES`), not in the wider window of the flux fit: a
   scattered-light ramp hours away from the event bends the baseline of a wide window and
   gives a rise where the background is flat.
3. Does the pointing make the dip? The flux is fitted again with the pointing as linear
   regressors: ``motion_depth_fraction`` is the fraction of the depth that remains (D5).

A centroid shift is expected for a real transit too when other stars contribute flux to the
aperture: it marks events whose pixels must be checked, not false positives. With
``motion_event`` too, the centroid decorrelation is unreliable (the centroid does not follow
a large pointing excursion linearly). Nothing here changes a status.
"""
import numpy as np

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
FLUX_REGRESSORS = {'motion': ('motion_x', 'motion_y')}
AUXILIARY_FLAG_NAMES = sorted(set(AUXILIARY_FLAGS.values()) | {'auxiliary_untested'})
# half-width, in durations of the event, of the compact window: always for COMPACT_SERIES, and for the other
# series of long events, whose null windows do not fit
COMPACT_HALF_WIDTH_DURATIONS = 2.0
COMPACT_SERIES = ('background_flux',)
AUXILIARY_COLUMNS = [f"{name}_{suffix}" for name in AUXILIARY_SERIES for suffix in ('shift', 'sigma', 'p', 'compact')] + \
    [f"{name}_decorrelated" for name in AUXILIARY_REGRESSORS] + ['centroid_p', 'background_fraction', 'depth_box_p'] + \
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


def interpolated_series(auxiliary, names, time, reference_time=None, tolerance=0.0):
    """
    The ``names`` series of ``auxiliary`` interpolated on ``time``, shape ``(len(time), k)``;
    None when any of them is missing or has too few valid values. With ``reference_time``
    (sorted) only the series cadences within ``tolerance`` of it are used.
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
        compact = name in COMPACT_SERIES
        if not compact:
            signal = test(fit)
            # long events: the null windows with the baseline of the whole duration grid do not fit
            compact = not np.isfinite(signal['p_value'])
        if compact:
            signal = test({**fit, 'half_width': COMPACT_HALF_WIDTH_DURATIONS * fit['duration']})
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
    centroid_p = [columns.get(f"{name}_p", np.nan) for name in ('centroids_x', 'centroids_y')]
    columns['centroid_p'] = float(np.nanmin(centroid_p)) if np.any(np.isfinite(centroid_p)) else np.nan
    return columns, flags
