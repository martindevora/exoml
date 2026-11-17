"""
Characterization of one SANTO single-transit event: the stage after the selection rules.

:func:`characterize_event` takes a light curve, the SANTO scores and the event found by
``regions`` and returns its fitted parameters, significance, morphology checks, planet
radius, allowed periods and a status. It knows nothing about catalogs or files: the TOI
search launcher and SHERLOCK convert their own inputs to :class:`KnownTransit`,
:class:`StarParameters` and arrays.
"""
from dataclasses import dataclass, field
import zlib

import numpy as np

from exoml.santo.single_transits import fit as stfit
from exoml.santo.single_transits.ephemerides import close_to_known_transit, known_transits_mask, \
    near_secondary_eclipse
from exoml.santo.single_transits.regions import score_extent
from exoml.santo.single_transits.selection import default_max_gap_s

AUXILIARY_FLAGS = {'centroids_x': 'centroid_shift', 'centroids_y': 'centroid_shift', 'motion_x': 'motion_event',
                   'motion_y': 'motion_event', 'background_flux': 'background_event'}
# series flagged only for changes of one sign: a background rise during the dip is the one that
# can make it (subtracting too much background); a drop is what the dimming of the target
# itself leaking into the background pixels produces
AUXILIARY_SIGNS = {'background_flux': 'greater'}
AUXILIARY_FLAG_NAMES = sorted(set(AUXILIARY_FLAGS.values()) | {'background_explains_dip', 'motion_explains_dip'})
# series fitted with others as linear regressors: the centroid follows the pointing, so only
# the centroid change that the pointing motion does not explain is tested
AUXILIARY_REGRESSORS = {'centroids_x': ('motion_x', 'motion_y'), 'centroids_y': ('motion_x', 'motion_y')}
STATUSES = ('candidate', 'known_transit', 'roche', 'excluded_by_data', 'periodic', 'morphology',
            'low_significance', 'fit_failed', 'duplicate')


@dataclass(frozen=True)
class StarParameters:
    """Stellar radius and mass (solar units) with their 1-sigma errors (0 when unknown)."""
    radius: float
    mass: float
    radius_err: float = 0.0
    mass_err: float = 0.0

    def is_valid(self):
        return bool(np.isfinite(self.radius) and np.isfinite(self.mass) and self.radius > 0 and self.mass > 0)


@dataclass
class CharacterizationOptions:
    """
    Settings of :func:`characterize_event`.

    Attributes
    ----------
    extent_threshold : float
        Score threshold of the region used as initial duration and mid-time.
    min_max_duration_days : float
        Minimum value of the longest duration of the fit grid.
    known_transit_tolerance_days : float
        Events closer than ``max(tolerance, duration)`` to a known transit get
        ``status = 'known_transit'``.
    null_positions, injections, period_samples : int
        Sizes of the null search, the injection-recovery test and the period sampling.
    b_max : float
        Maximum impact parameter of the period sampling.
    reject_morphology : bool
        Events flagged ``bump_adjacent`` get ``status = 'morphology'``.
    min_snr_red, max_expected_false : float or None
        Optional significance cuts (``status = 'low_significance'``).
    exposure_s : float or None
        Exposure time; the cadence when ``None``.
    significance_only : bool
        Stop after the null search: the result has the fit and significance columns only
        (to recompute the significance of events already characterized).
    auxiliary_only : bool
        Stop after the auxiliary series checks: the result has the fit and auxiliary columns
        only.
    auxiliary_false_flag_rate : float
        Probability that noise alone gives an event each auxiliary flag (:data:`AUXILIARY_FLAGS`):
        a series flags the event when its empirical ``p_value`` (:func:`fit.auxiliary_signal`)
        is below this rate divided by the number of series of the flag (two for the
        centroid and the pointing). Flags only: the status is not changed.
    auxiliary_null_positions : int
        Null positions of the auxiliary series (fast fits; enough for p values of 1e-3).
    """
    extent_threshold: float = 0.2
    min_max_duration_days: float = 0.0
    known_transit_tolerance_days: float = 0.1
    null_positions: int = 300
    injections: int = 100
    period_samples: int = 20000
    b_max: float = 0.9
    reject_morphology: bool = True
    min_snr_red: float = None
    max_expected_false: float = None
    exposure_s: float = None
    significance_only: bool = False
    auxiliary_only: bool = False
    auxiliary_false_flag_rate: float = 0.01
    auxiliary_null_positions: int = 1000


@dataclass
class CharacterizedEvent:
    """Output of :func:`characterize_event`: the result row plus the arrays used to plot it."""
    result: dict
    fit: dict = None
    periods: np.ndarray = field(default_factory=lambda: np.array([]))
    allowed_periods: np.ndarray = field(default_factory=lambda: np.array([]))
    null: dict = None


def _regressors(auxiliary, names, time):
    """
    The ``names`` series of ``auxiliary`` interpolated on ``time``, shape ``(len(time), k)``;
    None when any of them is missing or has too few valid values.
    """
    if not names or not all(name in auxiliary for name in names):
        return None
    columns = []
    for name in names:
        regressor_time, regressor_values = (np.asarray(values, dtype=float) for values in auxiliary[name])
        valid = np.isfinite(regressor_time) & np.isfinite(regressor_values)
        if np.sum(valid) < 10:
            return None
        order = np.argsort(regressor_time[valid])
        columns.append(np.interp(time, regressor_time[valid][order], regressor_values[valid][order]))
    return np.column_stack(columns)


def duplicate_events(t0s, durations, priorities):
    """
    Events of one light curve whose fits ended on the same transit (SANTO can split one dip
    into two regions, and both fits then converge to it): two events are the same when their
    fitted mid-times are closer than half their mean duration.

    Parameters
    ----------
    t0s, durations : array-like
        Fitted mid-times and durations (days); NaN for events without a fit, never duplicates.
    priorities : array-like
        The event kept in each group is the one with the highest priority (the SANTO score,
        so the choice does not depend on the significance).

    Returns
    -------
    numpy.ndarray
        Per event, the index of the event it duplicates, or -1 when it is kept.
    """
    t0s, durations, priorities = (np.asarray(values, dtype=float) for values in (t0s, durations, priorities))
    duplicate_of = np.full(len(t0s), -1)
    fitted = np.flatnonzero(np.isfinite(t0s) & np.isfinite(durations))
    group = {index: index for index in fitted}

    def root(index):
        while group[index] != index:
            index = group[index]
        return index
    for i_position, i in enumerate(fitted):
        for j in fitted[i_position + 1:]:
            if abs(t0s[i] - t0s[j]) < (durations[i] + durations[j]) / 4:
                group[root(j)] = root(i)
    members = {}
    for index in fitted:
        members.setdefault(root(index), []).append(index)
    for indexes in members.values():
        kept = max(indexes, key=lambda index: (priorities[index], -index))
        for index in indexes:
            if index != kept:
                duplicate_of[index] = kept
    return duplicate_of


def event_seed(*keys):
    """Deterministic random seed from the event identifiers."""
    return zlib.crc32('_'.join(str(key) for key in keys).encode())


def characterize_event(time, flux, t0, duration_points, cadence_s, scores=None, star=None, known_transits=(),
                       other_event_times=(), options=None, seed=None, auxiliary=None):
    """
    Characterizes one single-transit event.

    Parameters
    ----------
    time, flux : numpy.ndarray
        Light curve (BTJD, normalized flux) including the known transits, which are masked
        here.
    t0 : float
        Event time given by ``regions`` (center of the region above the detection threshold).
    duration_points : int
        Length of that region in cadences.
    cadence_s : float
        Cadence in seconds.
    scores : numpy.ndarray, optional
        SANTO scores per cadence of ``time``; used for the initial duration and mid-time.
    star : StarParameters, optional
        Needed for the planet radius and the periods.
    known_transits : iterable of KnownTransit
        Known signals of the target.
    other_event_times : iterable of float
        Times of other events of the light curve, kept away from the null and injection
        positions.
    options : CharacterizationOptions, optional
    seed : int, optional
        Random seed (see :func:`event_seed`).
    auxiliary : dict, optional
        Auxiliary series of the same data, ``{name: (time, values)}`` (e.g. the SPOC
        ``centroids_x``, ``centroids_y``, ``motion_x``, ``motion_y`` and ``background_flux``),
        tested for a change during the event (:func:`fit.auxiliary_signal`). Gives the
        ``<name>_shift`` and ``<name>_sigma`` columns and the flags of :data:`AUXILIARY_FLAGS`
        (one-sided for :data:`AUXILIARY_SIGNS`). The centroids are fitted with the pointing
        motion as regressors (:data:`AUXILIARY_REGRESSORS`, ``<name>_decorrelated``), so
        ``centroid_shift`` is a centroid change the pointing does not explain, and
        ``motion_event`` a pointing excursion during the event (a dip from jitter). ``background_flux`` must be the background
        in the aperture divided by the median flux of the target: its shift is then the
        depth that the background change would produce, and ``background_fraction`` is that
        over the event depth (about 1 when the background explains the dip).

    Returns
    -------
    CharacterizedEvent
        ``result`` holds ``status`` (one of :data:`STATUSES`), ``flags`` and the measured
        values: ``t0``, ``duration_h``, ``depth_ppt`` with errors, ``snr``, ``beta``,
        ``snr_red``, ``p_value``, ``fap``, ``fap_upper``, ``fap_gumbel``, ``expected_false``, ``n_trials``,
        the morphology metrics, ``rp_earth``, the period fractions (``f_roche``,
        ``f_excluded``, ``f_repeat``, ``f_single``) and the summary of the allowed periods.
        ``null`` holds the null search arrays. Flags: ``grid_edge``, ``bump_adjacent``,
        ``possible_repeat``, ``no_star``, ``no_null`` (no usable random window, so no
        significance), ``secondary_phase`` (at phase 0.5 of a known
        transit, a possible secondary eclipse; ``secondary_of`` names it) and the auxiliary
        series flags ``centroid_shift``, ``motion_event`` (with ``motion_explains_dip`` when the
        dip loses half its depth or its significance with the pointing as flux regressors)
        and ``background_event`` (with ``background_explains_dip`` when the background rise
        is 0.5-1.5 times the depth). A
        centroid shift is expected for a real transit too when other stars contribute flux to
        the aperture, so it marks events to check, not false positives.
    """
    options = options or CharacterizationOptions()
    rng = np.random.default_rng(seed)
    time = np.asarray(time, dtype=float)
    flux = np.asarray(flux, dtype=float)
    cadence_days = cadence_s / 86400
    exposure_days = (options.exposure_s if options.exposure_s is not None else cadence_s) / 86400
    max_gap_days = default_max_gap_s(cadence_s) / 86400
    known_transits = list(known_transits)
    result = {'t0_santo': t0, 'status': 'candidate', 'flags': ''}
    known = close_to_known_transit(t0, known_transits, options.known_transit_tolerance_days)
    if known is not None:
        result.update({'status': 'known_transit', 'known_transit': known.name})
        return CharacterizedEvent(result)
    t0_guess, duration_guess = t0, duration_points * cadence_days
    result['guess_source'] = 'santo_region'
    if scores is not None and len(scores) == len(time):
        extent = score_extent(time, scores, t0, int(duration_points), threshold=options.extent_threshold)
        if extent is not None and extent[1] >= duration_guess:
            t0_guess, duration_guess = extent
            result['guess_source'] = f'score>={options.extent_threshold}'
    result.update({'t0_guess': t0_guess, 'duration_guess_h': duration_guess * 24})
    valid = np.isfinite(flux) & (flux > 1e-7)
    usable_time = time[valid]
    keep = valid & ~known_transits_mask(time, known_transits)
    time, flux = time[keep], flux[keep]
    secondary = near_secondary_eclipse(t0, known_transits, options.known_transit_tolerance_days)
    fit = stfit.fit_event(time, flux, t0_guess, duration_guess, exposure_days, cadence_days,
                          min_max_duration=options.min_max_duration_days)
    if fit is None:
        result['status'] = 'fit_failed'
        return CharacterizedEvent(result)
    auxiliary_columns, auxiliary_flags = {}, []
    if auxiliary:
        # its own random stream, so adding the auxiliary series does not change the other results
        auxiliary_rng = np.random.default_rng(None if seed is None else [seed, 1])
        for name, (series_time, series_values) in auxiliary.items():
            series_time = np.asarray(series_time, dtype=float)
            series_values = np.asarray(series_values, dtype=float)
            series_valid = np.isfinite(series_time) & np.isfinite(series_values)
            series_keep = series_valid & ~known_transits_mask(series_time, known_transits)
            regressors = _regressors(auxiliary, AUXILIARY_REGRESSORS.get(name, ()), series_time)
            if name in AUXILIARY_REGRESSORS:
                auxiliary_columns[f"{name}_decorrelated"] = regressors is not None
            signal = stfit.auxiliary_signal(series_time[series_keep], series_values[series_keep], fit, exposure_days,
                                            cadence_days, max_gap_days, n_positions=options.auxiliary_null_positions,
                                            excluded_times=other_event_times, rng=auxiliary_rng,
                                            usable_time=np.sort(series_time[series_valid]),
                                            regressors=None if regressors is None else regressors[series_keep],
                                            side=AUXILIARY_SIGNS.get(name, 'both'))
            auxiliary_columns.update({f"{name}_shift": signal['shift'], f"{name}_sigma": signal['sigma'],
                                      f"{name}_p": signal['p_value']})
            flag = AUXILIARY_FLAGS.get(name, f"{name}_event")
            n_series = sum(AUXILIARY_FLAGS.get(other, f"{other}_event") == flag for other in auxiliary)
            if signal['p_value'] < options.auxiliary_false_flag_rate / n_series and flag not in auxiliary_flags:
                auxiliary_flags.append(flag)
            if name == 'background_flux':
                fraction = signal['shift'] / fit['depth']
                auxiliary_columns['background_fraction'] = fraction
                if 'background_event' in auxiliary_flags and 0.5 <= fraction <= 1.5:
                    auxiliary_flags.append('background_explains_dip')
        motion = _regressors(auxiliary, ('motion_x', 'motion_y'), time)
        if motion is not None:
            # does the dip survive when the flux is fitted with the pointing as regressors?
            plain = stfit.fixed_box_amplitude(time, flux, fit['t0'], fit['duration'], fit['half_width'], exposure_days)
            decorrelated = stfit.auxiliary_signal(time, flux, fit, exposure_days, cadence_days, max_gap_days,
                                                  n_positions=options.auxiliary_null_positions,
                                                  excluded_times=other_event_times, rng=auxiliary_rng,
                                                  usable_time=usable_time, regressors=motion, side='less')
            fraction = decorrelated['shift'] / plain if plain < 0 else np.nan
            auxiliary_columns.update({'depth_without_motion_ppt': -decorrelated['shift'] * 1e3,
                                      'depth_without_motion_p': decorrelated['p_value'],
                                      'motion_depth_fraction': fraction})
            if 'motion_event' in auxiliary_flags and (
                    not fraction >= 0.5 or not decorrelated['p_value'] < options.auxiliary_false_flag_rate):
                auxiliary_flags.append('motion_explains_dip')
        result.update(auxiliary_columns)
        result['auxiliary_flags'] = ';'.join(auxiliary_flags)
    if options.auxiliary_only:
        result.update({'t0': fit['t0'], 'duration_h': fit['duration'] * 24, 'depth_ppt': fit['depth'] * 1e3})
        return CharacterizedEvent(result, fit)
    null = stfit.null_distribution(time, flux, fit, exposure_days, cadence_days, max_gap_days,
                                   n_positions=options.null_positions, excluded_times=other_event_times, rng=rng,
                                   usable_time=usable_time)
    significance = stfit.false_alarm_statistics(fit['snr'], null, len(time) * cadence_days, duration_guess,
                                                rng=seed)
    beta = significance['beta'] if np.isfinite(significance['beta']) else 1.0
    significance_columns = {'snr': fit['snr'], 'beta': beta, 'snr_red': fit['snr'] / beta,
                            **{key: value for key, value in significance.items() if key != 'beta'}}
    if options.significance_only:
        result.update({'t0': fit['t0'], 'duration_h': fit['duration'] * 24, 'depth_ppt': fit['depth'] * 1e3,
                       **significance_columns})
        return CharacterizedEvent(result, fit, null=null)
    errors = stfit.injection_recovery(time, flux, fit, exposure_days, cadence_days, max_gap_days,
                                      n_injections=options.injections, excluded_times=other_event_times, rng=rng,
                                      usable_time=usable_time)
    if errors['n_injections'] > 0:
        fit.update({'t0_err': errors['t0_err'], 'duration_err': errors['duration_err'],
                    'depth_err': errors['depth_err']})
    else:
        fit['depth_err'] = fit['depth_err'] * beta
    depth_err_white = fit['search']['depth_err'][fit['search']['best']]
    result.update({'t0': fit['t0'], 't0_err': fit['t0_err'], 'duration_h': fit['duration'] * 24,
                   'duration_err_h': fit['duration_err'] * 24, 'depth_ppt': fit['depth'] * 1e3,
                   'depth_err_ppt': fit['depth_err'] * 1e3, 'depth_bias': errors['depth_bias'],
                   'n_injections': errors['n_injections'], **significance_columns})
    alternatives = stfit.alternative_models(time, flux, fit, exposure_days, cadence_days, beta=beta)
    result.update(alternatives)
    morphology = stfit.morphology_flags(alternatives)
    flags = (['grid_edge'] if fit['grid_edge'] else []) + morphology
    if significance['n_null'] == 0:
        flags.append('no_null')
    flags += auxiliary_flags
    if secondary is not None:
        flags.append('secondary_phase')
        result['secondary_of'] = secondary.name
    periods, allowed = np.array([]), np.array([])
    if star is not None and star.is_valid():
        radius_err = np.nan_to_num(star.radius_err)
        mass_err = np.nan_to_num(star.mass_err)
        rp = star.radius * np.sqrt(fit['depth']) * stfit.R_SUN / stfit.R_EARTH
        rp_err = rp * np.sqrt((radius_err / star.radius) ** 2 + (fit['depth_err'] / (2 * fit['depth'])) ** 2)
        periods = stfit.sample_periods(fit['duration'], fit['duration_err'], fit['depth'], star.radius, radius_err,
                                       star.mass, mass_err, b_max=options.b_max, n_samples=options.period_samples,
                                       rng=rng)
        roche = stfit.roche_period(star.mass, star.radius)
        physical = periods >= roche
        labels = np.full(len(periods), 'roche', dtype=object)
        if np.any(physical):
            epochs = stfit.epoch_grid_fits(time, flux, fit['duration'], exposure_days, cadence_days, fit['half_width'])
            labels[physical] = stfit.classify_periods(periods[physical], fit['t0'], fit['depth'], depth_err_white,
                                                      epochs, beta=beta)
        allowed = periods[labels == 'single']
        fractions = {f"f_{label}": float(np.mean(labels == label)) for label in ('roche', 'excluded', 'repeat', 'single')}
        result.update({'star_radius': star.radius, 'star_radius_err': radius_err, 'star_mass': star.mass,
                       'star_mass_err': mass_err, 'rp_earth': rp, 'rp_err_earth': rp_err, 'period_roche': roche,
                       **fractions, **stfit.period_summary(allowed)})
        if not np.any(physical):
            result['status'] = 'roche'
        elif len(allowed) == 0:
            result['status'] = 'periodic' if fractions['f_repeat'] > 0 else 'excluded_by_data'
        if fractions['f_repeat'] >= 0.01:
            flags.append('possible_repeat')
    else:
        flags.append('no_star')
    if result['status'] == 'candidate' and options.reject_morphology and morphology:
        result['status'] = 'morphology'
    if result['status'] == 'candidate' and (
            (options.min_snr_red is not None and result['snr_red'] < options.min_snr_red)
            or (options.max_expected_false is not None and result['expected_false'] > options.max_expected_false)):
        result['status'] = 'low_significance'
    result['flags'] = ';'.join(flags)
    return CharacterizedEvent(result, fit, periods, allowed, null)
