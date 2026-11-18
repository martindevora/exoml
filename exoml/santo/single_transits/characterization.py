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
    near_known_transit, near_secondary_eclipse
from exoml.santo.single_transits.regions import score_extent
from exoml.santo.single_transits.selection import default_max_gap_s
from exoml.santo.single_transits.vetting import vet_auxiliary

STATUSES = ('candidate', 'known_transit', 'roche', 'excluded_by_data', 'periodic', 'morphology',
            'low_significance', 'fit_failed', 'duplicate', 'incomplete_transit', 'like_rejected')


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
        Sizes of the random null search (when ``null_scan`` is off), the injection-recovery test
        and the period sampling.
    null_scan : bool
        Null search on a regular grid covering the whole light curve instead of random
        positions: deterministic, so the significance does not depend on a random draw.
    null_scan_step : float
        Step of the null scan in fitted durations (at least one cadence).
    b_max : float or None
        Maximum impact parameter of the period sampling; every transiting geometry,
        grazing included, when ``None`` (see :func:`fit.sample_periods`).
    reject_morphology : bool
        Events flagged ``bump_adjacent`` get ``status = 'morphology'``.
    min_snr_red, max_expected_false : float or None
        Optional significance cuts (``status = 'low_significance'``).
    exposure_s : float or None
        Exposure time; the cadence when ``None``.
    significance_only : bool
        Stop after the null search: the result has the fit and significance columns only
        (to recompute the significance of events already characterized).
    periods_only : bool
        Stop after the fit and recompute only the radius and periods, with the
        ``duration_err`` and ``beta`` given in ``period_inputs`` (to update events already
        characterized; the period sampling has its own random stream, so the result is the
        one of a full run).
    auxiliary_only : bool
        Stop after the auxiliary series checks: the result has the fit and auxiliary columns
        only.
    auxiliary_false_flag_rate : float
        Probability that noise alone gives an event each auxiliary flag (see
        :func:`vetting.vet_auxiliary`): a series flags the event when its empirical ``p_value``
        is below this rate divided by the number of series of the flag (two for the
        centroid and the pointing). Flags only: the status is not changed.
    transit_margin : float
        Durations of baseline required before the ingress and after the egress of the fitted
        transit, with the transit itself, without gaps (``status = 'incomplete_transit'``).
    transit_edge_margin : float
        Durations between the transit and the edges of its data segment (light curve ends and
        gaps longer than 0.25 d), also ``incomplete_transit`` when shorter.
    auxiliary_null_positions : int
        Null positions of the auxiliary series (fast fits; enough for p values of 1e-3).
    """
    extent_threshold: float = 0.2
    min_max_duration_days: float = 0.0
    known_transit_tolerance_days: float = 0.1
    null_positions: int = 300
    null_scan: bool = True
    null_scan_step: float = 0.5
    injections: int = 100
    period_samples: int = 20000
    b_max: float = None
    reject_morphology: bool = True
    min_snr_red: float = None
    max_expected_false: float = None
    exposure_s: float = None
    significance_only: bool = False
    auxiliary_only: bool = False
    periods_only: bool = False
    transit_margin: float = 0.5
    transit_edge_margin: float = 1.0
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


MAX_EXPECTED_FALSE = 0.1


def is_single_transit_candidate(result, max_expected_false=MAX_EXPECTED_FALSE):
    """
    The single-transit candidate rule: a characterized event (``status = 'candidate'``)
    whose light curve would produce an equally significant noise event less than
    ``max_expected_false`` times (``expected_false``), and whose dip is not explained by the
    pointing or the background (``*_explains_dip`` flags, see :mod:`vetting`). The other flags
    are warnings for the follow-up, not reasons to reject the event.

    Parameters
    ----------
    result : dict or pandas.Series
        A :class:`CharacterizedEvent` result (or a row of a table of them).
    """
    flags = result.get('flags', '')
    flags = flags if isinstance(flags, str) else ''
    expected_false = result.get('expected_false', np.nan)
    return bool(result.get('status') == 'candidate' and np.isfinite(expected_false)
                and expected_false < max_expected_false and 'explains_dip' not in flags)


def period_constraints(time, flux, fit, star, beta, exposure_days, cadence_days, options, rng=None):
    """
    Planet radius and orbital periods of a fitted event (see :func:`fit.sample_periods` and
    :func:`fit.classify_periods`): the periods compatible with the duration and the star,
    confronted with the Roche limit and with the other epochs of the light curve.

    ``fit`` needs ``duration_err`` (the injection-recovery one) and ``beta`` is the red-noise
    factor. The sampling has its own random stream (``rng``), so it can be recomputed alone.

    Returns
    -------
    (dict, list, str or None, numpy.ndarray, numpy.ndarray)
        The columns, the flags (``possible_repeat``, ``grazing`` or ``no_star``), the status
        (``'roche'``, ``'periodic'``, ``'excluded_by_data'`` or None), and the sampled and
        allowed periods.
    """
    columns, flags, status = {}, [], None
    periods, allowed = np.array([]), np.array([])
    if star is None or not star.is_valid():
        return columns, ['no_star'], status, periods, allowed
    rng = np.random.default_rng(rng)
    radius_err = np.nan_to_num(star.radius_err)
    mass_err = np.nan_to_num(star.mass_err)
    rp = star.radius * np.sqrt(fit['depth']) * stfit.R_SUN / stfit.R_EARTH
    rp_err = rp * np.sqrt((radius_err / star.radius) ** 2 + (fit['depth_err'] / (2 * fit['depth'])) ** 2)
    periods, impacts, ratios = stfit.sample_periods(fit['duration'], fit['duration_err'], fit['depth'], star.radius,
                                            radius_err, star.mass, mass_err, b_max=options.b_max,
                                            n_samples=options.period_samples, rng=rng, return_impact=True)
    roche = stfit.roche_period(star.mass, star.radius)
    if len(periods) == 0:
        # no geometry reproduces the depth and the duration: not a Roche-limit case
        columns.update({'star_radius': star.radius, 'star_radius_err': radius_err, 'star_mass': star.mass,
                        'star_mass_err': mass_err, 'rp_earth': rp, 'rp_err_earth': rp_err, 'period_roche': roche})
        return columns, ['no_periods'], status, periods, allowed
    physical = periods >= roche
    labels = np.full(len(periods), 'roche', dtype=object)
    if np.any(physical):
        depth_err_white = fit['search']['depth_err'][fit['search']['best']]
        epochs = stfit.epoch_grid_fits(time, flux, fit['duration'], exposure_days, cadence_days, fit['half_width'])
        labels[physical] = stfit.classify_periods(periods[physical], fit['t0'], fit['depth'], depth_err_white,
                                                  epochs, beta=beta)
    allowed = periods[labels == 'single']
    fractions = {f"f_{label}": float(np.mean(labels == label)) for label in ('roche', 'excluded', 'repeat', 'single')}
    # grazing: the planet covers only part of the disk (b > 1 - k); its radius is then underestimated
    grazing = impacts[labels == 'single'] > 1 - ratios[labels == 'single']
    fractions['f_grazing'] = float(np.mean(grazing)) if len(allowed) > 0 else np.nan
    columns.update({'star_radius': star.radius, 'star_radius_err': radius_err, 'star_mass': star.mass,
                    'star_mass_err': mass_err, 'rp_earth': rp, 'rp_err_earth': rp_err, 'period_roche': roche,
                    **fractions, **stfit.period_summary(allowed)})
    if not np.any(physical):
        status = 'roche'
    elif len(allowed) == 0:
        status = 'periodic' if fractions['f_repeat'] > 0 else 'excluded_by_data'
    if fractions['f_repeat'] >= 0.01:
        flags.append('possible_repeat')
    if len(allowed) > 0 and fractions['f_grazing'] > 0.5:
        flags.append('grazing')
    return columns, flags, status, periods, allowed


REJECTED_LIKE_STATUSES = ('periodic', 'morphology')


def similar_to_rejected_events(statuses, depths, durations, min_events=5, min_fraction=0.5, tolerance=1.5):
    """
    Events of one light curve that look like the ones already rejected in it: when at least
    ``min_events`` of its fitted events were rejected as periodic or by their morphology and
    they are at least ``min_fraction`` of them, the remaining events whose depth and duration
    lie within ``tolerance`` times the range of the rejected ones are the same phenomenon (e.g.
    the minima of a pulsator, judged one by one, fall on either side of the thresholds).

    Returns
    -------
    numpy.ndarray
        Boolean per event.
    """
    statuses = np.asarray(statuses, dtype=object)
    depths, durations = np.asarray(depths, dtype=float), np.asarray(durations, dtype=float)
    fitted = np.isfinite(depths) & np.isfinite(durations) & (depths > 0)
    rejected = fitted & np.isin(statuses, REJECTED_LIKE_STATUSES)
    similar = np.zeros(len(statuses), dtype=bool)
    if np.sum(rejected) < min_events or np.sum(rejected) < min_fraction * np.sum(fitted):
        return similar
    depth_range = (np.min(depths[rejected]) / tolerance, np.max(depths[rejected]) * tolerance)
    duration_range = (np.min(durations[rejected]) / tolerance, np.max(durations[rejected]) * tolerance)
    similar = fitted & ~rejected & (depths >= depth_range[0]) & (depths <= depth_range[1]) & \
        (durations >= duration_range[0]) & (durations <= duration_range[1])
    return similar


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
                       other_event_times=(), options=None, seed=None, auxiliary=None, period_inputs=None):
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
    period_inputs : dict, optional
        ``duration_err`` (days) and ``beta`` of an event already characterized, for
        ``options.periods_only``.
    auxiliary : dict, optional
        Auxiliary series of the same data, ``{name: (time, values)}`` (see
        :func:`vetting.auxiliary_from_lc_data`): the centroid, pointing and background checks
        of :func:`vetting.vet_auxiliary`, with their columns and flags.
    Returns
    -------
    CharacterizedEvent
        ``result`` holds ``status`` (one of :data:`STATUSES`), ``flags`` and the measured
        values: ``t0``, ``duration_h``, ``depth_ppt`` with errors, ``snr``, ``beta``,
        ``snr_red``, ``p_value``, ``fap``, ``fap_upper``, ``fap_gumbel``, ``expected_false``, ``n_trials``,
        the morphology metrics, ``rp_earth``, the period fractions (``f_roche``,
        ``f_excluded``, ``f_repeat``, ``f_single``) and the summary of the allowed periods.
        ``null`` holds the null search arrays. ``f_grazing`` is the fraction of the allowed
        periods with a grazing geometry. Flags: ``grid_edge``, ``bump_adjacent``, ``grazing``
        (most allowed periods are grazing transits, so the radius is a lower limit),
        ``possible_repeat``, ``no_star``, ``no_null`` (no usable random window, so no
        significance), ``secondary_phase`` (at phase 0.5 of a known
        transit, a possible secondary eclipse; ``secondary_of`` names it, ``secondary_depth_ratio``
        compares the depths and ``secondary_chance`` is the probability of falling at phase 0.5
        by chance), ``deeper_than_primary`` (at phase 0.5 but deeper than the known transit, so
        not its secondary eclipse), ``level_change`` (see :func:`fit.morphology_flags`), ``near_known_transit``
        (within the global tolerance of a known transit with its own smaller tolerance, i.e. a
        published planet whose transit does not overlap the event; ``near_known_of``) and the auxiliary
        series flags (``centroid_shift``, ``motion_event``, ``motion_explains_dip``,
        ``background_event``, ``background_explains_dip``; see :mod:`vetting`).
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
    near_known = near_known_transit(t0, known_transits, options.known_transit_tolerance_days)
    fit = stfit.fit_event(time, flux, t0_guess, duration_guess, exposure_days, cadence_days,
                          min_max_duration=options.min_max_duration_days)
    if fit is None:
        result['status'] = 'fit_failed'
        return CharacterizedEvent(result)
    # judged on the data used by the fit: the holes of masked known transits leave no baseline either
    if not stfit.transit_is_complete(time, fit['t0'], fit['duration'], max_gap_days,
                                     margin=options.transit_margin, edge_margin=options.transit_edge_margin):
        result.update({'status': 'incomplete_transit', 't0': fit['t0'], 'duration_h': fit['duration'] * 24,
                       'depth_ppt': fit['depth'] * 1e3})
        return CharacterizedEvent(result, fit)
    if options.periods_only:
        fit['duration_err'] = period_inputs['duration_err']
        period_columns, period_flags, period_status, periods, allowed = period_constraints(
            time, flux, fit, star, period_inputs['beta'], exposure_days, cadence_days, options,
            rng=None if seed is None else [seed, 2])
        result.update({'t0': fit['t0'], 'duration_h': fit['duration'] * 24, 'depth_ppt': fit['depth'] * 1e3,
                       **period_columns, 'period_status': period_status, 'period_flags': ';'.join(period_flags)})
        return CharacterizedEvent(result, fit, periods, allowed)
    if auxiliary:
        # its own random stream, so adding the auxiliary series does not change the other results
        auxiliary_columns, auxiliary_flags = vet_auxiliary(
            time, flux, fit, auxiliary, exposure_days, cadence_days, max_gap_days, known_transits=known_transits,
            other_event_times=other_event_times, usable_time=usable_time,
            false_flag_rate=options.auxiliary_false_flag_rate, n_positions=options.auxiliary_null_positions,
            rng=None if seed is None else [seed, 1])
        result.update(auxiliary_columns)
        result['auxiliary_flags'] = ';'.join(auxiliary_flags)
    else:
        auxiliary_flags = []
    if options.auxiliary_only:
        result.update({'t0': fit['t0'], 'duration_h': fit['duration'] * 24, 'depth_ppt': fit['depth'] * 1e3})
        return CharacterizedEvent(result, fit)
    scan_step = max(options.null_scan_step * fit['duration'], cadence_days) if options.null_scan else None
    null = stfit.null_distribution(time, flux, fit, exposure_days, cadence_days, max_gap_days,
                                   n_positions=options.null_positions, excluded_times=other_event_times, rng=rng,
                                   usable_time=usable_time, scan_step=scan_step)
    # the searches of two scanned windows are correlated while their boxes overlap: over the span
    # of their mid-times plus the longest box of the grid
    correlation_days = (fit['t0_offsets'][-1] - fit['t0_offsets'][0]) + fit['durations'][-1]
    block_size = int(np.ceil(correlation_days / scan_step)) if options.null_scan else 1
    significance = stfit.false_alarm_statistics(fit['snr'], null, len(time) * cadence_days, duration_guess,
                                                rng=seed, block_size=block_size)
    beta = significance['beta']
    beta_source = 'nulls'
    if not np.isfinite(beta):
        # long events: the null windows do not fit between the gaps; use compact windows
        beta = stfit.compact_beta(time, flux, fit, exposure_days, cadence_days, max_gap_days,
                                  excluded_times=other_event_times, usable_time=usable_time)
        beta_source = 'compact'
    if not np.isfinite(beta):
        beta, beta_source = 1.0, 'none'
    significance_columns = {'snr': fit['snr'], 'beta': beta, 'beta_source': beta_source, 'snr_red': fit['snr'] / beta,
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
    if beta_source != 'nulls':
        flags.append('compact_beta' if beta_source == 'compact' else 'no_beta')
    flags += auxiliary_flags
    if secondary is not None:
        flags.append('secondary_phase')
        result['secondary_of'] = secondary.name
        # a planet's secondary eclipse is far shallower than its transit: an event deeper than the
        # known transit is not its secondary, and coincidences are likely for short periods
        result['secondary_depth_ratio'] = fit['depth'] / secondary.depth if secondary.depth > 0 else np.nan
        tolerance = max(options.known_transit_tolerance_days if secondary.tolerance_days is None else secondary.tolerance_days,
                        secondary.duration)
        result['secondary_chance'] = min(1.0, 2 * tolerance / secondary.period)
        if result['secondary_depth_ratio'] > 1:
            flags.append('deeper_than_primary')
    if near_known is not None:
        flags.append('near_known_transit')
        result['near_known_of'] = near_known.name
    period_columns, period_flags, period_status, periods, allowed = period_constraints(
        time, flux, fit, star, beta, exposure_days, cadence_days, options,
        rng=None if seed is None else [seed, 2])
    result.update(period_columns)
    flags += period_flags
    if period_status is not None:
        result['status'] = period_status
    if result['status'] == 'candidate' and options.reject_morphology and morphology:
        result['status'] = 'morphology'
    if result['status'] == 'candidate' and (
            (options.min_snr_red is not None and result['snr_red'] < options.min_snr_red)
            or (options.max_expected_false is not None and result['expected_false'] > options.max_expected_false)):
        result['status'] = 'low_significance'
    result['flags'] = ';'.join(flags)
    return CharacterizedEvent(result, fit, periods, allowed, null)
