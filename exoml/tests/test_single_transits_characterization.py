import numpy as np

from exoml.santo.single_transits import CharacterizationOptions, KnownTransit, StarParameters, characterize_event
from exoml.santo.single_transits.fit import box_fractions

CADENCE_S = 120
CADENCE = CADENCE_S / 86400
FAST = CharacterizationOptions(null_positions=60, injections=30, period_samples=3000)


def _light_curve(seed=0, days=20, sigma=1e-3):
    rng = np.random.default_rng(seed)
    time = 1500 + np.arange(0, days, CADENCE)
    return time, 1 + 1e-3 * np.sin(2 * np.pi * time / 6) + rng.normal(0, sigma, len(time))


def _scores(time, t0, duration):
    """SANTO-like scores: the core above 0.5 and the ingress and egress between 0.2 and 0.5."""
    scores = np.zeros(len(time))
    scores[np.abs(time - t0) < duration / 2] = 0.3
    scores[np.abs(time - t0) < duration / 6] = 0.8
    return scores


def test_characterize_event_measures_a_single_transit():
    time, flux = _light_curve()
    t0, duration, depth = 1510.0, 3 / 24, 5e-3
    flux -= depth * box_fractions(time, [t0], [duration], CADENCE)[:, 0]
    scores = _scores(time, t0, duration)
    core_points = int(np.sum(scores >= 0.5))
    characterized = characterize_event(time, flux, t0, core_points, CADENCE_S, scores=scores,
                                       star=StarParameters(1.0, 1.0, 0.05, 0.05), options=FAST, seed=1)
    result = characterized.result
    assert result['status'] == 'candidate', result
    assert result['guess_source'] == 'score>=0.2'
    assert abs(result['duration_h'] - 3) < 3 * result['duration_err_h'] + 0.3
    assert abs(result['depth_ppt'] - 5) < 3 * result['depth_err_ppt']
    assert result['snr'] > 15 and result['p_value'] < 0.05
    assert 5 < result['rp_earth'] < 10
    # a 3 h transit around the Sun implies a period of days, but the other epochs of a 20-day light curve exclude most
    assert result['f_excluded'] > 0.5 and result['period'] > 5
    assert len(characterized.allowed_periods) > 0


def test_characterize_event_rejects_known_transits_and_flags_missing_stars():
    time, flux = _light_curve(seed=2)
    known = [KnownTransit(epoch=1500.5, period=3.0, duration=2 / 24, name='TOI 1.01')]
    result = characterize_event(time, flux, 1509.52, 20, CADENCE_S, known_transits=known, options=FAST).result
    assert result['status'] == 'known_transit' and result['known_transit'] == 'TOI 1.01'
    flux -= 5e-3 * box_fractions(time, [1510.8], [2 / 24], CADENCE)[:, 0]
    result = characterize_event(time, flux, 1510.8, 20, CADENCE_S, known_transits=known, options=FAST, seed=3).result
    assert result['status'] == 'candidate' and 'no_star' in result['flags']


def test_characterize_event_measures_the_shape_of_dips_after_brightenings():
    time, flux = _light_curve(seed=4)
    duration = 2 / 24
    transit = characterize_event(time, flux - 4e-3 * box_fractions(time, [1510.0], [duration], CADENCE)[:, 0],
                                 1510.0, 20, CADENCE_S, options=FAST, seed=5).result
    flux += 8e-3 * box_fractions(time, [1510.0 - 1.5 * duration], [2 * duration], CADENCE)[:, 0]
    flux -= 2e-3 * box_fractions(time, [1510.0], [duration], CADENCE)[:, 0]
    result = characterize_event(time, flux, 1510.0, 20, CADENCE_S, options=FAST, seed=5).result
    # the shape is a statistic for the calibrated vetoes: the status keeps the a priori rules only
    assert result['status'] == 'candidate' and transit['status'] == 'candidate'
    assert result['shape_dbic'] < transit['shape_dbic'] and transit['shape_dbic'] > 10


def test_null_windows_ignore_the_holes_of_masked_known_transits():
    time, flux = _light_curve(seed=6)
    known = [KnownTransit(epoch=1500.3, period=1.0, duration=2 / 24, name='TOI 1.01')]
    # the event and half a duration at each side stay clear of the masked transits (1510.3, 1511.3)
    t0, duration = 1510.8, 8 / 24
    flux -= 5e-3 * box_fractions(time, [t0], [duration], CADENCE)[:, 0]
    result = characterize_event(time, flux, t0, int(duration / CADENCE), CADENCE_S, known_transits=known,
                                options=FAST, seed=7).result
    assert result['n_null'] > 30 and 'no_null' not in result['flags']


def test_events_fitted_to_the_same_transit_are_duplicates():
    from exoml.santo.single_transits import duplicate_events
    t0s = [10.0, 10.02, 12.0, np.nan, 12.3]
    durations = [0.2, 0.2, 0.2, 0.2, 0.2]
    scores = [0.6, 0.9, 0.7, 0.99, 0.8]
    # 10.0 and 10.02 are one transit (the higher score kept); 12.3 is 1.5 durations from 12.0
    assert list(duplicate_events(t0s, durations, scores)) == [1, -1, -1, -1, -1]


def test_auxiliary_series_flag_a_centroid_shift_during_the_event():
    time, flux = _light_curve()
    t0, duration = 1510.0, 3 / 24
    box = box_fractions(time, [t0], [duration], CADENCE)[:, 0]
    flux -= 5e-3 * box
    scores = _scores(time, t0, duration)
    rng = np.random.default_rng(3)
    centroids_x = 1000 + 0.002 * np.sin(2 * np.pi * time / 3) + rng.normal(0, 0.01, len(time)) + 0.02 * box
    centroids_y = 800 + rng.normal(0, 0.01, len(time))
    # relative background that rises by the depth during the transit
    background = 0.05 + rng.normal(0, 1e-3, len(time)) + 5e-3 * box
    auxiliary = {'centroids_x': (time, centroids_x), 'centroids_y': (time, centroids_y),
                 'background_flux': (time, background)}
    arguments = (time, flux, t0, int(np.sum(scores >= 0.5)), CADENCE_S)
    options = dict(scores=scores, star=StarParameters(1.0, 1.0, 0.05, 0.05), options=FAST, seed=1)
    with_auxiliary = characterize_event(*arguments, auxiliary=auxiliary, **options).result
    without = characterize_event(*arguments, **options).result
    assert with_auxiliary['centroids_x_sigma'] > 5 and abs(with_auxiliary['centroids_x_shift'] - 0.02) < 0.01
    assert abs(with_auxiliary['centroids_y_sigma']) < 3 and with_auxiliary['background_flux_sigma'] > 5
    assert abs(with_auxiliary['background_fraction'] - 1) < 0.3
    assert 'centroid_shift' in with_auxiliary['flags'] and 'background_event' in with_auxiliary['flags']
    assert with_auxiliary['background_flux_p'] < 0.01
    assert with_auxiliary['centroid_p'] == min(with_auxiliary['centroids_x_p'], with_auxiliary['centroids_y_p'])
    # a background drop (the target dimming in the background pixels) is not flagged
    falling = {**auxiliary, 'background_flux': (time, 0.05 + rng.normal(0, 1e-3, len(time)) - 5e-3 * box)}
    assert 'background_event' not in characterize_event(*arguments, auxiliary=falling, **options).result['flags']
    # the auxiliary series use their own random stream: the other results do not change
    for column in ('t0', 'snr', 'snr_red', 'fap_upper', 'depth_err_ppt', 'period'):
        assert with_auxiliary[column] == without[column]
    only = characterize_event(*arguments, auxiliary=auxiliary, **{**options, 'options': CharacterizationOptions(
        null_positions=60, auxiliary_only=True)}).result
    assert only['centroids_x_shift'] == with_auxiliary['centroids_x_shift'] and 'fap_upper' not in only


def test_centroid_changes_explained_by_the_pointing_are_not_centroid_shifts():
    time, flux = _light_curve()
    t0, duration = 1510.0, 3 / 24
    box = box_fractions(time, [t0], [duration], CADENCE)[:, 0]
    flux -= 5e-3 * box
    scores = _scores(time, t0, duration)
    rng = np.random.default_rng(4)
    # a pointing excursion during the event, followed by the centroid
    motion_x = 0.01 * np.sin(2 * np.pi * time / 0.7) + rng.normal(0, 0.005, len(time)) + 0.05 * box
    motion_y = rng.normal(0, 0.005, len(time))
    centroids_x = 1000 + 0.8 * motion_x + rng.normal(0, 0.002, len(time))
    centroids_y = 800 + 0.8 * motion_y + rng.normal(0, 0.002, len(time)) + 0.01 * box
    auxiliary = {'centroids_x': (time, centroids_x), 'centroids_y': (time, centroids_y),
                 'motion_x': (time, motion_x), 'motion_y': (time, motion_y)}
    result = characterize_event(time, flux, t0, int(np.sum(scores >= 0.5)), CADENCE_S, scores=scores,
                                star=StarParameters(1.0, 1.0, 0.05, 0.05), options=FAST, seed=1,
                                auxiliary=auxiliary).result
    assert result['centroids_x_decorrelated'] and abs(result['centroids_x_sigma']) < 3
    assert result['centroids_y_sigma'] > 5 and abs(result['centroids_y_shift'] - 0.01) < 0.003
    assert 'motion_event' in result['flags'] and 'centroid_shift' in result['flags']
    # the transit is in the flux whatever the pointing does
    assert result['motion_depth_fraction'] > 0.8
    without_motion = characterize_event(time, flux, t0, int(np.sum(scores >= 0.5)), CADENCE_S, scores=scores,
                                        star=StarParameters(1.0, 1.0, 0.05, 0.05), options=FAST, seed=1,
                                        auxiliary={'centroids_x': (time, centroids_x)}).result
    # without the pointing the excursion looks like a centroid shift
    assert not without_motion['centroids_x_decorrelated'] and without_motion['centroids_x_p'] < 0.005
    assert 'centroid_shift' in without_motion['flags']


def test_a_dip_made_by_the_pointing_is_flagged():
    time, flux = _light_curve()
    t0, duration = 1510.0, 3 / 24
    box = box_fractions(time, [t0], [duration], CADENCE)[:, 0]
    rng = np.random.default_rng(5)
    motion_x = 0.01 * np.sin(2 * np.pi * time / 0.7) + rng.normal(0, 0.005, len(time)) + 0.05 * box
    motion_y = rng.normal(0, 0.005, len(time))
    # the star moves out of the aperture: the flux follows the pointing, there is no transit
    flux = flux - 0.1 * motion_x
    scores = _scores(time, t0, duration)
    result = characterize_event(time, flux, t0, int(np.sum(scores >= 0.5)), CADENCE_S, scores=scores,
                                star=StarParameters(1.0, 1.0, 0.05, 0.05), options=FAST, seed=1,
                                auxiliary={'motion_x': (time, motion_x), 'motion_y': (time, motion_y)}).result
    assert 'motion_event' in result['flags'] and result['motion_depth_fraction'] < 0.5


def test_auxiliary_series_from_lc_data_and_figure(tmp_path):
    import pandas as pd
    from exoml.santo.single_transits import auxiliary_from_lc_data
    from exoml.santo.single_transits.plots import plot_auxiliary
    time = 1500 + np.arange(0, 2, CADENCE)
    lc_data = pd.DataFrame({'time': time, 'flux': np.full(len(time), 2000.0), 'background_flux': np.full(len(time), 100.0),
                            'centroids_x': np.full(len(time), 1000.0), 'motion_x': np.zeros(len(time))})
    auxiliary = auxiliary_from_lc_data(lc_data)
    assert set(auxiliary) == {'background_flux', 'centroids_x', 'motion_x'}
    assert np.allclose(auxiliary['background_flux'][1], 0.05)
    assert 'background_flux' not in auxiliary_from_lc_data(lc_data.drop(columns='flux'))
    plot_auxiliary(time, np.ones(len(time)), auxiliary, {'t0': 1501.0, 'duration_h': 3.0, 'centroids_x_p': 0.2},
                   tmp_path / 'aux.png')
    assert (tmp_path / 'aux.png').exists()


def test_a_dip_made_by_subtracting_too_much_background_is_flagged():
    time, flux = _light_curve()
    t0, duration = 1510.0, 3 / 24
    box = box_fractions(time, [t0], [duration], CADENCE)[:, 0]
    rng = np.random.default_rng(6)
    # the background estimate rises (e.g. an asteroid in the background pixels) and is subtracted: no transit
    background = 0.05 + 0.002 * np.sin(2 * np.pi * time / 2.3) + rng.normal(0, 5e-4, len(time)) + 5e-3 * box
    flux = flux - (background - 0.05)
    scores = _scores(time, t0, duration)
    result = characterize_event(time, flux, t0, int(np.sum(scores >= 0.5)), CADENCE_S, scores=scores,
                                star=StarParameters(1.0, 1.0, 0.05, 0.05), options=FAST, seed=1,
                                auxiliary={'background_flux': (time, background)}).result
    assert 'background_event' in result['flags'] and abs(result['background_fraction'] - 1) < 0.3


def test_a_dip_against_a_gap_is_an_incomplete_transit():
    time, flux = _light_curve()
    t0, duration = 1510.0, 3 / 24
    flux -= 5e-3 * box_fractions(time, [t0], [duration], CADENCE)[:, 0]
    # the data stop a quarter of a duration after the egress
    keep = (time < t0 + 0.75 * duration) | (time > t0 + 1.5)
    time, flux = time[keep], flux[keep]
    scores = _scores(time, t0, duration)
    result = characterize_event(time, flux, t0, int(np.sum(scores >= 0.5)), CADENCE_S, scores=scores,
                                star=StarParameters(1.0, 1.0, 0.05, 0.05), options=FAST, seed=1).result
    assert result['status'] == 'incomplete_transit'


def test_a_short_transit_is_only_allowed_as_a_grazing_one():
    time, flux = _light_curve()
    # 2.5 h around the Sun: a central transit implies P ~ 2.6 d, which the 20 days of data exclude, while
    # periods above 10 d need b ~ 0.97 > 1 - k (a 1 h transit would need a companion above 2 Jupiter radii)
    t0, duration = 1510.0, 2.5 / 24
    flux -= 5e-3 * box_fractions(time, [t0], [duration], CADENCE)[:, 0]
    scores = _scores(time, t0, duration)
    result = characterize_event(time, flux, t0, int(np.sum(scores >= 0.5)), CADENCE_S, scores=scores,
                                star=StarParameters(1.0, 1.0, 0.02, 0.02), options=FAST, seed=1).result
    assert result['status'] == 'candidate' and result['f_grazing'] > 0.5 and 'grazing' in result['flags']
    assert result['period'] > 10


def test_periods_only_reproduces_the_full_characterization():
    time, flux = _light_curve()
    t0, duration = 1510.0, 3 / 24
    flux -= 5e-3 * box_fractions(time, [t0], [duration], CADENCE)[:, 0]
    scores = _scores(time, t0, duration)
    arguments = (time, flux, t0, int(np.sum(scores >= 0.5)), CADENCE_S)
    star = StarParameters(1.0, 1.0, 0.05, 0.05)
    full = characterize_event(*arguments, scores=scores, star=star, options=FAST, seed=1).result
    only = characterize_event(*arguments, scores=scores, star=star, seed=1,
                              options=CharacterizationOptions(period_samples=3000, periods_only=True),
                              period_inputs={'duration_err': full['duration_err_h'] / 24, 'beta': full['beta']}).result
    for column in ('rp_earth', 'f_roche', 'f_excluded', 'f_single', 'f_grazing', 'period', 'period_p16'):
        assert only[column] == full[column] or (np.isnan(only[column]) and np.isnan(full[column]))
    assert only['period_status'] is None and 'fap' not in only


def test_single_transit_candidate_rule():
    import pytest
    from exoml.santo.single_transits import VettingThresholds, failed_diagnostics, is_single_transit_candidate
    good = {'status': 'candidate', 'snr_red': 9.0, 'shape_dbic': 30.0, 'centroid_p': 0.2, 'background_fraction': 0.1,
            'motion_depth_fraction': 0.95, 'f_single': 0.6, 'flags': 'grazing;centroid_shift'}
    thresholds = VettingThresholds(min_snr_red=7.0, min_shape_dbic=10.0, min_centroid_p=1e-3,
                                   max_background_fraction=0.5, min_motion_depth_fraction=0.5, min_f_single=0.01)
    # without thresholds only the a priori status counts; the flags are warnings
    assert is_single_transit_candidate(good) and is_single_transit_candidate(good, thresholds)
    assert not is_single_transit_candidate({**good, 'status': 'roche'})
    assert failed_diagnostics({**good, 'snr_red': 6.0, 'background_fraction': 0.9}, thresholds) == \
        ['snr_red', 'background_fraction']
    # a statistic that could not be measured passes its diagnostic
    assert is_single_transit_candidate({**good, 'centroid_p': np.nan}, thresholds)
    assert VettingThresholds.from_dict({'min_snr_red': 7.0}).min_snr_red == 7.0
    with pytest.raises(ValueError):
        VettingThresholds.from_dict({'snr': 7.0})


def test_an_event_at_phase_half_deeper_than_the_known_transit_is_not_its_secondary():
    time, flux = _light_curve()
    t0, duration = 1510.0, 3 / 24
    flux -= 5e-3 * box_fractions(time, [t0], [duration], CADENCE)[:, 0]
    scores = _scores(time, t0, duration)
    # a 1 ppt known planet with P = 16 d whose phase 0.5 falls on the event
    known = [KnownTransit(epoch=t0 - 8.0, period=16.0, duration=2 / 24, name='TOI 1.01', depth=1e-3)]
    result = characterize_event(time, flux, t0, int(np.sum(scores >= 0.5)), CADENCE_S, scores=scores,
                                star=StarParameters(1.0, 1.0, 0.05, 0.05), known_transits=known, options=FAST,
                                seed=1).result
    assert 'secondary_phase' in result['flags'] and 'deeper_than_primary' in result['flags']
    # tolerance max(0.1 d, known transit duration) at each side of phase 0.5
    assert 4 < result['secondary_depth_ratio'] < 6 and abs(result['secondary_chance'] - 2 * 0.1 / 16) < 1e-6


def test_events_like_the_rejected_ones_of_their_light_curve():
    from exoml.santo.single_transits import similar_to_rejected_events
    rejected = [True] * 6 + [False] * 3
    depths = [50, 55, 60, 52, 58, 61, 57, 3, np.nan]
    durations = [1.8, 2.0, 1.9, 1.7, 2.1, 2.0, 2.2, 3.0, np.nan]
    assert list(similar_to_rejected_events(rejected, depths, durations)) == [False] * 6 + [True, False, False]
    # too few rejected events: nothing is marked
    assert not np.any(similar_to_rejected_events(rejected[3:], depths[3:], durations[3:]))
