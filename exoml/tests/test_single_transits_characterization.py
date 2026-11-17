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


def test_characterize_event_rejects_dips_after_brightenings():
    time, flux = _light_curve(seed=4)
    duration = 2 / 24
    flux += 8e-3 * box_fractions(time, [1510.0 - 1.5 * duration], [2 * duration], CADENCE)[:, 0]
    flux -= 2e-3 * box_fractions(time, [1510.0], [duration], CADENCE)[:, 0]
    result = characterize_event(time, flux, 1510.0, 20, CADENCE_S, options=FAST, seed=5).result
    assert result['status'] == 'morphology' and 'bump_adjacent' in result['flags']
    kept = characterize_event(time, flux, 1510.0, 20, CADENCE_S, seed=5,
                              options=CharacterizationOptions(null_positions=60, injections=30,
                                                              reject_morphology=False)).result
    assert kept['status'] == 'candidate'


def test_null_windows_ignore_the_holes_of_masked_known_transits():
    time, flux = _light_curve(seed=6)
    known = [KnownTransit(epoch=1500.3, period=1.0, duration=2 / 24, name='TOI 1.01')]
    t0, duration = 1510.5, 8 / 24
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
    # relative background that rises by the depth: it explains the dip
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
    assert 'background_explains_dip' in with_auxiliary['flags'] and with_auxiliary['background_flux_p'] < 0.01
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
    assert 'motion_explains_dip' not in result['flags'] and result['motion_depth_fraction'] > 0.8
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
    assert 'motion_event' in result['flags'] and 'motion_explains_dip' in result['flags']
    assert result['motion_depth_fraction'] < 0.5
