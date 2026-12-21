import numpy as np
import pandas as pd

from exoml.santo.single_transits.ephemerides import KnownTransit, close_to_known_transit, known_transits_from_tois, \
    known_transits_mask, near_secondary_eclipse
from exoml.santo.single_transits.fit import fixed_box_amplitude
from exoml.santo.single_transits.regions import boolean_regions, classify_regions, detect_events, \
    local_transit_statistics, score_extent
from exoml.santo.single_transits.vetting import vet_auxiliary
from exoml.santo.single_transits.selection import event_window, has_gaps, has_momentum_dump, momentum_dump_times, \
    select_event

CADENCE = 120 / 86400


def _tois(epoch_btjd, period, duration_hours):
    """Known transits built from TOI catalog rows, which also tests the conversion."""
    return known_transits_from_tois(pd.DataFrame({'Epoch (BJD)': [epoch_btjd + 2457000], 'Period (days)': [period],
                                                  'Duration (hours)': [duration_hours], 'OI': ['TOI 1.01']}))


def test_boolean_regions_includes_edges():
    assert boolean_regions([1, 1, 0, 0, 1, 0, 1, 1]) == [(0, 2), (4, 5), (6, 8)]
    assert boolean_regions([0, 0]) == []


def test_local_statistics_recover_depth_and_snr_on_a_sloped_baseline():
    rng = np.random.default_rng(3)
    time = np.arange(0, 3000) * CADENCE
    sigma, depth = 1e-3, 2e-3
    flux = (1 + 0.01 * (time - time.mean())) * (1 + rng.normal(0, sigma, len(time)))
    start, end = 1500, 1560
    flux[start:end] *= 1 - depth
    stats = local_transit_statistics(time, flux, start, end)
    assert abs((1 - stats['depth']) - depth) < 4e-4
    assert abs(stats['std'] - sigma) < 1.5e-4
    assert abs(stats['snr'] - depth / sigma * np.sqrt(60)) < 3
    assert stats['n_in'] == 60
    assert stats['t0'] == 0.5 * (time[start] + time[end - 1])


def test_local_statistics_ignore_gap_cadences_and_report_nan_without_baseline():
    time = np.arange(0, 200) * CADENCE
    flux = np.ones(200)
    flux[:158] = 0
    flux[175:] = 0
    stats = local_transit_statistics(time, flux, 160, 170, window_factor=1)
    assert np.isnan(stats['snr'])


def test_classify_regions_labels_tp_fn_and_untagged_fp():
    rng = np.random.default_rng(4)
    time = np.arange(0, 4000) * CADENCE
    flux = 1 + rng.normal(0, 1e-3, len(time))
    tags = np.ones(len(time))
    tags[500:540] = 0.99
    tags[2000:2040] = 0.99
    scores = np.zeros(len(time))
    scores[510:530] = 0.9  # detected tagged transit
    scores[3000:3030] = 0.8  # untagged positive region
    scores[1990:2005] = 0.7  # positive region overlapping the second tagged transit
    rows = classify_regions('lc.csv', time, flux, tags, scores)
    types = [row['type'] for row in rows]
    assert types == ['tp', 'tp', 'fp']
    scores[1990:2005] = 0
    assert [row['type'] for row in classify_regions('lc.csv', time, flux, tags, scores)] == ['tp', 'fn', 'fp']
    fp = rows[-1]
    assert fp['duration_points'] == 30 and fp['max_score'] == 0.8
    assert abs(fp['t0'] - 0.5 * (time[3000] + time[3029])) < 1e-12


def test_known_transit_rules_use_the_transit_duration():
    tois = _tois(10.0, 3.0, 6.0)
    assert close_to_known_transit(13.2, tois) is not None  # 0.2 d away from a transit, inside one duration (0.25 d)
    assert close_to_known_transit(13.3, tois) is None
    assert close_to_known_transit(13.05, _tois(10.0, 3.0, 1.0)) is not None  # ephemeris tolerance dominates
    time = np.arange(12.5, 13.5, CADENCE)
    mask = known_transits_mask(time, tois)
    assert np.all(np.abs(time[mask] - 13.0) < 0.25) and np.all(np.abs(time[~mask] - 13.0) >= 0.25)


def test_event_window_rejects_windows_outside_the_light_curve():
    time = np.arange(0, 1000) * CADENCE
    assert event_window(time, time[50], 30) is None
    assert event_window(time, time[980], 30) is None
    t0_index, min_index, max_index = event_window(time, time[500], 30)
    assert (t0_index, min_index, max_index) == (500, 410, 591)


def test_gaps_threshold_scales_with_cadence():
    assert has_gaps(np.r_[0, 1500 / 86400], cadence_s=120)
    assert not has_gaps(np.r_[0, 1100 / 86400], cadence_s=120)
    assert not has_gaps(np.arange(0, 10) * 1800 / 86400, cadence_s=1800)
    assert has_gaps(np.r_[0, 3 * 1800 / 86400], cadence_s=1800)


def test_momentum_dumps_are_decoded_and_checked_in_the_window():
    times = momentum_dump_times([1.0, 2.0, 3.0], [0, 32 | 1, np.nan])
    np.testing.assert_array_equal(times, [2.0])
    assert has_momentum_dump(1.5, 2.5, times)
    assert not has_momentum_dump(2.1, 2.5, times)


def test_select_event_reasons():
    time = np.arange(0, 3000) * CADENCE
    tois = _tois(-100.0, 7.0, 2.0)
    assert select_event(time, time[1500], 30, 120, tois)[0] is None
    assert select_event(time, time[20], 30, 120, tois)[0] == 'window'
    gapped = np.delete(time, np.arange(1450, 1470))
    assert select_event(gapped, time[1500], 30, 120, tois)[0] == 'gaps'
    assert select_event(time, time[1500], 30, 120, _tois(time[1500] + 0.05, 7.0, 1.0))[0] == 'known_transit'


def test_score_extent_uses_the_low_threshold_region():
    time = np.arange(0, 200) * CADENCE
    scores = np.zeros(200)
    scores[90:110] = 0.3
    scores[98:102] = 0.8
    center, duration = score_extent(time, scores, time[100], 10)
    assert abs(center - 0.5 * (time[90] + time[109])) < 1e-12
    assert abs(duration - 20 * CADENCE) < 1e-12
    assert score_extent(time, scores, time[30], 10) is None
    gapped = time.copy()
    gapped[95:] += 1.0
    assert abs(score_extent(gapped, scores, gapped[100], 10)[1] - 15 * CADENCE) < 1e-12


def test_single_transit_tois_without_period_are_excluded_around_their_epoch():
    tois = _tois(10.0, np.nan, 3.0)
    assert close_to_known_transit(10.1, tois) is not None
    assert close_to_known_transit(13.0, tois) is None
    time = np.arange(9.0, 11.0, CADENCE)
    mask = known_transits_mask(time, tois)
    assert np.all(np.abs(time[mask] - 10.0) < 0.125) and np.sum(mask) > 0


def test_select_event_rejects_unmeasured_events_and_momentum_dumps():
    time = np.arange(0, 3000) * CADENCE
    assert select_event(time, time[1500], 30, 120, snr=np.nan)[0] == 'no_stats'
    assert select_event(time, time[1500], 30, 120, dump_times=[time[1480]])[0] == 'momentum_dump'
    assert select_event(time, time[1500], 30, 120, dump_times=[time[100]], snr=5.0)[0] is None


def test_select_event_names_the_known_transit_before_the_missing_snr():
    # The mask of a known transit can leave too little baseline for the S/N of an event on top of it: the reason
    # must be the known transit, not the missing S/N.
    time = np.arange(0, 3000) * CADENCE
    known = [KnownTransit(epoch=time[1500], period=50.0, duration=0.05, name="planet b")]
    assert select_event(time, time[1500], 30, 120, known, snr=np.nan)[0] == 'known_transit'
    assert select_event(time, time[1500] + 5.0, 30, 120, known, snr=np.nan)[0] == 'no_stats'


def test_detect_events_finds_the_positive_regions():
    rng = np.random.default_rng(6)
    time = np.arange(0, 3000) * CADENCE
    flux = 1 + rng.normal(0, 1e-3, len(time))
    flux[1000:1030] -= 3e-3
    scores = np.zeros(len(time))
    scores[1005:1025] = 0.9
    events = detect_events(time, flux, scores)
    assert len(events) == 1
    assert events[0]['duration_points'] == 20 and events[0]['max_score'] == 0.9
    assert events[0]['snr'] > 5


def test_known_transit_tolerance_grows_with_the_propagated_ephemeris_error():
    # TOI 2542.01-like: 0.64 d drift after 178 cycles, period error 0.002 d -> sigma 0.37 d
    transit = KnownTransit(epoch=2963.88, period=4.1134, duration=0.115, name='TOI 2542.01', epoch_err=0.0067,
                           period_err=0.0021)
    t0 = 2963.88 - 178 * 4.1134 + 0.64
    assert abs(transit.time_uncertainty(t0) - 0.37) < 0.01
    assert close_to_known_transit(t0, [transit]) is transit
    assert close_to_known_transit(t0, [KnownTransit(2963.88, 4.1134, 0.115)]) is None


def test_secondary_eclipse_phase():
    transit = KnownTransit(epoch=10.0, period=2.0, duration=0.1)
    assert near_secondary_eclipse(11.05, [transit]) is transit
    assert near_secondary_eclipse(11.5, [transit]) is None
    assert near_secondary_eclipse(11.0, [KnownTransit(10.0, np.nan, 0.1)]) is None


def test_tois_ephemeris_errors_are_read():
    tois = pd.DataFrame({'Epoch (BJD)': [2459000.0], 'Period (days)': [3.0], 'Duration (hours)': [2.0],
                         'OI': ['TOI 1.01'], 'Epoch (BJD) err': [0.01], 'Period (days) err': [np.nan]})
    transit = known_transits_from_tois(tois)[0]
    assert transit.epoch_err == 0.01 and transit.period_err == 0.0


def test_published_planets_use_their_own_tolerance():
    import pandas as pd
    from exoml.santo.single_transits import close_to_known_transit, known_transits_from_archive, near_known_transit
    planets = pd.DataFrame([
        {'pl_name': 'P c', 'pl_tranmid': 2457100.0, 'pl_orbper': 1.75, 'pl_trandur': 0.8,
         'pl_tranmiderr1': 2e-4, 'pl_tranmiderr2': -2e-4, 'pl_orbpererr1': 1e-6, 'pl_orbpererr2': -1e-6},
        {'pl_name': 'RV d', 'pl_tranmid': 2457100.0, 'pl_orbper': 26.0, 'pl_trandur': np.nan}])
    known = known_transits_from_archive(planets)
    assert [transit.name for transit in known] == ['P c'] and known[0].tolerance_days == 0.0
    # 1.6 h from a 0.8 h transit: not the same transit, but next to it
    t0 = 100.0 + 20 * 1.75 + 1.6 / 24
    assert close_to_known_transit(t0, known, tolerance_days=0.1) is None
    assert near_known_transit(t0, known, tolerance_days=0.1).name == 'P c'
    # overlapping the transit, it is the known planet
    assert close_to_known_transit(t0 - 1.0 / 24, known, tolerance_days=0.1).name == 'P c'
    # a TOI with the same ephemeris keeps the global tolerance of 0.1 d
    toi = [KnownTransit(epoch=100.0, period=1.75, duration=0.8 / 24, name='TOI')]
    assert close_to_known_transit(t0, toi, tolerance_days=0.1).name == 'TOI'


def _background_case(slow_trend, seed=5, days=12):
    """Flux whose dip is a background bump on top of a slow background trend."""
    rng = np.random.default_rng(seed)
    cadence = 600 / 86400
    time = np.arange(0, days, cadence)
    t0, duration, depth = 6.0, 0.25, 2e-3
    # a W-shaped bump inside the transit, which a box cannot follow but the background can
    phase = (time - t0) / duration
    bump = np.where(np.abs(phase) < 0.5, depth * (1 + 0.5 * np.cos(4 * np.pi * phase)), 0.0)
    background = slow_trend * (time - t0) ** 2 + bump + rng.normal(0, 1e-4, len(time))
    flux = 1 - bump + rng.normal(0, 3e-4, len(time))
    fit = {'t0': t0, 'duration': duration, 'depth': depth, 'half_width': 3 * duration}
    return time, flux, fit, {'background_flux': (time, background)}, cadence


def test_background_fraction_measures_the_dip_made_by_the_background():
    time, flux, fit, auxiliary, cadence = _background_case(slow_trend=1e-3)
    columns, flags = vet_auxiliary(time, flux, fit, auxiliary, cadence, cadence, 0.25, rng=0)
    assert 'background_event' in flags and abs(columns['background_fraction'] - 1) < 0.3


def _with_far_ramp(slow_trend=0.0, bump=True):
    """The background case plus a scattered-light ramp that starts 2.8 durations after the mid-time."""
    # long enough for the null positions of the wide window
    time, flux, fit, auxiliary, cadence = _background_case(slow_trend, days=40)
    background = auxiliary['background_flux'][1]
    if not bump:
        background = np.random.default_rng(7).normal(0, 1e-4, len(time))
    ramp = 0.08 * np.clip(time - fit['t0'] - 2.8 * fit['duration'], 0, 1)
    return time, flux, {**fit, 'half_width': 8 * fit['duration']}, {'background_flux': (time, background + ramp)}, cadence


def test_a_background_ramp_far_from_the_event_is_not_a_rise():
    time, flux, fit, auxiliary, cadence = _with_far_ramp(bump=False)
    background = auxiliary['background_flux'][1]
    # the window of the flux fit takes the ramp for a rise of the size of the dip
    wide = fixed_box_amplitude(time, background, fit['t0'], fit['duration'], fit['half_width'], cadence)
    assert wide / fit['depth'] > 0.5
    columns, flags = vet_auxiliary(time, flux, fit, auxiliary, cadence, cadence, 0.25, rng=0)
    assert abs(columns['background_fraction']) < 0.1 and 'background_event' not in flags
    assert columns['background_flux_compact']


def test_a_background_bump_is_found_next_to_a_far_ramp():
    time, flux, fit, auxiliary, cadence = _with_far_ramp()
    columns, flags = vet_auxiliary(time, flux, fit, auxiliary, cadence, cadence, 0.25, rng=0)
    assert 'background_event' in flags and abs(columns['background_fraction'] - 1) < 0.3


def test_only_the_background_is_always_fitted_in_the_compact_window():
    time, flux, fit, auxiliary, cadence = _background_case(slow_trend=0.0)
    auxiliary['motion_x'] = (time, np.random.default_rng(3).normal(0, 1e-3, len(time)))
    columns, _ = vet_auxiliary(time, flux, fit, auxiliary, cadence, cadence, 0.25, rng=0)
    assert columns['background_flux_compact'] and not columns['motion_x_compact']


def test_auxiliary_series_without_null_windows_are_flagged_untested():
    time, flux, fit, auxiliary, cadence = _background_case(slow_trend=0.0)
    keep = np.abs(time - fit['t0']) < 1.0
    columns, flags = vet_auxiliary(time[keep], flux[keep], fit,
                                   {'background_flux': (time[keep], auxiliary['background_flux'][1][keep])},
                                   cadence, cadence, 0.25, rng=0)
    assert 'auxiliary_untested' in flags
    assert columns['background_flux_compact']


def test_auxiliary_cadences_without_flux_are_ignored():
    rng = np.random.default_rng(11)
    cadence = 600 / 86400
    time = np.arange(0, 12, cadence)
    fit = {'t0': 6.0, 'duration': 0.25, 'depth': 2e-3, 'half_width': 0.75}
    flux = 1 - 2e-3 * (np.abs(time - fit['t0']) < fit['duration'] / 2) + rng.normal(0, 3e-4, len(time))
    background = 0.05 + rng.normal(0, 1e-4, len(time))
    # scattered-light cadences: flagged, so the flux drops them, with a background 50 times higher
    flagged = (time > 6.3) & (time < 6.5)
    background[flagged] = 2.5
    columns, flags = vet_auxiliary(time[~flagged], flux[~flagged], fit, {'background_flux': (time, background)},
                                   cadence, cadence, 0.25, rng=0)
    assert abs(columns['background_flux_shift']) < 1e-3
    assert 'background_event' not in flags
