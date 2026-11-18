import numpy as np

from exoml.santo.single_transits.fit import box_fractions, classify_periods, epoch_grid_fits, injection_recovery, \
    false_alarm_statistics, fit_event, null_distribution, roche_period, sample_periods, G, M_SUN, R_SUN, \
    alternative_models, morphology_flags

CADENCE = 120 / 86400


def _light_curve(depth, transit_times, duration, sigma=1e-3, days=20, seed=0, red=0.0):
    rng = np.random.default_rng(seed)
    time = np.arange(0, days, CADENCE)
    flux = 1 + 2e-3 * np.sin(2 * np.pi * time / 7) + rng.normal(0, sigma, len(time))
    if red > 0:
        flux += np.convolve(rng.normal(0, red, len(time)), np.ones(30) / np.sqrt(30), mode='same')
    for transit_time in transit_times:
        flux -= depth * box_fractions(time, [transit_time], [duration], CADENCE)[:, 0]
    return time, flux


def test_box_fractions_integrate_the_exposure():
    fractions = box_fractions(np.array([0.0, 0.5, 1.0, 2.0]), [1.0], [1.0], 1.0)[:, 0]
    np.testing.assert_allclose(fractions, [0.0, 0.5, 1.0, 0.0])
    np.testing.assert_allclose(box_fractions(np.array([0.0, 0.4, 0.6]), [0.0], [1.0], 0)[:, 0], [1, 1, 0])


def test_fit_event_recovers_the_injected_transit():
    duration, depth = 3 / 24, 3e-3
    time, flux = _light_curve(depth, [10.0], duration)
    fit = fit_event(time, flux, 10.0 + 0.3 * duration, 0.7 * duration, CADENCE, CADENCE)
    assert abs(fit['t0'] - 10.0) < max(3 * fit['t0_err'], CADENCE)
    assert abs(fit['duration'] - duration) < max(3 * fit['duration_err'], 0.1 * duration)
    assert abs(fit['depth'] - depth) < 3 * fit['depth_err']
    # the joint polynomial baseline absorbs part of the box signal: the S/N is somewhat below the
    # white-noise ideal depth / sigma * sqrt(n_in) for the fitted depth
    ideal_snr = fit['depth'] / fit['sigma'] * np.sqrt(fit['in_cadences'])
    assert 0.8 * ideal_snr < fit['snr'] <= ideal_snr
    assert not fit['grid_edge']


def test_null_distribution_measures_significance_and_red_noise():
    duration = 2 / 24
    time, flux = _light_curve(2e-3, [10.0], duration)
    fit = fit_event(time, flux, 10.0, duration, CADENCE, CADENCE)
    null = null_distribution(time, flux, fit, CADENCE, CADENCE, 1200 / 86400, n_positions=150, rng=1)
    stats = false_alarm_statistics(fit['snr'], null, 20, duration)
    assert null['n_positions'] == 150
    assert stats['p_value'] < 0.02
    assert 1.0 <= stats['beta'] < 1.3
    red_time, red_flux = _light_curve(2e-3, [10.0], duration, sigma=5e-4, red=1.5e-3, seed=2)
    red_fit = fit_event(red_time, red_flux, 10.0, duration, CADENCE, CADENCE)
    red_null = null_distribution(red_time, red_flux, red_fit, CADENCE, CADENCE, 1200 / 86400, n_positions=150,
                                 rng=1)
    assert false_alarm_statistics(red_fit['snr'], red_null, 20, duration)['beta'] > 1.5


def test_sample_periods_matches_the_earth_and_roche_limit():
    earth_duration = 13.0 / 24
    periods = sample_periods(earth_duration, 0, 8.4e-5, 1.0, 0, 1.0, 0, b_max=1e-6, n_samples=100, rng=0)
    assert abs(np.median(periods) - 365) / 365 < 0.05
    wider = sample_periods(earth_duration, 0, 8.4e-5, 1.0, 0, 1.0, 0, b_max=0.9, n_samples=20000, rng=0)
    assert np.median(wider) > np.median(periods)
    a = 2.44 * R_SUN * ((M_SUN / (4 / 3 * np.pi * R_SUN ** 3)) / 5500) ** (1 / 3)
    assert abs(roche_period(1, 1) - 2 * np.pi * np.sqrt(a ** 3 / (G * M_SUN)) / 86400) < 1e-9


def test_classify_periods_uses_the_other_epochs():
    duration, depth = 2 / 24, 4e-3
    time, flux = _light_curve(depth, [5.0, 10.0], duration, days=12)
    keep = (time < 7.5) | (time > 8.5)
    time, flux = time[keep], flux[keep]
    epochs = epoch_grid_fits(time, flux, duration, CADENCE, CADENCE, 6 * duration)
    labels = classify_periods(np.array([5.0, 3.0, 3.0 + 1 / 3, 40.0]), 10.0, depth, 2.5e-4, epochs)
    # P=5: the other transit at 5.0; P=3: epoch 7.0 shows nothing; P=3.33: epochs fall on the gap
    # or beyond the data (6.67 is covered and flat, so it is excluded too); P=40: no other epoch.
    assert list(labels) == ['repeat', 'excluded', 'excluded', 'single']
    gap_only = classify_periods(np.array([2.0]), 10.0, depth, 2.5e-4,
                                epoch_grid_fits(time[time > 7], flux[time > 7], duration, CADENCE, CADENCE,
                                                6 * duration))
    assert list(gap_only) == ['single']  # its only epoch in range (8.0) falls on the gap


def test_injection_recovery_gives_realistic_errors():
    duration, depth = 1 / 24, 2.5e-3
    time, flux = _light_curve(depth, [10.0], duration, sigma=2e-3, seed=5)
    fit = fit_event(time, flux, 10.0, duration, CADENCE, CADENCE)
    errors = injection_recovery(time, flux, fit, CADENCE, CADENCE, 1200 / 86400, n_injections=120, rng=3)
    analytic_depth_err = fit['search']['depth_err'][fit['search']['best']]
    assert errors['n_injections'] == 120
    assert 0.7 < errors['depth_err'] / analytic_depth_err < 1.6
    assert errors['duration_err'] > 0.05 * fit['duration']
    assert abs(errors['depth_bias']) < 0.3


def test_duration_errors_are_at_least_half_a_grid_step():
    duration, depth = 3 / 24, 2e-2
    # a deep transit: every injection recovers the injected grid duration, robust scatter 0
    time, flux = _light_curve(depth, [10.0], duration, sigma=5e-4, seed=11)
    fit = fit_event(time, flux, 10.0, duration, CADENCE, CADENCE)
    errors = injection_recovery(time, flux, fit, CADENCE, CADENCE, 1200 / 86400, n_injections=40, rng=3)
    half_step = np.sqrt(fit['durations'][1] / fit['durations'][0]) - 1
    assert errors['duration_err'] >= 0.99 * half_step * fit['duration']


def test_alternative_models_tell_transits_from_steps_and_bump_dips():
    duration = 2 / 24
    time, flux = _light_curve(4e-3, [10.0], duration, sigma=1e-3, seed=7)
    fit = fit_event(time, flux, 10.0, duration, CADENCE, CADENCE)
    assert morphology_flags(alternative_models(time, flux, fit, CADENCE, CADENCE)) == []
    stepped = _light_curve(0, [], duration, sigma=1e-3, seed=8)[1]
    stepped[time > 10.0 - duration / 2] -= 4e-3
    step_fit = fit_event(time, stepped, 10.0, duration, CADENCE, CADENCE)
    assert alternative_models(time, stepped, step_fit, CADENCE, CADENCE)['step_ssr_ratio'] <= 1
    bumped = _light_curve(0, [], duration, sigma=1e-3, seed=9)[1]
    bumped += 4e-3 * box_fractions(time, [10.0 - 1.5 * duration], [2 * duration], CADENCE)[:, 0]
    bumped -= 2e-3 * box_fractions(time, [10.0], [duration], CADENCE)[:, 0]
    bump_fit = fit_event(time, bumped, 10.0, duration, CADENCE, CADENCE)
    assert 'bump_adjacent' in morphology_flags(alternative_models(time, bumped, bump_fit, CADENCE, CADENCE))


def test_null_false_alarm_extrapolates_below_the_empirical_floor():
    from exoml.santo.single_transits.fit import null_false_alarm
    rng = np.random.default_rng(0)
    nulls = rng.gumbel(4.0, 0.5, 300)
    far = null_false_alarm(9.0, nulls, bootstrap_samples=200)
    exact = -np.expm1(-np.exp(-(9.0 - 4.0) / 0.5))  # Gumbel survival function
    assert far['fap'] < 1 / 301 and far['fap_upper'] >= far['fap']
    assert 1 / 10 < far['fap_gumbel'] / exact < 10
    assert far['gumbel_rejected'] is False
    typical = null_false_alarm(4.0, nulls, bootstrap_samples=200)
    assert abs(typical['fap'] - np.mean(nulls >= 4.0)) < 0.08
    assert np.isnan(null_false_alarm(9.0, nulls[:10])['fap'])


def test_gev_follows_a_short_tail_that_the_gumbel_overestimates():
    from scipy import stats
    from exoml.santo.single_transits.fit import null_false_alarm
    shape = 0.2  # bounded tail, like the TESS nulls
    snr = stats.genextreme.isf(1e-3, shape, loc=3.0, scale=0.4)
    for seed in range(3):
        nulls = stats.genextreme.rvs(shape, loc=3.0, scale=0.4, size=300, random_state=seed)
        far = null_false_alarm(snr, nulls, bootstrap_samples=200)
        # the upper value lies between the true probability and the Gumbel one: the resamples whose
        # bounded GEV ends below the event use their Gumbel value
        assert far['fap_upper'] > 0.3e-3 and far['fap_upper'] < 3 * far['fap_gumbel'] and far['fap_gumbel'] > 3e-3
        assert not far['gev_beyond_endpoint']


def test_events_beyond_a_bounded_gev_get_the_gumbel_value():
    from scipy import stats
    from exoml.santo.single_transits.fit import null_false_alarm
    nulls = stats.genextreme.rvs(0.3, loc=3.0, scale=0.4, size=300, random_state=0)
    shape, loc, scale = stats.genextreme.fit(nulls)
    assert shape > 0
    far = null_false_alarm(loc + 1.5 * scale / shape, nulls, bootstrap_samples=100)
    assert far['gev_beyond_endpoint'] and far['fap'] == 0
    assert 0.5 * far['fap_gumbel'] < far['fap_upper'] < 2 * far['fap_gumbel']


def test_false_alarm_statistics_ignore_failed_null_searches():
    from exoml.santo.single_transits.fit import false_alarm_statistics
    rng = np.random.default_rng(1)
    snr_max = np.r_[rng.gumbel(4.0, 0.5, 100), np.zeros(50)]
    null = {'snr_max': snr_max, 'snr_fixed': np.r_[rng.normal(0, 1.2, 100), np.zeros(50)], 'n_positions': 150}
    significance = false_alarm_statistics(6.0, null, usable_days=20, duration_guess=0.1, bootstrap_samples=100)
    assert significance['n_null'] == 100 and significance['n_trials'] == 200
    assert significance['expected_false'] == significance['fap_upper'] * 200
    assert significance['expected_false_empirical'] == significance['p_value'] * 200
    assert 1.0 < significance['beta'] < 1.5


def test_transits_need_data_on_both_sides():
    from exoml.santo.single_transits.fit import transit_is_complete
    time = np.arange(0, 3, CADENCE)
    duration, max_gap = 0.1, 1200 / 86400
    assert transit_is_complete(time, 1.5, duration, max_gap)
    # a gap that ends right before the ingress leaves no baseline before it
    gapped = time[(time < 1.2) | (time > 1.44)]
    assert not transit_is_complete(gapped, 1.5, duration, max_gap)
    assert transit_is_complete(gapped, 1.6, duration, max_gap)
    # the light curve ends during the egress margin
    assert not transit_is_complete(time[time < 1.53], 1.5, duration, max_gap)


def test_grazing_geometry_needs_a_larger_companion_for_the_same_depth():
    from exoml.santo.single_transits.fit import covered_fraction, radius_ratio_from_depth
    assert np.isclose(covered_fraction(0.1, 0.0), 0.01)
    assert np.isclose(covered_fraction(0.1, 1.0), 0.005, rtol=0.1)
    assert covered_fraction(0.1, 1.2) == 0
    k = radius_ratio_from_depth(0.01, np.array([0.0, 0.95, 1.05, 1.5]), 0.3)
    assert np.isclose(k[0], 0.1, rtol=1e-6) and k[1] > 0.1 and k[2] > k[1] and np.isnan(k[3])


def test_grazing_samples_do_not_allow_any_period():
    # a 1 h transit around the Sun: the longest periods need ever larger grazing companions,
    # so the sampled periods stay bounded instead of diverging at b = 1 + k
    periods, b, k = sample_periods(1 / 24, 0, 5e-3, 1.0, 0, 1.0, 0, n_samples=20000, rng=0, return_impact=True)
    assert np.all(np.isfinite(periods)) and np.max(periods) < 1e4
    assert np.all(k <= 0.2 + 1e-9) and np.any(b > 1 - k)


def test_a_depth_beyond_the_companion_limit_keeps_its_central_geometries():
    # 29 ppt on a 1.4 solar-radius star needs k = 0.17 > 0.2 / 1.4: the limit is raised to sqrt(depth)
    periods = sample_periods(7.2 / 24, 0.27 / 24, 0.0289, 1.405, 0, 1.11, 0, n_samples=2000, rng=0)
    assert len(periods) > 1000 and np.median(periods) > 1


def test_a_dip_next_to_a_rise_of_its_size_is_a_level_change():
    from exoml.santo.single_transits.fit import adjacent_level_change
    duration = 2 / 24
    time, flux = _light_curve(4e-3, [10.0], duration, sigma=1e-3, seed=12)
    fit = fit_event(time, flux, 10.0, duration, CADENCE, CADENCE)
    clean = alternative_models(time, flux, fit, CADENCE, CADENCE)
    assert clean['level_change_ratio'] < 0.5 and 'level_change' not in morphology_flags(clean)
    # a brightening of the same size and about one duration wide right before the dip
    ramp = flux + 5e-3 * np.exp(-0.5 * ((time - (10.0 - 1.2 * duration)) / duration) ** 2)
    ramp_fit = fit_event(time, ramp, 10.0, duration, CADENCE, CADENCE)
    alternatives = alternative_models(time, ramp, ramp_fit, CADENCE, CADENCE)
    assert alternatives['level_change_kind'] == 'before' and 'level_change' in morphology_flags(alternatives)


def test_transits_need_a_duration_of_margin_to_the_segment_edges():
    from exoml.santo.single_transits.fit import transit_is_complete
    time = np.arange(0, 3, CADENCE)
    duration, max_gap = 0.1, 1200 / 86400
    # 0.75 durations of data before the ingress: enough baseline for the fit, too close to the edge
    assert not transit_is_complete(time, 0.125, duration, max_gap)
    assert transit_is_complete(time, 0.125, duration, max_gap, edge_margin=0.5)
    assert transit_is_complete(time, 0.2, duration, max_gap)
    # a downlink gap is a segment edge, a short gap is not
    segmented = time[(time < 1.0) | (time > 1.5)]
    assert not transit_is_complete(segmented, 1.62, duration, max_gap)
    assert transit_is_complete(segmented, 1.7, duration, max_gap)


def test_a_dip_among_oscillations_of_its_size_is_variability():
    duration = 2 / 24
    time, flux = _light_curve(0, [], duration, sigma=1e-3, seed=13)
    # a 5 h oscillation of 20 ppt peak to peak: its minimum looks like a 20 ppt dip
    pulsating = flux + 1e-2 * np.sin(2 * np.pi * (time - 10.0) / (5 / 24) + np.pi / 2)
    fit = fit_event(time, pulsating, 10.0 + 2.5 / 24, duration, CADENCE, CADENCE)
    alternatives = alternative_models(time, pulsating, fit, CADENCE, CADENCE)
    assert alternatives['variability_excess'] > 10 and 'variability' in morphology_flags(alternatives)
    clean_time, clean = _light_curve(4e-3, [10.0], duration, sigma=1e-3, seed=12)
    clean_fit = fit_event(clean_time, clean, 10.0, duration, CADENCE, CADENCE)
    assert 'variability' not in morphology_flags(alternative_models(clean_time, clean, clean_fit, CADENCE, CADENCE))


def test_compact_beta_measures_red_noise_of_long_events():
    from exoml.santo.single_transits.fit import compact_beta
    rng = np.random.default_rng(3)
    time = np.arange(0, 20, CADENCE)
    white = 1 + rng.normal(0, 1e-3, len(time))
    red = white + 1e-3 * np.convolve(rng.normal(0, 1, len(time)), np.ones(60) / np.sqrt(60), mode='same')
    for flux, low, high in ((white, 1.0, 1.3), (red, 1.5, 10)):
        fit = fit_event(time, flux - 3e-3 * box_fractions(time, [10.0], [6 / 24], CADENCE)[:, 0], 10.0, 6 / 24,
                        CADENCE, CADENCE)
        assert low <= compact_beta(time, flux, fit, CADENCE, CADENCE, 1200 / 86400) <= high
