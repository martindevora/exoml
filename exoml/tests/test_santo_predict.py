import numpy as np
import pandas as pd
import pytest

from exoml.santo.SANTO import SANTO
from exoml.santo.santo_predict_generator import SantoPredictGenerator, fill_long_gaps, load_prediction_file

CADENCE = 120 / 86400


class _EchoModel:
    """Fake model whose output for every window position is the input flux there."""

    def __init__(self):
        self.batch_sizes = []

    def predict_on_batch(self, inputs):
        fluxes, cadences = inputs
        self.batch_sizes.append(len(fluxes))
        return np.asarray(fluxes) * 2


def _write_sherlock_lc(path, time, flux):
    pd.DataFrame({'time': time, 'flux': flux, 'flux_err': np.full(len(time), 1e-3)}).to_csv(path, index=False)


def _santo_with_echo_model():
    santo = SANTO()
    santo.load_model = lambda model_dir: santo.set_model(_EchoModel())
    return santo


def _legacy_aggregation(predictions, input_size):
    """Literal copy of the per-cadence aggregation of exoml <= 1.4.0."""
    half_window = input_size // 2
    left = np.linspace(0.1, 1.0, input_size // 2, endpoint=False)
    right = np.linspace(1.0, 0.1, input_size // 2)
    triangle_weights = np.concatenate([left, right])
    N = predictions.shape[0]
    final_preds = np.zeros(N)
    weight_sums = np.zeros(N)
    for i in range(N):
        js = np.arange(max(0, i - half_window), min(N, i + half_window))
        ks = half_window - (js - i)
        valid_mask = (ks >= 0) & (ks < input_size)
        js = js[valid_mask]
        ks = ks[valid_mask]
        final_preds[i] = np.sum(predictions[js, ks] * triangle_weights[ks])
        weight_sums[i] = np.sum(triangle_weights[ks])
    return final_preds / weight_sums


def test_accumulation_matches_legacy_aggregation():
    rng = np.random.default_rng(0)
    input_size = 20
    predictions = rng.random((57, input_size))
    scores = np.zeros(57)
    weight_sums = np.zeros(57)
    weights = SANTO.window_weights(input_size)
    for row_start in range(0, 57, 8):
        SANTO.accumulate_window_predictions(predictions[row_start:row_start + 8], row_start, input_size // 2,
                                            weights, scores, weight_sums)
    np.testing.assert_allclose(scores / weight_sums, _legacy_aggregation(predictions, input_size))


def test_fill_long_gaps_fills_only_long_gaps_with_zeros():
    time = np.concatenate([np.arange(0, 100) * CADENCE,
                           100 * CADENCE + 1.0 + np.arange(0, 100) * CADENCE])
    time = np.delete(time, [30, 31])  # short gap of two cadences
    flux = np.ones(len(time))
    filled_time, filled_flux, original_indexes = fill_long_gaps(time, flux, input_size=2500, min_gap_days=0.25)
    inserted = int(round(1.0 / CADENCE))
    assert len(filled_time) == len(time) + inserted
    np.testing.assert_array_equal(filled_time[original_indexes], time)
    np.testing.assert_array_equal(filled_flux[original_indexes], flux)
    gap_mask = np.ones(len(filled_flux), dtype=bool)
    gap_mask[original_indexes] = False
    assert np.all(filled_flux[gap_mask] == 0)
    np.testing.assert_allclose(np.diff(filled_time[97:97 + inserted + 4]), CADENCE, rtol=1e-6)


def test_fill_long_gaps_caps_very_long_gaps():
    time = np.concatenate([np.arange(0, 50) * CADENCE, 500 + np.arange(0, 50) * CADENCE])
    filled_time, _, original_indexes = fill_long_gaps(time, np.ones(100), input_size=20)
    assert len(filled_time) == 100 + 40
    assert original_indexes[50] == 50 + 40


def test_fill_long_gaps_uses_the_cadence_of_each_segment():
    long_cadence = 1800 / 86400
    time = np.concatenate([np.arange(0, 200) * long_cadence,
                           200 * long_cadence + 1.0 + np.arange(0, 100) * long_cadence,
                           1000 + np.arange(0, 3000) * CADENCE,
                           1000 + 3000 * CADENCE + 1.0 + np.arange(0, 100) * CADENCE])
    filled_time, _, original_indexes = fill_long_gaps(time, np.ones(len(time)), input_size=2500)
    inserted = np.diff(original_indexes) - 1
    assert inserted[199] == int(round(1.0 / long_cadence))
    assert inserted[299] == 2 * 2500
    assert inserted[3299] == int(round(1.0 / CADENCE))
    np.testing.assert_allclose(np.diff(filled_time[original_indexes[199]:original_indexes[200] + 1]),
                               long_cadence, rtol=1e-6)


def test_load_prediction_file_layouts(tmp_path):
    time = np.arange(0, 60) * CADENCE
    flux = np.linspace(0.99, 1.01, 60)
    _write_sherlock_lc(tmp_path / 'sherlock.csv', time, flux)
    content, time_key, flux_key, _ = load_prediction_file(str(tmp_path / 'sherlock.csv'), sherlock=True)
    np.testing.assert_allclose(content[time_key], time)
    np.testing.assert_allclose(content[flux_key], flux)
    pd.DataFrame({'time': time, 'flux': flux}).to_csv(tmp_path / 'indexed.csv')
    content, time_key, flux_key, _ = load_prediction_file(str(tmp_path / 'indexed.csv'))
    np.testing.assert_allclose(content[time_key], time)
    np.testing.assert_allclose(content[flux_key], flux)


def test_generator_yields_one_centered_window_per_cadence_without_mixing_files(tmp_path):
    input_size = 20
    for name, size in (('a.csv', 45), ('b.csv', 13)):
        _write_sherlock_lc(tmp_path / name, np.arange(0, size) * CADENCE, np.linspace(0.9, 1.1, size))
    generator = SantoPredictGenerator(str(tmp_path), ['a.csv', 'b.csv'], input_size=input_size, batch_size=16,
                                      sherlock=True)
    assert list(generator.generator_info_df['file_number']) == [0, 0, 0, 1]
    rows = 0
    for batch_index in range(len(generator)):
        (fluxes, cadences), _ = generator[batch_index]
        batch_info = generator.generator_info_df.iloc[batch_index]
        file = generator.files[int(batch_info['file_number'])]
        for item_index, row in enumerate(range(int(batch_info['row_start']), int(batch_info['row_end']))):
            assert fluxes[item_index][input_size // 2] == pytest.approx(file['flux'][row] / 2)
        np.testing.assert_allclose(cadences, CADENCE * 24)
        rows += len(fluxes)
    assert rows == 45 + 13


def test_predict_scores_every_cadence_and_maps_back_after_gap_filling(tmp_path):
    rng = np.random.default_rng(1)
    time = np.concatenate([np.arange(0, 3000) * CADENCE, 3000 * CADENCE + 0.5 + np.arange(0, 3000) * CADENCE])
    flux = 1 + rng.normal(0, 1e-3, len(time))
    _write_sherlock_lc(tmp_path / 'lc.csv', time, flux)
    _write_sherlock_lc(tmp_path / 'other.csv', time[:700], flux[:700] + 0.01)
    santo = _santo_with_echo_model()
    predictions, _, _ = santo.predict(str(tmp_path), ['lc.csv', 'other.csv'], 'unused', batch_size=256,
                                      sherlock=True)
    assert len(predictions['lc.csv']) == len(time)
    np.testing.assert_allclose(predictions['lc.csv'], flux, rtol=1e-12)
    np.testing.assert_allclose(predictions['other.csv'], flux[:700] + 0.01, rtol=1e-12)
    single, _, _ = _santo_with_echo_model().predict(str(tmp_path), ['lc.csv'], 'unused', batch_size=256,
                                                    sherlock=True)
    np.testing.assert_array_equal(single['lc.csv'], predictions['lc.csv'])


def test_predict_windows_see_zeros_inside_gaps_only_when_filling(tmp_path):
    input_size = 20
    time = np.concatenate([np.arange(0, 30) * CADENCE, 30 * CADENCE + 0.5 + np.arange(0, 30) * CADENCE])
    _write_sherlock_lc(tmp_path / 'lc.csv', time, np.ones(60))
    filled = SantoPredictGenerator(str(tmp_path), ['lc.csv'], input_size=input_size, batch_size=64, sherlock=True)
    legacy = SantoPredictGenerator(str(tmp_path), ['lc.csv'], input_size=input_size, batch_size=64, sherlock=True,
                                   fill_gaps=False)
    (filled_fluxes, _), _ = filled[0]
    (legacy_fluxes, _), _ = legacy[0]
    last_before_gap = filled.files[0]['original_indexes'][29]
    assert np.all(filled_fluxes[last_before_gap][input_size // 2 + 1:] == 0)
    assert np.all(legacy_fluxes[29][input_size // 2:] == 0.5)


def test_strided_windows_cover_every_cadence_and_match_a_constant_model(tmp_path):
    from exoml.santo.santo_predict_generator import SantoPredictGenerator
    n = 503
    time = np.arange(n) * CADENCE
    import pandas as pd
    pd.DataFrame({'time': time, 'flux': np.ones(n), 'tags': np.zeros(n)}).to_csv(tmp_path / 'a.csv')
    generator = SantoPredictGenerator(str(tmp_path), ['a.csv'], input_size=40, step_size=7, batch_size=16)
    centers = generator.files[0]['centers']
    assert centers[0] == 0 and centers[-1] == len(generator.files[0]['time']) - 1 and np.all(np.diff(centers) <= 7)
    scores = np.zeros(len(generator.files[0]['time']))
    weight_sums = np.zeros(len(scores))
    weights = SANTO.window_weights(40)
    windows = 0
    for index in range(len(generator)):
        (fluxes, _), _ = generator[index]
        info = generator.generator_info_df.iloc[index]
        batch_centers = centers[int(info['row_start']):int(info['row_end'])]
        assert len(batch_centers) == len(fluxes)
        SANTO.accumulate_window_predictions(np.full((len(fluxes), 40), 0.3), batch_centers, 20, weights, scores,
                                            weight_sums)
        windows += len(fluxes)
    assert windows == len(centers) and np.all(weight_sums > 0)
    np.testing.assert_allclose(scores / weight_sums, 0.3)


def test_vectorized_windows_match_the_loop(tmp_path):
    import pandas as pd
    from exoml.santo.santo_predict_generator import SantoPredictGenerator
    rng = np.random.default_rng(3)
    time = np.sort(rng.uniform(0, 3, 900))
    time = np.concatenate([time, 4 + np.arange(300) * CADENCE])
    flux = 1 + rng.normal(0, 1e-3, len(time))
    pd.DataFrame({'time': time, 'flux': flux, 'tags': 0}).to_csv(tmp_path / 'a.csv')
    fast = SantoPredictGenerator(str(tmp_path), ['a.csv'], input_size=64, step_size=3, batch_size=50)
    slow = SantoPredictGenerator(str(tmp_path), ['a.csv'], input_size=64, step_size=3, batch_size=50)
    slow.smooth = True   # forces the per-window loop; the smoothing itself is skipped below
    import exoml.santo.santo_predict_generator as module
    original = module.savgol_filter
    module.savgol_filter = lambda data, *args: data
    try:
        for index in range(len(fast)):
            (f_fluxes, f_cadences), _ = fast[index]
            (s_fluxes, s_cadences), _ = slow[index]
            np.testing.assert_allclose(f_fluxes, s_fluxes)
            np.testing.assert_allclose(f_cadences, s_cadences)
    finally:
        module.savgol_filter = original
