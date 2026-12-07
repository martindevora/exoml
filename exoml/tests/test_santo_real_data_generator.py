import json
import os

import numpy as np
import pandas as pd

from exoml.santo.santo_generator import SantoArrayGenerator, SantoGenerator
from exoml.santo.santo_real_data_generator import DatasetConfig, InjectionConfig, SantoRealDataGenerator, \
    bin_light_curve, prepare_light_curve, sample_planets, semi_major_axis_rstar, split_of, transit_duration, transit_model

CADENCE = 120 / 86400


def _light_curve(days=27.0, gap=(13.0, 14.0), sigma=1e-3, seed=1):
    rng = np.random.default_rng(seed)
    time = 1000 + np.arange(0, days, CADENCE)
    time = time[(time < 1000 + gap[0]) | (time > 1000 + gap[1])]
    return time, 1 + rng.normal(0, sigma, len(time))


def test_prepare_normalizes_and_drops_invalid():
    time = np.array([3.0, 1.0, 2.0, np.nan, 4.0, 5.0])
    flux = np.array([200.0, 100.0, 100.0, 100.0, np.nan, 500.0])
    t, f = prepare_light_curve(time, flux)
    assert np.all(np.diff(t) > 0)
    assert np.all((f > 0) & (f < 2))
    assert list(t) == [1.0, 2.0, 3.0]


def test_duration_of_a_solar_twin_at_one_year():
    a = semi_major_axis_rstar(365.25, 1.0, 1.0)
    assert 210 < a < 220
    assert abs(transit_duration(365.25, a, 0.01, 0.0) * 24 - 13.1) < 0.3


def test_planets_have_a_transit_in_the_data_and_the_target_snr():
    time, flux = _light_curve()
    rng = np.random.default_rng(0)
    config = InjectionConfig(planets_probabilities=(0, 1, 0, 0))
    for _ in range(20):
        planets, sigma = sample_planets(time, flux, CADENCE, 1.0, 1.0, rng, config)
        assert len(planets) == 1
        planet = planets[0]
        assert time[0] <= planet['t0'] <= time[-1]
        assert planet['radius_ratio'] <= config.max_radius_ratio
        n_in = planet['duration_h'] / 24 / CADENCE
        snr = planet['radius_ratio'] ** 2 * config.limb_darkening_factor / sigma * np.sqrt(n_in)
        assert abs(snr / planet['snr_target'] - 1) < 0.05


def test_model_depth_and_tags():
    time, _ = _light_curve()
    planet = {'period': 300.0, 't0': 1005.0, 'radius_ratio': 0.1, 'a_rstar': semi_major_axis_rstar(300.0, 1, 1),
              'impact': 0.0, 'inclination': 90.0, 'duration_h': 0.0, 'u1': 0.0, 'u2': 0.0}
    planet['duration_h'] = transit_duration(300.0, planet['a_rstar'], 0.1, 0.0) * 24
    model = transit_model(time, [planet], CADENCE)
    assert abs(model.min() - 0.99) < 1e-4
    in_transit = (1 - model) > 1e-7
    assert abs(in_transit.sum() * CADENCE * 24 - planet['duration_h']) < 0.2


def test_windows_are_readable_by_the_training_generator(tmp_path):
    time, flux = _light_curve(days=10, gap=(5.0, 5.5))
    config = DatasetConfig(input_size=500, realizations=2, keep_negative_windows=1.0, write_csv=True,
                           injection=InjectionConfig(planets_probabilities=(0, 0, 1, 0), period_days=(1.0, 3.0)))
    generator = SantoRealDataGenerator(str(tmp_path), config, seed=3)
    written = generator.process('TIC 123', 'TESS', 's005', time, flux, 1.0, 4.44)
    assert written > 0 and generator.done('TIC 123', 'TESS', 's005')
    summary = generator.finalize()
    segments = pd.read_csv(tmp_path / 'segments.csv')
    assert summary['windows'] == len(segments) and (segments['positive_cadences'] > 0).any()
    assert set(segments['split']) == {split_of('TIC 123', 0.1, 0.1)}
    window = np.loadtxt(segments['name'].iloc[0], delimiter=',')
    assert window.shape == (4, 500)
    real = window[1] != 0
    assert np.all(window[3][~real] == 0) and np.all(window[2][~real] == 0)
    assert np.all(window[3][real] == ((1 - window[2][real]) > 1e-7))
    batch = SantoGenerator(str(tmp_path), list(segments['name']), input_size=500, batch_size=len(segments))
    (fluxes, cadences), tags = batch[0]
    assert np.all((fluxes >= 0) & (fluxes < 1))
    assert np.allclose(cadences, segments['cadence'] / 3600, rtol=1e-3)
    assert np.all((segments['cadence'] >= 120) & (segments['cadence'] <= 1800))
    train = pd.read_csv(tmp_path / f"{segments['split'].iloc[0]}_dataset.csv")
    assert list(train['name']) == list(segments['name'])
    assert json.load(open(tmp_path / 'provenance.json'))['seed'] == 3


def test_processing_is_reproducible(tmp_path):
    time, flux = _light_curve(days=6, gap=(3.0, 3.3))
    config = DatasetConfig(input_size=500, realizations=1, keep_negative_windows=1.0, write_csv=True)
    names = []
    for run in ('a', 'b'):
        generator = SantoRealDataGenerator(str(tmp_path / run), config, seed=7)
        generator.process('TIC 9', 'TESS', 's001', time, flux)
        generator.finalize()
        segments = pd.read_csv(tmp_path / run / 'segments.csv')
        names.append([os.path.basename(n) for n in segments['name']])
        if run == 'b':
            first = np.loadtxt(tmp_path / 'a' / segments['split'].iloc[0] / names[0][0], delimiter=',')
            second = np.loadtxt(segments['name'].iloc[0], delimiter=',')
            assert np.array_equal(first, second)
    assert names[0] == names[1]


def test_binning_means_and_drops_sparse_bins():
    time = np.arange(0, 1, 60 / 86400)
    values = np.vstack([np.ones(len(time)), time])
    keep = (time < 0.3) | (time > 0.31)
    t, v = bin_light_curve(time[keep], values[:, keep], 60 / 86400, 600 / 86400)
    assert np.allclose(v[0], 1)
    steps = np.round(np.diff(t) / (600 / 86400), 6)
    assert np.all(steps == np.round(steps)) and np.any(steps > 1)
    assert np.all(np.abs(v[1] - t) < 300 / 86400)
    t_same, v_same = bin_light_curve(time, values, 60 / 86400, 60.3 / 86400)
    assert t_same is time


def test_cadences_cover_the_range_from_a_fast_curve(tmp_path):
    time = 1000 + np.arange(0, 20, 20 / 86400)
    flux = 1 + np.random.default_rng(2).normal(0, 2e-3, len(time))
    config = DatasetConfig(input_size=500, realizations=6, keep_negative_windows=1.0, write_csv=True)
    generator = SantoRealDataGenerator(str(tmp_path), config, seed=1)
    generator.process('NGTSJ0001', 'NGTS', 'dr2', time, flux)
    generator.finalize()
    segments = pd.read_csv(tmp_path / 'segments.csv')
    cadences = segments.groupby('realization')['cadence'].first()
    assert len(cadences) >= 4 and cadences.min() >= 60 and cadences.max() <= 1800 and cadences.nunique() == len(cadences)
    for _, row in segments.groupby('realization').first().iterrows():
        window = np.loadtxt(row['name'], delimiter=',')
        real = window[1] != 0
        assert abs(np.median(window[0][real][1:]) * 86400 / row['cadence'] - 1) < 0.01


def test_packed_arrays_match_the_csv_windows_and_feed_training(tmp_path):
    time, flux = _light_curve(days=10, gap=(5.0, 5.5))
    config = DatasetConfig(input_size=500, realizations=2, keep_negative_windows=1.0, write_csv=True,
                           injection=InjectionConfig(planets_probabilities=(0, 1, 0, 0), period_days=(1.0, 3.0)))
    generator = SantoRealDataGenerator(str(tmp_path), config, seed=5)
    for star in ('TIC 1', 'TIC 2', 'TIC 3', 'TIC 4', 'TIC 5'):
        generator.process(star, 'TESS', 's001', time, flux)
    generator.finalize()
    segments = pd.read_csv(tmp_path / 'segments.csv')
    for split, rows in segments.groupby('split'):
        fluxes = np.load(tmp_path / f"{split}_flux.npy")
        tags = np.load(tmp_path / f"{split}_tags.npy")
        assert fluxes.dtype == np.float32 and tags.dtype == np.uint8 and len(fluxes) == len(rows)
        csv_batch = SantoGenerator(str(tmp_path), list(rows.sort_values('index')['name']), input_size=500,
                                   batch_size=len(rows))
        (csv_flux, csv_cadence), csv_tags = csv_batch[0]
        array_batch = SantoArrayGenerator(str(tmp_path), split, batch_size=len(rows), shuffle=False)
        (array_flux, array_cadence), array_tags = array_batch[0]
        assert np.allclose(csv_flux, array_flux, rtol=1e-6, atol=1e-7)
        assert np.allclose(csv_cadence, array_cadence, rtol=1e-6)
        assert np.array_equal(csv_tags, array_tags)
    shuffled = SantoArrayGenerator(str(tmp_path), 'train', batch_size=4, shuffle=True)
    first = shuffled.indexes.copy(); shuffled.on_epoch_end()
    assert len(shuffled) == (segments['split'] == 'train').sum() // 4 and not np.array_equal(first, shuffled.indexes)


def test_star_split_fractions():
    splits = pd.Series([split_of(f"TIC {i}", 0.1, 0.1) for i in range(20000)]).value_counts(normalize=True)
    assert abs(splits['test'] - 0.1) < 0.01 and abs(splits['validation'] - 0.1) < 0.01
    assert split_of('TIC 5', 0.1, 0.1) == split_of('TIC 5', 0.1, 0.1)


def test_evaluation_counts_transits_and_false_regions(tmp_path):
    from exoml.santo.santo_evaluation import evaluate_packed, runs

    assert runs(np.array([0, 1, 1, 0, 1], bool)) == [(1, 3), (4, 5)]

    class TagEcho:
        """Scores 0.9 on the tagged cadences of the batch (looked up by flux row) and on cadence 5 of every window."""
        def __init__(self, tags):
            self.tags, self.row = tags, 0

        def predict_on_batch(self, inputs):
            flux, _ = inputs
            out = self.tags[self.row:self.row + len(flux)].astype(float) * 0.9
            out[:, 5] = 0.9
            self.row += len(flux)
            return out

    time, flux = _light_curve(days=10, gap=(5.0, 5.5))
    config = DatasetConfig(input_size=500, realizations=2, keep_negative_windows=1.0, validation_fraction=0,
                           test_fraction=1.0, injection=InjectionConfig(planets_probabilities=(0, 1, 0, 0),
                                                                        period_days=(1.0, 3.0)))
    generator = SantoRealDataGenerator(str(tmp_path), config, seed=2)
    generator.process('TIC 7', 'TESS', 's001', time, flux)
    generator.finalize()
    tags = np.load(tmp_path / 'test_tags.npy')
    summary, transits, windows = evaluate_packed(TagEcho(tags), str(tmp_path), 'test', batch_size=3)
    overall = summary[summary['group'] == 'all'].iloc[0]
    assert len(transits) > 0 and overall['transit_recall'] == 1.0
    expected_false = len(tags) - int(np.sum(tags[:, 5] > 0))   # one false region per window at cadence 5
    assert windows['false_regions'].sum() == expected_false
    assert set(summary['group']) >= {'all', 'mission', 'cadence_bin', 'duration_bin'}


def test_array_generator_augmentation_keeps_tags_on_the_dip(tmp_path):
    size, rows = 200, 64
    flux = np.ones((rows, size), dtype=np.float32)
    tags = np.zeros((rows, size), dtype=np.uint8)
    flux[:, 50:60], tags[:, 50:60] = 0.99, 1
    flux[:, 150:170] = 0  # gap
    np.save(tmp_path / 'train_flux.npy', flux)
    np.save(tmp_path / 'train_tags.npy', tags)
    np.save(tmp_path / 'train_cadence.npy', np.full((rows, 1), 0.03, dtype=np.float32))
    generator = SantoArrayGenerator(str(tmp_path), 'train', batch_size=rows, shuffle=True, augment=True, seed=3)
    (augmented, _), augmented_tags = generator[0]
    augmented = augmented * 2
    data = augmented != 0
    dip = data & (augmented < 1)
    assert np.array_equal(dip, data & (augmented_tags > 0))
    starts = np.argmax(augmented_tags > 0, axis=1)
    assert len(np.unique(starts)) > 5  # shifted and reversed
    depths = 1 - augmented[augmented_tags > 0]
    assert depths.min() < 0.0095 and depths.max() > 0.0105  # scaled
