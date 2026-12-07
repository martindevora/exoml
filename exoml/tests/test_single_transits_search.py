"""The calibrated MORIARTY search of one star (exoml.santo.single_transits.search)."""
import hashlib
import os

import numpy as np
import pandas as pd
import pytest

from exoml.santo.SANTO import SANTO
from exoml.santo.single_transits import EVENT_COLUMNS, PASS_COLUMNS, StarParameters, calibrated_select_event, \
    decide, moriarty_model_path, network_threshold, search_star, segment_bounds
from exoml.santo.single_transits import search
from exoml.santo.single_transits.fit import box_fractions

CADENCE_S = 120
CADENCE = CADENCE_S / 86400
# what watson's SingleTransitEvent reads from a MORIARTY events table
WATSON_FIELDS = ('object_id', 't0', 'duration_h', 'depth_ppt', 'depth_err_ppt', 'snr_red', 'shape_dbic', 'max_score',
                 'background_fraction', 'background_flux_p', 'centroid_p', 'motion_depth_fraction', 'gap_distance_d',
                 'f_single', 'period', 'period_p16', 'period_p84', 'rp_earth', 'cadence_s', 'selection', 'status')


class _DipModel:
    """Fake SANTO: the score of a window position is 1 where the flux there is a dip of more than 2.5 ppt, else 0."""

    def predict_on_batch(self, inputs):
        fluxes, _ = inputs
        flux = np.asarray(fluxes) * 2
        return ((flux > 0.5) & (flux < 1 - 2.5e-3)).astype(float)


@pytest.fixture
def dip_model(monkeypatch):
    monkeypatch.setattr(SANTO, 'load_model', lambda self, model_dir, *a, **k: self.set_model(_DipModel()) or self)


def _light_curve(t0=1510.0, duration=3 / 24, depth=5e-3, days=20, sigma=5e-4, seed=0, gap=(1507.0, 1508.2)):
    rng = np.random.default_rng(seed)
    time = 1500 + np.arange(0, days, CADENCE)
    time = time[(time < gap[0]) | (time > gap[1])]   # a 1.2 d gap: two segments-worth of data, one segment
    flux = 1 + rng.normal(0, sigma, len(time))
    flux -= depth * box_fractions(time, [t0], [duration], CADENCE)[:, 0]
    return time, flux


@pytest.mark.integration
def test_search_star_finds_an_injected_transit(dip_model, tmp_path):
    time, flux = _light_curve()
    model = tmp_path / 'model.keras'
    model.write_bytes(b'fake')
    events = search_star(time, flux, star=StarParameters(1.0, 1.0, 0.05, 0.05), model_path=str(model),
                         object_id='TIC 1')
    assert set(WATSON_FIELDS) <= set(events.columns)
    assert list(events.columns[:len(EVENT_COLUMNS)]) == list(EVENT_COLUMNS)
    assert len(events) == 1, events[['t0', 'max_score', 'selection', 'status']]
    event = events.iloc[0]
    assert abs(event['t0'] - 1510.0) < 0.01
    assert abs(event['duration_h'] - 3) < 0.5
    assert abs(event['depth_ppt'] - 5) < 3 * event['depth_err_ppt']
    assert event['object_id'] == 'TIC 1' and event['cadence_s'] == pytest.approx(CADENCE_S, rel=1e-6)
    assert event['max_score'] == 1.0 and event['network_threshold'] == 0.9 and event['selection_threshold'] == 0.9
    assert event['selection'] == 'kept' and event['status'] == 'candidate' and event['characterized']
    assert event['snr_red'] > 5 and event['rp_earth'] > 0
    assert event['gap_distance_d'] > 0.5   # 2 d from the gap that ends at 1508.2
    assert all(event[column] for column in PASS_COLUMNS) and event['candidate']
    # the same chain with the scores given (no model): same event
    again = search_star(time, flux, star=StarParameters(1.0, 1.0, 0.05, 0.05), object_id='TIC 1',
                        scores=[(np.abs(time - 1510.0) < 1.5 / 24).astype(float)])
    assert again.iloc[0]['status'] == 'candidate'


@pytest.mark.integration
def test_search_star_reports_events_below_the_network_threshold_and_skips_low_scores():
    time, flux = _light_curve()
    scores = np.zeros(len(time))
    scores[np.abs(time - 1510.0) < 1.5 / 24] = 0.6   # reported (>= min_score 0.5), below the 0.9 network threshold
    scores[np.abs(time - 1503.0) < 1 / 24] = 0.4     # below min_score: not reported nor characterized
    events = search_star(time, flux, star=None, scores=[scores])
    assert len(events) == 1
    event = events.iloc[0]
    assert event['selection_threshold'] == 0.6 and event['selection'] == 'kept'
    assert not event['pass_network'] and not event['candidate']
    assert event['status'] == 'candidate'   # the network is not part of the characterization
    assert 'no_star' in event['flags'] and np.isnan(event['rp_earth'])


def test_events_rejected_at_every_threshold_are_not_characterized():
    time, flux = _light_curve()
    scores = np.zeros(len(time))
    scores[np.abs(time - 1500.05) < 1 / 24] = 0.95   # at the start: the +-3 duration window does not fit
    events = search_star(time, flux, scores=[scores])
    assert len(events) == 1
    event = events.iloc[0]
    assert event['selection'] == 'window' and event['status'] == 'not_characterized' and not event['characterized']
    assert not event['pass_rules'] and not event['candidate']
    assert np.isfinite(event['duration_h']) and np.isfinite(event['t0'])   # from the region
    assert event['gap_distance_d'] < 0.5 and not event['pass_gap']


def test_search_star_without_events_returns_the_columns():
    time, flux = _light_curve(depth=0)
    events = search_star(time, flux, scores=[np.zeros(len(time))])
    assert len(events) == 0 and list(events.columns[:len(EVENT_COLUMNS)]) == list(EVENT_COLUMNS)
    with pytest.raises(ValueError):
        search_star(time, flux, scores=[])


@pytest.mark.integration
def test_characterization_in_worker_processes_matches_one_process():
    time, flux = _light_curve()
    scores = np.zeros(len(time))
    scores[np.abs(time - 1510.0) < 1.5 / 24] = 0.95
    scores[np.abs(time - 1515.0) < 1 / 24] = 0.92
    one = search_star(time, flux, star=StarParameters(1.0, 1.0), scores=[scores], workers=1)
    two = search_star(time, flux, star=StarParameters(1.0, 1.0), scores=[scores], workers=2)
    assert len(one) == 2
    pd.testing.assert_frame_equal(one, two)


def test_segments_follow_the_calibration_cuts():
    time = np.concatenate([1500 + np.arange(300) * CADENCE,            # 300 cadences
                           1520 + np.arange(150) * CADENCE,            # > 10 d later, too short: dropped
                           1520 + 150 * CADENCE + 0.5 + np.arange(400) * 1800 / 86400])   # 0.5 d gap, new cadence
    bounds = segment_bounds(time)
    assert [(k, b - a) for k, a, b in bounds] == [(0, 300), (2, 400)]
    # a 1 d gap at the same cadence does not cut
    time = np.concatenate([1500 + np.arange(300) * CADENCE, 1502 + np.arange(300) * CADENCE])
    assert [(k, b - a) for k, a, b in segment_bounds(time)] == [(0, 600)]


def test_network_thresholds_by_cadence():
    assert network_threshold(120) == network_threshold(200) == network_threshold(600) == 0.9
    assert network_threshold(1800) == network_threshold(1200) == 0.55


def test_slow_cadences_reject_gaps_only_near_the_transit():
    cadence_s = 1800
    step = cadence_s / 86400
    time = 1500 + np.arange(400) * step
    t0, duration_points = time[200], 10
    # a 3.5 h gap inside the +-3 duration window but beyond +-1 duration
    gapped = np.delete(time, np.arange(225, 231))
    assert calibrated_select_event(gapped, t0, duration_points, cadence_s)[0] is None
    # at 120 s the same relative layout is rejected by the +-3 duration window
    fast = 1500 + np.arange(400) * CADENCE
    gapped_fast = np.delete(fast, np.arange(215, 245))   # one hour, above max(20 min, 0.15 x 20 min)
    assert calibrated_select_event(gapped_fast, fast[200], duration_points, CADENCE_S)[0] == 'gaps'
    # a gap within +-1 duration rejects at 1800 s too
    assert calibrated_select_event(np.delete(time, np.arange(203, 209)), t0, duration_points, cadence_s)[0] == 'gaps'
    # momentum dumps: at 1800 s only inside the transit
    assert calibrated_select_event(time, t0, duration_points, cadence_s, dump_times=[time[208]])[0] is None
    assert calibrated_select_event(time, t0, duration_points, cadence_s, dump_times=[time[203]])[0] == 'momentum_dump'


def test_decision_columns_on_crafted_events():
    base = {'max_score': 0.95, 'network_threshold': 0.9, 'selection': 'kept', 'status': 'candidate', 'snr_red': 6.0,
            'shape_dbic': 30.0, 'gap_distance_d': 1.0, 'background_fraction': np.nan, 'background_flux_p': np.nan}
    variants = {
        'all': {},
        'network': {'max_score': 0.85},
        'rules': {'selection': 'gaps'},
        'status': {'status': 'roche'},
        'snr_red': {'snr_red': 4.9},
        'shape': {'shape_dbic': 25.6},
        'shape_nan': {'shape_dbic': np.nan},
        'gap': {'gap_distance_d': 0.4},
        'background': {'background_fraction': 1.0, 'background_flux_p': 0.001},
        'background_large': {'background_fraction': 3.0, 'background_flux_p': 0.001},
        'background_unclear': {'background_fraction': 1.0, 'background_flux_p': 0.5},
        'slow': {'max_score': 0.6, 'network_threshold': 0.55},
    }
    table = decide(pd.DataFrame([{**base, **change} for change in variants.values()], index=list(variants)))
    expected_failure = {'network': 'pass_network', 'rules': 'pass_rules', 'status': 'pass_rules',
                        'snr_red': 'pass_snr_red', 'shape': 'pass_shape', 'gap': 'pass_gap',
                        'background': 'pass_background'}
    for name, row in table.iterrows():
        failing = [column for column in PASS_COLUMNS if not row[column]]
        assert failing == ([expected_failure[name]] if name in expected_failure else []), name
        assert row['candidate'] == (not failing)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def test_model_path_from_the_argument_and_the_environment(tmp_path, monkeypatch):
    model = tmp_path / 'm.keras'
    model.write_bytes(b'x')
    monkeypatch.delenv(search.MORIARTY_MODEL_ENV, raising=False)
    assert moriarty_model_path(str(model)) == str(model)
    with pytest.raises(FileNotFoundError):
        moriarty_model_path(str(tmp_path / 'missing.keras'))
    monkeypatch.setenv(search.MORIARTY_MODEL_ENV, str(model))
    assert moriarty_model_path() == str(model)
    monkeypatch.setenv(search.MORIARTY_MODEL_ENV, str(tmp_path / 'missing.keras'))
    with pytest.raises(FileNotFoundError, match=search.MORIARTY_MODEL_ENV):
        moriarty_model_path()


def test_model_is_downloaded_once_into_the_cache_and_checked(tmp_path, monkeypatch):
    monkeypatch.delenv(search.MORIARTY_MODEL_ENV, raising=False)
    calls = []

    def download(url, path):
        calls.append(url)
        with open(path, 'wb') as handle:
            handle.write(b'model bytes')

    monkeypatch.setattr(search, '_download', download)
    path = moriarty_model_path(cache_dir=str(tmp_path), sha256=_sha(b'model bytes'))
    assert path == os.path.join(str(tmp_path), search.MORIARTY_MODEL_TAG, search.MORIARTY_MODEL_FILE)
    assert open(path, 'rb').read() == b'model bytes' and calls == [search.MORIARTY_MODEL_URL]
    assert moriarty_model_path(cache_dir=str(tmp_path), sha256=_sha(b'model bytes')) == path
    assert len(calls) == 1   # the cached copy is used
    # a cached copy with another hash is downloaded again
    with open(path, 'wb') as handle:
        handle.write(b'corrupted')
    assert moriarty_model_path(cache_dir=str(tmp_path), sha256=_sha(b'model bytes')) == path and len(calls) == 2


def test_a_download_with_another_hash_is_deleted_and_raises(tmp_path, monkeypatch):
    monkeypatch.delenv(search.MORIARTY_MODEL_ENV, raising=False)
    monkeypatch.setattr(search, '_download', lambda url, path: open(path, 'wb').write(b'wrong'))
    with pytest.raises(RuntimeError, match='SHA256'):
        moriarty_model_path(cache_dir=str(tmp_path), sha256=_sha(b'right'))
    assert os.listdir(os.path.join(str(tmp_path), search.MORIARTY_MODEL_TAG)) == []


def test_the_release_model_constants():
    assert search.MORIARTY_MODEL_URL.endswith('/moriarty-model-1/SANTO_finetuned.keras')
    assert len(search.MORIARTY_MODEL_SHA256) == 64
