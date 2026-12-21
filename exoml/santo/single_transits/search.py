"""
The calibrated MORIARTY single-transit search of one light curve, in one call (:func:`search_star`).

It reproduces, for one star, the chain of the catalogue search of the MORIARTY paper (calibration repository
``moriarty-calibration``, ``stcal.catalog_search`` and the v2 steps it runs):

1. **Segments** (``stcal.v2_segments.segment_star``): the light curve is cut where the data stop for more than 10 d or
   where the cadence changes across a gap of more than 0.3 d; pieces shorter than 200 cadences are dropped.
2. **Network scores** (``stcal.v2_predict``): the fine-tuned SANTO model scores every cadence of each segment
   (:meth:`exoml.santo.SANTO.SANTO.predict` with ``step_size=10`` and the gaps filled), stored as float32.
3. **Regions** (``stcal.v2_regions.segment_regions`` and ``stcal.regions.score_regions``): runs of cadences with score
   >= 0.30, and for every threshold of the grid 0.30, 0.35, ..., 0.95 the sub-region above it that holds the highest
   score, with the local t0, duration and S/N.
4. **A priori selection** (``stcal.v2_events.scaled_select_event``, decisions 21 and 28): known transits, window, gaps
   and momentum dumps, applied to the sub-region of every threshold of the grid.
5. **Characterization** (``stcal.v2_events.process_region``): :func:`characterization.characterize_event` with the
   calibration settings (:data:`CHARACTERIZATION`), once per region kept at any threshold of the grid, from the region
   at the lowest threshold.
6. **Decision** (``stcal.catalog_search.candidates``, decisions 24, 25, 26 and 29): the network threshold of the
   cadence, kept by the selection at that threshold, status ``candidate``, S/N_red >= 5, transit shape >= 25.64, the
   gap veto (decision 25) and the background veto (decision 26). The background is always fitted within two durations
   of the mid-time (:data:`vetting.COMPACT_SERIES`); the catalogue search of the paper did so only when the window of
   the flux fit did not fit.

Not applied (they need many stars observed at the same time, so they do not exist for one star): the shared-time veto
of decision 13 (at least 4 stars with a region within 0.02 d) and the shared-time excess veto of decision 30. The
catalogue search applied both; a single-star search can therefore keep an event that the catalogue would have removed
as an instrumental event common to many stars.

Every event whose network maximum score is at least ``min_score`` is returned, with one boolean column per mandatory
filter (``pass_network``, ``pass_rules``, ``pass_snr_red``, ``pass_shape``, ``pass_gap``, ``pass_background``) and
``candidate``, the conjunction of all of them, as in the paper. SHERLOCK shows ``pass_network`` as a warning rather
than a failure (its user decision): an event below the calibrated network threshold is still reported.

The model is the fine-tuned SANTO of the paper; :func:`moriarty_model_path` finds it (explicit path, the environment
variable ``EXOML_MORIARTY_MODEL`` or a download, checked by SHA256, of the asset of the exoml release
``moriarty-model-1`` into ``~/.exoml/models/moriarty-model-1/``).
"""
import hashlib
import logging
import multiprocessing
import os
import shutil
import tempfile
import urllib.request
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from exoml.santo.single_transits.characterization import CharacterizationOptions, StarParameters, \
    characterize_event, event_seed
from exoml.santo.single_transits.ephemerides import known_transits_mask
from exoml.santo.single_transits.regions import boolean_regions, local_transit_statistics
from exoml.santo.single_transits.selection import default_max_gap_s, has_gaps, has_momentum_dump, \
    momentum_dump_times, select_event

# --- model distribution (user decision: an asset of the exoml GitHub release moriarty-model-1) ---
MORIARTY_MODEL_TAG = 'moriarty-model-1'
MORIARTY_MODEL_FILE = 'SANTO_finetuned.keras'
MORIARTY_MODEL_URL = f"https://github.com/martindevora/exoml/releases/download/{MORIARTY_MODEL_TAG}/{MORIARTY_MODEL_FILE}"
# sha256 of ft_ngts15_frac0.5_2026-11-23/SANTO_finetuned.keras, the model of the calibration (settings v2_predict)
MORIARTY_MODEL_SHA256 = 'b34193a71b1e276fcd78a2f9f4e923153046c6703f827aa7a1c2f7442bc7076c'
MORIARTY_MODEL_ENV = 'EXOML_MORIARTY_MODEL'
DEFAULT_CACHE_DIR = os.path.join('~', '.exoml', 'models')

# --- segments (stcal.v2_segments) ---
MIN_SEGMENT_CADENCES = 200        # v2.min_segment_cadences
MAX_GAP_DAYS = 10.0               # a new segment after 10 d without data (TESS; Kepler short cadence used 0.4 d)
MIN_CADENCE_GAP_DAYS = 0.3        # ... or after a gap > 0.3 d across which the cadence changes
CADENCE_CHANGE = 0.2              # by more than 20 % (running median of WINDOW_STEPS steps at each side)
CADENCE_WINDOW_STEPS = 50

# --- network scores (stcal.v2_predict, settings v2_predict) ---
STEP_SIZE = 10                    # cadences between window centres; every cadence covered by 250 windows
INPUT_SIZE = 2500                 # SANTO.predict default window
BATCH_SIZE = 1024

# --- regions (stcal.v2_regions, stcal.regions) ---
THRESHOLD_GRID = tuple(np.round(np.arange(0.30, 0.95 + 1e-9, 0.05), 2))   # v2_regions.V2_THRESHOLDS
WINDOW_FACTOR = 3
ZERO_EPSILON = 1e-7

# --- a priori selection (stcal.events, stcal.v2_events.scaled_select_event) ---
TOLERANCE_DAYS = 0.1
HALF_WINDOW_FACTOR = 3
GAP_FRACTION = 0.15               # decision 21: a gap rejects only above max(20 min, 2 cadences, 0.15 x duration)
DUMP_HALF_DURATIONS = 1.0         # decision 21: a momentum dump rejects only within +-1 duration of t0
SLOW_CADENCE_S = 1500             # decision 28: for 1800 s data
SLOW_GAP_DURATIONS = 1.0          # decision 28: a gap rejects only within +-1 duration of t0
SLOW_DUMP_DURATIONS = 0.5         # decision 28: a momentum dump rejects only inside the transit

# --- characterization (stcal.events.CHARACTERIZATION + settings v2_events.fap_bootstrap_samples) ---
CHARACTERIZATION = {'extent_threshold': 0.2, 'min_max_duration_days': 0.0, 'known_transit_tolerance_days': TOLERANCE_DAYS,
                    'null_positions': 300, 'injections': 100, 'period_samples': 20000, 'b_max': None,
                    'auxiliary_false_flag_rate': 0.01, 'fap_bootstrap_samples': 0}

# --- decision (stcal.catalog_search.THRESHOLDS, stcal.gap_veto, stcal.background_veto) ---
FAST_NETWORK_THRESHOLD = 0.90     # decision 24: TESS 120 s and FFI 200 s / 600 s
SLOW_NETWORK_THRESHOLD = 0.55     # decision 29: 1800 s (own budget of surrogate false alarms, stricter fold)
SLOW_NETWORK_CADENCE_S = 1200     # cadences >= 1200 s take the slow threshold
MIN_SNR_RED = 5.0                 # decision 24
MIN_SHAPE_DBIC = 25.63629379845367   # decision 24 (stricter fold of decision 22)
GAP_VETO_DAYS = 0.5               # decision 25: transit within 0.5 d of a gap >= 0.5 d or of a segment edge
GAP_VETO_MIN_GAP_DAYS = 0.5
BACKGROUND_MIN_FRACTION = 0.5     # decision 26: background rise between 0.5 and 1.5 depths
BACKGROUND_MAX_FRACTION = 1.5
BACKGROUND_MAX_P = 0.01           # decision 26: and a clear rise (background_flux_p < 0.01)

PASS_COLUMNS = ('pass_network', 'pass_rules', 'pass_snr_red', 'pass_shape', 'pass_gap', 'pass_background')
EVENT_COLUMNS = ('object_id', 't0', 'duration_h', 'depth_ppt', 'depth_err_ppt', 'snr_red', 'shape_dbic', 'max_score',
                 'cadence_s', 'background_fraction', 'background_flux_p', 'centroid_p', 'motion_depth_fraction',
                 'gap_distance_d', 'f_single', 'period', 'period_p16', 'period_p84', 'rp_earth', 'selection', 'status',
                 'flags') + PASS_COLUMNS + ('candidate', 'network_threshold', 'selection_threshold', 'characterized',
                                            'segment', 'segment_start', 'segment_end', 't0_region',
                                            'duration_points', 'snr_region')


# ---------------------------------------------------------------------------------------------------------- model path
def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url, path):
    """Downloads ``url`` into ``path`` (replaced in tests)."""
    with urllib.request.urlopen(url, timeout=60) as response, open(path, 'wb') as handle:
        shutil.copyfileobj(response, handle)


def moriarty_model_path(model_path=None, cache_dir=None, url=MORIARTY_MODEL_URL, sha256=MORIARTY_MODEL_SHA256):
    """
    Path of the fine-tuned SANTO model of the MORIARTY search.

    In order: ``model_path`` when given; the environment variable ``EXOML_MORIARTY_MODEL``; the cached copy in
    ``<cache_dir>/moriarty-model-1/SANTO_finetuned.keras`` (``cache_dir`` defaults to ``~/.exoml/models``) when its
    SHA256 is the expected one; otherwise the asset of the exoml release ``moriarty-model-1`` is downloaded there
    (written to a temporary file, checked, then renamed, so an interrupted download leaves nothing behind). An explicit
    path or the environment variable is used as given (it may be another model), and must exist.

    Raises
    ------
    FileNotFoundError
        The explicit path or the environment variable names a missing file.
    RuntimeError
        The downloaded file has another SHA256 (it is deleted).
    """
    explicit = model_path or os.environ.get(MORIARTY_MODEL_ENV)
    if explicit:
        explicit = os.path.expanduser(str(explicit))
        if not os.path.exists(explicit):
            source = 'model_path' if model_path else MORIARTY_MODEL_ENV
            raise FileNotFoundError(f"MORIARTY model not found at {explicit} ({source})")
        return explicit
    directory = os.path.join(os.path.expanduser(cache_dir or DEFAULT_CACHE_DIR), MORIARTY_MODEL_TAG)
    target = os.path.join(directory, MORIARTY_MODEL_FILE)
    if os.path.exists(target):
        if _sha256(target) == sha256:
            return target
        logging.warning(f"{target} has another SHA256 than {MORIARTY_MODEL_TAG}: downloading it again")
        os.remove(target)
    os.makedirs(directory, exist_ok=True)
    handle, partial = tempfile.mkstemp(prefix=f".{MORIARTY_MODEL_FILE}.", suffix='.part', dir=directory)
    os.close(handle)
    try:
        logging.info(f"Downloading the MORIARTY model from {url}")
        _download(url, partial)
        found = _sha256(partial)
        if found != sha256:
            raise RuntimeError(f"The MORIARTY model downloaded from {url} has SHA256 {found}, expected {sha256}: "
                               f"deleted. Download it by hand and pass model_path or set {MORIARTY_MODEL_ENV}.")
        os.replace(partial, target)
    finally:
        if os.path.exists(partial):
            os.remove(partial)
    return target


# ------------------------------------------------------------------------------------------------------------ segments
def cut_points(time, max_gap_days=MAX_GAP_DAYS, min_cadence_gap_days=MIN_CADENCE_GAP_DAYS,
               cadence_change=CADENCE_CHANGE, window=CADENCE_WINDOW_STEPS):
    """
    Indexes where a new segment starts: gaps > ``max_gap_days``, or gaps > ``min_cadence_gap_days`` across which the
    local cadence (running median of ``window`` steps on each side) changes by more than ``cadence_change``.
    Port of ``stcal.v2_segments.cut_points``.
    """
    steps = np.diff(time)
    if len(steps) == 0:
        return np.array([], dtype=int)
    before = pd.Series(steps).rolling(window, min_periods=1).median().to_numpy()
    after = pd.Series(steps[::-1]).rolling(window, min_periods=1).median().to_numpy()[::-1]
    before = np.r_[before[:1], before[:-1]]
    after = np.r_[after[1:], after[-1:]]
    change = np.abs(before / np.maximum(after, 1e-12) - 1) > cadence_change
    return np.flatnonzero((steps > max_gap_days) | ((steps > min_cadence_gap_days) & change)) + 1


def segment_bounds(time, min_cadences=MIN_SEGMENT_CADENCES, max_gap_days=MAX_GAP_DAYS):
    """
    ``(k, start, end)`` of every segment of ``time`` (sorted) with at least ``min_cadences`` cadences; ``k`` counts the
    dropped pieces too, as the file names of ``stcal.v2_segments.segment_star``.
    """
    edges = np.r_[0, cut_points(np.asarray(time, dtype=float), max_gap_days=max_gap_days), len(time)]
    return [(k, int(a), int(b)) for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])) if b - a >= min_cadences]


def clean_light_curve(time, flux):
    """
    The cadences the search uses, sorted by time: finite time and flux, 0 < flux < 2 (SANTO reads flux / 2 in [0, 1)),
    duplicated times dropped (the first kept), as ``stcal.full_lcs`` builds the catalogue light curves.
    """
    time = np.asarray(time, dtype=float)
    flux = np.asarray(flux, dtype=float)
    keep = np.isfinite(time) & np.isfinite(flux) & (flux > 0) & (flux < 2)
    frame = pd.DataFrame({'time': time[keep], 'flux': flux[keep]}).sort_values('time', kind='stable')
    frame = frame.drop_duplicates('time').reset_index(drop=True)
    return frame['time'].to_numpy(), frame['flux'].to_numpy()


def network_threshold(cadence_s):
    """Calibrated network threshold of a cadence: 0.90 below 1200 s (decision 24), 0.55 from 1200 s (decision 29)."""
    return SLOW_NETWORK_THRESHOLD if cadence_s >= SLOW_NETWORK_CADENCE_S else FAST_NETWORK_THRESHOLD


def threshold_key(threshold):
    return f"t{int(round(threshold * 100)):03d}"


# -------------------------------------------------------------------------------------------------------------- scores
def predict_scores(segments, model_path, batch_size=BATCH_SIZE, step_size=STEP_SIZE):
    """
    SANTO scores per cadence of each ``(time, flux)`` segment, as ``stcal.v2_predict``: every segment is written as the
    CSV the calibration predicted (index, time, flux, label), :meth:`SANTO.predict` runs once over all of them (one
    model load; batches never mix files, so each score is the one of a separate call), and the scores are rounded to
    float32 as the calibration stored them.
    """
    from exoml.santo.SANTO import SANTO
    if not segments:
        return []
    with tempfile.TemporaryDirectory(prefix='moriarty_segments_') as directory:
        files = []
        for number, (time, flux) in enumerate(segments):
            name = f"segment_{number:03d}.csv"
            pd.DataFrame({'time': time, 'flux': flux, 'label': 0}).to_csv(os.path.join(directory, name))
            files.append(name)
        predictions, _, _ = SANTO().predict(directory, files, model_path, batch_size=batch_size, tagged_data=False,
                                            step_size=step_size)
    return [predictions[name].astype(np.float32).astype(float) for name in files]


# ------------------------------------------------------------------------------------------------------------- regions
def score_regions(time, flux, scores, exclude_mask=None, thresholds=THRESHOLD_GRID):
    """
    One entry per region at ``thresholds[0]``: ``t0``, ``duration_points``, ``snr``, ``max_score``, ``start``, ``end``
    and ``by_threshold`` ({key: None or the same values of the sub-region above that threshold that holds the highest
    score, plus ``n_regions``}). Port of ``stcal.regions.score_regions``.
    """
    def statistics(start, end):
        stats = local_transit_statistics(time, flux, start, end, window_factor=WINDOW_FACTOR,
                                         exclude_mask=exclude_mask, zero_epsilon=ZERO_EPSILON)
        return {'t0': stats['t0'], 'duration_points': int(end - start), 'snr': stats['snr'],
                'depth': stats['depth'], 'max_score': float(np.max(scores[start:end])), 'start': int(start),
                'end': int(end)}

    events = []
    for start, end in boolean_regions(scores >= thresholds[0]):
        event = statistics(start, end)
        peak = start + int(np.argmax(scores[start:end]))
        by_threshold = {}
        for threshold in thresholds:
            if scores[peak] < threshold:
                by_threshold[threshold_key(threshold)] = None
                continue
            sub_regions = [(start + s, start + e) for s, e in boolean_regions(scores[start:end] >= threshold)]
            s, e = next((s, e) for s, e in sub_regions if s <= peak < e)
            by_threshold[threshold_key(threshold)] = {**statistics(s, e), 'n_regions': len(sub_regions)}
        event['by_threshold'] = by_threshold
        events.append(event)
    return events


# ----------------------------------------------------------------------------------------------------------- selection
def calibrated_select_event(time, t0, duration_points, cadence_s, known_transits=(), dump_times=None, snr=None,
                            tolerance_days=TOLERANCE_DAYS, half_window_factor=HALF_WINDOW_FACTOR, max_gap_s=None):
    """
    The a priori selection of the calibration: :func:`selection.select_event` with the gap and momentum dump rules
    relative to the event (decision 21: a gap within +-3 durations rejects only above max(20 min, 2 cadences, 0.15 x
    duration); a dump only within +-1 duration of t0) and, for cadences >= 1500 s (decision 28), the gap rule within
    +-1 duration and the dump rule inside the transit (+-0.5 duration). It only relaxes :func:`selection.select_event`.
    Port of ``stcal.v2_events.scaled_select_event``. Same arguments and result as :func:`selection.select_event`.
    """
    reason, window = select_event(time, t0, duration_points, cadence_s, known_transits, dump_times=dump_times, snr=snr,
                                  tolerance_days=tolerance_days, half_window_factor=half_window_factor,
                                  max_gap_s=max_gap_s)
    if reason not in ('gaps', 'momentum_dump'):
        return reason, window
    t0_index, min_index, max_index = window
    slow = cadence_s >= SLOW_CADENCE_S
    if slow:
        half = int(np.ceil(duration_points * SLOW_GAP_DURATIONS))
        min_index, max_index = max(t0_index - half, 0), min(t0_index + half + 1, len(time))
    base = default_max_gap_s(cadence_s) if max_gap_s is None else max_gap_s
    if has_gaps(time[min_index:max_index], cadence_s, max(base, GAP_FRACTION * duration_points * cadence_s)):
        return 'gaps', window
    if dump_times is not None:
        half = int(np.ceil(duration_points * (SLOW_DUMP_DURATIONS if slow else DUMP_HALF_DURATIONS)))
        lo, hi = max(t0_index - half, 0), min(t0_index + half, len(time) - 1)
        if has_momentum_dump(time[lo], time[hi], dump_times):
            return 'momentum_dump', window
    return None, window


# ------------------------------------------------------------------------------------------------------------- vetoes
def gap_edges(time, min_gap=GAP_VETO_MIN_GAP_DAYS):
    """Times where the data resume (segment start or after a gap >= ``min_gap``) and where they stop."""
    time = np.sort(np.asarray(time, dtype=float)[np.isfinite(time)])
    jumps = np.flatnonzero(np.diff(time) >= min_gap)
    return np.concatenate([[time[0]], time[jumps + 1]]), np.concatenate([time[jumps], [time[-1]]])


def gap_distance(segment_time, t0, duration_h, min_gap=GAP_VETO_MIN_GAP_DAYS):
    """
    Distance in days from the transit (t0 +- half the duration; no duration counts as 0) to the nearest gap edge or
    segment edge of ``segment_time``, on either side (decision 25; ``stcal.gap_veto.distances``, side ``any``). NaN
    when t0 is unknown.
    """
    if t0 is None or not np.isfinite(t0):
        return np.nan
    starts, ends = gap_edges(segment_time, min_gap)
    half = (duration_h if duration_h is not None and np.isfinite(duration_h) else 0.0) / 48
    ingress, egress = t0 - half, t0 + half
    previous, following = starts[starts <= ingress], ends[ends >= egress]
    a = ingress - previous.max() if len(previous) else np.inf
    b = following.min() - egress if len(following) else np.inf
    return float(min(a, b))


def passes(values, threshold, sense='min'):
    """Whether each value passes a threshold; NaN passes, as in ``stcal.catalog_search.passes``."""
    values = pd.to_numeric(pd.Series(values), errors='coerce')
    return (values.isna() | (values >= threshold if sense == 'min' else values <= threshold)).to_numpy()


def background_keep(fraction, p_value):
    """False where the SPOC background made the dip (decision 26): 0.5 < fraction < 1.5 and p < 0.01; NaN passes."""
    fraction = pd.to_numeric(pd.Series(fraction), errors='coerce').to_numpy()
    p_value = pd.to_numeric(pd.Series(p_value), errors='coerce').to_numpy()
    return ~((fraction > BACKGROUND_MIN_FRACTION) & (fraction < BACKGROUND_MAX_FRACTION) & (p_value < BACKGROUND_MAX_P))


def decide(events):
    """
    Adds the pass columns of the calibrated decision to an events table (``stcal.catalog_search.candidates`` for one
    star): ``pass_network`` (max_score >= network_threshold), ``pass_rules`` (selection 'kept' at that threshold and
    status 'candidate'), ``pass_snr_red`` (>= 5), ``pass_shape`` (shape_dbic >= 25.64), ``pass_gap`` (gap_distance_d
    >= 0.5 d or unknown), ``pass_background`` (decision 26) and ``candidate`` (all of them). S/N_red, the shape and the
    gap distance pass when NaN, as in the calibration.
    """
    events = events.copy()
    if len(events) == 0:
        for column in PASS_COLUMNS + ('candidate',):
            events[column] = pd.Series(dtype=bool)
        return events
    score = pd.to_numeric(events['max_score'], errors='coerce').to_numpy()
    events['pass_network'] = np.isfinite(score) & (score >= events['network_threshold'].to_numpy(dtype=float))
    events['pass_rules'] = (events['selection'].astype(str) == 'kept').to_numpy() & \
        (events['status'].astype(str) == 'candidate').to_numpy()
    events['pass_snr_red'] = passes(events['snr_red'], MIN_SNR_RED)
    events['pass_shape'] = passes(events['shape_dbic'], MIN_SHAPE_DBIC)
    distance = pd.to_numeric(events['gap_distance_d'], errors='coerce').to_numpy()
    events['pass_gap'] = ~(distance < GAP_VETO_DAYS)
    events['pass_background'] = background_keep(events['background_fraction'], events['background_flux_p'])
    events['candidate'] = np.logical_and.reduce([events[column].to_numpy(dtype=bool) for column in PASS_COLUMNS])
    return events


# ------------------------------------------------------------------------------------------------------- the search
def _physical_star(star):
    """``star`` when its radius and mass are finite and positive (``stcal.catalog_search.segments``), else None."""
    if star is None:
        return None
    if not isinstance(star, StarParameters):
        star = StarParameters(**dict(star))
    if np.isfinite(star.radius) and np.isfinite(star.mass) and star.radius > 0 and star.mass > 0:
        errors = [0.0 if e is None or not np.isfinite(e) else e for e in (star.radius_err, star.mass_err)]
        return StarParameters(radius=star.radius, mass=star.mass, radius_err=errors[0], mass_err=errors[1])
    return None


def _auxiliary(lc_data):
    from exoml.santo.single_transits.vetting import auxiliary_from_lc_data
    if lc_data is None:
        return None, None
    auxiliary = auxiliary_from_lc_data(lc_data)
    dumps = momentum_dump_times(np.asarray(lc_data['time']), np.asarray(lc_data['quality'])) \
        if 'quality' in lc_data else None
    return auxiliary, dumps


def _characterize(job):
    """One characterization (picklable for the process pool)."""
    try:
        characterized = characterize_event(job['time'], job['flux'], job['t0'], job['duration_points'],
                                           job['cadence_s'], scores=job['scores'], star=job['star'],
                                           known_transits=job['known'], other_event_times=job['other_t0s'],
                                           options=CharacterizationOptions(**CHARACTERIZATION),
                                           seed=event_seed(job['seed_id'], job['t0']), auxiliary=job['auxiliary'])
        return characterized.result
    except Exception as error:   # one event must not stop the search of the star
        logging.exception(f"MORIARTY characterization failed at t0={job['t0']}")
        return {'status': 'error', 'error': repr(error)}


def _limit_blas_threads():
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=1, user_api='blas')


def _characterize_all(jobs, workers):
    if workers <= 1 or len(jobs) <= 1:
        return [_characterize(job) for job in jobs]
    # spawn: TensorFlow is loaded in the parent; one BLAS thread per worker (AGENTS.md, pools and threads)
    with ProcessPoolExecutor(min(workers, len(jobs)), mp_context=multiprocessing.get_context('spawn'),
                             initializer=_limit_blas_threads) as pool:
        return list(pool.map(_characterize, jobs))


def search_star(time, flux, cadence_s=None, star=None, known_transits=(), lc_data=None, model_path=None,
                min_score=0.5, workers=1, object_id=None, scores=None):
    """
    The calibrated MORIARTY single-transit search of one light curve (see the module docstring for the chain).

    Parameters
    ----------
    time, flux : array-like
        One light curve of one product (e.g. the TESS 2-min sectors, or the FFI sectors) of the star: BTJD and flux
        normalized to 1 (the catalogue used PDCSAP divided by its median per sector, not detrended). Non-finite
        cadences and fluxes outside (0, 2) are dropped; the times are sorted.
    cadence_s : float, optional
        Cadence in seconds for every segment. None (default, as the calibration) measures the median step of each
        segment.
    star : StarParameters or dict, optional
        Radius and mass (solar units) with errors: needed for the periods and the planet radius. Ignored unless both
        are finite and positive.
    known_transits : iterable of KnownTransit
        Known signals: their cadences are left out of the region baselines and the selection time, an event close to
        one is rejected by the selection (``known_transit``), and the characterization masks them. The catalogue stars
        had none.
    lc_data : pandas.DataFrame, optional
        lcbuilder ``lc_data`` table of the same data (``time``, ``flux``, ``quality``, ``background_flux``,
        ``centroids_x/y``, ``motion_x/y``): the auxiliary checks, the momentum dumps of the selection and the
        background veto. Without it those columns are NaN and pass.
    model_path : str, optional
        See :func:`moriarty_model_path`. Not needed when ``scores`` is given.
    min_score : float
        Events whose network maximum score is below it are not returned (nor characterized).
    workers : int
        Processes for the characterization (one BLAS thread each).
    object_id : str, optional
        Name of the star, written in the output and part of the random seed of every event (``event_seed(object_id,
        t0)``): use the catalogue name (e.g. ``'TIC 79682962'``) to reproduce the catalogue search.
    scores : list of numpy.ndarray, optional
        Network scores of each segment (as returned in a previous run, or from the calibration): the model is then
        not run. One array per segment of :func:`segment_bounds`, each as long as its segment.

    Returns
    -------
    pandas.DataFrame
        One row per event with network maximum score >= ``min_score``, sorted by t0, with the columns of
        :data:`EVENT_COLUMNS` (the measured values, ``selection`` at the threshold of ``selection_threshold``: the
        calibrated network threshold of the cadence when the event reaches it, else the highest threshold of the grid
        it reaches; ``status`` from the characterization, or ``not_characterized`` when the selection rejected the event
        at every threshold of the grid; the pass columns and ``candidate``, see :func:`decide`) followed by the other
        characterization columns. ``t0``, ``duration_h`` and ``depth_ppt`` come from the fit, or from the network
        region when there is no fit (``characterized`` False or status ``fit_failed``).
    """
    seed_id = '' if object_id is None else object_id
    time, flux = clean_light_curve(time, flux)
    bounds = segment_bounds(time)
    segments = [(time[a:b], flux[a:b]) for _, a, b in bounds]
    if scores is None:
        scores = predict_scores(segments, moriarty_model_path(model_path))
    elif len(scores) != len(segments):
        raise ValueError(f"{len(scores)} score arrays for {len(segments)} segments")
    star = _physical_star(star)
    known = list(known_transits)
    auxiliary, dumps = _auxiliary(lc_data)
    rows, jobs = [], []
    for (k, a, b), (seg_time, seg_flux), seg_scores in zip(bounds, segments, scores):
        n = min(len(seg_time), len(seg_scores))
        seg_time, seg_flux, seg_scores = seg_time[:n], seg_flux[:n], np.asarray(seg_scores, dtype=float)[:n]
        cadence = float(np.median(np.diff(seg_time)) * 86400) if cadence_s is None else float(cadence_s)
        known_mask = known_transits_mask(seg_time, known)
        regions = score_regions(seg_time, seg_flux, seg_scores, exclude_mask=known_mask)
        t0s = np.array([region['t0'] for region in regions])
        selection_time = seg_time[~known_mask]
        threshold = network_threshold(cadence)
        for region in regions:
            if not region['max_score'] >= min_score:
                continue
            reasons = {}
            for grid_threshold in THRESHOLD_GRID:
                key = threshold_key(grid_threshold)
                sub = region['by_threshold'][key]
                if sub is None:
                    reasons[key] = 'below_threshold'
                    continue
                reason, _ = calibrated_select_event(selection_time, sub['t0'], int(sub['duration_points']), cadence,
                                                    known, dump_times=dumps, snr=sub['snr'])
                reasons[key] = reason or 'kept'
            reached = [g for g in THRESHOLD_GRID if region['by_threshold'][threshold_key(g)] is not None]
            selection_threshold = threshold if region['max_score'] >= threshold else max(reached)
            row = {'object_id': object_id, 'cadence_s': cadence, 'max_score': region['max_score'],
                   'network_threshold': threshold, 'selection_threshold': selection_threshold,
                   'selection': reasons[threshold_key(selection_threshold)], 'segment': k,
                   'segment_start': float(seg_time[0]), 'segment_end': float(seg_time[-1]),
                   't0_region': region['t0'], 'duration_points': region['duration_points'],
                   'snr_region': region['snr'], '_depth_region': region['depth'], '_segment_time': seg_time,
                   **{f"selection_{key}": value for key, value in reasons.items()}}
            row['characterized'] = any(value == 'kept' for value in reasons.values())
            if row['characterized']:
                jobs.append({'time': seg_time, 'flux': seg_flux, 't0': region['t0'],
                             'duration_points': int(region['duration_points']), 'cadence_s': cadence,
                             'scores': seg_scores, 'star': star, 'known': known, 'other_t0s': t0s[t0s != region['t0']],
                             'auxiliary': auxiliary, 'seed_id': seed_id})
                row['_job'] = len(jobs) - 1
            rows.append(row)
    results = _characterize_all(jobs, workers)
    out = []
    for row in rows:
        segment_time = row.pop('_segment_time')
        depth_region = row.pop('_depth_region')
        result = results[row.pop('_job')] if '_job' in row else {'status': 'not_characterized'}
        result = {key: value for key, value in result.items() if key not in ('object_id', 'max_score', 'cadence_s')}
        row.update(result)
        t0 = row.get('t0', np.nan)
        t0 = row['t0_region'] if t0 is None or not np.isfinite(t0) else t0
        # the calibration measured the gap distance before any fallback: fit values, or the region t0 and no duration
        row['gap_distance_d'] = gap_distance(segment_time, t0, row.get('duration_h', np.nan))
        row['t0'] = t0
        if not np.isfinite(row.get('duration_h', np.nan)):
            row['duration_h'] = row['duration_points'] * row['cadence_s'] / 3600
        if not np.isfinite(row.get('depth_ppt', np.nan)):
            row['depth_ppt'] = (1 - depth_region) * 1e3 if np.isfinite(depth_region) else np.nan
        out.append(row)
    table = pd.DataFrame(out)
    for column in EVENT_COLUMNS:
        if column not in table:
            table[column] = pd.Series(dtype=object if column in ('object_id', 'selection', 'status', 'flags')
                                      else float)
    table = decide(table)
    if len(table):
        table = table.sort_values('t0', kind='stable').reset_index(drop=True)
    return table[list(EVENT_COLUMNS) + [c for c in table.columns if c not in EVENT_COLUMNS]]
