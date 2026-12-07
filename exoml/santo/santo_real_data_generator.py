"""
SANTO training set from real light curves (any mission) with injected transits, at any cadence.

The synthetic generator (``santo_test_data_generator``) trains SANTO on simulated noise and on transits of a solar star
with b = 0 and P ~ N(10, 9.5) d, whose durations never exceed about 7 h. This generator injects physical transits
(batman, quadratic limb darkening, integration over the native exposure) into real light curves (TESS, Kepler,
ground-based surveys), so that the negatives are real instrumental and stellar noise and the positives cover periods
up to 1000 d (durations up to about a day).

Each realization draws a cadence uniformly in ``cadence_range`` (60-1800 s by default, never below the native one):
the light curve is injected at its native cadence and then binned to that cadence on a regular grid (empty or
partially filled bins dropped), as an observation with that exposure would be. The binned curve is prepared exactly
as for the SANTO searches (flux over its median, finite values, no detrending), gap-filled as in the predictions
(``fill_long_gaps``) and cut into windows of ``input_size`` cadences packed in binary arrays per split,
read into memory by ``SantoArrayGenerator`` (no per-window disk reads during training):

    ``<split>_flux.npy``     float32 (windows, input_size): flux, 0 at gaps and padding,
    ``<split>_tags.npy``     uint8 (windows, input_size): 1 where the injected model is below 1 - ``tag_epsilon``,
    ``<split>_cadence.npy``  float32 (windows,): cadence in hours as SANTO takes it (median positive time step,
                             capped below 1),

row ``i`` of the arrays being the row of ``segments.csv`` with that split and ``index`` i. With ``write_csv`` every
window is also written as the csv of the synthetic set read by ``SantoGenerator`` (rows: time step, flux, injected
model, tags).

The train / validation / test split is made by star (hash of the identifier), so that windows of one star never
fall in two splits; the test split is meant to be used only once, after the model is chosen.
"""
import json
import logging
import os
import re
import zlib
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from exoml.santo.santo_predict_generator import fill_long_gaps

G_AU3_MSUN_D2 = 2.959122082855911e-4     # gravitational constant in AU^3 / (M_sun d^2)
RSUN_AU = 0.00465047
LOGG_SUN = 4.438


@dataclass
class InjectionConfig:
    """Distribution of the injected planets (every planet has at least one transit in the light curve)."""
    period_days: tuple = (0.5, 1000.0)             # log-uniform
    snr_per_transit: tuple = (3.0, 50.0)           # log-uniform, S/N of one transit as in the calibration injections
    impact: tuple = (0.0, 0.9)                     # uniform
    max_radius_ratio: float = 0.3
    min_a_over_rstar: float = 2.5
    limb_darkening_u1: tuple = (0.2, 0.5)          # uniform
    limb_darkening_u2: tuple = (0.1, 0.3)          # uniform
    limb_darkening_factor: float = 0.85            # mean in-transit depth over (Rp/R*)^2, for the S/N target
    planets_probabilities: tuple = (0.3, 0.5, 0.15, 0.05)   # P(0, 1, 2, 3 planets)
    default_star_radius: tuple = (0.6, 1.6)        # uniform, when the header radius is missing or unphysical
    supersample_seconds: float = 30.0              # exposure integration step


@dataclass
class DatasetConfig:
    input_size: int = 2500
    min_gap_days: float = 0.25
    tag_epsilon: float = 1e-7
    keep_negative_windows: float = 0.5             # fraction of the windows without tags that are written
    min_data_fraction: float = 0.04                # windows with less real data than this are dropped (NGTS shares
                                                   # its nights among fields: about 10 % of a gap-filled window)
    cadence_range_seconds: tuple = (60.0, 1800.0)  # uniform; binned from the native cadence
    min_bin_fill: float = 0.5                      # bins with fewer native cadences than this fraction are dropped
    max_windows_per_realization: int = 12          # windows with tags first, then random windows without tags
    write_csv: bool = False                        # also one csv per window (format of the synthetic set)
    validation_fraction: float = 0.1
    test_fraction: float = 0.1                     # stars kept out of training and model selection
    realizations: int = 2                          # injection realizations per light curve
    injection: InjectionConfig = field(default_factory=InjectionConfig)


def point_to_point_sigma(flux):
    """Robust white-noise level: 1.4826 MAD of the consecutive differences over sqrt(2)."""
    diff = np.diff(flux)
    return 1.4826 * np.median(np.abs(diff - np.median(diff))) / np.sqrt(2)


def prepare_light_curve(time, flux, quality=None, bitmask=None):
    """Finite, sorted cadences of the flux normalized by its median, as in the SANTO searches; cadences whose
    normalized flux is outside (0, 2) are dropped, since SANTO takes flux / 2 in [0, 1)."""
    time = np.asarray(time, dtype=float)
    flux = np.asarray(flux, dtype=float)
    mask = np.isfinite(time) & np.isfinite(flux)
    if quality is not None and bitmask is not None:
        mask &= (np.asarray(quality).astype(int) & bitmask) == 0
    time, flux = time[mask], flux[mask]
    order = np.argsort(time)
    time, flux = time[order], flux[order]
    if len(flux) == 0:
        return time, flux
    flux = flux / np.median(flux)
    keep = (flux > 0) & (flux < 2)
    return time[keep], flux[keep]


def bin_light_curve(time, values, native_cadence_days, cadence_days, min_bin_fill=0.5):
    """
    Means of ``values`` (one row per quantity) over a regular grid of ``cadence_days`` starting at ``time[0]``; bins
    holding fewer than ``min_bin_fill`` of the expected native cadences are dropped. Returns the bin centres and the
    binned rows. With ``cadence_days`` within 1 % of the native cadence the input is returned unchanged.
    """
    values = np.atleast_2d(values)
    if abs(cadence_days / native_cadence_days - 1) < 0.01:
        return time, values
    index = np.floor((time - time[0]) / cadence_days).astype(np.int64)
    unique, start, counts = np.unique(index, return_index=True, return_counts=True)
    sums = np.add.reduceat(values, start, axis=1)
    keep = counts >= min_bin_fill * cadence_days / native_cadence_days
    centres = time[0] + (unique[keep] + 0.5) * cadence_days
    return centres, sums[:, keep] / counts[keep]


def native_cadence(time):
    return float(np.median(np.diff(time)))


def star_from_header(radius, logg, rng, config: InjectionConfig):
    """Stellar radius and mass (solar units) from TIC values; unphysical or missing values are replaced by a
    random main-sequence star. Returns (radius, mass, from_header)."""
    try:
        radius, logg = float(radius), float(logg)
    except (TypeError, ValueError):
        radius, logg = np.nan, np.nan
    if np.isfinite(radius) and np.isfinite(logg) and 0.1 <= radius <= 5:
        mass = 10 ** (logg - LOGG_SUN) * radius ** 2
        if 0.08 <= mass <= 3:
            return radius, mass, True
    radius = rng.uniform(*config.default_star_radius)
    return radius, radius ** 1.25, False


def semi_major_axis_rstar(period, star_mass, star_radius):
    return (G_AU3_MSUN_D2 * star_mass * period ** 2 / (4 * np.pi ** 2)) ** (1 / 3) / (star_radius * RSUN_AU)


def transit_duration(period, a_rstar, radius_ratio, impact):
    """Total duration T14 (days) of a circular orbit."""
    argument = np.sqrt(max((1 + radius_ratio) ** 2 - impact ** 2, 0)) / (a_rstar * np.sqrt(1 - (impact / a_rstar) ** 2))
    return period / np.pi * np.arcsin(min(argument, 1.0))


def sample_planets(time, flux, cadence_days, star_radius, star_mass, rng, config: InjectionConfig):
    """Random planets for one light curve, each with at least one transit epoch inside the data span."""
    count = rng.choice(len(config.planets_probabilities), p=np.asarray(config.planets_probabilities) /
                       np.sum(config.planets_probabilities))
    sigma = point_to_point_sigma(flux)
    planets = []
    attempts = 0
    while len(planets) < count and attempts < 50 * max(count, 1):
        attempts += 1
        period = float(np.exp(rng.uniform(*np.log(config.period_days))))
        a_rstar = semi_major_axis_rstar(period, star_mass, star_radius)
        if a_rstar < config.min_a_over_rstar:
            continue
        impact = float(rng.uniform(*config.impact))
        snr = float(np.exp(rng.uniform(*np.log(config.snr_per_transit))))
        radius_ratio = 0.05
        for _ in range(3):   # duration and radius ratio depend on each other
            duration = transit_duration(period, a_rstar, radius_ratio, impact)
            in_transit = max(duration / cadence_days, 1.0)
            depth = snr * sigma / np.sqrt(in_transit)
            radius_ratio = float(np.sqrt(depth / config.limb_darkening_factor))
        if not np.isfinite(radius_ratio) or radius_ratio > config.max_radius_ratio or duration <= 0:
            continue
        t0 = float(rng.uniform(time[0], time[-1]))
        epochs = t0 + period * np.arange(-int((t0 - time[0]) / period) - 1, int((time[-1] - t0) / period) + 2)
        epochs = epochs[(epochs >= time[0] - duration) & (epochs <= time[-1] + duration)]
        planets.append({'period': period, 't0': t0, 'radius_ratio': radius_ratio, 'a_rstar': float(a_rstar),
                        'impact': impact, 'inclination': float(np.degrees(np.arccos(impact / a_rstar))),
                        'duration_h': float(duration * 24), 'snr_target': snr, 'depth_target': float(depth),
                        'u1': float(rng.uniform(*config.limb_darkening_u1)),
                        'u2': float(rng.uniform(*config.limb_darkening_u2)), 'epochs_in_span': int(len(epochs))})
    return planets, float(sigma)


def transit_model(time, planets, exposure_days, supersample_seconds=30.0):
    """Product of the batman light curves of ``planets`` integrated over the exposure."""
    import batman
    model = np.ones(len(time))
    supersample = max(int(np.ceil(exposure_days * 86400 / supersample_seconds)), 1)
    for planet in planets:
        params = batman.TransitParams()
        params.t0, params.per, params.rp = planet['t0'], planet['period'], planet['radius_ratio']
        params.a, params.inc, params.ecc, params.w = planet['a_rstar'], planet['inclination'], 0.0, 90.0
        params.limb_dark, params.u = 'quadratic', [planet['u1'], planet['u2']]
        # only the cadences near a transit are computed (batman is linear in the number of points)
        phase = (time - planet['t0'] + 0.5 * planet['period']) % planet['period'] - 0.5 * planet['period']
        near = np.abs(phase) < planet['duration_h'] / 24 + 2 * exposure_days
        if not np.any(near):
            continue
        m = batman.TransitModel(params, time[near], supersample_factor=supersample, exp_time=exposure_days)
        model[near] *= m.light_curve(params)
    return model


def windows(time, flux, model, tags, input_size, rng):
    """Consecutive windows of ``input_size`` cadences with a random phase, zero-padded at the edges as the
    prediction windows; yields (start, data (4, input_size) in the training format, real-data fraction)."""
    rows = len(time)
    start = -int(rng.integers(0, input_size // 2 + 1))
    while start < rows:
        left, right = max(start, 0), min(start + input_size, rows)
        pad = (left - start, start + input_size - right)
        window_time = np.pad(time[left:right], pad)
        window = np.zeros((4, input_size))
        window[1] = np.pad(flux[left:right], pad)
        window[2] = np.pad(model[left:right], pad)
        window[3] = np.pad(tags[left:right], pad)
        cadence_row = np.zeros(input_size)
        cadence_row[1:] = np.where(window_time[1:] != 0,
                                   np.minimum(window_time[1:] - window_time[:-1], 1 - 1e-7), 0)
        window[0] = cadence_row
        yield start, window, float(np.mean(window[1] != 0))
        start += input_size


def santo_cadence_hours(cadence_row, zero_epsilon=1e-7):
    """Cadence input of SANTO for a window, as in ``SantoGenerator`` / ``SantoPredictGenerator``."""
    positive = cadence_row[cadence_row > 0]
    hours = float(np.median(positive) * 24) if len(positive) else 0.0
    return min(hours, 1 - zero_epsilon)


def split_of(object_id, validation_fraction, test_fraction=0.0):
    """Star-level split from a hash of the identifier: test, validation or train."""
    value = zlib.crc32(str(object_id).encode()) % 1000
    if value < test_fraction * 1000:
        return 'test'
    return 'validation' if value < (test_fraction + validation_fraction) * 1000 else 'train'


class SantoRealDataGenerator:
    """
    Writes SANTO training windows from real light curves (see the module docstring).

    ``process`` handles one light curve and is safe to run in parallel processes (every output name contains the
    curve key); ``finalize`` gathers the per-curve parts into ``segments.csv``, ``planets.csv``,
    ``train_dataset.csv`` and ``validation_dataset.csv`` (column ``name``, as read by ``SANTO.train``).
    """

    def __init__(self, output_dir, config: DatasetConfig = None, seed=0):
        self.output_dir = output_dir
        self.config = config or DatasetConfig()
        self.seed = seed
        self.parts_dir = os.path.join(output_dir, 'parts')
        os.makedirs(self.parts_dir, exist_ok=True)

    @staticmethod
    def curve_key(object_id, mission, label):
        clean = lambda value: re.sub(r'[^A-Za-z0-9.+-]+', '', str(value))
        return f"{clean(mission)}_{clean(object_id)}_{clean(label)}"

    def done(self, object_id, mission, label):
        return os.path.exists(os.path.join(self.parts_dir, f"{self.curve_key(object_id, mission, label)}.json"))

    def process(self, object_id, mission, label, time, flux, star_radius=None, star_logg=None):
        """
        Injects ``realizations`` sets of planets into the prepared light curve (time in days, flux normalized, any
        native cadence) and writes its windows; each realization is binned to its own random cadence. ``label``
        names the light-curve chunk (sector, quarter, season...). Returns the number of windows written.
        """
        config, injection = self.config, self.config.injection
        key = self.curve_key(object_id, mission, label)
        rng = np.random.default_rng([self.seed, zlib.crc32(key.encode())])
        split = split_of(object_id, config.validation_fraction, config.test_fraction)
        radius, mass, from_header = star_from_header(star_radius, star_logg, rng, injection)
        segments, planets_rows = [], []
        fluxes, tag_rows, cadence_hours = [], [], []
        native = native_cadence(time) if len(time) > 1 else np.nan
        low, high = (c / 86400 for c in config.cadence_range_seconds)
        if len(time) >= 100 and np.isfinite(native) and native > 0:
            for realization in range(config.realizations):
                cadence = native if native >= 0.9 * high else float(rng.uniform(max(low, native), high))
                binned_time, (binned_flux,) = bin_light_curve(time, flux[None, :], native, cadence,
                                                              config.min_bin_fill)
                if len(binned_time) < config.input_size // 10:
                    continue
                planets, sigma = sample_planets(binned_time, binned_flux, cadence, radius, mass, rng, injection)
                model = transit_model(time, planets, native, injection.supersample_seconds)
                _, (binned_injected, binned_model) = bin_light_curve(time, np.vstack([flux * model, model]), native,
                                                                     cadence, config.min_bin_fill)
                keep = (binned_injected > 0) & (binned_injected < 2)
                binned_time, binned_injected, binned_model = binned_time[keep], binned_injected[keep], \
                    binned_model[keep]
                tags = ((1 - binned_model) > config.tag_epsilon).astype(float)
                filled_time, filled_flux, original = fill_long_gaps(binned_time, binned_injected, config.input_size,
                                                                    config.min_gap_days)
                filled_model = np.zeros(len(filled_time)); filled_model[original] = binned_model
                filled_tags = np.zeros(len(filled_time)); filled_tags[original] = tags
                cadence_s = round(cadence * 86400, 2)
                for planet_index, planet in enumerate(planets):
                    planets_rows.append({'curve': key, 'realization': realization, 'planet': planet_index,
                                         'object_id': object_id, 'mission': mission, 'label': label,
                                         'native_cadence': round(native * 86400, 2), 'cadence': cadence_s,
                                         'split': split, 'sigma': sigma, 'star_radius': radius, 'star_mass': mass,
                                         'star_from_header': from_header, **planet})
                eligible = [(start, window, fraction) for start, window, fraction in
                            windows(filled_time, filled_flux, filled_model, filled_tags, config.input_size, rng)
                            if fraction >= config.min_data_fraction]
                positive = [item for item in eligible if item[1][3].sum() > 0]
                negative = [item for item in eligible if item[1][3].sum() == 0 and
                            rng.uniform() < config.keep_negative_windows]
                order = rng.permutation(len(negative))
                chosen = (positive + [negative[i] for i in order])[:config.max_windows_per_realization]
                for start, window, data_fraction in chosen:
                    positives = int(window[3].sum())
                    name = ''
                    if config.write_csv:
                        name = os.path.join(self.output_dir, split, f"{key}_r{realization}_w"
                                                                    f"{start + config.input_size}_model.csv")
                        os.makedirs(os.path.dirname(name), exist_ok=True)
                        np.savetxt(name, window, delimiter=',', fmt='%.9g')
                    fluxes.append(window[1].astype(np.float32))
                    tag_rows.append(window[3].astype(np.uint8))
                    cadence_hours.append(santo_cadence_hours(window[0]))
                    segments.append({'name': name, 'curve': key, 'object_id': object_id, 'mission': mission,
                                     'label': label, 'native_cadence': round(native * 86400, 2),
                                     'cadence': cadence_s, 'realization': realization, 'split': split,
                                     'start': start, 'data_fraction': data_fraction, 'positive_cadences': positives,
                                     'planets': len(planets)})
        shape = (0, config.input_size)
        np.savez(os.path.join(self.parts_dir, f"{key}.npz"),
                 flux=np.array(fluxes, dtype=np.float32).reshape(-1, config.input_size) if fluxes else np.zeros(shape, np.float32),
                 tags=np.array(tag_rows, dtype=np.uint8).reshape(-1, config.input_size) if tag_rows else np.zeros(shape, np.uint8),
                 cadence=np.array(cadence_hours, dtype=np.float32))
        with open(os.path.join(self.parts_dir, f"{key}.json"), 'w') as file:   # written last: marks the curve done
            json.dump({'segments': segments, 'planets': planets_rows}, file)
        return len(segments)

    def finalize(self, provenance=None):
        """Gathers the per-curve parts into the split arrays, ``segments.csv`` and ``planets.csv``."""
        from numpy.lib.format import open_memmap
        segments, planets, parts = [], [], []
        for name in sorted(os.listdir(self.parts_dir)):
            if name.endswith('.json') and os.path.exists(os.path.join(self.parts_dir, name[:-5] + '.npz')):
                part = json.load(open(os.path.join(self.parts_dir, name)))
                segments += part['segments']
                planets += part['planets']
                parts.append((name[:-5], [row['split'] for row in part['segments']]))
        segments, planets = pd.DataFrame(segments), pd.DataFrame(planets)
        size = self.config.input_size
        for split in ('train', 'validation', 'test'):
            count = int((segments['split'] == split).sum()) if len(segments) else 0
            arrays = {'flux': open_memmap(os.path.join(self.output_dir, f"{split}_flux.npy"), 'w+', np.float32, (count, size)),
                      'tags': open_memmap(os.path.join(self.output_dir, f"{split}_tags.npy"), 'w+', np.uint8, (count, size)),
                      'cadence': open_memmap(os.path.join(self.output_dir, f"{split}_cadence.npy"), 'w+', np.float32, (count,))}
            row = 0
            for key, splits in parts:
                rows = np.array([s == split for s in splits], bool)
                if not rows.any():
                    continue
                with np.load(os.path.join(self.parts_dir, f"{key}.npz")) as part:
                    for array_name, array in arrays.items():
                        array[row:row + rows.sum()] = part[array_name][rows]
                row += int(rows.sum())
            for array in arrays.values():
                array.flush()
            if len(segments):
                segments.loc[segments['split'] == split, 'index'] = np.arange(count)
            names = segments.loc[segments['split'] == split, ['name']] if len(segments) else pd.DataFrame(columns=['name'])
            names.to_csv(os.path.join(self.output_dir, f"{split}_dataset.csv"))
        if len(segments):
            segments['index'] = segments['index'].astype(int)
        segments.to_csv(os.path.join(self.output_dir, 'segments.csv'), index=False)
        planets.to_csv(os.path.join(self.output_dir, 'planets.csv'), index=False)
        summary = {'config': asdict(self.config), 'seed': self.seed, 'windows': int(len(segments)),
                   'curves': int(segments['curve'].nunique()) if len(segments) else 0,
                   'by_split': segments['split'].value_counts().to_dict() if len(segments) else {},
                   'by_mission': segments['mission'].value_counts().to_dict() if len(segments) else {},
                   'cadence_quantiles_s': segments['cadence'].quantile([0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]).to_dict()
                   if len(segments) else {},
                   'windows_with_tags': int((segments['positive_cadences'] > 0).sum()) if len(segments) else 0,
                   'planets': int(len(planets)), **(provenance or {})}
        with open(os.path.join(self.output_dir, 'provenance.json'), 'w') as file:
            json.dump(summary, file, indent=2, default=str)
        logging.info(f"SANTO real-curve dataset: {summary['windows']} windows from {summary['curves']} curves")
        return summary
