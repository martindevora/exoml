"""
SANTO training set from real TESS light curves with injected transits.

The synthetic generator (``santo_test_data_generator``) trains SANTO on simulated noise and on transits of a solar star
with b = 0 and P ~ N(10, 9.5) d, whose durations never exceed about 7 h. This generator injects physical transits
(batman, quadratic limb darkening, exposure integration) into real SPOC / TESS-SPOC light curves, so that the
negatives are real TESS noise and systematics and the positives cover periods up to 1000 d (durations up to about a
day).

Each light curve is prepared exactly as for the SANTO searches (PDCSAP flux over its median, finite values, no
detrending), gap-filled as in the predictions (``fill_long_gaps``) and cut into windows of ``input_size`` cadences
written in the format read by ``SantoGenerator``: one csv per window with four rows

    0. cadence row: time difference to the previous cadence (0 at padding, as in the predictions),
    1. flux (0 at gaps and padding),
    2. injected transit model (0 at gaps and padding),
    3. tags: 1 where the injected model is below 1 - ``tag_epsilon``, else 0.

The train / validation split is made by star, so that windows of the same star never fall in both.
"""
import json
import logging
import os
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
    min_data_fraction: float = 0.5                 # windows with less real data than this are dropped
    validation_fraction: float = 0.1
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


def split_of(object_id, validation_fraction):
    return 'validation' if zlib.crc32(str(object_id).encode()) % 1000 < validation_fraction * 1000 else 'train'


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
    def curve_key(object_id, sector, cadence):
        return f"{str(object_id).replace('TIC ', '').strip()}_s{int(sector):03d}_c{int(cadence)}"

    def done(self, object_id, sector, cadence):
        return os.path.exists(os.path.join(self.parts_dir, f"{self.curve_key(object_id, sector, cadence)}.json"))

    def process(self, object_id, sector, cadence, time, flux, star_radius=None, star_logg=None):
        """Injects ``realizations`` sets of planets into the prepared light curve (time in days, flux normalized)
        and writes its windows. Returns the number of windows written."""
        config, injection = self.config, self.config.injection
        key = self.curve_key(object_id, sector, cadence)
        rng = np.random.default_rng([self.seed, zlib.crc32(key.encode())])
        split = split_of(object_id, config.validation_fraction)
        cadence_days = cadence / 86400
        radius, mass, from_header = star_from_header(star_radius, star_logg, rng, injection)
        segments, planets_rows = [], []
        if len(time) >= config.input_size // 4:
            for realization in range(config.realizations):
                planets, sigma = sample_planets(time, flux, cadence_days, radius, mass, rng, injection)
                model = transit_model(time, planets, cadence_days, injection.supersample_seconds)
                injected = flux * model
                tags = ((1 - model) > config.tag_epsilon).astype(float)
                filled_time, filled_flux, original = fill_long_gaps(time, injected, config.input_size,
                                                                    config.min_gap_days)
                filled_model = np.zeros(len(filled_time)); filled_model[original] = model
                filled_tags = np.zeros(len(filled_time)); filled_tags[original] = tags
                for planet_index, planet in enumerate(planets):
                    planets_rows.append({'curve': key, 'realization': realization, 'planet': planet_index,
                                         'object_id': object_id, 'sector': sector, 'cadence': cadence,
                                         'split': split, 'sigma': sigma, 'star_radius': radius, 'star_mass': mass,
                                         'star_from_header': from_header, **planet})
                for start, window, data_fraction in windows(filled_time, filled_flux, filled_model, filled_tags,
                                                            config.input_size, rng):
                    positives = int(window[3].sum())
                    if data_fraction < config.min_data_fraction:
                        continue
                    if positives == 0 and rng.uniform() >= config.keep_negative_windows:
                        continue
                    name = os.path.join(self.output_dir, split, f"{key}_r{realization}_w{start + config.input_size}"
                                                                f"_model.csv")
                    os.makedirs(os.path.dirname(name), exist_ok=True)
                    np.savetxt(name, window, delimiter=',', fmt='%.9g')
                    segments.append({'name': name, 'curve': key, 'object_id': object_id, 'sector': sector,
                                     'cadence': cadence, 'realization': realization, 'split': split,
                                     'start': start, 'data_fraction': data_fraction, 'positive_cadences': positives,
                                     'planets': len(planets)})
        with open(os.path.join(self.parts_dir, f"{key}.json"), 'w') as file:
            json.dump({'segments': segments, 'planets': planets_rows}, file)
        return len(segments)

    def finalize(self, provenance=None):
        segments, planets = [], []
        for name in sorted(os.listdir(self.parts_dir)):
            if name.endswith('.json'):
                part = json.load(open(os.path.join(self.parts_dir, name)))
                segments += part['segments']
                planets += part['planets']
        segments, planets = pd.DataFrame(segments), pd.DataFrame(planets)
        segments.to_csv(os.path.join(self.output_dir, 'segments.csv'), index=False)
        planets.to_csv(os.path.join(self.output_dir, 'planets.csv'), index=False)
        for split in ('train', 'validation'):
            names = segments.loc[segments['split'] == split, ['name']] if len(segments) else pd.DataFrame(
                columns=['name'])
            names.to_csv(os.path.join(self.output_dir, f"{split}_dataset.csv"))
        summary = {'config': asdict(self.config), 'seed': self.seed, 'windows': int(len(segments)),
                   'curves': int(segments['curve'].nunique()) if len(segments) else 0,
                   'by_split': segments['split'].value_counts().to_dict() if len(segments) else {},
                   'by_cadence': {str(k): int(v) for k, v in segments['cadence'].value_counts().items()}
                   if len(segments) else {},
                   'windows_with_tags': int((segments['positive_cadences'] > 0).sum()) if len(segments) else 0,
                   'planets': int(len(planets)), **(provenance or {})}
        with open(os.path.join(self.output_dir, 'provenance.json'), 'w') as file:
            json.dump(summary, file, indent=2, default=str)
        logging.info(f"SANTO real-curve dataset: {summary['windows']} windows from {summary['curves']} curves")
        return summary
