"""
SANTO (MORIARTY) search over TESS Objects of Interest.

Stage ``predict`` scores every ``TIC <id>.csv`` light curve of ``--lcs-dir`` (tagged with
the known TOI transits, one sector and one cadence per file) and writes ``stats.csv`` with
the TP/FN/FP regions and ``scores/<file>.npy`` with the per-cadence scores.

Stage ``vet`` takes the FPs of ``stats.csv``, applies the selection rules of
``exoml.santo.santo_toi_vetting``, builds the light curve and pixel data of the targets
with surviving events and writes one WATSON single-transit vetting sheet plus zoom and
global plots per event. ``vetting_selection.csv`` lists every FP with the reason it was
rejected (``no_stats``, ``toi``, ``window``, ``gaps``, ``momentum_dump``, ``error``) or
``kept``.

Stage ``fit`` characterizes the kept events (optionally only those accepted in the visual
inspection, ``--visual-file``) with ``exoml.santo.santo_single_transit_fit``: box fit with
polynomial baseline, empirical false-alarm probability and red-noise factor, planet radius
and the period posterior allowed by the duration, the Roche limit and the other epochs
observed. ``candidates.csv`` lists every event with its ``status``: ``candidate``,
``toi`` (the TOI catalog used now has a transit there), ``roche``, ``excluded_by_data``,
``periodic``, ``morphology`` (a significant brightening next to the dip, i.e. the dip is
the decrease after an increase; disabled with ``--keep-morphology``), ``low_significance``
(only with the optional significance cuts), ``fit_failed`` or ``error``.

Example:
    python santo_toi_search_launch.py predict --cadence 120 \
        --lcs-dir /data/scratch/ml/santo/testing_data/tess/120 --out-dir /data/scratch/ml/santo/search/120 \
        --model /data/scratch/ml/santo/SANTO_model/SANTO_model_chk.h5
    python santo_toi_search_launch.py vet --cadence 120 \
        --lcs-dir /data/scratch/ml/santo/testing_data/tess/120 --out-dir /data/scratch/ml/santo/search/120
    python santo_toi_search_launch.py fit --cadence 120 \
        --lcs-dir /data/scratch/ml/santo/testing_data/tess/120 --out-dir /data/scratch/ml/santo/search/120
"""
import argparse
import glob
import logging
import os
import shutil
import sys
import time as time_module
import zlib

import numpy as np
import pandas as pd

from exoml.santo import santo_single_transit_fit as stfit
from exoml.santo.santo_predict_generator import load_prediction_file
from exoml.santo.santo_toi_vetting import STATS_COLUMNS, close_to_toi, has_momentum_dump, momentum_dump_times, \
    score_extent, select_fp_event, toi_transits_mask


def setup_logging(log_file):
    formatter = logging.Formatter(fmt='%(asctime)s %(levelname)-8s %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    logger = logging.getLogger()
    while len(logger.handlers) > 0:
        logger.handlers.pop()
    logger.setLevel(logging.INFO)
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_file)):
        handler.setFormatter(formatter)
        logger.addHandler(handler)


def search_tois(tois_file):
    """TOIs used to build the search light curves: SPOC detections with P < 10 d."""
    tois_df = pd.read_csv(tois_file)
    search_df = tois_df.loc[tois_df['Detection'].str.contains('SPOC', na=False)]
    search_df = search_df.loc[search_df['Period (days)'] < 10].copy()
    search_df['Sectors'] = search_df['Sectors'].astype(str).str.split(',').str[0]
    return tois_df, search_df


def summary(stats_df):
    counts = stats_df['type'].value_counts()
    tp, fp, fn = (int(counts.get(region_type, 0)) for region_type in ('tp', 'fp', 'fn'))
    precision = tp / (tp + fp) if tp + fp > 0 else np.nan
    recall = tp / (tp + fn) if tp + fn > 0 else np.nan
    return f"tp={tp} fp={fp} fn={fn} precision={precision:.3f} recall={recall:.3f}"


def predict_stage(args):
    from exoml.santo.SANTO import SANTO
    scores_dir = f"{args.out_dir}/scores"
    os.makedirs(scores_dir, exist_ok=True)
    stats_file = f"{args.out_dir}/stats.csv"
    target_files = sorted(os.path.basename(path) for path in glob.glob(f"{args.lcs_dir}/TIC *.csv"))
    if args.limit is not None:
        target_files = target_files[:args.limit]
    stats_df = pd.read_csv(stats_file) if os.path.exists(stats_file) else pd.DataFrame(columns=STATS_COLUMNS)
    done = set(stats_df['target_file']) | {os.path.basename(path)[:-4] for path in glob.glob(f"{scores_dir}/*.npy")}
    santo = SANTO()
    santo.load_model(args.model)
    santo.load_model = lambda model_dir: santo  # the model is loaded once for all the targets
    errors = []
    for index, target_file in enumerate(target_files):
        if target_file in done:
            continue
        logging.info(f"Predicting {index + 1}/{len(target_files)} {target_file}")
        try:
            predictions, _, target_stats_df = santo.predict(args.lcs_dir, [target_file], args.model,
                                                            batch_size=args.batch_size, plot=args.plot,
                                                            tagged_data=True, threshold=args.threshold,
                                                            fill_gaps=args.fill_gaps, min_gap_days=args.min_gap_days)
            np.save(f"{scores_dir}/{target_file}.npy", predictions[target_file].astype(np.float32))
            stats_df = pd.concat([stats_df, target_stats_df], ignore_index=True) if len(stats_df) > 0 \
                else target_stats_df
            stats_df.to_csv(stats_file, index=False)
        except Exception as e:
            logging.exception(f"Error with target file {target_file}")
            errors.append({'target_file': target_file, 'error': repr(e)})
    if errors:
        pd.DataFrame(errors).to_csv(f"{args.out_dir}/predict_errors.csv", index=False)
    logging.info(f"Predict stage finished for {len(target_files)} files ({len(errors)} errors): {summary(stats_df)}")


def plot_event(time, flux, min_index, max_index, it_start, it_end, title, file, figsize):
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 1, figsize=figsize, constrained_layout=True)
    fig.suptitle(title)
    oot = np.ones(max_index - min_index, dtype=bool)
    oot[it_start - min_index:it_end - min_index] = False
    window_time = time[min_index:max_index]
    window_flux = flux[min_index:max_index]
    axs.scatter(window_time[oot], window_flux[oot], color='blue')
    axs.scatter(window_time[~oot], window_flux[~oot], color='red')
    axs.set_xlabel("Time (TBJD)", size=30)
    axs.set_ylabel("Flux norm.", size=30)
    plt.savefig(file, bbox_inches='tight')
    plt.close(fig)


def build_target(object_id, sector, cadence, target_dir, cache_dir, attempts=3):
    from lcbuilder.lcbuilder_class import LcBuilder
    from lcbuilder.objectinfo.MissionObjectInfo import MissionObjectInfo
    from lcbuilder.objectinfo.preparer.MissionLightcurveBuilder import MissionLightcurveBuilder
    os.makedirs(target_dir, exist_ok=True)
    for attempt in range(1, attempts + 1):
        try:
            lcbuild = MissionLightcurveBuilder().build(
                MissionObjectInfo([int(sector)], object_id, cadence=[cadence], author=['SPOC', 'TESS-SPOC'],
                                  high_rms_enabled=False), target_dir, cache_dir)
            break
        except Exception:
            if attempt == attempts:
                raise
            logging.exception(f"Download of {object_id} failed (attempt {attempt}/{attempts}), retrying")
            time_module.sleep(30 * attempt)
    try:
        LcBuilder()._LcBuilder__plot_periodogram(lcbuild.lc, 0.05, 15, 10, object_id,
                                                 f"{target_dir}/{object_id}_periodogram.png")
    except Exception:
        logging.exception(f"Periodogram failed for {object_id}")
    lcbuild.lc_data.to_csv(f"{target_dir}/lc_data.csv", index=False)
    lc_df = pd.DataFrame({'time': lcbuild.lc.time.value, 'flux': lcbuild.lc.flux.value,
                          'flux_err': lcbuild.lc.flux_err.value})
    lc_df = lc_df.apply(pd.to_numeric, errors='coerce')
    lc_df.to_csv(f"{target_dir}/lc.csv", index=False)
    dump_times = momentum_dump_times(lcbuild.lc_data['time'].to_numpy(), lcbuild.lc_data['quality'].to_numpy())
    return lcbuild, dump_times


def vet_stage(args):
    from watson.watson import Watson, SingleTransitProcessInput
    stats_df = pd.read_csv(f"{args.out_dir}/stats.csv")
    fp_df = stats_df.loc[stats_df['type'] == 'fp'].copy()
    if args.limit is not None:
        fp_df = fp_df.iloc[:args.limit]
    tois_df, search_df = search_tois(args.tois)
    selection = []
    built_targets = {}
    for _, row in fp_df.iterrows():
        target_file = row['target_file']
        object_id = target_file[:-4]
        event = {'target_file': target_file, 'object_id': object_id, 't0': row['t0'],
                 'duration_points': row['duration_points'], 'depth': row['depth'], 'snr': row['snr'],
                 'max_score': row['max_score'], 'reason': 'kept', 'sheet': ''}
        if not args.keep_unmeasured and not np.isfinite(row['snr']):
            event['reason'] = 'no_stats'
            selection.append(event)
            continue
        try:
            content, time_key, flux_key, _ = load_prediction_file(f"{args.lcs_dir}/{target_file}")
            time, flux = content[time_key], content[flux_key]
            tois_for_target_df = tois_df.loc[tois_df['Object Id'] == object_id]
            toi_mask = toi_transits_mask(time, tois_for_target_df)
            time, flux = time[~toi_mask], flux[~toi_mask]
            reason, window = select_fp_event(time, row['t0'], int(row['duration_points']), args.cadence,
                                             tois_for_target_df, toi_tolerance_days=args.toi_tolerance_days,
                                             half_window_factor=args.half_window_factor)
            if reason is not None:
                event['reason'] = reason
                selection.append(event)
                continue
            t0_index, min_index, max_index = window
            target_dir = f"{args.out_dir}/{object_id}"
            if object_id not in built_targets:
                sector = search_df.loc[search_df['Object Id'] == object_id, 'Sectors'].values[0]
                built_targets[object_id] = build_target(object_id, sector, args.cadence, target_dir, args.cache_dir)
            lcbuild, dump_times = built_targets[object_id]
            if has_momentum_dump(time[min_index], time[max_index - 1], dump_times):
                event['reason'] = 'momentum_dump'
                selection.append(event)
                continue
            duration_points = int(row['duration_points'])
            it_start = max(t0_index - duration_points // 2, min_index)
            it_end = min(t0_index + duration_points - duration_points // 2, max_index)
            duration_minutes = duration_points * args.cadence / 60
            Watson.plot_single_transit(SingleTransitProcessInput(
                target_dir, object_id, 0, f"{target_dir}/lc.csv", f"{target_dir}/lc_data.csv", f"{target_dir}/tpfs",
                lcbuild.tpf_apertures, row['t0'], 1 - row['depth'], duration_minutes, 10, 0.05, 10, None))
            sheet = f"{target_dir}/{object_id}_{args.cadence}_t0_{row['t0']}_st.png"
            shutil.move(f"{target_dir}/single_transit_0_T0_{row['t0']}.png", sheet)
            title = (f"{target_file} T0={row['t0']:.4f} Duration(h)={duration_minutes / 60:.2f} "
                     f"S/N={row['snr']:.2f} Max Score={row['max_score']:.2f}")
            plot_event(time, flux, 0, len(time), it_start, it_end, title,
                       f"{target_dir}/{object_id}_{args.cadence}_t0_{row['t0']}_all.png", (45, 7))
            plot_event(time, flux, min_index, max_index, it_start, it_end, title,
                       f"{target_dir}/{object_id}_{args.cadence}_t0_{row['t0']}.png", (14, 7))
            event['sheet'] = sheet
        except Exception as e:
            logging.exception(f"Error processing {object_id} {row['t0']}")
            event['reason'] = 'error'
            event['error'] = repr(e)
        selection.append(event)
        pd.DataFrame(selection).to_csv(f"{args.out_dir}/vetting_selection.csv", index=False)
    selection_df = pd.DataFrame(selection)
    selection_df.to_csv(f"{args.out_dir}/vetting_selection.csv", index=False)
    if len(selection_df) > 0:
        logging.info(f"Vet stage finished: {selection_df['reason'].value_counts().to_dict()}")


def plot_fit(fit, periods, allowed, title, file):
    import matplotlib.pyplot as plt
    search = fit['search']
    fig, axs = plt.subplots(1, 2, figsize=(18, 6), constrained_layout=True, gridspec_kw={'width_ratios': [2, 1]})
    fig.suptitle(title)
    window_time, window_flux = search['window_time'], search['window_flux']
    axs[0].scatter(window_time, window_flux, s=4, color='steelblue', label='data')
    edges = np.linspace(window_time.min(), window_time.max(), 51)
    bins = np.digitize(window_time, edges)
    binned = [(window_time[bins == b].mean(), window_flux[bins == b].mean()) for b in np.unique(bins)]
    axs[0].scatter(*zip(*binned), color='darkorange', s=30, label='binned (50 bins)')
    order = np.argsort(window_time)
    axs[0].plot(window_time[order], search['model'][order], color='red', label='box + baseline')
    axs[0].set_xlabel('Time (BTJD)')
    axs[0].set_ylabel('Relative flux')
    axs[0].legend()
    if len(periods) > 0:
        bins = np.geomspace(max(np.min(periods), 1e-2), np.max(periods), 60)
        axs[1].hist(periods, bins=bins, color='lightgray', label='duration + b + star')
        if len(allowed) > 0:
            axs[1].hist(allowed, bins=bins, color='seagreen', label='allowed by the data')
        axs[1].set_xscale('log')
        axs[1].set_xlabel('Period (d)')
        axs[1].legend()
    plt.savefig(file, bbox_inches='tight')
    plt.close(fig)


def fit_one_event(args, row, tois_df, other_t0s):
    """Characterizes one kept event. Returns the candidates.csv row."""
    cadence_days = args.cadence / 86400
    exposure_days = cadence_days
    max_gap_days = max(1200.0, 2.0 * args.cadence) / 86400
    object_id = row['object_id']
    result = {'target_file': row['target_file'], 'object_id': object_id, 't0_santo': row['t0'],
              'max_score': row['max_score'], 'status': 'candidate', 'flags': ''}
    content, time_key, flux_key, _ = load_prediction_file(f"{args.lcs_dir}/{row['target_file']}")
    time, flux = content[time_key], content[flux_key]
    tois_for_target_df = tois_df.loc[tois_df['Object Id'] == object_id]
    if close_to_toi(row['t0'], tois_for_target_df, args.toi_tolerance_days):
        result['status'] = 'toi'
        return result
    t0_guess = row['t0']
    duration_guess = row['duration_points'] * cadence_days
    result['guess_source'] = 'santo_region'
    scores_file = f"{args.scores_dir or args.out_dir + '/scores'}/{row['target_file']}.npy"
    if os.path.exists(scores_file):
        scores = np.load(scores_file)
        if len(scores) == len(time):
            extent = score_extent(time, scores, row['t0'], int(row['duration_points']),
                                  threshold=args.extent_threshold)
            if extent is not None and extent[1] >= duration_guess:
                t0_guess, duration_guess = extent
                result['guess_source'] = f'score>={args.extent_threshold}'
    result.update({'t0_guess': t0_guess, 'duration_guess_h': duration_guess * 24})
    keep = ~toi_transits_mask(time, tois_for_target_df) & np.isfinite(flux) & (flux > 1e-7)
    time, flux = time[keep], flux[keep]
    rng = np.random.default_rng(zlib.crc32(f"{object_id}_{row['t0']}".encode()))
    fit = stfit.fit_event(time, flux, t0_guess, duration_guess, exposure_days, cadence_days,
                          min_max_duration=args.min_max_duration_h / 24)
    if fit is None:
        result['status'] = 'fit_failed'
        return result
    null = stfit.null_distribution(time, flux, fit, exposure_days, cadence_days, max_gap_days,
                                   n_positions=args.null_positions, excluded_times=other_t0s, rng=rng)
    significance = stfit.false_alarm_statistics(fit['snr'], null, len(time) * cadence_days, duration_guess)
    beta = significance['beta'] if np.isfinite(significance['beta']) else 1.0
    errors = stfit.injection_recovery(time, flux, fit, exposure_days, cadence_days, max_gap_days,
                                      n_injections=args.injections, excluded_times=other_t0s, rng=rng)
    if errors['n_injections'] > 0:
        fit.update({'t0_err': errors['t0_err'], 'duration_err': errors['duration_err'], 'depth_err': errors['depth_err']})
    else:
        fit['depth_err'] = fit['depth_err'] * beta
    depth_err_white = fit['search']['depth_err'][fit['search']['best']]
    result.update({'t0': fit['t0'], 't0_err': fit['t0_err'], 'duration_h': fit['duration'] * 24,
                   'duration_err_h': fit['duration_err'] * 24, 'depth_ppt': fit['depth'] * 1e3,
                   'depth_err_ppt': fit['depth_err'] * 1e3, 'depth_bias': errors['depth_bias'],
                   'n_injections': errors['n_injections'], 'snr': fit['snr'], 'beta': beta,
                   'snr_red': fit['snr'] / beta, 'p_value': significance['p_value'],
                   'expected_false': significance['expected_false'], 'n_null': significance['n_null']})
    alternatives = stfit.alternative_models(time, flux, fit, exposure_days, cadence_days, beta=beta)
    result.update(alternatives)
    morphology = stfit.morphology_flags(alternatives)
    flags = (['grid_edge'] if fit['grid_edge'] else []) + morphology
    star = tois_for_target_df.iloc[0] if len(tois_for_target_df) > 0 else None
    star_radius = star['Stellar Radius (R_Sun)'] if star is not None else np.nan
    star_mass = star['Stellar Mass (M_Sun)'] if star is not None else np.nan
    periods, allowed = np.array([]), np.array([])
    if np.isfinite(star_radius) and np.isfinite(star_mass) and star_radius > 0 and star_mass > 0:
        star_radius_err = np.nan_to_num(star['Stellar Radius (R_Sun) err'])
        star_mass_err = np.nan_to_num(star['Stellar Mass (M_Sun) err'])
        radius = star_radius * np.sqrt(fit['depth']) * stfit.R_SUN / stfit.R_EARTH
        radius_err = radius * np.sqrt((star_radius_err / star_radius) ** 2 + (fit['depth_err'] / (2 * fit['depth'])) ** 2)
        periods = stfit.sample_periods(fit['duration'], fit['duration_err'], fit['depth'], star_radius,
                                       star_radius_err, star_mass, star_mass_err, b_max=args.b_max,
                                       n_samples=args.period_samples, rng=rng)
        roche = stfit.roche_period(star_mass, star_radius)
        physical = periods >= roche
        epochs = stfit.epoch_grid_fits(time, flux, fit['duration'], exposure_days, cadence_days, fit['half_width'])
        labels = np.full(len(periods), 'roche', dtype=object)
        if np.any(physical):
            labels[physical] = stfit.classify_periods(periods[physical], fit['t0'], fit['depth'], depth_err_white,
                                                      epochs, beta=beta)
        allowed = periods[labels == 'single']
        fractions = {f"f_{label}": float(np.mean(labels == label)) for label in ('roche', 'excluded', 'repeat', 'single')}
        result.update({'star_radius': star_radius, 'star_radius_err': star_radius_err, 'star_mass': star_mass,
                       'star_mass_err': star_mass_err, 'rp_earth': radius, 'rp_err_earth': radius_err,
                       'period_roche': roche, **fractions, **stfit.period_summary(allowed)})
        if not np.any(physical):
            result['status'] = 'roche'
        elif len(allowed) == 0:
            result['status'] = 'periodic' if fractions['f_repeat'] > 0 else 'excluded_by_data'
        if fractions['f_repeat'] >= 0.01:
            flags.append('possible_repeat')
    else:
        flags.append('no_star')
    if result['status'] == 'candidate' and args.reject_morphology and morphology:
        result['status'] = 'morphology'
    if result['status'] == 'candidate' and ((args.min_snr_red is not None and result['snr_red'] < args.min_snr_red)
                                            or (args.max_expected_false is not None
                                                and result['expected_false'] > args.max_expected_false)):
        result['status'] = 'low_significance'
    result['flags'] = ';'.join(flags)
    target_dir = f"{args.out_dir}/{object_id}"
    os.makedirs(target_dir, exist_ok=True)
    title = (f"{object_id} T0={fit['t0']:.4f} T14={fit['duration'] * 24:.2f} h depth={fit['depth'] * 1e3:.2f} ppt "
             f"S/N={fit['snr']:.1f} S/N_red={fit['snr'] / beta:.1f} p={significance['p_value']:.3f} "
             f"status={result['status']}")
    plot_fit(fit, periods, allowed, title, f"{target_dir}/{object_id}_{args.cadence}_t0_{row['t0']}_fit.png")
    return result


def fit_stage(args):
    selection_df = pd.read_csv(f"{args.out_dir}/vetting_selection.csv")
    events_df = selection_df.loc[selection_df['reason'] == 'kept']
    if args.visual_file is not None:
        visual_df = pd.read_csv(args.visual_file)
        accepted = visual_df.loc[visual_df['accepted'].astype(bool)]
        keys = set(zip(accepted['target_file'], accepted['t0'].round(6)))
        events_df = events_df.loc[[(target, round(t0, 6)) in keys
                                   for target, t0 in zip(events_df['target_file'], events_df['t0'])]]
    if args.limit is not None:
        events_df = events_df.iloc[:args.limit]
    stats_df = pd.read_csv(f"{args.out_dir}/stats.csv")
    tois_df, _ = search_tois(args.tois)
    rows = []
    for _, row in events_df.iterrows():
        logging.info(f"Fitting {row['object_id']} t0={row['t0']}")
        other_t0s = stats_df.loc[(stats_df['target_file'] == row['target_file']) & (stats_df['type'] == 'fp')
                                 & (np.abs(stats_df['t0'] - row['t0']) > 1e-6), 't0'].to_numpy()
        try:
            rows.append(fit_one_event(args, row, tois_df, other_t0s))
        except Exception as e:
            logging.exception(f"Error fitting {row['object_id']} {row['t0']}")
            rows.append({'target_file': row['target_file'], 'object_id': row['object_id'], 't0_santo': row['t0'],
                         'status': 'error', 'flags': repr(e)})
        pd.DataFrame(rows).to_csv(f"{args.out_dir}/candidates.csv", index=False)
    candidates_df = pd.DataFrame(rows)
    candidates_df.to_csv(f"{args.out_dir}/candidates.csv", index=False)
    if len(candidates_df) > 0:
        logging.info(f"Fit stage finished: {candidates_df['status'].value_counts().to_dict()}")
        if 'snr_red' in candidates_df:
            significant = candidates_df.loc[(candidates_df['status'] == 'candidate') & (candidates_df['snr_red'] >= 7.1)
                                            & (candidates_df['expected_false'] < 0.1)]
            logging.info(f"Candidates with S/N_red >= 7.1 and expected false alarms < 0.1 (not applied): "
                         f"{len(significant)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stage', choices=['predict', 'vet', 'fit'])
    parser.add_argument('--cadence', type=int, required=True, help="Cadence of the light curves in seconds.")
    parser.add_argument('--lcs-dir', required=True, help="Directory with the 'TIC <id>.csv' tagged light curves.")
    parser.add_argument('--out-dir', required=True, help="Output directory, never the input one.")
    parser.add_argument('--model', help="SANTO model file (predict stage).")
    parser.add_argument('--tois', default=os.path.expanduser('~') + '/.sherlockpipe/tois.csv')
    parser.add_argument('--cache-dir', default=os.path.expanduser('~') + '/', help="lcbuilder caches root.")
    parser.add_argument('--batch-size', type=int, default=1024)
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--no-fill-gaps', dest='fill_gaps', action='store_false',
                        help="Do not zero-fill the long gaps (exoml <= 1.4.0 behaviour).")
    parser.add_argument('--min-gap-days', type=float, default=0.25)
    parser.add_argument('--toi-tolerance-days', type=float, default=0.1)
    parser.add_argument('--half-window-factor', type=float, default=3)
    parser.add_argument('--keep-unmeasured', action='store_true',
                        help="Vet FPs whose depth and S/N could not be measured (rejected as 'no_stats' by default).")
    parser.add_argument('--visual-file', help="Fit stage: CSV with target_file, t0 and accepted columns.")
    parser.add_argument('--scores-dir', help="Fit stage: directory with the predict scores (default <out-dir>/scores).")
    parser.add_argument('--extent-threshold', type=float, default=0.2,
                        help="Fit stage: score threshold of the region used as initial duration and mid-time.")
    parser.add_argument('--min-max-duration-h', type=float, default=0.0,
                        help="Fit stage: minimum value of the longest duration of the grid, in hours.")
    parser.add_argument('--null-positions', type=int, default=300)
    parser.add_argument('--injections', type=int, default=100)
    parser.add_argument('--period-samples', type=int, default=20000)
    parser.add_argument('--b-max', type=float, default=0.9)
    parser.add_argument('--min-snr-red', type=float, help="Fit stage: optional cut on S/N / beta.")
    parser.add_argument('--keep-morphology', dest='reject_morphology', action='store_false',
                        help="Fit stage: keep as candidates the events flagged bump_adjacent (rejected by default "
                             "with status 'morphology').")
    parser.add_argument('--max-expected-false', type=float,
                        help="Fit stage: optional cut on the expected false alarms in the light curve.")
    parser.add_argument('--plot', action='store_true', help="Plot light curve, scores and spectrum per target.")
    parser.add_argument('--limit', type=int, help="Only process the first N files (predict) or FPs (vet).")
    args = parser.parse_args()
    if os.path.abspath(args.out_dir) == os.path.abspath(args.lcs_dir):
        parser.error("--out-dir must differ from --lcs-dir so the original results are not overwritten")
    os.makedirs(args.out_dir, exist_ok=True)
    setup_logging(f"{args.out_dir}/{args.stage}.log")
    logging.info(f"Arguments: {vars(args)}")
    if args.stage == 'predict':
        if args.model is None:
            parser.error("--model is required for the predict stage")
        predict_stage(args)
    elif args.stage == 'vet':
        vet_stage(args)
    else:
        fit_stage(args)


if __name__ == '__main__':
    main()
