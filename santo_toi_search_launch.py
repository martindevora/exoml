"""
SANTO (MORIARTY) search over TESS Objects of Interest.

Stage ``predict`` scores every ``TIC <id>.csv`` light curve of ``--lcs-dir`` (tagged with
the known TOI transits, one sector and one cadence per file) and writes ``stats.csv`` with
the TP/FN/FP regions and ``scores/<file>.npy`` with the per-cadence scores.

Stage ``vet`` takes the FPs of ``stats.csv``, applies the selection rules of
``exoml.santo.single_transits.selection``, builds the light curve and pixel data of the
targets with surviving events and writes one WATSON single-transit vetting sheet plus zoom
and global plots per event. ``vetting_selection.csv`` lists every FP with the reason it
was rejected (``no_stats``, ``known_transit``, ``window``, ``gaps``, ``momentum_dump``,
``error``) or ``kept``.

Stage ``fit`` characterizes the kept events (optionally only those accepted in the visual
inspection, ``--visual-file``) with ``exoml.santo.single_transits.characterize_event``: box fit with
polynomial baseline, empirical false-alarm probability and red-noise factor, planet radius
and the period posterior allowed by the duration, the Roche limit and the other epochs
observed. ``candidates.csv`` lists every event with its ``status``: ``candidate``,
``known_transit`` (the TOI catalog used now has a transit there), ``roche``, ``excluded_by_data``,
``periodic``, ``morphology`` (a significant brightening next to the dip, i.e. the dip is
the decrease after an increase; disabled with ``--keep-morphology``), ``low_significance``
(only with the optional significance cuts), ``fit_failed``, ``like_rejected`` (like the events
rejected as periodic or by morphology in the same light curve), ``incomplete_transit`` (the fitted
transit and half a duration at each side are not fully covered by data), ``duplicate`` (fitted to the same
transit as another event of the light curve, ``duplicate_of``) or ``error``.

This launcher only handles what is specific to the TOI search (catalog, files, downloads
and WATSON); the search itself is the reusable ``exoml.santo.single_transits`` package,
also used by SHERLOCK.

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

import numpy as np
import pandas as pd

from exoml.santo.santo_predict_generator import load_prediction_file
from exoml.santo.single_transits import CharacterizationOptions, StarParameters, characterize_event, \
    duplicate_events, event_seed, AUXILIARY_COLUMNS, AUXILIARY_FLAG_NAMES, auxiliary_from_lc_data, \
    similar_to_rejected_events, \
    known_transits_from_archive, known_transits_from_tois, known_transits_mask, momentum_dump_times, select_event
from exoml.santo.single_transits.plots import characterization_title, plot_auxiliary, plot_characterization, \
    plot_event, plot_significance
from exoml.santo.single_transits.regions import STATS_COLUMNS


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


def target_sector(object_id, tois_df, search_df):
    """
    First listed sector of the target, the one its search light curve was built from. Targets
    that no longer pass the search selection (the TOI catalog is updated: periods revised,
    detections reassigned) fall back to the first sector listed in the whole catalog.
    """
    sectors = search_df.loc[search_df['Object Id'] == object_id, 'Sectors']
    if len(sectors) == 0:
        sectors = tois_df.loc[tois_df['Object Id'] == object_id, 'Sectors'].astype(str).str.split(',').str[0]
    if len(sectors) == 0:
        raise ValueError(f"{object_id} is not in the TOI catalog")
    return sectors.values[0]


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


def known_transits_of(object_id, tois_df, args):
    """
    Known transits of a target: its TOIs (global tolerance) and, with ``--confirmed-planets``,
    the planets of the NASA Exoplanet Archive table (``tic_id`` column; their own tolerance,
    see ``known_transits_from_archive``).
    """
    known = known_transits_from_tois(tois_df.loc[tois_df['Object Id'] == object_id])
    if getattr(args, 'confirmed_planets', None):
        if not hasattr(args, '_confirmed_planets_df'):
            args._confirmed_planets_df = pd.read_csv(args.confirmed_planets)
        planets = args._confirmed_planets_df
        known += known_transits_from_archive(planets.loc[planets['tic_id'] == object_id])
    return known


def vet_stage(args):
    import socket
    from watson.watson import Watson, SingleTransitProcessInput
    # a connection that dies silently (e.g. after the machine sleeps) must fail and be retried, not hang forever
    socket.setdefaulttimeout(args.network_timeout_s)
    stats_df = pd.read_csv(f"{args.out_dir}/stats.csv")
    fp_df = stats_df.loc[stats_df['type'] == 'fp'].copy()
    if args.limit is not None:
        fp_df = fp_df.iloc[:args.limit]
    tois_df, search_df = search_tois(args.tois)
    selection_file = f"{args.out_dir}/vetting_selection.csv"
    selection = []
    done = set()
    if os.path.exists(selection_file):
        # resume: keep finished events and retry the ones that failed
        previous = pd.read_csv(selection_file)
        previous = previous.loc[previous['reason'] != 'error']
        selection = previous.to_dict('records')
        done = set(zip(previous['target_file'], previous['t0'].round(6)))
    built_target = (None, None)
    for _, row in fp_df.iterrows():
        target_file = row['target_file']
        object_id = target_file[:-4]
        if (target_file, round(row['t0'], 6)) in done:
            continue
        event = {'target_file': target_file, 'object_id': object_id, 't0': row['t0'],
                 'duration_points': row['duration_points'], 'depth': row['depth'], 'snr': row['snr'],
                 'max_score': row['max_score'], 'reason': 'kept', 'sheet': ''}
        try:
            content, time_key, flux_key, _ = load_prediction_file(f"{args.lcs_dir}/{target_file}")
            time, flux = content[time_key], content[flux_key]
            known_transits = known_transits_of(object_id, tois_df, args)
            known_mask = known_transits_mask(time, known_transits)
            time, flux = time[~known_mask], flux[~known_mask]
            snr = None if args.keep_unmeasured else row['snr']
            reason, window = select_event(time, row['t0'], int(row['duration_points']), args.cadence, known_transits,
                                          snr=snr, tolerance_days=args.toi_tolerance_days,
                                          half_window_factor=args.half_window_factor)
            if reason is not None:
                event['reason'] = reason
                selection.append(event)
                continue
            t0_index, min_index, max_index = window
            target_dir = f"{args.out_dir}/{object_id}"
            if built_target[0] != object_id:
                # only the current target is kept in memory: the FPs of a target are consecutive in stats.csv
                sector = target_sector(object_id, tois_df, search_df)
                built_target = (object_id, build_target(object_id, sector, args.cadence, target_dir, args.cache_dir))
            lcbuild, dump_times = built_target[1]
            lc_time = lcbuild.lc.time.value
            if not np.nanmin(lc_time) <= row['t0'] <= np.nanmax(lc_time):
                raise ValueError(f"Downloaded light curve ({np.nanmin(lc_time):.2f}-{np.nanmax(lc_time):.2f}) does "
                                 f"not contain t0 {row['t0']:.2f}")
            reason, _ = select_event(time, row['t0'], int(row['duration_points']), args.cadence, known_transits,
                                     dump_times=dump_times, tolerance_days=args.toi_tolerance_days,
                                     half_window_factor=args.half_window_factor)
            if reason is not None:
                event['reason'] = reason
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
            watson_sheet = f"{target_dir}/single_transit_0_T0_{row['t0']}.png"
            if os.path.exists(watson_sheet):
                shutil.move(watson_sheet, sheet)
            else:
                # WATSON skips events whose window has no data in its own products (e.g. the TPFs)
                logging.warning(f"WATSON made no sheet for {object_id} {row['t0']}")
                event['note'] = 'no_watson_sheet'
                sheet = ''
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
        pd.DataFrame(selection).to_csv(selection_file, index=False)
    selection_df = pd.DataFrame(selection)
    selection_df.to_csv(selection_file, index=False)
    if len(selection_df) > 0:
        logging.info(f"Vet stage finished: {selection_df['reason'].value_counts().to_dict()}")


def star_from_tois(tois):
    """Stellar parameters of the first TOI row of the target, or ``None``."""
    if len(tois) == 0:
        return None
    toi = tois.iloc[0]
    return StarParameters(radius=toi['Stellar Radius (R_Sun)'], mass=toi['Stellar Mass (M_Sun)'],
                          radius_err=np.nan_to_num(toi['Stellar Radius (R_Sun) err']),
                          mass_err=np.nan_to_num(toi['Stellar Mass (M_Sun) err']))


def characterization_options(args):
    return CharacterizationOptions(extent_threshold=args.extent_threshold,
                                   min_max_duration_days=args.min_max_duration_h / 24,
                                   known_transit_tolerance_days=args.toi_tolerance_days,
                                   null_positions=args.null_positions, injections=args.injections,
                                   period_samples=args.period_samples, b_max=args.b_max,
                                   reject_morphology=args.reject_morphology, min_snr_red=args.min_snr_red,
                                   max_expected_false=args.max_expected_false,
                                   significance_only=args.significance_only,
                                   auxiliary_only=args.auxiliary_only, periods_only=args.periods_only,
                                   auxiliary_false_flag_rate=args.auxiliary_false_flag_rate)


def auxiliary_series(target_dir):
    """Auxiliary series of the target from the ``lc_data.csv`` written by the vet stage; None when missing."""
    lc_data_file = f"{target_dir}/lc_data.csv"
    return auxiliary_from_lc_data(pd.read_csv(lc_data_file)) if os.path.exists(lc_data_file) else None


def fit_one_event(args, row, tois_df, other_t0s, period_inputs=None):
    """Characterizes one kept event. Returns the candidates.csv row."""
    object_id = row['object_id']
    content, time_key, flux_key, _ = load_prediction_file(f"{args.lcs_dir}/{row['target_file']}")
    time, flux = content[time_key], content[flux_key]
    tois = tois_df.loc[tois_df['Object Id'] == object_id]
    scores_file = f"{args.scores_dir or args.out_dir + '/scores'}/{row['target_file']}.npy"
    scores = np.load(scores_file) if os.path.exists(scores_file) else None
    auxiliary = auxiliary_series(f"{args.out_dir}/{object_id}")
    characterized = characterize_event(time, flux, row['t0'], int(row['duration_points']), args.cadence,
                                       scores=scores, star=star_from_tois(tois),
                                       known_transits=known_transits_of(object_id, tois_df, args),
                                       other_event_times=other_t0s,
                                       options=characterization_options(args), seed=event_seed(object_id, row['t0']),
                                       auxiliary=auxiliary, period_inputs=period_inputs)
    result = {'target_file': row['target_file'], 'object_id': object_id, 'max_score': row['max_score'],
              **characterized.result}
    if characterized.fit is not None:
        target_dir = f"{args.out_dir}/{object_id}"
        os.makedirs(target_dir, exist_ok=True)
        prefix = f"{target_dir}/{object_id}_{args.cadence}_t0_{row['t0']}"
        if characterized.null is not None:
            # the null S/N values, to recompute or re-plot the significance without searching again
            np.savez(f"{prefix}_null.npz", snr_max=characterized.null['snr_max'],
                     snr_fixed=characterized.null['snr_fixed'])
        # a failed figure must not discard the measurement
        try:
            if not args.significance_only and not args.auxiliary_only and not args.periods_only:
                plot_characterization(characterized, characterization_title(object_id, characterized),
                                      f"{prefix}_fit.png")
            if auxiliary and not args.significance_only and not args.periods_only:
                plot_auxiliary(time, flux, auxiliary, result, f"{prefix}_aux.png",
                               title=f"{object_id} T0={result['t0']:.4f} "
                                     f"{result.get('flags') or result.get('auxiliary_flags') or ''}")
            if characterized.null is not None:
                plot_significance(characterized.null['snr_max'], characterized.result, f"{prefix}_fap.png",
                                  expected_false_threshold=args.max_expected_false or 0.01)
        except Exception:
            logging.exception(f"Fit plot failed for {object_id} {row['t0']}")
    return result


PERIOD_COLUMNS = ['star_radius', 'star_radius_err', 'star_mass', 'star_mass_err', 'rp_earth', 'rp_err_earth',
                  'period_roche', 'f_roche', 'f_excluded', 'f_repeat', 'f_single', 'f_grazing', 'period', 'period_p2.5',
                  'period_p16', 'period_p84', 'period_p97.5']
# statuses decided by the period constraints, recomputed with --periods-only
PERIOD_STATUSES = ['roche', 'excluded_by_data', 'periodic']
PERIOD_FLAGS = ['possible_repeat', 'grazing', 'no_star', 'no_periods']
SIGNIFICANCE_COLUMNS = ['snr', 'beta', 'snr_red', 'p_value', 'fap', 'fap_upper', 'fap_gumbel', 'gev_shape',
                        'gev_loc', 'gev_scale', 'gev_beyond_endpoint', 'gumbel_rejected', 'expected_false', 'expected_false_empirical', 'n_trials', 'n_null']


def update_stage(args, selection_df, stats_df, tois_df):
    """
    Recomputes some columns of the events of an existing candidates.csv whose status is in
    ``--statuses``, keeping the rest: the significance (null search, GEV FAP) with
    ``--significance-only``, the auxiliary series checks (and their flags) with
    ``--auxiliary-only``. The event seeds are deterministic, so the null positions and the
    fit are the original ones. Resumable: rows that already have the values are skipped.
    """
    if args.periods_only:
        name, columns, done_column = 'periods', PERIOD_COLUMNS + ['periods_b_max'], 'periods_b_max'
    elif args.auxiliary_only:
        name, columns, done_column = 'auxiliary', AUXILIARY_COLUMNS, 'centroids_x_shift'
    else:
        name, columns, done_column = 'significance', SIGNIFICANCE_COLUMNS, 'fap_upper'
    candidates_file = f"{args.out_dir}/candidates.csv"
    candidates_df = pd.read_csv(candidates_file)
    backup = f"{args.out_dir}/candidates_before_{name}.csv"
    if not os.path.exists(backup):
        shutil.copy(candidates_file, backup)
    for column in columns:
        if column not in candidates_df:
            candidates_df[column] = np.nan
    for column in ('gumbel_rejected', 'flags', 'periods_b_max'):
        if column in candidates_df:
            candidates_df[column] = candidates_df[column].astype(object)
    todo = candidates_df.index[candidates_df['status'].isin(args.statuses) & candidates_df[done_column].isna()]
    logging.info(f"Updating the {name} of {len(todo)} events with status in {args.statuses}")
    for done, index in enumerate(todo, 1):
        candidate = candidates_df.loc[index]
        selected = selection_df.loc[(selection_df['target_file'] == candidate['target_file'])
                                    & (np.abs(selection_df['t0'] - candidate['t0_santo']) < 1e-6)]
        if len(selected) != 1:
            logging.warning(f"{candidate['object_id']} {candidate['t0_santo']} not found in vetting_selection.csv")
            continue
        row = selected.iloc[0]
        logging.info(f"Update {done}/{len(todo)} {row['object_id']} t0={row['t0']}")
        other_t0s = stats_df.loc[(stats_df['target_file'] == row['target_file']) & (stats_df['type'] == 'fp')
                                 & (np.abs(stats_df['t0'] - row['t0']) > 1e-6), 't0'].to_numpy()
        period_inputs = {'duration_err': candidate['duration_err_h'] / 24,
                         'beta': candidate['beta'] if np.isfinite(candidate['beta']) else 1.0}
        try:
            result = fit_one_event(args, row, tois_df, other_t0s, period_inputs=period_inputs)
        except Exception:
            logging.exception(f"Error updating {row['object_id']} {row['t0']}")
            continue
        if abs(result.get('t0', np.nan) - candidate['t0']) > 1e-9:
            logging.warning(f"{row['object_id']} {row['t0']}: refit t0 {result.get('t0')} differs from "
                            f"{candidate['t0']}")
        for column in columns:
            candidates_df.at[index, column] = result.get(column, np.nan)
        if args.periods_only:
            candidates_df.at[index, 'periods_b_max'] = 'none' if args.b_max is None else args.b_max
            flags = candidates_df.at[index, 'flags']
            flags = [flag for flag in (flags.split(';') if isinstance(flags, str) and flags else [])
                     if flag not in PERIOD_FLAGS]
            flags += [flag for flag in result.get('period_flags', '').split(';') if flag]
            candidates_df.at[index, 'flags'] = ';'.join(flags)
            # the period status first, then the morphology rejection, as in characterize_event
            if result.get('status') == 'incomplete_transit':
                candidates_df.at[index, 'status'] = 'incomplete_transit'
            elif result.get('period_status'):
                candidates_df.at[index, 'status'] = result['period_status']
            elif args.reject_morphology and 'bump_adjacent' in flags:
                candidates_df.at[index, 'status'] = 'morphology'
            else:
                candidates_df.at[index, 'status'] = 'candidate'
        if args.auxiliary_only:
            flags = candidates_df.at[index, 'flags']
            flags = [flag for flag in (flags.split(';') if isinstance(flags, str) and flags else [])
                     if flag not in AUXILIARY_FLAG_NAMES]
            candidates_df.at[index, 'flags'] = ';'.join(
                flags + [flag for flag in result.get('auxiliary_flags', '').split(';') if flag])
        candidates_df.to_csv(candidates_file, index=False)
    candidates_df.to_csv(candidates_file, index=False)
    return candidates_df


def mark_duplicates(candidates_df):
    """
    Events of a light curve fitted to the same transit as another one get ``status =
    'duplicate'`` and ``duplicate_of`` (the ``t0_santo`` of the kept event, the one with the
    highest SANTO score).
    """
    if len(candidates_df) == 0 or 't0' not in candidates_df:
        return candidates_df
    candidates_df = candidates_df.copy()
    if 'duplicate_of' not in candidates_df:
        candidates_df['duplicate_of'] = np.nan
    fitted = ~candidates_df['status'].isin(['duplicate', 'error', 'known_transit', 'fit_failed'])
    for _, target_df in candidates_df.loc[fitted].groupby('target_file'):
        duplicate_of = duplicate_events(target_df['t0'], target_df['duration_h'] / 24, target_df['max_score'])
        for index, kept in zip(target_df.index, duplicate_of):
            if kept >= 0:
                candidates_df.loc[index, ['status', 'duplicate_of']] = ['duplicate', target_df['t0_santo'].iloc[kept]]
    duplicates = int(np.sum(candidates_df['status'] == 'duplicate'))
    if duplicates > 0:
        logging.info(f"{duplicates} events fitted to the same transit as another event marked as duplicate")
    return candidates_df


_FIT_WORKER = {}


def _init_fit_worker(args, tois_df):
    _FIT_WORKER.update({'args': args, 'tois_df': tois_df})


def _fit_task(task):
    """Fits one event (``(row, other_t0s)``) in a worker; errors become ``status = 'error'`` rows."""
    row, other_t0s = task
    logging.info(f"Fitting {row['object_id']} t0={row['t0']}")
    try:
        return fit_one_event(_FIT_WORKER['args'], row, _FIT_WORKER['tois_df'], other_t0s)
    except Exception as e:
        logging.exception(f"Error fitting {row['object_id']} {row['t0']}")
        return {'target_file': row['target_file'], 'object_id': row['object_id'], 't0_santo': row['t0'],
                'status': 'error', 'flags': repr(e)}


def mark_like_rejected(candidates_df):
    """
    Candidates of a light curve whose depth and duration match the events already rejected in
    it as periodic or by morphology get ``status = 'like_rejected'``
    (``similar_to_rejected_events``).
    """
    if len(candidates_df) == 0 or 'depth_ppt' not in candidates_df:
        return candidates_df
    candidates_df = candidates_df.copy()
    for _, target_df in candidates_df.groupby('target_file'):
        similar = similar_to_rejected_events(target_df['status'], target_df['depth_ppt'], target_df['duration_h'])
        indexes = target_df.index[similar & (target_df['status'] == 'candidate').to_numpy()]
        candidates_df.loc[indexes, 'status'] = 'like_rejected'
    marked = int(np.sum(candidates_df['status'] == 'like_rejected'))
    if marked > 0:
        logging.info(f"{marked} candidates like the events rejected in their light curves marked as like_rejected")
    return candidates_df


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
    if args.significance_only or args.auxiliary_only or args.periods_only:
        update_stage(args, selection_df, stats_df, tois_df)
        return
    candidates_file = f"{args.out_dir}/candidates.csv"
    done = {}
    if args.resume and os.path.exists(candidates_file):
        previous = pd.read_csv(candidates_file)
        shutil.copy(candidates_file, f"{args.out_dir}/candidates_before_resume.csv")
        for _, previous_row in previous.loc[previous['status'] != 'error'].iterrows():
            done[(previous_row['target_file'], round(previous_row['t0_santo'], 6))] = previous_row.to_dict()
        logging.info(f"Resuming: {len(done)} events already fitted, errors are retried")
    rows, tasks = [], []
    for _, row in events_df.iterrows():
        key = (row['target_file'], round(row['t0'], 6))
        if key in done:
            rows.append(done[key])
            continue
        other_t0s = stats_df.loc[(stats_df['target_file'] == row['target_file']) & (stats_df['type'] == 'fp')
                                 & (np.abs(stats_df['t0'] - row['t0']) > 1e-6), 't0'].to_numpy()
        tasks.append((row, other_t0s))
    logging.info(f"Fitting {len(tasks)} events with {args.workers} workers")
    if args.workers > 1:
        import multiprocessing
        with multiprocessing.get_context('fork').Pool(args.workers, initializer=_init_fit_worker,
                                                      initargs=(args, tois_df)) as pool:
            for result in pool.imap(_fit_task, tasks):
                rows.append(result)
                pd.DataFrame(rows).to_csv(candidates_file, index=False)
    else:
        _init_fit_worker(args, tois_df)
        for task in tasks:
            rows.append(_fit_task(task))
            pd.DataFrame(rows).to_csv(candidates_file, index=False)
    candidates_df = mark_like_rejected(mark_duplicates(pd.DataFrame(rows)))
    candidates_df.to_csv(candidates_file, index=False)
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
    parser.add_argument('--confirmed-planets',
                        help="NASA Exoplanet Archive table (pscomppars columns with tic_id) of published planets to "
                             "mask and exclude as known transits, besides the TOIs.")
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
    parser.add_argument('--b-max', type=float, default=None,
                        help="Fit stage: maximum impact parameter of the period sampling (default 1 + k, grazing "
                             "transits included).")
    parser.add_argument('--min-snr-red', type=float, help="Fit stage: optional cut on S/N / beta.")
    parser.add_argument('--keep-morphology', dest='reject_morphology', action='store_false',
                        help="Fit stage: keep as candidates the events flagged bump_adjacent (rejected by default "
                             "with status 'morphology').")
    parser.add_argument('--max-expected-false', type=float,
                        help="Fit stage: optional cut on the expected false alarms in the light curve.")
    parser.add_argument('--plot', action='store_true', help="Plot light curve, scores and spectrum per target.")
    parser.add_argument('--workers', type=int, default=1, help="Fit stage: parallel processes for the events.")
    parser.add_argument('--resume', action='store_true',
                        help="Fit stage: keep the events already in candidates.csv and retry the errors.")
    parser.add_argument('--periods-only', action='store_true',
                        help="Fit stage: only recompute the radius, the periods and the statuses they decide (roche, "
                             "excluded_by_data, periodic) of the events of candidates.csv with status in --statuses, "
                             "with their duration error and beta.")
    parser.add_argument('--auxiliary-only', action='store_true',
                        help="Fit stage: only recompute the centroid, pointing and background checks (and their "
                             "flags) of the events of candidates.csv with status in --statuses.")
    parser.add_argument('--auxiliary-false-flag-rate', type=float, default=0.01,
                        help="Fit stage: probability that noise alone gives an event each auxiliary flag.")
    parser.add_argument('--significance-only', action='store_true',
                        help="Fit stage: only recompute the significance (null search, GEV FAP) of the events "
                             "of the existing candidates.csv with a status in --statuses.")
    parser.add_argument('--statuses', nargs='+', default=['candidate'],
                        help="Fit stage with --significance-only or --auxiliary-only: statuses of the events updated.")
    parser.add_argument('--network-timeout-s', type=float, default=300,
                        help="Vet stage: timeout of every network socket (MAST downloads).")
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
