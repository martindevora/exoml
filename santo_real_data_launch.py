"""
Builds the SANTO training / validation set from real light curves of several missions
(exoml.santo.santo_real_data_generator, sources in exoml.santo.real_data_sources).

Every light curve is injected at its native cadence and each realization is binned to a cadence drawn uniformly in
60-1800 s, so the network does not depend on the cadences of one mission. Excluded so that no real transit or
eclipse is labelled as a negative and no star of the SANTO calibration or searches is used for training: TOI hosts,
confirmed-planet hosts, KOIs, the TESS (Prsa et al. 2022) and Kepler (Kirk et al. 2016) eclipsing binaries, NGTS stars
within 10 arcsec of a TOI or confirmed planet (Gaia DR3 eclipsing binaries only with --ngts-gaia-check), and every
star with a light curve in --exclude-lcs-dirs.

Usage:
    python santo_real_data_launch.py --output-dir /mnt/e/data/scratch/ml/santo/training_data \
        --sources-dir /mnt/e/data/scratch/ml/santo/training_sources --workers 8
"""
import argparse
import json
import logging
import multiprocessing
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

from exoml.santo import real_data_sources as sources
from exoml.santo.santo_real_data_generator import DatasetConfig, SantoRealDataGenerator

DEFAULT_COUNTS = {'tess_20': 1000, 'tess_120': 2000, 'tess_ffi': 1000, 'kepler_sc': 1500, 'kepler_lc': 1500,
                  'ngts': 2500}
TESS_SECTORS = {'tess_20': range(27, 100), 'tess_120': range(1, 100), 'tess_ffi': range(1, 100)}


def process_one(output_dir, config, seed, row, path, label):
    generator = SantoRealDataGenerator(output_dir, config, seed)
    if generator.done(row['object_id'], row['mission'], label):
        return 0
    time, flux, radius, logg = sources.read(row, path)
    return generator.process(row['object_id'], row['mission'], label, time, flux, radius, logg)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--sources-dir', required=True)
    for source, count in DEFAULT_COUNTS.items():
        parser.add_argument(f"--{source.replace('_', '-')}", type=int, default=count, help=f"light curves ({count})")
    parser.add_argument('--realizations', type=int, default=3)
    parser.add_argument('--keep-negative-windows', type=float, default=0.5)
    parser.add_argument('--seed', type=int, default=20261121)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--downloads', type=int, default=8)
    parser.add_argument('--tois', default=os.path.expanduser('~/.sherlockpipe/tois.csv'))
    parser.add_argument('--exofop-tois', default=None)
    parser.add_argument('--exclude-lcs-dirs', nargs='*', default=[])
    parser.add_argument('--ngts-gaia-check', action='store_true')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)-8s %(message)s',
                        handlers=[logging.StreamHandler(sys.stdout)])
    os.makedirs(args.output_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    excluded, excluded_counts = sources.exclusions(args.sources_dir, args.tois, args.exofop_tois,
                                                   args.exclude_lcs_dirs)
    logging.info(f"Excluded: {excluded_counts}")
    selected = []
    for source in DEFAULT_COUNTS:
        count = getattr(args, source)
        if count <= 0:
            continue
        if source.startswith('tess'):
            table = sources.tess_candidates(source, TESS_SECTORS[source], args.sources_dir)
        elif source.startswith('kepler'):
            table = sources.kepler_candidates(source, args.sources_dir)
        else:
            table = sources.ngts_candidates(args.sources_dir)
        chosen = sources.select(table, excluded, count, rng, args.sources_dir, args.ngts_gaia_check)
        logging.info(f"{source}: {len(table)} candidate files, {len(chosen)} selected")
        selected.append(chosen)
    selected = pd.concat(selected, ignore_index=True)
    selected.to_csv(os.path.join(args.output_dir, 'selected_light_curves.csv'), index=False)
    config = DatasetConfig(realizations=args.realizations, keep_negative_windows=args.keep_negative_windows)
    failed, downloaded = [], []
    # all downloads first, then the processing in spawned workers (forking a process that runs download threads
    # can deadlock the children)
    with ThreadPoolExecutor(args.downloads) as pool:
        pending = {pool.submit(sources.download, row.to_dict(), args.sources_dir, args.seed): row
                   for _, row in selected.iterrows()}
        for done, future in enumerate(as_completed(pending)):
            row = pending[future]
            try:
                path, label = future.result()
                downloaded.append((row.to_dict(), path, label))
            except Exception as error:
                failed.append({'source': row['source'], 'object_id': row['object_id'], 'stage': 'download',
                               'error': repr(error)})
            if done % 500 == 0:
                logging.info(f"Downloaded {done + 1}/{len(pending)}")
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context('spawn')) as workers:
        jobs = {workers.submit(process_one, args.output_dir, config, args.seed, row, path, label): row
                for row, path, label in downloaded}
        for done, future in enumerate(as_completed(jobs)):
            try:
                future.result()
            except Exception as error:
                row = jobs[future]
                failed.append({'source': row['source'], 'object_id': row['object_id'], 'stage': 'process',
                               'error': repr(error)})
            if done % 500 == 0:
                logging.info(f"Processed {done + 1}/{len(jobs)}")
    pd.DataFrame(failed, columns=['source', 'object_id', 'stage', 'error']).to_csv(
        os.path.join(args.output_dir, 'failed.csv'), index=False)
    here = os.path.dirname(os.path.abspath(__file__))
    commit = subprocess.run(['git', '-C', here, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(['git', '-C', here, 'status', '--porcelain', '--untracked-files=no'],
                                capture_output=True, text=True).stdout.strip())
    summary = SantoRealDataGenerator(args.output_dir, config, args.seed).finalize(
        {'arguments': vars(args), 'exoml_commit': commit, 'exoml_dirty': dirty, 'failed': len(failed),
         'excluded': excluded_counts, 'selected': selected['source'].value_counts().to_dict()})
    logging.info(json.dumps({k: summary[k] for k in ('windows', 'curves', 'by_split', 'by_mission',
                                                      'cadence_quantiles_s', 'windows_with_tags', 'planets',
                                                      'failed')}, default=str))


if __name__ == '__main__':
    main()
