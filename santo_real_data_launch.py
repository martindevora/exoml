"""
Builds the SANTO training / validation set from real TESS light curves (exoml.santo.santo_real_data_generator).

Stars: random SPOC 2-min (120 s, sectors given by --sectors-120) and TESS-SPOC FFI (600 s, sectors 27-55) light
curves, one sector per star, from the MAST bulk download scripts. Excluded so that no real transit or eclipse is
labelled as a negative and no star of the SANTO calibration or searches is used for training: TOI hosts (SHERLOCK
and ExoFOP TOI tables), hosts of confirmed planets, the TESS eclipsing binaries of Prsa et al. (2022) and every
star with a light curve in --exclude-lcs-dirs.

Usage:
    python santo_real_data_launch.py --output-dir /mnt/e/data/scratch/ml/santo/training_data \
        --sources-dir /mnt/e/data/scratch/ml/santo/training_sources --stars-120 3000 --stars-600 3000 --workers 8
"""
import argparse
import json
import logging
import multiprocessing
import os
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

from exoml.santo.santo_real_data_generator import DatasetConfig, SantoRealDataGenerator, prepare_light_curve

LC_SCRIPT_120 = 'https://archive.stsci.edu/missions/tess/download_scripts/sector/tesscurl_sector_{sector}_lc.sh'
LC_SCRIPT_600 = ('https://archive.stsci.edu/hlsps/tess-spoc/download_scripts/'
                 'hlsp_tess-spoc_tess_phot_s{sector:04d}_tess_v1_dl-lc.sh')
EB_CATALOG = ('https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?-source=J/ApJS/258/16/tess-ebs&-out=TIC'
              '&-out.max=unlimited')
QUALITY_BITMASK = 175   # lightkurve TessQualityFlags.DEFAULT_BITMASK


def fetch(url, path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        subprocess.run(['curl', '-s', '-f', '-L', '--retry', '3', '-m', '600', '-o', path, url], check=True)
    return path


def tic_ids(values):
    ids = set()
    for value in values:
        match = re.search(r'(\d+)', str(value))
        if match:
            ids.add(int(match.group(1)))
    return ids


def exclusions(args):
    excluded = {}
    if args.tois and os.path.exists(args.tois):
        excluded['tois'] = tic_ids(pd.read_csv(args.tois)['Object Id'])
    if args.exofop_tois and os.path.exists(args.exofop_tois):
        excluded['exofop_tois'] = tic_ids(pd.read_csv(args.exofop_tois)['TIC ID'])
    if args.confirmed_planets and os.path.exists(args.confirmed_planets):
        excluded['confirmed_planets'] = tic_ids(pd.read_csv(args.confirmed_planets)['tic_id'].dropna())
    eb_file = fetch(EB_CATALOG, os.path.join(args.sources_dir, 'catalogs', 'tess_ebs_prsa2022.tsv'))
    excluded['eclipsing_binaries'] = tic_ids(line for line in open(eb_file)
                                             if re.match(r'^\s*\d+\s*$', line))
    for directory in args.exclude_lcs_dirs:
        if os.path.isdir(directory):
            excluded[directory] = tic_ids(name for name in os.listdir(directory) if name.startswith('TIC '))
    return excluded


def candidates(cadence, sectors, sources_dir):
    rows = []
    for sector in sectors:
        url = (LC_SCRIPT_120 if cadence == 120 else LC_SCRIPT_600).format(sector=sector)
        script = os.path.join(sources_dir, 'scripts', os.path.basename(url))
        try:
            fetch(url, script)
        except subprocess.CalledProcessError:
            logging.warning(f"No download script for sector {sector} at {cadence} s")
            continue
        for line in open(script):
            urls = re.findall(r"https://\S+?\.fits", line)
            if not urls:
                continue
            name = os.path.basename(urls[0])
            match = re.search(r'-(\d{16})-' if cadence == 120 else r'_(\d{16})-s', name)
            if match:
                rows.append({'tic': int(match.group(1)), 'sector': sector, 'cadence': cadence, 'url': urls[0],
                             'file': name})
    return pd.DataFrame(rows)


def select(table, excluded_ids, count, rng):
    table = table.loc[~table['tic'].isin(excluded_ids)]
    table = table.sample(frac=1, random_state=rng.integers(2 ** 31)).drop_duplicates('tic')
    return table.head(count).reset_index(drop=True)


def read_fits(path):
    from astropy.io import fits
    with fits.open(path, memmap=False) as hdus:
        header, data = hdus[0].header, hdus[1].data
        time, flux = prepare_light_curve(data['TIME'], data['PDCSAP_FLUX'], data['QUALITY'], QUALITY_BITMASK)
        return time, flux, header.get('RADIUS'), header.get('LOGG'), header.get('TESSMAG')


def process_one(output_dir, config, seed, row, path):
    generator = SantoRealDataGenerator(output_dir, config, seed)
    object_id = f"TIC {row['tic']}"
    if generator.done(object_id, row['sector'], row['cadence']):
        return 0
    time, flux, radius, logg, _ = read_fits(path)
    return generator.process(object_id, row['sector'], row['cadence'], time, flux, radius, logg)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--sources-dir', required=True)
    parser.add_argument('--stars-120', type=int, default=3000)
    parser.add_argument('--stars-600', type=int, default=3000)
    parser.add_argument('--sectors-120', type=int, nargs='+', default=list(range(1, 70)))
    parser.add_argument('--sectors-600', type=int, nargs='+', default=list(range(27, 56)))
    parser.add_argument('--realizations', type=int, default=2)
    parser.add_argument('--keep-negative-windows', type=float, default=0.5)
    parser.add_argument('--seed', type=int, default=20261121)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--tois', default=os.path.expanduser('~/.sherlockpipe/tois.csv'))
    parser.add_argument('--exofop-tois', default=None)
    parser.add_argument('--confirmed-planets', default=None)
    parser.add_argument('--exclude-lcs-dirs', nargs='*', default=[])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)-8s %(message)s',
                        handlers=[logging.StreamHandler(sys.stdout)])
    os.makedirs(args.output_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    excluded = exclusions(args)
    excluded_ids = set().union(*excluded.values())
    logging.info(f"Excluded stars: {len(excluded_ids)} ({ {k: len(v) for k, v in excluded.items()} })")
    selected = []
    for cadence, count, sectors in ((120, args.stars_120, args.sectors_120), (600, args.stars_600, args.sectors_600)):
        if count <= 0:
            continue
        table = candidates(cadence, sectors, args.sources_dir)
        chosen = select(table, excluded_ids, count, rng)
        logging.info(f"{cadence} s: {len(table)} light curves in {table['sector'].nunique()} sectors, "
                     f"{len(chosen)} selected")
        selected.append(chosen)
    selected = pd.concat(selected, ignore_index=True)
    selected['path'] = [os.path.join(args.sources_dir, str(c), f) for c, f in zip(selected['cadence'],
                                                                                 selected['file'])]
    selected.to_csv(os.path.join(args.output_dir, 'selected_light_curves.csv'), index=False)
    config = DatasetConfig(realizations=args.realizations, keep_negative_windows=args.keep_negative_windows)
    failed = []
    # all downloads first, then the processing in spawned workers (forking a process that runs download threads
    # can deadlock the children)
    with ThreadPoolExecutor(8) as downloads:
        pending = {downloads.submit(fetch, row['url'], row['path']): index for index, row in selected.iterrows()}
        for done, future in enumerate(as_completed(pending)):
            try:
                future.result()
            except Exception as error:
                row = selected.loc[pending[future]]
                failed.append({'file': row['file'], 'stage': 'download', 'error': repr(error)})
            if done % 500 == 0:
                logging.info(f"Downloaded {done + 1}/{len(pending)}")
    downloaded = selected.loc[~selected['file'].isin([f['file'] for f in failed])]
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context('spawn')) as workers:
        jobs = {workers.submit(process_one, args.output_dir, config, args.seed, row.to_dict(), row['path']): row
                for _, row in downloaded.iterrows()}
        for done, future in enumerate(as_completed(jobs)):
            try:
                future.result()
            except Exception as error:
                failed.append({'file': jobs[future]['file'], 'stage': 'process', 'error': repr(error)})
            if done % 200 == 0:
                logging.info(f"Processed {done + 1}/{len(jobs)}")
    pd.DataFrame(failed, columns=['file', 'stage', 'error']).to_csv(os.path.join(args.output_dir, 'failed.csv'),
                                                                     index=False)
    commit = subprocess.run(['git', '-C', os.path.dirname(os.path.abspath(__file__)), 'rev-parse', 'HEAD'],
                            capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(['git', '-C', os.path.dirname(os.path.abspath(__file__)), 'status', '--porcelain'],
                                capture_output=True, text=True).stdout.strip())
    summary = SantoRealDataGenerator(args.output_dir, config, args.seed).finalize(
        {'arguments': vars(args), 'exoml_commit': commit, 'exoml_dirty': dirty, 'failed': len(failed),
         'excluded': {k: len(v) for k, v in excluded.items()}, 'selected': int(len(selected))})
    logging.info(json.dumps({k: summary[k] for k in ('windows', 'curves', 'by_split', 'by_cadence',
                                                      'windows_with_tags', 'planets', 'failed')}))


if __name__ == '__main__':
    main()
