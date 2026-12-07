"""
Compares SANTO models on a split of a packed set (validation by default; the test split is scored once, at the end).

For every model: scores of all windows (cached as scores_<name>.npy), the operating curve (transit recall against
false regions per 1000 windows over a threshold grid), and one row per injected transit with its measured S/N, the
fraction of the window it covers and each model's maximum score (transits.csv). Printed: recall at matched false-region
rates, and recall by S/N and by window fraction at each model's threshold for the matched rate.

Usage (GPU):
    ./santo_gpu.sh python santo_compare_models.py --dataset-dir .../training_data --output-dir .../compare \
        --models old=/path/SANTO_model_chk.h5 finetuned=/path/SANTO_finetuned.keras
"""
import argparse
import json
import logging
import os
import sys

import numpy as np
import pandas as pd

from exoml.santo.SANTO import SANTO
from exoml.santo.santo_evaluation import operating_curve, score_windows, transit_table

THRESHOLDS = [0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
SNR_BINS = [-np.inf, 3, 5, 7, 10, 15, 25, 50, np.inf]
FRACTION_BINS = [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 1.01]
FALSE_RATES = [10, 30, 70, 150, 300]


def threshold_for(curve, rate):
    """Lowest threshold whose false-region rate is at or below ``rate`` (linear interpolation on the grid)."""
    curve = curve.sort_values('threshold')
    ok = curve[curve['false_per_1000_windows'] <= rate]
    if ok.empty:
        return np.nan, np.nan
    above = ok.iloc[0]
    below = curve[curve['threshold'] < above['threshold']]
    if below.empty:
        return above['threshold'], above['transit_recall']
    below = below.iloc[-1]
    w = (below['false_per_1000_windows'] - rate) / (below['false_per_1000_windows'] - above['false_per_1000_windows'])
    return (below['threshold'] + w * (above['threshold'] - below['threshold']),
            below['transit_recall'] + w * (above['transit_recall'] - below['transit_recall']))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset-dir', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--models', nargs='+', required=True, help='name=path')
    parser.add_argument('--split', default='validation')
    parser.add_argument('--batch-size', type=int, default=256)
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)-8s %(message)s',
                        handlers=[logging.StreamHandler(sys.stdout)])
    flux = np.load(f"{args.dataset_dir}/{args.split}_flux.npy")
    tags = np.load(f"{args.dataset_dir}/{args.split}_tags.npy")
    cadence = np.load(f"{args.dataset_dir}/{args.split}_cadence.npy")
    scores = {}
    for item in args.models:
        name, path = item.split('=', 1)
        cache = os.path.join(args.output_dir, f"scores_{name}.npy")
        if os.path.exists(cache):
            scores[name] = np.load(cache)
        else:
            santo = SANTO()
            santo.load_model(path)
            scores[name] = score_windows(santo.model, flux, cadence, args.batch_size)
            np.save(cache, scores[name])
        logging.info(f"Scored {name}")
    transits = transit_table(flux, tags, cadence, scores)
    transits.to_csv(os.path.join(args.output_dir, 'transits.csv'), index=False)
    curves, matched = [], []
    for name in scores:
        curve = operating_curve(flux, tags, scores[name], transits[f"max_score_{name}"].to_numpy(), THRESHOLDS)
        curve['model'] = name
        curves.append(curve)
        for rate in FALSE_RATES:
            threshold, recall = threshold_for(curve, rate)
            matched.append({'model': name, 'false_per_1000_windows': rate, 'threshold': threshold,
                            'transit_recall': recall})
    curves = pd.concat(curves)
    matched = pd.DataFrame(matched)
    curves.to_csv(os.path.join(args.output_dir, 'operating_curves.csv'), index=False)
    matched.to_csv(os.path.join(args.output_dir, 'matched_recall.csv'), index=False)
    pd.set_option('display.width', 250)
    print(curves.pivot(index='threshold', columns='model').round(3).to_string())
    print(matched.pivot(index='false_per_1000_windows', columns='model').round(3).to_string())
    full = transits[~transits['edge']].copy()
    full['snr_bin'] = pd.cut(full['snr'], SNR_BINS).astype(str)
    full['fraction_bin'] = pd.cut(full['window_fraction'], FRACTION_BINS, right=False).astype(str)
    for rate in (30, 70):
        thresholds = {r['model']: r['threshold'] for _, r in matched[matched['false_per_1000_windows'] == rate].iterrows()}
        if any(np.isnan(t) for t in thresholds.values()):
            continue
        for column in ('snr_bin', 'fraction_bin'):
            table = full.groupby(column).apply(lambda g: pd.Series(
                {'transits': len(g), **{name: float(np.mean(g[f"max_score_{name}"] >= t))
                                        for name, t in thresholds.items()}}), include_groups=False)
            print(f"\nRecall by {column} at {rate} false regions per 1000 windows "
                  f"(thresholds {json.dumps({k: round(v, 3) for k, v in thresholds.items()})}, edge runs excluded)")
            print(table.round(3).to_string())
            table.to_csv(os.path.join(args.output_dir, f"recall_by_{column}_at_{rate}.csv"))


if __name__ == '__main__':
    main()
