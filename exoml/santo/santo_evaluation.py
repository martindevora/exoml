"""
Evaluation of a SANTO model on a split of a packed set (``santo_real_data_generator``), meant for the test split once
the model is chosen.

For every window the model scores each cadence. Reported, overall and by mission, cadence bin and transit duration:
- transit recall: fraction of tagged runs (one injected transit inside a window) whose maximum score reaches the
  threshold;
- false regions: runs of cadences scoring at or above the threshold that touch no tagged cadence, per 1000 windows
  and per 1000 days of data;
- cadence precision and recall at the threshold.
"""
import numpy as np
import pandas as pd

CADENCE_BINS_S = [0, 90, 150, 300, 600, 1200, 1801]
DURATION_BINS_H = [0, 3, 5, 7, 9, 12, 1000]


def runs(mask):
    """(start, end) index pairs of the runs of True values of a 1-d boolean array (end exclusive)."""
    padded = np.concatenate([[False], mask, [False]])
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return list(zip(edges[::2], edges[1::2]))


def score_windows(model, flux, cadence, batch_size=256):
    """Model scores (windows, input_size) for the raw flux rows (the model takes flux / 2, as in training)."""
    scores = np.zeros(flux.shape, dtype=np.float32)
    for start in range(0, len(flux), batch_size):
        batch = np.asarray(flux[start:start + batch_size], dtype=np.float32) / 2
        scores[start:start + batch_size] = np.asarray(
            model.predict_on_batch([batch, np.asarray(cadence[start:start + batch_size], dtype=np.float32)]))
    return scores


def window_records(flux, tags, cadence_hours, scores, threshold):
    """One record per tagged run (kind 'transit') and per false region (kind 'false'), plus per-window totals."""
    transits, windows = [], []
    for row in range(len(flux)):
        tagged = tags[row] > 0
        above = scores[row] >= threshold
        data = flux[row] != 0
        for start, end in runs(tagged):
            transits.append({'window': row, 'duration_h': (end - start) * cadence_hours[row],
                             'max_score': float(scores[row, start:end].max()),
                             'recovered': bool(above[start:end].any())})
        false_regions = sum(1 for start, end in runs(above) if not tagged[start:end].any())
        windows.append({'window': row, 'false_regions': false_regions, 'data_days': data.sum() * cadence_hours[row] / 24,
                        'tp': int((tagged & above).sum()), 'fp': int((~tagged & above & data).sum()),
                        'fn': int((tagged & ~above).sum())})
    return pd.DataFrame(transits, columns=['window', 'duration_h', 'max_score', 'recovered']), pd.DataFrame(windows)


def summarize(transits, windows, segments):
    """Metrics overall, by mission, by cadence bin and (recall) by duration bin."""
    meta = segments.reset_index(drop=True)[['mission', 'cadence']].copy()
    meta['cadence_bin'] = pd.cut(meta['cadence'], CADENCE_BINS_S, right=False).astype(str)
    transits = transits.join(meta, on='window')
    transits['duration_bin'] = pd.cut(transits['duration_h'], DURATION_BINS_H, right=False).astype(str)
    windows = windows.join(meta, on='window')
    rows = []

    def add(group, key, t, w):
        tp, fp, fn = w['tp'].sum(), w['fp'].sum(), w['fn'].sum()
        rows.append({'group': group, 'value': key, 'windows': len(w), 'transits': len(t),
                     'transit_recall': t['recovered'].mean() if len(t) else np.nan,
                     'false_per_1000_windows': 1000 * w['false_regions'].sum() / max(len(w), 1),
                     'false_per_1000_days': 1000 * w['false_regions'].sum() / max(w['data_days'].sum(), 1e-9),
                     'cadence_precision': tp / (tp + fp) if tp + fp else np.nan,
                     'cadence_recall': tp / (tp + fn) if tp + fn else np.nan})

    add('all', 'all', transits, windows)
    for column in ('mission', 'cadence_bin'):
        for key in sorted(windows[column].unique()):
            add(column, key, transits[transits[column] == key], windows[windows[column] == key])
    for key in sorted(transits['duration_bin'].unique()):
        add('duration_bin', key, transits[transits['duration_bin'] == key], windows.iloc[0:0])
    return pd.DataFrame(rows)


def evaluate_packed(model, dataset_dir, split='test', threshold=0.5, batch_size=256, limit=None):
    """Scores the ``split`` windows of a packed set and returns (summary, transit records, window records)."""
    flux = np.load(f"{dataset_dir}/{split}_flux.npy", mmap_mode='r')
    tags = np.load(f"{dataset_dir}/{split}_tags.npy", mmap_mode='r')
    cadence = np.load(f"{dataset_dir}/{split}_cadence.npy")
    segments = pd.read_csv(f"{dataset_dir}/segments.csv")
    segments = segments[segments['split'] == split].sort_values('index')
    if limit is not None:
        flux, tags, cadence, segments = flux[:limit], tags[:limit], cadence[:limit], segments.iloc[:limit]
    scores = score_windows(model, flux, cadence, batch_size)
    transits, windows = window_records(np.asarray(flux), np.asarray(tags), cadence, scores, threshold)
    return summarize(transits, windows, segments), transits, windows


def measured_snr(flux_row, tagged_row, start, end):
    """
    S/N of one tagged run measured on the window itself: (out-of-transit median - in-transit mean) / sigma * sqrt(n),
    with sigma the point-to-point scatter (MAD of differences / sqrt(2)) of the untagged data. It is what the network
    sees, including the noise of the real curve, not the injected target value.
    """
    data = flux_row != 0
    out = flux_row[data & ~tagged_row]
    inside = flux_row[start:end][data[start:end]]
    if len(out) < 10 or len(inside) == 0:
        return np.nan
    sigma = 1.4826 * np.median(np.abs(np.diff(out) - np.median(np.diff(out)))) / np.sqrt(2)
    return float((np.median(out) - inside.mean()) / max(sigma, 1e-12) * np.sqrt(len(inside)))


def transit_table(flux, tags, cadence_hours, scores_by_model):
    """
    One row per tagged run: window, start, length (cadences and fraction of the window), touching a window edge,
    duration, measured S/N and the maximum score of every model in ``scores_by_model`` ({name: scores}).
    """
    rows = []
    size = flux.shape[1]
    for row in range(len(flux)):
        tagged = tags[row] > 0
        for start, end in runs(tagged):
            record = {'window': row, 'start': int(start), 'cadences': int(end - start),
                      'window_fraction': (end - start) / size, 'edge': bool(start == 0 or end == size),
                      'duration_h': (end - start) * float(cadence_hours[row]),
                      'snr': measured_snr(flux[row], tagged, start, end)}
            for name, scores in scores_by_model.items():
                record[f"max_score_{name}"] = float(scores[row, start:end].max())
            rows.append(record)
    return pd.DataFrame(rows)


def false_regions(tags, flux, scores, threshold):
    """Runs of cadences scoring >= threshold that touch no tagged cadence, summed over all windows."""
    total = 0
    for row in range(len(scores)):
        tagged = tags[row] > 0
        total += sum(1 for start, end in runs(scores[row] >= threshold) if not tagged[start:end].any())
    return total


def operating_curve(flux, tags, scores, max_scores, thresholds):
    """Transit recall and false regions per 1000 windows for each threshold (recall from the per-run max scores)."""
    windows = len(scores)
    return pd.DataFrame([{'threshold': t, 'transit_recall': float(np.mean(max_scores >= t)),
                          'false_per_1000_windows': 1000 * false_regions(tags, flux, scores, t) / windows}
                         for t in thresholds])
