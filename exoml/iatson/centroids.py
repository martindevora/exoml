"""Centroid preprocessing of the IATSON networks."""
import numpy as np
from lcbuilder.helper import LcbuilderHelper

_BIWEIGHT_CVAL = 5.0
_TOLERANCE = 1e-6


def detrend_centroids(time, centroids, window_length):
    """
    Divides centroid offsets by a sliding biweight trend, giving the same values the IATSON networks were trained
    with (``wotan.flatten`` 1.9).

    Centroid offsets are centred on zero, so ``wotan.flatten`` cannot be used: it expects positive data and since
    2.0 the resulting trend is close to zero, which makes the quotient explode. wotan 1.9 ignored the negative
    values of each window, and that is what is reproduced here.

    :param time: the sorted times in days
    :param centroids: the centroid offsets
    :param window_length: the window length in days, enlarged to four cadences if it spans three or less
    :return: the offsets divided by their trend
    """
    time = np.asarray(time, dtype=np.float64)
    centroids = np.asarray(centroids, dtype=np.float64)
    cadence = LcbuilderHelper.compute_cadence(time) / 24 / 3600
    if window_length <= cadence * 3:
        window_length = cadence * 4
    finite = ~np.isnan(time * centroids)
    finite_time, finite_values = time[finite], centroids[finite]
    trend = np.full(len(finite_time), np.nan)
    gaps = np.flatnonzero(np.diff(finite_time) > window_length / 2) + 1
    for start, end in zip(np.concatenate(([0], gaps)), np.concatenate((gaps, [len(finite_time)]))):
        segment_time = finite_time[start:end]
        segment = finite_values[start:end]
        first = np.searchsorted(segment_time, segment_time - window_length / 2)
        # wotan 1.9 never included the last point of a segment in any window
        last = np.minimum(np.searchsorted(segment_time, segment_time + window_length / 2), len(segment) - 1)
        for index in range(len(segment)):
            window = segment[first[index]:last[index]]
            window = window[window > -1e-12]
            if len(window) > 0:
                trend[start + index] = _biweight_location(window)
    trend[trend == 0] = np.nan
    full_trend = np.full(len(time), np.nan)
    full_trend[finite] = trend
    return centroids / full_trend


def _biweight_location(data):
    center = np.median(data)
    mad = np.median(np.abs(data - center))
    if mad == 0:
        return center
    delta = np.inf
    while np.abs(delta) > _TOLERANCE:
        distance = data - center
        scaled = distance / (_BIWEIGHT_CVAL * mad)
        weight = (1 - scaled ** 2) ** 2
        weight[np.abs(scaled) >= 1] = 0
        delta = np.sum(distance * weight) / np.sum(weight)
        center = center + delta
    return center
