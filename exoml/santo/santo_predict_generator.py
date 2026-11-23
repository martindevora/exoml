import logging

import numpy as np
import pandas as pd
from tensorflow.keras.utils import Sequence
from scipy.signal import savgol_filter


def clean_to_float(x):
    return float(str(x).strip("\"'"))


def load_prediction_file(path, sherlock=False):
    """
    Read a light curve file in any of the layouts accepted by SANTO predictions.

    Supported layouts:
    - SHERLOCK csv (``sherlock=True``): a header row followed by one row per cadence,
      with time in the first column and flux in the second one.
    - pandas csv with index column (more than 40 rows): a header row followed by one row
      per cadence, with time, flux and (optionally) tags in columns 1, 2 and 3.
    - row-oriented csv: one row per quantity (time, flux, ...).

    Parameters
    ----------
    path : str
        File to read.
    sherlock : bool
        Whether the file is a SHERLOCK light curve.

    Returns
    -------
    content : numpy.ndarray
        2D float array with one row per quantity.
    time_key : int
        Row index of the time values.
    flux_key : int
        Row index of the flux values.
    tags_key : int
        Row index of the tags values (it may not exist).
    """
    content = pd.read_csv(path, sep=',', header=None).values
    time_key, flux_key, tags_key = 0, 1, 2
    if sherlock:
        content = np.transpose(content[1:])
    elif content.shape[0] > 40:
        content = np.transpose(content[1:])
        time_key, flux_key, tags_key = 1, 2, 3
    content = np.vectorize(clean_to_float)(content)
    return content, time_key, flux_key, tags_key


def fill_long_gaps(time, flux, input_size, min_gap_days=0.25, gap_value=0.0):
    """
    Insert ``gap_value`` cadences inside the long gaps of a light curve.

    SANTO was trained with light curves where the missing data intervals (0.25 to 3 days)
    are represented by zero flux values over a regular cadence grid. This function
    reproduces that representation for real light curves. Gaps shorter than
    ``min_gap_days`` are left untouched so that isolated missing cadences do not become
    single zero-flux points, which are not present in the training set. Gaps longer than
    ``2 * input_size`` cadences are capped to that size: no window can then contain data
    from both sides of the gap. The light curve is split into segments at the gaps longer
    than ``min_gap_days`` and every gap is filled with the cadence of the segment before it,
    so light curves combining different cadences (e.g. 1800 s and 120 s sectors) get gaps of
    the right length for each sampling.

    Parameters
    ----------
    time : numpy.ndarray
        Sorted time values in days.
    flux : numpy.ndarray
        Flux values.
    input_size : int
        Window size of the model.
    min_gap_days : float
        Minimum gap duration to be filled.
    gap_value : float
        Flux value for the inserted cadences.

    Returns
    -------
    filled_time : numpy.ndarray
        Time values including the inserted cadences.
    filled_flux : numpy.ndarray
        Flux values including the inserted cadences.
    original_indexes : numpy.ndarray
        Position of each original cadence in the filled arrays.
    """
    time = np.asarray(time, dtype=float)
    flux = np.asarray(flux, dtype=float)
    n = len(time)
    if n < 2:
        return time.copy(), flux.copy(), np.arange(n)
    dt = np.diff(time)
    breaks = np.argwhere(dt >= min_gap_days).flatten()
    segment_starts = np.r_[0, breaks + 1]
    segment_ends = np.r_[breaks + 1, n]
    global_cadence = np.nanmedian(dt)
    segment_cadences = [np.nanmedian(dt[start:end - 1]) if end - start > 1 else global_cadence
                        for start, end in zip(segment_starts, segment_ends)]
    inserted = np.zeros(n - 1, dtype=int)
    gap_cadences = np.zeros(n - 1)
    for segment_number, gap_index in enumerate(breaks):
        cadence = segment_cadences[segment_number]
        if dt[gap_index] > 1.5 * cadence:
            inserted[gap_index] = min(int(np.rint(dt[gap_index] / cadence)) - 1, 2 * input_size)
            gap_cadences[gap_index] = cadence
    original_indexes = np.arange(n) + np.concatenate([[0], np.cumsum(inserted)])
    filled_size = n + int(np.sum(inserted))
    filled_time = np.empty(filled_size)
    filled_flux = np.full(filled_size, gap_value, dtype=float)
    filled_flux[original_indexes] = flux
    filled_time[original_indexes] = time
    for gap_index in np.argwhere(inserted > 0).flatten():
        start = original_indexes[gap_index] + 1
        count = inserted[gap_index]
        filled_time[start:start + count] = time[gap_index] + np.arange(1, count + 1) * gap_cadences[gap_index]
    return filled_time, filled_flux, original_indexes


class SantoPredictGenerator(Sequence):
    """
    Generates input windows of each light curve, centered every ``step_size`` cadences.

    The window centered at cadence ``j`` of the (gap-filled) light curve has ``input_size`` cadences, with zero
    padding at the file edges. With ``step_size=1`` (default) every cadence gets its own window; with a larger step
    the centers are ``0, step, 2 step, ...`` plus the last cadence, and every cadence is still covered by
    ``input_size / step_size`` windows. Batches never mix files.
    """

    def __init__(
            self,
            lcs_dir,
            target_files,
            input_size=500,
            step_size=1,
            batch_size=500,
            shuffle=False,
            zero_epsilon=1e-7,
            indexes_steps=1,
            plot=False,
            smooth=False,
            sherlock=False,
            fill_gaps=True,
            min_gap_days=0.25,
    ):
        self.lcs_dir = lcs_dir
        self.target_files = target_files
        self.input_size = input_size
        self.step_size = step_size
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.zero_epsilon = zero_epsilon
        self.plot = plot
        self.smooth = smooth
        self.sherlock = sherlock
        self.fill_gaps = fill_gaps
        self.min_gap_days = min_gap_days
        self.files = self._load_files()
        self.steps_count, self.generator_info_df = self._count_inputs()

    def _load_files(self):
        files = []
        for target_file in self.target_files:
            content, time_key, flux_key, _ = load_prediction_file(f"{self.lcs_dir}/{target_file}", self.sherlock)
            time = content[time_key]
            flux = content[flux_key]
            if self.fill_gaps:
                time, flux, original_indexes = fill_long_gaps(time, flux, self.input_size, self.min_gap_days)
            else:
                original_indexes = np.arange(len(time))
            files.append({"filename": target_file, "time": time, "flux": flux,
                          "original_indexes": original_indexes})
        return files

    def _count_inputs(self):
        data_rows = []
        for file_number, file in enumerate(self.files):
            rows = len(file["time"])
            centers = np.arange(0, rows, self.step_size)
            if rows > 0 and centers[-1] != rows - 1:
                centers = np.append(centers, rows - 1)
            file["centers"] = centers
            file_batch_starts = np.arange(0, len(centers), self.batch_size)
            logging.info(f"Doing file {file_number} with {len(file_batch_starts)} batches")
            for row_start in file_batch_starts:
                data_rows.append({
                    "filename": file["filename"],
                    "file_number": file_number,
                    "row_start": row_start,
                    "row_end": min(row_start + self.batch_size, len(centers)),
                    "batch_index": len(data_rows)
                })
        generator_info_df = pd.DataFrame(data_rows) if data_rows else pd.DataFrame(
            columns=["filename", "file_number", "row_start", "row_end", "batch_index"])
        return len(data_rows), generator_info_df

    def __len__(self):
        return self.steps_count

    def _window(self, time, flux, window_start):
        rows = len(time)
        left = max(window_start, 0)
        right = min(window_start + self.input_size, rows)
        flux_data = np.stack([flux[left:right], time[left:right]])
        if self.smooth:
            flux_data = savgol_filter(flux_data, 11, 3)
        return np.pad(flux_data, [(0, 0), (left - window_start, window_start + self.input_size - right)],
                      mode='constant', constant_values=0)

    def __getitem__(self, index):
        batch_info = self.generator_info_df.iloc[index]
        file = self.files[int(batch_info["file_number"])]
        row_start = int(batch_info["row_start"])
        row_end = int(batch_info["row_end"])
        half_window = self.input_size // 2
        rows = row_end - row_start
        if not self.smooth:
            train_fluxes, cadences = self._windows_vectorized(file, file["centers"][row_start:row_end])
            self.assert_in_range(file["filename"], train_fluxes)
            return (train_fluxes, cadences), np.full((rows, self.input_size), 1.0)
        train_fluxes = np.full((rows, self.input_size), 0.0)
        cadences = np.full((rows), 0.0)
        for item_index, row in enumerate(file["centers"][row_start:row_end]):
            try:
                flux_data = self._window(file["time"], file["flux"], row - half_window)
                flux_data[1][1:] = np.where(
                    flux_data[1][1:] != 0,
                    np.minimum(flux_data[1][1:] - flux_data[1][:-1], 1 - self.zero_epsilon),
                    flux_data[1][1:]
                )
                flux_data[1][0] = 0
                flux_data[0] = flux_data[0] / 2
                train_fluxes[item_index] = flux_data[0]
                cadences[item_index] = np.median(flux_data[1][np.argwhere(flux_data[1] > 0).flatten()]) * 24
                cadences[item_index] = np.where(cadences[item_index] >= 1, 1 - self.zero_epsilon, cadences[item_index])
            except Exception as e:
                logging.exception(
                    f"Error with file {file['filename']}. row {row}, batch_size {self.batch_size}, "
                    f"input_size {self.input_size}"
                )
                raise e
        self.assert_in_range(file["filename"], train_fluxes)
        return (train_fluxes, cadences), np.full((rows, self.input_size), 1.0)

    def _windows_vectorized(self, file, centers):
        """
        The windows centered at ``centers`` built at once (same values as the per-window loop of ``__getitem__``):
        flux / 2 with zero padding, and the cadence (hours) as the median of the positive time steps, capped below 1.
        """
        half_window = self.input_size // 2
        if "padded" not in file:
            right = self.input_size - half_window
            file["padded"] = (np.pad(np.asarray(file["flux"], dtype=float), (half_window, right)),
                              np.pad(np.asarray(file["time"], dtype=float), (half_window, right)))
        flux, time = file["padded"]
        index = np.asarray(centers)[:, None] + np.arange(self.input_size)[None, :]
        fluxes = flux[index] / 2
        times = time[index]
        steps = np.zeros_like(times)
        steps[:, 1:] = np.where(times[:, 1:] != 0, np.minimum(times[:, 1:] - times[:, :-1], 1 - self.zero_epsilon),
                                times[:, 1:])
        positive = np.where(steps > 0, steps, np.nan)
        with np.errstate(all='ignore'):
            cadences = np.nanmedian(positive, axis=1) * 24
        cadences = np.where(cadences >= 1, 1 - self.zero_epsilon, cadences)
        return fluxes, cadences

    def assert_in_range(self, object_id, array, values_range=(0, 1)):
        if np.isnan(array).any():
            raise ValueError("Target " + str(object_id) + " contains NaN values")
        elif np.max(array) >= values_range[1]:
            raise ValueError("Target " + str(object_id) + " contains values > 1")
        elif np.min(array) < values_range[0]:
            raise ValueError("Target " + str(object_id) + " contains values < 0")

    def on_epoch_end(self):
        # The batches order defines the mapping between predictions and cadences, so it is never shuffled.
        pass

    def class_weights(self):
        return {0: 1, 1: 1}

    def steps_per_epoch(self):
        return self.steps_count
