"""
Calibrated vetting of characterized single-transit events.

:func:`characterization.characterize_event` measures one statistic per diagnostic and only
applies the a priori rules to the status (known transit, fit failure, incomplete transit,
Roche limit). The vetoes on the measured statistics are applied here, with thresholds fixed
by the vetting calibration (known transits, injected transits and inverted light curves; see
the MORIARTY calibration plan) rather than chosen by hand:

=====  ===================  ==========================================  =========================
Name   Diagnostic           Statistic (column)                          Veto when
=====  ===================  ==========================================  =========================
D1     significance         ``snr_red``                                 below ``min_snr_red``
D2     shape                ``shape_dbic``                              below ``min_shape_dbic``
D3     centroid             ``centroid_p``                              below ``min_centroid_p``
D4     background           ``background_fraction``                     above ``max_background_fraction``
D5     pointing             ``motion_depth_fraction``                   below ``min_motion_depth_fraction``
D8     period coverage      ``f_single``                                below ``min_f_single``
=====  ===================  ==========================================  =========================

A threshold left as None is not applied (a flag-only diagnostic). An event without the
statistic (NaN: e.g. no auxiliary series) passes that diagnostic; its flags say why.
"""
from dataclasses import dataclass, fields

import numpy as np

# name, column, sense: 'min' vetoes values below the threshold, 'max' values above it
DIAGNOSTICS = (('snr_red', 'snr_red', 'min'), ('shape_dbic', 'shape_dbic', 'min'),
               ('centroid_p', 'centroid_p', 'min'), ('background_fraction', 'background_fraction', 'max'),
               ('motion_depth_fraction', 'motion_depth_fraction', 'min'), ('f_single', 'f_single', 'min'))


@dataclass(frozen=True)
class VettingThresholds:
    """Thresholds of the calibrated vetoes (None: not applied). See the module docstring."""
    min_snr_red: float = None
    min_shape_dbic: float = None
    min_centroid_p: float = None
    max_background_fraction: float = None
    min_motion_depth_fraction: float = None
    min_f_single: float = None

    @classmethod
    def from_dict(cls, values):
        names = {field.name for field in fields(cls)}
        unknown = set(values) - names
        if unknown:
            raise ValueError(f"Unknown vetting thresholds: {sorted(unknown)}")
        return cls(**values)


def failed_diagnostics(result, thresholds):
    """
    Names of the diagnostics (``DIAGNOSTICS``) whose threshold the event fails.

    Parameters
    ----------
    result : dict or pandas.Series
        A characterization result (or a row of a table of them).
    thresholds : VettingThresholds
    """
    failed = []
    for name, column, sense in DIAGNOSTICS:
        threshold = getattr(thresholds, f"{sense}_{name}")
        if threshold is None:
            continue
        value = result.get(column, np.nan)
        try:
            value = float(value)
        except (TypeError, ValueError):
            value = np.nan
        if not np.isfinite(value):
            continue
        if (sense == 'min' and value < threshold) or (sense == 'max' and value > threshold):
            failed.append(name)
    return failed


def is_single_transit_candidate(result, thresholds=VettingThresholds()):
    """
    The single-transit candidate rule: an event that passed the a priori rules (``status =
    'candidate'``) and every calibrated veto of ``thresholds``. The flags are warnings for the
    follow-up, not reasons to reject the event.
    """
    return bool(result.get('status') == 'candidate' and not failed_diagnostics(result, thresholds))
