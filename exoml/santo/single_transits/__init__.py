"""
Reusable SANTO (MORIARTY) single-transit search pieces, independent of catalogs, files and
WATSON, shared by the TOI search launcher and SHERLOCK:

* ``regions``: events and local statistics from the SANTO scores.
* ``ephemerides``: known transits (TOIs, SHERLOCK candidates) to mask and exclude.
* ``selection``: rules applied before the characterization.
* ``fit``: box fit, significance, errors, periods and morphology checks.
* ``vetting``: centroid, pointing and background checks of a fitted event
  (:func:`vet_auxiliary`, series from an lcbuilder ``lc_data`` table with
  :func:`auxiliary_from_lc_data`).
* ``characterization``: :func:`characterize_event`, the whole characterization of one event.
* ``plots``: event and characterization figures.

Typical use on one light curve::

    events = detect_events(time, flux, scores, exclude_mask=known_transits_mask(time, known))
    for event in events:
        reason, _ = select_event(time_without_known, event['t0'], event['duration_points'], cadence_s,
                                 known, dump_times, event['snr'])
        if reason is None:
            characterized = characterize_event(time, flux, event['t0'], event['duration_points'], cadence_s,
                                               scores, star, known,
                                               auxiliary=auxiliary_from_lc_data(lc_data))
"""
from exoml.santo.single_transits.characterization import CharacterizationOptions, CharacterizedEvent, \
    StarParameters, MAX_EXPECTED_FALSE, characterize_event, duplicate_events, event_seed, is_single_transit_candidate, \
    period_constraints, similar_to_rejected_events
from exoml.santo.single_transits.vetting import AUXILIARY_COLUMNS, AUXILIARY_FLAG_NAMES, AUXILIARY_FLAGS, \
    AUXILIARY_SERIES, auxiliary_from_lc_data, vet_auxiliary
from exoml.santo.single_transits.ephemerides import KnownTransit, close_to_known_transit, known_transits_from_archive, \
    known_transits_from_tois, known_transits_mask, near_known_transit, near_secondary_eclipse
from exoml.santo.single_transits.regions import STATS_COLUMNS, classify_regions, detect_events, score_extent
from exoml.santo.single_transits.selection import momentum_dump_times, select_event
