"""
Reusable SANTO (MORIARTY) single-transit search pieces, independent of catalogs, files and
WATSON, shared by the TOI search launcher and SHERLOCK:

* ``regions``: events and local statistics from the SANTO scores.
* ``ephemerides``: known transits (TOIs, SHERLOCK candidates) to mask and exclude.
* ``selection``: rules applied before the characterization.
* ``fit``: box fit, significance, errors, periods and the shape test.
* ``vetting``: centroid, pointing and background checks of a fitted event
  (:func:`vet_auxiliary`, series from an lcbuilder ``lc_data`` table with
  :func:`auxiliary_from_lc_data`).
* ``characterization``: :func:`characterize_event`, the whole characterization of one event.
* ``decision``: the calibrated vetoes on the measured statistics (:class:`VettingThresholds`,
  :func:`is_single_transit_candidate`).
* ``plots``: event and characterization figures.
* ``search``: :func:`search_star`, the calibrated MORIARTY search of one light curve in one call (segments, network
  scores, regions, selection, characterization and the calibrated decision of the catalogue search), and
  :func:`moriarty_model_path`, which finds or downloads the fine-tuned model.

Calibrated search of one star (what SHERLOCK runs)::

    events = search_star(time, flux, star=StarParameters(radius=0.5, mass=0.5), lc_data=lc_data,
                         object_id='TIC 14297146')
    events.loc[events['candidate']]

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
    StarParameters, characterize_event, duplicate_events, event_seed, period_constraints, similar_to_rejected_events
from exoml.santo.single_transits.decision import DIAGNOSTICS, VettingThresholds, failed_diagnostics, \
    is_single_transit_candidate
from exoml.santo.single_transits.vetting import AUXILIARY_COLUMNS, AUXILIARY_FLAG_NAMES, AUXILIARY_FLAGS, \
    AUXILIARY_SERIES, auxiliary_from_lc_data, vet_auxiliary
from exoml.santo.single_transits.ephemerides import KnownTransit, close_to_known_transit, known_transits_from_archive, \
    known_transits_from_tois, known_transits_mask, near_known_transit, near_secondary_eclipse
from exoml.santo.single_transits.regions import STATS_COLUMNS, classify_regions, detect_events, score_extent
from exoml.santo.single_transits.selection import momentum_dump_times, select_event
from exoml.santo.single_transits.search import EVENT_COLUMNS, MORIARTY_MODEL_SHA256, MORIARTY_MODEL_URL, \
    PASS_COLUMNS, calibrated_select_event, clean_light_curve, decide, moriarty_model_path, network_threshold, \
    predict_scores, search_star, segment_bounds
