# Changelog

## Unreleased

### 1.7.1

- `lcbuilder==1.0.1`: a fix for the errors of masked light curves and a stricter detection of strong periodicities
  in the automatic detrend. No change in exoml code.

### Breaking

- `lcbuilder` 1.0.0: the transit search package is upstream `transitleastsquares` 2.5.1 instead of the `foldedleastsquares`
  fork, and `wotan` is 2.1.6. Code here that imported the fork imports `transitleastsquares`; the period grid of SANTO's
  folded predictions comes from `transitleastsquares.period_grid`.
- `batman-package` is declared: exoml imports it and only got it through the fork.

### IATSON: centroids do not depend on the `wotan` version

- The centroid offsets are centred on zero, which `wotan.flatten` does not support: with 2.1.6 the network input reached
  values of 1e5. `exoml.iatson.centroids.detrend_centroids` computes the trend the networks were trained with (the one of
  `wotan` 1.9, which ignored the negative values of each window), so their input does not change.

### MORIARTY: the background is always measured close to the event

- `vet_auxiliary` always fits the background within two durations of the mid-time (`COMPACT_SERIES`). Before, it used the window of the
  flux fit (8 durations or more) when that window fitted in the data, and two durations otherwise: a scattered-light ramp hours away from
  a transit bent the wide baseline and gave a background rise where the background was flat, so the background veto of `search_star`
  removed clean transits (two of TOI-139). The other series and the limits of the veto do not change.
- On the held-out events of the calibration that reach the veto, the known transits lost go from 0.87 to 0.58 per cent and the injected
  ones from 8 to 3 of 896; it removes 14 of 16 visually confirmed asteroid events instead of 15.
- `background_*`, `pass_background` and `candidate` can differ from those of the search of the paper.

### Dependencies

- `lcbuilder==0.28.2` (with `foldedleastsquares==1.1.15`): same search results, much faster work after the period search.
- `lcbuilder==0.28.1`: `LcbuilderHelper.correct_epoch` moves Kepler and K2 epochs to BKJD (it used BTJD, 2167 d off), which SHERLOCK uses
  to mask the KOIs and K2 objects of interest. Nothing in exoml calls it.

### MORIARTY: a known transit is named before a missing S/N

- `select_event` checks the known transits before the S/N: an event on top of a known transit whose masked cadences leave too little
  baseline for the S/N is now rejected as `known_transit` instead of `no_stats` (seen in SHERLOCK on TOI-2079: 6 of 8 events, all
  transits of planets b and c, labelled `no_stats`). Only the reason changes: both reasons reject the event, so the kept events, the
  statuses and the candidates are the same (equivalence check rerun on the 6 pilot light curves: identical outputs).
- `clean_light_curve` and `predict_scores`, which SHERLOCK uses to score the light curve before `search_star`, are exported from
  `exoml.santo.single_transits`.

### MORIARTY: the calibrated search of one star

- `exoml.santo.single_transits.search` (exported from `exoml.santo.single_transits`): `search_star`, the chain of the catalogue search
  of the MORIARTY paper on one light curve (ported from the calibration repository `moriarty-calibration`, `stcal.v2_segments`,
  `stcal.v2_predict`, `stcal.regions` / `stcal.v2_regions`, `stcal.v2_events`, `stcal.events`, `stcal.catalog_search`,
  `stcal.gap_veto`, `stcal.background_veto`), with the calibrated thresholds (decisions 24 and 29), the selection of decisions 21 and
  28, the gap veto (decision 25) and the background veto (decision 26). Every event with network score >= 0.5 is returned with a
  pass column per mandatory filter. Not applied: the shared-time vetoes (decisions 13 and 30), which need many stars.
- `moriarty_model_path`: the fine-tuned model from an explicit path, `EXOML_MORIARTY_MODEL`, or a download of the asset of the release
  `moriarty-model-1` into `~/.exoml/models/` with a SHA256 check. The model is published as the asset of the GitHub release `moriarty-model-1` (SHA256 `b34193a7…7076c`).
- Equivalence with the calibrated chain measured on 6 light curves of the PLATO and M-dwarf pilots (same events, selections, statuses
  and candidates; bit for bit once the CSV round trip of the calibration is reproduced): see the pull request.
- No existing function changed behaviour.
- The MORIARTY work of the paper, merged from its branch: the reusable single-transit package `exoml.santo.single_transits`
  (regions, a priori selection, box fit with null distributions and FAP, period constraints, shape test, centroid / pointing /
  background series, the decision on calibrated thresholds), SANTO prediction with a window stride (`step_size`) and fixed batch
  shape, the real-light-curve training set at any cadence (60-1800 s) and mission, fine-tuning and from-scratch training
  launchers, packed-split evaluation and model comparison, and the TOI search launcher (`santo_toi_search_launch.py`).

### Testing and CI

- The CI ran **no test** (`tox.ini` asked for `tox-conda` in `requires`; without conda the job ended green in seconds) and there was no
  workflow for pull requests. `.github/workflows/tests.yml` runs `py311-gha` (offline, not slow, sockets closed) and a `package` job.
- `tox.ini` has the stages `py311-gha` and `py311-local`. `release.sh` runs both (it ran `-e py311`, which no longer exists) and then
  `tools/verify_package.sh`: the package built, installed in a clean environment, every module imported, a Haunter trained, saved and
  loaded from the installation, `pip check`.
- Test types and conditions are markers (`pytest.ini`, `conftest.py`); `docs/TESTING.md` says what runs when.
- `test_exoml.py` (`assertTrue(True)`) is replaced by `test_smoke.py`: every module imports. **10 of the 82 modules do not import** in a clean
  install (3 broken against keras 3 or by a syntax error, 7 that need a package no requirements file declares) and are recorded, with
  their reason, in `exoml/tests/known_broken_modules.py`.
- 15 tests and an import check per module (82) run in ~10 s; before, 16 tests (one of them `assertTrue(True)`).

### Documentation

- `AGENTS.md`, `docs/TESTING.md`, this file and a pull request template, with the rule that every pull request updates the
  documentation it touches. `README.md` says what the package holds, who uses it and how to test it.
