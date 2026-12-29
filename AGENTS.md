# AGENTS.md — exoml

Machine learning tools for exoplanets (Haunter, IATSON, SANTO and the data preparation). It is a dependency of `dearwatson` and
SHERLOCK, not an application: there is no command line. Read this file before changing anything beyond a trivial edit.

## Read the `docs/` folder first

| When you... | Read |
|---|---|
| write, change, run or fix tests; touch the CI or `release.sh` | `docs/TESTING.md`: the types of test, what runs at each stage, what a test may do, the modules that do not import |
| change what a package does or how it is installed | `README.md` (what the packages are and who uses them) |

## Before making changes

Understand the request fully; if it is ambiguous, ask. Do not assume intent. Do not change a model, its inputs or its saved format
without saying so: dearwatson and SHERLOCK load what exoml saves, and old weights can stop loading (the Haunter rewrite did).

## Project

- **Package:** `exoml` (PyPI), Python >= 3.11, version in `pyproject.toml`, requirements in `requirements.txt` (TensorFlow 2.19,
  `keras<3.16`, keras_nlp, lcbuilder, scikit-learn). `requirements_training.txt` (keras/TF 2.12) and `requirements_preparation.txt`
  are those of the training and preparation containers (`Dockerfile.training`, `Dockerfile.preparation`), not of the package.
- **Default branch:** `master`. **Remote:** `martindevora/exoml` (public: the MORIARTY model is downloaded anonymously from its release `moriarty-model-1`).
- **Dependency chain:** `transitleastsquares` -> `lcbuilder` -> **`exoml`** -> `dearwatson` -> `sherlockpipe`; each one pins the next one
  exactly (exoml pins `lcbuilder==X`; dearwatson pins `exoml==Y`). A change here needs a release of exoml, of dearwatson and of
  SHERLOCK to reach users: see the release orchestration in `/mnt/c/workspace/ph/AGENTS.md`.

### What the consumers import

| Consumer | Imports | Notes |
|---|---|---|
| dearwatson | `exoml.iatson.IATSON_planet`, `exoml.ml.model.base_model.HyperParams` | `Watson.run_iatson`; the weights are downloaded by dearwatson |
| SHERLOCK | `exoml.santo.SANTO` (single-transit search), `exoml.santo.single_transits` (`search_star`, the calibrated MORIARTY search of one star; `moriarty_model_path`, `segment_bounds`, `clean_light_curve`, `predict_scores`), `exoml.haunter.haunter.Haunter` (`sherlockpipe/haunter.py`, a standalone script that SHERLOCK does not run) | the Haunter script is broken with the weights of the old 10-fold models |

`test_smoke.py` fails if one of these modules is recorded as broken.

### Packages

`haunter` (interior of a planet), `iatson` (`IATSON_planet`: the classifier that dearwatson runs; `IATSON` and `IATSON_og` are older),
`santo` (`SANTO`: Self-Attention Neural Network for Transiting Objects), `ml` (`BaseModel`, `HyperParams`, losses, metrics, callbacks,
layers), `ete6`, `detrend`, `preparation` (training sets from Kepler/TESS: it downloads), `curve_prioritizer`, `resources` (272 MB of
catalogues in the repository that the wheel does **not** carry: the package reads no resource, the launchers pass paths).
The launchers at the root (`*_launch.py`) are the author's scripts; they need data that is not in the repository.

### Haunter

Predicts the radius, entropy, f_s integral and temperature at 1000 bar of a planetary interior from its mass, core mass fraction,
envelope and water metallicity, surface temperature and surface pressure. The rewrite of 1.5.0 (commit `3f62d2b`): mass, pressure and
the outputs that span orders of magnitude are learned in **log10**, with a plain residual perceptron (no dropout, noise or batch
normalization: the simulations are deterministic), Huber loss, cosine schedule and a per-output relative-error table; `9652ba1` adds
log10 of the distance to 1000 bar as an input. The commit messages report ~0.1-0.8 % median error (not re-measured here, the
simulations are not in the repository). The inputs and the saved models changed: weights of the old Haunter do not load.

### MORIARTY search of one star (`exoml/santo/single_transits/search.py`)

`search_star` is a port of the catalogue search of the calibration repository (`moriarty-calibration`, `stcal.catalog_search` and the v2
steps): each constant names its decision there (21, 24, 25, 26, 28, 29). **Its behaviour is the calibration**: do not change a
constant, a rule or the order of the steps without a decision of the owner and a new equivalence check (`search_star` against the
`events.csv` / `candidates.csv` of a catalogue search; the first one, 2026-12-07, is in the pull request that added the module). The
existing functions it calls (`select_event`, `characterize_event`, `local_transit_statistics`, `SANTO.predict`) are the calibrated
ones too. The random seed of an event is `event_seed(object_id, t0)`: the same events with another `object_id` get other null and
period draws. Not applied per star: the shared-time vetoes (decisions 13 and 30). **One deliberate difference from the calibration
of the paper** (owner's decision, 2026-12-21): the background is always fitted within two durations of the mid-time
(`vetting.COMPACT_SERIES`), not in the window of the flux fit, so `background_*` and `pass_background` can differ from the `events.csv` of
the calibration for the events that were fitted in the wide window. The model is the asset of the release
`moriarty-model-1` (SHA256 in `MORIARTY_MODEL_SHA256`); changing the model is a new tag and a new hash, never a replaced asset. The
characterization `Pool` (`workers > 1`) is spawned (TensorFlow is loaded in the parent) with one BLAS thread per worker;
`test_characterization_in_worker_processes_matches_one_process` walks it.

## Environment

Use a virtual environment with the pins of `requirements.txt` (TensorFlow is ~2 GB). The tests hide the GPU (`CUDA_VISIBLE_DEVICES=-1`).
`keras` 3.16 cannot save a model compiled with the bound-method metrics of Haunter: keep `keras<3.16`.

## Build and test

```bash
python -m pytest exoml/tests                      # everything, ~5 min on 2 workers (docs/TESTING.md)
tox -e py311-gha                                  # what the CI runs: offline, not slow, sockets closed
tox -e py311-local                                # every test, what the release adds
bash tools/verify_package.sh python               # build, install in a clean environment, check (a few minutes: TensorFlow)
```

The strategy (types, stages, what a test may do) is in `docs/TESTING.md`. In short: a test with no marker is a unit test; Haunter
trained and saved is an `integration`; every module importing is a `smoke`. The modules that do not import (10 of 82 in a clean install: 3 broken, 7 that need a package no requirements file declares) are recorded
in `exoml/tests/known_broken_modules.py`; never silence a new import error by adding to that list without saying so.
**Read the number of tests that the CI ran, not its colour**: it ran none for years (`tox-conda` in `requires`).

## Pools and threads

exoml creates **two** pools. `preparation/parser_utils.py` (`create_star_csvs`) queries a star catalogue and writes a CSV per
target; it does no linear algebra, so the rule of the other repositories (a `Pool` starts its workers with one BLAS thread) does not
apply and there is no initializer. `santo/single_transits/search.py` (`search_star(workers > 1)`) characterizes the events in a
spawned `ProcessPoolExecutor` whose initializer limits BLAS to one thread (`threadpoolctl`). If a `Pool` is added whose tasks run numpy or scipy linear algebra, add the initializer
(`threadpoolctl.threadpool_limits(limits=1, user_api="blas")`, see `watson/watson.py`) and a test that walks the code. The
`use_multiprocessing=True` arguments of Keras are Keras's own workers, not a `Pool` of the package. `exoml/ml/thread_config.py`
sets the TensorFlow threads globally (`setup_threads`) and is only called, commented out, from launchers.

## Release

`release.sh VERSION --tests` runs `py311-gha` and `py311-local`, builds in a conda environment, runs `tools/verify_package.sh`, commits
the version (`pyproject.toml`, line 16), tags and pushes. **It runs `git push --tags`: every local tag goes to the remote.** A
local clone can carry private tags (`moriarty-freeze-1..3`, commits that must not be public); in 2026-12 they were pushed by a release
and GitHub then skipped the upload workflow (more than three tags in one push). Release from a **clean clone** of the remote, or
compare `git tag` with `git ls-remote --tags origin` first. Never reuse or move a tag that was pushed. A release is a decision of the owner.

## Known issues

- 10 modules do not import in a clean install (`exoml/tests/known_broken_modules.py` has each reason). Broken whatever is installed: a
  syntax error in `curve_prioritizer_model.py`, `keras.utils.losses_utils` (`IATSON`) and `keras.layers.activation` (`SANTOGlobal`),
  removed by keras 3. Needing a package that is declared nowhere: `timesynth` (commented out in the requirements), `sshkeyboard`,
  `ellc` (needs gfortran) and `watson`, which is dearwatson and depends on exoml: `preparation/parser_utils.py` and
  `q1q17dr25parser.py` import it, a circular dependency.
- `python-publish.yml` is called "Upload Python Package After Tests" but runs no test (the wait-for-tests step is commented out):
  a tag publishes whatever is in it.
- `include-package-data = false` and `package-data = *.md, *.txt`: the CSV resources are not in the wheel (intended: 272 MB).

## Documentation goes in the same pull request

**Every pull request updates the documentation that its change touches, everywhere it is written, in that same pull request**:
`README.md`, `docs/TESTING.md`, this file, `CHANGELOG.md` (under *Unreleased*), docstrings and the launchers. Performance changes
included: a default, a saved format, a requirement or a limitation that changed. Search the documents for the old behaviour before you
open the pull request (`grep -rn`), and put a `Docs` section in the description with what you updated or why nothing needed to be
(the template has it). When dearwatson or SHERLOCK consume the change, the pull request that bumps the pin there updates their
documents. Numbers in documents say where they come from (data, machine, repetitions) and are ratios, not promises in seconds.
