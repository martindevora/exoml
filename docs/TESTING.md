# Testing exoml

How the tests are organised, when each kind runs in the life of a change and of a release, and what a new test has to declare.
This page is the reasoning; the commands are in `tox.ini` and the short version is in `AGENTS.md`. The same strategy is used in
SHERLOCK, lcbuilder and dearwatson (`docs/TESTING.md` of each), so a person or an agent that knows one knows the others.

## What there is today (measured on 2026-12-06, 2 hardware threads, no GPU)

15 tests plus one import check per module (82 modules), ~10 s with the sockets closed (the passed and skipped counts depend on what else is
installed, see "The modules that do not import"). Nothing needs the
network or takes a minute: exoml reads files and trains small networks.

Update of 2026-12-07 (branch with the MORIARTY single-transit modules and `search_star`, 8 cores pinned, 2 workers, the
`sherlock311` environment without pytest-timeout and pytest-socket): 106 tests plus the import checks, 198 passed and 8 skipped in
~290 s. The MORIARTY characterization tests run the calibrated null and injection searches, hence the longer gate; 13 of the tests are
`test_single_transits_search.py` (~45 s, three of them `integration`). The download of the MORIARTY model is tested with a fake
download (no network); the equivalence of `search_star` with the calibrated catalogue search needs the catalogue data and is not a
test of the repository (see the open items). That is why the stages below are simple, and why this page
also says what is **not** tested.

## The two axes

Every test has a **type**, which says what it checks, and may have **conditions**, which say what it needs.

| Type (marker) | What it checks | Budget per test | Example |
|---|---|---|---|
| `unit` (the default) | One function or class with its inputs made by the test. | < 1 s | the standardization of Haunter round-trips; the SANTO gap filling |
| `integration` | Several modules together on small synthetic data. | < 60 s | Haunter trained on 600 simulated rows, saved and loaded (`test_it_trains_saves_and_loads`, ~1 s) |
| `smoke` | What the package promises exists. | seconds | every module imports, or is recorded as broken (`test_smoke.py`) |
| `e2e`, `regression`, `perf` | Registered, none today. A launcher run to the end on real data needs the simulations or the training sets, which are not in the repository. | | |

| Condition (marker) | Meaning |
|---|---|
| `network` | Needs an online service. Skipped, not failed, when it cannot be reached. None today. |
| `slow` | More than about a minute. Keeps a test out of the fast gate, never out of the release. None today. |

A test with no type marker is a `unit` (`conftest.py` adds it).

## The life of a change

| Stage | Runs | Where | Blocks |
|---|---|---|---|
| While developing | the tests of what you touch | your machine | nothing |
| **Pull request and merge** | `py311-gha`: offline and not slow, sockets closed, one test file per worker; and the `package` job (build, clean install, `tools/check_installed.py`) | GitHub Actions | the merge |
| **Release** (`release.sh VERSION --tests`) | `py311-gha` and `py311-local` (every test), then `tools/verify_package.sh` on the built package | the machine of the release | the release |

There is no nightly and no post-release check: with no test that needs a service there is nothing to run at night, and there is no
`verify_release.sh` yet. Both are in the open items.

The CI used to run **no test**: `tox.ini` asked for `tox-conda` in `requires`, a machine without conda cannot provision it, and the job
ended green in seconds. Read the number of tests of a run, not its colour.

## What the tests may and may not do

- Work in a temporary directory (`tempfile`, `tmp_path`); never write into the repository.
- Run on the CPU (`conftest.py` hides the GPU before TensorFlow is imported) and be deterministic (seeded random numbers).
- Never assert a number of seconds: it describes the machine. Compare with an alternative measured in the same process, or check a
  property that does not depend on the clock.
- Do not hide a failure by marking it. `network` and `slow` are for tests that need the service or take a minute, measured.

## The modules that do not import

In a clean install (what the CI has: the packages of `requirements.txt` and nothing else) **10 of the 82 modules do not import**, in two
lists with their reason in `exoml/tests/known_broken_modules.py`:

- `KNOWN_BROKEN` (3): broken whatever is installed: a syntax error, `keras.utils.losses_utils` and `keras.layers.activation`, which
  keras 3 removed.
- `NEEDS_UNDECLARED` (7): they import a package that no requirements file declares (`timesynth`, `sshkeyboard`, `ellc`, and `watson`,
  which is dearwatson and depends on exoml itself). They import where that package happens to be installed, which is why this list is
  checked by the name of the missing package and a developer machine shows fewer failures than the CI.

`test_smoke.py` fails for a module that does not import and is in neither list (a regression), and for one of `KNOWN_BROKEN` that imports
(a fix: delete its line). The four modules that watson and SHERLOCK import can never be in a list.

## Where things live

- `exoml/tests/`: the tests. `exoml/tests/known_broken_modules.py`: the modules above.
- `tools/verify_package.sh` and `tools/check_installed.py`: build the wheel, install it in a clean environment away from the checkout,
  import every module, train, save and load a Haunter, `pip check` (CI job `package`, and a step of `release.sh`). It installs
  TensorFlow: a few minutes.
- `conftest.py` defines the rules above, `pytest.ini` the markers, `tox.ini` the stages, `.github/workflows/tests.yml` the CI.

## Open items

- The launchers at the root (`haunter_launch.py`, `santo_launch.py`, the `iatson_*` ones) are not tested: they need data that is not in
  the repository. A tiny synthetic training set would let them become `e2e`.
- `search_star` against the calibrated chain on real light curves (done by hand on 2026-12-07 on 6 light curves of the PLATO and
  M-dwarf pilots, see the pull request): it needs the catalogue light curves, the calibration outputs and the 47 MB model. A small
  frozen fixture (one light curve, its scores and the expected events) would make it a `regression` test.
- `IATSON_planet`, `SANTO` and the data preparation have unit tests of their small functions only; their training is not exercised.
- A `verify_release.sh` (the published version installed from PyPI in a clean container) like the one of SHERLOCK.
- Decide the 7 broken modules: repair, move to a separate package, or delete.
