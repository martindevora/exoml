# Changelog

## Unreleased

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
