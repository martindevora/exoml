# exoml

Machine learning tools for exoplanet work: the neural networks and the data preparation behind the vetting of
[dearwatson](https://github.com/PlanetHunters/watson) and the single-transit search of [SHERLOCK](https://github.com/PlanetHunters/SHERLOCK).
It is research code, installed as a dependency (`pip install exoml`, Python 3.11, TensorFlow 2.19, keras below 3.16), and it
has no command line: the launchers at the root of the repository (`haunter_launch.py`, `santo_launch.py`, ...) are scripts of the
author and read data that is not in the repository.

| Package | What it holds | Used by |
|---|---|---|
| `exoml.haunter` | `Haunter`: radius, entropy, f_s integral and temperature at 1000 bar of a planetary interior from its mass, composition and surface conditions. Learned in log10 with a residual perceptron. | SHERLOCK (`sherlockpipe/haunter.py`, a standalone script) |
| `exoml.iatson` | `IATSON_planet`: the neural network that dearwatson runs on a candidate (`Watson.run_iatson`). Its weights are downloaded by dearwatson; exoml ships none. | dearwatson (`watson.watson`) |
| `exoml.santo` | `SANTO` (Self-Attention Neural Network for Transiting Objects): the predictions of the single-transit search; `exoml.santo.single_transits`: the MORIARTY regions, selection, characterization and vetoes, and `search_star`, the calibrated search of one light curve in one call. | SHERLOCK (`single_transits`, MORIARTY) |
| `exoml.ml` | `BaseModel`, `HyperParams`, losses, metrics, callbacks. | all of the above |
| `exoml.ete6`, `exoml.detrend`, `exoml.preparation`, `exoml.curve_prioritizer` | data preparation and older experiments. | the launchers |

**10 of the 82 modules do not import** in a clean install of the pinned requirements (3 are broken against keras 3 or by a syntax error,
7 need a package that no requirements file declares); they are listed, with the reason, in `exoml/tests/known_broken_modules.py` and in
`AGENTS.md`.

## The calibrated MORIARTY search of one star

`exoml.santo.single_transits.search_star(time, flux, star=StarParameters(radius, mass, radius_err, mass_err), lc_data=lc_data,
object_id='TIC ...')` runs, on one light curve, the chain of the catalogue search of the MORIARTY paper: segments, network scores of
the fine-tuned SANTO, regions, a priori selection, characterization and the calibrated decision (network 0.90 below 1200 s and 0.55 at
1800 s, S/N_red >= 5, transit shape >= 25.64, the gap and background vetoes). It returns one row per event with network score >= 0.5,
with a `pass_*` column per mandatory filter and `candidate`. The two shared-time vetoes of the catalogue need many stars and are not
applied. The background is measured within two durations of the mid-time (in the paper, only when the window of the flux fit does not
fit), so scattered light hours away from an event does not veto it. The model (47 MB) is not in the wheel: `moriarty_model_path` takes an explicit path, the environment variable
`EXOML_MORIARTY_MODEL`, or downloads the asset of the release `moriarty-model-1` into `~/.exoml/models/moriarty-model-1/` (SHA256
checked). With `workers > 1` the characterization runs in spawned processes: call it under `if __name__ == '__main__':`.

## Tests

`tox -e py311-gha` (offline, a few minutes with the environment ready, docs/TESTING.md) or `python -m pytest exoml/tests`. What runs when, and what is not
tested: `docs/TESTING.md`. Working on the code (with an agent or without): `AGENTS.md`.
