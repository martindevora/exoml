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
| `exoml.santo` | `SANTO` (Self-Attention Neural Network for Transiting Objects): the predictions of the single-transit search. | SHERLOCK (`single_transits`, MORIARTY) |
| `exoml.ml` | `BaseModel`, `HyperParams`, losses, metrics, callbacks. | all of the above |
| `exoml.ete6`, `exoml.detrend`, `exoml.preparation`, `exoml.curve_prioritizer` | data preparation and older experiments. | the launchers |

**10 of the 82 modules do not import** in a clean install of the pinned requirements (3 are broken against keras 3 or by a syntax error,
7 need a package that no requirements file declares); they are listed, with the reason, in `exoml/tests/known_broken_modules.py` and in
`AGENTS.md`.

## Tests

`tox -e py311-gha` (offline, ~10 s with the environment ready) or `python -m pytest exoml/tests`. What runs when, and what is not
tested: `docs/TESTING.md`. Working on the code (with an agent or without): `AGENTS.md`.
