"""Checks an INSTALLED exoml (run it with the python of a clean environment, from a directory that is not the checkout).

Usage: check_installed.py [EXPECTED_VERSION]
"""
import importlib
import importlib.metadata
import os
import pkgutil
import sys
import tempfile

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import numpy as np
import pandas as pd

import exoml

root = os.path.dirname(exoml.__file__)
assert "site-packages" in root, f"imported from {root}, not from the installation"
expected = sys.argv[1] if len(sys.argv) > 1 else None
installed = importlib.metadata.version("exoml")
assert expected is None or installed == expected, f"installed {installed}, expected {expected}"
print("exoml", installed, "installed in", root)

from exoml.tests.known_broken_modules import KNOWN_BROKEN, known_reason

failed, count, recorded = [], 0, []
for module in pkgutil.walk_packages(exoml.__path__, "exoml."):
    if ".tests" in module.name:
        continue
    try:
        importlib.import_module(module.name)
        count += 1
        if module.name in KNOWN_BROKEN:
            failed.append(f"{module.name} imports now: delete it from exoml/tests/known_broken_modules.py")
    except Exception as error:
        if known_reason(module.name, error) is not None:
            recorded.append(module.name)
        else:
            failed.append(f"{module.name}: {type(error).__name__}: {error}")
assert not failed, "modules that do not import:\n" + "\n".join(failed)
print(count, "modules import;", len(recorded), "are recorded as not importing")

# Haunter, trained a little, saved, loaded and used, from the installed package
from exoml.haunter.haunter import Haunter
from exoml.haunter.haunter_generator import INPUT_FEATURES, OUTPUT_TARGETS
from exoml.ml.model.base_model import HyperParams

rng = np.random.default_rng(0)
n = 600
mass, pressure, temperature = rng.uniform(1, 600, n), rng.uniform(1, 1000, n), rng.uniform(700, 6000, n)
simulations = pd.DataFrame({
    'input_mass_Mearth': mass, 'input_CMF': rng.uniform(0, .99, n), 'input_Zenv': rng.uniform(0, 1, n),
    'input_Zwater_core': rng.uniform(0, .5, n), 'input_Tsurf_K': temperature, 'input_Psurf_bar': pressure,
    'flag_physical': True, 'flag_convergence': 0, 'output_radius_Rearth': 2 + mass ** .3,
    'output_entropy_1000bar_SI': 1e3 * (1 + temperature / 100), 'output_temperature_1000bar_K': temperature * 1.5,
    'output_log10_f_s_SI': 31 + np.log10(mass) / 10})
with tempfile.TemporaryDirectory() as directory:
    simulations.to_csv(f"{directory}/models_for_ML_training_noduplicates.csv", index=False)
    haunter = Haunter(HyperParams(batch_size=64, epochs=1, initial_learning_rate=1e-3), width=16, blocks=1)
    data = haunter.build().load_training_set(training_dir=directory)
    generator = haunter.instance_generator(data, None, 64, len(INPUT_FEATURES), None)
    loss, _ = haunter.instance_loss_accuracy()
    haunter.model.compile('adam', loss=loss, metrics=haunter.instance_metrics())
    history = haunter.model.fit(generator, epochs=1, verbose=0)
    assert 'mae_radius' in history.history
    haunter.model.save(f"{directory}/m.keras")
    reloaded = Haunter(haunter.hyperparams, width=16, blocks=1).load_model(f"{directory}/m.keras")
    assert reloaded.model.output_shape == (None, len(OUTPUT_TARGETS))
print("Haunter trained, saved and loaded from the installed package")
print("installed package verified")
