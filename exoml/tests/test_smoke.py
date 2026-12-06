"""What the package promises exists: every module imports, except the ones recorded as broken."""
import importlib
import pkgutil

import pytest

import exoml
from exoml.tests.known_broken_modules import KNOWN_BROKEN, NEEDS_UNDECLARED, known_reason

pytestmark = pytest.mark.smoke


def _modules():
    return sorted(module.name for module in pkgutil.walk_packages(exoml.__path__, "exoml.")
                  if ".tests" not in module.name)


@pytest.mark.parametrize("name", _modules())
def test_every_module_imports_or_is_recorded(name):
    try:
        importlib.import_module(name)
    except Exception as error:  # SyntaxError, ImportError, whatever stops the import
        reason = known_reason(name, error)
        if reason is not None:
            pytest.skip(reason)
        raise AssertionError(f"{name} does not import: {type(error).__name__}: {error}") from error
    assert name not in KNOWN_BROKEN, f"{name} imports now: delete it from known_broken_modules.py"


def test_the_recorded_modules_exist():
    assert (set(KNOWN_BROKEN) | set(NEEDS_UNDECLARED)) <= set(_modules()), \
        "a recorded module is gone: delete it from known_broken_modules.py"


# What the consumers import (watson: IATSON_planet, HyperParams; SHERLOCK: SANTO, Haunter). A change that breaks one of them breaks a
# release of the chain, so none of them may be hidden in the list of broken modules.
CONSUMED = ["exoml.iatson.IATSON_planet", "exoml.ml.model.base_model", "exoml.santo.SANTO", "exoml.haunter.haunter"]


@pytest.mark.parametrize("name", CONSUMED)
def test_what_the_consumers_import_imports(name):
    assert name not in KNOWN_BROKEN and name not in NEEDS_UNDECLARED, f"{name} is used by watson or SHERLOCK: it cannot be recorded as broken"
    importlib.import_module(name)
