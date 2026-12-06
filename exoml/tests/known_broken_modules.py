"""Modules of the package that do not import, and why. What does not import depends on what else is installed, so there are two lists.

``KNOWN_BROKEN``: broken whatever is installed (a syntax error, an API that keras 3 removed).
``NEEDS_UNDECLARED``: the module imports packages that no requirements file declares. It imports when they happen to be installed,
and fails with a ``ModuleNotFoundError`` for one of exactly those packages when they are not (a clean install, the CI; the first
missing one is reported, so a module that needs two lists both).

``test_smoke.py`` and ``tools/check_installed.py`` fail for a module that does not import and is in neither list (a regression), and
for one of KNOWN_BROKEN that imports (a fix: delete its line). Recorded on 2026-12-06 with tensorflow 2.19.0 and keras 3.15.1; whether
to repair, move or delete these modules is a decision of the owner, not of the test.
"""
KNOWN_BROKEN = {
    "exoml.curve_prioritizer.curve_prioritizer_model": "SyntaxError: positional argument follows keyword argument (line 15)",
    "exoml.iatson.IATSON": "imports keras.utils.losses_utils, which keras 3 does not have (IATSON_planet does import)",
    "exoml.santo.SANTOGlobal": "imports keras.layers.activation, which keras 3 does not have",
}

NEEDS_UNDECLARED = {
    "exoml.curve_prioritizer.curve_prioritizer_generator": ("timesynth",),   # commented out in requirements.txt
    "exoml.santo.santo_test_data_generator": ("ellc", "timesynth"),          # which one is reported depends on what is installed
    "exoml.ml.ml_single_transits_classifier": ("sshkeyboard",),             # declared nowhere
    "exoml.preparation.empty_targets_preparer": ("sshkeyboard",),
    "exoml.preparation.ete6parser": ("ellc",),                              # needs gfortran to build; declared nowhere
    "exoml.preparation.parser_utils": ("watson",),                          # dearwatson, which itself depends on exoml
    "exoml.preparation.q1q17dr25parser": ("watson",),
}


def known_reason(name, error):
    """Why this import error is recorded, or None when it is not (and therefore a regression)."""
    if name in KNOWN_BROKEN:
        return "known broken: " + KNOWN_BROKEN[name]
    packages = NEEDS_UNDECLARED.get(name, ())
    if isinstance(error, ModuleNotFoundError) and error.name in packages:
        return f"needs {error.name}, which no requirements file declares"
    return None
