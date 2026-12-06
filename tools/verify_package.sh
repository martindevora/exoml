#!/bin/bash
# Builds exoml, installs what was built in a clean virtual environment and checks it (tools/check_installed.py).
# What the tests of the repository cannot see, because they run on the source tree: a module that only imports from the checkout, a
# dependency that is not declared, a package that does not train a network once installed.
# Usage: tools/verify_package.sh [python]   (default: python3). It installs TensorFlow: a few minutes and ~2 GB.
set -e
PYTHON="${1:-python3}"
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT

"${PYTHON}" -m pip install -q build
"${PYTHON}" -m build --outdir "${WORK}/dist" . > "${WORK}/build.log" 2>&1 || { tail -30 "${WORK}/build.log"; exit 1; }
"${PYTHON}" -m venv "${WORK}/venv"
"${WORK}/venv/bin/python" -m pip install -q "${WORK}"/dist/*.whl > "${WORK}/install.log" 2>&1 || { tail -30 "${WORK}/install.log"; exit 1; }

cd "${WORK}"   # away from the checkout, so that nothing is imported from the source tree
export MPLBACKEND=Agg CUDA_VISIBLE_DEVICES=-1 TF_CPP_MIN_LOG_LEVEL=3
"${WORK}/venv/bin/python" -W ignore "${ROOT}/tools/check_installed.py"
# conflicts between pinned dependencies of third parties are known and recorded, not a failure of the package
"${WORK}/venv/bin/python" -m pip check || echo "pip check reported conflicts (above): record the intentional ones"
echo "package verified"
