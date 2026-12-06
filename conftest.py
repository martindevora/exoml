"""Test configuration shared by exoml/tests.

Tiers (select them with -m):

* ``pytest -m "not network and not slow"``  what the CI runs on every pull request (today, every test).
* ``pytest -m unit``                        only the unit tests; a test with no type marker is a unit test.

A test that needs an online service carries ``@pytest.mark.network``: it is skipped, not failed, when the service cannot be
reached. There is none today (exoml reads files and trains small networks), so no host is listed; add it to NETWORK_HOSTS
with the first one. Tests run on the CPU: the GPU is hidden before TensorFlow is imported.
"""
import os
import socket
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import pytest

NETWORK_HOSTS = ()  # (("host", 443), ...) for the services that the network tests need
_reachability = {}


def _reachable(host, port):
    key = (host, port)
    if key not in _reachability:
        try:
            with socket.create_connection(key, timeout=5):
                _reachability[key] = True
        except OSError:
            _reachability[key] = False
    return _reachability[key]


TYPES = ("integration", "e2e", "smoke", "regression", "perf")


def pytest_collection_modifyitems(config, items):
    for item in items:
        if not any(item.get_closest_marker(kind) for kind in TYPES):
            item.add_marker(pytest.mark.unit)


@pytest.fixture(autouse=True)
def _network_tests_are_polite_and_skip_when_offline(request):
    if request.node.get_closest_marker("network") is None:
        yield
        return
    unreachable = [host for host, port in NETWORK_HOSTS if not _reachable(host, port)]
    if unreachable:
        pytest.skip("online service not reachable: " + ", ".join(unreachable))
    delay = float(os.environ.get("EXOML_TEST_NETWORK_DELAY", "2"))
    if delay > 0:
        time.sleep(delay)
    yield
