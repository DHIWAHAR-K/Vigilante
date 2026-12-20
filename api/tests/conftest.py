import copy
import json
from pathlib import Path
from typing import Any

import pytest

from app.contracts.v1 import FixtureBundle
from app.validation import FIXTURE_PATH, load_fixture_bundle


@pytest.fixture(scope="session")
def fixture_path() -> Path:
    return FIXTURE_PATH


@pytest.fixture(scope="session")
def raw_fixture() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    return data


@pytest.fixture(scope="session")
def bundle() -> FixtureBundle:
    return load_fixture_bundle()


@pytest.fixture()
def mutated_fixture(raw_fixture: dict[str, Any]) -> dict[str, Any]:
    """A deep copy of the valid fixture for negative-test mutations."""
    return copy.deepcopy(raw_fixture)
