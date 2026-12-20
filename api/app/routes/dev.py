"""Development-only views over the synthetic fixture bundle."""

from fastapi import APIRouter

from app.contracts.v1 import FixtureBundle
from app.validation import load_fixture_bundle

router = APIRouter()


@router.get("/fixtures")
def get_fixtures() -> FixtureBundle:
    """Return the validated synthetic bundle for the browser fixture view."""
    return load_fixture_bundle()
