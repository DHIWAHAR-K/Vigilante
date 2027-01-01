"""Require a real Python → TypeScript → Python JSON handoff for every fixture."""

import copy
import json
import subprocess
from pathlib import Path
from typing import Any

from jsonschema import ValidationError

from api.contract import validate_answer

ROOT = Path(__file__).resolve().parents[1]
HELPER = ["node", "--import", "tsx", "scripts/roundtrip.ts"]


def handoff(value: object) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        HELPER,
        input=json.dumps(value, ensure_ascii=True, allow_nan=False),
        text=True,
        encoding="utf-8",
        capture_output=True,
        cwd=ROOT / "web",
        timeout=20,
        check=False,
    )


def roundtrip(value: dict[str, Any]) -> None:
    before = copy.deepcopy(value)
    validate_answer(value)
    result = handoff(value)
    assert result.returncode == 0, result.stderr
    assert result.stderr == "", result.stderr
    decoded = validate_answer(json.loads(result.stdout))
    # Object-member order is irrelevant; list equality preserves citation order.
    assert decoded == before, "Cross-runtime values or array order changed"
    assert value == before, "Python validation modified the input"


def main() -> None:
    valid = sorted((ROOT / "tests/fixtures/valid").glob("*.json"))
    invalid = sorted((ROOT / "tests/fixtures/invalid").glob("*.json"))
    assert {path.stem for path in valid} == {
        "supported",
        "contradicted",
        "unchecked",
        "no-evidence",
    }, "All four fixtures must participate"
    assert invalid, "The shared invalid matrix must not be empty"
    for path in valid:
        roundtrip(json.loads(path.read_text(encoding="utf-8")))
    for path in invalid:
        value = json.loads(path.read_text(encoding="utf-8"))
        try:
            validate_answer(value)
        except ValidationError:
            pass
        else:
            raise AssertionError(f"Python accepted invalid case {path.name}")
        result = handoff(value)
        assert result.returncode == 1, f"TypeScript accepted {path.name}"
        assert result.stdout == "", f"Invalid data emitted for {path.name}"
        assert result.stderr == "Invalid answer contract\n", path.name
    value = json.loads(valid[-1].read_text(encoding="utf-8"))
    # Decimal/exponent spellings of integral offsets are JSON Schema integers.
    for passage in value["passages"]:
        passage["start"] = float(passage["start"])
        passage["end"] = float(passage["end"])
    roundtrip(value)
    print(
        f"Cross-runtime handoff passed: {len(valid)} valid fixtures, "
        f"{len(invalid)} shared invalid cases, integral-offset variant; no skips."
    )


if __name__ == "__main__":
    main()
