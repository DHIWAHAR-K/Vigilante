"""Strict wire validation independent of HTTP and presentation."""

import json
import math
import sys
from pathlib import Path
from typing import Any, cast

from jsonschema import Draft202012Validator, ValidationError, validators

_SCHEMA_PATH = Path(__file__).resolve().parents[1] / "contracts/v1/answer.schema.json"
_SCHEMA = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
Draft202012Validator.check_schema(_SCHEMA)


def _integer(_checker: Any, value: object) -> bool:
    return _number(_checker, value) and (
        type(value) is int or (type(value) is float and value.is_integer())
    )


def _number(_checker: Any, value: object) -> bool:
    # Compare integers directly: float(value) can overflow for untrusted JSON ints.
    if type(value) is int:
        return -sys.float_info.max <= value <= sys.float_info.max
    return type(value) is float and math.isfinite(value)


_StrictValidator = validators.extend(  # type: ignore[no-untyped-call]
    Draft202012Validator,
    type_checker=Draft202012Validator.TYPE_CHECKER.redefine(
        "integer", _integer
    ).redefine("number", _number),
)
_VALIDATOR = _StrictValidator(_SCHEMA)


def _fail() -> None:
    raise ValidationError("Invalid answer contract")


def _json_value(value: object) -> None:
    if isinstance(value, str):
        if any(0xD800 <= ord(char) <= 0xDFFF for char in value):
            _fail()
    elif type(value) is dict:
        for key, child in value.items():
            if not isinstance(key, str):
                _fail()
            _json_value(key)
            _json_value(child)
    elif type(value) is list:
        for child in value:
            _json_value(child)
    elif value is not None and type(value) not in (bool, int, float):
        _fail()
    elif type(value) is float and not math.isfinite(value):
        _fail()


def validate_answer(value: object) -> dict[str, Any]:
    """Return the unchanged envelope or raise jsonschema.ValidationError.

    Offsets address the original source's Unicode code points, never normalized text.
    Integral finite floats satisfy JSON Schema integer semantics, without coercion.
    Offsets are in [0, 9007199254740991]. Retrieval scores use the finite binary64
    range, [-1.7976931348623157e308, 1.7976931348623157e308], for interoperability.
    JSON integers beyond the safe-integer range may lose precision in JavaScript;
    exact cross-runtime value preservation is guaranteed for the shared fixtures,
    not every accepted score. No values are filled, reordered, or copied.
    """
    _json_value(value)
    _VALIDATOR.validate(value)
    answer = cast(dict[str, Any], value)
    indexes: dict[str, dict[str, Any]] = {}
    for collection, identity in (
        ("sources", "source_id"),
        ("passages", "passage_id"),
        ("claims", "claim_id"),
    ):
        index = {record[identity]: record for record in answer[collection]}
        if len(index) != len(answer[collection]):
            _fail()
        indexes[collection] = index
    for passage in answer["passages"]:
        source = indexes["sources"].get(passage["source_id"])
        if source is None or not 0 <= passage["start"] < passage["end"] <= len(
            source["text"]
        ):
            _fail()
    expected = set()
    for claim in answer["claims"]:
        for passage_id in claim["passage_ids"]:
            if passage_id not in indexes["passages"]:
                _fail()
            expected.add((claim["claim_id"], passage_id))
    seen = set()
    for verdict in answer["verdicts"]:
        pair = (verdict["claim_id"], verdict["passage_id"])
        if pair not in expected or pair in seen:
            _fail()
        seen.add(pair)
        evidence = verdict["evidence"]
        if evidence is not None:
            passage = indexes["passages"][verdict["passage_id"]]
            if (
                not passage["start"]
                <= evidence["start"]
                < evidence["end"]
                <= passage["end"]
            ):
                _fail()
    if seen != expected:
        _fail()
    return answer
