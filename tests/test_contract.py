import copy
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator, ValidationError

from api.contract import validate_answer

FIXTURES = Path(__file__).parent / "fixtures"
VALID = sorted((FIXTURES / "valid").glob("*.json"))
INVALID = sorted((FIXTURES / "invalid").glob("*.json"))


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def answer() -> dict[str, Any]:
    value: dict[str, Any] = load(FIXTURES / "valid/supported.json")
    return value


@pytest.mark.parametrize("path", VALID, ids=lambda path: path.stem)
def test_valid_round_trip(path: Path) -> None:
    value = load(path)
    before = copy.deepcopy(value)
    assert validate_answer(value) is value
    assert value == before
    assert validate_answer(json.loads(json.dumps(value, allow_nan=False))) == value


@pytest.mark.parametrize("path", INVALID, ids=lambda path: path.stem)
def test_shared_invalid_matrix(path: Path) -> None:
    with pytest.raises(ValidationError):
        validate_answer(load(path))


def test_schema_is_draft_2020_and_closed() -> None:
    schema = load(FIXTURES.parents[1] / "contracts/v1/answer.schema.json")
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    Draft202012Validator.check_schema(schema)
    for definition in [schema, *schema["$defs"].values()]:
        assert definition["additionalProperties"] is False
        assert set(definition["required"]) == set(definition["properties"])


def test_literal_spans_identity_and_order(answer: dict[str, Any]) -> None:
    validate_answer(answer)
    source = answer["sources"][0]
    assert source["text"].startswith("🔬")
    assert answer["claims"][0]["passage_ids"] == ["passage-2", "passage-1"]
    assert {p["source_id"] for p in answer["passages"]} == {source["source_id"]}
    expected = ["The gate is closed.", "The dome is blue."]
    for verdict, literal in zip(answer["verdicts"], expected, strict=True):
        evidence = verdict["evidence"]
        assert source["text"][int(evidence["start"]) : int(evidence["end"])] == literal
    assert answer["verdicts"][0]["evidence"]["end"] == len(source["text"])


def test_individual_insufficient_verdict(answer: dict[str, Any]) -> None:
    answer["verdicts"][0].update(label="insufficient", evidence=None)
    assert validate_answer(answer)["outcome"] == "answered"


@pytest.mark.parametrize("confidence", [0, 0.0, 1, 1.0])
def test_confidence_boundaries(answer: dict[str, Any], confidence: float) -> None:
    answer["verdicts"][0]["confidence"] = confidence
    validate_answer(answer)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("field", ["confidence", "retrieval_score"])
def test_nonfinite_numbers(answer: dict[str, Any], value: float, field: str) -> None:
    collection = "verdicts" if field == "confidence" else "passages"
    answer[collection][0][field] = value
    with pytest.raises(ValidationError):
        validate_answer(answer)


@pytest.mark.parametrize("value", [None, [], "answer", 1, True, (), {1: "bad"}])
def test_non_envelopes(value: object) -> None:
    with pytest.raises(ValidationError):
        validate_answer(value)


@pytest.mark.parametrize("field", ["start", "end"])
@pytest.mark.parametrize("value", [True, "30", 30.5, None, -1])
def test_evidence_offsets_are_strict(
    answer: dict[str, Any], field: str, value: object
) -> None:
    answer["verdicts"][0]["evidence"][field] = value
    with pytest.raises(ValidationError):
        validate_answer(answer)


@pytest.mark.parametrize(
    "collection", ["question", "sources", "passages", "claims", "verdicts"]
)
def test_every_record_field_required_and_closed(
    answer: dict[str, Any], collection: str
) -> None:
    record = answer[collection]
    if isinstance(record, list):
        record = record[0]
    for key in list(record):
        removed = record.pop(key)
        with pytest.raises(ValidationError):
            validate_answer(answer)
        record[key] = removed
    record["unexpected"] = "extra"
    with pytest.raises(ValidationError):
        validate_answer(answer)


@pytest.mark.parametrize("surrogate", ["\ud800", "\udfff", "\ud83d\udd2c"])
def test_surrogates_rejected_anywhere(answer: dict[str, Any], surrogate: str) -> None:
    answer["question"]["text"] = surrogate
    with pytest.raises(ValidationError):
        validate_answer(answer)


def test_swapped_pair_between_claims(answer: dict[str, Any]) -> None:
    answer["claims"] = [
        {"claim_id": "claim-1", "text": "Gate closed", "passage_ids": ["passage-2"]},
        {"claim_id": "claim-2", "text": "Dome blue", "passage_ids": ["passage-1"]},
    ]
    answer["verdicts"][1]["claim_id"] = "claim-2"
    validate_answer(answer)
    answer["verdicts"][0]["claim_id"] = "claim-2"
    answer["verdicts"][1]["claim_id"] = "claim-1"
    with pytest.raises(ValidationError):
        validate_answer(answer)


def test_no_normalization(answer: dict[str, Any]) -> None:
    source = answer["sources"][0]
    source["text"] = " " + source["text"] + "e\u0301 "
    for passage in answer["passages"]:
        passage["start"] += 1
        passage["end"] += 1
    for verdict in answer["verdicts"]:
        verdict["evidence"]["start"] += 1
        verdict["evidence"]["end"] += 1
    validate_answer(answer)
    evidence = answer["verdicts"][0]["evidence"]
    assert (
        source["text"][int(evidence["start"]) : int(evidence["end"])]
        == "The gate is closed."
    )
    assert source["text"].endswith("e\u0301 ")


SHARED_WHITESPACE = (
    "\u0009\u000a\u000b\u000c\u000d"
    "\u001c\u001d\u001e\u001f\u0020\u0085\u00a0\u1680"
    "\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a"
    "\u2028\u2029\u202f\u205f\u3000\ufeff"
)
SAFE_INTEGER = 9007199254740991


@pytest.mark.parametrize("whitespace", SHARED_WHITESPACE, ids=ascii)
def test_shared_nonblank_patterns(whitespace: str) -> None:
    schema = load(FIXTURES.parents[1] / "contracts/v1/answer.schema.json")
    patterns: list[dict[str, Any]] = []

    def collect(value: Any) -> None:
        if isinstance(value, dict):
            if value.get("pattern", "").startswith("[^"):
                patterns.append(value)
            for child in value.values():
                collect(child)
        elif isinstance(value, list):
            for child in value:
                collect(child)

    collect(schema)
    assert len(patterns) == 15
    for definition in patterns:
        validator = Draft202012Validator(definition)
        with pytest.raises(ValidationError):
            validator.validate(whitespace)
        with pytest.raises(ValidationError):
            validator.validate(SHARED_WHITESPACE)
        validator.validate(whitespace + "nonblank" + whitespace)


@pytest.mark.parametrize("whitespace", SHARED_WHITESPACE, ids=ascii)
def test_surrounding_whitespace_preserved(
    answer: dict[str, Any], whitespace: str
) -> None:
    text = whitespace + "nonblank" + whitespace
    answer["question"]["text"] = text
    answer["sources"][0]["title"] = text
    answer["claims"][0]["text"] = text
    answer["verdicts"][0]["model_version"] = text
    before = copy.deepcopy(answer)
    assert validate_answer(answer) is answer
    assert answer == before
    assert validate_answer(json.loads(json.dumps(answer))) == before


def test_integral_float_offsets_without_coercion(answer: dict[str, Any]) -> None:
    # Include the preceding space, keeping the literal evidence span unchanged.
    answer["passages"][0]["start"] = 30
    before = copy.deepcopy(answer)
    for passage in answer["passages"]:
        for field in ("start", "end"):
            passage[field] = float(passage[field])
    for verdict in answer["verdicts"]:
        for field in ("start", "end"):
            verdict["evidence"][field] = float(verdict["evidence"][field])
    assert answer["passages"][0]["start"] == 30.0
    assert validate_answer(answer) is answer
    assert type(answer["passages"][0]["start"]) is float
    assert answer == before
    round_tripped = json.loads(json.dumps(answer, allow_nan=False))
    assert validate_answer(round_tripped) == before
    test_literal_spans_identity_and_order(round_tripped)


@pytest.mark.parametrize(
    "score",
    [
        -SAFE_INTEGER,
        SAFE_INTEGER,
        -9007199254740992,
        9007199254740992,
        9007199254740993,
        -1e308,
        1e308,
        -sys.float_info.max,
        sys.float_info.max,
        -0.75,
        0,
        0.125,
        0.9,
        1e-300,
    ],
)
def test_score_boundaries_and_fractions(answer: dict[str, Any], score: float) -> None:
    answer["passages"][0]["retrieval_score"] = score
    assert validate_answer(answer) is answer
    assert validate_answer(json.loads(json.dumps(answer))) == answer


@pytest.mark.parametrize(
    "number",
    [10**400, -(10**400), SAFE_INTEGER + 1, -SAFE_INTEGER - 1, 1e308, -1e308],
)
@pytest.mark.parametrize("field", ["confidence", "start"])
def test_out_of_range_numbers_rejected_safely(
    answer: dict[str, Any], number: int | float, field: str
) -> None:
    collection = "verdicts" if field == "confidence" else "passages"
    answer[collection][0][field] = number
    with pytest.raises(ValidationError):
        validate_answer(answer)


@pytest.mark.parametrize("number", [10**400, -(10**400)])
def test_score_binary64_overflow_rejected(answer: dict[str, Any], number: int) -> None:
    answer["passages"][0]["retrieval_score"] = number
    with pytest.raises(ValidationError):
        validate_answer(answer)


@pytest.mark.parametrize("definition", ["passage", "evidence"])
@pytest.mark.parametrize("field", ["start", "end"])
def test_schema_offset_safe_integer_bounds(definition: str, field: str) -> None:
    schema = load(FIXTURES.parents[1] / "contracts/v1/answer.schema.json")
    bounds = schema["$defs"][definition]["properties"][field]
    validator = Draft202012Validator(bounds)
    for valid in (0, 0.0, 30.0, SAFE_INTEGER):
        validator.validate(valid)
    for invalid in (-1, 0.5, SAFE_INTEGER + 1, True):
        with pytest.raises(ValidationError):
            validator.validate(invalid)
