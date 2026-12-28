"""The in-place JSON walk against every node kind, versus the object path.

The JSON fast path validates a parsed JSON value without materializing Python
objects for the structure it walks, but a node that reads a Python object (a
refinement's constraint, an instance or attribute check, a literal beside a float
or a large integer) materializes the value there. Both must reach the same decision
as validating ``json.loads`` of the same document; every case asserts that
equivalence and the expected verdict.
"""

from __future__ import annotations

import enum
import json
from dataclasses import dataclass
from functools import reduce
from types import GenericAlias
from typing import Annotated, Literal

import annotated_types as at
import pytest
from hypothesis import given
from hypothesis import strategies as st

from valgebra import (
    Regex,
    ValidationError,
    Validator,
    anything,
    complement,
    intersection,
    recursive,
    union,
)

_BIG = 123456789012345678901234567890
# Valid at runtime but not as a static type expression; build them off the
# type-checked path.
_FLOAT_LIT = Literal[1.0]  # ty: ignore[invalid-type-form]
_BIGNUM_LIT = Literal[_BIG]  # ty: ignore[invalid-type-form]


class _Color(enum.Enum):
    RED = 1
    GREEN = 2


@dataclass
class _Point:
    x: int
    y: int


# (label, schema spec, JSON document, expected membership).
CASES: list[tuple[str, object, str, bool]] = [
    # a literal reads a scalar in place, and materializes a float or a bignum
    ("lit-str", Literal["a"], '"a"', True),
    ("lit-str-no", Literal["a"], '"b"', False),
    ("lit-int", Literal[1], "1", True),
    ("lit-int-vs-bool", Literal[1], "true", False),
    ("lit-bool", Literal[True], "true", True),
    ("lit-float", _FLOAT_LIT, "1.0", True),
    ("lit-float-vs-int", _FLOAT_LIT, "1", False),
    ("lit-bignum", _BIGNUM_LIT, str(_BIG), True),
    # refinements materialize the value, including container length
    ("ge", Annotated[int, at.Ge(0)], "5", True),
    ("ge-no", Annotated[int, at.Ge(0)], "-1", False),
    ("minlen-str", Annotated[str, at.MinLen(2)], '"ab"', True),
    ("minlen-str-no", Annotated[str, at.MinLen(2)], '"a"', False),
    ("minlen-list", Annotated[list[int], at.MinLen(1)], "[1]", True),
    ("maxlen-list", Annotated[list[int], at.MaxLen(1)], "[1, 2]", False),
    ("multiple", Annotated[int, at.MultipleOf(3)], "9", True),
    ("multiple-no", Annotated[int, at.MultipleOf(3)], "5", False),
    # the big-integer path
    ("int-bignum", int, str(_BIG), True),
    ("float-vs-bignum", float, str(_BIG), False),
    # instance/object never match a JSON value (it materializes to a builtin)
    ("enum-no", _Color, "1", False),
    ("dataclass-no", _Point, '{"x": 1, "y": 2}', False),
    # bytes, tuples, sets, and frozensets have no JSON form: never members
    ("bytes-no", bytes, '"x"', False),
    ("tuple-no", tuple[int, int], "[1, 2]", False),
    ("set-no", set[int], "[1, 2]", False),
    ("frozenset-no", frozenset[int], "[1]", False),
    # combinators over JSON
    ("union", union(int, str), "1", True),
    ("union-no", union(int, str), "1.5", False),
    ("complement", complement(int), '"x"', True),
    ("intersection", intersection(int, complement(bool)), "5", True),
    ("intersection-bool", intersection(int, complement(bool)), "true", False),
    # nested structure walked in place
    ("nested", list[dict[str, int]], '[{"a": 1}, {"b": 2}]', True),
    ("nested-no", list[dict[str, int]], '[{"a": "x"}]', False),
    ("record", {"name": str, "age?": int}, '{"name": "Ada", "age": 36}', True),
    ("record-extra", {"name": str}, '{"name": "Ada", "x": 1}', False),
    ("mapping", dict[str, int], '{"a": 1, "b": 2}', True),
]


@pytest.mark.parametrize(
    ("label", "spec", "doc", "expected"),
    CASES,
    ids=[c[0] for c in CASES],
)
def test_json_matches_object_path_and_expected(
    label: str,
    spec: object,
    doc: str,
    expected: bool,  # noqa: FBT001
) -> None:
    v = Validator(spec)
    assert v.is_valid_json(doc) is expected
    assert v.is_valid_json(doc) == v.is_valid(json.loads(doc))


def test_recursive_schema_over_json_in_place() -> None:
    json_value = recursive(lambda j: union(None, bool, int, float, str, [j], {str: j}))
    doc = '{"a": [1, "x", {"b": null}], "c": [true, 3.5]}'
    assert json_value.is_valid_json(doc)
    assert json_value.is_valid_json(doc) == json_value.is_valid(json.loads(doc))


def test_recursive_tree_over_json() -> None:
    tree = recursive(lambda t: {"value": int, "left?": t, "right?": t})
    assert tree.is_valid_json('{"value": 1, "left": {"value": 2}}')
    assert not tree.is_valid_json('{"value": 1, "left": {"value": "x"}}')


def test_the_two_readings_agree_about_how_deep_a_document_may_be() -> None:
    """Nesting past the parser's limit is malformed input, on both readings.

    The parser refuses a document nested past its own recursion limit, and the
    two readings of a document share that parser. Where they stopped agreeing,
    one call would answer "not a member" and the other would raise
    `json_invalid` for the same bytes. The boundary itself is the parser's to
    move, so this asks for agreement at every depth rather than for a number.
    """
    v = Validator(anything)
    for depth in (1, 2, 100, 199, 200, 201, 202, 300, 1000):
        doc = "[" * depth + "]" * depth
        parses = True
        try:
            v.validate_json(doc)
        except ValidationError as err:
            parses = err.code != "json_invalid"
        assert v.is_valid_json(doc) is parses, f"the two readings differ at {depth}"
    # The detector: the deepest document here really is past the limit, so the
    # agreement above is agreement about a refusal and not about acceptance.
    assert not v.is_valid_json("[" * 1000 + "]" * 1000)


def test_deeply_nested_json_recursion_is_bounded() -> None:
    # A recursive schema over a very deep document fails cleanly (depth guard),
    # never overflowing the native stack.
    deep = recursive(lambda s: union(int, [s]))
    doc = "[" * 200 + "1" + "]" * 200
    assert deep.is_valid_json(doc) is False
    assert deep.is_valid_json(doc) == deep.is_valid(json.loads(doc))


def test_duplicate_object_keys_keep_the_last_value() -> None:
    # json.loads keeps the last value for a duplicate key; the in-place walk must
    # agree, for both records and mappings.
    for spec, doc in [
        (Validator({"a": int}), '{"a": "x", "a": 1}'),
        (Validator({"a": int}), '{"a": 1, "a": "x"}'),
        (Validator(dict[str, int]), '{"k": "x", "k": 1}'),
        (Validator(dict[str, int]), '{"k": 1, "k": "x"}'),
    ]:
        assert spec.is_valid_json(doc) == spec.is_valid(json.loads(doc))


def test_malformed_and_wrong_type_json_are_not_members() -> None:
    assert Validator(int).is_valid_json("not json") is False
    assert Validator(int).is_valid_json("") is False
    assert Validator(int).is_valid_json(b"5") is True


def test_is_valid_json_rejects_non_string_input() -> None:
    # Neither str nor bytes: not a member, and never raises.
    assert Validator(int).is_valid_json(123) is False  # ty: ignore[invalid-argument-type]


def test_fixed_length_list_over_json() -> None:
    v = Validator([int, str])
    assert v.is_valid_json('[1, "a"]') is True
    assert v.is_valid_json("[1, 2]") is False
    assert v.is_valid_json("[1]") is False  # wrong length


def test_open_record_over_json_admits_extra_keys() -> None:
    v = Validator({"a": int, anything: anything})
    assert v.is_valid_json('{"a": 1, "b": 2}') is True
    assert v.is_valid_json('{"a": "x"}') is False  # declared value still checked


def test_json_null_materializes_for_a_predicate() -> None:
    # A predicate over a JSON null forces materialization to None.
    v = Validator(Annotated[object, at.Predicate(lambda x: x is None)])
    assert v.is_valid_json("null") is True
    assert v.is_valid_json("1") is False


def test_mapping_and_record_reject_a_non_object_json() -> None:
    # A dict-shaped schema against a JSON array (or scalar) is not a member.
    assert Validator(dict[str, int]).is_valid_json("[1, 2]") is False
    assert Validator({"a": int}).is_valid_json("[1]") is False
    assert Validator({"a": int}).is_valid_json("5") is False


# --- A fuzzer pinning the in-place JSON walk to the object walk -------------
# Both must reach the same verdict for every JSON-meaningful schema and every
# JSON document: is_valid_json walks the parsed value in place, is_valid walks
# the object json.loads produces. Independent schema and value drive both the
# type-mismatch and the structural-recursion paths.


def _json_schemas() -> st.SearchStrategy[object]:
    leaf = st.sampled_from([int, float, str, bool, type(None)])
    refined = st.one_of(
        st.integers(min_value=-5, max_value=5).map(lambda k: Annotated[int, at.Ge(k)]),
        st.integers(min_value=0, max_value=5).map(
            lambda k: Annotated[str, at.MinLen(k)]
        ),
    )
    return st.recursive(
        st.one_of(leaf, refined),
        lambda child: st.one_of(
            child.map(lambda t: GenericAlias(list, (t,))),  # list[T]
            child.map(lambda t: GenericAlias(dict, (str, t))),  # dict[str, T]
            st.tuples(child, child).map(lambda ab: [ab[0], ab[1], ...]),  # [A, B, ...]
            st.lists(leaf, min_size=2, max_size=3, unique=True).map(
                lambda ts: reduce(lambda a, b: a | b, ts)
            ),  # a union of scalars
            st.lists(child, min_size=1, max_size=2).map(
                lambda cs: {f"f{i}": c for i, c in enumerate(cs)}
            ),  # a closed record
            st.tuples(child, child).map(
                lambda ab: {str: ab[0], int: ab[1]}
            ),  # a heterogeneous map (over JSON only the str clause can match)
        ),
        max_leaves=4,
    )


def _json_values() -> st.SearchStrategy[object]:
    return st.recursive(
        st.one_of(
            st.none(),
            st.booleans(),
            st.integers(min_value=-8, max_value=8),
            st.floats(allow_nan=False, allow_infinity=False),
            st.text(max_size=3),
        ),
        lambda child: st.one_of(
            st.lists(child, max_size=4),
            st.dictionaries(st.text(max_size=3), child, max_size=3),
        ),
        max_leaves=6,
    )


# THEORY: metamorphic-testing
@given(spec=_json_schemas(), value=_json_values())
def test_json_walk_matches_the_object_walk(spec: object, value: object) -> None:
    schema = Validator(spec)
    doc = json.dumps(value)
    assert schema.is_valid_json(doc) == schema.is_valid(json.loads(doc))


# A key language with a recursive definition, read by two members of one
# schema: two clauses, an open record's clause beside the free one, and two
# mappings in a union. The walk keeps the second member's answer for the
# definition at the key, and each key of an object is its own value.
_KEY_WORDS = recursive(lambda k: union(Annotated[str, Regex("b+")], [k]))
_TWO_READERS = (
    Validator({_KEY_WORDS: int, complement(_KEY_WORDS): str}),
    Validator({_KEY_WORDS: int, complement(_KEY_WORDS): anything}),
    Validator(union({_KEY_WORDS: int}, {complement(_KEY_WORDS): str})),
)


# THEORY: metamorphic-testing
@given(
    entries=st.lists(
        st.tuples(
            st.sampled_from(["b", "bb", "0", "", "a"]), st.sampled_from([0, "x", None])
        ),
        min_size=2,
        max_size=3,
        unique_by=lambda entry: entry[0],
    ),
    reader=st.sampled_from(_TWO_READERS),
)
def test_each_key_of_a_document_is_read_as_its_own_value(
    entries: list[tuple[str, object]], reader: Validator
) -> None:
    for ordered in (entries, entries[::-1]):
        doc = json.dumps(dict(ordered))
        assert reader.is_valid_json(doc) == reader.is_valid(json.loads(doc)), doc


def test_fixed_and_variadic_sequences_reject_wrong_json_shapes() -> None:
    # A fixed-length list schema rejects a non-array JSON; a tuple (fixed or
    # variadic) never matches JSON, which has no tuples.
    assert Validator([int, str]).is_valid_json("{}") is False
    assert Validator([int, str]).is_valid_json("5") is False
    assert Validator(tuple[int, ...]).is_valid_json("[1, 2]") is False


def test_a_byte_order_mark_is_not_part_of_a_document() -> None:
    """A leading BOM makes the input malformed, on both readings and both types.

    RFC 8259 is explicit that a JSON text does not begin with one, and the
    parser holds to that. It is worth pinning because of who meets it: a
    document written by a Windows editor or exported by a spreadsheet carries
    one, the bytes look like JSON to a reader, and the failure names column 1
    rather than a byte nobody can see. A caller strips it, and the page says so.
    """
    document = '{"a": 1}'
    schema = Validator({"a": int})
    assert schema.is_valid_json(document)
    assert schema.is_valid_json(document.encode())

    for carrying in ("﻿" + document, ("﻿" + document).encode()):
        assert not schema.is_valid_json(carrying)
        with pytest.raises(ValidationError) as caught:
            schema.validate_json(carrying)
        assert caught.value.code == "json_invalid"
        assert "column 1" in str(caught.value.errors[0]["value"])

    # And stripping it is what a caller does, which then validates.
    assert schema.is_valid_json(("﻿" + document).lstrip("﻿"))


def test_the_code_says_which_depth_bound_a_document_reached() -> None:
    """Two bounds sit on a deep document, and they are ordered.

    The walk's is the tighter: a document nested past it is still a document,
    so the parser reads it and the walk reports `recursion_limit`. Past the
    parser's, there is no value to walk and the code is `json_invalid`.

    The order is what makes the codes mean different things. Reversed, every
    over-deep document would be a parse failure and a caller could not tell a
    document too deep for this library from one that is not JSON.
    """
    deep = recursive(lambda s: union(int, [s]))

    def code_at(levels: int) -> str:
        document = "[" * levels + "]" * levels
        with pytest.raises(ValidationError) as caught:
            deep.validate_json(document)
        return str(caught.value.code)

    # Inside the parser's reach and past the walk's: the walk answers.
    assert code_at(150) == "recursion_limit"
    # Past the parser's: there is no value, so the parser answers.
    assert code_at(2000) == "json_invalid"

    # And the boolean reading refuses either way, without saying which.
    assert not deep.is_valid_json("[" * 150 + "]" * 150)
    assert not deep.is_valid_json("[" * 2000 + "]" * 2000)


def test_the_digit_limit_counts_what_stands_before_the_point() -> None:
    """`docs/guides/json.md`: the limit is on the digits written, not on the value.

    Digits after the point are not counted, and `json.loads` reads the float the
    parser refuses, whose value is near 1.
    """
    anything_at_all = Validator(object)
    for digits, read in ((4300, True), (4301, False)):
        ones = "1" * digits
        near_one = f"{ones}e-{digits - 1}"
        assert 1.1 < json.loads(near_one) < 1.2
        for text in (near_one, ones, f"{ones}.5"):
            assert anything_at_all.is_valid_json(text) == read, (digits, text[-6:])
        assert anything_at_all.is_valid_json(f"0.{ones}")
