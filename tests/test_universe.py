"""A universe is a set: the algebra below the JSON values' top is Boolean again.

`docs/dev/theory.md` claims that a value model embedding in Python's takes a
set for its top and no parameter on the algebra. This holds that against real
documents: the complement inside the universe is a meet with its top, a value
outside the universe is outside every set below it, and the relations asked
inside it answer as the walk does.
"""

from __future__ import annotations

import datetime as dt
import json
import operator
import tomllib
from collections.abc import Callable
from decimal import Decimal
from typing import Annotated, Any, Literal

import annotated_types as at
import pytest
from hypothesis import given
from hypothesis import strategies as st

from valgebra import (
    ValidationError,
    Validator,
    anything,
    complement,
    intersection,
    nothing,
    recursive,
    union,
)

NUMBER = intersection(int | float, complement(bool))
JSON_VALUE: Validator[Any] = recursive(
    lambda value: union(
        None,
        bool,
        NUMBER,
        str,
        list[value],  # ty: ignore[invalid-type-form]
        dict[str, value],  # ty: ignore[invalid-type-form]
    )
)

#: What a document parses to.
documents = st.recursive(
    st.none()
    | st.booleans()
    | st.integers()
    | st.floats(allow_nan=False, allow_infinity=False)
    | st.text(alphabet=st.characters(exclude_categories=("Cs",))),
    lambda inner: (
        st.lists(inner, max_size=3)
        | st.dictionaries(
            st.text(alphabet=st.characters(exclude_categories=("Cs",))),
            inner,
            max_size=3,
        )
    ),
    max_leaves=6,
)
#: Values no document parses to, of every other kind.
strangers = st.sampled_from([b"x", (1, 2), {1, 2}, frozenset(), {1: 2}, object(), 1j])

#: Sets to read inside the universe, each a whole kind or part of one.
sets = st.sampled_from(
    [
        Validator(None),
        Validator(bool),
        Validator(int),
        Validator(float),
        NUMBER,
        Validator(str),
        Validator(list[Any]),
        Validator(list[int]),
        Validator(dict[str, Any]),
        Validator(dict[str, int]),
        Validator(bytes),
        Validator(tuple[int, ...]),
        anything,
        nothing,
    ]
)


def within(s: object) -> Validator[Any]:
    return intersection(JSON_VALUE, s)


def outside(s: object) -> Validator[Any]:
    return intersection(JSON_VALUE, complement(s))


# THEORY: a-universe-is-a-set
@given(documents, sets, sets)
def test_the_sets_below_a_universe_are_a_boolean_algebra(
    value: object, a: Validator[Any], b: Validator[Any]
) -> None:
    assert JSON_VALUE.is_valid(value), "the generator draws what a document parses to"
    # One of `a` and its complement holds a value of the universe, and never both.
    assert within(a).is_valid(value) != outside(a).is_valid(value)
    assert union(within(a), outside(a)).is_valid(value)
    assert not intersection(within(a), outside(a)).is_valid(value)
    # De Morgan, with the universe's complement.
    assert outside(union(a, b)).is_valid(value) == (
        outside(a).is_valid(value) and outside(b).is_valid(value)
    )
    assert outside(intersection(a, b)).is_valid(value) == (
        outside(a).is_valid(value) or outside(b).is_valid(value)
    )
    # A proof read inside the universe holds of the values it asks about.
    if within(a).is_subtype_of(b) and a.is_valid(value):
        assert b.is_valid(value)
    if intersection(within(a), complement(b)).is_empty() and a.is_valid(value):
        assert b.is_valid(value)


# THEORY: a-universe-is-a-set
@given(strangers, sets)
def test_a_value_outside_the_universe_is_outside_every_set_below_it(
    value: object, a: Validator[Any]
) -> None:
    assert not JSON_VALUE.is_valid(value)
    assert not within(a).is_valid(value)
    assert not outside(a).is_valid(value)


@given(documents)
def test_a_document_reads_as_the_value_it_parses_to(value: object) -> None:
    # The embedding the universe rests on: the two readers give one answer, so
    # the JSON path holds no value model of its own.
    text = json.dumps(value)
    assert JSON_VALUE.is_valid_json(text) == JSON_VALUE.is_valid(json.loads(text))


def test_kinds_a_document_cannot_hold_are_empty_inside_the_universe() -> None:
    assert within(bytes).is_empty()
    assert within(tuple[int, ...]).is_empty()
    assert within(set[int]).is_empty()
    assert not within(list[int]).is_empty()
    # `{}` is a dict with no key at all, so a mapping keyed by what no document
    # holds as a key keeps that one value.
    assert not within(dict[int, int]).is_empty()
    assert within(dict[int, int]).is_valid({})
    assert not within(dict[int, int]).is_valid({1: 1})


#: JSON Schema's integer: a number with no fractional part, however it is written.
INTEGER = intersection(union(int, Annotated[float, at.MultipleOf(1)]), complement(bool))


def _bounded(marker: at.BaseMetadata) -> Validator[Any]:
    """Return the JSON numbers a bound or a step admits, in both spellings."""
    return intersection(
        union(
            Annotated[int, marker],
            Annotated[float, marker],
        ),
        complement(bool),
    )


#: Whether a value is a member of a set, said in Python and by no validator.
_Member = Callable[[object], bool]


def _is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


#: Each marker, the name of its operand, and the question it asks of a value.
_QUESTIONS: list[tuple[type, str, Callable[[Any, Any], object]]] = [
    (at.Ge, "ge", operator.ge),
    (at.Gt, "gt", operator.gt),
    (at.Le, "le", operator.le),
    (at.Lt, "lt", operator.lt),
    (at.MultipleOf, "multiple_of", lambda value, step: value % step == 0),
]


def _holds(marker: at.BaseMetadata, value: object) -> bool:
    """Whether `value` satisfies one bound or step, as Python's operators read it.

    A bound and a step read the number an instance of a subclass holds, and none of
    the subclass's own operators.
    """
    if isinstance(value, float):
        value = float.__add__(value, 0.0)
    elif isinstance(value, int):
        value = int.__add__(value, 0)
    [(operand, asks)] = [
        (getattr(marker, name), asks)
        for kind, name, asks in _QUESTIONS
        if isinstance(marker, kind)
    ]
    try:
        return bool(asks(value, operand))
    except (TypeError, OverflowError):
        return False


def _numbers_under(marker: at.BaseMetadata) -> tuple[Validator[Any], _Member]:
    return _bounded(marker), lambda value: _is_number(value) and _holds(marker, value)


def _anything_under(marker: at.BaseMetadata) -> tuple[Validator[Any], _Member]:
    return Validator(Annotated[object, marker]), lambda value: _holds(marker, value)


def _either(
    a: tuple[Validator[Any], _Member], b: tuple[Validator[Any], _Member]
) -> tuple[Validator[Any], _Member]:
    return union(a[0], b[0]), lambda value: a[1](value) or b[1](value)


def _both(
    a: tuple[Validator[Any], _Member], b: tuple[Validator[Any], _Member]
) -> tuple[Validator[Any], _Member]:
    return intersection(a[0], b[0]), lambda value: a[1](value) and b[1](value)


def _neither(
    a: tuple[Validator[Any], _Member],
) -> tuple[Validator[Any], _Member]:
    return complement(a[0]), lambda value: not a[1](value)


#: The sets a JSON frontend writes over the numbers, each with its members: each admits
#: both spellings.
_NUMBER_SETS: list[tuple[Validator[Any], _Member]] = [
    (NUMBER, _is_number),
    (INTEGER, lambda value: _is_number(value) and _holds(at.MultipleOf(1), value)),
    _numbers_under(at.Ge(3)),
    _numbers_under(at.Lt(3)),
    _numbers_under(at.MultipleOf(3)),
    (
        union(Literal[3], Literal[3.0]),  # ty: ignore[invalid-type-form]
        lambda value: type(value) in {int, float} and value == 3,
    ),
    _both((NUMBER, _is_number), _neither(_numbers_under(at.MultipleOf(3)))),
]

_orders = st.sampled_from([at.Ge, at.Gt, at.Le, at.Lt])
_operands = st.sampled_from([-3, 0, 3, 2.5, 2**53, 1e300])

#: The sets a JSON frontend can build, each with its members: a leaf of both spellings,
#: or any connective.
_numbers_and_members = st.recursive(
    st.one_of(
        st.sampled_from(_NUMBER_SETS),
        st.builds(lambda order, n: _numbers_under(order(n)), _orders, _operands),
        # A bound over the top, which holds a number of either spelling.
        st.builds(lambda order, n: _anything_under(order(n)), _orders, _operands),
        st.builds(
            lambda step: _numbers_under(at.MultipleOf(step)),
            st.sampled_from([1, 2, 3, 1024, 0.5]),
        ),
    ),
    lambda inner: st.one_of(
        st.builds(_either, inner, inner),
        st.builds(_both, inner, inner),
        st.builds(_neither, inner),
    ),
    max_leaves=6,
)
_number_sets = _numbers_and_members.map(lambda written: written[0])

#: The floats an `int` compares equal to: every float at or past `2**53` is one, so
#: the integers a float reaches are drawn too, and `-0.0` is the class of `0`.
_whole_floats = st.one_of(
    st.just(-0.0),
    st.integers(min_value=-(2**53), max_value=2**53).map(float),
    st.floats(min_value=2.0**53, allow_infinity=False),
    st.floats(max_value=-(2.0**53), allow_infinity=False),
)


# THEORY: a-universe-is-a-set
# THEORY: a-quotient-universe-builds-saturated-sets
@given(_whole_floats, _number_sets)
def test_a_number_written_two_ways_is_admitted_alike(
    number: float, written: Validator[Any]
) -> None:
    # `1` and `1.0` are two Python values and one JSON number, and no set a frontend
    # builds tells them apart: that is what reading JSON's numbers in Python's asks.
    spelled = int(number)
    assert spelled == number
    assert written.is_valid(spelled) == written.is_valid(number)


# THEORY: a-quotient-universe-builds-saturated-sets
def test_a_leaf_of_one_spelling_tells_the_spellings_apart() -> None:
    # The algebra does not enforce the quotient: each of these is a set of Python
    # values, so it is the frontend that owes both spellings, and a relation over
    # one of these is about Python's values rather than about JSON's.
    both = union(Literal[1], Literal[1.0])  # ty: ignore[invalid-type-form]
    for one_spelling, spelled in (
        (Literal[1], 1.0),
        (Annotated[int, at.Ge(0)], 1.0),
        (Annotated[float, at.Ge(0)], 1),
    ):
        narrow = Validator(one_spelling)
        assert not narrow.is_valid(spelled)
    assert Validator(Literal[1]).relation_to(both) == "subset"
    assert both.relation_to(Literal[1]) == "not_subset"


class _Int(int):
    pass


class _Float(float):
    def __ge__(self, other: object) -> bool:
        return True


#: Values a list of numbers holds: the edges of a machine word and of the floats,
#: a `bool`, a subclass of each number, and values of no number.
_numbers = st.one_of(
    st.integers(),
    st.sampled_from([2**63 - 1, 2**63, -(2**63), -(2**63) - 1, 2**200, True, False]),
    st.floats(),
    st.builds(_Int, st.integers(-5, 5)),
    st.builds(_Float, st.floats(-5, 5)),
    st.sampled_from([None, "3", b"3", (3,), [3]]),
)


@given(_numbers_and_members, _numbers)
def test_a_number_set_holds_its_values_wherever_it_stands(
    drawn: tuple[Validator[Any], _Member], value: object
) -> None:
    """A number set holds what its bounds, its steps and its connectives say, anywhere.

    A set built from the numbers' kinds, bounds and steps decides a value of an exact
    builtin type by its type and its number, as the whole schema, in a field, at a
    position, among branches and in a container alike. What it holds is computed here
    from its parts by Python's own operators.
    """
    written, holds = drawn
    held = holds(value)
    for schema, around in (
        (written, value),
        (Validator({"a": written, "b?": written}), {"a": value, "b": value}),
        (Validator([str, written]), ["x", value]),
        (union(written, frozenset[int]), value),
        (Validator({str: written}), {"a": value, "b": value}),
        (Validator([written]), [value, value]),
    ):
        assert schema.is_valid(around) == held
        if held:
            schema.validate(around)
        else:
            with pytest.raises(ValidationError):
                schema.validate(around)


@given(_numbers_and_members, st.lists(_numbers, max_size=6))
def test_a_list_of_numbers_holds_what_its_numbers_set_holds(
    drawn: tuple[Validator[Any], _Member], values: list[object]
) -> None:
    written, holds = drawn
    held = all(holds(value) for value in values)
    assert Validator([written]).is_valid(values) == held
    assert (values in Validator([written])) == held


@given(_numbers_and_members, st.lists(_numbers | documents | strangers, max_size=6))
def test_a_list_of_numbers_met_with_the_universe_holds_what_both_hold(
    drawn: tuple[Validator[Any], _Member], values: list[object]
) -> None:
    """A list of a number set met with the JSON values holds what the two hold.

    The JSON values are a tree of scalars: a scalar is decided by its type and
    its number, the set's and the tree's together, and a list or a dict the tree
    reads on is walked. The set's members are computed from its parts, and the
    universe's by the universe alone.
    """
    written, holds = drawn
    met = intersection(written, JSON_VALUE)
    held = [holds(value) and JSON_VALUE.is_valid(value) for value in values]
    assert Validator([met]).is_valid(values) == all(held)
    assert Validator([complement(met)]).is_valid(values) == (not any(held))


@given(
    _number_sets,
    st.lists(
        st.integers()
        | st.floats(allow_nan=False, allow_infinity=False)
        | st.booleans(),
        max_size=6,
    ),
)
def test_a_document_of_numbers_reads_as_the_list_it_parses_to(
    written: Validator[Any], values: list[object]
) -> None:
    # A parsed array is read by each item's tag and number, as a list of the
    # values `json.loads` builds is read by their types and numbers.
    text = json.dumps(values)
    listed = Validator([written])
    assert listed.is_valid_json(text) == listed.is_valid(json.loads(text))


#: A list of integers from 1 or `None`, so a `bool`, read as its number, and an
#: integer past a machine word, which a tag leaves to the walk, are read on
#: either side of the bound.
_FROM_ONE = Validator([union(Annotated[int, at.Ge(1)], None)])


def test_a_document_reads_as_its_parse_where_a_tag_is_not_the_answer() -> None:
    for text in (
        "[true, false, null, 1, 0]",
        "[1e400, -1e400, 1.5, 2.0]",
        "[100000000000000000000000]",
        "[-9223372036854775809]",
        "[9223372036854775807, -9223372036854775808]",
    ):
        for listed in (_FROM_ONE, Validator([INTEGER]), Validator([NUMBER])):
            assert listed.is_valid_json(text) == listed.is_valid(json.loads(text)), text


def test_a_boolean_is_no_spelling_of_a_number() -> None:
    for written in (NUMBER, INTEGER, _bounded(at.Ge(0))):
        assert not written.is_valid(True)
        assert written.is_valid(1)
    assert not union(Literal[1], Literal[1.0]).is_valid(True)  # ty: ignore[invalid-type-form]


def test_a_bound_written_with_an_exponent_is_the_number_written() -> None:
    written = json.loads('{"maximum": 1e23}', parse_float=Decimal)["maximum"]
    exact = Validator(Annotated[int | float, at.Le(int(written))])
    assert exact.is_valid(10**23)
    assert not exact.is_valid(10**23 + 1)
    assert exact.is_valid(1e23)
    # The double `1e23` is below the integer, so reading it as one refuses it.
    assert not Validator(Annotated[int | float, at.Le(1e23)]).is_valid(10**23)


def test_a_lone_surrogate_is_a_value_no_document_spells() -> None:
    # The object path holds what `json.loads` builds, and the parser holds to the
    # grammar, so the universe's strings are read by the path that holds them.
    text = r'"\ud800"'
    assert JSON_VALUE.is_valid(json.loads(text))
    assert not JSON_VALUE.is_valid_json(text)


def test_one_element_is_a_complement_and_a_count_is_a_predicate() -> None:
    some_int = intersection(list, complement(list[complement(int)]))  # ty: ignore[invalid-type-form]
    assert some_int.is_valid([1, "a"])
    assert not some_int.is_valid(["a"])
    assert not some_int.is_valid([])
    assert (
        Validator(Annotated[list[int], at.MinLen(1)]).relation_to(some_int) == "subset"
    )
    assert Validator(list[int]).relation_to(some_int) == "not_subset"

    twice = Validator(
        Annotated[
            list[Any],
            at.Predicate(lambda items: sum(isinstance(i, int) for i in items) >= 2),
        ]
    )
    assert twice.is_valid([1, 2])
    assert not twice.is_valid([1, "a"])
    # The count is opaque: exact on membership, and every relation declines.
    assert twice.relation_to(some_int) == "undecided"


def test_distinct_elements_name_an_equality_and_are_a_predicate() -> None:
    numbers, number_and_boolean = [1, 1.0], [1, True]
    # Python's `==` repeats an item in both, a literal's equality in neither.
    assert len(set(numbers)) == len(set(number_and_boolean)) == 1
    assert not Validator(Literal[1]).is_valid(1.0)
    assert not Validator(Literal[1]).is_valid(True)

    # JSON's repeats one in the first alone, and a predicate states it.
    def json_key(item: object) -> tuple[str, object]:
        if isinstance(item, bool):
            return ("boolean", item)
        return ("number", item) if isinstance(item, int | float) else ("other", item)

    distinct = Validator(
        Annotated[
            list[Any],
            at.Predicate(lambda items: len({json_key(i) for i in items}) == len(items)),
        ]
    )
    assert not distinct.is_valid(numbers)
    assert distinct.is_valid(number_and_boolean)
    # Exact on membership, and every relation through it declines.
    assert Validator(list[int]).relation_to(distinct) == "undecided"


#: What `tomllib` returns: no `None`, an `int` and a `float` two kinds apart, and the
#: dates and times as values.
TOML_VALUE: Validator[Any] = recursive(
    lambda value: union(
        bool,
        intersection(int, complement(bool)),
        float,
        str,
        dt.datetime,
        dt.date,
        dt.time,
        list[value],  # ty: ignore[invalid-type-form]
        dict[str, value],  # ty: ignore[invalid-type-form]
    )
)

#: JSON Schema's `integer`, read in each universe: the keyword is one, and the sets are
#: two, because each format says what a number is.
TOML_INTEGER = intersection(int, complement(bool))

_toml_values = st.recursive(
    st.booleans()
    | st.integers(min_value=-(2**63), max_value=2**63 - 1)
    | st.floats(allow_nan=False)
    | st.text(alphabet=st.characters(exclude_categories=("Cs",)))
    | st.dates()
    | st.datetimes()
    | st.times(),
    lambda inner: (
        st.lists(inner, max_size=3)
        | st.dictionaries(
            st.text(alphabet=st.characters(exclude_categories=("Cs",))),
            inner,
            max_size=3,
        )
    ),
    max_leaves=6,
)


# THEORY: a-universe-is-a-set
@given(_toml_values, sets, sets)
def test_the_laws_hold_below_a_second_universe(
    value: object, a: Validator[Any], b: Validator[Any]
) -> None:
    within_it = intersection(TOML_VALUE, a)
    outside_it = intersection(TOML_VALUE, complement(a))
    assert TOML_VALUE.is_valid(value), "the generator draws what `tomllib` returns"
    assert within_it.is_valid(value) != outside_it.is_valid(value)
    both = intersection(TOML_VALUE, complement(union(a, b)))
    assert both.is_valid(value) == (
        outside_it.is_valid(value) and not b.is_valid(value)
    )


# THEORY: a-universe-is-a-set
def test_one_keyword_denotes_a_set_per_universe() -> None:
    # `1.0` is an integer in JSON's number model and a float in TOML's, so one schema
    # takes two sets, and the frontend and the universe are apart by construction.
    from_json = json.loads('{"a": 1.0}')["a"]
    from_toml = tomllib.loads("a = 1.0")["a"]
    assert from_json == from_toml
    assert INTEGER.is_valid(from_json)
    assert not TOML_INTEGER.is_valid(from_toml)
    assert TOML_INTEGER.relation_to(INTEGER) == "subset"
    assert INTEGER.relation_to(TOML_INTEGER) == "not_subset"
    # The two tops part on what each format holds, and the algebra reads both.
    assert JSON_VALUE.is_valid(None)
    assert not TOML_VALUE.is_valid(None)
    assert not JSON_VALUE.is_valid(dt.date(2020, 1, 2))
    assert TOML_VALUE.is_valid(dt.date(2020, 1, 2))
    assert intersection(TOML_VALUE, type(None)).is_empty()
    assert intersection(JSON_VALUE, dt.date).is_empty()


def _json_integers(low: int, high: int) -> object:
    bounds = (at.Ge(low), at.Le(high))
    return intersection(
        union(Annotated[int, *bounds], Annotated[float, at.MultipleOf(1), *bounds]),
        complement(bool),
    )


def test_a_cell_of_a_checker_reads_every_range_taken_out_of_it() -> None:
    # A model checker's cell over JSON integers: one range with others taken out of
    # it, which is what the lowering's ceiling is sized from. The widest it reads
    # holds the one integer left, and nothing at all with that integer gone. Past
    # it the rules decide: below `nothing`, where a meet holding complements is
    # lowered under the ceiling a complement, the integer left is found, and below
    # that integer alone, the complements read against each other, the cell is
    # proved inside it.
    def cell(width: int, top: int) -> Validator[object]:
        taken = [complement(_json_integers(i * 2, i * 2 + 1)) for i in range(width)]
        return Validator(intersection(_json_integers(0, top), *taken))

    left = cell(112, 224)
    assert left.relation_to(nothing) == "not_subset"
    assert left.is_valid(224)
    assert left.is_valid(224.0)
    assert not left.is_valid(223)
    assert not left.is_valid(True)
    assert left.relation_to(_json_integers(224, 224)) == "subset"
    assert cell(112, 223).relation_to(nothing) == "subset"
    assert cell(120, 240).relation_to(_json_integers(240, 240)) == "subset"
    assert cell(120, 240).relation_to(nothing) == "not_subset"


def test_a_document_of_each_universe_is_a_value_of_its_top() -> None:
    document = tomllib.loads(
        """
        a = 1
        b = 1.0
        c = 2020-01-02
        d = 2020-01-02T03:04:05
        e = 03:04:05
        f = [1, "x"]
        [g]
        h = true
        """
    )
    assert TOML_VALUE.is_valid(document)
    assert not JSON_VALUE.is_valid(document), "a date is no JSON value"
    assert not TOML_VALUE.is_valid({"a": None}), "and a TOML document holds no null"


def test_a_date_is_ordered_below_its_universe() -> None:
    later = Validator(Annotated[dt.date, at.Ge(dt.date(2021, 1, 1))])
    earlier = Validator(Annotated[dt.date, at.Ge(dt.date(2020, 1, 1))])
    assert later.relation_to(earlier) == "subset"
    assert later.is_valid(dt.date(2021, 1, 2))
    assert not later.is_valid(dt.date(2020, 6, 1))
    assert Validator(dt.datetime).relation_to(dt.date) == "subset"
    assert intersection(dt.date, dt.time).is_empty()
