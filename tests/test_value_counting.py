"""How many values an element denotes, and what a set of them can hold.

A set holds each member once, so `Annotated[set[T], MinLen(n)]` asks `T` for `n`
values that differ. Answering it means counting the values a schema denotes, and
the count is read in one direction each: an upper bound proves the refinement
empty, a lower bound proves it inhabited, and a schema this cannot count proves
neither.

A `Literal` looks like the easy row and is the one to get wrong. `Literal[c]`
denotes `{x | type(x) is type(c) and x == c}`, which is one value only where
`c`'s type's equality is the one the oracle trusts -- a builtin scalar, whose
equality is Python's, or a type comparing by identity. A constant whose `__eq__`
answers `True` for everything denotes *more* than one value, and a constant that
does not equal itself denotes none:

* counting the first as one proves `Annotated[set[Literal[c]], MinLen(2)]`
  empty, and a two-member set of that type validates against it;
* counting the second as one proves such a set *inhabited*, and reporting
  `"not_subset"` against an unrelated kind asserts a value that does not exist.

Both are answers no value supports, in the two directions the contract separates.
The rows below carry the value that settles each, and the rows beside them are
the constants the oracle does trust, where the count is exact and the relation is
decided.

Past the constants there is no end to count to. A class derives from every kind but
`None` and `bool`, and one whose `==` is identity makes values that hold what the
builtin's holds and equal themselves alone, so an element read by its storage that
holds one value of such a kind holds as many members as a length asks for.
"""

from __future__ import annotations

import math
from enum import Enum
from typing import Annotated, Any, Literal

import annotated_types as at
import pytest
from hypothesis import given
from hypothesis import strategies as st

from valgebra import (
    Regex,
    Validator,
    complement,
    intersection,
    nothing,
    recursive,
    union,
)


class Color(Enum):
    """An ordinary enumeration: its members compare by identity."""

    RED = 1
    GREEN = 2


class AlwaysEqual(Enum):
    """An enumeration whose members equal everything.

    `Literal[AlwaysEqual.A]` denotes both members, so a set of two of them is a
    set of two values of that schema.
    """

    A = 1
    B = 2

    def __eq__(self, other: object) -> bool:
        return True

    def __hash__(self) -> int:
        return id(self)


class Unhashable(Enum):  # noqa: PLW1641
    """An enumeration a set cannot hold: defining `__eq__` clears `__hash__`.

    The missing `__hash__` is the point: Python clears it for a class defining
    `__eq__`, so no set carries a member of this type and the schema below
    denotes none.
    """

    A = 1

    def __eq__(self, other: object) -> bool:
        return other is self


def test_a_constant_whose_equality_is_not_pythons_is_not_counted_as_one() -> None:
    """A literal denoting two values does not empty a set that asks for two."""
    schema = Annotated[set[Literal[AlwaysEqual.A]], at.MinLen(2)]
    both = {AlwaysEqual.A, AlwaysEqual.B}
    # The walk is the authority, and it admits the value.
    assert Validator(schema).is_valid(both) is True
    # So the schema is not empty, and nothing may prove it so.
    assert Validator(schema).is_empty() is False


def test_a_constant_that_does_not_equal_itself_is_not_counted_as_one() -> None:
    """`Literal[nan]` denotes no value, so a set of one of them holds none."""
    schema = Annotated[set[Literal[math.nan]], at.MinLen(1)]  # ty: ignore[invalid-type-form]
    assert Validator(schema).is_valid({math.nan}) is False
    assert Validator(schema).is_valid(set()) is False
    # A refutation claims a value of the subject outside the other schema, and
    # this subject has none, so the relation is not refuted.
    assert Validator(schema).relation_to(int) != "not_subset"


def test_a_constant_a_set_cannot_hold_is_not_counted_as_one() -> None:
    """A member with no hash is a member no set carries."""
    schema = Annotated[set[Literal[Unhashable.A]], at.MinLen(1)]
    assert Unhashable.__hash__ is None
    assert Validator(schema).relation_to(int) != "not_subset"


def test_a_constant_the_oracle_trusts_is_counted_exactly() -> None:
    """The rows the count is for, so a decline does not swallow them.

    `None` and an ordinary enumeration member are each one value, and a set
    asking for two of them holds none.
    """
    assert Validator(Annotated[set[None], at.MinLen(2)]).is_empty() is True
    assert Validator(Annotated[set[None], at.MinLen(1)]).is_empty() is False
    one_color = Annotated[set[Literal[Color.RED]], at.MinLen(2)]
    assert Validator(one_color).is_empty() is True
    two_colors = Annotated[set[Literal[Color.RED, Color.GREEN]], at.MinLen(2)]
    assert Validator(two_colors).is_empty() is False
    assert Validator(two_colors).is_valid({Color.RED, Color.GREEN}) is True


def test_the_two_booleans_bound_a_set_of_them() -> None:
    """`bool` denotes two values, and a set asking for three holds none."""
    assert Validator(Annotated[set[bool], at.MinLen(3)]).is_empty() is True
    assert Validator(Annotated[set[bool], at.MinLen(2)]).is_empty() is False
    assert Validator(Annotated[set[bool], at.MinLen(2)]).is_valid({True, False}) is True


def test_a_bound_of_zero_is_met_by_the_empty_set() -> None:
    """Whatever the element denotes, the empty set has that many members."""
    assert Validator(Annotated[set[None], at.MaxLen(3)]).is_empty() is False
    empty_element = Annotated[set[Literal[math.nan]], at.MaxLen(3)]  # ty: ignore[invalid-type-form]
    assert Validator(empty_element).is_valid(set()) is True
    assert Validator(empty_element).is_empty() is False


def test_a_sequence_repeats_one_element_where_a_set_does_not() -> None:
    """The distinction the count exists for, held from the other side."""
    # A list takes any length by repeating one element.
    assert Validator(Annotated[list[None], at.MinLen(5)]).is_empty() is False
    assert Validator(Annotated[list[None], at.MinLen(5)]).is_valid([None] * 5) is True
    # A set of the same element cannot.
    assert Validator(Annotated[set[None], at.MinLen(5)]).is_empty() is True


def test_a_wide_set_of_literals_is_counted_in_one_pass() -> None:
    """Four thousand literals are counted apart once, not each against the rest.

    Asked a pair at a time, a set over four thousand constants put eight
    million equality questions to the interpreter before its length bound was
    read; counted in one pass, the answer comes at once, and it is the same:
    the set holding every constant is longer than the bound one below it, and a
    set of that many is a value.
    """
    many = Literal[tuple(range(4000))]  # ty: ignore[invalid-type-form]
    assert (
        Validator(set[many]).relation_to(Annotated[set, at.MaxLen(3999)])
        == "not_subset"
    )
    assert (
        Validator(Annotated[set[many], at.MinLen(4000)]).relation_to(nothing)
        == "not_subset"
    )
    assert Validator(set[many]).relation_to(Annotated[set, at.MaxLen(4000)]) == "subset"


def _copy(value: object) -> object:
    """Return a value holding what `value` does that equals itself alone."""
    kind: Any = type(value)
    identity = {"__eq__": object.__eq__, "__hash__": object.__hash__}
    return type("Copy", (kind,), identity)(value)


# THEORY: a-set-is-a-powerset
@pytest.mark.parametrize(
    ("element", "value"),
    [
        (tuple[int, int], (0, 0)),
        (list[int], [0]),
        (frozenset[int], frozenset({0})),
        (dict[str, int], {"a": 0}),
        ({"a": int}, {"a": 0}),
        (Annotated[int, at.Ge(1), at.Le(1)], 1),
        (Annotated[str, Regex("a")], "a"),
        (intersection(int, complement(Literal[1])), 0),
        (recursive(lambda t: union(None, tuple[t])), (None,)),  # ty: ignore[invalid-type-form]
        (intersection(recursive(lambda t: union(str, [t])), complement(str)), ["a"]),
    ],
    # Named, not printed: an id is read while the tests are collected, where a
    # `repr` that never returns hangs the suite before its first test.
    ids=[
        "tuple",
        "list",
        "frozenset",
        "mapping",
        "record",
        "one number",
        "one text",
        "a meet",
        "a recursive tuple",
        "a recursive meet",
    ],
)
def test_a_set_of_any_length_is_found_on_one_value(
    element: object, value: object
) -> None:
    """A value a class derives from has unequal copies, and a set holds them all."""
    for least in (1, 2, 5):
        members = Annotated[set[element], at.MinLen(least)]  # ty: ignore[invalid-type-form]
        copies = {_copy(value) for _ in range(least)}
        assert Validator(members).is_valid(copies) is True
        assert Validator(members).relation_to(nothing) == "not_subset"
    keys = Annotated[dict[tuple[element], int], at.MinLen(2)]  # ty: ignore[invalid-type-form]
    assert Validator(keys).is_valid({(_copy(value),): 0 for _ in range(2)}) is True
    assert Validator(keys).relation_to(nothing) == "not_subset"


def test_what_has_no_copy_is_counted() -> None:
    """`None`, the booleans and the literals, one of each kind beside the others."""
    for element, most in [
        (union(None, bool), 3),
        (Literal["a", "b"] | None, 3),
        (Literal["a", b"a", 1], 3),
        (union(Literal["a", 2], bool), 4),
        (Literal[Color.RED, Color.GREEN, 1], 3),
        (union(None, tuple[nothing]), 1),  # ty: ignore[invalid-type-form]
        (intersection(bool, complement(list[int])), 2),
    ]:

        def at_least(least: int, element: object = element) -> Validator[Any]:
            return Validator(Annotated[set[element], at.MinLen(least)])  # ty: ignore[invalid-type-form]

        assert at_least(most + 1).is_empty() is True
        assert at_least(most).relation_to(nothing) == "not_subset"
    # `1 == True`, and a set keeps one of the two.
    for literals, held in [(Literal[1, True], 1), (Literal[0, 1, True], 2)]:

        def as_long(least: int, literals: object = literals) -> Validator[Any]:
            return Validator(Annotated[set[literals], at.MinLen(least)])  # ty: ignore[invalid-type-form]

        assert as_long(held).relation_to(nothing) == "not_subset"
        assert as_long(held + 1).relation_to(nothing) == "undecided"


_VALUES: list[Any] = [
    *(None, True, False, 0.5, 1.0, "", "a", "b", "ab", b"", b"a"),
    *range(-1, 4),
    *map(_copy, (0.5, "", "a", "b", "ab", 0, 1, 2, 3)),
]
#: A value of every schema drawn below that holds one, beside others it leaves out.
_POOL: list[Any] = [
    *_VALUES,
    *((value,) for value in _VALUES),
    *([value] for value in _VALUES),
    *((), [], {}, {"a": 0}, {0}, frozenset({0})),
]

_SCALARS: list[Any] = [
    None,
    bool,
    int,
    str,
    float,
    nothing,
    Literal[1],
    Literal["a", "b"],
    Literal[True, 0],
    Annotated[int, at.Ge(1), at.Le(2)],
    Annotated[str, Regex("a|b")],
    Annotated[int, at.Predicate(lambda value: value > 1)],
]
_PARTS: list[Any] = [
    *_SCALARS,
    *(Validator([part]) for part in _SCALARS),
    *(Validator(tuple[part]) for part in _SCALARS),
]


def _combined(parts: st.SearchStrategy[Any]) -> st.SearchStrategy[Any]:
    pairs = st.tuples(parts, parts)
    return st.one_of(
        parts.map(complement),
        pairs.map(lambda pair: union(*pair)),
        pairs.map(lambda pair: intersection(*pair)),
    )


# THEORY: a-set-is-a-powerset
@given(
    element=st.recursive(st.sampled_from(_PARTS), _combined, max_leaves=4),
    least=st.integers(1, 5),
)
def test_a_length_of_a_set_is_answered_as_its_members_are(
    element: Any, least: int
) -> None:
    """A set proved to exist is built, and none is built that is proved not to."""
    schema = Validator(element)
    members = Validator(Annotated[set[schema], at.MinLen(least)])  # ty: ignore[invalid-type-form]
    apart: set[Any] = set()
    for value in filter(schema.is_valid, _POOL):
        if value is None or isinstance(value, bool):
            apart.add(value)
            continue
        if value.__hash__ is not None:
            apart.add(value)
        copies = [_copy(value) for _ in range(least)]
        apart |= {copy for copy in copies if schema.is_valid(copy)}
    answer = members.relation_to(nothing)
    if len(apart) >= least:
        assert members.is_valid(apart)
        assert answer != "subset"
    else:
        assert answer != "not_subset"
