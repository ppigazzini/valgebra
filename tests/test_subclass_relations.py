"""A relation is asked of the instances of a container's subclasses too.

`tuple[None]` holds every `tuple` of one `None`, an instance of a `NamedTuple` among
them, and a field `a` holds the entry a `str` subclass equal to `"a"` names. A decider
that reads a shape by the values it builds builds none of these, so each pair here is
asked beside values that are.
"""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from typing import Annotated, Any, Literal, NamedTuple

import annotated_types as at
import pytest
from hypothesis import given
from hypothesis import strategies as st

from valgebra import (
    Regex,
    Validator,
    complement,
    instance_of,
    intersection,
    recursive,
    union,
)


class Refusal(NamedTuple):
    """A `tuple` a program names, of two fields."""

    status: str
    reason: object


class Path(tuple[Any, ...]):
    """A `tuple` a program names, of any length."""

    __slots__ = ()


class Row(list[Any]):
    """A `list` a program names."""


class Bag(set[Any]):
    """A `set` a program names."""


class Name(str):
    """A key equal to the text it holds, and of another type."""

    __slots__ = ()


def _one(item: object) -> Validator[Any]:
    """Return the lists of exactly one `item`."""
    return intersection([item], Annotated[list[Any], at.Len(1, 1)])


#: A shape, a schema that leaves out some of its values, and one of those.
OUTSIDE: dict[str, tuple[object, object, object]] = {
    "a named tuple": (
        tuple[Literal["refused"], None],
        complement(instance_of(Refusal)),
        Refusal("refused", None),
    ),
    "an ordered dict": (
        {"status": Literal["ok"]},
        complement(instance_of(OrderedDict)),
        OrderedDict(status="ok"),
    ),
    "an empty dict": ({}, complement(instance_of(defaultdict)), defaultdict(int)),
    "a list of one": (_one(None), complement(instance_of(Row)), Row([None])),
    "a part of a tuple": (
        tuple[tuple[None]],
        tuple[complement(instance_of(Path))],  # ty: ignore[invalid-type-form]
        (Path([None]),),
    ),
    "a class a definition names": (
        tuple[()],
        recursive(lambda t: union([t], complement(instance_of(Path)))),
        Path(),
    ),
    "a key of a clause": (
        {"status": Literal["ok", "error"]},
        {Literal["status"]: str, Annotated[str, Regex("x_.*")]: int},
        {Name("status"): "ok"},
    ),
    "a key of a clause beside the empty dict": (
        {"a?": None},
        union(dict[Literal["a"], None], {}),
        {Name("a"): None},
    ),
}


# THEORY: semantic-subtyping
@pytest.mark.parametrize("case", OUTSIDE)
def test_no_shape_is_proved_below_a_set_that_leaves_a_subclass_out(case: str) -> None:
    """The value is in the shape and outside the other, so the pair is refuted.

    The meet that holds the value is asked beside it, so the two readings of one
    question agree. A union of a clause and the empty dict is a pair no decider reads.
    """
    shape, other, value = OUTSIDE[case]
    assert Validator(shape).is_valid(value)
    assert not Validator(other).is_valid(value)
    open_pair = case == "a key of a clause beside the empty dict"
    answer = "undecided" if open_pair else "not_subset"
    assert Validator(shape).relation_to(other) == answer
    assert not Validator(shape).is_subtype_of(other)
    beside = intersection(shape, complement(other))
    assert beside.is_valid(value)
    assert not beside.is_empty()


@pytest.mark.parametrize(
    ("shape", "other"),
    [
        (tuple[Literal["a"], None], complement(Annotated[object, at.Ge(0)])),
        (tuple[Literal["a"], None], union(tuple[str, Any], list)),
        ({"a": Literal[1, 3]}, {"a": Annotated[int, at.Lt(5)], str: Any}),
        ({"a": Literal[1, 3]}, {"a": Literal[1, 2, 3], complement(str): None}),
        (Literal["a", "b"], union(instance_of(Path), Annotated[str, Regex("[a-c]")])),
    ],
    ids=["a bound", "a part", "a field", "a table of constants", "no container"],
)
def test_a_shape_is_proved_where_nothing_reads_the_type(
    shape: object, other: object
) -> None:
    """A bound, a length and a constant under a field read what the value holds."""
    assert Validator(shape).relation_to(other) == "subset"


#: A shape beside values of it, each container among them built as itself and as an
#: instance of a subclass.
Shape = tuple[object, list[Any]]

_CONSTANTS: list[Shape] = [
    (None, [None]),
    (Literal["a"], ["a"]),
    (Literal[0, 1], [0, 1]),
]


def _shaped(parts: st.SearchStrategy[Shape]) -> st.SearchStrategy[Shape]:
    """Draw a shape of one container over `parts`."""

    def tuples(items: list[Shape]) -> Shape:
        rows = [[values[0] for _, values in items], [values[-1] for _, values in items]]
        built = [kind(row) for row in rows for kind in (tuple, Path)]
        return tuple[tuple(schema for schema, _ in items)], built  # ty: ignore[invalid-type-form]

    def lists(item: Shape) -> Shape:
        schema, values = item
        return _one(schema), [
            kind([one]) for one in values[-2:] for kind in (list, Row)
        ]

    def records(item: Shape) -> Shape:
        schema, values = item
        built: list[Any] = [
            made
            for one in values[-2:]
            for made in ({"a": one}, OrderedDict(a=one), {Name("a"): one})
        ]
        return {"a": schema}, built

    def sets(item: Shape) -> Shape:
        schema, _ = item
        return set[schema], [set(), Bag()]  # ty: ignore[invalid-type-form]

    return st.one_of(
        st.lists(parts, max_size=2).map(tuples),
        parts.map(lists),
        parts.map(records),
        parts.map(sets),
    )


SHAPES = _shaped(
    st.one_of(st.sampled_from(_CONSTANTS), _shaped(st.sampled_from(_CONSTANTS)))
)

_CLASSES = [instance_of(kind) for kind in (Path, Row, Bag, OrderedDict)]

_KEYS = [
    str,
    Literal["a"],
    complement(Literal["a"]),
    Annotated[str, Regex("a|b")],
    union(Literal["a"], int),
]


def _composed(parts: st.SearchStrategy[Any]) -> st.SearchStrategy[Any]:
    """Draw a schema of one node over `parts`."""
    return st.one_of(
        parts.map(complement),
        st.tuples(parts, parts).map(lambda pair: union(*pair)),
        st.tuples(parts, parts).map(lambda pair: intersection(*pair)),
        parts.map(lambda part: tuple[part]),
        parts.map(lambda part: tuple[part, ...]),
        parts.map(lambda part: [part]),
        parts.map(lambda part: {"a": part}),
        parts.map(lambda part: recursive(lambda t: union([t], part))),
        st.tuples(st.sampled_from(_KEYS), parts).map(lambda pair: dict([pair])),
    )


OTHERS = st.recursive(
    st.one_of(
        st.sampled_from(_CLASSES),
        st.sampled_from([Any, None, str, int, list, tuple, dict, set, Literal["a"]]),
    ),
    _composed,
    max_leaves=4,
)


# THEORY: semantic-subtyping
@given(shape=SHAPES, other=OTHERS)
def test_a_proof_holds_of_every_instance_of_a_subclass(
    shape: Shape, other: object
) -> None:
    """A `subset` holds of the values built of a subclass as of the ones built plain."""
    schema, values = shape
    subject, supertype = Validator(schema), Validator(other)
    outside = [value for value in values if not supertype.is_valid(value)]
    assert all(subject.is_valid(value) for value in values)
    if outside:
        assert subject.relation_to(supertype) != "subset", outside
        assert not intersection(subject, complement(supertype)).is_empty(), outside
