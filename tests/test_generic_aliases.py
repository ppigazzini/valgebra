"""A generic type alias applied to its arguments is its body with them in place.

PEP 695 writes `type Pair[T] = tuple[T, T]`, and the typing spec reads
`Pair[int]` as `tuple[int, int]`. The runtime keeps everything that reading
needs -- the alias, its parameters, its body -- and checks none of it: it
builds `Pair[int, str]` without complaint. So the frontend substitutes the
arguments itself, counts them, fills a missing one from its default, and ties
a recursive alias once per argument list, refusing the one shape whose
argument lists never repeat.

The `type` statement is 3.12 syntax, so each alias is defined by running its
source, and `typing_extensions` spells the same aliases on every release.
"""

from __future__ import annotations

import dataclasses
import functools
import sys
import typing

import pytest
from annotated_types import MinLen
from hypothesis import given
from hypothesis import strategies as st

from valgebra import Validator

needs_the_type_statement = pytest.mark.skipif(
    sys.version_info < (3, 12), reason="the type statement is 3.12 syntax"
)
needs_a_default_in_it = pytest.mark.skipif(
    sys.version_info < (3, 13), reason="a type parameter's default is 3.13 syntax"
)


def _aliases(source: str) -> dict[str, object]:
    """Define the aliases `source` writes, and give back their namespace."""
    namespace: dict[str, object] = {}
    exec(source, namespace)  # noqa: S102 - the syntax under test, not user input
    return namespace


@needs_the_type_statement
def test_an_applied_alias_is_its_body_with_the_arguments_substituted() -> None:
    aliases = _aliases(
        "type Pair[T] = tuple[T, T]\ntype Pairs[T] = list[Pair[T]]\n"
        "type Swap[T, U] = dict[U, T]\n"
    )
    pair = Validator(aliases["Pair"][int])  # ty: ignore[not-subscriptable]
    assert pair == Validator(tuple[int, int])
    assert pair.is_valid((1, 2))
    assert not pair.is_valid((1, "a"))
    assert not pair.is_valid((1,))
    # An alias applied inside another reads the same way, and the body's own
    # parameter order is the one the arguments land in.
    pairs = Validator(aliases["Pairs"][str])  # ty: ignore[not-subscriptable]
    assert pairs == Validator(list[tuple[str, str]])
    swap = Validator(aliases["Swap"][str, int])  # ty: ignore[not-subscriptable]
    assert swap == Validator(dict[int, str])


@needs_the_type_statement
def test_a_count_the_runtime_accepts_is_refused_by_the_aliases_name() -> None:
    aliases = _aliases("type Pair[T] = tuple[T, T]\ntype Two[T, U] = dict[T, U]\n")
    with pytest.raises(NotImplementedError, match="type argument, and") as surplus:
        Validator(aliases["Pair"][int, str])  # ty: ignore[not-subscriptable]
    assert str(surplus.value).endswith(
        "Pair takes 1 type argument, and Pair[int, str] gives it 2"
    )
    with pytest.raises(NotImplementedError, match="no default to stand in") as missing:
        Validator(aliases["Two"][int])  # ty: ignore[not-subscriptable]
    assert str(missing.value).endswith(
        "Two takes 2 type arguments, and Two[int] gives it 1: U has no default to "
        "stand in"
    )
    # Bare, a generic alias means `Any` for its parameter, which is rarely the
    # intent, so it is refused naming the spelling that says the argument.
    with pytest.raises(NotImplementedError, match=r"write Pair\[\.\.\.\]"):
        Validator(aliases["Pair"])


@needs_a_default_in_it
def test_a_default_stands_in_for_a_missing_argument() -> None:
    aliases = _aliases(
        "type PairD[T = int] = tuple[T, T]\ntype Same[T, U = T] = dict[T, U]\n"
    )
    assert Validator(aliases["PairD"]) == Validator(tuple[int, int])
    assert Validator(aliases["PairD"][str]) == Validator(tuple[str, str])  # ty: ignore[not-subscriptable]
    assert Validator(aliases["Same"][int]) == Validator(dict[int, int])  # ty: ignore[not-subscriptable]


def test_a_typing_extensions_alias_reads_as_the_statement_does() -> None:
    extensions = pytest.importorskip("typing_extensions")
    t = extensions.TypeVar("t")
    d = extensions.TypeVar("d", default=int)
    pair = extensions.TypeAliasType("pair", tuple[t, t], type_params=(t,))
    defaulted = extensions.TypeAliasType("defaulted", tuple[d, d], type_params=(d,))
    assert Validator(pair[int]) == Validator(tuple[int, int])
    assert Validator(defaulted) == Validator(tuple[int, int])
    with pytest.raises(NotImplementedError, match="has no default"):
        Validator(pair)


@needs_the_type_statement
def test_a_recursive_generic_alias_is_tied_once_per_argument_list() -> None:
    aliases = _aliases(
        "type Tree[T] = T | list[Tree[T]]\n"
        "type Swapping[T, U] = None | dict[T, Swapping[U, T]]\n"
    )
    tree = Validator(aliases["Tree"][int])  # ty: ignore[not-subscriptable]
    assert tree.is_valid([1, [2, [3]]])
    assert not tree.is_valid([1, ["a"]])
    # A fresh `Tree[int]` at every read, and one schema.
    assert tree == Validator(aliases["Tree"][int])  # ty: ignore[not-subscriptable]
    swapping = Validator(aliases["Swapping"][int, str])  # ty: ignore[not-subscriptable]
    assert swapping.is_valid({1: {"a": None}})
    assert not swapping.is_valid({1: {2: None}})


@needs_the_type_statement
def test_an_alias_recurring_on_a_growing_argument_is_refused() -> None:
    # `Nest[int]` unfolds to `Nest[list[int]]`, and that to a list of lists:
    # no argument list repeats, so no fixpoint ties it. mypy refuses the
    # shape at its definition, and so does the build.
    aliases = _aliases(
        "type Nest[T] = T | list[Nest[list[T]]]\n"
        "type Settles[T] = T | list[Settles[int]]\n"
    )
    with pytest.raises(NotImplementedError, match="nesting its own type parameter"):
        Validator(aliases["Nest"][int])  # ty: ignore[not-subscriptable]
    # An argument naming none of its parameters is a list met one step on:
    # `Settles[str]` is a `str` or a list of what `Settles[int]` holds.
    settles = Validator(aliases["Settles"][str])  # ty: ignore[not-subscriptable]
    assert settles.is_valid("a")
    assert settles.is_valid([1, [2]])
    assert not settles.is_valid(["a"])


@needs_the_type_statement
def test_a_parameter_that_is_no_type_variable_is_refused() -> None:
    aliases = _aliases(
        "from collections.abc import Callable\n"
        "type Spread[*Ts] = tuple[*Ts]\ntype Hook[**P] = Callable[P, int]\n"
    )
    with pytest.raises(NotImplementedError, match="Spread declares Ts"):
        Validator(aliases["Spread"][int])  # ty: ignore[not-subscriptable]
    with pytest.raises(NotImplementedError, match="Hook declares P"):
        Validator(aliases["Hook"][[int]])  # ty: ignore[not-subscriptable]


@needs_the_type_statement
def test_a_bound_is_a_checkers_to_hold_and_is_not_read() -> None:
    # The runtime builds `Bounded[str]`, and a checker refuses it; the schema is
    # the body with the argument in place, as the argument was written.
    aliases = _aliases("type Bounded[T: int] = list[T]\n")
    assert Validator(aliases["Bounded"][str]) == Validator(list[str])  # ty: ignore[not-subscriptable]


@needs_the_type_statement
def test_an_unpacked_alias_splices_the_tuple_it_stands_for() -> None:
    """`*Tail` under `type Tail = tuple[int, ...]` is that tuple unpacked.

    An alias stands for the form its value names, so unpacked it splices or
    repeats as the tuple it names would: bare, applied to arguments, a fixed
    tuple, and an alias of an alias. Two unpacked tails are still one tail too
    many, as written out.
    """
    aliases = _aliases(
        "type Tail = tuple[int, ...]\n"
        "type Pairs[T] = tuple[T, ...]\n"
        "type Fixed = tuple[int, str]\n"
        "type Again = Tail\n"
        "Unpack = __import__('typing').Unpack\n"
    )
    unpack = aliases["Unpack"]
    tail, pairs, fixed, again = (
        aliases[name] for name in ("Tail", "Pairs", "Fixed", "Again")
    )
    written = Validator(tuple[str, unpack[tuple[int, ...]]])  # ty: ignore[invalid-type-form]
    assert Validator(tuple[str, unpack[tail]]) == written  # ty: ignore[invalid-type-form]
    assert Validator(tuple[str, unpack[again]]) == written  # ty: ignore[invalid-type-form]
    assert Validator(tuple[str, unpack[pairs[int]]]) == written  # ty: ignore[invalid-type-form, not-subscriptable]
    assert Validator(tuple[bool, unpack[fixed]]) == Validator(tuple[bool, int, str])  # ty: ignore[invalid-type-form]
    assert Validator(tuple[str, unpack[tail]]).is_valid(("a", 1, 2))  # ty: ignore[invalid-type-form]
    with pytest.raises(NotImplementedError, match="nothing may follow the tail"):
        Validator(tuple[unpack[tail], unpack[tail]])  # ty: ignore[invalid-type-form]


#: One `TypeVar` a module's aliases and classes share, as they did before PEP 695.
_extensions = pytest.importorskip("typing_extensions")
_item = _extensions.TypeVar("_item", default=int)
_other = _extensions.TypeVar("_other", default=list[_item])
_plain = typing.TypeVar("_plain")
_Box = _extensions.TypeAliasType("_Box", dict[str, _item], type_params=(_item,))
_Two = _extensions.TypeAliasType(
    "_Two", tuple[_item, _other], type_params=(_item, _other)
)


def _applied(body: typing.Any) -> typing.Any:
    """Give an alias of `body` in the parameter its aliases share, applied to `str`."""
    alias = _extensions.TypeAliasType("alias", body, type_params=(_item,))
    return Validator(alias[str])


def test_an_alias_written_bare_takes_no_argument_of_the_form_around_it() -> None:
    """`list[_Box] | _item` at `str` holds lists of `_Box[int]`, as mypy reads it."""
    held = _applied(list[_Box] | dict[str, _item])
    assert held.is_valid([{"a": 1}])
    assert not held.is_valid([{"a": "x"}])
    assert held.is_valid({"k": "v"})
    assert not held.is_valid({"k": 1})
    # Applied, or written out, the parameter is the form's own.
    for written in (_Box[_item], dict[str, _item]):
        own = _applied(list[written] | dict[str, _item])
        assert own.is_valid([{"a": "x"}])
        assert not own.is_valid([{"a": 1}])


def test_an_alias_written_bare_in_a_class_keeps_its_defaults() -> None:
    @dataclasses.dataclass
    class Data(typing.Generic[_item]):
        boxes: list[_Box]
        own: _item

    class Keyed(typing.TypedDict, typing.Generic[_item]):
        box: _Box
        boxes: typing.NotRequired[list[_Box]]
        own: _item

    boxes: typing.Any = [{"a": "x"}]
    assert Validator(Data[str]).is_valid(Data([{"a": 1}], "s"))
    assert not Validator(Data[str]).is_valid(Data(boxes, "s"))
    keyed = Validator(Keyed[str])
    assert keyed.is_valid({"box": {"a": 1}, "boxes": [{"a": 1}], "own": "s"})
    assert not keyed.is_valid({"box": {"a": "x"}, "own": "s"})
    assert not keyed.is_valid({"box": {}, "boxes": boxes, "own": "s"})


@needs_a_default_in_it
def test_an_alias_written_bare_in_its_own_body_is_its_defaults() -> None:
    aliases = _aliases("type Steps[N = int] = N | list[Steps]\n")
    steps = Validator(aliases["Steps"][str])  # ty: ignore[not-subscriptable]
    for value, held in (("a", True), ([1, [2]], True), (["a"], False), (1, False)):
        assert steps.is_valid(value) == held


@needs_a_default_in_it
def test_an_alias_recurring_on_itself_written_bare_is_tied() -> None:
    """`Nest[list[Nest]]` nests no parameter: the bare `Nest` is `Nest[int]`."""
    aliases = _aliases("type Nest[N = int] = N | list[Nest[list[Nest]]]\n")
    nest = Validator(aliases["Nest"][str])  # ty: ignore[not-subscriptable]
    for value, held in (("a", True), (1, False), ([[1]], True), ([["a"]], False)):
        assert nest.is_valid(value) == held


def test_an_alias_no_default_stands_for_is_refused_inside_a_form() -> None:
    lone = _extensions.TypeAliasType("lone", list[_plain], type_params=(_plain,))
    around = _extensions.TypeAliasType(
        "around", tuple[_plain, list[lone]], type_params=(_plain,)
    )
    with pytest.raises(NotImplementedError, match=r"write lone\[\.\.\.\]"):
        Validator(around[int])


def test_a_form_nested_past_the_bound_around_a_bare_alias_is_refused() -> None:
    nested: typing.Any = _Box
    for _ in range(2_000):
        nested = list[nested]
    with pytest.raises(ValueError, match="nesting is too deep"):
        _applied(tuple[_item, nested])


def test_a_repeating_part_stays_one_where_its_parameter_is_replaced() -> None:
    """A tuple's `*tuple[T, ...]` at `str` is any number of strings, not one tuple."""
    spread = _applied(tuple[int, _extensions.Unpack[tuple[_item, ...]]])
    starred = _applied(tuple[(int, *tuple[_item, ...])])
    for read in (spread, starred):
        for value, held in (((1,), True), ((1, "a", "b"), True), ((1, ("a",)), False)):
            assert read.is_valid(value) == held


def test_a_constant_a_union_is_applied_to_stays_the_constant() -> None:
    """`(a | b)[3, 4]` holds 3 and 4, and not 7, the number `3 | 4` is."""
    first = typing.TypeVar("first")
    second = typing.TypeVar("second")

    def made(body: typing.Any) -> typing.Any:
        alias = _extensions.TypeAliasType("alias", body, type_params=(first, second))
        return alias  # noqa: RET504 - a checker reads an alias where it is assigned

    either = made(first | second)
    assert Validator(either[3, 4]) == Validator(typing.Literal[3, 4])
    assert Validator(either[None, 3]) == Validator(typing.Literal[3] | None)
    assert Validator(either[None, None]) == Validator(None)
    listed = Validator(made(first | list[second])[3, 4])
    for value, held in ((3, True), ([4], True), (7, False), ([3], False), (4, False)):
        assert listed.is_valid(value) == held


#: What a part may be: the parameter, an alias bare, one applied to its defaults (each
#: beside the other) and one applied to the parameter.
_LEAVES: list[tuple[object, object]] = [
    (_item, _item),
    (_Box, _Box[int]),
    (_Two, _Two[int, list[int]]),
    (_Box[_item], _Box[_item]),
    (typing.Literal["a"], typing.Literal["a"]),
    (None, None),
]
#: The forms a part may stand in, each of the classes `typing` has for one.
_FORMS: list[typing.Callable[..., object]] = [
    lambda a: list[a],
    lambda a: typing.List[a],  # noqa: UP006 - the alias `typing` has for it
    lambda a: dict[str, a],
    lambda a: frozenset[a],
    lambda a: tuple[a, ...],
    lambda a: tuple[int, _extensions.Unpack[tuple[a, ...]]],
    lambda a: tuple[(*tuple[a, int], str)],
    lambda a: typing.Annotated[list[a], MinLen(1)],
    lambda a: typing.Optional[a],  # noqa: UP045 - a `typing` union below 3.14
]


@given(
    st.lists(
        st.tuples(
            st.sampled_from(_LEAVES), st.lists(st.sampled_from(_FORMS), max_size=3)
        ),
        min_size=1,
        max_size=4,
    ),
    st.booleans(),
)
def test_an_alias_written_bare_is_one_applied_to_its_defaults(
    drawn: list[tuple[tuple[object, object], list[typing.Callable[..., typing.Any]]]],
    joined: bool,  # noqa: FBT001 - drawn
) -> None:
    """Wherever a form holds an alias bare, it stands for its defaults (PEP 696)."""

    def form(side: int) -> typing.Any:
        parts = [
            functools.reduce(lambda part, around: around(part), forms, leaf[side])
            for leaf, forms in drawn
        ]
        whole: typing.Any = typing.Union if joined else tuple
        return whole[(_item, *parts)]

    assert _applied(form(0)) == _applied(form(1))
