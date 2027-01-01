import copy
import datetime as dt
import decimal
import enum
import functools
import inspect
import json
import math
import operator
import pathlib
import re
import subprocess
import sys
import types
import typing
import uuid
from collections.abc import AsyncIterator, Callable, Coroutine, Iterator
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Annotated, Literal

import annotated_types as at
import pytest
from hypothesis import given
from hypothesis import strategies as st

from valgebra import (
    Regex,
    ValidationError,
    Validator,
    complement,
    intersection,
    recursive,
    union,
)


def test_comparison_bounds() -> None:
    adult = Validator(Annotated[int, at.Ge(18), at.Le(150)])
    assert adult.is_valid(18)
    assert adult.is_valid(150)
    assert not adult.is_valid(17)
    assert not adult.is_valid(151)


def test_strict_comparison_bounds() -> None:
    schema = Validator(Annotated[int, at.Gt(0), at.Lt(10)])
    assert schema.is_valid(5)
    assert not schema.is_valid(0)
    assert not schema.is_valid(10)


def test_a_nested_annotated_is_the_flat_one() -> None:
    # The typing spec flattens `Annotated[Annotated[T, a], b]` to
    # `Annotated[T, a, b]` at construction, so the frontend never sees the
    # nesting: the two spellings are one term, and the bounds narrow together.
    nested = Validator(Annotated[Annotated[int, at.Ge(0)], at.Le(10)])
    flat = Validator(Annotated[int, at.Ge(0), at.Le(10)])
    assert repr(nested) == repr(flat) == "Annotated[int, Ge(0), Le(10)]"
    assert nested.is_equivalent(flat)
    assert nested.is_valid(5)
    assert not nested.is_valid(-1)
    assert not nested.is_valid(11)


def test_length_bounds() -> None:
    name = Validator(Annotated[str, at.MinLen(1), at.MaxLen(3)])
    assert name.is_valid("ab")
    assert not name.is_valid("")
    assert not name.is_valid("abcd")


def test_length_bounds_on_a_list() -> None:
    schema = Validator(Annotated[list[int], at.MinLen(2)])
    assert schema.is_valid([1, 2])
    assert not schema.is_valid([1])


# THEORY: a-refinement-narrows-its-base
def test_predicate_marker() -> None:
    even = Validator(Annotated[int, at.Predicate(lambda x: x % 2 == 0)])
    assert even.is_valid(4)
    assert not even.is_valid(3)


def test_bare_callable_metadata_is_a_predicate() -> None:
    positive = Validator(Annotated[int, lambda x: x > 0])
    assert positive.is_valid(1)
    assert not positive.is_valid(-1)


def test_a_callable_marker_is_asked_rather_than_taken_apart() -> None:
    """`annotated_types` tells the two marker shapes apart by callability.

    `Not` defines `__call__` so a consumer calls it, and calling is what applies
    the negation. `Predicate` deliberately does not, and carries its callable on
    `.func`. Reading `.func` from whichever marker has one drops `Not`'s
    negation, so every value gets the opposite verdict.
    """
    is_even = at.Not(lambda value: value % 2 == 0)

    odd = Validator(Annotated[int, is_even])
    assert odd.is_valid(3)
    assert not odd.is_valid(2)


def test_a_partial_keeps_the_arguments_bound_to_it() -> None:
    """A `partial` is asked, so its bound arguments are part of the question.

    It carries a `.func` too, and unwrapping that loses them: `partial(eq, 1)`
    becomes `eq`, which raises when called with one value, so the schema would
    admit nothing at all.
    """
    is_one = functools.partial(operator.eq, 1)
    assert is_one(1)

    schema = Validator(Annotated[object, is_one])
    assert schema.is_valid(1)
    assert not schema.is_valid(2)


def test_a_marker_carrying_its_callable_is_still_taken_apart() -> None:
    """`Predicate` is not callable, so `.func` is how it is read."""
    positive = Validator(Annotated[int, at.Predicate(lambda value: value > 0)])
    assert positive.is_valid(1)
    assert not positive.is_valid(-1)


def test_a_callable_object_is_a_predicate_too() -> None:
    """A predicate carried by an instance is asked, like any other callable."""

    class Positive:
        def __call__(self, value: int) -> bool:
            return value > 0

    positive = Validator(Annotated[int, Positive()])
    assert positive.is_valid(1)
    assert not positive.is_valid(-1)


def test_a_class_is_metadata_rather_than_a_predicate() -> None:
    """A class is callable, and calling it constructs rather than asks.

    `Kilograms(1.5)` builds a unit marker; it does not answer whether 1.5 is in
    the set. Reading a class as a predicate turns a documentation marker into a
    schema that admits nothing, so a class is metadata valgebra does not
    recognize, and the typing spec says to ignore that.
    """

    class Kilograms:
        symbol = "kg"

    schema = Validator(Annotated[float, Kilograms])
    assert repr(schema) == "float"
    assert schema.is_valid(1.5)
    assert not schema.is_valid("x")


def test_an_enum_class_is_metadata_rather_than_a_predicate() -> None:
    """The same, for the marker shape a reader is most likely to reach for."""

    class Color(enum.Enum):
        RED = "red"

    schema = Validator(Annotated[int, Color])
    assert repr(schema) == "int"
    assert schema.is_valid(1)


_UserId = typing.NewType("_UserId", int)


@pytest.mark.parametrize(
    ("annotation", "base", "values"),
    [
        # Called with a value, each would build one and be judged by its truth:
        # `list("")` refusing the empty string, a `NewType` refusing zero.
        (Annotated[str, list[int]], str, ["", "ab"]),
        (Annotated[str, typing.List[int]], str, ["", "ab"]),  # noqa: UP006
        (Annotated[int, _UserId], int, [0, 5]),
        (Annotated[int, typing.Literal], int, [0, 5]),
        # An alias carrying nothing this frontend reads.
        (Annotated[int, Annotated[int, "documentation"]], int, [0, 5]),
    ],
)
def test_a_typing_form_is_metadata_rather_than_a_predicate(
    annotation: object, base: type, values: list[object]
) -> None:
    """A typing form is callable, and calling it builds rather than asks.

    It is metadata this frontend does not recognize, as a class is, and the
    schema is its base.
    """
    schema = Validator(annotation)
    assert schema == Validator(base)
    assert all(schema.is_valid(value) for value in values)


def test_deprecated_in_metadata_is_metadata_rather_than_a_predicate() -> None:
    """PEP 702's decorator is callable, and calling it decorates rather than asks.

    `typing_extensions.deprecated` is that module's class below 3.13 and the
    standard library's from it, whose call raises for anything but a class or a
    function: read as a predicate, it would refuse every value on the releases
    where it is the standard library's. It is metadata this frontend does not
    recognize on every release, and the schema is its base.
    """
    extensions = pytest.importorskip("typing_extensions")
    marker = extensions.deprecated("read the account id instead")
    if sys.version_info >= (3, 13):
        assert type(marker).__module__ in {"warnings", "_py_warnings"}
    for annotation in (Annotated[int, marker], Annotated[int, Annotated[int, marker]]):
        schema = Validator(annotation)
        assert schema == Validator(int)
        assert schema.is_valid(0)
        assert schema.is_valid(5)


def test_a_unit_is_metadata_that_narrows_nothing() -> None:
    """`at.Unit` names what a number is measured in, and excludes no value.

    The vocabulary leaves reading the unit to the consumer and makes no use of
    it itself, so it is ignored as its documentation marker is: written as an
    instance, as its class, or inside an alias, and yielded by a group beside a
    bound, which reads as the bound. `Timezone` excludes values, and a schema
    ignoring it would admit them, so it is still refused.
    """

    class NonNegativeMeters(at.GroupedMetadata):
        def __iter__(self) -> typing.Iterator[object]:
            yield at.Unit("m")
            yield at.Ge(0)

    for annotation in (
        Annotated[float, at.Unit("m")],
        Annotated[float, at.Unit],
        Annotated[float, Annotated[float, at.Unit("m")]],
    ):
        assert Validator(annotation) == Validator(float)
    meters = Validator(Annotated[float, NonNegativeMeters()])
    assert meters == Validator(Annotated[float, at.Ge(0)])
    assert meters.is_valid(1.5)
    assert not meters.is_valid(-1.5)
    with pytest.raises(NotImplementedError, match="does not check"):
        Validator(Annotated[str, at.Timezone(None)])


def test_the_documentation_marker_narrows_nothing_under_either_name() -> None:
    """`at.doc()` documents an annotation, and excludes no value.

    It returns `typing_extensions.Doc` where that exists, and from
    annotated-types 0.8.0 a class of its own named `Doc` where it does not,
    which earlier releases named `DocInfo`. Each is ignored, whichever class the
    environment lends.
    """
    assert Validator(Annotated[int, at.doc("a count")]) == Validator(int)
    for name in ("Doc", "DocInfo"):
        marker = type(name, (), {"__module__": "annotated_types"})
        assert Validator(Annotated[int, marker()]) == Validator(int)


def test_a_function_is_a_predicate_whatever_module_defines_it() -> None:
    """A function in metadata is called, and nothing about it says what for.

    `math.isfinite` and `str.isdigit` are the standard library's and are the
    predicates they look like. `typing.final` is the standard library's too, and
    is a decorator returning what it is given, so it admits a truthy value and
    refuses `0`. A function carries no mark telling the two apart, and a list of
    modules whose functions are ignored drops the first two with the third:
    this is the limit `docs/guides/refinements.md` states.
    """
    finite = Validator(Annotated[float, math.isfinite])
    assert finite.is_valid(1.0)
    assert not finite.is_valid(math.inf)
    digits = Validator(Annotated[str, str.isdigit])
    assert digits.is_valid("12")
    assert not digits.is_valid("a")
    final = Validator(Annotated[int, typing.final])
    assert final.is_valid(5)
    assert not final.is_valid(0)


def test_a_callable_is_refused_where_a_schema_is_read() -> None:
    """A callable in a schema's place names no set, and the refusal says which do.

    Read as the constant it is, `intersection(Record, check)` would be the
    record met with one function object: a set with no member, which the
    decisions leave undecided, so nothing would say so. The two spellings the
    refusal names are the predicate and the constant, and each reads.
    """

    class Record(typing.TypedDict):
        kind: str

    def kind_is_known(value: Record) -> bool:
        return value["kind"] in {"a", "b"}

    refusal = (
        r"is callable, and a callable is not a schema: write Annotated\[T, fn\] "
        r"for the values of T it accepts, or Literal\[fn\] for the object itself"
    )
    for build in (
        lambda: Validator(kind_is_known),
        lambda: intersection(Record, kind_is_known),
        lambda: Validator([kind_is_known]),
        lambda: Validator({"check": kind_is_known}),
        lambda: Validator(list[kind_is_known]),  # ty: ignore[invalid-type-form]
        lambda: Validator(functools.partial(operator.eq, 1)),
    ):
        with pytest.raises(NotImplementedError, match=refusal):
            build()
    refined = Validator(Annotated[Record, kind_is_known])
    assert refined.is_valid({"kind": "a"})
    assert not refined.is_valid({"kind": "z"})


# THEORY: a-refinement-narrows-its-base
@pytest.mark.parametrize(
    "marker",
    [
        Regex("rm .*"),
        re.compile("rm .*"),
        at.Ge(0),
        at.Interval(ge=0, le=1),
        at.MinLen(1),
        at.Len(1, 2),
        at.MultipleOf(2),
        at.Predicate(str.isdigit),
        at.Unit("m"),
    ],
    ids=lambda marker: type(marker).__name__,
)
def test_a_marker_is_refused_where_a_schema_is_read(marker: object) -> None:
    """A marker narrows a base, and alone it names no set.

    Read as the constant it is, `complement(Regex("rm .*"))` would be every value
    but the marker, which admits each string the pattern names.
    """
    refusal = (
        r"is Annotated metadata, and a marker is not a schema: write "
        r"Annotated\[T, m\] for the values of T it accepts, or Literal\[m\] for the "
        r"object itself"
    )
    for build in (
        lambda: Validator(marker),
        lambda: complement(marker),
        lambda: intersection(str, marker),
        lambda: union(str, marker),
        lambda: Validator([marker]),
        lambda: Validator({"check": marker}),
        lambda: Validator(list[marker]),  # ty: ignore[invalid-type-form]
        lambda: Validator(object).relation_to(marker),
    ):
        with pytest.raises(NotImplementedError, match=refusal):
            build()
    itself = Validator(Literal[marker])  # ty: ignore[invalid-type-form]
    assert itself.is_valid(marker)
    assert not itself.is_valid("rm -rf /")


def test_a_relation_builds_its_other_schema_as_the_constructor_does() -> None:
    """`other` is a schema spec, so it is refused where `Validator(other)` is.

    A callable there is the refusal above, and a marker that denotes no set is
    the constructor's `ValueError`, rather than an answer about a set nobody
    wrote.
    """

    def kind_is_known(value: object) -> bool:
        return value == "a"

    subject = Validator(str)
    with pytest.raises(NotImplementedError, match="a callable is not a schema"):
        subject.is_subtype_of(kind_is_known)
    with pytest.raises(NotImplementedError, match="a callable is not a schema"):
        subject.relation_to(kind_is_known)
    with pytest.raises(NotImplementedError, match="a callable is not a schema"):
        subject.is_equivalent(kind_is_known)
    nowhere = Annotated[int, at.MultipleOf(0)]
    with pytest.raises(ValueError, match="no value is a multiple of zero"):
        subject.is_subtype_of(nowhere)
    with pytest.raises(ValueError, match="no value is a multiple of zero"):
        subject.relation_to(nowhere)
    with pytest.raises(ValueError, match="no value is a multiple of zero"):
        subject.is_equivalent(nowhere)


def test_a_literal_names_a_callable_as_the_object_it_is() -> None:
    """`Literal[fn]` is the constant spelling the refusal points to."""

    def kind_is_known(value: object) -> bool:
        return value == "a"

    itself = Validator(Literal[kind_is_known])  # ty: ignore[invalid-type-form]
    assert itself.is_valid(kind_is_known)
    assert not itself.is_valid("a")
    assert Validator(Literal[kind_is_known, 1]).is_valid(1)  # ty: ignore[invalid-type-form]


def test_an_alias_of_the_vocabulary_in_metadata_is_refused() -> None:
    """An `Annotated` alias carries its markers for the type it annotates.

    In metadata it annotates nothing. Read as a predicate, `at.IsFinite[float]`
    called `float(value)`, admitted infinity and refused zero; ignored, it would
    admit infinity in silence. Each alias the vocabulary exports is refused,
    bare or subscripted, and the spelling that was meant reads.
    """
    aliases = [
        getattr(at, name)
        for name in dir(at)
        if typing.get_origin(getattr(at, name)) is Annotated
    ]
    assert len(aliases) >= 9, aliases
    for alias in aliases:
        with pytest.raises(NotImplementedError, match="is an Annotated alias"):
            Validator(Annotated[object, alias])
    with pytest.raises(NotImplementedError, match="is an Annotated alias"):
        Validator(Annotated[float, at.IsFinite[float]])
    finite = Validator(at.IsFinite[float])
    assert finite.is_valid(0.0)
    assert not finite.is_valid(math.inf)


def test_an_alias_naming_an_annotated_alias_in_metadata_is_refused() -> None:
    """A PEP 695 alias of an `Annotated` alias is that alias under a name.

    It carries no `__metadata__` of its own, so read as itself it would be
    ignored as metadata nobody reads, and `Annotated[int, Positive]` would
    admit `-1` where the `Annotated` alias it names is refused. It is read
    through and refused the same way: plain, chained, and applied to
    arguments. An alias of anything else is metadata this frontend does not
    read.
    """
    extensions = pytest.importorskip("typing_extensions")
    t = extensions.TypeVar("t")
    positive = extensions.TypeAliasType("positive", Annotated[int, at.Gt(0)])
    chained = extensions.TypeAliasType("chained", positive)
    generic = extensions.TypeAliasType(
        "generic", Annotated[t, at.Gt(0)], type_params=(t,)
    )
    for alias in (positive, chained, generic[int]):
        with pytest.raises(NotImplementedError, match="is an Annotated alias"):
            Validator(Annotated[int, alias])
    plain = extensions.TypeAliasType("plain", int)
    noted = extensions.TypeAliasType("noted", Annotated[int, "a note"])
    for alias in (plain, noted):
        assert Validator(Annotated[int, alias]).is_valid(-1)


@pytest.mark.skipif(
    sys.version_info < (3, 12), reason="the type statement is 3.12 syntax"
)
def test_a_type_statement_in_metadata_is_read_through_to_what_it_names() -> None:
    """`typing`'s alias is not callable, where `typing_extensions`' is.

    So it reaches the marker reading by another road, and is read through all
    the same. Aliases naming each other in a cycle stand for no form, and are
    ignored rather than followed forever.
    """
    namespace: dict[str, object] = {"Annotated": Annotated, "at": at}
    exec(  # noqa: S102 - the syntax under test, not user input
        "type Positive = Annotated[int, at.Gt(0)]\n"
        "type Loop = Loop\n"
        "type Ping = Pong\n"
        "type Pong = Ping\n",
        namespace,
    )
    with pytest.raises(NotImplementedError, match="is an Annotated alias"):
        Validator(Annotated[int, namespace["Positive"]])
    for name in ("Loop", "Ping"):
        assert Validator(Annotated[int, namespace[name]]).is_valid(-1)


@pytest.mark.parametrize(
    ("annotation", "marker"),
    [
        (Annotated[int, at.Ge], at.Ge),
        (Annotated[int, at.Predicate], at.Predicate),
        (Annotated[list[int], at.Len], at.Len),
        (Annotated[str, Regex], Regex),
        (Annotated[str, re.Pattern], re.Pattern),
        (Annotated[int, at.Timezone], at.Timezone),
    ],
    ids=["Ge", "Predicate", "Len", "Regex", "Pattern", "Timezone"],
)
def test_a_marker_class_is_refused_with_the_spelling_that_was_meant(
    annotation: object, marker: type
) -> None:
    """A marker written without its parentheses is refused, not ignored.

    `at.Ge(0)` carries `ge = 0`; `at.Ge` carries the slot descriptor that would
    read it, so the class holds no bound to read. Ignored, it would leave the
    schema its base, admitting every value the marker was written to exclude.
    A class of the vocabulary the frontend refuses is the same mistake.
    """
    with pytest.raises(
        NotImplementedError,
        match=rf"{marker.__name__} is a marker class, not a marker: "
        rf"an instance carries the constraint, so write {marker.__name__}\(\.\.\.\)",
    ):
        Validator(annotation)


def test_a_marker_from_outside_the_vocabulary_is_ignored_whatever_it_carries() -> None:
    """The library decides it, not the names a marker carries.

    A constraint is read off `annotated_types`' markers and no other, so a class
    holding a `pattern` or a `ge` is metadata written for someone else, ignored
    bare or instantiated as the typing spec says. A class of the vocabulary
    written bare is still the marker without its parentheses, and refused.
    """

    class Email:
        pattern = r".+@.+"

    class Floor:
        def __init__(self) -> None:
            self.ge = 0

    assert Validator(Annotated[str, Email]) == Validator(str)
    assert Validator(Annotated[str, Email()]) == Validator(str)
    assert Validator(Annotated[int, Floor()]) == Validator(int)
    with pytest.raises(NotImplementedError, match="write MinLen"):
        Validator(Annotated[str, at.MinLen])


def test_a_class_marker_beside_a_real_constraint_leaves_it_standing() -> None:
    """Ignoring one marker does not disturb the others in the same form."""

    class Kilograms:
        symbol = "kg"

    schema = Validator(Annotated[int, at.Ge(0), Kilograms])
    assert schema.is_valid(1)
    assert not schema.is_valid(-1)


def test_a_length_bound_is_read_before_the_elements_it_bounds() -> None:
    """A container too long for its bound is refused without reading an element.

    A fixed shape refuses a list of the wrong length by its arity before any
    element, and a length bound is asked at the same point, so a predicate on
    the elements runs for none of them, in either mode and through either input.
    """
    calls: list[object] = []

    def counted(value: object) -> bool:
        calls.append(value)
        return True

    capped = Validator(
        Annotated[list[Annotated[int, at.Predicate(counted)]], at.MaxLen(3)]
    )
    long = list(range(10))
    assert not capped.is_valid(long)
    assert not capped.is_valid_json(json.dumps(long))
    for limit in (None, 1):
        with pytest.raises(ValidationError) as info:
            capped.validate(long, limit=limit)
        assert [(e["code"], e["path"]) for e in info.value.errors] == [("too_long", ())]
    assert calls == []
    assert capped.is_valid([1, 2])
    assert calls == [1, 2]


BOUNDED = {most: Validator(Annotated[list[int], at.MaxLen(most)]) for most in range(4)}


@given(
    st.lists(st.one_of(st.integers(), st.text(max_size=1)), max_size=5),
    st.sampled_from(sorted(BOUNDED)),
)
def test_a_bound_read_first_leaves_the_set_where_it_was(
    items: list[int | str], most: int
) -> None:
    """The order moves the report and never the verdict: the set is a conjunction."""
    capped = BOUNDED[most]
    long = len(items) > most
    assert capped.is_valid(items) == (
        not long and all(isinstance(item, int) for item in items)
    )
    if long:
        with pytest.raises(ValidationError) as info:
            capped.validate(items)
        assert [item["code"] for item in info.value.errors] == ["too_long"]


def test_base_failure_takes_precedence_over_constraints() -> None:
    schema = Validator(Annotated[int, at.Ge(0)])
    with pytest.raises(ValidationError) as info:
        schema.validate("x")
    assert info.value.code == "int_type"


def test_constraint_failure_reports_its_code() -> None:
    schema = Validator(Annotated[int, at.Ge(18)])
    with pytest.raises(ValidationError) as info:
        schema.validate(5)
    assert info.value.code == "greater_than_equal"


def test_raising_predicate_is_surfaced_as_predicate_error() -> None:
    def boom(_: object) -> bool:
        raise RuntimeError

    schema = Validator(Annotated[int, at.Predicate(boom)])
    with pytest.raises(ValidationError) as info:
        schema.validate(1)
    assert info.value.code == "predicate_error"


async def _awaits(_value: object) -> bool:
    return False


async def _streams(_value: object) -> AsyncIterator[bool]:
    yield False


def _yields(_value: object) -> Iterator[bool]:
    yield False


class _AwaitsWhenCalled:
    async def __call__(self, _value: object) -> bool:
        return False


@pytest.mark.parametrize(
    ("predicate", "written"),
    [
        (_awaits, "async def"),
        (functools.partial(_awaits), "async def"),
        (_AwaitsWhenCalled(), "async def"),
        (_AwaitsWhenCalled().__call__, "async def"),
        (_streams, "async def with a yield"),
        (_yields, "a def with a yield"),
    ],
    ids=["async", "partial", "instance", "method", "async generator", "generator"],
)
def test_a_predicate_that_runs_nothing_when_called_is_refused(
    predicate: Callable[[object], object], written: str
) -> None:
    # What the call returns is true of every value, so the refinement would be
    # its base in silence.
    for marker in (predicate, at.Predicate(predicate), at.Not(predicate)):  # ty: ignore[invalid-argument-type]
        with pytest.raises(NotImplementedError, match=f"is written as {written}, so"):
            Validator(Annotated[int, marker])


def test_a_coroutine_a_predicate_returns_is_no_answer() -> None:
    """A lambda round an `async def` is told by what it returns, at every entry.

    The coroutine is left as it was handed over, neither run nor closed, and the
    value is a member of neither the schema nor its complement.
    """
    made: list[Coroutine[object, object, bool]] = []

    def passes_on(value: object) -> bool:
        made.append(_awaits(value))
        return made[-1]  # ty: ignore[invalid-explicit-return]

    rule = Annotated[int, at.Predicate(passes_on)]
    schema = Validator(rule)
    assert not schema.is_valid(1)
    assert not schema.is_valid_json("1")
    assert not Validator(complement(rule)).is_valid(1)
    assert not Validator(Literal[1]).is_subtype_of(rule)
    with pytest.raises(ValidationError) as info:
        schema.validate(1)
    assert info.value.code == "predicate_error"
    assert info.value.errors[0]["expected"] == (
        f"a passing {passes_on.__qualname__}"
        " (returned an unfinished coroutine, which is no answer)"
    )
    assert made
    for coroutine in made:
        assert inspect.getcoroutinestate(coroutine) == inspect.CORO_CREATED
        coroutine.close()


def test_unrecognized_metadata_is_ignored() -> None:
    schema = Validator(Annotated[int, "documentation"])
    assert schema.is_valid(3)
    assert not schema.is_valid("x")


class _Kilograms:
    """A unit class, the metadata a units library writes for its own reading."""


@pytest.mark.parametrize(
    "metadata",
    ["user id", {"unit": "s"}, _Kilograms, [int]],
    ids=["constant", "mapping", "class", "sequence"],
)
def test_metadata_another_library_writes_is_ignored(metadata: object) -> None:
    # Read as a schema, each would meet `str` with a set "x" is not in -- the
    # literal "user id", a record, the unit's instances, a list -- so a value
    # of the base the annotation names would be refused. docs/dev/frontend.md
    # records the refusal; ignored, the schema is the base it annotates.
    schema = Validator(Annotated[str, metadata])
    assert schema.is_valid("x")
    assert repr(schema) == "str"


#: Bases, validators and values whose memberships differ from one another.
_BASES: tuple[object, ...] = (int, str, bool, float, list[int], type(None), object)
_NARROWING = (
    Validator(int),
    Validator(str),
    complement(bool),
    intersection(int, complement(bool)),
    union(int, str),
    Validator(Literal[1, "a"]),
)
_VALUES: tuple[object, ...] = (0, 1, True, -1, 1.5, "a", "", None, [1], [], b"x")


@given(
    base=st.sampled_from(_BASES),
    narrowing=st.sampled_from(_NARROWING),
    value=st.sampled_from(_VALUES),
)
def test_a_validator_in_the_metadata_is_met_with_the_base(
    base: object, narrowing: Validator, value: object
) -> None:
    """`Annotated[T, v]` denotes `T` met with `v`: metadata only narrows.

    A validator is this library's own statement of a set, so it is not metadata
    the typing spec says to ignore: ignored, it would widen the schema to `T` in
    silence, which the refinements page refuses for any marker written to
    narrow the schema it sits on.
    """
    annotated = Validator(Annotated[base, narrowing])  # ty: ignore[invalid-type-form]
    assert annotated == intersection(base, narrowing)
    assert annotated.is_valid(value) == (
        Validator(base).is_valid(value) and narrowing.is_valid(value)
    )


def test_a_predicate_is_asked_only_of_a_value_its_validators_admit() -> None:
    """The record written beside a rule guards it, however the meet is spelled.

    The full report names the record's own failure, a missing key, and the rule
    never runs on a record that failed, so a rule may read the fields the record
    holds it to, under each spelling a type checker reads.
    """
    seen: list[object] = []

    def sums_match(run: dict) -> bool:
        seen.append(run)
        return run["a"] + run["b"] == run["total"]

    record = Validator({"a": int, "b": int, "total": int})
    rule = at.Predicate(sums_match)
    for schema in (
        Validator(Annotated[dict, record, rule]),
        Validator(Annotated[dict, rule, record]),
        intersection(record, Annotated[object, rule]),
    ):
        for limit in (None, 1):
            seen.clear()
            with pytest.raises(ValidationError) as caught:
                schema.validate({"a": 1}, limit=limit)
            assert {error["code"] for error in caught.value.errors} == {"missing_key"}
            assert seen == []
        with pytest.raises(ValidationError) as caught:
            schema.validate({"a": 1, "b": 2, "total": 4})
        assert [error["code"] for error in caught.value.errors] == ["predicate_failed"]


_SILENT = [
    Validator(Annotated[str, Regex("a+")]),
    Validator(Annotated[str, at.MaxLen(2)]),
    Validator(Annotated[int, at.Ge(0)]),
    Validator(Literal["b", 3]),
    Validator(list[int]),
    Validator({"k": int}),
    recursive(lambda nested: union(None, [nested])),
    complement(str),
]
_ASKED_OF = ["a", "aaa", "b", "bbb", "", 3, -1, None, [], [1], [None], {"k": 1}, 1.5]


@given(
    silent=st.lists(st.sampled_from(_SILENT), min_size=1, max_size=3),
    value=st.sampled_from(_ASKED_OF),
    answer=st.booleans(),
    base=st.sampled_from([object, str, int, complement(bytes)]),
    flip=st.booleans(),
)
def test_a_predicate_is_asked_only_where_the_rest_does_not_settle_the_value(
    silent: list[Validator],
    value: object,
    answer: bool,  # noqa: FBT001
    base: object,
    flip: bool,  # noqa: FBT001
) -> None:
    """A predicate runs once where every set beside it leaves the value open.

    A union is settled by a branch that admits and a meet by a member that
    refuses, and neither reads the order it is written in. The answer is the one
    the sets and the rule give together, on the fast walk and the full report.
    """
    asked: list[object] = []

    def rule(seen: object) -> bool:
        asked.append(seen)
        return answer

    ruled = Validator(Annotated[base, at.Predicate(rule)])  # ty: ignore[invalid-type-form]
    members = [*silent, ruled] if flip else [ruled, *silent]
    reaches = Validator(base).is_valid(value)
    for build, settled in (
        (union, any(each.is_valid(value) for each in silent)),
        (intersection, not all(each.is_valid(value) for each in silent)),
    ):
        schema = build(*members)
        asked.clear()
        member = schema.is_valid(value)
        joined = build is union
        assert member is (joined if settled else reaches and answer)
        assert len(asked) <= int(reaches and not settled)
        asked.clear()
        if member:
            schema.validate(value)
        else:
            with pytest.raises(ValidationError):
                schema.validate(value)
        assert not (settled and asked), schema


def test_a_bound_beside_a_predicate_guards_it() -> None:
    """`Annotated[T, bound, rule]` reports as the meet of the two does.

    The rule would raise on a negative number, and the bound is there to keep
    one from it, so the report names the bound alone. Two bounds that fail are
    both reported.
    """

    def is_square(number: int) -> bool:
        return math.isqrt(number) ** 2 == number

    bound, rule = at.Ge(0), at.Predicate(is_square)
    for schema in (
        Validator(Annotated[int, bound, rule]),
        Validator(Annotated[int, rule, bound]),
        intersection(Annotated[int, rule], Annotated[int, bound]),
    ):
        assert schema.is_valid(9)
        with pytest.raises(ValidationError) as caught:
            schema.validate(-1)
        codes = [error["code"] for error in caught.value.errors]
        assert codes == ["greater_than_equal"]
    both = Annotated[str, rule, Regex("b+"), at.MaxLen(1)]
    with pytest.raises(ValidationError) as caught:
        Validator(both).validate("aaa")
    codes = [error["code"] for error in caught.value.errors]
    assert codes == ["too_long", "string_pattern_mismatch"]


def test_a_validator_in_a_type_has_a_spelling_a_checker_reads() -> None:
    """The static-checking page's two replacements build the refused sets.

    A validator where a type is expected is a variable to a checker. As
    `Annotated` metadata it is not, and the set is the same: over a type holding
    every member of `v` the meet is `v`, and over `object` it always is.
    """
    v = intersection(int, complement(bool))
    assert Validator(Annotated[int, v]) == v
    assert Validator(tuple[int, Annotated[object, v]]) == Validator(
        tuple[int, v]  # ty: ignore[invalid-type-form]
    )


def test_a_field_narrowed_by_a_validator_keeps_its_type_and_its_set() -> None:
    """A class field a checker reads as `int`, and a `bool` refused at runtime."""

    @dataclass
    class Row:
        count: Annotated[int, intersection(int, complement(bool))]

    rows = Validator(Row)
    assert rows.is_valid(Row(3))
    assert not rows.is_valid(Row(True))


# --- What a decision query does to a predicate ---------------------------------
#
# The decision procedures do not reason about a predicate's satisfiability, and
# the pages say so. They do run one: deciding whether a literal is a subtype of a
# refinement is deciding whether that literal's value is a member of it, and
# membership runs the predicate. These pin the behavior the pages describe, so a
# doc edit and a code change cannot disagree about which is true.


def test_a_subtyping_query_runs_the_predicate_of_a_literal_supertype() -> None:
    seen: list[object] = []

    def even(value: int) -> bool:
        seen.append(value)
        return value % 2 == 0

    assert Validator(4).is_subtype_of(Annotated[int, at.Predicate(even)])
    assert not Validator(5).is_subtype_of(Annotated[int, at.Predicate(even)])
    assert seen == [4, 5]


def test_a_subtyping_query_does_not_reason_about_a_predicate() -> None:
    # Two refinements carrying the same predicate are not related through it: the
    # procedure compares constraints, it does not analyze them.
    always = Annotated[int, at.Predicate(lambda _: True)]
    assert not Validator(always).is_subtype_of(Annotated[int, at.Ge(0)])


def test_an_emptiness_query_runs_a_bound_comparison() -> None:
    """The bounds are ordered through their own comparisons.

    A `Fraction` is one of the standard library's value types, so the relations
    order two of them through its methods, as the walk does, and those methods
    are Python's, which a profile hook sees start. A class of the test's own
    orders as unknown and is declined instead (`test_constraints.py`), so it is
    not the instrument here.
    """
    compared: list[str] = []

    def hook(frame: types.FrameType, event: str, arg: object) -> None:
        del arg
        if event == "call" and frame.f_code.co_filename.endswith("fractions.py"):
            compared.append(frame.f_code.co_name)

    # `typing.Annotated` caches by the value of its metadata, and a `Fraction` is
    # equal to the plain int it holds, so a spec any other test already built
    # comes back holding *that* test's operands and this one instruments nothing.
    # The bounds are values nothing else uses, and the premise is asserted rather
    # than assumed: the failure to catch is the silent one.
    low, high = Fraction(60_013), Fraction(-60_013)
    spec = Annotated[int, at.Ge(low), at.Le(high)]
    assert spec.__metadata__[0].ge is low, "typing returned a cached spec"

    validator = Validator(spec)
    sys.setprofile(hook)
    try:
        empty = validator.is_empty()
    finally:
        sys.setprofile(None)
    assert empty
    assert compared, "deciding the bound conjunction ordered the two operands"


_SHADOW = """
import numbers


class {name}:
    \"\"\"Compares as 5 and rounds as 0 and 1.\"\"\"

    def __init__(self, *args): pass
    def __floor__(self): return 0
    def __ceil__(self): return 1
    def __lt__(self, other): return 5 < other
    def __le__(self, other): return 5 <= other
    def __gt__(self, other): return 5 > other
    def __ge__(self, other): return 5 >= other
    def __eq__(self, other): return 5 == other
    def __hash__(self): return 5


numbers.Rational.register({name})
"""

_ASKED_UNDER_THE_SHADOW = """
import sys
sys.path.insert(0, sys.argv[1])
from {module} import {name}
from typing import Annotated
from annotated_types import Ge, Gt
from valgebra import Validator
above = Validator(Annotated[int, Gt({name}(1))])
from_one = Validator(Annotated[int, Ge(1)])
print(from_one.relation_to(above), from_one.is_valid(2), above.is_valid(2))
"""


@pytest.mark.parametrize(
    ("module", "name"), [("fractions", "Fraction"), ("decimal", "Decimal")]
)
def test_a_module_of_the_programs_own_under_a_standard_library_name_is_its_own(
    tmp_path: pathlib.Path, module: str, name: str
) -> None:
    """A class a shadowing module binds is the program's, not a value type.

    A `fractions.py` or `decimal.py` beside a program is imported under the
    standard library's name, and its class here compares as `5` and rounds as
    `0` and `1`. Read as the standard library's, `Gt` of it rounded to `Ge(1)`
    and `Ge(1)` read as below it, though `2` is in the one and not the other.
    The module is placed by where the import system loaded it from, so the
    class orders as unknown and no rule reads the pair, which a value refutes.
    Asked in a child, whose path the shadow heads.
    """
    (tmp_path / f"{module}.py").write_text(_SHADOW.format(name=name), encoding="utf-8")
    asked = subprocess.run(  # noqa: S603 -- fixed interpreter, in-repo program
        [
            sys.executable,
            "-I",
            "-c",
            _ASKED_UNDER_THE_SHADOW.format(module=module, name=name),
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        encoding="locale",
        timeout=120,
        check=False,
    )
    assert asked.stdout.split() == ["not_subset", "True", "False"], asked.stderr


class _CountedBound(str):
    """A bound that records every time its repr is taken."""

    __slots__ = ()
    reprs = 0

    def __repr__(self) -> str:
        type(self).reprs += 1
        return "<bound>"


def test_a_passing_check_builds_no_violation_message() -> None:
    """A membership answer costs nothing to explain until there is a failure.

    A violation names the bound it was measured against, and naming it takes the
    bound's `repr`. A value that *belongs* produces no violation, so that repr is
    never read — and building it anyway makes the cost of accepting a value scale
    with the size of the schema's operand rather than with the value.
    """
    bound = _CountedBound("m")
    schema = Validator(Annotated[str, at.Ge(bound)])

    _CountedBound.reprs = 0
    with pytest.raises(ValidationError, match="<bound>"):
        schema.validate("a")
    explained = _CountedBound.reprs
    assert explained, "the failure must name the bound, or the probe measures nothing"

    _CountedBound.reprs = 0
    for _ in range(100):
        assert schema.is_valid("z")
    assert _CountedBound.reprs == 0


def test_two_refinements_of_different_kinds_are_refuted_without_the_sets() -> None:
    """A refined list and a refined integer are disjoint whatever their bounds say.

    The constraint rule only ever *proves* -- one refinement is below another
    when its base is and it carries every constraint the wider one asks for --
    so alone it leaves a pair it cannot prove to the descriptor, which answers
    by building both sets. Disjointness is the one refutation that survives
    narrowing on both sides: a subset of the lists shares no value with a
    subset of the integers, so the kinds settle it and neither constraint
    matters.

    A predicate is the constraint nothing can see through, and it is the case
    that separates the two directions. A refutation stands on a value of the
    *subject*: the integer bound has one, so the pair refutes; the predicate
    may admit nothing at all, so the same pair the other way round stays
    undecided rather than claiming a value it cannot name.
    """
    counted = Validator(Annotated[list[int], at.MinLen(2)])
    positive = Validator(Annotated[int, at.Ge(0)])
    assert counted.relation_to(positive) == "not_subset"
    assert positive.relation_to(counted) == "not_subset"

    opaque = Validator(Annotated[list[int], at.Predicate(bool)])
    assert positive.relation_to(opaque) == "not_subset"
    assert opaque.relation_to(positive) == "undecided"

    # The constraint rule is still asked first, and still decides what it can.
    assert Validator(Annotated[list[int], at.MinLen(3)]).is_subtype_of(
        Annotated[list[int], at.MinLen(2)]
    )


def test_a_bounded_sequence_is_refuted_by_its_element_past_the_descriptor() -> None:
    """Sequences of disjoint elements share only the empty one, which a bound rules out.

    A homogeneous sequence is its element repeated, so two of them meet in the
    sequences of their elements' meet: `a* & b* = (a & b)*`. Elements that
    share no value leave `{}*`, which is not empty -- the empty sequence is in
    it, and in both sides -- so disjointness needs a length bound to rule that
    one value out. Then nothing is left.

    The descriptor decides the shallow pairs by building both sets, and gives
    up past a nesting depth; the rules answer from the elements alone whatever
    the depth, so the deep pairs move from undecided to refuted.
    """
    deep: object = int
    for _ in range(4):
        deep = list[deep]

    nested = Validator(Annotated[list[deep], at.MinLen(1)])
    assert nested.relation_to(Validator(list[str])) == "not_subset"

    frozen = Validator(Annotated[set[frozenset[int]], at.MinLen(1)])
    assert frozen.relation_to(Validator(set[str])) == "not_subset"

    # The bound is what makes the pair *disjoint*: without it the empty list
    # belongs to both, so their meet holds a value. (Either one is still not a
    # subtype of the other, on a value with an element in it -- a refutation
    # the element rule reaches without any of this.)
    assert intersection(Annotated[list[int], at.MinLen(1)], list[str]).is_empty()
    assert not intersection(list[int], list[str]).is_empty()

    # And elements that do share a value are not separated by any bound.
    assert not intersection(Annotated[list[int], at.MinLen(2)], list[int]).is_empty()


def test_a_sequence_with_no_bound_holds_the_empty_one_a_bound_leaves_out() -> None:
    """A sequence type carrying no length bound holds the empty sequence.

    That is a value of the subject the supertype's bound excludes, so the pair
    is refuted -- read off the two schemas rather than by building both sets,
    which is what the descriptor does with the same pair. The bound is asked of
    the supertype first: only a refinement carries one.

    A predicate is the constraint the descriptor will not read through, so the
    pairs below carrying one are the ones this answers rather than only answers
    sooner. The subject is read as a bare shape for the same reason in reverse:
    a constraint on the *subject* could exclude the empty sequence too, and
    then there is no value left to stand on.
    """
    lists = Validator(list[int])
    assert (
        lists.relation_to(Validator(Annotated[list[int], at.MinLen(2)])) == "not_subset"
    )
    assert (
        lists.relation_to(
            Validator(Annotated[list[int], at.MinLen(2), at.Predicate(bool)])
        )
        == "not_subset"
    )
    assert (
        Validator(set[int]).relation_to(
            Validator(Annotated[set[int], at.MinLen(1), at.Predicate(bool)])
        )
        == "not_subset"
    )

    # A shape whose prefix fixes an element holds no empty sequence, so there
    # is no such value and the bound it already meets proves the pair instead.
    assert Validator(tuple[int, int]).is_subtype_of(
        Annotated[tuple[int, ...], at.MinLen(2)]
    )

    # A bound of zero leaves the empty sequence in, so it refutes nothing.
    assert Validator(list[int]).is_subtype_of(Annotated[list[int], at.MinLen(0)])


def test_a_marker_is_read_however_its_type_keeps_its_names() -> None:
    """Which names a marker carries is its type's business, and asked once.

    The frontend reads a marker's names from its *type* and remembers the
    answer, so the four shapes below are the ones that reading can get wrong: a
    type whose names are slot descriptors, a slot that exists and is unset, a
    marker that keeps its value in a dictionary of its own, and a type that
    answers through `__getattr__` for names no dictionary holds. Two markers of
    one type carrying *different* names is the sharp one -- a remembered answer
    taken from the first would read the second as carrying nothing.

    Each double carries the vocabulary's module, the one a constraint is read
    off: `annotated_types` ships one of the four shapes, and the reading has to
    hold for a subclass that keeps its names another way.
    """

    class Hook:
        """Answers for `ge` and holds nothing."""

        __module__ = "annotated_types"

        def __getattr__(self, name: str) -> int:
            if name == "ge":
                return 3
            raise AttributeError(name)

    hooked = Validator(Annotated[int, Hook()])
    assert hooked.is_valid(3)
    assert not hooked.is_valid(2)

    class Slotted(at.BaseMetadata):
        __slots__ = ("ge",)

    # The class carries the descriptor and the instance never filled it, so
    # there is no bound to read and the annotation is its base. A subclass of
    # the vocabulary's base, as another library's marker is: one of the
    # vocabulary's own classes carrying nothing would be refused instead.
    assert Validator(Annotated[int, Slotted()]) == Validator(int)

    class Loose:
        """A marker whose value lives in its own dictionary, not its class."""

        __module__ = "annotated_types"

    lower = Loose()
    lower.ge = 5  # ty: ignore[missing-attribute]
    upper = Loose()
    upper.le = 9  # ty: ignore[missing-attribute]

    at_least = Validator(Annotated[int, lower])
    assert at_least.is_valid(5)
    assert not at_least.is_valid(4)
    # The same type, a different name: the second is not read through the first.
    at_most = Validator(Annotated[int, upper])
    assert at_most.is_valid(9)
    assert not at_most.is_valid(10)


# THEORY: a-refinement-narrows-its-base
# TRUST: Predicate refinements are opaque.
def test_a_refinement_is_its_base_narrowed_and_a_predicate_is_opaque() -> None:
    """A refinement is a subset of its base, and a predicate is a black box.

    Both halves are the same sentence read in two directions. A refinement is
    `{x in base | the constraints hold}`, so it is below its base whatever the
    constraints say -- including a predicate nothing can reason about, since a
    subset does not depend on *which* subset. And the base is not below the
    refinement, because that would need the predicate to hold of every value,
    which is the question a runtime validator declines rather than guesses at.

    A predicate is compared by the object carrying it. Two refinements over one
    predicate are one set and are decided so; two over separately written
    predicates that happen to agree are undecided, because deciding them means
    deciding whether two Python callables agree everywhere.
    """
    positive = at.Predicate(lambda value: value > 0)
    refined = Validator(Annotated[int, positive])

    assert refined.relation_to(int) == "subset"
    assert refined.is_subtype_of(int)
    # The other way is a question about the predicate, which is declined
    # rather than answered: `undecided` is not `not_subset`, and the
    # difference is what tells a caller the procedure did not look.
    assert Validator(int).relation_to(refined) == "undecided"

    # The same predicate object is the same set.
    assert refined.relation_to(Annotated[int, positive]) == "subset"
    assert refined.is_equivalent(Annotated[int, positive])
    # A second predicate that agrees on every value is still a second callable.
    twin = at.Predicate(lambda value: value > 0)
    assert refined.relation_to(Annotated[int, twin]) == "undecided"

    # And the narrowing is a set the walk reads, not only a relation.
    assert refined.is_valid(1)
    assert not refined.is_valid(0)
    assert not refined.is_valid("a")


class _Rules:
    """An object whose method is a predicate."""

    def short(self, value: list[int]) -> bool:
        """Accept a list of under two items."""
        return len(value) < 2


class _Spelled(list):
    """A list spelling Python 3.11's `Annotated` takes as its base.

    Python 3.11 reads a base's `__module__`, which a list does not carry and a class of
    its own does.
    """


def _read_anew(item: object, predicate: object) -> Validator:
    """Compile a list under a predicate from an annotation `typing` builds anew.

    Over a hashable base it hands back the first of two equal annotations, and a list is
    no key of its cache.
    """
    return Validator(Annotated[_Spelled([item, ...]), predicate])  # ty: ignore[invalid-type-form]


@pytest.mark.parametrize(
    ("owner", "name"),
    [
        pytest.param(_Rules(), "short", id="of-a-function"),
        pytest.param({1, 2}, "issuperset", id="of-a-builtin-type"),
        pytest.param([1], "__ne__", id="of-a-slot"),
    ],
)
def test_a_method_is_one_predicate_however_often_it_is_read(
    owner: object, name: str
) -> None:
    """Python builds a method at each reading; one of one object is one predicate."""
    assert getattr(owner, name) is not getattr(owner, name)
    ints, again, wider = (
        _read_anew(item, getattr(owner, name)) for item in (int, int, int | str)
    )
    assert ints == again
    assert ints.is_equivalent(again)
    assert ints.relation_to(wider) == "subset"
    assert wider.relation_to(ints) == "undecided"
    assert Validator({"a": ints}).relation_to({"a": again, "b?": int}) == "subset"
    first, second = (
        recursive(lambda x: _read_anew(x, getattr(owner, name))) for _ in range(2)
    )
    assert first.is_equivalent(second)
    # The same method of another object is another predicate.
    other = getattr(copy.copy(owner), name)
    assert ints.relation_to(_read_anew(int, other)) == "undecided"


def test_two_equal_instances_are_two_predicates() -> None:
    """A class's own `==` proves nothing: it may leave out a part its answer reads."""

    @dataclass(frozen=True)
    class Check:
        name: str
        run: Callable[[list[int]], bool] = field(compare=False)

        def __call__(self, value: list[int]) -> bool:
            return self.run(value)

    some = _read_anew(int, Check("length", bool))
    none = _read_anew(int, Check("length", lambda value: not value))
    assert some != none
    assert some.is_valid([1])
    assert not none.is_valid([1])
    assert some.relation_to(none) == "undecided"


def test_a_predicate_runs_once_per_value_the_fast_walk_reaches() -> None:
    """The slow path is paid once on the fast walk, and again by the probe.

    A predicate is a caller's own code, so how often it runs is part of what
    the page promises. The membership walk asks it once for each value it
    reaches and stops at the first failure. The explaining walk, on a union
    none of whose branches matched, re-walks the branches to find the one that
    descended furthest, and that pass asks the predicate again: in the caller's
    mode, so under `limit=1` a branch stops at its first failure, which is
    all the choice between branches reads. The counts here are the derivation,
    not a budget: one call from the deciding walk, and one from the branch walk
    for each value it reaches.
    """
    calls = {"n": 0}

    def positive(value: int) -> bool:
        calls["n"] += 1
        return value > 0

    refined = Validator(Annotated[int, at.Predicate(positive)])
    for ask in (
        lambda: refined.is_valid(-1),
        lambda: _refused(refined, -1),
        lambda: _refused(refined, -1, limit=1),
    ):
        calls["n"] = 0
        ask()
        assert calls["n"] == 1, "a refinement alone runs its predicate once"

    branches = Validator(union({"a": refined, "b": refined}, {"c": int}))
    value = {"a": -1, "b": -1}
    calls["n"] = 0
    assert branches.is_valid(value) is False
    assert calls["n"] == 1, "the fast walk stops at the first failing field"
    for limit, expected in ((None, 3), (1, 2)):
        calls["n"] = 0
        _refused(branches, value, limit=limit)
        # The deciding walk asks once and stops at `a`. The full report walks
        # the record branch whole, asking at `a` and at `b`; under `limit=1`
        # it stops at `a`, its first failure.
        assert calls["n"] == expected, (limit, calls["n"])


def test_a_refused_chain_runs_its_leaf_predicate_once() -> None:
    """A union with one branch left to walk explains that branch once.

    Under `positive | [T]` a list and an integer each leave one branch to walk,
    so a refused chain runs the leaf's predicate once in every mode. Deciding
    each level before explaining it ran the predicate once a level, and walked
    the levels below every level a report explained.
    """
    calls = {"n": 0}

    def positive(value: int) -> bool:
        calls["n"] += 1
        return value > 0

    chain = Validator(
        recursive(lambda t: union(Annotated[int, at.Predicate(positive)], [t]))
    )
    value: object = -1
    for _ in range(50):
        value = [value]
    for ask in (
        lambda: chain.is_valid(value),
        lambda: _refused(chain, value),
        lambda: _refused(chain, value, limit=1),
    ):
        calls["n"] = 0
        ask()
        assert calls["n"] == 1


def _refused(schema: Validator, value: object, *, limit: int | None = None) -> None:
    with pytest.raises(ValidationError):
        schema.validate(value, limit=limit)


class _Version:
    """A class of the caller's, ordered against itself alone."""

    def __init__(self, number: int) -> None:
        self.number = number

    def __ge__(self, other: object) -> bool:
        if isinstance(other, _Version):
            return self.number >= other.number
        return NotImplemented


_DAY = dt.date(2020, 1, 1)


# THEORY: a-refinement-narrows-its-base
@pytest.mark.parametrize(
    "bounded",
    [
        Annotated[dt.date, at.Ge(_DAY)],
        Annotated[dt.date, at.Gt(_DAY), at.Lt(dt.date(2030, 1, 1))],
        Annotated[dt.datetime, at.Gt(dt.datetime(2020, 1, 1, tzinfo=dt.UTC))],
        Annotated[dt.time, at.Le(dt.time(12))],
        Annotated[dt.timedelta, at.Gt(dt.timedelta(0))],
        Annotated[decimal.Decimal, at.Gt(0)],
        Annotated[decimal.Decimal, at.Ge(0), at.Le(100)],
        Annotated[uuid.UUID, at.Ge(uuid.UUID(int=0))],
        Annotated[_Version, at.Ge(_Version(3))],
    ],
)
def test_a_class_under_bounds_is_refuted_by_the_value_a_bound_gives(
    bounded: typing.Any,
) -> None:
    """The bound, or the value next to a strict one, is in the set and in no `str`."""
    assert Validator(bounded).relation_to(str) == "not_subset"
    assert Validator(list[bounded]).relation_to(list[str]) == "not_subset"
    record = {"at": bounded, "n": int}
    assert Validator(record).relation_to({"at": bounded, "n": str}) == "not_subset"


def test_a_class_under_bounds_that_name_no_value_stays_undecided() -> None:
    """No day lies between two days, and a predicate answers as it likes."""
    between = Annotated[dt.date, at.Gt(_DAY), at.Lt(dt.date(2020, 1, 2))]
    past = Annotated[dt.date, at.Gt(dt.date.max)]
    chosen = Annotated[dt.date, at.Ge(_DAY), at.Predicate(bool)]
    for schema in (between, past, chosen):
        assert Validator(schema).relation_to(str) == "undecided"


_BOUND_ON_DAYS = st.tuples(
    st.sampled_from((at.Ge, at.Gt, at.Le, at.Lt)), st.integers(min_value=0, max_value=6)
)


def _days_within(bounds: list[tuple[typing.Any, int]]) -> set[int]:
    keeps = {at.Ge: operator.ge, at.Gt: operator.gt, at.Le: operator.le}
    return {
        day
        for day in range(-9, 16)
        if all(keeps.get(kind, operator.lt)(day, number) for kind, number in bounds)
    }


# THEORY: a-refinement-narrows-its-base
@given(
    st.lists(_BOUND_ON_DAYS, min_size=1, max_size=3),
    st.lists(_BOUND_ON_DAYS, min_size=1, max_size=3),
)
def test_a_relation_of_bounded_days_is_the_one_of_their_days(
    ours: list[tuple[typing.Any, int]], theirs: list[tuple[typing.Any, int]]
) -> None:
    """Over drawn bounds, an answer given is the inclusion of the days they keep."""

    def bounded(bounds: list[tuple[typing.Any, int]]) -> typing.Any:
        marks = [kind(_DAY + dt.timedelta(days=number)) for kind, number in bounds]
        return Annotated[(dt.date, *marks)]

    mine, other = _days_within(ours), _days_within(theirs)
    told = Validator(bounded(ours)).relation_to(bounded(theirs))
    assert told in ("undecided", "subset" if mine <= other else "not_subset")
    below = Validator(bounded(ours)).relation_to(str)
    assert below in ("undecided", "not_subset" if mine else "subset")
    if any(kind in (at.Ge, at.Le) and number in mine for kind, number in ours):
        assert below == "not_subset"
