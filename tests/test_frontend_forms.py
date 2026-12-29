"""Forms the frontend reads as something other than what they say.

A schema is built from an annotation, and the failure that matters here is the
quiet one: a form read as a *different* schema rather than refused. A refusal a
caller sees is a message they act on; a schema that admits more than the
annotation names is a validator that passes what it was written to stop.

Each row below is a form whose reading can part from its meaning, with the
value that shows it, and beside it the form it must keep reading as it does.

Some rows carry a `ty: ignore`. A form read as something other than what it says
is often one a checker refuses outright, and the suppression marks that: the
annotation is deliberate, and what is asserted is the reading the frontend gives
it.
"""

from __future__ import annotations

import builtins
import collections.abc
import dataclasses
import enum
import functools
import subprocess
import sys
import typing
import warnings
from typing import Annotated, Literal

import annotated_types as at
import pytest

from valgebra import Regex, Validator, instance_of, intersection, nothing

if typing.TYPE_CHECKING:
    import types

#: PEP 814's frozen dict, which arrives in 3.15; `None` below it.
FROZENDICT = getattr(builtins, "frozendict", None)


class Yields(at.GroupedMetadata):
    """A marker carrying its constraints through the grouping protocol.

    `annotated_types` documents this as the way to write one: a marker that is
    several constraints answers `__iter__` with them, which is how `Interval`
    and `Len` are written. Reading a marker by attribute alone finds nothing on
    this one, and metadata this frontend does not recognize is ignored -- which
    leaves a schema admitting exactly what the marker was written to exclude.
    """

    def __iter__(self) -> typing.Iterator[object]:
        yield at.Ge(0)
        yield at.Lt(10)


class YieldsItself(at.GroupedMetadata):
    """A marker whose grouping never bottoms out."""

    def __iter__(self) -> typing.Iterator[object]:
        yield self


def test_a_parametrized_legacy_tuple_is_the_tuple_it_names() -> None:
    """`typing.Tuple[()]` is the empty tuple, as `tuple[()]` is.

    The two spell one type, and the legacy one carries an empty argument list
    where the *bare* alias carries none at all -- a difference `get_args` does
    not report, since it answers with an empty tuple for both.
    """
    legacy = Validator(typing.Tuple[()])
    native = Validator(tuple[()])
    assert legacy == native
    assert repr(legacy) == "tuple[()]"
    assert legacy.is_valid(()) is True
    assert legacy.is_valid((1,)) is False


def test_a_bare_legacy_alias_is_the_class_it_aliases() -> None:
    """The control the row above must not take with it."""
    assert Validator(typing.Tuple) == Validator(tuple)
    assert Validator(typing.Tuple).is_valid((1, 2)) is True
    assert Validator(typing.List) == Validator(list)
    assert Validator(typing.Dict) == Validator(dict)
    # And a parametrized legacy alias is its parametrization.
    assert Validator(typing.List[int]) == Validator(list[int])


def test_a_grouped_marker_carries_the_constraints_it_yields() -> None:
    """The documented way to write a marker of several constraints."""
    schema = Annotated[int, Yields()]
    assert Validator(schema).is_valid(5) is True
    assert Validator(schema).is_valid(-5) is False
    assert Validator(schema).is_valid(10) is False
    # And it is the same schema the constraints spell one at a time.
    assert Validator(schema) == Validator(Annotated[int, at.Ge(0), at.Lt(10)])


def test_the_grouped_markers_of_the_vocabulary_are_unmoved() -> None:
    """`Interval` and `Len` are grouped markers, and read as the ones they group."""
    interval = Validator(Annotated[int, at.Interval(ge=0, lt=10)])
    assert interval == Validator(Annotated[int, at.Ge(0), at.Lt(10)])
    assert interval.is_valid(0) is True
    assert interval.is_valid(10) is False
    length = Validator(Annotated[str, at.Len(1, 3)])
    assert length.is_valid("ab") is True
    assert length.is_valid("") is False
    assert length.is_valid("abcd") is False


# BOUND: MAX_GROUPING_DEPTH
def test_a_grouped_marker_that_never_bottoms_out_is_refused() -> None:
    """A marker yielding itself is refused rather than followed forever."""
    with pytest.raises(ValueError, match=r"nested too deeply|does not bottom out"):
        Validator(Annotated[int, YieldsItself()])


# BOUND: BY_PAIRS
def test_a_field_named_twice_is_refused() -> None:
    """One key cannot be required and optional at once.

    `{"a": int, "a?": str}` is two dict keys and one field name, so the record
    it names is a contradiction rather than a schema -- and building it gave a
    record admitting nothing, with no message saying why.
    """
    with pytest.raises(ValueError, match=r"declared twice|names the field"):
        Validator({"a": int, "a?": str})
    with pytest.raises(ValueError, match=r"declared twice|names the field"):
        Validator({"a?": str, "a": int})
    # A few names are compared in pairs and more through a table: either finds the
    # name wherever the two stand, and refuses no record of distinct names.
    for wide in range(1, 13):
        names = [f"k{at}" for at in range(wide)]
        assert Validator({**dict.fromkeys(names, int), "last?": int}).is_valid(
            dict.fromkeys(names, 1)
        )
        for name in names:
            with pytest.raises(ValueError, match=f'the key "{name}" is declared twice'):
                Validator({**dict.fromkeys(names, int), f"{name}?": int})


def test_a_record_naming_each_field_once_builds() -> None:
    """The control: the optional marker is part of the name, not a second one."""
    record = Validator({"a": int, "b?": str})
    assert record.is_valid({"a": 1}) is True
    assert record.is_valid({"a": 1, "b": "x"}) is True
    assert record.is_valid({"a": 1, "b": 2}) is False


def test_a_literal_of_a_type_is_refused() -> None:
    """`Literal[int]` names no constant, and is not the `int` schema."""
    with pytest.raises(
        (TypeError, ValueError, NotImplementedError), match=r"Literal|constant"
    ):
        Validator(Literal[int])  # ty: ignore[invalid-type-form]


def test_a_literal_of_a_constant_builds() -> None:
    """The control: the spellings the typing spec allows."""
    assert Validator(Literal[1]).is_valid(1) is True
    assert Validator(Literal["a"]).is_valid("a") is True
    assert Validator(Literal[None]).is_valid(None) is True  # noqa: PYI061
    assert Validator(Literal[b"x"]).is_valid(b"x") is True
    assert Validator(Literal[True]).is_valid(True) is True


def test_an_object_carrying_metadata_and_no_origin_is_a_value() -> None:
    """`__metadata__` alone is not an `Annotated` form.

    The dispatch read any object carrying `__metadata__` as `Annotated` and then
    asked it for `__origin__`, so an object without one failed with a bare
    `AttributeError`, a type the build never raises. It is read as every other
    object is: a value, admitting itself.
    """

    class Carrier:
        __metadata__ = (1,)

    carrier = Carrier()
    validator = Validator(carrier)
    assert validator.is_valid(carrier) is True
    assert validator.is_valid(Carrier()) is False


def test_a_typing_extensions_form_reads_as_its_typing_spelling() -> None:
    """`typing_extensions` spells a form with an object of its own before a release.

    On the floor that is `Unpack` and `ReadOnly`, and before 3.15
    `TypeAliasType`. Read
    against `typing` alone, the qualifier would be an unsupported form and the
    alias a literal of itself. Where a release spells the form in `typing` the
    two are one object, and this reads the same.
    """
    extensions = pytest.importorskip("typing_extensions")
    assert Validator(extensions.Never) == Validator(nothing)
    assert Validator(extensions.Any) == Validator(typing.Any)
    assert Validator(list[extensions.Any]).is_valid([1, "a"])
    for qualifier in (extensions.Required, extensions.NotRequired, extensions.ReadOnly):
        assert Validator(qualifier[int]) == Validator(int)
    ints = extensions.TypeAliasType("ints", list[int])
    assert Validator(ints) == Validator(list[int])
    tail = Validator(tuple[int, extensions.Unpack[tuple[str, ...]]])
    assert tail.is_valid((1, "a", "b"))
    assert not tail.is_valid((1, 2))
    for construct in (extensions.Self, extensions.LiteralString):
        with pytest.raises(NotImplementedError, match="typing construct"):
            Validator(construct)

    account = Validator(
        extensions.TypedDict(
            "Account",
            {"owner": extensions.Required[str], "balance": extensions.ReadOnly[int]},
            total=False,
        )
    )
    assert account.is_valid({"owner": "Ada"})
    assert not account.is_valid({"balance": 1})


#: A validator built on one thread while another imports `typing_extensions`,
#: with the interpreter switching threads as often as it can.
_BUILT_WHILE_IMPORTING = """
import sys
import threading
from typing import Literal

from valgebra import Validator

sys.setswitchinterval(1e-6)
importing = True


def build():
    while importing:
        Validator(Literal["a", 3])


thread = threading.Thread(target=build)
thread.start()
import typing_extensions as extensions

importing = False
thread.join()
assert Validator(extensions.ReadOnly[int]) == Validator(int)
assert Validator(extensions.TypeAliasType("Ints", list[int])) == Validator(list[int])
"""


def test_a_typing_extensions_form_read_while_the_module_imports_is_not_lost() -> None:
    """A module is in `sys.modules` before its body has run.

    A validator built on another thread while `typing_extensions` imports reads
    the module's forms half-defined, and a reader that kept the ones the body
    has not reached as absent would make `ReadOnly[int]` an unsupported form for
    the rest of the process. Run in a fresh interpreter, where the module is not
    yet loaded.
    """
    pytest.importorskip("typing_extensions")
    subprocess.run(  # noqa: S603 - this interpreter, a fixed script, no shell
        [sys.executable, "-c", _BUILT_WHILE_IMPORTING], check=True
    )


@pytest.mark.parametrize(
    ("module", "name"),
    [
        ("typing", "TypedDict"),
        ("typing", "NamedTuple"),
        ("typing_extensions", "TypedDict"),
        ("typing_extensions", "NamedTuple"),
    ],
)
def test_a_bare_typed_dict_or_named_tuple_is_refused(module: str, name: str) -> None:
    """The base a class is declared from is not a type, and not a literal either.

    Each is a function or a form at runtime, and read as a literal it admitted
    that one object and nothing a caller has. A checker reads `NamedTuple` as
    every named tuple class and refuses `TypedDict` as a type.
    """
    form = getattr(pytest.importorskip(module), name)
    with pytest.raises(NotImplementedError, match="the base a class is declared from"):
        Validator(form)


def test_the_unsupported_form_refusal_names_the_forms_it_reads() -> None:
    """The fallback lists what the dispatch reads, and each of those builds.

    A list leaving `frozenset` out, which `frozenset[int]` builds, tells a
    reader looking for the spelling that works that there is none.
    """
    with pytest.raises(
        NotImplementedError, match="the subscripted forms read"
    ) as caught:
        Validator(collections.abc.Mapping[str, int])
    listed = str(caught.value).split("the subscripted forms read are ")[1]
    for container in (list, set, frozenset, dict, tuple):
        assert container.__name__ in listed
        Validator(container[int] if container is not dict else dict[int, int])


def test_an_annotation_python_cannot_evaluate_raises_what_evaluating_it_raises() -> (
    None
):
    """A name the class's module does not define raises `NameError` at build.

    The class's annotations are resolved when the validator is built, as
    `docs/reference/api.md` says, so a name imported only under `TYPE_CHECKING` -- the
    name here, which is never defined -- is Python's error and not a refusal.
    """

    @dataclasses.dataclass
    class Price:
        amount: NeverDefined  # noqa: F821  # ty: ignore[unresolved-reference]

    with pytest.raises(NameError, match="NeverDefined"):
        Validator(Price)


def test_a_pattern_that_is_not_text_says_what_it_is() -> None:
    """A refusal names the marker it read, not a kind it guessed.

    The constructor refuses such a pattern, so the marker is made past it, as
    a subclass with a constructor of its own can make one.
    """
    marker = object.__new__(Regex)
    object.__setattr__(marker, "pattern", 123)
    with pytest.raises(NotImplementedError) as caught:
        Validator(Annotated[str, marker])
    assert "the pattern 123" in str(caught.value)
    assert "bytes" not in str(caught.value)


def test_a_frozenset_literal_is_refused_as_its_set_sibling_is() -> None:
    """`frozenset({int})` names a container of ints, and is not one.

    A set literal `{int}` is refused with a sentence naming `set[T]`, and so is
    its frozen sibling. Past every arm, the constant fallthrough would intern
    it: `Validator(frozenset({int}))` would build `Literal[frozenset({<class
    'int'>}))`, a schema admitting one frozen set of one type object and no
    other value. The annotation names a frozen set of integers, so the reading
    is not a narrower version of what was written -- it is a different set,
    and the schema a caller gets refuses every value they have.
    """
    with pytest.raises(NotImplementedError, match="write a frozen set as"):
        Validator(frozenset({int}))
    # The empty one is the same mistake with nothing inside it.
    with pytest.raises(NotImplementedError, match="write a frozen set as"):
        Validator(frozenset())
    # And the form it names builds, which is what the message points at.
    assert Validator(frozenset[int]).is_valid(frozenset({1, 2}))


@pytest.mark.skipif(FROZENDICT is None, reason="frozendict arrives in 3.15")
def test_a_frozen_dict_is_a_mapping_and_not_a_dict() -> None:
    """A `frozendict` value is a `Mapping`, and no schema that denotes dicts admits it.

    The record and mapping node denotes dicts, and a `frozendict` is not a
    `dict` subclass, so `dict[K, V]` and a record refuse one exactly as they
    refuse any other mapping; the `Mapping` atom is the `isinstance` check that
    admits it. `frozendict[K, V]` names a set of frozen dicts, a carrier the
    node set does not have, and is refused rather than read as `dict[K, V]`;
    the literal's refusal names the two schemas that admit a frozen dict.
    """
    assert FROZENDICT is not None
    with pytest.raises(
        NotImplementedError,
        match=r"no schema reads a frozen dict's keys: collections\.abc\.Mapping or "
        r"instance_of\(frozendict\) admits one whole",
    ):
        Validator(FROZENDICT(a=int))
    value = FROZENDICT(a=1)
    assert not Validator(dict[str, int]).is_valid(value)
    assert not Validator({"a": int}).is_valid(value)
    assert Validator(collections.abc.Mapping).is_valid(value)
    assert Validator(instance_of(FROZENDICT)).is_valid(value)
    with pytest.raises(NotImplementedError, match="unsupported typing form"):
        Validator(FROZENDICT[str, int])


def test_a_frozen_set_of_constants_is_still_a_value() -> None:
    """A frozen set *of constants* is a value, and stays one.

    The refusal above is about a frozen set holding types. One holding values
    is an ordinary constant -- a `Literal` argument is exactly this -- so
    refusing every frozen set would take a spelling the typing spec allows.
    """
    inside = Validator({"tags": frozenset[str]})
    assert inside.is_valid({"tags": frozenset({"a"})})


#: Forms the typing spec gives a meaning to, which no runtime value belongs to.
#:
#: Read as the fallback literal, each would denote the form object itself and
#: the schema would refuse every value without saying why. `docs/03` lists them
#: with the reason each has no set; this is the table that holds the page.
NO_SET: list[tuple[str, object]] = [
    ("a type variable", typing.TypeVar("T")),  # ty: ignore[invalid-legacy-type-variable]
    ("a parameter specification", typing.ParamSpec("P")),  # ty: ignore[invalid-paramspec]
    ("Final", typing.Final),
    ("ClassVar", typing.ClassVar),
    ("a tuple literal", (int, str)),
    ("a set literal", {int}),
    ("a frozen set literal", frozenset({int})),
]

NO_SET += [("Self", typing.Self), ("LiteralString", typing.LiteralString)]

if FROZENDICT is not None:
    # The dict literal's frozen sibling. A `frozendict` is not a `dict`, so it
    # misses the dict literal's arm and, without one of its own, would be read
    # as a constant: a schema admitting that one mapping of a type object.
    NO_SET += [("a frozen dict literal", FROZENDICT(a=int))]


@pytest.mark.parametrize(
    "form", [row[1] for row in NO_SET], ids=[row[0] for row in NO_SET]
)
def test_a_form_with_no_set_is_refused_rather_than_read_as_a_literal(
    form: object,
) -> None:
    """Refused at build, with a sentence, rather than silently denoting itself.

    The failure this pins is the quiet one: a schema that admits nothing and
    says nothing, reached by a caller who wrote a form the spec has a meaning
    for and this library does not.
    """
    with pytest.raises(NotImplementedError) as caught:
        Validator(form)
    assert len(str(caught.value)) > 40, caught.value


def test_a_generic_parametrization_of_a_user_class_is_refused() -> None:
    """A user `Generic[T]` erases its parameter, so the argument narrows nothing.

    Built as the class alone it would admit every instance whatever its
    parameter, which is a wider set than the annotation names.
    """
    T = typing.TypeVar("T")

    class Box(typing.Generic[T]):  # type: ignore[misc]
        pass

    with pytest.raises(NotImplementedError, match="unsupported typing form"):
        Validator(Box[int])


def test_an_unpack_outside_a_tuple_is_refused() -> None:
    """`Unpack[X]` binds element types into a tuple, so it has none alone."""

    class Fields(typing.TypedDict):
        a: int

    with pytest.raises(NotImplementedError, match="unpacks into the arguments"):
        Validator(typing.Unpack[Fields])


def test_a_bare_protocol_is_refused() -> None:
    """The base a protocol is declared from declares no member and names no set."""
    with pytest.raises(NotImplementedError, match="the base a protocol is declared"):
        Validator(typing.Protocol)


@typing.runtime_checkable
class Sized(typing.Protocol):
    """A protocol the decorator was applied to."""

    def __len__(self) -> int: ...


class InheritsTheMark(Sized, typing.Protocol):
    """A subclass protocol: it inherits the decorator's mark, not the decorator."""

    def __iter__(self) -> typing.Iterator[object]: ...


@typing.runtime_checkable
class CarriesTheMark(Sized, typing.Protocol):
    """The same subclass protocol, decorated itself."""

    def __iter__(self) -> typing.Iterator[object]: ...


def test_a_subclass_protocol_is_its_members_and_its_bases_decorated_or_not() -> None:
    """A subclass protocol reads its own members and its bases', whatever its mark.

    It inherits the attribute `@runtime_checkable` sets, and `isinstance`
    against it warns on 3.15 and raises from 3.20 -- which reaches nothing here,
    since nothing here asks `isinstance`. Under `-W error` a check against
    either class answers, with no warning, and the two read alike.
    """
    inherits = Validator(InheritsTheMark)
    carries = Validator(CarriesTheMark)
    assert inherits.is_equivalent(carries)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for schema in (inherits, carries):
            assert schema.is_valid([1])
            assert not schema.is_valid(1)
            assert not schema.is_valid(object())


@typing.runtime_checkable
class HoldsX(typing.Protocol):
    """A protocol with one data member."""

    x: int


@typing.runtime_checkable
class HoldsM(typing.Protocol):
    """A protocol with one method."""

    def m(self) -> int: ...


class XFromAHook:
    """An `x` a `__getattr__` hook serves, with nothing on the class to find."""

    def __getattr__(self, name: str) -> int:
        if name == "x":
            return 1
        raise AttributeError(name)


class MFromAHook:
    """An `m` a `__getattr__` hook serves, with nothing on the class to find."""

    def __getattr__(self, name: str) -> typing.Callable[[], int]:
        if name == "m":
            return lambda: 1
        raise AttributeError(name)


class XWhoseGetterRaises:
    """An `x` that is a property, whose getter raises an ordinary exception."""

    @property
    def x(self) -> int:
        raise RuntimeError("the getter fails")


class XInAnEmptySlot:
    """An `x` declared as a slot that no instance here assigns."""

    __slots__ = ("x",)


class NamesHoldsX(HoldsX):
    """A class naming the protocol as a base, and assigning no `x`."""


class XHoldsText:
    """An `x` that is present and holds a value outside `int`."""

    x = "text"


def test_a_protocol_admits_the_same_values_on_every_release() -> None:
    """A protocol reads each member by `getattr`, which every release answers alike.

    `isinstance` against a runtime-checkable protocol finds a member with
    `hasattr` on 3.11 and with `inspect.getattr_static` from 3.12, so
    a member a `__getattr__` hook serves, a getter that raises and an empty slot
    would each change sides at 3.12. The record reads the attribute the way an
    attribute access does: a hook serves it, a raising getter is no member, an
    empty slot is missing. And it reads what a member holds, so a present `x`
    outside `int` is refused, and an instance of a class naming the protocol as
    a base is a member only where it carries the members.
    """
    holds_x = Validator(HoldsX)
    holds_m = Validator(HoldsM)
    assert holds_x.is_valid(XFromAHook())
    assert holds_m.is_valid(MFromAHook())
    assert not holds_x.is_valid(XWhoseGetterRaises())
    assert not holds_x.is_valid(XInAnEmptySlot())
    # mypy and pyright refuse to construct the class, since it declares `x` and
    # assigns none; Python constructs it, and that instance is the point.
    unassigned = NamesHoldsX()
    assert not hasattr(unassigned, "x")
    assert not holds_x.is_valid(unassigned)
    assert not holds_x.is_valid(XHoldsText())


def test_a_cached_property_member_holds_what_its_function_returns() -> None:
    """A `functools.cached_property` is read through its function, as a property is.

    Read as a value it would be `anything`, dropping the type its function
    returns, which a static checker reads as a property's. An instance's
    first read calls the function and keeps what it returns, so that is what
    the attribute holds.
    """

    class Measured(typing.Protocol):
        @functools.cached_property
        def size(self) -> int: ...

    class HoldsInt:
        @functools.cached_property
        def size(self) -> int:
            return 3

    class HoldsText:
        @functools.cached_property
        def size(self) -> str:
            return "x"

    schema = Validator(Measured)
    assert repr(schema) == "object(size=int)"
    assert schema.is_valid(HoldsInt())
    assert not schema.is_valid(HoldsText())


def test_a_qualifier_is_unwrapped_wherever_it_is_written() -> None:
    """A field qualifier compiles the type it qualifies, inside a record or not.

    It survives hint resolution because field metadata is kept, so the frontend
    meets one at the top level too. Unwrapping is the reading in both places,
    which is what makes the two schemas equal rather than merely alike.
    """
    for qualifier in (typing.Required, typing.NotRequired):
        assert repr(Validator(qualifier[int])) == repr(Validator(int))
        assert Validator(qualifier[int]).is_valid(1)
        assert not Validator(qualifier[int]).is_valid("1")


def test_a_qualifier_nested_in_itself_is_read_as_the_one_qualifier() -> None:
    """`Required[Required[T]]` is an error the spec names, and names one record.

    A form the typing spec calls an error is read where it names one set, and a
    qualifier nested in itself says once what it says twice; `ReadOnly` says
    nothing about presence and nests the same way, from the release that spells
    it, which is what the guard is for.
    """

    class Twice(typing.TypedDict):
        a: typing.Required[typing.Required[int]]  # ty: ignore[invalid-type-form]
        b: typing.NotRequired[typing.NotRequired[int]]  # ty: ignore[invalid-type-form]

    class Once(typing.TypedDict):
        a: typing.Required[int]
        b: typing.NotRequired[int]

    assert Validator(Twice) == Validator(Once)
    if sys.version_info >= (3, 13):

        class Held(typing.TypedDict):
            a: typing.ReadOnly[typing.ReadOnly[int]]

        class Plain(typing.TypedDict):
            a: int

        assert Validator(Held) == Validator(Plain)


def test_a_union_of_one_member_is_that_member() -> None:
    """`Union[int]` is `int`: typing collapses it before the frontend sees it.

    Written through `getattr` because the linter rewrites the subscript into
    `int`, which is the very collapse this asserts and would leave the row
    asserting that `int` is `int`.
    """
    one = getattr(typing, "Union")[int]  # noqa: B009
    assert repr(Validator(one)) == "int"


def test_a_literal_of_an_int_subclass_denotes_the_value_it_was_given() -> None:
    """`Literal[Sub(1)]` is the subclass instance, not the integer beside it.

    The two are different sets -- neither admits the other's value -- and the
    repr is Python's repr of the constant, except where that repr is the
    integer's own: a subclass that does not override `__repr__` would render
    `Literal[1]`, which reads back as the integer, a different set with nothing
    to say so. It renders the subclass's name beside the value in angle
    brackets instead, a syntax error where it is read, as a render that cannot
    rebuild is.
    """

    class Plain(int):
        pass

    class Shown(int):
        def __repr__(self) -> str:
            return f"Shown({int(self)})"

    plain, integer = Validator(Literal[Plain(1)]), Validator(Literal[1])  # ty: ignore[invalid-type-form]
    assert plain.is_valid(Plain(1))
    assert not plain.is_valid(1)
    assert not integer.is_valid(Plain(1))
    # The repr of the subclass with no `__repr__` of its own would read back as
    # the integer, which is a different set, so it is marked.
    assert repr(plain) == "Literal[<Plain: 1>]"
    assert repr(integer) == "Literal[1]"
    # One that spells itself renders so, and reads back as what it is.
    assert repr(Validator(Literal[Shown(1)])) == "Literal[Shown(1)]"  # ty: ignore[invalid-type-form]


def test_a_named_tuple_prints_as_its_name_like_every_other_class() -> None:
    """`docs/03` says a class prints as its name, and a NamedTuple is one.

    A dataclass and a plain class print `DC` and `Plain`; a `NamedTuple`
    printed `intersection(tuple[int], NT)`. The schema is a meet either way --
    an `isinstance` beside a deep check of the fields -- and the renderer named
    the class for the dataclass shape only, because it looked for an attribute
    record and a NamedTuple's fields are positions. Two class forms, two
    renderings, and one rule on the page.
    """

    class Point(typing.NamedTuple):
        x: int
        y: str = "origin"

    assert repr(Validator(Point)) == "Point"
    # And the schema is the meet it was: the class *and* the field types.
    assert Validator(Point).is_valid(Point(1, "a"))
    assert not Validator(Point).is_valid((1, "a"))
    assert not Validator(Point).is_valid(Point(1, 2))  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]


def test_a_named_tuple_with_defaults_admits_the_value_the_default_builds() -> None:
    """A default is supplied by the constructor, not a field that may be absent.

    The tuple has every position whether the caller wrote it or not.
    """

    class Point(typing.NamedTuple):
        x: int
        y: str = "origin"

    schema = Validator(Point)
    assert schema.is_valid(Point(1))
    assert schema.is_valid(Point(1, "given"))


def test_a_dataclass_is_read_through_its_fields_however_it_is_declared() -> None:
    """A declaration changes how a class is built, not what it holds.

    `slots`, `frozen` and `KW_ONLY` each name the same set of values.
    """

    @dataclasses.dataclass(slots=True)
    class Slotted:
        a: int

    @dataclasses.dataclass(frozen=True)
    class Frozen:
        a: int

    assert Validator(Slotted).is_valid(Slotted(1))
    assert not Validator(Slotted).is_valid(Frozen(1))
    assert Validator(Frozen).is_valid(Frozen(1))


def test_a_keyword_only_marker_is_a_declaration_rather_than_a_field() -> None:
    """`KW_ONLY` says how the constructor takes its arguments, not what is held.

    It carries no value on an instance, so a schema naming it as a field would
    ask every value for an attribute none of them has.
    """

    @dataclasses.dataclass
    class KeywordOnly:
        a: int
        _: dataclasses.KW_ONLY
        b: str = "x"

    schema = Validator(KeywordOnly)
    assert schema.is_valid(KeywordOnly(1, b="y"))
    assert not schema.is_valid(KeywordOnly(1, b=2))  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
    assert "_" not in repr(schema)


#: A constraint over a literal whose constant cannot be asked it.
#:
#: The bare-kind rows beside them are already refused, and a literal is a value
#: *of* a kind -- so the two spellings are the same question and must get the
#: same answer.
LITERAL_MISFITS: list[tuple[str, object]] = [
    ("a length over an integer literal", Annotated[Literal[1], at.MinLen(1)]),
    ("a length over a boolean literal", Annotated[Literal[True], at.MaxLen(1)]),
    ("a length over a float literal", Annotated[Literal[1.5], at.MinLen(1)]),  # ty: ignore[invalid-type-form]
    ("an order over a string literal", Annotated[Literal["a"], at.Ge(0)]),
    ("an order over a bytes literal", Annotated[Literal[b"a"], at.Ge(0)]),
    ("a pattern over an integer literal", Annotated[Literal[1], Regex("a+")]),
    ("a divisor over a string literal", Annotated[Literal["a"], at.MultipleOf(2)]),
    # A union of them is the same question asked of each member: no member can
    # answer, so the union cannot either.
    (
        "a length over a union of integer literals",
        Annotated[Literal[1, 2], at.MinLen(1)],
    ),
]


@pytest.mark.parametrize(
    "form", [row[1] for row in LITERAL_MISFITS], ids=[row[0] for row in LITERAL_MISFITS]
)
def test_a_constraint_a_literal_cannot_answer_is_refused(form: object) -> None:
    """A literal is a value of a kind, and is asked what that kind can answer.

    `Annotated[int, MinLen(1)]` is refused because an integer has no length of
    its own: reading one raises, the walk reads a raise as a non-member, and the
    schema would leave every integer out and say nothing about why.
    `Annotated[Literal[1], MinLen(1)]` is the same schema one value narrower.

    The kind is the constant's, read from the pool where the constant lives.
    """
    with pytest.raises(NotImplementedError, match="values have no"):
        Validator(form)


class _Access(enum.IntFlag):
    READ = 4
    WRITE = 2


def test_a_length_is_refused_of_int_and_asked_of_a_class_that_writes_one() -> None:
    """An `int` has no length of its own, and a class deriving from it may.

    The refusal is of the marker over `int`, not a claim that the set is empty: a
    length asked of every value reaches a flag, whose length is the bits it sets.
    """
    for form in (Annotated[int, at.MinLen(1)], Annotated[bool | float, at.MaxLen(3)]):
        with pytest.raises(NotImplementedError, match="values have no length"):
            Validator(form)

    of_flags = Validator(Annotated[_Access, at.MinLen(2)])
    assert _Access.READ | _Access.WRITE in of_flags
    assert _Access.READ not in of_flags

    of_ints = intersection(int, Annotated[object, at.MinLen(2)])
    assert _Access.READ | _Access.WRITE in of_ints
    assert 6 not in of_ints
    assert not of_ints.is_empty()


def test_a_constraint_a_literal_can_answer_still_builds() -> None:
    """The refusal is about the kind, not about the form.

    A literal whose constant *can* be asked the constraint narrows exactly as
    its kind does: to the constant where it satisfies the bound, and to the
    empty set where it does not. Refusing every constrained literal would take
    a spelling that means something.
    """
    ok = Validator(Annotated[Literal["ab"], at.MinLen(1)])
    assert ok.is_valid("ab")
    assert not ok.is_valid("a")

    # The bound the constant misses is the empty set, and says so.
    missed = Validator(Annotated[Literal["ab"], at.MinLen(5)])
    assert missed.is_empty()
    assert not missed.is_valid("ab")

    # And the other families, each over a constant of the kind that answers it.
    assert Validator(Annotated[Literal[4], at.Ge(0)]).is_valid(4)
    assert Validator(Annotated[Literal[4], at.MultipleOf(2)]).is_valid(4)
    assert Validator(Annotated[Literal["ab"], Regex("a.")]).is_valid("ab")


class _Hue(enum.Enum):
    RED = "red"
    BLUE = "blue"


@pytest.mark.skipif(
    sys.implementation.name != "cpython", reason="the profile hook is CPython's"
)
@pytest.mark.parametrize(
    "form",
    [
        list[int],
        tuple[int, str],
        tuple[int, ...],
        int | str | None,
        Literal["a", 1],
        Literal[_Hue.RED, _Hue.BLUE],
        {"kind": Literal["a"], "at": tuple[int, int]},
    ],
    ids=repr,
)
def test_a_common_form_is_read_without_a_call_into_typing(form: object) -> None:
    # `typing.get_origin` and `get_args` are Python functions, and each costs more
    # than the node it is asked about.
    Validator(form)
    called: list[str] = []

    def hook(frame: types.FrameType, event: str, _: object) -> None:
        if event == "call":
            called.append(f"{frame.f_globals.get('__name__')}.{frame.f_code.co_name}")

    sys.setprofile(hook)
    try:
        Validator(form)
    finally:
        sys.setprofile(None)
    assert [name for name in called if name.startswith("typing.")] == []


def test_a_form_showing_the_class_of_an_alias_is_read_as_typing_reads_it() -> None:
    # `isinstance` believes the class an object shows, so `typing.get_origin` answers
    # for this one, and it is no constant of a `Literal`.
    class Shows:
        __class__ = property(lambda _: type(typing.List[int]))
        __origin__ = list

    shown = Shows()
    assert typing.get_origin(shown) is list
    with pytest.raises(NotImplementedError):
        Validator(Literal[shown])  # ty: ignore[invalid-type-form]
