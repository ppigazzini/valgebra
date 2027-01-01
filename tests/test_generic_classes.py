"""A generic record class applied to its arguments is read with them in place.

A generic `TypedDict`, dataclass or `NamedTuple` names a field's type with its
parameter, so an argument reaches what a member holds: `Box[int]` is a `Box`
whose field of type `T` holds an `int`. The runtime keeps the class, its
parameters and every base's arguments, and binds none of them into the hints
`typing` hands back, so the frontend binds them itself.

No `from __future__ import annotations` here: the classes are declared inside
the tests, and their annotations are read as the objects they name.
"""

import dataclasses
import sys
import types
import typing

import pytest

from valgebra import Validator

T = typing.TypeVar("T")
U = typing.TypeVar("U")


def test_a_generic_dataclass_applied_is_read_with_its_arguments_in_place() -> None:
    """`Box[int]` is a `Box` whose field of type `T` holds an `int`.

    The class's field types name its parameter, so the argument reaches what a
    member holds. A class deriving from an applied base reads the base's
    arguments off what it was written deriving from, however deep, and through a
    base that binds its own parameter to a form of another.
    """

    @dataclasses.dataclass
    class Box(typing.Generic[T]):
        item: T

    @dataclasses.dataclass
    class Listed(Box[list[U]], typing.Generic[U]):
        count: U

    @dataclasses.dataclass
    class Ints(Listed[int]):
        pass

    class Again(Ints):
        pass

    assert Validator(Box[int]) == Validator(Box[int])
    assert Validator(Box[int]) != Validator(Box[str])
    assert Validator(Box[int]).is_valid(Box(1))
    assert not Validator(Box[int]).is_valid(Box("one"))
    for derived in (Ints, Again):
        assert Validator(derived).is_valid(derived([1], 2))
        assert not Validator(derived).is_valid(derived(["one"], 2))  # ty: ignore[invalid-argument-type]
        assert not Validator(derived).is_valid(derived([1], "two"))  # ty: ignore[invalid-argument-type]
    assert Validator(list[Box[int]]).is_valid([Box(1)])


def test_a_generic_record_class_reads_its_parameters_or_refuses() -> None:
    """A parameter is bound by an argument or a base, or the class is refused.

    Written bare, a class whose field names a parameter with no default names
    no one set, and a class two bases reach under two arguments makes a field
    it declares two types; each is refused naming the class and the variable.
    Two bases declared over one `TypeVar` object are two scopes, each field
    read in its own.
    """

    @dataclasses.dataclass
    class Box(typing.Generic[T]):
        item: T

    @dataclasses.dataclass
    class Other(typing.Generic[T]):
        other: T

    @dataclasses.dataclass
    class Both(Box[int], Other[str]):
        pass

    @dataclasses.dataclass
    class OfInts(Box[int]):
        pass

    @dataclasses.dataclass
    class OfStrs(Box[str]):
        pass

    @dataclasses.dataclass
    class Twice(OfInts, OfStrs):  # ty: ignore[invalid-generic-class]
        pass

    with pytest.raises(
        NotImplementedError,
        match=r"is generic in .+, and its field .+ is declared with it",
    ):
        Validator(Box)
    assert Validator(Both).is_valid(Both("o", 1))
    assert not Validator(Both).is_valid(Both(1, "o"))  # ty: ignore[invalid-argument-type]
    with pytest.raises(
        NotImplementedError,
        match=r"through one base and to .* through another, so a field .* "
        r"declares with it names two types",
    ):
        Validator(Twice)


def test_a_type_variable_is_its_own_classs_parameter() -> None:
    """A class reusing the `TypeVar` its base is bound with has a parameter of its own.

    `Box[int]` closes `Box`'s `T`, and `IntBoxOf`'s `T` is another parameter,
    the same object in another scope: `IntBoxOf[str]` holds an `int` at `a`
    and a `str` at `b`. A dataclass redeclaring the base's field with its own
    parameter reads the field in its own scope -- the first class on the
    `__mro__` that annotates it, as `get_type_hints` reads it, so `Diamond`'s
    `a` is `Right`'s `U`, bound to `str` -- and a base applied to the
    parameters crossed binds them crossed.
    """

    class Box(typing.TypedDict, typing.Generic[T]):
        a: T

    class IntBoxOf(Box[int], typing.Generic[T]):
        b: T

    @dataclasses.dataclass
    class DBox(typing.Generic[T]):
        a: T

    @dataclasses.dataclass
    class DIntBoxOf(DBox[int], typing.Generic[T]):
        b: T

    @dataclasses.dataclass
    class Again(DBox[int], typing.Generic[T]):
        a: T  # ty: ignore[incompatible-attribute-override]

    class Pair(typing.TypedDict, typing.Generic[T, U]):
        first: T
        second: U

    class Crossed(Pair[U, T], typing.Generic[T, U]):
        pass

    @dataclasses.dataclass
    class Left(DBox[int]):
        pass

    @dataclasses.dataclass
    class Right(DBox[int], typing.Generic[U]):
        a: U  # ty: ignore[incompatible-attribute-override]

    @dataclasses.dataclass
    class Diamond(Left, Right[str]):
        pass

    boxed = Validator(IntBoxOf[str])
    assert boxed.is_valid({"a": 1, "b": "x"})
    assert not boxed.is_valid({"a": "x", "b": "x"})
    assert Validator(DIntBoxOf[str]).is_valid(DIntBoxOf(1, "x"))
    assert not Validator(DIntBoxOf[str]).is_valid(DIntBoxOf("x", "x"))  # ty: ignore[invalid-argument-type]
    assert Validator(Again[str]).is_valid(Again("x"))
    assert not Validator(Again[str]).is_valid(Again(1))
    assert Validator(Diamond).is_valid(Diamond("x"))
    assert not Validator(Diamond).is_valid(Diamond(1))  # ty: ignore[invalid-argument-type]
    assert Validator(Crossed[int, str]).is_valid({"first": "x", "second": 1})
    assert not Validator(Crossed[int, str]).is_valid({"first": 1, "second": "x"})


@pytest.mark.skipif(
    sys.version_info < (3, 13), reason="a type parameter's default is 3.13"
)
def test_a_parameter_left_out_takes_its_default() -> None:
    """A bare generic class is its defaults, as PEP 696 reads it."""
    if sys.version_info >= (3, 13):
        defaulted = typing.TypeVar("defaulted", default=int)

        @dataclasses.dataclass
        class Holder(typing.Generic[defaulted]):
            item: defaulted

        assert Validator(Holder) == Validator(Holder[int])
        assert not Validator(Holder).is_valid(Holder("one"))
        assert Validator(Holder[str]).is_valid(Holder("one"))


@pytest.mark.skipif(
    sys.version_info < (3, 13), reason="a type parameter's default is 3.13"
)
def test_a_class_written_bare_keeps_its_own_default() -> None:
    """A bare generic class takes no argument of the class whose field names it.

    A type variable is its class's own (PEP 696 reads a bare `Plain` as `Plain`
    with its default), and the classes of a module share one object for it. Read
    by the object, `Holds[int]`'s field `x: Plain` was `Plain[int]`, where a
    `list[Plain]` beside it was a list of `Plain[str]`.
    """
    extensions = pytest.importorskip("typing_extensions")
    default = extensions.TypeVar("default", default=str)

    class Plain(typing.TypedDict, typing.Generic[default]):
        a: default

    class Holds(typing.TypedDict, typing.Generic[default]):
        x: Plain
        many: list[Plain]
        own: Plain[default]

    @dataclasses.dataclass
    class Data(typing.Generic[default]):
        x: Plain

    holds = Validator(Holds[int])
    assert holds.is_valid({"x": {"a": "s"}, "many": [{"a": "s"}], "own": {"a": 1}})
    assert not holds.is_valid({"x": {"a": 1}, "many": [], "own": {"a": 1}})
    assert not holds.is_valid({"x": {"a": "s"}, "many": [], "own": {"a": "s"}})
    assert Validator(Data[int]).is_valid(Data({"a": "s"}))
    refused: typing.Any = {"a": 1}
    assert not Validator(Data[int]).is_valid(Data(refused))

    class Box(typing.TypedDict, typing.Generic[T]):
        a: T

    class Names(typing.TypedDict, typing.Generic[T]):
        x: Box

    with pytest.raises(NotImplementedError, match="Box is generic in T"):
        Validator(Names[int])


def test_a_default_written_as_a_string_is_refused() -> None:
    """A string default is a forward reference: PEP 696 makes it a type expression.

    Substituted into a field that is the parameter alone, it was the literal of
    its text, admitting the word and refusing every integer. It is refused as the
    same string written as the argument is, and the class applied to a type
    reads that type.
    """
    if sys.version_info >= (3, 13):
        worded = typing.TypeVar("worded", default="int")

        class ByDefault(typing.TypedDict, typing.Generic[worded]):
            a: worded

        @dataclasses.dataclass
        class Holder(typing.Generic[worded]):
            item: worded

        for unapplied in (ByDefault, Holder):
            with pytest.raises(NotImplementedError, match="forward reference"):
                Validator(unapplied)
        assert Validator(ByDefault[int]).is_valid({"a": 5})
        assert not Validator(ByDefault[int]).is_valid({"a": "int"})


@pytest.mark.skipif(
    sys.version_info < (3, 13), reason="a type parameter's default is 3.13"
)
def test_a_qualifier_as_a_default_is_refused() -> None:
    """A default reaches a field of the class left unapplied as an argument does.

    The runtime keeps the key a qualified default reaches as declared, and read
    as the item's own, the qualifier turned a required key optional and an
    optional one required. It is refused as the same qualifier written as the
    argument is, bare or under `Annotated`, and the class applied reads the
    argument.
    """
    if sys.version_info >= (3, 13):
        absent = typing.TypeVar(
            "absent",
            default=typing.NotRequired[int],  # ty: ignore[invalid-type-form]
        )
        present = typing.TypeVar(
            "present",
            default=typing.Annotated[typing.Required[int], "n"],  # ty: ignore[invalid-type-form]
        )

        class HoldsByDefault(typing.TypedDict, typing.Generic[absent]):
            a: absent

        class Optional(typing.TypedDict, typing.Generic[present], total=False):
            a: present

        @dataclasses.dataclass
        class Holder(typing.Generic[absent]):
            item: absent

        for unapplied in (HoldsByDefault, Optional, Holder):
            with pytest.raises(NotImplementedError, match="as the default of"):
                Validator(unapplied)
        assert not Validator(HoldsByDefault[int]).is_valid({})
        assert Validator(Optional[int]).is_valid({})


def test_a_qualifier_as_a_type_argument_is_refused() -> None:
    """A `TypedDict` qualifier qualifies an item where it is declared, and nowhere else.

    `Holds[NotRequired[int]]` names no type a checker accepts, and the runtime
    keeps `a` required; substituted into the field, the qualifier turned the key
    optional, and a dataclass applied to one dropped it. Read through
    `Annotated`, and refused alike where a base is written applied to one.
    """

    class Holds(typing.TypedDict, typing.Generic[T]):
        a: T

    @dataclasses.dataclass
    class DHolds(typing.Generic[T]):
        a: T

    class Derived(Holds[typing.NotRequired[int]]):  # ty: ignore[invalid-type-form]
        pass

    qualified = [
        typing.NotRequired[int],
        typing.Required[int],
        typing.Annotated[typing.NotRequired[int], "note"],  # ty: ignore[invalid-type-form]
    ]
    if sys.version_info >= (3, 13):
        qualified.append(typing.ReadOnly[int])
    applied = DHolds[typing.NotRequired[int]]  # ty: ignore[invalid-type-form]
    forms = [Holds[q] for q in qualified] + [applied, Derived]
    for form in forms:
        with pytest.raises(NotImplementedError, match="is a TypedDict qualifier"):
            Validator(form)
    assert Validator(Holds[int]).is_valid({"a": 1})
    assert not Validator(Holds[int]).is_valid({})


def test_a_class_applied_past_its_parameters_is_refused() -> None:
    """`tuple`'s own subscription takes any count, past what a class declares.

    A `NamedTuple` declaring no parameter is a `tuple` subclass, so `Point[str]`
    is a runtime alias whatever `Point` declares, and the argument reached no
    field: the validator was `Point`'s, and refused `Point("s")`. A surplus
    beside a parameter is refused alike, and the class bare reads as it did.
    """

    class Point(typing.NamedTuple):
        x: int

    class Pair(typing.NamedTuple, typing.Generic[T]):
        x: T

    surplus = types.GenericAlias(Pair, (int, str))
    for form, takes in (
        (Point[str], "Point takes no type argument, and is applied to 1"),
        (surplus, "Pair takes 1 type argument, and is applied to 2"),
    ):
        with pytest.raises(
            NotImplementedError, match="no field of it has a place for the rest"
        ) as refused:
            Validator(form)
        assert str(refused.value).startswith(takes)
    assert Validator(Point).is_valid(Point(1))
    assert Validator(Pair[int]).is_valid(Pair(1))
    assert not Validator(Pair[int]).is_valid(Pair("s"))


def test_a_class_binding_a_list_of_types_or_a_signature_is_refused() -> None:
    """A `TypeVarTuple` stands for a list of types, which no form here takes.

    `Row[int, str]` binds `shapes` to `(int, str)`, so its field is `tuple[int,
    str]`; read as one argument a parameter, it held `(1,)` and refused `(1,
    "a")`. The class applied, a class deriving from it applied, a dataclass
    alike, and a class over a `ParamSpec` applied are refused, as an alias
    declaring one is.
    """
    shapes = typing.TypeVarTuple("shapes")
    signature = typing.ParamSpec("signature")

    class Row(typing.TypedDict, typing.Generic[typing.Unpack[shapes]]):
        a: tuple[typing.Unpack[shapes]]

    class Derived(Row[int, str]):
        pass

    @dataclasses.dataclass
    class DRow(typing.Generic[typing.Unpack[shapes]]):
        a: tuple[typing.Unpack[shapes]]

    @dataclasses.dataclass
    class Hook(typing.Generic[signature]):
        call: typing.Callable[signature, int]

    for form in (Row[int, str], Row[int], Derived, DRow[int, str], Hook[[int]]):
        with pytest.raises(NotImplementedError, match="stands for a list of types"):
            Validator(form)


@pytest.mark.skipif(
    sys.version_info < (3, 13), reason="a type parameter's default is 3.13"
)
def test_a_default_naming_an_earlier_parameter_reads_its_binding() -> None:
    """A default may name a parameter before it, which its application binds.

    `Pairs[int]` binds `first` to `int`, and `second` to its default with
    `first` bound, `list[int]`, as PEP 696 reads it. `CPython` hands a base
    applied short back with the default as written, `Defaults[int, str,
    list[middle]]`, and the `middle` there is the one that base binds to `str`,
    not `middle`'s own default, `bytes`.
    """
    if sys.version_info >= (3, 13):
        first = typing.TypeVar("first")
        second = typing.TypeVar("second", default=list[first])

        class Pairs(typing.TypedDict, typing.Generic[first, second]):
            a: first
            b: second

        pairs = Validator(Pairs[int])
        assert pairs.is_valid({"a": 1, "b": [2]})
        assert not pairs.is_valid({"a": 1, "b": ["x"]})

        outer = typing.TypeVar("outer", default=int)
        middle = typing.TypeVar("middle", default=bytes)
        inner = typing.TypeVar("inner", default=list[middle])

        class Defaults(typing.TypedDict, typing.Generic[outer, middle, inner]):
            k: outer
            w: inner

        class Derived(Defaults[int, str]):
            pass

        derived = Validator(Derived)
        assert derived.is_valid({"k": 1, "w": ["s"]})
        assert not derived.is_valid({"k": 1, "w": [b"b"]})

        @dataclasses.dataclass
        class Same(typing.Generic[outer, middle, inner]):
            w: inner

        assert Validator(Same).is_valid(Same([b"b"]))
        assert not Validator(Same).is_valid(Same(["s"]))


def test_a_base_written_bare_takes_its_defaults() -> None:
    """`class Child(Base)` derives from `Base` at its defaults, as PEP 696 reads it.

    The default may name a parameter before it, and a `TypeVar` the two classes
    share is the child's own in the child and the base's in the base.
    """
    extensions = pytest.importorskip("typing_extensions")
    first = extensions.TypeVar("first", default=int)
    second = extensions.TypeVar("second", default=list[first])

    @dataclasses.dataclass
    class Base(typing.Generic[first, second]):
        a: first
        b: second

    @dataclasses.dataclass
    class Child(Base):
        c: str = ""

    @dataclasses.dataclass
    class Shares(Base, typing.Generic[first]):
        d: first

    # Below 3.12 `typing`'s own keeps no record of a base written bare.
    class Keys(extensions.TypedDict, typing.Generic[first, second]):
        a: first
        b: second

    class More(Keys):
        c: str

    refused: typing.Any = "x"
    assert Validator(Child).is_valid(Child(1, [2]))
    assert not Validator(Child).is_valid(Child(refused, [2]))
    assert not Validator(Child).is_valid(Child(1, [refused]))
    assert Validator(Shares[str]).is_valid(Shares(1, [2], "x"))
    assert not Validator(Shares[str]).is_valid(Shares(refused, [2], "x"))
    assert not Validator(Shares[str]).is_valid(Shares(1, [2], 3))
    assert Validator(More).is_valid({"a": 1, "b": [2], "c": ""})
    assert not Validator(More).is_valid({"a": "x", "b": [2], "c": ""})
    assert not Validator(More).is_valid({"a": 1, "b": ["x"], "c": ""})


def test_a_base_written_bare_with_no_default_is_refused_by_its_name() -> None:
    """PEP 484 reads the parameter as `Any`, which names no field's type."""

    @dataclasses.dataclass
    class Base(typing.Generic[T]):
        item: list[T]

    @dataclasses.dataclass
    class Child(Base):
        pass

    @dataclasses.dataclass
    class Shares(Base, typing.Generic[T]):
        own: T

    @dataclasses.dataclass
    class Free(typing.Generic[T]):
        count: int

    class Counts(Free):
        pass

    @dataclasses.dataclass
    class Applied(Base[T], typing.Generic[T]):
        pass

    for read, name in ((Child, "Child"), (Shares, "Shares"), (Shares[int], "Shares")):
        said = rf"{name} derives from Base, written bare, .*Base's T.*Base\[\.\.\.\]"
        with pytest.raises(NotImplementedError, match=said):
            Validator(read)
    with pytest.raises(NotImplementedError, match="Applied is generic in T"):
        Validator(Applied)
    # A parameter no field is declared with names nothing, so it is free.
    assert Validator(Counts).is_valid(Counts(1))


def test_a_generic_typeddict_and_named_tuple_applied_read_their_arguments() -> None:
    """A generic `TypedDict` and `NamedTuple` read as the dataclass does.

    A `TypedDict`'s bases are not on its `__mro__`, so a child's arguments are
    read off its original bases; a named tuple's positions hold what its
    parameters are applied to.
    """

    class Pair(typing.TypedDict, typing.Generic[T]):
        first: T

    class Named(Pair[int]):
        second: str

    class Point(typing.NamedTuple, typing.Generic[T]):
        x: T

    class Plain(typing.TypedDict):
        first: int

    assert Validator(Pair[int]) == Validator(Plain)
    assert Validator(Named).is_valid({"first": 1, "second": "a"})
    assert not Validator(Named).is_valid({"first": "1", "second": "a"})
    assert Validator(Point[int]).is_valid(Point(1))
    assert not Validator(Point[int]).is_valid(Point("1"))
