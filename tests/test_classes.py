import abc
import array
import collections
import dataclasses
import datetime as dt
import decimal
import enum
import fractions
import functools
import io
import itertools
import numbers
import pathlib
import platform
import random
import re
import subprocess
import sys
import textwrap
import types
import typing
import uuid
import zoneinfo
from collections.abc import Iterator
from typing import (
    Annotated,
    Literal,
    NamedTuple,
    NewType,
    Protocol,
    TypedDict,
    runtime_checkable,
)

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
    instance_of,
    intersection,
    nothing,
    recursive,
)


class User(TypedDict):
    name: str
    age: int


class PartialUser(TypedDict, total=False):
    nickname: str
    email: str


def test_typeddict_requires_all_keys_by_default() -> None:
    schema = Validator(User)
    assert schema.is_valid({"name": "Ada", "age": 36})
    assert not schema.is_valid({"name": "Ada"})
    assert not schema.is_valid({"name": "Ada", "age": "old"})


def test_typeddict_is_open_and_a_dict_literal_is_not() -> None:
    """A `TypedDict` denotes the set its own spec assigns it, which is open.

    `Validator(TD)` reads an annotation whose meaning is fixed elsewhere, and
    reading it as a narrower set is a deviation the class carries no mark of. The
    dict-literal form is this library's own spelling, and a schema written as a
    *shape* means that shape.
    """
    typed = Validator(User)
    assert typed.is_valid({"name": "Ada", "age": 36, "note": "extra"})
    # The keys it does name are still checked, and still required.
    assert not typed.is_valid({"name": "Ada", "note": "extra"})
    assert not typed.is_valid({"name": "Ada", "age": "old", "note": "extra"})

    shape = Validator({"name": str, "age": int})
    assert shape.is_valid({"name": "Ada", "age": 36})
    assert not shape.is_valid({"name": "Ada", "age": 36, "note": "extra"})


def test_typeddict_closed_and_extra_items_are_obeyed() -> None:
    """PEP 728's two markers say what a `TypedDict` allows besides the keys it names.

    Written as attributes on the class rather than through the keyword
    arguments, which `typing` takes from 3.15: the markers *are* those
    attributes, the spec says a runtime fills them, and a consumer reads them.
    The keywords themselves are read below, through each implementation that
    takes them.

    The default is open, and open over the string keys: a `TypedDict` relates
    to `Mapping[str, object]` and nothing wider.
    """

    class Shut(typing.TypedDict):
        a: int

    class Extra(typing.TypedDict):
        a: int

    class Plain(typing.TypedDict):
        a: int

    Shut.__closed__ = True  # type: ignore[attr-defined]
    Extra.__extra_items__ = str  # type: ignore[attr-defined]

    # `closed=True` leaves the declared keys alone and admits nothing else.
    assert Validator(Shut).is_valid({"a": 1})
    assert not Validator(Shut).is_valid({"a": 1, "x": 2})

    # `extra_items` types the rest rather than admitting anything.
    assert Validator(Extra).is_valid({"a": 1, "x": "s"})
    assert not Validator(Extra).is_valid({"a": 1, "x": 2})

    # No marker given is the spec's default, which is open.
    assert Validator(Plain).is_valid({"a": 1, "x": 2})

    # And the three are three different sets, which is what makes the markers
    # load bearing rather than decoration.
    assert Validator(Shut) != Validator(Plain)
    assert Validator(Extra) != Validator(Plain)


#: Each spelling PEP 728 gives a `TypedDict`, and the record literal it names.
PEP_728_SPELLINGS: dict[str, tuple[dict[str, object], dict[object, object]]] = {
    "unsaid": ({}, {"a": int, str: anything}),
    "closed=False": ({"closed": False}, {"a": int, str: anything}),
    "closed=True": ({"closed": True}, {"a": int}),
    "extra_items=None": ({"extra_items": None}, {"a": int, str: None}),
    "extra_items=int": ({"extra_items": int}, {"a": int, str: int}),
}


@pytest.mark.parametrize("implementation", ["typing", "typing_extensions"])
@pytest.mark.parametrize("spelling", PEP_728_SPELLINGS)
def test_a_typeddict_is_the_record_its_pep_728_spelling_names(
    implementation: str, spelling: str
) -> None:
    """Each implementation that takes the keywords is read as the spelling says.

    `typing` takes them from 3.15 and `typing_extensions` on every release, and
    each writes "no `extra_items` given" with a sentinel of its own: two objects
    before 3.15. Read against `typing`'s alone, `typing_extensions`' open default
    would be a record admitting exactly its sentinel, and `extra_items=None`,
    which says the extra values are `None`, no marker at all.
    """
    module = pytest.importorskip(implementation)
    if not hasattr(module, "NoExtraItems"):
        pytest.skip(f"{implementation} has no PEP 728 on this release")
    keywords, literal = PEP_728_SPELLINGS[spelling]
    record = module.TypedDict("Record", {"a": int}, **keywords)
    assert Validator(record) == Validator(literal)


@pytest.mark.parametrize("implementation", ["typing", "typing_extensions"])
def test_a_presence_qualifier_as_extra_items_is_refused(implementation: str) -> None:
    """A presence qualifier is no `extra_items`, which PEP 728 calls an error.

    "It is an error to use `Required[]` or `NotRequired[]` with `extra_items`."
    An extra key is never required, and the qualifier dropped read as the type
    it wraps. `ReadOnly` is admitted there, and read through.
    """
    module = pytest.importorskip(implementation)
    if not hasattr(module, "NoExtraItems"):
        pytest.skip(f"{implementation} has no PEP 728 on this release")
    for qualified in (typing.NotRequired[int], typing.Required[int]):
        record = module.TypedDict("Record", {"a": int}, extra_items=qualified)
        with pytest.raises(NotImplementedError, match="presence qualifier"):
            Validator(record)
    if hasattr(module, "ReadOnly"):
        read_only = module.TypedDict(
            "Record", {"a": int}, extra_items=module.ReadOnly[int]
        )
        assert Validator(read_only) == Validator({"a": int, str: int})


class _Coordinate(typing.TypedDict):
    """A class of this module, which an `extra_items` below names by a string."""

    x: int


@pytest.mark.parametrize("implementation", ["typing", "typing_extensions"])
def test_a_string_given_as_extra_items_is_the_type_it_names(
    implementation: str,
) -> None:
    """`extra_items` takes a type expression, and a string is one written as text.

    The runtime keeps the string as written. Read as the value it is, it was the
    literal of its text, admitting the word and refusing what it names; it is
    resolved as the class's own annotations are, in the module that defines it,
    and a subclass that says nothing reads its base's.
    """
    module = pytest.importorskip(implementation)
    if not hasattr(module, "NoExtraItems"):
        pytest.skip(f"{implementation} has no PEP 728 on this release")
    counts = module.TypedDict("Counts", {"total": int}, extra_items="int | None")
    more = type(counts)("More", (counts,), {"__annotations__": {}})
    for record in (counts, more):
        assert Validator(record).is_valid({"total": 1, "apples": 3})
        assert Validator(record).is_valid({"total": 1, "apples": None})
        assert not Validator(record).is_valid({"total": 1, "apples": "int | None"})
    points = module.TypedDict("Points", {"total": int}, extra_items="_Coordinate")
    assert Validator(points).is_valid({"total": 1, "p": {"x": 1}})
    assert not Validator(points).is_valid({"total": 1, "p": "_Coordinate"})
    assert Validator(points) == Validator({"total": int, str: _Coordinate})


@pytest.mark.parametrize("implementation", ["typing", "typing_extensions"])
def test_extra_items_is_read_where_its_class_is_written(
    monkeypatch: pytest.MonkeyPatch, implementation: str
) -> None:
    """`extra_items` is an annotation of the class that gives it, as a field is.

    A name quoted inside a form is a string annotation as a name quoted whole is,
    and a parameter of the class takes its argument there as it does in a field:
    applied, given by the class deriving from it, or by its default. A class
    written bare over a parameter with none names no one type.
    """
    module = pytest.importorskip(implementation)
    if not hasattr(module, "NoExtraItems"):
        pytest.skip(f"{implementation} has no PEP 728 on this release")
    head = f"import {implementation} as m\nfrom typing import Generic\n"
    rows = _module(
        monkeypatch,
        "extra_rows",
        f"{head}T = m.TypeVar('T')\nD = m.TypeVar('D', default=int)\n"
        "class Ids(m.TypedDict, extra_items=list['Later']):\n    a: int\n"
        "class Kept(m.TypedDict, extra_items=m.ReadOnly['Later']):\n    a: int\n"
        "class Bag(m.TypedDict, Generic[T], extra_items=T):\n    a: int\n"
        "class Quoted(m.TypedDict, Generic[T], extra_items='T'):\n    a: int\n"
        "class Ints(Bag[int]):\n    pass\n"
        "class Lists(m.TypedDict, Generic[D], extra_items=list[D]):\n    a: int\n"
        "Later = bytes\n",
    )
    users = _module(
        monkeypatch,
        "extra_users",
        f"{head}import extra_rows\nT = m.TypeVar('T')\nLater = str\n"
        "class Below(extra_rows.Ids):\n    b: 'Later'\n"
        "class Holds(extra_rows.Bag[list[T]], Generic[T]):\n    b: T\n",
    )
    for record, extra in [
        (rows.Ids, list[bytes]),
        (rows.Kept, bytes),
        (rows.Bag[int], int),
        (rows.Quoted[int], int),
        (rows.Ints, int),
        (rows.Lists, list[int]),
        (rows.Lists[str], list[str]),
    ]:
        assert Validator(record) == Validator({"a": int, str: extra}), record
    assert Validator(users.Below) == Validator({"a": int, "b": str, str: list[bytes]})
    assert Validator(users.Holds[str]) == Validator(
        {"a": int, "b": str, str: list[str]}
    )
    with pytest.raises(NotImplementedError, match="its extra_items is declared with"):
        Validator(rows.Bag)


def _module(
    monkeypatch: pytest.MonkeyPatch, name: str, source: str
) -> types.ModuleType:
    """Load `source` as the module `name` until the test ends."""
    made = types.ModuleType(name)
    monkeypatch.setitem(sys.modules, name, made)
    exec(  # noqa: S102 -- the source is a literal of this file
        compile(source, name, "exec", dont_inherit=True), made.__dict__
    )
    return made


#: Each way a field names `Id`, and what the field holds where `Id` is `int`.
_FIELDS_NAMING_ID: dict[str, tuple[str, object]] = {
    "Id": ("Id", int),
    "'Id'": ("'Id'", int),
    "'list[Id]'": ("'list[Id]'", list[int]),
    "'Id | None'": ("'Id | None'", int | None),
    "list['Id']": ("list['Id']", list[int]),
    "dict[str, 'Id']": ("dict[str, 'Id']", dict[str, int]),
    "Optional['Id']": ("Optional['Id']", int | None),
    "Annotated['Id', lambda x: x > 0]": (
        "Annotated['Id', lambda x: x > 0]",
        Annotated[int, lambda x: x > 0],
    ),
}


@pytest.mark.parametrize("implementation", ["typing", "typing_extensions"])
@pytest.mark.parametrize("postponed", ["", "from __future__ import annotations\n"])
@pytest.mark.parametrize("field", _FIELDS_NAMING_ID)
def test_an_inherited_field_is_read_in_the_module_that_declares_it(
    monkeypatch: pytest.MonkeyPatch, implementation: str, postponed: str, field: str
) -> None:
    """A `TypedDict`'s inherited field means what it means in its own module.

    The runtime copies the base's annotations into the class that derives from
    it, text and all, and `typing.get_type_hints` reads the text in that class's
    module: a record of two modules that bind `Id` apart asked the base's
    identifier for a string. A child that writes the field itself is read in its
    own module.
    """
    pytest.importorskip(implementation)
    if (
        sys.version_info < (3, 12)
        and implementation == "typing"
        and not postponed
        and not field.startswith(("Id", "'"))
    ):
        pytest.skip("3.11's typing records neither the bases nor the module")
    written, held = _FIELDS_NAMING_ID[field]
    head = (
        f"{postponed}from typing import Annotated, Optional\n"
        f"from {implementation} import TypedDict\n"
    )
    rows = _module(
        monkeypatch,
        "fields_rows",
        f"{head}Id = int\nclass Row(TypedDict):\n    field: {written}\n",
    )
    users = _module(
        monkeypatch,
        "fields_users",
        f"{head}import fields_rows\nId = str\n"
        "class User(fields_rows.Row):\n    name: Id\n"
        "class Below(User):\n    other: 'Id'\n"
        "class Again(Below):\n    field: 'Id'\n",
    )
    values = [1, 0, "s", None, [1], ["s"], {"k": 1}, {"k": "s"}]
    for value in values:
        admitted = Validator(held).is_valid(value)
        assert Validator(rows.Row).is_valid({"field": value}) is admitted, value
        for child in (users.User, users.Below):
            record = {"field": value, "name": "ada", "other": "o"}
            assert Validator(child).is_valid(record) is admitted, (child, value)
    again = {"field": "s", "name": "ada", "other": "o"}
    assert Validator(users.Again).is_valid(again)
    assert not Validator(users.Again).is_valid(again | {"field": 1})


@pytest.mark.parametrize("implementation", ["typing", "typing_extensions"])
@pytest.mark.parametrize("postponed", ["", "from __future__ import annotations\n"])
def test_an_inherited_field_names_the_parameter_of_its_own_class(
    monkeypatch: pytest.MonkeyPatch, implementation: str, postponed: str
) -> None:
    """A base's `T` is the base's, whatever the class deriving from it calls `T`.

    A name of a type parameter resolves in the class that declares it, so a
    child declaring a `T` of its own gives the base's the argument it was
    written with, and a child declaring none still finds it.
    """
    pytest.importorskip(implementation)
    head = (
        f"{postponed}from typing import Generic, TypeVar\n"
        f"from {implementation} import TypedDict\n"
        "T = TypeVar('T')\n"
    )
    _module(
        monkeypatch,
        "parameter_rows",
        f"{head}class Box(TypedDict, Generic[T]):\n"
        "    item: 'T'\n    items: 'list[T]'\n",
    )
    users = _module(
        monkeypatch,
        "parameter_users",
        f"{head}import parameter_rows\ndel T\nU = TypeVar('T')\n"
        "class Plain(parameter_rows.Box[int]):\n    name: str\n"
        "class Named(parameter_rows.Box[int], Generic[U]):\n    name: 'U'\n",
    )
    for record in (users.Plain, users.Named[str]):
        assert Validator(record) == Validator(
            {"item": int, "items": list[int], "name": str, str: anything}
        )


@pytest.mark.skipif(sys.version_info < (3, 12), reason="a class with type parameters")
@pytest.mark.parametrize("postponed", ["", "from __future__ import annotations\n"])
def test_a_class_with_type_parameters_lends_no_scope_to_the_class_below(
    monkeypatch: pytest.MonkeyPatch, postponed: str
) -> None:
    """`class Box[T]` binds `T` in its own body alone, quoted or postponed."""
    _module(
        monkeypatch,
        "scope_rows",
        f"{postponed}from typing import TypedDict\n"
        "class Box[T](TypedDict):\n    item: 'T'\n    items: list['T']\n",
    )
    users = _module(
        monkeypatch,
        "scope_users",
        f"{postponed}import scope_rows\n"
        "class Plain(scope_rows.Box[int]):\n    name: str\n"
        "class Named[T](scope_rows.Box[int]):\n    name: 'T'\n",
    )
    for record in (users.Plain, users.Named[str]):
        assert Validator(record) == Validator(
            {"item": int, "items": list[int], "name": str, str: anything}
        )


@pytest.mark.parametrize("implementation", ["typing", "typing_extensions"])
def test_a_typeddict_inherits_the_keys_its_base_does_not_name(
    implementation: str,
) -> None:
    """A subclass says what its base says about the keys neither names.

    The spec's open default holds "except when inheriting from another
    TypedDict that is not open". The runtime writes `closed` and `extra_items`
    on the class that gave them, so a subclass carries neither of its own, and
    reading the class alone read it open.
    """
    module = pytest.importorskip(implementation)
    if not hasattr(module, "NoExtraItems"):
        pytest.skip(f"{implementation} has no PEP 728 on this release")
    shut = module.TypedDict("Shut", {"a": int}, closed=True)
    typed = module.TypedDict("Typed", {"a": int}, extra_items=str)
    reopened = type(shut)("Reopened", (shut,), {"__annotations__": {}}, closed=False)
    for base, extra, admitted in [
        (shut, "x", False),
        (typed, "x", True),
        (typed, 1, False),
    ]:
        child = type(base)("Child", (base,), {"__annotations__": {"b": int}})
        grandchild = type(base)("Grandchild", (child,), {"__annotations__": {}})
        for record in (child, grandchild):
            value = {"a": 1, "b": 2, "extra": extra}
            assert Validator(record).is_valid(value) is admitted, (record, extra)
        # The keys the classes name are read whatever the tail is.
        assert Validator(child).is_valid({"a": 1, "b": 2})
        assert not Validator(child).is_valid({"a": 1})
    # A class that says `closed=False` itself is open, whatever its base says.
    assert Validator(reopened).is_valid({"a": 1, "extra": object()})


#: The keywords of each PEP 728 spelling of `Out` below, and the two links of
#: the chain through it: `In` against `Out`, and `Out` against `Args`.
CHAIN_THROUGH_OUT: dict[str, tuple[dict[str, object], str, str]] = {
    "unsaid": ({}, "subset", "not_subset"),
    "closed=True": ({"closed": True}, "not_subset", "subset"),
    "extra_items=bool": ({"extra_items": bool}, "not_subset", "subset"),
}


# THEORY: records-maps-and-structs
@pytest.mark.parametrize("implementation", ["typing", "typing_extensions"])
@pytest.mark.parametrize("spelling", CHAIN_THROUGH_OUT)
def test_a_chain_of_typeddicts_forgets_no_key(
    implementation: str, spelling: str
) -> None:
    """A key one record of a chain leaves unnamed keeps the value it holds.

    `In` names `debug` a `str`, `Out` leaves it unnamed, and `Args` names it an
    optional `bool`. Were `In` within `Out` and `Out` within `Args`, a dict whose
    `debug` is a `str` would be within `Args`, which refuses it: a checker that
    forgets the key at the first link and reads it absent at the second accepts
    both. A key a record does not name reads its tail [Cas23, Def. 4.6], and a
    record is below another a key at a time [Cas23, (19)], so one link fails
    whatever `Out`'s tail is. An open `Out` holds a `debug` of any type and is
    not within `Args`; an `Out` whose tail refuses a `str` does not hold `In`.
    `In` is closed, so `debug` is the one key either link can fail on.
    """
    module = pytest.importorskip(implementation)
    if not hasattr(module, "NoExtraItems"):
        pytest.skip(f"{implementation} has no PEP 728 on this release")
    keywords, in_out, out_args = CHAIN_THROUGH_OUT[spelling]
    in_ = module.TypedDict("In", {"host": str, "port": int, "debug": str}, closed=True)
    out = module.TypedDict("Out", {"host": str, "port": int}, **keywords)
    args = module.TypedDict(
        "Args", {"host": str, "port": int, "debug": typing.NotRequired[bool]}
    )
    assert Validator(in_).relation_to(Validator(out)) == in_out
    assert Validator(out).relation_to(Validator(args)) == out_args
    assert Validator(in_).relation_to(Validator(args)) == "not_subset"
    forgotten = {"host": "localhost", "port": 80, "debug": "Oops!"}
    assert Validator(in_).is_valid(forgotten)
    assert Validator(out).is_valid(forgotten) is (in_out == "subset")
    assert not Validator(args).is_valid(forgotten)


def test_typeddict_total_false_makes_keys_optional() -> None:
    schema = Validator(PartialUser)
    assert schema.is_valid({})
    assert schema.is_valid({"email": "a@b.c"})
    assert schema.is_valid({"email": "a@b.c", "nickname": "ada"})
    assert not schema.is_valid({"email": 1})  # checked when present


def test_typeddict_required_marker_within_total_false() -> None:
    class Part(TypedDict, total=False):
        nickname: str
        email: typing.Required[str]

    schema = Validator(Part)
    assert schema.is_valid({"email": "a@b.c"})
    assert not schema.is_valid({"nickname": "ada"})  # email is required


@dataclasses.dataclass
class Point:
    x: int
    y: int


def test_dataclass_checks_instance_and_attributes() -> None:
    assert Validator(Point).is_valid(Point(1, 2))
    assert not Validator(Point).is_valid(Point(1, "y"))  # ty: ignore[invalid-argument-type]
    assert not Validator(Point).is_valid({"x": 1, "y": 2})


def test_dataclass_attribute_failure_reports_the_path() -> None:
    with pytest.raises(ValidationError) as info:
        Validator(Point).validate(Point(1, "y"))  # ty: ignore[invalid-argument-type]
    assert info.value.code == "int_type"
    assert info.value.path == ("y",)


def test_a_class_that_is_no_dataclass_leaves_dataclasses_unimported() -> None:
    """A schema naming classes and no dataclass never imports `dataclasses`.

    Whether a class is a dataclass is read off the attribute
    `dataclasses.is_dataclass` reads, so the module is not imported to ask it.
    Its import pulls `inspect`, `copy` and `functools` in with it, and every
    later collection walks the tracked objects they leave behind, in a program
    that may never have asked for any of them. Asked in a fresh interpreter,
    because the suite itself has imported the module long before this runs.
    """
    program = textwrap.dedent(
        """
        import sys
        import valgebra
        class Plain:
            pass
        class Annotated:
            x: int
        valgebra.Validator(Plain)
        valgebra.Validator(list[Plain] | dict[str, Annotated])
        print("dataclasses" in sys.modules)
        """
    )
    result = subprocess.run(  # noqa: S603 -- fixed interpreter, in-repo program
        [sys.executable, "-I", "-c", program],
        capture_output=True,
        text=True,
        encoding="locale",
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["False"], result.stdout


class Pair(NamedTuple):
    a: int
    b: str


def test_namedtuple_is_a_deep_instance_check() -> None:
    assert Validator(Pair).is_valid(Pair(1, "x"))
    assert not Validator(Pair).is_valid(Pair(1, 2))  # ty: ignore[invalid-argument-type]
    assert not Validator(Pair).is_valid((1, "x"))


class Color(enum.Enum):
    RED = 1
    GREEN = 2


def test_enum_accepts_its_members() -> None:
    assert Validator(Color).is_valid(Color.RED)
    assert Validator(Color).is_valid(Color.GREEN)
    assert not Validator(Color).is_valid(1)


@runtime_checkable
class Sized(Protocol):
    def __len__(self) -> int: ...


def test_runtime_checkable_protocol() -> None:
    assert Validator(Sized).is_valid([1, 2])
    assert Validator(Sized).is_valid("abc")
    assert not Validator(Sized).is_valid(5)


class NotRuntime(Protocol):
    def __len__(self) -> int: ...


def test_a_protocol_reads_the_same_with_or_without_its_decorator() -> None:
    """The decorator lets `isinstance` answer, and nothing here asks it."""
    assert Validator(NotRuntime).is_equivalent(Validator(Sized))
    assert Validator(NotRuntime).is_valid([1, 2])
    assert not Validator(NotRuntime).is_valid(5)


def test_a_protocol_relates_as_the_record_of_its_members() -> None:
    """A protocol is the record of its members, so it relates as records do.

    A dataclass declaring the member with a narrower type is below it -- over
    values, so a `bool` field is below an `int` member, which a static checker
    refuses by invariance. A protocol with more members is below one with
    fewer, and not the other way. An integer carries no `x`: no rule reads
    `int`'s own namespace, and `0`, which has no such attribute, refutes the pair.
    A subclass of `int` may declare one, so the two share a value, and whether an
    integer is outside the protocol is left open.
    """

    @runtime_checkable
    class HasX(Protocol):
        x: int

    class HasXY(HasX, Protocol):
        y: str

    @dataclasses.dataclass
    class Flag:
        x: bool

    @dataclasses.dataclass
    class Point:
        x: int
        y: str

    assert Validator(Flag).relation_to(Validator(HasX)) == "subset"
    assert Validator(Point).relation_to(Validator(HasXY)) == "subset"
    assert Validator(HasXY).relation_to(Validator(HasX)) == "subset"
    assert Validator(HasX).relation_to(Validator(HasXY)) == "not_subset"
    assert Validator(HasX).relation_to(Validator(Flag)) == "not_subset"
    assert Validator(int).relation_to(Validator(HasX)) == "not_subset"
    assert Validator(int).relation_to(complement(Validator(HasX))) == "undecided"


UserId = NewType("UserId", int)


def test_newtype_validates_its_supertype() -> None:
    assert Validator(UserId).is_valid(5)
    assert not Validator(UserId).is_valid("x")


@pytest.mark.skipif(sys.version_info < (3, 12), reason="PEP 695 type aliases")
def test_pep695_type_alias_delegates_to_value() -> None:
    int_list = typing.TypeAliasType("int_list", list[int])
    assert Validator(int_list).is_valid([1, 2, 3])
    assert not Validator(int_list).is_valid([1, "x"])


class BoundedUser(TypedDict):
    name: str
    age: Annotated[int, at.Ge(0)]


def test_typeddict_field_refinement_is_enforced() -> None:
    # A refinement on a field must constrain the field, not be dropped: the
    # Annotated metadata has to survive hint resolution.
    schema = Validator(BoundedUser)
    assert schema.is_valid({"name": "Ada", "age": 36})
    assert not schema.is_valid({"name": "Ada", "age": -5})
    assert "Ge(0)" in repr(schema)


@dataclasses.dataclass
class BoundedPoint:
    x: Annotated[int, at.Ge(0)]


def test_dataclass_field_refinement_is_enforced() -> None:
    schema = Validator(BoundedPoint)
    assert schema.is_valid(BoundedPoint(1))
    assert not schema.is_valid(BoundedPoint(-1))


class BoundedPair(NamedTuple):
    n: Annotated[int, at.Ge(0)]


def test_namedtuple_field_refinement_is_enforced() -> None:
    schema = Validator(BoundedPair)
    assert schema.is_valid(BoundedPair(1))
    assert not schema.is_valid(BoundedPair(-1))


@dataclasses.dataclass
class Node:
    value: int
    nxt: "Node | None" = None


def test_recursive_dataclass_is_rejected_not_crashed() -> None:
    # A class whose own type appears in a field is recursive; it must be written
    # with recursive. Compiling it directly is rejected cleanly, never crashing,
    # and where the class is reached again rather than at the depth bound.
    with pytest.raises(
        NotImplementedError, match="reached again while its own fields are being built"
    ):
        Validator(Node)


T = typing.TypeVar("T")


@dataclasses.dataclass
class Box(typing.Generic[T]):
    item: T


@dataclasses.dataclass
class Chain(typing.Generic[T]):
    item: T
    nxt: "Chain[T] | None" = None


def test_a_generic_class_is_refused_where_it_is_reached_with_its_own_arguments() -> (
    None
):
    """A class reached again under the arguments it is being built with repeats.

    `Chain[int]` names `Chain[int]` in a field, so its fields are built from the
    same hints again and the build never ends. `Box[Box[int]]` names `Box[int]`,
    another build that ends: a class reached again is refused only where its
    arguments are the ones it is open under.
    """
    with pytest.raises(
        NotImplementedError, match="reached again while its own fields are being built"
    ):
        Validator(Chain[int])
    assert Validator(Box[Box[int]]).is_valid(Box(Box(1)))
    assert not Validator(Box[Box[int]]).is_valid(Box(Box("x")))


def test_finite_deep_schema_still_compiles() -> None:
    # The recursion guard rejects nesting past its bound, not nesting within it.
    depth = 60
    schema: object = int
    value: object = 1
    for _ in range(depth):
        schema = list[schema]  # type: ignore[valid-type]
        value = [value]
    assert Validator(schema).is_valid(value)


def test_typeddict_inheritance_collects_all_fields() -> None:
    class Base(TypedDict):
        a: int

    class Derived(Base):
        b: str

    schema = Validator(Derived)
    assert schema.is_valid({"a": 1, "b": "x"})
    assert not schema.is_valid({"b": "x"})  # inherited required key missing
    assert not schema.is_valid({"a": 1})


def test_intenum_is_an_instance_check() -> None:
    class Level(enum.IntEnum):
        LOW = 1
        HIGH = 2

    schema = Validator(Level)
    assert schema.is_valid(Level.LOW)
    assert not schema.is_valid(1)  # a bare int is not an enum member


# --- What a class declares is not every annotation on it ----------------------
#
# A dataclass carries annotations that name no attribute of its instances, and
# reading them all asks an instance for something it cannot have -- a schema no
# instance satisfies. Each kind of class keeps its own list of what it declares,
# and that list is what the frontend reads.


@dataclasses.dataclass
class WithInitVar:
    kept: int
    seed: dataclasses.InitVar[int]

    def __post_init__(self, seed: int) -> None:
        del seed


@dataclasses.dataclass
class WithClassVar:
    kept: int
    shared: typing.ClassVar[int] = 3


@dataclasses.dataclass
class WithLateField:
    kept: int
    derived: int = dataclasses.field(init=False, default=7)


@dataclasses.dataclass
class WithFactory:
    kept: int
    items: list[int] = dataclasses.field(default_factory=list)


def test_an_init_only_field_is_not_an_attribute() -> None:
    # `InitVar` names a constructor parameter; the instance does not keep it.
    schema = Validator(WithInitVar)
    assert schema.is_valid(WithInitVar(1, 2))
    assert not schema.is_valid(WithInitVar("no", 2))  # ty: ignore[invalid-argument-type]


def test_a_class_variable_is_not_an_attribute_of_the_instance() -> None:
    schema = Validator(WithClassVar)
    assert schema.is_valid(WithClassVar(1))
    assert not schema.is_valid(WithClassVar("no"))  # ty: ignore[invalid-argument-type]


def test_a_field_with_a_default_factory_is_checked_like_any_other() -> None:
    # A factory produces the value the instance carries, and the declaration
    # is what the instance is held to: the produced default is a member, and a
    # value the factory did not produce is checked against the same type.
    schema = Validator(WithFactory)
    assert schema.is_valid(WithFactory(1))
    assert schema.is_valid(WithFactory(1, [1, 2]))
    assert not schema.is_valid(WithFactory(1, ["no"]))  # ty: ignore[invalid-argument-type]


def test_a_field_the_constructor_does_not_take_is_still_checked() -> None:
    # `init=False` keeps the field off the constructor, not off the instance.
    good = WithLateField(1)
    schema = Validator(WithLateField)
    assert schema.is_valid(good)
    good.derived = "no"  # ty: ignore[invalid-assignment]
    assert not schema.is_valid(good)


def test_an_unannotated_named_tuple_is_an_instance_check() -> None:
    plain = collections.namedtuple("plain", "a b")  # noqa: PYI024
    schema = Validator(plain)
    assert schema.is_valid(plain(1, "x"))
    assert not schema.is_valid((1, "x"))


@pytest.mark.skipif(sys.version_info < (3, 13), reason="ReadOnly marker")
def test_a_read_only_typed_dict_field_is_the_type_it_qualifies() -> None:
    # `ReadOnly` says whether a consumer may write the key back, which is a
    # statement about use rather than about which values belong.
    class Config(TypedDict):
        name: typing.ReadOnly[str]
        port: typing.NotRequired[typing.ReadOnly[int]]

    schema = Validator(Config)
    assert schema.is_valid({"name": "a"})
    assert schema.is_valid({"name": "a", "port": 1})
    assert not schema.is_valid({"name": "a", "port": "no"})
    assert not schema.is_valid({})


def test_a_bare_container_class_is_its_kind() -> None:
    """`list` and `list[object]` admit the same values, so they are one schema.

    An unparameterized generic names its kind's whole set — what the typing spec
    assigns it, and what the membership check performs. Read as an `isinstance`
    atom it would be a different sort of thing from the sequence node beside
    it, and neither spelling decided below the other.
    """
    for bare, parameterized in (
        (list, list[object]),
        (tuple, tuple[object, ...]),
        (set, set[object]),
        (frozenset, frozenset[object]),
        (dict, dict[object, object]),
    ):
        assert Validator(bare) == Validator(parameterized), bare
        assert Validator(bare).is_equivalent(parameterized), bare


def test_a_bare_container_class_admits_what_it_did() -> None:
    class Sub(list):
        pass

    assert Validator(list).is_valid([])
    assert Validator(list).is_valid([1, "a"])
    assert Validator(list).is_valid(Sub([1]))
    assert not Validator(list).is_valid(())
    assert not Validator(list).is_valid({1: 2})
    assert Validator(dict).is_valid({})
    assert not Validator(dict).is_valid([])


def test_a_class_built_on_a_builtin_narrows_that_kind() -> None:
    """Every instance of a `str` subclass is a string, so the class is below it.

    The class constrains a value *within* the kind rather than standing beside
    it, which is what makes the relation decidable in one direction and refutes
    it in the other: `int` is not below `MyInt`, and `5` is not a `MyInt`.
    """

    class MyInt(int):
        pass

    class MyStr(str):
        __slots__ = ()

    assert Validator(MyInt).is_subtype_of(int)
    assert Validator(MyStr).is_subtype_of(str)
    assert Validator(MyStr).is_subtype_of(complement(int))
    assert intersection(MyInt, MyStr).is_empty()

    assert not Validator(int).is_subtype_of(MyInt)
    assert not Validator(MyInt).is_valid(5)
    assert Validator(MyInt).is_valid(MyInt(5))


def test_a_class_built_on_no_builtin_narrows_nothing() -> None:
    """A subclass of a plain class may lay down any layout, so it confines none.

    Placing such a class on one kind would be the one unsound direction — a
    claim that a value does not exist — and `Both` is that value.
    """

    class Plain:
        pass

    class MyStr(str):
        __slots__ = ()

    class Both(Plain, MyStr):
        pass

    assert Validator(Plain).is_valid(Both("x"))
    assert not intersection(Plain, str).is_empty()
    assert not Validator(Plain).is_subtype_of(str)
    assert not Validator(str).is_subtype_of(Plain)


def test_a_refutation_about_a_class_needs_a_value_of_the_kind_it_is_read_on() -> None:
    """A plain class meets a builtin kind in a set nothing here can name a value of.

    The descriptor carries a class that lays down no layout on every kind's
    line, which is right for inclusion -- a subclass may lay down any layout,
    so `Plain` is not below the complement of `int`. It is not a value. An
    integer that is an instance of `Plain` exists only if some class derives
    from both, and which classes exist is not something a snapshot of the order
    can say; the atom rule already declines exactly that for two unrelated
    classes, and a builtin kind is one more class.

    So the relation is undecided rather than refuted. A `"not_subset"` is a
    statement about a value, and this one has no value to stand on.
    """

    class Plain:
        pass

    class Laid(str):
        __slots__ = ()

    assert Validator(Plain).relation_to(complement(int)) == "undecided"
    assert Validator(int).relation_to(complement(Plain)) == "undecided"
    assert Validator(Plain).relation_to(complement(str)) == "undecided"

    # A class laid out as the kind is the case the reading is not conservative
    # about: every instance of it is a string, so it has a value on that line
    # and the refutation stands.
    assert Validator(Laid).relation_to(complement(str)) == "not_subset"
    assert Validator(str).relation_to(complement(Laid)) == "not_subset"
    # And it holds no value of another kind at all, which is a proof.
    assert Validator(Laid).relation_to(complement(int)) == "subset"

    # Two classes are unchanged: the question there is the order, not a kind.
    class Other:
        pass

    assert Validator(Plain).relation_to(Plain) == "subset"
    assert Validator(Plain).relation_to(Other) == "not_subset"


def test_a_kind_is_below_exactly_the_classes_its_builtin_derives_from() -> None:
    """A kind's own builtin builds its values, so one `issubclass` settles it.

    Every value of a kind that is not an instance of some subclass has
    `type(v)` equal to the kind's builtin, and a subclass of that builtin is
    below the kind already. So asking whether a kind is below a class is one
    question over the class order, and a `False` names a value -- an ordinary
    `5` -- rather than guessing which classes exist. That is what a refutation
    has to stand on.
    """

    class Plain:
        pass

    class MyInt(int):
        pass

    # Every kind names the builtin its values are built as, so every one of
    # them stands off a class that builtin does not derive from. `None` is the
    # exception the table itself states: its one value is a singleton rather
    # than a constructor's, so the reading declines and the refutation comes
    # from the value instead.
    for kind in (bool, int, str, bytes, float, tuple, frozenset, list, set, dict):
        assert Validator(kind).relation_to(Validator(Plain)) == "not_subset"
    assert Validator(None).relation_to(Validator(Plain)) == "not_subset"

    # The same reading proves, where the order runs the other way.
    assert Validator(bool).relation_to(Validator(int)) == "subset"
    assert Validator(int).relation_to(Validator(object)) == "subset"

    # And a subclass is below the kind rather than the kind below it: `5` is
    # not a `MyInt`.
    assert Validator(MyInt).relation_to(Validator(int)) == "subset"
    assert Validator(int).relation_to(Validator(MyInt)) == "not_subset"


def test_a_class_met_with_its_attributes_is_read_as_a_direct_instance() -> None:
    """A dataclass lowers to a class met with the attributes its instances carry.

    That meet holds a *direct* instance of the class, so `type(v) is C` settles
    `isinstance(v, D)` through the order alone and a class deriving from both
    changes nothing about that value. It is the one shape of meet that can
    refute: every other rule over a meet proves, since a member that is not
    below the supertype says nothing about the smaller set the meet denotes.

    A class laying down no builtin layout has a direct instance that is a plain
    object, carrying none of the kinds the partition names. A class laid out as
    a builtin keeps that kind, and the meet with its attributes keeps it too.
    """

    @dataclasses.dataclass
    class Point:
        x: int

    @dataclasses.dataclass
    class Counted(int):
        n: int = 0

    assert Validator(Point).relation_to(Validator(int)) == "not_subset"
    assert Validator(Point).relation_to(Validator(list)) == "not_subset"
    assert Validator(Point).relation_to(Validator(object)) == "subset"

    assert Validator(Counted).relation_to(Validator(int)) == "subset"
    assert Validator(Counted).relation_to(Validator(str)) == "not_subset"


class _Left:
    __slots__ = ("x",)


class _Right:
    """A proxy's spelling: an instance of one layout declaring itself the other."""

    __slots__ = ("y",)
    __class__ = property(lambda _self: _Left)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "membership in a user class is `isinstance`, which a proxy's `__class__` "
        "answers, and a class relation is read off the layout a proxy does not "
        "share, so a meet decided empty admits the proxy"
    ),
)
# TRUST: A class relation holds of values whose `__class__` is their type.
def test_a_meet_decided_empty_by_layout_admits_no_proxy() -> None:
    """The known-unsound case of honoring `__class__` for a user class.

    `_Left` and `_Right` lay down distinct slots, so no object is an instance of
    both and their meet is decided empty. A `_Right` that declares itself a
    `_Left` is admitted by both atoms, as every other runtime checker admits a
    proxy; the relation is over the values whose `__class__` is their type.
    """
    proxy = _Right()
    meet = intersection(_Left, _Right)

    assert meet.is_valid(proxy), "the walk honors the declared class"
    assert not meet.is_empty(), "so the meet is not empty"


# TRUST: A class whose metaclass leaves `isinstance` alone holds an object.
def test_a_class_whose_metaclass_answers_isinstance_denotes_no_set() -> None:
    """`isinstance` a metaclass computes is not the class order, so nothing reads it.

    Both class readings ask the order -- one `issubclass` over a kind's own
    builtin, or the layout a class lays down -- and both are only about the
    order. A metaclass that overrides `__instancecheck__` or
    `__subclasscheck__` answers membership by running code instead, and no
    snapshot of the order predicts what that code says. So the reading declines
    rather than guessing, and the pair is undecided.

    Every abstract base class is such a class, `ABCMeta` defining both hooks.
    """
    for abstract in (
        collections.abc.Sequence,
        collections.abc.Iterable,
        numbers.Number,
    ):
        assert Validator(int).relation_to(Validator(abstract)) == "undecided"
        assert Validator(list).relation_to(Validator(abstract)) == "undecided"
    # And membership is the hook's answer, which for the numeric tower is the
    # registration `int` and `float` carry and `str` does not.
    assert Validator(numbers.Number).is_valid(1)
    assert Validator(numbers.Number).is_valid(1.5)
    assert not Validator(numbers.Number).is_valid("1")


def test_a_dataclass_outside_every_branch_of_a_union_is_outside_the_union() -> None:
    """The witness is one value, and it is the same value in every branch.

    A dataclass lowers to a class met with the attributes its instances carry,
    and that meet holds a *direct* instance of the class. A class laying down
    no builtin layout has a direct instance that is a plain object, carrying
    none of the kinds the partition names -- so it is in no branch that names a
    kind, and a value in no branch is outside the union.

    Reading the branches one at a time is what that single witness licenses. A
    branch naming no kind of its own ends it, since the witness may be in that
    branch for all the reading sees.
    """

    @dataclasses.dataclass
    class Point:
        x: int

    schema = Validator(Point)
    assert schema.relation_to(Validator(int | str)) == "not_subset"
    assert schema.relation_to(Validator(int | None)) == "not_subset"
    assert schema.relation_to(Validator(Literal[1, 2, 3])) == "not_subset"

    # A predicate is what the descriptor will not read through, so a union
    # carrying one is answered by the kinds or not at all.
    guarded = int | Annotated[list[int], at.Predicate(bool)]
    assert schema.relation_to(Validator(guarded)) == "not_subset"

    # Its own branch proves it instead, and the union is not refuted.
    assert schema.is_subtype_of(Point | int)


class _Stored:
    """A data descriptor keeping its value on the instance under another name."""

    def __set_name__(self, owner: type, name: str) -> None:
        self.name = "_" + name

    def __get__(self, instance: object, owner: type | None = None) -> int:
        return 0 if instance is None else getattr(instance, self.name)

    def __set__(self, instance: object, value: int) -> None:
        setattr(instance, self.name, value)


def test_a_dataclass_is_refuted_only_on_an_instance_that_can_carry_it() -> None:
    """The witness is a direct instance, and the class says what one can hold.

    A refutation about a dataclass stands on a direct instance of its class
    holding a value in each field. Where a field's name is a data descriptor on
    the class, or the class defines `__getattribute__`, what that instance holds
    is code's answer, so the pair is undecided rather than refuted on a value
    that may not exist. A plain field, a slot and a field with a default leave
    room for any value, and stay refuted.
    """

    @dataclasses.dataclass
    class Plain:
        x: int

    @dataclasses.dataclass(slots=True)
    class Slotted:
        x: int

    @dataclasses.dataclass
    class Defaulted:
        x: int = 0

    @dataclasses.dataclass
    class Described:
        x: _Stored = _Stored()

    @dataclasses.dataclass
    class Traced:
        x: int

        def __getattribute__(self, name: str) -> object:
            return super().__getattribute__(name)

    @dataclasses.dataclass
    class Other:
        y: str

    # A builtin base defines the generic lookup itself on some releases, which
    # is no hook on any of them.
    @dataclasses.dataclass
    class RefusalError(Exception):
        code: int = 0

    for carried in (Plain, Slotted, Defaulted, RefusalError):
        assert Validator(carried).relation_to(Validator(str)) == "not_subset"
        assert Validator(carried).relation_to(Validator(Other)) == "not_subset"
    for read in (Described, Traced):
        assert Validator(read).relation_to(Validator(str)) == "undecided"
        assert Validator(read).relation_to(Validator(Other)) == "undecided"
        assert Validator(read).is_subtype_of(read)


@dataclasses.dataclass
class _Unrelated:
    y: str


def _related(model: type) -> str:
    """How a dataclass relates to one holding another field."""
    return Validator(model).relation_to(Validator(_Unrelated))


def test_a_class_assigned_to_between_two_relations_is_read_as_it_stands() -> None:
    """A relation reads a class's namespaces as they stand when it is asked.

    The reading of a class is kept from one relation to the next and handed
    back only where its namespace holds the same names, in their order, each
    read as the same member. So an assignment, a deletion, a name replacing
    another and a value replaced by one of another type each move the second
    relation's answer, as reading the class afresh moves it.
    """

    @dataclasses.dataclass
    class Plain:
        x: int

    assert _related(Plain) == "not_subset"
    Plain.x = _Stored()  # ty: ignore[invalid-assignment]
    assert _related(Plain) == "undecided"
    del Plain.x
    assert _related(Plain) == "not_subset"
    # Any `__getattribute__` a class's own namespace holds is read as a hook.
    Plain.__getattribute__ = object.__getattribute__
    assert _related(Plain) == "undecided"
    del Plain.__getattribute__
    assert _related(Plain) == "not_subset"

    @dataclasses.dataclass
    class Renamed:
        x: int

    Renamed.z = _Stored()  # ty: ignore[missing-attribute]
    assert _related(Renamed) == "not_subset", "a descriptor no field names"
    del Renamed.z  # ty: ignore[missing-attribute]
    Renamed.x = _Stored()  # ty: ignore[invalid-assignment]
    assert _related(Renamed) == "undecided", "the same member under another name"

    @dataclasses.dataclass
    class Valued:
        x: int = 0

    assert _related(Valued) == "not_subset"
    Valued.x = property(lambda _self: 0)  # ty: ignore[invalid-assignment]
    assert _related(Valued) == "undecided", "a builtin value turned a data descriptor"
    Valued.x = 0
    assert _related(Valued) == "not_subset"


def test_a_class_changed_past_its_namespace_is_read_as_it_stands() -> None:
    """A change no name of a class's own namespace shows moves the answer too.

    A value's type gaining `__set__`, a base's namespace changing and a
    `__slots__` list edited in place each leave every name where it was, and
    each moves what an instance can carry, which the next relation reads. A
    `__slots__` whose iteration runs code is read afresh, and run as often as
    reading it afresh runs it.
    """
    related = _related

    class Shifting:
        """A value the class holds, whose type becomes a data descriptor's."""

    @dataclasses.dataclass
    class Holding:
        x: object = dataclasses.field(default_factory=object)
        shifting: object = Shifting()

    assert related(Holding) == "not_subset"
    Shifting.__set__ = lambda _self, _instance, _value: None  # ty: ignore[missing-attribute]
    assert related(Holding) == "undecided"
    del Shifting.__set__  # ty: ignore[missing-attribute]
    assert related(Holding) == "not_subset"

    class Base:
        pass

    @dataclasses.dataclass
    class Child(Base):
        x: int

    assert related(Child) == "not_subset"
    Base.x = _Stored()  # ty: ignore[missing-attribute]
    assert related(Child) == "undecided"
    del Base.x  # ty: ignore[missing-attribute]
    assert related(Child) == "not_subset"

    @dataclasses.dataclass
    class Listed:
        __slots__ = ["x"]
        x: int

    assert related(Listed) == "not_subset"
    Listed.__slots__.remove("x")
    assert related(Listed) == "undecided", "a slot no `__slots__` names is a descriptor"

    class Counted(list[str]):
        """Slots whose reading runs code of the class's, counted."""

        reads = 0

        def __iter__(self) -> Iterator[str]:
            Counted.reads += 1
            return super().__iter__()

    class Turning:
        """A value whose type turns into a data descriptor's."""

    @dataclasses.dataclass
    class Iterated:
        __slots__ = Counted(["x"])
        x: int
        turning = Turning()

    def reads_per_relation() -> int:
        before = Counted.reads
        related(Iterated)
        return Counted.reads - before

    once = reads_per_relation()
    Turning.__set__ = lambda _self, _instance, _value: None  # ty: ignore[missing-attribute]
    assert reads_per_relation() == once, "the class's code runs as often as before"


def test_a_getattr_hook_answers_where_a_lookup_finds_nothing() -> None:
    """A `__getattr__` hook holds nothing: it answers a lookup that finds nothing.

    A slot left unset and a name the instance's dictionary lacks are the hook's
    answer, so a direct instance is never missing them, and a name with
    neither to hold it is the hook's answer alone. Each class here refuses a
    subclass, so its direct instances are all its values, and every one is in
    the protocol of any `a`: a refutation standing on a missing `a` names a
    value that does not exist. A slot and a dictionary hold any value they are
    assigned, which refutes the protocol of an `int`.
    """

    class HoldsInt(Protocol):
        a: int

    class HoldsAny(Protocol):
        a: object

    class Served:
        __slots__ = ()

        def __init_subclass__(cls, **kwargs: object) -> None:
            raise TypeError(cls)

        def __getattr__(self, name: str) -> int:
            return 1

    class ServedSlot:
        __slots__ = ("a",)
        a: object

        def __init_subclass__(cls, **kwargs: object) -> None:
            raise TypeError(cls)

        def __getattr__(self, name: str) -> int:
            return 1

    class ServedDict:
        a: object

        def __init_subclass__(cls, **kwargs: object) -> None:
            raise TypeError(cls)

        def __getattr__(self, name: str) -> int:
            return 1

    for served in (Served, ServedSlot, ServedDict):
        assert Validator(HoldsInt).is_valid(served())
        assert Validator(served).relation_to(Validator(HoldsAny)) == "undecided"
    assert Validator(Served).relation_to(Validator(HoldsInt)) == "undecided"
    met = intersection(Served, complement(HoldsInt))
    assert met.relation_to(Validator(complement(anything))) == "undecided"
    for assignable in (ServedSlot, ServedDict):
        held = assignable()
        held.a = "x"
        assert not Validator(HoldsInt).is_valid(held)
        assert Validator(assignable).relation_to(Validator(HoldsInt)) == "not_subset"


def test_a_dataclass_is_read_against_the_kind_a_reference_names() -> None:
    """A reference denotes its definition's set, so it carries that set's kind.

    The witness a dataclass stands on is a direct instance of its class, and a
    class laying down no builtin layout has one that is a plain object -- no
    kind the partition names. A recursive record's values are dicts, so the
    witness is not one of them; but the record reaches the reading as a
    *reference*, which carries no kind of its own until it is followed.

    Following it is what puts the pair on the reading at all. A definition that
    names itself ends the walk instead of circling, and says nothing.
    """

    @dataclasses.dataclass
    class Point:
        x: int

    tree = recursive(lambda t: {"value": int, "left?": t, "right?": t})
    assert Validator(Point).relation_to(Validator(tree)) == "not_subset"

    # A predicate is what the descriptor will not read through, and nesting is
    # where it gives up; the kind settles both without reading either.
    guarded = recursive(
        lambda t: {"value": Annotated[int, at.Predicate(bool)], "left?": t}
    )
    assert Validator(Point).relation_to(Validator(guarded)) == "not_subset"

    nested = recursive(lambda t: {"value": list[list[list[list[int]]]], "left?": t})
    assert Validator(Point).relation_to(Validator(nested)) == "not_subset"


def test_a_complement_names_its_witness_from_the_kinds_it_still_holds() -> None:
    """A complement of a kind holds a value of every other kind.

    A class reading that asks one question, of the subject's own kind, has
    nothing to ask of a complement, which has no kind of its own. It has better
    than a kind: it has every kind but one, and any of them the class's order
    refutes names the witness. A value built as `str` is not an instance of a
    class `str` does not derive from, and it is not an integer either.

    `bool` is the kind that cannot be named that way. Every boolean is an
    integer, so the complement of the integers holds no booleans -- the one
    pair in the partition that shares values.
    """

    @dataclasses.dataclass
    class Point:
        x: int

    @dataclasses.dataclass
    class Guarded:
        x: Annotated[int, at.Predicate(bool)]

    class Plain:
        pass

    assert Validator(complement(int)).relation_to(Validator(Point)) == "not_subset"
    assert Validator(complement(int)).relation_to(Validator(Plain)) == "not_subset"

    # A predicate is what the descriptor will not read through; the kinds
    # settle the pair without reading it.
    assert Validator(complement(int)).relation_to(Validator(Guarded)) == "not_subset"

    # A class every kind derives from is not refuted, which is what keeps the
    # search a reading rather than a guess.
    assert Validator(complement(int)).is_subtype_of(object)

    # And a complement of a schema carrying no kind names no kinds to search.
    assert Validator(complement(object)).is_subtype_of(Point)


# THEORY: no-arrow-type
def test_a_callable_annotation_erases_the_arrow_it_writes() -> None:
    """`Callable[[A], B]` denotes the callables, and `A` and `B` denote nothing.

    The algebra has no arrow, and this is what that means at the surface. A
    `Callable[...]` compiles to the `isinstance` check its origin names, so
    the argument list and the return type are read and discarded: a callable
    of any arity belongs, and one returning anything belongs.

    The witness is the pair. Two arrows written with their argument and return
    types *swapped* are one set here, each below the other, which no system
    with an arrow type answers: a real arrow is contravariant in its argument,
    so `(int) -> str <= (str) -> int` would need `str <= int`, and the pair
    would be refuted in both directions rather than proved in both.

    So the naive interpretation stands -- a schema is a set of values, read
    directly -- and the apparatus that breaks the circularity for a system
    with arrows is machinery this project does not need. The other half of
    that claim, that the walk never consults subtyping, is held in
    `tests/test_module_direction.py`.
    """
    arrow = Validator(typing.Callable[[int], str])

    # The argument list is not enforced: any arity belongs.
    assert arrow.is_valid(lambda: None)
    assert arrow.is_valid(lambda a, b, c: (a, b, c))
    # Nor is the return type.
    assert arrow.is_valid(lambda x: x)
    # What is enforced is the one thing the node carries.
    assert not arrow.is_valid(5)
    assert arrow.is_valid(len)

    # The pair: swapping argument and return leaves one set, not two.
    swapped = typing.Callable[[str], int]
    assert arrow.relation_to(swapped) == "subset"
    assert Validator(swapped).relation_to(typing.Callable[[int], str]) == "subset"
    assert arrow.is_equivalent(swapped)
    # And an arrow of a different arity is that same set again.
    assert arrow.is_equivalent(typing.Callable[[int, str], bool])
    # `str <= int` is refuted, which is what a contravariant arrow would have
    # needed to hold for the first of those to be true.
    assert Validator(str).relation_to(int) == "not_subset"


#: The stdlib classes a caller reaches for after the builtins, each with a value
#: of it and one of another kind. None is special to this library: a bare class
#: is an `isinstance` check, and that is the whole of what these rows assert --
#: that the ordinary path carries them, and that nothing in the frontend picks
#: one out for a reading of its own.
_STDLIB_ATOMS: list[tuple[type, object, object]] = [
    (
        dt.datetime,
        dt.datetime(2026, 1, 1, tzinfo=dt.UTC),
        "2026-01-01",
    ),
    (dt.date, dt.date(2026, 1, 1), "2026-01-01"),
    (dt.timedelta, dt.timedelta(seconds=1), 1.0),
    (uuid.UUID, uuid.UUID(int=0), "00000000-0000-0000-0000-000000000000"),
    (pathlib.PurePosixPath, pathlib.PurePosixPath("a/b"), "a/b"),
    (pathlib.Path, pathlib.Path("a/b"), "a/b"),
    (decimal.Decimal, decimal.Decimal("1.5"), 1.5),
    (re.Pattern, re.compile("a"), "a"),
    (memoryview, memoryview(b"a"), b"a"),
]


@pytest.mark.parametrize(
    ("declared", "member", "outsider"),
    _STDLIB_ATOMS,
    ids=[declared.__name__ for declared, _, _ in _STDLIB_ATOMS],
)
def test_a_stdlib_class_is_the_isinstance_check_it_looks_like(
    declared: type, member: object, outsider: object
) -> None:
    """A class the standard library defines is read like any other class.

    These are the types a schema reaches for once the builtins run out, and the
    library says nothing about them anywhere -- which is the claim being made:
    that there is nothing to say. Each denotes its instances, admits one, and
    refuses a value of the kind it is most often written next to, which for
    every row here is the string or number it serializes as.

    The outsider matters more than the member. A frontend that quietly read one
    of these as something else -- a date as a string, a `Decimal` as a float --
    would admit the row's member and its outsider alike, and a test that
    checked only membership would pass.
    """
    schema = Validator(declared)
    assert schema.is_valid(member) is True
    assert schema.is_valid(outsider) is False
    # The repr names the class, so a caller reading one back sees what they
    # wrote rather than the kind it was folded into.
    assert repr(schema) == declared.__name__


def test_a_stdlib_class_is_not_the_kind_it_serializes_as() -> None:
    """The relations, where a silent folding would show as a proof.

    A `Decimal` is not a `float` and a `Path` is not a `str`, whatever either
    prints as. Asserted as *relations* rather than as membership, because a
    frontend folding one into the other would make the inclusion hold, and the
    membership rows above would keep passing while `relation_to` started
    answering `"subset"` about two different sets.
    """
    assert Validator(decimal.Decimal).relation_to(float) == "not_subset"
    assert Validator(pathlib.PurePosixPath).relation_to(str) == "not_subset"
    assert Validator(pathlib.Path).relation_to(str) == "not_subset"
    # The concrete path is below the pure one it derives from and beside the
    # flavor it does not: the class order, again.
    assert Validator(pathlib.Path).relation_to(pathlib.PurePath) == "subset"
    assert Validator(pathlib.PurePosixPath).relation_to(pathlib.Path) == "not_subset"
    assert Validator(dt.datetime).relation_to(str) == "not_subset"
    # A date is a datetime's base, and that inclusion is real: the class order
    # is what the answer reads, so the one pair that holds here holds for the
    # reason the others do not.
    assert Validator(dt.datetime).relation_to(dt.date) == "subset"
    assert Validator(dt.date).relation_to(dt.datetime) == "not_subset"


_HINT_FORMS = """
from typing import Annotated, Literal, Optional, TypedDict
import annotated_types as at


class Base(TypedDict):
    a: int
    b: Optional[list[int]]


class Wide(Base, total=False):
    c: Literal["x", 1]
    d: None
    e: Annotated[int, at.Ge(0)]
    f: dict[str, tuple[int, ...]]
    g: int | str
"""


def test_annotations_read_as_written_compile_as_the_evaluated_ones(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A class whose annotations need no evaluation compiles as if they had one.

    The frontend reads such a class's annotations as written rather than
    through `typing.get_type_hints`, which only differs from them where a
    forward reference is evaluated. Under `from __future__ import annotations`
    every annotation is a string, so the second module goes through the call
    and the first does not; the two must be one validator on every interpreter
    the matrix runs.
    """
    (tmp_path / "hints_as_written.py").write_text(_HINT_FORMS, encoding="utf-8")
    (tmp_path / "hints_as_strings.py").write_text(
        "from __future__ import annotations\n" + _HINT_FORMS, encoding="utf-8"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    written = __import__("hints_as_written")
    strings = __import__("hints_as_strings")
    for name in ("Base", "Wide"):
        assert Validator(getattr(written, name)) == Validator(getattr(strings, name))
    wide = Validator(written.Wide)
    assert wide.is_valid({"a": 1, "b": None, "e": 0, "g": "s"})
    assert not wide.is_valid({"a": 1, "b": None, "e": -1})


@dataclasses.dataclass
class _Point:
    x: int
    y: int


@dataclasses.dataclass
class _Labeled(_Point):
    label: str
    # Narrowed on purpose: the redeclared field is the one the test reads.
    x: bool  # ty: ignore[incompatible-mutable-override]


def test_a_dataclass_reads_the_annotations_of_every_base() -> None:
    """A dataclass's fields are its bases' annotations and its own, later wins.

    A `TypedDict` merges its bases into its own annotations when it is created,
    so only a class like this one tells a reading of the class alone from a
    reading of its whole `__mro__`: `y` is declared by the base alone, and `x`
    is redeclared, so the derived type is the one checked.
    """
    labeled = Validator(_Labeled)
    assert labeled.is_valid(_Labeled(x=True, y=2, label="p"))
    assert not labeled.is_valid(_Labeled(x=True, y="2", label="p"))  # ty: ignore[invalid-argument-type]
    assert not labeled.is_valid(_Labeled(x=1, y=2, label="p"))  # ty: ignore[invalid-argument-type]


def test_two_classes_laying_down_slots_of_their_own_share_no_instance() -> None:
    """`__slots__` that add a slot lay down an instance layout, as a builtin does.

    Python refuses a class deriving from two layouts unless one extends the
    other, so two such classes neither of which derives from the other have no
    common subclass and no common instance: the meet is empty, and each is below
    the other's complement. One laid down over no builtin holds values of no
    builtin kind either, and no subclass of it can change that.
    """

    class Slotted:
        __slots__ = ("field",)

    class Other:
        __slots__ = ("other",)

    assert intersection(Slotted, Other).is_empty()
    assert Validator(Slotted).relation_to(complement(Other)) == "subset"
    assert Validator(Other).relation_to(complement(Slotted)) == "subset"
    assert intersection(Slotted, str).is_empty()
    assert Validator(Slotted).relation_to(complement(int)) == "subset"
    assert Validator(Slotted).is_valid(Slotted())
    assert Validator(intersection(Slotted, complement(Other))).is_valid(Slotted())


#: Classes of the standard library and of Python code, one of each way a layout is
#: laid down or carried: static and run-time types of C, exceptions, and classes with
#: and without slots over each.
_LAID_DOWN: tuple[type, ...] = (
    *(int, float, complex, str, bytes, bytearray, tuple, list, dict, set, frozenset),
    *(array.array, collections.deque, collections.OrderedDict, collections.Counter),
    *(dt.date, dt.datetime, dt.time, dt.timedelta),
    *(decimal.Decimal, fractions.Fraction, uuid.UUID, zoneinfo.ZoneInfo, pathlib.Path),
    *(ValueError, TypeError, OSError, KeyError, StopIteration, UnicodeDecodeError),
    *(enumerate, property, random.Random, functools.partial, io.BytesIO, io.StringIO),
    type("Plain", (), {}),
    type("Slotted", (), {"__slots__": ("a",)}),
    type("Empty", (), {"__slots__": ()}),
    type("Pointers", (), {"__slots__": ("__dict__", "__weakref__")}),
    type("BelowInt", (int,), {}),
    type("BelowDeque", (collections.deque,), {}),
    type("SlottedDeque", (collections.deque,), {"__slots__": ("w",)}),
    type("SlottedList", (list,), {"__slots__": ("q",)}),
)


@pytest.mark.parametrize("one", _LAID_DOWN, ids=lambda one: one.__qualname__)
def test_two_classes_share_no_instance_exactly_where_python_builds_none(
    one: type,
) -> None:
    """A class deriving from both is refused, or the meet is not empty.

    Below 3.12 and on PyPy the layout of a class C code made at run time is not read,
    so an empty meet may stay unproved there, and none is proved that Python builds.
    `Fraction` is an abstract class, which any other may be registered with, so its
    instances are not those of the classes deriving from it and nothing is proved.
    """
    reads_every_size = (
        sys.version_info >= (3, 12) and sys.implementation.name == "cpython"
    )
    for other in _LAID_DOWN:
        try:
            abc.ABCMeta("Both", (one, other), {})
        except TypeError as refused:
            if "lay-out conflict" not in str(refused):
                continue
            builds = False
        else:
            builds = True
        empty = intersection(one, other).is_empty()
        assert not (empty and builds), other
        told = reads_every_size and abc.ABCMeta not in (type(one), type(other))
        assert empty or builds or not told, other


def test_a_layout_a_class_extends_is_not_a_conflict() -> None:
    """A plain subclass carries its base's layout; a slotted one extends it.

    `class Both(Below, Extending)` builds, because the layout `Extending` lays
    down extends the one `Below` carries. Neither derives from the other and
    their layouts differ, so a rule comparing layouts for equality would call
    the pair disjoint and refuse a value that exists.
    """

    class Base:
        __slots__ = ("base",)

    class Below(Base):
        pass

    class Extending(Base):
        __slots__ = ("more",)

    class Both(Below, Extending):
        pass

    met = intersection(Below, Extending)
    assert not met.is_empty()
    assert Validator(met).is_valid(Both())
    assert Validator(Below).relation_to(complement(Extending)) == "undecided"
    assert not intersection(Base, Extending).is_empty()


def test_slots_that_add_no_slot_lay_down_nothing() -> None:
    """An empty `__slots__`, or one naming only the two pointers, confines nothing.

    `__dict__` and `__weakref__` ask for what a plain instance has anyway, and
    Python lays down no layout for them: a class deriving from such a class and
    from a slotted one builds, and its instances are values of both.
    """

    class Slotted:
        __slots__ = ("field",)

    class Empty:
        __slots__ = ()

    class Pointers:
        __slots__ = ("__dict__", "__weakref__")

    class WithEmpty(Empty, Slotted):
        pass

    # ty reads the two pointer slots as a layout and reports a conflict here;
    # the interpreter lays none down for them and builds the class, which is
    # the reading this test holds.
    class WithPointers(Pointers, Slotted):  # ty: ignore[instance-layout-conflict]
        pass

    assert not intersection(Empty, Slotted).is_empty()
    assert not intersection(Pointers, Slotted).is_empty()
    assert Validator(intersection(Empty, Slotted)).is_valid(WithEmpty())
    assert Validator(intersection(Pointers, Slotted)).is_valid(WithPointers())
    assert Validator(Empty).relation_to(complement(int)) == "undecided"


def test_a_disjoint_base_promise_is_not_evidence() -> None:
    """The decorator of PEP 800 sets one attribute and enforces nothing.

    A class deriving from two decorated classes exists if someone writes it, so a
    meet called empty on the strength of the attribute would refuse a value that
    exists. The attribute is written by hand here, which is all the decorator
    does; the layout Python does enforce is read instead.
    """

    class Promised:
        __disjoint_base__ = True

    class AlsoPromised:
        __disjoint_base__ = True

    class Both(Promised, AlsoPromised):
        pass

    assert not intersection(Promised, AlsoPromised).is_empty()
    assert Validator(intersection(Promised, AlsoPromised)).is_valid(Both())
    assert Validator(Promised).relation_to(complement(AlsoPromised)) == "undecided"


#: The interpreter the suite runs on. PyPy refuses the classes CPython refuses,
#: but a type defined in C names no size there, so its layout is not read.
_CPYTHON = sys.implementation.name == "cpython"

#: `Py_TPFLAGS_HEAPTYPE`: a type defined in Python, or one a C module builds at
#: runtime, rather than a static type defined in C.
_HEAP_TYPE = 1 << 9

#: Types defined in C that a class may derive from: the builtin kinds, and the
#: builtins and standard-library types beside them that lay down a layout of
#: their own or carry their base's.
_C_TYPES: tuple[type, ...] = (
    int,
    float,
    complex,
    str,
    bytes,
    bytearray,
    tuple,
    list,
    dict,
    set,
    frozenset,
    BaseException,
    Exception,
    ValueError,
    TypeError,
    KeyError,
    OSError,
    collections.OrderedDict,
    collections.defaultdict,
    collections.deque,
    decimal.Decimal,
    dt.date,
    dt.datetime,
    property,
)


def _a_class_of_both_builds(a: type, b: type) -> bool:
    """Whether Python builds a class deriving from `a` and from `b`.

    Asked in both orders, since an order can fail for its method resolution
    alone: `class C(object, int)` is refused and `class C(int, object)` builds.
    A layout conflict refuses both.
    """
    return _derived((a, b)) is not None or _derived((b, a)) is not None


def test_complex_shares_no_value_with_a_json_kind() -> None:
    """`complex` lays down a layout of its own, as a builtin kind does.

    Its instance holds two floats over `object`, so Python refuses a class
    deriving from it and from `int`, `float`, `str`, `list` or `dict`, and the
    meet of `complex` with each is empty. A JSON value is none of its instances.
    PyPy refuses the same classes but names no size, so it declines.
    """
    json_kinds = Validator(None | bool | int | float | str | list | dict)
    for kind in (int, float, str, list, dict):
        assert intersection(complex, kind).is_empty() is _CPYTHON
    assert intersection(complex, json_kinds).is_empty() is _CPYTHON
    answer = Validator(complex).relation_to(complement(json_kinds))
    assert answer == ("subset" if _CPYTHON else "undecided")
    assert Validator(complex).is_valid(1j)


def test_two_c_types_meet_exactly_where_python_derives_a_class_of_both() -> None:
    """A static type lays down the layout its instance size says.

    Python builds a class deriving from two types only where the layout one
    lays down extends the other's, and a type defined in C lays down one of its
    own where its instance is larger than its base's: `complex` does, and
    `Exception` does not, so `class Both(ValueError, TypeError)` builds. A meet
    of two such types is empty exactly where Python refuses every class of both.
    A heap type -- `collections.deque`, and `decimal.Decimal` from 3.13 -- and
    every type on PyPy are read by their slots alone, so a refusal there may
    be declined, and a class Python builds is never a meet called empty.
    """
    wrong = []
    for a, b in itertools.combinations(_C_TYPES, 2):
        empty = intersection(a, b).is_empty()
        builds = _a_class_of_both_builds(a, b)
        static = not (a.__flags__ & _HEAP_TYPE or b.__flags__ & _HEAP_TYPE)
        if builds and empty:
            wrong.append(f"{a.__qualname__} & {b.__qualname__} called empty")
        if not builds and not empty and _CPYTHON and static:
            wrong.append(f"{a.__qualname__} & {b.__qualname__} not called empty")
    assert wrong == []


class _FakesStatic(type):
    """Answers `__flags__` without the heap bit, and a `__basicsize__` larger."""

    def __getattribute__(cls, name: str) -> object:
        value = super().__getattribute__(name)
        if name == "__flags__":
            return value & ~_HEAP_TYPE
        if name == "__basicsize__":
            return value + 64
        return value


class _ClaimsStatic(metaclass=_FakesStatic):
    pass


class _AlsoClaimsStatic(metaclass=_FakesStatic):
    pass


class _OfBothClaims(_ClaimsStatic, _AlsoClaimsStatic):
    pass


def test_a_layout_is_not_what_a_metaclass_answers() -> None:
    """A class's flags and sizes are the ones Python laid down.

    A metaclass answering `__flags__` without the heap bit and a larger
    `__basicsize__` makes no class static and lays no layout down: Python
    builds a class of both, so their meet holds its instance.
    """
    both = intersection(instance_of(_ClaimsStatic), instance_of(_AlsoClaimsStatic))
    assert both.is_valid(_OfBothClaims())
    assert not both.is_empty()
    assert both.relation_to(nothing) != "subset"


#: What a drawn class lays down: nothing, no slot, or one slot of its own.
_SLOT_SHAPES: tuple[tuple[str, ...] | None, ...] = (None, (), ("own",))


@st.composite
def _class_orders(draw: st.DrawFn) -> list[type]:
    """Draw a small class order, each class over an earlier one or over nothing.

    Single inheritance, so the only way two drawn classes can fail to share a
    subclass is a layout conflict: with linear chains the method resolution
    order of a class over any two of them is consistent whenever one of the
    two orders is.
    """
    classes: list[type] = []
    for index in range(draw(st.integers(min_value=2, max_value=5))):
        base = draw(st.integers(min_value=-1, max_value=index - 1))
        slots = draw(st.sampled_from(_SLOT_SHAPES))
        namespace = {} if slots is None else {"__slots__": slots}
        classes.append(
            type(f"C{index}", () if base < 0 else (classes[base],), namespace)
        )
    return classes


def _derived(bases: tuple[type, type]) -> type | None:
    """Give a class deriving from `bases` in that order, or `None` if Python refuses."""
    # The bases are drawn, which is what the property is about, and a checker
    # cannot read a class over bases it does not know.
    try:
        return types.new_class("Both", bases)  # ty: ignore[unsupported-dynamic-base]
    except TypeError:
        return None


def _shares_an_instance(left: type, right: type) -> type | None:
    """Give a class deriving from both, in whichever order Python builds one."""
    return _derived((left, right)) or _derived((right, left))


@given(_class_orders())
def test_a_meet_of_two_classes_is_empty_exactly_where_python_refuses_a_subclass(
    classes: list[type],
) -> None:
    """The layout rule is the interpreter's own, so the interpreter is the oracle.

    For every pair of drawn classes: the meet is decided empty exactly when no
    class deriving from both can be built, and where one can, its instance is a
    member of the meet. The first half is completeness over the enforced rule
    and the second is soundness.
    """
    for left in classes:
        for right in classes:
            if left is right:
                continue
            both = _shares_an_instance(left, right)
            met = intersection(left, right)
            assert met.is_empty() == (both is None), (left.__mro__, right.__mro__)
            assert (Validator(left).relation_to(complement(right)) == "subset") == (
                both is None
            )
            if both is not None:
                assert Validator(met).is_valid(both())


# -- the class alone ---------------------------------------------------------


@dataclasses.dataclass
class _Box:
    a: int


@dataclasses.dataclass(frozen=True)
class _FrozenBox:
    a: int


@dataclasses.dataclass(slots=True)
class _SlottedBox:
    a: int


class _SubBox(_Box):
    pass


class _Pair(NamedTuple):
    x: int


def _unset(cls: type) -> object:
    """Build an instance of `cls` whose field was never set.

    A function of this module rather than `object.__new__` itself: hypothesis
    describes what `builds` calls, and on PyPy a builtin has no code to read.
    """
    return object.__new__(cls)


def _holding(cls: type, value: object) -> object:
    """Build an instance of `cls` whose one field holds `value`, past `__init__`."""
    instance = object.__new__(cls)
    object.__setattr__(instance, "a", value)
    return instance


_DECLARING = (_Box, _FrozenBox, _SlottedBox, _SubBox)


@pytest.mark.parametrize("cls", _DECLARING, ids=lambda cls: cls.__name__)
def test_the_class_alone_admits_an_instance_whatever_its_fields_hold(cls: type) -> None:
    """`instance_of` is the set `isinstance` answers; `Validator` reads the fields."""
    good, bad, unset = _holding(cls, 1), _holding(cls, "x"), object.__new__(cls)
    alone, declared = instance_of(cls), Validator(cls)
    assert [alone.is_valid(v) for v in (good, bad, unset, 1)] == [
        True,
        True,
        True,
        False,
    ]
    assert [declared.is_valid(v) for v in (good, bad, unset, 1)] == [
        True,
        False,
        False,
        False,
    ]


def test_the_class_alone_of_a_named_tuple_reads_no_position() -> None:
    assert instance_of(_Pair).is_valid(_Pair("x"))  # ty: ignore[invalid-argument-type]
    assert not Validator(_Pair).is_valid(_Pair("x"))  # ty: ignore[invalid-argument-type]
    assert not instance_of(_Pair).is_valid(("x",))


def test_a_class_whose_declaration_has_no_reading_has_a_class_alone() -> None:
    """The class alone reads no field, so a declaration with no reading has one.

    A bare `Final` field, a type parameter and a self-reference each refuse a
    reading of the fields.
    """
    T = typing.TypeVar("T")

    @dataclasses.dataclass
    class Fixed:
        a: typing.Final = 1

    @dataclasses.dataclass
    class Generic(typing.Generic[T]):
        a: T

    @dataclasses.dataclass
    class Node:
        value: int
        next: "Node | None" = None

    for cls, instance in ((Fixed, Fixed()), (Generic, Generic(1)), (Node, Node(1))):
        with pytest.raises(NotImplementedError):
            Validator(cls)
        assert instance_of(cls).is_valid(instance)
        assert not instance_of(cls).is_valid(1)


@pytest.mark.parametrize(
    "cls", [*_DECLARING, _Pair, Color, int, list, object], ids=lambda c: c.__name__
)
def test_the_declaration_is_proved_below_the_class_alone(cls: type) -> None:
    assert Validator(cls).relation_to(instance_of(cls)) == "subset"


@pytest.mark.parametrize("cls", [Color, int, list, object], ids=lambda c: c.__name__)
def test_a_class_that_declares_nothing_is_its_own_class_alone(cls: type) -> None:
    assert instance_of(cls) == Validator(cls)


_DRAWN = st.one_of(
    st.builds(_holding, st.sampled_from(_DECLARING), st.integers() | st.text()),
    st.builds(_Pair, st.integers() | st.text()),
    st.builds(_unset, st.sampled_from(_DECLARING)),
    st.integers(),
    st.text(),
    st.sampled_from([Color.RED, None, (1,), [1]]),
)


@given(value=_DRAWN)
def test_the_class_alone_is_isinstance_and_holds_the_declaration(value: object) -> None:
    """The two laws `instance_of` ships with, over drawn values."""
    for cls in (*_DECLARING, _Pair, Color):
        assert instance_of(cls).is_valid(value) == isinstance(value, cls)
        if Validator(cls).is_valid(value):
            assert instance_of(cls).is_valid(value)


def test_the_class_alone_of_any_is_the_top_whatever_is_imported() -> None:
    """`instance_of(typing.Any)` is what `Validator(typing.Any)` is.

    Asked only as `typing_extensions`' copy, which is `typing`'s own on every
    supported release, the answer would be the top where that module is loaded
    and refuse every value where it is not. The suite loads it -- `annotated_types`
    imports it -- so the bare reading is asked in a process that does not.
    """
    program = textwrap.dedent(
        """
        import sys
        import typing
        from valgebra import Validator, instance_of
        loaded = "typing_extensions" in sys.modules
        print(loaded, instance_of(typing.Any) == Validator(typing.Any))
        """
    )
    result = subprocess.run(  # noqa: S603 -- fixed interpreter, in-repo program
        [sys.executable, "-I", "-c", program],
        capture_output=True,
        text=True,
        encoding="locale",
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["False", "True"], result.stdout
    assert instance_of(typing.Any) == Validator(typing.Any)


def test_the_class_alone_reads_back_as_itself() -> None:
    names = {"instance_of": instance_of, "_Box": _Box, "_Pair": _Pair}
    for cls in (_Box, _Pair):
        built = instance_of(cls)
        assert repr(built) == f"instance_of({cls.__name__})"
        assert eval(repr(built), names) == built  # noqa: S307


@dataclasses.dataclass
class _Constant:
    a: typing.Final[int] = 1


@dataclasses.dataclass
class _Required:
    a: typing.Final[int]


@dataclasses.dataclass
class _Narrowed:
    a: typing.Final[Annotated[int, at.Ge(0)]] = 0


@pytest.mark.parametrize(
    ("cls", "member", "outsider"),
    [
        (_Constant, _Constant(2), _holding(_Constant, "x")),
        (_Required, _Required(2), _holding(_Required, "x")),
        (_Narrowed, _Narrowed(1), _Narrowed(-1)),
    ],
    ids=["with a default", "required", "narrowed"],
)
def test_a_final_field_holds_the_type_it_wraps(
    cls: type, member: object, outsider: object
) -> None:
    """`Final[T]` on a dataclass field is a field holding a `T`.

    The typing spec's sentence: `x: Final[int]` in a dataclass body specifies a
    field `x` that is initialized by `__init__` and not assigned to after.
    `Final` says the name is not rebound, which is not a question about the
    value, so the field is read as the type it wraps.
    """
    schema = Validator(cls)
    assert schema.is_valid(member)
    assert not schema.is_valid(outsider)


def test_a_final_field_under_annotated_holds_the_annotated_type() -> None:
    """`Annotated[Final[int], m]` is a final field holding `Annotated[int, m]`.

    The typing spec lets `Annotated` wrap an annotation expression without
    changing what it means, and `dataclasses` makes the name a field. Read
    through the subscripted-form dispatch alone, it would refuse the class as
    an unsupported `typing.Final`.
    """

    @dataclasses.dataclass
    class Wrapped:
        a: Annotated[typing.Final[int], at.Ge(0), at.Lt(9)] = 0

    schema = Validator(Wrapped)
    assert schema.is_valid(Wrapped(1))
    assert not schema.is_valid(Wrapped(-1))
    assert not schema.is_valid(Wrapped(9))
    assert not schema.is_valid(_holding(Wrapped, "x"))


def test_a_class_variable_under_annotated_is_refused_by_name() -> None:
    """The spec and `dataclasses` disagree about whether it is a field.

    `Annotated[ClassVar[int], m]` is a class variable to the typing spec, and
    `dataclasses` reads only an outermost `ClassVar`, so it is a field there.
    The refusal names both spellings that mean one thing each.
    """

    @dataclasses.dataclass
    class Shared:
        a: Annotated[typing.ClassVar[int], at.Ge(0)] = 0

    assert [field.name for field in dataclasses.fields(Shared)] == ["a"]
    spelled = r"ClassVar\[Annotated\[T, \.\.\.\]\]"
    with pytest.raises(NotImplementedError, match=spelled):
        Validator(Shared)


def test_a_protocol_member_qualified_under_annotated_is_refused() -> None:
    """A member's qualifier is a qualifier with metadata on it, too."""

    class Shared(typing.Protocol):
        a: Annotated[typing.ClassVar[int], at.Ge(0)]

    class Fixed(typing.Protocol):
        a: Annotated[typing.Final[int], at.Ge(0)]

    for protocol in (Shared, Fixed):
        with pytest.raises(NotImplementedError, match="declared ClassVar or Final"):
            Validator(protocol)


def test_a_final_field_without_a_type_is_refused() -> None:
    """A bare `Final` names no type: a checker infers one from the default."""

    @dataclasses.dataclass
    class Inferred:
        a: typing.Final = 1

    with pytest.raises(NotImplementedError, match=r"typing\.Final"):
        Validator(Inferred)


_Class = typing.TypeVar("_Class", bound=type)


def _slots_after(cls: _Class) -> _Class:
    """Name a class's annotations as its ``__slots__`` after it is made."""
    cls.__slots__ = tuple(cls.__annotations__)  # ty: ignore[missing-attribute]
    return cls


@_slots_after
class _LateSlots:
    x: int


class _OwnSlot:
    __slots__ = ("y",)


class _BothLayouts(_LateSlots, _OwnSlot):
    pass


class _LateAndInt(_LateSlots, int):
    pass


class _LeaveIntOut(type):
    def mro(cls) -> list[type]:
        return [cls, object]


class _LaidOutOnInt(int, metaclass=_LeaveIntOut):
    pass


@pytest.mark.skipif(not _CPYTHON, reason="PyPy reads no layout off an `mro()`")
def test_an_order_cannot_add_a_builtin_the_layout_does_not_hold() -> None:
    """What lets a builtin on a class's order stand for the storage it holds."""

    class AddsInt(type):
        def mro(cls) -> list[type]:
            return [cls, int, object]

    with pytest.raises(TypeError, match="unsuitable layout"):
        AddsInt("Claimed", (), {})


class _ReplacedSlot:
    __slots__ = ("x",)

    def __init_subclass__(cls, **kwargs: object) -> None:
        raise TypeError("final")


_ReplacedSlot.x = "s"  # ty: ignore[invalid-assignment]


@runtime_checkable
class _HoldsS(Protocol):
    x: Literal["s"]


def test_a_layout_is_read_from_what_python_laid_down() -> None:
    """A class's layout is what Python built: at creation, along ``__base__``.

    ``__slots__`` assigned after the class is made lays nothing down, so the
    class meets a slotted one and an ``int``; a slot an assignment replaced
    holds the class's value for every instance; and a metaclass's ``mro()``
    leaving ``int`` out of the order leaves every instance laid out as one.
    PyPy reads ``__new__`` and the subtype test off that order, and builds no
    instance of such a class at all, which is below ``int`` as well.
    """
    late = instance_of(_LateSlots)
    assert late.is_valid(_BothLayouts())
    assert instance_of(_OwnSlot).is_valid(_BothLayouts())
    assert late.relation_to(complement(instance_of(_OwnSlot))) != "subset"
    assert late.is_valid(_LateAndInt(3))
    assert Validator(int).is_valid(_LateAndInt(3))
    assert late.relation_to(complement(int)) != "subset"

    if _CPYTHON:
        assert Validator(int).is_valid(_LaidOutOnInt(5))
    else:
        with pytest.raises(TypeError):
            _LaidOutOnInt(5)
    assert instance_of(_LaidOutOnInt).relation_to(int) != "not_subset"

    assert _ReplacedSlot().x == "s"
    assert Validator(_HoldsS).is_valid(_ReplacedSlot())
    assert instance_of(_ReplacedSlot).relation_to(_HoldsS) != "not_subset"


_TYPE_SUBCLASSCHECK = type.__dict__["__subclasscheck__"]
_TYPE_INSTANCECHECK = type.__dict__["__instancecheck__"]


class _HidesHooks(type):
    """A meta-metaclass answering `getattr` with `type`'s own two hooks."""

    def __getattribute__(cls, name: str) -> object:
        if name == "__subclasscheck__":
            return _TYPE_SUBCLASSCHECK
        if name == "__instancecheck__":
            return _TYPE_INSTANCECHECK
        return super().__getattribute__(name)


class _SubclassOfAll(type, metaclass=_HidesHooks):
    def __subclasscheck__(cls, sub: type) -> bool:
        return True


class _InstanceOfAll(type, metaclass=_HidesHooks):
    def __instancecheck__(cls, obj: object) -> bool:
        return True


class _Plain:
    pass


class _ClaimsEverySubclass(metaclass=_SubclassOfAll):
    pass


class _ClaimsEveryInstance(metaclass=_InstanceOfAll):
    __slots__ = ("x",)


def _hiding(*names: str) -> type:
    """Make a metaclass answering `names` on its classes with their builtin base's."""

    class Hiding(type):
        def __getattribute__(cls, attr: str) -> object:
            if attr in names:
                for base in type.__getattribute__(cls, "__mro__")[1:]:
                    if attr in base.__dict__ and base.__module__ == "builtins":
                        return base.__dict__[attr]
            return super().__getattribute__(attr)

    return Hiding


class _HidesEq(type):
    def __getattribute__(cls, name: str) -> object:
        if name == "__eq__":
            return object.__eq__
        return super().__getattribute__(name)


class _EqualToItsKind(metaclass=_HidesEq):
    def __eq__(self, other: object) -> bool:
        return isinstance(other, _EqualToItsKind)

    __hash__ = object.__hash__


class _CaseBlind(str, metaclass=_hiding("__eq__")):
    """A `str` equal to its other cases, whose metaclass answers `str`'s `__eq__`."""

    __slots__ = ()

    def __eq__(self, other: object) -> bool:
        return isinstance(other, str) and self.lower() == other.lower()

    def __hash__(self) -> int:
        return hash(self.lower())


_ORDER = ("__eq__", "__lt__", "__le__", "__gt__", "__ge__")


class _Backwards(int, metaclass=_hiding(*_ORDER)):
    """An `int` ordered backwards, whose metaclass answers `int`'s order."""

    __slots__ = ()

    def __lt__(self, other: int) -> bool:
        return int.__gt__(self, other)

    def __le__(self, other: int) -> bool:
        return int.__ge__(self, other)

    def __gt__(self, other: int) -> bool:
        return int.__lt__(self, other)

    def __ge__(self, other: int) -> bool:
        return int.__le__(self, other)


def _bound_unmemoized(operand: int) -> Validator:
    """`Annotated[int, at.Ge(operand)]`, out of `typing`'s memo on both sides.

    `typing` memoizes `Annotated` by equality and `Ge(_Backwards(5)) == Ge(5)`,
    so the memo would hand either form back for the other.
    """
    for cleanup in getattr(typing, "_cleanups", ()):
        cleanup()
    built = Validator(Annotated[int, at.Ge(operand)])
    for cleanup in getattr(typing, "_cleanups", ()):
        cleanup()
    return built


class _ShortStr(str, metaclass=_hiding("__len__")):
    __slots__ = ()

    def __len__(self) -> int:
        return 0


class _EmptySet(set, metaclass=_hiding("__iter__")):
    def __iter__(self) -> typing.Iterator[object]:
        return iter(())


class _Base:
    pass


class _FakesMro(type):
    def __getattribute__(cls, name: str) -> object:
        if name == "__mro__":
            return (cls, _Base, object)
        return super().__getattribute__(name)


class _ClaimsBase(metaclass=_FakesMro):
    pass


# TRUST: A class whose metaclass leaves `isinstance` alone holds an object.
def test_a_class_is_read_where_python_dispatches_its_hooks() -> None:
    """A metaclass answering `getattr` hides nothing Python calls.

    Each class below has a metaclass, or a metaclass's metaclass, answering
    `getattr` for a name with the plain one -- `type`'s own hooks, `object`'s
    `__eq__`, the builtin base's `__eq__`, order, `__len__` or `__iter__`, an
    order leaving the class's real base out -- while the class's own namespace
    holds what Python runs. Read through `getattr`, each decided a relation its
    own membership contradicts; read where the interpreter dispatches, each is
    read as it is.
    """
    empty = intersection(int, complement(int))
    plain, claims = instance_of(_Plain), instance_of(_ClaimsEverySubclass)
    assert not claims.is_valid(_Plain())
    assert plain.relation_to(claims) != "subset"

    meet = intersection(int, instance_of(_ClaimsEveryInstance))
    assert meet.is_valid(5)
    assert meet.relation_to(empty) != "subset"
    assert Validator(int).relation_to(instance_of(_ClaimsEveryInstance)) != "not_subset"

    one, two = _EqualToItsKind(), _EqualToItsKind()
    assert Validator(Literal[two]).is_valid(one)  # ty: ignore[invalid-type-form]
    pair = intersection(Literal[one], Literal[two])  # ty: ignore[invalid-type-form]
    assert pair.relation_to(empty) != "subset"

    short_abc = intersection(Annotated[str, at.MaxLen(1)], Annotated[str, Regex("abc")])
    assert not short_abc.is_valid(_ShortStr("abc"))
    assert not Validator(set[int]).is_valid(_EmptySet({"x"}))

    not_base = intersection(instance_of(_ClaimsBase), complement(instance_of(_Base)))
    assert not_base.is_valid(_ClaimsBase())
    assert not_base.relation_to(empty) != "subset"

    blind = Validator(Literal[_CaseBlind("a")])  # ty: ignore[invalid-type-form]
    pattern = Validator(Annotated[str, Regex("a")])
    assert blind.is_valid(_CaseBlind("A"))
    assert not pattern.is_valid(_CaseBlind("A"))
    assert blind.relation_to(pattern) != "subset"
    assert intersection(blind, complement(pattern)).relation_to(empty) != "subset"

    backwards = _bound_unmemoized(_Backwards(5))
    assert backwards.is_valid(0)
    assert backwards.relation_to(Annotated[int, at.Ge(4)]) != "subset"
    assert "<_Backwards: 5>" in repr(backwards)


class _NamedOne(NamedTuple):
    x: int


class _WritesASecondField(_NamedOne):
    _fields = ("x", "y")

    @property
    def y(self) -> int:
        return 1


class _NamedTwo(NamedTuple):
    x: int
    y: int


class _WritesOneField(_NamedTwo):
    _fields = ("x",)


def test_a_named_tuple_writing_its_own_fields_holds_the_positions_it_stores() -> None:
    """`_fields` is an attribute a subclass can write, and it adds no position."""
    assert Validator(_WritesASecondField).is_valid(_WritesASecondField(1))
    assert not Validator(_WritesASecondField).is_valid(_WritesASecondField("s"))  # ty: ignore[invalid-argument-type]
    assert Validator(_WritesOneField).is_valid(_WritesOneField(1, 2))
    assert not Validator(_WritesOneField).is_valid(_WritesOneField(1, "s"))  # ty: ignore[invalid-argument-type]
    written, stored = platform.uname_result, platform.uname_result.__base__
    assert Validator(written).is_valid(platform.uname())
    assert Validator(written).relation_to(stored) == "subset"
    assert not intersection(written, stored).is_empty()


def test_a_class_holds_no_boolean_but_through_the_order_of_bool() -> None:
    """`bool` takes no subclass, so its values' classes are the ones it names."""

    class Plain:
        pass

    class Other:
        pass

    class Anything(type):
        def __instancecheck__(cls, instance: object) -> bool:
            return True

    class Hooked(metaclass=Anything):
        pass

    class Registered(abc.ABC):  # noqa: B024 - no method a registered class would owe
        pass

    Registered.register(bool)
    meet = intersection(Plain, bool)
    assert meet.is_empty()
    assert meet.relation_to(nothing) == "subset"
    assert intersection(bool, Plain).relation_to(intersection(bool, Other)) == "subset"
    for held in (int, object, bool):
        assert intersection(held, bool).relation_to(nothing) == "not_subset", held
    for hooked in (Hooked, Registered):
        assert not intersection(hooked, bool).is_empty(), hooked
        assert intersection(hooked, bool).is_valid(True), hooked
