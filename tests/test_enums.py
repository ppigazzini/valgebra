"""An enumeration is the union of its members only when it *is* that union.

Reading a class as `Literal[*cls]` is sound only if every instance of the class
is one of the values `list(cls)` yields. Three enumeration kinds break that,
and two of them are easy to read as the union anyway:

* a `Flag` builds instances with `|` that the class never listed, so read as its
  members, `Validator(P).is_subtype_of(Literal[P.A, P.B])` is `True` with
  `P.A | P.B` standing against it;
* an `Enum` with no members can still be subclassed -- that is how an enum base
  class is written -- so reading it as the empty union makes it a subtype of
  `nothing`, with a subclass's member standing against that.

Each row below pairs the relation with the value that refutes it, so a kind that
is read as its members again fails here rather than in a caller's data.
"""

from __future__ import annotations

import enum
from typing import Annotated, Literal, NamedTuple, Protocol, runtime_checkable

import annotated_types as at
import pytest

from valgebra import Validator, complement, intersection, nothing, union


class Color(enum.Enum):
    """The shape the union reading is for: plain members, identity equality."""

    RED = 1
    GREEN = 2


class Permission(enum.Flag):
    """`|` makes instances of this class that `list(Permission)` never yields."""

    READ = 1
    WRITE = 2


class Access(enum.IntFlag):
    READ = 4
    WRITE = 2


class Base(enum.Enum):
    """No members, so it is a base a subclass may still add members to."""


class Derived(Base):
    X = 1


class Code(enum.IntEnum):
    OK = 1


class Name(enum.StrEnum):
    RED = "red"


def test_a_plain_enumeration_is_the_union_of_its_members() -> None:
    members = Literal[Color.RED, Color.GREEN]
    assert Validator(Color).is_subtype_of(members)
    assert Validator(members).is_subtype_of(Color)
    assert Validator(Color).is_equivalent(members)
    # And two members are two values, which is what the identity check buys.
    assert intersection(Literal[Color.RED], Literal[Color.GREEN]).is_empty()


def test_a_flag_is_not_the_union_of_the_members_it_lists() -> None:
    """`P.A | P.B` is the value that refutes the union reading."""
    both = Permission.READ | Permission.WRITE
    listed = Literal[Permission.READ, Permission.WRITE]

    # The witness: in the class, and not in the union of what it lists.
    assert Validator(Permission).is_valid(both)
    assert not Validator(listed).is_valid(both)

    # So neither direction may be decided, and the meet that admits the witness
    # may not be decided empty.
    assert not Validator(Permission).is_subtype_of(listed)
    assert not Validator(Permission).is_equivalent(listed)
    assert intersection(Permission, complement(listed)).is_valid(both)
    assert not intersection(Permission, complement(listed)).is_empty()


def test_an_int_flag_is_not_the_union_of_the_members_it_lists() -> None:
    both = Access.READ | Access.WRITE
    listed = Literal[Access.READ, Access.WRITE]
    assert Validator(Access).is_valid(both)
    assert not Validator(Access).is_subtype_of(listed)


def test_an_enumeration_with_no_members_is_not_the_empty_set() -> None:
    """A subclass's member is the value that refutes it."""
    assert Validator(Base).is_valid(Derived.X)
    assert not Validator(Base).is_subtype_of(nothing)
    assert not Validator(Base).is_empty()
    assert not Validator(Base).is_equivalent(nothing)


def test_a_subclass_that_has_members_is_the_union_of_them() -> None:
    # The exclusion is "no members", not "derives from an enum": once a class
    # has members it can no longer be subclassed, so the reading holds again.
    assert Validator(Derived).is_subtype_of(Literal[Derived.X])
    assert Validator(Derived).is_equivalent(Literal[Derived.X])


def test_an_enumeration_whose_members_are_not_two_values_stays_an_atom() -> None:
    # An `IntEnum` member equals the integer behind it, so two of them are not
    # two values and the union reading has nothing to stand on.
    assert not Validator(Code).is_subtype_of(Literal[Code.OK])
    # Conservative, not wrong: membership is unaffected.
    assert Validator(Code).is_valid(Code.OK)


def test_a_string_enumeration_stays_an_atom_for_the_same_reason() -> None:
    # A `StrEnum` member equals the string behind it, which is the row above
    # over the other value kind a member can carry.
    assert not Validator(Name).is_subtype_of(Literal[Name.RED])
    assert Validator(Name).is_valid(Name.RED)


class _Missing(enum.Enum):
    """An enumeration whose ``_missing_`` makes an instance for any value."""

    A = 1
    B = 2

    @classmethod
    def _missing_(cls, value: object) -> _Missing:
        pseudo = object.__new__(cls)
        pseudo._name_, pseudo._value_ = f"V{value}", value
        return pseudo


class _HideMeta(enum.EnumMeta):
    """A metaclass leaving one member out of the members it lists."""

    def __iter__(cls):  # noqa: ANN204 - the metaclass's own signature
        members = super().__iter__()
        return (member for member in members if member.name != "HIDDEN")  # ty: ignore[missing-attribute]


class _Hidden(enum.Enum, metaclass=_HideMeta):
    A = 1
    B = 2
    HIDDEN = 3


def test_an_enumeration_making_an_instance_past_its_members_stays_an_atom() -> None:
    """The union reading stands on the class making no instance but its members.

    A ``_missing_`` of its own is the class making one -- ``_Missing(5)`` -- and
    a metaclass's own ``__iter__`` leaves ``HIDDEN`` out of ``list(_Hidden)``:
    each is an instance the class admits and no listed member's literal does.
    """
    pseudo = _Missing(5)
    listed = Literal[_Missing.A, _Missing.B]
    assert Validator(_Missing).is_valid(pseudo)
    assert not Validator(listed).is_valid(pseudo)
    assert Validator(_Missing).relation_to(listed) != "subset"
    assert not Validator(_Missing).is_equivalent(listed)

    shown = Literal[_Hidden.A, _Hidden.B]
    assert Validator(_Hidden).is_valid(_Hidden.HIDDEN)
    assert not Validator(shown).is_valid(_Hidden.HIDDEN)
    assert Validator(_Hidden).relation_to(shown) != "subset"


def test_every_refused_kind_still_answers_membership() -> None:
    """The refusals cost completeness, never an accept or a reject."""
    cases = [
        (Permission, Permission.READ | Permission.WRITE),
        (Access, Access.READ | Access.WRITE),
        (Base, Derived.X),
        (Code, Code.OK),
    ]
    cases.append((Name, Name.RED))
    for cls, value in cases:
        assert Validator(cls).is_valid(value), cls
        assert not Validator(cls).is_valid(object()), cls
        # And the class is still what a union with it admits.
        assert union(cls, int).is_valid(value), cls


class _Color(enum.Enum):
    RED = 1
    GREEN = 2


def test_an_enumeration_with_a_subclass_is_read_as_its_class() -> None:
    """A subclass makes instances of its own, so the members are not all.

    A class statement cannot derive from an enumeration with members; assigning
    `__bases__` to a plain class can, from CPython 3.15, and that class's own
    constructor makes an instance of the enumeration that is no member.
    """

    class Hue(enum.Enum):
        RED = 1
        GREEN = 2

    class Below:
        def __new__(cls) -> object:
            return object.__new__(cls)

    try:
        Below.__bases__ = (Hue,)
    except TypeError as refused:
        pytest.skip(f"this release refuses the base: {refused}")
    stray = Below()
    members = Validator(Literal[Hue.RED, Hue.GREEN])
    assert Validator(Hue).is_valid(stray)
    assert not members.is_valid(stray)
    assert Validator(Hue).relation_to(members) != "subset"


@runtime_checkable
class _HasX(Protocol):
    x: int


class _Pair(enum.Enum):
    A = 1
    B = "b"


class _Marked(enum.Enum):
    """Its own enumeration, whose member a test gives an attribute."""

    A = 1
    B = 2


def test_an_enumeration_is_its_members_to_a_refutation_as_to_a_proof() -> None:
    """One enumeration is one set, so a refutation reads its members as a proof does.

    `_Pair` is proved below `Literal[_Pair.A, _Pair.B]` and that union below
    `~_HasX`, neither member carrying `x`; refuting `_Pair` below `~_HasX` on an
    instance made past the members gave the chain an end it refutes. Read as its
    members, `_Pair` is below `~_HasX` and below every join of it, and its meet
    with `_HasX` is empty, the class below the complement of the member beside
    it. A member is read as it stands: given an `x`, it refutes the enumeration
    below `~_HasX` as it refutes its own literal, and the meet holds it.
    """
    not_x = complement(Validator(_HasX))
    pair = Validator(_Pair)
    assert pair.relation_to(Literal[_Pair.A, _Pair.B]) == "subset"
    assert Validator(Literal[_Pair.A, _Pair.B]).relation_to(not_x) == "subset"
    for supertype in (not_x, union(not_x, int), union(not_x, str), union(not_x, None)):
        assert pair.relation_to(supertype) == "subset"
    x_pair = intersection(Validator(_HasX), pair)
    assert x_pair.is_empty()
    assert x_pair.relation_to(nothing) == "subset"
    assert intersection(pair, _HasX, complement(None)).relation_to(nothing) == "subset"
    assert x_pair.relation_to(union(not_x, int)) == "subset"
    respelled = complement(intersection(_HasX, complement(int)))
    assert x_pair.relation_to(respelled) == "subset"

    # The tuples holding an `int` at `x` share no value with `_Pair`, whose
    # members are no tuples, as the union of the members says.
    holding = complement(union(not_x, intersection(None, complement(int))))
    tuples = intersection(tuple, holding)
    assert tuples.relation_to(complement(pair)) == "subset"

    _Marked.A.x = 1  # ty: ignore[missing-attribute]
    try:
        marked = Validator(_Marked)
        assert marked.relation_to(not_x) == "not_subset"
        assert Validator(Literal[_Marked.A]).relation_to(not_x) == "not_subset"
        x_marked = intersection(_HasX, marked)
        assert x_marked.is_valid(_Marked.A)
        assert not x_marked.is_empty()
        assert x_marked.relation_to(nothing) != "subset"
    finally:
        del _Marked.A.x  # ty: ignore[missing-attribute]


@pytest.mark.xfail(
    strict=True,
    reason=(
        "an enumeration is proved the union of its members because the class "
        "makes no other instance, and `object.__new__` makes one past it"
    ),
)
# TRUST: An enumeration's instances are made through it.
def test_an_instance_made_past_the_class_is_one_of_its_members() -> None:
    """The known-unsound case of reading an enumeration as its members.

    `_Color` and the union of its two members are decided one set. An
    instance `object.__new__` builds is admitted by the class atom and by no
    member's literal, so the inclusion has a value against it.
    """
    ghost = object.__new__(_Color)
    members = Validator(Literal[_Color.RED, _Color.GREEN])

    assert Validator(_Color).is_valid(ghost), "the walk asks `isinstance`"
    assert not members.is_valid(ghost), "no member is the ghost"
    assert Validator(_Color).relation_to(members) != "subset"


def test_a_meet_read_as_the_enumeration_refutes_on_a_member() -> None:
    """A meet whose member is below the others is that member."""

    class Carrying(Protocol):
        y: int

    class Paint(enum.Enum):
        RED = 1
        GREEN = 2

    for meet, supertype in (
        (intersection(Paint, union(str, Paint)), Carrying),
        (intersection(Paint, complement(Carrying)), list),
        (intersection(list[Paint], complement(Paint)), list[Carrying]),
    ):
        assert meet.relation_to(supertype) == "not_subset", meet
    assert intersection(Paint, union(str, Paint)).is_valid(Paint.RED)
    assert not Validator(Carrying).is_valid(Paint.RED)


class _Plain(enum.Enum):
    RED = 1


class _Number(enum.IntEnum):
    TWO = 2


@pytest.mark.parametrize(
    "subject",
    [
        bool,
        Annotated[int, at.Ge(2)],
        Annotated[str, at.MinLen(1)],
        tuple[()],
        tuple[int],
        list[str],
        set[str],
        {"a": int},
        dict,
    ],
)
def test_a_plain_value_of_a_kind_is_outside_a_table_of_another_exact_type(
    subject: object,
) -> None:
    """A literal pins the type, so the constant need not be a value the sets read."""
    assert Validator(subject).relation_to(Literal[_Plain.RED]) == "not_subset"
    assert Validator(subject).relation_to(Literal[_Plain.RED, b"x"]) == "not_subset"


def test_a_member_equal_to_a_plain_value_pins_another_type() -> None:
    """An `IntEnum` member equals a plain integer, and is refuted on that integer."""
    two = Annotated[int, at.Ge(2), at.Le(2)]
    assert Validator(two).relation_to(Literal[_Number.TWO]) == "not_subset"
    assert not Validator(Literal[_Number.TWO]).is_valid(2)
    assert Validator(bool).relation_to(Literal[9223372036854775808]) == "not_subset"


class _Ends(NamedTuple):
    x: int
    y: int


class _Span(_Ends, enum.Enum):
    """Each member is a tuple."""

    FIRST = (0, 1)
    SECOND = (1, 2)


class _Row(list, enum.Enum):
    """Each member is a list, which the frontend reads as a list literal."""

    ONE = ((1,),)


class _Table(dict, enum.Enum):
    ONE = ((("a", 1),),)


class _Bag(frozenset, enum.Enum):
    ONE = ((1,),)


class _Step(enum.Enum):
    """Each member is callable, and a callable is refused as a schema."""

    ONE = 1

    def __call__(self) -> int:
        return self.value


_CONTAINERS = [_Span.FIRST, _Row.ONE, _Table.ONE, _Bag.ONE, _Step.ONE]


@pytest.mark.parametrize(
    "member", _CONTAINERS, ids=lambda member: type(member).__name__
)
def test_a_member_is_the_constant_it_is_whatever_its_class_derives_from(
    member: enum.Enum,
) -> None:
    """A member over a container is no container literal.

    Read by what it is an instance of, the member over a list was the list
    literal `[1]`, which admits `[1]`, a value its own enumeration refuses, and
    the rest were refusals about a literal nobody wrote.
    """
    plain = member.value
    for schema in (
        Validator(member),
        Validator(Literal[member, "other"]),  # ty: ignore[invalid-type-form]
    ):
        assert schema.is_valid(member)
        assert not schema.is_valid(plain)
    itself = Validator(member)
    assert itself.is_subtype_of(type(member))
    assert not itself.is_empty()
    assert Validator([member]).is_valid([member])
    assert Validator({"step": member}).is_valid({"step": member})


def test_two_members_over_a_tuple_are_read_in_a_literal() -> None:
    """`typing` spreads a lone argument that is a tuple, so one member is two.

    `Literal[_Span.FIRST]` is `Literal[0, 1]` before any library reads it. The
    member written alone is the schema.
    """
    both = Validator(Literal[_Span.FIRST, _Span.SECOND])
    assert both.is_valid(_Span.FIRST)
    assert both.is_valid(_Span.SECOND)
    assert not both.is_valid((0, 1))
    assert Literal[_Span.FIRST] == Literal[0, 1]


@pytest.mark.parametrize(
    "member", _CONTAINERS, ids=lambda member: type(member).__name__
)
def test_a_relation_over_a_member_agrees_with_membership(member: enum.Enum) -> None:
    """The member is the one value of its set that these schemas can be asked of."""
    itself = Validator(member)
    others = [
        *(object, tuple, list, dict, frozenset, int, str, None, type(member)),
        *(tuple[int, int], tuple[int, ...], tuple[()], [1], [int], [], {}),
        *(list[int], list[str], dict[str, int], dict[str, str], {"a": int}),
        *(frozenset[int], frozenset[str], Literal[1, "a"]),
        *(Annotated[object, at.MinLen(1)], Annotated[object, at.MaxLen(0)]),
    ]
    for other in others:
        for asked in (Validator(other), complement(other)):
            answer = itself.relation_to(asked)
            admitted = asked.is_valid(member)
            assert answer in {"undecided", "subset" if admitted else "not_subset"}
            assert not (admitted and intersection(itself, asked).is_empty())
