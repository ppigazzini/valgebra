"""Broad generative soundness check for the decision procedure.

Arbitrary nested schemas ``a`` and ``b`` and an arbitrary value ``v`` are
generated, then the decision is held to real membership: ``is_subtype_of`` and
``is_equivalent`` never claim a relation membership contradicts, ``is_empty`` never
accepts a value, and every schema is a subtype of itself. This is deliberately
adversarial: a complement that is not a subtype of itself, or a pool merge that
gives one constant two indices, fails it.
"""

import enum
import itertools
import json
import math
from collections.abc import Callable
from decimal import Decimal
from types import GenericAlias
from typing import Annotated, Any, Literal, Protocol, runtime_checkable

import annotated_types as at
import pytest
from hypothesis import example, given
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
    union,
)

_bases = st.sampled_from([int, str, bool, float, bytes, None, complex, bytearray])
_lits = st.sampled_from(
    [
        Literal[0],
        Literal[1],
        Literal[-1],
        Literal[2],
        Literal["a"],
        Literal["b"],
        Literal[True],
    ]
)
_refines = st.integers(-2, 2).map(lambda n: Annotated[int, at.Ge(n)])
# Fixed recursive schemas, so the hunt also exercises recursion (uninhabited
# detection and coinductive subtyping) composed with everything else.
_recursive = st.sampled_from(
    [
        recursive(lambda t: union(None, {"value": int, "next": t})),
        recursive(lambda t: union(None, [t])),
        recursive(lambda t: union(int, str, [t], {str: t})),
    ]
)
_leaf = st.one_of(_bases, _lits, _refines, _recursive)


def _extend(children: st.SearchStrategy) -> st.SearchStrategy:
    pair = st.tuples(children, children)
    return st.one_of(
        children.map(lambda c: ("list", c)),
        pair.map(lambda p: ("fixed", p[0], p[1])),
        children.map(lambda c: ("tail", c)),
        children.map(lambda c: ("dict", c)),
        children.map(lambda c: ("record", c)),
        pair.map(lambda p: ("union", p[0], p[1])),
        pair.map(lambda p: ("intersection", p[0], p[1])),
        children.map(lambda c: ("complement", c)),
    )


_specs = st.recursive(_leaf, _extend, max_leaves=12)

_BUILDERS = {
    "list": lambda a: [a[0]],
    "fixed": lambda a: [a[0], a[1]],
    "tail": lambda a: [a[0], ...],
    "dict": lambda a: {str: a[0]},
    "record": lambda a: {"k": a[0], "j?": a[0]},
    "union": lambda a: union(a[0], a[1]),
    "intersection": lambda a: intersection(a[0], a[1]),
    "complement": lambda a: complement(a[0]),
}


def _build(spec: object) -> object:
    if not isinstance(spec, tuple) or not spec:
        return spec
    tag = spec[0]
    if not isinstance(tag, str):
        return spec
    return _BUILDERS[tag]([_build(child) for child in spec[1:]])


_scalars = st.one_of(
    st.integers(-3, 3),
    st.text(max_size=2),
    st.booleans(),
    st.floats(allow_nan=False, allow_infinity=False, min_value=-5, max_value=5),
    st.none(),
    st.binary(max_size=2),
)
_values = st.recursive(
    _scalars,
    lambda c: st.one_of(
        st.lists(c, max_size=3),
        st.dictionaries(st.text(max_size=2), c, max_size=3),
        st.tuples(c, c),
        st.frozensets(st.integers(-3, 3), max_size=3),
    ),
    max_leaves=8,
)


@given(sa=_specs, sb=_specs, v=_values)
def test_decision_is_sound_against_membership(
    sa: object, sb: object, v: object
) -> None:
    # Reflexivity and the other necessary properties are asserted in
    # test_necessary_properties.py; recursion reflexivity holes are tracked in
    # test_completeness_ledger.py. This fuzzer holds the decision to membership.
    a, b = _build(sa), _build(sb)
    left, right = Validator(a), Validator(b)
    in_a = left.is_valid(v)
    if left.is_subtype_of(b) and in_a:
        assert right.is_valid(v)
    if left.is_empty():
        assert not in_a
    if left.is_equivalent(b):
        assert in_a == right.is_valid(v)


# THEORY: emptiness-and-the-relation-below-nothing-are-two-procedures
@given(sa=_specs, sb=_specs)
def test_a_set_is_empty_exactly_where_it_is_below_nothing(
    sa: object, sb: object
) -> None:
    """A set holds no value exactly where it is included in the empty one."""
    a, b = _build(sa), _build(sb)
    for drawn in (Validator(a), intersection(a, b), intersection(a, complement(b))):
        assert drawn.is_empty() == (drawn.relation_to(nothing) == "subset")


def test_a_range_covered_by_two_hundred_others_is_empty() -> None:
    """A range with ranges covering it taken out is empty, however many cover it.

    Each range is written as JSON Schema means one, an `int` or a
    whole `float` and no `bool`, so the meet holds 200 complements of a meet of unions.
    Read a complement at a time they spend the decision's steps, so `is_empty` asks the
    relation below `nothing`, which reads them as one set.
    """
    integer = intersection(
        union(int, Annotated[float, at.MultipleOf(1)]), complement(bool)
    )

    def ranged(low: int, high: int) -> Validator[object]:
        bounds = (at.Ge(low), at.Le(high))
        return intersection(
            union(Annotated[float, *bounds], Annotated[int, *bounds]), integer
        )

    covering = [ranged(10 * low, 10 * low + 9) for low in range(200)]
    covered = intersection(ranged(0, 1999), *map(complement, covering))
    assert covered.relation_to(nothing) == "subset"
    assert covered.is_empty()
    left = intersection(ranged(0, 2000), *map(complement, covering))
    assert left.is_valid(2000)
    assert not left.is_empty()


def _json_safe(value: object) -> bool:
    try:
        json.dumps(value)
    except (TypeError, ValueError):
        return False
    return True


@given(sa=_specs, v=_values)
def test_membership_walks_and_paths_agree(sa: object, v: object) -> None:
    # Metamorphic checks needing no oracle: the fast and explaining walks agree,
    # the JSON path matches validating the parsed value, and ensure returns the
    # input unchanged exactly when it is a member.
    compiled = Validator(_build(sa))
    member = compiled.is_valid(v)
    try:
        compiled.validate(v)
        explained = True
    except ValidationError:
        explained = False
    assert member == explained
    if _json_safe(v):
        text = json.dumps(v)
        assert compiled.is_valid_json(text) == compiled.is_valid(json.loads(text))
    if member:
        assert compiled.ensure(v) is v


class _Flip(type):
    """A metaclass whose ``isinstance`` alternates, so the class is not a set."""

    answers = 0

    def __instancecheck__(cls, instance: object) -> bool:
        _Flip.answers += 1
        return _Flip.answers % 2 == 1


class _Coin(metaclass=_Flip):
    """A class whose membership is a coin toss rather than a fixed set."""


class _Pure:
    """An ordinary class, whose membership is `isinstance` and nothing else."""


def _alternating() -> object:
    """Build a predicate that answers differently each time it is asked."""
    state = {"answers": 0}

    def coin(_value: object) -> bool:
        state["answers"] += 1
        return state["answers"] % 2 == 1

    return at.Predicate(coin)


def test_a_callback_atom_is_not_reported_empty_against_itself() -> None:
    """``A ∩ ¬A = ∅`` is a law about *sets*, and a predicate is not one.

    The walk evaluates each occurrence separately, so an answer that alternates
    puts one value in both ``A`` and ``¬A``. Reporting the meet empty would be a
    proof with a witness standing against it, which is the shape of an unsound
    verdict rather than a conservative one.
    """
    predicate = Annotated[int, _alternating()]
    meet = Validator(intersection(predicate, complement(predicate)))

    # Two runs, because the witness depends on which parity the alternation is
    # at when the walk reaches the first member, and the members of a meet are
    # held in the normal form's order rather than the written one. One of the
    # two runs admits the value, and that is the witness the law would be
    # standing against.
    assert any(meet.is_valid(7) for _ in range(2)), "the answers admit the value"
    assert not meet.is_empty(), "so the meet is not empty"


def test_a_hooked_class_is_not_reported_empty_against_itself() -> None:
    """The same law, and the same reason, one atom along.

    ``isinstance`` against a metaclass that overrides ``__instancecheck__`` runs
    user code, so the class is not a fixed set either. A class whose metaclass
    leaves the hooks alone *is* one, and the law still applies to it -- the
    restriction is to the atoms it does not hold for, not to the law.
    """
    hooked = Validator(intersection(_Coin, complement(_Coin)))
    # Two runs, for the reason the predicate above needs them.
    assert any(hooked.is_valid(7) for _ in range(2)), "the answers admit the value"
    assert not hooked.is_empty(), "so the meet is not empty"

    pure = Validator(intersection(_Pure, complement(_Pure)))
    assert not pure.is_valid(_Pure()), "no value is in a class and outside it"
    assert pure.is_empty(), "and the law still decides that"


# THEORY: an-opaque-part-has-two-bounds
@pytest.mark.parametrize("callback", ["predicate", "hooked class"])
@pytest.mark.parametrize(
    ("held", "value"),
    [
        (lambda part: {"c": part}, {"c": 7}),
        (lambda part: {"c?": part, "d": str}, {"c": 7, "d": ""}),
        (lambda part: {"c": part, object: object}, {"c": 7}),
        (lambda part: tuple[part, str], (7, "")),
        (lambda part: [tuple[part, str]], [(7, "")]),
        (lambda part: {"d": {"c": part}}, {"d": {"c": 7}}),
    ],
    ids=["record", "optional", "open", "tuple", "list of tuples", "nested"],
)
def test_a_container_is_not_proved_below_its_split_by_a_callback(
    callback: str, held: Callable[[object], object], value: object
) -> None:
    """A value the callback answers apart is in the whole and in neither half.

    The halves ask the callback once each, so an answer that alternates refuses a value
    in the first and, through the complement, in the second. ``"subset"`` would tell a
    caller to skip the check that refuses it.
    """
    part = Annotated[int, _alternating()] if callback == "predicate" else _Coin
    whole = Validator(held(Validator(int)))
    outside = complement(part)
    for halves in (
        union(held(Validator(part)), held(outside)),
        union(
            held(intersection(int, part)),
            held(intersection(int, outside)),
        ),
    ):
        answers = [halves.is_valid(value) for _ in range(4)]
        assert whole.is_valid(value)
        assert not all(answers), "the split refuses a value of the whole"
        assert whole.relation_to(halves) == "undecided"
        assert not whole.is_subtype_of(halves)
        assert not whole.is_equivalent(halves)
        assert not intersection(whole, complement(halves)).is_empty()


def test_a_list_of_lists_is_not_reported_empty_against_itself() -> None:
    """The complement law asks for a set at any depth, and under a length bound."""
    answers = iter([True, False] * 8)
    coin = at.Predicate(lambda _value: next(answers))
    rows = Validator([Validator([Annotated[int, coin]])])
    meet = intersection(rows, complement(rows))
    assert meet.is_valid([[7]]), "the two answers admit the value"
    assert not meet.is_empty()
    assert meet.relation_to(nothing) == "undecided"
    assert Validator(anything).relation_to(union(rows, complement(rows))) == "undecided"


def test_a_pattern_over_text_and_bytes_holds_no_byte_string() -> None:
    """A pattern matches the text of a ``str``, so its set holds no ``bytes``.

    The base ``str | bytes`` admits byte strings and the pattern refuses every
    one, so the refinement is the strings the pattern matches. Read over
    ``bytes`` as well, the set would prove the empty byte string below it,
    empty a meet holding ``b"a"``, and refute its inclusion in ``str``. Each
    assertion below has a value standing behind it.
    """
    pattern = Validator(Annotated[str | bytes, Regex("a*")])
    empty_bytes = Validator(Annotated[bytes, at.MaxLen(0)])
    assert empty_bytes.is_valid(b"")
    assert not pattern.is_valid(b"")
    assert empty_bytes.relation_to(pattern) == "not_subset"

    outside = Validator(intersection(Literal[b"a"], complement(pattern)))
    assert outside.is_valid(b"a")
    assert not outside.is_empty()
    assert Validator(Literal[b"a"]).relation_to(pattern) == "not_subset"

    assert pattern.relation_to(str) == "subset"
    assert pattern.is_equivalent(Annotated[str, Regex("a*")])


def _sign(value: float) -> bool:
    return math.copysign(1.0, value) > 0


# THEORY: a-constant-is-the-values-equal-to-it
def test_a_float_zero_literal_is_not_proved_below_a_sign_predicate() -> None:
    """``Literal[0.0]`` holds ``-0.0``, which a sign test refuses.

    The constant passes the predicate and its equal does not, so a proof
    standing on the constant would claim a value the supertype refuses.
    """
    positive = Annotated[float, _sign]
    literal = Validator(Literal[0.0])  # ty: ignore[invalid-type-form]
    assert literal.is_valid(-0.0)
    assert not Validator(positive).is_valid(-0.0)
    assert literal.relation_to(positive) == "undecided"
    assert not literal.is_subtype_of(positive)
    # A refutation by the constant stands, since `0.0` is a value of the literal.
    negative = Annotated[float, lambda x: math.copysign(1.0, x) < 0]
    assert literal.relation_to(negative) == "not_subset"


# THEORY: a-constant-is-the-values-equal-to-it
def test_a_decimal_literal_is_not_proved_below_a_predicate_on_its_exponent() -> None:
    """``Literal[Decimal("1.00")]`` holds ``Decimal("1.0")``, which has one place.

    A check for two decimal places is the predicate a money field carries, and
    two equal ``Decimal`` values answer it apart. The literal stays proved
    below the schemas that answer equal values alike.
    """
    two_places = Annotated[Decimal, lambda d: d.as_tuple().exponent == -2]
    literal = Validator(Literal[Decimal("1.00")])  # ty: ignore[invalid-type-form]
    assert literal.is_valid(Decimal("1.0"))
    assert not Validator(two_places).is_valid(Decimal("1.0"))
    assert literal.relation_to(two_places) == "undecided"
    assert literal.relation_to(Decimal) == "subset"
    assert literal.relation_to(Annotated[Decimal, at.Gt(Decimal(0))]) == "subset"


class _CaseFree(str):
    """A ``str`` whose ``==`` ignores case, hashed to match."""

    __slots__ = ()

    def __eq__(self, other: object) -> bool:
        return isinstance(other, str) and self.lower() == other.lower()

    def __hash__(self) -> int:
        return hash(self.lower())


class _Folded(str):
    """A ``str`` whose ``==`` compares ``casefold``: ``"ss"`` and ``"ß"`` are one."""

    __slots__ = ()

    def __eq__(self, other: object) -> bool:
        return isinstance(other, str) and self.casefold() == other.casefold()

    def __hash__(self) -> int:
        return hash(self.casefold())


class _BytesCaseFree(bytes):
    """A ``bytes`` whose ``==`` ignores ASCII case."""

    __slots__ = ()

    def __eq__(self, other: object) -> bool:
        return isinstance(other, bytes) and self.lower() == other.lower()

    def __hash__(self) -> int:
        return hash(self.lower())


class _Mod7(int):
    """An ``int`` equal to every integer it is congruent to modulo 7."""

    __slots__ = ()

    def __eq__(self, other: object) -> bool:
        return isinstance(other, int) and (int(self) - int(other)) % 7 == 0

    def __hash__(self) -> int:
        return int(self) % 7


class _Sign(float):
    """A ``float`` equal to every float of its sign."""

    __slots__ = ()

    def __eq__(self, other: object) -> bool:
        return isinstance(other, float) and (self > 0) == (other > 0)

    def __hash__(self) -> int:
        return int(self > 0)


class _Number(enum.IntEnum):
    ONE = 1


#: A builtin subclass's constant, a supertype reading the builtin's storage,
#: and a value its literal holds that the supertype refuses.
_READ_APART: list[tuple[object, object, object]] = [
    (_CaseFree("a"), Annotated[str, Regex("a")], _CaseFree("A")),
    (_CaseFree("a"), Annotated[str, at.Ge("a")], _CaseFree("A")),
    (_Folded("ss"), Annotated[str, at.Len(2, 2)], _Folded("ß")),
    (_BytesCaseFree(b"a"), Annotated[bytes, at.Ge(b"a")], _BytesCaseFree(b"A")),
    (_Mod7(1), Annotated[int, at.Ge(1)], _Mod7(-6)),
    (_Mod7(1), Annotated[int, at.Le(1)], _Mod7(8)),
    (_Mod7(2), Annotated[int, at.MultipleOf(2)], _Mod7(9)),
    (_Sign(1.5), Annotated[float, at.Ge(1)], _Sign(0.25)),
]


# THEORY: a-constant-is-the-values-equal-to-it
@pytest.mark.parametrize(("constant", "supertype", "equal"), _READ_APART)
def test_a_builtin_subclass_with_its_own_equality_is_not_proved_by_its_constant(
    constant: object, supertype: object, equal: object
) -> None:
    """A builtin subclass's literal holds a value its own ``==`` joins and atoms refuse.

    ``Literal[c]`` is every value of ``c``'s type equal to it, and a pattern, a
    length, a bound and a step read the builtin's storage, which an ``==`` the
    subclass defines need not respect: the constant passes, a value equal to it
    does not. Neither the relation nor the meet with the complement stands on
    the constant.
    """
    literal = Validator(Literal[constant])  # ty: ignore[invalid-type-form]
    assert literal.is_valid(equal)
    assert not Validator(supertype).is_valid(equal)
    assert literal.relation_to(supertype) != "subset"
    meet = intersection(literal, complement(supertype))
    assert meet.is_valid(equal)
    assert not meet.is_empty()


# THEORY: a-constant-is-the-values-equal-to-it
def test_a_subclass_keeping_its_builtins_equality_is_proved() -> None:
    """An ``IntEnum``'s ``==`` is ``int``'s, so its equal values hold one integer.

    The bound reads that integer for every value the literal holds, so the
    constant speaks for the literal as an ``int`` constant does.
    """
    literal = Validator(Literal[_Number.ONE])
    assert literal.relation_to(Annotated[int, at.Ge(1)]) == "subset"


def test_a_proof_reading_the_constants_type_stands_for_its_literal() -> None:
    """A literal's values all have the constant's exact type, which a kind reads.

    `_CaseFree("a")`'s literal holds `_CaseFree("A")` as well, and both are a
    `str` and no `int`, so the literal is below `str`, below its own class and
    outside `int`, as far inside a list as at the top. A pattern reads the
    characters, which the two do not share, and proves nothing by the constant.
    """
    literal = Validator(Literal[_CaseFree("a")])  # ty: ignore[invalid-type-form]
    assert literal.relation_to(str) == "subset"
    assert literal.relation_to(instance_of(_CaseFree)) == "subset"
    assert intersection(literal, int).relation_to(nothing) == "subset"
    assert literal.relation_to(complement(int)) == "subset"
    items = Validator(list[Literal[_CaseFree("a")]])  # ty: ignore[invalid-type-form]
    assert items.relation_to(list[str]) == "subset"
    assert literal.relation_to(Annotated[str, Regex("a")]) != "subset"


class _StatesFractions:
    """A class stating `fractions` as its module, each instance equal to all."""

    __module__ = "fractions"

    def __init__(self, value: int) -> None:
        self.value = value

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _StatesFractions)

    def __hash__(self) -> int:
        return 0

    def __ge__(self, other: int) -> bool:
        return self.value >= other

    def __len__(self) -> int:
        return self.value


def test_a_class_stating_a_standard_library_module_is_not_its_type() -> None:
    """A standard-library type is the class its module binds.

    A class body can state any `__module__`, so `_StatesFractions(5)` is no
    `Fraction`: its literal holds `_StatesFractions(0)`, which `Ge(3)` and
    `MinLen(3)` refuse, and its constant proves neither. `Decimal`'s does.
    """
    literal = Validator(Literal[_StatesFractions(5)])  # ty: ignore[invalid-type-form]
    assert literal.is_valid(_StatesFractions(0))
    for atom in (at.Ge(3), at.MinLen(3)):
        assert not Validator(Annotated[object, atom]).is_valid(_StatesFractions(0))
        assert literal.relation_to(Annotated[object, atom]) != "subset"
    decimal = Validator(Literal[Decimal(5)])  # ty: ignore[invalid-type-form]
    assert decimal.relation_to(Annotated[object, at.Ge(3)]) == "subset"


class _ByX:
    """Two instances are equal when their ``x`` is, whatever their ``y``."""

    def __init__(self, x: int, y: int) -> None:
        self.x = x
        self.y = y

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _ByX) and other.x == self.x

    def __hash__(self) -> int:
        return hash(self.x)


@runtime_checkable
class _HasOneY(Protocol):
    y: Literal[1]


# THEORY: a-constant-is-the-values-equal-to-it
def test_an_attribute_record_tells_two_equal_constants_apart() -> None:
    """An attribute record reads what two equal instances hold apart.

    ``_ByX(1, 1) == _ByX(1, 2)``, so the literal of the first holds the second,
    and a protocol requiring ``y == 1`` admits the constant and refuses its
    equal. No callback is asked, so only the attribute record stops the proof.
    """
    literal = Validator(Literal[_ByX(1, 1)])  # ty: ignore[invalid-type-form]
    assert literal.is_valid(_ByX(1, 2))
    assert not Validator(_HasOneY).is_valid(_ByX(1, 2))
    assert literal.relation_to(_HasOneY) == "undecided"


class _Color(enum.Enum):
    RED = 1


# THEORY: a-constant-is-the-values-equal-to-it
def test_a_literal_that_is_its_whole_class_is_proved_below_a_predicate() -> None:
    """Where the constant is the literal's one value, its membership is the proof.

    An ``int``, a nonzero float and an ``Enum``'s member are the only values of
    their literals, so running the predicate on the constant decides the pair
    both ways.
    """
    assert (
        Validator(Literal[5]).relation_to(Annotated[int, lambda x: x > 0]) == "subset"
    )
    assert (
        Validator(Literal[5]).relation_to(Annotated[int, lambda x: x < 0])
        == "not_subset"
    )
    one_and_a_half = Literal[1.5]  # ty: ignore[invalid-type-form]
    assert Validator(one_and_a_half).relation_to(Annotated[float, _sign]) == "subset"
    red = Annotated[_Color, lambda color: color.value == 1]
    assert Validator(Literal[_Color.RED]).relation_to(red) == "subset"


def _raises(value: object) -> bool:
    raise ValueError(value)


_JSON = recursive(lambda j: union(None, bool, int, float, str, [j], {str: j}))

#: A literal beside every value it holds that the law can name: the constant,
#: and the values `==` joins to it within its type.
_LITERALS: list[tuple[object, list[object]]] = [
    (Literal["paid"], ["paid"]),
    (Literal["a", "b"], ["a", "b"]),
    (Literal[0], [0]),
    (Literal[0.0], [0.0, -0.0]),  # ty: ignore[invalid-type-form]
    (Literal[1.5], [1.5]),  # ty: ignore[invalid-type-form]
    (
        Literal[Decimal("1.00")],  # ty: ignore[invalid-type-form]
        [Decimal("1.00"), Decimal("1.0"), Decimal(1)],
    ),
    (Literal[_Color.RED], [_Color.RED]),
]

_NEGATIVE = Annotated[float, lambda x: not _sign(x)]
_ONE_PLACE = Annotated[Decimal, lambda d: d.as_tuple().exponent == -1]
_RAISING = Annotated[Any, _raises]

#: Members that run code on the constant: two sign tests, two tests of a
#: decimal's places, a predicate that raises, and a recursive universe. Each
#: test the constant fails admits a value equal to it.
_CALLBACKS = st.sampled_from(
    [
        Annotated[float, _sign],
        _NEGATIVE,
        Annotated[Decimal, lambda d: d.as_tuple().exponent == -2],
        _ONE_PLACE,
        _RAISING,
        _JSON,
    ]
)


# THEORY: a-constant-is-the-values-equal-to-it
@given(
    literal=st.sampled_from(_LITERALS),
    beside=st.lists(
        st.tuples(st.one_of(_specs.map(_build), _CALLBACKS), st.booleans()),
        min_size=1,
        max_size=3,
    ),
)
@example(literal=_LITERALS[3], beside=[(_NEGATIVE, False)])
@example(literal=_LITERALS[5], beside=[(_ONE_PLACE, False)])
@example(literal=_LITERALS[0], beside=[(_RAISING, False)])
def test_a_meet_holding_a_literal_is_decided_as_its_values_are_walked(
    literal: tuple[object, list[object]], beside: list[tuple[object, bool]]
) -> None:
    """A meet holding a literal is empty only where no value of it is admitted.

    The literal's values are named in full, so a meet proved inhabited must
    admit one of them too, and the literal proved below the complement of the
    other members must have every value admitted there: a value the walk stops
    at is refused by a set and its complement alike. A member is drawn bare or
    as the complement of its meet with the literal, the spelling a universe met
    into every member of a schema builds.
    """
    schema, values = literal
    members = [
        complement(intersection(schema, member)) if negated else member
        for member, negated in beside
    ]
    meet = intersection(schema, *members)
    answer = meet.relation_to(nothing)
    admitted = [value for value in values if meet.is_valid(value)]
    if answer == "subset":
        assert not admitted, f"proved empty, and admits {admitted!r}"
    if answer == "not_subset":
        assert admitted, "proved inhabited, and admits none of its values"
    outside = complement(intersection(*members))
    if Validator(schema).relation_to(outside) == "subset":
        refused = [value for value in values if not outside.is_valid(value)]
        assert not refused, f"proved below the complement, which refuses {refused!r}"


# THEORY: a-constant-is-the-values-equal-to-it
def test_a_literal_met_with_a_deep_complement_is_decided_by_its_constant() -> None:
    """A literal met beside a universe meets no depth bound.

    `Literal["paid"] & ~(Literal["paid"] & JSON)` nests deeper than the set
    representation reads, and the constant is in the inner meet, so out of its
    complement. A literal set minus the complements of the universe met into
    each piece is a union distributed over the universe it is met with,
    and it is empty the same way. A predicate raising on the constant
    is refused by itself and by its complement, and decides nothing.
    """
    paid = Literal["paid"]
    assert intersection(paid, complement(intersection(paid, _JSON))).is_empty()
    status = Literal["open", "paid", "void"]
    tagged = Annotated[str, Regex(r"^re_[a-z0-9]{8}$")]
    removed = [Literal["paid"], Literal["open"], union(tagged, Literal["void"])]
    spelled = intersection(
        _JSON,
        status,
        *(complement(intersection(piece, _JSON)) for piece in removed),
    )
    assert spelled.is_empty()
    assert not any(spelled.is_valid(value) for value in ("open", "paid", "void"))
    raising = Annotated[str, _raises]
    assert intersection(paid, raising).relation_to(nothing) == "undecided"
    assert intersection(paid, complement(raising)).relation_to(nothing) == "undecided"


def _admits(_value: object) -> bool:
    return True


def _admits_none(_value: object) -> bool:
    return False


_ADMITS_NONE = Annotated[Any, _admits_none]

#: An integer refinement whose predicate raises on every value: the walk stops
#: on each, and refuses it from the set and from its complement alike.
_STOPS = Validator(Annotated[int, _raises])


# THEORY: the-decision-has-three-answers
@pytest.mark.parametrize(
    ("subject", "supertype"),
    [
        (Literal[5], union(_STOPS, complement(_STOPS))),
        (Literal[5], _STOPS),
        (Literal[5], complement(_STOPS)),
        (union(Literal[5], Literal["x"]), union(_STOPS, complement(_STOPS))),
        (
            complement(union(_STOPS, complement(_STOPS))),
            complement(union(Annotated[str, Regex("abc|abcd|x")], Literal[5])),
        ),
        (complement(union(_STOPS, complement(_STOPS))), complement(Literal[5])),
    ],
)
def test_a_constant_the_walk_stopped_on_refutes_nothing(
    subject: object, supertype: object
) -> None:
    """A stopped walk is no value outside a set, read directly or respelled.

    `T | ~T` holds every value and `~(T | ~T)` none, whatever a stop denotes,
    so neither relation is refuted. The constant `5` stops `T`'s walk, which
    refuses it from both branches: read as a non-member it refuted the literal
    below the union, and the respelling of `~(T | ~T) <= ~L` as `L <= T | ~T`
    carried that refutation to a subject with no value.
    """
    assert Validator(subject).relation_to(supertype) != "not_subset"


# THEORY: the-decision-has-three-answers
def test_a_part_that_decides_still_decides_beside_a_stop() -> None:
    """A meet another member refuses is refused, a union another branch admits.

    The walk reads a stop as the third value of Kleene's strong logic, so a
    refusal beside it is a refusal and an admission an admission.
    """
    assert Validator(Literal[5]).relation_to(intersection(_STOPS, str)) == "not_subset"
    assert Validator(Literal[5]).relation_to(union(_STOPS, int)) == "subset"


#: Members no lowering reads: predicates answering every value one way, one
#: that raises, and a member nested past the depth the set representation
#: reads.
_UNREAD = st.sampled_from(
    [
        Annotated[Any, _admits],
        _ADMITS_NONE,
        _RAISING,
        union(str, list[list[list[list[list[list[int]]]]]]),
    ]
)


# THEORY: a-cut-reference-proves
@given(sa=_specs, sb=_specs, unread=_UNREAD, v=_values)
def test_a_meet_stays_empty_beside_a_member_no_lowering_reads(
    sa: object, sb: object, unread: object, v: object
) -> None:
    """A meet beside a member no lowering reads proves only what it holds.

    The reading that leaves an unread member out is a superset of the meet, so
    its emptiness is a proof and its inhabitance none: the meet of three proved
    empty admits no value, and a meet holding a predicate that admits nothing,
    which is empty, is never answered inhabited and refutes nothing below it.
    """
    a, b = _build(sa), _build(sb)
    three = intersection(a, b, unread)
    if three.is_empty():
        assert not three.is_valid(v)
    admits_none = intersection(a, _ADMITS_NONE)
    assert admits_none.relation_to(nothing) != "not_subset"
    assert admits_none.relation_to(b) != "not_subset"


# THEORY: a-cut-reference-proves
def test_a_meet_of_patterns_is_empty_beside_a_predicate() -> None:
    """Two patterns no string matches both of stay apart beside a predicate.

    As a meet of three and as one refinement holding all three constraints,
    the two spellings `Annotated` gives one set; and beside the recursive
    universe every member is met with. A pattern beside a predicate
    is below the pattern, and is refuted by another pattern only on a text the
    walk admits to it, the predicate run on the text: one the predicate refuses
    names nothing.
    """
    email = Annotated[str, Regex(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")]
    tagged = Annotated[str, Regex(r"^re_[a-z0-9]{8}$")]
    odd = Annotated[str, lambda s: len(s) % 2 == 1]
    assert intersection(email, tagged, odd).is_empty()
    tier = Literal["free", "pro"]
    universe = intersection(
        str,
        intersection(email, _JSON),
        complement(intersection(tier, _JSON)),
        intersection(tagged, _JSON),
    )
    assert universe.is_empty()
    a_and_p = Annotated[str, Regex("^a+$"), _admits]
    both = Annotated[str, Regex("^a+$"), Regex("^b+$"), lambda s: len(s) % 2 == 1]
    assert Validator(both).is_empty()
    assert Validator(a_and_p).relation_to(Annotated[str, Regex("^a+$")]) == "subset"
    assert Validator(a_and_p).relation_to(Annotated[str, Regex("^b+$")]) == "not_subset"
    a_and_none = Annotated[str, Regex("^a+$"), _admits_none]
    assert (
        Validator(a_and_none).relation_to(Annotated[str, Regex("^b+$")]) == "undecided"
    )


# THEORY: kinds-decompose-emptiness
def test_a_meet_with_a_union_of_guarded_patterns_is_empty() -> None:
    """A meet with a union of patterns guarded to their kind is empty by kind.

    JSON Schema applies `pattern` to strings alone, so the
    string schema it builds is `str & (~str | Regex(p))`. An integer meets no
    such branch, so it meets no union of them, and the meet is empty whatever
    the patterns are, which a decision reading the union whole has to see too.
    """

    def guarded(pattern: str) -> object:
        return intersection(str, union(complement(str), Annotated[str, Regex(pattern)]))

    integral = union(int, Annotated[float, at.MultipleOf(1)])
    integer = intersection(integral, complement(bool))
    either = union(guarded("^ga_[a-z0-9]{6}$"), guarded("^gb_[a-z0-9]{6}$"))
    assert intersection(integer, guarded("^ga_[a-z0-9]{6}$")).is_empty()
    assert intersection(integer, either).is_empty()
    assert Validator(either).is_valid("gb_abc123")
    assert not Validator(either).is_empty()
    assert Validator(int).relation_to(either) == "not_subset"


# THEORY: a-record-splits-across-a-union
def test_a_meet_of_open_records_holds_the_dict_of_its_required_fields() -> None:
    """Open records met hold the dict of the fields they require.

    Each record admits any other key whose value is in the recursive universe,
    so the meet holds `{"tag": "t0"}` and refutes a record fixing another tag on
    it. A field one record requires and another reads through its catch-all
    meets that catch-all's type, so `{"tag": str}` beside `dict[str, int]`
    holds nothing.
    """
    record = {str: _JSON}

    def tagged(tag: object) -> object:
        return intersection(record, {"tag": tag, "kids?": [_JSON], str: _JSON})

    first, second = tagged(Literal["t0"]), tagged(Literal["t1"])
    assert Validator(first).is_valid({"tag": "t0"})
    assert Validator(first).relation_to(second) == "not_subset"
    assert intersection({"tag": str}, {str: int}).is_empty()
    assert not intersection({"tag": str}, {str: str}).is_empty()


# THEORY: two-fixpoints-one-procedure
def test_a_meet_of_guarded_records_is_decided_clause_by_clause() -> None:
    """A meet of keywords guarded to their kind is decided one clause at a time.

    JSON Schema applies a keyword to its kind alone, so an
    object schema is `OBJ & (~OBJ | R) & (~OBJ | Q)`: a meet of two unions of
    two, four clauses. Each `~OBJ` branch meets `OBJ` in nothing, so two tags
    fixed two ways meet in nothing, and one tag beside a required one meets in
    the dict holding it.
    """
    record = {str: _JSON}

    def guarded(keyword: object) -> object:
        return union(complement(record), keyword)

    def tagged(tag: object) -> object:
        return {"tag": tag, str: _JSON}

    t0, t1 = guarded(tagged(Literal["t0"])), guarded(tagged(Literal["t1"]))
    assert intersection(record, t0, t1).is_empty()
    one = intersection(record, t0, guarded({"tag": _JSON, str: _JSON}))
    assert Validator(one).is_valid({"tag": "t0"})
    assert Validator(one).relation_to(nothing) == "not_subset"


# THEORY: a-record-splits-across-a-union
def test_two_open_records_met_are_one_record() -> None:
    """Open records met in a meet are one record, and are related as one.

    Each record admits any other key whose value is in the recursive universe,
    which the set representation cuts and cannot prove anything of. The
    records met fix `tier` to `"pro"`, so the meet is below a record fixing it
    so, asked as an inclusion, as the emptiness of the difference, and as one
    record minus the third below the other's complement. A predicate beside
    the records leaves the proof standing.
    """
    user = {"id": str, "tier": Literal["free", "pro"], str: _JSON}
    required = {"tier": Literal["pro", "enterprise"], str: _JSON}
    pro = {"tier": Literal["pro"], str: _JSON}
    met = intersection(user, required)
    assert met.is_valid({"id": "a", "tier": "pro", "seen": [1, "b"]})
    assert met.relation_to(pro) == "subset"
    assert intersection(user, required, complement(pro)).is_empty()
    assert intersection(user, complement(pro)).relation_to(complement(required)) == (
        "subset"
    )
    assert intersection(user, required, _ADMITS_NONE).relation_to(pro) == "subset"
    # A map minus a map it is below stays empty beside a predicate.
    natural = Annotated[int, at.Ge(0)]
    apart = intersection(
        complement({str: complement(natural)}),
        {str: complement(int)},
        _ADMITS_NONE,
    )
    assert apart.is_empty()


# THEORY: a-record-splits-across-a-union, a-cut-reference-proves
def test_records_met_over_a_guarded_fixpoint_are_related_as_one_record() -> None:
    """A field one record guards to its kind over a fixpoint meets the other's.

    JSON Schema reads an `allOf` member narrowing an array
    field's items as the field `([T] | ~list) & json`: the items keyword applies
    to an array alone, in the universe of JSON values. Met with a record whose
    field is `list[str]`, the field is `list[str] & ([T] | ~list) & json`, whose
    clause `list[str] & ~list` is empty by kind, so the meet is below the record
    whose field is `list[T]`, open, closed and with the universe's clause alike.
    """
    tag = Literal["a", "b"]
    guard = intersection(union([tag], complement(list[Any])), _JSON)
    narrowed = Validator({"tags": [tag]})
    met = intersection({"tags": [str]}, {"tags?": guard})
    assert met.relation_to(narrowed) == "subset"
    assert met.relation_to({"tags": [Literal["a"]]}) == "not_subset"
    opened = intersection(
        Validator({"tags": [str], anything: anything}),
        Validator({"tags?": guard, anything: anything}),
    )
    open_record = {"tags": [tag], anything: anything}
    assert opened.relation_to(open_record) == "subset"
    clauses = intersection({"tags": [str], str: _JSON}, {"tags?": guard, str: _JSON})
    assert clauses.relation_to(open_record) == "subset"
    assert clauses.is_valid({"tags": ["a"], "other": [None]})


# THEORY: kinds-decompose-emptiness
def test_a_guard_beside_a_member_of_the_kind_it_complements_is_its_branch() -> None:
    """A guard's complement of a whole kind shares no value with a member of it.

    JSON Schema guards a keyword to its kind, `~dict | R` and
    `[T] | ~list`, and meets it with the object or array it applies to, which it
    spells as a record or a list rather than as `dict` or `list`. The complement
    of every dict holds no record, and the complement of every list no list of
    strings, so the meet is the records', and below the record the narrowed
    items give. This is what an `allOf` member narrowing an array field's items
    compiles to.
    """
    tag = Literal["a", "b"]
    guard = intersection(union([tag], complement(list[Any])), _JSON)
    held = intersection(
        {"tags": [str], str: _JSON},
        union({"tags?": guard, str: _JSON}, complement(dict[Any, Any])),
        _JSON,
    )
    assert held.relation_to(Validator({"tags": [tag], anything: anything})) == "subset"
    assert held.relation_to(
        Validator({"tags": [Literal["a"]], anything: anything})
    ) == ("not_subset")
    assert held.is_valid({"tags": ["b"], "n": 1})
    assert not held.is_valid({"tags": ["c"]})


def _guarded_records(rest: object) -> dict[str, object]:
    """Keywords over objects as JSON Schema means them.

    Each is an open record whose other keys take `rest`, guarded to its kind with
    `| ~dict`: two pairs of constants, the condition of an `if`, the two keys it
    requires and the branch each side of it narrows.
    """
    every_dict = complement(dict[Any, Any])

    def guarded(fields: dict[str, object]) -> object:
        return union({**fields, str: rest}, every_dict)

    x, y = Literal["x"], Literal["y"]
    return {
        "X": guarded({"a?": x, "b?": x}),
        "Y": guarded({"a?": y, "b?": y}),
        "I": guarded({"a?": x}),
        "T": guarded({"b?": x}),
        "E": guarded({"b?": y}),
        "Z": guarded({"a": rest, "b": rest}),
    }


# THEORY: a-meet-is-distributed-four-clauses-wide
@pytest.mark.parametrize("rest", [anything, _JSON], ids=["rest anything", "rest JSON"])
def test_a_meet_holding_a_union_is_asked_as_its_clauses(rest: object) -> None:
    """A meet subject holding a union is below a supertype where each clause is.

    `Z & (X | Y)` is `(Z & X) | (Z & Y)`, and each clause is below `if a = x then
    b = x else b = y`; with the records open to the JSON values neither reading of
    the meet as written decides it, and the clauses do. Beside a meet supertype the
    same: `S <= A & B` where `S <= A` and `S <= B`. Every guard holds the values
    that are no dict, the JSON values' and others, so the subject lies within the
    JSON values only met with them.
    """
    k = _guarded_records(rest)
    ite = union(intersection(k["I"], k["T"]), intersection(complement(k["I"]), k["E"]))
    subject = intersection(k["Z"], union(k["X"], k["Y"]))
    assert subject.relation_to(ite) == "subset"
    assert subject.relation_to(intersection(ite, k["Z"])) == "subset"
    within = intersection(subject, _JSON)
    assert within.relation_to(intersection(ite, k["Z"], _JSON)) == "subset"
    swapped = union(
        intersection(k["I"], k["E"]), intersection(complement(k["I"]), k["T"])
    )
    assert subject.relation_to(swapped) == "not_subset"


# THEORY: a-meet-is-distributed-four-clauses-wide
@given(
    z=st.sampled_from(["Z", "X", "I"]),
    left=st.sampled_from(["X", "Y", "T", "E"]),
    right=st.sampled_from(["X", "Y", "T", "E"]),
    supertype=st.sampled_from(["ite", "I", "T", "E", "~I", "Z"]),
    rest_is_json=st.booleans(),
)
def test_a_meet_holding_a_union_answers_as_its_distribution_wherever_it_decides(
    *, z: str, left: str, right: str, supertype: str, rest_is_json: bool
) -> None:
    """A meet holding a union answers as its distribution wherever that decides.

    `Z & (L | R)` and `(Z & L) | (Z & R)` are one set: where the second is proved
    below a supertype the first is, and the two never answer apart. A meet supertype
    is the greatest lower bound of its members, so where the subject is proved below
    each it is proved below their meet.

    The refutation half is not held here: a refutation a reading at a query's root
    alone gives, as the guessed values do, is not given to a meet supertype's member
    question, so `S <= A` refuted and `S <= A & B` undecided both occur, at 0.0.31 too.
    """
    k = _guarded_records(_JSON if rest_is_json else anything)
    k["ite"] = union(
        intersection(k["I"], k["T"]), intersection(complement(k["I"]), k["E"])
    )
    k["~I"] = complement(k["I"])
    other = k[supertype]
    written = intersection(k[z], union(k[left], k[right]))
    distributed = union(intersection(k[z], k[left]), intersection(k[z], k[right]))
    spread, asked = distributed.relation_to(other), written.relation_to(other)
    assert {spread, asked} != {"subset", "not_subset"}
    if spread == "subset":
        assert asked == "subset"
    for member in ("Z", "I"):
        if asked == "subset" and written.relation_to(k[member]) == "subset":
            assert written.relation_to(intersection(other, k[member])) == "subset"


# THEORY: a-meet-is-distributed-four-clauses-wide
def test_a_branch_that_is_a_meet_of_records_is_one_clause() -> None:
    """A union whose branch is a meet holding no union is distributed clause by clause.

    `w implies w and t` spelled as `(has(w) & has(w, t)) | ~has(w)` and as
    `has(w, t) | ~has(w)` is one set, and a record whose field holds a predicate
    branch, which keeps the record from the set representation, meets either in the
    record without `w`: `{"u": "a"}`. The branch that is a meet is one clause, its
    two records spliced into it, so both spellings are read as two clauses.
    """
    name = Validator(Annotated[str, Regex("[a-z]+")])
    legacy = Validator(Annotated[str, at.Predicate(lambda value: value == "Old User")])

    def has(*names: str) -> Validator[object]:
        return Validator({**dict.fromkeys(names, anything), anything: anything})

    nested = union(intersection(has("w"), has("w", "t")), complement(has("w")))
    flat = union(has("w", "t"), complement(has("w")))
    split = union(intersection(has("w"), has("t")), complement(has("w")))
    assert (nested.relation_to(flat), flat.relation_to(nested)) == ("subset", "subset")
    record = Validator({"u": union(name, legacy), "w?": str, "t?": int})
    for spelling in (flat, nested, split):
        assert intersection(record, spelling).relation_to(nothing) == "not_subset"
    assert {"u": "a"} in intersection(record, nested)


# THEORY: a-meet-is-distributed-four-clauses-wide
def test_not_if_any_of_and_one_of_are_read_beside_the_object() -> None:
    """The complements and branches of keywords beside an object narrow.

    JSON Schema reads `not X` as `~X & J`, `J` the JSON
    values, `if I then T` as `(~I & J) | (I & T & J)`, and `anyOf` and `oneOf` as
    unions of meets each holding `J`, every keyword guarded to its kind with
    `| ~dict`, beside the object it applies to. Each shape below holds only
    objects carrying `k`. Below a supertype, a complement of a union beside the
    object is read as its branches' complements, a complement of a meet all of
    whose conjuncts but one are members as that conjunct's complement, and each
    branch of a union in the clause it makes with the members beside it, so each
    is below the record requiring `k`; and one that admits an object without `k`
    is refuted.
    """
    every_dict = complement(dict[Any, Any])
    obj = {str: _JSON}

    def has(*keys: str) -> Validator[object]:
        return union({**dict.fromkeys(keys, _JSON), str: _JSON}, every_dict)

    def nt(schema: object) -> Validator[object]:
        return intersection(complement(schema), _JSON)

    alone, both = intersection(has("k"), nt(has("j"))), has("k", "j")
    shapes = {
        "not not": intersection(obj, nt(nt(has("k"))), _JSON),
        "not anyOf": intersection(
            obj,
            nt(union(intersection(nt(has("k")), _JSON), intersection(has("z"), _JSON))),
            _JSON,
        ),
        "if": intersection(
            {"j": _JSON, str: _JSON},
            union(nt(has("j")), intersection(has("j"), has("k"), _JSON)),
        ),
        "anyOf": intersection(
            obj,
            union(intersection(has("k"), _JSON), intersection(has("k", "j"), _JSON)),
        ),
        "oneOf": intersection(
            obj,
            union(
                intersection(alone, complement(both), _JSON),
                intersection(both, complement(alone), _JSON),
            ),
        ),
    }
    carries_k = Validator({"k": anything, str: anything})
    for shape, held in shapes.items():
        assert held.relation_to(carries_k) == "subset", shape
    either = intersection(
        obj, union(intersection(has("k"), _JSON), intersection(has("j"), _JSON))
    )
    assert either.relation_to(carries_k) == "not_subset"
    assert either.is_valid({"j": 1})


# THEORY: lattice-theory
def test_a_complement_pushed_in_leaves_the_values_it_held() -> None:
    """A complement read pushed in leaves the meet holding the values it held.

    JSON Schema reads `if I then T` as `(~I & J) | (I & T & J)`, each keyword
    guarded to its kind, and `not X` as `~X & J`. Held beside the union it
    pushes into, a complement would stay in every clause that union is
    distributed into through `J`, push into it again, and meet the same clause
    on its own path, which emptiness answers by hypothesis: `~(T & I & J) & J`
    would be read empty while it holds `-20`, and `anyOf [X, not X]` refuted
    above the JSON values it equals.
    """
    if_ = union(complement(int), Annotated[int, at.Lt(0)])
    then = union(
        intersection(Annotated[int, at.Ge(-10)], complement(bool)), complement(int)
    )
    held = intersection(complement(intersection(then, if_, _JSON)), _JSON)
    assert held.is_valid(-20)
    assert held.relation_to(nothing) == "not_subset"
    implied = union(
        intersection(complement(if_), _JSON), intersection(if_, then, _JSON)
    )
    either = union(implied, intersection(complement(implied), _JSON))
    assert Validator(_JSON).relation_to(either) == "subset"


# THEORY: a-meet-is-distributed-four-clauses-wide
def test_a_meet_read_for_its_emptiness_is_narrowed_as_written() -> None:
    """A meet read for its emptiness drops only what shares no value as written.

    Its narrowed meet is asked before the distribution of the meet as written,
    which a narrowing hands the respelling's allowance alone. Read there with a
    branch narrowed in its clause, the excluded middle over
    an object with `dependentSchemas` and `unevaluatedProperties`, `J <= X | (~X
    & J)`, would be left undecided; read so where the meet is related to a
    supertype, after every other reading of it, it costs none. The same holds
    over `if I else E` on numbers. `J` is the JSON values, its floats those at
    least `-inf`.
    """
    json = recursive(
        lambda j: union(
            None, bool, int, Annotated[float, at.Ge(-math.inf)], str, [j], {str: j}
        )
    )
    every_dict = complement(dict[Any, Any])
    has_foo = Validator({"foo": anything, anything: anything})
    obj = intersection(
        {str: json},
        {"foo?": str, str: json},
        union(
            intersection(union(Validator({"foo?": json}), every_dict), json),
            intersection(
                has_foo,
                union(Validator({"bar?": json, "foo?": json}), every_dict),
                json,
            ),
        ),
        union(
            intersection(
                has_foo, union({"bar": Literal["bar"], str: json}, every_dict), json
            ),
            complement(has_foo),
        ),
    )
    not_bool = complement(bool)
    numbers = intersection(union(int, Annotated[float, at.Ge(-math.inf)]), not_bool)

    def keyword(*branches: object) -> Validator[object]:
        return union(intersection(union(*branches), not_bool), complement(numbers))

    if_ = keyword(Annotated[float, at.Lt(0)], Annotated[int, at.Lt(0)])
    else_ = keyword(
        Annotated[float, at.MultipleOf(2)], Annotated[int, at.MultipleOf(2)]
    )
    implied = union(intersection(if_, json), intersection(else_, complement(if_), json))
    for x in (obj, implied):
        either = union(x, intersection(complement(x), json))
        assert Validator(json).relation_to(either) == "subset"


class _OrderedBothWays:
    """A value of no builtin kind, past every bound it is compared with."""

    def __gt__(self, other: object) -> bool:
        return True

    def __lt__(self, other: object) -> bool:
        return True


@pytest.mark.xfail(
    strict=True,
    reason=(
        "two bounds contradict where no value ordered as Python's rules ask lies "
        "between them, and a class of no builtin kind may order both ways"
    ),
)
# TRUST: What a value answers is a function of the value.
def test_a_bound_contradiction_rests_on_the_order_of_a_value_of_no_kind() -> None:
    """The known-unsound case of a value whose comparisons keep no order.

    A value of a builtin's subclass is ordered as the builtin orders what it
    holds, so no subclass is one. An object of any other class has nothing to
    read past its comparisons, which answer for it.
    """
    bounded = Validator(Annotated[object, at.Gt(1), at.Lt(0)])

    assert bounded.is_valid(_OrderedBothWays()), "the value answers both bounds"
    assert not bounded.is_empty(), "so the set is not empty"


class _TwoAnswers:
    """The answers one method gives on successive calls: yes, then no, in turn."""

    def __init__(self) -> None:
        self._calls = 0

    def next(self) -> bool:
        self._calls += 1
        return self._calls % 2 == 1


class _HasX(Protocol):
    x: int


class _AlternatingAttribute:
    """A value whose `x` is an `int` on one read and a `str` on the next."""

    def __init__(self) -> None:
        self._answers = _TwoAnswers()

    @property
    def x(self) -> object:
        return 1 if self._answers.next() else "one"


class _Token:
    """A constant equal to itself alone, or a value equal to it on every other call."""

    def __init__(self, answers: _TwoAnswers | None = None) -> None:
        self._answers = answers

    def __eq__(self, other: object) -> bool:
        return self is other if self._answers is None else self._answers.next()

    def __hash__(self) -> int:
        return 0


_TOKEN = _Token()


class _AlternatingOrder:
    """A value at least zero on one comparison and not on the next."""

    def __init__(self) -> None:
        self._answers = _TwoAnswers()

    def __ge__(self, other: object) -> bool:
        return self._answers.next()


class _AlternatingRemainder:
    """A value divisible by two on one remainder and not on the next."""

    def __init__(self) -> None:
        self._answers = _TwoAnswers()

    def __mod__(self, other: object) -> int:
        return 0 if self._answers.next() else 1


class _AlternatingLength:
    """A value one long on one count and empty on the next."""

    def __init__(self) -> None:
        self._answers = _TwoAnswers()

    def __len__(self) -> int:
        return 1 if self._answers.next() else 0


#: Each atom construction folds with its complement, and a value whose answer to
#: that atom's question alternates.
_ALTERNATING: dict[str, tuple[object, Callable[[], object]]] = {
    "attribute": (_HasX, _AlternatingAttribute),
    "constant": (_TOKEN, lambda: _Token(_TwoAnswers())),
    "bound": (Annotated[Any, at.Ge(0)], _AlternatingOrder),
    "length": (Annotated[Any, at.MinLen(1)], _AlternatingLength),
    "step": (Annotated[Any, at.MultipleOf(2)], _AlternatingRemainder),
}


@pytest.mark.parametrize("atom", sorted(_ALTERNATING))
@pytest.mark.xfail(
    strict=True,
    reason=(
        "a set and its complement meet in nothing, which construction folds for "
        "every atom whose answer Python's rules make a fact about the value; a "
        "value answering two ways is outside the sets the law is about"
    ),
)
# TRUST: What a value answers is a function of the value.
def test_a_value_answering_two_ways_is_in_no_meet_of_a_set_and_its_complement(
    atom: str,
) -> None:
    """The fold of ``A & ~A``, over a value both halves admit in turn.

    An attribute, a constant's ``==``, a bound, a length and a step are read as
    sets because Python's rules ask each for one answer, so construction folds
    each with its complement. A value whose method answers two calls
    differently is admitted by ``A`` on one call and by ``~A`` on the next, and
    a set reading of those two answers puts it in the meet, which construction
    has made ``nothing``. Each check reads the value once, so neither call is
    reported as the value moving.
    """
    schema, make = _ALTERNATING[atom]
    value = make()

    assert Validator(schema).is_valid(value), "one call admits it to A"
    assert Validator(complement(schema)).is_valid(value), "the next admits it to ~A"
    assert not intersection(schema, complement(schema)).is_empty(), (
        "so a set holding what A and ~A admit holds it"
    )


def _beside_a_pattern(rule: at.Predicate) -> Validator[Any]:
    words = Annotated[str, Regex("[ab]{2}")]
    return union(complement(words), Annotated[int, rule], Annotated[str, rule])


def _of_a_length(rule: at.Predicate) -> Validator[Any]:
    lengths = Annotated[list[Any], at.MaxLen(1)] | Annotated[list[Any], rule]
    return intersection(list[str], Annotated[list[Any], at.MaxLen(400)], lengths)


def _under_a_field(rule: at.Predicate) -> Validator[Any]:
    beside = list[Annotated[str, Regex("[ab]{2}"), rule]]
    return Validator({"a": list[Annotated[list[Any], rule]], "b?": beside})


# THEORY: a-predicate-is-a-variable
@pytest.mark.parametrize(
    ("made", "value"),
    [
        pytest.param(_beside_a_pattern, "ab", id="beside-a-pattern"),
        pytest.param(_of_a_length, ["a", "b"], id="of-a-length"),
        pytest.param(_under_a_field, {"a": [[]]}, id="under-a-field"),
    ],
)
def test_a_set_less_itself_is_open_where_a_function_answers_two_ways(
    made: Callable[[at.Predicate], Validator[Any]], value: object
) -> None:
    """``S & ~S`` holds a value a function admits on one call and refuses next."""
    answers = _TwoAnswers()
    schema = made(at.Predicate(lambda _: answers.next()))
    less_itself = intersection(schema, complement(schema))
    assert any(less_itself.is_valid(value) for _ in range(4))
    schema = made(at.Predicate(lambda _: True))
    less_itself = intersection(schema, complement(schema))
    assert less_itself.relation_to(nothing) == "undecided"
    assert not less_itself.is_empty()
    assert schema.relation_to(schema) == "subset"


# THEORY: a-predicate-is-a-variable
def test_a_meet_is_empty_whatever_its_function_answers() -> None:
    """A list of lists and of texts is ``[]``, which a list of one item at most is."""
    rule = Annotated[list[Any], at.Predicate(lambda _: True)]
    short = Annotated[list[Any], at.MaxLen(1)]
    of_lists = intersection(list[rule], union(short, rule))
    left_out = union(complement(list[str]), short)
    assert intersection(of_lists, complement(left_out)).relation_to(nothing) == "subset"
    assert Validator(of_lists).relation_to(left_out) == "subset"
    longer = intersection(of_lists, complement(short))
    assert longer.is_valid([[], []])
    assert longer.relation_to(nothing) == "undecided"


def test_a_fractional_number_met_with_a_recursive_universe_is_inhabited() -> None:
    """A meet holding `int | float` twice beside a reference is not proved empty.

    `None | NUMBER` holds `int | float` inside `NUMBER`, and the meet holds it
    bare as well; a recursive universe beside them opens the meet, and every
    union in it is distributed. A branch that kept the bare copy was the meet
    already open, reached again with no constructor between, and the meet was
    proved empty though `0.5` is in it.
    """
    not_bool = complement(bool)
    number = intersection(union(int, float), not_bool)
    integer = intersection(union(int, Annotated[float, at.MultipleOf(1)]), not_bool)
    fractional = intersection(number, complement(integer))
    universe = recursive(
        lambda j: union(None, bool, int, float, str, [j], {str: j}),
    )
    meet = intersection(fractional, union(None, number), universe)
    assert meet.is_valid(0.5)
    assert not meet.is_empty()
    assert meet.relation_to(Validator(complement(object))) != "subset"


def test_a_union_beside_every_dict_is_asked_as_its_difference() -> None:
    """`a <= b | dict` is `a & ~dict <= b`, the dict kind's top read as `~~dict`.

    `{"a?": object, anything: anything}` holds every dict, and `rest` holds
    every value that is not a dict, so `rest` beside it is everything: the union
    with `~dict` folds to `anything`, which is below it.
    """
    holds_a = Validator({"a": complement(str), anything: anything})
    tagged = intersection(holds_a, complement(Validator(dict[Literal["a"], bytes])))
    record = Validator({"a": float, str: bytes})
    keyed = Validator(dict[Literal["a"], complement(None)])  # ty: ignore[invalid-type-form]
    rest = intersection(
        union(complement(record), complement(keyed)), complement(tagged)
    )
    every_dict = Validator({"a?": object, anything: anything})
    covering = union(rest, every_dict)
    assert union(complement(dict), rest, every_dict).relation_to(covering) == "subset"
    assert anything.relation_to(covering) == "subset"


def test_a_subject_read_empty_is_below_every_set() -> None:
    """A subject `is_empty` proves is below any supertype, however the steps went.

    A literal `None` or `0.0` is no list, so the meet below is empty, and the
    empty set is below every set; the rules spent the query's steps on the
    supertype's fixpoints before the bound read it, and the bound is read again
    with steps of its own.
    """
    values = recursive(
        lambda j: union(
            None,
            bool,
            int,
            float,
            str,
            Validator(list[j]),  # ty: ignore[invalid-type-form]
            Validator({str: j}),
        )
    )
    objects = Validator(dict[str, values])  # ty: ignore[invalid-type-form]
    number = intersection(union(int, float), complement(bool))
    element = intersection(
        objects,
        Validator({"tag": intersection(number, values), anything: anything}),
        union(complement(objects), values),
    )
    subject = intersection(union(None, Literal[0.0]), list[element])  # ty: ignore[invalid-type-form]
    nested = recursive(
        lambda u: union(Literal[0, 0.5], list[u], {str: u})  # ty: ignore[invalid-type-form]
    )
    supertype = union(
        {"tag": Literal["b"], str: values},
        recursive(lambda t: union(nested, list[t], {str: t})),  # ty: ignore[invalid-type-form]
    )
    assert subject.is_empty()
    assert subject.relation_to(nothing) == "subset"
    assert subject.relation_to(supertype) == "subset"


# THEORY: a-meet-is-distributed-four-clauses-wide
def test_a_narrowed_meet_left_open_is_distributed_as_written() -> None:
    """A meet its guards narrow and leave undecided is read through its reference.

    Dropping a branch a complement beside it excludes gives the same set, so a
    narrowed meet that ends undecided is no answer, and the readings after it are
    asked of the meet as written, whose guard union distributes through the
    reference into a shape they decide: no list, word or `bool` is an integer
    from 2, and a record whose `tag` holds `tag: 1` is no record every value of
    whose `tag` is a `str`.
    """
    integer = intersection(
        union(int, Annotated[float, at.MultipleOf(1)]), complement(bool)
    )
    from_two = union(Annotated[int, at.Ge(2)], Annotated[float, at.Ge(2)])
    words = recursive(
        lambda t: union(str, Validator(list[t]))  # ty: ignore[invalid-type-form]
    )
    lists = union(Validator(list[int]), union(words, bool))
    numbers = intersection(lists, intersection(integer, from_two))
    assert numbers.relation_to(nothing) == "subset"
    assert numbers.is_empty()

    values = recursive(
        lambda j: union(
            None,
            bool,
            int,
            float,
            str,
            Validator(list[j]),  # ty: ignore[invalid-type-form]
            Validator({str: j}),
        )
    )
    tagged = intersection(
        union(
            str,
            Validator({"tag": {"tag": Literal[1], str: values}, anything: anything}),
        ),
        Validator({"tag": {str: str}, anything: anything}),
        values,
        union(
            complement(Validator(dict[str, values])),  # ty: ignore[invalid-type-form]
            Validator({"tag": complement(str), anything: anything}),
        ),
    )
    assert tagged.relation_to(nothing) == "subset"
    assert tagged.is_empty()


def test_a_question_declined_at_an_allowance_is_asked_again_with_more() -> None:
    """A question that ends undecided at a respelling's allowance is asked again.

    A record guarded to objects, its tag a number
    from 2**53 or any value but a number, is refuted below a tree of whole
    numbers at `{"tag": "x"}`; and a union holding the complement of a meet with
    no value holds every value. Each sat past the first asking's allowance, and
    the second asking, under a larger one, decides it.
    """
    no_bool = complement(bool)
    number = intersection(union(int, float), no_bool)
    whole = intersection(union(int, Annotated[float, at.MultipleOf(1)]), no_bool)
    tree = recursive(lambda t: union(whole, [t], {str: t}))
    objects = Validator(dict[str, _JSON])  # ty: ignore[invalid-type-form]
    big = intersection(number, Annotated[int | float, at.Ge(2**53)])
    guarded = intersection(
        objects,
        union(
            complement(objects),
            Validator({"tag": union(complement(number), big), anything: anything}),
        ),
        union(complement(objects), Validator({"tag": _JSON, anything: anything})),
    )
    assert guarded.is_valid({"tag": "x"})
    assert not Validator(tree).is_valid({"tag": "x"})
    assert guarded.relation_to(tree) == "not_subset"
    empty_meet = intersection(union(_JSON, big), complement(_JSON))
    wide = union(
        str,
        intersection(
            union(None, whole), union(_JSON, intersection(number, _JSON)), _JSON
        ),
    )
    everything = union(complement(empty_meet), wide)
    assert Validator(anything).relation_to(everything) == "subset"


# THEORY: emptiness-and-the-relation-below-nothing-are-two-procedures
def test_a_meet_that_may_hold_no_kind_is_below_every_set() -> None:
    """A meet holds no kind a member cannot hold, and so holds no value.

    A complement holds no kind its inner set holds whole: the complement of
    "anything but a `str`, or a `str` of at most one character" holds `str`s
    alone, and met with the integers it holds no value at all, read so below
    `nothing` and by `is_empty` alike. A meet of patterns over `str` beside
    `~str` is placed the same way, before any pattern is asked against the
    supertype.
    """
    integer = intersection(
        union(int, Annotated[float, at.MultipleOf(1)]), complement(bool)
    )
    short_words = union(complement(str), Annotated[str, at.MaxLen(1)])
    words_alone = Validator(intersection(integer, complement(short_words)))
    assert words_alone.relation_to(nothing) == "subset"
    assert words_alone.is_empty()
    patterned = intersection(
        Annotated[str, Regex(r"\w+"), at.MinLen(2)],
        Annotated[str, Regex(r"\W*")],
        complement(str),
    )
    assert patterned.relation_to(Annotated[bytes, at.MinLen(3)]) == "subset"


def _past(least: int) -> Validator:
    """Give the JSON objects whose ``d`` is over ``least``, and no other key."""
    return intersection({"d": Annotated[int, at.Gt(least)]}, _JSON)


# THEORY: a-sequence-splits-across-a-union
@pytest.mark.parametrize(
    "holding",
    [
        lambda part: GenericAlias(tuple, (str, part)),
        lambda part: GenericAlias(tuple, (part, str)),
        lambda part: intersection(
            GenericAlias(list, (part,)), Annotated[list[Any], at.MinLen(1)]
        ),
        lambda part: {"r": part},
        lambda part: {"r": part, str: object},
        lambda part: intersection(
            GenericAlias(dict, (str, part)), Annotated[dict[str, Any], at.MinLen(1)]
        ),
        lambda part: GenericAlias(tuple, (str, Validator({"r": part}))),
        lambda part: {"r": GenericAlias(tuple, (str, part))},
    ],
)
def test_a_container_is_empty_wherever_a_part_it_must_hold_is(
    holding: Callable[[object], object],
) -> None:
    """A container holds a value where each part it must hold does, and no other way.

    The objects whose ``d`` is at most 3, written as a complement, and those whose ``d``
    is over 5 share none, so neither do two tuples, records, lists or mappings of them.
    The objects over 2 share a value with the first, and so do the containers.
    """
    at_most = intersection({"d": int}, complement(_past(3)))
    for least, empty in ((5, True), (2, False)):
        assert intersection(at_most, _past(least)).is_empty() is empty
        meet = intersection(holding(at_most), holding(_past(least)))
        whole = Validator(holding(intersection(at_most, _past(least))))
        for schema in (meet, whole):
            assert schema.is_empty() is empty
            assert schema.is_subtype_of(bytes) is empty
            assert (schema.relation_to(nothing) == "subset") is empty


def test_a_mapping_holds_no_more_keys_than_its_key_type_holds() -> None:
    """A mapping's keys are counted as its key type holds them apart.

    `dict[bool, int]` holds at most two keys and `dict[Literal["a", "b"], int]`
    two, so each is below a mapping of at most two keys, written on the
    mapping or on `dict`, and the meet of `dict[bool, int]` with the
    complement of such a mapping is empty -- the count the emptiness reading
    already took, read by the relation too.
    """
    bool_keyed = Validator(dict[bool, int])
    two_at_most = Validator(Annotated[dict, at.MaxLen(2)])
    assert bool_keyed.relation_to(two_at_most) == "subset"
    assert bool_keyed.relation_to(Annotated[dict[bool, int], at.MaxLen(2)]) == (
        "subset"
    )
    assert intersection(bool_keyed, complement(two_at_most)).relation_to(nothing) == (
        "subset"
    )
    assert Validator(dict[Literal["a", "b"], int]).relation_to(two_at_most) == (
        "subset"
    )
    assert Validator(Annotated[dict[bool, int], at.MinLen(3)]).relation_to(nothing) == (
        "subset"
    )


def test_a_record_beside_a_length_bound_it_misses_holds_no_value() -> None:
    """A meet holding a record and a length bound the record's shape misses is empty.

    `{"a?": int}` holds at most one key, so under `MinLen(2)` it holds no
    value, and its meet with `Annotated[dict, MinLen(2)]` -- every value a
    value of the record that bound keeps -- holds none either. Under
    `MinLen(1)` the record holds `{"a": 0}`, and the meet is not read empty.
    """
    optional_a = Validator({"a?": int})
    assert Validator(Annotated[optional_a, at.MinLen(2)]).relation_to(  # ty: ignore[invalid-type-form]
        nothing
    ) == ("subset")
    meet = intersection(optional_a, Annotated[dict, at.MinLen(2)])
    assert meet.relation_to(nothing) == "subset"
    assert Validator(meet).is_empty()
    assert not Validator(
        intersection(optional_a, Annotated[dict, at.MinLen(1)])
    ).is_empty()


def test_a_refined_union_holds_what_its_refined_branches_hold() -> None:
    """A refinement of a union holds a value where a branch under its bounds does.

    `Annotated[int | str, MaxLen(1)]` holds `""`, a word the bound keeps, so
    it is not empty and no subset of `int`; `Annotated[str | bytes,
    MaxLen(256)]` is no subset of `bytes`, and `Annotated[float | bytes,
    Len(0, 2)]` none of `float`, each on a short value of the branch the
    supertype holds nothing of.
    """
    int_or_str = Validator(Annotated[int | str, at.MaxLen(1)])
    assert int_or_str.relation_to(int) == "not_subset"
    assert int_or_str.relation_to(nothing) == "not_subset"
    assert int_or_str.is_valid("")
    assert Validator(Annotated[str | bytes, at.MaxLen(256)]).relation_to(bytes) == (
        "not_subset"
    )
    assert Validator(Annotated[float | bytes, at.Len(0, 2)]).relation_to(float) == (
        "not_subset"
    )


def test_a_meet_holding_a_complement_is_read_as_its_relation() -> None:
    """A meet with a complement is empty where the rest is below the inner set.

    `R & ~I` is empty exactly where `R <= I`. A meet of two records over the
    JSON value whose one field is a `complex` is below the record of JSON
    fields, field by field, and a closed record whose field is a word and a
    tagged record is below a union holding every such record; met with each
    complement, the meet's readings decline and the relation proves it.

    The relation is asked under the steps the question has left, as the
    relation of the same pair is: two unions of length bounds over `bytes`
    that the rules decide past a respelling's steps answer alike as a
    relation and as a meet.
    """
    json = recursive(
        lambda j: union(
            None,
            bool,
            int,
            float,
            str,
            Validator(list[j]),  # ty: ignore[invalid-type-form]
            Validator({str: j}),
        )
    )
    text_or_json = union(str, intersection(json, complement(str)))
    complex_field = intersection(
        Validator({"a": text_or_json}), Validator({"a": complex})
    )
    json_field = Validator({"a": json})
    assert complex_field.relation_to(json_field) == "subset"
    assert intersection(complex_field, complement(json_field)).is_empty()

    words = complement(union(complement(str), Annotated[str, at.Len(2, 4)]))
    tagged = Validator({"tag": Literal[0], str: json})
    word_record = Validator({"a": intersection(tagged, words)})
    text_or_tagged = union(
        Validator({"a": union(complement(str), Annotated[str, at.Len(1, 3)])}),
        Validator({"a": Validator({"tag": Literal["b"], str: json}), str: object}),
    )
    assert word_record.relation_to(text_or_tagged) == "subset"
    meet = intersection(word_record, complement(text_or_tagged))
    assert meet.relation_to(nothing) == "subset"

    def size(*bounds: object) -> object:
        return Annotated[bytes, *bounds]

    def between(least: int, most: int) -> object:
        return size(at.Len(least, most))

    def at_least(least: int) -> object:
        return size(at.MinLen(least))

    def at_most(most: int) -> object:
        return size(at.MaxLen(most))

    def outside(term: object) -> object:
        return intersection(bytes, complement(term))

    inner_union = union(
        intersection(
            intersection(between(65, 255), at_least(63)),
            union(between(65, 257), between(2, 4095)),
        ),
        union(between(64, 1000), union(between(0, 5), at_least(5))),
    )
    narrow = intersection(at_least(256), intersection(inner_union, at_most(512)))
    wide = union(
        intersection(
            union(
                union(at_least(0), at_least(2)),
                outside(union(at_most(256), at_least(63))),
            ),
            union(
                intersection(at_least(5), union(at_least(63), at_most(63))),
                union(between(1, 65), intersection(at_most(64), between(254, 2048))),
            ),
        ),
        outside(
            union(
                intersection(outside(at_least(1)), at_least(254)),
                union(outside(between(65, 9999)), at_least(4095)),
            )
        ),
    )
    assert narrow.relation_to(wide) == "subset"
    assert intersection(narrow, complement(wide)).relation_to(nothing) == "subset"


def test_a_narrowed_meet_left_open_leaves_steps_to_the_readings_after_it() -> None:
    """The distribution after an undecided narrowing spends a bounded share.

    A record whose one field is the complement of a guarded record is a dict,
    so it is below any union holding the dicts. The guarded meets inside it
    narrow and decline, and distributed through the JSON value's reference on
    every step the query had left, they left the reading that places a record
    below the dicts none to decide with.
    """
    json = recursive(
        lambda j: union(
            None,
            bool,
            int,
            float,
            str,
            Validator(list[j]),  # ty: ignore[invalid-type-form]
            Validator({str: j}),
        )
    )
    obj = Validator(dict[str, json])  # ty: ignore[invalid-type-form]

    def guard(record: Validator[Any]) -> Validator[Any]:
        return intersection(
            obj,
            union(complement(obj), record),
            union(complement(obj), Validator({"tag": json, anything: anything})),
        )

    integer = intersection(
        union(int, Annotated[float, at.MultipleOf(1)]), complement(bool)
    )
    up_to_one = union(Annotated[int, at.Le(1)], Annotated[float, at.Le(1)])
    tag_int = Validator({"tag": intersection(integer, up_to_one), anything: anything})
    guarded = Validator(
        {"a": complement(guard(Validator({"tag": guard(tag_int), anything: anything})))}
    )
    assert guarded.relation_to(union(obj, complement(Validator(str)))) == "subset"


def test_a_declined_narrowed_meet_is_read_once_a_query() -> None:
    """A narrowed meet the rules decline is not read again by every goal.

    A record whose field is a dict of guarded records three deep shares no
    value with a record whose same field is `True` or a word. The narrowed
    guards decline, and read again at each goal reaching them they spent the
    query's steps before the field meet was proved empty.
    """
    json = recursive(
        lambda j: union(
            None,
            bool,
            int,
            float,
            str,
            Validator(list[j]),  # ty: ignore[invalid-type-form]
            Validator({str: j}),
        )
    )
    obj = Validator(dict[str, json])  # ty: ignore[invalid-type-form]

    def guard(field: Any) -> Validator[Any]:
        return intersection(
            obj,
            union(complement(obj), Validator({"tag": field})),
            union(complement(obj), Validator({"tag": json})),
        )

    number = intersection(union(int, float), complement(bool))
    at_least_zero = union(Annotated[int, at.Ge(0)], Annotated[float, at.Ge(0)])
    nested = guard(guard(guard(intersection(number, at_least_zero))))
    record = Validator({"a": nested})
    other = Validator(
        {
            "a": intersection(json, Literal[True, "a"]),
            "b?": Validator({"a": json, anything: anything}),
            str: Validator({"a": Validator(tuple[json, ...])}),  # ty: ignore[invalid-type-form]
        }
    )
    assert record.relation_to(complement(other)) == "subset"


def test_a_length_reading_asks_no_second_exploration_of_an_element() -> None:
    """A set's element is read empty without the rules exploring it again.

    The supertype holds every value: the JSON values, the integers, and every
    set but those of at most one member, which the last branch takes back in
    as a frozenset of JSON values under `MinLen(1)` beside the non-numbers.
    Asked of a union holding the JSON values, the length reading of that
    frozenset asked the rules whether its element was empty, inside the
    emptiness the rules were exploring, once for every question reaching it,
    and the query spent its steps before the proof. Read from the set
    representation instead, the pair is `subset`.
    """
    json = recursive(
        lambda j: union(
            None,
            bool,
            int,
            float,
            str,
            Validator(list[j]),  # ty: ignore[invalid-type-form]
            Validator({str: j}),
        )
    )
    number = intersection(union(int, float), complement(bool))
    not_numbers = intersection(complement(number), complement(union(int, number)))
    frozen = Annotated[frozenset[json], at.MinLen(1)]  # ty: ignore[invalid-type-form]
    universal = union(
        union(json, union(complement(Annotated[set, at.MaxLen(1)]), int)),
        intersection(
            complement(int),
            complement(
                intersection(
                    complement(int),
                    union(number, intersection(frozen, complement(number))),
                )
            ),
        ),
    )
    assert union(not_numbers, json).relation_to(universal) == "subset"
    assert union(not_numbers, str).relation_to(universal) == "subset"


#: A value of each length, by the kind a length bound counts over.
_LENGTH_KINDS: dict[str, tuple[object, Callable[[int], object]]] = {
    "str": (str, lambda n: "a" * n),
    "bytes": (bytes, lambda n: b"a" * n),
    "list": (list[int], lambda n: [0] * n),
}

#: Bounds either side of where an automaton counting them stops: 584 code
#: points, 4,094 bytes, 2,046 elements.
_LENGTH_BOUNDS = (0, 1, 5, 64, 584, 585, 2046, 2047, 4094, 4095, 9999)

#: A length at every bound and either side of it, and one past the largest:
#: a term of the bounds holds a length here exactly where it holds every
#: length up to the next.
_LENGTHS = sorted({max(b + d, 0) for b in _LENGTH_BOUNDS for d in (-1, 0, 1)})


def _length_terms(
    kind: object,
) -> st.SearchStrategy[tuple[object, Callable[[int], bool]]]:
    """Draw a Boolean term of length bounds over `kind`, with the lengths it holds."""

    def atom(bounds: tuple[int, int, int]) -> tuple[object, Callable[[int], bool]]:
        a, b, form = bounds
        lo, hi = min(a, b), max(a, b)
        if form == 0:
            return Annotated[kind, at.MinLen(lo)], lambda n: n >= lo  # ty: ignore[invalid-type-form]
        if form == 1:
            return Annotated[kind, at.MaxLen(hi)], lambda n: n <= hi  # ty: ignore[invalid-type-form]
        return Annotated[kind, at.Len(lo, hi)], lambda n: lo <= n <= hi  # ty: ignore[invalid-type-form]

    def extend(
        inner: st.SearchStrategy[tuple[object, Callable[[int], bool]]],
    ) -> st.SearchStrategy[tuple[object, Callable[[int], bool]]]:
        def either(
            pair: tuple[tuple[object, Callable[[int], bool]], ...],
        ) -> tuple[object, Callable[[int], bool]]:
            (a, fa), (b, fb) = pair
            return union(a, b), lambda n: fa(n) or fb(n)

        def both(
            pair: tuple[tuple[object, Callable[[int], bool]], ...],
        ) -> tuple[object, Callable[[int], bool]]:
            (a, fa), (b, fb) = pair
            return intersection(a, b), lambda n: fa(n) and fb(n)

        def outside(
            term: tuple[object, Callable[[int], bool]],
        ) -> tuple[object, Callable[[int], bool]]:
            a, fa = term
            return intersection(kind, complement(a)), lambda n: not fa(n)

        return st.one_of(
            st.tuples(inner, inner).map(either),
            st.tuples(inner, inner).map(both),
            inner.map(outside),
        )

    bounds = st.tuples(
        st.sampled_from(_LENGTH_BOUNDS),
        st.sampled_from(_LENGTH_BOUNDS),
        st.integers(0, 2),
    )
    return st.recursive(bounds.map(atom), extend, max_leaves=8)


@given(data=st.data())
def test_a_term_of_length_bounds_is_decided_as_the_lengths_it_holds(
    data: st.DataObject,
) -> None:
    """Two Boolean terms of length bounds over one kind are related exactly.

    Each holds the values of its kind whose length lies in a union of
    intervals, so the relation, the meet with the complement below `nothing`,
    and the meet's emptiness are each `subset` exactly where every length the
    one holds the other holds, and `not_subset` otherwise -- never undecided,
    with bounds either side of where an automaton counting them stops. The
    walk is the truth: each term holds a value of each length as its
    intervals say.
    """
    kind, value_of = _LENGTH_KINDS[data.draw(st.sampled_from(sorted(_LENGTH_KINDS)))]
    s, s_holds = data.draw(_length_terms(kind))
    t, t_holds = data.draw(_length_terms(kind))
    subject, supertype = Validator(s), Validator(t)
    for length in _LENGTHS:
        value = value_of(length)
        assert subject.is_valid(value) == s_holds(length), length
        assert supertype.is_valid(value) == t_holds(length), length
    below = all(t_holds(length) for length in _LENGTHS if s_holds(length))
    expected = "subset" if below else "not_subset"
    difference = intersection(s, complement(t))
    assert subject.relation_to(t) == expected
    assert difference.relation_to(nothing) == expected
    assert Validator(difference).is_empty() == below


def test_a_complemented_union_is_read_by_de_morgan_below_any_supertype() -> None:
    """A complement of a union is the meet of its branches' complements.

    `~(~X | Y)` is `X & ~Y`, a set of dicts here, so it is below `dict`, and
    below the complement of a schema whose complement folds to `dict`, as the
    meet spelling is.
    """
    no_bytes = intersection(
        Validator({str: complement(bytes)}),
        complement(Validator({"a?": bytes, anything: anything})),
    )
    de_morgan = complement(union(complement(no_bytes), Validator(dict[str, str])))
    not_a_dict = intersection(
        complement(Validator({"a?": complement(nothing), anything: anything})),
        complement(dict),
    )
    assert de_morgan.relation_to(dict) == "subset"
    assert de_morgan.relation_to(complement(not_a_dict)) == "subset"
    assert de_morgan.relation_to(list) == "not_subset"


_KINDS = (int, str, bytes)
_KIND_SETS = [
    frozenset(chosen)
    for size in (1, 2, 3)
    for chosen in itertools.combinations(_KINDS, size)
]
_CONTAINERS = {
    "list": lambda item: GenericAlias(list, (item,)),
    "tuple": lambda item: GenericAlias(tuple, (item, ...)),
    "set": lambda item: GenericAlias(set, (item,)),
    "frozenset": lambda item: GenericAlias(frozenset, (item,)),
    "dict": lambda item: GenericAlias(dict, (str, item)),
}


@pytest.mark.parametrize("container", sorted(_CONTAINERS))
def test_a_container_below_a_union_of_two_is_decided_over_the_grid(
    container: str,
) -> None:
    """Every value of `A`, and one of each pair outside, says the answer exactly.

    A container of `A` is below a union of containers of `B` and `C` where `A` is below
    one of them: otherwise an item outside `B` beside an item outside `C` is in neither.
    A grid and not a draw, since a family with no such shape read no answer lost here.
    """
    wrap = _CONTAINERS[container]

    def spelled(kinds: frozenset[type]) -> object:
        return union(*sorted(kinds, key=lambda kind: kind.__name__))

    for a, b, c in itertools.product(_KIND_SETS, repeat=3):
        answer = Validator(wrap(spelled(a))).relation_to(
            union(wrap(spelled(b)), wrap(spelled(c)))
        )
        assert answer == ("subset" if a <= b or a <= c else "not_subset"), (a, b, c)


class Plain:
    """A class of no value the search builds."""


def _word(pattern: str) -> object:
    return Annotated[str, Regex(pattern)]


_LONG = Validator(Annotated[object, at.MaxLen(1)])
_PAIRED = GenericAlias(tuple, (Plain, int))
_EVEN = Annotated[int, at.Predicate(lambda value: value % 2 == 0)]


# THEORY: kinds-decompose-emptiness
@pytest.mark.parametrize(
    ("subject", "supertype", "answer"),
    [
        ({"a": int}, {"a": int, "b?": str}, "subset"),
        ({"a": _PAIRED}, {"a": _LONG}, "not_subset"),
        (GenericAlias(list, (_PAIRED,)), GenericAlias(list, (_LONG,)), "not_subset"),
        ({"a": _EVEN, "b": str}, complement({"a": str}), "subset"),
        ({"a": _EVEN}, {"a": Annotated[int, at.Ge(0)]}, "undecided"),
        (
            GenericAlias(dict, (_word(".*e.{16}"), int)),
            complement({"code": anything, str: anything}),
            "subset",
        ),
        (
            GenericAlias(dict, (_word("code|.*e.{16}"), int)),
            complement({"code": anything, str: anything}),
            "not_subset",
        ),
    ],
)
def test_a_branch_of_another_kind_changes_no_answer(
    subject: object, supertype: object, answer: str
) -> None:
    """A dict is below `t` or 400 integers exactly where it is below `t`.

    An integer is no dict and no list, so a branch of them is no part of the
    question, beside the supertype or under a complement of the subject. The pairs
    are ones a reading past the rules answers, each with a part the sets do not
    hold: a class, a predicate, a key whose pattern has no table.
    """
    numbers = Literal.__getitem__(tuple(range(400)))
    for beside in (None, numbers, union(bytes, None)):
        assert Validator(subject).relation_to(union(supertype, beside)) == answer
        less = intersection(subject, complement(beside))
        assert less.relation_to(supertype) == answer
    assert Validator(subject).relation_to(supertype) == answer


# THEORY: semantic-subtyping
def test_a_finite_subject_is_proved_by_its_values() -> None:
    """A subject of two values lies in a union that takes one of them each.

    The mappings' keys and values are read by patterns of more states than a table
    holds, and neither mapping holds the whole subject, so the inclusion is proved by
    asking the union of each of the two dicts. A constant no mapping takes refutes it.
    """

    def beside(word: str) -> object:
        return _word(f"{word}|.*e.{{16}}")

    split = union({beside("a"): beside("x")}, {beside("a"): beside("y")})
    assert Validator({"a": Literal["x", "y"]}).relation_to(split) == "subset"
    assert Validator({"a": Literal["x", "z"]}).relation_to(split) == "not_subset"


_NODE = recursive(lambda t: {"v": int, "k?": [t]})
_SOME_NODES = Validator(Annotated[GenericAlias(list, (_NODE,)), at.MinLen(1)])  # ty: ignore[invalid-type-form]
_MAPS = GenericAlias(list, (GenericAlias(dict, (str, _NODE)),))
_FEW_MAPS = Validator(Annotated[_MAPS, at.MaxLen(2)])  # ty: ignore[invalid-type-form]
_NO_ZERO = intersection(tuple, complement(Literal[0]))
_KEYED = Validator(GenericAlias(dict, (_word("a.*"), Literal["a"])))
_PAIRS = complement({"a": bool, str: tuple[float, list]})


# THEORY: subtyping-is-inclusion
# THEORY: emptiness-and-the-relation-below-nothing-are-two-procedures
@pytest.mark.parametrize(
    ("subject", "supertype", "value"),
    [
        (Plain, _SOME_NODES, Plain()),
        (Plain, GenericAlias(tuple, (_SOME_NODES, int)), Plain()),
        (Plain, union(_SOME_NODES, str), Plain()),
        (Plain, GenericAlias(tuple, (int, _FEW_MAPS)), Plain()),
        (Plain, union(GenericAlias(dict, (str, _SOME_NODES)), str), Plain()),
        (intersection(Plain, complement(_SOME_NODES)), None, Plain()),
        (complement(_SOME_NODES), complement(Plain), Plain()),
        (_EVEN, _NO_ZERO, 0),
        (_EVEN, union(str, _NO_ZERO), 0),
        (Plain, union(_EVEN, _SOME_NODES), Plain()),
        (union(Plain, _EVEN), int, Plain()),
        (GenericAlias(list, (Plain,)), GenericAlias(list, (_EVEN,)), [Plain()]),
        (_KEYED, intersection(union(_KEYED, _PAIRS), _PAIRS), None),
    ],
)
def test_a_pair_and_its_difference_are_one_question(
    subject: object, supertype: object, value: object
) -> None:
    """`a <= b` and `a & ~b <= nothing` are answered alike, by a value or by a proof.

    A row's value is one the subject holds and the supertype refuses, `None` where the
    subject lies inside. `is_empty` of the difference is the same answer in two values.
    """
    below, above = Validator(subject), Validator(supertype)
    less = intersection(below, complement(above))
    answer = "subset" if value is None else "not_subset"
    assert (below.is_valid(value) and not above.is_valid(value)) is (value is not None)
    assert below.relation_to(above) == answer
    assert less.relation_to(nothing) == answer
    assert less.is_empty() is (value is None)


# THEORY: subtyping-is-inclusion
def test_a_predicate_and_its_complement_stay_open() -> None:
    """`P <= P` is proved and `P & ~P` is not, since `P` may answer two calls apart."""
    even = Validator(_EVEN)
    for held in (even, Validator(GenericAlias(list, (even,)))):
        assert held.relation_to(held) == "subset"
        less = intersection(held, complement(held))
        assert less.relation_to(nothing) == "undecided"
        assert less.is_empty() is False


# THEORY: semantic-subtyping
@pytest.mark.parametrize("least", [1, 2, 3])
def test_a_container_is_refuted_at_the_least_it_holds(least: int) -> None:
    """A dict of two-letter keys holds a value under any least length it reaches.

    Written alone, met with the length, and as a part of a record, a tuple, a list and a
    dict, where a value of the whole is built of that part's.
    """
    keyed = GenericAlias(dict, (_word("[a-z]{2}"), int))
    met = intersection(keyed, Annotated[dict[str, Any], at.MinLen(least)])
    refined = Validator(Annotated[Validator(keyed), at.MinLen(least)])  # ty: ignore[invalid-type-form]
    for held in (met, refined):
        for shape in (
            held,
            {"m": held},
            {"m": held, "n": held},
            GenericAlias(tuple, (held,)),
            Annotated[GenericAlias(list, (held,)), at.MinLen(least)],  # ty: ignore[invalid-type-form]
            Annotated[GenericAlias(dict, (str, held)), at.MinLen(least)],  # ty: ignore[invalid-type-form]
        ):
            assert Validator(shape).relation_to(nothing) == "not_subset", shape
            assert not Validator(shape).is_empty()
    two = GenericAlias(dict, (Literal["a", "b"], int))
    held = Validator({"m": Annotated[two, at.MinLen(least)]})  # ty: ignore[invalid-type-form]
    assert held.relation_to(nothing) == ("subset" if least > 2 else "not_subset")
