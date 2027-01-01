import copy
import enum
import json
import re
from collections.abc import Callable
from datetime import date
from typing import Annotated, Any, Literal, Optional, Union, get_args

import pytest
from annotated_types import MinLen, Predicate
from hypothesis import given
from hypothesis import strategies as st

from valgebra import (
    Regex,
    ValidationError,
    Validator,
    complement,
    intersection,
    nothing,
    recursive,
    union,
)


def test_pep604_union_accepts_either_branch() -> None:
    schema = Validator(int | str)
    assert schema.is_valid(1)
    assert schema.is_valid("x")
    assert not schema.is_valid(1.0)


def test_optional_admits_none() -> None:
    schema = Validator(int | None)
    assert schema.is_valid(3)
    assert schema.is_valid(None)
    assert not schema.is_valid("x")


def test_typing_optional_and_union_aliases() -> None:
    # The legacy aliases are exercised on purpose; the modern X | Y form is
    # covered above.
    assert Validator(Optional[int]).is_valid(None)  # noqa: UP045
    assert Validator(Union[int, str]).is_valid("x")  # noqa: UP007
    assert not Validator(Union[int, str]).is_valid(1.0)  # noqa: UP007


def test_literal_with_several_values_is_a_union() -> None:
    schema = Validator(Literal["red", "green"])
    assert schema.is_valid("red")
    assert schema.is_valid("green")
    assert not schema.is_valid("blue")


def test_literal_with_one_value_is_a_single_literal() -> None:
    schema = Validator(Literal[5])
    assert schema.is_valid(5)
    assert not schema.is_valid(True)


def test_any_admits_every_value() -> None:
    schema = Validator(Any)
    assert schema.is_valid(object())
    assert schema.is_valid(None)
    assert schema.is_valid([1, "x", {}])


def test_union_failure_reports_a_union_error() -> None:
    with pytest.raises(ValidationError) as info:
        Validator(int | str).validate(1.0)
    assert info.value.code == "union_error"


def test_int_literal_union_keeps_same_type_semantics() -> None:
    # A multi-value literal compiles to a union of literals, which the fast path
    # decides by value; it must still honor the same-type rule, so a bool or
    # float never matches an int literal.
    schema = Validator(Literal[1, 2, 3])
    assert schema.is_valid(1)
    assert schema.is_valid(3)
    assert not schema.is_valid(4)
    assert not schema.is_valid(True)  # bool, not int
    assert not schema.is_valid(1.0)  # float, not int


def test_str_literal_union_decides_by_value() -> None:
    schema = Validator(Literal["red", "green", "blue"])
    assert schema.is_valid("green")
    assert not schema.is_valid("teal")
    assert not schema.is_valid(0)


def test_mixed_type_literal_union_matches_each_type() -> None:
    # int, str, and bool members together: the fast path decides int and str by
    # value while bool falls back to the linear scan, and all must agree.
    schema = Validator(Literal[1, "a", True])
    for member in (1, "a", True):
        assert schema.is_valid(member)
    assert not schema.is_valid(2)
    assert not schema.is_valid("b")
    assert not schema.is_valid(1.0)  # a float matches no member


def test_big_integer_literal_union_matches_outside_machine_range() -> None:
    # union(...) builds a union of literals from runtime values, so a literal
    # larger than a machine integer can be exercised; it is decided by the linear
    # fallback while the small member uses the fast path.
    big = 10**30
    schema = union(big, 5)
    assert schema.is_valid(big)
    assert schema.is_valid(5)
    assert not schema.is_valid(big + 1)


def test_literal_union_decision_survives_copy() -> None:
    # A copied validator rebuilds its own precompute, so the value-keyed fast
    # path stays correct rather than reusing the original's node addresses.
    schema = copy.deepcopy(Validator(Literal[1, 2, 3]))
    assert schema.is_valid(2)
    assert not schema.is_valid(9)
    assert not schema.is_valid(True)


def test_literal_union_validate_agrees_with_is_valid() -> None:
    # The explain path bypasses the fast set lookup; it must reach the same
    # verdict the membership fast path does.
    schema = Validator(Literal[1, 2, 3])
    schema.validate(2)
    with pytest.raises(ValidationError):
        schema.validate(4)
    with pytest.raises(ValidationError):
        schema.validate(True)


class _Tag(str):
    """A `str` a `Literal` refuses and a dict lookup finds as its text."""

    __slots__ = ()


class _Mapping(dict):
    """A dict subclass, which the deciding walk reads by the scan."""


#: Tag constants, each owned by at most one record of a drawn union.
_TAGS: list[object] = ["a", "b", "c", 0, 1, 2, 1.0, 0.5]


@st.composite
def _tagged_union(draw: st.DrawFn) -> list[dict[str, object]]:
    """Draw records each requiring `kind`, pinned to tags no two share."""
    owners = draw(st.lists(st.integers(0, 3), min_size=len(_TAGS), max_size=len(_TAGS)))
    records: list[dict[str, object]] = []
    for record in range(max(owners) + 1):
        tags = [
            tag for tag, owner in zip(_TAGS, owners, strict=True) if owner == record
        ]
        if not tags:
            continue
        value = draw(st.sampled_from([int, str, int | None]))
        key = draw(st.sampled_from(["v", "v?"]))
        records.append({"kind": Literal[tuple(tags)], key: value})  # ty: ignore[invalid-type-form]
    return records


_VALUES = st.fixed_dictionaries(
    {},
    optional={
        "kind": st.sampled_from([*_TAGS, "zz", 9, True, -0.0, 2.5, _Tag("a"), None]),
        "v": st.sampled_from([1, "x", None]),
        "w": st.just(0),
    },
)


@given(_tagged_union(), _VALUES, st.sampled_from([dict, _Mapping]))
def test_a_tagged_union_admits_what_some_record_does(
    records: list[dict[str, object]],
    value: dict[str, object],
    mapping: type[dict[str, object]],
) -> None:
    # The deciding walk reads the tag and walks the one record it names; the
    # union's meaning is still that some record admits the value.
    value = mapping(value)
    schema = Validator(union(*records))
    expected = any(Validator(record).is_valid(value) for record in records)
    assert schema.is_valid(value) == expected
    if expected:
        schema.validate(value)
    else:
        with pytest.raises(ValidationError):
            schema.validate(value)


def test_a_number_tags_its_record_in_each_spelling_the_record_pins() -> None:
    """`1` and `1.0` are two constants, and a document's number may be either."""
    records: list[dict[str, object]] = [
        {"kind": union(1, 1.0), "v": int},
        {"kind": Literal[2], "v": str},
        {"kind": union(2.0, 0.5), "v": None},
        {"kind": union(0.0, "a"), "v": bool},
    ]
    schema = Validator(union(*records))
    listed = Validator([schema, ...])
    admitted = []
    for kind in (0, 0.0, -0.0, 0.5, 1, 1.0, 1.5, 2, 2.0, 2**70, float(2**70), "a"):
        for v in (3, "x", None, True):
            value = {"kind": kind, "v": v}
            held = any(Validator(record).is_valid(value) for record in records)
            assert schema.is_valid(value) == held
            assert listed.is_valid([value]) == held
            assert listed.is_valid_json(json.dumps([value])) == held
            if held:
                admitted.append(repr(kind))
    named = ["0.0", "-0.0", "0.5", "1", "1.0", "2", "2.0", "'a'"]
    assert list(dict.fromkeys(admitted)) == named


#: Words that lists of them share, each spelling a regex would read otherwise.
_WORDS = st.sampled_from(
    ["", "a", "b", "ab", "abc", "a.c", "x|y", "é", "\n", "\0", "^", "$", "\U0001f600"]
)


def _ruled(schema: object, rule: Callable[..., bool]) -> object:
    """Spell `schema` under `rule`, as `Annotated[schema, Predicate(rule)]` does."""
    annotated: Any = Annotated
    return annotated[Validator(schema), Predicate(rule)]


def _is_small(value: dict) -> bool:
    return len(value) < 3


def _is_low(tag: object) -> bool:
    return tag in {"a", "b", 0, 1}


def _listing(words: list[str]) -> object:
    """Spell the `str`s whose text is one of `words`, as a pattern listing them."""
    return Annotated[str, Regex("^(?:" + "|".join(map(re.escape, words)) + ")$")]


@given(
    st.lists(st.lists(_WORDS, min_size=1, max_size=4), min_size=1, max_size=5),
    st.lists(st.sampled_from(["a", "c", 1, None]), max_size=2),
    _WORDS | st.sampled_from([1, True, None, "zz", "a\n"]),
    st.sampled_from([str, _Tag]),
)
def test_a_pattern_listing_its_words_holds_each_and_no_other(
    lists: list[list[str]], constants: list[object], drawn: object, spelled: type[str]
) -> None:
    """A union of patterns that list their words, beside constants, is their union.

    The deciding walk looks an exact `str` up among every member's words. A subclass
    is in a pattern's language by its text and equals no `Literal`, so the members are
    read in turn for it, and for a value of any other type.
    """
    value = spelled(drawn) if isinstance(drawn, str) else drawn
    schema = Validator(union(*map(_listing, lists), *constants))
    listed = isinstance(value, str) and any(value in words for words in lists)
    equal = any(type(value) is type(one) and value == one for one in constants)
    expected = listed or equal
    assert schema.is_valid(value) == expected
    assert Validator(list[schema]).is_valid([value]) == expected  # ty: ignore[invalid-type-form]
    if not isinstance(value, _Tag):
        assert schema.is_valid_json(json.dumps(value)) == expected
        assert Validator([schema]).is_valid_json(json.dumps([value])) == expected


@given(_tagged_union(), _VALUES)
def test_a_tag_spelled_as_a_pattern_names_the_record_that_lists_it(
    records: list[dict[str, object]], value: dict[str, object]
) -> None:
    """A tagged union whose tags are patterns admits what some record does.

    Each `str` tag is spelled as the pattern listing it, and a tag that is a `str`
    subclass is then a member by its text, which the records are read in turn for.
    """

    def spelled(tag: object) -> object:
        return _listing([tag]) if isinstance(tag, str) else tag

    patterned = [
        record | {"kind": union(*map(spelled, get_args(record["kind"])))}
        for record in records
    ]
    schema = Validator(union(*patterned))
    expected = any(Validator(record).is_valid(value) for record in patterned)
    assert schema.is_valid(value) == expected
    assert Validator([schema, ...]).is_valid([value, value]) == expected
    if not isinstance(value.get("kind"), _Tag):
        assert schema.is_valid_json(json.dumps(value)) == expected


_Written = Callable[[object], object]


@given(
    _tagged_union(),
    _VALUES,
    st.lists(
        st.sampled_from(
            [
                lambda record: record,
                lambda record: intersection(record, dict[str, Any]),
                lambda record: _ruled(record, _is_small),
                lambda record: intersection(Annotated[dict, MinLen(2)], record),
            ]
        ),
        min_size=4,
        max_size=4,
    ),
    st.sampled_from(
        [
            lambda tag: tag,
            lambda tag: intersection(union(int, str), tag),
            lambda tag: _ruled(tag, _is_low),
        ]
    ),
)
def test_a_tag_behind_a_meet_or_a_rule_names_its_record(
    records: list[dict[str, object]],
    value: dict[str, object],
    written: list[_Written],
    narrowed: _Written,
) -> None:
    """A tagged union admits what some branch does, each a record or one narrowed.

    A branch is a record, or a meet or a rule over one, and the tag a constant, or
    one met with its type or under a rule. Every value of a narrowed one is a value
    of what it narrows, so the tag names the one branch that may hold it.
    """
    branches = [
        write(record | {"kind": narrowed(record["kind"])})
        for write, record in zip(written, records, strict=False)
    ]
    schema = Validator(union(*branches))
    expected = any(Validator(branch).is_valid(value) for branch in branches)
    assert schema.is_valid(value) == expected
    assert Validator([schema, ...]).is_valid([value, value]) == expected
    if expected:
        schema.validate(value)
    else:
        with pytest.raises(ValidationError):
            schema.validate(value)
    if not isinstance(value.get("kind"), _Tag):
        assert schema.is_valid_json(json.dumps(value)) == expected


def test_a_rule_runs_on_the_branch_a_tag_names_and_no_other() -> None:
    """The tag names one branch, and the rules over the others never run."""
    ran: list[str] = []

    def ruled(tag: str) -> object:
        def rule(_value: object) -> bool:
            ran.append(tag)
            return True

        record = {"kind": intersection(str, Literal[tag]), "v": int}  # ty: ignore[invalid-type-form]
        return _ruled(record, rule)

    schema = Validator(union(*map(ruled, "abcd")))
    assert schema.is_valid({"kind": "c", "v": 1})
    assert Validator([schema]).is_valid([{"kind": "c", "v": 1}])
    assert schema.is_valid_json('{"kind": "c", "v": 1}')
    assert ran == ["c", "c", "c"]
    assert not schema.is_valid({"kind": "z", "v": 1})
    assert ran == ["c", "c", "c"]


def test_a_recursive_tagged_union_is_read_at_its_tag() -> None:
    tree = Validator(
        recursive(
            lambda t: union(
                {"kind": Literal["leaf"], "v": int},
                {"kind": Literal["node"], "kids": [t]},
            )
        )
    )
    assert tree.is_valid({"kind": "node", "kids": [{"kind": "leaf", "v": 1}]})
    assert not tree.is_valid({"kind": "node", "kids": [{"kind": "leaf", "v": "x"}]})
    assert not tree.is_valid({"kind": "twig", "v": 1})
    assert not tree.is_valid({"v": 1})


def test_records_sharing_a_tag_are_scanned() -> None:
    # Two records pinning one constant are no tagged union: the value may be
    # either's, and both are asked.
    schema = Validator(
        union({"kind": Literal["a"], "v": int}, {"kind": Literal["a"], "v": str})
    )
    assert schema.is_valid({"kind": "a", "v": 1})
    assert schema.is_valid({"kind": "a", "v": "x"})
    assert not schema.is_valid({"kind": "a", "v": None})


def test_a_thousand_records_are_read_at_their_tag() -> None:
    records = [{"kind": Literal[f"t{i}"], "v": int} for i in range(1000)]  # ty: ignore[invalid-type-form]
    schema = Validator(union(*records))
    assert schema.is_valid({"kind": "t999", "v": 1})
    assert not schema.is_valid({"kind": "t999", "v": "x"})
    assert not schema.is_valid({"kind": "t1000", "v": 1})
    with pytest.raises(ValidationError):
        schema.validate({"kind": "t0", "v": "x"})


class _CountedKey(str):
    """A key equal to its text that counts the lookups comparing against it."""

    __slots__ = ()
    asked = 0

    def __eq__(self, other: object) -> bool:
        type(self).asked += 1
        return str.__eq__(self, other)

    __hash__ = str.__hash__


def test_two_unions_told_apart_by_their_tags_share_no_value() -> None:
    """Records requiring one key share no value where the key's sets share none.

    So two discriminated unions whose tags are apart meet in nothing, at any
    width: a dict in both would hold the key with a value of both tag sets.
    Read a record pair at a time, two hundred records a side are decided
    where distributing the meet into record meets ran out of work at sixteen.
    A tag the two sides share leaves the meet inhabited.
    """

    def tagged(width: int, sign: int, value: type) -> Validator[object]:
        return union(
            *[
                Validator({"k": Literal[sign * (at + 1)], "v": value})  # ty: ignore[invalid-type-form]
                for at in range(width)
            ]
        )

    for width in (16, 32, 200):
        positive, negative = tagged(width, 1, str), tagged(width, -1, int)
        assert intersection(positive, negative).relation_to(nothing) == "subset"
        assert positive.relation_to(complement(negative)) == "subset"
    shared = intersection(tagged(4, 1, str), Validator({"k": Literal[1], "v": str}))
    assert shared.relation_to(nothing) == "not_subset"
    assert shared.is_valid({"k": 1, "v": "a"})


def test_a_tagged_union_reads_its_tag_once() -> None:
    # Every lookup of `kind` in this dict compares against the counted key: the
    # deciding walk reads it once to choose the record and once in the record,
    # where reading each record in turn reads it once a record.
    records = [{"kind": Literal[f"t{i}"], "v": int} for i in range(64)]  # ty: ignore[invalid-type-form]
    schema = Validator(union(*records))
    for tag, admitted in (("t63", True), ("zz", False)):
        _CountedKey.asked = 0
        assert schema.is_valid({_CountedKey("kind"): tag, "v": 1}) == admitted
        assert _CountedKey.asked <= 2


class _Hue(enum.Enum):
    RED = "red"
    BLUE = "blue"
    GREEN = "green"


class _Level(enum.IntEnum):
    LOW = 1
    HIGH = 2


@pytest.mark.parametrize(
    "constants",
    [
        ("a", "b"),
        (1, 2),
        (True,),
        (False, b"raw", "a"),
        (_Hue.RED, _Hue.BLUE),
        (_Level.LOW, 2),
        ("red", _Hue.RED),
        (1, 1.0, 2.5, "a"),
        (0.0, True),
    ],
    ids=repr,
)
@pytest.mark.parametrize("beside", [False, True], ids=["alone", "beside-none"])
def test_a_union_of_constants_holds_each_and_no_other(
    constants: tuple[object, ...], *, beside: bool
) -> None:
    # One table answers a union of constants, `None` among them. Every value is held to
    # the constants themselves, by class and `==`, alone and in a list, decided and
    # explained; and every one JSON spells, parsed and in place.
    schema = Validator(Literal[constants] | None if beside else Literal[constants])  # ty: ignore[invalid-type-form]
    listed = Validator(list[schema])  # ty: ignore[invalid-type-form]
    values: list[object] = [None, True, False, 0, 1, 2, 3, 2**70, [], {}]
    values += [1.0, 2.5, 2.25, 0.0, -0.0, 1e300]
    values += ["a", "b", "red", "zz", b"raw", b"no", *_Hue, *_Level]
    for value in values:
        held = (beside and value is None) or any(
            type(value) is type(one) and value == one for one in constants
        )
        assert schema.is_valid(value) == held, value
        assert listed.is_valid([value, value]) == held, value
        for validator, given_ in ((schema, value), (listed, [value])):
            if held:
                validator.validate(given_)
            else:
                with pytest.raises(ValidationError):
                    validator.validate(given_)
        if type(value) in {bytes, _Hue, _Level}:
            continue
        text = json.dumps(value)
        assert schema.is_valid_json(text) == held, value
        assert listed.is_valid_json(f"[{text}, {text}]") == held, value


def test_a_container_asks_a_class_of_each_value_as_often_as_of_one_alone() -> None:
    # A container tells the values a union's classes made by their types, and a class
    # that answers `isinstance` with code of its own is asked before the branches past
    # it, as it is of the value alone.
    asked: list[object] = []

    class Counted(type):
        def __instancecheck__(cls, value: object) -> bool:
            asked.append(value)
            return value == "taken"

    class Asked(metaclass=Counted):
        pass

    days = [date(2026, 12, day) for day in (1, 2, 3)]
    for form, values in (
        (Asked | date, days),
        (Asked | date | None, [*days, None]),
        (Asked | date | None, [days[0], "taken", Asked(), None]),
    ):
        alone = Validator(form)
        containers = [
            (Validator(list[form]), values),
            (Validator(tuple[form, ...]), tuple(values)),
            (Validator(set[form]), set(values)),
            (Validator(frozenset[form]), frozenset(values)),
            (Validator(dict[str, form]), {str(value): value for value in values}),
        ]
        asked.clear()
        assert all(alone.is_valid(value) for value in values)
        times = len(asked)
        assert times > 0, form
        for schema, container in containers:
            asked.clear()
            assert schema.is_valid(container)
            assert len(asked) == times, (form, schema)


def test_a_report_asks_a_class_its_instances_as_often_as_before_it_walks() -> None:
    # A class may answer `isinstance` with code of its own, so how often it is asked is
    # seen. A branch the report asks what it answers without a walk is asked once for
    # that, and once more by the walk where one decides it.
    asked: list[str] = []

    class Counted(type):
        def __instancecheck__(cls, value: object) -> bool:
            asked.append(cls.__name__)
            return cls.__name__ == "First" and type(value) is int

    class First(metaclass=Counted):
        pass

    class Second(metaclass=Counted):
        pass

    def three(value: object) -> bool:
        asked.append("three")
        return value == 3

    ruled = Annotated[First, Predicate(three)]
    walked, held = ["First", "Second", "First", "three"], ["Second", "First"]
    both = Annotated[Second, Predicate(three)]
    for form, value, calls in (
        (ruled | both, 3, walked),
        (ruled | both, 4, walked),
        (ruled | both, "s", ["First", "Second"]),
        (Second | ruled, 3, [*held, "First", "three"]),
        (Second | ruled, 4, [*held, "First", "three"]),
        (Second | ruled, "s", held),
        (None | ruled, 3, ["First", "First", "three"]),
        (None | ruled, "s", ["First"]),
    ):
        schema = Validator(form)
        asked.clear()
        if value == 3:
            schema.validate(value)
        else:
            with pytest.raises(ValidationError):
                schema.validate(value)
        assert asked == calls, (form, value)
