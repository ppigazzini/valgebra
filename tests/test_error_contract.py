"""The promises `docs/guides/error-model.md` makes, held at the sites that make them.

Two of them are short enough to quote. `limit=1` "stops at the first
failure", and the page's own example asserts `len(err.errors) == 1`. And a path
segment is the key it names: "a string key is itself, in full, and an **integer
key is itself as an integer** ... so walking the path back down reaches the
value".

Each is one rule with several sites, and a rule held at one site and not another
is the shape this file is for: a union or a mapping clause aggregating a whole
branch under `limit=1`, or an undeclared integer key coming back as the string
of its digits from one reading of a record and as the integer from the other. A
caller indexing `d[path[-1]]` finds nothing under the string, which is the
sentence the page wrote the rule for.
"""

from __future__ import annotations

import functools
import operator
import pickle
import re
import sys
import typing
from collections import Counter, deque
from typing import TYPE_CHECKING, Annotated, Literal

import annotated_types as at
import pytest
from hypothesis import assume, example, given
from hypothesis import strategies as st

from _reason import is_a_reason
from _tree import ROOT
from valgebra import (
    ErrorItem,
    Regex,
    ValidationError,
    Validator,
    anything,
    complement,
    intersection,
    recursive,
    union,
)

if TYPE_CHECKING:
    from collections.abc import Callable


def _errors(
    schema: object, value: object, *, limit: int | None = None
) -> list[ErrorItem]:
    with pytest.raises(ValidationError) as caught:
        Validator(schema).validate(value, limit=limit)
    return list(caught.value.errors)


def _json_errors(
    schema: object, text: str, *, limit: int | None = None
) -> list[ErrorItem]:
    with pytest.raises(ValidationError) as caught:
        Validator(schema).validate_json(text, limit=limit)
    return list(caught.value.errors)


# Each row: a name, a schema, and a value failing it in more than one place.
_MANY_FAILURES: list[tuple[str, object, object]] = [
    ("a record", {"a": int, "b": str}, {"a": "x", "b": 1}),
    ("a list", list[int], ["x", "y"]),
    ("a set", set[int], {"x", "y"}),
    ("a mapping clause", dict[str, int], {1: "x"}),
    ("a union", union(int, {"p": int, "q": int}), {"p": "s", "q": "s"}),
    ("a union of records", union({"a": int}, {"a": str, "b": int}), {"a": 1.5}),
    ("a nested record", {"a": {"x": int, "y": int}}, {"a": {"x": "s", "y": "s"}}),
]


@pytest.mark.parametrize(
    ("name", "schema", "value"), _MANY_FAILURES, ids=[row[0] for row in _MANY_FAILURES]
)
# PROMISE: Aggregation and a limit
def test_a_limit_of_one_reports_one_failure(
    name: str, schema: object, value: object
) -> None:
    """The page's own assertion, at every site that can report more than one."""
    assert len(_errors(schema, value, limit=1)) == 1, name
    # And the same value without it reports what it finds, which is what makes
    # the row above a choice rather than the only answer available.
    assert len(_errors(schema, value)) >= 1, name


def test_a_limit_of_one_reports_one_failure_on_the_json_path() -> None:
    """The JSON entry points carry the same promise."""
    schema = union(int, {"p": int, "q": int})
    assert len(_json_errors(schema, '{"p": "s", "q": "s"}', limit=1)) == 1
    assert len(_json_errors(dict[int, int], '{"a": "x"}', limit=1)) == 1


def test_a_limit_of_one_keeps_the_failure_the_aggregate_would_lead_with() -> None:
    """Stopping early reports the first of what it would otherwise report."""
    schema = union(int, {"p": int, "q": int})
    value = {"p": "s", "q": "s"}
    assert _errors(schema, value, limit=1) == _errors(schema, value)[:1]


def test_load_stops_at_the_first_failure_too() -> None:
    """`load` takes the same keyword and means the same thing by it."""
    with pytest.raises(ValidationError) as caught:
        Validator({"a": int, "b": int}).load('{"a": "x", "b": "y"}', limit=1)
    assert len(caught.value.errors) == 1
    with pytest.raises(ValidationError) as caught:
        Validator({"a": int, "b": int}).load('{"a": "x", "b": "y"}')
    assert len(caught.value.errors) == 2


def _report(
    validator: Validator, value: object, **how: object
) -> list[ErrorItem] | None:
    """Return the failures `validate` reports under `how`, or `None` for a member."""
    try:
        validator.validate(value, **how)  # ty: ignore[invalid-argument-type]
    except ValidationError as caught:
        return list(caught.errors)
    return None


def _ensured(
    validator: Validator, value: object, **how: object
) -> list[ErrorItem] | None:
    """Return the failures `ensure` reports under `how`, or `None` for a member.

    A member is handed back as itself.
    """
    try:
        kept = validator.ensure(value, **how)  # ty: ignore[no-matching-overload]
    except ValidationError as caught:
        return list(caught.errors)
    assert kept is value
    return None


#: A schema drawn as a tree, so a value shaped like it can be drawn beside it: a
#: leaf names its type and a composite its children. Each composite is a site
#: that reports more than one failure, or, for the union, one that chooses.
_TREES = st.recursive(
    st.sampled_from([int, str, None]).map(lambda kind: ("leaf", kind)),
    lambda children: st.one_of(
        children.map(lambda child: ("list", child)),
        st.sampled_from([int, str]).map(lambda kind: ("set", kind)),
        children.map(lambda child: ("map", child)),
        st.tuples(st.just("record"), children, children),
        st.tuples(st.just("pair"), children, children),
        st.tuples(st.just("union"), children, children),
        st.tuples(st.just("meet"), children, children),
    ),
    max_leaves=8,
)

_SCALARS = st.one_of(
    st.integers(-3, 3), st.text("ab", max_size=2), st.none(), st.floats(-2, 2)
)

_ELEMENTS = st.one_of(st.integers(-3, 3), st.text("ab", max_size=2))

#: The schema each kind of tree spells, from its children's.
_SPELLED: dict[str, Callable[..., object]] = {
    "leaf": lambda kind: kind,
    "list": lambda child: list[child],
    "set": lambda kind: set[kind],
    "map": lambda child: dict[str, child],
    "record": lambda left, right: {"a": left, "b": right},
    "pair": lambda left, right: tuple[left, right],
    "union": union,
    # Two records that read one key alike, so a value fails both for one reason.
    "meet": lambda left, right: intersection(
        {"a": left, "b": right}, {"a": left, anything: anything}
    ),
}


def _schema(tree: tuple) -> object:
    """Spell the schema a drawn tree stands for."""
    kind, *parts = tree
    if kind in {"leaf", "set"}:
        return _SPELLED[kind](*parts)
    return _SPELLED[kind](*map(_schema, parts))


@st.composite
def _shaped(draw: st.DrawFn, tree: tuple) -> object:
    """Draw a value shaped like `tree`, a scalar standing for any part at times."""
    kind, *parts = tree
    if kind == "leaf" or draw(st.integers(0, 7)) == 0:
        value: object = draw(_SCALARS)
    elif kind == "list":
        value = draw(st.lists(_shaped(parts[0]), max_size=4))
    elif kind == "set":
        value = draw(st.sets(_ELEMENTS, max_size=4))
    elif kind == "map":
        value = draw(
            st.dictionaries(st.sampled_from("abc"), _shaped(parts[0]), max_size=3)
        )
    elif kind in {"record", "meet"}:
        record = {"a": draw(_shaped(parts[0])), "b": draw(_shaped(parts[1]))}
        for key in draw(st.lists(st.sampled_from("abc"), max_size=2)):
            if record.pop(key, None) is None and key not in "ab":
                record[key] = draw(_SCALARS)
        value = record
    elif kind == "pair":
        value = (draw(_shaped(parts[0])), draw(_shaped(parts[1])))
    else:
        value = draw(_shaped(draw(st.sampled_from(parts))))
    return value


# PROMISE: Aggregation and a limit
@given(st.data())
def test_a_limit_reports_the_first_failures_the_full_report_lists(
    data: st.DataObject,
) -> None:
    """`limit=n` reports the full report's first `n` failures, in its order.

    Over drawn schemas whose every composite reports several failures -- a
    record's fields, a list's elements, a mapping's entries, a set's elements
    in the order their reports sort, a pair's items, a meet's members, which may
    share one -- and a union choosing a branch, at every count from one to one past
    the report's length. No two failures of a drawn value read alike in one member, so
    no report holds one twice.
    """
    tree = data.draw(_TREES)
    validator = Validator(_schema(tree))
    value = data.draw(_shaped(tree))
    full = _report(validator, value)
    assume(full is not None)
    assert full
    assert all(row not in full[:at] for at, row in enumerate(full)), full
    for count in range(1, len(full) + 2):
        assert _report(validator, value, limit=count) == full[:count], count


# PROMISE: Aggregation and a limit
def test_a_failure_two_members_of_a_meet_share_is_reported_once() -> None:
    """A key two records require is missing once, and what they do not share is kept.

    The second member of each meet repeats the first one's failures ahead of its own, so
    a limited report that counted them would end before the failure it still owes.
    """
    keyed = {"k": str, anything: anything}
    meet = Validator(intersection(keyed, {"k": str, "x": int}))
    found = _report(meet, {"x": 1})
    assert found is not None
    assert [(row["code"], row["path"]) for row in found] == [("missing_key", ("k",))]
    both = _report(meet, {"x": "1"})
    assert both is not None
    assert [(row["code"], row["path"]) for row in both] == [
        ("missing_key", ("k",)),
        ("int_type", ("x",)),
    ]
    for count in (1, 2, 3):
        assert _report(meet, {"x": "1"}, limit=count) == both[:count]
    # The same place failing two sets is two failures: each names its own.
    apart = Validator(intersection(list[int], list[Annotated[float, at.Ge(0)]]))
    rows = _report(apart, ["a", "b"])
    assert rows is not None
    assert [(row["path"], row["expected"]) for row in rows] == [
        ((0,), "int"),
        ((1,), "int"),
        ((0,), "float"),
        ((1,), "float"),
    ]


# PROMISE: Aggregation and a limit
def test_a_meet_reads_no_member_past_the_one_that_reaches_the_limit() -> None:
    """The members after it could only say what the limit cuts."""
    asked: list[object] = []

    class Asked(type):
        def __instancecheck__(cls, value: object) -> bool:
            asked.append(value)
            return False

    named = Asked("Named", (), {})
    meet = Validator(intersection(*({key: named, anything: anything} for key in "abc")))
    for limit, count in ((1, 1), (2, 2), (3, 3), (4, 3)):
        asked.clear()
        rows = _report(meet, {"a": 1, "b": 2, "c": 3}, limit=limit)
        assert rows is not None
        assert (len(rows), set(asked)) == (count, set(range(1, count + 1)))


#: Three texts a report cuts to one, and two it writes whole.
_WORDS = (*(f"{'x' * 90}{end}" for end in "abc"), "p", "q")


# PROMISE: Aggregation and a limit
@given(
    kept=st.lists(
        st.tuples(st.sampled_from(_WORDS), st.booleans()),
        min_size=2,
        max_size=4,
    ),
    words=st.sets(st.sampled_from(_WORDS)),
)
@example(kept=[(_WORDS[1], False), (_WORDS[2], True)], words=set(_WORDS[:2]))
@example(kept=[("p", False), ("q", False), ("a", True)], words=set(_WORDS))
def test_a_meet_reports_each_failure_as_often_as_a_member_does(
    kept: list[tuple[str, bool]], words: set[str]
) -> None:
    """The members' reports join as multisets: the greater count, not one and not both.

    A set's failures carry no place, and a long text is cut, so two elements outside
    one member can read alike: two failures, though another member reports one of them.
    A limited report counts what it holds, and is the first of the full one.
    """
    members = [
        {
            "words": set[Literal[own]],  # ty: ignore[invalid-type-form]
            f"n{at}": int if is_keyed else object,
            object: object,
        }
        for at, (own, is_keyed) in enumerate(kept)
    ]
    value = {"words": words} | {f"n{at}": "s" for at in range(len(kept))}
    meet = Validator(intersection(*members))
    full = _report(meet, value) or []
    alone = [_report(Validator(member), value) or [] for member in members]
    counts = [Counter(str(row) for row in rows) for rows in alone]
    assert Counter(str(row) for row in full) == functools.reduce(operator.or_, counts)
    for count in range(1, len(full) + 2):
        assert (_report(meet, value, limit=count) or []) == full[:count]


# PROMISE: Aggregation and a limit
def test_a_summary_says_where_a_limit_stopped_the_walk() -> None:
    """The first line counts the value's failures, or names the limit it stopped at.

    A walk that stops at its limit does not know whether more failures follow, so the
    line says so at the last failure too. One failure is its own message under any
    limit, and a walk that found fewer than its limit read the whole value.
    """
    schema = Validator(list[int])

    def first_line(**how: object) -> str:
        with pytest.raises(ValidationError) as caught:
            schema.validate(["a", 1, "b", "c"], **how)  # ty: ignore[invalid-argument-type]
        assert pickle.loads(pickle.dumps(caught.value)).args == caught.value.args  # noqa: S301
        return str(caught.value).splitlines()[0]

    assert first_line() == "3 validation errors:"
    assert first_line(limit=4) == "3 validation errors:"
    for count in (2, 3):
        line = f"the first {count} validation errors (stopped at limit={count}):"
        assert first_line(limit=count) == line
    alone = "at [0]: expected int, got 'a' [int_type]"
    assert first_line(limit=1) == alone


# PROMISE: Aggregation and a limit
@given(st.data())
def test_ensure_takes_a_limit_as_validate_does(data: st.DataObject) -> None:
    """`ensure` reports under a `limit` what `validate` does.

    Over the drawn schemas and values of the test above, at every count from one
    to one past the report's length: a non-member's report is `validate`'s, and a
    member comes back as itself under every count.
    """
    tree = data.draw(_TREES)
    validator = Validator(_schema(tree))
    value = data.draw(_shaped(tree))
    full = _report(validator, value)
    counts = range(1, len(full) + 2) if full else range(1, 3)
    for count in counts:
        given = _ensured(validator, value, limit=count)
        assert given == _report(validator, value, limit=count)


#: A recursive definition with a failure under each of its references.
_TREE = recursive(lambda tree: union(int, {"left": tree, "right": tree}))


@pytest.mark.parametrize("depth", [2, 3, 4])
def test_a_limit_reads_through_a_recursive_definition(depth: int) -> None:
    """A definition unfolded at every level reports in the full report's order."""

    def grown(levels: int) -> object:
        if levels == 0:
            return "x"
        return {"left": grown(levels - 1), "right": grown(levels - 1)}

    validator = Validator(_TREE)
    value = grown(depth)
    full = _report(validator, value)
    assert full is not None
    assert len(full) == 2**depth
    for count in range(1, len(full) + 2):
        assert _report(validator, value, limit=count) == full[:count], count


def test_a_limit_reads_a_definition_the_memo_kept() -> None:
    """The memo answers a limited walk only where nothing is reported yet.

    Four branches share a definition at one value, and the memo is armed from
    the branch after the first that entered it. The second armed branch walks
    the definition after its first element failed, so under `limit=2` that walk
    stops at one failure of the two it holds. Kept and answered to the last
    branch, which reaches the definition with nothing reported, it would report
    one failure where the full report leads with two.
    """
    pair = recursive(lambda pair: {"p": int, "q": int, "next": union(None, pair)})
    shared = {"p": "s", "q": "s", "next": None}
    validator = Validator(
        union(
            tuple[int, pair],  # ty: ignore[invalid-type-form]
            tuple[bytes, pair],  # ty: ignore[invalid-type-form]
            tuple[float, pair],  # ty: ignore[invalid-type-form]
            tuple[str, pair],  # ty: ignore[invalid-type-form]
        )
    )
    full = _report(validator, ("y", shared))
    assert full is not None
    assert [error["path"] for error in full] == [(1, "p"), (1, "q")]
    for count in range(1, len(full) + 2):
        assert _report(validator, ("y", shared), limit=count) == full[:count], count


def test_a_limit_stops_the_walk_at_its_count() -> None:
    """The walk past the `n`th failure is not paid for, which the report cannot show.

    The entry point cuts the report to `n`, so a walk that ran on past its count
    reports what one that stopped does; a predicate's calls show where it
    stopped. A list stops at its second failing element and a record at its
    second failing field, while a set walks every element, since its report is
    sorted before it is cut.
    """
    asked: list[int] = []

    def odd(number: int) -> bool:
        asked.append(number)
        return number % 2 == 1

    checked = Annotated[int, at.Predicate(odd)]
    rows: list[tuple[object, object, int]] = [
        (list[checked], [2, 4, 6, 8, 10], 6),
        ({"a": checked, "b": checked, "c": checked}, {"a": 2, "b": 4, "c": 6}, 6),
    ]
    for schema, value, past in rows:
        asked.clear()
        report = _report(Validator(schema), value, limit=2)
        assert report is not None
        assert len(report) == 2
        assert 4 in asked
        assert past not in asked, (schema, asked)
    asked.clear()
    report = _report(Validator(set[checked]), {2, 4, 6, 8, 10}, limit=2)
    assert report is not None
    assert len(report) == 2
    assert sorted(asked) == [2, 4, 6, 8, 10]


def test_a_limit_is_kept_by_the_json_entry_points() -> None:
    """`validate_json` and `load` take `limit` and mean the same by it."""
    validator = Validator(list[int])
    document = '["a", 1, "b", "c"]'
    with pytest.raises(ValidationError) as every:
        validator.validate_json(document)
    with pytest.raises(ValidationError) as two:
        validator.validate_json(document, limit=2)
    assert list(two.value.errors) == list(every.value.errors)[:2]
    with pytest.raises(ValidationError) as loaded:
        validator.load(document, limit=2)
    assert list(loaded.value.errors) == list(every.value.errors)[:2]


def test_a_limit_no_report_can_meet_is_refused() -> None:
    """A count of none is refused.

    Before any walk: a member is refused the count as a non-member is, and a
    document before it is parsed.
    """
    words = re.escape("limit is a count of failures to report, at least 1")
    validator = Validator(int)
    for value in ("x", 1):
        with pytest.raises(ValueError, match=words):
            validator.validate(value, limit=0)
        with pytest.raises(ValueError, match=words):
            validator.ensure(value, limit=0)
    for document in ('"x"', "1", "not json"):
        with pytest.raises(ValueError, match=words):
            validator.validate_json(document, limit=0)
        with pytest.raises(ValueError, match=words):
            validator.load(document, limit=0)


# Each row: a name, a record schema, a dict carrying a key it does not declare,
# and the segment the path must name it by.
_KEYS: list[tuple[str, object, object, object]] = [
    ("an undeclared int key, closed", {"a": int}, {"a": 1, 2: 3}, 2),
    (
        "an undeclared int key, with a catch-all",
        {"a": int, str: int},
        {"a": 1, 2: 3},
        2,
    ),
    ("a large int key", {"a": int}, {"a": 1, 2**70: 3}, 2**70),
    ("a bool key", {"a": int}, {"a": 1, True: 3}, 1),
    ("a str key", {"a": int}, {"a": 1, "b": 3}, "b"),
]


@pytest.mark.parametrize(
    ("name", "schema", "value", "segment"), _KEYS, ids=[row[0] for row in _KEYS]
)
# PROMISE: The shape
def test_a_path_names_the_key_it_points_at(
    name: str, schema: object, value: object, segment: object
) -> None:
    """An integer key is itself, so the path indexes back down to the value."""
    errors = _errors(schema, value)
    paths = [item["path"] for item in errors]
    assert any(path and path[-1] == segment for path in paths), (name, paths)
    # The sentence the rule is written for: the segment reaches the entry.
    reached = [path[-1] for path in paths if path]
    assert all(key in value for key in reached), (name, reached)  # ty: ignore[unsupported-operator]


def test_the_two_readings_of_a_record_name_a_key_alike() -> None:
    """A catch-all beside a field changes which reading runs, not the answer."""
    closed = _errors({"a": int}, {"a": 1, 2: 3})[0]["path"]
    with_catch_all = _errors({"a": int, str: int}, {"a": 1, 2: 3})[0]["path"]
    assert closed == with_catch_all == (2,)


def test_a_key_that_is_neither_a_string_nor_an_integer_is_named_by_its_repr() -> None:
    """The page's third case, which has no spelling a caller indexes with."""
    errors = _errors({"a": int}, {"a": 1, (1, 2): 3})
    assert any(item["path"] == ("(1, 2)",) for item in errors), errors


# PROMISE: When a comparison raises
def is_email(_value: object) -> bool:
    raise ValueError("no")


def user_ok(_value: object) -> bool:
    raise ValueError("no")


def test_a_raised_predicate_reads_as_a_failed_one_with_no_article() -> None:
    """A raised predicate's expectation is the failed one's, with what it raised.

    No article stands before the name, since no rule picks one right for every
    name: `is_email` would take "an", `user_ok` "a", `<lambda>` neither.
    """
    for check in (is_email, user_ok, lambda value: is_email(value) or False):
        expected = _errors(Annotated[int, at.Predicate(check)], 1)[0]["expected"]
        assert expected.startswith(f"a passing {check.__qualname__} (raised "), expected


def test_a_predicate_that_raises_keeps_its_error_whole() -> None:
    """The exception's text is the predicate's account, and is kept whole.

    Past the eighty characters a value's summary keeps, in `expected`, in the
    message and in `str()`, while the value itself is cut as every value is.
    """

    def boom(_value: object) -> bool:
        raise ValueError("Z" * 5000)

    value = "v" * 500
    errors = _errors(Annotated[str, at.Predicate(boom)], value)
    assert errors[0]["code"] == "predicate_error"
    assert errors[0]["expected"] == (
        f"a passing {boom.__qualname__} (raised ValueError: {'Z' * 5000})"
    )
    assert errors[0]["expected"] in errors[0]["message"]
    assert len(errors[0]["value"]) < 100
    with pytest.raises(ValidationError) as info:
        Validator(Annotated[str, at.Predicate(boom)]).validate(value)
    assert "Z" * 5000 in str(info.value)


class _Rule:
    def check(self, _value: object) -> bool:
        return False

    def __call__(self, _value: object) -> bool:
        return False


def _refuses(_value: object) -> bool:
    return False


# PROMISE: When a comparison raises
@pytest.mark.parametrize(
    ("predicate", "name"),
    [
        (_refuses, "_refuses"),
        (lambda _value: False, "<lambda>"),
        (_Rule().check, "_Rule.check"),
        (functools.partial(lambda _bound, _value: False, 1), "partial"),
        (_Rule(), "_Rule"),
    ],
)
def test_a_failed_predicate_is_named_by_its_qualified_name(
    predicate: Callable[[object], bool], name: str
) -> None:
    """`a passing <name>`, the callable's `__qualname__` or its type's."""
    errors = _errors(Annotated[int, at.Predicate(predicate)], 1)
    assert errors[0]["code"] == "predicate_failed"
    assert errors[0]["expected"] == f"a passing {name}"


def test_a_value_summary_is_bounded_and_says_it_was_cut() -> None:
    """The style guide's bound, at the edge rather than in the middle."""
    errors = _errors(int, "x" * 500)
    assert len(errors[0]["value"]) <= 84
    assert errors[0]["value"].endswith("...")
    # A short value is not cut at all.
    assert _errors(int, "xy")[0]["value"] == "'xy'"


def test_a_fatal_signal_raised_while_a_message_is_built_propagates() -> None:
    """A fatal signal is never folded, at every site -- the summary included."""

    class Unrepresentable:
        def __repr__(self) -> str:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        Validator(int).validate(Unrepresentable())
    # `is_valid` builds no message, so nothing asks the value to render and the
    # signal has no site to arise at. That is the answer, not a fold: the
    # membership question was decided without the `__repr__` being called.
    assert Validator(int).is_valid(Unrepresentable()) is False


class _Loud:
    """An object whose `repr` is interrupted, as a Ctrl-C mid-message is."""

    def __repr__(self) -> str:
        raise KeyboardInterrupt


class _LoudInt(int):
    """An `int` whose `repr` is interrupted."""

    def __repr__(self) -> str:
        raise KeyboardInterrupt


class _LoudMeta(type):
    """A metaclass that answers `__name__` with an interrupt once asked to."""

    def __getattribute__(cls, name: str) -> object:
        if name == "__name__" and type.__getattribute__(cls, "loud"):
            raise KeyboardInterrupt
        return super().__getattribute__(name)


class _LoudlyNamed(metaclass=_LoudMeta):
    loud = False


# Each case is built inside the test, since pytest prints a failing test's
# arguments and printing one of these raises the signal the test is about.
_MESSAGE_SITES: dict[str, Callable[[], tuple[object, object]]] = {
    "the-constant-a-literal-names": lambda: (Literal[_Loud()], 1),  # ty: ignore[invalid-type-form]
    "a-literal-branch-of-a-union": lambda: (union(Literal[_Loud()], str), 1),  # ty: ignore[invalid-type-form]
    "the-value-a-bound-refuses": lambda: (Annotated[int, at.Ge(10)], _LoudInt(1)),
    "the-bound-a-value-misses": lambda: (Annotated[int, at.Ge(_LoudInt(11))], 1),
    "the-step-a-value-misses": lambda: (Annotated[int, at.MultipleOf(_LoudInt(3))], 1),
    "a-key-the-path-names": lambda: (dict[object, int], {_Loud(): "x"}),
}


@pytest.mark.parametrize("site", _MESSAGE_SITES)
def test_a_fatal_signal_from_any_part_of_a_message_propagates(site: str) -> None:
    """The constant, the bound, the key and the value are all asked to render."""
    # `typing` memoizes `Annotated` by equality, and `Ge(_LoudInt(11))` equals
    # `Ge(11)`, so a form another test built would stand in for this one.
    for cleanup in getattr(typing, "_cleanups", ()):
        cleanup()
    schema, value = _MESSAGE_SITES[site]()
    validator = Validator(schema)
    with pytest.raises(KeyboardInterrupt):
        validator.validate(value)


def test_a_fatal_signal_from_a_class_name_propagates() -> None:
    """A metaclass answering `__name__` runs code, and its signal is carried out."""
    validator = Validator(_LoudlyNamed)
    _LoudlyNamed.loud = True
    try:
        with pytest.raises(KeyboardInterrupt):
            validator.validate(1)
    finally:
        _LoudlyNamed.loud = False


def test_an_ordinary_exception_from_a_repr_is_folded_into_the_summary() -> None:
    """The control: an ordinary failure to render is not the interpreter ending."""

    class Awkward:
        def __repr__(self) -> str:
            raise ValueError("no repr for you")

    errors = _errors(int, Awkward())
    assert errors[0]["code"] == "int_type"
    assert errors[0]["value"] == "<unrepresentable>"


# BOUND: SUMMARY_CHARS
def test_a_long_value_is_cut_at_the_summary_bound_and_says_it_was() -> None:
    """A summary is bounded, and the cut is visible in what comes back.

    The bound is what keeps one bad value from putting a megabyte in a report,
    and the `...` is what stops a reader taking the cut text for the value. The
    number is pinned rather than described: a summary that grew would make a
    report of a thousand failures a different size, and nothing else would say.
    It is `SUMMARY_CHARS` in `crates/valgebra-core/src/violation.rs`.
    """
    long = "x" * 500
    with pytest.raises(ValidationError) as caught:
        Validator(int).validate(long)
    summary = str(caught.value.errors[0]["value"])
    assert summary.endswith("...")
    # Eighty characters of the repr, then the three that say it was cut.
    assert len(summary) == 83, summary
    assert summary.startswith("'xxx")

    # A value shorter than the bound is given whole, with no ellipsis.
    with pytest.raises(ValidationError) as short:
        Validator(int).validate("xyz")
    assert short.value.errors[0]["value"] == "'xyz'"


@pytest.mark.skipif(
    sys.implementation.name != "cpython",
    reason="tracemalloc traces CPython's allocator",
)
def test_long_text_is_rendered_from_its_head() -> None:
    """A summary of long text renders its head, so each alias pays eighty items.

    Rendered whole and then cut, a value held many times in one container is
    rendered in full once per failure: a 10 MB string held a thousand times
    took 17 s to report eighty characters of it a thousand times.
    """
    import tracemalloc  # noqa: PLC0415 -- PyPy ships no `_tracemalloc`

    for text in ("x" * 1_000_000, b"x" * 1_000_000, bytearray(b"x" * 1_000_000)):
        aliased = [text] * 20
        tracemalloc.start()
        try:
            with pytest.raises(ValidationError) as caught:
                Validator(list[int]).validate(aliased)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert peak < 1_000_000, (type(text).__name__, peak)
        assert len(caught.value.errors) == 20
        assert caught.value.errors[0]["value"] == repr(text)[:80] + "..."


def test_text_at_the_summary_bound_is_rendered_whole() -> None:
    """Text of eighty items or fewer is rendered whole, so `repr` picks its quote.

    Past the bound the head picks the quote alone: the single quote that turns
    the whole text's opening quote double lies past the head.
    """
    at_the_bound = "x" * 79 + "'"
    with pytest.raises(ValidationError) as caught:
        Validator(int).validate(at_the_bound)
    assert caught.value.errors[0]["value"] == repr(at_the_bound)[:80] + "..."
    assert str(caught.value.errors[0]["value"]).startswith('"x')
    past = "x" * 80 + "'"
    with pytest.raises(ValidationError) as caught:
        Validator(int).validate(past)
    assert str(caught.value.errors[0]["value"]).startswith("'x")


def test_a_parse_failure_carries_the_parser_s_own_diagnostic() -> None:
    """`json_invalid` reports where the document stopped being JSON.

    The `value` is the parser's sentence rather than a summary of a Python
    value, because at that point there is no value: the document never became
    one. It names a line and a column, which is what a caller needs to find the
    character, and it is the one `value` in the model that is not a repr.
    """
    with pytest.raises(ValidationError) as caught:
        Validator(int).validate_json("{ not json")
    entry = caught.value.errors[0]
    assert entry["code"] == "json_invalid"
    assert entry["path"] == ()
    diagnostic = str(entry["value"])
    assert "line 1" in diagnostic, diagnostic
    assert "column" in diagnostic, diagnostic
    assert str(entry["expected"]) == "valid JSON"


# PROMISE: The model is built when it is asked for
def test_an_aggregated_report_has_no_cap_on_what_it_carries() -> None:
    """Every failure is reported: aggregation is bounded by the value, not a cap.

    A caller aggregating over a wide value gets one entry per failure, however
    many that is. The alternative -- a cap -- would make `errors` a sample, and
    a caller counting it or looking for a particular path would be reading a
    truncated list with nothing saying so. The cost is the caller's to bound,
    by passing `limit=1` or by validating in pieces.

    Pinned at a size that would be a surprise, because the absence of a cap is
    a promise a future change could take away quietly.
    """
    wide = list(range(2000))
    with pytest.raises(ValidationError) as caught:
        Validator(list[str]).validate(wide)
    assert len(caught.value.errors) == len(wide)
    # And the same value under `limit=1` is the one entry the model promises.
    with pytest.raises(ValidationError) as first:
        Validator(list[str]).validate(wide, limit=1)
    assert len(first.value.errors) == 1
    assert first.value.path == (0,)


# --- The page's promises, held to the tests that drive them -----------------
#
# The two above are the ones short enough to quote. The page makes eleven more,
# one per section, and a promise held by whichever test remembered it is a
# promise nobody can find from the page -- which is how a section is rewritten
# and the test that held its old wording goes on passing.
#
# So each section names the test that drives it, through a `# PROMISE:` marker
# carrying the heading verbatim. Both directions: a section with no marker
# fails, and a marker naming no section fails.

#: A heading of the error-model page, which is how it separates its promises.
_HEADING = re.compile(r"^## (.+)$", re.MULTILINE)

#: The marker a test carries to name the promise it drives.
_PROMISE = re.compile(r"^#\s*PROMISE:\s*(.+)$", re.MULTILINE)

#: Sections that state how a message is *written* rather than what a report
#: contains, each with why no test drives it.
#:
#: A style rule is held by the snapshots, which pin every message the walk
#: writes -- but they pin the text rather than the rule, so a message rewritten
#: to break the rule and re-recorded passes them. Naming that here is the
#: honest reading: the rule is a reviewer's, and the snapshots are what stop it
#: changing unnoticed.
NOT_DRIVEN: dict[str, str] = {
    "Message style guide": (
        "a rule about how a sentence is written -- lower case, no trailing "
        "period, the value named after what was wanted -- which no assertion "
        "can read from a message. The snapshots pin every message the walk "
        "writes, so a rewrite is visible in a diff; what they cannot do is "
        "tell a rewrite that keeps the style from one that breaks it."
    ),
}


def _promised() -> set[str]:
    """Every promise the page separates with a heading."""
    page = (ROOT / "docs" / "guides" / "error-model.md").read_text(encoding="utf-8")
    found = set(_HEADING.findall(page))
    # The scan is the detector: no heading at all would pass both directions.
    assert len(found) >= 10, sorted(found)
    return found


def _driven() -> set[str]:
    """Every promise a test names, read from the product suite."""
    found: set[str] = set()
    for path in sorted((ROOT / "tests").rglob("test_*.py")):
        found.update(
            heading.strip()
            for heading in _PROMISE.findall(path.read_text(encoding="utf-8"))
        )
    return found


def test_every_promise_the_page_makes_is_driven_by_a_test() -> None:
    """A section with no test naming it is a promise nothing holds."""
    undriven = sorted(_promised() - _driven() - set(NOT_DRIVEN))
    assert not undriven, (
        f"sections of the error model no test names: {undriven}. Put "
        "`# PROMISE: <heading>` above the test that drives it, or record it "
        "with why no assertion can."
    )


def test_every_marker_names_a_promise_the_page_makes() -> None:
    """The other direction: a marker left behind by a rewritten heading."""
    promised = _promised()
    unknown = sorted(_driven() - promised)
    assert not unknown, (
        f"markers naming no section of the error model: {unknown}. The heading "
        "is carried verbatim, so a section reworded is one whose test is read "
        "again rather than one that goes on passing."
    )
    stale = sorted(set(NOT_DRIVEN) - promised)
    assert not stale, f"reasons for sections the page no longer has: {stale}"


def test_every_undriven_promise_carries_its_reason() -> None:
    """A section nothing drives says why, and the reason is about the section."""
    for heading, reason in NOT_DRIVEN.items():
        assert is_a_reason(reason), f"{heading}: {reason!r}"
        assert heading not in _driven(), (
            f"{heading} is both marked and excused; drop the excuse"
        )


#: A value `repr` writes the same in every process: no set, and no text whose
#: quote is picked past the characters a summary reads.
_PRINTED = st.recursive(
    st.one_of(
        st.none(),
        st.booleans(),
        st.integers(-(10**90), 10**90),
        st.floats(),
        st.text(max_size=70),
        st.binary(max_size=30),
    ),
    lambda inner: st.one_of(
        st.lists(inner, max_size=6),
        st.lists(inner, max_size=4).map(tuple),
        st.dictionaries(
            st.one_of(st.integers(), st.text(max_size=20), st.booleans()),
            inner,
            max_size=5,
        ),
    ),
    max_leaves=20,
)


def _value(value: object) -> str:
    with pytest.raises(ValidationError) as raised:
        Validator(bytearray).validate(value)
    return raised.value.value


@given(_PRINTED)
def test_a_value_is_the_first_eighty_characters_of_its_repr(value: object) -> None:
    """`value` is what `repr` writes, cut from the left alone.

    A dict keeps its order and a long element its middle, so what a report shows
    of a small value is what a log of it holds, and of a large one its beginning.
    """
    whole = repr(value)
    assert _value(value) == (whole if len(whole) <= 80 else whole[:80] + "...")


def test_a_value_is_bounded_whatever_prints_it() -> None:
    """A subclass, a cycle and an object with a `repr` of its own are cut alike."""

    class Long(list[int]):
        pass

    looped: list[object] = [1]
    looped.append(looped)
    for value in (
        Long(range(100)),
        deque(range(100)),
        [deque(range(100))],
        looped,
        {"b": 1, "a": {"d": 2, "c": looped}},
        {True: 1, 1.5: 2},
    ):
        whole = repr(value)
        assert _value(value) == (whole if len(whole) <= 80 else whole[:80] + "...")


def test_a_set_is_written_sorted_where_its_members_sort() -> None:
    """The order of a set of strings is the process's, and a report's is not."""
    assert _value({"b", "c", "a"}) == "{'a', 'b', 'c'}"
    assert _value([frozenset({"b", "a"})]) == "[frozenset({'a', 'b'})]"
    mixed = {1, "a", None}
    assert _value(mixed) == repr(mixed)


def _expected(schema: object, value: object) -> list[tuple[object, ...]]:
    """Read a refusal's code, the set it names and the place, for each failure."""
    with pytest.raises(ValidationError) as raised:
        Validator(schema).validate(value)
    return [(e["code"], e["expected"], e["path"]) for e in raised.value.errors]


@given(st.data())
def test_every_report_is_a_member_of_its_own_type(data: st.DataObject) -> None:
    """`ErrorItem` is the set the items are drawn from, read as a schema.

    A key more than its fields would be a report the type does not describe, so
    each item is held to the closed record of them.
    """
    schema = data.draw(
        st.sampled_from(
            [
                dict[int, int],
                dict[tuple[int, ...], list[int]],
                {"a": int, "b": [str]},
                {int: str, bytes: str},
                union(int, {"a": int}),
                list[int | str],
            ]
        )
    )
    value = data.draw(_PRINTED | st.dictionaries(st.sampled_from("ab"), _PRINTED))
    errors = _report(Validator(schema), value) or []
    Validator(list[ErrorItem]).validate(errors)
    fields = ErrorItem.__required_keys__ | ErrorItem.__optional_keys__
    assert all(set(item) <= fields for item in errors)


def test_a_refined_branch_names_its_base_and_its_bounds() -> None:
    """`expected` names the set, so a value of the base is not called outside it."""
    at_least = Annotated[int, at.Ge(10)]
    below = Annotated[int, at.Lt(0)]
    assert _expected(union(at_least, below), 5) == [
        ("union_error", "one of: int and >= 10, int and < 0", ())
    ]
    assert _expected(complement(Annotated[int, at.Ge(0)]), 5) == [
        ("unexpected_match", "not (int and >= 0)", ())
    ]
    assert _expected(union(int, Annotated[str, at.MinLen(2)]), "a") == [
        ("union_error", "one of: int, str and length >= 2", ())
    ]
    assert _expected(union(int, str), 1.5) == [("union_error", "one of: int, str", ())]


def test_a_key_several_clauses_hold_names_each_and_a_key_none_holds_the_key() -> None:
    """Clauses are a disjunction, and a value is no question of one not reading it."""
    words = {
        Annotated[str, Regex("a.*")]: int,
        Annotated[str, Regex(".*z")]: str,
    }
    assert _expected(words, {"az": 1.5}) == [
        ("union_error", "one of: str, int", ("az",))
    ]
    assert _expected(words, {"a": "s"}) == [("int_type", "int", ("a",))]
    refused = _expected(words, {"b": 1})
    assert [row[0] for row in refused] == ["union_error"]
    assert "'a.*'" in str(refused[0][1])
    assert "'.*z'" in str(refused[0][1])
    assert _expected({Literal["a"]: int, str: str}, {"a": 1.5}) == [
        ("union_error", "one of: str, int", ("a",))
    ]
    assert _expected(dict[Literal["a"], int], {"b": "s"}) == [
        ("literal_error", "the literal 'a'", ("b",)),
        ("int_type", "int", ("b",)),
    ]
