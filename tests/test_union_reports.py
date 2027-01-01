"""What a union says when no branch admits the value.

Two rules, both from `docs/guides/error-model.md`. A union reports the **closest**
branch -- the one that descended furthest -- and where no branch descends at all
it reports one summary naming the branches. And that summary names each branch
"as each would name itself alone", which is the sentence the rows here hold.

The summary is the part to distrust, because it stands in for whatever it could
not read. A branch kind with no name of its own falls back to the node's bare
kind, and a branch whose failure sits at the union's own depth, counted as no
progress, would report a walk that ran out of levels, or found a value inside
itself, as "this union matched nothing" with the reason dropped.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Annotated, Any, Literal, TypedDict

import annotated_types as at
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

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


def _errors(schema: object, value: object) -> list[ErrorItem]:
    with pytest.raises(ValidationError) as caught:
        Validator(schema).validate(value)
    return list(caught.value.errors)


def _cyclic_dict() -> dict:
    cycle: dict = {}
    cycle["s"] = cycle
    return cycle


def _nested(levels: int) -> object:
    value: object = 0
    for _ in range(levels):
        value = [value]
    return value


def _is_slug(value: str) -> bool:
    return value.isidentifier()


# PROMISE: Unions report the closest branch
def test_a_branch_names_itself_as_it_would_alone() -> None:
    """The page's own words, for a complement branch."""
    # A complement alone says what it excludes.
    alone = _errors(complement(str), "zz")
    assert alone[0]["expected"] == "not str"
    # And it says the same inside a union.
    inside = _errors(union(int, complement(str)), "zz")
    assert inside[0]["code"] == "union_error"
    assert "not str" in inside[0]["expected"]
    assert "complement" not in inside[0]["expected"]
    # A predicate branch names its callable, inside a union as alone.
    slug = Annotated[str, at.Predicate(_is_slug)]
    assert _errors(slug, "a b")[0]["expected"] == "a passing _is_slug"
    assert _errors(union(int, slug), "a b")[0]["expected"] == (
        "one of: int, str and a passing _is_slug"
    )


def test_a_recursive_branch_names_what_it_admits() -> None:
    """A reference contributes the definition's branches, not the word `value`."""
    tree = recursive(lambda t: union(None, {"n": t}))
    inside = _errors(union(int, tree), 1.5)
    assert inside[0]["code"] == "union_error"
    expected = inside[0]["expected"]
    assert "None" in expected
    assert "dict" in expected
    assert "value" not in expected


def test_a_branch_the_walk_could_not_answer_keeps_its_reason() -> None:
    """A walk out of levels is not a value that matched no branch."""
    edge = recursive(lambda t: union(int, [[[[t]]]]))
    errors = _errors(edge, _nested(600))
    assert [item["code"] for item in errors] == ["recursion_limit"]


def test_a_value_inside_itself_keeps_its_reason_under_a_union() -> None:
    """The same rule, for the guard that refuses a cycle."""
    schema = recursive(lambda t: dict[str, union(int, t)])  # ty: ignore[invalid-type-form]
    errors = _errors(schema, _cyclic_dict())
    assert [item["code"] for item in errors] == ["recursion_loop"]
    # And where the branch descends before it meets the cycle, the progress rule
    # already reported it: the two agree on the answer.
    cycle: list = []
    cycle.append(cycle)
    nested = recursive(lambda t: union(int, [t]))
    assert [item["code"] for item in _errors(nested, cycle)] == ["recursion_loop"]


def test_a_predicate_that_raises_inside_a_union_keeps_its_code() -> None:
    """A buggy predicate stays visible, which is why its code is its own."""

    def boom(_value: object) -> bool:
        raise ValueError("no")

    schema = union(int, Annotated[str, at.Predicate(boom)])
    errors = _errors(schema, "x")
    assert [item["code"] for item in errors] == ["predicate_error"]


def test_a_union_with_no_progress_still_reports_one_summary() -> None:
    """The control: a flat mismatch on every branch is one `union_error`."""
    errors = _errors(union(int, str), 1.5)
    assert [item["code"] for item in errors] == ["union_error"]
    assert errors[0]["expected"] == "one of: int, str"


def test_a_report_of_one_walks_no_branch_past_its_first_failure() -> None:
    """Refusing a union costs a fail-fast walk of each branch, not the value's size.

    A predicate on the elements after a branch's first failure never runs under
    `limit=1`, on either path; a full report runs it on each, since it reports
    each.
    """
    calls: list[object] = []

    def counts(value: object) -> bool:
        calls.append(value)
        return True

    schema = Validator(union(int, [Annotated[int, at.Predicate(counts)]]))
    value = ["x", *range(1_000)]
    with pytest.raises(ValidationError) as caught:
        schema.validate(value, limit=1)
    assert [item["path"] for item in caught.value.errors] == [(0,)]
    with pytest.raises(ValidationError):
        schema.load(json.dumps(value), limit=1)
    assert calls == []
    with pytest.raises(ValidationError):
        schema.validate(value)
    assert len(calls) == 1_000


def test_a_predicate_a_union_names_runs_once_and_twice_where_it_raises() -> None:
    """A refused union calls each branch's predicate once, and again where it raised.

    Beside `null`, beside another predicate, inside a meet, and over a container: the
    union's own error names the branch, so no walk explains it. A predicate on an
    element runs again, since the report says which element refused.
    """
    calls: list[object] = []

    def refuses(value: object) -> bool:
        calls.append(value)
        return False

    def raises(value: object) -> bool:
        calls.append(value)
        raise KeyError(value)

    def ruled(base: Any) -> Any:
        return Annotated[base, at.Predicate(refuses)]

    class Ruled(TypedDict):
        x: int

    refused = ruled(str)
    anything_ruled = ruled(Any)
    raised = Annotated[str, at.Predicate(raises)]
    for spec, value, count, code in (
        (union(refused, None), "x", 1, "union_error"),
        (
            union(refused, Annotated[Any, at.Predicate(refuses)]),
            "x",
            2,
            "union_error",
        ),
        (union(intersection(refused, complement(int)), None), "x", 1, "union_error"),
        (union(raised, None), "x", 2, "predicate_error"),
        (union(ruled(dict), ruled(dict[str, int])), {"x": 1}, 2, "union_error"),
        # A dict and a list literal are named by a validator: `Annotated` reads a
        # `__module__` off its base on some releases, and neither has one.
        (
            union(ruled(Ruled), ruled(Validator({"x": str}))),
            {"x": 1},
            1,
            "string_type",
        ),
        (union(ruled(Validator([int])), ruled(list)), [1], 2, "union_error"),
        (union(ruled(tuple[int]), ruled(tuple)), (1,), 2, "union_error"),
        (union(ruled(set[int]), ruled(set)), {1}, 2, "union_error"),
        (union(intersection(dict, anything_ruled), ruled(dict)), {}, 2, "union_error"),
        # Both lists refuse at the first element, and the earlier is reported.
        (union([refused], [int]), ["x"], 2, "int_type"),
    ):
        validator = Validator(spec)
        for _ in range(2):
            told = _errors(validator, value)
            assert [item["code"] for item in told] == [code]
            assert len(calls) == count, code
            calls.clear()


def test_a_meet_branch_is_named_by_what_its_members_admit() -> None:
    """A branch names the set it expects; the word `intersection` names none."""
    errors = _errors(union(str, intersection(int, complement(bool))), 1.5)
    assert errors[0]["expected"] == "one of: str, int and not bool"


def test_the_closest_branch_is_reported_where_one_descends() -> None:
    """The control the summary stands in for."""
    errors = _errors(union(int, {"a": int}), {"a": "x"})
    assert errors[0]["path"] == ("a",)
    assert errors[0]["code"] == "int_type"


def test_the_record_branch_that_admitted_the_most_is_reported() -> None:
    """Of the record branches, the one whose deciding walk got furthest.

    Keeping the explained branch whose first failure lies deepest, the earliest
    on a tie, would report a value tagged for the second branch, refused at its
    own field, against the first branch's tag. One record branch is explained,
    the one whose deciding walk admitted the most fields, and the tag is read
    first.
    """
    branches = union(
        {"t": Literal["x"], "z": int},
        {"t": Literal["y"], "z": str, "u": int},
    )
    errors = _errors(branches, {"t": "y", "z": 1.5, "u": 1})
    assert [(e["code"], e["path"]) for e in errors] == [("string_type", ("z",))]


def _ruled(schema: object, rule: at.BaseMetadata) -> object:
    """Spell `schema` under `rule`, as `Annotated[schema, rule]` does."""
    annotated: Any = Annotated
    return annotated[Validator(schema), rule]


def _is_empty(value: dict) -> bool:
    return not value


def _is_even_sized(value: dict) -> bool:
    return len(value) % 2 == 0


#: What a record's tag is written as, given the one constant it takes.
_TAGS: tuple[Callable[[str], object], ...] = (
    lambda tag: tag,
    lambda tag: Annotated[str, Regex(f"^(?:{tag}|{tag.upper()})$")],
    lambda tag: intersection(str, Validator(tag)),
    lambda tag: _ruled(tag, at.Predicate(_is_slug)),
)

#: What a branch is written as over its record: itself, a meet and a rule.
_BRANCHES: tuple[Callable[[dict], object], ...] = (
    lambda record: record,
    lambda record: intersection(record, dict[str, Any]),
    lambda record: _ruled(record, at.Predicate(_is_even_sized)),
    lambda record: intersection(
        record, Annotated[dict, at.Predicate(_is_even_sized), at.MinLen(3)]
    ),
)

_FIELD_TYPES = (int, str, bytes, list[int], Annotated[str, at.MaxLen(2)], None)


@given(
    shapes=st.lists(
        st.tuples(
            st.sampled_from(_BRANCHES),
            st.dictionaries(
                st.sampled_from(("a", "b", "y", "z")), st.sampled_from(_FIELD_TYPES)
            ),
        ),
        min_size=2,
        max_size=5,
    ),
    named=st.integers(min_value=0, max_value=4),
    fields=st.dictionaries(
        st.sampled_from(("a", "b", "y", "z")),
        st.sampled_from((1, "x", "xxx", 1.5, [1], ["x"], None)),
    ),
    tag=st.tuples(
        st.sampled_from(("a_kind", "kind", "zz_kind")), st.sampled_from(_TAGS)
    ),
    beside=st.booleans(),
    void=st.integers(min_value=0, max_value=9),
)
def test_a_tagged_value_is_reported_by_the_record_its_tag_names(  # noqa: PLR0913
    *,
    shapes: list[tuple[Callable[[dict], object], dict]],
    named: int,
    fields: dict,
    tag: tuple[str, Callable[[str], object]],
    beside: bool,
    void: int,
) -> None:
    """The union reports what the named record reports alone.

    Every other record refuses the tag itself, so nothing but the named record's
    own failures says what to change. The tag may sort before or after the field
    that fails, another record may admit more of the value, and a branch that is
    no record may stand beside them; `load` reports as `validate` does. A tag is a
    constant, `None` among them, a pattern that lists its words, or a constant met
    with its type or under a rule, and a branch is a record, or a meet or a rule
    over one.
    """
    key, spelled = tag
    records = [
        write({key: None if number == void else spelled(f"k{number}")} | shape)
        for number, (write, shape) in enumerate(shapes)
    ]
    named %= len(records)
    value = {key: None if named == void else f"k{named}", **fields}
    alone = Validator(records[named])
    schema = union(*records, None) if beside else union(*records)
    assert schema.is_valid(value) == alone.is_valid(value)
    if alone.is_valid(value):
        return
    assert _errors(schema, value) == _errors(alone, value)
    text = json.dumps(value)
    with pytest.raises(ValidationError) as parsed:
        schema.load(text)
    with pytest.raises(ValidationError) as expected:
        alone.load(text)
    assert parsed.value.errors == expected.value.errors


#: How the joined tag is written for each of `_TAGS`: a type or a rule beside a
#: constant narrows it, and the constants are what the report names.
_JOINED = (_TAGS[0], _TAGS[1], _TAGS[0], _TAGS[0])

#: What stands beside the records of a union: sets of no dict, then sets of some,
#: which may hold a tag no record does.
_DICTLESS = (None, list[int], _ruled(list[int], at.MinLen(1)), bytes)
_LINKED = recursive(
    lambda link: union(
        *({key: "link", "of": link} for key in ("a_kind", "kind", "zz_kind")),
        *({key: "end", "v": int} for key in ("a_kind", "kind", "zz_kind")),
    )
)
_BESIDE = (
    *_DICTLESS,
    _LINKED,
    dict[str, Annotated[str, at.MinLen(3)]],
    complement({"v": str, object: object}),
)

#: What tells its own tags beside a union's records, with what it keeps at `kind`: a
#: mapping the value of its clause, and a set of records their constants.
_TOLD: tuple[tuple[object, object], ...] = (
    (dict[str, int], int),
    (_ruled(dict[str, int], at.MinLen(2)), int),
    (recursive(lambda tree: union(None, {str: tree})), union(None, dict)),
    (
        _ruled(
            union({"kind": "one", "v": int}, {"kind": "two", "v": int}), at.MinLen(2)
        ),
        Literal["one", "two"],
    ),
    (
        recursive(lambda link: union({"kind": "one", "of": link}, {"kind": "two"})),
        Literal["one", "two"],
    ),
)


# THEORY: a-tag-no-record-holds
@given(
    shapes=st.lists(
        st.tuples(
            st.sampled_from(_BRANCHES),
            st.dictionaries(
                st.sampled_from(("a", "b", "y", "z")), st.sampled_from(_FIELD_TYPES)
            ),
        ),
        min_size=2,
        max_size=5,
    ),
    fields=st.dictionaries(
        st.sampled_from(("a", "b", "y", "z")),
        st.sampled_from((1, "x", "xxx", 1.5, [1], ["x"], None)),
    ),
    tag=st.tuples(
        st.sampled_from(("a_kind", "kind", "zz_kind")),
        st.integers(min_value=0, max_value=len(_TAGS) - 1),
    ),
    carried=st.sampled_from(("k9", "", 1, None, ["k0"], ...)),
    beside=st.sampled_from((..., *_BESIDE)),
    void=st.integers(min_value=0, max_value=9),
)
def test_a_tag_no_record_holds_is_the_whole_report(  # noqa: PLR0913
    *,
    shapes: list[tuple[Callable[[dict], object], dict]],
    fields: dict,
    tag: tuple[str, int],
    carried: object,
    beside: object,
    void: int,
) -> None:
    """The union reports what the record of its joined tags reports alone.

    A union of records is inside the record whose field is the union of theirs, so
    a value outside that record is outside the union whatever its other fields
    hold. Nothing else is known wrong with it: another tag would hold it to other
    fields. A value without the key is outside that record too. A union that holds a
    dict outside that record, beside its records, names no tags: they are not all.
    One record's tag may be `None`, and a key every record holds `None` at is one more
    tag of theirs.
    """
    key, spelling = tag
    assume(carried is not None or void >= len(shapes))

    def pinned(spelled: Callable[[str], object], number: int) -> object:
        return None if number == void else spelled(f"k{number}")

    records = [
        write({key: pinned(_TAGS[spelling], number)} | shape)
        for number, (write, shape) in enumerate(shapes)
    ]
    tags = union(*(pinned(_JOINED[spelling], number) for number in range(len(records))))
    shared = {
        name: None
        for name in ("a", "b", "y", "z")
        if all(shape.get(name, int) is None for _, shape in shapes)
    }
    joined = Validator({key: tags, **shared, anything: anything})
    assert Validator(union(*records)).relation_to(joined) == "subset"
    schema = union(*records) if beside is ... else union(*records, beside)
    value = fields if carried is ... else {key: carried, **fields}
    expected = _errors(joined, value)
    assert (key,) in [item["path"] for item in expected]
    if intersection(schema, dict).relation_to(joined) != "subset":
        assert beside not in (..., *_DICTLESS)
        assert Validator(schema).is_valid(value) or (
            carried is ... or _errors(schema, value) != expected
        )
        return
    assert _errors(schema, value) == expected
    with pytest.raises(ValidationError) as first:
        Validator(schema).validate(value, limit=1)
    assert list(first.value.errors) == expected[:1]


def test_none_is_a_tag_as_a_literal_is() -> None:
    """`{"error": None}` is told by its `None`, a set of one value as `"blocked"` is."""
    verdict = union(
        {"error": None, "a": int, "b": int},
        {"error": Literal["blocked"], "by": str},
    )
    held = _errors(verdict, {"error": "blocked", "a": 1, "b": 2})
    assert [item["path"] for item in held] == [("by",), ("a",), ("b",)]
    (unnamed,) = _errors(verdict, {"error": "other", "a": 1, "b": 2})
    assert unnamed["path"] == ("error",)


# THEORY: a-tag-no-record-holds
def test_every_key_no_record_holds_is_reported() -> None:
    """Two tags are two failures, and `limit` reports the first of them."""
    schema = union(
        {"version": Literal[1], "kind": Literal["a"], "x": int},
        {"version": Literal[1], "kind": Literal["b"], "y": int},
    )
    errors = _errors(schema, {"version": 2, "kind": "c"})
    assert [(e["path"], e["expected"]) for e in errors] == [
        (("kind",), "one of: the literal 'a', the literal 'b'"),
        (("version",), "the literal 1"),
    ]
    with pytest.raises(ValidationError) as first:
        Validator(schema).validate({"version": 2, "kind": "c"}, limit=1)
    assert list(first.value.errors) == errors[:1]
    # A tag one record holds is read first, and that record's failures are told.
    errors = _errors(schema, {"version": 2, "kind": "b"})
    assert [e["path"] for e in errors] == [("version",), ("y",)]


def test_a_wide_union_names_a_bounded_number_of_tags() -> None:
    """The tags are named as a union names its branches, cut at the same width."""
    records = [{"kind": f"k{number}", "a": int} for number in range(100)]
    (error,) = _errors(union(*records), {"kind": "k100", "a": 1})
    assert error["path"] == ("kind",)
    assert error["expected"].startswith("one of: the literal 'k0', the literal 'k1', ")
    assert error["expected"].endswith("the literal 'k63', ...")


def test_a_tag_past_the_probe_names_its_record() -> None:
    """The probe bounds the search for a closest branch, and a tag is no search."""
    records = [{"kind": f"k{number}", "a": int} for number in range(100)]
    for number in (0, 63, 64, 65, 99):
        errors = _errors(union(*records), {"kind": f"k{number}", "a": "x"})
        assert [(e["code"], e["path"]) for e in errors] == [("int_type", ("a",))]


@pytest.mark.parametrize("number", [0, 63, 64, 99])
def test_a_rule_over_the_record_a_tag_names_reports_where_it_refuses(
    number: int,
) -> None:
    """A rule over a record refuses at the union's own location, past its tag.

    So its failure is reported as one at a field is, where a branch no tag names is
    folded into the union's summary.
    """
    records = [
        _ruled({"kind": f"k{tag}", "a": int}, at.Predicate(_is_empty))
        for tag in range(100)
    ]
    errors = _errors(union(*records), {"kind": f"k{number}", "a": 1})
    assert [(e["code"], e["path"]) for e in errors] == [("predicate_failed", ())]
    errors = _errors(union(*records), {"kind": "k100", "a": 1})
    assert [(e["code"], e["path"]) for e in errors] == [("union_error", ("kind",))]


@pytest.mark.parametrize("is_ruled", [False, True])
def test_a_branch_that_is_no_record_is_reported_where_it_goes_further(
    is_ruled: bool,  # noqa: FBT001
) -> None:
    """A branch that may hold the tag stands beside the one it names, by depth.

    The mapping reads the tag as a text a rule then refuses, or not, and its kind does
    not say which. One that holds no text refuses the tag itself, so the record is
    reported.
    """
    named: object = {"kind": "x", "n": {"m": str}}
    if is_ruled:
        named = _ruled(named, at.Predicate(_is_empty))
    other = {"kind": "y", "n": int}
    short = Annotated[str, at.MaxLen(1)]
    tree = recursive(lambda t: union(short, dict[str, t]))  # ty: ignore[invalid-type-form]
    value = {"n": {"m": {"o": "long"}}, "kind": "x"}
    errors = _errors(union(named, other, tree), value)
    assert errors[0]["path"] == ("n", "m", "o")
    errors = _errors(union(named, other, tree), {"kind": "x", "n": 1})
    assert errors[0]["path"] == ("n",)
    numbers = recursive(lambda t: union(int, dict[str, t]))  # ty: ignore[invalid-type-form]
    errors = _errors(union(named, other, numbers), value)
    assert [e["path"] for e in errors] == [("n", "m")]


# THEORY: a-tag-no-record-holds
@pytest.mark.parametrize("width", [2, 64, 70])
def test_a_tag_is_reported_only_where_no_other_branch_may_hold_it(width: int) -> None:
    """A branch that is no record may hold the tag, so the records' are not all.

    The value is one of the other branch's but for `v`, and blaming its tag would
    send a reader to the one field that is right. Beside a branch that holds no dict
    the records' tags are all, and the report names them. A union wide enough to
    leave the branch unexplained reads it the same.
    """
    records = [{"kind": f"k{number}", "a": int} for number in range(width)]
    named = "one of: the literal 'k0', the literal 'k1'"
    for beside in _BESIDE:
        for value in ({"kind": "end", "v": "x"}, {"kind": "one", "v": "x"}):
            errors = _errors(union(*records, beside), value)
            told = [e["path"] for e in errors if e["expected"].startswith(named)]
            assert told == ([("kind",)] if beside in _DICTLESS else []), beside
    first = _errors(union(*records[:2], _LINKED), {"kind": "k0", "a": "x"})
    assert [(e["code"], e["path"]) for e in first] == [("int_type", ("a",))]


@pytest.mark.parametrize("width", [1, 2, 64, 70])
@pytest.mark.parametrize(("beside", "kept"), _TOLD)
def test_a_branch_that_stands_for_records_tells_their_tags(
    width: int, beside: object, kept: object
) -> None:
    """The tags of a branch that is a set of records, or a mapping, stand with the rest.

    A value under no tag of either is refused at the tag alone, which names every one,
    and one under a record's is held to that record.
    """
    records = [{"kind": f"k{number}", "a": int} for number in range(width)]
    schema = union(*records, beside)
    tags = union(*(record["kind"] for record in records), kept)
    joined = {"kind": tags, anything: anything}
    value = {"kind": "end", "a": 1, "v": "x"}
    # Which tags a long list names follows the order the constants were met in.
    (failure,), (alone,) = _errors(schema, value), _errors(joined, value)
    assert (failure["path"], failure["code"]) == (alone["path"], alone["code"])
    assert failure["expected"].count(",") == alone["expected"].count(",")
    errors = _errors(schema, {"kind": "k0", "a": "x"})
    assert [(e["code"], e["path"]) for e in errors] == [("int_type", ("a",))]


def _named(*records: dict) -> tuple[object, list[object]]:
    return recursive(lambda _: union(*records)), [*records]


def _tied(*records: dict) -> tuple[object, list[object]]:
    again = {"kind": f"{records[0]['kind']} again", "a": int}
    tied = recursive(lambda t: union(*records, again | {"of": t}))
    return tied, [*records, again | {"of": tied}]


def _under_a_rule(*records: dict) -> tuple[object, list[object]]:
    rule = at.Predicate(_is_even_sized)
    return _ruled(union(*records), rule), [_ruled(one, rule) for one in records]


def _met(*records: dict) -> tuple[object, list[object]]:
    mapping = dict[str, Any]
    met = [intersection(one, mapping) for one in records]
    return intersection(union(*records), mapping), [*met]


# THEORY: a-tag-no-record-holds
@given(
    groups=st.lists(
        st.tuples(
            st.sampled_from((_named, _tied, _under_a_rule, _met)),
            st.lists(
                st.dictionaries(
                    st.sampled_from(("a", "b", "y?", "z")),
                    st.sampled_from(_FIELD_TYPES),
                ),
                min_size=1,
                max_size=3,
            ),
        ),
        min_size=1,
        max_size=3,
    ),
    fields=st.dictionaries(
        st.sampled_from(("a", "b", "y", "z")),
        st.sampled_from((1, "x", "xxx", 1.5, [1], ["x"], None)),
    ),
    carried=st.sampled_from(("k0", "k1", "k2", "k3", "k0 again", "k9", 1, ...)),
    beside=st.sampled_from((None, list[int], {"kind": "alone", "b": int})),
)
def test_a_union_inside_another_reports_as_the_one_they_are(
    groups: list[tuple[Callable[..., tuple[object, list[object]]], list[dict]]],
    fields: dict,
    carried: object,
    beside: object,
) -> None:
    """A union written as unions of its records reports what it does written flat.

    The inner ones are named, recursive, under a rule or in a meet. A rule over the
    union is the rule over each of its records, and so is a meet.
    """
    nested, flat, number = [], [], 0
    for write, shapes in groups:
        records = []
        for shape in shapes:
            records.append({"kind": f"k{number}"} | shape)
            number += 1
        one, each = write(*records)
        nested.append(one)
        flat.extend(each)
    value = fields if carried is ... else {"kind": carried, **fields}
    whole, spelled = Validator(union(*nested, beside)), union(*flat, beside)
    assert whole.is_valid(value) == Validator(spelled).is_valid(value)
    if whole.is_valid(value):
        return
    told = [
        [
            {
                **error,
                "message": None,
                "expected": sorted(error["expected"].split(", ")),
            }
            for error in _errors(schema, value)
        ]
        for schema in (whole, spelled)
    ]
    assert told[0] == told[1]


#: What a clause keeps: sets the walk tells a value of by its kind.
_KINDS: tuple[object, ...] = (
    int,
    str,
    None,
    Any,
    int | None,
    str | bytes,
    Literal["k1", "k9"],
    intersection(int, complement(bool)),
    intersection(int | str, str | None),
)

#: What a set of dicts that pins no key is written as, given what its clause keeps.
_UNTAGGED: tuple[Callable[[object], object], ...] = (
    lambda kept: {str: kept},
    lambda kept: {"a?": int, str: kept},
    lambda kept: _ruled({str: kept}, at.Predicate(_is_even_sized)),
    lambda kept: recursive(lambda _: union(None, {str: kept})),
    lambda kept: union({str: kept}, {str: bytes, int: int}),
    lambda kept: intersection({str: kept}, {"b?": str, object: object}),
)


# THEORY: a-tag-no-record-holds
@given(
    members=st.lists(
        st.tuples(st.sampled_from(_UNTAGGED), st.sampled_from(_KINDS)),
        min_size=1,
        max_size=3,
    ),
    carried=st.sampled_from(("k0", "k1", "k9", 1, True, None, b"")),
    fields=st.dictionaries(st.sampled_from(("a", "b")), st.sampled_from((1, "x", 1.5))),
)
def test_a_meet_of_mappings_tells_the_tags_none_of_its_dicts_holds(
    members: list[tuple[Callable[[object], object], object]],
    carried: object,
    fields: dict,
) -> None:
    """The tag is the report exactly where no dict of the union holds the entry.

    The decider says where, of the union met with the dicts that hold it. Beside records
    of other tags a meet refuses, the report is the one record's the tag names.
    """
    records = [{"kind": f"k{number}", "a": int} for number in range(2)]
    meet = intersection(*(write(kept) for write, kept in members))
    schema, value = union(*records, meet), {"kind": carried, **fields}
    if Validator(schema).is_valid(value):
        return
    tag: Any = Literal
    there = {"kind": None if carried is None else tag[carried], object: object}
    errors = _errors(schema, value)
    names = ("the literal 'k0'", "the literal 'k1'")
    told = [e["path"] for e in errors if all(name in e["expected"] for name in names)]
    if not Validator(intersection(schema, there)).is_empty():
        assert told == []
        if Validator(intersection(meet, there)).is_empty():
            named = [record for record in records if record["kind"] == carried]
            assert errors == _errors(*named, value)
        return
    assert (len(errors), told) == (1, [("kind",)])


def test_a_class_beside_the_record_a_tag_names_is_reported() -> None:
    """A branch refused by its class before its record is read is named all the same."""

    class Ordered(dict):
        pass

    schema = union(
        intersection(Ordered, {"kind": "a", "v": int}), {"kind": "b", "v": int}
    )
    errors = _errors(schema, {"kind": "a", "v": 1})
    assert [(e["code"], e["path"]) for e in errors] == [("instance_type", ())]


def test_a_rule_over_a_record_free_of_the_key_leaves_the_tag_naming_none() -> None:
    """A branch that reads the key as anything may be the one the value is meant for."""
    free = _ruled({"kind": str, "n": {"m": int}}, at.Predicate(_is_even_sized))
    tagged = ({"kind": "x", "a": int}, {"kind": "y", "a": int})
    value = {"kind": "x", "n": {"m": "s"}}
    errors = _errors(union(*tagged, free), value)
    assert [(e["code"], e["path"]) for e in errors] == [("int_type", ("n", "m"))]
    pinned = _ruled({"kind": "z", "n": {"m": int}}, at.Predicate(_is_even_sized))
    errors = _errors(union(*tagged, pinned), value)
    assert errors[0]["path"] == ("a",)


def test_a_tag_read_first_counts_toward_how_far_its_branch_got() -> None:
    """A field read before the declared order counts for its branch.

    `type` is read before `left`, so the `y` branch admits its tag before it
    finds `left` missing, and the `x` branch refuses at the tag: one field
    against none, although `left` comes first in either branch.
    """
    branches = union(
        {"left": list[int], "type": Literal["x"]},
        {"left": list[int], "type": Literal["y"]},
    )
    errors = _errors(branches, {"type": "y"})
    assert [(e["code"], e["path"]) for e in errors] == [("missing_key", ("left",))]


def test_a_record_branch_read_by_its_entries_is_ranked_by_what_it_admitted() -> None:
    """A record whose clause reads values is decided by scanning its entries.

    The scan admitted no field by name, so it counted as admitting nothing and
    lost to any record that admitted one: the open record below admits `a` and
    refuses only `l`, and the closed one admits `a` and lacks `b`. Counting the
    entries a scan admits ranks the two alike, and the union's first is kept.
    """
    branches = union({"a": int, "b": str}, {"a": int, str: int})
    first = _errors(branches, {"a": 1, "l": "b"})[0]
    assert (first["code"], first["path"]) == ("int_type", ("l",))


def test_the_branch_probe_has_a_width_and_the_answer_does_not() -> None:
    """A branch past the probe's width decides membership and is not described.

    The cap is what keeps building an error for a pathologically wide union
    affordable. It is a property of the *report*: a value matching a branch past
    it is still a member, and one that matches none is still refused.
    """

    def wide(count: int) -> object:
        branches = [Literal[i] for i in range(count)]  # ty: ignore[invalid-type-form]
        return union(*branches, {"a": int})

    # Inside the width, the record branch is probed and named.
    near = _errors(wide(10), {"a": "x"})
    assert near[0]["path"] == ("a",)
    # Past it, the union reports its summary rather than pinpointing a branch.
    far = _errors(wide(200), {"a": "x"})
    assert far[0]["code"] == "union_error"
    assert far[0]["path"] == ()
    # And membership is unaffected in both directions.
    assert Validator(wide(200)).is_valid({"a": 1}) is True
    assert Validator(wide(200)).is_valid(199) is True
    assert Validator(wide(200)).is_valid("nope") is False


def test_the_summary_names_a_bounded_number_of_branches() -> None:
    """A wide union's summary is bounded and says it was cut."""
    branches = [Literal[i] for i in range(200)]  # ty: ignore[invalid-type-form]
    errors = _errors(union(*branches), "nope")
    assert errors[0]["code"] == "union_error"
    assert errors[0]["expected"].endswith(", ...")
