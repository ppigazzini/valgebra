"""Heterogeneous maps and records with a typed catch-all.

A dict schema's string keys are named fields; any other key is a schema keying a
default clause for the rest. Several schema keys give a heterogeneous mapping
(the value type depends on which key schema matches); named fields plus a schema
key give a record with a typed catch-all. Named fields take precedence.
"""

from types import GenericAlias
from typing import Annotated, Literal, TypedDict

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
    intersection,
    nothing,
    recursive,
    union,
)


# THEORY: a-clause-is-a-region, clauses-may-overlap
def test_heterogeneous_mapping_by_key_schema() -> None:
    schema = Validator({str: int, int: str})  # str keys -> int, int keys -> str
    assert schema.is_valid({"a": 1, "b": 2})
    assert schema.is_valid({1: "x", 2: "y"})
    assert schema.is_valid({"a": 1, 2: "y"})  # both clauses in one dict
    assert not schema.is_valid({"a": "x"})  # a str key needs an int value
    assert not schema.is_valid({1: 2})  # an int key needs a str value
    assert schema.is_valid({})  # no key violates any clause


# THEORY: clauses-may-overlap
def test_two_clauses_claiming_one_key_are_a_disjunction() -> None:
    """A key two clauses claim is admitted when either reads it.

    A literal-keyed clause and a `str` clause both claim the key `k`. Typespec
    gives the first of two overlapping clauses the priority, and the paper
    forbids the overlap [Cas23, §4.4]; here a key belongs when *some* clause
    admits it and its value, so `k` may carry what either clause allows --
    which is the deviation, stated as the set it denotes: the dicts of the
    record whose optional field `k` takes either type, where `k` is the exact
    `str`. A field reads every key equal to its name, a `str` subclass's
    included, and a literal reads the exact `str` alone, so the clauses are
    below the record and a subclass's `k` carrying a `str` is in the record
    only.
    """

    class Key(str):
        """A `str` subclass: its `k` is a key a field reads and a literal does not."""

        __slots__ = ()

    both = Validator({Literal["k"]: str, str: int})
    assert both.is_valid({"k": "x"})  # the literal clause reads it
    assert both.is_valid({"k": 1})  # the str clause reads it
    assert both.is_valid({"k": "x", "a": 1})
    assert not both.is_valid({"k": 1.5})  # neither clause reads it
    assert not both.is_valid({"a": "x"})  # only the str clause reads `a`
    spelled = Validator({"k?": str | int, str: int})
    assert both.relation_to(spelled) == "subset"
    assert spelled.is_valid({Key("k"): "x"})
    assert not both.is_valid({Key("k"): "x"})
    assert both != spelled
    # An ordered reading would refuse the value the second clause admits. Its
    # field reads the subclass's `k` as well, which neither clause does.
    first_wins = Validator({"k": str, str: int})
    assert not first_wins.is_valid({"k": 1})
    assert first_wins.is_valid({Key("k"): "x"})
    assert first_wins.relation_to(both) != "subset"
    assert both.relation_to(first_wins) == "not_subset"


#: Key schemas a drawn clause may carry, chosen to overlap: a literal key is
#: also a `str` key and a `bool` key is also an `int` key, so a drawn list
#: claims one key through two clauses more often than not.
_KEY_SCHEMAS: tuple[object, ...] = (str, int, bool, Literal["k"], Literal[1])
_VALUE_SCHEMAS: tuple[object, ...] = (int, str, bool, None, float)
#: The keys and values a drawn dict is built from: one for each clause to read,
#: and one no clause reads.
_KEYS: tuple[object, ...] = ("k", "a", 1, 2, True, 1.5)
_VALUES: tuple[object, ...] = (1, "x", True, None, 1.5, b"")
_ATOMS: dict[object, Validator] = {
    spec: Validator(spec) for spec in {*_KEY_SCHEMAS, *_VALUE_SCHEMAS}
}


# THEORY: clauses-may-overlap
@given(
    clauses=st.lists(
        st.sampled_from(_KEY_SCHEMAS), min_size=1, max_size=3, unique=True
    ).flatmap(
        lambda keys: st.tuples(*(st.sampled_from(_VALUE_SCHEMAS) for _ in keys)).map(
            lambda values: list(zip(keys, values, strict=True))
        )
    ),
    entries=st.dictionaries(
        st.sampled_from(_KEYS), st.sampled_from(_VALUES), max_size=3
    ),
)
def test_a_key_belongs_when_some_clause_admits_it_over_drawn_clauses(
    clauses: list[tuple[object, object]], entries: dict[object, object]
) -> None:
    """The deviation as a law over drawn clause lists and drawn dicts.

    A dict is a member exactly when every entry is read by *some* clause, the
    key by the clause's key schema and the value by its value schema, and the
    clauses' order is not part of the schema. The oracle is built from the
    clauses' own atoms, so what it holds is the combination rule and nothing
    about an atom; a leftmost-match reading, Typespec's [Cas23, §4.4], fails
    the first drawn dict whose key two clauses claim and only the later one
    reads.
    """
    expected = all(
        any(
            _ATOMS[key_schema].is_valid(key) and _ATOMS[value_schema].is_valid(value)
            for key_schema, value_schema in clauses
        )
        for key, value in entries.items()
    )
    schema = Validator(dict(clauses))
    reversed_schema = Validator(dict(reversed(clauses)))
    assert schema.is_valid(entries) == expected
    assert reversed_schema.is_valid(entries) == expected
    assert schema.is_equivalent(reversed_schema)


def test_record_with_a_typed_catch_all() -> None:
    schema = Validator({"name": str, str: int})  # name: str, other str keys: int
    assert schema.is_valid({"name": "Ada"})
    assert schema.is_valid({"name": "Ada", "age": 36})  # extra str key -> int
    assert not schema.is_valid({"name": "Ada", "age": "old"})  # catch-all wants int
    assert not schema.is_valid({"name": 5})  # the named field still wins
    assert not schema.is_valid({"name": "Ada", 1: 1})  # a non-str key is uncovered


# THEORY: clauses-may-overlap
def test_named_field_takes_precedence_over_the_catch_all() -> None:
    # "id" is a named int field even though a str catch-all would also match it.
    schema = Validator({"id": int, str: str})
    assert schema.is_valid({"id": 1, "tag": "x"})
    assert not schema.is_valid({"id": "1"})  # the field wins: id must be int


def test_repr_round_trips_the_forms() -> None:
    # Clause order is not part of the schema -- the clauses are unordered, so
    # the two spellings are one map and the canonical one is what prints.
    assert repr(Validator({str: int, int: str})) == "{int: str, str: int}"
    assert Validator({str: int, int: str}) == Validator({int: str, str: int})
    assert repr(Validator({"name": str, str: int})) == "{'name': str, str: int}"


def test_uncovered_key_reports_a_violation() -> None:
    with pytest.raises(ValidationError):
        Validator({str: int}).validate({"a": "not an int"})


def test_a_constant_key_is_a_literal_keyed_clause() -> None:
    # A non-string key is a key schema; a constant becomes a typed singleton, so
    # {1: 2} keys by the literal 1 with the literal-2 value.
    schema = Validator({1: 2})
    assert schema.is_valid({1: 2})
    assert not schema.is_valid({1: 3})  # value must be the literal 2
    assert not schema.is_valid({2: 2})  # key must be the literal 1
    assert not schema.is_valid({True: 2})  # 1 and True are distinct singletons


def test_bool_key_is_covered_by_the_int_clause() -> None:
    # bool is a subclass of int, so a bool key matches an int key schema.
    schema = Validator({str: int, int: str})
    assert schema.is_valid({True: "x"})  # True is an int key -> str value
    assert not schema.is_valid({True: 1})  # int key needs a str value


def test_optional_field_with_a_catch_all() -> None:
    schema = Validator({"a?": int, str: str})
    assert schema.is_valid({})  # the optional field may be absent
    assert schema.is_valid({"a": 1})
    assert schema.is_valid({"b": "x"})  # other str keys take the catch-all
    assert not schema.is_valid({"a": "x"})  # the field still wins: a must be int


# A recursion with a narrowed arm, which a key reads through its reference.
_NARROWED_ARM = recursive(
    lambda t: union(Annotated[int, at.Ge(0)], tuple[t, ...])  # ty: ignore[invalid-type-form]
)


# THEORY: a-clause-is-a-region
def test_a_key_narrowed_past_a_language_is_refused() -> None:
    """A clause's key names a kind, a constant or the words of a language.

    A bound, a word's order or a callback names part of a kind no language holds,
    so nothing can split a map's keys by it. It is refused where it is written, as
    the zero divisor and the invalid pattern already are, and the keys are
    checked beside the mapping instead, which keeps the map a set the decision
    reads: below `dict[str, int]`, and empty beside a record giving a key
    another value.
    """
    for spec in (
        {Annotated[int, at.Gt(0)]: int},
        dict[Annotated[int, at.Gt(0)], int],
        dict[Annotated[str, at.Gt("a")], int],
        dict[Annotated[str, at.Predicate(str.isalpha)], int],
        dict[Annotated[bytes, at.MinLen(1)], int],
        # Hidden inside a union, which is the same claim spelled longer. The
        # dict is built at runtime, so the static checker is not asked to read a
        # combinator as a type expression.
        GenericAlias(dict, (union(str, Annotated[int, at.Gt(0)]), int)),
        # A recursion is its definition, whose arm is the same claim.
        GenericAlias(dict, (_NARROWED_ARM, int)),
        {_NARROWED_ARM: int},
    ):
        with pytest.raises(NotImplementedError, match="narrows the keys it governs"):
            Validator(spec)
    # One whose arms a language reads keys as it is.
    words = recursive(lambda t: union(str, tuple[t, ...]))  # ty: ignore[invalid-type-form]
    keyed = Validator(GenericAlias(dict, (words, int)))
    assert keyed.is_valid({("a", ("b",)): 1})
    assert not keyed.is_valid({1: 1})

    # The spellings that remain: a key type, and the constants a Literal names.
    every_string = Validator(dict[str, int])
    assert every_string.is_valid({"ab": 1})
    assert not every_string.is_valid({"ab": "x"})
    one_key = Validator({"ab": int})
    assert one_key.is_valid({"ab": 1})
    assert not one_key.is_valid({"a": 1})

    # The keys checked beside the mapping: the predicate is a conjunct the
    # decision sets aside, and the map beside it is read as any other.
    keys_beside = intersection(
        dict[str, int],
        Annotated[dict, at.Predicate(lambda mapping: all(map(str.isalpha, mapping)))],
    )
    assert keys_beside.is_valid({"ab": 1})
    assert not keys_beside.is_valid({"a1": 1})
    assert keys_beside.relation_to(dict[str, int]) == "subset"
    assert intersection(keys_beside, {"ab": str}).relation_to(nothing) == "subset"


def test_a_meet_keys_the_words_a_bound_over_every_value_leaves() -> None:
    """A length over a wider base, met with `str`, keys the words it leaves.

    The key is the set `Annotated[str, MinLen(2)]` is, however the meet is
    spelled, and a map over it relates to the map over that key both ways.
    """
    words = {Annotated[str, at.MinLen(2)]: int}
    for key in (
        intersection(str, Annotated[object, at.MinLen(2)]),
        intersection(Annotated[object, at.MinLen(2)], str),
        intersection(str, complement(Annotated[object, at.MaxLen(1)])),
    ):
        keyed = Validator({key: int})
        assert keyed.is_valid({"ab": 1})
        assert not keyed.is_valid({"a": 1})
        assert not keyed.is_valid({1: 1})
        assert keyed.relation_to(words) == "subset"
        assert Validator(words).relation_to({key: int}) == "subset"
    # Alone, met with a kind the bound narrows, or narrowed by an order, the key
    # holds part of a kind no language holds.
    for key in (
        Annotated[object, at.MinLen(2)],
        intersection(union(str, bytes), Annotated[object, at.MinLen(2)]),
        intersection(int, Annotated[object, at.Gt(0)]),
    ):
        with pytest.raises(NotImplementedError, match="narrows the keys it governs"):
            Validator({key: int})


def test_a_non_string_key_in_a_closed_record_is_rejected() -> None:
    schema = Validator({"a": int})  # closed: no default clause
    assert schema.is_valid({"a": 1})
    assert not schema.is_valid({"a": 1, ("tuple",): 2})  # a non-string key


def test_recursion_through_a_field_and_a_catch_all() -> None:
    # A recursive reference sits inside both a named field's value and the
    # catch-all clause's value; the map guards it, so the fixpoint is contractive.
    tree = recursive(lambda s: {"v": int, str: union(s, None)})
    assert tree.is_valid({"v": 1})
    assert tree.is_valid({"v": 1, "child": {"v": 2}})
    assert not tree.is_valid({"v": 1, "child": {"v": "x"}})
    cyclic: dict[str, object] = {"v": 1}
    cyclic["self"] = cyclic
    assert not tree.is_valid(cyclic)  # a cyclic value is rejected, never looping


def test_a_key_name_ending_in_a_question_mark_is_written_with_one_more() -> None:
    """The suffix is stripped once, so the escape is doubling it.

    The sort of rule a reader guesses wrong: they
    would expect `{"page?": int}` to be the key `page?`, and it is the optional
    key `page`.
    """
    optional_page = Validator({"page?": int})
    assert optional_page.is_valid({"page": 1})
    assert optional_page.is_valid({})
    assert not optional_page.is_valid({"page?": 1})

    optional_page_query = Validator({"page??": int})
    assert optional_page_query.is_valid({"page?": 1})
    assert optional_page_query.is_valid({})
    assert not optional_page_query.is_valid({"page": 1})


def test_a_required_key_ending_in_a_question_mark_is_written_as_a_typed_dict() -> None:
    """The dict literal cannot spell it; the functional `TypedDict` can.

    Every trailing `?` in a dict-literal key is the optional marker, so no
    string reads back as a *required* key ending in one. A `TypedDict` takes its
    key names literally and its required-ness from the class, so it says what
    the literal cannot.
    """
    query = Validator(TypedDict("Query", {"page?": int}))
    assert query.is_valid({"page?": 1})
    assert not query.is_valid({}), "the key is required"
    assert not query.is_valid({"page": 1})


def test_that_key_is_the_one_form_repr_does_not_rebuild() -> None:
    """`docs/17` names it, so the exception is pinned rather than discovered.

    No dict display spells the field: `{'page?': int, ...}` reads back as the
    *optional* key `page`, a different set. So `repr` marks it,
    `<required: 'page?'>`, and the render is a syntax error where it is read
    rather than a schema that quietly admits `{}`.
    """
    query = Validator(TypedDict("Query", {"page?": int}))
    environment = {"Validator": Validator, "anything": anything}
    assert repr(query) == "{<required: 'page?'>: int, str: anything}"
    with pytest.raises(SyntaxError):
        eval(repr(query), environment)  # noqa: S307
    assert not query.is_valid({})

    # And the forms that do round-trip still do, including the doubled escape.
    for spelling in ({"page?": int}, {"page??": int}, {"a": int, "b?": str}):
        made = Validator(spelling)
        assert Validator(eval(repr(made), environment)) == made  # noqa: S307


# THEORY: clauses-may-overlap
def test_a_parsed_object_is_covered_by_whichever_clause_can_read_its_keys() -> None:
    """A JSON object's undeclared keys are governed by the clauses that admit them.

    A parsed key is a string, so a clause keyed by `str` admits every one of
    them and the reading asks only what its *values* must be. A clause keyed by
    anything else -- a literal, or a union of them -- is not read that way: it
    governs some keys and not others, so each key is asked of the clause as a
    whole, and a key no clause admits is one the object may not carry.

    Both readings, over the JSON path, since that is where the parsed key's
    being a string is what licenses the first.
    """
    # Keyed by every string: the values decide.
    free = Validator({str: int})
    assert free.is_valid_json('{"a": 1, "b": 2}')
    assert not free.is_valid_json('{"a": 1, "b": "x"}')
    # A repeated key is the last one the document means, on either reading.
    assert free.is_valid_json('{"a": "x", "a": 1}')
    assert not free.is_valid_json('{"a": 1, "a": "x"}')

    # Keyed by a literal: the key is asked too, so a key outside it is refused
    # whatever its value.
    listed = Validator({Literal["a", "b"]: int})
    assert listed.is_valid_json('{"a": 1, "b": 2}')
    assert not listed.is_valid_json('{"a": 1, "c": 2}')
    assert not listed.is_valid_json('{"a": "x"}')
    assert listed.is_valid_json('{"c": 1, "c": 2}') is False

    # And a declared field beside such a clause keeps its own type, while the
    # clause governs the rest.
    mixed = Validator({"n": str, Literal["a"]: int})
    assert mixed.is_valid_json('{"n": "s", "a": 1}')
    assert not mixed.is_valid_json('{"n": "s", "a": "x"}')
    assert not mixed.is_valid_json('{"n": "s", "zz": 1}')
    # The field is read as a field, not through the clause: its own type
    # decides it, and the clause that governs `"a"` has nothing to say here.
    assert not mixed.is_valid_json('{"n": 1, "a": 1}')

    # A closed record is the same reading with no clause at all: there is
    # nothing to cover an undeclared key with, so the first one decides.
    closed = Validator({"n": str})
    assert closed.is_valid_json('{"n": "s"}')
    assert not closed.is_valid_json('{"n": "s", "extra": 1}')
    assert not closed.is_valid_json('{"extra": 1, "n": "s"}')


def test_a_wide_object_and_a_narrow_one_read_their_repeats_the_same_way() -> None:
    """The table and the look forward answer one question, and must answer it alike.

    A narrow object is covered where it lies: an entry is the one the document
    means exactly when no entry after it repeats the key. A wide one collapses
    to a table of last values first, because the look forward is quadratic. The
    two are the same reading, so the boundary between them may not be visible
    in an answer -- only in what it costs.

    A repeated key is where they could differ, so it is asked on both sides of
    the boundary: the last value is what `json.loads` keeps, and the last value
    is what decides.
    """
    free = Validator({str: int})

    for width in (2, 8, 9, 20):
        good = ", ".join(f'"k{i}": {i}' for i in range(width))
        assert free.is_valid_json("{" + good + "}")
        # One key repeated, the last occurrence deciding, on either side.
        assert free.is_valid_json("{" + good + ', "k0": 1}')
        assert not free.is_valid_json("{" + good + ', "k0": "x"}')
        # And a first occurrence that would fail is not what decides.
        assert free.is_valid_json('{"k0": "x", ' + good + "}")

    # The same across the boundary with a declared field beside the clause, so
    # the key that is skipped as declared is skipped by both readings.
    mixed = Validator({"n": str, str: int})
    for width in (2, 9):
        rest = ", ".join(f'"k{i}": {i}' for i in range(width))
        assert mixed.is_valid_json('{"n": "s", ' + rest + "}")
        assert not mixed.is_valid_json('{"n": 1, ' + rest + "}")


# THEORY: pinned-wants-are-read-together
def test_one_key_cannot_witness_two_clauses_of_a_union() -> None:
    """A key holds one value, so a one-key record meets one clause per value."""
    cover = Validator(union({str: complement(int)}, {str: complement(str)}))
    for value in (1, "x"):
        assert cover.is_valid({"a": value})
    assert Validator({"a": int | str}).relation_to(cover) == "subset"
    # A second key holds the second value, and the record leaves the union.
    assert not cover.is_valid({"a": 1, "b": "x"})
    assert (
        Validator({"a": int | str, "b": int | str}).relation_to(cover) == "not_subset"
    )


class _UnhashableInt(int):
    """An `int` whose instances are no dict key."""

    __hash__ = None  # type: ignore[assignment]


class _HashableAgain(_UnhashableInt):
    """An instance of `_UnhashableInt` that is a dict key after all."""

    __hash__ = int.__hash__


class _HashableList(list):
    """A `list` that is a dict key."""

    __hash__ = object.__hash__  # type: ignore[assignment]


@pytest.mark.parametrize(
    ("key", "subclassed"),
    [
        pytest.param(_UnhashableInt, _HashableAgain(5), id="int-subclass-without-hash"),
        pytest.param(tuple[list[int]], (_HashableList([1]),), id="tuple-of-a-list"),
        pytest.param(list, _HashableList(), id="list"),
    ],
)
def test_a_key_type_whose_plain_values_are_unhashable_is_never_refuted(
    key: object, subclassed: object
) -> None:
    """A map keyed by such a type holds a key only through a subclass that hashes.

    So it is not below `{str: int}`, and a rule that reads its key as the kind
    the type is built on -- `int`, `tuple`, `list` -- names a plain key that is
    not a member or not a key: `7` is no `_UnhashableInt`, and `[]` does not
    hash. The clause rules read a key by whole kinds for that reason, and the
    subclass is a value no plain key names, so the pair declines.
    """
    subject = Validator({key: int})
    assert subject.is_valid({})
    assert subject.is_valid({subclassed: 1})
    assert subject.relation_to({str: int}) != "not_subset"


def test_a_literal_key_named_by_a_field_is_never_refuted() -> None:
    """`{Literal["x"]: int}` is below `{"x?": int}`: the field reads the key."""
    subject = Validator({Literal["x"]: int})
    assert subject.relation_to({"x?": int}) != "not_subset"
    assert subject.is_valid({"x": 1})
    assert Validator({"x?": int}).is_valid({"x": 1})


# THEORY: a-record-splits-across-a-union
def test_a_map_the_partition_cannot_read_is_left_out_of_the_meet() -> None:
    """A meet is below the members it keeps, whatever the one it leaves out holds.

    `{str: nothing}` is `{}` alone, so beside the complement of `{}` it is
    empty, and stays so beside an open record keyed by an integer, whose
    clause names a part of a kind the key partition cannot hold: the set
    representation reads the rest empty.
    """
    pair = intersection(Validator({str: nothing}), complement(Validator({})))
    keyed_by_one = Validator({1: str, complement(Literal[1]): anything})
    assert intersection(pair, keyed_by_one).relation_to(nothing) == "subset"
    either = union(
        keyed_by_one,
        Validator({1: complement(str), complement(Literal[1]): anything}),
    )
    assert intersection(pair, either).relation_to(nothing) == "subset"


# THEORY: a-record-splits-across-a-union
def test_a_map_leaving_out_a_name_shares_no_dict_with_a_record_requiring_it() -> None:
    """A dict of the keys `a` and `b` alone holds no `c`, whatever its values are.

    So it lies outside every record requiring `c`, one with a field under a
    predicate among them, and shares `{"b": 1}` with one requiring `b`.
    """
    ruled = Annotated[int, at.Predicate(lambda value: value > 1)]
    words = Validator({Annotated[str, Regex("[ab]")]: anything})
    for name, apart in (("c", True), ("b", False)):
        record = Validator({"a?": ruled, name: anything, str: anything})
        meet = intersection(words, record)
        assert meet.is_empty() is apart
        assert (meet.relation_to(nothing) == "subset") is apart
        assert (words.relation_to(complement(record)) == "subset") is apart
        assert meet.is_valid({name: 1}) is not apart


# THEORY: emptiness-and-the-relation-below-nothing-are-two-procedures
def test_the_objects_less_two_keywords_over_the_json_values_are_related() -> None:
    """An object without an `a` is one whose `a`, where it has one, is an integer.

    Each keyword is a record or any value that is no dict, met with the JSON
    values, and the objects less both sets are none. Less the one of a `b`, they
    hold `{"b": "x"}`.
    """
    json = recursive(
        lambda value: union(
            None, bool, int, float, str, [value], Validator({str: value})
        )
    )
    no_dict = complement(Validator({anything: anything}))
    objects = Validator({str: json})
    needs_a = intersection(union({"a": json, str: json}, no_dict), json)
    for name, covered in (("a", True), ("b", False)):
        record = {f"{name}?": int, str: json}
        counts = intersection(union(record, no_dict), json)
        left = intersection(objects, complement(needs_a), complement(counts))
        assert left.is_empty() is covered
        assert (left.relation_to(nothing) == "subset") is covered
        assert (objects.relation_to(union(needs_a, counts)) == "subset") is covered
        assert left.is_valid({name: "x"}) is not covered


# THEORY: records-maps-and-structs
@pytest.mark.parametrize("patterns", [1, 9, 12])
def test_a_field_is_refuted_beside_a_meet_of_mappings_split_by_patterns(
    patterns: int,
) -> None:
    """A record holds `{"m": M, "t": 1}` where the meet `M` holds a dict.

    Each mapping of the meet splits its keys by a pattern of its own, and `r` is
    the one key a member requires, so `M` holds `{"r": None}` whatever the
    patterns are, and the record is not below one whose `t` is a string.
    """
    json = recursive(
        lambda value: union(
            None, bool, int, float, str, [value], Validator({str: value})
        )
    )
    words = [Annotated[str, Regex(f"{name}[12]")] for name in "abcdefghijkl"[:patterns]]
    named = [Annotated[str, Regex("[rq]")], *words]
    unmatched = intersection(*(complement(word) for word in named))
    kinds = [int, str, bool, [int]]

    def record(starting: str, tag: type) -> Validator:
        begins = union(complement(str), Annotated[str, Regex(f"{starting}.*")])
        base = {
            "d?": intersection(begins, json),
            "r": json,
            complement(unmatched): json,
        }
        split = [
            Validator({word: kinds[at % 4], complement(word): json})
            for at, word in enumerate(words)
        ]
        return Validator({"m": intersection(base, *split), "t": tag})

    assert record("xy", int).relation_to(record("x", str)) == "not_subset"
    assert record("xy", int).is_valid({"m": {"r": None}, "t": 1})
    assert not record("x", str).is_valid({"m": {"r": None}, "t": 1})
    assert record("xy", int).relation_to(record("x", int)) == "subset"
