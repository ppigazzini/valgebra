"""Native string-pattern refinements: `Annotated[str, Regex(...)]`.

The pattern is matched in Rust (anchored, `re.fullmatch` semantics), off the
Python-predicate slow path. These tests pin the semantics, the differential
parity with `re.fullmatch`, the build-time validation of a bad pattern, and that
it composes and reaches the JSON path like any other refinement.
"""

import copy
import json
import pickle
import re
from typing import Annotated, Any, Literal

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


def test_pattern_fullmatch_anchored() -> None:
    schema = Validator(Annotated[str, Regex(r"a+")])
    assert schema.is_valid("aaa")
    assert not schema.is_valid("aXb")  # not a full match
    assert not schema.is_valid("")  # a+ needs at least one
    assert not schema.is_valid("baaa")  # anchored at the start


def test_pattern_rejects_non_string() -> None:
    schema = Validator(Annotated[str, Regex(r"\d+")])
    assert not schema.is_valid(123)  # the base is str; an int is not a member
    assert schema.is_valid("123")


def test_bare_re_pattern_is_accepted_as_metadata() -> None:
    schema = Validator(Annotated[str, re.compile(r"[0-9a-f]{24}")])
    assert schema.is_valid("0123456789abcdef01234567")
    assert not schema.is_valid("nope")


@pytest.mark.parametrize(
    "pattern",
    [r"[A-Za-z0-9_.-]+", r"\d{1,3}(\.\d{1,3}){3}", r"(foo|bar)baz", r"a*", r"[^x]+"],
)
def test_pattern_matches_re_fullmatch(pattern: str) -> None:
    schema = Validator(Annotated[str, Regex(pattern)])
    reference = re.compile(pattern)
    corpus = ["", "a", "abc", "a.b-c_1", "1.2.3.4", "foobaz", "barbaz", "xax", "x" * 50]
    for value in corpus:
        assert schema.is_valid(value) == (reference.fullmatch(value) is not None), value


@pytest.mark.parametrize(
    ("pattern", "preferred", "word"),
    [
        ("a|ab", "a", "ab"),
        ("http|https", "http", "https"),
        (r"\d+|\d+\.\d+", r"\d+", "1.5"),
        ("|a", "", "a"),
        ("a*?", "", "aaa"),
    ],
)
def test_a_relation_reads_every_string_a_pattern_matches(
    pattern: str, preferred: str, word: str
) -> None:
    """A pattern's set is every string it matches whole.

    A search ranks the ways a pattern can match: an alternation prefers its
    earlier branch and a lazy repetition its shortest run. `preferred` is the
    pattern for what a search reports first. `word` is a match the ranking puts
    second, so it separates the two sets: a relation reading the pattern as its
    preferred match would prove the wider set inside the narrower one.
    """
    schema = Validator(Annotated[str, Regex(pattern)])
    narrower = Validator(Annotated[str, Regex(preferred)])
    assert schema.is_valid(word)
    assert not narrower.is_valid(word)
    assert schema.relation_to(narrower) == "not_subset"
    assert narrower.relation_to(schema) == "subset"


def test_invalid_pattern_raises_at_compile_time() -> None:
    with pytest.raises(ValueError, match="invalid regular expression"):
        Validator(Annotated[str, Regex(r"(unclosed")])


@pytest.mark.parametrize("pattern", ["a)|(b", ")|(", "a)(b"])
def test_a_pattern_that_parses_only_once_anchored_is_refused(pattern: str) -> None:
    """The anchors wrap a pattern, and one that closes their group escapes them.

    `a)|(b` does not parse, and neither `re` nor this engine compiles it. Wrapped
    for a whole-string match it balances, and its alternation matched `"xxb"`.
    """
    with pytest.raises(re.error):
        re.compile(pattern)
    with pytest.raises(ValueError, match="invalid regular expression"):
        Validator(Annotated[str, Regex(pattern)])


def test_pattern_composes_and_reaches_json() -> None:
    oid = Annotated[str, Regex(r"[0-9a-f]{24}")]
    record = Validator({"id": oid, "name": str})
    good = {"id": "0123456789abcdef01234567", "name": "x"}
    bad = {"id": "short", "name": "x"}
    assert record.is_valid(good)
    assert not record.is_valid(bad)
    # The JSON path reaches the same decision as the object path.
    assert record.is_valid_json(json.dumps(good))
    assert not record.is_valid_json(json.dumps(bad))
    # And it composes in the algebra like any refinement.
    either = union(oid, Annotated[str, Regex(r"[A-Z]+")])
    assert either.is_valid("ABC")
    assert either.is_valid("0123456789abcdef01234567")
    assert not either.is_valid("abc")


def test_pattern_validate_reports_a_pattern_violation() -> None:
    with pytest.raises(ValidationError) as info:
        Validator(Annotated[str, Regex(r"\d+")]).validate("abc")
    assert info.value.code == "string_pattern_mismatch"


def test_regex_marker_repr_eq_and_hash() -> None:
    marker = Regex(r"[0-9]+")
    assert repr(marker) == "Regex('[0-9]+')"
    assert marker == Regex(r"[0-9]+")
    assert marker != Regex(r"[a-z]+")
    assert marker != "not a marker"
    assert hash(marker) == hash(Regex(r"[0-9]+"))


def test_a_regex_marker_holds_its_pattern_alone() -> None:
    """A marker's fields are its identity, so it holds no text beside its pattern.

    A text beside the pattern, as one a failure would name, fails either way it is
    read. Held in the identity, one pattern under two texts is two constraints of
    one set, which a refinement's deduplication keeps apart; left out of it,
    deduplication keeps one of them, and a failure names whichever text the build
    met first. So two validators that compare equal word a failure alike.
    """
    assert Regex.__slots__ == ("pattern",)
    once = Validator(Annotated[str, Regex(r"[0-9]+")])
    twice = Validator(Annotated[str, Regex(r"[0-9]+"), Regex(r"[0-9]+")])
    assert once == twice
    with pytest.raises(ValidationError) as from_once:
        once.validate("x")
    with pytest.raises(ValidationError) as from_twice:
        twice.validate("x")
    assert from_once.value.errors == from_twice.value.errors


def test_a_regex_marker_compares_as_a_marker_and_defers_otherwise() -> None:
    """Equality with anything else is the other operand's to answer."""
    marker = Regex(r"[0-9]+")
    assert marker.__eq__("not a marker") is NotImplemented
    assert marker != 1


@pytest.mark.parametrize("pattern", [123, b"x", re.compile("x")], ids=type)
def test_a_regex_marker_takes_its_pattern_as_text(pattern: object) -> None:
    """A pattern that is not a `str` is refused where the marker is made.

    Kept, it would be refused only when a schema is built from it, a line
    away from where it is written, and a compiled pattern is metadata on its
    own.
    """
    with pytest.raises(TypeError, match="takes its pattern as a str"):
        Regex(pattern)  # ty: ignore[invalid-argument-type]


def test_a_regex_marker_pickles_and_copies_as_its_pattern() -> None:
    """A schema holding one can be sent where a validator cannot be.

    Unpickling restores a slot by `setattr`, which the marker refuses, so it
    neither pickled nor copied, and a schema carrying one could not take the
    road `Validator`'s pickle refusal names.
    """
    marker = Regex(r"[0-9]+")
    for restored in (
        pickle.loads(pickle.dumps(marker)),  # noqa: S301 - a round trip of our own bytes
        copy.copy(marker),
        copy.deepcopy(marker),
    ):
        assert restored == marker
        assert hash(restored) == hash(marker)
    schema = Annotated[str, marker]
    sent = pickle.loads(pickle.dumps(schema))  # noqa: S301 - a round trip of our own bytes
    assert Validator(sent) == Validator(schema)


def test_a_regex_marker_refuses_to_change() -> None:
    """The marker is hashable and a schema holds it, so its pattern is fixed.

    A rebound pattern is a hash that changes underneath a value already in use,
    and a marker written into an `Annotated` is exactly such a value.
    """
    marker = Regex(r"[0-9]+")
    before = hash(marker)

    with pytest.raises(AttributeError, match="immutable"):
        marker.pattern = r"[a-z]+"
    with pytest.raises(AttributeError, match="immutable"):
        marker.added = 1
    with pytest.raises(AttributeError, match="immutable"):
        del marker.pattern

    assert marker.pattern == r"[0-9]+"
    assert hash(marker) == before


#: Bounds below, at and past the counted automaton's states, where a length bound
#: lowered alone stops: `MaxLen(581)` counts 4067 states past the 4094 a chain holds
#: beside its two ends, at seven a code point.
BOUNDS = [24, 580, 581, 5120, 100_000]


@pytest.mark.parametrize("bound", BOUNDS)
def test_a_pattern_of_fixed_length_is_below_every_bound_it_keeps_to(bound: int) -> None:
    """Every string `[a-f0-9]{24}` matches has 24 characters, read off its automaton."""
    hex24 = Validator(Annotated[str, Regex("[a-f0-9]{24}")])
    assert hex24.relation_to(Validator(Annotated[str, at.MaxLen(bound)])) == "subset"
    assert hex24.relation_to(Validator(Annotated[str, at.MinLen(24)])) == "subset"
    assert hex24.relation_to(Validator(Annotated[str, at.MinLen(25)])) == "not_subset"


@pytest.mark.parametrize("bound", BOUNDS)
def test_a_pattern_of_unbounded_length_is_outside_every_bound(bound: int) -> None:
    """`.*-x` matches strings of every length past two, so a longer one refutes."""
    tail = Validator(Annotated[str, Regex(".*-x")])
    assert tail.relation_to(Validator(Annotated[str, at.MaxLen(bound)])) == "not_subset"
    assert "-" * bound + "-x" in tail


@pytest.mark.parametrize("bound", BOUNDS)
def test_a_meet_of_a_pattern_with_a_bound_it_keeps_to_is_the_pattern(
    bound: int,
) -> None:
    """The bound changes no string the pattern matches, so the meet is the pattern."""
    hex24 = Validator(Annotated[str, Regex("[a-f0-9]{24}")])
    searched = Validator(Annotated[str, Regex("(?s:.*)(?:^[a-f0-9]{24}$)(?s:.*)")])
    meet = intersection(hex24, Validator(Annotated[str, at.MaxLen(bound)]))
    assert (meet.relation_to(hex24), hex24.relation_to(meet)) == ("subset", "subset")
    assert meet.relation_to(searched) == "subset"


def _listing(words: list[str]) -> Validator:
    """Spell the `str`s whose text is one of `words`, as a pattern listing them."""
    return Validator(Annotated[str, Regex(f"^(?:{'|'.join(map(re.escape, words))})$")])


_LISTS = st.lists(
    st.text(alphabet="ab.|é", max_size=3), min_size=1, max_size=8, unique=True
)


@given(_LISTS, _LISTS)
def test_a_pattern_listing_words_is_related_as_the_set_of_them(
    ours: list[str], theirs: list[str]
) -> None:
    """One list is inside another where its words are, and a `Literal` in its list.

    The list is not inside the `Literal` of its words: a `str` subclass is in a
    pattern's language by its text, and equals no literal.
    """
    literal: Any = Literal
    narrow, wide = _listing(ours), _listing(theirs)
    is_inside = set(ours) <= set(theirs)
    assert narrow.relation_to(wide) == ("subset" if is_inside else "not_subset")
    constants = Validator(literal[tuple(ours)])
    assert constants.relation_to(narrow) == "subset"
    assert constants.relation_to(wide) == ("subset" if is_inside else "not_subset")
    assert narrow.relation_to(constants) == "not_subset"


@pytest.mark.parametrize("width", [3, 300, 3000])
def test_lists_of_any_width_are_related(width: int) -> None:
    """Past the widest table a list is read a word at a time, in a field too."""
    words = [f"{number * 2654435769:x}" for number in range(width)]
    some, every = _listing(words[1:]), _listing(words)
    assert some.relation_to(every) == "subset"
    assert every.relation_to(some) == "not_subset"
    assert Validator({"k": some, "n": int}).relation_to({"k": every, "n": int}) == (
        "subset"
    )
    assert Validator({"k": every, "n": int}).relation_to({"k": some, "n": int}) == (
        "not_subset"
    )


def test_a_word_a_list_gains_is_found_beside_what_no_table_reads() -> None:
    """The search for a value outside tries every word of a list, not one of them."""
    listed: Any = list
    beside = intersection(
        listed[Annotated[str, Regex(r"(?:\w{3,4})+")]],
        complement(listed[Annotated[str, Regex(r"(?:\w{3,5})+a")]]),
    )
    old = Validator({"k": _listing(["circle"]), "v": beside})
    new = Validator({"k": _listing(["circle", "abcdef"]), "v": beside})
    assert new.relation_to(old) == "not_subset"


def _narrowed(*constraints: object) -> Any:
    """Spell the `str`s under ``constraints``, a text among them read as a pattern."""
    each = (Regex(one) if isinstance(one, str) else one for one in constraints)
    return Annotated[(str, *each)]


@pytest.mark.parametrize(
    ("narrow", "wide"),
    [
        (_narrowed("[a-z]+"), _narrowed("[a-z]{1,3}")),
        (_narrowed("[a-z]+"), union(_narrowed("[a-m]+"), _narrowed("[n-z]+"))),
        (_narrowed("[a-z]+", at.MinLen(5)), _narrowed("[a-m]+|a[a-z]*")),
        (_narrowed("[a-z]+", at.MaxLen(5)), _narrowed("[a-y]+", at.MaxLen(9))),
        (_narrowed("[a-z]+", ".*[0-9a]b"), Literal["aab"]),
    ],
)
def test_a_text_is_found_of_every_pattern_at_once(narrow: Any, wide: Any) -> None:
    """Beside a part no table reads, the search finds a text of both sides' patterns.

    No text written for one pattern alone settles these: a letter of the one half is in
    the other, and a shortest text of the subject is in the supertype.
    """
    listed: Any = list
    beside = intersection(
        listed[_narrowed(r"(?:\w{3,4})+")],
        complement(listed[_narrowed(r"(?:\w{3,5})+a")]),
    )
    ours, theirs = (Validator({"k": each, "v": beside}) for each in (narrow, wide))
    assert ours.relation_to(theirs) == "not_subset"
    assert ours.relation_to(ours) == "subset"


def test_a_pattern_held_in_a_definition_alone_is_compiled_where_it_is_built() -> None:
    # A recursive body read whole is the definition its root names by
    # reference, so the pattern lies in the definition alone; the validator
    # compiles the patterns of every tree it holds, and refuses there the one
    # whose program passes the bound.
    with pytest.raises(ValueError, match="invalid regular expression"):
        recursive(lambda w: list[w] | Annotated[str, Regex(r"\w{1,1000}")])  # ty: ignore[invalid-type-form]
