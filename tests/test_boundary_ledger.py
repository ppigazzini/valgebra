"""Every entry of the published boundary is an entry a test drives.

`docs/explanation/decidability.md` is the page a caller reads to learn what the
relations decide. It is three lists -- decided exactly, sound but conservative,
undecidable at runtime -- and but for this file nothing reads it: the
completeness ledger enumerates relations without citing a bullet, the relation
ledger and the completeness probe quote the page in prose inside their reasons,
and the page itself is written by hand against a procedure that moves.

Both halves of that are failures, and they are different. A bullet on the
decided list that the procedure stopped deciding is a **published promise the
tree breaks**. A bullet on the conservative list that the procedure started
deciding is a page telling a caller to expect less than it gets, which is the
gentler one and is how the list grows stale until nobody trusts it. A relation
that is on neither list is the third: neither promised nor declined, so a
caller has no way to read an `undecided` as kept or broken.

So the universe is the **page**, read bullet by bullet, and each bullet carries
a query this file drives:

* a decided bullet answers `"subset"`, `"not_subset"` or `True` from
  `is_empty()` -- an answer the procedure commits to;
* a conservative bullet answers `"undecided"`, which is the decline the page
  promises, and the row says which value would decide it if one could;
* an undecidable bullet is refused when the validator is built, or is read as
  an opaque atom, which the row states.

A decided bullet promising its answer however the question is spelled carries
each spelling it names, and each is driven: an example is one spelling, and a
page whose example passes while another spelling of the same set declines is a
promise kept for the example alone.

Both directions: a bullet with no row fails, and a row naming no bullet fails.
A conservative row that begins deciding fails too, which is what makes closing
a gap a change to the page rather than a quiet improvement.

LEDGER: every entry of the published decidability boundary is driven by a test

PRODUCT: every entry of the published decidability boundary
"""

from __future__ import annotations

import enum
import itertools
import re
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from types import GenericAlias
from typing import (
    Annotated,
    Any,
    Final,
    Literal,
    TypeVar,
)

import annotated_types as at
import pytest

from _reason import is_a_reason
from _tree import ROOT
from valgebra import (
    Regex,
    Validator,
    anything,
    complement,
    intersection,
    nothing,
    recursive,
    union,
)

PAGE = ROOT / "docs" / "explanation" / "decidability.md"

#: The three lists, by the heading each sits under.
DECIDED = "Decided exactly"
CONSERVATIVE = "Sound but conservative"
UNDECIDABLE = "Undecidable at runtime"
_SECTIONS = (DECIDED, CONSERVATIVE, UNDECIDABLE)

#: A bullet's lead-in, which is how the page names an entry. A title may wrap
#: onto the next line, so the scan reads across a line break and the title is
#: read with its whitespace folded: a title that wraps is an entry too.
_BULLET = re.compile(r"^- \*\*(.+?)\*\*", re.MULTILINE | re.DOTALL)


@dataclass(frozen=True)
class Decides:
    """A pair the page promises an answer for, and the answer.

    `answer` is what `relation_to` reports, or `"empty"` for a bullet the page
    states as an emptiness rather than an inclusion.

    `spellings` are the pairs a bullet names as its question written another
    way -- a bound conjunction "however the meet is spelled", a difference as
    one complemented union or as a meet of complements. A bullet promising an
    answer whatever the spelling is a promise about each of them, and the
    example it gives is one; each is driven, and answers as the row does.
    """

    left: Any
    right: Any
    answer: str
    spellings: tuple[tuple[Any, Any], ...] = ()


@dataclass(frozen=True)
class Declines:
    """A pair the page promises no answer for, with what would decide it.

    `would_decide` is the route the page names -- the representation that would
    have to reach it -- and it is prose, because a decline is a statement about
    what has not been built. What is driven is the `"undecided"`.

    `beside` is the other half of such an entry. A conservative entry usually
    says which neighboring question *is* decided: the direction the carrier
    proves, the inclusion two steps settle between them, the length a word's
    automaton counts. That sentence is a promise of the same page, and driving
    only the decline leaves it stated and unheld -- so the entry carries the
    pair and the answer the page gives it, and both run.
    """

    left: Any
    right: Any
    would_decide: str
    beside: tuple[Any, Any, str] | None = None


@dataclass(frozen=True)
class Refuses:
    """A form the page says is rejected rather than decided."""

    build: Any
    says: str


@dataclass(frozen=True)
class Opaque:
    """A form the page says is read as an atom rather than taken apart.

    Driven by a value: the schema builds, and it admits what the atom admits
    rather than what the form it is written as would suggest.
    """

    spec: Any
    member: Any
    outsider: Any


Row = Decides | Declines | Refuses | Opaque

_T = TypeVar("_T")


class _Plain:
    """A class of no builtin's kind."""


class _Color(enum.Enum):
    """An enumeration whose members compare by identity, which is the default."""

    RED = 1
    GREEN = 2


_JSON = recursive(lambda j: union(None, bool, int, float, str, [j], {str: j}))
_CHAIN = recursive(lambda t: union(None, {"next": t}))
_NODE = recursive(lambda t: {"v": int, "k?": [t]})
_NODES = GenericAlias(list, (_NODE,))
_SOME_NODES = Validator(Annotated[_NODES, at.MinLen(1)])  # ty: ignore[invalid-type-form]
_EVEN = Annotated[int, at.Predicate(lambda value: value % 2 == 0)]
_LISTS = recursive(lambda t: union(None, [t]))


def _chain_list(least: int, most: int) -> Validator[Any]:
    """Build the lists of `least` to `most` chains."""
    return intersection([_CHAIN], Annotated[list[Any], at.Len(least, most)])


def _chains(start: int, step: int) -> Validator:
    """Return the chains of `start` links, or of any number of `step` more."""

    def links(count: int, end: object) -> object:
        for _ in range(count):
            end = {"next": end}
        return end

    return recursive(lambda t: union(links(start, None), links(step, t)))


#: Every bullet the page carries, with the query that drives it.
#:
#: The key is the bullet's lead-in, verbatim: a bullet reworded is a bullet
#: whose row has to be re-read, which is the point rather than a cost.
ROWS: dict[str, Row] = {
    # -- decided exactly -----------------------------------------------------
    "A subject of finitely many constants.": Decides(
        intersection(
            list[intersection(list[Literal["1"]], Annotated[list[Any], at.Len(1, 1)])],  # ty: ignore[invalid-type-form]
            Annotated[list[Any], at.Len(1, 1)],
        ),
        list[list[int]],
        "not_subset",
    ),
    "A value found outside the other schema.": Decides(
        # `{"_0": 0}`: the subject takes every key but "a", and the `str` clause
        # refuses an integer.
        {complement(Literal["a"]): int},
        {str: str, complement(str): int},
        "not_subset",
    ),
    "A pair beside a set of another kind.": Decides(
        # A dict keyed by a pattern of too many states holds no "code", and is in no
        # set of integers.
        GenericAlias(dict, (Annotated[str, Regex(".*e.{16}")], int)),
        union(Literal[0, 1, 2], complement({"code": object, str: object})),
        "subset",
    ),
    "A value of no kind the other schema's containers have.": Decides(
        _Plain,
        GenericAlias(tuple, (int, _SOME_NODES)),
        "not_subset",
        spellings=(
            (_Plain, GenericAlias(list, (_EVEN,))),
            (_Plain, union(_NODES, GenericAlias(list, (_EVEN,)))),
        ),
    ),
    "A difference.": Decides(
        intersection(
            GenericAlias(list, (_Plain,)), complement(GenericAlias(list, (_EVEN,)))
        ),
        nothing,
        "not_subset",
        spellings=((GenericAlias(list, (_Plain,)), GenericAlias(list, (_EVEN,))),),
    ),
    "The scalar Boolean algebra.": Decides(
        intersection(int, complement(int)), nothing, "subset"
    ),
    "Complement and disjointness across kinds.": Decides(
        intersection(list[int], set[int]), nothing, "subset"
    ),
    "A bare container class and its parameterized form.": Decides(
        list, list[object], "subset"
    ),
    "Class and literal inclusion.": Decides(_Color.RED, _Color, "subset"),
    "A meet holding a literal.": Decides(
        intersection(Literal["paid"], complement(intersection(Literal["paid"], _JSON))),
        nothing,
        "subset",
    ),
    "Literals against other kinds.": Decides(Literal["a"], complement(int), "subset"),
    "An enumeration against the union of its members": Decides(
        _Color, Literal[_Color.RED, _Color.GREEN], "subset"
    ),
    "A class against `bool`.": Decides(
        intersection(_Color, bool),
        nothing,
        "subset",
    ),
    "Zero under a step.": Decides(
        Annotated[int, at.MultipleOf(Fraction(-11, 3))],
        str,
        "not_subset",
    ),
    "Divisibility between two moduli": Decides(
        Annotated[int, at.MultipleOf(5000)],
        Annotated[int, at.MultipleOf(2500)],
        "subset",
    ),
    "Bounds and steps of a number, together and both ways.": Decides(
        Annotated[int, at.MultipleOf(5000), at.Ge(-1)],
        Annotated[int, at.Ge(0)],
        "subset",
    ),
    "Refinements.": Decides(
        Annotated[int, at.Ge(1)],
        Annotated[int, at.Ge(0)],
        "subset",
        # "That holds however the meet is spelled": an interval skipping every
        # integer, on one refinement and across an intersection.
        spellings=(
            (Annotated[int, at.Gt(0), at.Lt(1)], nothing),
            (intersection(Annotated[int, at.Gt(0)], Annotated[int, at.Lt(1)]), nothing),
            # "A bound written over every value and met with a base is that
            # bound over the base", a length and an order bound.
            (intersection(int, Annotated[object, at.Ge(1)]), Annotated[int, at.Ge(0)]),
            (
                intersection(str, Annotated[object, at.MinLen(5)]),
                Annotated[str, at.MinLen(2)],
            ),
        ),
    ),
    "Sequences.": Decides(
        tuple[int | str, int], union(tuple[int, int], tuple[str, int]), "subset"
    ),
    "Sets and frozensets.": Decides(set[bool], set[int], "subset"),
    "Records and mappings.": Decides({"x": int}, {str: int}, "subset"),
    "A difference written as one complemented union.": Decides(
        intersection(
            {"a": union(int, str), "b": union(int, str)},
            complement(
                union(
                    {"a": int, "b": int},
                    {"a": int, "b": str},
                    {"a": str, "b": int},
                    {"a": str, "b": str},
                )
            ),
        ),
        nothing,
        "subset",
        # The difference written as a meet of complements: "both are decided".
        spellings=(
            (
                intersection(
                    {"a": union(int, str), "b": union(int, str)},
                    complement({"a": int, "b": int}),
                    complement({"a": int, "b": str}),
                    complement({"a": str, "b": int}),
                    complement({"a": str, "b": str}),
                ),
                nothing,
            ),
        ),
    ),
    "A complemented union or meet, as the subject.": Decides(
        complement(union(str, complement(list[list[int]]))),
        list[list[int]],
        "subset",
    ),
    "A length bound over a base that takes any length.": Decides(
        Annotated[str, at.MinLen(1)], complement(Literal[""]), "subset"
    ),
    "A meet of refinements of one base.": Decides(
        intersection(
            Annotated[dict, at.MaxLen(2)], Annotated[dict, at.MinLen(2), at.MaxLen(3)]
        ),
        nothing,
        "not_subset",
    ),
    "A container cut by its length.": Decides(
        _chain_list(1, 3),
        union(_chain_list(1, 1), _chain_list(2, 3)),
        "subset",
        # A set of one member is that member, and a list of two its two items.
        spellings=(
            (
                Annotated[set[Literal[1, 2]], at.Len(1, 1)],
                union(set[Literal[1]], set[Literal[2]]),
            ),
            (_chain_list(2, 2), [_CHAIN, _CHAIN]),
        ),
    ),
    "A Boolean term of length bounds over one base.": Decides(
        Annotated[str, at.MaxLen(1000)],
        union(Annotated[str, at.MaxLen(64)], Annotated[str, at.MinLen(65)]),
        "subset",
        # The meet with the supertype's complement: "empty exactly where".
        spellings=(
            (
                intersection(
                    Annotated[str, at.MaxLen(1000)],
                    complement(
                        union(
                            Annotated[str, at.MaxLen(64)],
                            Annotated[str, at.MinLen(65)],
                        )
                    ),
                ),
                nothing,
            ),
        ),
    ),
    "Two schemas that share no value.": Decides(
        list[int], tuple[int, int], "not_subset"
    ),
    "A kind the supertype holds none of.": Decides(anything, _JSON, "not_subset"),
    "A pair asked another way.": Decides(anything, complement([_JSON]), "not_subset"),
    "A subject outside a base.": Decides(Annotated[int, at.Ge(0)], str, "not_subset"),
    "A set split by another, as the supertype.": Decides(
        _JSON,
        union(intersection(_JSON, complement(bool)), intersection(_JSON, bool)),
        "subset",
    ),
    "Inclusion in a complement.": Decides(int, complement(str), "subset"),
    "Recursion.": Decides(_JSON, union(bytes, _JSON), "subset"),
    "A meet with a recursive reference.": Decides(
        intersection(_CHAIN, {"next": int}), None, "empty"
    ),
    "A meet of a few unions.": Decides(
        intersection(
            {str: _JSON},
            union(complement({str: _JSON}), {"tag": Literal["t0"], str: _JSON}),
            union(complement({str: _JSON}), {"tag": Literal["t1"], str: _JSON}),
        ),
        None,
        "empty",
    ),
    "A meet holding a union, asked as its clauses.": Decides(
        intersection(union(_LISTS, str), union(_LISTS, bytes)), _LISTS, "subset"
    ),
    "The complement laws, where the constructors reach them.": Decides(
        union(int, complement(int)), anything, "subset"
    ),
    # -- sound but conservative ----------------------------------------------
    "A clause keyed by part of a kind.": Declines(
        # Two clauses take the key "b" and hold its two kinds of value between them.
        Validator({Literal["b"]: int | str}),
        {complement(Literal["a"]): int, str: str},
        "a part of the key partition for a key-type holding part of a kind",
        # The entry's own contrast: a complement of a whole kind is the other
        # parts, and the same two clauses over `str` decide.
        beside=(dict, {str: anything, complement(str): anything}, "subset"),
    ),
    "A clause keyed by a float literal.": Declines(
        # Two clauses take the key `2.0`, as two take "b" above.
        dict[Literal[2.0], int | str],  # ty: ignore[invalid-type-form]
        {Literal[2.0]: str, float: int},  # ty: ignore[invalid-type-form]
        "a label of the key partition for a float value",
        # The entry's own contrast: a literal key of another kind lands in its
        # part, and the relation is decided.
        beside=(dict[Literal[1], int], dict[int, int], "subset"),
    ),
    "Recursion, past one unfolding.": Declines(
        # A chain is of some length modulo forty-eight, and of none by its body.
        _CHAIN,
        union(*(_chains(start, 48) for start in range(48))),
        "the steps a union of chains by their length takes at each link",
        # What one unfolding does reach: the kinds a fixpoint admits. A value of
        # another kind shares nothing with it, so it is below its complement.
        beside=(bytes, complement(_CHAIN), "subset"),
    ),
    "A length bound over a set or a dict, in the sets.": Declines(
        Annotated[set[Literal[1, 2, 3]], at.Len(2, 2)],
        union(set[Literal[1, 2]], set[Literal[1, 3]], set[Literal[2, 3]]),
        "a length in the powerset lattice, which holds members rather than a count",
        # A length the supertype's bounds leave out is what the rules read of
        # a set, on a value of that length its element holds apart.
        beside=(
            Annotated[set[int], at.MinLen(1)],
            Annotated[set[int], at.MinLen(2)],
            "not_subset",
        ),
    ),
    "A set that needs two members Python's `==` makes one.": Declines(
        set[Literal[1, True]],
        union(set[Literal[1]], set[Literal[True]]),
        "a reading of which members `==` joins beyond the numbers each escape "
        "offers when it offers only a few",
        # Two members `==` keeps apart refute as before.
        beside=(set[int | str], union(set[int], set[str]), "not_subset"),
    ),
    "An integer bound past 1024 bits.": Declines(
        Annotated[int, at.Ge(2**1025)],
        Annotated[int, at.Ge(2**1025 + 1)],
        "a carrier wider than the 1024 bits an integer bound is held at",
        # The direction the carrier proves: an inclusion between two bounds is
        # settled by comparing the bounds, so the size of either is beside the
        # point and only the refutation wants an interval.
        beside=(
            Annotated[int, at.Ge(2**1025 + 1)],
            Annotated[int, at.Ge(2**1025)],
            "subset",
        ),
    ),
    "A length past the one every interpreter builds.": Declines(
        list[int],
        Annotated[list[int], at.MaxLen(sys.maxsize // 8)],
        "each kind's own longest on the interpreter that runs, which a schema "
        "does not name",
        # Up to the length every kind reaches, the witness stands.
        beside=(
            list[int],
            Annotated[list[int], at.MaxLen(sys.maxsize // 128 - 1)],
            "not_subset",
        ),
    ),
    "Two moduli `%` reads in different kinds of number.": Declines(
        Annotated[Decimal, at.MultipleOf(4)],
        Annotated[Decimal, at.MultipleOf(2)],
        "a remainder read as the value's own kind of number, which for a "
        "`Decimal` is a quotient bounded by the context's precision",
        # The pair the page decides beside it: two `int` steps over `int`.
        beside=(
            Annotated[int, at.MultipleOf(10**30)],
            Annotated[int, at.MultipleOf(10**10)],
            "subset",
        ),
    ),
    "A fractional step over floats, in a union or a complement.": Declines(
        Annotated[float, at.MultipleOf(0.5)],
        union(
            Annotated[float, at.MultipleOf(0.5), at.Ge(0)],
            Annotated[float, at.MultipleOf(0.5), at.Lt(0)],
        ),
        "a float component reading a grid finer than the whole floats, which "
        "`0.1` puts past any table: it is an odd number times 2**-55",
        # The pair the page decides beside it: the split of a whole step.
        beside=(
            Annotated[float, at.MultipleOf(1)],
            union(
                Annotated[float, at.MultipleOf(1), at.Ge(0)],
                Annotated[float, at.MultipleOf(1), at.Lt(0)],
            ),
            "subset",
        ),
    ),
    "A word boundary inside a pattern.": Declines(
        Annotated[str, Regex(r"a\bb")],
        nothing,
        "an automaton reading the characters on both sides of a position, a "
        "lookaround the builder has no table for",
        # The pair the page decides beside it: the boundaries at the two ends.
        beside=(
            Annotated[str, Regex(r"\bab\b")],
            Annotated[str, Regex("ab")],
            "subset",
        ),
    ),
    "A pattern too large to build.": Declines(
        Annotated[str, Regex(r"(?:\w{3,4})+")],
        Annotated[str, Regex(r"(?:\w{3,5})+")],
        "an automaton past the size one is built to, or a counted class read "
        "without unrolling its counts into states",
        # The pair the page decides beside it: a subject of two texts, each put
        # to the validator's own matcher.
        beside=(
            Annotated[str, Regex("abc|abcd")],
            Annotated[str, Regex(r"(?:\w{3,4})+")],
            "subset",
        ),
    ),
    "A step past the period, in a union or a complement.": Declines(
        Annotated[int, at.MultipleOf(5000)],
        union(
            Annotated[int, at.MultipleOf(5000), at.Ge(0)],
            Annotated[int, at.MultipleOf(5000), at.Lt(0)],
        ),
        "a residue representation whose period is the step's, rather than one "
        "materialized up to a recorded bound",
        # The split the residues do reach, which the entry contrasts it with.
        beside=(
            Annotated[int, at.MultipleOf(50)],
            union(
                Annotated[int, at.MultipleOf(50), at.Ge(0)],
                Annotated[int, at.MultipleOf(50), at.Lt(0)],
            ),
            "subset",
        ),
    ),
    "A schema too large to build.": Declines(
        {f"f{i}": union(int, str) for i in range(7)},
        # Each corner holds a constant of its own at two fields, so no two join.
        union(
            *[
                {
                    f"f{i}": union(kind, Literal[bytes([at])]) if i < 2 else kind  # ty: ignore[invalid-type-form]
                    for i, kind in enumerate(choice)
                }
                for at, choice in enumerate(itertools.product((int, str), repeat=7))
            ]
        ),
        "a larger allowance, which bounds the cost of asking and not the schema",
    ),
    "A predicate.": Declines(
        int,
        Annotated[int, at.Predicate(lambda value: value > 0)],
        "deciding whether a Python callable holds of every value, which is undecidable",
    ),
    # -- undecidable at runtime ----------------------------------------------
    "Erased generics and type variables.": Refuses(lambda: Validator(_T), "TypeVar"),
    "Abstract-collection generics.": Refuses(
        lambda: Validator(Sequence[int]), "Sequence"
    ),
    "Callable signatures.": Opaque(Callable[[int], str], str, 1),
    "Predicates.": Opaque(Annotated[int, at.Predicate(lambda value: value > 0)], 1, 0),
    "Typing qualifiers.": Refuses(lambda: Validator(Final[int]), "Final"),
}


def _bullets() -> dict[str, str]:
    """Every bullet the page carries, with the list it is on."""
    text = PAGE.read_text(encoding="utf-8")
    found: dict[str, str] = {}
    for index, name in enumerate(_SECTIONS):
        start = text.index(f"## {name}")
        after = [
            text.index(f"## {other}")
            for other in (*_SECTIONS[index + 1 :], "The contract")
            if text.find(f"## {other}") > start
        ]
        body = text[start : min(after)] if after else text[start:]
        for title in _BULLET.findall(body):
            found[" ".join(title.split())] = name
    # The scan is the detector: a page this read nothing from would pass both
    # directions having checked nothing at all.
    assert len(found) >= 25, sorted(found)
    return found


def test_the_universe_is_the_page_in_both_directions() -> None:
    """A bullet added to the page arrives here without a row, and fails."""
    bullets = _bullets()
    missing = sorted(set(bullets) - set(ROWS))
    assert not missing, (
        f"entries of the published boundary with no row: {missing}. Give each "
        "one the query that drives it: an answer for a decided entry, an "
        "`undecided` for a conservative one, a refusal or an atom for an "
        "undecidable one."
    )
    stale = sorted(set(ROWS) - set(bullets))
    assert not stale, f"rows naming no entry of the page: {stale}"


def test_every_row_is_the_kind_its_list_calls_for() -> None:
    """A decided entry carries an answer and a conservative one a decline.

    The lists are the claim, so the *kind* of each row is held to the list its
    bullet sits on. A `Declines` under "decided exactly" would drive an
    `undecided` and report the page kept, which is the shape that lets a
    promise rot without failing.
    """
    expected: dict[str, tuple[type, ...]] = {
        DECIDED: (Decides,),
        CONSERVATIVE: (Declines,),
        UNDECIDABLE: (Refuses, Opaque),
    }
    wrong = [
        f"{title!r} is on {section!r} and carries {type(ROWS[title]).__name__}"
        for title, section in _bullets().items()
        if not isinstance(ROWS[title], expected[section])
    ]
    assert not wrong, "\n".join(wrong)


@pytest.mark.parametrize("title", sorted(ROWS))
def test_every_entry_of_the_boundary_answers_as_the_page_says(title: str) -> None:
    """The row, driven."""
    row = ROWS[title]
    if isinstance(row, Decides):
        left = Validator(row.left)
        if row.answer == "empty":
            assert left.is_empty(), f"{title}: the page promises an empty set"
            return
        assert left.relation_to(row.right) == row.answer, (
            f"{title}: the page puts this on the decided list"
        )
        for spelled, against in row.spellings:
            answer = Validator(spelled).relation_to(against)
            assert answer == row.answer, (
                f"{title}: the page decides this question however it is spelled, "
                f"and {spelled!r} answers {answer!r}"
            )
        return
    if isinstance(row, Declines):
        answer = Validator(row.left).relation_to(row.right)
        assert answer == "undecided", (
            f"{title}: the page puts this on the conservative list and the "
            f"procedure answers {answer!r}. Deciding it is a change to the "
            "page, not a quiet improvement."
        )
        assert is_a_reason(row.would_decide), title
        if row.beside is not None:
            left, right, decided = row.beside
            beside = Validator(left).relation_to(right)
            assert beside == decided, (
                f"{title}: the page says the neighboring relation is "
                f"{decided!r} and the procedure answers {beside!r}. A "
                "conservative entry naming a decided question is held to both."
            )
        return
    if isinstance(row, Refuses):
        with pytest.raises((NotImplementedError, TypeError, ValueError)) as caught:
            row.build()
        assert row.says in str(caught.value), (
            f"{title}: the refusal does not name what it is about"
        )
        return
    compiled = Validator(row.spec)
    assert compiled.is_valid(row.member), f"{title}: the atom refuses its own value"
    assert not compiled.is_valid(row.outsider), (
        f"{title}: the atom admits a value of another kind"
    )


# --- The trust base, held to the tests that show what breaking it costs ------
#
# `docs/explanation/soundness.md` ends with what the soundness argument *assumes*, and
# an assumption is the one kind of claim a passing suite says nothing about: it
# holds wherever the suite looks, because the suite looks at values that satisfy
# it. What a reader needs is the other half -- a value that violates it and what
# the library then answers.
#
# So each assumption names a test through a `# TRUST:` marker carrying the
# sentence verbatim. The strict expected failure is the model: it drives an
# `int` subclass whose comparisons lie, pins the wrong answer that follows, and
# fails the day the answer changes.
#
# The universe is the page's list, which means the *whole* of it. A scan keyed
# on the bolded lead-in reads a bullet written without one as no assumption at
# all, so the formatting decides what is held rather than the page -- and a
# sentence the argument rests on drops out of the ledger by being typed
# differently. Both halves are checked here: every top-level bullet leads with
# the sentence it assumes, and the count of lead-ins is the count of bullets.

SOUNDNESS = ROOT / "docs" / "explanation" / "soundness.md"

#: An assumption, which the page writes as a bolded lead-in under its last
#: heading. The sub-points inside one are qualifications of it rather than
#: assumptions of their own, so the scan takes the top level alone.
_ASSUMPTION = re.compile(r"^- \*\*(.+?)\*\*", re.MULTILINE)

#: A top-level bullet of the same list, whatever it leads with. Beside
#: `_ASSUMPTION`, which reads the ones written to be found: this reads the list
#: itself, so the two counts can be held equal.
_TOP_LEVEL = re.compile(r"^- (.+)$", re.MULTILINE)

#: The marker a test carries to name the assumption it shows the cost of.
_TRUST = re.compile(r"^#\s*TRUST:\s*(.+)$", re.MULTILINE)


def _trust_base() -> str:
    """Give the page's list of what the soundness argument takes on trust."""
    text = SOUNDNESS.read_text(encoding="utf-8")
    return text[text.index("## What this argument assumes") :]


def _trust_bullets() -> list[str]:
    """Every top-level bullet of the trust base, lead-in and all."""
    found = _TOP_LEVEL.findall(_trust_base())
    assert len(found) >= 6, found
    return found


def _assumed() -> set[str]:
    """Every assumption the soundness page's trust base states."""
    found = set(_ASSUMPTION.findall(_trust_base()))
    assert len(found) == len(_trust_bullets()), sorted(found)
    return found


def test_every_assumption_leads_with_the_sentence_it_assumes() -> None:
    """A bullet with no bolded lead-in is a claim outside this ledger.

    The scan above reads the trust base by its formatting, so a bullet typed
    without a lead-in is not a smaller assumption: it is one the marker check
    never asks about, and the count of assumptions becomes a count of how the
    page is written. The lead-in is also what a `# TRUST:` marker carries
    verbatim, so a bullet with none has nothing a test could name.
    """
    plain = [
        " ".join(bullet.split())[:90]
        for bullet in _trust_bullets()
        if not bullet.startswith("**")
    ]
    assert not plain, (
        "assumptions written without the bolded sentence they assume:\n"
        + "\n".join(f"  {bullet}" for bullet in plain)
        + "\n\nLead each bullet with `**<the sentence>**`, which is what a "
        "`# TRUST:` marker names."
    )


def _shown() -> set[str]:
    """Every assumption a test names."""
    found: set[str] = set()
    for path in sorted((ROOT / "tests").rglob("test_*.py")):
        found.update(
            line.strip() for line in _TRUST.findall(path.read_text(encoding="utf-8"))
        )
    return found


def test_every_assumption_names_a_test_that_shows_its_cost() -> None:
    """An assumption with no test is a sentence the suite cannot be wrong about."""
    unshown = sorted(_assumed() - _shown())
    assert not unshown, (
        f"assumptions of the soundness argument no test names: {unshown}. Put "
        "`# TRUST: <the sentence>` above the test that drives a value "
        "violating it, and shows what the library answers."
    )


def test_every_trust_marker_names_an_assumption_the_page_states() -> None:
    """The other direction: a marker left behind by a rewritten sentence."""
    unknown = sorted(_shown() - _assumed())
    assert not unknown, (
        f"markers naming no assumption of the trust base: {unknown}. The "
        "sentence is carried verbatim, so a rewrite is read again rather than "
        "passing on the old wording."
    )
