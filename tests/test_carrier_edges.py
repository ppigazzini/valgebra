"""What the numeric carriers can spell, and what they decline at the edge.

A relation between two schemas is decided on the *sets* they denote, and the
integer component spells a set as intervals whose bounds take at most 1024 bits,
with a residue class per step. Python's integers are unbounded and the
carrier is not, so a bound the carrier cannot name is a bound the relation
declines -- which is deviation 11 of the theory ledger, and it is sound: a
decline is "not proven", never a wrong proof.

The edge of the carrier is where declining is easy to get wrong. A span with no
lower end means *every* integer, and a span beginning at the smallest `i64` means
every integer from there up -- two different sets that the carrier writes the
same way, because the integer one place below the first is not a value it can
hold. Reading the second as the first proves `int` below
`Annotated[int, Ge(-2**63)]`, and `-2**63 - 1` is an `int` that bound refuses.

So each row here is a bound *at* the carrier's end, the relation it must not
prove, and the value that settles it. The rows beside them are one step in, where
the carrier does spell the set and the relation is decided exactly: a decline
that spreads inward is a completeness loss, and a test that only forbids the
wrong answer would not see it.
"""

from __future__ import annotations

import math
import sys
from typing import Annotated

import annotated_types as at
import pytest

from valgebra import Validator, complement, intersection, union

# The ends of the integer carrier, and the values just outside them.
I64_MIN = -(2**63)
I64_MAX = 2**63 - 1
# The first integer no float equals, which is the float carrier's own edge.
FLOAT_EXACT_LIMIT = 2**53


# Each row: a name, a bound at the carrier's end, and a value the bound refuses
# that `int` admits. The witness is what makes the relation false rather than
# merely unproven, and the walk is the authority on it.
_AT_THE_EDGE: list[tuple[str, object, int]] = [
    ("Ge at the bottom", Annotated[int, at.Ge(I64_MIN)], I64_MIN - 1),
    ("Le at the top", Annotated[int, at.Le(I64_MAX)], I64_MAX + 1),
]


@pytest.mark.parametrize(
    ("name", "bounded", "outside"), _AT_THE_EDGE, ids=[row[0] for row in _AT_THE_EDGE]
)
def test_a_bound_at_the_carrier_s_end_proves_nothing_about_every_integer(
    name: str, bounded: object, outside: int
) -> None:
    """`int` is not below a bound that refuses an integer, and is not proved so."""
    # The witness first: the walk decides membership exactly, whatever the
    # carrier can spell.
    assert Validator(int).is_valid(outside) is True, name
    assert Validator(bounded).is_valid(outside) is False, name
    # So the inclusion is false, and a `subset` would be a proof against a value.
    assert Validator(int).relation_to(bounded) != "subset", name
    # The same relation asked as an emptiness: the difference holds the witness.
    difference = intersection(int, complement(Validator(bounded)))
    assert difference.is_valid(outside) is True, name
    assert difference.is_empty() is False, name


def test_a_bound_one_step_inside_the_carrier_is_decided_exactly() -> None:
    """The decline is at the end, and does not spread to the bounds beside it."""
    inside_low = Annotated[int, at.Ge(I64_MIN + 1)]
    inside_high = Annotated[int, at.Le(I64_MAX - 1)]
    # Refuted, and the witness is a value the carrier can hold.
    assert Validator(int).relation_to(inside_low) == "not_subset"
    assert Validator(int).relation_to(inside_high) == "not_subset"
    # And the order between two spellable bounds is still decided both ways.
    assert Validator(inside_low).relation_to(Annotated[int, at.Ge(I64_MIN + 2)]) == (
        "not_subset"
    )
    assert Validator(Annotated[int, at.Ge(I64_MIN + 2)]).relation_to(inside_low) == (
        "subset"
    )


def test_a_strict_bound_at_the_end_names_a_set_the_carrier_spells() -> None:
    """`Gt` at the bottom and `Lt` at the top move one step in by construction.

    The set they name begins one past the end, which the carrier holds, so these
    decide rather than decline -- and the row exists so that a repair to the two
    above does not take them with it.
    """
    assert Validator(int).relation_to(Annotated[int, at.Gt(I64_MIN)]) == "not_subset"
    assert Validator(int).relation_to(Annotated[int, at.Lt(I64_MAX)]) == "not_subset"


# BOUND: WIDE_BITS
def test_a_bound_past_the_carrier_declines() -> None:
    """Deviation 11 as the page states it, with the queries it names."""
    wide = Annotated[int, at.Ge(2**1025)]
    wider = Annotated[int, at.Ge(2**1025 + 1)]
    assert Validator(wide).relation_to(wider) == "undecided"
    # The schema still validates exactly: membership reads the Python integer.
    assert Validator(wide).is_valid(2**1025) is True
    assert Validator(wide).is_valid(2**1025 - 1) is False


def test_a_bound_past_64_bits_is_decided_by_a_value_between() -> None:
    """The 64-bit limits a JSON generator writes are bounds the carrier spells.

    `9223372036854776000` is `2**63` as JavaScript prints it, 192 past the
    largest `i64`, and `18446744073709551615` the largest unsigned one: a field
    widened from one to the other is a relation decided both ways.
    """
    signed = Annotated[int, at.Le(9223372036854776000)]
    unsigned = Annotated[int, at.Le(18446744073709551615)]
    assert Validator(signed).relation_to(unsigned) == "subset"
    assert Validator(unsigned).relation_to(signed) == "not_subset"
    assert Validator(signed).is_valid(9223372036854776001) is False
    assert Validator(unsigned).is_valid(9223372036854776001) is True
    wide = Annotated[int, at.Ge(2**70)]
    assert Validator(wide).relation_to(Annotated[int, at.Ge(2**70 + 1)]) == (
        "not_subset"
    )


# BOUND: WIDE_BITS
# THEORY: the-carriers-are-i64-and-f64
def test_a_bound_within_1024_bits_is_decided_by_a_value_between() -> None:
    """A bound past `i128` is held exactly, as wide as the number it is written with.

    `Ge(2**121)` against `Ge(2**121 + 1)` is refuted on `2**121`, an interval
    end past what an `i128` holds, and the subject the item's pair names,
    `[2**120, 2**120 + 1]`, is refuted below `[0, 10]`. A float bound is an
    integer past `2**53`: every integer up to the one `1e100` is is below
    `Le(1e100)`, and the next is not. A bound of 1024 bits is the last one held.
    """
    wide = Annotated[int, at.Ge(2**121)]
    assert (
        Validator(wide).relation_to(Annotated[int, at.Ge(2**121 + 1)]) == "not_subset"
    )
    assert (
        Validator(Annotated[int, at.Ge(2**120), at.Le(2**120 + 1)]).relation_to(
            Annotated[int, at.Ge(0), at.Le(10)]
        )
        == "not_subset"
    )
    edge = int(1e100)
    up_to = Annotated[int, at.Le(1e100)]
    assert (
        Validator(Annotated[int, at.Ge(edge), at.Le(edge)]).relation_to(up_to)
        == "subset"
    )
    after = Annotated[int, at.Ge(edge + 1), at.Le(edge + 1)]
    assert Validator(after).relation_to(up_to) == "not_subset"
    last = Annotated[int, at.Ge(2**1024 - 2)]
    assert (
        Validator(last).relation_to(Annotated[int, at.Ge(2**1024 - 1)]) == "not_subset"
    )


@pytest.mark.parametrize(
    "maximum",
    [2**64, 2**121, 1e100, sys.float_info.max],
    ids=["2**64", "2**121", "1e100", "max"],
)
def test_a_number_bounded_past_2_to_the_120_is_its_two_kinds(maximum: float) -> None:
    """A number spelled as its two kinds is the native one, at any bound a float writes.

    A JSON Schema compiler writes `{"type": "number", "minimum": 0, "maximum": M}`
    as a meet of the two kinds' bounds beside the kind guard. Its integers end at
    the integer `M` is, held exactly, so the meet is below the native union of
    the two bounded kinds and the native union below it; and a float below
    infinity is below a maximum at the largest float, as one at most the largest
    float is.
    """
    inf = math.inf
    written = intersection(
        Annotated[float, at.Ge(0)] | Annotated[int, at.Ge(0)],
        Annotated[float, at.Le(maximum)] | Annotated[int, at.Le(maximum)],
        int | Annotated[float, at.Ge(-inf)],
        complement(bool),
    )
    native = union(
        Annotated[float, at.Ge(0), at.Le(maximum)],
        intersection(Annotated[int, at.Ge(0), at.Le(maximum)], complement(bool)),
    )
    assert Validator(written).relation_to(native) == "subset"
    assert Validator(native).relation_to(written) == "subset"
    below = "subset" if maximum == sys.float_info.max else "not_subset"
    assert (
        Validator(Annotated[float, at.Ge(0), at.Lt(inf)]).relation_to(written) == below
    )


# THEORY: the-carriers-are-i64-and-f64
def test_a_bound_past_the_carrier_is_proved_by_the_order() -> None:
    """What the carrier bounds is the refutation, not the comparison.

    The row above declines, and reading it as "a bound past the carrier's end
    declines" claims a limit wider than the one there is. An *inclusion*
    between two bounds is a question about the bounds: every integer at or
    above one is at or above a smaller one because the first is the larger,
    and the oracle compares the two Python integers to say so. No interval is
    materialized, so their size is not the question.

    What wants the carrier is the **refutation**, which needs a value between
    them -- and naming one takes a representation that can spell it. That is
    the same narrowing the steps have, one operator over: divisibility decides
    the inclusion through `%` and declines the refutation through the period.

    A contradiction is decided the same way, because two bounds that cross
    cross wherever they are written.
    """
    wide = Annotated[int, at.Ge(2**1025)]
    wider = Annotated[int, at.Ge(2**1025 + 1)]
    # The proof runs in the direction the order gives, at any size.
    assert Validator(wider).relation_to(wide) == "subset"
    assert Validator(wide).relation_to(Annotated[int, at.Ge(2**1024)]) == "subset"
    assert (
        Validator(Annotated[int, at.Ge(I64_MAX + 1)]).relation_to(
            Annotated[int, at.Ge(I64_MAX)]
        )
        == "subset"
    )
    assert (
        Validator(Annotated[int, at.Le(2**70)]).relation_to(
            Annotated[int, at.Le(2**71)]
        )
        == "subset"
    )
    # And the refutation is what declines, in either direction it is asked,
    # where the value that gives it is an integer the search does not write: `0`
    # refutes `Ge(0)` below the wide bound, and every value past the carrier is one.
    assert Validator(Annotated[int, at.Ge(0)]).relation_to(wide) == "not_subset"
    assert (
        Validator(Annotated[int, at.Ge(2**1025 - 5)]).relation_to(wide) == "undecided"
    )
    assert Validator(wide).relation_to(wider) == "undecided"
    # A pair that cannot hold together holds nothing, however large the bounds.
    assert Validator(Annotated[int, at.Gt(2**1025), at.Lt(2**1025 + 1)]).is_empty()


def test_a_step_no_machine_word_holds_the_magnitude_of_is_not_zero_alone() -> None:
    """`MultipleOf(-2**63)` holds `-2**63` and `2**63`, not only `0`.

    The step's magnitude is `2**63`, one past the largest `i64`, so the carrier
    cannot hold its residues and the relation declines, as it does for every step
    past the period. Read as `{0}`, the refinement is proved below `Ge(0)` and
    empty beside `Gt(0)`, and both values refute the two.
    """
    step = Validator(Annotated[int, at.MultipleOf(-(2**63))])
    assert step.is_valid(-(2**63))
    assert step.is_valid(2**63)
    assert step.relation_to(Annotated[int, at.Ge(0)]) != "subset"
    assert not Validator(Annotated[int, at.MultipleOf(-(2**63)), at.Gt(0)]).is_empty()


def test_a_step_past_the_period_bound_declines() -> None:
    """What the period still bounds, and what the two steps settle without it.

    Divisibility between two steps is a question about the steps, so the
    *inclusion* is decided whatever their size: every multiple of 5,000 is a
    multiple of 2,500 because 2,500 divides 5,000, and no residue is
    materialized to say so.

    A **refutation** needs a value, and where the subject is narrowed by its
    step alone the steps name one too: `2500` is a multiple of 2,500 and of no
    5,000, so the larger pair is refuted at any size, as `MultipleOf(2)` is
    below `MultipleOf(4)`. Where the subject's other constraints take part, the
    value has to satisfy them as well: the period bounds the residues that name
    it, and past it the search builds the least number every step divides. What
    stays undecided is the inclusion of a *meet* of two steps in the period they
    share.
    """
    assert (
        Validator(Annotated[int, at.MultipleOf(5000)]).relation_to(
            Annotated[int, at.MultipleOf(2500)]
        )
        == "subset"
    )
    assert (
        Validator(Annotated[int, at.MultipleOf(2)]).relation_to(
            Annotated[int, at.MultipleOf(4)]
        )
        == "not_subset"
    )
    assert (
        Validator(Annotated[int, at.MultipleOf(2500)]).relation_to(
            Annotated[int, at.MultipleOf(5000)]
        )
        == "not_subset"
    )
    # Two steps whose least common multiple is past the bound are not rounded to
    # a period that is not theirs: 5,184 is the meet's least member, so the meet
    # is below `MultipleOf(5184)`, which no residue proves, and outside
    # `MultipleOf(10368)`, which 5,184 refutes once the search builds it.
    meet = intersection(
        Annotated[int, at.MultipleOf(64)], Annotated[int, at.MultipleOf(81)]
    )
    assert meet.relation_to(Annotated[int, at.MultipleOf(5184)]) == "undecided"
    assert meet.relation_to(Annotated[int, at.MultipleOf(10368)]) == "not_subset"
    # And a step inside the bound is decided, in the direction that holds.
    assert (
        Validator(Annotated[int, at.MultipleOf(4)]).relation_to(
            Annotated[int, at.MultipleOf(2)]
        )
        == "subset"
    )


def test_a_float_bound_written_as_an_integer_no_float_equals() -> None:
    """The float carrier's own edge, read against the bound's two neighbors."""
    subject = Annotated[float, at.Lt(FLOAT_EXACT_LIMIT + 1)]
    supertype = Annotated[float, at.Lt(FLOAT_EXACT_LIMIT)]
    witness = float(FLOAT_EXACT_LIMIT)
    assert Validator(subject).is_valid(witness) is True
    assert Validator(supertype).is_valid(witness) is False
    assert Validator(subject).relation_to(supertype) == "not_subset"


def test_no_float_lies_between_a_float_and_the_next() -> None:
    """An open float bound is the closed one at the neighboring float."""
    after_one = math.nextafter(1.0, math.inf)
    strict = Validator(Annotated[float, at.Gt(1.0)])
    assert strict.is_equivalent(Annotated[float, at.Ge(after_one)])
    assert Validator(Annotated[float, at.Gt(1.0), at.Lt(after_one)]).is_empty()
    # At 2**53 the float after an integer bound is two past it, so the
    # integer between them is no float at all.
    at_limit = Validator(Annotated[float, at.Gt(float(FLOAT_EXACT_LIMIT))])
    assert at_limit.is_equivalent(Annotated[float, at.Gt(FLOAT_EXACT_LIMIT + 1)])


def test_a_bool_base_is_decided_against_a_bound_it_meets() -> None:
    """A `bool` is an `int` of two values, and a spellable bound decides it."""
    assert Validator(bool).relation_to(Annotated[int, at.Ge(0)]) == "subset"
    assert Validator(bool).relation_to(Annotated[int, at.Ge(1)]) == "not_subset"
