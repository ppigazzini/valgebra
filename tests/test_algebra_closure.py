"""Closure relations of the schema algebra.

Every assertion is true set-theoretically, and every one is a relation the
procedure decides or a fold the constructors perform. A true relation the
procedure declines belongs on the completeness ledger
(``tests/test_completeness_ledger.py``), where it is a strict expected failure
that fails the day it becomes decided; this file holds what does not need one.
"""

import enum
from collections.abc import Callable
from typing import Annotated, Any, Literal

import annotated_types as at
import pytest

from valgebra import Validator, anything, complement, intersection, nothing, union


def test_a_literal_is_disjoint_from_another_kind() -> None:
    assert Validator(Literal["a"]).is_subtype_of(complement(int))


def test_two_distinct_literals_share_no_value() -> None:
    assert intersection(Literal["a"], Literal["b"]).is_empty()


# --- A literal is a typed singleton, so its kind places it --------------------


def test_a_literal_int_is_disjoint_from_a_literal_bool() -> None:
    # `Literal[1]` requires `type(x) is int`, `Literal[True]` requires `bool`,
    # so they share no value even though `1 == True` in Python.
    assert intersection(Literal[1], Literal[True]).is_empty()


# THEORY: the-kind-partition-overlaps-at-bool
def test_a_boolean_is_an_integer_and_no_other_kind_is() -> None:
    # The one pair of kinds that share values: every boolean is an integer, so
    # the meet is the booleans, and with the integers taken away nothing is left.
    assert intersection(bool, int).is_equivalent(bool)
    assert intersection(bool, complement(int)).is_empty()
    assert intersection(int, complement(bool)).is_valid(2)
    for other in (None, float, str, bytes):
        assert intersection(bool, other).is_empty()


def test_an_enum_literal_meet_is_decided_by_how_the_members_compare() -> None:
    # An enumeration's members compare by identity unless the class says
    # otherwise, and two distinct objects are then two values -- so the meet is
    # empty. An `IntEnum` says otherwise: its members equal the integers they
    # carry, and two of them may share a value with one, so the rule declines.
    class Color(enum.Enum):
        RED = 1
        BLUE = 2

    class Level(enum.IntEnum):
        LOW = 1
        HIGH = 2

    assert intersection(Literal[Color.RED], Literal[Color.BLUE]).is_empty()
    assert not intersection(Literal[Level.LOW], Literal[Level.HIGH]).is_empty()


def test_a_literal_is_still_a_member_of_its_own_kind() -> None:
    assert Validator(Literal["a"]).is_subtype_of(str)
    assert not Validator(Literal["a"]).is_subtype_of(int)


# --- Products decompose [FCB08, Lem. 6.5], and the shapes that must NOT ------


# THEORY: a-sequence-splits-across-a-union
def test_a_product_splits_across_union_branches() -> None:
    assert Validator(tuple[int | str, int]).is_subtype_of(
        union(tuple[int, int], tuple[str, int])
    )


def test_a_product_splits_on_its_second_component() -> None:
    assert Validator(tuple[int, int | str]).is_subtype_of(
        union(tuple[int, int], tuple[int, str])
    )


def test_a_list_product_splits_too() -> None:
    assert Validator([int | str, int]).is_subtype_of(union([int, int], [str, int]))


def test_a_product_does_not_split_across_both_components() -> None:
    # (int, bytes) is in the left and in neither branch on the right.
    assert not Validator(tuple[int | str, int | bytes]).is_subtype_of(
        union(tuple[int, int], tuple[str, bytes])
    )


#: A container of a part and of one beside it that every branch holds alike.
_HOLDING_A_PART: list[Any] = [
    pytest.param(lambda part: {"a": part, "b": str}, id="record"),
    pytest.param(lambda part: {"a": part, "b": str, str: object}, id="open-record"),
    pytest.param(lambda part: {"a": part, "b?": str}, id="optional-field-beside"),
    pytest.param(lambda part: tuple[part, str], id="tuple"),
]


# THEORY: a-sequence-splits-across-a-union, a-record-splits-across-a-union
@pytest.mark.parametrize("holding", _HOLDING_A_PART)
def test_a_container_is_the_branches_one_part_is_cut_into(
    holding: Callable[[object], object],
) -> None:
    # A thousand branches agree in every part but one, so they are one branch.
    constants = [Literal[f"kind-{at}"] for at in range(1000)]  # ty: ignore[invalid-type-form]
    whole = Validator(holding(union(*constants)))
    branches = [holding(constant) for constant in constants]
    assert whole.relation_to(union(*branches)) == "subset"
    assert whole.relation_to(union(*branches[:-1])) == "not_subset"


# THEORY: emptiness-and-the-relation-below-nothing-are-two-procedures
@pytest.mark.parametrize("holding", _HOLDING_A_PART)
def test_a_container_less_the_branches_one_range_is_cut_into_is_empty(
    holding: Callable[[object], object],
) -> None:
    cells = [Annotated[int, at.Ge(10 * i), at.Lt(10 * i + 10)] for i in range(400)]
    whole = holding(Annotated[int, at.Ge(0), at.Lt(4000)])
    left_out = [complement(holding(cell)) for cell in cells]
    assert intersection(whole, *left_out).is_empty()
    assert Validator(whole).relation_to(union(*map(holding, cells))) == "subset"
    # Without the last cell the integers from 3990 are left.
    left_over = intersection(whole, *left_out[:-1])
    assert not left_over.is_empty()
    assert left_over.relation_to(nothing) == "not_subset"
    assert left_over.relation_to(holding(cells[-1])) == "subset"


#: What a row is made of: a union, one holding a list, and one of refinements of `str`.
_PARTS: list[Any] = [
    pytest.param(int | str, id="union"),
    pytest.param(int | str | list[Any], id="union-holding-a-list"),
    pytest.param(union(int, Annotated[str, at.MinLen(1)]), id="refinement"),
]


def _lists(item: object) -> Any:
    return list[item]  # ty: ignore[invalid-type-form]


# THEORY: emptiness-and-the-relation-below-nothing-are-two-procedures
@pytest.mark.parametrize("part", _PARTS)
def test_a_container_less_one_of_its_kind_is_empty_where_it_lies_inside(
    part: object,
) -> None:
    # A row of `part` holds a text, spelled as what is outside a union of complements.
    no_text = union(_lists(complement(str)), complement(_lists(union(part, None))))
    row = intersection(_lists(part), complement(no_text))
    assert row.is_valid([1, "a"])
    assert not row.is_valid([1])
    holding_no_row = _lists(complement(row))
    for held, answer in ((int, "subset"), (part, "not_subset")):
        rows = _lists(_lists(held))
        less = intersection(rows, complement(holding_no_row))
        assert less.is_empty() is (answer == "subset")
        assert less.relation_to(nothing) == answer
        assert Validator(rows).relation_to(holding_no_row) == answer


def test_a_product_is_not_below_branches_that_miss_it() -> None:
    assert not Validator(tuple[int, int]).is_subtype_of(
        union(tuple[str, int], tuple[int, str])
    )


def test_arity_does_not_mix() -> None:
    assert not Validator(tuple[int, int]).is_subtype_of(
        union(tuple[int], tuple[int, int, int])
    )


# --- The record meet, and the shapes it must NOT empty -----------------------


def test_a_record_is_below_the_complement_of_a_disjoint_record() -> None:
    assert Validator({"a": int}).is_subtype_of(complement({"a": str}))


def test_a_required_field_with_an_empty_meet_empties_the_record() -> None:
    assert intersection({"a": int}, {"a": str}).is_empty()


def test_required_on_one_side_is_enough() -> None:
    assert intersection({"a": int}, {"a?": str}).is_empty()


def test_two_optional_fields_do_not_empty_the_record() -> None:
    # The empty dict is in both, so the meet is inhabited.
    assert not intersection({"a?": int}, {"a?": str}).is_empty()


def test_two_pure_maps_never_meet_empty() -> None:
    # A meet of two mappings always contains `{}` [Cas23, fn. 11].
    assert not intersection({str: int}, {str: str}).is_empty()


def test_a_compatible_meet_stays_inhabited() -> None:
    assert not intersection({"a": int}, {"a": bool}).is_empty()


def test_a_closed_record_admits_no_key_it_does_not_declare() -> None:
    # `{'a': int}` is closed, so no dict in it carries 'b'; `{'b': str}` requires
    # one. Nothing is in both.
    assert intersection({"a": int}, {"b": str}).is_empty()


def test_two_open_records_admit_each_other_s_keys() -> None:
    # Both carry a catch-all, so each admits the key the other requires and a
    # dict with both keys is in the meet.
    assert not intersection({"a": int, str: object}, {"b": str, str: object}).is_empty()


# --- The complement laws, settled where the schema is built -------------------
#
# `~~A` and `A | ~A` are folded by the constructors, so a comparison between the
# folded form and its operand asks the procedure nothing: the two are the same
# schema. What the fold does is the claim, so that is what is asserted; what the
# procedure decides when the fold does not reach a shape is on the completeness
# ledger.


def test_a_double_complement_is_the_schema_it_negates_twice() -> None:
    record = Validator({"a": int})
    assert complement(complement(record)) == record
    assert complement(complement(complement(complement(record)))) == record


def test_a_join_with_a_complement_is_the_top() -> None:
    assert union(list[int], complement(list[int])) == Validator(anything)


def test_the_fold_reaches_a_schema_built_through_the_constructors_only() -> None:
    # A schema is built in the lattice normal form, so a respelling that differs
    # from the top by the identity and complement laws alone *is* the top: the
    # empty join drops out and the pair cancels where the schema is built.
    record = Validator({"a": int})
    assert union(record, complement(union(record, Validator(nothing)))) == Validator(
        anything
    )

    # Absorption is the one law construction leaves standing, because it needs a
    # containment and containment is the decision. So this respelling denotes the
    # record and is not folded to it -- and the relation decides it anyway, which
    # is the separation the two claims rest on: what the fold reaches is a
    # question about the term, what the relation decides is a question about the
    # set.
    respelled = union(record, intersection(record, Validator(str)))
    assert respelled != record
    assert respelled.is_equivalent(record)
    assert record.is_subtype_of(respelled)


def test_any_folds_like_the_top_it_is() -> None:
    # `Any` denotes every value, so the join with its complement is the top and
    # the construction folds it there like any other set.
    assert union(Any, complement(Any)) == Validator(anything)
    assert Validator(anything).is_subtype_of(union(Any, complement(Any)))
    assert intersection(Any, complement(Any)) == Validator(nothing)


def test_a_meet_with_a_complement_is_the_bottom() -> None:
    assert intersection(list[int], complement(list[int])) == Validator(nothing)


def test_the_canceling_folds_decline_an_atom_that_is_not_a_set() -> None:
    """The law is about sets, and an atom that answers by running code is not one.

    ``A | ~A`` and ``A & ~A`` ask ``A`` twice, and a predicate may answer
    differently each time — so a value can satisfy both sides, or neither, and
    the join is not the top nor the meet the bottom. ``~~A`` is exempt from the
    exemption: it asks once, whatever ``A`` is.
    """
    coin = Annotated[int, at.Predicate(lambda _v: True)]

    assert union(coin, complement(coin)) != Validator(anything)
    assert intersection(coin, complement(coin)) != Validator(nothing)
    assert complement(complement(coin)) == Validator(coin)


def test_an_enumeration_is_the_union_of_its_members() -> None:
    """A class whose values the bindings can enumerate is those values.

    Three facts make it: an enumeration's members are fixed when the class is
    created, a class with any member cannot be subclassed, and every instance is
    one of them. The fourth -- that two members are two values -- is the identity
    check, so an `IntEnum` is left as the atom it was: its members equal the
    integers behind them, and a literal of one is not disjoint from a literal of
    another.
    """

    class Color(enum.Enum):
        RED = 1
        GREEN = 2
        BLUE = 3

    class Level(enum.IntEnum):
        LOW = 1
        HIGH = 2

    members = Literal[Color.RED, Color.GREEN, Color.BLUE]
    assert Validator(Color).is_equivalent(members)
    assert Validator(Color).is_subtype_of(union(members, int))
    # Not every union: a member left out is a value the class still admits.
    assert not Validator(Color).is_subtype_of(Literal[Color.RED, Color.GREEN])
    # The `IntEnum` stays an atom, in both directions.
    assert not Validator(Level).is_equivalent(Literal[Level.LOW, Level.HIGH])
    # And membership is unchanged: the class is still what the walk checks.
    assert Validator(Color).is_valid(Color.RED)
    assert not Validator(Color).is_valid(1)
    assert repr(Validator(Color)) == "Color"
