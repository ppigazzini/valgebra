"""Property tests for the Boolean-algebra laws, checked as membership equivalence.

Two schemas are equivalent when they accept exactly the same values. Each law is
checked over generated values drawn from a strategy spanning scalars and nested
containers, seeded with a curated spread that pins the atom boundaries (the
int/bool/float distinctions and the typed-singleton literals). Generating the
witness values, rather than iterating a fixed list, means two schemas that merely
agree on a handful of constants do not pass a law: a value that distinguishes
them is searched for. The relations are asked the same laws at the end, where the
law itself is the answer to hold them to; they are cross-checked against
membership separately in the subtyping suite.
"""

import itertools
import typing
from collections.abc import Callable
from typing import Annotated, Any, Literal

import annotated_types as at
import pytest
from hypothesis import given
from hypothesis import strategies as st

from _edges import EDGES
from valgebra import (
    Validator,
    anything,
    complement,
    intersection,
    nothing,
    recursive,
    union,
)

# Schema specs: each is an annotation or native form valgebra can compile. The
# container and sequence forms make the laws recurse into a Seq/Coll/Mapping
# node, not just scalars.
ATOM_SCHEMAS = [
    # The top. Drawn rather than left out, because an optional field holding it
    # is the one shape where `open` is not injective -- `{"a?": anything}` and
    # `{}` are two sets that open to one -- and a universe without it holds the
    # round-trip law below by never asking it the question.
    object,
    int,
    float,
    str,
    bool,
    None,
    Literal[0],
    Literal["x"],
    Literal[True],
    list[int],
    set[int],
    dict[str, int],
    tuple[int, str],
    tuple[int, ...],
    tuple[str, int, ...],  # ty: ignore[invalid-type-form]  # a prefix-plus-tail tuple
    [int, str, ...],  # a prefix-plus-tail list
]

# A curated spread that pins the atom and container boundaries; generated values
# (below) widen the search beyond it on every example.
VALUES = [
    0,
    1,
    -1,
    True,
    False,
    1.0,
    0.0,
    "x",
    "",
    "y",
    None,
    3.14,
    b"x",
    b"",
    [1, 2],
    [1, "a"],
    [1, "a", 2, 3],
    [],
    {1, 2},
    {"k": 1},
    {},
    (1, "a"),
    (1, 2, 3),
    # The edges of the scalar kinds, which a drawn value reaches only by luck.
    *EDGES,
    # The empty tuple, and a field holding an empty container: the values that
    # part `nothing` from a tuple of tuples, or one record from another, and a
    # drawn value almost never builds. Without them a fifth of wrongly stated
    # laws passed on the values alone.
    (),
    {"a": {}},
    {"a": ()},
]


class Point:
    """One class, so a law is checked over a node the frontend builds by name.

    An atom whose membership is `isinstance` rather than a kind reading, which
    is a different arm of every operation the laws exercise.
    """

    __slots__ = ()


#: The markers a refinement is drawn with. Each narrows a base the law then
#: combines, so the laws reach `Refine` nodes rather than atoms alone -- and a
#: refinement is where a meet has to compare *constraints* rather than kinds.
_REFINEMENTS = [
    Annotated[int, at.Ge(0)],
    Annotated[int, at.Lt(3)],
    Annotated[int, at.MultipleOf(2)],
    Annotated[str, at.MinLen(1)],
    Annotated[str, at.MaxLen(2)],
]


def _fixpoints() -> st.SearchStrategy[object]:
    """Schemas with a back edge, which no sampled atom has.

    A fixpoint is the one node the descriptor cannot hold, so every law over
    one is decided by the rules -- a path the atom list never reached.
    """
    return st.sampled_from(
        [
            recursive(lambda t: int | list[t]),  # ty: ignore[invalid-type-form]
            recursive(lambda t: {"v": int, "n?": t}),
            recursive(lambda t: union(None, tuple[int, t])),  # ty: ignore[invalid-type-form]
        ]
    )


def _schemas() -> st.SearchStrategy[object]:
    """Every shape a law is checked over, drawn rather than listed.

    A list of atoms as the whole universe holds a law over scalars and
    containers and never asks it about a refinement, a class or a fixpoint.
    Each of those reaches arms the others do not: a refinement compares
    constraints, a class compares by `isinstance`, and a fixpoint is decided by
    the rules because the descriptor cannot hold a cycle.

    Containers are built *around* a drawn schema rather than sampled whole, so
    the element is one of those shapes too and the recursion reaches a
    refinement inside a list.
    """
    leaves = st.one_of(
        st.sampled_from(ATOM_SCHEMAS),
        st.sampled_from(_REFINEMENTS),
        st.just(Point),
        _fixpoints(),
    )
    return st.recursive(
        leaves,
        lambda inner: st.one_of(
            inner.map(lambda element: list[element]),
            inner.map(lambda element: dict[str, element]),
            inner.map(lambda element: dict[int, element]),
            inner.map(lambda element: {"a": element}),
            inner.map(lambda element: {"a?": element}),
            inner.map(lambda element: tuple[element, ...]),
        ),
        max_leaves=3,
    )


schemas = _schemas()

# Hashable leaves for set members and dict keys.
_hashable = st.one_of(
    st.integers(min_value=-3, max_value=3),
    st.booleans(),
    st.text(max_size=2),
    st.none(),
)
# Arbitrary Python values spanning scalars and nested containers — the witnesses
# the laws are checked over, on top of the curated boundary spread.
_value = st.recursive(
    st.one_of(
        st.integers(min_value=-3, max_value=3),
        st.booleans(),
        st.floats(allow_nan=False, allow_infinity=False),
        st.text(max_size=2),
        st.none(),
    ),
    lambda children: st.one_of(
        st.lists(children, max_size=3),
        st.sets(_hashable, max_size=3),
        st.frozensets(_hashable, max_size=3),
        st.dictionaries(st.text(max_size=2), children, max_size=2),
        st.tuples(children),
        st.tuples(children, children),
    ),
    max_leaves=5,
)
value_lists = st.lists(_value, max_size=6)


def equivalent(left: Validator, right: Validator, extra: list[object]) -> bool:
    values = [*VALUES, *extra]
    sample_agree = all(left.is_valid(v) == right.is_valid(v) for v in values)
    # The semantic decision is sound: a True from is_equivalent is a proof, so it
    # must never contradict a sampled disagreement. Cross-checking it here means a
    # law's claim is validated by the decision procedure too, not only by sample
    # agreement, and an unsound is_equivalent that claimed two distinct schemas
    # equal would be caught by the witnessing values.
    if left.is_equivalent(right):
        assert sample_agree, "is_equivalent claimed equality the values refute"
    # The refutation is a claim too. A law's two sides are one set, so a
    # `not_subset` in either direction names a value the two part on that the
    # sample did not hold, and the law fails on it rather than passing on the
    # values it happened to be given.
    refuted = "not_subset" in (left.relation_to(right), right.relation_to(left))
    return sample_agree and not refuted


# THEORY: open-and-close-read-the-region
@given(a=schemas, b=schemas, vals=value_lists)
def test_closing_commutes_with_absorption(
    a: object, b: object, vals: list[object]
) -> None:
    """`a` and `a | (a & b)`, one set, close to one set.

    Openness is the default of the key-type region no clause claims, and the
    respelling absorption writes keeps every record of `a` as it was. That is
    what this law holds, and no more: `close` rewrites the term, and two terms
    for one set need not close alike -- `tests/test_projection_laws.py` carries
    a meet of two open records that closes apart from the record it equals.

    The respelling is **absorption**, `a | (a & b)`, for a second drawn `b`.
    `a | (a & a)` reads like a respelling and is not one: the constructors fold
    the meet to `a` and the union to `a`, so the law compares a term with
    itself and passes for the reason a true law does.

    Asked of the opened term as well, because `close` is the identity on most
    of what is drawn -- a record with no clause is closed already -- and a law
    about an operator wants terms the operator moves.
    """
    for spelling in (a, Validator(a).open()):
        respelled = union(spelling, intersection(spelling, b))
        assert equivalent(Validator(spelling), Validator(respelled), vals), (
            "absorption is a different set"
        )
        assert equivalent(
            Validator(spelling).close(), Validator(respelled).close(), vals
        )


@given(a=schemas, vals=value_lists)
def test_opening_admits_what_the_schema_admits(a: object, vals: list[object]) -> None:
    """Opening frees keys and takes none away, so it only widens.

    The direction is the whole of what "free the region no clause claims" means,
    and it holds where the congruence law does not: a term is opened into a
    superset of itself whatever it is written out of.
    """
    schema = Validator(a)
    opened = schema.open()
    for value in [*VALUES, *vals]:
        if schema.is_valid(value):
            assert opened.is_valid(value), value


@given(a=schemas, vals=value_lists)
def test_closing_refuses_what_the_schema_refuses(a: object, vals: list[object]) -> None:
    """And closing narrows, so the two are a pair rather than one rewrite."""
    schema = Validator(a)
    closed = schema.close()
    for value in [*VALUES, *vals]:
        if closed.is_valid(value):
            assert schema.is_valid(value), value


@given(a=schemas, vals=value_lists)
def test_closing_an_opened_schema_is_at_most_closing_it(
    a: object, vals: list[object]
) -> None:
    """`close` after `open` is **at most** `close`, and not equal to it.

    The pair moves one region -- the keys no clause claims -- and leaves every
    claimed one alone, which reads as a round trip and is not one: `open` is
    not injective. `{"a?": anything}` and `{}` are two sets that open to the
    same one, and `dict[str, anything]` opens to a single clause over every
    key, because two clauses carrying the same value are one clause. Neither
    normalization is optional -- without them `open` and `close` would map
    equal sets to unequal ones -- and neither is recoverable.

    So the direction is what holds, and `tests/test_projection_laws.py` carries
    the values where the inclusion is strict.
    """
    schema = Validator(a)
    round_trip, closed = schema.open().close(), schema.close()
    for value in [*VALUES, *vals]:
        if round_trip.is_valid(value):
            assert closed.is_valid(value), value


# THEORY: lattice-theory
@given(a=schemas, b=schemas, vals=value_lists)
def test_union_commutativity(a: object, b: object, vals: list[object]) -> None:
    assert equivalent(union(a, b), union(b, a), vals)


@given(a=schemas, b=schemas, vals=value_lists)
def test_intersect_commutativity(a: object, b: object, vals: list[object]) -> None:
    assert equivalent(intersection(a, b), intersection(b, a), vals)


@given(a=schemas, b=schemas, c=schemas, vals=value_lists)
def test_union_associativity(
    a: object, b: object, c: object, vals: list[object]
) -> None:
    assert equivalent(union(union(a, b), c), union(a, union(b, c)), vals)


@given(a=schemas, b=schemas, c=schemas, vals=value_lists)
def test_intersect_associativity(
    a: object, b: object, c: object, vals: list[object]
) -> None:
    assert equivalent(
        intersection(intersection(a, b), c), intersection(a, intersection(b, c)), vals
    )


@given(a=schemas, vals=value_lists)
def test_idempotence(a: object, vals: list[object]) -> None:
    assert equivalent(union(a, a), Validator(a), vals)
    assert equivalent(intersection(a, a), Validator(a), vals)


# THEORY: lattice-theory
@given(a=schemas, b=schemas, vals=value_lists)
def test_absorption(a: object, b: object, vals: list[object]) -> None:
    assert equivalent(union(a, intersection(a, b)), Validator(a), vals)
    assert equivalent(intersection(a, union(a, b)), Validator(a), vals)


@given(a=schemas, vals=value_lists)
def test_identities(a: object, vals: list[object]) -> None:
    assert equivalent(union(a, nothing), Validator(a), vals)
    assert equivalent(intersection(a, anything), Validator(a), vals)
    assert equivalent(union(a, anything), anything, vals)
    assert equivalent(intersection(a, nothing), nothing, vals)


@given(a=schemas, vals=value_lists)
def test_double_negation(a: object, vals: list[object]) -> None:
    assert equivalent(complement(complement(a)), Validator(a), vals)


# THEORY: property-testing
@given(a=schemas, b=schemas, vals=value_lists)
def test_de_morgan(a: object, b: object, vals: list[object]) -> None:
    assert equivalent(
        complement(union(a, b)),
        intersection(complement(a), complement(b)),
        vals,
    )
    assert equivalent(
        complement(intersection(a, b)),
        union(complement(a), complement(b)),
        vals,
    )


# THEORY: the-descriptor
@given(a=schemas, b=schemas, c=schemas)
def test_the_verdict_is_stable_under_de_morgan(a: object, b: object, c: object) -> None:
    """Two spellings of one difference never give two different answers.

    `test_de_morgan` above holds the two spellings to the same *values*, which
    they agree on by construction -- the constructors build one normal form and
    the walk reads it. What it cannot see is the answer a caller asking a
    relation receives, because a decline and a proof admit the same values:
    neither admits any.

    So this asks the verdict, through `relation_to`, which reports the three
    answers apart and takes `nothing` as the schema every empty difference is
    below. Equality of the two is not the claim: `undecided` is a refusal, the
    two spellings reach the set representation's width bound through different
    intermediates, and the constructors fold one of them further. One spelling
    deciding where the other declines is those two facts, not a disagreement.

    What no spelling may do is contradict another. `subset` and `not_subset`
    are both answers a caller acts on -- the first says the difference is
    empty, the second names a value in it -- and one set cannot be both.
    """
    joined = intersection(a, complement(union(b, c))).relation_to(nothing)
    spelled = intersection(a, complement(b), complement(c)).relation_to(nothing)
    assert {joined, spelled} != {"subset", "not_subset"}, (
        f"one set, two spellings, two answers: {joined} and {spelled}"
    )


@given(a=schemas, b=schemas, c=schemas, vals=value_lists)
def test_distributivity(a: object, b: object, c: object, vals: list[object]) -> None:
    assert equivalent(
        union(a, intersection(b, c)),
        intersection(union(a, b), union(a, c)),
        vals,
    )
    assert equivalent(
        intersection(a, union(b, c)),
        union(intersection(a, b), intersection(a, c)),
        vals,
    )


def test_the_relations_decide_the_complement_laws() -> None:
    # A schema and its complement, and two provably disjoint types, asserted on
    # the *denotation* (empty / universal) through the decision procedure, not
    # on the printed node string.
    assert intersection(int, complement(int)).is_empty()
    assert union(int, complement(int)).is_equivalent(anything)
    assert intersection(int, str).is_empty()
    assert union(complement(int), complement(str)).is_equivalent(anything)


def test_the_complement_laws_hold_of_any_as_of_the_top() -> None:
    # `Any` is the top, spelled: one node, one set, and the same laws. A rule
    # cannot tell the spellings apart, so the laws fire across them too.
    assert intersection(Any, complement(Any)).is_empty()
    assert union(Any, complement(Any)).is_equivalent(anything)
    assert intersection(Any, complement(anything)).is_empty()
    assert Validator(Any) == Validator(anything)
    assert Validator(Any).is_equivalent(anything)

    # What survives is the spelling, which `repr` gives back.
    assert repr(Validator(Any)) == "Any"
    assert repr(Validator(anything)) == "anything"
    assert repr(complement(Any)) == "nothing"


#: Bodies a fixpoint is built from: each takes the leaf beside the recursion
#: and gives the builder `recursive` takes. Every body guards the reference
#: under a container, so each is a fixpoint the frontend accepts.
_FIXPOINT_BODIES: list[Callable[[object], Callable[[Validator], object]]] = [
    lambda leaf: lambda t: union(leaf, list[t]),  # ty: ignore[invalid-type-form]
    lambda leaf: lambda t: union(leaf, {"v": leaf, "n?": t}),
    lambda leaf: lambda t: union(leaf, tuple[leaf, t]),  # ty: ignore[invalid-type-form]
    lambda leaf: lambda t: {"head": leaf, "tail?": list[t]},  # ty: ignore[invalid-type-form]
]


# THEORY: a-reference-denotes-its-definition
@given(
    body=st.sampled_from(_FIXPOINT_BODIES),
    leaf=st.sampled_from(ATOM_SCHEMAS),
    vals=value_lists,
)
def test_a_fixpoint_and_its_unfolding_are_one_set(
    body: Callable[[object], Callable[[Validator], object]],
    leaf: object,
    vals: list[object],
) -> None:
    """`recursive(f)` and `f(recursive(f))` admit the same values, and are decided so.

    The equirecursive reading: a reference denotes the definition it names,
    so writing the body out once by hand around the fixpoint is writing the
    same schema. Asked of the walk on values and of the decision as an
    equivalence, over every body above and every atom as its leaf.
    """
    build = body(leaf)
    fixpoint = recursive(build)
    unfolded = Validator(build(fixpoint))
    assert equivalent(fixpoint, unfolded, vals), "the unfolding is another set"
    assert fixpoint.is_equivalent(unfolded), "the unfolding is not decided one set"


# THEORY: a-reference-denotes-its-definition
@given(
    body=st.sampled_from(_FIXPOINT_BODIES),
    leaf=st.sampled_from(ATOM_SCHEMAS),
    vals=value_lists,
)
def test_opening_a_fixpoint_is_opening_its_unfolding(
    body: Callable[[object], Callable[[Validator], object]],
    leaf: object,
    vals: list[object],
) -> None:
    """`open` and `close` give one set for a fixpoint and for its unfolding.

    Both read the term, so they could tell two spellings apart; a reference and
    the definition it names are not two spellings but one schema, and the
    rewrite reaches the definition through the reference. Read per declaration
    instead, stopping at a reference as a class's own openness does, `open` of a
    fixpoint would leave it as it is while `open` of its unfolding opens the
    outer record.
    """
    build = body(leaf)
    fixpoint = recursive(build)
    unfolded = Validator(build(fixpoint))
    for rewrite in (Validator.open, Validator.close):
        assert equivalent(rewrite(fixpoint), rewrite(unfolded), vals)
        assert rewrite(fixpoint).is_equivalent(rewrite(unfolded))


#: Bodies that open or close a term holding the placeholder. Inside a builder
#: the definition such a rewrite reaches is not built, so each is refused: read
#: as a term declaring no record, the placeholder would come out of the rewrite
#: as it went in, and the first three would build a fixpoint that is not their
#: body written out around it. The last would not, and is refused all the same.
_REWRITING_BODIES: list[Callable[[object], Callable[[Validator], object]]] = [
    lambda leaf: lambda t: union(leaf, {"k": Validator(t).open()}),
    lambda leaf: lambda t: union(leaf, {"k": Validator(t).close()}),
    lambda leaf: lambda t: union(leaf, {"a": Validator({"k": t}).open(), "b": t}),
    lambda leaf: lambda t: union(leaf, [t], Validator({"k": t}).open()),
]


# THEORY: a-reference-denotes-its-definition
@given(
    body=st.sampled_from(_REWRITING_BODIES),
    leaf=st.sampled_from(ATOM_SCHEMAS),
)
def test_a_builder_rewriting_its_placeholder_as_a_term_is_refused(
    body: Callable[[object], Callable[[Validator], object]],
    leaf: object,
) -> None:
    """A builder may apply constructors to its placeholder, and not `open` or `close`.

    A constructor folds only identities that hold whatever set the placeholder
    comes to denote, so the fixpoint is the body written out around it. `open`
    and `close` reach a fixpoint's records through the reference to its
    definition, which a builder does not have yet, so neither has a reading
    there that keeps that law, and both refuse.
    """
    with pytest.raises(ValueError, match="placeholder"):
        recursive(body(leaf))


# THEORY: lattice-theory
@given(a=schemas, vals=value_lists)
def test_the_complement_laws_hold_of_every_drawn_schema(
    a: object, vals: list[object]
) -> None:
    """`a | ~a` admits every value and `a & ~a` admits none, whatever `a` is.

    The two laws that make the lattice Boolean rather than distributive, held
    over the drawn universe: every atom, refinement, class, fixpoint and
    container the strategy builds, rather than the four fixed schemas the
    examples below ask. Both readings are asked. The walk answers with the
    values, since a law is a claim about membership, and the decision answers
    with a proof, since the constructors fold the two spellings to the bounds
    and a fold that stopped firing on some shape would leave a verdict the
    values still refute.
    """
    top = union(a, complement(a))
    bottom = intersection(a, complement(a))
    for value in [*VALUES, *vals]:
        assert top.is_valid(value), f"{value!r} is outside a | ~a"
        assert not bottom.is_valid(value), f"{value!r} is inside a & ~a"
    assert bottom.is_empty(), "a & ~a is not decided empty"
    assert top.is_equivalent(anything), "a | ~a is not decided the top"


#: Leaves construction reads as sets: no class, whose `isinstance` hook the
#: constructors cannot see, and no predicate.
_SET_LEAVES = [
    int,
    str,
    bytes,
    float,
    bool,
    None,
    list[int],
    dict[str, int],
    *_REFINEMENTS,
]


@given(members=st.lists(st.sampled_from(_SET_LEAVES), min_size=1, max_size=4))
def test_construction_folds_a_union_or_a_meet_and_its_complement(
    members: list[object],
) -> None:
    """The two complement laws, as terms: `==` and `hash` read the bounds.

    A join flattens a union into its members, so `A | ~A` with `A` a union has
    no member that is `A`; the fold reads the members, and a meet holding a
    meet and its complement the same way.
    """
    joined = union(*members)
    top = union(joined, complement(joined))
    assert top == anything, f"{top!r} stood"
    assert hash(top) == hash(anything)
    met = intersection(*members)
    assert intersection(met, complement(met)) == nothing


_FOLDED = [
    recursive(lambda t: union(int, list[t])),  # ty: ignore[invalid-type-form]
    recursive(lambda t: union(None, {"next": t})),
    Validator(int),
]
_FOLDED_SPELLINGS = st.sampled_from(
    _FOLDED + [complement(member) for member in _FOLDED]
)


@given(left=_FOLDED_SPELLINGS, right=_FOLDED_SPELLINGS)
def test_an_annotation_folds_what_its_combinator_folds(
    left: Validator, right: Validator
) -> None:
    """`Annotated[A, B]` is the meet and `Union[A, B]` the join, however spelled.

    The complement law reads a recursive member through its definition, which
    the annotation's build holds as the combinator's does, so `K & ~K` is the
    bottom and `K | ~K` the top whichever constructor writes them.
    """
    met = Validator(Annotated[left, right])  # ty: ignore[invalid-type-form]
    assert met == intersection(left, right)
    # The typing spelling is the one under test, so not `left | right`.
    joined = Validator(typing.Union[left, right])  # noqa: UP007  # ty: ignore[invalid-type-form]
    assert joined == union(left, right)


_MARKER = st.sampled_from([at.Ge, at.Gt, at.Le, at.Lt, at.MultipleOf])


@given(
    st.lists(
        st.builds(lambda marker, n: marker(n), _MARKER, st.integers(1, 9)),
        min_size=1,
        max_size=5,
    ).flatmap(lambda markers: st.tuples(st.just(markers), st.permutations(markers)))
)
def test_two_spellings_of_one_refinement_compose_as_one(
    spellings: tuple[list[object], list[object]],
) -> None:
    """A composition folds what one annotation folds, whatever the markers' order.

    Each spelling numbers its constants in the order it reads them, so two
    orders of one refinement give its bounds two pool orders, and composing the
    validators renumbers one side. The union is one member and the complement
    law cancels it, as for the two written as one annotation.
    """
    written, permuted = spellings
    first = Validator(Annotated[(int, *written)])
    second = Validator(Annotated[(int, *permuted)])
    assert union(first, second) == first
    assert union(first, complement(second)) == anything


def test_a_union_holding_a_class_declines_the_fold_and_is_decided() -> None:
    """A class may answer `isinstance` by a hook, so construction reads none as a set.

    The fold declines and the term stands; the decision, which asks the class,
    proves the law of it.
    """

    class Plain:
        pass

    joined = union(int, Plain)
    top = union(joined, complement(joined))
    assert top != anything
    assert top.is_equivalent(anything)


# Two spellings the procedure itself proves equal, for the law below.
_RESPELLINGS = [
    ("a-or-nothing", lambda a: union(a, nothing)),
    ("a-and-anything", lambda a: intersection(a, anything)),
    ("a-or-a", lambda a: union(a, a)),
]


# The complement laws hold of the *set*, not of the spelling.
#
# The rules cancel a complement and collapse a join by structural equality, so
# by the rules alone `A | ~A` covers the universe and `A | ~B` does not, for a
# `B` the procedure itself decides equivalent to `A`. The operands are compared
# as sets where the rules read equality, which is what a representation closed
# under the Boolean operations gives, and the descriptor is that
# representation: it holds each kind as a set, so a respelling and the thing it
# respells build the same one.
@pytest.mark.parametrize(
    ("name", "respell"), _RESPELLINGS, ids=[name for name, _ in _RESPELLINGS]
)
def test_the_complement_laws_survive_a_respelling(
    name: str, respell: Callable[[Validator], Validator]
) -> None:
    a = Validator(list[int])
    b = respell(a)
    assert a.is_equivalent(b), "the respelling must denote the same set"
    assert Validator(anything).is_subtype_of(union(a, complement(b)))
    assert intersection(a, complement(b)).is_empty()


def _but(x: Validator, y: Validator) -> Validator:
    return intersection(x, complement(y))


def _either(x: Validator, y: Validator) -> Validator:
    return union(_but(x, y), _but(y, x))


def _when(x: Validator, y: Validator, z: Validator) -> Validator:
    return union(intersection(x, y), _but(z, x))


#: The laws of a Boolean algebra a relation is asked about: how many sets each is of,
#: and the two spellings it calls equal. They are theorems, so each side is below the
#: other whatever schemas are put in, and "subset" is the one right answer.
_LAWS: dict[str, tuple[int, Callable[..., tuple[Validator, Validator]]]] = {
    "~(x & y)": (
        2,
        lambda x, y: (
            complement(intersection(x, y)),
            union(complement(x), complement(y)),
        ),
    ),
    "~(x | y)": (
        2,
        lambda x, y: (
            complement(union(x, y)),
            intersection(complement(x), complement(y)),
        ),
    ),
    "x & (x | y)": (2, lambda x, y: (intersection(x, union(x, y)), x)),
    "x | (x & y)": (2, lambda x, y: (union(x, intersection(x, y)), x)),
    "x & (~x | y)": (
        2,
        lambda x, y: (intersection(x, union(complement(x), y)), intersection(x, y)),
    ),
    "x | (~x & y)": (2, lambda x, y: (union(x, _but(y, x)), union(x, y))),
    "~(~x | ~y)": (
        2,
        lambda x, y: (
            complement(union(complement(x), complement(y))),
            intersection(x, y),
        ),
    ),
    "~(~x & ~y)": (
        2,
        lambda x, y: (
            complement(intersection(complement(x), complement(y))),
            union(x, y),
        ),
    ),
    "(x & y) | (x & ~y)": (2, lambda x, y: (union(intersection(x, y), _but(x, y)), x)),
    "(x | y) & (x | ~y)": (
        2,
        lambda x, y: (intersection(union(x, y), union(x, complement(y))), x),
    ),
    "x ^ y": (
        2,
        lambda x, y: (_either(x, y), _but(union(x, y), intersection(x, y))),
    ),
    "~(x ^ y)": (
        2,
        lambda x, y: (
            complement(_either(x, y)),
            union(intersection(x, y), complement(union(x, y))),
        ),
    ),
    "x & (y | z)": (
        3,
        lambda x, y, z: (
            intersection(x, union(y, z)),
            union(intersection(x, y), intersection(x, z)),
        ),
    ),
    "x | (y & z)": (
        3,
        lambda x, y, z: (
            union(x, intersection(y, z)),
            intersection(union(x, y), union(x, z)),
        ),
    ),
    "x & ~(~y & ~z)": (
        3,
        lambda x, y, z: (
            _but(x, intersection(complement(y), complement(z))),
            union(intersection(x, y), intersection(x, z)),
        ),
    ),
    "x | ~(~y | ~z)": (
        3,
        lambda x, y, z: (
            union(x, complement(union(complement(y), complement(z)))),
            intersection(union(x, y), union(x, z)),
        ),
    ),
    "x & (y ^ z)": (
        3,
        lambda x, y, z: (
            intersection(x, _either(y, z)),
            _either(intersection(x, y), intersection(x, z)),
        ),
    ),
    "(x & y) | (~x & z) | (y & z)": (
        3,
        lambda x, y, z: (union(_when(x, y, z), intersection(y, z)), _when(x, y, z)),
    ),
    "~((x & y) | (~x & z))": (
        3,
        lambda x, y, z: (
            complement(_when(x, y, z)),
            _when(x, complement(y), complement(z)),
        ),
    ),
    "(~x | y) & (x | z)": (
        3,
        lambda x, y, z: (
            intersection(union(complement(x), y), union(x, z)),
            _when(x, y, z),
        ),
    ),
    "(x & y) | (y & z) | (x & z)": (
        3,
        lambda x, y, z: (
            union(intersection(x, y), intersection(y, z), intersection(x, z)),
            intersection(union(x, y), union(y, z), union(x, z)),
        ),
    ),
}

#: One schema of each kind a decider reads another way. A law of three sets is asked
#: over the first five. A class and a fixpoint are what the set representation
#: holds no part of, so a law over them is the rules' alone to prove.
_KINDS = {
    "list": list[int],
    "record": {"k": int},
    "refinement": Annotated[int, at.Ge(0)],
    "class": Point,
    "fixpoint": recursive(lambda t: union(None, {"next": t})),
    "None": None,
    "tuple": tuple[int, str],
    "dict": dict[str, int],
    "text": Annotated[str, at.MinLen(1)],
}


# THEORY: lattice-theory
@pytest.mark.parametrize("law", _LAWS)
def test_the_relations_prove_the_laws_of_a_boolean_algebra(law: str) -> None:
    """Each law is proved both ways and its difference read empty, over every kind.

    The right answer is known without a second procedure to ask, so `undecided` fails
    here as `not_subset` does: a law left open is a pair a caller writes two ways and is
    told nothing about. Every ordered choice of distinct kinds is asked, since a decider
    reads a meet by the order of its members.
    """
    arity, sides = _LAWS[law]
    kinds = {name: Validator(kind) for name, kind in _KINDS.items()}
    names = [*kinds][: 5 if arity == 3 else None]
    unproved = []
    for chosen in itertools.permutations(names, arity):
        left, right = sides(*(kinds[name] for name in chosen))
        if (
            left.relation_to(right) != "subset"
            or right.relation_to(left) != "subset"
            or not _but(left, right).is_empty()
            or not _but(right, left).is_empty()
        ):
            unproved.append(chosen)
    assert unproved == []


# THEORY: lattice-theory
@given(law=st.sampled_from([*_LAWS]), a=schemas, b=schemas, c=schemas)
def test_no_law_of_a_boolean_algebra_is_refuted(
    law: str, a: object, b: object, c: object
) -> None:
    """Over drawn schemas a law may be left open and is never answered no.

    A refutation names a value one spelling holds and the other does not, and the two
    are one set, so `not_subset` here is a wrong answer whatever the schemas are.
    """
    arity, sides = _LAWS[law]
    left, right = sides(*(Validator(drawn) for drawn in (a, b, c)[:arity]))
    assert left.relation_to(right) != "not_subset"
    assert right.relation_to(left) != "not_subset"
