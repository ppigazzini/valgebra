import dataclasses
import datetime as dt
import enum
import itertools
import json
import math
import sys
import threading
from collections.abc import Callable
from types import GenericAlias
from typing import Annotated, Any, Literal, Never, Protocol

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
    instance_of,
    intersection,
    nothing,
    recursive,
    union,
)

json_value = recursive(
    lambda j: union(None, bool, int, float, str, [j], {str: j}),
)


def _is_json(value: object) -> bool:
    """Independent reference denotation for `json_value`, by structural recursion."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return True
    if isinstance(value, list):
        return all(_is_json(item) for item in value)
    if isinstance(value, dict):
        return all(isinstance(k, str) and _is_json(v) for k, v in value.items())
    return False


# A value generator that reaches both members and non-members (bytes and tuples
# are foreign to the JSON schema, and a non-string dict key is foreign too).
_json_values = st.recursive(
    st.none()
    | st.booleans()
    | st.integers()
    | st.floats(allow_nan=False)
    | st.text(max_size=3)
    | st.binary(max_size=2),
    lambda child: (
        st.lists(child, max_size=3)
        | st.tuples(child, child)
        | st.dictionaries(st.text(max_size=2) | st.integers(), child, max_size=3)
    ),
    max_leaves=8,
)


@given(value=_json_values)
def test_recursive_membership_matches_a_reference_denotation(value: object) -> None:
    # The recursive membership walk agrees with an independent recursive predicate
    # on members and non-members alike -- the denotation oracle for recursion.
    assert json_value.is_valid(value) == _is_json(value)


#: The values `json.loads` returns, its floats bounded below so `nan` is none: a
#: tree of scalars, which a fast walk reads by each value's exact type.
_JSON_NUMBERS = recursive(
    lambda j: union(
        None, bool, int, str, Annotated[float, at.Ge(-math.inf)], [j], {str: j}
    )
)
#: The same set, with a member no value below reaches, which no reading of a
#: tree takes: the general walk of it.
_JSON_WALKED = recursive(
    lambda j: union(
        None,
        bool,
        int,
        str,
        Annotated[float, at.Ge(-math.inf)],
        [j],
        {str: j},
        frozenset[int],
    )
)


class _Int(int):
    pass


class _Str(str):
    __slots__ = ()


class _Float(float):
    def __ge__(self, other: object) -> bool:
        return False


class _List(list[object]):
    pass


class _Dict(dict[object, object]):
    pass


_tree_values = st.recursive(
    st.none()
    | st.booleans()
    | st.integers()
    | st.floats()
    | st.text(max_size=3)
    | st.binary(max_size=2)
    | st.builds(_Int, st.integers())
    | st.builds(_Str, st.text(max_size=2))
    | st.builds(_Float, st.floats())
    | st.sets(st.integers(), max_size=2),
    lambda child: (
        st.lists(child, max_size=3)
        | st.tuples(child)
        | st.builds(_List, st.lists(child, max_size=2))
        | st.dictionaries(st.text(max_size=2) | st.integers(), child, max_size=3)
        | st.builds(_Dict, st.dictionaries(st.text(max_size=2), child, max_size=2))
    ),
    max_leaves=12,
)


def _chain(depth: int, leaf: object, wrap: Callable[[object], object]) -> object:
    """Return `leaf` inside `depth` containers `wrap` builds."""
    for _ in range(depth):
        leaf = wrap(leaf)
    return leaf


_WORDS = Annotated[str, Regex("a|b")]
_IS_A = at.Predicate(lambda value: value == "a")

_CYCLE: list[object] = [1]
_CYCLE.append(_CYCLE)


@given(value=_tree_values)
def test_a_tree_of_scalars_answers_as_the_walk_of_the_same_set(value: object) -> None:
    """A tree of scalars read by each value's type answers as the walk of its twin.

    The twin denotes the same set over every value drawn here, and its extra
    member keeps it from the reading, so the two are the reading and the general
    walk of one set: `is_valid`, `in` and `validate` give one answer, a
    subclass, `nan` and a mapping keyed by an `int` included.
    """
    answer = _JSON_WALKED.is_valid(value)
    assert _JSON_NUMBERS.is_valid(value) == answer
    assert (value in _JSON_NUMBERS) == answer
    try:
        _JSON_NUMBERS.validate(value)
    except ValidationError:
        assert not answer
    else:
        assert answer


@pytest.mark.parametrize("depth", range(122, 130))
@pytest.mark.parametrize("leaf", [1, 0.5, "x", [], {}, (1,), _CYCLE])
def test_a_tree_of_scalars_stops_where_the_walk_does(depth: int, leaf: object) -> None:
    """A chain of lists or of dicts around the depth bound, a cycle at its end."""
    for wrap in (lambda value: [value], lambda value: {"k": value}):
        value = _chain(depth, leaf, wrap)
        assert _JSON_NUMBERS.is_valid(value) == _JSON_WALKED.is_valid(value), (
            depth,
            leaf,
        )


#: Sets a definition's body names beside its containers: some their type tells of a
#: scalar, some that take the value, under each connective.
_body_parts = st.recursive(
    st.sampled_from(
        [
            None,
            bool,
            int,
            float,
            str,
            bytes,
            anything,
            nothing,
            Literal[1],
            Literal["a"],
            _Int,
            tuple[int, ...],
            frozenset[int],
            Annotated[int, at.Ge(0)],
            Annotated[str, at.MinLen(1)],
            Annotated[float, at.Predicate(math.isfinite)],
        ]
    ),
    lambda part: (
        st.builds(union, part, part)
        | st.builds(intersection, part, part)
        | st.builds(complement, part)
    ),
    max_leaves=6,
)
_scalars = (
    st.none()
    | st.booleans()
    | st.integers(min_value=-2, max_value=2)
    | st.just(2**70)
    | st.floats(width=16)
    | st.text(alphabet="ab", max_size=2)
    | st.binary(max_size=2)
    | st.builds(_Int, st.integers(min_value=-2, max_value=2))
    | st.builds(_Str, st.text(alphabet="ab", max_size=2))
)


def _codes(schema: Validator, value: object) -> list[str]:
    try:
        schema.validate(value)
    except ValidationError as error:
        return [failure["code"] for failure in error.errors]
    return []


# THEORY: kinds-decompose-emptiness
@given(part=_body_parts, scalar=_scalars, depth=st.integers(0, 2))
def test_a_scalar_a_definition_reads_is_read_as_its_body_reads_it(
    part: object, scalar: object, depth: int
) -> None:
    """A definition answers a scalar by its type where the type tells, or by a walk.

    A scalar has no part, so the back edges of `T = part | list[T]` read nothing of it
    and the definition admits it where `part` does, whether the type or the walk
    answered, on an object and on a parsed one. A refusal is reported as the walk
    finds it.
    """
    tree = recursive(lambda t: union(part, list[t]))  # ty: ignore[invalid-type-form]
    plain = union(part, list[int])
    admitted = plain.is_valid(scalar)
    value = _chain(depth, scalar, lambda inner: [inner])
    assert tree.is_valid(value) == (admitted or Validator(part).is_valid(value))
    if depth == 0:
        assert (scalar in tree) == admitted
        assert _codes(tree, scalar) == _codes(plain, scalar)
        if type(scalar) in {type(None), bool, int, float, str}:
            text = json.dumps(scalar)
            assert tree.is_valid_json(text) == plain.is_valid_json(text)


def test_a_predicate_a_scalar_reaches_runs_as_often_in_a_definition() -> None:
    """A part that takes the value runs once where the walk reaches it, never past it.

    `int` admits a number before the check beside it is asked, and `str` refuses one
    before its own check, so neither runs; a string runs the check it reaches once.
    """
    asked: list[object] = []

    def is_a(value: object) -> bool:
        asked.append(value)
        return value == "a"

    checked = Annotated[str, at.Predicate(is_a)]
    tree = recursive(lambda t: union(int, checked, [t]))
    for value, admitted, ran in [(3, True, 0), (0.5, False, 0), ("a", True, 1)]:
        asked.clear()
        assert tree.is_valid(value) is admitted
        assert len(asked) == ran, value
    asked.clear()
    assert not tree.is_valid(["b"])
    assert asked == ["b"]


@pytest.mark.parametrize("leaf", [1, "x", None])
def test_a_scalar_past_the_recursion_bound_is_refused_there(leaf: object) -> None:
    """A definition is entered 128 levels deep and no deeper, a scalar at the end too.

    The scalar's own reading is one level, which opens no trail below the bound and is
    refused at it, by each reader and with the bound's code.
    """
    tree = recursive(lambda t: union(None, int, str, [t]))
    at_the_bound = _chain(127, leaf, lambda value: [value])
    past_it = [at_the_bound]
    assert tree.is_valid(at_the_bound)
    assert tree.is_valid_json(json.dumps(at_the_bound))
    assert not tree.is_valid(past_it)
    assert not tree.is_valid_json(json.dumps(past_it))
    assert "recursion_limit" in _codes(tree, past_it)


def test_recursive_json_value_accepts_nested_data() -> None:
    assert json_value.is_valid({"a": [1, "x", {"b": None}], "c": [True, 3.5]})
    assert json_value.is_valid([1, 2, 3])
    assert json_value.is_valid("leaf")


def test_recursive_json_value_rejects_a_foreign_leaf() -> None:
    assert not json_value.is_valid({"a": object()})


def test_recursive_tree() -> None:
    tree = recursive(lambda t: {"value": int, "left?": t, "right?": t})
    assert tree.is_valid({"value": 1, "left": {"value": 2}})
    assert tree.is_valid({"value": 1, "left": {"value": 2}, "right": {"value": 3}})
    assert not tree.is_valid({"value": "x"})
    assert not tree.is_valid({"value": 1, "left": {"value": "y"}})


def test_recursion_composes_into_larger_schemas() -> None:
    assert Validator([json_value]).is_valid([1, {"k": [None, 2]}])
    assert not Validator([json_value]).is_valid([object()])


def test_mutual_recursion_through_nested_builders() -> None:
    schema = recursive(lambda x: union(int, [x]))
    assert schema.is_valid(1)
    assert schema.is_valid([1, [2], [[3]]])
    assert not schema.is_valid([1, "x"])


# THEORY: guarded-recursion
def test_non_contractive_body_is_rejected() -> None:
    with pytest.raises(ValueError, match="contractive"):
        recursive(lambda r: union(int, r))


def test_an_inner_definition_may_name_the_one_being_built() -> None:
    # An inner fixpoint whose body names the outer variable is a definition that
    # refers back across the nesting. The marker for the outer one lands in the
    # inner definition rather than in the outer body, so resolving only the body
    # would leave it dangling -- and a dangling marker matches no value, which
    # reads as an ordinary non-member.
    schema = recursive(
        lambda outer: union(
            None, {"child": recursive(lambda inner: union(outer, [inner]))}
        )
    )
    assert schema.is_valid(None)
    assert schema.is_valid({"child": None})
    assert schema.is_valid({"child": [None]})
    assert schema.is_valid({"child": [[None]]})
    assert schema.is_valid({"child": {"child": None}})
    assert not schema.is_valid({"child": 5})


@pytest.mark.parametrize(
    "builder",
    [
        # X = ~X, which no set satisfies.
        pytest.param(
            lambda outer: recursive(lambda _inner: complement(outer)),
            id="complement-across-the-nesting",
        ),
        # X = X | list[Y], where the occurrence of X is not under a constructor.
        pytest.param(
            lambda outer: recursive(lambda inner: union(outer, [inner])),
            id="union-across-the-nesting",
        ),
    ],
)
def test_an_unguarded_occurrence_behind_a_definition_is_rejected(
    builder: Callable[[Validator], object],
) -> None:
    # Contractivity is a property of the system of definitions, not of one body:
    # the occurrence sits behind a `Ref`, which a walk over the body alone reads
    # as a leaf.
    with pytest.raises(ValueError, match="contractive"):
        recursive(builder)


def test_a_placeholder_kept_past_its_builder_is_refused() -> None:
    # The placeholder is an ordinary validator, so nothing stops a caller keeping
    # it; what it stands for stops existing when the builder returns. Using one
    # afterwards builds a schema whose marker resolves to nothing, which would
    # otherwise be a validator that silently admits no value.
    kept: list[Validator] = []

    def keep(placeholder: Validator) -> object:
        kept.append(placeholder)
        return union(None, [placeholder])

    recursive(keep)
    escaped = kept[0]
    for build in (
        lambda: Validator(escaped),
        lambda: union(escaped, int),
        lambda: Validator(list[escaped]),  # ty: ignore[invalid-type-form]
    ):
        with pytest.raises(ValueError, match="unresolved recursive placeholder"):
            build()


def test_a_placeholder_is_not_read_as_a_later_definition_self_reference() -> None:
    # The refusal above works by asking whether the placeholder's marker names a
    # definition being built right now. Inside a *later* `recursive` builder the
    # answer for that builder's own marker is yes, so the two must not share one:
    # if they did, the escaped placeholder would resolve to this definition and
    # build a schema the caller never wrote -- silently, since every check the
    # binding makes would pass.
    kept: list[Validator] = []

    def keep(placeholder: Validator) -> object:
        kept.append(placeholder)
        return union(None, [placeholder])

    recursive(keep)
    escaped = kept[0]

    with pytest.raises(ValueError, match="unresolved recursive placeholder"):
        recursive(lambda _fresh: union(None, [escaped]))


def test_a_placeholder_kept_past_its_builder_is_refused_in_a_definition() -> None:
    # A later body read whole, its own placeholder beside the kept one, is the
    # definition the root names by reference: the kept marker lies in that
    # definition alone, and the refusal reads every tree the validator holds.
    kept: list[Validator] = []

    def keep(placeholder: Validator) -> object:
        kept.append(placeholder)
        return union(None, [placeholder])

    recursive(keep)
    escaped = kept[0]

    with pytest.raises(ValueError, match="unresolved recursive placeholder"):
        recursive(lambda fresh: list[fresh] | list[escaped] | None)  # ty: ignore[invalid-type-form]


def test_a_placeholder_does_not_cross_a_thread_into_another_definition() -> None:
    # The same claim where a per-thread marker would break it. Two threads each
    # opening their first definition would be handed the same marker, and this
    # thread's escaped placeholder would answer to the other thread's open
    # definition. The markers are drawn from one counter for the whole process,
    # so they cannot collide and the refusal holds wherever the placeholder goes.
    kept: list[Validator] = []

    def keep(placeholder: Validator) -> object:
        kept.append(placeholder)
        return union(None, [placeholder])

    recursive(keep)
    escaped = kept[0]
    outcome: list[object] = []

    def build_elsewhere() -> None:
        try:
            outcome.append(recursive(lambda _fresh: union(None, [escaped])))
        except ValueError as err:
            outcome.append(err)

    worker = threading.Thread(target=build_elsewhere)
    worker.start()
    worker.join()
    assert isinstance(outcome[0], ValueError), (
        "an escaped placeholder built a schema on another thread"
    )
    assert "unresolved recursive placeholder" in str(outcome[0])


def test_a_recursive_record_is_refuted_at_the_depth_the_tree_reads() -> None:
    """Two records over a complement of their own fixpoint are refuted on a value.

    `{"k": "s"}` is a member of each, and neither a `str` nor an `int`, and the
    relations find it at the unfolding depth the tree reads. A deeper one loses
    one of them either way it is asked: every reference unfolded twice leaves
    the second `undecided`, and the last reading taken one level deeper leaves
    the first, which is the test a proposal to read deeper fails.
    """
    over_a_union = recursive(lambda x: {"k": complement(union(int, x))})
    over_a_pair = recursive(
        lambda x: {"k": complement(Validator(tuple[x, int]))}  # ty: ignore[invalid-type-form]
    )
    assert over_a_union.is_valid({"k": "s"})
    assert over_a_pair.is_valid({"k": "s"})
    assert over_a_union.relation_to(str) == "not_subset"
    assert over_a_pair.relation_to(int) == "not_subset"


#: Leaves of the terms drawn below, and the finished sets a placeholder is
#: replaced by to read what a term asked inside a builder would answer about it.
_TERM_ATOMS: tuple[object, ...] = (
    int,
    str,
    None,
    bool,
    Literal[1],
    Literal["a"],
    Annotated[int, at.Ge(0)],
    list[int],
    {"k": int},
    Annotated[str, at.Len(1, 3)],
    Annotated[int, at.Ge(5)],
)
_VALUATIONS: tuple[Validator, ...] = (
    Validator(nothing),
    Validator(anything),
    Validator(int),
    Validator(str),
    Validator(list[int]),
    Validator(Literal[1]),
    recursive(lambda x: union(int, [x])),
    recursive(lambda x: union(None, {"k": x})),
)
_terms = st.recursive(
    st.one_of(
        st.just(("t",)),
        st.integers(0, len(_TERM_ATOMS) - 1).map(lambda at_: ("atom", at_)),
    ),
    lambda inner: st.one_of(
        st.tuples(st.just("union"), inner, inner),
        st.tuples(st.just("meet"), inner, inner),
        st.tuples(st.just("not"), inner),
        st.tuples(st.just("list"), inner),
        st.tuples(st.just("record"), inner),
    ),
    max_leaves=6,
)


def _built(term: tuple[Any, ...], placeholder: object) -> Validator:
    """Build a drawn term with `placeholder` where it says `t`."""
    head, *parts = term
    if head == "t":
        return Validator(placeholder)
    if head == "atom":
        return Validator(_TERM_ATOMS[parts[0]])
    built = [_built(part, placeholder) for part in parts]
    around: dict[str, Callable[[], Validator]] = {
        "union": lambda: union(*built),
        "meet": lambda: intersection(*built),
        "not": lambda: complement(built[0]),
        "list": lambda: Validator([built[0]]),
        "record": lambda: Validator({"k": built[0]}),
    }
    return around[head]()


@given(a=_terms, b=_terms)
def test_a_question_inside_a_builder_is_answered_where_it_holds_of_every_set(
    a: tuple[Any, ...], b: tuple[Any, ...]
) -> None:
    """A definite answer about the placeholder is the answer for each set it may become.

    Asked inside a builder, a relation between two terms holding the placeholder
    is decided only where the answer holds whatever set the placeholder comes to
    denote; so wherever the same terms, built around a finished set instead, are
    decided too, the two answers agree, and a meet proved empty inside is empty
    around every set. A sample of sets checks what the rules guarantee by
    construction: a decider reads the placeholder as a stop or cuts it by
    polarity, and the constructors fold only identities that hold of every set.
    """
    inside: dict[str, object] = {}

    def body(placeholder: Validator) -> object:
        subject = _built(a, placeholder)
        inside["relation"] = subject.relation_to(_built(b, placeholder))
        inside["empty"] = subject.is_empty()
        return union(int, [placeholder])

    recursive(body)
    for value in _VALUATIONS:
        subject = _built(a, value)
        relation = subject.relation_to(_built(b, value))
        if "undecided" not in (inside["relation"], relation):
            assert inside["relation"] == relation, (a, b, value)
        if inside["empty"]:
            assert subject.relation_to(nothing) != "not_subset", (a, value)


@given(a=_terms, b=_terms)
def test_a_value_found_refutes_only_where_the_walks_say_so(
    a: tuple[Any, ...], b: tuple[Any, ...]
) -> None:
    """No inclusion that holds whatever the sets are is refuted.

    A pair the deciders decline is refuted on a value the subject admits and the
    other schema refuses, searched for in the two spellings; one wide of the
    difference is refused by a walk and decides nothing. A set is
    below the union of its meets with another set and with that set's
    complement, and so is each of those meets: the decomposition the deciders
    often leave undecided, which is where a value is searched for. None is ever
    `not_subset`, whatever the terms around the finished sets, the recursive
    ones among them.
    """
    for value in _VALUATIONS:
        left, right = _built(a, value), _built(b, value)
        split = union(intersection(left, right), intersection(left, complement(right)))
        assert left.relation_to(split) != "not_subset", (a, b, value)
        assert intersection(left, right).relation_to(split) != "not_subset", (
            a,
            b,
            value,
        )
        assert (
            intersection(left, complement(right)).relation_to(split) != "not_subset"
        ), (
            a,
            b,
            value,
        )


# THEORY: an-opaque-part-has-two-bounds
@given(a=_terms, b=_terms)
def test_no_pair_is_refuted_that_a_reading_of_its_predicates_proves(
    a: tuple[Any, ...], b: tuple[Any, ...]
) -> None:
    """A pair refuted without asking its predicate is an inclusion under none.

    A term built around a predicate stands for the one built around each set the
    predicate may name, so a refutation that asked it of no value holds of every
    one of them, and no set in its place makes the pair an inclusion. A refutation
    on a constant asks the predicate of it, and stands on what it answered.
    """
    asked: list[object] = []

    def ask(value: object) -> bool:
        asked.append(value)
        return True

    rule = Validator(Annotated[Any, at.Predicate(ask)])
    if _built(a, rule).relation_to(_built(b, rule)) != "not_subset" or asked:
        return
    for value in _VALUATIONS:
        relation = _built(a, value).relation_to(_built(b, value))
        assert relation != "subset", (a, b, value)


# THEORY: an-opaque-part-has-two-bounds
@pytest.mark.parametrize("answer", [True, False])
def test_a_pair_holding_a_predicate_is_refuted_whatever_it_answers(
    answer: bool,  # noqa: FBT001
) -> None:
    """A value outside the supertype with its predicate taking everything refutes.

    `0` is no string, so it is outside every set of strings a predicate names, and
    `1` lies outside a list wherever its rules do. Where the predicate alone may
    hold the value, or may leave the subject empty, the pair is open, and a
    predicate under a complement is read the other way round. A class whose
    metaclass answers `isinstance` is read as a predicate is, and a constant of an
    `Enum` as the member it is. The predicate is asked of the two constants `bool`
    is, which `count` names, and of no other value.
    """
    asked: list[object] = []

    def rule(value: object) -> bool:
        asked.append(value)
        return answer

    class Asks(type):
        def __instancecheck__(cls, value: object) -> bool:
            return rule(value)

    class Hooked(metaclass=Asks):
        pass

    class Shade(enum.Enum):
        DARK = 1

    ruled = at.Predicate(rule)
    count = Annotated[int, complement(bool), at.Ge(0)]
    text = Annotated[str, ruled]
    tree = recursive(lambda t: union(text, [t]))
    pairs: list[tuple[object, object, str]] = [
        (count, text, "not_subset"),
        (anything, Annotated[dt.date, ruled], "not_subset"),
        (count, Annotated[int, at.Ge(1), ruled], "not_subset"),
        (count, Annotated[int, at.Ge(0), ruled], "undecided"),
        (count, union(int, text), "subset"),
        (count, complement(text), "subset"),
        (str, complement(text), "undecided"),
        (count, complement(Annotated[int, ruled]), "undecided"),
        (union(count, text), str, "not_subset"),
        ({"k": count, "r?": text}, {"k": str, "r?": str}, "not_subset"),
        ({"k": count, "r": text}, {"k": str, "r": str}, "undecided"),
        (tuple[count, text], tuple[str, str], "undecided"),
        (count, tree, "not_subset"),
        ({"k": count}, {"k": Hooked}, "undecided"),
        ({"k": count}, {"k": Literal[Shade.DARK], "h?": Hooked}, "not_subset"),
        ({"k": Any, "h?": Hooked}, {"k": Literal[Shade.DARK]}, "not_subset"),
    ]
    for subject, supertype, relation in pairs:
        left, right = Validator(subject), Validator(supertype)
        assert left.relation_to(right) == relation, (left, right)
    assert {id(value) for value in asked} <= {id(True), id(False)}


# THEORY: an-opaque-part-has-two-bounds
@pytest.mark.parametrize(
    "beside", [None, int, bool, tuple[None, str], list[Annotated[int, at.Ge(0)]]]
)
def test_a_set_that_leaves_a_constant_out_is_below_its_complement(
    beside: object,
) -> None:
    """A rule that refuses `"a"` admits nothing `"a"` under a second rule holds.

    So its set is below the complement of the second's, alone and beside a set of a
    kind the first has no value of. Where the first takes `"a"`, the second's answer
    settles the pair, and it is asked of no constant there: the pair is open.
    """
    second = Annotated[Literal["a"], at.Predicate(lambda value: isinstance(value, str))]
    supertype = complement(second)
    if beside is not None:
        supertype = union(beside, supertype)
    refusing = Validator(Annotated[str, at.Predicate(lambda value: value == "b")])
    taking = Validator(Annotated[str, at.Predicate(lambda value: value == "a")])
    assert refusing.relation_to(supertype) == "subset"
    assert taking.relation_to(supertype) != "subset"
    assert not Validator(supertype).is_valid("a")


# THEORY: an-opaque-part-has-two-bounds
@pytest.mark.parametrize("answer", [True, False])
def test_a_set_below_a_schema_at_the_most_it_holds_is_below_it(
    answer: bool,  # noqa: FBT001
) -> None:
    """A set below a schema with its predicates taking every value is below it.

    The strings and integers two rules take hold one word under the pattern `a`, so they
    are below the words of `a|b` whatever the rules answer. Under two patterns that
    share no word they hold no value, and an empty set is below every set, alone and as
    an item. A pair whose most lies outside the supertype is open.
    """

    def rule(_value: object) -> bool:
        return answer

    ruled = Annotated[str, at.Predicate(rule)] | Annotated[int, at.Predicate(rule)]
    one = Annotated[ruled, Regex("a")]
    none = Annotated[ruled, Regex("a"), Regex("b")]
    either = Annotated[str, Regex("a|b")]
    pairs: list[tuple[Any, Any, str]] = [
        (one, either, "subset"),
        (list[one], list[either], "subset"),
        (none, bytes, "subset"),
        (none | bytes, bytes, "subset"),
        (tuple[none, int], bytes, "subset"),
        (one, bytes, "undecided"),
    ]
    for subject, supertype, relation in pairs:
        left = Validator(subject)
        assert left.relation_to(supertype) == relation, (subject, supertype)
    assert Validator(none).is_empty()
    assert not Validator(one).is_empty()


# THEORY: an-opaque-part-has-two-bounds
@pytest.mark.parametrize("answer", [True, False])
def test_a_set_inside_what_a_schema_holds_at_the_least_is_below_it(
    answer: bool,  # noqa: FBT001
) -> None:
    """A set below a schema with its predicate taking nothing is below it.

    `[]` is a list of any item and `[int, int]` one of `int` beside any other, so each
    is below the bounded list whatever the rule answers, and leaves nothing in a meet
    with its complement. A pair only the rule would settle is open, and so is a rule's
    set met with its own complement. A class whose metaclass answers `isinstance` is
    read as a predicate is. No question asks either.
    """
    asked: list[object] = []

    def rule(value: object) -> bool:
        asked.append(value)
        return answer

    class Asks(type):
        def __instancecheck__(cls, value: object) -> bool:
            return rule(value)

    class Hooked(metaclass=Asks):
        pass

    parts: list[Any] = [Annotated[str, at.Predicate(rule)], Hooked]
    for part in parts:
        few = Validator(Annotated[list[part], at.MaxLen(3)])
        some = Validator(Annotated[tuple[int | part, ...], at.MinLen(1)])
        for subject, supertype, relation in (
            ([], few, "subset"),
            (tuple[int, int], some, "subset"),
            (list[Never], list[part], "subset"),
            (tuple[str, str], some, "undecided"),
            (part, part, "subset"),
        ):
            left = Validator(subject)
            pair = (left, Validator(supertype))
            assert left.relation_to(supertype) == relation, pair
            is_below = relation == "subset" and supertype is not part
            difference = intersection(left, complement(supertype))
            assert difference.is_empty() == is_below, pair
            assert (difference.relation_to(nothing) == "subset") == is_below, pair
    assert not asked


# THEORY: a-predicate-is-a-variable
@pytest.mark.parametrize(
    ("subject", "supertype", "relation"),
    [
        (_WORDS, Annotated[str, _IS_A], "not_subset"),
        (Annotated[_WORDS, _IS_A], complement(Literal["a"]), "not_subset"),
        (
            intersection(Literal["a", "b"], Annotated[_WORDS, _IS_A]),
            Literal["a"],
            "subset",
        ),
        (union(Literal[1], _WORDS), Annotated[Any, _IS_A], "not_subset"),
        (Annotated[_WORDS, _IS_A], [_WORDS], "not_subset"),
        (Annotated[list[Any], _IS_A], list[int], "undecided"),
        (Annotated[list[Any], _IS_A], int, "undecided"),
        (list[Any], Annotated[list[Any], _IS_A], "undecided"),
    ],
)
def test_a_predicate_asked_of_a_value_decides_its_pair(
    subject: object, supertype: object, relation: str
) -> None:
    """A predicate asked of a constant or a pattern's text decides, and no other does.

    `_IS_A` takes `"a"` alone, and each pair holds under one set in its place and fails
    under another. The first five are decided by what it answers of `"a"` or `"b"`, and
    the last three name no value to ask it of.
    """
    assert Validator(subject).relation_to(supertype) == relation


class _Hue(enum.Enum):
    RED = 1
    TEAL = 2


# THEORY: a-predicate-is-a-variable
@pytest.mark.parametrize("named", [bool, Literal[True, False], Literal[1, 2]])
@pytest.mark.parametrize(
    "of",
    [
        lambda named, part: {"on": named, "n": part},
        lambda named, part: GenericAlias(tuple, (named, part)),
        lambda named, part: [{"on": named, "n": part}],
    ],
    ids=["a record", "a tuple", "a list of records"],
)
def test_a_constant_named_in_one_part_refutes_another(
    named: object, of: Callable[[object, object], object]
) -> None:
    """A rule asked of a constant one part names refutes a pair at another part.

    `True` and `1` are both an `int`, and a rule that refuses them has a value of
    `{"on": named, "n": int}` outside `{"on": named, "n": rule}`. A text is neither, so
    beside `str` the answers name no value and the pair is open, and a rule that takes
    them leaves it to the integers no part names.
    """
    refuses = Annotated[Any, at.Predicate(lambda value: value == 7)]
    takes = Annotated[Any, at.Predicate(lambda value: value in {0, 1, 2})]
    for part, rule, relation in (
        (int, refuses, "not_subset"),
        (str, refuses, "undecided"),
        (int, takes, "undecided"),
    ):
        whole = Validator(of(named, part))
        assert whole.relation_to(of(named, rule)) == relation, (whole, relation)


# THEORY: a-predicate-is-a-variable
@pytest.mark.parametrize(
    ("finite", "constants", "values"),
    [
        (bool, Literal[True, False], [True, False]),
        (_Hue, Literal[_Hue.RED, _Hue.TEAL], [_Hue.RED, _Hue.TEAL]),
        (type(...), Literal[...], [...]),  # ty: ignore[invalid-type-form]
    ],
    ids=["bool", "an enumeration", "the type of ..."],
)
@pytest.mark.parametrize("many", [0, 1, 2], ids=["none", "the first", "every"])
def test_a_finite_set_is_related_as_the_union_of_its_constants(
    finite: object, constants: object, values: list[object], many: int
) -> None:
    """`bool` answers as `Literal[True, False]` does beside a predicate.

    The predicate takes none of the constants, the first, or every one. The pair is
    decided below it, outside it, below its split by it and met with it, alone and as a
    part of each container, whichever way the set is written.
    """
    taken = values[:many]
    rule = Annotated[
        Any, at.Predicate(lambda value: any(value is one for one in taken))
    ]
    answer = {True: "subset", False: "not_subset"}
    for held in (finite, constants):
        for of in (
            lambda part: part,
            lambda part: {"c": part, "n": float},
            lambda part: {str: part},
            lambda part: [part],
            lambda part: GenericAlias(tuple, (part, float)),
        ):
            whole = Validator(of(held))
            assert whole.relation_to(of(rule)) == answer[taken == values]
            assert whole.relation_to(of(complement(rule))) == answer[not taken]
        for of in (lambda part: part, lambda part: {"c": part, "n": float}):
            split = union(of(rule), of(complement(rule)))
            assert Validator(of(held)).relation_to(split) == "subset"
            assert intersection(of(held), of(rule)).is_empty() == (not taken)
        assert intersection(held, complement(rule)).is_empty() == (taken == values)


def _in_a_shape(
    part: st.SearchStrategy[Callable[[object], object]],
) -> st.SearchStrategy[Callable[[object], object]]:
    """Draw a schema built of `part`, each a function of the set that stands in it."""
    return st.one_of(
        st.builds(lambda f, g: lambda held: {"a": f(held), "b?": g(held)}, part, part),
        part.map(lambda f: lambda held: [f(held)]),
        part.map(lambda f: lambda held: GenericAlias(tuple, (f(held), None))),
        st.builds(lambda f, g: lambda held: union(f(held), g(held)), part, part),
        st.builds(lambda f, g: lambda held: intersection(f(held), g(held)), part, part),
        part.map(lambda f: lambda held: complement(f(held))),
    )


_ruled = [
    Annotated[Any, at.Predicate(lambda value: value is True)],
    Annotated[Any, at.Predicate(lambda value: isinstance(value, bool))],
    Annotated[Any, at.Predicate(lambda value: value == {"a": True})],
]
_holding_a_set = st.recursive(
    st.just(lambda held: held)
    | st.sampled_from([*_ruled, int, str, None, Literal[True]]).map(
        lambda leaf: lambda _held: leaf
    ),
    _in_a_shape,
    max_leaves=5,
)


# THEORY: a-predicate-is-a-variable
@given(below=_holding_a_set, above=_holding_a_set)
def test_a_pair_answers_alike_however_a_finite_set_in_it_is_written(
    below: Callable[[object], object], above: Callable[[object], object]
) -> None:
    """A pair holding `bool` answers as the pair holding its two constants."""
    pairs = [(below(held), above(held)) for held in (bool, Literal[True, False])]
    relations = [Validator(one).relation_to(other) for one, other in pairs]
    assert relations[0] == relations[1], pairs[0]
    empties = [Validator(one).is_empty() for one, _ in pairs]
    assert empties[0] == empties[1], pairs[0]


# THEORY: a-predicate-is-a-variable
def test_a_proof_by_a_constant_stands_on_what_its_predicate_answered() -> None:
    """A predicate that changes its answer is trusted at a constant as it last gave it.

    A constant below a predicate, below its split by one and in a container is proved by
    membership, `bool` as its two constants. An `int` names no value to ask of, and is
    left open below the split.
    """
    answers = iter([True] * 20)
    rule = Annotated[Any, at.Predicate(lambda _value: next(answers, False))]
    split = union(rule, complement(rule))
    for held in (Literal[1], bool):
        assert Validator(held).relation_to(rule) == "subset"
        assert Validator(held).relation_to(split) == "subset"
        of_both = union({"c": rule}, {"c": complement(rule)})
        assert Validator({"c": held}).relation_to(of_both) == "subset"
    assert Validator(int).relation_to(split) == "undecided"
    for _ in answers:
        pass
    assert not Validator(rule).is_valid(1)


# THEORY: a-predicate-is-a-variable
def test_a_pair_is_decided_where_its_predicates_bound_the_difference() -> None:
    """A pair is what it is where its predicate leaves the most outside, or the least.

    A record under a rule lies where the record does, whatever the rule takes, and a
    record of a class is outside one of an `int` beside a key the rule reads. Under a
    rule standing on both sides, or where the rule alone holds the pair, no bound
    answers. No question asks the rule.
    """
    asked: list[object] = []

    def rule(value: object) -> bool:
        asked.append(value)
        return True

    class Item:
        pass

    ruled = at.Predicate(rule)
    keyed = {anything: anything}
    either = union({"n": int, **keyed}, complement({"k": int}))
    record = intersection({"k": int, "n": str}, either)
    under_a_rule = intersection(record, Annotated[Any, ruled])
    unlike = complement({"k": Annotated[float, ruled], "n": int})
    of_item = intersection({"n": Item, **keyed}, unlike)
    pairs: list[tuple[object, object, str]] = [
        (under_a_rule, complement({"other": int}), "subset"),
        (of_item, nothing, "not_subset"),
        (under_a_rule, int, "undecided"),
        (record, Annotated[dict[Any, Any], ruled], "undecided"),
    ]
    for subject, supertype, relation in pairs:
        pair = (Validator(subject), Validator(supertype))
        assert pair[0].relation_to(pair[1]) == relation, pair
    assert not asked


def test_a_record_under_rules_that_holds_a_value_is_below_no_empty_set() -> None:
    """A record three rules leave a value of is outside `nothing` as it is `str`.

    The value is found past the rules, by the clauses of the meet, and no search for one
    builds a `datetime`.
    """
    no_dict = Validator({})
    some = complement(no_dict)
    gone = {"gone": False, anything: anything}
    record = intersection(
        {"at": dt.datetime, "gone": int},
        union(some, {"yellow": int}),
        union(some, {"green": int}),
        union(intersection(no_dict, {"tasks": [{}]}), intersection(some, gone)),
    )
    assert record.is_valid(
        {"at": dt.datetime(2026, 1, 1, tzinfo=dt.UTC), "gone": False}
    )
    assert record.relation_to(str) == "not_subset"
    assert record.relation_to(nothing) == "not_subset"
    assert not record.is_empty()


def test_a_pair_the_deciders_decline_is_refuted_on_a_value_found() -> None:
    """A value of the subject outside the other side, which neither decider finds.

    `[[None, False]]` is a JSON value whose item is a list of two, and the
    search builds one like it; `(None, 1)` is in a fixpoint over a pair of its
    complement and itself, and not in the pair's swap; `[None]` is a short list
    and no list of lists; `{0.5: 0}` is a map keyed by a float and no map keyed by
    `Literal[1.0]`.
    """
    json = recursive(lambda j: union(None, bool, int, float, str, [j], {str: j}))
    short_items = union(
        complement(list),
        Validator([union(complement(list), Annotated[list[Any], at.MaxLen(1)])]),
    )
    assert json.is_valid([[None, False]])
    assert not short_items.is_valid([[None, False]])
    assert json.relation_to(short_items) == "not_subset"
    first = recursive(
        lambda t: union(int, Validator(tuple[complement(t), t]))  # ty: ignore[invalid-type-form]
    )
    second = recursive(
        lambda t: union(int, Validator(tuple[t, complement(t)]))  # ty: ignore[invalid-type-form]
    )
    assert first.is_valid((None, 1))
    assert not second.is_valid((None, 1))
    assert first.relation_to(second) == "not_subset"
    assert second.relation_to(first) == "not_subset"
    nested = recursive(lambda t: [t])
    assert (
        Validator(Annotated[list[Any], at.MaxLen(1)]).relation_to(nested)
        == "not_subset"
    )
    keyed_by_a_float = Validator(dict[Literal[1.0], int])  # ty: ignore[invalid-type-form]
    assert Validator(dict[float, int]).relation_to(keyed_by_a_float) == "not_subset"


@pytest.mark.parametrize("width", [2, 40, 200])
@pytest.mark.parametrize("is_typed", [False, True])
def test_a_record_two_unions_share_is_found_wherever_it_stands(
    width: int,
    is_typed: bool,  # noqa: FBT001
) -> None:
    """Two unions of records told apart by a constant share the one record both hold.

    The set naming every other constant first gives the shared one the last place of
    either union, where a pair of records at a time is `width` times `width` pairs.
    A constant met with its type tells a record apart as the constant does.
    """
    literal: Any = Literal

    def tag(*constants: int) -> object:
        pinned = literal[constants]
        return intersection(int, pinned) if is_typed else pinned

    def tagged(tags: range, value: type) -> list[Validator]:
        return [Validator({"k": tag(number), "v": value}) for number in tags]

    others = [*range(1, width), *range(-width + 1, 0)]
    shared = Validator({"k": tag(0), "v": int})
    meet = intersection(
        union(dict, {"k": tag(*others)}),
        union(*tagged(range(1, width), str), shared),
        union(*tagged(range(-width + 1, 0), int), shared),
    )
    assert meet.is_valid({"k": 0, "v": 0})
    assert meet.relation_to(nothing) == "not_subset"


def test_a_string_is_found_outside_patterns_and_two_hundred_ranges() -> None:
    """A set of numbers a string is left out of holds no string, whatever it is.

    Each part is written as JSON Schema means one, a pattern met
    with `str` and a range as an `int` or a whole `float` and no `bool`, so each
    complement is a choice to a search that does not read the kinds left to it.
    """
    integer = intersection(
        union(int, Annotated[float, at.MultipleOf(1)]), complement(bool)
    )
    words = [
        intersection(str, Annotated[str, Regex(f"^e{number}_[a-z0-9]{{6}}$")])
        for number in range(20)
    ]
    ranges = [
        intersection(
            union(
                Annotated[float, at.Ge(10 * low), at.Le(10 * low + 5)],
                Annotated[int, at.Ge(10 * low), at.Le(10 * low + 5)],
            ),
            integer,
        )
        for low in range(200)
    ]
    meet = intersection(str, *map(complement, words), *map(complement, ranges))
    assert meet.is_valid("")
    assert meet.relation_to(nothing) == "not_subset"


def test_a_json_value_is_found_outside_a_dependency() -> None:
    """A value is built for what the supertype refuses, not for the subject alone.

    The supertype is JSON Schema's `dependencies`:
    a dict holding `"bar"` holds an integer under `"bar"` and `"foo"` when it
    holds them. Nearly every JSON value meets it, and neither decider refutes the
    pair. Outside the dependency is a dict holding `"bar"` under a value that is
    no integer, and `{"bar": None}` is such a dict and a JSON value.
    """
    integer = intersection(
        union(int, Annotated[float, at.MultipleOf(1)]), complement(bool)
    )
    present = Validator({"bar": anything, anything: anything})
    any_dict = Validator({anything: anything})
    dependent = union(
        intersection(
            present,
            union(
                Validator({"bar?": integer, "foo?": integer, str: json_value}),
                complement(any_dict),
            ),
            json_value,
        ),
        complement(present),
    )
    supertype = intersection(
        union(
            intersection(Validator({str: json_value}), dependent),
            complement(any_dict),
        ),
        json_value,
    )
    assert json_value.is_valid({"bar": None})
    assert not supertype.is_valid({"bar": None})
    assert json_value.relation_to(supertype) == "not_subset"


@pytest.mark.parametrize("links", [1, 2, 5, 20])
def test_a_value_is_found_as_deep_as_the_schemas_part(links: int) -> None:
    """A chain of records is refuted at the link that breaks it, however far down.

    The subject is records holding one another to a dict outside the chain, so
    each value is a chain up to its last link and the two spellings differ there
    alone.
    """
    chain = recursive(lambda t: union(None, {"next": t}))
    subject = Validator({"next": intersection(dict, complement(chain))})
    for _ in range(links):
        subject = Validator({"next": subject})
    assert subject.relation_to(chain) == "not_subset"


def test_a_field_more_is_found_beside_a_complement() -> None:
    """A field the supertype closes out is found where a record may not hold two others.

    The record is JSON Schema's `not` over two `required` keys,
    and the two sides carry it alike. Only `"new"` tells them apart, so
    a value holds it and at most one of the other two.
    """

    def exclusive(**more: object) -> Validator:
        both = intersection(
            {"site": json_value, str: json_value}, {"app": json_value, str: json_value}
        )
        fields = {"site?": json_value, "app?": json_value, **more}
        return intersection(fields, complement(both))

    narrow, wider = exclusive(), exclusive(**{"new?": str})
    assert wider.is_valid({"new": ""})
    assert not narrow.is_valid({"new": ""})
    assert wider.relation_to(narrow) == "not_subset"
    assert narrow.relation_to(wider) != "not_subset"


# Leaves whose set is the one constant they name, so a relation of one to the
# finished fixpoint is decided by that constant's membership.
_CONSTANTS: tuple[object, ...] = (1, 2, "a", "b", True, None, b"x")
_BODY_KINDS: tuple[object, ...] = (int, str, bool, bytes)


def test_a_question_inside_a_builder_proves_nothing_of_the_placeholder() -> None:
    # The placeholder stands for a definition the builder has not returned yet,
    # so no answer about it is an answer about that set. Read as a set that
    # admits nothing, `Literal[1]` would be refuted below the definition and
    # proved below its complement, and a list of it proved empty beside a list
    # of the definition -- while the finished set below holds 1.
    asked: dict[tuple[str, str], object] = {}

    def body(placeholder: Validator) -> object:
        for constant in _CONSTANTS:
            leaf = Validator(Literal[constant] if constant is not None else None)  # ty: ignore[invalid-type-form]
            name = repr(constant)
            asked[name, "<= X"] = leaf.relation_to(placeholder)
            asked[name, "<= ~X"] = leaf.relation_to(complement(placeholder))
            asked[name, "& X empty"] = intersection(leaf, placeholder).is_empty()
            asked[name, "list & X empty"] = intersection(
                Validator(list[leaf]),  # ty: ignore[invalid-type-form]
                Annotated[list[Any], at.MinLen(1)],
                Validator(list[placeholder]),  # ty: ignore[invalid-type-form]
            ).is_empty()
        asked["X", "1 in X"] = placeholder.is_valid(1)
        asked["X", "1 in ~X"] = complement(placeholder).is_valid(1)
        return union(int, str, [placeholder])

    finished = recursive(body)
    assert finished.is_valid(1)
    assert finished.is_valid([1, ["a"]])
    decided = {
        key: answer
        for key, answer in asked.items()
        if answer not in ("undecided", False)
    }
    assert not decided, f"definite answers about an open placeholder: {decided}"


def test_a_walk_of_an_open_placeholder_stops_rather_than_refusing() -> None:
    # A stop refuses the value from a set and from its complement alike, and the
    # report names it, as the depth bound's stop does.
    reports: list[str] = []

    def body(placeholder: Validator) -> object:
        for schema in (placeholder, complement(placeholder), union(int, placeholder)):
            with pytest.raises(ValidationError) as caught:
                schema.validate("x")
            reports.append(str(caught.value.errors[0]["code"]))
        return union(None, [placeholder])

    recursive(body)
    assert reports == ["unresolved_recursion"] * 3


@given(
    constant=st.sampled_from(_CONSTANTS),
    held=st.lists(st.sampled_from(_CONSTANTS + _BODY_KINDS), min_size=1, max_size=3),
    container=st.sampled_from(("list", "record", "tuple")),
)
def test_a_definite_answer_inside_a_builder_holds_of_the_finished_set(
    constant: object, held: list[object], container: str
) -> None:
    # LAW: an answer the decision gives about the placeholder inside its builder
    # is true of the fixpoint the builder returns. The subject is one constant,
    # so its relation to the finished set is that constant's membership.
    leaf = Validator(Literal[constant] if constant is not None else None)  # ty: ignore[invalid-type-form]
    asked: dict[str, object] = {}

    def body(placeholder: Validator) -> object:
        asked["<= X"] = leaf.relation_to(placeholder)
        asked["<= ~X"] = leaf.relation_to(complement(placeholder))
        asked["& X empty"] = intersection(leaf, placeholder).is_empty()
        branch = {
            "list": Validator(list[placeholder]),  # ty: ignore[invalid-type-form]
            "record": Validator({"k": placeholder}),
            "tuple": Validator(tuple[placeholder]),  # ty: ignore[invalid-type-form]
        }[container]
        members = [
            Validator(Literal[item])  # ty: ignore[invalid-type-form]
            if isinstance(item, (int, str, bytes))
            else Validator(item)
            for item in held
        ]
        return union(branch, *members)

    finished = recursive(body)
    inside = finished.is_valid(constant)
    if asked["<= X"] == "subset" or asked["<= ~X"] == "not_subset":
        assert inside, asked
    refuted = asked["<= X"] == "not_subset" or asked["<= ~X"] == "subset"
    if refuted or asked["& X empty"]:
        assert not inside, asked


def test_self_containing_value_is_rejected_as_a_loop() -> None:
    cyclic: list[object] = []
    cyclic.append(cyclic)
    with pytest.raises(ValidationError) as info:
        json_value.validate(cyclic)
    # The cycle guard fires on the self-reference; pin the exact code rather than
    # accept a generic union miss, which would hide a regression.
    assert info.value.code == "recursion_loop"


def test_deeply_nested_value_fails_cleanly() -> None:
    chain = recursive(lambda c: union(None, [c]))
    value: object = None
    for _ in range(500):
        value = [value]
    # A value deeper than the recursion bound is rejected, not a crash.
    assert not chain.is_valid(value)


def test_recursive_schema_renders_as_the_call_that_builds_it() -> None:
    # Finite, and rebuildable: the back edge is the lambda's own parameter
    # rather than an ellipsis, which is a dict value the frontend reads as
    # `Literal[Ellipsis]`.
    tree = recursive(lambda t: {"value": int, "left?": t})
    assert repr(tree) == "recursive(lambda X: {'left?': X, 'value': int})"
    assert recursive(lambda x: {"value": int, "left?": x}) == tree


def test_a_recursive_record_is_open_at_every_depth_its_body_writes() -> None:
    # The body is one record, so the clause it writes frees the keys of every node.
    closed = recursive(lambda n: {"a": int, "next": union(None, n)})
    free = recursive(lambda n: {"a": int, "next": union(None, n), anything: anything})
    for extra in (
        {"a": 1, "next": None, "undeclared": 9},
        {"a": 1, "next": {"a": 2, "next": None, "undeclared": 9}},
    ):
        assert not closed.is_valid(extra)
        assert free.is_valid(extra)
    assert not free.is_valid({"a": 1, "next": {"a": "x", "next": None}})


def test_a_recursive_definition_is_built_in_the_normal_form() -> None:
    node = recursive(
        lambda n: Validator({"a": union(int, int, int), "n": union(None, n)})
    )
    assert repr(node).count("int") == 1


# PEP 695 is 3.12+ syntax, so the alias is written in a source string rather than
# in this module: a `type` statement here would be a SyntaxError on 3.11 before
# any skip could apply.
def _defined(source: str, **names: object) -> dict[str, Any]:
    namespace: dict[str, Any] = dict(names)
    exec(source, namespace)  # noqa: S102 - the syntax under test, not user input
    return namespace


def _alias(source: str, name: str) -> object:
    return _defined(source)[name]


@pytest.mark.skipif(sys.version_info < (3, 12), reason="PEP 695 type aliases")
def test_a_recursive_type_alias_is_the_fixpoint_it_writes() -> None:
    """`type X = ... X ...` is the standard spelling of a recursive schema.

    The alias is the binder: it is reached again while its own body is being
    read, and there is no lambda to carry the fixpoint. So it builds the same
    schema the explicit `recursive` call builds, which is what this asserts --
    equivalence rather than a repr, because the two spellings are one set.
    """
    alias = _alias(
        "type Json = None | bool | int | float | str | list[Json] | dict[str, Json]",
        "Json",
    )
    compiled = Validator(alias)

    assert compiled.is_equivalent(json_value)
    assert compiled.is_valid({"a": [1, "x", {"b": None}]})
    assert not compiled.is_valid({"a": {1: 2}})


@pytest.mark.skipif(sys.version_info < (3, 12), reason="PEP 695 type aliases")
def test_an_alias_that_never_names_itself_builds_what_it_always_did() -> None:
    # The fixpoint is tied only where the knot exists: an ordinary alias is the
    # schema its value builds, with no definition and nothing to resolve.
    assert repr(Validator(_alias("type Plain = int | str", "Plain"))) == "int | str"


@pytest.mark.skipif(sys.version_info < (3, 12), reason="PEP 695 type aliases")
def test_an_alias_naming_itself_outside_a_constructor_is_refused() -> None:
    # `type X = int | X` names a set no value settles, which is the same refusal
    # an unguarded `recursive` gets, for the same reason.
    with pytest.raises(ValueError, match="not contractive"):
        Validator(_alias("type Bad = int | Bad", "Bad"))


@pytest.mark.skipif(sys.version_info < (3, 12), reason="PEP 695 type aliases")
def test_two_aliases_may_name_each_other() -> None:
    # Mutual recursion is two definitions, and each alias is the binder of its
    # own: the pair is a system, not one fixpoint seen twice.
    source = "type Branch = list[Leaf]\ntype Leaf = int | Branch"
    branch = Validator(_alias(source, "Branch"))

    assert branch.is_valid([1, [2]])
    assert not branch.is_valid([1, "x"])


@pytest.mark.skipif(sys.version_info < (3, 12), reason="PEP 695 type aliases")
def test_two_aliases_spelled_alike_are_one_definition() -> None:
    # Each alias binds a fixpoint of its own, and two that spell one body name
    # one definition, so a union of them is one member, as a union of one
    # schema with itself is; and one alias read twice in a schema is one
    # definition, as it is when the two reads are composed.
    source = "type Left = int | list[Left]\ntype Right = int | list[Right]"
    left, right = _alias(source, "Left"), _alias(source, "Right")
    joined = Validator(left | right)  # ty: ignore[unsupported-operator]
    assert joined == Validator(left)
    assert repr(joined) == "recursive(lambda X: int | list[X])"
    twice = Validator(list[left] | dict[str, left])  # ty: ignore[invalid-type-form]
    assert twice == union(list[left], dict[str, left])  # ty: ignore[invalid-type-form]


_BOXES = """
from dataclasses import dataclass

@dataclass
class Box[T]:
    item: T

type Tree = int | Box[Tree]
"""


@pytest.mark.skipif(sys.version_info < (3, 12), reason="PEP 695 type aliases")
def test_a_class_reached_again_inside_an_alias_is_tied_by_the_alias() -> None:
    """`Box[Tree]` reaches `Box[Tree]` again inside `Tree`, which it opened.

    Read once more there, the class's fields reach `Tree` while it is open,
    which is the alias's back edge, so the build ends, and it is the set the
    annotation writes: the boxes holding a tree.
    """
    defined = _defined(_BOXES)
    box, tree = defined["Box"], defined["Tree"]
    boxes = Validator(box[tree])
    assert boxes.is_valid(box(1))
    assert boxes.is_valid(box(box(1)))
    assert not boxes.is_valid(box("s"))
    assert not boxes.is_valid(box(box("s")))
    assert not boxes.is_valid(1)
    assert boxes.relation_to(tree) == "subset"
    assert Validator(tree).relation_to(boxes) == "not_subset"


@pytest.mark.skipif(sys.version_info < (3, 12), reason="PEP 695 type aliases")
def test_a_class_naming_itself_through_an_alias_is_checked_in_depth() -> None:
    linked = _defined(
        "from dataclasses import dataclass\n"
        "type Rest = Node | None\n"
        "@dataclass\n"
        "class Node:\n"
        "    value: int\n"
        "    rest: Rest\n"
    )["Node"]
    nodes = Validator(linked)
    assert nodes.is_valid(linked(1, linked(2, None)))
    assert not nodes.is_valid(linked(1, linked("a", None)))
    assert not nodes.is_valid(linked(1, 2))
    # With no base case the alias ties a fixpoint no finite value is in, as the
    # same body written with `recursive` does.
    loop = _defined(
        "from dataclasses import dataclass\n"
        "type Again = Loop\n"
        "@dataclass\n"
        "class Loop:\n"
        "    again: Again\n"
    )["Loop"]
    assert Validator(loop).is_empty()


@dataclasses.dataclass
class _Cell:
    nxt: "_Cell | None" = None


@pytest.mark.skipif(sys.version_info < (3, 12), reason="PEP 695 type aliases")
def test_a_class_reached_again_with_no_alias_opened_since_is_refused() -> None:
    # An alias open around the whole class ties nothing inside it: the class
    # names itself with no alias between, and is refused where it is reached.
    outer = _defined("type Outer = list[_Cell]", _Cell=_Cell)["Outer"]
    with pytest.raises(
        NotImplementedError, match="reached again while its own fields are being built"
    ):
        Validator(outer)


def test_a_fixpoint_is_decided_against_the_kinds_its_body_admits() -> None:
    """A meet with a kind the body never names is empty, and provably so.

    The rules read a fixpoint's *shape* and a set representation holds no cycle,
    so neither answers this pair of questions alone: `bytes` and a JSON value
    share no value, and neither can say it. Unfolding the body once puts the
    kinds it admits in front of the representation, with a bound standing where
    the reference was.
    """
    json = recursive(lambda j: union(None, bool, int, float, str, [j], {str: j}))

    assert intersection(bytes, json).is_empty()
    assert intersection(tuple, json).is_empty()
    assert intersection(set[int], json).is_empty()
    assert Validator(bytes).is_subtype_of(complement(json))
    assert json.is_subtype_of(anything)
    # And the values still decide the same way, which is what the proofs are
    # about: the unfolding is a reasoning step, not a change of schema.
    assert json.is_valid({"a": [1, "x", None]})
    assert not json.is_valid(b"x")
    assert not json.is_valid((1,))


# THEORY: two-fixpoints-one-procedure, a-reference-denotes-its-definition
def test_the_unfolding_is_sound_in_both_directions() -> None:
    """The over- and under-approximation must each stay on its own side.

    A positive occurrence is unfolded to a *superset* and a negative one to a
    subset, which is what keeps `a & ~b` sound over a recursive schema. Getting
    the two the wrong way round would prove a containment that does not hold,
    and the pairs below are the ones that would show it: each is a true
    non-relation over a fixpoint, and a wrong polarity turns one into a proof.
    """
    json = recursive(lambda j: union(None, bool, int, float, str, [j], {str: j}))
    ints = recursive(lambda t: union(int, [t]))

    # `json` is not below the integer tree, and the tree is below `json`.
    assert ints.is_subtype_of(json)
    assert not json.is_subtype_of(ints)
    # A kind the body *does* admit is not disjoint from it, however deep.
    assert not intersection(str, json).is_empty()
    assert not intersection(list[int], json).is_empty()
    assert not intersection(json, complement(str)).is_empty()
    # And a witness for each: what the decisions say, the walk agrees with.
    assert json.is_valid("x")
    assert not ints.is_valid("x")
    assert json.is_valid([[1]])
    assert ints.is_valid([[1]])


# THEORY: a-reference-denotes-its-definition
def test_a_reference_denotes_the_definition_it_names() -> None:
    """A fixpoint and its own unfolding are one set, in both directions.

    This is the *equirecursive* reading, and it is a choice: an isorecursive
    one would make the two distinct types with a coercion between them, and
    every relation here would then be about which side of that coercion a value
    sat on. A reference denoting its definition is what lets a caller write the
    body out by hand and get the same schema.

    Both directions, because one alone is the weaker claim a widening would
    also satisfy: unfolding to a superset proves the fixpoint below its body
    and says nothing about the way back.
    """
    chain = recursive(lambda t: union(None, {"next": t}))
    unfolded = union(None, {"next": chain})
    assert chain.is_subtype_of(unfolded)
    assert unfolded.is_subtype_of(chain)
    assert chain.is_equivalent(unfolded)

    # And the walk agrees, which is what makes the relation a claim about
    # values rather than about two spellings the rules happen to fold alike.
    for value in (None, {"next": None}, {"next": {"next": None}}):
        assert chain.is_valid(value)
        assert unfolded.is_valid(value)
    for outside in ({"next": 1}, {"other": None}, 1):
        assert not chain.is_valid(outside)
        assert not unfolded.is_valid(outside)


# THEORY: the-depth-bound-reports-itself
def test_every_entry_point_reports_the_bound_it_reaches() -> None:
    """A value deeper than the walk descends is refused, never a crash.

    The two paths reach different bounds and each names its own. The object
    walk unfolds to its depth limit and reports `recursion_limit`; the JSON
    path hands the document to the parser first, and the parser's own nesting
    bound is the lower of the two, so a document that deep is refused as
    unreadable before the walk sees it.

    Every entry point, because the bound is the one place where a missing
    guard is a segmentation fault rather than a wrong answer: a path that
    forgot it would take the interpreter down with it, and the suite would
    report a crash rather than a failure.
    """
    schema = recursive(lambda t: union(int, [t]))
    deep: list[object] = []
    cursor = deep
    for _ in range(400):
        nested: list[object] = []
        cursor.append(nested)
        cursor = nested

    # The object path: an answer from the two that give one, and the bound's
    # own code from the two that raise.
    assert schema.is_valid(deep) is False
    for call in (schema.validate, schema.ensure):
        with pytest.raises(ValidationError) as caught:
            call(deep)
        assert caught.value.errors[0]["code"] == "recursion_limit"

    # The JSON path: the parser's bound, which is the lower one, and which the
    # limits page names beside the walk's.
    document = json.dumps(deep)
    assert schema.is_valid_json(document) is False
    for reads in (schema.validate_json, schema.load):
        with pytest.raises(ValidationError) as caught:
            reads(document)
        assert caught.value.errors[0]["code"] == "json_invalid"


@dataclasses.dataclass
class _Tagged:
    tag: Literal["a", "b"]


#: Leaves whose union of literals the deciding walk answers from a table, and
#: an `int` beside them whose union it walks branch by branch.
_BOUNDARY_LEAVES: dict[str, tuple[object, object]] = {
    "Literal[a, b]": (Literal["a", "b"], "a"),
    "Literal[1, 2]": (Literal[1, 2], 2),
    "tuple[Literal, ...]": (tuple[Literal["a", "b"], ...], ("a",)),
    "set[Literal]": (set[Literal["a", "b"]], {"a"}),
    "a dataclass of a Literal": (_Tagged, _Tagged("a")),
    "int": (int, 1),
}


def _boundary_answers(validator: Validator, value: object) -> set[bool]:
    """Return the answers five entry points give about `value`."""
    answers = {validator.is_valid(value), value in validator}
    for call in (
        validator.validate,
        lambda v: validator.validate(v, limit=1),
        validator.ensure,
    ):
        answers.add(_accepts(call, value))
    return answers


def _accepts(call: Callable[[object], object], value: object) -> bool:
    """Return whether an entry point that raises on a refusal accepts `value`."""
    try:
        call(value)
    except ValidationError:
        return False
    return True


def _stops_at_the_bound(validator: Validator, value: object) -> bool:
    """Return whether the walk refuses `value` at the depth bound."""
    try:
        validator.validate(value, limit=1)
    except ValidationError as error:
        return error.code == "recursion_limit"
    return False


@pytest.mark.parametrize("leaf", list(_BOUNDARY_LEAVES))
def test_every_entry_point_gives_one_answer_at_the_depth_bound(leaf: str) -> None:
    """At the walk's depth bound `is_valid` and `validate` give one answer.

    A union of literals is decided by a table in the deciding walk and branch
    by branch in the explaining one, and a table answering without the level
    a branch opens would make a value whose leaf sits one level past the bound
    a member to `is_valid` and `in` and refused with `recursion_limit` by
    `validate`, `ensure` and a fail-fast `validate`. The levels swept are the
    ones on either side of the first the walk refuses, whatever that bound is.
    """
    schema, member = _BOUNDARY_LEAVES[leaf]
    # The leaf sits in a tuple so a union of literals keeps its own table rather
    # than flattening into the tree's, and three lists a level reach the walk's
    # bound before the reference trail's.
    tree = recursive(lambda t: union([[[t]]], tuple[schema]))  # ty: ignore[invalid-type-form]

    def nested(depth: int) -> object:
        value: object = (member,)
        for _ in range(depth):
            value = [value]
        return value

    for outer in range(6):
        validator = Validator(tree)
        for _ in range(outer):
            validator = Validator([validator])
        # A value of the tree is three lists a level inside the outer ones.
        first = next(
            k
            for k in range(1, 700)
            if _stops_at_the_bound(validator, nested(3 * k + outer))
        )
        for level in range(max(first - 2, 0), first + 2):
            answers = _boundary_answers(validator, nested(3 * level + outer))
            assert len(answers) == 1, (outer, level, answers)


#: `T = int | list[T] | list[T | str]`: two list branches read a list's
#: element through one definition, and the walk keeps the second reading.
_TWO_LISTS = Validator(
    recursive(lambda t: union(int, list[t], list[union(t, str)]))  # ty: ignore[invalid-type-form]
)


def _lists_around(leaf: object, depth: int) -> object:
    """Return `leaf` inside `depth` one-element lists."""
    value = leaf
    for _ in range(depth):
        value = [value]
    return value


# THEORY: metamorphic-testing
@pytest.mark.parametrize(("inner", "outer"), [(100, 60), (120, 10), (90, 40), (40, 40)])
def test_a_shared_value_answers_as_its_copy_past_the_bounds(
    inner: int, outer: int
) -> None:
    """A value holding one sub-object at two depths answers as the copy sharing nothing.

    The first list branch reads the sub-object near the root, and the second
    finds what the walk kept. Met again near the bound, the walk has less of
    the bounds left than the kept walk used, and walks it as the copy is
    walked, so sharing moves no answer of any entry point.
    """
    near = _lists_around(1, inner)
    shared = [near, _lists_around(near, outer), "s"]
    copy = [_lists_around(1, inner), _lists_around(_lists_around(1, inner), outer), "s"]
    answers = _boundary_answers(_TWO_LISTS, shared)
    assert answers == _boundary_answers(_TWO_LISTS, copy)
    assert len(answers) == 1


@pytest.mark.parametrize("depth", [60, 96, 100, 110, 118, 130])
def test_a_document_past_the_bounds_answers_alike_on_each_json_path(depth: int) -> None:
    """A JSON document the second list branch reads again past the bound answers alike.

    `[[...["s", "s"]...], "s"]`: the first list branch refuses each level at
    its `"s"`, and the second reads the inner list again with less of the
    bounds left, which a document reaches with no sharing at all.
    """
    value: object = "s"
    for _ in range(depth):
        value = [value, "s"]
    doc = json.dumps(value)
    try:
        _TWO_LISTS.validate_json(doc)
    except ValidationError:
        explained = False
    else:
        explained = True
    loaded = _TWO_LISTS.is_valid(json.loads(doc))
    assert {_TWO_LISTS.is_valid_json(doc), explained} == {loaded}


def _twice_over(leaf: object) -> dict[str, Validator]:
    """Return recursive sets two members of which read one value by the definition."""
    return {
        "lists": Validator(
            recursive(lambda t: union(leaf, list[t], list[union(t, str)]))  # ty: ignore[invalid-type-form]
        ),
        "records": Validator(
            recursive(
                lambda t: union(
                    leaf,
                    {"in": t, "then?": t},
                    {"in": t, "else?": t},
                    {"in": t, "n": int},
                )
            )
        ),
        "a meet": Validator(
            recursive(
                lambda t: union(leaf, intersection(list[t], list[union(t, str)]))  # ty: ignore[invalid-type-form]
            )
        ),
    }


class _Asked(type):
    """A metaclass answering `isinstance` by code, which counts what it is asked."""

    calls = 0

    def __instancecheck__(cls, value: object) -> bool:
        """Admit the integers from zero up."""
        _Asked.calls += 1
        return type(value) is int and value >= 0


class _Natural(metaclass=_Asked):
    """The integers from zero up, by `_Asked`."""


def _asked_natural(value: object) -> bool:
    """Admit the integers from zero up, counted beside `_Asked`'s."""
    _Asked.calls += 1
    return type(value) is int and value >= 0


#: The integers from zero up as a set, and as a function and a metaclass give them.
_NATURAL = Annotated[int, at.Ge(0)]
_BY_CODE: dict[str, object] = {
    "predicate": Annotated[int, at.Predicate(_asked_natural)],
    "metaclass": _Natural,
}


@pytest.mark.parametrize("code", list(_BY_CODE))
@pytest.mark.parametrize("shape", ["lists", "records", "a meet"])
@pytest.mark.parametrize("leaf", [1.5, -1])
def test_a_definition_that_runs_code_is_asked_once_at_a_value(
    shape: str, code: str, leaf: object
) -> None:
    """The calls a refused value costs grow by one number a level, on every path.

    Two members of the definition read the level below by the definition, so a
    walk asking each again would double them with each level.
    """
    asks = _twice_over(_BY_CODE[code])[shape]

    def spent(call: Callable[[Any], object], value: object) -> int:
        before = _Asked.calls
        call(value)
        return _Asked.calls - before

    for call in (
        asks.is_valid,
        lambda v: _accepts(asks.validate, v),
        lambda v: _accepts(lambda refused: asks.validate(refused, limit=1), v),
        complement(asks).is_valid,
        lambda v: asks.is_valid_json(json.dumps(v)),
    ):
        nine, ten, eleven = (
            spent(call, _nested_in(shape, leaf, depth)) for depth in (9, 10, 11)
        )
        assert eleven - ten == ten - nine, (nine, ten, eleven)


def _nested_in(shape: str, leaf: object, depth: int) -> object:
    """Return `leaf` inside `depth` levels of a shape of `_twice_over`."""
    value = leaf
    for _ in range(depth):
        value = {"in": value} if shape == "records" else [value]
    return value


_LEVELS = st.recursive(
    st.integers(-1, 3) | st.sampled_from(["s", None, 1.5]),
    lambda inner: (
        st.lists(inner, max_size=3)
        | st.fixed_dictionaries({"in": inner}, optional={"then": inner, "n": inner})
    ),
    max_leaves=12,
)


# THEORY: metamorphic-testing
@given(value=_LEVELS)
def test_a_definition_holding_a_function_is_the_one_holding_its_set(
    value: object,
) -> None:
    """A function reads in a recursion as the bound that holds the same values."""
    document = json.dumps(value)
    for shape, plain in _twice_over(_NATURAL).items():
        answers = _boundary_answers(plain, value)
        assert len(answers) == 1
        for code in _BY_CODE.values():
            asks = _twice_over(code)[shape]
            assert _boundary_answers(asks, value) == answers, shape
            assert {asks.is_valid_json(document)} == answers, shape
            assert {not complement(asks).is_valid(value)} == answers, shape


# THEORY: a-cycle-is-caught-by-identity
# TRUST: The values are the finite ones.
def test_a_cycle_is_caught_by_identity_rather_than_by_equality() -> None:
    """The guard reads `id`, so two equal values are not one cycle.

    A value that contains itself has no finite unfolding and is refused with
    `recursion_loop`. What the guard must *not* do is refuse a value that
    merely repeats: a list holding two equal sublists is an ordinary finite
    value, and reading equality instead of identity would report it as a cycle
    -- a refusal of a value every reading of the schema admits.

    The two halves are the same guard from either side, and a guard keyed on
    equality passes the first and fails the second.
    """
    schema = recursive(lambda t: union(int, [t]))

    cyclic: list[object] = []
    cyclic.append(cyclic)
    assert schema.is_valid(cyclic) is False
    with pytest.raises(ValidationError) as caught:
        schema.validate(cyclic)
    assert caught.value.errors[0]["code"] == "recursion_loop"

    # Two sublists that are equal and are not the same object, twice over: a
    # repeat at one level, and the same repeat one level down.
    repeated = [[1], [1]]
    assert repeated[0] == repeated[1]
    assert repeated[0] is not repeated[1]
    assert schema.is_valid(repeated)
    assert schema.is_valid([repeated, repeated])


def test_a_body_that_never_names_the_fixpoint_is_that_body() -> None:
    """`recursive(lambda t: A)` with no `t` in `A` is `A`.

    A fixpoint whose body never names it is its own set, so the build returns
    the body rather than a definition no reference reaches beside a reference
    to it: equal to the body, rendered as it, and the same set.
    """
    for body in (int, [int], {"a": str}, union(int, str)):
        unnamed = recursive(lambda _t, body=body: body)
        assert unnamed == Validator(body)
        assert repr(unnamed) == repr(Validator(body))
    named = recursive(lambda t: union(int, [t]))
    assert repr(named).startswith("recursive(")
    # An inner fixpoint that never names the outer one is the outer body, so
    # the result is the inner fixpoint; one that names it makes the outer a
    # fixpoint too, whose values reach it through the inner.
    inner = recursive(lambda _t: recursive(lambda u: union(int, [u])))
    assert inner == recursive(lambda u: union(int, [u]))
    through = recursive(lambda t: recursive(lambda u: union(None, [u], {"next": t})))
    assert repr(through).startswith("recursive(lambda X: recursive(")
    assert through.is_valid({"next": [{"next": None}]})
    assert not through.is_valid({"next": 1})


_NESTED_LISTS = recursive(lambda t: [t])
_NESTED_LISTS_SPLIT = recursive(
    lambda t: union(
        Annotated[list[t], at.MaxLen(3)],  # ty: ignore[invalid-type-form]
        Annotated[list[t], at.MinLen(2)],  # ty: ignore[invalid-type-form]
    )
)


class _CarriesNestedLists(Protocol):
    x: _NESTED_LISTS  # ty: ignore[invalid-type-form]


class _CarriesNestedListsSplit(Protocol):
    x: _NESTED_LISTS_SPLIT  # ty: ignore[invalid-type-form]


class _Carrier:
    """A value of no kind the set reading names, carrying `x`."""

    def __init__(self, x: object) -> None:
        self.x = x


class _ListCarrier(list[int]):
    """A value of the list kind, carrying `x`: a protocol names no kind."""

    def __init__(self, x: object, items: list[int] | None = None) -> None:
        super().__init__(items or [])
        self.x = x


# THEORY: a-cut-reference-proves
def test_a_cut_beneath_an_attribute_record_refutes_no_value() -> None:
    """A protocol holds values of every kind, so a cut beneath one reaches them all.

    The two fields are one set, the second split over two length bounds, and a
    value carrying a nested list as `x` is in both protocols or neither. The
    list standing between the record and the cut says what `x` is and nothing
    of the kind of the value holding it, which may be a list itself.
    """
    plain = Validator(_CarriesNestedLists)
    split = Validator(_CarriesNestedListsSplit)
    for carried in ([], [[]], [[], []], [[], [], [], []], [[[], [], [], []]]):
        for carrier in (_Carrier(carried), _ListCarrier(carried)):
            assert plain.is_valid(carrier), carried
            assert split.is_valid(carrier), carried
    for carried in (1, [1], [[], 1]):
        for carrier in (_Carrier(carried), _ListCarrier(carried)):
            assert not plain.is_valid(carrier), carried
            assert not split.is_valid(carrier), carried
    assert _NESTED_LISTS.relation_to(_NESTED_LISTS_SPLIT) != "not_subset"
    assert plain.relation_to(split) != "not_subset"
    assert split.relation_to(plain) != "not_subset"


_LISTS_NOT_NONE = recursive(
    lambda t: intersection(
        union(Validator([]), Validator(list[t])),  # ty: ignore[invalid-type-form]
        complement(None),
    )
)


# THEORY: a-cut-reference-proves
@pytest.mark.parametrize(
    ("subject", "other", "witness"),
    [
        (_CarriesNestedLists, int, _Carrier([])),
        (_CarriesNestedLists, list[int], _Carrier([])),
        (anything, _CarriesNestedLists, 1),
        (_LISTS_NOT_NONE, str, []),
        (
            Validator(list[complement(_NESTED_LISTS)]),  # ty: ignore[invalid-type-form]
            Validator([]),
            [1],
        ),
        (
            intersection(_CarriesNestedLists, instance_of(_ListCarrier)),
            list[_CarriesNestedLists],
            _ListCarrier([], [1]),
        ),
    ],
    ids=[
        "protocol-int",
        "protocol-list",
        "anything-protocol",
        "meet",
        "complement",
        "list-subclass",
    ],
)
def test_a_value_below_every_cut_refutes_at_any_kind(
    subject: object, other: object, witness: object
) -> None:
    """The difference cut the other way lies inside the real one.

    Each subject holds a value with its reference taken as nothing, at a kind the
    cut reaches, and each supertype read with its reference taken as everything
    leaves that value out. So the value is a value of the real difference, and the
    relation refutes on it where the widened difference names nothing real. A list
    subclass carrying the attribute is a list of the meet whichever items it holds,
    so an item carrying none is what a list of carriers refuses.
    """
    held, outside = Validator(subject), Validator(other)
    assert held.is_valid(witness)
    assert not outside.is_valid(witness)
    assert held.relation_to(outside) == "not_subset"


# THEORY: a-cut-reference-proves
def test_a_value_of_a_kind_no_cut_reaches_refutes_a_fixpoint() -> None:
    """A refinement's outside is named beside a fixpoint of containers.

    The set reading unfolds a reference once and cuts it beneath the list, the
    mapping, the record or the tuple that holds it, which changes values of
    that kind alone: a value of the refinement's kind outside it is outside the
    fixpoint, and the relation says so. Where the subject's values are of the
    container's own kind, the cut reaches them, and an inclusion that holds is
    still proved.
    """
    shapes = {
        "list": lambda leaf: recursive(lambda t: union(leaf, [t])),
        "dict": lambda leaf: recursive(lambda t: union(leaf, {str: t})),
        "record": lambda leaf: recursive(lambda t: union(leaf, {"k": t})),
        "tuple": lambda leaf: recursive(
            lambda t: union(leaf, tuple[t, ...])  # ty: ignore[invalid-type-form]
        ),
    }
    rows = [
        (int, Annotated[int, at.Ge(0)], -1),
        (int, Annotated[int, at.MultipleOf(2)], 1),
        (str, Annotated[str, at.MinLen(1)], ""),
        (str, Annotated[str, Regex("a")], "b"),
        (float, Annotated[float, at.Ge(0)], -0.5),
        (bool, Literal[True], False),
    ]
    for name, fixpoint in shapes.items():
        for kind, leaf, witness in rows:
            supertype = fixpoint(leaf)
            assert Validator(kind).is_valid(witness)
            assert not supertype.is_valid(witness), (name, witness)
            answer = Validator(kind).relation_to(supertype)
            assert answer == "not_subset", (name, kind, leaf)
        assert Validator(list[str]).relation_to(shapes["list"](str)) == "subset"
        assert Validator(str).relation_to(fixpoint(str)) == "subset", name


def test_a_constant_inside_a_record_of_patterns_is_outside_its_complement() -> None:
    """A set inside `c` that holds a value is outside `¬c`, however `c` is proved.

    The record is the one JSON Schema means by an object of a
    named property and a property pattern, met with the JSON values, and `not`
    over it is its complement met with them again. The constant lies inside the
    record by a proof the structural rules do not make, and the refutation below
    the complement stands on the constant itself.
    """
    json_values = recursive(lambda j: union(None, bool, int, float, str, [j], {str: j}))
    key = intersection(str, Annotated[str, Regex("(?s:.*)(?:^v)(?s:.*)")])
    record = intersection(
        Validator({"foo?": json_values, key: json_values}), json_values
    )
    constant = Validator({"foo": Literal[1], "vroom": Literal[2]})
    assert constant.relation_to(record) == "subset"
    assert constant.relation_to(complement(record)) == "not_subset"
    assert (
        constant.relation_to(intersection(json_values, complement(record)))
        == "not_subset"
    )
    assert record.is_valid({"foo": 1, "vroom": 2})


def test_a_set_is_below_the_excluded_middle_of_a_set_it_meets() -> None:
    """`U <= B | (U & ~B)` holds for every `U` and every set `B`.

    The supertype is the one JSON Schema means by `anyOf
    [B, not B]`, `U` the JSON values, and it is decided by splitting `U` on `B`:
    the half inside `B` is below `B`, and the half outside it is the second
    member. With no recursion the split decides it alike, `B` holding a
    refinement met with `U`.
    """
    json_values = recursive(lambda j: union(None, bool, int, float, str, [j], {str: j}))
    two = Validator(Literal[2])
    assert (
        json_values.relation_to(union(two, intersection(json_values, complement(two))))
        == "subset"
    )
    flat = Validator(union(None, bool, int, float, str, list, dict))
    big = union(int, intersection(Annotated[float, at.Ge(2)], flat))
    assert flat.relation_to(union(big, intersection(flat, complement(big)))) == "subset"
    # One set short of the middle, and the half outside it is refuted.
    assert (
        flat.relation_to(union(big, intersection(str, complement(big)))) == "not_subset"
    )


def test_a_conditional_is_below_its_excluded_middle_split_twice_over() -> None:
    """`U <= X | (U & ~X)` for a conditional of JSON Schema.

    `if: {exclusiveMaximum: 0}, else: {multipleOf: 2}` is `(N & U) | (E & ~N & U)`,
    each keyword guarded by the values that are no number. The supertype negates
    two sets: the split on the first decides nothing, and asked of their parts its
    halves spend the steps the split on the second proves with, so every set's
    halves are asked of the rules and the sets first.
    """
    real = Annotated[float, at.Ge(-math.inf)]
    json_values = recursive(lambda j: union(None, bool, int, str, [j], {str: j}, real))
    no_number = complement(intersection(union(int, real), complement(bool)))

    def guarded(constraint: object) -> object:
        number = union(Annotated[float, constraint], Annotated[int, constraint])
        return union(intersection(number, complement(bool)), no_number)

    negative, even = guarded(at.Lt(0)), guarded(at.MultipleOf(2))
    conditional = union(
        intersection(negative, json_values),
        intersection(even, complement(negative), json_values),
    )
    middle = union(intersection(complement(conditional), json_values), conditional)
    assert json_values.relation_to(middle) == "subset"


# THEORY: semantic-subtyping
def test_a_subject_of_finitely_many_values_is_related_by_each() -> None:
    """A subject of constants is related by the membership of each of its values.

    The spelling is the one JSON Schema means by an array
    constant, a sequence of one item schema met with its length, nested: the
    tuple of a tuple of a tuple of `("1",)` holds no number, on the string at the
    bottom, which no rule reads through four exact lengths below tuples naming their
    first item apart. A predicate in the supertype is asked of the constant, as it is
    where the constant stands alone.
    """

    def one(item: object) -> Validator[Any]:
        return intersection(tuple[item, ...], Annotated[tuple[Any, ...], at.Len(1, 1)])  # ty: ignore[invalid-type-form]

    def some(item: object) -> object:
        return tuple[item, *tuple[item, ...]]  # ty: ignore[invalid-type-form]

    word = one(one(one(one(Literal["1"]))))
    numbers = Validator(some(some(some(some(int | float)))))
    assert word.relation_to(numbers) == "not_subset"
    assert not word.is_subtype_of(numbers)
    texts = Validator(some(some(some(some(str)))))
    assert word.relation_to(texts) == "subset"
    assert word.is_subtype_of(texts)
    for taken, answer in ((True, "subset"), (False, "not_subset")):
        checked = Annotated[str, at.Predicate(lambda _, taken=taken: taken)]
        assert word.relation_to(some(some(some(some(checked))))) == answer


def test_a_finite_subject_is_not_refuted_where_the_walk_stopped() -> None:
    """A value the walk stopped on is not put outside the supertype.

    `1` under twenty one-item tuples is a member of the fixpoint below, whose
    body admits every such nesting, but each level of it spends twenty meets of
    the walk's depth, so the walk passes the depth bound and stops. The bound
    past 120 bits leaves both deciders declining, so the relation reads the
    subject's one value, and a stop read as a refusal would answer
    `not_subset` for an inclusion that holds.
    """
    big = Annotated[int, at.Ge(2**130)]

    def body(placeholder: Validator) -> object:
        inner: object = placeholder
        for _ in range(20):
            inner = intersection(union(inner, int), complement(str))
        return union(Validator(tuple[inner]), int, big)  # ty: ignore[invalid-type-form]

    nested = recursive(body)
    subject: object = Literal[1]
    value: object = 1
    for _ in range(20):
        subject, value = tuple[subject], (value,)
    assert not nested.is_valid(value)
    assert Validator(subject).relation_to(nested) == "undecided"
    assert not Validator(subject).is_subtype_of(nested)


# THEORY: a-cut-reference-proves
def test_a_recursive_set_is_refuted_on_a_value_two_unfoldings_down() -> None:
    """The JSON values are outside the values whose lists hold at most two items.

    It is `{"maxItems": 2}` as JSON Schema means it, met with
    the JSON values. One unfolding cuts every list to the empty one, which the
    supertype holds; `[1, 1, 1]` lies two down, and the subject unfolded twice
    lies inside it, so the value refutes. The float leaf leaves out NaN.
    """
    real = Annotated[float, at.Ge(-math.inf)]
    json_values = recursive(lambda j: union(None, bool, int, real, str, [j], {str: j}))
    short = union(complement(list), Annotated[list, at.MaxLen(2)])
    assert json_values.relation_to(intersection(short, json_values)) == "not_subset"
    assert json_values.is_valid([1, 1, 1])
    assert not Validator(short).is_valid([1, 1, 1])


#: One link of a chain, and the value that has it.
_LINKS: dict[str, tuple[Callable[[Any], object], Callable[[object], object]]] = {
    "a record": (lambda t: {"next": t}, lambda v: {"next": v}),
    "a record of two keys": (
        lambda t: {"next": t, "at": int},
        lambda v: {"next": v, "at": 0},
    ),
    "a tuple": (lambda t: tuple[t], lambda v: (v,)),
}


# THEORY: recursive-subtyping
@pytest.mark.parametrize("step", [2, 3, 5, 9])
@pytest.mark.parametrize("link", _LINKS)
def test_a_fixpoint_lies_below_fixpoints_that_cover_it_between_them(
    link: str, step: int
) -> None:
    """The chains of each length modulo `step` hold every chain between them.

    With one of them left out a chain of that length is outside the rest, so a proof
    here is no reading of one branch and no hypothesis met before a link.
    """
    wrap, hold = _LINKS[link]

    def links(count: int, end: object) -> object:
        for _ in range(count):
            end = Validator(wrap(end))
        return end

    chain = recursive(lambda t: union(None, wrap(t)))
    lengths = [
        recursive(lambda t, start=start: union(links(start, None), links(step, t)))
        for start in range(step)
    ]
    assert chain.relation_to(union(*lengths)) == "subset"
    value: object = None
    for length in range(2 * step):
        held = [one.is_valid(value) for one in lengths]
        assert held == [start == length % step for start in range(step)]
        value = hold(value)
    for one in lengths:
        rest = union(*(other for other in lengths if other is not one))
        assert chain.relation_to(rest) == "not_subset"
        beside = intersection(chain, complement(one))
        assert beside.relation_to(rest) == "subset"
        assert beside.relation_to(nothing) == "not_subset"


# THEORY: lattice-theory, semantic-subtyping
def test_an_object_lies_below_its_split_by_a_keyword_of_one_property() -> None:
    """A property is short or it is not, so its object is one of the two objects.

    Each half is what JSON Schema means by a keyword: the
    property met with a guard, `~list | short`, or the guard's complement, and with the
    JSON values, a fixpoint. No value is in both halves, and with the second half short
    of one length the object holds a value of neither.
    """
    json_values = recursive(lambda j: union(None, bool, int, str, [j], {str: j}))
    short_list, long_list = Annotated[list, at.MaxLen(1)], Annotated[list, at.MinLen(3)]
    short_dict, long_dict = Annotated[dict, at.MaxLen(1)], Annotated[dict, at.MinLen(3)]
    sizes: list[tuple[object, object, object, object]] = [
        ([int], list, short_list, long_list),
        ([str], list, short_list, long_list),
        ({str: int}, dict, short_dict, long_dict),
    ]
    shapes: list[Callable[[object], object]] = [
        lambda part: {"d": part},
        lambda part: {"d?": part, str: json_values},
        lambda part: tuple[part, json_values],  # ty: ignore[invalid-type-form]
        lambda part: {"in": {"d": part}},
    ]
    for (items, kind, below, above), shape in itertools.product(sizes, shapes):
        guard, longer = (union(complement(kind), bound) for bound in (below, above))
        whole = Validator(shape(Validator(items)))
        short, long, gap = (
            Validator(shape(intersection(items, part, json_values)))
            for part in (guard, complement(guard), longer)
        )
        assert whole.relation_to(union(short, long)) == "subset"
        assert intersection(whole, complement(short)).relation_to(long) == "subset"
        assert intersection(whole, complement(long)).relation_to(short) == "subset"
        assert whole.relation_to(union(short, gap)) == "not_subset"


# THEORY: a-sequence-splits-across-a-union
@pytest.mark.parametrize(
    "shape",
    [
        lambda part, rest: {"d": part, Annotated[str, Regex("x-.*")]: rest},
        lambda part, rest: {
            "d?": part,
            "x": Annotated[int, at.Predicate(abs)],
            str: rest,
        },
        lambda part, rest: tuple[part, rest],
        lambda part, _: tuple[Annotated[int, at.Predicate(abs)], part],
        lambda part, _: Annotated[part, at.Predicate(callable)],
    ],
    ids=["a field", "beside a rule", "a position", "after a rule", "under a rule"],
)
def test_a_schema_is_below_the_union_cut_at_one_of_its_parts(
    shape: Callable[[object, object], object],
) -> None:
    """Two branches that differ in one part are one branch holding either there.

    Every other part is a fixpoint, a pattern's keys or a function's, which neither the
    split of the part nor the set representation reads, and the function is the same on
    both sides. Short of one half, a value of the whole is in no branch.
    """
    json_values = recursive(lambda j: union(None, bool, int, str, [j], {str: j}))
    whole, one, other, wider = (
        Validator(shape(part, json_values))
        for part in (union(int, str), Validator(int), Validator(str), union(int, None))
    )
    assert whole.relation_to(union(one, other)) == "subset"
    assert union(one, other).is_equivalent(whole)
    assert whole.relation_to(union(one, wider)) != "subset"


# THEORY: semantic-subtyping
@pytest.mark.parametrize(
    "under",
    [
        lambda schema: schema,
        lambda schema: Validator({"beside": schema}),
        lambda schema: Validator([schema]),
        lambda schema: Validator({str: schema}),
        lambda schema: Validator(
            tuple[schema, json_value]  # ty: ignore[invalid-type-form]
        ),
    ],
    ids=["alone", "a field", "items", "values", "a position"],
)
def test_a_container_is_below_the_union_its_part_is_below(
    under: Callable[[Validator], Validator],
) -> None:
    """What one branch leaves out of the part, another holds, met with the JSON values.

    The part is a mapping, a word or a number, cut in two by a name, a pattern or a
    bound. Where the second branch holds less than was left out, a part it lacks is in
    neither.
    """
    counts = Validator({str: int})
    cuts: list[tuple[object, object, object]] = [
        (counts, {"k": int, str: object}, {"k": Literal[1], str: object}),
        (str, Annotated[str, Regex("a|b")], Literal["a"]),
        (int, Annotated[int, at.Ge(0)], Annotated[int, at.Ge(1)]),
    ]
    for whole, cut, smaller in cuts:
        left_out = intersection(whole, complement(cut))
        held, short = (intersection(whole, part, json_value) for part in (cut, smaller))
        part = under(Validator(whole))
        assert part.relation_to(under(union(left_out, held))) == "subset"
        assert part.relation_to(under(union(left_out, short))) == "not_subset"


# THEORY: a-sequence-is-a-language
def test_a_list_of_either_is_outside_the_lists_of_each() -> None:
    """`[1, "a"]` is in neither list, whatever holds the lists and beside a fixpoint.

    A list of one item at most mixes no two, and is in one of them.
    """
    json_values = recursive(lambda j: union(None, bool, int, str, [j], {str: j}))

    def lists(item: object, *bounds: object) -> Validator:
        items = Validator([{"k": item, str: json_values}])
        for bound in bounds:
            items = Validator(Annotated[items, bound])  # ty: ignore[invalid-type-form]
        return Validator({"l": items, str: json_values})

    either = union(int, str)
    for bounds in [(), (at.MinLen(1),), (at.MaxLen(2),), (at.MinLen(2), at.MaxLen(9))]:
        split = union(lists(int, *bounds), lists(str, *bounds))
        assert lists(either, *bounds).relation_to(split) == "not_subset"
    short = at.MaxLen(1)
    split = union(lists(int, short), lists(str, short))
    assert lists(either, short).relation_to(split) == "subset"


# THEORY: a-sequence-is-a-language, a-set-is-a-powerset
@pytest.mark.parametrize(
    "of",
    [
        lambda part: list[part],
        lambda part: tuple[part, ...],
        lambda part: set[part],
        lambda part: frozenset[part],
        lambda part: dict[str, part],
    ],
    ids=["list", "tuple", "set", "frozenset", "dict"],
)
def test_a_container_is_below_its_kind_cut_by_length(
    of: Callable[[object], object],
) -> None:
    """Whatever the items are, two bounds that name every length hold the container."""
    json_values = recursive(lambda j: union(None, bool, int, str, [j], {str: j}))
    odd = Annotated[int, at.Predicate(lambda value: value % 2 == 1)]
    word = intersection(json_values, str)
    rest = intersection(json_values, complement(str))

    def sized(part: object, *bounds: object) -> Validator:
        items = Validator(of(part))
        for bound in bounds:
            items = Validator(Annotated[items, bound])  # ty: ignore[invalid-type-form]
        return items

    for part in (json_values, odd, int, dt.date, union(int, str)):
        cut = union(sized(part, at.Len(1, 1)), sized(part, at.Len(2, 3)))
        assert sized(part, at.Len(1, 3)).relation_to(cut) == "subset"
        open_ended = union(sized(part, at.MaxLen(1)), sized(part, at.MinLen(2)))
        assert sized(part).relation_to(open_ended) == "subset"
        gap = union(sized(part, at.MaxLen(1)), sized(part, at.MinLen(3)))
        assert sized(part).relation_to(gap) != "subset"
    one = at.MaxLen(1)
    split = union(sized(word, one), sized(rest, one))
    assert sized(json_values, one).relation_to(split) == "subset"
    two = at.MaxLen(2)
    split = union(sized(word, two), sized(rest, two))
    assert sized(json_values, two).relation_to(split) != "subset"


# THEORY: a-set-is-a-powerset
@pytest.mark.parametrize(
    "of",
    [
        lambda part: list[part],
        lambda part: tuple[part, ...],
        lambda part: set[part],
        lambda part: frozenset[part],
        lambda part: dict[str, part],
        lambda part: dict[part, str],
    ],
    ids=["list", "tuple", "set", "frozenset", "values", "keys"],
)
def test_a_container_of_nothing_is_the_empty_one(
    of: Callable[[object], object],
) -> None:
    """A container nothing can be a member of is the empty one of its kind."""
    none = intersection(tuple[int], tuple[str])
    container = Validator(of(none))
    the_empty = Validator(Annotated[of(int), at.MaxLen(0)])  # ty: ignore[invalid-type-form]
    assert container.relation_to(the_empty) == "subset"
    assert the_empty.relation_to(container) == "subset"
    assert intersection(container, complement(the_empty)).is_empty()
    one_long = Validator(Annotated[of(int), at.MinLen(1)])  # ty: ignore[invalid-type-form]
    assert container.relation_to(one_long) == "not_subset"


# THEORY: semantic-subtyping
@pytest.mark.parametrize(
    "under",
    [
        lambda schema: schema,
        lambda schema: Validator({"beside": schema}),
        lambda schema: Validator([schema]),
        lambda schema: Validator({str: schema}),
    ],
    ids=["alone", "a field", "items", "values"],
)
def test_what_is_left_of_a_set_lies_below_the_rest_of_its_cover(
    under: Callable[[Validator], Validator],
) -> None:
    """`s` less `a` is below `b` where `s` is below `a | b`, beside the JSON values.

    An open object of JSON Schema holds any JSON value under every
    other key, a fixpoint the set representation cuts, so the difference is read by its
    parts.
    """
    json_values = recursive(lambda j: union(None, bool, int, str, [j], {str: j}))
    low, high = Annotated[int, at.Le(5)], Annotated[int, at.Gt(5)]
    shapes: list[Callable[[object], object]] = [
        lambda part: {"d": part, str: json_values},
        lambda part: {"d?": part, str: json_values},
        lambda part: tuple[part, json_values],  # ty: ignore[invalid-type-form]
        lambda part: union({"d": part, str: json_values}, complement(dict)),
    ]
    for shape in shapes:
        whole, one, other = (Validator(shape(part)) for part in (int, low, high))
        for less, rest in ((one, other), (other, one)):
            left = intersection(whole, complement(less))
            assert under(left).relation_to(under(rest)) == "subset"
            assert intersection(left, complement(rest)).is_empty()
            assert not left.is_empty()
        short = Validator(shape(Annotated[int, at.Gt(6)]))
        left = intersection(whole, complement(one))
        assert under(left).relation_to(under(short)) == "not_subset"
