"""Adversarial inputs meet their resource bounds instead of exhausting one.

A validator processes untrusted values, so every recursive walk and every
error-reporting probe is bounded by a gated limit rather than the input. These
tests drive each pathological shape and assert the bound engages: the operation
terminates with a graceful verdict or a specific error code, never a native
stack overflow, a Python ``RecursionError``, or an unbounded hang. The limits
themselves are:

- schema build recursion (deeply nested annotation),
- value-walk recursion (deeply nested value, on both the object and JSON paths),
- the object-identity loop guard (a value that contains itself),
- the closest-branch probe cap (error reporting over a wide union).

Worst-case *timing* on these shapes is recorded by ``benches/bench_adversarial``;
here the guarantee is that the guard fires, which is what keeps a hostile input
from turning into denial of service. Union width is part of the developer-written
schema, not untrusted input, so the bounds here are about the value, not the
schema's declared size.
"""

from __future__ import annotations

import itertools
import json
import subprocess
import sys
import sysconfig
import textwrap
import time
import types
from typing import TYPE_CHECKING, Annotated, Any, Literal, Protocol, TypedDict

import annotated_types
import pytest
from annotated_types import MultipleOf

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

from valgebra import (
    Regex,
    ValidationError,
    Validator,
    complement,
    intersection,
    recursive,
    union,
)
from valgebra._valgebra import (
    MAX_DEFINITIONS,
    MAX_SCHEMA_DEPTH,
    MAX_SCHEMA_NODES,
    _debug_build,
)


def _run_construction_loop(body: str) -> subprocess.CompletedProcess[str]:
    """Run a schema-construction loop in a fresh interpreter.

    The loop must raise ``ValueError`` once a construction bound trips. Running
    it in a subprocess turns a native stack overflow or memory blow-up into a
    non-zero exit code the caller can assert against, instead of taking the whole
    test session down with it.
    """
    program = textwrap.dedent(
        """
        from valgebra import Validator, union, intersection, complement, recursive
        _BOUND_MESSAGES = ("too deep", "too many", "too large")
        try:
        {body}
        except ValueError as exc:
            assert any(m in str(exc) for m in _BOUND_MESSAGES)
            print("RAISED")
        else:
            print("NO ERROR")
        """
    ).format(body=textwrap.indent(textwrap.dedent(body), "    "))
    return subprocess.run(  # noqa: S603 -- fixed interpreter, in-repo program
        [sys.executable, "-c", program],
        capture_output=True,
        text=True,
        encoding="locale",
        timeout=120,
        check=False,
    )


def _nested_annotation(depth: int) -> object:
    schema: object = int
    for _ in range(depth):
        schema = list[schema]  # type: ignore[valid-type]
    return schema


def _nested_value(depth: int) -> object:
    value: object = 0
    for _ in range(depth):
        value = [value]
    return value


# BOUND: MAX_BUILD_DEPTH
def test_build_depth_guard_rejects_an_overdeep_schema() -> None:
    # A reasonably nested annotation compiles; one past the build-depth guard is
    # rejected at compile time with a clean exception, not a stack overflow.
    assert Validator(_nested_annotation(50)).is_valid(_nested_value(50))
    # One bound and one type: an annotation nested past it raises the
    # `ValueError` a schema built past it raises, at the bound and past it.
    for levels in (MAX_SCHEMA_DEPTH, MAX_SCHEMA_DEPTH + 1, 1000):
        with pytest.raises(ValueError, match="schema nesting is too deep"):
            Validator(_nested_annotation(levels))


def _compose_in_a_loop(compose: Callable[[object], object]) -> None:
    schema: object = Validator(int)
    for _ in range(1000):
        schema = compose(schema)


@pytest.mark.parametrize(
    "compose",
    [
        lambda s: Validator([s]) | str,
        lambda s: union(Validator([s]), str),
        lambda s: intersection(Validator([s]), str),
        lambda s: complement(Validator([s])),
    ],
)
def test_composition_depth_guard_rejects_unbounded_nesting(
    compose: Callable[[object], object],
) -> None:
    # Each combinator call grows the schema by one nesting level. Past the
    # depth guard the call raises a clean ValueError instead of letting the next
    # clone, decision, or render walk overflow the native stack. Every combinator
    # family — the `|` operator, union, intersection, and complement — is bounded
    # the same way.
    #
    # Each step wraps the subject in a list first, because a *repeated* join or
    # meet of the same two members does not grow at all: a schema is built in the
    # lattice normal form, so `s | str` twice is `s | str`. That is the subject of
    # the test below, and it is why the growing shape here has to be one the
    # normal form keeps.
    with pytest.raises(ValueError, match="too deep"):
        _compose_in_a_loop(compose)


def test_a_repeated_composition_does_not_grow() -> None:
    # Idempotence, the identities and the complement laws are settled where the
    # schema is built, so a loop that re-applies the same step reaches a fixed
    # point instead of a bound. There is nothing to guard, which is a better
    # answer than guarding it: the set stops growing, so the schema does.
    v = Validator(int)
    for _ in range(1000):
        v = v | str
    assert v == Validator(int) | str

    v = Validator(int)
    for _ in range(1000):
        v = union(v, v)
    assert v == Validator(int)

    # `~~A` is `A`, so complementing in a loop oscillates between two shapes.
    v = Validator(int)
    for _ in range(1000):
        v = complement(v)
    assert v == Validator(int)  # an even count cancels away entirely
    assert repr(complement(v)) == "complement(int)"


@pytest.mark.parametrize(
    ("door", "loop"),
    [
        ("constructor list literal", "v = Validator([v])"),
        ("constructor list[...]", "v = Validator(list[v])"),
        ("union operator", "v = Validator([v]) | str"),
        ("complement of a list", "v = complement(Validator([v]))"),
        ("recursive body", "v = recursive(lambda s, prev=v: [prev, s])"),
    ],
)
def test_every_construction_door_rejects_unbounded_depth(door: str, loop: str) -> None:
    # The depth guard lives at schema construction, not only at the combinators,
    # so no public way of growing a schema in a loop can overflow the stack. Each
    # door is driven past the bound in a subprocess; a clean ValueError exits 0,
    # a native stack overflow would exit with a signal.
    result = _run_construction_loop(
        f"v = Validator(int)\nfor _ in range(50_000):\n    {loop}"
    )
    assert result.returncode == 0, f"{door}: crashed with rc={result.returncode}"
    assert "RAISED" in result.stdout, f"{door}: {result.stdout} {result.stderr}"


def test_self_combination_rejects_before_exhausting_memory() -> None:
    # Combining a validator with two *different* growing copies of itself doubles
    # its node count each step while its depth barely grows, so only the
    # node-count bound catches it. The subprocess must reject cleanly, never OOM.
    # `union(v, v)` is `v`, so the two copies have to differ for the count to
    # double at all.
    result = _run_construction_loop(
        "v = Validator(int)\n"
        "for _ in range(60):\n"
        "    v = union(Validator([v]), Validator({'k': v}))"
    )
    assert result.returncode == 0, f"crashed with rc={result.returncode}"
    assert "RAISED" in result.stdout, f"{result.stdout} {result.stderr}"


class _Endless(annotated_types.GroupedMetadata):
    """A grouped marker whose constraints never end."""

    def __iter__(self) -> Iterator[object]:
        return itertools.repeat(annotated_types.Ge(0))


class _Protocol(Protocol):
    x: int


def _endless_protocol() -> object:
    _Protocol.__protocol_attrs__ = itertools.repeat("x")  # ty: ignore[missing-attribute]
    return _Protocol


def _endless_fields() -> object:
    class Pair(tuple):  # noqa: SLOT001 -- a named tuple's own shape
        _fields = itertools.repeat("a")
        __annotations__ = {"a": int}

    return Pair


def _endless_required_keys() -> object:
    class Keys(TypedDict):
        a: int

    Keys.__required_keys__ = itertools.repeat("b")  # ty: ignore[invalid-assignment]
    return Keys


@pytest.mark.parametrize(
    "spelling",
    [
        lambda: Annotated[int, _Endless()],
        _endless_protocol,
        _endless_fields,
        _endless_required_keys,
    ],
    ids=[
        "a marker group",
        "a protocol's members",
        "a named tuple's fields",
        "a TypedDict's required keys",
    ],
)
def test_an_iterable_that_never_ends_is_refused_at_the_node_bound(
    spelling: Callable[[], object],
) -> None:
    """What a marker or a class yields is read as far as a schema holds nodes.

    The frontend holds what it reads, so a group, a protocol's member list, a
    named tuple's fields or a `TypedDict`'s required keys that never end were
    read until memory ended, or, asked by `in` for a name they never yield,
    never answered.
    """
    if spelling is _endless_protocol and sys.version_info < (3, 12):
        pytest.skip("protocol members are read from the class body below 3.12")
    with pytest.raises(ValueError, match="schema is too large"):
        Validator(spelling())


def test_a_marker_group_at_the_node_bound_builds_and_one_past_is_refused() -> None:
    """A group of as many markers as a schema holds nodes is read whole."""

    class Group(annotated_types.GroupedMetadata):
        def __init__(self, count: int) -> None:
            self.count = count

        def __iter__(self) -> Iterator[object]:
            return itertools.repeat(annotated_types.Ge(0), self.count)

    assert Validator(Annotated[int, Group(MAX_SCHEMA_NODES)]).is_valid(0)
    with pytest.raises(ValueError, match="schema is too large"):
        Validator(Annotated[int, Group(MAX_SCHEMA_NODES + 1)])


def test_a_validator_named_in_an_annotation_is_held_at_the_nodes_its_root_spans() -> (
    None
):
    """Two halves of the node bound named in one tuple are refused as it is read.

    The frontend holds a validator it composes at the nodes its root spans, so
    the descent after the second half finds the bound passed and refuses; a
    count of none would leave the refusal to the measure of the finished
    validator, which names the nodes it spans.
    """
    half = Validator(Literal[tuple(range(MAX_SCHEMA_NODES // 2))])  # ty: ignore[invalid-type-form]
    with pytest.raises(ValueError, match="reading this annotation counts"):
        Validator(tuple[half, half, int])  # ty: ignore[invalid-type-form]


def test_chained_definitions_reject_before_overflowing_render() -> None:
    # A chain of distinct recursive definitions is invisible to the per-tree depth
    # measure (a Ref is a leaf) but overflows the render/decision walk one frame
    # per link, so the definition-count bound is what catches it.
    result = _run_construction_loop(
        "v = Validator(int)\n"
        "for _ in range(50_000):\n"
        "    v = recursive(lambda s, prev=v: [prev, s])"
    )
    assert result.returncode == 0, f"crashed with rc={result.returncode}"
    assert "RAISED" in result.stdout, f"{result.stdout} {result.stderr}"


def test_a_schema_at_the_depth_limit_still_works() -> None:
    # A schema right at the depth limit still builds, validates, decides
    # emptiness, and reprs without a crash: the guard rejects only past the bound,
    # not at it. The limit is imported, not hard-coded, so it cannot silently
    # drift away from the tested edge.
    deep = Validator(int)
    for _ in range(MAX_SCHEMA_DEPTH - 1):
        deep = Validator([deep])
    assert deep.is_valid(_nested_value(MAX_SCHEMA_DEPTH - 1))
    assert not deep.is_empty()
    assert isinstance(repr(deep), str)
    # One more step crosses the bound and is rejected.
    with pytest.raises(ValueError, match="too deep"):
        Validator([deep])


def _a_predicate_built_while_reading() -> Callable[[object], bool]:
    """Build a validator sixty lists deep, from inside an annotation.

    The frontend evaluates the annotation that names this call, so the build
    here begins while the build reading that annotation is still open.
    """
    return Validator(_nested_annotation(60)).is_valid


def test_a_build_begun_inside_a_build_counts_only_its_own_depth() -> None:
    """A validator built while another build runs is measured on its own.

    A record eighty lists down whose field's predicate is a validator sixty
    lists deep: each schema is well within the depth bound, and the two
    together are past it. The inner build is a build of its own, so it starts
    from no depth rather than from the outer one's.
    """

    class Record(TypedDict):
        value: Annotated[object, _a_predicate_built_while_reading()]

    schema: object = Record
    value: object = {"value": _nested_value(60)}
    for _ in range(80):
        schema = list[schema]  # type: ignore[valid-type]
        value = [value]
    assert Validator(schema).is_valid(value)


def test_the_definition_bound_admits_its_own_number_and_refuses_one_past() -> None:
    """The bound is `more than MAX_DEFINITIONS`, at the number itself and past it.

    A bound stated as a limit has two edges and only one of them is a refusal.
    Nothing drove either: the suite built chains far past the number, where a
    comparison off by one still refuses, so a bound reading `>=` -- which would
    refuse the largest schema a caller is promised -- or `==` -- which would
    admit everything above it -- passed unnoticed. Both edges are asked here.
    """

    def chain(links: int) -> object:
        # Distinct recursive definitions, which is what the bound counts: each
        # `recursive` call adds one, and nesting them keeps the depth small.
        schema: object = recursive(lambda t: union(None, [t]))
        for _ in range(links - 1):
            inner = schema
            schema = recursive(lambda t, inner=inner: union(inner, [t]))
        return schema

    # The number itself is the largest a caller is promised, and it builds.
    assert Validator(chain(MAX_DEFINITIONS)).is_valid(None)
    # One past it is refused, by the message that names the bound.
    with pytest.raises(ValueError, match="too many recursive definitions"):
        Validator(chain(MAX_DEFINITIONS + 1))


def test_a_chain_naming_each_link_twice_builds_at_the_bound() -> None:
    """Each link names the one before it twice, outside any constructor.

    The contractivity check enters each definition once, so the largest chain
    a caller is promised builds in time linear in its links; walked once per
    path it is 2^127 walks. The mechanism is held in the core, by
    `a_definition_is_entered_once_however_many_paths_reach_it`, which fails at
    once on a short chain rather than running this one out.
    """
    schema: object = list[int]
    for _ in range(MAX_DEFINITIONS - 1):
        # Construction folds no absorption, so `before & (before | None)`
        # holds the link before twice.
        schema = recursive(
            lambda t, before=schema: union(
                list[t],  # ty: ignore[invalid-type-form]
                intersection(before, union(before, None)),
            )
        )
    validator = Validator(schema)
    assert validator.is_valid([[]])
    assert not validator.is_valid(["a"])
    # A failure above would print the validator: each link once, not once per path.
    assert len(repr(validator)) < 100 * MAX_DEFINITIONS


def test_the_published_bounds_are_positive() -> None:
    # The bounds a caller sizes schemas against are exported and sane.
    assert MAX_SCHEMA_DEPTH > 0
    assert MAX_DEFINITIONS > 0
    assert MAX_SCHEMA_NODES > MAX_SCHEMA_DEPTH


# BOUND: MAX_RECURSION_DEPTH
def test_deeply_nested_object_hits_the_recursion_limit() -> None:
    schema = Validator(recursive(lambda j: union(int, [j])))
    deep = _nested_value(5000)
    # is_valid swallows the bound as a non-membership; validate names it.
    assert not schema.is_valid(deep)
    with pytest.raises(ValidationError) as info:
        schema.validate(deep)
    assert info.value.code == "recursion_limit"


def test_a_deep_body_reaches_the_walk_bound_rather_than_the_stack() -> None:
    # The walk descends one native frame per level, and a recursive definition
    # descends its whole body once per level of the value: the frames a value can
    # demand are the *product* of the unfolding bound and the body's depth, not
    # either alone. A body 60 records deep unfolded 127 times asks for thousands
    # of frames, which is a bound the walk holds rather than a stack it exhausts.
    body_depth, unfoldings = 60, 127

    def wrap(inner: object, levels: int) -> object:
        for _ in range(levels):
            inner = {"c": inner}
        return inner

    schema = Validator(recursive(lambda j: union(None, wrap(j, body_depth))))
    value: object = None
    for _ in range(unfoldings):
        value = wrap(value, body_depth)

    assert not schema.is_valid(value)
    with pytest.raises(ValidationError) as info:
        schema.validate(value)
    assert info.value.code == "recursion_limit"


# Each body puts a union of scalars one level under the record that recurses,
# so some depth of the value sets that union at the walk's bound.
_UNION_AT_THE_BOUND = {
    "a field": (
        recursive(lambda t: {"a?": {"x": {"y": t}}, "b": int | str}),
        lambda leaf: leaf,
    ),
    "a mapping's value": (
        recursive(lambda t: {"a?": {"x": {"y": t}}, "b": {str: int | str}}),
        lambda leaf: {"k": leaf},
    ),
}


@pytest.mark.parametrize("where", sorted(_UNION_AT_THE_BOUND))
def test_a_complement_admits_no_member_at_any_depth(where: str) -> None:
    """A union of scalars at the walk's bound stops, as a scalar there does.

    The union's fast path asks each scalar branch its type test, and a `false`
    where no level is left would be a decided refusal, which a complement
    reads as the value being outside, and admits it. So a value the schema
    admits at the top would be admitted by its complement too, one level
    deeper, and every value nested past the bound admitted by the complement
    though the schema's walk stops on it. Every depth across the bound is
    asked, since where the union lands is a property of the body: a level of
    nesting is four of the walk's, so a hundred and forty pass both the walk's
    bound and the unfolding bound.
    """
    schema, spell = _UNION_AT_THE_BOUND[where]
    outside = complement(schema)
    admitted = []
    for depth in range(140):
        value: object = {"b": spell(1)}
        for _ in range(depth):
            value = {"a": {"x": {"y": value}}, "b": spell(1)}
        if outside.is_valid(value):
            admitted.append(depth)
    assert not admitted, f"the complement admitted a member at depths {admitted[:5]}"


def test_a_recursive_meet_of_records_is_decided_rather_than_overflowing() -> None:
    # The key both records require names the fixpoint, so deciding the meet
    # asks the meet of the key's types, and that unfolds the fixpoint into the
    # same meet. The decision reads the second unfolding as the cycle it is. A
    # child process, because the failure this guards is the stack giving out,
    # and that takes the interpreter with it.
    program = textwrap.dedent(
        """
        from valgebra import Validator, intersection, recursive, union
        def meet(t):
            return intersection({"a": union(t, int)}, {"a": union(t, str)})
        node = Validator(recursive(meet))
        print(node.is_empty(), node.is_subtype_of(int))
        """
    )
    result = subprocess.run(  # noqa: S603 -- fixed interpreter, in-repo program
        [sys.executable, "-c", program],
        capture_output=True,
        text=True,
        encoding="locale",
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    # The meet holds no finite value, so any answer either gives is sound: the
    # claim is that both finish.
    assert len(result.stdout.split()) == 2, result.stdout


#: The stack a thread validating deep values needs, as the limits page states
#: it: 1 MiB, the least any thread CPython creates has. The release smoke runs
#: this file on every wheel it loads, the releases between the suite's ends
#: included, which is where the figure is held. An
#: unoptimized build spends several times a release build's stack a level --
#: its explaining walk of a refused value at the bound needs 2 MiB -- and no
#: wheel is one.
_THREAD_STACK = (4 if _debug_build else 1) * 1024 * 1024


def _on_a_thread(program: str) -> subprocess.CompletedProcess[str]:
    """Run `program`'s `run` in a fresh interpreter, on a thread of that stack.

    A child process, because the failure this guards is the stack giving out,
    and that takes the interpreter with it. `run` prints what it found, so a
    thread that raised -- which leaves the process's return code at 0 -- is
    caught by its missing output.
    """
    source = textwrap.dedent(program) + textwrap.dedent(
        f"""
        import threading
        threading.stack_size({_THREAD_STACK})
        worker = threading.Thread(target=run)
        worker.start()
        worker.join()
        """
    )
    return subprocess.run(  # noqa: S603 -- fixed interpreter, in-repo program
        [sys.executable, "-c", source],
        capture_output=True,
        text=True,
        encoding="locale",
        timeout=300,
        check=False,
    )


# BOUND: DIFFERENCE_DEPTH
def test_the_deepest_search_fits_the_documented_stack() -> None:
    """A value outside the supertype is searched for to its bound on a 1 MiB thread.

    Each subject holds what is no chain, under so many containers: a value of it is
    found where the bound allows them, and the pair is undecided past it. A
    record beside a catch-all clause is the widest frame the search has.
    """
    result = _on_a_thread(
        """
        from valgebra import Validator, complement, recursive, union

        shapes = {
            "records": lambda t: {"next": t},
            "maps": lambda t: {"next": t, str: int},
            "tuples": lambda t: tuple[t],
        }

        def run():
            for name, wrap in shapes.items():
                chain = recursive(lambda t: union(None, wrap(t)))
                answers = []
                for links in (20, 60):
                    subject = complement(chain)
                    for _ in range(links):
                        subject = Validator(wrap(subject))
                    answers.append(subject.relation_to(chain))
                print(name, *answers, flush=True)
        """
    )
    assert result.returncode == 0, result.stderr[-400:]
    for name in ("records", "maps", "tuples"):
        assert f"{name} not_subset undecided" in result.stdout, result.stdout


# BOUND: MAX_WALK_DEPTH
def test_the_deepest_walk_fits_the_documented_stack() -> None:
    """Every walk up to the depth bound runs on a 1 MiB thread.

    The smallest recursive body, whose unfolding bound refuses first, and a
    body of three records, which meets the walk's own bound first. For each:
    the deepest member, a value refused at the deepest level under the bound,
    whose explaining walk is the dearest there is, and a value past the bound.
    The profile-guided wheel needed 1.5 MiB for these at a bound of 512.
    """
    result = _on_a_thread(
        """
        from valgebra import ValidationError, Validator, recursive, union

        def wrapped(levels, leaf, wrap):
            for _ in range(levels):
                leaf = wrap(leaf)
            return leaf

        def code(schema, value):
            try:
                schema.validate(value)
            except ValidationError as error:
                return error.code
            return "member"

        shapes = {
            "lists": (recursive(lambda t: union(int, [t])), lambda v: [v]),
            "records": (
                recursive(lambda t: union(int, {"a": {"b": {"c": t}}})),
                lambda v: {"a": {"b": {"c": v}}},
            ),
        }

        def run():
            for name, (schema, wrap) in shapes.items():
                schema = Validator(schema)
                first = next(
                    n for n in range(1, 400)
                    if not schema.is_valid(wrapped(n, 0, wrap))
                )
                print(
                    name,
                    schema.is_valid(wrapped(first - 1, 0, wrap)),
                    code(schema, wrapped(first - 1, "leaf", wrap)),
                    code(schema, wrapped(first + 20, 0, wrap)),
                )
            lists = Validator(shapes["lists"][0])
            print("document", lists.is_valid_json("[" * 127 + "0" + "]" * 127))
        """
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        "lists True union_error recursion_limit",
        "records True union_error recursion_limit",
        "document True",
    ], result.stderr


# BOUND: ROOM_RESERVE
@pytest.mark.skipif(
    sys.implementation.name != "pypy",
    reason="PyPy alone sizes the stack its C-API calls may use by the recursion limit",
)
def test_a_walk_under_a_lowered_recursion_limit_stops_where_pypy_has_room() -> None:
    """On PyPy a deep walk under a lowered recursion limit answers.

    PyPy sizes the stack its C-API calls may use by the recursion limit, so
    under a lowered one a walk reaches it before its own bounds, and a call past
    it ended the process. The walk asks PyPy's stack check, spends the bytes a
    yes leaves (`LEFT_PER_LIMIT`) and keeps `ROOM_RESERVE` of them below itself,
    asking first once it is `ROOM_STEP` below its entry and descending to a
    question below it a `ROOM_GRAIN` at a time; where there is no room it
    refuses at `recursion_limit`.

    In a child interpreter under every limit from the limits page's floor of 37
    to 64, and under 200, a list nested five deep and a mapping nested twice are
    still members, ones nested 1,600 deep are not, and validating those raises
    an exception the caller catches: the walk's `ValidationError`, or the
    `RecursionError` the explaining walk's rendering raises. How deep a shallow
    mapping may go is the architecture's: at 37 x86-64 admits five levels and
    aarch64 four. Explaining a JSON value twelve lists deep against a JSON
    fixpoint finishes too.

    The walks are run again from a caller already some calls deep, Python's and
    C's, since what runs out is a stack the limit sizes and a question is safe
    or not by where it lands: a walk that asked a reserve below its entry passed
    from the top of a program and ended the process from eight calls down.
    """
    program = textwrap.dedent(
        """
        import sys
        from valgebra import ValidationError, Validator, recursive, union

        lists = Validator(recursive(lambda t: union(int, [t])))
        maps = Validator(recursive(lambda t: union(int, {str: t})))
        json = Validator(
            recursive(lambda j: union(None, bool, int, str, float, [j], {str: j}))
        )
        value = 0
        mapped = 0
        for _ in range(1600):
            value = [value]
            mapped = {"k": mapped}
        shallow = [[[[[0]]]]]
        shallow_map = {"k": {"k": 0}}
        nested = None
        for _ in range(12):
            nested = [nested]
        sys.setrecursionlimit(int(sys.argv[1]))
        print(lists.is_valid(shallow), lists.is_valid(value))
        try:
            lists.validate(value)
        except (ValidationError, RecursionError):
            print("raised")
        print(maps.is_valid(shallow_map), maps.is_valid(mapped))
        try:
            maps.validate(mapped)
        except (ValidationError, RecursionError):
            print("raised")
        try:
            json.validate(nested)
        except (ValidationError, RecursionError):
            pass
        print("explained")

        def walk():
            for schema, deep in ((lists, value), (maps, mapped)):
                assert schema.is_valid(deep) is False
                try:
                    schema.validate(deep)
                except (ValidationError, RecursionError):
                    pass
            try:
                json.validate(nested)
            except (ValidationError, RecursionError):
                pass

        def from_python(calls):
            return from_python(calls - 1) if calls else walk()

        def from_c(calls):
            return list(map(from_c, [calls - 1])) if calls else walk()

        for calls in range(10):
            for start in (from_python, from_c):
                try:
                    start(calls)
                except RecursionError:
                    pass
        print("started")
        """
    )
    for limit in (*range(37, 65), 200):
        result = subprocess.run(  # noqa: S603 -- fixed interpreter, in-repo program
            [sys.executable, "-c", program, str(limit)],
            capture_output=True,
            text=True,
            encoding="locale",
            timeout=120,
            check=False,
        )
        why = (limit, result.stderr[-400:])
        assert result.returncode == 0, why
        assert result.stdout.split() == [
            "True",
            "False",
            "raised",
            "True",
            "False",
            "raised",
            "explained",
            "started",
        ], why


# BOUND: MAX_WALK_DEPTH
def test_a_value_past_the_walk_bound_names_the_bound() -> None:
    """A value refused at the walk's own bound says how deep the bound is.

    The body of three records meets the walk's bound before the unfolding
    bound, so the refusal is the walk's: `recursion_limit`, expecting a value
    the walk checks within its 384 levels of descent, which the body spends
    faster than the value deepens, so they run out 230 levels into the value.
    A level refused for the interpreter's stack, as PyPy's check refuses one
    under a lowered limit, names the stack instead, since the value need not
    be that deep.
    """
    records = Validator(recursive(lambda t: union(int, {"a": {"b": {"c": t}}})))
    value: object = 0
    for _ in range(200):
        value = {"a": {"b": {"c": value}}}
    with pytest.raises(ValidationError) as info:
        records.validate(value)
    assert [(e["code"], e["expected"]) for e in info.value.errors] == [
        (
            "recursion_limit",
            (
                "a value the walk checks within 384 levels of descent, which run "
                "out 230 levels into the value"
            ),
        )
    ]


#: Whether the interpreter links musl, where no check stops a re-entering
#: predicate: before 3.14 the walk reads no stack there, since musl gives the
#: main thread the stack mapped so far, and there 3.15.2's own check ends in a
#: segmentation fault on a thread of 128 KiB.
_musl = "musl" in (sysconfig.get_config_var("HOST_GNU_TYPE") or "")


# BOUND: CALL_OUT_RESERVE
@pytest.mark.skipif(
    sys.implementation.name == "pypy",
    reason="PyPy ends a re-entering chain in its own stack check (boundaries.md)",
)
@pytest.mark.skipif(_musl, reason="on musl no check stops the chain (boundaries.md)")
def test_a_predicate_reentering_its_validator_raises_rather_than_crashing() -> None:
    """A predicate calling its own validator ends in `RecursionError`.

    Each call re-enters the walk with nothing between two of them that
    CPython 3.12 or 3.13 checks against the native stack: about 3 KiB a call
    beside one unit of a C-recursion limit of thousands, so, unchecked, the chain
    ends 3.12.16 in a segmentation fault on every thread of 1 MiB or less under the
    default recursion limit, and on the main thread under a limit of 10,000.
    Before 3.14 the walk reads the thread's stack before it calls a predicate
    and raises with less than `CALL_OUT_RESERVE` left; 3.14 and later raise at
    the Python frame between two calls. In a child, on threads of 128 KiB,
    256 KiB and 1 MiB under the default limit, and on the main thread under
    10,000. On musl neither check stops it, and the chain is the thread's to
    bound.
    """
    program = textwrap.dedent(
        """
        import sys
        import threading
        from typing import Annotated

        from annotated_types import Predicate

        from valgebra import Validator

        kib, limit = int(sys.argv[1]), int(sys.argv[2])
        holder = []
        holder.append(
            Validator(Annotated[object, Predicate(lambda x: holder[0].is_valid(x))])
        )
        found = []

        def run():
            try:
                found.append(holder[0].is_valid(1))
            except RecursionError:
                found.append("RecursionError")

        if limit:
            sys.setrecursionlimit(limit)
        if kib:
            threading.stack_size(kib * 1024)
            worker = threading.Thread(target=run)
            worker.start()
            worker.join()
        else:
            run()
        print(*found)
        """
    )
    for kib, limit in ((128, 0), (256, 0), (1024, 0), (0, 10_000)):
        result = subprocess.run(  # noqa: S603 -- fixed interpreter, in-repo program
            [sys.executable, "-c", program, str(kib), str(limit)],
            capture_output=True,
            text=True,
            encoding="locale",
            timeout=120,
            check=False,
        )
        why = (kib, limit, result.stderr[-400:])
        assert result.returncode == 0, why
        assert result.stdout.split() == ["RecursionError"], why


# BOUND: MAX_DECISION_DEPTH
def test_a_relation_fits_the_documented_stack() -> None:
    """A relation the trail cannot close quickly runs on a 1 MiB thread.

    Two fixpoints nesting 100 and 99 lists around the back edge meet their
    hypothesis only after 9,900 levels of goals, and a chain of 96 definitions
    a hundred and ten one-tuples deep asks its emptiness that deep. Each
    overflowed the main thread's 8 MiB before the decision bounded its own
    depth; past the bound each declines. A pair whose cycles meet under it is
    decided. And a product split across six hundred branches, no two of which
    join into one, takes a level for each branch it narrows by, which the bound
    counts with the rest.
    """
    result = _on_a_thread(
        """
        from typing import Literal

        from valgebra import Validator, recursive, union

        def nest(leaf, levels):
            for _ in range(levels):
                leaf = list[leaf]
            return leaf

        def cycles(p, q):
            return (
                recursive(lambda s: nest(s, p)),
                recursive(lambda s: nest(s, q)),
            )

        def chain(leaf):
            schema = Validator(leaf)
            for _ in range(96):
                def body(s, before=schema):
                    inner = tuple[before, list[s]]
                    for _ in range(110):
                        inner = tuple[inner]
                    return inner
                schema = recursive(body)
            return schema

        def run():
            a, b = cycles(100, 99)
            print(a.relation_to(b), a.is_equivalent(b))
            a, b = cycles(21, 20)
            print(a.relation_to(b))
            ints, words = chain(int), chain(int | str)
            print(ints.relation_to(words), ints.is_empty())
            branches = union(*[tuple[Literal[i], Literal[i]] for i in range(600)])
            print(Validator(tuple[int, int]).relation_to(branches))
        """
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        "undecided False",
        "subset",
        "undecided False",
        "undecided",
    ], result.stderr


def test_a_comparison_fits_the_documented_stack() -> None:
    """`==` over two definition tables numbered apart runs on a 1 MiB thread.

    Two tables in one order are read index for index, as deep as one tree.
    Numbered apart, the definitions are paired in the order construction
    numbered them, and a body is read inside another only where a definition
    names one it is nested in: a tower of fixpoints each naming the one around
    it adds its bodies' depths up. Four levels of sixty unions are under the
    comparison's bound and equal; eight ask more levels than it holds open,
    which it answers as two schemas rather than by overflowing, and composing
    that pair appends what it could not place. A tower written in one order
    reads index for index, at any height.
    """
    result = _on_a_thread(
        """
        from typing import Literal

        from valgebra import recursive, union

        def tower(kind, levels, depth):
            def make(k, outer):
                def body(t):
                    below = kind if k == levels - 1 else make(k + 1, t)
                    inner = union(below, [t] if outer is None else [outer, t])
                    for i in range(depth):
                        inner = union(Literal[k, i], [inner])
                    return inner
                return recursive(body)
            return make(0, None)

        def run():
            for levels in (4, 8):
                ints, words = tower(int, levels, 60), tower(str, levels, 60)
                first, second = union(ints, words), union(words, ints)
                same_hash = hash(first) == hash(second)
                print(first == second, same_hash, union(first, second) == first)
            print(tower(int, 8, 60) == tower(int, 8, 60))
        """
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        "True True True",
        "False True False",
        "True",
    ], result.stderr


def test_a_recursive_value_at_the_unfolding_bound_still_validates() -> None:
    # The walk bound sits above what the published unfolding bound asks of a
    # linked list, so bounding the descent refuses only the shapes that would
    # have exhausted the stack, not the recursion the schema language is for.
    schema = Validator(recursive(lambda t: union(None, {"next": t})))
    node: object = None
    # One short of the published 128 levels of recursion, spelled out because the
    # bound is documentation rather than a name a caller imports.
    for _ in range(127):
        node = {"next": node}
    assert schema.is_valid(node)


def test_the_unfolding_bound_admits_127_lists_and_refuses_128() -> None:
    # The pages name the boundary by its value rather than by the count alone:
    # around an `int` at the bottom, which is itself an unfolding, 127 lists are
    # a member of the smallest recursive body and 128 are refused.
    schema = Validator(recursive(lambda t: union(int, [t])))

    def nested(lists: int) -> object:
        value: object = 0
        for _ in range(lists):
            value = [value]
        return value

    assert schema.is_valid(nested(127))
    with pytest.raises(ValidationError) as info:
        schema.validate(nested(128))
    assert info.value.code == "recursion_limit"
    # The refusal names the walk's bound as the walk's, and the depth of the
    # value it reached: the `int` 128 lists down, three levels of descent each.
    (error,) = info.value.errors
    assert len(info.value.path) == 128
    assert error["expected"] == (
        "a value the walk checks within 384 levels of descent, which run out "
        "128 levels into the value"
    )


def test_deeply_nested_json_is_rejected_cleanly() -> None:
    schema = Validator(recursive(lambda j: union(int, [j])))
    document = "[" * 5000 + "1" + "]" * 5000
    assert not schema.is_valid_json(document)
    with pytest.raises(ValidationError) as info:
        schema.validate_json(document)
    assert info.value.code == "json_invalid"


# THEORY: the-depth-bound-reports-itself
@pytest.mark.parametrize(
    ("body", "leaf", "wrap", "containers", "last"),
    [
        # An object around a list is two of the parser's containers and one
        # unfolding: a tree of 101 is refused as a text, and a member to 128.
        pytest.param(
            lambda t: {"op": str, "children": [t]},
            {"op": "x", "children": []},
            lambda below: {"op": "x", "children": [below]},
            2,
            128,
            id="an object around a list",
        ),
        # Each member of a meet descends, so descent runs out first, on a text
        # as on the object it parses to.
        pytest.param(
            lambda t: union(int, intersection([t], [union(t, int)])),
            1,
            lambda below: [below],
            1,
            76,
            id="a meet",
        ),
    ],
)
def test_the_order_of_the_bounds_is_the_schemas(
    body: Callable[[Validator], object],
    leaf: object,
    wrap: Callable[[object], object],
    containers: int,
    last: int,
) -> None:
    """The parser counts containers, the walk unfoldings and levels of descent."""
    schema = recursive(body)

    def code(check: Callable[[Any], object], given: object) -> str | None:
        try:
            check(given)
        except ValidationError as error:
            return error.code
        return None

    # A leaf that is itself an unfolding is the first level of the tree.
    value, levels = leaf, containers - 1
    while levels < last:
        value, levels = wrap(value), levels + 1
        read = levels * containers <= 200
        text = json.dumps(value)
        assert schema.is_valid(value)
        assert schema.is_valid_json(text) == read, levels
        if not read:
            assert code(schema.validate_json, text) == "json_invalid"
    deeper = wrap(value)
    assert code(schema.validate, deeper) == "recursion_limit"
    past = "json_invalid" if last * containers > 200 else "recursion_limit"
    assert code(schema.validate_json, json.dumps(deeper)) == past


# THEORY: the-depth-bound-reports-itself
def test_the_parser_and_the_walk_bound_a_document_in_that_order() -> None:
    """Which bound a deep document reaches, and which one it reaches first.

    `docs/guides/limits.md` says the code names which bound was reached:
    `recursion_limit` while the parser could still read the document,
    `json_invalid` once it could not. That is a claim about the *order* of two
    bounds in different crates -- the walk's unfolding bound and jiter's own
    recursion limit -- and this row holds it where an unfolding is one list, so
    the parser's is the wider of the two. Neither is a number a caller imports,
    so nothing but this row would notice the day one moved past the other and the
    page started describing a sequence the tree does not have.
    """
    schema = Validator(recursive(lambda j: union(int, [j])))

    def document(levels: int) -> str:
        return "[" * levels + "1" + "]" * levels

    def code(levels: int) -> str | None:
        try:
            schema.validate_json(document(levels))
        except ValidationError as error:
            return error.code
        return None

    # Inside the published unfolding bound, the document is a member. One
    # short of it, for the reason the row above spells: the outermost array is
    # itself an unfolding.
    assert code(127) is None
    # Past it and inside the parser's, the walk is what refuses.
    assert code(128) == "recursion_limit"
    assert code(200) == "recursion_limit"
    # Past the parser's, the document stops being one before the walk sees it.
    assert code(201) == "json_invalid"

    # And the ordering that makes the sentence true: the parser reads further
    # than the walk unfolds, so there is a band where the walk is the answer.
    assert code(128) != code(201)


def test_self_referential_value_is_caught_as_a_loop() -> None:
    schema = Validator(recursive(lambda j: union(int, [j])))
    cyclic: list[object] = []
    cyclic.append(cyclic)
    assert not schema.is_valid(cyclic)
    with pytest.raises(ValidationError) as info:
        schema.validate(cyclic)
    # The value's self-reference is caught by the cycle guard, not a generic union
    # miss: pin the exact code so a regression to `union_error` is visible.
    assert info.value.code == "recursion_loop"


# BOUND: DEFINITIONS_UNFOLDED
def test_a_report_unfolds_a_bounded_number_of_definitions() -> None:
    """A union of names of unions of names is read for its tags up to a bound.

    Each branch names the same hundred sets and itself, so two unfold 202 definitions
    and three 303. Within the bound a tag none holds is the report; past it a branch may
    hold any dict, and a branch is explained as with no tag.
    """
    shared = [recursive(lambda t, k=k: {"kind": f"s{k}", "of?": t}) for k in range(100)]
    for width, code in ((2, "union_error"), (3, "literal_error")):
        named = [
            recursive(lambda t, k=k: union(*shared, {"kind": f"t{k}", "of?": t}))
            for k in range(width)
        ]
        with pytest.raises(ValidationError) as info:
            union({"kind": "alone"}, *named).validate({"kind": "none"})
        assert (info.value.code, info.value.path) == (code, ("kind",))


# BOUND: CLOSEST_BRANCH_PROBE_LIMIT
def _colliding_keys(count: int) -> list[str]:
    """Return `count` keys of 32 ASCII bytes that all hash alike in `rustc-hash`.

    `rustc-hash` 2.x hashes a 32-byte string as `multiply_mix(SEED2 ^ middle,
    t ^ tail)`, with `t` a function of the first sixteen bytes, so a tail equal
    to `t` zeroes the product whatever the middle eight bytes are. The crate is
    unseeded, so the constants below are every process's and the keys are
    computed here, as a document's author could compute them: the first
    sixteen-digit head whose `t` is printable will do.
    """
    # The two constants the head's mix reads; the seed beside the middle bytes
    # drops out, because the product it enters is zero.
    seed1, prevent = 0x243F6A8885A308D3, 0xA4093822299F31D0
    word = (1 << 64) - 1
    # Printable ASCII without the two bytes a JSON string would escape.
    allowed = {*range(0x20, 0x22), *range(0x23, 0x5C), *range(0x5D, 0x7F)}
    for attempt in range(10**6):
        head = f"{attempt:016d}".encode()
        product = (seed1 ^ int.from_bytes(head[:8], "little")) * (
            prevent ^ int.from_bytes(head[8:], "little")
        )
        tail = ((product & word) ^ (product >> 64)).to_bytes(8, "little")
        if all(byte in allowed for byte in tail):
            break
    return [(head + f"{i:08d}".encode() + tail).decode() for i in range(count)]


def test_a_documents_colliding_keys_are_read_in_linear_time() -> None:
    """A parsed object's keys are not trusted to hash apart.

    The undeclared keys of a parsed object wider than eight entries go through
    a table keyed by the document's own keys. Hashed with `rustc-hash`, which
    is unseeded, 20,000 keys computed to collide, 0.74 MB, take half a second
    where as many ordinary keys take 2 ms, and four times as long for each
    doubling. The table is keyed per process, so the keys collide in the
    document only.
    """
    schema = Validator(dict[str, int])

    def document(keys: list[str]) -> str:
        return "{" + ",".join(json.dumps(key) + ":1" for key in keys) + "}"

    count = 20_000
    colliding = document(_colliding_keys(count))
    ordinary = document([f"k{i:030d}x" for i in range(count)])
    assert len(colliding) == len(ordinary)
    slow = _fastest(lambda: schema.is_valid_json(colliding))
    fast = _fastest(lambda: schema.is_valid_json(ordinary))
    assert schema.is_valid_json(colliding)
    # Generous, because a loaded machine moves a millisecond around: the
    # colliding document read 250 times slower than the ordinary one.
    assert slow < fast * 5 + 0.05, (
        f"{count:,} colliding keys took {slow:.3f}s against {fast:.3f}s for "
        "ordinary ones; the table is hashing the document's keys predictably"
    )


#: A dotted name, read from a published schema's `pattern`: a name repeated
#: inside a repeat, so a run of letters splits into names in exponentially many
#: ways, and an engine that backtracks tries each before it refuses a `!`.
_DOTTED_NAMES = r"^([A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*)*$"


def test_a_pattern_re_backtracks_on_is_matched_in_time_linear_in_the_text() -> None:
    """A text refused at its last character costs what one admitted costs.

    `re.fullmatch` takes four times as long for each two letters more on this
    pattern: 3 s for 26 letters and a `!`. A pattern's program reads a text in
    time linear in its length, as `regex` guarantees of its engine's every
    search, so a refused text and an admitted one of a length take alike, at 26
    letters and at 100,000. The short pair comes first: a program that backtracked would
    fail on it in seconds, where the long one would never return.
    """
    pattern = Validator(Annotated[str, Regex(_DOTTED_NAMES)])
    assert pattern.is_valid("a.b_c.d9")
    assert not pattern.is_valid("a..b")

    def took(text: str) -> float:
        return _fastest(lambda: pattern.is_valid(text))

    for letters in (26, 100_000):
        refused, admitted = "a" * letters + "!", "a" * (letters + 1)
        assert not pattern.is_valid(refused)
        assert pattern.is_valid(admitted)
        slow, fast = took(refused), took(admitted)
        # Generous, as above: the two read alike.
        assert slow < fast * 5 + 0.05, (
            f"{letters:,} letters and a `!` took {slow:.3f}s against {fast:.3f}s "
            "for a text the pattern admits; the program is backtracking"
        )


def test_wide_union_membership_is_decided_and_bounded() -> None:
    wide = union(*[Literal[i] for i in range(5000)])  # ty: ignore[invalid-type-form]
    # The value-driven work (the linear scan and the capped closest-branch probe)
    # terminates with the right verdict for both a member and a non-member.
    assert wide.is_valid(4999)
    assert not wide.is_valid(10_000)
    with pytest.raises(ValidationError) as info:
        wide.validate(10_000)
    # One aggregated union failure: the probe cap keeps the report from rewalking
    # every branch of the union.
    assert info.value.code == "union_error"
    assert len(info.value.errors) == 1


def test_hostile_dict_keys_are_handled() -> None:
    mapping = Validator(dict[str, int])
    assert mapping.is_valid({str(i): i for i in range(100_000)})
    assert mapping.is_valid({"k" * 1_000_000: 1})
    assert not mapping.is_valid({"bad": "not an int"})


def test_a_schema_of_exactly_the_node_ceiling_builds() -> None:
    """The ceiling is a limit, not the first refused size.

    The refusal reads "past the limit", and a schema *at* the limit is not past
    it. Read one off, the message contradicts itself -- "spans 100000 nodes,
    past the limit of 100000" -- and a caller sizing against the published
    number is refused at the size the number told them was allowed.

    Sized from the bound rather than written out: a record is two nodes, a
    union node is one, and `int` is one, so `n` records beside an `int` span
    `2n + 2`. The count is the whole point, so it is derived from
    `MAX_SCHEMA_NODES` and moves with it.
    """
    records = (MAX_SCHEMA_NODES - 2) // 2
    at_the_ceiling = [Validator({f"f{i}": int}) for i in range(records)]
    union(*at_the_ceiling, Validator(int))

    # One record further is two nodes past it, and refused by name.
    with pytest.raises(ValueError, match="too large"):
        union(*at_the_ceiling, Validator({"last": int}), Validator(int))


def test_an_annotation_of_exactly_the_node_ceiling_builds() -> None:
    """The constructor's door holds the bound where the combinators' does.

    One `Validator(spec)` call reads a whole annotation, and the frontend holds
    what it builds to the node bound as it reads. A flat `tuple` of `n` `int`s
    spans `n + 1` nodes, so the tuple at the ceiling builds and one element
    more is refused by name. Spelled as the alias object, since the length is
    the bound's and no checker reads a type form computed at run time.
    """
    Validator(types.GenericAlias(tuple, (int,) * (MAX_SCHEMA_NODES - 1)))
    with pytest.raises(ValueError, match="too large"):
        Validator(types.GenericAlias(tuple, (int,) * MAX_SCHEMA_NODES))


@pytest.mark.skipif(
    sys.platform == "win32", reason="the high-water mark is read from `resource`"
)
def test_a_class_named_from_many_places_is_refused_before_it_is_built() -> None:
    """A shared part is refused at the node bound, not after it is built whole.

    Four records a level, each holding the union of the level below: 48
    classes, and a schema that multiplies by four with each level -- 134
    million nodes at twelve, gigabytes of them built whole. Held as it is
    read, the build stops a step past the bound, and six levels, within it,
    build. A child process, because the failure this guards is memory, and
    the high-water mark is the process's.
    """
    program = textwrap.dedent(
        """
        import resource
        from typing import Literal, TypedDict
        from valgebra import Validator
        def levels(depth):
            below = int
            for level in range(depth):
                tagged = [
                    TypedDict(f"L{level}{tag}", {"type": Literal[tag], "left": below})
                    for tag in "abcd"
                ]
                below = tagged[0] | tagged[1] | tagged[2] | tagged[3]
            return below
        Validator(levels(6))
        before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        try:
            Validator(levels(12))
        except ValueError as error:
            assert "too large" in str(error), error
        else:
            raise AssertionError("twelve levels built")
        print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before)
        """
    )
    result = subprocess.run(  # noqa: S603 -- fixed interpreter, in-repo program
        [sys.executable, "-c", program],
        capture_output=True,
        text=True,
        encoding="locale",
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    # `ru_maxrss` is in kibibytes on Linux and in bytes on macOS.
    unit = 1 if sys.platform == "darwin" else 1024
    assert int(result.stdout) < 100 * 1024 * 1024 // unit, result.stdout


@pytest.mark.skipif(
    sys.platform == "win32", reason="the high-water mark is read from `resource`"
)
def test_a_length_bound_of_a_million_is_refused_before_it_is_built() -> None:
    """A relation between two length bounds must not exhaust the process.

    A word length bound is read as a pattern counting to it, and a compiler
    unrolls a counted repetition into that many copies of a code point before
    any table is built: `MinLen(1_000_000)` held three gigabytes, and an
    allocation past the address space aborted the interpreter with no Python
    exception. A table counting to a bound holds a state for each count, so a
    bound past the state bound is refused before its pattern is written. A child
    process, because the failure this guards is memory.
    """
    program = textwrap.dedent(
        """
        import resource
        from typing import Annotated
        from annotated_types import MaxLen, MinLen
        from valgebra import Validator
        before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(Validator(Annotated[str, MinLen(999_999)]).relation_to(
            Annotated[str, MinLen(1_000_000)]))
        print(Validator(Annotated[bytes, MaxLen(1_000_000)]).relation_to(
            Annotated[bytes, MaxLen(64)]))
        print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before)
        """
    )
    result = subprocess.run(  # noqa: S603 -- fixed interpreter, in-repo program
        [sys.executable, "-c", program],
        capture_output=True,
        text=True,
        encoding="locale",
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    first, second, grown = result.stdout.split()
    assert first != "subset"
    assert second != "subset"
    unit = 1 if sys.platform == "darwin" else 1024
    assert int(grown) < 100 * 1024 * 1024 // unit, result.stdout


def test_a_pattern_whose_determinization_explodes_answers_in_bounded_time() -> None:
    """A subtype question must not be a way to exhaust the process's memory.

    `(a|b)*a(a|b){k}` doubles its DFA states for every `k`: the automaton has to
    remember the last `k` letters to know whether an `a` sat `k` back. The
    descriptor bounds the automaton it keeps, and a bound checked after the
    regex engine has built the whole dense table comes too late: `k = 20`
    spends six seconds and 668 MB reaching a refusal, and `k = 25` aborts the
    interpreter on a four-gigabyte allocation -- the process, handed to any
    user a caller lets supply a pattern.

    The engine is given the size limit, so the refusal happens where the
    memory would be spent. Timed rather than merely answered: a bound that only
    stops the allocation would still leave the question taking minutes.
    """
    started = time.perf_counter()
    for exponent in (16, 20, 25, 40):
        pattern = Annotated[str, Regex(f"(a|b)*a(a|b){{{exponent}}}")]
        # Undecided is the honest answer: the descriptor refused the pattern, so
        # no relation over it is proved either way.
        assert not Validator(pattern).is_subtype_of(Annotated[str, Regex("(a|b)*")])
        # And membership is unaffected -- the walk runs the regex, not the
        # automaton, so the schema still accepts and rejects.
        assert Validator(pattern).is_valid("a" * (exponent + 1))
        assert not Validator(pattern).is_valid("b")
    elapsed = time.perf_counter() - started
    assert elapsed < 30, f"four relations took {elapsed:.1f}s; the bound is not biting"


# BOUND: PATTERN_SIZE_LIMIT
def test_a_counted_unicode_class_builds_and_a_larger_one_is_refused() -> None:
    r"""The program a pattern compiles to is bounded at 32 MiB.

    `\w{1,255}`, an ordinary bound on a word, compiles to 16 MiB because the
    Unicode class is copied once a repetition, past the engine's default of 10
    and inside the bound; `re` takes it, and so does the walk. Four times the
    count is past the bound and refused where the schema is built.
    """
    word = Validator(Annotated[str, Regex(r"\w{1,255}")])
    assert word.is_valid("é" * 255)
    assert not word.is_valid("a" * 256)
    assert not word.is_valid("")
    with pytest.raises(ValueError, match="invalid regular expression"):
        Validator(Annotated[str, Regex(r"\w{1,1000}")])


def test_a_validators_patterns_are_bounded_together() -> None:
    r"""A validator keeps every pattern's program, so they are bounded together.

    The bound is eight programs at the one pattern's bound, 256 MiB. A record of
    sixteen identifier fields, `^[\w.-]{1,n}$` each, keeps 43 MB and builds, in
    one call and composed of two records holding seven and nine of the fields,
    where the one program's bound held together refused it at its twelfth
    field. The edge itself is the crate's own test: reaching it takes nineteen
    counted Unicode classes, seconds of compiling in a test build.
    """

    def fields(at: range) -> dict[str, object]:
        return {f"f{j}": Annotated[str, Regex(rf"^[\w.-]{{1,{40 + j}}}$")] for j in at}

    value = {f"f{j}": "a.b" for j in range(16)}
    assert Validator(fields(range(16))).is_valid(value)
    left, right = Validator(fields(range(7))), Validator(fields(range(7, 16)))
    assert union(left, right).is_valid({f"f{j}": "a.b" for j in range(7)})
    assert not intersection(left, right).is_valid(value)


@pytest.mark.skipif(
    sys.platform != "linux", reason="Linux applies an address-space cap to the child"
)
def test_validators_holding_one_pattern_hold_one_program() -> None:
    r"""Four hundred validators built over one pattern-holding field fit in 3 GiB.

    Each holds `^\w{1,200}$`, a program of 12 MB. A validator that compiled
    a copy of its own passed the cap at about the two hundred and fortieth, where
    the failed allocation aborted the interpreter; shared, the four hundred hold
    one program. Asked in a child whose address space is capped, so a
    regression ends the child rather than the suite.
    """
    code = textwrap.dedent(
        """
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (3 << 30, 3 << 30))
        from typing import Annotated
        from valgebra import Regex, Validator, anything, intersection
        field = Validator({"a": Annotated[str, Regex(r"^\\w{1,200}$")]})
        rest = Validator({"b?": int, anything: anything})
        kept = [intersection(field, rest) for _ in range(400)]
        print(len(kept), kept[-1].is_valid({"a": "word"}))
        """
    )
    done = subprocess.run(  # noqa: S603 - this interpreter, a fixed program
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        encoding="locale",
        timeout=300,
        check=False,
    )
    assert done.stdout.split() == ["400", "True"], done.stderr[-300:]


def test_a_pattern_that_stays_small_is_still_decided() -> None:
    """The bound is on the table, not on the shape or the length of the source."""
    small = Annotated[str, Regex("(a|b)*a(a|b){4}")]
    assert Validator(small).is_subtype_of(Annotated[str, Regex("(a|b)*")])
    long_but_simple = Annotated[str, Regex("a" * 2000)]
    assert Validator(long_but_simple).is_subtype_of(Annotated[str, Regex("a*")])


def test_explaining_a_deep_value_does_not_scale_with_its_size() -> None:
    """A summary is bounded while it is built, not built and then cut.

    The walk stops at `MAX_WALK_DEPTH` levels, so an error over a deeply nested
    value names a bounded path -- but every violation along the way summarizes
    the value it is about. A summary cut to eighty characters from the value's
    *whole* repr would build a 20,000-deep list's 40,000-character repr once
    per level and discard it: twelve seconds for a single error against twenty
    microseconds for `is_valid` on the same value.

    Timed against depth rather than against a constant: the cost refused is
    one that grows with the size of the value, and only a comparison across
    sizes fails on it.
    """
    schema = Validator(recursive(lambda node: union(int, [node])))

    def explain(depth: int) -> float:
        value: object = "not an int"
        for _ in range(depth):
            value = [value]

        def once() -> float:
            started = time.perf_counter()
            with pytest.raises(ValidationError):
                schema.validate(value)
            return time.perf_counter() - started

        # The fastest of three, for the reason the sibling bound in
        # `tests/test_equivalence.py` takes the fastest of five: a loaded
        # machine only ever adds to a reading.
        return min(once() for _ in range(3))

    small, large = explain(2_000), explain(20_000)
    # Ten times the value, and the work must not follow it. Generous, because a
    # loaded machine moves a millisecond around: a whole repr a level is 40.
    assert large < small * 5 + 0.05, (
        f"explaining a 20,000-deep value took {large:.3f}s against "
        f"{small:.3f}s for a 2,000-deep one; the summary is scaling with the value"
    )


def _fastest(call: Callable[[], object]) -> float:
    """Return the fastest of three timed calls; a loaded machine only adds."""

    def once() -> float:
        started = time.perf_counter()
        call()
        return time.perf_counter() - started

    return min(once() for _ in range(3))


def test_a_tag_after_a_recursive_field_refuses_its_branch_first() -> None:
    """A union of records told apart by a tag is linear, whatever the tag is called.

    Fields are stored sorted by name, so in stored order `type` beside `left`
    comes after the child, and each branch the tag refuses would walk the whole
    child first: four branches to the power of the depth, a second at depth ten
    and no answer at twenty, on a valid value of a few hundred bytes. The deciding
    walk reads a field decided by its own value first. Both entry points, as
    the JSON path reads a record by the same plan.
    """
    tags = (Literal["a"], Literal["b"], Literal["c"], Literal["d"])
    schema = Validator(
        recursive(lambda t: union(int, *[{"left": t, "type": tag} for tag in tags]))
    )

    def chain(depth: int) -> object:
        value: object = 0
        for _ in range(depth):
            value = {"left": value, "type": "d"}
        return value

    for check in (schema.is_valid, lambda v: schema.is_valid_json(json.dumps(v))):
        small, large = (
            _fastest(lambda d=d, check=check: check(chain(d))) for d in (6, 12)
        )
        assert check(chain(12)) is True
        # Twice the depth: linear is a factor of two, the child read first 4,096.
        assert large < small * 5 + 0.05, (small, large)


def test_explaining_a_refused_union_of_records_does_not_double_per_level() -> None:
    """A union of records explains one record branch, not each of them.

    Explaining every refused record branch would walk the levels below once per
    branch, so the default report on a refused chain would double with each
    level: a third of a second at eighteen levels of a value of three hundred
    bytes.
    The branch explained is the one whose deciding walk admitted the most.
    """
    schema = Validator(
        recursive(
            lambda t: union(
                None, {"z": t, "t": Literal["x"]}, {"z": t, "t": Literal["y"], "u": str}
            )
        )
    )

    def chain(depth: int) -> object:
        value: object = 3.5
        for _ in range(depth):
            value = {"z": value, "t": "x"}
        return value

    def explain(depth: int) -> Callable[[], object]:
        def refused() -> None:
            with pytest.raises(ValidationError):
                schema.validate(chain(depth))

        return refused

    small, large = _fastest(explain(8)), _fastest(explain(16))
    # Twice the depth: the report is quadratic at worst, a factor of four, and
    # explaining every branch is 256.
    assert large < small * 6 + 0.05, (small, large)


def _every_entry_point(schema: Validator) -> dict[str, Callable[[object], object]]:
    """Each way a caller asks a validator about a value, a refusal swallowed."""

    def refusing(call: Callable[[object], object]) -> Callable[[object], object]:
        def asked(value: object) -> object:
            try:
                return call(value)
            except ValidationError:
                return None

        return asked

    return {
        "is_valid": schema.is_valid,
        "is_valid_json": lambda v: schema.is_valid_json(json.dumps(v)),
        "validate": refusing(schema.validate),
        "validate, limit=1": refusing(lambda v: schema.validate(v, limit=1)),
        "validate_json": refusing(lambda v: schema.validate_json(json.dumps(v))),
        "load": refusing(lambda v: schema.load(json.dumps(v))),
    }


def test_a_definition_two_branches_share_is_walked_once_per_level() -> None:
    """A union whose branches read one child as one definition is linear in the value.

    `int | list[T] | list[T | str]` reads a list's element as `T` under both
    list branches, and walked as it reads, each level walks the level below
    once per branch: `validate_json` takes two seconds that way to refuse a
    document of 44 bytes, and every two levels multiply it by four. The walk
    keeps what it answered for a definition at a value, and the next branch
    finds it there.
    """
    schema = Validator(recursive(lambda t: union(int, [t], [union(t, str)])))

    def chain(depth: int) -> object:
        value: object = None
        for _ in range(depth):
            value = [value]
        return value

    short, long = chain(8), chain(16)
    for name, check in _every_entry_point(schema).items():
        assert not schema.is_valid(long)
        small = _fastest(lambda check=check: check(short))
        large = _fastest(lambda check=check: check(long))
        # Twice the depth: linear is a factor of two, and a walk of each level
        # once per branch is 256.
        assert large < small * 5 + 0.01, (name, small, large)


def test_a_complement_of_a_shared_definition_costs_what_the_walk_does() -> None:
    """A complement over a definition two branches share is linear near its bound.

    A complement reads its inner walk with a stop as a third answer, and near
    the bound every walk of the shared definition stops. Taking none of the
    stops the walk kept, the inner walk reads each level below once per path,
    and every level past the first stop doubles it; it takes the stops a walk
    reading them the same way kept, as the walk takes its own, so a chain at
    the bound costs what one inside it does and a chain past the bounds what
    one at them does.
    """
    schema = Validator(
        complement(recursive(lambda t: union(int, [t], [union(t, str)])))
    )

    def chain(depth: int) -> object:
        value: object = 0
        for _ in range(depth):
            value = [value]
        return value

    for short, long in ((96, 100), (200, 400)):
        for name, check in _every_entry_point(schema).items():
            assert not schema.is_valid(chain(long))
            small = _fastest(lambda check=check, short=short: check(chain(short)))
            large = _fastest(lambda check=check, long=long: check(chain(long)))
            assert large < small * 5 + 0.01, (name, short, long, small, large)


def test_a_value_every_branch_walks_is_linear_where_one_admits_it() -> None:
    """A value the schema admits is linear too, and so are a meet and two clauses.

    The members of a union, a meet and a map's clauses each read one value
    in turn, and a value the second admits has the first walk it whole: a
    pair of tuples, a pair of lists met, a pair of clauses covering one key,
    each doubling with the depth on a member.
    """
    tuples = Validator(
        recursive(
            lambda t: union(
                int,
                tuple[t, int],  # ty: ignore[invalid-type-form]
                tuple[t, str],  # ty: ignore[invalid-type-form]
            )
        )
    )
    met = Validator(recursive(lambda t: union(int, intersection([t], [union(t, str)]))))
    clauses = Validator(
        recursive(lambda t: union(int, {str: t, complement(int): union(t, bytes)}))
    )

    def nest(depth: int, wrap: Callable[[object], object]) -> object:
        value: object = 0
        for _ in range(depth):
            value = wrap(value)
        return value

    cases = [
        ("a pair of tuples", tuples, lambda inner: (inner, "x")),
        ("a meet", met, lambda inner: [inner]),
        ("a pair of clauses", clauses, lambda inner: {"k": inner}),
    ]
    for label, schema, wrap in cases:
        short, long = nest(8, wrap), nest(16, wrap)
        assert schema.is_valid(long), label
        for name, check in _every_entry_point(schema).items():
            # A tuple is not a JSON value, so the document reads as a list the
            # tuples refuse; the object paths read the shape.
            if schema is tuples and (name.endswith("json") or name == "load"):
                continue
            small = _fastest(lambda check=check, short=short: check(short))
            large = _fastest(lambda check=check, long=long: check(long))
            assert large < small * 5 + 0.01, (label, name, small, large)


def test_a_bounded_summary_still_names_a_small_value_exactly() -> None:
    """The bound costs no message a small value prints in full."""

    def message(schema: object, value: object) -> str:
        with pytest.raises(ValidationError) as info:
            Validator(schema).validate(value)
        return str(info.value.errors[0]["message"])

    assert message(int, [1, 2, 3]) == "expected int, got [1, 2, 3] [int_type]"
    assert message(int, {"a": 1}) == "expected int, got {'a': 1} [int_type]"
    assert message(int, (1, 2)) == "expected int, got (1, 2) [int_type]"
    assert message(int, "text") == "expected int, got 'text' [int_type]"
    # And a value too large to print is cut rather than printed.
    assert len(message(int, list(range(10_000)))) < 200


def test_two_steps_that_meet_past_the_period_bound_are_refused() -> None:
    """A pair of ordinary steps must not be a way to crash or to lie.

    A `MultipleOf` lowers to a set held as one interval set per residue, so its
    period is the step, and the representation caps that period. A cap on one
    step is not a cap on two: `MultipleOf(64)` and `MultipleOf(81)` are each far
    inside it and meet at 5,184, which is past it. Asking whether such a meet is
    empty would materialize a table at the largest period the representation
    holds -- the multiples of something else -- and answer from it, or, on a
    build with debug assertions (which is what `maturin develop` produces),
    raise a panic across the language boundary that no caller catches as a
    validation failure.

    Composition is bounded like the automaton components are: past the
    shared period the operation refuses, the descriptor becomes unbuildable and
    the relation stays undecided. Membership is unaffected either way, because
    the walk runs the modulo rather than the set.
    """

    def step(n: int) -> Validator:
        return Validator(Annotated[int, MultipleOf(n)])

    for left, right, shared in [
        (64, 81, 5184),
        (4093, 4096, 16764928),
        (3, 4096, 12288),
    ]:
        met = intersection(step(left), step(right))
        # Undecided, not empty: the two steps do share their multiples, and a
        # `True` here would be the wrong verdict the refusal exists to avoid.
        assert not met.is_empty(), f"{left} and {right} meet at {shared}"
        assert met.is_valid(shared)
        assert not met.is_valid(shared + left)
        assert not met.is_valid(shared + right)

    # A pair whose shared period is inside the bound still answers, so the
    # refusal costs only what it must.
    inside = intersection(step(63), step(64))
    assert inside.is_valid(4032)
    assert not inside.is_valid(63)
    assert not inside.is_empty()
    # And a step against itself is decided, whatever the step.
    for n in (2, 64, 81, 4096):
        assert step(n).is_subtype_of(step(n))
        assert intersection(step(n), complement(step(n))).is_empty()


# BOUND: MAX_MARKER_TYPES
def test_a_marker_type_past_the_cache_bound_is_still_read() -> None:
    """`MAX_MARKER_TYPES`: the cache stops growing; the reading stays right.

    Which attributes a refinement marker carries is a property of its type, so
    it is asked once per type and kept -- and a cache entry keeps its type
    alive, so a program that builds a marker class per call would grow it
    forever. Past the bound a type is read each time instead of remembered,
    which is the slower path and must not be a different answer.

    Built well past the bound on purpose: the rows below are the ones the cache
    cannot have seen.
    """
    # Four times the bound `docs/dev/architecture.md` records for it. The
    # value is not published -- it changes no answer, only how often one is
    # recomputed -- so it is spelled here, and a bound raised past this is a
    # bound whose test stops reaching the far side.
    past_the_cache = 4 * 256
    # Of the vocabulary's module, the one a constraint is read off.
    made = [
        type(
            f"Bound{n}", (), {"__slots__": (), "ge": n, "__module__": "annotated_types"}
        )()
        for n in range(past_the_cache)
    ]
    for n, marker in enumerate(made):
        schema = Validator(Annotated[int, marker])
        assert schema.is_valid(n), "the bound its type carries admits its own value"
        assert not schema.is_valid(n - 1), "and refuses the one below it"


# TRUST: `isinstance` and the PyO3 conversions report Python's own membership.
def test_a_lying_class_attribute_does_not_admit_a_value_to_a_builtin_kind() -> None:
    """A kind is read from the value's real type, not from what it claims.

    `isinstance` consults `__class__`, and a property can answer that with any
    type at all: an object declaring itself an `int` passes
    `isinstance(value, int)` while holding none of an integer's storage. A
    schema over a builtin kind that believed it would admit a value with
    nothing an integer's operations could read.

    `isinstance` reads the real type first and consults `__class__` only when
    that fails, which is what makes the second row below the sharper of the
    two: a genuine `int` subclass claiming to be a `str` is admitted to `int`
    by its type *and* to `str` by its claim. Python says it is both, which no
    value is. Reading the real type gives one answer to each kind.
    """

    class Impostor:
        @property
        def __class__(self) -> type:  # type: ignore[override]
            return int

    class Disclaiming(int):
        @property
        def __class__(self) -> type:  # type: ignore[override]
            return str

    impostor = Impostor()
    assert isinstance(impostor, int)  # Python believes it
    assert not Validator(int).is_valid(impostor)

    # A genuine subclass that claims another kind is admitted to both by
    # Python: to `int` by its real type, and to `str` by its claim.
    disclaiming = Disclaiming(1)
    assert isinstance(disclaiming, int)
    assert isinstance(disclaiming, str)
    # It is an integer and it is not a string, and a schema says exactly that.
    assert Validator(int).is_valid(disclaiming)
    assert not Validator(str).is_valid(disclaiming)
    # Which is what keeps the two kinds disjoint: believing the claim would
    # put one value in both, and `int & str` is proved empty.
    assert Validator(intersection(int, str)).is_empty()

    # A container is read the same way: a claim is not storage.
    class ListImpostor:
        @property
        def __class__(self) -> type:  # type: ignore[override]
            return list

    assert not Validator(list[int]).is_valid(ListImpostor())


def test_a_user_class_is_whatever_python_says_it_is() -> None:
    """Membership of a user class *is* `isinstance`, so a lie there is honored.

    The boundary the row above sits on. A builtin kind has storage this library
    can read and a claim it can check against; a user class has neither, and
    `isinstance` is the definition of belonging to one rather than a reading of
    it. Overriding `__class__` is a documented way to write a proxy, and a
    proxy that says it is a `Target` is one every other consumer treats as one.
    """

    class Target:
        pass

    class Proxy:
        @property
        def __class__(self) -> type:  # type: ignore[override]
            return Target

    proxy = Proxy()
    assert isinstance(proxy, Target)
    assert Validator(Target).is_valid(proxy)


# BOUND: TABLE_ENTRIES
@pytest.mark.skipif(
    sys.platform != "linux", reason="Linux applies an address-space cap to the child"
)
@pytest.mark.parametrize(
    ("base", "step", "ranges", "length"),
    [
        pytest.param("int", 2, 12, 2046, id="integers"),
        pytest.param("float", 1, 240, 512, id="floats"),
    ],
)
def test_a_step_table_beneath_a_length_bound_keeps_to_the_memory_it_may_have(
    base: str, step: int, ranges: int, length: int
) -> None:
    """A step of 4096 beneath a list's bound, in about fifty nodes.

    The table is what an operation reads and what each edge of the bound's
    automaton keeps, and a failed allocation in Rust ends the process, so the
    answer is read from a child under a limit: the sets decline rather than abort,
    and the items of the two lists refute the pair.
    """
    code = textwrap.dedent(
        f"""
        import resource
        import typing
        import annotated_types as at
        from valgebra import Validator, union

        # Counted from what is mapped: a free-threaded interpreter's allocator
        # reserves a gibibyte of address space before any of this runs.
        with open("/proc/self/statm") as statm:
            mapped = int(statm.read().split()[0]) * resource.getpagesize()
        resource.setrlimit(resource.RLIMIT_AS, (mapped + (1 << 30), mapped + (1 << 30)))

        def spell(base, *markers):
            return typing._AnnotatedAlias(base, markers)

        def ranges(top):
            return union(
                *[
                    spell(
                        {base},
                        at.MultipleOf({step}),
                        at.Ge(i * 100000),
                        at.Le(i * 100000 + top),
                    )
                    for i in range({ranges})
                ],
                spell({base}, at.MultipleOf(4096)),
            )

        subject = Validator(spell(list[ranges(50000)], at.MinLen({length})))
        print(subject.relation_to(spell(list[ranges(40000)], at.MinLen({length} - 1))))
        """
    )
    done = subprocess.run(  # noqa: S603 - this interpreter, a fixed program
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        encoding="locale",
        timeout=300,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-300:]
    assert done.stdout.strip() == "not_subset"


@pytest.mark.parametrize(
    ("length", "answer"),
    [
        (4096, "not_subset"),
        (4097, "not_subset"),
        (10**4, "not_subset"),
        (2**32, "not_subset"),
        (2**62, "undecided"),
        (3 * 10**17, "undecided"),
    ],
)
def test_a_relation_from_one_long_exact_length_builds_at_most_its_bound(
    length: int, answer: str
) -> None:
    """A subject of one value is read value by value up to 4,096 items.

    `tuple[Literal[1], ...]` met with an exact length is one value, and the relation
    reads it by building it where the rules decline -- here on a supertype whose
    first item is named apart from the others, over a bound past 120 bits that `1`
    is below. At the bound the value is built and refuted. Past it the search for a
    value outside spends a step an item, so it builds one while its steps last. Past
    those nothing is built, since the length is the caller's and its positions would
    otherwise be allocated first, a panic past `isize::MAX` bytes and an abort below
    it: the pair is refuted by the two sets sharing no value, wherever the subject is
    read as holding one. The Rust rows hold each bound's edge.
    """
    exactly = Annotated[
        tuple[Any, ...], annotated_types.MinLen(length), annotated_types.MaxLen(length)
    ]
    subject = intersection(tuple[Literal[1], ...], exactly)
    big = Annotated[int, annotated_types.Ge(2**121)]
    supertype = Validator(tuple[big, *tuple[big, ...]])
    assert subject.relation_to(supertype) == answer
