import copy
import dataclasses
import json
import pickle
import signal
import subprocess
import sys
import textwrap
import traceback
from typing import Annotated, Any, Literal, NamedTuple, TypedDict, cast

import annotated_types as at
import pytest

from valgebra import ValidationError, Validator, complement, intersection, union


def test_error_carries_scalar_attributes() -> None:
    with pytest.raises(ValidationError) as info:
        Validator({"user": {"name": str}}).validate({"user": {"name": 5}})
    err = info.value
    assert err.code == "string_type"
    assert err.path == ("user", "name")
    assert err.expected == "str"
    assert err.value == "5"
    assert "string_type" in err.message


def test_errors_tuple_is_structured_and_json_serializable() -> None:
    with pytest.raises(ValidationError) as info:
        Validator(int).validate("x")
    err = info.value
    assert isinstance(err.errors, tuple)
    assert len(err.errors) == 1
    item = err.errors[0]
    assert set(item) == {"code", "path", "message", "expected", "value"}
    # round-trips through json.dumps
    decoded = json.loads(json.dumps(err.errors))
    assert decoded[0]["code"] == "int_type"
    assert decoded[0]["path"] == []


def test_scalar_attributes_mirror_the_first_error_item() -> None:
    with pytest.raises(ValidationError) as info:
        Validator([int]).validate([1, "x"])
    err = info.value
    first = err.errors[0]
    assert err.code == first["code"]
    assert err.path == first["path"]
    assert err.message == first["message"]


def test_str_is_the_single_message_for_one_failure() -> None:
    with pytest.raises(ValidationError) as info:
        Validator(int).validate("x")
    assert str(info.value) == info.value.message


def test_an_integer_key_stays_an_integer_in_the_path() -> None:
    """`d[2]` and `d["2"]` are different entries, and the path says which.

    The path is what a caller walks back down to the offending value, so a key
    arriving as text makes a dict keyed by numbers report a location that
    indexes nothing. A string key is itself; anything that is neither a string
    nor an integer has no spelling in a path made of the two, and appears as its
    repr.
    """
    numbered = Validator(dict[int, int])
    with pytest.raises(ValidationError) as failure:
        numbered.validate({1: 1, 2: "x"})
    (error,) = failure.value.errors
    path = error["path"]
    assert path == (2,)
    assert "at [2]" in str(error["message"])

    # And the value the path names is reachable by walking it, which is the
    # whole claim.
    walked: Any = {1: 1, 2: "x"}
    assert isinstance(path, tuple)
    for step in path:
        assert isinstance(walked, dict)
        walked = walked[step]
    assert walked == "x"

    # A string key is unchanged, and the two do not collide.
    text = Validator(dict[str, int])
    with pytest.raises(ValidationError) as failure:
        text.validate({"2": "x"})
    assert failure.value.errors[0]["path"] == ("2",)

    # A key that is neither names itself without pretending to be walkable.
    with pytest.raises(ValidationError) as failure:
        text.validate({1.5: 1})
    assert failure.value.errors[0]["path"] == ("1.5",)


def test_every_integer_key_reaches_its_value_from_the_path() -> None:
    """`docs/08` promises a path a caller can walk back down.

    A key that is an `int` must arrive as an `int`, whatever its size: one
    `repr`-ed into the path past the range of a machine word, or a `bool`
    excluded outright, puts `'1180591620717411303424'` and `'True'` in `path`,
    strings that index nothing. Each row below indexes the very
    dict the error came from, which is the property the page states.
    """
    for key in (2, -1, 0, 2**70, -(2**70), True, False):
        holder = {key: "not an int"}
        with pytest.raises(ValidationError) as info:
            Validator(dict[int, int]).validate(holder)
        path = info.value.errors[0]["path"]
        assert isinstance(path, tuple)
        (segment,) = path
        assert isinstance(segment, int), f"{key!r} left the path as {segment!r}"
        assert holder[segment] == "not an int", f"{key!r} does not index back"


def test_a_key_that_is_neither_a_string_nor_an_integer_is_named_not_spelled() -> None:
    """The other half: a path is strings and integers, so the rest is a name."""
    with pytest.raises(ValidationError) as info:
        Validator(dict[float, int]).validate({1.5: "x"})
    path = info.value.errors[0]["path"]
    assert isinstance(path, tuple)
    (segment,) = path
    assert segment == "1.5"
    # A string key that looks like a number stays a string, which is the
    # distinction the integer path exists to preserve.
    with pytest.raises(ValidationError) as info:
        Validator(dict[str, int]).validate({"2": "x"})
    assert info.value.errors[0]["path"] == ("2",)


def test_a_failure_inside_a_key_ends_its_path_at_the_key() -> None:
    """A key holds no place a path reaches, so a failure inside one stops at it.

    `{("x",): ["y"]}` fails at position 0 of the key and at position 0 of its
    value. The key's failure ends at the key, and its message names the place
    in it, so the two items are apart in the path and in the message.
    """
    with pytest.raises(ValidationError) as info:
        Validator(dict[tuple[int, ...], list[int]]).validate({("x",): ["y"]})
    in_the_key, in_the_value = info.value.errors
    assert in_the_key["path"] == ("('x',)",)
    assert in_the_key["value"] == "'x'"
    assert in_the_key["message"] == (
        "at ('x',), key[0]: expected int, got 'x' [int_type]"
    )
    assert in_the_value["path"] == ("('x',)", 0)
    assert in_the_value["message"] == "at ('x',)[0]: expected int, got 'y' [int_type]"
    # A record's clause reads its keys the same way, under a field of its own.
    with pytest.raises(ValidationError) as info:
        Validator({"m": {"a": int, tuple[int, int]: str}}).validate(
            {"m": {"a": 1, ("q", 2): "s"}}
        )
    (error,) = info.value.errors
    assert error["path"] == ("m", "('q', 2)")
    assert error["message"] == (
        "at m[\"('q', 2)\"], key[0]: expected int, got 'q' [int_type]"
    )


def test_a_refused_key_is_told_from_the_value_under_it() -> None:
    """A key and its value stand at one path, and may print the same text.

    `{"a": "a"}` fails both ways against `dict[int, int]`: the message says
    `key` for the key, and the item says it in `part`, which no other item has.
    """
    with pytest.raises(ValidationError) as info:
        Validator(dict[int, int]).validate({"a": "a"})
    of_the_key, of_the_value = info.value.errors
    assert of_the_key == {
        "code": "int_type",
        "path": ("a",),
        "message": "at a, key: expected int, got 'a' [int_type]",
        "expected": "int",
        "value": "'a'",
        "part": "key",
    }
    assert of_the_value == {
        "code": "int_type",
        "path": ("a",),
        "message": "at a: expected int, got 'a' [int_type]",
        "expected": "int",
        "value": "'a'",
    }
    # Inside the key, under several clauses, and a key no clause covers.
    for schema, value, message in (
        (
            dict[tuple[int, ...], int],
            {("x",): 1},
            "at ('x',), key[0]: expected int, got 'x' [int_type]",
        ),
        (
            {int: str, bytes: str},
            {"a": "b"},
            "at a, key: expected one of: int, bytes, got 'a' [union_error]",
        ),
        (
            {"a": int},
            {"a": 1, "b": 2},
            "at b: expected no unexpected key, got 'b' [extra_forbidden]",
        ),
    ):
        with pytest.raises(ValidationError) as info:
            Validator(schema).validate(value)
        (item,) = info.value.errors
        assert item["message"] == message
        assert item.get("part") == "key"
    # A missing key is of the record, which has no such key to name.
    with pytest.raises(ValidationError) as info:
        Validator({"a": int}).validate({})
    assert "part" not in info.value.errors[0]


def test_a_union_reads_a_failure_inside_a_key_as_deep_as_one_in_its_value() -> None:
    """The mark a key's failure carries is no level of the value.

    A union explains the branch that went deepest, the first on a tie. Inside
    the key and inside its value, both failures are two levels down, so the
    record, the first branch, explains, as it does with no mark at all.
    """
    record = Validator(dict[tuple[str, ...], list[int]])
    meet = intersection(dict[tuple[int, ...], list[str]], Annotated[dict, at.MinLen(1)])
    with pytest.raises(ValidationError) as info:
        union(record, meet).validate({("x",): ["y"]})
    (error,) = info.value.errors
    assert error["path"] == ("('x',)", 0)
    assert error["message"] == "at ('x',)[0]: expected int, got 'y' [int_type]"


def test_a_big_integer_key_is_named_by_its_stored_digits() -> None:
    """The digits come from the storage, as a small integer's value does.

    A subclass's `__str__` answers what it likes: a spelling of another key, or
    a raise the path folded into the key's `repr` -- a string, which indexes
    nothing.
    """

    class Lying(int):
        __hash__ = int.__hash__

        def __str__(self) -> str:
            return "7"

    class Raising(int):
        __hash__ = int.__hash__

        def __str__(self) -> str:
            raise KeyboardInterrupt

    for key in (Lying(2**70), Raising(2**70)):
        with pytest.raises(ValidationError) as info:
            Validator(dict[int, int]).validate({key: "x"})
        assert info.value.errors[0]["path"] == (2**70,)


def test_an_integer_key_past_the_digit_limit_is_its_hexadecimal_text() -> None:
    """Python converts at most 4,300 decimal digits by default, and keys may be longer.

    `int.__repr__` raises past the limit, and so does the standard library's
    JSON encoder, which writes an integer in decimal: a path holding the key
    made `json.dumps(err.errors)` and `repr(err.errors)` raise. Past the limit
    the key's digits are hexadecimal, which the limit does not bind, and the
    path holds them as text, whose first eighty characters the message writes.
    It indexes nothing, and no JSON document holds such a key.
    """
    key = 10**5000
    for signed in (key, -key):
        with pytest.raises(ValidationError) as info:
            Validator(dict[int, int]).validate({signed: "x"})
        (error,) = info.value.errors
        digits = format(signed, "#x")
        assert error["path"] == (digits,)
        assert error["message"].startswith(f"at [{digits[:80]}...]: ")
        assert json.loads(json.dumps(info.value.errors))[0]["path"] == [digits]
        assert digits in repr(info.value.errors)


@pytest.mark.skipif(
    not hasattr(signal, "setitimer"), reason="no interval timer to raise a signal with"
)
def test_a_signal_while_an_integer_keys_digits_are_read_is_raised() -> None:
    """Only the digit limit's own error sends an integer key to hexadecimal.

    With the limit lifted, a key of a million digits converts to decimal for
    about a quarter of a second, and the conversion takes the signals that
    arrive meanwhile: an interrupt there is raised, not read as a key past the
    limit. Run in a fresh interpreter, whose signal handlers are its own.
    """
    script = textwrap.dedent(
        """
        import signal, sys
        from valgebra import Validator
        sys.set_int_max_str_digits(0)
        key = 10**1_000_000
        def interrupt(signum, frame):
            raise KeyboardInterrupt
        signal.signal(signal.SIGALRM, interrupt)
        validator = Validator(dict[int, int])
        signal.setitimer(signal.ITIMER_REAL, 0.02)
        try:
            validator.validate({key: "x"})
        except KeyboardInterrupt:
            print("ok")
        """
    )
    result = subprocess.run(  # noqa: S603 - fixed argv, no shell, test-only
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        encoding="locale",
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def test_a_string_key_with_no_text_is_named_not_read_as_empty() -> None:
    """A lone surrogate has no UTF-8 spelling, so the key appears as its repr.

    Read as the empty string, it named the entry `d[""]` is, and the two
    failures below carried one path.
    """
    with pytest.raises(ValidationError) as info:
        Validator(dict[str, int]).validate({"\ud800": "x", "": "y"})
    paths = {error["path"] for error in info.value.errors}
    assert paths == {("",), (repr("\ud800"),)}


def test_a_value_a_union_admits_is_never_summarized() -> None:
    """A member builds no report, so nothing reads its repr.

    Explaining a union by walking each branch in explaining mode has a branch
    refusing the value summarize it -- running the value's `__repr__`, or a
    field's, once for each branch before the one that matches -- and a repr
    raising `MemoryError` then makes `validate` raise for a member. The union is
    decided before any branch is explained, whatever kind the branches before
    the matching one are: a named tuple, a meet, a complement, a list, a set, a
    tuple, a record or a class.
    """
    reprs = []

    class Seen:
        def __repr__(self) -> str:
            reprs.append(self)
            return "Seen()"

    class Unrepresentable:
        def __repr__(self) -> str:
            raise MemoryError

    class Other:
        pass

    @dataclasses.dataclass
    class Point:
        x: int

    class Counts(TypedDict):
        a: int

    class Holds(TypedDict):
        a: Seen

    class Pair(NamedTuple):
        a: int

    for schema, value in [
        (int | Seen, Seen()),
        (list[int | Seen], [Seen(), Seen()]),
        (Literal[1, "a"] | Seen, Seen()),
        (Annotated[list[int], at.MinLen(1)] | Seen, Seen()),
        (dict[str, int] | Seen, Seen()),
        (int | Unrepresentable, Unrepresentable()),
        (Other | Seen, Seen()),
        (Point | Seen, Seen()),
        (Point | Unrepresentable, Unrepresentable()),
        (union({"a": int}, {"a": Seen}), {"a": Seen()}),
        (Counts | Holds, {"a": Seen()}),
        (list[Counts | Holds], [{"a": Seen()}, {"a": 1}]),
        (dict[str, int] | dict[str, Seen], {"k": Seen()}),
        (union({"a": int}, {"a": Unrepresentable}), {"a": Unrepresentable()}),
        (Pair | Seen, Seen()),
        (Pair | Unrepresentable, Unrepresentable()),
        (union(intersection(int, complement(Literal[0])), Seen), Seen()),
        (union(complement(Seen), Seen), Seen()),
        (list[int] | list[Seen], [Seen()]),
        (set[int] | set[Seen], {Seen()}),
        (tuple[int] | tuple[Seen], (Seen(),)),
        (list[int] | list[Unrepresentable], [Unrepresentable()]),
    ]:
        compiled = Validator(schema)
        compiled.validate(value)
        compiled.validate(value, limit=1)
        assert compiled.ensure(value) is value
    assert reprs == []


def test_a_message_names_each_key_on_one_line() -> None:
    """A key that is not a bare name is written as a subscript of its literal.

    Bare, the key `"a.b"` reads as the path `a` then `b`, `"[0]"` as the index 0,
    and a key holding a newline breaks the one-line message across two. The
    path itself is exact; the message is what a log line keeps.
    """
    cases = [
        ({"a.b": "x"}, dict[str, int], "at ['a.b']: "),
        ({"a": {"b": "x"}}, {"a": {"b": int}}, "at a.b: "),
        ({"[0]": "x"}, dict[str, int], "at ['[0]']: "),
        ({"": "x"}, dict[str, int], "at ['']: "),
        ({"a\nb": "x"}, dict[str, int], "at ['a\\nb']: "),
        ({"user-id": "x"}, dict[str, int], "at user-id: "),
    ]
    for value, schema, location in cases:
        with pytest.raises(ValidationError) as info:
            Validator(schema).validate(value)
        assert info.value.message.startswith(location), info.value.message
        assert "\n" not in info.value.message


def test_a_long_key_is_cut_in_every_message_and_kept_whole_in_the_path() -> None:
    """A key past eighty characters is written as its head in a message.

    A document's key is written into the message of every failure under it, so
    written whole the report is the key's length times the failures' count:
    quadratic in one JSON document. The path keeps the key whole, so it still
    indexes the value.
    """
    key = "k" * 10_000
    document = json.dumps({key: ["x"] * 1_000})
    with pytest.raises(ValidationError) as info:
        Validator(dict[str, list[int]]).validate_json(document)
    error = info.value
    assert len(str(error)) < 200_000
    assert error.errors[0]["path"] == (key, 0)
    assert str(error.errors[1]["message"]).startswith(f"at ['{'k' * 80}...][1]: ")
    assert json.loads(document)[key][1] == "x"
    # One `str` for the key, shared by the paths under it: a copy per failure
    # would make `errors` the same product the message was.
    keys = [cast("tuple[object, ...]", item["path"])[0] for item in error.errors]
    assert all(each is keys[0] for each in keys)
    assert len(keys) == 1_000


def test_the_paths_under_two_keys_name_each_its_own() -> None:
    with pytest.raises(ValidationError) as info:
        Validator(dict[str, list[int]]).validate({"a": ["x", "y"], "b": ["z"]})
    paths = [item["path"] for item in info.value.errors]
    assert paths == [("a", 0), ("a", 1), ("b", 0)]


def test_the_error_model_is_built_when_it_is_asked_for() -> None:
    """A caller that logs `str(error)` should not pay for the whole model.

    Populating the six documented attributes at raise time cost a dict per
    violation, a path per violation and six attribute writes -- and a report
    over 10,000 failing rows spent 26 ms of it whether or not anybody read a
    row. The failures are carried in Rust and the attributes are built by the
    first access that asks, so what a caller does not read is not built.

    Observable rather than timed: the value is on the instance once it has been
    read, and absent before.
    """
    with pytest.raises(ValidationError) as info:
        Validator({"a": int}).validate({"a": "x"})
    error = info.value

    # Nothing built yet, and the carried failures are the reason.
    assert "code" not in vars(error)
    assert "errors" not in vars(error)

    assert error.code == "int_type"
    assert "code" in vars(error), "the built value is cached on the instance"
    assert "errors" not in vars(error), "and only what was asked for is built"

    assert len(error.errors) == 1
    assert "errors" in vars(error)
    # A second read is the same object, not a second build.
    assert error.errors is error.errors


def test_an_uncaught_failure_prints_as_the_line_it_carries() -> None:
    """A traceback ends in the failure's class and its summary, once.

    The interpreter prints an exception group as a tree: the group's line, then
    each member in a box of its own. A failure raised as a group of one prints
    its line twice, and every log a caller writes with `logging.exception`
    prints it so. `docs/dev/errors.md` holds what that refuses.
    """
    with pytest.raises(ValidationError) as info:
        Validator({"a": int}).validate({"a": "x"})
    printed = traceback.format_exception(info.value)
    line = "at a: expected int, got 'x' [int_type]"
    assert printed[-1] == f"valgebra.ValidationError: {line}\n", printed
    assert not any("Exception Group" in line for line in printed), printed


def test_every_documented_attribute_answers_after_the_change() -> None:
    with pytest.raises(ValidationError) as info:
        Validator({"a": int, "b": str}).validate({"a": "x", "b": 1})
    error = info.value
    assert error.code == "int_type"
    assert error.path == ("a",)
    assert error.message == "at a: expected int, got 'x' [int_type]"
    assert error.expected == "int"
    assert error.value == "'x'"
    assert len(error.errors) == 2
    assert str(error).startswith("2 validation errors:")


def test_an_error_built_by_hand_reports_an_empty_model() -> None:
    """The model describes *failures*, and one built by hand has none.

    Class defaults cannot say it: a default makes ordinary lookup succeed, so
    the hook that builds the attributes would never run. The empty answers come
    from the hook instead, and the type keeps one shape.
    """
    hand = ValidationError("built by hand")
    assert hand.code == ""
    assert hand.path == ()
    assert hand.message == ""
    assert hand.expected == ""
    assert hand.value == ""
    assert hand.errors == ()
    assert str(hand) == "built by hand"


def test_an_attribute_the_model_does_not_have_is_still_an_attribute_error() -> None:
    """The hook answers six names; everything else must fall through."""
    with pytest.raises(ValidationError) as info:
        Validator(int).validate("x")
    with pytest.raises(AttributeError, match="nonesuch"):
        _ = info.value.nonesuch  # ty: ignore[missing-attribute]


def test_the_model_survives_a_process_boundary() -> None:
    """Pickling carries the built data, not the Rust object behind it."""
    with pytest.raises(ValidationError) as info:
        Validator({"a": int, "b": str}).validate({"a": "x", "b": 1})
    error = info.value

    restored = pickle.loads(pickle.dumps(error))  # noqa: S301
    assert restored.errors == error.errors
    assert restored.code == error.code
    assert restored.path == error.path
    assert str(restored) == str(error)
    # And the carrier does not travel: what crossed is the plain model.
    assert "_failures" not in vars(restored)


def test_copying_an_error_keeps_the_model() -> None:
    with pytest.raises(ValidationError) as info:
        Validator({"a": int}).validate({"a": "x"})
    error = info.value
    assert copy.copy(error).errors == error.errors
    assert copy.deepcopy(error).code == error.code


def test_a_failure_raised_while_handling_another_chains_it() -> None:
    """A failure is raised the way a Python `raise` inside a handler is.

    The exception being handled is the failure's `__context__`, and no
    `__cause__` is claimed; outside a handler there is no context at all.
    """
    validator = Validator({"a": int})
    handled = KeyError("outer")

    def validate_while_handling() -> None:
        try:
            raise handled
        except KeyError:
            validator.validate({"a": "x"})

    with pytest.raises(ValidationError) as info:
        validate_while_handling()
    assert info.value.__context__ is handled
    assert info.value.__cause__ is None
    assert not info.value.__suppress_context__
    assert info.value.code == "int_type"

    with pytest.raises(ValidationError) as info:
        validator.validate({"a": "x"})
    assert info.value.__context__ is None


def test_importing_valgebra_registers_no_module_for_its_error_hooks() -> None:
    """The hooks are code run in a namespace, and no module stands behind them.

    Built as a module, they would go through `PyImport_ExecCodeModuleEx`, which
    on PyPy loads `importlib` and `warnings` for every import of the package, and
    leave a name in `sys.modules` that no file answers to.
    """
    listing = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, valgebra; print('valgebra._error_hooks' in sys.modules)",
        ],
        capture_output=True,
        text=True,
        encoding="locale",
        check=True,
    )
    assert listing.stdout.strip() == "False"


def test_a_traceback_through_an_error_hook_names_it() -> None:
    with pytest.raises(ValidationError) as raised:
        Validator(int).validate("x")
    name = "not_an_attribute"
    with pytest.raises(AttributeError) as missing:
        getattr(raised.value, name)
    frames = [
        (frame.filename, frame.name)
        for frame in traceback.extract_tb(missing.value.__traceback__)
    ]
    assert ("<valgebra error hooks>", "__getattr__") in frames
    assert vars(ValidationError)["__getattr__"].__module__ == "valgebra._error_hooks"
