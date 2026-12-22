from valgebra import Validator, anything


def test_records_are_closed_by_default() -> None:
    v = Validator({"name": str, "age?": int})
    assert v.is_valid({"name": "Ada"})
    assert not v.is_valid({"name": "Ada", "extra": 1})


def test_a_clause_over_every_key_admits_undeclared_keys() -> None:
    v = Validator({"name": str, "age?": int, anything: anything})
    assert v.is_valid({"name": "Ada", "extra": 1})
    assert v.is_valid({"name": "Ada"})
    # declared fields are still checked
    assert not v.is_valid({"name": 1})
    assert not v.is_valid({"name": "Ada", "age": "x"})
    # and a required one is still required
    assert not v.is_valid({"other": 1})


# THEORY: openness-is-the-default-field
def test_a_nested_record_says_its_own_openness() -> None:
    value = {"user": {"name": "Ada", "role": "admin"}, "meta": 1}
    outer = Validator({"user": {"name": str}, anything: anything})
    assert not outer.is_valid(value)
    assert outer.is_valid({"user": {"name": "Ada"}, "meta": 1})
    both = Validator({"user": {"name": str, anything: anything}, anything: anything})
    assert both.is_valid(value)


def test_an_open_record_renders_as_the_record_that_rebuilds_it() -> None:
    # The catch-all renders as the entry it is. `{'name': str, ...}` would read
    # better and rebuild a *different* schema: `...` is a dict key like any
    # other, so the frontend reads it back as `Literal[Ellipsis]` and the record
    # comes out closed with an odd field.
    free = Validator({"name": str, anything: anything})
    assert repr(free) == "{'name': str, anything: anything}"
    assert repr(Validator({"name": str})) == "{'name': str}"
