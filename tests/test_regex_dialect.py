"""The `Regex` dialect is Rust's, and the pages have to say so.

`Regex` runs the pattern natively, which is what buys the linear-time guarantee.
It also means the dialect is the Rust engine's rather than `re`'s, and the two
disagree on patterns *both* accept — so compiling successfully is not a test of
which language a pattern denotes.

Each case below pins the behavior and asserts `docs/guides/refinements.md` records it.
A reader porting patterns from `re` has no other way to find out.
"""

from __future__ import annotations

import itertools
import re
import sys
import warnings
from typing import TYPE_CHECKING, Annotated

import pytest
from hypothesis import given
from hypothesis import strategies as st

from _tree import ROOT
from valgebra import Regex, Validator

if TYPE_CHECKING:
    from collections.abc import Iterable

_PAGE = (ROOT / "docs" / "guides" / "refinements.md").read_text(encoding="utf-8")


def _matches(pattern: str, text: str) -> bool:
    """Whether valgebra's anchored native match admits ``text``."""
    return Validator(Annotated[str, Regex(pattern)]).is_valid(text)


def test_a_posix_bracket_expression_means_different_things() -> None:
    """Python has no POSIX classes, so it reads a class and a literal bracket."""
    assert _matches(r"[[:alpha:]]", "a")
    assert not _matches(r"[[:alpha:]]", "a]")

    with pytest.warns(FutureWarning):  # Python's own hint that it reads a set
        assert re.fullmatch(r"[[:alpha:]]", "a") is None
    assert re.fullmatch(r"[[:alpha:]]", "a]") is not None


def test_case_folding_stops_at_the_dotless_pair() -> None:
    """The engines fold the ASCII pair alike and the Turkish pair differently."""
    assert _matches("(?i)i", "I")
    # Written as escapes: a bare dotless i is indistinguishable from `i` in
    # source, and the point of the case is that they are different characters.
    dotless, dotted = "\u0131", "\u0130"
    assert not _matches("(?i)i", dotless)
    assert not _matches("(?i)i", dotted)

    assert re.fullmatch("(?i)i", dotless) is not None
    assert re.fullmatch("(?i)i", dotted) is not None


def test_a_property_escape_builds_here_and_where_re_builds_it_means_the_same() -> None:
    """A pattern only one engine accepts is the loudest case, and the rarest.

    `re` refuses the escape before CPython 3.16 and reads it from there, and
    where it reads it, it reads the same letters this engine does.
    """
    assert _matches(r"\p{L}+", "ab")

    re.purge()
    try:
        letters = re.compile(r"\p{L}+")
    except re.error:
        return
    assert letters.fullmatch("ab") is not None
    assert letters.fullmatch("1") is None


@pytest.mark.parametrize(
    ("pattern", "operator"),
    [
        (r"[\w--\d]", "set difference"),
        (r"[\w&&\d]", "set intersection"),
        (r"[\w~~\d]", "set symmetric difference"),
        (r"[a[bc]]", "nested set"),
    ],
    ids=["difference", "intersection", "symmetric-difference", "nested-set"],
)
def test_a_class_set_operator_is_refused_rather_than_read(
    pattern: str, operator: str
) -> None:
    """The quiet divergence is turned into a loud one.

    This engine reads each of these as an operator over classes. `re` reads
    none of them that way, so the same pattern denotes two sets and compiling it
    says nothing about which. The refusal names the operator this engine would
    have read, which is the fact a reader porting the pattern needs.
    """
    with pytest.raises(ValueError, match=operator):
        Validator(Annotated[str, Regex(pattern)])


def test_what_python_does_with_each_refused_form() -> None:
    """`re`'s three answers, which are why the refusal covers all three.

    The forms are not one case. Before CPython 3.16 `re` **raises** on a doubled
    hyphen, **warns** that it may one day read the two symbol operators, and says
    **nothing at all** about a nested set — so a reader who ported a pattern
    would find out at once, eventually, or never. From 3.16 it reads the doubled
    hyphen and the doubled ampersand as this engine does and still warns on the
    third. Each answer is read off `re` itself, so the test holds whichever one
    the interpreter gives. The nested set is the one this refusal is most for,
    and it is the one no reservation in `re` would have caught.
    """
    re.purge()
    with warnings.catch_warnings():
        # It warns *and* raises where it raises, and the raise is the reading.
        warnings.simplefilter("ignore", FutureWarning)
        try:
            difference = re.compile(r"[\w--\d]")
        except re.error:
            difference = None
    if difference is not None:
        assert difference.fullmatch("a") is not None
        assert difference.fullmatch("1") is None

    with warnings.catch_warnings(record=True) as warned:
        warnings.simplefilter("always")
        intersection = re.compile(r"[\w&&\d]")
    if not any(issubclass(w.category, FutureWarning) for w in warned):
        assert intersection.fullmatch("1") is not None
        assert intersection.fullmatch("a") is None

    with pytest.warns(FutureWarning):
        re.compile(r"[\w~~\d]")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # One of `a [ b c`, then a literal `]`. This engine would have read the
        # union of `a` and `[bc]`, and the two share not one string.
        assert re.compile(r"[a[bc]]").fullmatch("a]") is not None
        assert re.compile(r"[a[bc]]").fullmatch("b") is None


@pytest.mark.parametrize(
    "pattern",
    ["a--b", "[--]", r"[\--/]", r"[\w\-\-\d]", r"[[:alpha:]]"],
    ids=["outside-a-class", "hyphens-alone", "escaped-range", "escaped", "posix"],
)
def test_a_form_the_two_engines_agree_on_is_not_refused(pattern: str) -> None:
    """A refusal wider than the reservation it mirrors turns away a valid pattern.

    Each of these carries the characters and none of them carries the operator:
    outside a class they are literals to both engines, hyphens that are the whole
    of a class are literal to both, one escaped is literal or starts a range to
    both, and a POSIX class is the divergence the page documents above rather than
    one it hides.
    """
    assert Validator(Annotated[str, Regex(pattern)]) is not None


#: What a pattern is drawn from, by the place where the two grammars are read
#: closest: what verbose mode skips, a class's members, and a group's opening. A
#: spelling this dialect alone has, `(?i)` past the start or `\p{L}`, is no token.
_VERBOSE = ("a", " ", "\u00a0", "\t", "#", "\n", "\\", "(", "?", ":", ")", "*")
_CLASS = ("a", "]", "^", "-", "&", "~", "[", ":", " ", "\\", "#")
_TOKENS = (
    *("(?x:", "(?-x:", "(?:", "(", "(?P<n>", ")", ")", "|", "a", "b", "1", ":", "?"),
    *("[", "[^", "]", "]", "-", "--", "&&", "&", "~~", "[:foo:]", "^", "\\-", "\\]"),
    *(" ", "\u00a0", "\u2003", "#", "\n", "\\\n", "\\", "\\\\", "\\#", "\\ "),
    *("{2}", "{1,2}", "{1, 2}", "*", "?", "+", "\\x41", "\\x4", "\\d", "\\b", "\\w"),
)
_READ = [
    "".join(letters)
    for length in range(4)
    for letters in itertools.product("a1 \u00a0", repeat=length)
] + [chr(code) for code in range(0x80)]


def _read_apart(
    patterns: Iterable[str], texts: Iterable[str] = _READ
) -> list[tuple[str, str]]:
    """Every pattern that builds here and that `re` refuses or reads otherwise."""
    apart = []
    for pattern in patterns:
        try:
            schema = Validator(Annotated[str, Regex(pattern)])
        except ValueError:
            continue
        with warnings.catch_warnings():
            # `re` warns that it may read a doubled symbol as an operator later.
            warnings.simplefilter("ignore", FutureWarning)
            try:
                reference = re.compile(pattern)
            except re.error as error:
                apart.append((pattern, str(error)))
                continue
        for text in texts:
            if schema.is_valid(text) != (reference.fullmatch(text) is not None):
                apart.append((pattern, repr(text)))
                break
    return apart


@pytest.mark.parametrize(
    ("before", "tokens", "after"),
    [("(?x)", _VERBOSE, ""), ("[", _CLASS, "]"), ("(?x)[", _CLASS, "]")],
    ids=["verbose", "class", "verbose class"],
)
def test_every_short_pattern_that_builds_is_read_as_re_reads_it(
    before: str, tokens: tuple[str, ...], after: str
) -> None:
    """A pattern both engines take and read as two sets is refused, not built.

    Every pattern of up to three tokens, since what parts the two grammars is which
    character stands beside which.
    """
    drawn = (
        before + "".join(chosen) + after
        for length in range(4)
        for chosen in itertools.product(tokens, repeat=length)
    )
    assert _read_apart(drawn) == []


@given(
    st.sampled_from(["", "(?x)"]),
    st.lists(st.sampled_from(_TOKENS), min_size=1, max_size=9),
)
def test_a_pattern_that_builds_is_read_as_re_reads_it(
    before: str, tokens: list[str]
) -> None:
    pattern = before + "".join(tokens)
    assert _read_apart([pattern]) == []


@pytest.mark.parametrize(
    ("pattern", "said"),
    [
        (re.compile("10\u00a0kg", re.VERBOSE), r"`\\u00a0` to mean it"),
        ("(?x)\\d+ # digits \\\nkg", "at the end of a comment"),
        ("(?x)( ?:a)", r"apart from the `\(` before it"),
        (r"(?x)\x4 1", "inside the escape"),
        ("[--a]", r"`\\-` for a hyphen"),
        ("[]-a]", "reads a range from it"),
        ("[---]", "set difference from CPython 3.16"),
        ("[^----]", r"`\\-` for a hyphen"),
        ("[&&a]", "set intersection"),
        ("[~~a]", "set symmetric difference"),
        ("[[:letter:]]", "nested set"),
    ],
)
def test_a_pattern_the_engines_read_apart_is_refused(
    pattern: object, said: str
) -> None:
    marker = Regex(pattern) if isinstance(pattern, str) else pattern
    with pytest.raises(ValueError, match=said):
        Validator(Annotated[str, marker])


def test_a_verbose_pattern_may_end_in_a_comment() -> None:
    """The anchor a whole-string match needs does not eat the pattern's comment.

    In extended mode a `#` runs to the end of the line, so a pattern ending in a
    comment would swallow the closing half of the anchor. It is the form a
    reader writes a long pattern in, and `re` accepts it.
    """
    pattern = r"""(?x)
        \d{4}   # year
        -
        \d{2}   # month
    """
    assert _matches(pattern, "2026-09")
    assert not _matches(pattern, "2026-09-15")
    assert re.fullmatch(pattern, "2026-09", re.VERBOSE) is not None


@pytest.mark.parametrize(
    ("pattern", "text", "ours"),
    [
        (r"\s", "\x1c", False),
        (r"\s", "\x1f", False),
        (r"\w", "\u0301", True),
        (r"\w", "\u00b2", False),
        ("a\\b\u0301", "a\u0301", False),
        ("a$\n", "a\n", False),
    ],
    ids=[
        "file-separator",
        "unit-separator",
        "combining-mark",
        "superscript-two",
        "boundary-before-a-mark",
        "dollar-before-a-newline",
    ],
)
def test_a_class_or_an_anchor_the_engines_read_apart(
    pattern: str, text: str, *, ours: bool
) -> None:
    r"""Both engines build these, and each admits what the other refuses.

    The Unicode tables behind `\s` and `\w` are not `re`'s, and `re`'s `$`
    also matches before a final newline. Each is named on the refinements page.
    """
    assert _matches(pattern, text) is ours
    assert (re.fullmatch(pattern, text) is not None) is not ours


def test_a_non_boundary_matches_the_empty_string() -> None:
    r"""`\B` matches the empty string here, and in `re` only from 3.14."""
    assert _matches(r"\B", "")
    assert (re.fullmatch(r"\B", "") is not None) == (sys.version_info >= (3, 14))


@pytest.mark.parametrize(
    ("pattern", "said"),
    [
        ("[ a]", "whitespace inside a character class"),
        ("[#a]", "`#` inside a character class"),
    ],
    ids=["space", "hash"],
)
def test_a_verbose_class_member_is_refused_rather_than_dropped(
    pattern: str, said: str
) -> None:
    """Under verbose mode `re` keeps a class's space and `#`; this engine does not.

    It ignores the space, so `[ a]` admitted no space where `re` admits one, and
    it starts a comment at the `#`, which swallowed the class's `]` and failed
    with a parse error naming no cause. Both are refused by what the character
    does here, and an escaped one is a member to both engines.
    """
    member = pattern[1]
    assert re.fullmatch(pattern, member, re.VERBOSE) is not None
    with pytest.raises(ValueError, match=said):
        Validator(Annotated[str, re.compile(pattern, re.VERBOSE)])
    escaped = pattern.replace(member, "\\" + member)
    assert _matches("(?x)" + escaped, member)
    assert re.fullmatch(escaped, member, re.VERBOSE) is not None


@pytest.mark.parametrize(
    ("pattern", "said"),
    [
        ("a?+", "possessive"),
        (r"\d++\d", "possessive"),
        ("a{2}+", "possessive"),
        ("a{1, 3}", "whitespace inside the counted repetition"),
        ("(?x)a{1, 3}", "whitespace inside the counted repetition"),
        ("a{2}{3}", "multiple repeat"),
        ("a**", "multiple repeat"),
        ("(?x)a* ?", "multiple repeat"),
        ("^*", "nothing to repeat"),
        (r"\b+", "nothing to repeat"),
    ],
    ids=[
        "optional",
        "digits",
        "count",
        "spaced-count",
        "verbose-spaced-count",
        "stacked-count",
        "stacked-star",
        "verbose-stacked",
        "quantified-anchor",
        "quantified-boundary",
    ],
)
def test_a_quantifier_the_engines_read_apart_is_refused(
    pattern: str, said: str
) -> None:
    """A possessive quantifier and a spaced count are two sets, both accepted.

    This engine reads a `+` after a quantifier as a second repetition and a
    count with whitespace in its braces as the count, and both build here.
    """
    with pytest.raises(ValueError, match=said):
        Validator(Annotated[str, Regex(pattern)])


def test_what_python_does_with_each_quantifier_refused() -> None:
    """`re` reads a `+` after a quantifier as possessive, and a spaced brace as text.

    Possessive is not this engine's `(?:a?)+`, which admits `"aa"`. A brace
    that is not exactly a count is literal text to `re`, in verbose mode too,
    where the whitespace after the literal brace is dropped.
    """
    assert re.fullmatch("a?+", "aa") is None
    assert re.fullmatch(r"\d++\d", "12") is None
    assert _matches("(?:a?)+", "aa")
    assert re.fullmatch("a{1, 3}", "a{1, 3}") is not None
    assert re.fullmatch("a{1, 3}", "aa") is None
    assert re.fullmatch("(?x)a{1, 3}", "a{1,3}") is not None


@pytest.mark.parametrize(
    ("pattern", "said"),
    [
        ("a{2}{3}", "multiple repeat"),
        ("a**", "multiple repeat"),
        ("a*??", "multiple repeat"),
        ("(?x)a* ?", "multiple repeat"),
        ("^*", "nothing to repeat"),
        (r"\b+", "nothing to repeat"),
    ],
)
def test_re_refuses_each_quantifier_on_no_atom(pattern: str, said: str) -> None:
    """`re` repeats an atom only, and refuses the rest in the words quoted.

    This engine reads each: `a{2}{3}` as `a{6}`, which admits `"aaaaaa"`, and
    `^*` as the empty match. Grouped, the same repetition is one both read.
    """
    with pytest.raises(re.error, match=said):
        re.compile(pattern)
    assert re.fullmatch("(?:a{2}){3}", "aaaaaa") is not None
    assert _matches("(?:a{2}){3}", "aaaaaa")


@pytest.mark.parametrize(
    "topic",
    [
        "[[:alpha:]]",
        r"\p{L}",
        "case folding",
        "set symmetric difference",
        "under verbose mode",
        "no-break space",
        "in a verbose comment",
        "first in a class",
        r"\x1c",
        "combining mark",
        "before a final newline",
        r"\B` on the empty string",
        "possessive",
        "whitespace in its braces",
        "multiple repeat",
        "nothing to repeat",
    ],
    ids=[
        "posix-classes",
        "property-escapes",
        "case-folding",
        "class-set-operators",
        "verbose-classes",
        "verbose-whitespace",
        "verbose-comment",
        "class-head",
        "separators",
        "word-characters",
        "dollar",
        "non-boundary",
        "possessive-quantifier",
        "spaced-count",
        "stacked-quantifier",
        "quantified-assertion",
    ],
)
def test_the_page_names_the_divergence(topic: str) -> None:
    """Each class a reader can hit is one the refinements page names.

    Matched case-insensitively: prose capitalizes at the start of a sentence,
    and the assertion is about the topic being covered, not its typography.
    """
    assert topic.lower() in _PAGE.lower(), (
        f"docs/guides/refinements.md does not mention {topic!r}; a pattern valid in "
        "both engines can denote different sets, and nothing else says so"
    )


@pytest.mark.parametrize(
    ("pattern", "spelled"),
    [
        ("(?=a)a", "(?=...)"),
        ("(?<=a)b", "(?<=...)"),
        (r"(a)\1", r"\1"),
        ("(?P<n>a)(?P=n)", "(?P=name)"),
        ("(?>a)b", "(?>...)"),
        ("(a)?(?(1)b|c)", "(?(1)...|...)"),
        ("a(?#c)b", "(?#...)"),
        (r"\N{BULLET}", r"\N{BULLET}"),
        ("(?a)a", "(?a)"),
        (r"a\Z", r"\Z"),
        ("a{,3}", "{,n}"),
    ],
)
def test_a_form_only_re_reads_is_refused_by_the_parse(
    pattern: str, spelled: str
) -> None:
    """The loud direction: `re` compiles each, and this engine's parse refuses it.

    No arm of the dialect's scan reads these forms. The parse raises before
    anything reads the pattern as another set, naming the pattern, and the page
    lists each for a reader porting one from `re`.
    """
    re.compile(pattern)
    with pytest.raises(ValueError, match="invalid regular expression"):
        Validator(Annotated[str, Regex(pattern)])
    assert f"`{spelled}`" in _PAGE, (
        f"docs/guides/refinements.md does not list {spelled}"
    )


#: What a class is drawn from about the surrogates, which no text holds, and the
#: characters each is asked of.
_SIDES = (
    *(r"\uD7FF", r"\uE000", r"\uD7FE", r"\uE001", r"\x00-\uD7FF", r"\uE000-\uFFFD"),
    *(r"\U00010000-\U0010FFFF", r"\uD7FF-\uE000", r"\D", r"\W", r"\S", r"\d", "a", "_"),
)
_ABOUT = [chr(code) for code in (0xD7FE, 0xD7FF, 0xE000, 0xE001, 0xFFFD, 0x1F600)]


# TRUST: The regular-expression parser reads a class as the set it writes.
@pytest.mark.parametrize("opening", ["[", "[^"])
def test_a_class_about_the_surrogates_is_read_as_re_reads_it(opening: str) -> None:
    """A class whose ranges stop at U+D7FF and start at U+E000 is the set it writes.

    The parser alone negates such a class into one that keeps the two characters.
    """
    drawn = (
        f"{opening}{''.join(chosen)}]"
        for length in range(1, 4)
        for chosen in itertools.combinations(_SIDES, length)
    )
    assert _read_apart(drawn, _ABOUT) == []


def test_a_negated_class_split_at_the_surrogates_is_related_as_it_is_read() -> None:
    both = Validator(Annotated[str, Regex(r"^[^\x{D7FF}\x{E000}]$")])
    one = Annotated[str, Regex(r"^[^\x{D7FF}]$")]
    assert both.relation_to(one) == "subset"
    assert Validator(one).relation_to(both) == "not_subset"
    every = r"[^\x00-\uD7FF\uE000-\U0010FFFF]"
    assert Validator(Annotated[str, Regex(every)]).is_empty()
