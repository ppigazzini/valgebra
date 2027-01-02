//! Where the two regex engines read one pattern as two languages, and the
//! forms refused for it.
//!
//! The engine here is Rust's, and a pattern Python spells and this one does not
//! raises at build: the parse fails and the caller reads the parse error. That
//! is the loud direction, and it needs no help.
//!
//! The quiet direction is a pattern **both** engines accept and read
//! differently. Inside a character class, `--`, `&&` and `~~` combine classes
//! here and are literal characters to Python, and a nested `[` opens a class
//! here and is a literal `[` there. `[\w--\d]` is the non-digit word characters
//! under this engine and the word characters plus `-` under `re`, and nothing
//! about compiling it says so.
//!
//! `re` gives three different answers to the four forms, and that is the
//! argument for refusing all of them rather than trusting it to object:
//!
//! - `[\w--\d]` **raises**, so a ported pattern fails there at once;
//! - `[\w&&\d]` and `[\w~~\d]` **warn** that `re` may one day read them as
//!   operators, which is a reservation rather than a verdict;
//! - `[a[bc]]` says **nothing at all**, which is the case this is most for.
//!
//! A pattern read with another engine's meaning is a wrong answer a caller
//! cannot see, so each is refused by the name *this* engine would have read it
//! under -- the fact a reader porting the pattern needs, and for two of the
//! three a sentence `re` has already shown them.
//!
//! A class's first members are read apart as well, where `re` never warns. `&&`
//! and `~~` are operators here there too, so `[&&a]` holds nothing here and `&`
//! and `a` there. And a range `re` reads from a first `-` or `]` is the members it
//! is spelled with here: `[--a]` is `-` and `a`, and there the fifty-three
//! characters between. Three hyphens first are one hyphen here, and there, from
//! `CPython` 3.16, a hyphen and the operator: `[---]` is refused and `[----]` is empty.
//!
//! Three escapes part the two outside a class, the same quiet way: `\<` and
//! `\>` are the start and end of a word here and a literal `<` and `>` to `re`,
//! and `\b{start}` is a named word boundary here and, to `re`, a boundary
//! followed by the literal `{start}`. `\<b\>` admits `"b"` here and `"<b>"`
//! there. Each is refused by what it asserts here.
//!
//! Verbose mode parts them inside a class: `re` keeps a space and a `#` as
//! members, and this engine ignores the space and starts a comment at the `#`.
//! `[ a]` admits a space under `re` and not here, which is quiet, and `[#a]`
//! swallows the class's own `]`, which fails with a parse error that names no
//! cause. Both are refused, by what the character does here.
//!
//! And outside one, where both ignore whitespace and read a comment to the end
//! of its line. The whitespace `re` ignores is ASCII's six characters, and this
//! engine ignores the rest of Unicode's too, so a no-break space is a character of
//! the text there and nothing here. A `\` in a comment escapes the character
//! after it to `re`, a line's end included, so a comment ending in one runs on
//! through the next line there and stops here. Each is refused, and so are two
//! that `re` refuses and this engine reads, skipping what stands inside them: a
//! space between `(` and the `?` that says what the group is, and one between the
//! digits of an escape.
//!
//! Two quantifier spellings part them the same quiet way. A `+` after a
//! quantifier makes it possessive to `re` and is a second repetition here:
//! `a?+` refuses `"aa"` there and admits it here. And this engine reads a count
//! with whitespace in its braces, `a{1, 3}`, as the count, where `re` reads a brace that is not exactly a count as text, in
//! verbose mode too -- and in verbose mode this engine skips a comment there as
//! well. Each is refused by what it is here. The escapes that take braces --
//! `\p{..}`, `\P{..}`, `\x{..}`, `\u{..}`, `\U{..}` -- are skipped whole, so
//! their braces are no count and the quantifier after one is the first.
//!
//! The converse direction is a pattern this engine spells and `re` does not,
//! which builds here with a meaning no `re` call can check. `re` repeats an
//! atom and nothing else: a quantifier on a quantifier is "multiple repeat"
//! to it, and one on an assertion "nothing to repeat", where this engine reads
//! `a{2}{3}` as `a{6}`, `a**` as `(?:a*)*` and `^*` as the empty match. Each is
//! refused in `re`'s words. A `?` right after a quantifier makes it lazy and
//! a `+` possessive, and only right after: past a space or a comment in
//! verbose mode, `re` reads either as a quantifier of its own.

use std::iter::Peekable;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Refuse a pattern both engines accept and read as two sets: a class carrying
/// an operator `re` reserves, and each other form the module names.
///
/// The scan is a character walk rather than a parse: it needs only to know
/// whether it stands inside a class, which `\` escapes and `[`/`]` delimit, and
/// a pattern whose classes do not balance is refused by the compile that
/// follows this. A form found outside a class is nothing -- `a--b` is three
/// literals to both engines -- so the position is what decides, as it does in
/// `re`.
pub(crate) fn reject_reserved_class_syntax(pattern: &str) -> PyResult<()> {
    let chars: Vec<char> = pattern.chars().collect();
    let mut cursor = chars.iter().copied().enumerate().peekable();
    let mut inside = false;
    // Whether verbose mode is on where the cursor stands, and what it was
    // outside each group the cursor is inside, which the group's `)` restores.
    let mut verbose = false;
    let mut outer: Vec<bool> = Vec::new();
    // What stands before a quantifier outside a class, which decides whether
    // `re` reads one there at all.
    let mut before = Before::Atom;
    // The cursor advances by taking from the iterator and never by arithmetic,
    // so the scan terminates by construction: an arm that looks ahead either
    // takes what it saw or leaves it for the next turn.
    while let Some((at, here)) = cursor.next() {
        let next = cursor.peek().copied();
        let previous = std::mem::replace(&mut before, Before::Atom);
        match here {
            // Inside a class in verbose mode, the two characters the engines
            // read differently, before any arm below reads them as members.
            symbol if inside && verbose && (symbol.is_whitespace() || symbol == '#') => {
                return Err(verbose_member(symbol, pattern, at));
            }
            // Outside one, whitespace both skip, which leaves what it follows
            // where it was, a quantifier no longer right before the cursor.
            symbol if verbose && symbol.is_whitespace() => {
                if !symbol.is_ascii() {
                    return Err(skipped_here_alone(symbol, pattern, at));
                }
                before = previous.skipped();
            }
            '(' if !inside => {
                outer.push(verbose);
                // `(?flags)` sets them for the rest of the group it stands in,
                // so it is no group of its own; `(?flags:` sets them for the
                // group it opens. Anything else opens a group that inherits.
                if let Some((flags, scoped)) = inline_flags(chars.get(at + 1..).unwrap_or_default())
                {
                    if !scoped {
                        outer.pop();
                    }
                    verbose = flags.unwrap_or(verbose);
                    // Past the flags and their `)` or `:`, taken from the
                    // iterator so the scan still ends by construction.
                    for _ in 0..=flags_length(chars.get(at + 1..).unwrap_or_default()) {
                        cursor.next();
                    }
                } else {
                    before = Before::Opening;
                }
            }
            ')' if !inside => verbose = outer.pop().unwrap_or(verbose),
            '#' if verbose => {
                read_comment(&mut cursor, pattern)?;
                before = previous.skipped();
            }
            // An escape carries its character with it, whichever side of a
            // class it is on: `[\[&&x]` holds an operator and no nested set.
            '\\' => {
                if read_escape(&mut cursor, (inside, verbose), pattern, at)? {
                    before = Before::Assertion;
                }
            }
            // An anchor is an assertion outside a class and a member inside
            // one, and the arm takes no guard: what it sets is replaced at the
            // next character, and inside a class no arm reads it.
            '^' | '$' => before = Before::Assertion,
            '?' | '*' | '+' if !inside => before = previous.quantified(here, pattern, at)?,
            '{' if !inside => {
                if let Some((length, spaced)) =
                    counted(chars.get(at + 1..).unwrap_or_default(), verbose)
                {
                    if let Some(what) = spaced {
                        return Err(spaced_count(what, pattern, at));
                    }
                    for _ in 0..length {
                        cursor.next();
                    }
                    before = previous.quantified('{', pattern, at)?;
                }
            }
            '[' if !inside => {
                inside = true;
                // A `^` negates the class and is not a member of it, so the
                // first member is what follows.
                if next.map(|(_, symbol)| symbol) == Some('^') {
                    cursor.next();
                }
                let first = cursor.peek().map_or(chars.len(), |&(where_, _)| where_);
                let members = chars.get(first..).unwrap_or_default();
                for _ in 0..first_members(members, pattern, at)? {
                    cursor.next();
                }
            }
            // A `]` outside a class is a literal and closes nothing, so this
            // arm takes no guard: the flag is already down, and putting it down
            // again is the same statement.
            ']' => inside = false,
            // `[:name:]` is a POSIX class, which this engine reads and `re`
            // does not -- a divergence `docs/guides/refinements.md` names, with the
            // example that shows how the two read it. It is skipped whole, so
            // an operator after it is still read as one. Every other `[` inside a
            // class opens a nested set, which is a union here and literal
            // characters there.
            '[' => {
                let Some(length) = posix_class(chars.get(at + 1..).unwrap_or_default()) else {
                    return Err(reserved("nested set", pattern, at));
                };
                for _ in 0..length {
                    cursor.next();
                }
            }
            '-' | '&' | '~' if inside && next.map(|(_, symbol)| symbol) == Some(here) => {
                let what = match here {
                    '-' => "set difference",
                    '&' => "set intersection",
                    _ => "set symmetric difference",
                };
                return Err(reserved(what, pattern, at));
            }
            _ => {}
        }
    }
    Ok(())
}

/// What stands before a quantifier outside a class, as `re` reads it: a
/// quantifier repeats an atom, and `re` refuses one on anything else.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Before {
    /// A `(` that sets no flags, whose `?` right after says what the group is.
    Opening,
    /// That `(` and a verbose space or comment past it. A `?` there repeats
    /// nothing to `re`, and says what the group is here.
    Opened,
    /// An atom, a group or a class closed, or the start: what a quantifier
    /// repeats, or what the compile refuses to.
    Atom,
    /// A quantifier just read, which a `?` right after makes lazy and a `+`
    /// right after makes possessive to `re`.
    Quantifier,
    /// A quantifier made lazy, or one a verbose space or comment follows: a
    /// quantifier after it repeats a repetition.
    Repeated,
    /// An assertion, `^`, `$`, `\A`, `\z`, `\b` or `\B`, which matches no
    /// character for a quantifier to repeat.
    Assertion,
}

impl Before {
    /// What stands before the cursor after a verbose space or comment: the
    /// same, except that a quantifier is no longer right before it.
    const fn skipped(self) -> Before {
        match self {
            Before::Opening => Before::Opened,
            Before::Quantifier => Before::Repeated,
            other => other,
        }
    }

    /// What stands before the cursor after the quantifier `symbol` at `at`,
    /// `{` for a count, or the refusal `re`'s grammar gives it.
    fn quantified(self, symbol: char, pattern: &str, at: usize) -> PyResult<Before> {
        match (self, symbol) {
            (Before::Opened, '?') => Err(split_opening(pattern, at)),
            (Before::Atom | Before::Opening | Before::Opened, _) => Ok(Before::Quantifier),
            (Before::Quantifier, '?') => Ok(Before::Repeated),
            (Before::Quantifier, '+') => Err(possessive(pattern, at)),
            (Before::Quantifier | Before::Repeated, _) => Err(multiple_repeat(pattern, at)),
            (Before::Assertion, _) => Err(nothing_to_repeat(pattern, at)),
        }
    }
}

/// Read the escape whose `\` sits at `at`, taking its character from the
/// cursor, and answer whether it is an assertion outside a class.
///
/// Outside a class three escapes are assertions here and literals to `re`:
/// `\<` and `\>` the start and end of a word, and `\b{` the start of a named
/// word boundary, where `re` reads a boundary and a literal `{`. Each is
/// refused. An escape that takes braces takes them whole, so they are no
/// count; one that never closes is the compile's to refuse. In verbose mode this
/// engine skips what stands between the digits of a hexadecimal escape too, and
/// `re` refuses the escape as incomplete.
fn read_escape<I: Iterator<Item = (usize, char)>>(
    cursor: &mut Peekable<I>,
    (inside, verbose): (bool, bool),
    pattern: &str,
    at: usize,
) -> PyResult<bool> {
    let escaped = cursor.next().map(|(_, symbol)| symbol);
    if inside {
        return Ok(false);
    }
    let braced = cursor.peek().map(|&(_, symbol)| symbol) == Some('{');
    let boundary = match escaped {
        Some('<') => Some(("\\<", "the start of a word", "`<`")),
        Some('>') => Some(("\\>", "the end of a word", "`>`")),
        Some('b') if braced => Some(("\\b{", "a named word boundary", "`\\b\\{`")),
        _ => None,
    };
    if let Some(boundary) = boundary {
        return Err(word_boundary(boundary, pattern, at));
    }
    let digits = match escaped {
        Some('x') => 2,
        Some('u') => 4,
        Some('U') => 8,
        _ => 0,
    };
    if braced && (digits > 0 || matches!(escaped, Some('p' | 'P'))) {
        for (_, symbol) in cursor.by_ref() {
            if symbol == '}' {
                break;
            }
        }
    } else if verbose {
        for _ in 0..digits {
            match cursor.peek() {
                Some(&(_, symbol)) if symbol.is_whitespace() || symbol == '#' => {
                    return Err(split_escape(pattern, at));
                }
                _ => cursor.next(),
            };
        }
    }
    Ok(matches!(escaped, Some('A' | 'z' | 'b' | 'B')))
}

/// Read a verbose comment past its `#`, which runs to the end of its line and in
/// which a `[` opens nothing.
///
/// `re` reads a `\` with the character after it there too, so a line's end behind
/// one does not end the comment, and the end of the pattern behind one is an error.
fn read_comment<I: Iterator<Item = (usize, char)>>(cursor: &mut I, pattern: &str) -> PyResult<()> {
    let mut escaping = None;
    for (at, symbol) in cursor {
        match (escaping, symbol) {
            (Some(escape), '\n') => return Err(comment_runs_on(pattern, escape)),
            (None, '\n') => return Ok(()),
            (None, '\\') => escaping = Some(at),
            _ => escaping = None,
        }
    }
    escaping.map_or(Ok(()), |escape| Err(comment_runs_on(pattern, escape)))
}

/// How many characters the first members of a class take, where position decides
/// what they are: a run of hyphens, or a `]`, which is a member there and not the
/// class's close.
///
/// This engine reads each as a member of its own. `re` reads one with a `-` after
/// it as the start of a range, unless the class closes there: `[--a]` and `[]-a]`
/// are ranges to it, and `[--]` and `[]-]` are two members to both. A `]` before
/// `--` is left to the operator the two hyphens are here. After a first `-` they are
/// members here, and the operator to `re` from `CPython` 3.16.
fn first_members(members: &[char], pattern: &str, at: usize) -> PyResult<usize> {
    match members {
        [']', '-', end, ..] if !matches!(end, ']' | '-') => Err(range_from_first(']', pattern, at)),
        [']', ..] => Ok(1),
        ['-', '-', '-', ..] => Err(difference_from_first(pattern, at)),
        ['-', '-', end, ..] if *end != ']' => Err(range_from_first('-', pattern, at)),
        ['-', '-', ..] => Ok(2),
        _ => Ok(0),
    }
}

/// How many characters of `rest`, which follows a `[` inside a class, a POSIX
/// class takes through its `:]`, or `None` where it is none: this engine reads any
/// other name as a nested set of its characters.
fn posix_class(rest: &[char]) -> Option<usize> {
    // As long as the longest there is, `:^xdigit:]`.
    let rest: String = rest.iter().take(10).collect();
    let name = rest.strip_prefix(':')?;
    let (name, _) = name.split_once(":]")?;
    let known = [
        "alnum", "alpha", "ascii", "blank", "cntrl", "digit", "graph", "lower", "print", "punct",
        "space", "upper", "word", "xdigit",
    ];
    known
        .contains(&name.strip_prefix('^').unwrap_or(name))
        .then_some(name.len() + 3)
}

/// Read an inline flag group at the start of `rest`, which follows a `(`.
///
/// `?` then flag letters, an optional `-` before the ones turned off, and a
/// `)` or a `:`. Answers what the group does to verbose mode -- `Some(true)`,
/// `Some(false)`, or `None` where it names no `x` -- and whether it opens a
/// group of its own, or `None` where `rest` is no flag group at all.
fn inline_flags(rest: &[char]) -> Option<(Option<bool>, bool)> {
    let (&'?', letters) = rest.split_first()? else {
        return None;
    };
    let mut on = true;
    let mut verbose = None;
    for &letter in letters {
        match letter {
            ')' => return Some((verbose, false)),
            ':' => return Some((verbose, true)),
            '-' => on = false,
            'x' => verbose = Some(on),
            'i' | 'm' | 's' | 'U' | 'u' | 'R' => {}
            _ => return None,
        }
    }
    None
}

/// Read a counted repetition at the start of `rest`, which follows a `{`, as
/// this engine reads one. Answers how many characters it takes through its
/// `}`, and what it carries that `re` reads as text: `Some("whitespace")`,
/// `Some("a comment")`, or `None` for a count both engines read alike. `None`
/// overall where `rest` is no count here, which the compile refuses.
///
/// The grammar is this engine's: a number, then an optional comma and a
/// second number, closed by `}`. Whitespace may stand around a number in every
/// mode; in verbose mode whitespace and a comment may stand anywhere, the
/// digits of a number included. So `a{1 ,3}` is a count in both modes and
/// `a{1, }` in neither, and nothing this engine refuses is called a count.
fn counted(rest: &[char], verbose: bool) -> Option<(usize, Option<&'static str>)> {
    let mut count = Count {
        rest,
        at: 0,
        verbose,
        spaced: None,
    };
    count.skip(false);
    count.number()?;
    if count.peek() == Some(',') {
        count.at += 1;
        count.skip(false);
        if count.peek() != Some('}') {
            count.number()?;
        }
    }
    (count.peek() == Some('}')).then_some((count.at + 1, count.spaced))
}

/// A cursor over the inside of a counted repetition, for [`counted`].
struct Count<'a> {
    rest: &'a [char],
    at: usize,
    verbose: bool,
    /// The first thing read that `re` would read as text.
    spaced: Option<&'static str>,
}

impl Count<'_> {
    fn peek(&self) -> Option<char> {
        self.rest.get(self.at).copied()
    }

    /// Skip what this engine skips here: whitespace and a comment in verbose
    /// mode, and with `always`, whitespace in every mode.
    ///
    /// Each turn takes a character or returns, and each loop here is bounded
    /// by the characters there are besides: a loop that ends only because a
    /// cursor moves is one a mutation of the move runs forever.
    fn skip(&mut self, always: bool) {
        for _ in 0..self.rest.len() {
            match self.peek() {
                Some(symbol) if symbol.is_whitespace() && (always || self.verbose) => {
                    self.spaced = self.spaced.or(Some("whitespace"));
                    self.at += 1;
                }
                Some('#') if self.verbose => {
                    self.spaced = Some("a comment");
                    for _ in 0..self.rest.len() {
                        let Some(symbol) = self.peek() else {
                            break;
                        };
                        self.at += 1;
                        if symbol == '\n' {
                            break;
                        }
                    }
                }
                _ => return,
            }
        }
    }

    /// One number of a count: ASCII digits, with whitespace around them in
    /// every mode and between them in verbose mode. `None` where there is no
    /// digit.
    fn number(&mut self) -> Option<()> {
        self.skip(true);
        let mut digits = 0;
        for _ in 0..self.rest.len() {
            if !self.peek().is_some_and(|symbol| symbol.is_ascii_digit()) {
                break;
            }
            digits += 1;
            self.at += 1;
            self.skip(false);
        }
        self.skip(true);
        (digits > 0).then_some(())
    }
}

/// How many characters of `rest` an inline flag group takes before its `)` or
/// `:`, counting the `?`.
fn flags_length(rest: &[char]) -> usize {
    rest.iter()
        .take_while(|&&symbol| symbol != ')' && symbol != ':')
        .count()
}

/// The refusal for a space or a `#` inside a class under verbose mode.
fn verbose_member(here: char, pattern: &str, index: usize) -> PyErr {
    let (what, instead) = match here {
        '#' => ("`#`", r"`\#`".to_owned()),
        ' ' => ("whitespace", r"`\ ` or `\x20`".to_owned()),
        other => ("whitespace", escape_of(other)),
    };
    PyValueError::new_err(format!(
        "{what} inside a character class at position {index} in {pattern:?} \
         under verbose mode: `re` reads it as a member and this engine does \
         not, so the two read the pattern as different sets. Escape it as \
         {instead} to mean it."
    ))
}

/// The escape both engines read as the whitespace `symbol`.
fn escape_of(symbol: char) -> String {
    format!("`\\u{:04x}`", u32::from(symbol))
}

/// The refusal for whitespace this engine skips in verbose mode and `re` reads.
fn skipped_here_alone(symbol: char, pattern: &str, index: usize) -> PyErr {
    let escape = escape_of(symbol);
    PyValueError::new_err(format!(
        "whitespace outside ASCII at position {index} in {pattern:?} under \
         verbose mode: `re` reads it as a character of the text and this engine \
         skips it, so the two read the pattern as different sets. Write {escape} to \
         mean it, or a space to have it skipped."
    ))
}

/// The refusal for a comment `re` reads past the end of its line.
fn comment_runs_on(pattern: &str, index: usize) -> PyErr {
    PyValueError::new_err(format!(
        "`\\` at the end of a comment at position {index} in {pattern:?}: `re` \
         reads it with the character after it, so the comment takes in the next \
         line there and ends here, and the two read the pattern as different sets. \
         End the comment with another character."
    ))
}

/// The refusal for whitespace or a comment between a `(` and its `?`.
fn split_opening(pattern: &str, index: usize) -> PyErr {
    PyValueError::new_err(format!(
        "`?` apart from the `(` before it at position {index} in {pattern:?}: \
         `re` refuses it as nothing to repeat, and this engine reads the two as \
         one, a meaning no `re` call can check. Write `(?` together."
    ))
}

/// The refusal for whitespace or a comment between the digits of an escape.
fn split_escape(pattern: &str, index: usize) -> PyErr {
    PyValueError::new_err(format!(
        "whitespace or a comment inside the escape at position {index} in \
         {pattern:?}: `re` refuses it as incomplete, and this engine skips what \
         is there, a meaning no `re` call can check. Write its digits together."
    ))
}

/// The refusal for a range `re` reads from the first member of a class.
fn range_from_first(first: char, pattern: &str, index: usize) -> PyErr {
    PyValueError::new_err(format!(
        "`{first}` first in the class at position {index} in {pattern:?}, with a \
         `-` after it: `re` reads a range from it and this engine the characters \
         themselves, so the two read the pattern as different sets. Write \
         `\\{first}-` for the range, or `\\-` for a hyphen."
    ))
}

/// The refusal for three hyphens first in a class.
fn difference_from_first(pattern: &str, index: usize) -> PyErr {
    PyValueError::new_err(format!(
        "`---` first in the class at position {index} in {pattern:?}: `re` reads \
         its last two as a set difference from CPython 3.16, and this engine reads \
         hyphens, so the two read the pattern as different sets. Write `\\-` for a \
         hyphen."
    ))
}

/// The refusal for an escape this engine reads as a word-boundary assertion.
///
/// `boundary` is what was written, what it asserts here, and what spells the
/// characters `re` reads, which is the meaning a ported pattern had.
fn word_boundary(
    (written, meaning, literal): (&str, &str, &str),
    pattern: &str,
    index: usize,
) -> PyErr {
    PyValueError::new_err(format!(
        "{written} at position {index} in {pattern:?} is {meaning} here and \
         literal characters to `re`, so the two read the pattern as different \
         sets. Write {literal} for what `re` reads, or \\b for a word boundary."
    ))
}

/// The refusal for a `+` after a quantifier, which `re` reads as possessive.
fn possessive(pattern: &str, index: usize) -> PyErr {
    PyValueError::new_err(format!(
        "`+` after a quantifier at position {index} in {pattern:?} makes it \
         possessive to `re` and repeats the quantified item again here, so the \
         two read the pattern as different sets. This engine has no possessive \
         quantifier: write `(?:...)+` around the quantified item to repeat it."
    ))
}

/// The refusal for a quantifier on a quantifier, which `re` refuses.
fn multiple_repeat(pattern: &str, index: usize) -> PyErr {
    PyValueError::new_err(format!(
        "a quantifier after a quantifier at position {index} in {pattern:?}: \
         `re` refuses it as a multiple repeat, and this engine repeats the \
         repetition, a meaning no `re` call can check. Write a group around \
         the quantified item, as `(?:a{{2}}){{3}}`, to repeat a repetition."
    ))
}

/// The refusal for a quantifier on an assertion, which `re` refuses.
fn nothing_to_repeat(pattern: &str, index: usize) -> PyErr {
    PyValueError::new_err(format!(
        "a quantifier after an assertion at position {index} in {pattern:?}: \
         `re` refuses it as nothing to repeat, since an assertion matches no \
         character, and this engine repeats the empty match, a meaning no \
         `re` call can check. Leave the assertion unquantified."
    ))
}

/// The refusal for a count carrying whitespace or a comment in its braces.
fn spaced_count(what: &str, pattern: &str, index: usize) -> PyErr {
    PyValueError::new_err(format!(
        "{what} inside the counted repetition at position {index} in \
         {pattern:?}: this engine reads it as a count and `re` reads it as \
         literal text, so the two read the pattern as different sets. Write the \
         count without it, as `{{1,3}}`, or escape the brace, `\\{{`, to mean the \
         text."
    ))
}

/// The refusal, in the words `re` warns with, plus what to write instead.
fn reserved(what: &str, pattern: &str, index: usize) -> PyErr {
    PyValueError::new_err(format!(
        "possible {what} at position {index} in {pattern:?}: this is a \
         class-set operator here and a literal character to `re`, so the two \
         read the pattern as different sets. Escape the characters to mean \
         them literally, or write the classes out."
    ))
}

#[cfg(test)]
mod tests;
