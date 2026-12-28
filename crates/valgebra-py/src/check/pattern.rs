//! A pattern's program: the language a `Regex(...)` constraint names, built
//! once and asked of whole texts.
//!
//! A walk asks one thing of a pattern, whether a text is in its language, and
//! never where in the text it stands. So the program is built from the parsed
//! pattern and from what that question needs ([`Whole`]): text of any kind at an
//! end of the pattern is an end left open rather than a loop to run, a group
//! records nothing, and one class repeated is a scan against a table
//! ([`Repeated`]) and a list of words a table of them, with no engine to enter.
//!
//! The scan is written here rather than taken from a crate because the crate that
//! has one, `jsonschema-regex`, reads JSON Schema's dialect of patterns, and a
//! pattern here is `regex`'s.

use regex_automata::nfa::thompson::WhichCaptures;
use regex_automata::{MatchKind, meta};
use regex_syntax::hir::{Class, ClassUnicode, ClassUnicodeRange, Hir, HirKind, Look};
use rustc_hash::FxHashSet;
use valgebra_core::{parsed_pattern, words_listed};

/// The program one pattern may compile to: 32 MiB, three times the `regex`
/// crate's default program size.
///
/// The default refuses a counted Unicode class written as an ordinary bound.
/// The class holds some 700 ranges and a count copies it once a repetition, so
/// `\w{1,255}` keeps 14 MiB and `\w{1,255}@\w{1,255}` 28, each built in 150 to
/// 400 ms; `re` takes both. Past this, `\w{1,1000}` is refused as before. The
/// ASCII class of any count, `(?-u)\w{1,255}`, is a table of 256 bytes.
pub(crate) const PATTERN_SIZE_LIMIT: usize = 32 << 20;

/// A compiled pattern, asked of whole texts.
#[derive(Debug)]
pub(crate) enum Regex {
    /// The engine `regex` builds a `Regex` on, which says what memory it keeps.
    Engine(meta::Regex),
    /// A language read off the text with no engine to enter.
    Plain(Plain),
}

/// A language told without an engine, or by a search for more than whether one matches.
#[derive(Debug)]
pub(crate) enum Plain {
    /// Every text is in the language, so none is read.
    Every,
    /// The language is one class repeated.
    Class(Box<Repeated>),
    /// The language is these words, which the pattern lists ([`words_listed`]).
    Words(FxHashSet<Box<str>>),
    /// The texts the engine finds a leftmost match in, of a pattern that may match between
    /// the bytes of a character ([`Whole::may_match_inside_a_character`]).
    Leftmost(meta::Regex),
}

impl Regex {
    /// Whether the whole of `text` is in the pattern's language.
    ///
    /// An engine is asked after one test and a plain language after a call, since an
    /// engine's pattern is the one that pays for the choice and gains nothing by it.
    #[inline]
    pub(crate) fn is_match(&self, text: &str) -> bool {
        match self {
            Regex::Engine(engine) => engine.is_match(text),
            Regex::Plain(plain) => plain.is_match(text),
        }
    }

    /// The bytes the program keeps while it lives, beside its own.
    pub(crate) fn memory_usage(&self) -> usize {
        match self {
            Regex::Engine(engine) | Regex::Plain(Plain::Leftmost(engine)) => engine.memory_usage(),
            Regex::Plain(Plain::Every) => 0,
            Regex::Plain(Plain::Class(class)) => {
                size_of::<Repeated>() + class.beyond.as_ref().map_or(0, meta::Regex::memory_usage)
            }
            Regex::Plain(Plain::Words(words)) => {
                words.capacity() * size_of::<Box<str>>()
                    + words.iter().map(|word| word.len()).sum::<usize>()
            }
        }
    }

    /// Whether the program holds each word of the language: a list of words, or one ASCII
    /// character of a class.
    pub(crate) fn holds_its_words(&self) -> bool {
        match self {
            Regex::Plain(Plain::Words(_)) => true,
            Regex::Plain(Plain::Class(class)) => {
                (class.least, class.most) == (1, 1) && class.beyond.is_none()
            }
            Regex::Engine(_) | Regex::Plain(Plain::Every | Plain::Leftmost(_)) => false,
        }
    }

    /// The words of the language, where the program holds each
    /// ([`holds_its_words`](Self::holds_its_words)).
    pub(crate) fn words(&self) -> Option<Vec<Box<str>>> {
        match self {
            Regex::Plain(Plain::Words(words)) => Some(words.iter().cloned().collect()),
            Regex::Plain(Plain::Class(class)) if self.holds_its_words() => {
                Some(class.characters().collect())
            }
            _ => None,
        }
    }
}

impl Plain {
    /// Whether the whole of `text` is in the language.
    ///
    /// A class is told in one test and read here, and the others past a call: told apart
    /// in one jump, the three cost a class two instructions a text more.
    #[inline(never)]
    fn is_match(&self, text: &str) -> bool {
        if let Plain::Class(class) = self {
            return class.is_match(text);
        }
        self.lists(text)
    }

    /// Whether `text` is one of the words listed, or in a language of another kind.
    ///
    /// The words are told in one test, and what is no list of them is read out of line, where
    /// a search opens its frame: written in here, it costs each word 18 instructions more.
    #[inline(never)]
    fn lists(&self, text: &str) -> bool {
        if let Plain::Words(words) = self {
            return words.contains(text);
        }
        self.is_any_or_found(text)
    }

    /// Whether the engine finds a leftmost match in `text`, or the language is every text.
    #[inline(never)]
    fn is_any_or_found(&self, text: &str) -> bool {
        match self {
            Plain::Leftmost(engine) => engine.find(text).is_some(),
            _ => true,
        }
    }
}

/// One class repeated between two counts.
///
/// A text of ASCII characters is as many characters as bytes, so it is read a
/// byte at a time against a table, as many bytes as the most it may hold: where
/// those are characters of the class, a longer text holds too many. A character
/// past ASCII is the engine's to read, where the class holds
/// any, and outside the class where it holds none.
#[derive(Debug)]
pub(crate) struct Repeated {
    /// The ASCII characters of the class, by their byte.
    holds: [bool; 256],
    least: usize,
    most: usize,
    /// The engine of the whole pattern, where the class holds a character past
    /// ASCII.
    beyond: Option<meta::Regex>,
}

impl Repeated {
    /// The ASCII characters of the class, each a text.
    fn characters(&self) -> impl Iterator<Item = Box<str>> {
        let held = (0..=0x7f_u8).zip(&self.holds).filter(|(_, held)| **held);
        held.map(|(code, _)| char::from(code).to_string().into())
    }

    /// Whether the whole of `text` is in the language.
    fn is_match(&self, text: &str) -> bool {
        let is_outside = |byte: &&u8| {
            !self
                .holds
                .get(usize::from(**byte))
                .is_some_and(|held| *held)
        };
        match text.as_bytes().iter().take(self.most).find(is_outside) {
            None => (self.least..=self.most).contains(&text.len()),
            // An ASCII character outside the table is outside the class.
            Some(byte) => {
                !byte.is_ascii()
                    && self
                        .beyond
                        .as_ref()
                        .is_some_and(|engine| engine.is_match(text))
            }
        }
    }
}

/// What a whole text holds where it matches a pattern: these parts in order, with
/// any text before them or after them where that end is open.
struct Whole<'h> {
    parts: Vec<&'h Hir>,
    open_before: bool,
    open_after: bool,
}

impl<'h> Whole<'h> {
    /// Read off `pattern`, whose language it keeps.
    ///
    /// A part that may be empty and stands before `^` is empty wherever the
    /// pattern matches, and so is one after `$`. A part that may be empty beside
    /// an open end reads nothing the open end does not. Neither holds of a part
    /// that looks at the text around it, which is kept.
    fn of(pattern: &'h Hir) -> Whole<'h> {
        let mut parts = Vec::new();
        flatten(pattern, &mut parts);
        let start = parts.iter().position(|part| is_look(part, Look::Start));
        if let Some(at) = start.filter(|at| parts.iter().take(*at).all(|part| may_be_empty(part))) {
            parts.drain(..=at);
        }
        let end = parts.iter().rposition(|part| is_look(part, Look::End));
        if let Some(at) = end.filter(|at| parts.iter().skip(at + 1).all(|part| may_be_empty(part)))
        {
            parts.truncate(at);
        }
        let open_before = parts.first().is_some_and(|part| is_any_text(part));
        let open_after = parts.last().is_some_and(|part| is_any_text(part));
        if open_before {
            let read = parts.iter().position(|part| !may_be_empty(part));
            parts.drain(..read.unwrap_or(parts.len()));
        }
        // The end is asked apart from the loop, so no single edit to the
        // condition leaves a loop that an empty list does not end.
        if open_after {
            while parts.last().is_some_and(|part| may_be_empty(part)) {
                parts.pop();
            }
        }
        Whole {
            parts,
            open_before,
            open_after,
        }
    }

    /// Whether every text matches.
    fn is_every(&self) -> bool {
        self.parts.is_empty() && (self.open_before || self.open_after)
    }

    /// Whether a search may meet an empty match between two bytes of one character, where
    /// `(?-u:\B)` holds: both ends are open, and no part reads a character.
    ///
    /// The engine drops such a match and searches on after it. Asked whether any text
    /// matches, it stops at the first place one ends, so it drops with it a match that
    /// began before and ends later, `é` in `"kés"` for `(?-u:\B)|é`. The leftmost match is
    /// one inside a character only where none begins before it.
    fn may_match_inside_a_character(&self) -> bool {
        let reads_nothing = |part: &&Hir| part.properties().minimum_len() == Some(0);
        self.open_before && self.open_after && self.parts.iter().all(reads_nothing)
    }

    /// The class and the counts, where the whole text is one class repeated.
    fn repeated(&self) -> Option<(ClassUnicode, usize, usize)> {
        let [part] = *self.parts.as_slice() else {
            return None;
        };
        if self.open_before || self.open_after {
            return None;
        }
        let HirKind::Repetition(repeated) = part.kind() else {
            return members(part).map(|class| (class, 1, 1));
        };
        let most = repeated
            .max
            .map_or(Some(usize::MAX), |most| most.try_into().ok())?;
        Some((members(&repeated.sub)?, repeated.min.try_into().ok()?, most))
    }

    /// The engine of the language, searching a text where an end is open.
    fn engine(&self) -> Result<meta::Regex, regex::Error> {
        let mut parts = Vec::with_capacity(self.parts.len() + 2);
        parts.extend((!self.open_before).then(|| Hir::look(Look::Start)));
        parts.extend(self.parts.iter().map(|part| (*part).clone()));
        parts.extend((!self.open_after).then(|| Hir::look(Look::End)));
        meta::Builder::new()
            .configure(
                meta::Config::new()
                    .nfa_size_limit(Some(PATTERN_SIZE_LIMIT))
                    .match_kind(MatchKind::LeftmostFirst)
                    .which_captures(WhichCaptures::Implicit)
                    .auto_prefilter(false)
                    .utf8_empty(true),
            )
            .build_from_hir(&Hir::concat(parts))
            .map_err(|err| match err.size_limit() {
                Some(limit) => regex::Error::CompiledTooBig(limit),
                None => regex::Error::Syntax(err.to_string()),
            })
    }
}

/// Compile `pattern` to be matched by the whole of a text, as `re.fullmatch`
/// matches.
///
/// The ends are put around the parsed pattern and not around its text. A text
/// wrapped in a group is another pattern where it closes the group itself, as
/// `a)|(b` does, and no pattern where it ends inside a verbose comment, which
/// swallows what closes the group.
///
/// The engine is configured as `regex::RegexBuilder` configures it, with the
/// leftmost-first match, the UTF-8 syntax and the lazy DFA's cache at the 2 MiB
/// the engine defaults to, and its errors read as `regex`'s, so the language and
/// the refusal are the ones `regex` gives. Two settings are the question's own. No
/// group is recorded, since none is read. And no text is scanned for a literal of
/// the pattern ahead of the engine: that pays on a long text, where a string a
/// schema holds is short, and a search for `[a-z]+@[a-z]+` with it takes a third
/// longer than without at 10 characters and twice as long at 2,000.
pub(crate) fn compile_pattern(pattern: &str) -> Result<Regex, regex::Error> {
    let parsed =
        parsed_pattern(pattern, true).map_err(|err| regex::Error::Syntax(err.to_string()))?;
    let whole = Whole::of(&parsed);
    if whole.is_every() {
        return Ok(Regex::Plain(Plain::Every));
    }
    let repeated = whole.repeated();
    // An ASCII class is a table of its bytes, read in less than a hash of the text. Any
    // other language of listed words is a table of them.
    if !matches!(&repeated, Some((class, ..)) if class.is_ascii())
        && let Some(words) = words_listed(&parsed, pattern.len())
    {
        return Ok(Regex::Plain(Plain::Words(words.into_iter().collect())));
    }
    let Some((class, least, most)) = repeated else {
        let engine = whole.engine()?;
        return Ok(if whole.may_match_inside_a_character() {
            Regex::Plain(Plain::Leftmost(engine))
        } else {
            Regex::Engine(engine)
        });
    };
    let mut holds = [false; 256];
    for (code, held) in (0..=0x7f_u8).zip(&mut holds) {
        let code = char::from(code);
        *held = class
            .ranges()
            .iter()
            .any(|range| range.start() <= code && code <= range.end());
    }
    let beyond = (!class.is_ascii()).then(|| whole.engine()).transpose()?;
    Ok(Regex::Plain(Plain::Class(Box::new(Repeated {
        holds,
        least,
        most,
        beyond,
    }))))
}

/// The parts of `pattern` in order, a group read as what it holds.
fn flatten<'h>(pattern: &'h Hir, parts: &mut Vec<&'h Hir>) {
    match pattern.kind() {
        HirKind::Concat(all) => all.iter().for_each(|part| flatten(part, parts)),
        HirKind::Capture(group) => flatten(&group.sub, parts),
        _ => parts.push(pattern),
    }
}

/// Whether `part` is the assertion `look` alone.
fn is_look(part: &Hir, look: Look) -> bool {
    matches!(part.kind(), HirKind::Look(held) if *held == look)
}

/// Whether `part` matches the empty text wherever it stands.
fn may_be_empty(part: &Hir) -> bool {
    let properties = part.properties();
    properties.minimum_len() == Some(0) && properties.look_set().is_empty()
}

/// Whether `part` matches any text, or any of a length or more, as `(?s:.*)` and
/// `(?s:.+)` do: more text beside it is text it matches too.
fn is_any_text(part: &Hir) -> bool {
    let HirKind::Repetition(repeated) = part.kind() else {
        return false;
    };
    let every = [ClassUnicodeRange::new('\0', char::MAX)];
    repeated.max.is_none() && members(&repeated.sub).is_some_and(|class| *class.ranges() == every)
}

/// The characters `part` matches one of, where it matches one character.
fn members(part: &Hir) -> Option<ClassUnicode> {
    match part.kind() {
        HirKind::Class(Class::Unicode(class)) => Some(class.clone()),
        HirKind::Class(Class::Bytes(class)) => class.to_unicode_class(),
        HirKind::Literal(text) => {
            let mut text = str::from_utf8(&text.0).ok()?.chars();
            let one = text.next().filter(|_| text.next().is_none())?;
            Some(ClassUnicode::new([ClassUnicodeRange::new(one, one)]))
        }
        HirKind::Capture(group) => members(&group.sub),
        HirKind::Alternation(ways) => {
            ways.iter().try_fold(ClassUnicode::empty(), |mut all, way| {
                all.union(&members(way)?);
                Some(all)
            })
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests;
