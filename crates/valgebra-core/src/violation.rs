//! The structured validation failure: the [`Violation`] value produced when a
//! value does not belong to a schema's set, and its rendering.

use crate::ir::PathSegment;

/// The characters of a value or a key a message writes.
///
/// A key a document names can be as long as the document, and a location is
/// written into the message of every failure under it, so a key written whole
/// makes the report the product of the key's length and the failures' count.
/// Cut to this, a location is bounded by the walk's depth instead. The value
/// summary keeps the same number of characters, for the same reason.
pub const SUMMARY_CHARS: usize = 80;

/// A validation failure: a value did not belong to a schema's set.
///
/// Two are equal where a report writes them as one line.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Violation {
    /// Stable, machine-readable code.
    pub code: &'static str,
    /// Location of the offending value from the validation root; empty at root.
    pub path: Vec<PathSegment>,
    /// Short label of the expected set (e.g. `int`).
    pub expected: String,
    /// Short repr-style summary of the offending value.
    pub value_summary: String,
}

impl Violation {
    /// Render the path as a location string (`name[2].id`); empty at the root.
    ///
    /// A string key that reads as a bare name is written as one. Any other --
    /// empty, or holding a `.`, a bracket, whitespace or a control character --
    /// is written as a subscript of its [`quoted`] text, `name['a.b']`: bare,
    /// the key `"a.b"` would read as the path `a` then `b`, `"[0]"` as the index
    /// 0, and a key holding a newline would break the one-line message across
    /// two. A key past [`SUMMARY_CHARS`] characters is written as a subscript of
    /// its first [`SUMMARY_CHARS`], and `...` where its quote or an integer's
    /// last digit would stand, as a value summary is cut; the path keeps the key
    /// whole.
    #[must_use]
    pub fn location(&self) -> String {
        let mut out = String::new();
        // Infallible: a `String` writer never errors.
        let _ = self.write_location(&mut out);
        out
    }

    /// Write the location into any formatter, so the message need not build one.
    ///
    /// A failing `validate` formats a message per violation, and formatting it
    /// through an owned location string is an allocation per violation that only
    /// ever feeds another allocation. Aggregating a wide record's failures makes
    /// that a per-field cost.
    fn write_location(&self, out: &mut impl core::fmt::Write) -> core::fmt::Result {
        let mut first = true;
        for segment in &self.path {
            match segment {
                PathSegment::Key(key) => match cut(key) {
                    Some(head) => {
                        out.write_char('[')?;
                        let quote = quote_for(head);
                        out.write_char(quote)?;
                        write_escaped(out, head, quote)?;
                        out.write_str("...]")?;
                    }
                    None if is_bare(key) => {
                        if !first {
                            out.write_char('.')?;
                        }
                        out.write_str(key)?;
                    }
                    None => {
                        out.write_char('[')?;
                        write_quoted(out, key)?;
                        out.write_char(']')?;
                    }
                },
                PathSegment::IntKey(key) => write!(out, "[{key}]")?,
                PathSegment::BigIntKey(key) => match cut(key) {
                    Some(head) => write!(out, "[{head}...]")?,
                    None => write!(out, "[{key}]")?,
                },
                PathSegment::Index(index) => write!(out, "[{index}]")?,
                // A comma and a space end the key's location: a key holding a
                // space is written as a subscript, so the pair never reads as
                // part of one.
                PathSegment::Entered => out.write_str(", key")?,
            }
            first = false;
        }
        Ok(())
    }
}

/// The first [`SUMMARY_CHARS`] characters of a key longer than that, and `None`
/// for a key a location writes whole.
///
/// A key of no more bytes than the bound has no more characters either, so a
/// byte read answers the common key without decoding it, and a message writing
/// a short key twice -- in the summary and in its own line -- decodes it only
/// where it is read as bare. A longer key is walked one character past the
/// bound and no further, so a long key costs what a short one does.
fn cut(key: &str) -> Option<&str> {
    key.as_bytes().get(SUMMARY_CHARS)?;
    let (end, _) = key.char_indices().nth(SUMMARY_CHARS)?;
    key.get(..end)
}

/// Whether a key reads as itself in a location: it has a character, and none the
/// location's grammar uses or that ends a line.
fn is_bare(key: &str) -> bool {
    !key.is_empty()
        && !key
            .chars()
            .any(|c| matches!(c, '.' | '[' | ']') || c.is_whitespace() || c.is_control())
}

/// `text` as a Python string literal, the spelling a caller writes it in.
///
/// Quoted as `repr` quotes: single quotes, or double where the text holds a
/// single quote and no double one. The backslash, the quote, and every control
/// or whitespace character but the space are escaped, so the literal is one
/// line and reads back as `text`.
#[must_use]
pub fn quoted(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    // Infallible: a `String` writer never errors.
    let _ = write_quoted(&mut out, text);
    out
}

fn write_quoted(out: &mut impl core::fmt::Write, text: &str) -> core::fmt::Result {
    let quote = quote_for(text);
    out.write_char(quote)?;
    write_escaped(out, text, quote)?;
    out.write_char(quote)
}

/// The quote `repr` writes `text` in: double where it holds a single quote and
/// no double one, single otherwise.
fn quote_for(text: &str) -> char {
    if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    }
}

/// `text` between quotes of `quote`, escaped as [`quoted`] escapes it.
///
/// A run of characters written as they are is one slice, as the standard library
/// writes a `str` for `Debug`: a formatter takes a character through a call of its
/// own, and the text of a long pattern was most of what refusing it cost.
fn write_escaped(out: &mut impl core::fmt::Write, text: &str, quote: char) -> core::fmt::Result {
    let mut rest = text;
    while let Some(at) = first_escaped(rest, quote) {
        let (plain, escaped) = rest.split_at(at);
        out.write_str(plain)?;
        let mut chars = escaped.chars();
        let Some(c) = chars.next() else {
            return Ok(());
        };
        write_escape(out, c)?;
        rest = chars.as_str();
    }
    out.write_str(rest)
}

/// Where the first character of `text` escaped between quotes of `quote` stands.
///
/// Blocks of printable ASCII holding none are passed whole, what each byte breaks added up
/// as bytes: the sum has no branch and one width, so the compiler reads several bytes at a
/// time. The characters are decoded from the first other block on, so each escape costs
/// the scan of one block more.
fn first_escaped(text: &str, quote: char) -> Option<usize> {
    const BLOCK: usize = 32;
    let (blocks, _) = text.as_bytes().as_chunks::<BLOCK>();
    // A quote past ASCII is written in bytes no plain block holds.
    let quoting = u8::try_from(quote).unwrap_or(b'\\');
    let broken = |byte: &u8| {
        u8::from(!(b' '..=b'~').contains(byte))
            + u8::from(*byte == b'\\')
            + u8::from(*byte == quoting)
    };
    let is_plain = |block: &&[u8; BLOCK]| block.iter().map(broken).sum::<u8>() == 0;
    let skipped = BLOCK * blocks.iter().take_while(is_plain).count();
    let at = text.get(skipped..)?.find(|c| is_escaped(c, quote))?;
    Some(skipped + at)
}

/// Whether `c` is escaped between quotes of `quote`: the backslash, the quote, and
/// every control and whitespace character but the space.
#[inline]
fn is_escaped(c: char, quote: char) -> bool {
    match c {
        ' '..='~' => c == '\\' || c == quote,
        c => c.is_control() || c.is_whitespace(),
    }
}

/// The escape of `c`, a character [`is_escaped`] holds of.
fn write_escape(out: &mut impl core::fmt::Write, c: char) -> core::fmt::Result {
    match c {
        '\n' => out.write_str("\\n"),
        '\r' => out.write_str("\\r"),
        '\t' => out.write_str("\\t"),
        ' '..='~' => {
            out.write_char('\\')?;
            out.write_char(c)
        }
        // Every control and whitespace character lies in the first plane, so the
        // four-digit escape is the widest one needed.
        c => match u32::from(c) {
            code @ 0..=0xff => write!(out, "\\x{code:02x}"),
            code => write!(out, "\\u{code:04x}"),
        },
    }
}

impl std::fmt::Display for Violation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if !self.path.is_empty() {
            f.write_str("at ")?;
            self.write_location(f)?;
            f.write_str(": ")?;
        }
        write!(
            f,
            "expected {}, got {} [{}]",
            self.expected, self.value_summary, self.code
        )
    }
}

impl std::error::Error for Violation {}

/// A violation's size, pinned beside the node sizes in `ir.rs`: an explaining
/// walk builds one per failure and moves it into the report.
#[cfg(target_pointer_width = "64")]
const _: () = assert!(size_of::<Violation>() == 88);
