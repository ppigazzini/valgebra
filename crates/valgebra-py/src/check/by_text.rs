//! A table of values by text that reads a short text in place.

use rustc_hash::FxHashMap;

/// The most bytes a text held by its bytes has: the two words of a [`Short`] read as many.
const SHORT_MAX: usize = 16;

/// A text of at most [`SHORT_MAX`] bytes, as its length and two words that read each byte.
///
/// Two texts of one length are the same text where the two words are: from eight bytes up the
/// words are the first eight and the last eight, from four the first four and the last four, and
/// below that the first byte, the middle one and the last, which are all there are.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Short {
    first: u64,
    last: u64,
    len: u64,
}

impl Short {
    /// `text` as its words, or `None` where it is longer than they read.
    #[inline]
    fn of(text: &str) -> Option<Short> {
        let bytes = text.as_bytes();
        let (first, last) = match (bytes.first_chunk(), bytes.last_chunk()) {
            (Some(first), Some(last)) if bytes.len() <= SHORT_MAX => {
                (u64::from_le_bytes(*first), u64::from_le_bytes(*last))
            }
            (Some(_), _) => return None,
            _ => match (bytes.first_chunk(), bytes.last_chunk()) {
                (Some(first), Some(last)) => (
                    u64::from(u32::from_le_bytes(*first)),
                    u64::from(u32::from_le_bytes(*last)),
                ),
                _ => match *bytes {
                    [first, middle, last] => (
                        u64::from(first),
                        u64::from(u16::from_le_bytes([middle, last])),
                    ),
                    [first, last] => (u64::from(first), u64::from(last)),
                    [only] => (u64::from(only), 0),
                    _ => (0, 0),
                },
            },
        };
        Some(Short {
            first,
            last,
            len: bytes.len() as u64,
        })
    }
}

/// Values by text. A word, a tag and a name are mostly short, and a short text is found by its
/// words: hashed in three steps and compared in three, where a text held on the heap is hashed
/// by its bytes and compared by a call that reads them again.
#[derive(Debug)]
pub(crate) struct ByText<V> {
    short: FxHashMap<Short, V>,
    long: FxHashMap<Box<str>, V>,
}

impl<V> Default for ByText<V> {
    fn default() -> ByText<V> {
        ByText {
            short: FxHashMap::default(),
            long: FxHashMap::default(),
        }
    }
}

impl<V> ByText<V> {
    /// Hold `value` by `text`, and return the value held by it before.
    pub(crate) fn insert(&mut self, text: &str, value: V) -> Option<V> {
        match Short::of(text) {
            Some(short) => self.short.insert(short, value),
            None => self.long.insert(text.into(), value),
        }
    }

    /// The value held by `text`.
    #[inline]
    pub(crate) fn get(&self, text: &str) -> Option<&V> {
        match Short::of(text) {
            Some(short) => self.short.get(&short),
            None => self.long.get(text),
        }
    }

    /// Whether a value is held by `text`.
    #[inline]
    pub(crate) fn contains(&self, text: &str) -> bool {
        self.get(text).is_some()
    }

    /// Whether no value is held.
    pub(crate) fn is_empty(&self) -> bool {
        self.short.is_empty() && self.long.is_empty()
    }

    /// Make room for `more` short texts, at most, that are still to come.
    pub(crate) fn reserve(&mut self, more: usize) {
        self.short.reserve(more);
    }
}

#[cfg(test)]
mod tests;
