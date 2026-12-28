//! The short text a message writes for a value: the first characters of its
//! `repr`.
//!
//! A container is written from its left and no further than the bound, so a
//! summary costs what it shows and not what the value holds, but for a set, whose
//! members are sorted first. Rendered whole and then cut, a list nested twenty
//! thousand deep builds its forty thousand characters once per level of the walk,
//! and keeps eighty of each.
//!
//! Written here rather than through `reprlib`, the standard library's bounded
//! renderer, on two counts. It sorts a dict's keys and cuts a long element in its
//! middle, so what it prints of a small value is not the value's `repr` and what
//! it prints of a large one is not its head. And it is Python code called once or
//! more per element: a refused dict of two keys spends four fifths of its report
//! there.

use std::vec::IntoIter;

use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::iter::{BoundListIterator, BoundTupleIterator};
use pyo3::types::{
    PyByteArray, PyBytes, PyDict, PyFrozenSet, PyList, PySet, PySlice, PyString, PyTuple,
};
use valgebra_core::SUMMARY_CHARS;

use super::unless_fatal;

/// What a message says of an object whose `__repr__` raises.
pub(crate) const UNREPRESENTABLE: &str = "<unrepresentable>";

/// The first [`SUMMARY_CHARS`] characters of `value`'s `repr`, and `...` where it
/// has more.
///
/// A `list`, `tuple`, `dict`, `set` or `frozenset` of exactly that type is
/// written an element at a time, so its elements past the bound are not read. Any
/// other value is asked for its `repr`, text past the bound from its head
/// ([`head_of`]), and answered with no container opened: it is what most messages
/// show.
///
/// The text is `repr`'s but for a set, whose members are written sorted where
/// they sort: their order in a set is the process's, and a report of one value
/// reads the same in every one.
///
/// An element whose `__repr__` raises an ordinary exception cannot render, and
/// [`UNREPRESENTABLE`] stands in its place. A fatal signal is the error: the
/// interpreter is unwinding, and a message that read it as text would carry on as
/// if it were not.
pub(crate) fn summarize(value: &Bound<'_, PyAny>) -> PyResult<String> {
    if !is_written_by_its_parts(value) {
        return match rendered(value) {
            Ok(text) => Ok(cut(&text.to_string_lossy())),
            Err(err) => unless_fatal(Err(err), value.py(), UNREPRESENTABLE.to_owned()),
        };
    }
    let mut head = Head::new();
    write_value(value, &mut head)?;
    Ok(head.finish())
}

/// Whether `value` is one of the containers written an element at a time
/// ([`write_one`]).
pub(super) fn is_written_by_its_parts(value: &Bound<'_, PyAny>) -> bool {
    value.is_exact_instance_of::<PyList>()
        || value.is_exact_instance_of::<PyDict>()
        || value.is_exact_instance_of::<PyTuple>()
        || value.is_exact_instance_of::<PySet>()
        || value.is_exact_instance_of::<PyFrozenSet>()
}

/// The `repr` of `value`, or of what a summary shows of it.
fn rendered<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyString>> {
    head_of(value)?.repr()
}

/// The first [`SUMMARY_CHARS`] characters of `text`, and `...` where it has more.
pub(super) fn cut(text: &str) -> String {
    // A text of no more bytes than the bound has no more characters.
    if text.len() <= SUMMARY_CHARS {
        return text.to_owned();
    }
    let mut head = Head::new();
    head.write(text);
    head.finish()
}

/// The text of a summary while it is written: what the bound leaves of it.
struct Head {
    /// Nothing until a container opens or a leaf is written, so that a leaf's
    /// text is held in its own size -- a report keeps one per failure -- and a
    /// container's takes room for a whole summary once.
    text: Option<String>,
    /// The characters the bound still takes.
    left: usize,
    /// Whether anything was written past the bound, which ends the summary.
    cut: bool,
}

impl Head {
    fn new() -> Self {
        Head {
            text: None,
            left: SUMMARY_CHARS,
            cut: false,
        }
    }

    /// Write `text`, or what the bound takes of it.
    fn write(&mut self, text: &str) {
        // A text of no more bytes than the bound takes has no more characters. A
        // longer one is read as far as the bound, since a `repr` can be long.
        let end = if text.len() <= self.left {
            None
        } else {
            text.char_indices().nth(self.left)
        };
        match end {
            None => {
                self.push(text);
                self.left -= text.chars().count();
            }
            Some((end, _)) => {
                self.push(text.get(..end).unwrap_or_default());
                self.left = 0;
                self.cut = true;
            }
        }
    }

    fn push(&mut self, text: &str) {
        if let Some(written) = &mut self.text {
            written.push_str(text);
        } else {
            self.text = Some(text.to_owned());
        }
    }

    /// Write what a container opens with.
    fn open(&mut self, bracket: &str) {
        if self.text.is_none() {
            self.text = Some(String::with_capacity(SUMMARY_CHARS));
        }
        self.write(bracket);
    }

    fn finish(self) -> String {
        let mut text = self.text.unwrap_or_default();
        if self.cut {
            text.push_str("...");
        }
        text
    }
}

/// A container being written.
struct Open<'py> {
    at: *mut ffi::PyObject,
    /// What is left of it to write.
    rest: Rest<'py>,
    /// Whether nothing of it is written yet, so that no comma stands before the next.
    is_new: bool,
    /// What closes it.
    close: &'static str,
}

/// The values a container has left to write.
enum Rest<'py> {
    List(BoundListIterator<'py>),
    Tuple(BoundTupleIterator<'py>),
    /// A dict's entries, and the value of the one whose key was written last.
    Entries(
        IntoIter<(Bound<'py, PyAny>, Bound<'py, PyAny>)>,
        Option<Bound<'py, PyAny>>,
    ),
}

impl<'py> Open<'py> {
    /// The next value of the container, what stands before it written; `None` once there
    /// is none left.
    fn next(&mut self, head: &mut Head) -> Option<Bound<'py, PyAny>> {
        let next = match &mut self.rest {
            Rest::List(items) => items.next()?,
            Rest::Tuple(items) => items.next()?,
            Rest::Entries(entries, value_next) => {
                if let Some(value) = value_next.take() {
                    head.write(": ");
                    return Some(value);
                }
                let (key, value) = entries.next()?;
                *value_next = Some(value);
                key
            }
        };
        if !std::mem::replace(&mut self.is_new, false) {
            head.write(", ");
        }
        Some(next)
    }
}

/// Write `value` as its `repr` reads, as far as `head` takes it.
///
/// The containers open are kept in a list and not on the native stack, so a value of any
/// nesting is written in one frame: `PyPy` sizes the stack its C-API calls may use by the
/// recursion limit, and a frame a level ends the process under a low one. No more are open
/// than the bound has characters, each having written a bracket.
fn write_value(value: &Bound<'_, PyAny>, head: &mut Head) -> PyResult<()> {
    let mut open: Vec<Open<'_>> = Vec::new();
    let mut value = value.clone();
    loop {
        if let Some(container) = write_one(&value, head, &open)? {
            open.push(container);
        }
        value = loop {
            let Some(container) = open.last_mut() else {
                return Ok(());
            };
            if head.cut {
                return Ok(());
            }
            if let Some(next) = container.next(head) {
                break next;
            }
            head.write(container.close);
            open.pop();
        };
    }
}

/// Write `value` whole, or what it opens with where it is a container whose values are
/// written next. One met again below itself is written as `repr` writes it, `[...]`.
fn write_one<'py>(
    value: &Bound<'py, PyAny>,
    head: &mut Head,
    open: &[Open<'_>],
) -> PyResult<Option<Open<'py>>> {
    let at = value.as_ptr();
    let is_open = open.iter().any(|container| container.at == at);
    let (rest, before, close) = if let Ok(list) = value.cast_exact::<PyList>() {
        if is_open {
            head.write("[...]");
            return Ok(None);
        }
        (Rest::List(list.iter()), "[", "]")
    } else if let Ok(dict) = value.cast_exact::<PyDict>() {
        if is_open {
            head.write("{...}");
            return Ok(None);
        }
        let entries = first_entries(dict).into_iter();
        (Rest::Entries(entries, None), "{", "}")
    } else if let Ok(tuple) = value.cast_exact::<PyTuple>() {
        if is_open {
            head.write("(...)");
            return Ok(None);
        }
        let close = if tuple.len() == 1 { ",)" } else { ")" };
        (Rest::Tuple(tuple.iter()), "(", close)
    } else if let Ok(set) = value.cast_exact::<PySet>() {
        if set.is_empty() {
            head.write("set()");
            return Ok(None);
        }
        (Rest::List(sorted_members(value)?.iter()), "{", "}")
    } else if let Ok(set) = value.cast_exact::<PyFrozenSet>() {
        if set.is_empty() {
            head.write("frozenset()");
            return Ok(None);
        }
        let members = Rest::List(sorted_members(value)?.iter());
        (members, "frozenset({", "})")
    } else {
        match unless_fatal(rendered(value).map(Some), value.py(), None)? {
            Some(text) => head.write(&text.to_string_lossy()),
            None => head.write(UNREPRESENTABLE),
        }
        return Ok(None);
    };
    head.open(before);
    Ok(Some(Open {
        at,
        rest,
        is_new: true,
        close,
    }))
}

/// The members of a set, sorted where they sort.
///
/// Copied out first, so what a member's `__lt__` or `__repr__` does to the set is no
/// concern of the reading.
fn sorted_members<'py>(set: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyList>> {
    let py = set.py();
    let listed = || {
        py.get_type::<PyList>()
            .call1((set,))?
            .cast_into::<PyList>()
            .map_err(PyErr::from)
    };
    let members = listed()?;
    if unless_fatal(members.sort().map(|()| true), py, false)? {
        return Ok(members);
    }
    // A sort that raised leaves the list part way through it.
    listed()
}

/// The most entries of a dict a summary reaches: each writes two characters after
/// its key and two before the next entry, whatever the texts of the key and value,
/// so one more than a quarter of [`SUMMARY_CHARS`] ends past the bound.
const SUMMARY_ENTRIES: usize = 21;

/// The entries of `dict` a summary can show, in its order.
///
/// Taken before any is written: writing one runs Python, which can change the
/// dict, and an iterator advanced past a change panics.
#[cfg(not(PyPy))]
fn first_entries<'py>(dict: &Bound<'py, PyDict>) -> Vec<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    pyo3::sync::critical_section::with_critical_section(dict.as_any(), || {
        dict.iter().take(SUMMARY_ENTRIES).collect()
    })
}

/// [`first_entries`] on `PyPy`, whose iterator answers each value with a lookup of
/// its key and so runs a key's `__hash__`: the entries are read off the dict's
/// `items`.
#[cfg(PyPy)]
fn first_entries<'py>(dict: &Bound<'py, PyDict>) -> Vec<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let entries = dict.items();
    entries
        .iter()
        .take(SUMMARY_ENTRIES)
        // Each is the pair `items` builds, which nothing else reads.
        .filter_map(|entry| entry.extract().ok())
        .collect()
}

/// The items of a text a summary renders where the text is past the bound: one
/// fewer than [`SUMMARY_CHARS`], since a render opens with a quote at least and
/// an item renders as one character or more, so these reach the bound.
const SUMMARY_ITEMS: isize = 79;

/// `value`, or the head of it a summary shows where it is text past the bound.
///
/// A `str`, `bytes` or `bytearray` renders in a time and a space its length
/// sets, and the summary keeps [`SUMMARY_CHARS`] characters of the render,
/// which its first [`SUMMARY_ITEMS`] items reach. Rendered whole, a value
/// aliased in a container is rendered once per alias -- a 10 MB string held a
/// thousand times took 17 s to report -- and cut to the same eighty characters
/// each time. Sliced, the render is the same but for one case: `repr` picks the
/// quote from the whole text, so a single quote past the head and no double one
/// turns the opening quote double, and the head picks it alone. Text at the
/// bound or under it is rendered whole, quote and all.
///
/// The exact types only: a subclass's `__repr__` is its own, and its slice is
/// the base type's.
fn head_of<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let text = value.is_exact_instance_of::<PyString>()
        || value.is_exact_instance_of::<PyBytes>()
        || value.is_exact_instance_of::<PyByteArray>();
    if text && value.len()? > SUMMARY_CHARS {
        return value.get_item(PySlice::new(value.py(), 0, SUMMARY_ITEMS, 1));
    }
    Ok(value.clone())
}
