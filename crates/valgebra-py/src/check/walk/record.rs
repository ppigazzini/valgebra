//! The keyed maps and attribute records a value is read as.
//!
//! A record is the shape whose membership is a question per key rather than
//! per position: which keys the value carries, which of them the schema
//! declares, and what a key the schema does not declare is covered by. The
//! walk's other containers ask about elements and share none of that, which is
//! why these live together and beside rather than inside the dispatcher.

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::ops::ControlFlow;
use std::sync::Arc;

use ahash::RandomState;
use jiter::JsonValue;
use pyo3::prelude::*;
use pyo3::sync::critical_section::with_critical_section;
use pyo3::types::{PyDict, PyString};
use rustc_hash::FxHashMap;
use valgebra_core::{Attribute, Field, MapClause, PathSegment, Schema, Violation, quoted};

use super::scalar::{
    Bounded, Scalar, Settled, admitted_quietly, exact_of, exact_text, exact_text_length,
    leaf_reads_here, pattern_range, scalar_admits, scalar_member, scalar_of, tree_leaf_admits,
};
use super::tree::tree_dict_read;
#[cfg(PyPy)]
use super::{Base, held_dict, reads_its_length, reads_its_values};
use super::{
    Frame, Scan, Unwritten, again, fast, fold, is_fatal, member, mutated, record_fatal,
    record_if_fatal, record_move, reported_enough, stop,
};
use crate::check::ctx::{Ctx, MAX_WALK_DEPTH, WalkState};
use crate::check::index::{RecordPlan, decided_by_its_value};
use crate::check::violation::{at_key, key_segment, located, summarize_value, type_mismatch};
use crate::codes::{DICT_TYPE, EXTRA_FORBIDDEN, MISSING_ATTRIBUTE, MISSING_KEY};
use crate::input::Value;

/// Visit a dict's entries, refusing rather than panicking when the dict changes
/// size underneath the scan.
///
/// The iterator `PyO3` hands out panics when the dict's length moves, and the walk
/// runs Python at every entry, so that panic is reachable from an ordinary
/// schema — and a panic is not one of the answers this library gives: it crosses
/// the boundary as a `BaseException` that no caller catches as a validation
/// failure. The scan asks the same question one step earlier, before each step
/// rather than inside it, and stops at the entry count it began with, so the
/// iterator is never advanced into either of the states it panics in.
///
/// The loop is spelled once for a build with a global lock and once for a
/// free-threaded one (`scan_held_dict`), and the two read the same entries
/// against the same count. The critical section is no lock on this build, and
/// the loop keeps both it and its own spelling because the record walk the
/// scan is inlined into lays out differently without either: spelled through
/// `find_map`, or without the closure the section takes, the record shapes of
/// the instruction gate read 1.4% dearer on 3.14, and 1.9% where the keys are
/// interned.
///
/// `PyPy`'s `PyDict_Next` does not survive the change at all: a key replaced by
/// another at the same size, while the scan runs Python, is a fatal error inside
/// `cpyext` and takes the process with it. There the entries are read from a
/// copy taken before the first visit, which nothing else can reach, while the
/// size check still reads the value itself. `dict.copy` asks no key for its
/// hash, so taking it runs no code of the value's, and the entries are its
/// `items`, since the same function answers a value with a lookup of its key.
#[cfg(not(Py_GIL_DISABLED))]
pub(super) fn scan_dict<'py>(
    dict: &Bound<'py, PyDict>,
    state: &WalkState,
    mut visit: impl FnMut(&Bound<'py, PyAny>, &Bound<'py, PyAny>) -> ControlFlow<()>,
) -> Scan {
    // The state is read where the copy is taken, which is `PyPy` alone. A
    // reference rather than the walk's context: the context is seven words,
    // and handed by value to a function this size it is copied to the stack
    // by every caller, which the profile-guided build hoisted to the entry of
    // `member`, a copy on every level of every walk.
    #[cfg(not(PyPy))]
    let _ = state;
    with_critical_section(dict.as_any(), || {
        let entries = dict.len();
        // A copy that cannot be taken is a dict the scan could not read, and a
        // fatal signal taking it raised is recorded, as [`stored`] records one.
        #[cfg(PyPy)]
        let copied = match held_dict(dict) {
            Ok(copied) => copied,
            Err(err) => {
                if is_fatal(&err, dict.py()) {
                    state.keep_fatal(err);
                }
                return Scan::Unreadable;
            }
        };
        // `items` is `dict.items`, which reads the storage, where `PyDict_Next`
        // answers each value with a lookup of its key: two keys reaching one name
        // would read one value, and a key's own `__hash__` would run. A list of a
        // tuple per entry, measured at 6% over a thousand entries and half a
        // microsecond over three.
        #[cfg(PyPy)]
        let items = copied.items();
        #[cfg(PyPy)]
        let mut iter = items.iter().filter_map(|entry| {
            let entry = entry.cast_into::<pyo3::types::PyTuple>().ok()?;
            Some((entry.get_item(0).ok()?, entry.get_item(1).ok()?))
        });
        #[cfg(not(PyPy))]
        let mut iter = dict.iter();
        let mut seen = 0;
        while seen < entries {
            if dict.len() != entries {
                return Scan::Unreadable;
            }
            let Some((key, value)) = iter.next() else {
                break;
            };
            seen += 1;
            if visit(&key, &value).is_break() {
                return Scan::Stopped;
            }
        }
        if dict.len() == entries {
            Scan::Complete
        } else {
            Scan::Unreadable
        }
    })
}

/// [`scan_dict`] on a free-threaded build, where the dict is held for the
/// whole scan and read by `scan_held_dict`. The critical section keeps a
/// second thread out of the dict for the parts of the scan that do not call
/// back into the interpreter.
#[cfg(Py_GIL_DISABLED)]
pub(super) fn scan_dict<'py>(
    dict: &Bound<'py, PyDict>,
    state: &WalkState,
    visit: impl FnMut(&Bound<'py, PyAny>, &Bound<'py, PyAny>) -> ControlFlow<()>,
) -> Scan {
    // Read where `PyPy` copies the dict, which a free-threaded build is not.
    let _ = state;
    with_critical_section(dict.as_any(), || scan_held_dict(dict, visit))
}

/// Visit a dict's entries inside the critical section [`scan_dict`] holds on
/// it, on a free-threaded build.
///
/// `PyO3`'s dict iterator takes the dict's section around every step it is
/// asked for, and inside the section the scan already holds each of those is
/// a re-entry: a call into the interpreter, a compare-and-swap that fails, a
/// second call that finds the section already held, and a third to end it, at
/// every entry. Its `find_map` takes the section once and steps inside it, so
/// the scan is spelled through it and pays the re-entry once a dict:
/// `is_valid` on a hundred-entry `dict[str, int]` reads 16% fewer instructions
/// on 3.14t and 17% fewer on 3.15t, and the 3.14t PGO wheel takes 18% less
/// time over it.
///
/// `find_map` steps the iterator before it hands over each entry, so the
/// question [`scan_dict`] asks before a step is asked here after each visit,
/// which is the same point in the scan: nothing runs between taking the count
/// and the first step, and the scan stops at the count it began with.
#[cfg(Py_GIL_DISABLED)]
fn scan_held_dict<'py>(
    dict: &Bound<'py, PyDict>,
    mut visit: impl FnMut(&Bound<'py, PyAny>, &Bound<'py, PyAny>) -> ControlFlow<()>,
) -> Scan {
    let entries = dict.len();
    let read_to_end = || {
        if dict.len() == entries {
            Scan::Complete
        } else {
            Scan::Unreadable
        }
    };
    let mut seen = 0;
    dict.iter()
        .find_map(|(key, value)| {
            if visit(&key, &value).is_break() {
                return Some(Scan::Stopped);
            }
            seen += 1;
            (seen == entries || dict.len() != entries).then(read_to_end)
        })
        .unwrap_or_else(read_to_end)
}

/// A dict the C-level reads reach the storage of, on `PyPy`: the value itself,
/// or a copy of a subclass `cpyext` would read through its own methods.
///
/// `CPython` answers `PyDict_Size`, `PyDict_Next` and `PyDict_GetItem` from the
/// storage of any dict. `PyPy`'s `cpyext` answers the first through the
/// object's own `__len__`, and reads each value `PyDict_Next` yields through
/// its own `__getitem__`, so read through those, a subclass overriding either
/// would be another dict to the walk than the one it holds: an overridden
/// `__len__` would read as an extra key and refuse `{"a": 1}` from a closed
/// record, and an overridden `__getitem__` would refuse it from
/// `dict[str, int]`. The base's own `dict.copy` reads the storage there, and
/// the walk reads the copy. An exact dict, and a subclass
/// overriding neither, are read where they lie. Compiled for `PyPy` alone: the
/// walk on `CPython` reads the value itself.
///
/// `None` where the copy cannot be made, which the caller reports as a value it
/// could not read; a fatal signal the copy raised is recorded.
#[cfg(PyPy)]
pub(super) fn stored<'a, 'py>(
    dict: &'a Bound<'py, PyDict>,
    ctx: Ctx<'_>,
) -> Option<Cow<'a, Bound<'py, PyDict>>> {
    if dict.is_exact_instance_of::<PyDict>()
        || (reads_its_length(dict, Base::Dict, ctx) && reads_its_values(dict, ctx))
    {
        return Some(Cow::Borrowed(dict));
    }
    stored_copy(dict, ctx).map(Cow::Owned)
}

/// The copy [`stored`] walks, out of line: only a `PyPy` subclass overriding
/// what `cpyext` reads reaches it.
#[cfg(PyPy)]
#[cold]
#[inline(never)]
fn stored_copy<'py>(dict: &Bound<'py, PyDict>, ctx: Ctx<'_>) -> Option<Bound<'py, PyDict>> {
    if ctx.state.signals.fatal_seen.get() {
        return None;
    }
    held_dict(dict)
        .map_err(|err| record_if_fatal(err, dict.py(), ctx))
        .ok()
}

/// Where the deciding walk stopped, so the explaining walk need not redo what it
/// already read.
///
/// A keyed map that fails is walked twice: once to decide, once to say which
/// field. Both walks resolve the declared keys in the same order, and a probe is
/// the dear half -- about 143 instructions each through the interpreter, against
/// a handful for the check that follows. For a fifty-field record refused at the
/// thirty-second position, thirty-one probes and thirty-one checks are repeated
/// for nothing: a field the deciding walk *passed* has no violation to report,
/// so the explaining walk has nothing to learn by asking again.
///
/// What that costs to know is three integers and no allocation, which is why it
/// is carried rather than recomputed. Carrying the probed values themselves
/// instead saves the probes and not the checks, and charges every *accepting*
/// validation a clone per field -- 13.5% on the explaining accept path and
/// 2.35% even in the fast mode that records nothing, against 15.7% saved on the
/// path that fails. `BindingShape::ExplainAccept` is the shape that measures the
/// accepting side, which is the side such a trade charges.
///
/// The guard is the one the deciding walk already applies to itself: the entry
/// count. A value that changed size between the passes resumes from the start,
/// and one that changed a *value* without changing its size is what
/// [`mutated`] is for -- the explaining walk then finds nothing and says so,
/// which is a truer report than a violation about a value that has moved on.
#[derive(Default)]
pub(super) struct Decided {
    /// The dict's entry count when the deciding walk read it.
    entries: usize,
    /// How many fields the deciding walk admitted before it refused, in the
    /// order it read them, or how many entries where it scanned the dict: what
    /// a union reads to choose the record branch it explains.
    admitted: usize,
    /// Whether the refusal lay inside the value of a field that is not decided
    /// by its own value -- a record, a sequence, a reference -- rather than at
    /// a field: the walk went below the record there, as far as the union's
    /// choice can tell without explaining it.
    inside: bool,
    /// Where the explaining walk may resume, and what the deciding walk had
    /// counted by then. `None` when no by-keys reading ran.
    resume: Option<Resume>,
}

/// The point the deciding walk reached.
#[derive(Clone, Copy)]
struct Resume {
    /// The first field position the explaining walk must read for itself. Every
    /// earlier field was read and did not refuse.
    position: usize,
    /// Declared keys found before that position, so the count that lets a
    /// complete record skip the trailing scan survives the resumption. Losing it
    /// is what sends a record to a scan that reports what the count would have.
    present: usize,
}

impl Decided {
    /// How far the deciding walk got before it refused: the fields or entries
    /// it admitted, then whether it refused inside a structured field's value.
    /// A union explains the record branch that got furthest.
    pub(super) fn progress(&self) -> (usize, bool) {
        (self.admitted, self.inside)
    }

    /// Where to start, and with what count, in a value still holding `entries`
    /// keys.
    fn resume_at(&self, entries: usize) -> (usize, usize) {
        match self.resume {
            Some(at) if self.entries == entries => (at.position, at.present),
            _ => (0, 0),
        }
    }
}

/// What reading a keyed map asks of its node and of no value: its plan, and what
/// its clauses say of a key it does not declare.
///
/// One node has one answer to both, so a list of records resolves them once, as
/// a list of one scalar kind reads its kind once
/// ([`record_list_matches`](super::sequence)), rather than hashing the node's
/// address and reading its clauses again at every element: asked at every
/// element, a list of two hundred records reads 6.6% more instructions
/// (`--binding-record-list`). A node declaring no field has no plan, so a mapping
/// pays no lookup for one.
#[derive(Clone, Copy)]
pub(super) struct RecordReading<'a> {
    fields: &'a [Field],
    defaults: &'a [MapClause],
    plan: Option<&'a RecordPlan>,
    undeclared: Undeclared,
}

impl<'a> RecordReading<'a> {
    /// The reading of the keyed map `fields` and `defaults` make, under `ctx`'s
    /// index.
    #[inline]
    pub(super) fn of(fields: &'a [Field], defaults: &'a [MapClause], ctx: &Ctx<'a>) -> Self {
        let plan = if fields.is_empty() {
            None
        } else {
            ctx.index.records.get(&(fields.as_ptr() as usize))
        };
        RecordReading {
            fields,
            defaults,
            plan,
            undeclared: Undeclared::of(defaults),
        }
    }
}

/// Membership for a keyed map: a record or a mapping, read as a dict.
///
/// The fast check decides; on failure an explaining walk re-reads in declared
/// order to report every violation, resuming where the first pass stopped
/// rather than re-reading the fields it found to match.
///
/// The deciding pass reads in the caller's frame, in the mode that writes
/// nothing ([`keyed_map_asks_for_its_keys`]), and a fast walk writes neither of
/// the frame's buffers, so they come back as they went. It keeps what it
/// reached only where the walk explains, and only for a record it refuses.
/// With buffers of its own and its progress kept always, a list of two hundred
/// records reads 4.8% more instructions on the profiled 3.14 wheel, and a
/// record the walk reaches alone 2.9% more.
///
/// The deciding pass reads no location either, so a list's reader hands over
/// the element's index as `at`, and the index is put on the location for the
/// explaining pass alone: an element that belongs is read with no location
/// written and dropped ([`record_list_matches`](super::sequence)).
///
/// Inlined into the reader of a list of records, which asks it of every
/// element: called there, a list of two hundred records of three fields reads
/// 6.5% to 7% more instructions on the profiled 3.12 and 3.14 wheels.
/// [`member`] asks it through [`check_keyed_map_apart`].
#[expect(
    clippy::inline_always,
    reason = "measured: called from the list reader, a list of records read \
              6.5% to 7% more instructions"
)]
#[inline(always)]
pub(super) fn check_keyed_map(
    reading: &RecordReading<'_>,
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
    at: Option<usize>,
) -> bool {
    let ctx = frame.ctx;
    // What the deciding pass reached, which only an explaining walk reads.
    let mut decided = None;
    let keep = ctx
        .mode
        .explains()
        .then(|| decided.insert(Decided::default()));
    #[cfg(debug_assertions)]
    let written = (frame.path.len(), frame.out.len());
    let ok = keyed_map_read(reading, value, frame, keep);
    #[cfg(debug_assertions)]
    debug_assert_eq!(
        written,
        (frame.path.len(), frame.out.len()),
        "a fast walk writes neither buffer of the frame it reads in"
    );
    if !ok && let Some(decided) = &decided {
        if let Some(at) = at {
            frame.path.push(PathSegment::Index(at));
        }
        let before = frame.out.len();
        keyed_map_explain(reading.fields, reading.defaults, value, frame, decided);
        if frame.out.len() == before {
            // Two passes read the same dict and disagreed, so the dict did not
            // stay still between them: report that rather than a failure with
            // nothing behind it.
            mutated(value, frame);
        }
        if at.is_some() {
            frame.path.pop();
        }
    }
    ok
}

/// [`check_keyed_map`] behind a call of its own, for [`member`]'s arm.
///
/// The walk is one function under fat LTO with its arms inlined, so code
/// inlined into an arm lays out every shape crossing the walk anew: inlined
/// there, the record's check took a list nested twenty-five deep 10% more
/// cycles than behind this call in the profiled 3.14 wheel, and 16% more in
/// the 3.12 one. A record the walk reaches alone pays the call, and the
/// buffers its deciding pass borrows pay it back: a three-field record reads
/// one instruction more than with the check inlined. A list of records reads
/// its elements inlined.
#[inline(never)]
pub(super) fn check_keyed_map_apart(
    fields: &[Field],
    defaults: &[MapClause],
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> bool {
    let reading = RecordReading::of(fields, defaults, &frame.ctx);
    check_keyed_map(&reading, value, frame, None)
}

/// Membership for a keyed map: named fields, then a default clause for every
/// other key. The walk is inverted — it visits each entry once — and a JSON
/// object's keys are strings, a duplicate keeping its last value as
/// `json.loads` does.
///
/// The fields and clauses are asked over `frame`'s buffers, which a fast walk
/// writes nothing to.
pub(super) fn keyed_map_matches(
    fields: &[Field],
    defaults: &[MapClause],
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
    decided: Option<&mut Decided>,
) -> bool {
    let reading = RecordReading::of(fields, defaults, &frame.ctx);
    keyed_map_read(&reading, value, frame, decided)
}

/// [`keyed_map_matches`] over a reading its caller holds.
fn keyed_map_read(
    reading: &RecordReading<'_>,
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
    decided: Option<&mut Decided>,
) -> bool {
    match value {
        Value::Py(v) => keyed_map_matches_py(reading, v, frame, decided),
        Value::Json(py, JsonValue::Object(entries)) => {
            keyed_map_matches_json(reading, *py, entries, frame.ctx)
        }
        Value::Json(..) => false,
    }
}

/// Whether a field's `value` belongs to its `schema`, as the deciding walk in
/// `sub` answers: a scalar field is its type test, asked without the walk
/// around it ([`scalar_member`]), and any other field is walked.
///
/// A record's fields are mostly scalars -- a `TypedDict` of `str`, `int` and
/// `float` -- and each paid `member`'s dispatch, its level and its signal check
/// around the one test. `room` is whether a level is free under the record,
/// read once by the caller: the walk does not move between fields.
#[inline]
pub(super) fn field_holds(
    schema: &Schema,
    value: &Value<'_, '_>,
    room: bool,
    sub: &mut Frame<'_, '_>,
) -> bool {
    scalar_member(schema, value, sub.ctx, room).unwrap_or_else(|| member(schema, value, sub))
}

/// [`field_holds`] for a field read from a Python value, which is built for the
/// type test and again where the field is walked. Built once before the test,
/// as [`field_holds`] takes it, the value is written to memory at every field
/// for the one call that reads it there, out of line: a fifty-field record
/// reads 2.1% more instructions (`--binding-record`), and a list of records
/// 2.3% more.
#[inline]
fn py_field_holds(
    schema: &Schema,
    value: &Bound<'_, PyAny>,
    room: bool,
    sub: &mut Frame<'_, '_>,
) -> bool {
    match scalar_member(schema, &Value::Py(value), sub.ctx, room) {
        Some(held) => held,
        None => member(schema, &Value::Py(value), sub),
    }
}

/// [`py_field_holds`] for a field read from a parsed JSON value: built once
/// before the test, a JSON union of records reads 0.60% more instructions
/// (`--binding-json-union`).
#[inline]
fn json_field_holds(
    schema: &Schema,
    py: Python<'_>,
    value: &JsonValue<'_>,
    room: bool,
    sub: &mut Frame<'_, '_>,
) -> bool {
    match scalar_member(schema, &Value::Json(py, value), sub.ctx, room) {
        Some(held) => held,
        None => member(schema, &Value::Json(py, value), sub),
    }
}

/// Whether `(key, val)` is covered by some default clause: the key belongs to a
/// clause's key schema and the value to that clause's value schema. The clauses
/// denote a union of key×value rectangles, a disjunction where the paper
/// forbids two domains of one map to overlap [Cas23, §4.4].
///
/// Decided in `sub`, a fast walk's frame the caller holds for the whole map:
/// a fast walk writes neither of its buffers, but each is a value with a
/// destructor, and a pair built and dropped per key is work the answer does
/// not depend on. Each half is a field's question ([`field_holds`]), so a
/// scalar key or value is its type test -- `dict[str, int]` reads both halves
/// of every entry that way -- and the frame's context is read where it lies
/// rather than copied once an entry.
///
/// A map of one clause, which is every `dict[K, V]`, asks it alone. A kind of key
/// beside its complement asks the key once ([`parted_by_kind`]), and so does a map
/// with a clause over the complement of its other keys ([`asked_once`]). In any
/// other, two clauses can read one entry, so each clause after the first is one
/// more of the map's walks of it, armed as a union's next branch is ([`again`]).
fn covered(
    defaults: &[MapClause],
    key: &Value<'_, '_>,
    val: &Value<'_, '_>,
    sub: &mut Frame<'_, '_>,
) -> bool {
    let room = sub.ctx.room_to_descend();
    let holds = |clause: &MapClause, sub: &mut Frame<'_, '_>| {
        field_holds(&clause.key, key, room, sub) && field_holds(&clause.value, val, room, sub)
    };
    if let [clause] = defaults {
        return holds(clause, sub);
    }
    if let Some((kind, within, without)) = parted_by_kind(defaults)
        && parted_reads_here(sub.ctx)
    {
        let value = if scalar_admits(kind, key) {
            within
        } else {
            without
        };
        return field_holds(value, val, room, sub);
    }
    if let Some(rest) = sub.ctx.index.rest_clause(defaults) {
        return asked_once(defaults, rest, (key, val), room, sub);
    }
    let node = defaults.as_ptr() as usize;
    let entered = sub.ctx.state.memo.entered();
    defaults
        .iter()
        .any(|clause| again(node, entered, sub.ctx, || holds(clause, sub)))
}

/// [`covered`] for a map whose clause at `rest` takes every key the others name
/// none of, `{P: V, Q: W, complement(union(P, Q)): anything}`: each other key
/// schema is asked once, and the complement is answered by their answers.
///
/// A key is outside a union exactly where it is outside each member
/// [FCB08, Def. 4.1], so where every member refused it the complement holds it, and
/// where one held it the complement refuses it. That reads a refusal as an answer, which it
/// is unless a walk stopped, as one whose container moved does; there the
/// complement is walked, as the scan walks it, and refuses with the stop's code. A
/// recorded signal refuses the value's test, as it does in the scan. At the walk's
/// bound this decides some entries the scan stops at, and the reverse never happens:
/// a key held and a value refused settle the entry, where the scan still walks the
/// complement, a level deeper. A key matched by a pattern, or asked of a caller's
/// predicate, is read once, where the clauses asked in turn read it once for the
/// clause and once for the complement.
///
/// Out of line: a map of one clause and one parted by a scalar kind are answered
/// before it.
#[inline(never)]
fn asked_once(
    defaults: &[MapClause],
    rest: usize,
    (key, val): (&Value<'_, '_>, &Value<'_, '_>),
    room: bool,
    sub: &mut Frame<'_, '_>,
) -> bool {
    let ctx = sub.ctx;
    let signals = &ctx.state.signals;
    let before = signals.stopped.take();
    let node = defaults.as_ptr() as usize;
    let entered = ctx.state.memo.entered();
    let mut held = false;
    let admitted = defaults.iter().enumerate().any(|(at, clause)| {
        at != rest
            && again(node, entered, ctx, || {
                field_holds(&clause.key, key, room, sub) && {
                    held = true;
                    field_holds(&clause.value, val, room, sub)
                }
            })
    });
    let met = signals.stopped.get();
    signals.stopped.set(before.or(met));
    if admitted {
        return true;
    }
    let decided = met.is_none();
    if decided && held {
        return false;
    }
    defaults.get(rest).is_some_and(|clause| {
        (decided || field_holds(&clause.key, key, room, sub))
            && field_holds(&clause.value, val, room, sub)
    })
}

/// The scalar kind that parts the keys of a map of two clauses, and the value
/// schema each part has: `{K: V, complement(K): W}`, whose second clause is what
/// the wildcard gives the keys no type names [Cas23, §4.4]. An open mapping is
/// the one whose `W` is `anything`.
///
/// A key is in `K` or in its complement and never in both [FCB08, Def. 4.1], so one
/// clause governs it, and an entry belongs where its value is in that clause's:
/// one test of the key, where the clauses asked in turn test it, walk the
/// complement and test it again. A scalar kind decides both halves by one type
/// test, which runs no code of the key's.
///
/// The clauses are held sorted by key, where a complement comes after every
/// scalar kind, so the pair is read in one order.
#[inline]
fn parted_by_kind(defaults: &[MapClause]) -> Option<(Scalar, &Schema, &Schema)> {
    let [
        within,
        MapClause {
            key: Schema::Complement(rest),
            value: without,
        },
    ] = defaults
    else {
        return None;
    };
    let kind = scalar_of(&within.key)?;
    (scalar_of(rest) == Some(kind)).then_some((kind, &within.value, without))
}

/// Whether a key parted by a scalar kind is a type test at this place in the
/// walk: the complement's walk opens two levels, both free, and no fatal signal
/// is recorded. Elsewhere the clauses are asked in turn, which refuse at the
/// bound and record why.
#[inline]
fn parted_reads_here(ctx: Ctx<'_>) -> bool {
    ctx.room_for(2) && !ctx.state.signals.fatal_seen.get()
}

/// The value schema of the one clause that reads a string key, where every other
/// clause holds no string: `V` of `{str: V}`, of `{str: V, complement(str):
/// anything}` and of `{str: V, int: W}`, or `None` where a clause holds some strings
/// alone, two hold them all, or none does.
///
/// A parsed object's keys are strings, so a clause holding none governs no entry
/// of it, and one holding every string governs each by its value. Read where the
/// two levels a complement's walk opens are free: at the bound that walk stops,
/// and records why.
///
/// Out of line: inlined into the check of a parsed record, it moves how that check's
/// loop over the fields is laid out, and a list of records that asks no clause reads
/// 0.7% more instructions in a build without a profile.
#[inline(never)]
fn text_value(defaults: &[MapClause]) -> Option<&Schema> {
    let scalar_holds_text =
        |key: &Schema| scalar_of(key).map(|kind| matches!(kind, Scalar::Str | Scalar::Everything));
    let holds_text = |key: &Schema| match key {
        Schema::Complement(rest) => scalar_holds_text(rest).map(|held| !held),
        key => scalar_holds_text(key),
    };
    let mut read = None;
    for clause in defaults {
        if holds_text(&clause.key)? && read.replace(&clause.value).is_some() {
            return None;
        }
    }
    read
}

/// A record's declared names, the two ways [`declared_position`] reads them:
/// by text, and as the interned keys the record's plan holds, where it holds
/// them.
struct Names<'a, F> {
    by_text: F,
    interned: Option<&'a [Py<PyString>]>,
    /// The fields an entry has been read as through a key that is not an exact
    /// `str`, which no other key writes ([`the_entry_a_name_finds`]).
    read: RefCell<Vec<usize>>,
}

/// The entry of `dict` a scan is reading, for [`the_entry_a_name_finds`].
#[derive(Clone, Copy)]
struct Entry<'a, 'py> {
    dict: &'a Bound<'py, PyDict>,
    value: &'a Bound<'py, PyAny>,
}

/// The declared field a key resolves to, read the way the dict resolves one.
///
/// An exact `str` is every key a caller writes, and its text is the name,
/// looked up through `by_name`. Any other key is the field a dict would find
/// it under: the declared name whose hash equals the key's and which the key
/// equals, the two questions a lookup asks, the key's `__eq__` first as a dict
/// asks it of the key it holds. That reads a `str` subclass with a `__hash__`
/// or `__eq__` of its own, and an object of another type equal to a name, as
/// the field they reach. Read any other way, the scan and the reading by keys
/// answer differently for one value -- which of them runs is decided by
/// whether a clause reads the undeclared keys -- and the explaining walk, which
/// asks the dict, finds nothing to report and names a mutation. A second key
/// reaching a name is no field of it ([`the_entry_a_name_finds`]).
///
/// The relations read a field's key as a `str`, so a key of another type that
/// reaches a name is outside them, which `docs/explanation/soundness.md` states.
///
/// The names come from the plan's interned keys where it holds them, which
/// carry their hashes, and are built from the field otherwise. The questions
/// run the key's own code: an error reads as not that field, and a fatal
/// signal is recorded.
fn declared_position<'py>(
    key: &Bound<'py, PyAny>,
    fields: &[Field],
    names: &Names<'_, impl Fn(&str) -> Option<usize>>,
    ctx: Ctx<'_>,
    entry: Entry<'_, 'py>,
) -> Option<usize> {
    let py = key.py();
    if let Ok(text) = key.cast::<PyString>()
        && text.is_exact_instance_of::<PyString>()
    {
        return match text.to_str() {
            Ok(name) => (names.by_text)(name),
            Err(err) => {
                record_if_fatal(err, py, ctx);
                None
            }
        };
    }
    let position = reached_by(key, fields, names.interned, ctx)?;
    the_entry_a_name_finds(position, fields, &names.read, ctx, entry)
}

/// `position`, where the entry a key reaching it belongs to is the one the dict
/// answers that field's name with, and `None` where it is another.
///
/// Two keys can reach one name: `Plain("a") == Folded("A")` is `str`'s answer,
/// and `Folded("A") == "a"` the subclass's own, so a dict holds both and both
/// are equal to `"a"`. A lookup answers with one of them. A field is what the
/// dict answers for its name, as the reading by keys and the explaining walk
/// read it, and any other entry is a key the record does not declare, so a
/// required field is paid for once and by a key the dict finds. A value is the
/// only thing a lookup hands back, so two entries of one object are told apart
/// by which was read first. Exact `str` keys never come here: one dict holds two
/// of them only under two texts.
#[cold]
#[inline(never)]
fn the_entry_a_name_finds(
    position: usize,
    fields: &[Field],
    read: &RefCell<Vec<usize>>,
    ctx: Ctx<'_>,
    entry: Entry<'_, '_>,
) -> Option<usize> {
    let field = fields.get(position)?;
    let found = match entry.dict.get_item(&*field.name) {
        Ok(found) => found?,
        Err(err) => {
            record_if_fatal(err, entry.dict.py(), ctx);
            return None;
        }
    };
    let mut read = read.borrow_mut();
    if !found.is(entry.value) || read.contains(&position) {
        return None;
    }
    read.push(position);
    Some(position)
}

/// [`declared_position`] for a key that is not an exact `str`: the declared
/// name its hash and `==` reach.
///
/// Out of line, because records rarely hold such a key and every scan reads
/// its entries through the caller: inlined, the search would make the loop over
/// a `dict[str, int]`, which resolves no key at all, 2.6% dearer by count.
#[cold]
#[inline(never)]
fn reached_by(
    key: &Bound<'_, PyAny>,
    fields: &[Field],
    interned: Option<&[Py<PyString>]>,
    ctx: Ctx<'_>,
) -> Option<usize> {
    let py = key.py();
    let own = match key.hash() {
        Ok(own) => own,
        Err(err) => {
            record_if_fatal(err, py, ctx);
            return None;
        }
    };
    fields.iter().enumerate().position(|(position, field)| {
        let name = interned.and_then(|keys| keys.get(position)).map_or_else(
            || PyString::new(py, &field.name),
            |key| key.bind(py).clone(),
        );
        let reached = name
            .hash()
            .and_then(|theirs| Ok(theirs == own && key.eq(&name)?));
        fold(reached, py, ctx)
    })
}

/// What a record's clauses say about a key it does not declare, where that can
/// be said without reading the key and its value together.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Undeclared {
    /// No clause: a closed record, and a key to spare refuses it.
    Refused,
    /// The top clause, `anything: anything`: any key, any value, by definition.
    Admitted,
    /// `str: anything` -- the clause a `TypedDict` carries, since its keys are
    /// strings by the typing spec -- admits a key exactly when the key is a
    /// `str`, whatever its value. Every declared name is a `str` too, so a
    /// `str` key needs no resolving; a key of another type can still reach a
    /// declared name, as a dict resolves keys, and is asked whether it does.
    AnyStr,
    /// A clause that reads the key or the value: each undeclared key is asked of
    /// it, which is the scan.
    Read,
}

impl Undeclared {
    /// The reading, from the clause list alone.
    ///
    /// Asked once per record **value** rather than once per record node -- a
    /// document of a hundred objects asks it a hundred times -- so it is a
    /// match over the clause's two constructors rather than a comparison
    /// against schemas built to be compared against. `anything` and
    /// `typing.Any` are one node wearing two spellings and
    /// [`Spelling`](valgebra_core::Spelling) makes them equal, so the variant
    /// alone decides this: the payload is bound to `_` and never read, which
    /// is what keeps the spelling out of the answer.
    fn of(defaults: &[MapClause]) -> Undeclared {
        match defaults {
            [] => Undeclared::Refused,
            [clause]
                if matches!(clause.key, Schema::Anything(_))
                    && matches!(clause.value, Schema::Anything(_)) =>
            {
                Undeclared::Admitted
            }
            [clause]
                if matches!(clause.key, Schema::Str)
                    && matches!(clause.value, Schema::Anything(_)) =>
            {
                Undeclared::AnyStr
            }
            _ => Undeclared::Read,
        }
    }
}

/// A record's membership [Cas23, (21)], asked key by key rather than read entry
/// by entry, or `None` where that reading does not settle it.
///
/// A dict cannot repeat a key, so the value holds nothing but declared keys
/// exactly when the count of declared keys found equals the count it holds.
/// Asking for the declared keys costs one probe each with the key's own hash,
/// where scanning the value costs an iteration step, a decode of the key's
/// bytes, a second hash of those bytes and a comparison against the name they
/// matched. What the value holds beyond them is answered by the clause alone
/// when [`Undeclared::of`] can read it without the key's value.
///
/// A key is resolved the way Python resolves one -- by the dict's own lookup --
/// rather than by decoding its bytes and matching those, so a key of a `str`
/// subclass with an `__eq__` of its own is found exactly where indexing the
/// dict would find it.
///
/// `None` means "ask the scan instead": the value holds an undeclared key and a
/// clause reads it together with its value; the plan has no interned key for a
/// field; or a probe raised something other than a fatal signal, which is not
/// an answer. A value that changes size under the probes is not one of those:
/// it is answered here, as the scan answers it, because there is no reading of
/// it left to fall back to.
fn keyed_map_asks_for_its_keys(
    reading: &RecordReading<'_>,
    dict: &Bound<'_, PyDict>,
    frame: &mut Frame<'_, '_>,
    plan: &RecordPlan,
    decided: Option<&mut Decided>,
) -> Option<bool> {
    let (fields, defaults, undeclared) = (reading.fields, reading.defaults, reading.undeclared);
    let ctx = frame.ctx;
    if plan.keys.len() != fields.len() {
        return None;
    }
    // Whether how far the walk got is kept, which a union's report reads.
    let keeps = decided.is_some();
    // The caller's frame, read in the mode that writes nothing ([`fast`]) and
    // set back after: a frame of its own over the caller's buffers copies the
    // context at every record, and a list of records reads 0.85% more
    // instructions (`--binding-record-list`). A panic ends the walk, and
    // nothing reads its frames after one.
    let mode = frame.ctx.mode;
    frame.ctx.mode = fast(frame.ctx).mode;
    let answer = with_critical_section(dict.as_any(), || {
        let entries = dict.len();
        // Where the explaining walk would resume if this one refuses, and how
        // far this one got, kept as it goes so that refusing costs nothing
        // extra to record.
        let stopped = |admitted: usize, position: usize, present: usize, inside: bool| {
            if let Some(keep) = decided {
                keep.entries = entries;
                keep.admitted = admitted;
                keep.inside = inside;
                keep.resume = Some(Resume { position, present });
            }
        };
        let room = ctx.room_to_descend();
        // The declared keys the value does not carry. A record read in its own
        // order reads every field there and none in the declared loop, which
        // walks `fields` itself: a slice chosen between them and nothing hides
        // from the loop the length the test above makes the keys', and reads a
        // list of records 0.85% more instructions (`--binding-record-list`).
        let absent = 'read: {
            if !plan.ahead.is_empty() {
                if plan.ordered {
                    let read = fields_hold_in_order(fields, plan, dict, keeps, room, frame, ctx);
                    break 'read match read {
                        ControlFlow::Continue(missing) => missing,
                        ControlFlow::Break(stop) => return stop.answer(stopped),
                    };
                }
                // A field decided by its own value and declared after one that
                // is not -- a tag beside a recursive child -- is read first, so
                // a value the tag refuses walks nothing below it
                // ([`RecordPlan::ahead`]). A refusal here read no declared
                // prefix, and the explaining walk starts at the first field. How
                // many fields it admitted is read only by a union choosing the
                // branch it explains, and a union's branch reads its order
                // instead.
                for &position in &plan.ahead {
                    let field = fields.get(position)?;
                    let key = plan.keys.get(position)?.bind(dict.py());
                    let refused = match dict.get_item(key) {
                        Ok(Some(value)) => !py_field_holds(&field.schema, &value, room, frame),
                        Ok(None) => field.required,
                        Err(err) => return Stopped::failed(err, dict, ctx).answer(stopped),
                    };
                    if refused {
                        stopped(0, 0, 0, false);
                        return Some(false);
                    }
                }
            }
            // The declared keys the value does not carry, of the fields read so
            // far: the fields found before `position` are `position - absent`.
            // Counted where a key is missing rather than where one is found, the
            // count is no value the loop carries across the lookup of every
            // field.
            let mut absent = 0usize;
            // Field and key together, of one length by the test above. Looked up
            // by position, a key is a bound check and an `Option` built and read
            // back: a fifty-field record reads 8% more instructions on the
            // profiled 3.15 wheel, and 2.2% on the build without a profile
            // (`--binding-record`).
            for (position, (field, key)) in fields.iter().zip(&plan.keys).enumerate() {
                match dict.get_item(key.bind(dict.py())) {
                    Ok(Some(value)) => {
                        if !py_field_holds(&field.schema, &value, room, frame) {
                            let inside = !decided_by_its_value(&field.schema);
                            stopped(position, position, position - absent, inside);
                            return Some(false);
                        }
                    }
                    // A key the value does not carry: the record still matches when
                    // the field is optional.
                    Ok(None) if !field.required => absent += 1,
                    Ok(None) => {
                        stopped(position, position, position - absent, false);
                        return Some(false);
                    }
                    // A failed probe is not an answer -- an unhashable key cannot
                    // be in a dict, but a `__eq__` that raises can stop the lookup
                    // -- and the scan answers instead, unless what stopped it is a
                    // fatal signal, which the scan would not see raised again.
                    Err(err) => return Stopped::failed(err, dict, ctx).answer(stopped),
                }
            }
            absent
        };
        // Every key the value carries is one of the declared ones exactly when
        // the count of declared keys found equals the count it holds; there is
        // then nothing for a clause to govern, whatever the clause. A record
        // admitted keeps no progress, since only a refusal is explained.
        let present = fields.len() - absent;
        let moved = dict.len() != entries;
        if !moved && present == entries {
            return Some(true);
        }
        stopped(fields.len(), fields.len(), present, false);
        if moved {
            // The value changed while it was being read, so there is no reading
            // to answer from: not a member, exactly as the scan answers it, and
            // the explain pass names the mutation.
            record_move(ctx);
            return Some(false);
        }
        match undeclared {
            Undeclared::Refused => Some(false),
            Undeclared::Admitted => Some(true),
            // A `str` key is admitted whatever it names, so it is read for its
            // type and nothing else, and no value is walked. A key of another
            // type is a declared field where it reaches one, as the probes above
            // found it, and the first that reaches none refuses the record: the
            // scan stops at the first such key, and [`other_keys_reach_names`]
            // reads the entries again.
            Undeclared::AnyStr => {
                let keys = scan_dict(dict, ctx.state, |key, _| {
                    if key.is_instance_of::<PyString>() {
                        ControlFlow::Continue(())
                    } else {
                        ControlFlow::Break(())
                    }
                });
                match keys {
                    Scan::Stopped => Some(other_keys_reach_names(dict, fields, plan, &frame.ctx)),
                    _ => Some(read_whole(&keys, ctx)),
                }
            }
            // A clause that reads an undeclared key together with its value -- `str: J`, any
            // other key at a JSON value -- is asked of each undeclared key, and of nothing the
            // fields above read: an explaining walk resumes past them.
            Undeclared::Read => Some(undeclared_held(fields, defaults, dict, plan, &frame.ctx)),
        }
    });
    frame.ctx.mode = mode;
    answer
}

/// Where a reading of a record's fields ahead of its declared loop stopped
/// ([`fields_hold_in_order`]).
enum Stopped {
    /// A field refused the value, `passed` fields into the reading, `inside`
    /// its value where the field is not decided by its own value, as
    /// [`Decided`] keeps the two.
    Refused { passed: usize, inside: bool },
    /// The answer, with no refusal to keep: a key asked for first that the
    /// value does not carry, a fatal signal recorded, or `None` for the scan.
    Answer(Option<bool>),
}

impl Stopped {
    /// What a failed probe answers: not a member where a fatal signal stopped
    /// it, which is recorded, and otherwise no answer, for the scan to give.
    fn failed(err: PyErr, dict: &Bound<'_, PyDict>, ctx: Ctx<'_>) -> Stopped {
        Stopped::Answer(if is_fatal(&err, dict.py()) {
            record_fatal(err, ctx);
            Some(false)
        } else {
            None
        })
    }

    /// The record's answer, keeping a refusal through `stopped`, which a
    /// refusal ahead of the declared loop leaves to resume at the first field.
    #[inline]
    fn answer(self, stopped: impl FnOnce(usize, usize, usize, bool)) -> Option<bool> {
        match self {
            Stopped::Refused { passed, inside } => {
                stopped(passed, 0, 0, inside);
                Some(false)
            }
            Stopped::Answer(answer) => answer,
        }
    }
}

/// A record read among alternatives, in its plan's order
/// ([`RecordPlan::ahead`]): the declared keys the value does not carry, where
/// every field holds. How far a refusal got is the fields read before it.
///
/// Where how far the walk got is not kept (`keeps`), the keys of the required
/// fields the order reads last, which reach a reference, are asked for first
/// ([`RecordPlan::asked_first`]): one the value does not carry refuses before
/// any field is read. Where it is kept, it refuses in the order's place, past
/// the fields read before it, as the explaining walk counts them. Part of
/// [`keyed_map_asks_for_its_keys`], apart for its length; its one caller
/// inlines it. The profile-guided build trains no union of records, and left
/// to the profile the call is out of line: the values drawn for six corpus
/// schemas whose records are read among alternatives read 1.6% to 5.0% more
/// instructions.
#[expect(
    clippy::inline_always,
    reason = "measured: out of line, the values of a union of records read 1.6% \
              to 5.0% more instructions on the profiled wheel"
)]
#[inline(always)]
fn fields_hold_in_order(
    fields: &[Field],
    plan: &RecordPlan,
    dict: &Bound<'_, PyDict>,
    keeps: bool,
    room: bool,
    sub: &mut Frame<'_, '_>,
    ctx: Ctx<'_>,
) -> ControlFlow<Stopped, usize> {
    if !keeps {
        for &at in &plan.asked_first {
            let Some(key) = plan.keys.get(at) else {
                return ControlFlow::Break(Stopped::Answer(None));
            };
            match dict.contains(key.bind(dict.py())) {
                Ok(true) => {}
                Ok(false) => return ControlFlow::Break(Stopped::Answer(Some(false))),
                Err(err) => return ControlFlow::Break(Stopped::failed(err, dict, ctx)),
            }
        }
    }
    let mut absent = 0;
    for (passed, &position) in plan.ahead.iter().enumerate() {
        let (Some(field), Some(key)) = (fields.get(position), plan.keys.get(position)) else {
            return ControlFlow::Break(Stopped::Answer(None));
        };
        let refused = match dict.get_item(key.bind(dict.py())) {
            Ok(Some(value)) => (!py_field_holds(&field.schema, &value, room, sub))
                .then(|| !decided_by_its_value(&field.schema)),
            Ok(None) if field.required => Some(false),
            Ok(None) => {
                absent += 1;
                None
            }
            Err(err) => return ControlFlow::Break(Stopped::failed(err, dict, ctx)),
        };
        if let Some(inside) = refused {
            return ControlFlow::Break(Stopped::Refused { passed, inside });
        }
    }
    ControlFlow::Continue(absent)
}

/// Whether the fields at `positions` hold of a parsed object, each the value
/// `found` holds for it or its absence where it is optional: a reading in an
/// order of its record's plan ([`RecordPlan::ahead`]).
/// Part of [`keyed_map_matches_json`], apart for its length; its one caller
/// inlines it.
#[inline]
fn json_fields_hold_at(
    positions: &[usize],
    fields: &[Field],
    found: &[Option<&JsonValue<'_>>],
    py: Python<'_>,
    room: bool,
    sub: &mut Frame<'_, '_>,
) -> bool {
    positions.iter().all(|&position| {
        let (Some(field), Some(value)) = (fields.get(position), found.get(position)) else {
            return false;
        };
        match value {
            Some(value) => json_field_holds(&field.schema, py, value, room, sub),
            None => !field.required,
        }
    })
}

/// Whether a clause covers every key of `dict` that reaches no declared name,
/// for a record whose clause reads an undeclared key with its value
/// ([`Undeclared::Read`]) and whose declared fields the probes of
/// [`keyed_map_asks_for_its_keys`] admitted.
///
/// A key is resolved as the scan resolves it ([`declared_position`]), and a
/// declared one is skipped: its field was read by the probes, and a field read
/// twice runs a predicate on it twice. Out of line, as [`other_keys_reach_names`]
/// is: a record holding a key it does not declare is the rarer reading, and the
/// probes are inlined into the reader of a list of records.
#[cold]
#[inline(never)]
fn undeclared_held(
    fields: &[Field],
    defaults: &[MapClause],
    dict: &Bound<'_, PyDict>,
    plan: &RecordPlan,
    ctx: &Ctx<'_>,
) -> bool {
    let ctx = *ctx;
    let names = Names {
        by_text: |name: &str| plan.by_name.get(name).copied(),
        interned: Some(&plan.keys),
        read: RefCell::default(),
    };
    let mut unwritten = Unwritten::default();
    let mut sub = unwritten.frame(ctx);
    let scan = scan_dict(dict, ctx.state, |key, value| {
        let declared = declared_position(key, fields, &names, ctx, Entry { dict, value }).is_some();
        if declared || covered(defaults, &Value::Py(key), &Value::Py(value), &mut sub) {
            ControlFlow::Continue(())
        } else {
            ControlFlow::Break(())
        }
    });
    read_whole(&scan, ctx)
}

/// Whether every key of `dict` that is not a `str` reaches a declared name, for
/// a record whose clause admits any `str` key ([`Undeclared::AnyStr`]).
///
/// The second reading of a record whose first stopped at such a key, which
/// records rarely hold. Out of line, and handed the frame's context, which
/// already lives in memory, rather than `member`'s: the first reading then
/// stays a visitor that captures nothing, where one carrying the context and
/// the record's names to the scan cost a list of records 2.5% on the profiled
/// wheel by count, and one holding a copy of them 3% where the records carry an
/// undeclared key.
#[cold]
#[inline(never)]
fn other_keys_reach_names(
    dict: &Bound<'_, PyDict>,
    fields: &[Field],
    plan: &RecordPlan,
    ctx: &Ctx<'_>,
) -> bool {
    let ctx = *ctx;
    let names = Names {
        by_text: |name: &str| plan.by_name.get(name).copied(),
        interned: Some(&plan.keys),
        read: RefCell::default(),
    };
    let keys = scan_dict(dict, ctx.state, |key, value| {
        let reaches = !key.is_exact_instance_of::<PyString>()
            && declared_position(key, fields, &names, ctx, Entry { dict, value }).is_some();
        if reaches || key.is_instance_of::<PyString>() {
            ControlFlow::Continue(())
        } else {
            ControlFlow::Break(())
        }
    });
    read_whole(&keys, ctx)
}

/// The keyed-map fast path over a Python dict. A string key naming a declared
/// field is checked against it; any other key (non-string, or undeclared) must
/// be covered by a default clause. Closed records have no clauses, so an
/// undeclared key is rejected; an open record's `anything` clause covers it.
///
/// The declared-field lookup comes from the validator's precomputed
/// [`RecordIndex`](crate::check::index::RecordIndex) when present, so a wide
/// record skips rebuilding its name map on every call; a record not in the
/// index (an empty one, or a node the build-time traversal did not reach) falls
/// back to building the map here.
fn keyed_map_matches_py(
    reading: &RecordReading<'_>,
    dict: &Bound<'_, PyAny>,
    frame: &mut Frame<'_, '_>,
    decided: Option<&mut Decided>,
) -> bool {
    let ctx = frame.ctx;
    let RecordReading {
        fields,
        defaults,
        plan,
        ..
    } = *reading;
    let Ok(dict) = dict.cast::<PyDict>() else {
        return false;
    };
    #[cfg(PyPy)]
    let Some(ref dict) = stored(dict, ctx) else {
        return false;
    };
    let mut decided = decided;
    if fields.is_empty() {
        if let Some(answered) = scalar_map_matches(defaults, dict, ctx, decided.as_deref_mut()) {
            return answered;
        }
        if let Some(answered) = leaf_dict_read(defaults, dict, frame) {
            return answered;
        }
        // A mapping of a tree's reference -- `dict[str, J]`. What a union's
        // deciding pass keeps is kept in a walk that explains, which the
        // reading declines to the scan below.
        if let [
            MapClause {
                key: Schema::Str,
                value: value @ Schema::Ref(id),
            },
        ] = defaults
            && let Some(answered) = tree_dict_read::<false>(*id, value, dict, frame)
        {
            return answered;
        }
        if let Some(answered) = str_keyed_dict_read(defaults, dict, frame, decided.as_deref_mut()) {
            return answered;
        }
    }
    if let Some(plan) = plan {
        if let Some(answered) =
            keyed_map_asks_for_its_keys(reading, dict, frame, plan, decided.as_deref_mut())
        {
            return answered;
        }
        keyed_map_scan(
            fields,
            defaults,
            dict,
            ctx,
            plan.required,
            decided,
            &Names {
                by_text: |name: &str| plan.by_name.get(name).copied(),
                interned: Some(&plan.keys),
                read: RefCell::default(),
            },
        )
    } else {
        let declared: FxHashMap<&str, usize> = fields
            .iter()
            .enumerate()
            .map(|(i, f)| (&*f.name, i))
            .collect();
        let required = fields.iter().filter(|f| f.required).count();
        keyed_map_scan(
            fields,
            defaults,
            dict,
            ctx,
            required,
            decided,
            &Names {
                by_text: |name: &str| declared.get(name).copied(),
                interned: None,
                read: RefCell::default(),
            },
        )
    }
}

/// A mapping of one clause whose key and value are each a scalar kind --
/// `dict[str, int]` -- decided as two type tests an entry, a mapping of
/// several such clauses decided by [`scalar_clauses_match`], or `None` where
/// the general scan must read it.
///
/// [`keyed_map_scan`] reads such a mapping through [`covered`], which asks
/// each half of an entry as a field ([`field_holds`]): the schema's kind, the
/// level, the fatal-signal flag and the clause count are read again at every
/// entry, around the two tests that decide it. Read once here, a hundred-entry
/// `dict[str, int]` takes about forty-five fewer instructions an entry on the
/// profiled 3.12 and 3.14 wheels, and about fifty on the free-threaded ones,
/// whose profiled scan lays those reads out dearest.
///
/// The answers are the scan's. A type test runs no Python, so nothing an entry
/// does can record a signal or move the dict, and the scan, its count and its
/// stop are [`keyed_map_scan`]'s own: a dict another thread moves reads as
/// unreadable there and here. A recorded signal declines to the scan, which
/// refuses every entry, and so does a map with no level free under it, where
/// the scan walks each half through [`member`] to refuse it at the bound and
/// record why. What the deciding walk keeps for a union is what the scan
/// keeps: the entries admitted before the refusal, and a refusal that is never
/// inside a field.
#[expect(
    clippy::redundant_closure_for_method_calls,
    reason = "the loop takes a test over a `Value` of any lifetime, and the \
              method path names one lifetime; each closure is the method, \
              generic over the lifetime the loop hands it"
)]
pub(super) fn scalar_map_matches(
    defaults: &[MapClause],
    dict: &Bound<'_, PyDict>,
    ctx: Ctx<'_>,
    decided: Option<&mut Decided>,
) -> Option<bool> {
    let [clause] = defaults else {
        return scalar_clauses_match(defaults, dict, ctx, decided);
    };
    let (key_kind, value_kind) = (scalar_of(&clause.key)?, scalar_of(&clause.value)?);
    if !ctx.room_to_descend() || ctx.state.signals.fatal_seen.get() {
        return None;
    }
    let state = ctx.state;
    let (admitted, scan) = match (key_kind, value_kind) {
        (Scalar::Str, Scalar::Int) => {
            #[cfg(test)]
            super::taken::note(super::taken::Reading::StrIntMap);
            scalar_map_loop(dict, state, |key| key.is_str(), |value| value.is_int())
        }
        (Scalar::Str, Scalar::Str) => text_map_loop(dict, state),
        _ => scalar_map_loop(
            dict,
            state,
            |key| scalar_admits(key_kind, key),
            |value| scalar_admits(value_kind, value),
        ),
    };
    if let Some(keep) = decided {
        keep.admitted = admitted;
        keep.inside = false;
    }
    Some(read_whole(&scan, ctx))
}

/// A mapping of `str` keys to a leaf -- `dict[str, integer]` -- each entry's
/// key an instance of `str` and its value read by its exact type and number,
/// as [`leaf_list_read`](super::sequence::leaf_list_read) reads a list's
/// elements, or `None` where the index holds no plan for the value, the levels
/// to its deepest type test are not free, or the walk explains.
///
/// The scan asks each value through its clause and the walk of the meet, the
/// union and the complement the leaf is made of, around tests the value's type
/// answers. A value no type settles -- a subclass, an `int` past a word the
/// leaf reads -- is walked from the mapping's level, where the scan walks it.
/// What a union's deciding pass keeps is kept in a walk that explains, which
/// this declines to the scan.
#[inline(never)]
pub(super) fn leaf_dict_read(
    defaults: &[MapClause],
    dict: &Bound<'_, PyDict>,
    frame: &mut Frame<'_, '_>,
) -> Option<bool> {
    let [
        MapClause {
            key: Schema::Str,
            value: schema,
        },
    ] = defaults
    else {
        return narrowed_key_read(defaults, dict, frame);
    };
    leaf_values_read::<false>(schema, dict, frame)
}

/// [`leaf_dict_read`] of the values under a `str` key, a key of another type
/// refusing the mapping, or belonging with any value where the mapping is
/// `OPENED` to it ([`parted_by_kind`]).
#[inline]
fn leaf_values_read<const OPENED: bool>(
    schema: &Schema,
    dict: &Bound<'_, PyDict>,
    frame: &mut Frame<'_, '_>,
) -> Option<bool> {
    let ctx = frame.ctx;
    let plan = ctx.index.leaf(schema)?;
    if ctx.mode.explains()
        || ctx.state.depth.get() + plan.levels > MAX_WALK_DEPTH
        || !leaf_reads_here(plan, ctx)
    {
        return None;
    }
    let scan = scan_dict(dict, ctx.state, |key, item| {
        let admitted = if key.is_instance_of::<PyString>() {
            exact_of(item)
                .and_then(|exact| tree_leaf_admits(plan, item, exact))
                .unwrap_or_else(|| member(schema, &Value::Py(item), frame))
        } else {
            OPENED
        };
        if admitted {
            ControlFlow::Continue(())
        } else {
            ControlFlow::Break(())
        }
    });
    Some(read_whole(&scan, ctx))
}

/// A mapping of `str` keys to a value no leaf reads -- `dict[str, list[int]]`,
/// `dict[str, Movie]` -- each key an instance of `str` and each value walked
/// from the mapping's level, or `None` where the mapping has another clause,
/// its value is a reference, which [`tree_dict_read`] reads, no level is free
/// under it.
///
/// The scan asks each entry through [`covered`]: the clause count, the level,
/// and each half as a field ([`field_holds`]), the key's kind matched to reach
/// its type test and the value's matched to find it is no scalar, around the
/// walk of the value, which is all here. What admits a value with no walk --
/// a table of literals, a class, the bounds of a kind -- is read once for the
/// mapping ([`Settled`]), and any other value is walked. The answers are the
/// scan's: a key that is no `str` stops it, as a value the walk refuses does,
/// and a value's walk that records a signal refuses its entry. With no level
/// free the scan walks the key through [`member`] to refuse it at the bound and
/// record why, which this declines to. What the deciding pass of a walk that
/// explains keeps is what the scan keeps: the entries admitted before the
/// refusal, and a refusal that is never inside a field.
#[inline(never)]
pub(super) fn str_keyed_dict_read(
    defaults: &[MapClause],
    dict: &Bound<'_, PyDict>,
    frame: &mut Frame<'_, '_>,
    decided: Option<&mut Decided>,
) -> Option<bool> {
    let [
        MapClause {
            key: Schema::Str,
            value: schema,
        },
    ] = defaults
    else {
        return None;
    };
    let ctx = frame.ctx;
    if matches!(schema, Schema::Ref(_)) || !ctx.room_to_descend() {
        return None;
    }
    #[cfg(test)]
    super::taken::note(super::taken::Reading::StrKeyedMap);
    if let Some(keep) = decided {
        return Some(decided_dict_read(schema, dict, ctx, keep));
    }
    let (_, scan) = told_dict_read(schema, dict, frame).unwrap_or_else(|| {
        str_keyed_scan(dict, ctx, |item| member(schema, &Value::Py(item), frame))
    });
    Some(read_whole(&scan, ctx))
}

/// [`str_keyed_dict_read`] in the deciding pass of a walk that explains, which keeps how far
/// it got: the values are walked in a frame that records nothing. Out of line, so a walk
/// that only decides pays for neither.
#[inline(never)]
fn decided_dict_read(
    schema: &Schema,
    dict: &Bound<'_, PyDict>,
    ctx: Ctx<'_>,
    keep: &mut Decided,
) -> bool {
    let mut unwritten = Unwritten::default();
    let mut sub = unwritten.frame(ctx);
    let (admitted, scan) = told_dict_read(schema, dict, &mut sub).unwrap_or_else(|| {
        str_keyed_scan(dict, ctx, |item| member(schema, &Value::Py(item), &mut sub))
    });
    keep.admitted = admitted;
    keep.inside = false;
    read_whole(&scan, ctx)
}

/// The scan of [`str_keyed_dict_read`] where what admits its values is read once for the
/// mapping, or `None` where each is walked.
///
/// The bounds of a kind are read for one value as for many, and any other test for three
/// values or more: read for two, it costs what the walks of those two do.
#[inline]
fn told_dict_read(
    schema: &Schema,
    dict: &Bound<'_, PyDict>,
    frame: &mut Frame<'_, '_>,
) -> Option<(usize, Scan)> {
    let bounded = matches!(schema, Schema::Refine { .. } | Schema::Intersection(_));
    if !(bounded || dict.len() > 2) || !Settled::may_be_of(schema) {
        None
    } else if bounded {
        bounded_dict_scan(schema, dict, frame)
    } else {
        told_dict_scan(schema, dict, frame)
    }
}

/// The scan of [`str_keyed_dict_read`] where a test read once for the mapping tells values
/// of `schema` with no walk ([`Settled`]), and `None` where it has none. Out of line, so a
/// mapping of any other value keeps its frame.
#[inline(never)]
fn told_dict_scan(
    schema: &Schema,
    dict: &Bound<'_, PyDict>,
    frame: &mut Frame<'_, '_>,
) -> Option<(usize, Scan)> {
    #[cfg(test)]
    super::taken::note(super::taken::Reading::SettledAsked);
    let settled = Settled::of(schema, frame.ctx, dict.py())?;
    Some(str_keyed_scan(dict, frame.ctx, |item| {
        settled.admits(&Value::Py(item)) || member(schema, &Value::Py(item), frame)
    }))
}

/// [`told_dict_scan`] of a value that is one scalar kind under bounds, read once for the
/// mapping ([`Bounded`]): a machine word, an exact `float` and an exact `str` are compared
/// with them, and any other value is walked.
#[inline(never)]
fn bounded_dict_scan(
    schema: &Schema,
    dict: &Bound<'_, PyDict>,
    frame: &mut Frame<'_, '_>,
) -> Option<(usize, Scan)> {
    let read = Bounded::of_element(schema, frame.ctx, dict.py())?;
    Some(str_keyed_scan(dict, frame.ctx, |item| {
        read.admits(item)
            .unwrap_or_else(|| member(schema, &Value::Py(item), frame))
    }))
}

/// The scan of [`str_keyed_dict_read`], beside how many entries it admitted.
#[inline]
fn str_keyed_scan(
    dict: &Bound<'_, PyDict>,
    ctx: Ctx<'_>,
    mut admits: impl FnMut(&Bound<'_, PyAny>) -> bool,
) -> (usize, Scan) {
    let mut admitted = 0;
    let scan = scan_dict(dict, ctx.state, |key, item| {
        if key.is_instance_of::<PyString>() && admits(item) {
            admitted += 1;
            ControlFlow::Continue(())
        } else {
            ControlFlow::Break(())
        }
    });
    (admitted, scan)
}

/// A mapping of one clause whose key is a `str` narrowed by one pattern, beside
/// any length bounds, and whose value is a scalar kind --
/// `dict[Annotated[str, re.compile(...)], int]` -- or `None` where the clause
/// is not that, the index holds no program for the pattern, the two levels a
/// key's check takes are not free, a fatal signal is recorded, or the walk
/// explains.
///
/// The scan asks each key as a field ([`covered`]): `member`'s dispatch, the
/// refinement's base, and the pattern found in the index by its address, at
/// every entry. Here the program and the length range are read once for the
/// dict ([`pattern_range`]), and an exact `str` key is its length and its
/// text matched, as a list of such strings reads each element
/// (`pattern_list`), which answers as the refinement's check does. A key that
/// is no exact `str`, or holds a lone surrogate, which has no text to match,
/// is walked through its clause from the mapping's level, as the scan walks
/// it; that walk can run Python, so a signal it records refuses the entry, as
/// the value's test in the scan reads it. A value is its type test. What a
/// union's deciding pass keeps is kept in a walk that explains, which this
/// declines to the scan.
///
/// Reached where [`leaf_dict_read`] declines a clause whose key is no `str`,
/// so the record's check, which inlines the readings before the scan, is laid
/// out as it was: every other mapping pays the clause's tag test, out of line.
fn narrowed_key_read(
    defaults: &[MapClause],
    dict: &Bound<'_, PyDict>,
    frame: &mut Frame<'_, '_>,
) -> Option<bool> {
    let [clause] = defaults else {
        return None;
    };
    narrowed_keys_read::<false>(clause, defaults, dict, frame)
}

/// [`narrowed_key_read`] of the one clause among `defaults` that narrows its keys,
/// a key it refuses refusing the mapping, or belonging with any value where the
/// other clause is `OPENED` to it: the reading of [`asked_once`], which decides at
/// the walk's bound where the complement's walk stops.
#[inline]
fn narrowed_keys_read<const OPENED: bool>(
    clause: &MapClause,
    defaults: &[MapClause],
    dict: &Bound<'_, PyDict>,
    frame: &mut Frame<'_, '_>,
) -> Option<bool> {
    let ctx = frame.ctx;
    let MapClause {
        key: Schema::Refine { base, constraints },
        value,
    } = clause
    else {
        return None;
    };
    if !matches!(**base, Schema::Str) || ctx.mode.explains() {
        return None;
    }
    let value_kind = scalar_of(value)?;
    let (program, (least, most)) = pattern_range(constraints, &ctx)?;
    // A key's check takes the refinement's level, and its base's test the one
    // below it: both free here is both free at every key, since no entry's
    // check moves the walk's depth.
    {
        let _key = ctx.descend()?;
        if !ctx.room_to_descend() {
            return None;
        }
    }
    if ctx.state.signals.fatal_seen.get() {
        return None;
    }
    #[cfg(test)]
    super::taken::note(super::taken::Reading::NarrowedKeyMap);
    let bounded = (least, most) != (0, usize::MAX);
    let scan = scan_dict(dict, ctx.state, |key, item| {
        let admitted = match exact_text(key) {
            Some(text) => {
                let named = (!bounded
                    || exact_text_length(key).is_some_and(|len| least <= len && len <= most))
                    && program.is_match(text);
                if named {
                    scalar_admits(value_kind, &Value::Py(item))
                } else {
                    OPENED
                }
            }
            None => covered(defaults, &Value::Py(key), &Value::Py(item), frame),
        };
        if admitted {
            ControlFlow::Continue(())
        } else {
            ControlFlow::Break(())
        }
    });
    Some(read_whole(&scan, ctx))
}

/// An open mapping, `{K: V, complement(K): anything}` for a scalar kind `K`, read
/// by one type test a key ([`parted_by_kind`]) and the reading `V` has under
/// `dict[K, V]`: a scalar's test, a leaf's or a tree's by its type, and the walk
/// of any other, or `None` where the key is no type test here
/// ([`parted_reads_here`]).
///
/// The answers are the scan's, which asks the clauses in turn ([`covered`]), and
/// so are the entries it keeps for a union's deciding pass: how many it admitted,
/// and no refusal inside a field. The leaf's and the tree's readings keep no
/// count, so they answer only where none is asked for.
///
/// Out of line, reached where the mapping has two clauses or more, so a mapping of
/// one and a record are laid out as they are without it.
#[inline(never)]
fn opened_map_read(
    (kind, schema): (Scalar, &Schema),
    dict: &Bound<'_, PyDict>,
    ctx: Ctx<'_>,
    decided: Option<&mut Decided>,
) -> Option<bool> {
    if !parted_reads_here(ctx) {
        return None;
    }
    #[cfg(test)]
    super::taken::note(super::taken::Reading::OpenedMap);
    let mut unwritten = Unwritten::default();
    let mut sub = unwritten.frame(ctx);
    let state = ctx.state;
    let (admitted, scan) = if let (Scalar::Str, Schema::Int) = (kind, schema) {
        // A loop of its own, as `dict[str, int]` has: each test a constant in it.
        opened_map_loop(
            dict,
            state,
            |key| scalar_admits(Scalar::Str, key),
            |value| scalar_admits(Scalar::Int, value),
        )
    } else if let Some(value_kind) = scalar_of(schema) {
        opened_map_loop(
            dict,
            state,
            |key| scalar_admits(kind, key),
            |value| scalar_admits(value_kind, value),
        )
    } else {
        if kind == Scalar::Str && decided.is_none() {
            let read = if let Schema::Ref(id) = schema {
                tree_dict_read::<true>(*id, schema, dict, &mut sub)
            } else {
                leaf_values_read::<true>(schema, dict, &mut sub)
            };
            if read.is_some() {
                return read;
            }
        }
        opened_map_loop(
            dict,
            state,
            |key| scalar_admits(kind, key),
            |value| member(schema, value, &mut sub),
        )
    };
    if let Some(keep) = decided {
        keep.admitted = admitted;
        keep.inside = false;
    }
    Some(read_whole(&scan, ctx))
}

/// The scan [`opened_map_read`] reads a mapping with, asking `value_admits` of an
/// entry whose key `claims` and nothing of any other.
fn opened_map_loop(
    dict: &Bound<'_, PyDict>,
    state: &WalkState,
    claims: impl Fn(&Value<'_, '_>) -> bool,
    mut value_admits: impl FnMut(&Value<'_, '_>) -> bool,
) -> (usize, Scan) {
    let mut admitted = 0usize;
    let scan = scan_dict(dict, state, |key, val| {
        if !claims(&Value::Py(key)) || value_admits(&Value::Py(val)) {
            admitted += 1;
            ControlFlow::Continue(())
        } else {
            ControlFlow::Break(())
        }
    });
    (admitted, scan)
}

/// [`scalar_map_matches`] for a mapping of more than one clause, every one of
/// them two scalar kinds -- `{str: int, int: bool}` -- or `None` where the
/// general scan must read it.
///
/// An entry belongs where some clause admits both its halves, which is the
/// union of rectangles the clauses denote, asked as the scan asks it but for
/// what the scan reads again at every entry: the level, the fatal-signal flag
/// and, for each clause after the first, the memo a union's next branch is
/// armed with ([`covered`]). No clause reaches a definition, so there is no
/// memo to arm.
///
/// It answers as [`scalar_map_matches`] does, for the same reasons: no type
/// test runs Python, the scan is [`keyed_map_scan`]'s, and a clause that is not
/// two scalars, the walk's bound and a recorded signal decline to that scan. A
/// map of no clause declines too: the scan answers for it.
///
/// Out of line, the one reading of a mapping that is: the readings are
/// inlined into the record's check, so code added beside them lays out the
/// record's own loop over its fields anew. With the readings out of line as a
/// whole, the build without a profile read three instructions more a field of
/// a fifty-field record; behind this call alone, the record shapes read up to
/// 1.2% more in the profiled 3.12 and 3.14 wheels.
#[inline(never)]
fn scalar_clauses_match(
    defaults: &[MapClause],
    dict: &Bound<'_, PyDict>,
    ctx: Ctx<'_>,
    decided: Option<&mut Decided>,
) -> Option<bool> {
    if let Some((kind, value, Schema::Anything(_))) = parted_by_kind(defaults) {
        return opened_map_read((kind, value), dict, ctx, decided);
    }
    if decided.is_none()
        && let [
            MapClause {
                value: Schema::Anything(_),
                ..
            },
            named,
        ] = defaults
        && ctx.index.rest_clause(defaults) == Some(0)
    {
        // A refinement sorts after the complement of one.
        let mut unwritten = Unwritten::default();
        return narrowed_keys_read::<true>(named, defaults, dict, &mut unwritten.frame(ctx));
    }
    let kinds = |clause: &MapClause| Some((scalar_of(&clause.key)?, scalar_of(&clause.value)?));
    if defaults.is_empty()
        || !defaults.iter().all(|clause| kinds(clause).is_some())
        || !ctx.room_to_descend()
        || ctx.state.signals.fatal_seen.get()
    {
        return None;
    }
    let mut admitted = 0usize;
    let scan = scan_dict(dict, ctx.state, |key, val| {
        let (key, val) = (Value::Py(key), Value::Py(val));
        let covers = |clause: &MapClause| {
            kinds(clause).is_some_and(|(key_kind, value_kind)| {
                scalar_admits(key_kind, &key) && scalar_admits(value_kind, &val)
            })
        };
        if defaults.iter().any(covers) {
            admitted += 1;
            ControlFlow::Continue(())
        } else {
            ControlFlow::Break(())
        }
    });
    if let Some(keep) = decided {
        keep.admitted = admitted;
        keep.inside = false;
    }
    Some(read_whole(&scan, ctx))
}

/// [`scalar_map_loop`] over a mapping of `str` keys to `str` values: two type
/// tests an entry, where the loop over any two kinds dispatches each test on
/// its kind, two jump tables an entry. A hundred-entry `dict[str, str]` costs
/// `is_valid` 14.72% fewer instructions so on the profiled 3.15 wheel.
///
/// **Out of line, and untrained.** [`scalar_map_matches`] is inlined into the
/// check each dict of a list takes, records among them, and a loop inlined
/// there moves how that check is laid out. Inlined and untrained, it moved
/// `is_valid` over a list of literals 1.89% more instructions on the profiled
/// 3.15 wheel; inlined and trained, every list of records 0.10% to 0.20% more.
/// Out of line, the call the match adds reads two instructions a dict, 0.70%
/// over a list of two-entry `dict[str, int]`s, and no other shape moves.
#[expect(
    clippy::redundant_closure_for_method_calls,
    reason = "the loop takes a test over a `Value` of any lifetime, and the \
              method path names one lifetime; each closure is the method, \
              generic over the lifetime the loop hands it"
)]
#[inline(never)]
fn text_map_loop(dict: &Bound<'_, PyDict>, state: &WalkState) -> (usize, Scan) {
    #[cfg(test)]
    super::taken::note(super::taken::Reading::StrStrMap);
    scalar_map_loop(dict, state, |key| key.is_str(), |value| value.is_str())
}

/// The scan [`scalar_map_matches`] reads a mapping with, asking `key_admits`
/// and `value_admits` of each entry: how many entries both admitted, and how
/// the scan ended.
///
/// Generic over the two tests, so the two pairs the instruction gate counts --
/// a `str` key with an `int` value, and with a `str` value
/// ([`text_map_loop`]) -- are loops of their own with each test written where
/// it is asked, as a list of one kind is
/// ([`scalar_list_matches`](super::sequence)). Asked through [`scalar_admits`],
/// each half of every entry dispatches on its kind: four or five instructions
/// an entry more on the profiled 3.12 and 3.14 wheels.
fn scalar_map_loop(
    dict: &Bound<'_, PyDict>,
    state: &WalkState,
    key_admits: impl Fn(&Value<'_, '_>) -> bool,
    value_admits: impl Fn(&Value<'_, '_>) -> bool,
) -> (usize, Scan) {
    let mut admitted = 0usize;
    let scan = scan_dict(dict, state, |key, val| {
        if key_admits(&Value::Py(key)) && value_admits(&Value::Py(val)) {
            admitted += 1;
            ControlFlow::Continue(())
        } else {
            ControlFlow::Break(())
        }
    });
    (admitted, scan)
}

/// Walk a dict once against a record's fields, resolving each string key to a
/// declared-field index through `lookup` (a precomputed plan or a freshly built
/// map). A key that resolves checks its value against that field; any other key
/// must be covered by a default clause, the default of its part
/// [Cas23, Def. 4.6], two clauses claiming one key read as a disjunction
/// ([`covered`]) where the definition asks a partition. The record matches iff
/// every entry matches and every required field was seen, which is a dict's
/// membership in a record type [Cas23, (21)]. How many entries it admitted is
/// kept in `decided`, where a union asks, as the by-keys reading keeps how many
/// fields it admitted.
fn keyed_map_scan(
    fields: &[Field],
    defaults: &[MapClause],
    dict: &Bound<'_, PyDict>,
    ctx: Ctx<'_>,
    mut required_remaining: usize,
    decided: Option<&mut Decided>,
    names: &Names<'_, impl Fn(&str) -> Option<usize>>,
) -> bool {
    // Scratch buffers for the whole record, not one pair per field: a fast walk
    // writes to neither, and a pair per field would build and drop a hundred of
    // them for a fifty-field record, to answer one membership question.
    let mut unwritten = Unwritten::default();
    let mut sub = unwritten.frame(ctx);
    let room = ctx.room_to_descend();
    let mut admitted = 0usize;
    let mut inside = false;
    let scan = scan_dict(dict, ctx.state, |key, val| {
        // A key no declared name is reached by -- among them a string carrying
        // a lone surrogate, which cannot equal a name, since names are valid
        // UTF-8 by build-time check -- must instead be covered by a default
        // clause. A mapping declares no field, so no key resolves to one, and
        // its keys are not read as names: decoding each and asking its type
        // would be a fifth of reading a `dict[str, int]`.
        let index = if fields.is_empty() {
            None
        } else {
            declared_position(key, fields, names, ctx, Entry { dict, value: val })
        };
        match index.and_then(|i| fields.get(i)) {
            Some(field) => {
                if !field_holds(&field.schema, &Value::Py(val), room, &mut sub) {
                    inside = !decided_by_its_value(&field.schema);
                    return ControlFlow::Break(());
                }
                if field.required {
                    // Saturating: the counter is the precomputed required-field
                    // count, so it cannot legitimately pass zero, but a malformed
                    // index must not wrap a release build into a false pass.
                    required_remaining = required_remaining.saturating_sub(1);
                }
            }
            None => {
                if !covered(defaults, &Value::Py(key), &Value::Py(val), &mut sub) {
                    return ControlFlow::Break(());
                }
            }
        }
        admitted += 1;
        ControlFlow::Continue(())
    });
    if let Some(keep) = decided {
        keep.admitted = admitted;
        keep.inside = inside;
    }
    read_whole(&scan, ctx) && required_remaining == 0
}

/// Whether a deciding scan read the dict to the end. One the dict moved under
/// answers a non-member, as one that stopped does, and records the stop: the
/// explaining pass names the move, and a complement over this walk reads it.
fn read_whole(scan: &Scan, ctx: Ctx<'_>) -> bool {
    match scan {
        Scan::Complete => true,
        Scan::Stopped => false,
        Scan::Unreadable => {
            record_move(ctx);
            false
        }
    }
}

/// How wide a record's per-object field table may be and still sit on the
/// stack: sixteen slots of one pointer each.
const FOUND_ON_STACK: usize = 16;

/// A record's membership [Cas23, (21)] over a parsed JSON object. Keys are
/// strings; a duplicate key keeps its last value (a reverse find), as
/// `json.loads` does. Records are small, so a linear scan beats building a
/// per-object map.
pub(super) fn keyed_map_matches_json(
    reading: &RecordReading<'_>,
    py: Python<'_>,
    entries: &[(Cow<'_, str>, JsonValue<'_>)],
    ctx: Ctx<'_>,
) -> bool {
    let RecordReading {
        fields,
        defaults,
        plan,
        undeclared,
    } = *reading;
    let mut unwritten = Unwritten::default();
    let mut sub = unwritten.frame(ctx);
    let room = ctx.room_to_descend();
    // A record whose keys settle it resolves the document's keys through the
    // plan instead of searching the document once per field. The search is
    // quadratic in the width -- a fifty-field record read a fifty-entry object
    // fifty times -- and the plan already holds the name-to-position map the
    // resolution wants. A closed record refuses an undeclared key; the top
    // clause admits it, and so does `str: anything`, since a JSON key is a
    // string. A record whose clause reads a key asks it of each undeclared key
    // once the fields are read, as the search below does, where it is wide
    // enough to take the plan at all ([`resolves_through_the_plan`]).
    if let Some(plan) = plan.filter(|plan| {
        plan.by_name.len() == fields.len() && resolves_through_the_plan(undeclared, fields.len())
    }) {
        #[cfg(test)]
        super::taken::note(super::taken::Reading::PlannedRecord);
        // The document's value for each declared field, last occurrence winning
        // as `json.loads` does, gathered before any of them is checked: an
        // earlier duplicate that fails is not the entry the document means.
        //
        // Held on the stack for a record as wide as `FOUND_ON_STACK`, which is
        // most of them: the table is asked for once per object in a document,
        // and a heap table is a trip to the allocator and back per object.
        let mut on_stack: [Option<&JsonValue<'_>>; FOUND_ON_STACK] = [None; FOUND_ON_STACK];
        let mut on_heap: Vec<Option<&JsonValue<'_>>>;
        let found: &mut [Option<&JsonValue<'_>>] =
            if let Some(slots) = on_stack.get_mut(..fields.len()) {
                slots
            } else {
                on_heap = vec![None; fields.len()];
                &mut on_heap
            };
        if !found_by_name(plan, fields, entries, found, undeclared) {
            return false;
        }
        // As the object path reads them: the early fields first, then the
        // declared order, where the record has no order of its own; otherwise
        // the order, after the required fields reaching a reference the
        // document does not carry refuse before any field is read
        // ([`RecordPlan::asked_first`]): every entry is found by now.
        'declared: {
            if !plan.ahead.is_empty() {
                if plan.ordered {
                    if plan
                        .asked_first
                        .iter()
                        .any(|&position| found.get(position).is_some_and(Option::is_none))
                        || !json_fields_hold_at(&plan.ahead, fields, found, py, room, &mut sub)
                    {
                        return false;
                    }
                    break 'declared;
                }
                if !json_fields_hold_at(&plan.ahead, fields, found, py, room, &mut sub) {
                    return false;
                }
            }
            for (field, value) in fields.iter().zip(found.iter().copied()) {
                match value {
                    Some(value) => {
                        if !json_field_holds(&field.schema, py, value, room, &mut sub) {
                            return false;
                        }
                    }
                    None if field.required => return false,
                    None => {}
                }
            }
        }
        // The context is `sub`'s, which already lives in memory, rather than
        // `ctx`: a context goes to a call out of line by address, and `member`
        // inlines this function, so passing `ctx` puts `member`'s own copy in
        // memory and copies the whole context in at every node -- a nested list
        // on the profiled wheel reads 2.2% dearer by count.
        if undeclared == Undeclared::Read {
            let declares = |name: &str| plan.by_name.contains_key(name);
            let named = named_entries(entries, &declares);
            return undeclared_covered(defaults, py, entries, sub.ctx, named, declares);
        }
        return true;
    }
    // Where each field's entry lies, kept for an object narrow enough that its
    // undeclared entries are covered where they lie ([`undeclared_covered`]):
    // the search has found the entries the fields declare, so no key is
    // compared with the names a second time.
    let narrow = entries.len() <= SMALL_OBJECT;
    let mut named = 0;
    for field in fields {
        match entries
            .iter()
            .enumerate()
            .rev()
            .find(|(_, (key, _))| &*field.name == key.as_ref())
        {
            Some((position, (_, val))) => {
                if narrow {
                    named |= 1 << position;
                }
                if !field_holds(&field.schema, &Value::Json(py, val), room, &mut sub) {
                    return false;
                }
            }
            None if field.required => return false,
            None => {}
        }
    }
    // Every key that is not a declared field must be covered by a default clause,
    // testing each key's last value (json.loads semantics).
    //
    // Where the object is wider than `SMALL_OBJECT`, or the record closed,
    // whether a key is a declared field is asked of the field list. A record is
    // read here only where the plan does not resolve it: one the index holds no
    // plan for, or one at most `SMALL_OBJECT` wide whose clause reads keys
    // ([`resolves_through_the_plan`]), a record declaring no name twice. Over so
    // few names the comparison, which reads a key's length before its bytes,
    // costs less than the plan's map, which hashes every byte and probes.
    let declares = |name: &str| fields.iter().any(|f| same_name(&f.name, name));
    // A closed record has no clause to cover an undeclared key with, so the first
    // one decides and there is nothing to collapse.
    if defaults.is_empty() {
        return entries.iter().all(|(key, _)| declares(key.as_ref()));
    }
    undeclared_covered(defaults, py, entries, ctx, named, declares)
}

/// Gather into `found` the document's value for each of `fields`, the last of a
/// repeated key's winning as `json.loads` keeps it, and whether no key the
/// record refuses is among `entries`: a closed record refuses an undeclared
/// key, and an open one leaves it to its clause.
///
/// A key is found among a record at most `SMALL_OBJECT` wide by comparing it
/// with each name ([`same_name`]), and among a wider one's through the plan's
/// map: over so few names the comparisons, which read a key's length before its
/// bytes, cost less than the map's hash of every byte and its probe. The names
/// are distinct, so the name a key equals is the position the map holds for
/// it. Out of line, called once an object: [`member`] inlines the record's
/// reading, and the loop inlined there moved the register allocation of a list
/// of literals on the profile-guided build, an instruction an element.
#[inline(never)]
fn found_by_name<'a, 's>(
    plan: &RecordPlan,
    fields: &[Field],
    entries: &'a [(Cow<'s, str>, JsonValue<'s>)],
    found: &mut [Option<&'a JsonValue<'s>>],
    undeclared: Undeclared,
) -> bool {
    let small = fields.len() <= SMALL_OBJECT;
    #[cfg(test)]
    if small {
        super::taken::note(super::taken::Reading::NamesScanned);
    }
    for (key, value) in entries {
        let at = if small {
            fields.iter().position(|field| same_name(&field.name, key))
        } else {
            plan.by_name.get(key.as_ref()).copied()
        };
        match at {
            Some(at) => match found.get_mut(at) {
                Some(slot) => *slot = Some(value),
                // The plan and the field list disagree about a position, which
                // the filter in [`keyed_map_matches_json`] rules out; answer
                // conservatively rather than indexing.
                None => return false,
            },
            // A closed record has no clause to cover an undeclared key; an open
            // one's top clause covers it by definition, and a clause that reads
            // keys is asked once the fields are read.
            None if undeclared == Undeclared::Refused => return false,
            None => {}
        }
    }
    true
}

/// Whether a key is a field's name, read as the loop the equality is rather than
/// through `str`'s, which hands the bytes to the C library's `memcmp`: a name is
/// a few bytes, and the call costs more than reading them.
#[inline]
fn same_name(name: &str, key: &str) -> bool {
    name.len() == key.len() && name.bytes().zip(key.bytes()).all(|(x, y)| x == y)
}

/// Whether a parsed object meets a record of `fields` declared fields through
/// the record's plan, rather than by a search of the object per field.
///
/// Every record but one whose clause reads keys, and that one where it declares
/// more fields than [`SMALL_OBJECT`]: the clause hashes every key a second time
/// to tell the undeclared ones, and against a few fields the comparisons a
/// search makes cost less than the hashes.
pub(super) fn resolves_through_the_plan(undeclared: Undeclared, fields: usize) -> bool {
    undeclared != Undeclared::Read || fields > SMALL_OBJECT
}

/// Whether every entry of an object at most [`SMALL_OBJECT`] wide that the
/// document means, and that no field declares, `covers`: an entry is the one the
/// document means by its key exactly when no entry after it repeats the key, and
/// `named` holds the entries a field declares, bit `i` for entry `i`
/// ([`undeclared_covered`]). One body, laid out once for each reading of the
/// value it is given: inline for a scalar's test, and out of line for the walk
/// ([`walked_covered`]).
#[inline]
fn narrow_covered(
    entries: &[(Cow<'_, str>, JsonValue<'_>)],
    named: u32,
    mut covers: impl FnMut(&str, &JsonValue<'_>) -> bool,
) -> bool {
    for (position, (key, val)) in entries.iter().enumerate() {
        if named & (1 << position) != 0
            || entries
                .iter()
                .skip(position + 1)
                .any(|(later, _)| later.as_ref() == key.as_ref())
        {
            continue;
        }
        if !covers(key.as_ref(), val) {
            return false;
        }
    }
    true
}

/// Whether every value of an object at most [`SMALL_OBJECT`] wide that the
/// document means, and that no field declares, belongs to `schema`, a value
/// schema that is no scalar, as the walk in `sub` answers ([`narrow_covered`]).
///
/// Out of line, so the loop of a scalar's test keeps the registers and the
/// layout it has where this one is not beside it.
#[inline(never)]
fn walked_covered(
    schema: &Schema,
    py: Python<'_>,
    entries: &[(Cow<'_, str>, JsonValue<'_>)],
    named: u32,
    sub: &mut Frame<'_, '_>,
) -> bool {
    narrow_covered(entries, named, |_, val| {
        member(schema, &Value::Json(py, val), sub)
    })
}

/// Whether every key of a parsed object that no field declares is covered by a
/// default clause, testing each key's last value (`json.loads` semantics).
///
/// Split from [`keyed_map_matches_json`] because it is the half with two
/// readings of its own -- which clause question to ask, and where to answer the
/// duplicate-key question -- and the caller is the field walk.
///
/// Which entries a field declares is the record's reading's to say. In an object
/// at most [`SMALL_OBJECT`] wide, `named` holds them, bit `i` for entry `i`,
/// as that reading found them: a record that searches its names marks the entry
/// each field's value is read from, the last of a repeated name, and an earlier
/// one is a repeat the look forward passes over anyway. A wider object's
/// entries are asked of `declares` one at a time.
fn undeclared_covered(
    defaults: &[MapClause],
    py: Python<'_>,
    entries: &[(Cow<'_, str>, JsonValue<'_>)],
    ctx: Ctx<'_>,
    named: u32,
    declares: impl Fn(&str) -> bool,
) -> bool {
    const _: () = assert!(SMALL_OBJECT <= u32::BITS as usize);
    // A parsed object's keys are strings by construction, so a clause whose key
    // schema admits every string governs every undeclared key by its value
    // alone: the key half of the coverage question is already answered, and
    // asking it builds a `JsonValue` and walks a schema per key for a fixed yes.
    // `dict[str, V]` -- the shape a document's free-form section is written as
    // -- is exactly this clause, and beside it a clause that holds no string, as
    // the `complement(str)` of an open mapping, governs none of them.
    let value_only = match defaults {
        [clause] => {
            matches!(clause.key, Schema::Str | Schema::Anything(_)).then_some(&clause.value)
        }
        clauses @ [_, _, ..] if ctx.room_for(2) => text_value(clauses),
        _ => None,
    };
    let mut unwritten = Unwritten::default();
    let mut sub = unwritten.frame(ctx);
    // Whether a level is free under the map, which no value's walk moves: a
    // value is a field's question, so a scalar is its type test
    // ([`field_holds`]), as each half of a clause is in [`covered`].
    let room = sub.ctx.room_to_descend();
    let mut covers = |key: &str, val: &JsonValue<'_>| {
        if let Some(schema) = value_only {
            return field_holds(schema, &Value::Json(py, val), room, &mut sub);
        }
        let key_value = JsonValue::Str(Cow::Borrowed(key));
        covered(
            defaults,
            &Value::Json(py, &key_value),
            &Value::Json(py, val),
            &mut sub,
        )
    };
    // A narrow object is covered where it lies. The entry a document means by a
    // key is its last, and an entry is that one exactly when no entry after it
    // repeats the key -- which is a look forward, not a map of the whole
    // object. The map below answers the same question by allocating a table and
    // hashing every key into it, and a mapping of one or two keys pays that in
    // full: the free-form section of a record is written `dict[str, V]` and
    // usually carries a handful. An entry a field declares is read off
    // `named`, where the record's reading left it. A value schema that is no
    // scalar takes a loop of its own, out of line, which walks each value and
    // asks no test first: the test declines it, and inlined beside the look
    // forward it held the registers the walk's call keeps across it.
    if entries.len() <= SMALL_OBJECT {
        if let Some(schema) = value_only
            && scalar_of(schema).is_none()
        {
            #[cfg(test)]
            super::taken::note(super::taken::Reading::WalkedEntries);
            return walked_covered(schema, py, entries, named, &mut sub);
        }
        return narrow_covered(entries, named, covers);
    }
    // A scalar's test runs no code, so asking it of every undeclared entry, a
    // repeated key's earlier ones too, is unseen, and where every one holds,
    // the entries the document means -- among them -- hold. The table below
    // is then built only for a refusal, which it reads as before, so a crafted
    // document pays one pass more and never a quadratic one. A value schema
    // that is no scalar (`scalar_of`), which could run a predicate, is never
    // asked of an entry the document replaces, and a map at the walk's bound,
    // or after a fatal signal, is the procedure's, as `field_holds` leaves a
    // scalar there to `member`.
    if let Some(kind) = value_only.and_then(scalar_of)
        && room
        && !ctx.state.signals.fatal_seen.get()
        && scalar_entries_hold(kind, py, entries, &declares)
    {
        return true;
    }
    // A bound compared with a number or a text where it lies runs no code either.
    if let Some(schema) = value_only
        && !ctx.state.signals.fatal_seen.get()
        && bounded_entries_hold(schema, py, entries, ctx, &declares)
    {
        return true;
    }
    // Which entries the document means, found in one pass, so a document with
    // many keys (or many duplicates) is covered linearly rather than by
    // rescanning the tail per key: an entry a field declares is not this
    // check's, and one a later entry repeats is not the document's -- the table
    // hands back the position a repeat displaces. The table is keyed by the
    // document's own keys, so it hashes them with a hash keyed per process:
    // `rustc-hash` is unseeded, its collisions are the same in every process,
    // and a document can carry keys computed offline to all hash alike -- each
    // insert would then walk the whole chain, and 20,000 such keys, 0.74 MB,
    // take half a second where ordinary ones take 2 ms. The entries are covered
    // in the document's order, so the clauses are asked in an order the seed
    // does not choose.
    let mut last: HashMap<&str, usize, RandomState> =
        HashMap::with_capacity_and_hasher(entries.len(), RandomState::new());
    let mut skipped = vec![false; entries.len()];
    for (position, (key, _)) in entries.iter().enumerate() {
        let displaced = if declares(key.as_ref()) {
            Some(position)
        } else {
            last.insert(key.as_ref(), position)
        };
        if let Some(slot) = displaced.and_then(|at| skipped.get_mut(at)) {
            *slot = true;
        }
    }
    entries
        .iter()
        .zip(&skipped)
        .all(|((key, val), &skipped)| skipped || covers(key.as_ref(), val))
}

/// Whether every entry of `entries` that `declares` does not name holds a number or a text
/// `schema` admits, one scalar kind under bounds ([`Bounded`]), each asked by the bounds
/// alone ([`undeclared_covered`]).
#[inline(never)]
fn bounded_entries_hold(
    schema: &Schema,
    py: Python<'_>,
    entries: &[(Cow<'_, str>, JsonValue<'_>)],
    ctx: Ctx<'_>,
    declares: &impl Fn(&str) -> bool,
) -> bool {
    Bounded::of_element(schema, ctx, py).is_some_and(|read| {
        entries
            .iter()
            .all(|(key, val)| declares(key.as_ref()) || read.admits_parsed(val) == Some(true))
    })
}

/// Whether every entry of `entries` that `declares` does not name holds the
/// scalar `kind`, each asked by its test alone ([`undeclared_covered`]).
fn scalar_entries_hold(
    kind: Scalar,
    py: Python<'_>,
    entries: &[(Cow<'_, str>, JsonValue<'_>)],
    declares: &impl Fn(&str) -> bool,
) -> bool {
    let hold = entries
        .iter()
        .all(|(key, val)| declares(key.as_ref()) || scalar_admits(kind, &Value::Json(py, val)));
    #[cfg(test)]
    if hold {
        super::taken::note(super::taken::Reading::ScalarEntries);
    }
    hold
}

/// The entries among the first [`SMALL_OBJECT`] of a parsed object whose key
/// `declares` names, bit `i` for entry `i`: for a record resolved through its
/// plan, which finds a field's value by its key rather than a key by its
/// field. The first `SMALL_OBJECT` are every entry of an object narrow enough
/// for the mask to be read ([`undeclared_covered`]).
fn named_entries(
    entries: &[(Cow<'_, str>, JsonValue<'_>)],
    declares: &impl Fn(&str) -> bool,
) -> u32 {
    let mut named = 0;
    for (position, (key, _)) in entries.iter().enumerate().take(SMALL_OBJECT) {
        if declares(key.as_ref()) {
            named |= 1 << position;
        }
    }
    named
}

/// How many entries an object may carry and still be covered where it lies.
///
/// The look forward is quadratic in the entries and the map is linear with a
/// table and a hash per key, so the two cross somewhere -- but the constant on
/// the map is an allocation, and the comparisons the look forward makes are
/// mostly a length test that fails. The bound is set low enough that the
/// crossover is not the question: an object wider than this is a document's
/// payload rather than a record's free-form section, and pays for the table it
/// then uses.
///
/// The same crossing decides how a parsed object meets a record whose clause
/// reads keys: a record declaring no more fields than this searches the object
/// for each, and a wider one resolves the object's keys through its plan
/// ([`keyed_map_matches_json`]).
pub(super) const SMALL_OBJECT: usize = 8;

/// How many keys a parsed object holds, counted as the dict `json.loads`
/// builds from it counts them: a key the document repeats is one key.
///
/// Counted where the object lies, by the two readings [`undeclared_covered`]
/// finds a document's last entries with: a look forward up to
/// [`SMALL_OBJECT`] entries, and past it a table hashed with a key per
/// process, for the reason given there. The dict is built from these same
/// decoded keys, so the two counts are one count.
pub(super) fn distinct_keys(entries: &[(Cow<'_, str>, JsonValue<'_>)]) -> usize {
    if entries.len() <= SMALL_OBJECT {
        return entries
            .iter()
            .enumerate()
            .filter(|(position, (key, _))| {
                !entries
                    .iter()
                    .skip(position + 1)
                    .any(|(later, _)| later.as_ref() == key.as_ref())
            })
            .count();
    }
    let mut seen: HashSet<&str, RandomState> =
        HashSet::with_capacity_and_hasher(entries.len(), RandomState::new());
    entries
        .iter()
        .filter(|(key, _)| seen.insert(key.as_ref()))
        .count()
}

/// The explain pass over a keyed map, run only after [`keyed_map_matches`] has
/// reported the value is not a member. It walks in declared order — present
/// fields checked in order, then absent required keys — then reports each
/// undeclared key: an uncovered key with no clauses reads as an unexpected key,
/// and with clauses its key and value are checked against the first clause.
pub(super) fn keyed_map_explain(
    fields: &[Field],
    defaults: &[MapClause],
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
    decided: &Decided,
) {
    let ctx = frame.ctx;
    let Value::Py(v) = value else {
        // The explain pass only ever sees a Python value; a JSON value here is
        // unreachable, but keep the false-implies-a-violation invariant.
        frame
            .out
            .push(type_mismatch(DICT_TYPE, "dict", value, frame.path, ctx));
        return;
    };
    let Ok(dict) = v.cast::<PyDict>() else {
        frame
            .out
            .push(type_mismatch(DICT_TYPE, "dict", value, frame.path, ctx));
        return;
    };
    #[cfg(PyPy)]
    let Some(ref dict) = stored(dict, ctx) else {
        mutated(value, frame);
        return;
    };
    // The interned keys, in field order. Asking the dict by Rust text decodes a
    // fresh `PyString` and hashes it before the probe can start, once per field
    // per call; an interned key carries its hash. A schema absent from the index
    // falls back to its own text, so correctness never depends on the plan being
    // complete -- the two spellings name the same key.
    let interned = ctx.index.records.get(&(fields.as_ptr() as usize));
    let entries = dict.len();
    // Every field the deciding walk read before it refused matched, so it has no
    // violation to report and nothing is learned by probing it again. Resuming
    // takes its count with it: the count is what lets a record holding exactly
    // its own keys skip the scan below, and a walk that lost it falls into one.
    let (from, mut present) = decided.resume_at(entries);
    // Read once: the full report, which stops at no field, then tests a bit a
    // field and reads no report's length ([`reported_enough`]).
    let may_stop = ctx.mode.may_stop();
    // Whether a level is free under the record, which no field's walk moves.
    let room = ctx.room_to_descend();
    for (position, field) in fields.iter().enumerate().skip(from) {
        let key = interned.and_then(|plan| plan.keys.get(position));
        let found = match key {
            Some(interned) => dict.get_item(interned.bind(dict.py())),
            None => dict.get_item(&*field.name),
        };
        match found {
            Ok(Some(item)) => {
                present += 1;
                // A value the walk would admit without recording anything -- a
                // scalar that passes its test, a union of scalars one of whose
                // tests does -- is answered by the test before its location is
                // pushed, as a dataclass's attribute is ([`check_attr_record`]).
                // The fields after the one that failed are mostly that, and
                // each would otherwise pay a clone of its name, a push and a pop
                // and `member`'s dispatch around one type test.
                let item = Value::Py(&item);
                let quiet = match scalar_member(&field.schema, &item, ctx, room) {
                    Some(admits) => admits,
                    None => admitted_quietly(&field.schema, &item, ctx),
                };
                if !quiet {
                    frame.path.push(PathSegment::Key(Arc::clone(&field.name)));
                    member(&field.schema, &item, frame);
                    frame.path.pop();
                }
            }
            Ok(None) if field.required => frame.out.push(missing_key(frame.path, &field.name)),
            Ok(None) => {}
            // A lookup that raises is a key that will not say whether it is
            // this field -- the comparison-raises rule makes the value a
            // non-member, and the value is a dict all the same. Reporting it as
            // the wrong type sends a reader to the wrong place; a required field
            // the dict cannot be shown to hold is reported missing, as an absent
            // one is. A fatal signal from the comparison is carried out instead.
            Err(err) => {
                if is_fatal(&err, dict.py()) {
                    record_fatal(err, ctx);
                    return;
                }
                if field.required {
                    frame.out.push(missing_key(frame.path, &field.name));
                }
            }
        }
        if may_stop && reported_enough(frame) {
            return;
        }
    }
    // A record that holds exactly the keys it declares has no undeclared key to
    // find, and the field loop above has already established it: a dict cannot
    // repeat a key, so finding as many declared keys as the value has entries
    // accounts for every one of them. Open or closed -- a clause governs the
    // keys a record does not declare, and there are none. The length is
    // re-read because the walk of a field's value runs Python, which can
    // resize the dict -- and a value that moved under the reading falls through
    // to the scan, which is where a mutation is reported.
    if present == entries && dict.len() == entries {
        return;
    }
    undeclared_explained(fields, defaults, dict, value, frame);
}

/// The failure of a dict at `path` that leaves out the required key `name`.
pub(super) fn missing_key(path: &[PathSegment], name: &Arc<str>) -> Violation {
    located(
        path,
        Arc::clone(name),
        MISSING_KEY,
        format!("required key {}", quoted(name)),
        "missing".to_owned(),
    )
}

/// `value`'s refusal by every one of `schemas`, each the only reading of it: the one's
/// own failure where there is one, and otherwise what a union of them would say.
pub(super) fn refused_by_each(
    schemas: &[&Schema],
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) {
    if let [schema] = schemas {
        member(schema, value, frame);
        return;
    }
    super::refused_as_a_union(schemas.iter().copied(), value, frame);
}

/// Mark the key at `at` as [`PathSegment::Entered`] in each failure from
/// `reported` on that its walk found inside it: the path a caller walks ends
/// at the key, since no subscript reaches into one, and the message names the
/// place in it. A failure of the key as a whole is at the key, and stays as it
/// is.
fn entered_the_key(out: &mut [Violation], reported: usize, at: usize) {
    for violation in out.iter_mut().skip(reported) {
        if violation.path.len() > at + 1 {
            violation.path.insert(at + 1, PathSegment::Entered);
        }
    }
}

/// Report each key a record does not declare and no clause of it covers: the
/// key, and its value, against the clause where the record has one, and the
/// key alone where it is closed.
fn undeclared_explained(
    fields: &[Field],
    defaults: &[MapClause],
    dict: &Bound<'_, PyDict>,
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) {
    #[cfg(test)]
    super::taken::note(super::taken::Reading::UndeclaredScan);
    let ctx = frame.ctx;
    // Built here rather than in the caller, because the scan is the only reader
    // and a record that answers by count never reaches it.
    let declared: FxHashMap<&str, usize> = fields
        .iter()
        .enumerate()
        .map(|(position, field)| (&*field.name, position))
        .collect();
    let names = Names {
        by_text: |name: &str| declared.get(name).copied(),
        interned: ctx
            .index
            .records
            .get(&(fields.as_ptr() as usize))
            .map(|plan| &plan.keys[..]),
        read: RefCell::default(),
    };
    // Whether a clause covers a key is asked in a fast walk, whose frame is
    // held for the scan rather than built per key.
    let mut unwritten = Unwritten::default();
    let mut deciding = unwritten.frame(ctx);
    let scan = scan_dict(dict, ctx.state, |key, val| {
        if declared_position(key, fields, &names, ctx, Entry { dict, value: val }).is_some() {
            return ControlFlow::Continue(());
        }
        if covered(defaults, &Value::Py(key), &Value::Py(val), &mut deciding) {
            return ControlFlow::Continue(());
        }
        if let [clause] = defaults {
            // The clause did not cover this key: surface the key and value
            // violations against it (the homogeneous-mapping error). The two are
            // two failures, so a mode that stops at the first reports the key
            // alone.
            let at = frame.path.len();
            frame.path.push(key_segment(key, ctx));
            let reported = frame.out.len();
            member(&clause.key, &Value::Py(key), frame);
            entered_the_key(frame.out, reported, at);
            if !reported_enough(frame) {
                member(&clause.value, &Value::Py(val), frame);
            }
            frame.path.pop();
        } else if !defaults.is_empty() {
            // Clauses are a disjunction, so a refusal names what the ones holding
            // the key read as a union names its branches, and a key none holds is
            // the failure alone: a value is no question of a clause not reading it.
            let room = ctx.room_to_descend();
            let reading: Vec<&Schema> = defaults
                .iter()
                .filter(|clause| field_holds(&clause.key, &Value::Py(key), room, &mut deciding))
                .map(|clause| &clause.value)
                .collect();
            frame.path.push(key_segment(key, ctx));
            if reading.is_empty() {
                let keys: Vec<&Schema> = defaults.iter().map(|clause| &clause.key).collect();
                refused_by_each(&keys, &Value::Py(key), frame);
            } else {
                refused_by_each(&reading, &Value::Py(val), frame);
            }
            frame.path.pop();
        } else {
            // A closed record: the key is not allowed. It is named the way every
            // other key in a path is -- an integer key as an integer -- so a
            // caller walking the path back down reaches the entry rather than
            // one spelled like it.
            frame.out.push(at_key(
                frame.path,
                key_segment(key, ctx),
                EXTRA_FORBIDDEN,
                "no unexpected key".to_owned(),
                summarize_value(&Value::Py(key), ctx),
            ));
        }
        if reported_enough(frame) {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    });
    // The fast pass reported a non-member; if the dict moved underneath this one
    // there is nothing else to report, and the mutation is the finding.
    if matches!(scan, Scan::Unreadable) {
        mutated(value, frame);
    }
}

/// Whether `value` carries every attribute `fields` names, each a member of its
/// field's schema: [`attr_record_holds`] with the names the index holds.
pub(super) fn check_attr_record(
    fields: &[Attribute],
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> bool {
    let names = frame.ctx.index.attrs.get(&(fields.as_ptr() as usize));
    attr_record_holds(
        fields,
        names.map(|plan| plan.names.as_slice()),
        value,
        frame,
    )
}

/// [`check_attr_record`] reading the attributes by `names`, the interned names
/// the index holds for `fields` in field order: a reader of many records of one
/// class finds them once rather than at every record. A record absent from
/// the index -- an incomplete build traversal -- has none, and its fields are
/// read by their own text, so correctness never depends on the plan being
/// complete.
pub(super) fn attr_record_holds(
    fields: &[Attribute],
    names: Option<&[Py<PyString>]>,
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> bool {
    let ctx = frame.ctx;
    // Attributes are read off a Python object, so a value that will not
    // materialize into one carries none and belongs to no record. A Python
    // value is borrowed, as the walk holds it, so reading a record writes no
    // reference count on the object.
    let built;
    let obj = match value {
        Value::Py(obj) => *obj,
        Value::Json(..) => match value.to_python() {
            Ok(obj) => {
                built = obj;
                &built
            }
            Err(err) => {
                record_if_fatal(err, value.py(), ctx);
                return false;
            }
        },
    };
    // Whether a level is free under the record, which no field's walk moves.
    let room = ctx.room_to_descend();
    let mut ok = true;
    // The names in field order, one a field, and none where the index holds
    // none, which reads each field by its own text.
    let mut names = names.unwrap_or_default().iter();
    for field in fields {
        let attribute = match names.next() {
            Some(interned) => obj.getattr(interned.bind(value.py())),
            None => obj.getattr(&*field.name),
        };
        match attribute {
            Ok(attr) => {
                // An attribute the walk would admit without recording anything
                // -- a scalar that passes its test, a union of scalars one of
                // whose tests does -- is answered by the test, in either mode,
                // before its location is pushed. A scalar's test is asked here
                // and any other field's in `admitted_quietly`, which is out of
                // line and asked of every attribute would be a call a field.
                let attr = Value::Py(&attr);
                let quiet = match scalar_member(&field.schema, &attr, ctx, room) {
                    Some(admits) => admits,
                    None => admitted_quietly(&field.schema, &attr, ctx),
                };
                if quiet {
                    continue;
                }
                if ctx.mode.explains() {
                    frame.path.push(PathSegment::Key(Arc::clone(&field.name)));
                }
                ok &= member(&field.schema, &attr, frame);
                if ctx.mode.explains() {
                    frame.path.pop();
                }
            }
            Err(err) => {
                if attribute_missing(err, field, value.py(), frame).is_break() {
                    return false;
                }
                ok = false;
            }
        }
        if !ok && stop(frame.ctx.mode, frame) {
            return false;
        }
    }
    ok
}

/// The attribute `field` names is missing, its reading having raised `err`,
/// and an explaining walk records it. A break where `err` is a fatal signal --
/// the interpreter unwinding, not a missing attribute -- recorded for the walk
/// to stop on.
///
/// Out of line and cold. Dropping an error reads a thread-local, whether the
/// thread is attached to the interpreter, and inlined into
/// [`check_attr_record`]'s loop over the fields, that read's address is taken
/// once per record, ahead of the loop, on the path where every attribute is
/// there: a call into the dynamic linker per value.
#[cold]
#[inline(never)]
fn attribute_missing(
    err: PyErr,
    field: &Attribute,
    py: Python<'_>,
    frame: &mut Frame<'_, '_>,
) -> ControlFlow<()> {
    let ctx = frame.ctx;
    if is_fatal(&err, py) {
        record_fatal(err, ctx);
        return ControlFlow::Break(());
    }
    if ctx.mode.explains() {
        frame.out.push(located(
            frame.path,
            Arc::clone(&field.name),
            MISSING_ATTRIBUTE,
            format!("attribute {}", quoted(&field.name)),
            "missing".to_owned(),
        ));
    }
    ControlFlow::Continue(())
}
