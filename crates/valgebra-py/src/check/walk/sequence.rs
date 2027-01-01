//! The containers a value is read as a run of *elements*.
//!
//! A list, a tuple, a parsed array, a set and a frozenset differ in how their
//! elements are reached and agree on what each element must be. What they share
//! is the reading a record does not: an arity, a positional schema or a
//! repeated tail, a count taken once and compared again, and the snapshot a
//! list is read through where one test settles every element.

use std::cmp::Ordering;
use std::ops::ControlFlow;

use jiter::JsonValue;
use pyo3::prelude::*;
#[cfg(not(any(Py_3_12, PyPy)))]
use pyo3::sync::PyOnceLock;
use pyo3::sync::critical_section::with_critical_section;
use pyo3::types::{PyFloat, PyFrozenSet, PyIterator, PyList, PySet, PyTuple};
use valgebra_core::{
    Attribute, ClassIx, Constraint, Field, MapClause, PathSegment, Schema, SeqKind, SeqShape,
    Violation,
};

#[cfg(PyPy)]
use super::reads_its_length;
use super::record::{RecordReading, attr_record_holds, check_keyed_map};
use super::scalar::{
    Bounded, FloatRange, Scalar, Settled, Texts, admitted_quietly, check_refine, constraints_hold,
    ends_in_a_class, exact_of, exact_text, exact_text_length, float_range,
    homogeneous_scalar_union, json_leaf_admits, kind_of_a_meet, leaf_admits, leaf_reads_here,
    length_range, machine_range, machine_word, made_or_none, pattern_range, scalar_union_admits,
    tree_json_leaf_admits, tree_leaf_admits,
};
use super::tree::tree_list_read;
use super::{
    Base, Frame, Scan, check_union, child_stops, class_at, held_iter, homogeneous_scalar,
    is_exactly_a, is_fatal, may_hold_a_table, member, mutated, reads_its_elements, record_fatal,
    record_if_fatal, scalar_admits, scalar_of, stop, tagged_branch,
};
use crate::check::ctx::{Ctx, MAX_WALK_DEPTH, WalkMode};
use crate::check::index::{LeafPlan, ListPlan, Tagged, UnionPlan};
use crate::check::pattern::Regex;
use crate::check::violation::{summarize_value, type_fail};
use crate::codes::{
    Code, FROZEN_SET_TYPE, LIST_LENGTH, LIST_TYPE, SET_TYPE, TUPLE_LENGTH, TUPLE_TYPE,
};
use crate::input::{Exact, Value};

/// Membership for a sequence node: the value is a list or tuple whose elements
/// take the schema's shape — a fixed positional prefix then an optional repeated
/// tail. The elements are walked lazily against the shape the node holds, with
/// no automaton and no collection, identical in cost to a direct positional or
/// homogeneous check. JSON arrays are lists.
pub(super) fn check_seq(
    container: SeqKind,
    shape: &SeqShape,
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> bool {
    let ctx = frame.ctx;
    // The names a failure reports are spelled in each arm, which knows its
    // container, or chosen in the arm that refuses, rather than once above the
    // match. Chosen there, they are three selects the profile-guided build is
    // free to make on every list it walks, a dozen instructions a level of a
    // nested list.
    let (prefix, tail) = (&shape.prefix[..], shape.tail.as_deref());
    match (container, value) {
        (SeqKind::List, Value::Py(v)) => {
            let Ok(list) = v.cast::<PyList>() else {
                return type_fail(LIST_TYPE, "list", value, frame.path, frame.ctx, frame.out);
            };
            let ([], Some(element)) = (prefix, tail) else {
                return positional_list(list, prefix, tail, value, frame);
            };
            if let Some((kind, schema)) = homogeneous_scalar(&[], Some(element), ctx) {
                return scalar_list_matches(list, kind, schema, value, frame);
            }
            // Every tag from a keyed map to a reference, an attribute record
            // among them, though the reader declines it: asked as that run of
            // tags, the test costs a list nested twenty-five deep 0.03% more
            // instructions, and asked as only the tags the reader takes, 1.25%.
            if let Schema::KeyedMap { .. }
            | Schema::Union(_)
            | Schema::Intersection(_)
            | Schema::Complement(_)
            | Schema::Instance(_)
            | Schema::AttrRecord { .. }
            | Schema::Refine { .. }
            | Schema::Ref(_)
            | Schema::Seq {
                container: SeqKind::Tuple,
                ..
            } = element
                && let Some(ok) = element_list_matches(list, &[], element, value, frame)
            {
                return ok;
            }
            // The mode is read from the frame, past the reader's call: read from the
            // context copied above, it is held across that call.
            if frame.ctx.mode.explains() {
                return list_in_place(list, &[], Some(element), value, frame);
            }
            // A walk that explains nothing ends at the first element refused.
            let scan = scan_list(list, |_, item| {
                if member(element, &Value::Py(item), frame) {
                    ControlFlow::Continue(())
                } else {
                    ControlFlow::Break(())
                }
            });
            match scan {
                Scan::Complete => true,
                Scan::Stopped => false,
                Scan::Unreadable => mutated(value, frame),
            }
        }
        (SeqKind::List, Value::Json(py, JsonValue::Array(items))) => {
            let ([], Some(element)) = (prefix, tail) else {
                return positional_array(prefix, tail, *py, items, value, frame);
            };
            json_array_matches(element, *py, items, frame)
        }
        (SeqKind::Tuple, Value::Py(v)) => {
            let Ok(tuple) = v.cast::<PyTuple>() else {
                return type_fail(TUPLE_TYPE, "tuple", value, frame.path, frame.ctx, frame.out);
            };
            tuple_matches(prefix, tail, tuple, value, TUPLE_LENGTH, "tuple", frame)
        }
        // A tuple is never a JSON value; a list needs a JSON array.
        _ => {
            let (type_code, kind_word) = match container {
                SeqKind::List => (LIST_TYPE, "list"),
                SeqKind::Tuple => (TUPLE_TYPE, "tuple"),
            };
            type_fail(
                type_code, kind_word, value, frame.path, frame.ctx, frame.out,
            )
        }
    }
}

/// [`check_seq`]'s walk of a list a prefix fixes some positions of, or all: its length,
/// and each element by where it stands. Out of line, and no reader of one element is
/// asked: a list of one element type has no length to check and no position to read, so
/// it pays for neither.
#[inline(never)]
fn positional_list(
    list: &Bound<'_, PyList>,
    prefix: &[Schema],
    tail: Option<&Schema>,
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> bool {
    if SeqArity::of(prefix.len(), tail).admits(list.len()) {
        list_in_place(list, prefix, tail, value, frame)
    } else {
        seq_length_fail(LIST_LENGTH, "list", prefix, tail, value, frame)
    }
}

/// [`positional_list`] of a parsed array.
#[inline(never)]
fn positional_array(
    prefix: &[Schema],
    tail: Option<&Schema>,
    py: Python<'_>,
    items: &[JsonValue<'_>],
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> bool {
    if SeqArity::of(prefix.len(), tail).admits(items.len()) {
        array_in_place(prefix, tail, py, items, frame)
    } else {
        seq_length_fail(LIST_LENGTH, "list", prefix, tail, value, frame)
    }
}

/// The walk of a parsed array whose elements are asked by position, or explained where they
/// are refused.
#[inline(never)]
fn array_in_place(
    prefix: &[Schema],
    tail: Option<&Schema>,
    py: Python<'_>,
    items: &[JsonValue<'_>],
    frame: &mut Frame<'_, '_>,
) -> bool {
    let mut ok = true;
    for (i, item) in items.iter().enumerate() {
        let held = seq_element(prefix, tail, i, &Value::Json(py, item), frame);
        if child_stops(held, &mut ok, frame) {
            return false;
        }
    }
    ok
}

/// [`check_seq`]'s walk of a list whose elements are asked by position, a prefix's among
/// them, or explained where they are refused. Out of line, so a list nested in a list is
/// walked by a loop that carries its one element and no position.
#[inline(never)]
fn list_in_place(
    list: &Bound<'_, PyList>,
    prefix: &[Schema],
    tail: Option<&Schema>,
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> bool {
    let mut ok = true;
    let scan = scan_list(list, |i, item| {
        let held = seq_element(prefix, tail, i, &Value::Py(item), frame);
        if child_stops(held, &mut ok, frame) {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    });
    match scan {
        Scan::Complete => ok,
        Scan::Stopped => false,
        Scan::Unreadable => mutated(value, frame),
    }
}

/// The element counts a sequence shape admits: exactly the prefix length with no
/// tail, or at least it when a repeated tail follows.
///
/// One argument rather than a length and a flag beside the value's own length.
/// The two lengths would be adjacent and of one type, and transposing them
/// turns "this list is too short" into "this schema wants fewer elements"
/// without failing.
#[derive(Clone, Copy)]
enum SeqArity {
    /// A fixed-length shape: the count must equal this.
    Exactly(usize),
    /// A prefix followed by a repeated tail: the count must be at least this.
    AtLeast(usize),
}

impl SeqArity {
    /// The arity of a prefix-and-optional-tail shape.
    fn of(prefix_len: usize, tail: Option<&Schema>) -> Self {
        if tail.is_some() {
            SeqArity::AtLeast(prefix_len)
        } else {
            SeqArity::Exactly(prefix_len)
        }
    }

    /// Whether a value of this element count fits.
    fn admits(self, len: usize) -> bool {
        match self {
            SeqArity::Exactly(n) => len == n,
            SeqArity::AtLeast(n) => len >= n,
        }
    }
}

/// The element-by-element half of a parsed JSON array's walk, its arity already
/// admitted.
///
/// Its own function so the three containers `check_seq` reads share the arm
/// that dispatches and not the arm that walks: a list, a tuple and a document's
/// array differ in how their elements are *reached*, and agree on what each
/// element must be.
///
/// An array whose element is a scalar, a union, a meet, a complement or a record
/// is read out of line ([`json_array_read`]), behind a test of the element's
/// tag, as a list's readings are behind [`check_seq`]'s: this function is
/// inlined into [`member`], so a reading added here lays out the walk anew, and
/// an array nested in an array, which no reader takes, would pay a call at
/// every level were the whole of it out of line -- a document nested
/// twenty-five deep 5.5% more instructions.
fn json_array_matches(
    element: &Schema,
    py: Python<'_>,
    items: &[JsonValue<'_>],
    frame: &mut Frame<'_, '_>,
) -> bool {
    if let Schema::Anything(_)
    | Schema::Nothing
    | Schema::NoneType
    | Schema::Bool
    | Schema::Int
    | Schema::Float
    | Schema::Str
    | Schema::Bytes
    | Schema::KeyedMap { .. }
    | Schema::Union(_)
    | Schema::Intersection(_)
    | Schema::Complement(_)
    | Schema::Refine { .. } = element
        && let Some(answered) = json_array_read(element, py, items, frame)
    {
        return answered;
    }
    if frame.ctx.mode.explains() {
        return array_in_place(&[], Some(element), py, items, frame);
    }
    items
        .iter()
        .all(|item| member(element, &Value::Json(py, item), frame))
}

/// Membership for a parsed array whose every element is `element`, a scalar
/// kind, a union of them, a leaf or a record, read by the reader for its kind,
/// and `None` where that reader declines.
///
/// One scalar kind at every position is its test an element, read here; a leaf
/// is [`leaf_array_read`], which hands a union of scalar kinds to
/// [`union_array_matches`], and a record [`record_array_matches`], each reached
/// by a jump, so this reading saves no register and builds no stack frame. With the union read here and the record
/// called, it saves six registers for every array it reads, and a document of
/// two hundred records reads 0.6% more instructions on the profiled 3.14
/// wheel.
///
/// Only the deciding walk is answered here, and an explaining one is declined
/// to the general loop: no entry explains a document, which `validate_json`
/// reads as the Python value it parses to, and the walk's own tests are the
/// only explaining walks over one. Tested in [`json_array_matches`], at every
/// level, the mode costs a document nested twenty-five deep 0.5% of its
/// instructions.
#[inline(never)]
pub(super) fn json_array_read(
    element: &Schema,
    py: Python<'_>,
    items: &[JsonValue<'_>],
    frame: &mut Frame<'_, '_>,
) -> Option<bool> {
    let ctx = frame.ctx;
    if ctx.mode.explains() {
        return None;
    }
    if let Some((kind, _)) = homogeneous_scalar(&[], Some(element), ctx) {
        return Some(
            items
                .iter()
                .all(|item| scalar_admits(kind, &Value::Json(py, item))),
        );
    }
    match element {
        Schema::Refine { .. } => bounded_array_read(element, py, items, frame),
        // A leaf, or a union of scalar kinds, which holds no plan and which
        // the leaf's reader hands to its own.
        Schema::Union(_) | Schema::Complement(_) => leaf_array_read(element, py, items, frame),
        // A meet of one kind and its bounds is one range, read before the leaf the
        // index may hold of it, as `meet_list_read` reads a list's.
        Schema::Intersection(_) => bounded_array_read(element, py, items, frame)
            .or_else(|| leaf_array_read(element, py, items, frame)),
        Schema::KeyedMap { .. } => record_array_matches(element, py, items, frame),
        _ => None,
    }
}

/// A parsed array whose element is one scalar kind under bounds ([`Bounded`]), each
/// number and each text compared where it lies, or `None` where the bounds have no one
/// range or the levels to the kind's type test are not free. Any other item is walked.
#[inline(never)]
fn bounded_array_read(
    element: &Schema,
    py: Python<'_>,
    items: &[JsonValue<'_>],
    frame: &mut Frame<'_, '_>,
) -> Option<bool> {
    let read = Bounded::of_element(element, frame.ctx, py)?;
    Some(items.iter().all(|item| {
        read.admits_parsed(item)
            .unwrap_or_else(|| member(element, &Value::Json(py, item), frame))
    }))
}

/// A parsed array whose element is a leaf
/// ([`LeafPlan`]), each item read by its tag
/// and its number as [`leaf_list_read`] reads a list's elements by their types,
/// or the reader of a union of scalars where the index holds no plan for the
/// element. A walk that explains declines before this ([`json_array_read`]),
/// and an item no tag settles -- an integer past a word the leaf reads -- is
/// walked.
#[inline(never)]
pub(super) fn leaf_array_read(
    element: &Schema,
    py: Python<'_>,
    items: &[JsonValue<'_>],
    frame: &mut Frame<'_, '_>,
) -> Option<bool> {
    let ctx = frame.ctx;
    let Some(plan) = ctx.index.leaf(element) else {
        return union_array_matches(element, py, items, frame);
    };
    if ctx.state.depth.get() + plan.levels > MAX_WALK_DEPTH {
        return None;
    }
    if plan.trees {
        return tree_leaf_array_read(element, py, items, plan, frame);
    }
    Some(items.iter().all(|item| {
        json_leaf_admits(plan, item)
            .unwrap_or_else(|| member(element, &Value::Json(py, item), frame))
    }))
}

/// [`leaf_array_read`] for a plan holding a reference to a tree, read where
/// the trail and the memo let it be ([`leaf_reads_here`]), in a loop of its own
/// as [`tree_leaf_list_read`] is.
#[inline(never)]
fn tree_leaf_array_read(
    element: &Schema,
    py: Python<'_>,
    items: &[JsonValue<'_>],
    plan: &LeafPlan,
    frame: &mut Frame<'_, '_>,
) -> Option<bool> {
    if !leaf_reads_here(plan, frame.ctx) {
        return None;
    }
    Some(items.iter().all(|item| {
        tree_json_leaf_admits(plan, item)
            .unwrap_or_else(|| member(element, &Value::Json(py, item), frame))
    }))
}

/// Membership for a parsed array whose every element is a union of scalar
/// kinds, a test a branch, where the levels their tests need are free, and
/// `None` elsewhere or for an element that is not such a union. A union of
/// literals is [`literal_array_matches`] and one of tagged records
/// [`tagged_array_matches`]. Out of line, and taking the element's schema, for
/// the reason [`record_array_matches`] is.
#[inline(never)]
fn union_array_matches(
    element: &Schema,
    py: Python<'_>,
    items: &[JsonValue<'_>],
    frame: &mut Frame<'_, '_>,
) -> Option<bool> {
    let Schema::Union(members) = element else {
        return None;
    };
    let Some(scalars) = homogeneous_scalar_union(&[], members, frame.ctx) else {
        if may_hold_a_table(members) {
            return literal_array_matches(element, members, py, items, frame);
        }
        return tagged_array_matches(members, py, items, frame);
    };
    Some(
        items
            .iter()
            .all(|item| scalar_union_admits(scalars, &Value::Json(py, item))),
    )
}

/// Membership for a parsed array whose every element is a union of literals,
/// read by the union's table where it has one, the walk is the deciding one and
/// the union's level and its branch's are free under the array, and `None` elsewhere.
///
/// Each string or machine integer is the table's answer
/// ([`UnionPlan::decide_parsed`](crate::check::index::UnionPlan::decide_parsed)),
/// as [`literal_list_matches`] reads a list's elements, found once for the
/// array: the general loop paid a call into [`member`], a level, the union's
/// dispatch and a lookup of the table around each answer, 170 instructions an
/// element on the profile-guided build against the 141 its parse costs. An
/// item the table does not decide is the union's walk. A walk that settles a
/// complement's inner walk declines, since the union reads its branches by
/// mode there and asks no table, as [`check_union`] does.
#[inline(never)]
fn literal_array_matches(
    union: &Schema,
    members: &[Schema],
    py: Python<'_>,
    items: &[JsonValue<'_>],
    frame: &mut Frame<'_, '_>,
) -> Option<bool> {
    let ctx = frame.ctx;
    if ctx.mode != WalkMode::Fast {
        return None;
    }
    let plan = ctx.index.unions.get(&(members.as_ptr() as usize))?;
    // The union's own level, held as its walk holds it, and its branch's.
    if !ctx.room_for(1 + plan.levels) {
        return None;
    }
    #[cfg(test)]
    super::taken::note(super::taken::Reading::ParsedLiteralArray);
    let mut ok = true;
    for item in items {
        let held = match plan.decide_parsed(item) {
            Some(answer) => {
                #[cfg(test)]
                super::taken::note(super::taken::Reading::ParsedLiteral);
                answer
            }
            None => member(union, &Value::Json(py, item), frame),
        };
        if child_stops(held, &mut ok, frame) {
            return Some(false);
        }
    }
    Some(ok)
}

/// Membership for a parsed array whose every element is a union of records
/// one key tags ([`TaggedPlan`](crate::check::index::TaggedPlan)), where a
/// level is free under the array, and `None` elsewhere.
///
/// Each object is read off its tag
/// ([`TaggedPlan::parsed_branch`](crate::check::index::TaggedPlan::parsed_branch))
/// and walked against the one record it names, as
/// [`tagged_member`](super::tagged_member) reads a dict; an item the plan
/// cannot say for is the union's own check. The level [`member`] opens for an
/// element is held across the array and the fatal-signal flag read at every
/// element, as [`record_array_matches`] holds them. Here rather than beside the
/// dict's reading in [`check_union`], which every walk inlines: a test of the
/// value's kind there costs every Python record a tagged union reads five
/// instructions on the profile-guided build, and a parsed object reaches a
/// tagged union through a document's array.
#[inline(never)]
fn tagged_array_matches(
    members: &[Schema],
    py: Python<'_>,
    items: &[JsonValue<'_>],
    frame: &mut Frame<'_, '_>,
) -> Option<bool> {
    let ctx = frame.ctx;
    let plan = ctx.index.tagged.get(&(members.as_ptr() as usize))?;
    let _element = ctx.descend()?;
    let mut ok = true;
    for item in items {
        let value = Value::Json(py, item);
        let tagged = match item {
            JsonValue::Object(entries) => plan.parsed_branch(entries),
            _ => None,
        };
        #[cfg(test)]
        if tagged.is_some() {
            super::taken::note(super::taken::Reading::ParsedTag);
        }
        let held = !ctx.state.signals.fatal_seen.get()
            && match tagged {
                Some(Tagged::Branch(position)) => members
                    .get(position)
                    .is_some_and(|record| member(record, &value, frame)),
                Some(Tagged::Nothing) => false,
                None => check_union(members, &value, frame),
            };
        if child_stops(held, &mut ok, frame) {
            return Some(false);
        }
    }
    Some(ok)
}

/// Membership for a parsed array whose every element is a keyed map, read as
/// [`record_list_matches`] reads a list of them, where a level is free under
/// the array, and `None` elsewhere.
///
/// Each element is the record's check, inlined here, with the level the walk
/// opens for an element held across the array and the fatal-signal flag read
/// at every element, as [`member`] reads it. Only the deciding walk reaches it,
/// so nothing is named. It takes the element's schema, and declines any but a
/// record, so that its arguments fit the registers [`json_array_read`] jumps
/// with.
#[inline(never)]
pub(super) fn record_array_matches(
    element: &Schema,
    py: Python<'_>,
    items: &[JsonValue<'_>],
    frame: &mut Frame<'_, '_>,
) -> Option<bool> {
    let Schema::KeyedMap { fields, defaults } = element else {
        return None;
    };
    let ctx = frame.ctx;
    let _element = ctx.descend()?;
    let reading = RecordReading::of(fields, defaults, &frame.ctx);
    let mut ok = true;
    for item in items {
        let held = !ctx.state.signals.fatal_seen.get()
            && check_keyed_map(&reading, &Value::Json(py, item), frame, None);
        if child_stops(held, &mut ok, frame) {
            return Some(false);
        }
    }
    Some(ok)
}

/// Match one element at position `i`: the prefix schema at `i`, or the repeated
/// tail past the prefix. The index segment is pushed only in explain mode, and
/// only for an element [`admitted_quietly`] does not answer: an explaining walk
/// reaches here with the elements no sequence reading takes, and without that
/// question each would be a location pushed and popped and a dispatch around
/// what can be one type test. A list or an array of one element type, walked with
/// nothing to explain, asks [`member`] itself ([`check_seq`]).
///
/// Inlined into the loops that call it. It sits between a loop and
/// [`member`], so leaving it out of line puts a second call frame on every
/// element of every sequence -- eleven instructions of entry and thirteen of
/// call, against the one index lookup and the mode test it exists to do.
#[inline]
fn seq_element(
    prefix: &[Schema],
    tail: Option<&Schema>,
    i: usize,
    item: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> bool {
    let ctx = frame.ctx;
    let Some(schema) = prefix.get(i).or(tail) else {
        // Unreachable: the caller's length check guarantees `i` lands in the
        // prefix, or a repeated tail covers the overflow. Fold to non-member
        // rather than panic across the FFI boundary if that ever breaks.
        return false;
    };
    if !ctx.mode.explains() {
        return member(schema, item, frame);
    }
    if admitted_quietly(schema, item, ctx) {
        return true;
    }
    frame.path.push(PathSegment::Index(i));
    let ok = member(schema, item, frame);
    frame.path.pop();
    ok
}

/// A sequence-length mismatch: terminal, since the positional match is then
/// meaningless. A tailless shape wants an exact length; a tailed one a minimum.
fn seq_length_fail(
    len_code: Code,
    kind_word: &str,
    prefix: &[Schema],
    tail: Option<&Schema>,
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> bool {
    let ctx = frame.ctx;
    if ctx.mode.explains() {
        let expected = if tail.is_some() {
            format!("{kind_word} of length at least {}", prefix.len())
        } else {
            format!("{kind_word} of length {}", prefix.len())
        };
        frame.out.push(Violation {
            code: len_code.as_str(),
            path: frame.path.clone(),
            expected,
            value_summary: summarize_value(value, ctx),
        });
    }
    false
}

/// Membership for a list whose every element is one scalar kind, `schema`.
///
/// A list of one scalar kind -- `list[int]`, `list[str]` -- is the shape whose
/// per-element cost is almost all bookkeeping: the walk's depth guard, its
/// fatal-signal check and its dispatch, around a single type test. None of the
/// three is needed per element here: a scalar cannot recurse, cannot run
/// Python, and is the same schema at every position, so they are paid once for
/// the list. An explaining walk reads it the same way, and walks only the
/// elements that fail: see [`list_explained`].
///
/// Out of line, so the loop's code is its own: held inside [`check_seq`], its
/// register allocation follows every arm beside it, and `scripts/perf_gate.py
/// --binding` reads a change to the tuple arm as a change to `list[int]`. The
/// list pays one call.
///
/// **The kind is read once per list, not once per element.** Each builtin kind
/// has a loop of its own, its type test a constant inside it, so no element
/// pays the dispatch on `kind`. With the dispatch inside one shared loop, the
/// PGO wheel lays that loop out with one instruction more per element than
/// the loop read in place has, and `is_valid` on ten thousand integers takes 6%
/// longer, while the instruction gate, which builds without a profile, reads
/// the same change 24% cheaper. The explaining walk reads its list with a test
/// per kind for the same reason: a match on `kind` at every element is three
/// instructions of `validate`'s per element on 3.14, where the list is read in
/// place.
#[expect(
    clippy::redundant_closure_for_method_calls,
    reason = "the loop takes a test over a `Value` of any lifetime, and the \
              method path names one lifetime; each closure is the method, \
              generic over the lifetime the loop hands it"
)]
#[inline(never)]
fn scalar_list_matches(
    list: &Bound<'_, PyList>,
    kind: Scalar,
    schema: &Schema,
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> bool {
    if frame.ctx.mode.explains() {
        return match kind {
            Scalar::Int => list_explained(list, schema, |item| item.is_int(), value, frame),
            Scalar::Str => list_explained(list, schema, |item| item.is_str(), value, frame),
            Scalar::Float => list_explained(list, schema, |item| item.is_float(), value, frame),
            Scalar::Bool => list_explained(list, schema, |item| item.is_bool(), value, frame),
            Scalar::Bytes => list_explained(list, schema, |item| item.is_bytes(), value, frame),
            Scalar::NoneType => list_explained(list, schema, |item| item.is_none(), value, frame),
            Scalar::Everything | Scalar::Nothing => {
                list_explained(list, schema, |item| scalar_admits(kind, item), value, frame)
            }
        };
    }
    match kind {
        Scalar::Int => scalar_list_loop(list, |item| item.is_int(), value, frame),
        Scalar::Str => scalar_list_loop(list, |item| item.is_str(), value, frame),
        Scalar::Float => scalar_list_loop(list, |item| item.is_float(), value, frame),
        Scalar::Bool => scalar_list_loop(list, |item| item.is_bool(), value, frame),
        Scalar::Bytes => scalar_list_loop(list, |item| item.is_bytes(), value, frame),
        Scalar::NoneType => scalar_list_loop(list, |item| item.is_none(), value, frame),
        Scalar::Everything | Scalar::Nothing => {
            scalar_list_loop(list, |item| scalar_admits(kind, item), value, frame)
        }
    }
}

/// A list read in an explaining walk as its readers read it outside one: each
/// element is the test `admits` makes of it, and one that fails is walked
/// against `schema` at its own location, which records what the walk records of
/// it.
///
/// `validate` explains as it decides, so this is how it reads a `list[int]`
/// that belongs. The general scan asks the same of each element, through a
/// call and a read of the element's schema a position: a thousand integers
/// cost it 89 instructions each, against 22 for `is_valid`. An element that
/// passes records nothing -- a scalar records only a mismatch, and a union of
/// them returns at the first branch that matches -- and no element can raise
/// before the one that fails: a test runs no Python, and only a failing
/// element's summary can, which fails the list before a signal it raises is
/// read. The scan and its count are the general walk's, so a list that moves
/// reports the move as the general walk does.
///
/// **A list is read through the deciding walk's snapshot.** Where a snapshot
/// pays ([`snapshot_pays`]), an exact list is copied to a tuple and its
/// elements read borrowed, as [`scalar_list_loop`] reads them: an element that
/// passes records nothing, so a snapshot every element passes, over a count
/// that did not move, is the whole answer. Read in place, each element is an
/// owned handle, and on 3.12 `validate` takes twice the time `is_valid` takes
/// over a thousand integers, for fewer instructions. A snapshot holding an
/// element its test refuses names where the in-place scan starts: see
/// [`explained_through_snapshot`].
///
/// Out of line, beside the deciding loop rather than inside it: inlined into
/// [`scalar_list_matches`], it would move the PGO wheel's layout of that loop,
/// and `is_valid` on ten thousand integers would take 5% longer.
#[inline(never)]
fn list_explained<'py>(
    list: &Bound<'py, PyList>,
    schema: &Schema,
    admits: impl Fn(&Value<'_, '_>) -> bool,
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> bool {
    let from = match explained_through_snapshot(list, &admits, value, frame) {
        ControlFlow::Break(answer) => return answer,
        ControlFlow::Continue(from) => from,
    };
    let mut ok = true;
    let visit = |at, item: &Bound<'py, PyAny>| {
        if admits(&Value::Py(item)) {
            return ControlFlow::Continue(());
        }
        element_refused(schema, at, item, &mut ok, frame)
    };
    let scan = match from {
        Some((start, items)) => scan_list_from(list, start, items, visit),
        None => scan_list(list, visit),
    };
    match scan {
        Scan::Complete => ok,
        Scan::Stopped => false,
        Scan::Unreadable => mutated(value, frame),
    }
}

/// A list read through a snapshot where one pays, as [`scalar_list_loop`]
/// reads it: the answer where every element passes `admits` -- `true`, or the
/// move reported where the count did not hold -- and `false` where the copy
/// could not be made, a fatal signal recorded; `None` where no snapshot is
/// taken or an element does not pass, which the caller reads in place from the
/// start, as the general walk reads it.
///
/// Read so by the readers whose elements a test alone may not settle: a
/// failing element, or one only the walk can decide, may run Python that moves
/// the list, and the snapshot would answer about the list as it was.
fn admitted_through_snapshot(
    list: &Bound<'_, PyList>,
    admits: &impl Fn(&Value<'_, '_>) -> bool,
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> Option<bool> {
    if !(snapshot_pays(list.len()) && list.is_exact_instance_of::<PyList>()) {
        return None;
    }
    match snapshot_of(list) {
        Ok(snapshot) => {
            if !snapshot
                .iter_borrowed()
                .all(|item| admits(&Value::Py(&item)))
            {
                return None;
            }
            Some(if list.len() == snapshot.len() {
                true
            } else {
                mutated(value, frame)
            })
        }
        Err(err) => {
            record_fatal(err, frame.ctx);
            Some(false)
        }
    }
}

/// Where an explaining walk reads `list` from: `Break` with the answer where a
/// snapshot settles it -- every element passes `admits` and the count held, the
/// move reported where it did not, or `false` where the copy could not be made,
/// a fatal signal recorded -- and otherwise `Continue` with the position the
/// in-place scan starts at and the count it holds the list to, `None` where no
/// snapshot is taken and the scan starts at the start against its own count.
///
/// The snapshot is read by `admits` alone, which runs no Python, so nothing
/// has run between the copy and the first element it refuses: the list in
/// place holds what the copy holds up to there, and the scan starts at that
/// element, against the copy's count. From there on a walk may run Python --
/// a summary, a predicate, an `isinstance` hook -- that writes to the list,
/// and the scan reads each element as the list holds it when it is reached,
/// as the general walk reads it. Read in place from the start, a refused
/// `list[int]` of ten thousand elements failing at its last would cost
/// `validate` 68% more instructions on the 3.12 wheel, a second pass of owned
/// handles over what the snapshot has already read.
fn explained_through_snapshot(
    list: &Bound<'_, PyList>,
    admits: &impl Fn(&Value<'_, '_>) -> bool,
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> ControlFlow<bool, Option<(usize, usize)>> {
    if !(snapshot_pays(list.len()) && list.is_exact_instance_of::<PyList>()) {
        return ControlFlow::Continue(None);
    }
    match snapshot_of(list) {
        Ok(snapshot) => {
            let mut items = snapshot.iter_borrowed();
            if items.all(|item| admits(&Value::Py(&item))) {
                ControlFlow::Break(list.len() == snapshot.len() || mutated(value, frame))
            } else {
                let unread = items.len();
                ControlFlow::Continue(refused_past(snapshot, unread))
            }
        }
        Err(err) => {
            record_fatal(err, frame.ctx);
            ControlFlow::Break(false)
        }
    }
}

/// Where the in-place scan of a list its snapshot refused starts, and the
/// count it holds the list to: past the elements the snapshot passed, the
/// refused one and the `unread` after it left to read, and `None` where the
/// first element is the one refused, which the general scan reads from the
/// start against its own count.
///
/// The snapshot is taken by value and released here, before the scan, so a
/// summary that drops its last other reference releases the element as it
/// would in place. Released where the test's two exits meet instead, it would
/// keep the position the test stopped at alive through the loop: an
/// instruction an element on a list that belongs, 4% more of them for
/// `validate` on ten thousand integers on the 3.12 wheel.
#[inline(never)]
pub(super) fn refused_past(snapshot: Bound<'_, PyTuple>, unread: usize) -> Option<(usize, usize)> {
    let len = snapshot.len();
    drop(snapshot);
    let first = len - unread - 1;
    (first > 0).then_some((first, len))
}

/// [`list_explained`] for a tuple, whose elements are read borrowed and cannot
/// move: `admits` is asked of each position, and one that fails is walked
/// against the schema [`seq_element`] would read there.
#[inline(never)]
fn tuple_explained(
    tuple: &Bound<'_, PyTuple>,
    prefix: &[Schema],
    tail: Option<&Schema>,
    admits: impl Fn(usize, &Value<'_, '_>) -> bool,
    frame: &mut Frame<'_, '_>,
) -> bool {
    let mut ok = true;
    for (at, item) in tuple.iter_borrowed().enumerate() {
        let item = Value::Py(&item);
        if admits(at, &item) {
            continue;
        }
        let held = seq_element(prefix, tail, at, &item, frame);
        if child_stops(held, &mut ok, frame) {
            return false;
        }
    }
    ok
}

/// Walk an element [`list_explained`]'s test refused, fold its answer into
/// `ok`, and say whether the scan stops after it. Out of line and cold, so the
/// scan's loop holds the test and a call: the stop's reading of the walk's
/// mode, inline, laid the loop out around it, an instruction an element on a
/// list that fails at its last.
#[cold]
#[inline(never)]
fn element_refused(
    schema: &Schema,
    at: usize,
    item: &Bound<'_, PyAny>,
    ok: &mut bool,
    frame: &mut Frame<'_, '_>,
) -> ControlFlow<()> {
    *ok &= element_explained(schema, at, &Value::Py(item), frame);
    if !*ok && stop(frame.ctx.mode, frame) {
        ControlFlow::Break(())
    } else {
        ControlFlow::Continue(())
    }
}

/// Walk an element at its own location in an explaining walk: what
/// [`seq_element`] does with an element it cannot answer quietly.
fn element_explained(
    schema: &Schema,
    at: usize,
    item: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> bool {
    frame.path.push(PathSegment::Index(at));
    let ok = member(schema, item, frame);
    frame.path.pop();
    ok
}

/// Membership for a list whose every element is a union of scalars --
/// `list[int | None]` -- where [`homogeneous_scalar_union`] reads it so, and
/// `None` where it does not. An explaining walk reads it through
/// [`list_explained`], and walks `union` at an element that fails.
///
/// [`scalar_list_matches`]'s loop with a test per branch. The question is asked
/// here rather than in [`check_seq`], which pays only the test of the tail's
/// tag: asked there, it moved the register allocation of the whole arm and cost
/// a list nested twenty-five deep four percent.
#[inline(never)]
pub(super) fn scalar_union_list_matches(
    list: &Bound<'_, PyList>,
    prefix: &[Schema],
    union: &Schema,
    members: &[Schema],
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> Option<bool> {
    let ctx = frame.ctx;
    let Some(members) = homogeneous_scalar_union(prefix, members, ctx) else {
        return literal_list_matches(list, prefix, union, members, value, frame);
    };
    if let [Schema::NoneType, kind] = members
        && let Some(answer) = nullable_list_matches(list, union, kind, value, frame)
    {
        return Some(answer);
    }
    let admits = |item: &Value<'_, '_>| scalar_union_admits(members, item);
    if ctx.mode.explains() {
        return Some(list_explained(list, union, admits, value, frame));
    }
    Some(scalar_list_loop(list, admits, value, frame))
}

/// Membership for a list whose every element is one scalar kind or `None` --
/// `list[int | None]`, `list[Optional[str]]` -- read with a loop for that kind,
/// and `None` for a kind it has no loop for.
///
/// [`scalar_list_matches`] for the union a scalar and `None` make: each kind
/// has a loop of its own, both tests constants inside it, where the loop over
/// the union's branches matches each branch's kind at every element, reads the
/// branch's schema again to do it, and asks the kind it has already ruled out
/// of every `None`. Reached behind [`homogeneous_scalar_union`], which holds
/// the two levels the walk would take, as the union's other readings are.
#[inline(never)]
pub(super) fn nullable_list_matches(
    list: &Bound<'_, PyList>,
    union: &Schema,
    kind: &Schema,
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> Option<bool> {
    Some(match kind {
        Schema::Int => nullable_list_read(
            list,
            union,
            |item| item.is_none() || item.is_int(),
            value,
            frame,
        ),
        Schema::Str => nullable_list_read(
            list,
            union,
            |item| item.is_none() || item.is_str(),
            value,
            frame,
        ),
        Schema::Float => nullable_list_read(
            list,
            union,
            |item| item.is_none() || item.is_float(),
            value,
            frame,
        ),
        Schema::Bool => nullable_list_read(
            list,
            union,
            |item| item.is_none() || item.is_bool(),
            value,
            frame,
        ),
        Schema::Bytes => nullable_list_read(
            list,
            union,
            |item| item.is_none() || item.is_bytes(),
            value,
            frame,
        ),
        _ => return None,
    })
}

/// One kind's loop of [`nullable_list_matches`], in the walk's mode: the
/// deciding loop, or the explaining reader, which walks `union` at an element
/// `admits` refuses. One test for both, so the two modes cannot read a kind
/// differently.
#[inline]
fn nullable_list_read(
    list: &Bound<'_, PyList>,
    union: &Schema,
    admits: impl Fn(&Value<'_, '_>) -> bool,
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> bool {
    if frame.ctx.mode.explains() {
        list_explained(list, union, admits, value, frame)
    } else {
        scalar_list_loop(list, admits, value, frame)
    }
}

/// Membership for a list whose element is a keyed map, a union, a meet, a
/// class, a refinement or a tuple, read by the reader for its kind, and `None`
/// where that reader declines.
///
/// One call for every kind, behind the one test of the tail's tag [`check_seq`]
/// makes: a second test there moved the PGO wheel's layout of the general
/// scan beside it.
///
/// **Not marked cold, though it is called once per list.** Without a profile,
/// the compiler tests first the tags a case covers most of, and it reads a
/// union and a meet side by side as a range of two, which it tests before a
/// nested list's tag: four instructions more for every list holding lists,
/// 1.86% of `--binding-deep`. Marked cold, the plain build tests the nested
/// list's tag first, and the PGO wheel the release ships lays the list arm out
/// worse: a list of lists costs it 4.4% more instructions, and lists of refined
/// values 1.6% to 3.5%. The wheel is what a caller runs, so the plain build
/// pays the 1.86%.
#[inline(never)]
pub(super) fn element_list_matches(
    list: &Bound<'_, PyList>,
    prefix: &[Schema],
    element: &Schema,
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> Option<bool> {
    match element {
        Schema::KeyedMap { fields, defaults } => {
            record_list_matches(list, prefix, fields, defaults, value, frame)
        }
        // A union or a meet the reader of its own declines is a leaf where the
        // index holds one, asked behind a test of the index's word: asked
        // after every such reader, the leaf took the readers' tail calls for
        // calls of their own, a dozen instructions a list of `int | None`.
        Schema::Union(_) | Schema::Intersection(_) if frame.ctx.index.has_readings() => {
            read_or_leaf(list, prefix, element, value, frame)
        }
        Schema::Union(members) => {
            scalar_union_list_matches(list, prefix, element, members, value, frame)
        }
        Schema::Intersection(members) => match &members[..] {
            [Schema::Instance(index), Schema::AttrRecord { fields }] => {
                class_record_list_matches(list, prefix, element, *index, fields, value, frame)
            }
            _ => meet_list_read(list, prefix, element, members, value, frame),
        },
        Schema::Complement(_) if frame.ctx.index.has_readings() => {
            leaf_list_read(list, prefix, element, value, frame)
        }
        // A list of a tree's reference -- `list[J]` -- where the index holds
        // a reading. Asked without the test of its word, a list of a reference
        // in a validator holding none paid the reader's call, which the memo's
        // shape of the instruction gate read 3.5% dearer.
        Schema::Ref(id) if frame.ctx.index.has_readings() => {
            tree_list_read(*id, element, prefix, list, value, frame)
        }
        Schema::Instance(index) => {
            instance_list_matches(list, prefix, element, *index, value, frame)
        }
        Schema::Refine { base, constraints } => {
            refined_list_matches(list, prefix, base, constraints, value, frame)
        }
        Schema::Seq {
            container: SeqKind::Tuple,
            shape,
        } => tuple_list_matches(list, prefix, element, shape, value, frame),
        _ => None,
    }
}

/// [`element_list_matches`] for a union or a meet, where the index holds a
/// reading: the reader of a union of scalars or of a named tuple, and the
/// element read as a leaf, or a union of records by its tag, where that one
/// declines ([`leaf_list_read`]).
#[inline(never)]
fn read_or_leaf(
    list: &Bound<'_, PyList>,
    prefix: &[Schema],
    element: &Schema,
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> Option<bool> {
    let read = match element {
        Schema::Union(members) => {
            scalar_union_list_matches(list, prefix, element, members, value, frame)
        }
        Schema::Intersection(members) => match &members[..] {
            [Schema::Instance(index), Schema::AttrRecord { fields }] => {
                return class_record_list_matches(
                    list, prefix, element, *index, fields, value, frame,
                );
            }
            _ => meet_list_read(list, prefix, element, members, value, frame),
        },
        _ => None,
    };
    read.or_else(|| leaf_list_read(list, prefix, element, value, frame))
}

/// A list of a meet that is no class and its attributes: of one scalar kind and its
/// bounds ([`bounded_meet_list`]), whatever else the index holds, or a named tuple's. A
/// `list[...]` of the meet alone may hold no reading beside it.
fn meet_list_read(
    list: &Bound<'_, PyList>,
    prefix: &[Schema],
    element: &Schema,
    members: &[Schema],
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> Option<bool> {
    match kind_of_a_meet(members) {
        Some(kind) => bounded_meet_list(list, prefix, element, (kind, members), value, frame),
        None => named_tuple_list_matches(list, prefix, element, members, value, frame),
    }
}

/// A list of a meet of one scalar kind and its bounds ([`kind_of_a_meet`]), each element
/// that is a machine word, an exact `float` or an exact `str` read against the one range the
/// bounds admit -- the set JSON Schema means by `minLength` beside `maxLength` -- or `None`
/// behind a prefix, where a bound has no such reading, or where the three levels below the
/// list's to the kind's type test -- the meet's, the refinement's and the base's -- are not
/// free.
///
/// The general loop walks each element through the meet and each refinement, asking each
/// bound its comparison. Here the range answers what the bounds answer, runs no Python and
/// records nothing, as it does for one refinement ([`refined_list_matches`]), and any other
/// element is walked whole from the list's level, where the loop walks it. So is a refused
/// one in a walk that explains, at its index, which records why. `validate` explains as it
/// decides, so this is how it reads such a list that belongs.
#[inline(never)]
fn bounded_meet_list(
    list: &Bound<'_, PyList>,
    prefix: &[Schema],
    element: &Schema,
    (kind, members): (&Schema, &[Schema]),
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> Option<bool> {
    let ctx = frame.ctx;
    if !prefix.is_empty() || ctx.state.depth.get() + 3 > MAX_WALK_DEPTH {
        return None;
    }
    Some(match Bounded::of(kind, members, ctx, value.py())? {
        Bounded::Words(words) => {
            bounded_meet_scan(list, element, move |item| words.admits(item), value, frame)
        }
        Bounded::Floats(range) => {
            bounded_meet_scan(list, element, move |item| range.admits(item), value, frame)
        }
        Bounded::Texts(texts @ Texts { program: None, .. }) => {
            let admits = move |item: &Bound<'_, PyAny>| texts.has_its_length(item);
            bounded_meet_scan(list, element, admits, value, frame)
        }
        Bounded::Texts(texts) => {
            bounded_meet_scan(list, element, move |item| texts.admits(item), value, frame)
        }
    })
}

/// The scan of [`bounded_meet_list`]: `admits` asked of each element, and one it says
/// nothing of walked. A walk that explains reads the list as [`list_explained`] does, by the
/// elements `admits` says are in the meet, and walks a refused one at its index.
#[inline]
fn bounded_meet_scan(
    list: &Bound<'_, PyList>,
    element: &Schema,
    admits: impl Fn(&Bound<'_, PyAny>) -> Option<bool>,
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> bool {
    if frame.ctx.mode.explains() {
        let held =
            |item: &Value<'_, '_>| matches!(item, Value::Py(item) if admits(item) == Some(true));
        return list_explained(list, element, held, value, frame);
    }
    let mut ok = true;
    let scan = scan_list(list, |_, item| {
        let held = admits(item).unwrap_or_else(|| member(element, &Value::Py(item), frame));
        if child_stops(held, &mut ok, frame) {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    });
    match scan {
        Scan::Complete => ok,
        Scan::Stopped => false,
        Scan::Unreadable => mutated(value, frame),
    }
}

/// A list whose element is a union, a meet or a complement of leaves
/// ([`LeafPlan`]), each element asked by its
/// exact type and its number, or `None` where the index holds no plan for the
/// element, or the levels to its deepest type test are not free.
///
/// The general loop walks each element through the meet, the union and the
/// complement the leaf is made of, a frame each and a settling walk for the
/// complement, around tests the element's type answers. Here an element the
/// plan admits is admitted, as the walk admits it and records nothing of it,
/// one it refuses is refused where the walk explains nothing, and every other
/// -- a subclass, another type, an `int` past a word the plan reads, a refusal
/// a walk that explains reports -- is walked at its position, in the walk's
/// own mode. A test runs no Python, so the elements before a walked one are
/// read as the walk reads them.
///
/// Asked where the index holds a reading, behind a test of its word: a list of
/// a union that is no leaf -- `int | list[T] | list[T | str]` reads one at
/// every level -- reached a call at each walk that found no plan, which the
/// memo's shape of the instruction gate read 2.4% dearer.
#[inline(never)]
pub(super) fn leaf_list_read(
    list: &Bound<'_, PyList>,
    prefix: &[Schema],
    element: &Schema,
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> Option<bool> {
    #[cfg(test)]
    super::taken::note(super::taken::Reading::LeafList);
    let ctx = frame.ctx;
    let plan = match ctx.index.list_plan(element)? {
        ListPlan::Leaf(plan) => plan,
        // Tested here, the explaining walk declines it before a call.
        ListPlan::Tagged => {
            let Schema::Union(members) = element else {
                return None;
            };
            if ctx.mode != WalkMode::Fast {
                return None;
            }
            return tagged_list_matches(list, prefix, element, members, value, frame);
        }
    };
    // An element's walk opens its level below the list's, and the plan's
    // levels below that: free, the walk can stop on no element the plan
    // decides.
    if !prefix.is_empty() || ctx.state.depth.get() + plan.levels > MAX_WALK_DEPTH {
        return None;
    }
    if plan.trees {
        return tree_leaf_list_read(list, element, plan, value, frame);
    }
    Some(leaves_listed(
        list,
        element,
        plan,
        value,
        frame,
        leaf_admits,
    ))
}

/// [`leaf_list_read`] for a plan holding a reference to a tree, read where
/// the trail and the memo let it be ([`leaf_reads_here`]). A loop of its own:
/// the test of a list or a dict the tree reads on, inlined into the loop over
/// a plan of scalars, laid that loop out 4% dearer in cycles on the profiled
/// `CPython` 3.15 wheel at the same instructions.
#[inline(never)]
fn tree_leaf_list_read(
    list: &Bound<'_, PyList>,
    element: &Schema,
    plan: &LeafPlan,
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> Option<bool> {
    if !leaf_reads_here(plan, frame.ctx) {
        return None;
    }
    Some(leaves_listed(
        list,
        element,
        plan,
        value,
        frame,
        tree_leaf_admits,
    ))
}

/// The loop of [`leaf_list_read`] over `list`, each element asked of `admits`.
#[expect(
    clippy::inline_always,
    reason = "measured: each reader of a list of leaves lays out its own loop, \
              and the one over a plan of scalars is the instruction gate's"
)]
#[inline(always)]
fn leaves_listed(
    list: &Bound<'_, PyList>,
    element: &Schema,
    plan: &LeafPlan,
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
    admits: impl Fn(&LeafPlan, &Bound<'_, PyAny>, Exact) -> Option<bool>,
) -> bool {
    let ctx = frame.ctx;
    let explains = ctx.mode.explains();
    let mut ok = true;
    // The element's walk is spelled here rather than through `seq_element`,
    // whose one call site keeps it inlined into the general loop: a second
    // here laid out every walk of a nested list three instructions a level
    // dearer on the profiled wheel.
    let scan = scan_list(list, |at, item| {
        let held = match exact_of(item).and_then(|exact| admits(plan, item, exact)) {
            Some(true) => true,
            Some(false) if !explains => false,
            _ if explains => {
                frame.path.push(PathSegment::Index(at));
                let admitted = member(element, &Value::Py(item), frame);
                frame.path.pop();
                admitted
            }
            _ => member(element, &Value::Py(item), frame),
        };
        if child_stops(held, &mut ok, frame) {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    });
    match scan {
        Scan::Complete => ok,
        Scan::Stopped => false,
        Scan::Unreadable => mutated(value, frame),
    }
}

/// Membership for a list whose every element is a union of records one key tags
/// ([`TaggedPlan`](crate::check::index::TaggedPlan)) -- `list[Cat | Dog]` of
/// `TypedDict`s each pinning `kind` to constants of its own -- where the union's
/// level is free under the list, and `None` elsewhere. Reached from
/// [`leaf_list_read`] in the deciding walk alone.
///
/// Each element is read off its tag and walked against the one record the tag
/// names, at the level [`member`] opens for the union, where the general loop
/// walked each element to the union, which looked its plan up again. A tag
/// naming no record refuses, as the union's walk refuses it; an element the
/// plan cannot say for -- no exact dict, a lookup that raised -- is walked to
/// the union, which reads it by its scan. A record past the bound is refused
/// by its own walk, as the scan refuses it. The explaining walk reads the
/// union by a deciding pass of the named record, which it keeps for the
/// report ([`named_record_decided`](super::named_record_decided)): read here,
/// a record that refuses would be decided a second time, and a predicate it
/// reads would run a third.
///
/// The fatal-signal flag is read at every element, as [`member`] reads it at
/// the union this walks past: a signal an earlier element's walk recorded
/// refuses every element after it.
#[inline(never)]
pub(super) fn tagged_list_matches(
    list: &Bound<'_, PyList>,
    prefix: &[Schema],
    element: &Schema,
    members: &[Schema],
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> Option<bool> {
    let ctx = frame.ctx;
    if !prefix.is_empty() || !ctx.room_to_descend() {
        return None;
    }
    let plan = ctx.index.tagged.get(&(members.as_ptr() as usize))?;
    let mut ok = true;
    let scan = scan_list(list, |_, item| {
        let item = Value::Py(item);
        let held = !ctx.state.signals.fatal_seen.get() && {
            let tagged = tagged_branch(plan, &item, ctx);
            #[cfg(test)]
            if tagged.is_some() {
                super::taken::note(super::taken::Reading::ListTag);
            }
            match tagged {
                Some(Tagged::Branch(position)) => {
                    let _union = ctx.descend();
                    members
                        .get(position)
                        .is_some_and(|record| member(record, &item, frame))
                }
                Some(Tagged::Nothing) => false,
                None => member(element, &item, frame),
            }
        };
        if child_stops(held, &mut ok, frame) {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    });
    Some(match scan {
        Scan::Complete => ok,
        Scan::Stopped => false,
        Scan::Unreadable => mutated(value, frame),
    })
}

/// Membership for a list whose every element is an instance of one class --
/// `list[datetime.date]`, a list of one enumeration -- where a level is free
/// under the list, and `None` elsewhere.
///
/// An element whose type is the class is an instance of it, read off the type
/// pointer as [`check_instance`](super::check_instance) reads it; any other is
/// walked, which asks `isinstance` and may run the class's
/// `__instancecheck__`. The general loop paid a call and a dispatch around the
/// pointer test, 130 instructions an element. A list is read in place unless a
/// snapshot whose every element is exactly the class settles it.
pub(super) fn instance_list_matches(
    list: &Bound<'_, PyList>,
    prefix: &[Schema],
    element: &Schema,
    index: ClassIx,
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> Option<bool> {
    let ctx = frame.ctx;
    if !prefix.is_empty() || !ctx.room_to_descend() {
        return None;
    }
    let class = class_at(ctx, index, value.py())?;
    let exact = |item: &Value<'_, '_>| matches!(item, Value::Py(obj) if is_exactly_a(obj, class));
    Some(tested_list(list, element, exact, value, frame))
}

/// Membership for a list whose every element is a union of classes and scalar kinds --
/// `list[date | None]`, `list[UUID | str]` -- and `None` for any other union.
///
/// [`instance_list_matches`] for a union: an element one of its classes made, or of one of
/// its kinds, is told by its type ([`Settled`]), where the general loop paid the union's
/// walk around the class's, ten times what the class alone costs.
#[inline(never)]
fn class_union_list_matches(
    list: &Bound<'_, PyList>,
    union: &Schema,
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> Option<bool> {
    Some(match Settled::of(union, frame.ctx, value.py())? {
        // `T | None` takes a loop of its own, which tells that it is the test once.
        Settled::ClassOrNone(class) => {
            tested_list(list, union, |item| made_or_none(item, class), value, frame)
        }
        settled => tested_list(list, union, |item| settled.admits(item), value, frame),
    })
}

/// A list whose elements `admits` tells with no walk, in the walk's mode: one it does not
/// admit is walked, which may run Python, so the list is read in place unless a snapshot
/// whose every element passes settles it.
#[inline]
fn tested_list(
    list: &Bound<'_, PyList>,
    element: &Schema,
    admits: impl Fn(&Value<'_, '_>) -> bool,
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> bool {
    if frame.ctx.mode.explains() {
        return list_explained(list, element, admits, value, frame);
    }
    if let Some(answer) = admitted_through_snapshot(list, &admits, value, frame) {
        return answer;
    }
    let mut ok = true;
    let scan = scan_list(list, |_, item| {
        let item = Value::Py(item);
        let held = admits(&item) || member(element, &item, frame);
        if child_stops(held, &mut ok, frame) {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    });
    match scan {
        Scan::Complete => ok,
        Scan::Stopped => false,
        Scan::Unreadable => mutated(value, frame),
    }
}

/// Membership for a list whose every element is a refinement --
/// `list[Annotated[int, Ge(0)]]`, `list[Annotated[str, MinLen(1)]]` -- where a
/// level is free under the list, and `None` elsewhere.
///
/// Each element is the refinement's own check, called directly, and the level
/// the walk opens for an element is opened once and held for the list: what
/// the walk spent around the check -- a call into [`member`], its depth guard
/// and its dispatch on the element's tag -- is spent once. The check makes the
/// rest of what [`member`] makes: a fatal signal recorded at one element fails
/// the next at its base, which [`member`] refuses at once. No test settles an
/// element apart from that check, as a type test settles one for the other
/// readers: a constraint may run Python, through an order bound whose operand
/// is a class of its own or through a predicate, so each element is checked
/// once, in the walk's own mode, and an explaining walk names it at its index
/// as the walk does. Where every constraint has a reading that runs no Python,
/// an explaining walk asks that reading first ([`refined_list_explained`]).
#[inline(never)]
fn refined_list_matches(
    list: &Bound<'_, PyList>,
    prefix: &[Schema],
    base: &Schema,
    constraints: &[Constraint],
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> Option<bool> {
    let ctx = frame.ctx;
    if !prefix.is_empty() {
        return None;
    }
    let _element = ctx.descend()?;
    let explains = ctx.mode.explains();
    if ctx.room_to_descend() {
        let read = if explains {
            refined_list_explained(list, base, constraints, value, frame)
        } else {
            refined_scalar_list(list, base, constraints, value, frame)
        };
        if let Some(answer) = read {
            return Some(answer);
        }
    }
    let mut ok = true;
    let scan = scan_list(list, |at, item| {
        if explains {
            frame.path.push(PathSegment::Index(at));
        }
        let held = check_refine(base, constraints, &Value::Py(item), frame);
        if explains {
            frame.path.pop();
        }
        if child_stops(held, &mut ok, frame) {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    });
    Some(match scan {
        Scan::Complete => ok,
        Scan::Stopped => false,
        Scan::Unreadable => mutated(value, frame),
    })
}

/// [`refined_list_matches`] in a deciding walk over a base of one scalar kind
/// -- `list[Annotated[int, Ge(0)]]`, `list[Annotated[str, MinLen(1)]]` -- with a
/// level free below the element, and `None` for any other base.
///
/// The kind is read once for the list, and each kind has a loop of its own with
/// its type test a constant, as [`scalar_list_matches`] has: an element's check
/// reads the base's tags and its kind again at every element, around the one
/// test that answers. A list of strings under a pattern reads 7.4% fewer
/// instructions on the profiled 3.15 wheel. Integers under order bounds a machine
/// word holds take a reading of their own ([`machine_range_list`]).
#[expect(
    clippy::redundant_closure_for_method_calls,
    reason = "the loop takes a test over a `Value` of any lifetime, and the \
              method path names one lifetime; each closure is the method, \
              generic over the lifetime the loop hands it"
)]
pub(super) fn refined_scalar_list(
    list: &Bound<'_, PyList>,
    base: &Schema,
    constraints: &[Constraint],
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> Option<bool> {
    Some(match base {
        Schema::Int => match machine_range(constraints, frame.ctx, value.py()) {
            Some(range) => machine_range_list(list, range, base, constraints, value, frame),
            None => refined_list_loop(list, |v| v.is_int(), base, constraints, value, frame),
        },
        Schema::Float => match float_range(constraints, frame.ctx) {
            Some(range) => float_range_list(list, range, base, constraints, value, frame),
            None => refined_list_loop(list, |v| v.is_float(), base, constraints, value, frame),
        },
        Schema::Str => refined_str_list(list, base, constraints, value, frame),
        _ => return None,
    })
}

/// The loop [`refined_scalar_list`] reads a list with, asking `admits` of each
/// element.
///
/// An element the test admits is a member of the base as [`check_refine`] reads
/// it, and its constraints are what is left to ask. Any other element is that
/// check's, which refuses it and records why. A deciding walk stops at the first
/// refusal, and a stop answers the walk's own way inside the check, so nothing
/// here reads the mode. No fatal signal is recorded at an element's start: the
/// walk reached this list with none, and the element that records one is refused,
/// which ends the scan. The level the base's walk would take is free across the
/// list, which no element's check moves.
#[inline]
fn refined_list_loop(
    list: &Bound<'_, PyList>,
    admits: impl Fn(&Value<'_, '_>) -> bool,
    base: &Schema,
    constraints: &[Constraint],
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> bool {
    let mut ok = true;
    let scan = scan_list(list, |_, item| {
        let element = Value::Py(item);
        ok &= if admits(&element) {
            constraints_hold(constraints, item, frame)
        } else {
            check_refine(base, constraints, &element, frame)
        };
        if ok {
            ControlFlow::Continue(())
        } else {
            ControlFlow::Break(())
        }
    });
    match scan {
        Scan::Complete => ok,
        Scan::Stopped => false,
        Scan::Unreadable => mutated(value, frame),
    }
}

/// [`refined_scalar_list`] over strings: one range where every constraint is a
/// length bound, one compiled pattern where one pattern stands among them, and
/// each element's constraints elsewhere. A call of its own, so the readers of
/// the other kinds keep their layout: inlined beside them, the range takes the
/// floats' loop to 2.4% more instructions on the build without a profile
/// (`scripts/perf_gate.py --binding-refined-float`).
#[inline(never)]
fn refined_str_list(
    list: &Bound<'_, PyList>,
    base: &Schema,
    constraints: &[Constraint],
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> bool {
    if let Some(range) = length_range(constraints) {
        return length_range_list(list, range, base, constraints, value, frame);
    }
    if let Some((program, range)) = pattern_range(constraints, &frame.ctx) {
        return pattern_list(list, program, range, base, constraints, value, frame);
    }
    #[expect(
        clippy::redundant_closure_for_method_calls,
        reason = "the method's path takes one lifetime, where the loop asks a test for every one"
    )]
    refined_list_loop(list, |v| v.is_str(), base, constraints, value, frame)
}

/// [`refined_list_loop`] over strings under one pattern and length bounds.
///
/// An exact `str` is in the set exactly when its text matches the pattern, read
/// from the index once for the list where each element's check finds it by the
/// pattern's address, and its length lies in the range, read only where a bound
/// stands. A string holding a lone surrogate, which has no text to match, a
/// subclass and a value of another type are [`check_refine`]'s.
#[inline(never)]
fn pattern_list(
    list: &Bound<'_, PyList>,
    program: &Regex,
    (least, most): (usize, usize),
    base: &Schema,
    constraints: &[Constraint],
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> bool {
    let bounded = (least, most) != (0, usize::MAX);
    let mut ok = true;
    let scan = scan_list(list, |_, item| {
        ok &= match exact_text(item) {
            Some(text) => {
                (!bounded || exact_text_length(item).is_some_and(|len| least <= len && len <= most))
                    && program.is_match(text)
            }
            None => check_refine(base, constraints, &Value::Py(item), frame),
        };
        if ok {
            ControlFlow::Continue(())
        } else {
            ControlFlow::Break(())
        }
    });
    match scan {
        Scan::Complete => ok,
        Scan::Stopped => false,
        Scan::Unreadable => mutated(value, frame),
    }
}

/// [`refined_list_loop`] over strings under length bounds alone.
///
/// An exact `str` is in the set exactly when its length lies in the range, read
/// once for the list, where the general check reads the length once a bound
/// through the walk's reading of a container's length. Any other element is
/// [`check_refine`]'s.
#[inline(never)]
fn length_range_list(
    list: &Bound<'_, PyList>,
    (least, most): (usize, usize),
    base: &Schema,
    constraints: &[Constraint],
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> bool {
    let mut ok = true;
    let scan = scan_list(list, |_, item| {
        ok &= match exact_text_length(item) {
            Some(length) => least <= length && length <= most,
            None => check_refine(base, constraints, &Value::Py(item), frame),
        };
        if ok {
            ControlFlow::Continue(())
        } else {
            ControlFlow::Break(())
        }
    });
    match scan {
        Scan::Complete => ok,
        Scan::Stopped => false,
        Scan::Unreadable => mutated(value, frame),
    }
}

/// [`refined_list_loop`] over integers under bounds a machine word holds.
///
/// An `int` that fits a word is in the set exactly when it lies in the range,
/// read without a call into the interpreter, where a comparison takes 121
/// instructions on `CPython` 3.15: a thousand integers under one bound read 74%
/// fewer instructions on the profiled wheel. Any other element is
/// [`check_refine`]'s: an `int` past the word, compared as the number it holds,
/// and a value of another kind, refused at its base. A value past the word
/// raises where it is read, so the first ends the reading for the list, and a
/// list of them pays one raise. No element runs Python, so no fatal signal is
/// recorded while the list is read.
#[inline(never)]
fn machine_range_list(
    list: &Bound<'_, PyList>,
    (least, most): (i64, i64),
    base: &Schema,
    constraints: &[Constraint],
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> bool {
    let mut in_words = true;
    let mut ok = true;
    let scan = scan_list(list, |_, item| {
        let word = if in_words {
            machine_word(item).unwrap_or_else(|()| {
                in_words = false;
                None
            })
        } else {
            None
        };
        ok &= match word {
            Some(word) => least <= word && word <= most,
            None => check_refine(base, constraints, &Value::Py(item), frame),
        };
        if ok {
            ControlFlow::Continue(())
        } else {
            ControlFlow::Break(())
        }
    });
    match scan {
        Scan::Complete => ok,
        Scan::Stopped => false,
        Scan::Unreadable => mutated(value, frame),
    }
}

/// [`refined_list_loop`] over floats under bounds the index holds as floats.
///
/// An exact `float` is in the set exactly when it lies in the range
/// ([`float_range`]), read off the object where the constraints' loop
/// dispatched on each bound and read its operand from the index again at every
/// element. Any other element is [`check_refine`]'s. A float runs no Python and
/// records no signal, so the range answers with none recorded.
#[inline(never)]
fn float_range_list(
    list: &Bound<'_, PyList>,
    range: FloatRange,
    base: &Schema,
    constraints: &[Constraint],
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> bool {
    let mut ok = true;
    let scan = scan_list(list, |_, item| {
        ok &= match item.cast_exact::<PyFloat>() {
            Ok(float) => range.holds(float.value()),
            Err(_) => float_range_apart(item, range, base, constraints, frame),
        };
        if ok {
            ControlFlow::Continue(())
        } else {
            ControlFlow::Break(())
        }
    });
    match scan {
        Scan::Complete => ok,
        Scan::Stopped => false,
        Scan::Unreadable => mutated(value, frame),
    }
}

/// [`float_range_list`]'s answer for an element of any other type: the float a
/// subclass's instance holds, lying in the range, and the element's own check
/// for the rest. Out of line, so the loop holds one comparison of the range.
#[inline(never)]
fn float_range_apart(
    item: &Bound<'_, PyAny>,
    range: FloatRange,
    base: &Schema,
    constraints: &[Constraint],
    frame: &mut Frame<'_, '_>,
) -> bool {
    match item.cast::<PyFloat>() {
        Ok(float) => range.holds(float.value()),
        Err(_) => check_refine(base, constraints, &Value::Py(item), frame),
    }
}

/// [`refined_list_matches`] in an explaining walk, where every constraint has
/// a reading that runs no Python -- the readings [`refined_scalar_list`] takes
/// for integers in a machine word, floats under float bounds, and strings under
/// length bounds and one pattern -- and `None` for any other refinement.
///
/// `validate` explains as it decides, so this is how it reads a refined list
/// that belongs. An element the reading admits is one [`check_refine`] admits,
/// running no Python and recording nothing, so it is read no further, as
/// [`list_explained`] reads an element its test admits. Any other element is
/// walked by that check at its own index, which records why it is refused, and
/// asks the comparisons where the reading did not settle it. The scan is the
/// general loop's, so a list that moves reports the move as that loop does. A
/// fatal signal a walked element records fails the list there, and every later
/// element the check would refuse at its base without a record: one the reading
/// admits adds nothing to that answer.
#[inline(never)]
pub(super) fn refined_list_explained(
    list: &Bound<'_, PyList>,
    base: &Schema,
    constraints: &[Constraint],
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> Option<bool> {
    Some(match base {
        Schema::Int => {
            let (least, most) = machine_range(constraints, frame.ctx, value.py())?;
            let mut in_words = true;
            let admits = |item: &Bound<'_, PyAny>| {
                in_words
                    && if let Ok(word) = machine_word(item) {
                        word.is_some_and(|word| least <= word && word <= most)
                    } else {
                        in_words = false;
                        false
                    }
            };
            refined_explained_scan(list, admits, base, constraints, value, frame)
        }
        Schema::Float => {
            let range = float_range(constraints, frame.ctx)?;
            let admits = |item: &Bound<'_, PyAny>| {
                item.cast_exact::<PyFloat>()
                    .is_ok_and(|float| range.holds(float.value()))
            };
            refined_explained_scan(list, admits, base, constraints, value, frame)
        }
        Schema::Str => {
            if let Some((least, most)) = length_range(constraints) {
                let admits = |item: &Bound<'_, PyAny>| {
                    exact_text_length(item).is_some_and(|len| least <= len && len <= most)
                };
                return Some(refined_explained_scan(
                    list,
                    admits,
                    base,
                    constraints,
                    value,
                    frame,
                ));
            }
            let (program, (least, most)) = pattern_range(constraints, &frame.ctx)?;
            let bounded = (least, most) != (0, usize::MAX);
            let admits = |item: &Bound<'_, PyAny>| {
                exact_text(item).is_some_and(|text| {
                    (!bounded
                        || exact_text_length(item).is_some_and(|len| least <= len && len <= most))
                        && program.is_match(text)
                })
            };
            refined_explained_scan(list, admits, base, constraints, value, frame)
        }
        _ => return None,
    })
}

/// The scan of [`refined_list_explained`]: `admits` asked of each element, and
/// one it does not admit walked at its index ([`refined_element_refused`]).
#[inline]
fn refined_explained_scan(
    list: &Bound<'_, PyList>,
    mut admits: impl FnMut(&Bound<'_, PyAny>) -> bool,
    base: &Schema,
    constraints: &[Constraint],
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> bool {
    let mut ok = true;
    let scan = scan_list(list, |at, item| {
        if admits(item) {
            return ControlFlow::Continue(());
        }
        refined_element_refused(base, constraints, at, item, &mut ok, frame)
    });
    match scan {
        Scan::Complete => ok,
        Scan::Stopped => false,
        Scan::Unreadable => mutated(value, frame),
    }
}

/// Walk an element [`refined_list_explained`]'s reading did not admit by its
/// refinement's check at its index, fold its answer into `ok`, and say whether
/// the scan stops after it: what the general loop of [`refined_list_matches`]
/// does with every element. Out of line and cold, as [`element_refused`] is, so
/// the scan's loop holds the reading and a call.
#[cold]
#[inline(never)]
fn refined_element_refused(
    base: &Schema,
    constraints: &[Constraint],
    at: usize,
    item: &Bound<'_, PyAny>,
    ok: &mut bool,
    frame: &mut Frame<'_, '_>,
) -> ControlFlow<()> {
    frame.path.push(PathSegment::Index(at));
    let held = check_refine(base, constraints, &Value::Py(item), frame);
    frame.path.pop();
    if child_stops(held, ok, frame) {
        ControlFlow::Break(())
    } else {
        ControlFlow::Continue(())
    }
}

/// Membership for a list whose every element is a keyed map -- a list of
/// `TypedDict`s, the shape a document's records come in -- where a level is
/// free under the list, and `None` elsewhere.
///
/// Each element is the keyed map's own check ([`check_keyed_map`]), inlined
/// here, and the level the walk opens for an element is opened once and held
/// for the list, as a list of refinements is read
/// ([`refined_list_matches`]): what [`member`] spends around the check, its
/// depth guard and its dispatch on the element's tag, is spent once. The
/// fatal-signal flag is read at every element, as [`member`] reads it, since a
/// record that declares no field reads nothing that would refuse on it. What the
/// node says of every element -- its plan, what its clauses admit -- is read once
/// ([`RecordReading`]). An explaining walk names an element at its index, as
/// the walk does, where the record's deciding pass refuses it: that pass writes
/// and reads no location, so the index is put on the location for the
/// explaining pass alone ([`check_keyed_map`]).
#[inline(never)]
fn record_list_matches(
    list: &Bound<'_, PyList>,
    prefix: &[Schema],
    fields: &[Field],
    defaults: &[MapClause],
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> Option<bool> {
    let ctx = frame.ctx;
    if !prefix.is_empty() {
        return None;
    }
    let _element = ctx.descend()?;
    let reading = RecordReading::of(fields, defaults, &frame.ctx);
    let mut ok = true;
    let scan = scan_list(list, |at, item| {
        let held = !ctx.state.signals.fatal_seen.get()
            && check_keyed_map(&reading, &Value::Py(item), frame, Some(at));
        if child_stops(held, &mut ok, frame) {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    });
    Some(match scan {
        Scan::Complete => ok,
        Scan::Stopped => false,
        Scan::Unreadable => mutated(value, frame),
    })
}

/// Membership for a list whose every element is a tuple of scalar positions --
/// `list[tuple[int, str]]` -- where the two levels below the list are free, and
/// `None` elsewhere.
///
/// An exact tuple of the arity whose every position passes its kind's test is
/// a member, as [`scalar_positions_tuple_matches`] reads it; any other element
/// is walked, which reads a tuple subclass through its storage and reports
/// what does not fit. The general loop pays a call into `member` and the
/// tuple's arm of [`check_seq`] around the same tests, and the positions reader
/// reads each position's schema again for every tuple: 285 instructions an
/// element on 3.14, against 110 here. A list is read in place unless a snapshot
/// every element of which fits settles it, as [`instance_list_matches`] reads
/// its own, whose body this one repeats rather than shares: drawn into one
/// generic reader, the class list's elements cost the PGO wheel two
/// instructions more each, 8% of a thousand `date`s. Out of line for the same
/// reason: inlined into [`element_list_matches`] beside the class reader, it
/// would cost that reader one instruction an element.
#[inline(never)]
pub(super) fn tuple_list_matches(
    list: &Bound<'_, PyList>,
    prefix: &[Schema],
    element: &Schema,
    shape: &SeqShape,
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> Option<bool> {
    let ctx = frame.ctx;
    let positions = scalar_tuple_positions(prefix, shape, ctx)?;
    Some(match pair_kinds(positions) {
        Some(kinds) => tuples_listed(list, element, value, frame, |item| {
            matches!(item, Value::Py(obj) if obj.cast_exact::<PyTuple>()
                .is_ok_and(|tuple| pair_holds(tuple, kinds)))
        }),
        None => tuples_listed(list, element, value, frame, |item| {
            matches!(item, Value::Py(obj) if obj.cast_exact::<PyTuple>()
                .is_ok_and(|tuple| positions_hold(tuple, positions)))
        }),
    })
}

/// The loop of a reader of a list of tuples of scalar positions, each element
/// asked of `fits` and walked where it does not fit: explained through
/// [`list_explained`], settled by a snapshot every element of which fits, or
/// read in place.
///
/// Inlined, each reader lays out a loop of its own for a pair, whose kinds are
/// read once for the list ([`pair_holds`]), and one for any other arity
/// ([`positions_hold`]): with both tests in one loop, chosen at each element,
/// the general one's registers were saved around the pair's, and a list of
/// `tuple[int, str]` read 80 instructions an element on the build without a
/// profile, against 70 in a loop of its own; a call to the general test, out
/// of line, cost a list of triples 3.4%.
#[expect(
    clippy::inline_always,
    reason = "measured: a loop for each test, as the doc comment says"
)]
#[inline(always)]
fn tuples_listed(
    list: &Bound<'_, PyList>,
    element: &Schema,
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
    fits: impl Fn(&Value<'_, '_>) -> bool,
) -> bool {
    if frame.ctx.mode.explains() {
        return list_explained(list, element, fits, value, frame);
    }
    if let Some(answer) = admitted_through_snapshot(list, &fits, value, frame) {
        return answer;
    }
    let mut ok = true;
    let scan = scan_list(list, |_, item| {
        let item = Value::Py(item);
        let held = fits(&item) || member(element, &item, frame);
        if child_stops(held, &mut ok, frame) {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    });
    match scan {
        Scan::Complete => ok,
        Scan::Stopped => false,
        Scan::Unreadable => mutated(value, frame),
    }
}

/// The kinds of a pair's two scalar positions, read once for a list of pairs
/// ([`pair_holds`]), and `None` for a tuple of another arity.
fn pair_kinds(positions: &[Schema]) -> Option<[Scalar; 2]> {
    let [first, second] = positions else {
        return None;
    };
    Some([scalar_of(first)?, scalar_of(second)?])
}

/// Whether `tuple` is a pair holding a value of each of `kinds`, in order: the
/// kinds read once for its list ([`pair_kinds`]), where [`positions_hold`]
/// reads each position's schema again at every tuple and steps two iterators
/// at each position.
#[inline]
fn pair_holds(tuple: &Bound<'_, PyTuple>, [first, second]: [Scalar; 2]) -> bool {
    #[cfg(test)]
    super::taken::note(super::taken::Reading::PairKinds);
    tuple.len() == 2 && {
        let mut items = tuple.iter_borrowed();
        items
            .next()
            .is_some_and(|item| scalar_admits(first, &Value::Py(&item)))
            && items
                .next()
                .is_some_and(|item| scalar_admits(second, &Value::Py(&item)))
    }
}

/// Whether `tuple` holds, in order, one value of each scalar kind `positions`
/// name, each read again at each tuple.
#[inline]
fn positions_hold(tuple: &Bound<'_, PyTuple>, positions: &[Schema]) -> bool {
    #[cfg(test)]
    super::taken::note(super::taken::Reading::PositionKinds);
    tuple.len() == positions.len()
        && tuple
            .iter_borrowed()
            .zip(positions)
            .all(|(item, position)| {
                scalar_of(position).is_some_and(|kind| scalar_admits(kind, &Value::Py(&item)))
            })
}

/// The positions of the fixed tuple of scalars every element of a list is, and
/// `None` for any other element.
///
/// A position sits a level below its tuple, and the tuple a level below the
/// list, so two levels must be free: the tuple's is held while the position's
/// is asked for, which is what the walk does with each element, and both are
/// refused together, as [`homogeneous_scalar_union`] refuses a union's.
fn scalar_tuple_positions<'s>(
    prefix: &[Schema],
    shape: &'s SeqShape,
    ctx: Ctx<'_>,
) -> Option<&'s [Schema]> {
    if !prefix.is_empty() || shape.tail.is_some() {
        return None;
    }
    let _tuple = ctx.descend()?;
    (ctx.room_to_descend()
        && shape
            .prefix
            .iter()
            .all(|position| scalar_of(position).is_some()))
    .then_some(&shape.prefix)
}

/// Membership for a list whose every element is a dataclass -- `list[Point]`,
/// each element the meet of the class and the record of its fields -- and
/// `None` behind a fixed prefix.
///
/// An element whose type is the class passes the meet's class conjunct as the
/// walk reads it, off the type pointer, so its membership is the record's, and
/// the record is walked directly, at the levels the walk would walk it at: the
/// meet's and the record's are held around it. Any other element -- a subclass
/// instance, another value, one where either level is not free or a fatal
/// signal is recorded -- is walked whole, which asks `isinstance` and refuses
/// where the walk refuses. The general loop paid a call into `member` for the
/// meet, one for the class and one for the record around the same walk of the
/// fields. The record's interned names are found once for the list, where each
/// record's walk looked them up in the index ([`attr_record_holds`]). The list
/// is read in place: reading an attribute may run Python, which may move the
/// list.
#[inline(never)]
pub(super) fn class_record_list_matches(
    list: &Bound<'_, PyList>,
    prefix: &[Schema],
    element: &Schema,
    index: ClassIx,
    fields: &[Attribute],
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> Option<bool> {
    let ctx = frame.ctx;
    if !prefix.is_empty() {
        return None;
    }
    let class = class_at(ctx, index, value.py())?;
    let names = ctx.index.attrs.get(&(fields.as_ptr() as usize));
    let names = names.map(|plan| plan.names.as_slice());
    let mut ok = true;
    let scan = scan_list(list, |at, item| {
        if ctx.mode.explains() {
            frame.path.push(PathSegment::Index(at));
        }
        let held = !ctx.state.signals.fatal_seen.get() && is_exactly_a(item, class);
        let item = Value::Py(item);
        let held = if held
            && let Some(_meet) = ctx.descend()
            && let Some(_record) = ctx.descend()
        {
            attr_record_holds(fields, names, &item, frame)
        } else {
            member(element, &item, frame)
        };
        if ctx.mode.explains() {
            frame.path.pop();
        }
        if child_stops(held, &mut ok, frame) {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    });
    Some(match scan {
        Scan::Complete => ok,
        Scan::Stopped => false,
        Scan::Unreadable => mutated(value, frame),
    })
}

/// Membership for a list whose every element is a named tuple of scalar
/// fields -- `list[Point]`, each element the meet of the class and the tuple
/// its fields lay out -- where the three levels below the list are free, and
/// `None` elsewhere.
///
/// An element whose type is the class, holding as many positions as the tuple
/// has and each passing its kind's test, belongs to both conjuncts as the walk
/// reads them: the class off the type pointer, as
/// [`check_instance`](super::check_instance) reads it, and the tuple through
/// its storage, which `CPython` reads whatever the class overrides. Any other
/// element is walked, which asks `isinstance` and may run the class's
/// `__instancecheck__`. The general loop paid a call into `member` for the meet
/// and one for each conjunct around the same tests, and read each position's
/// schema again for every tuple. A list is read in place unless a snapshot
/// every element of which fits settles it.
///
/// The meet's level is held while the tuple's and its positions' are asked
/// for, which is what the walk does with each element. `PyPy` reads no type
/// pointer, so there every element is walked.
#[inline(never)]
pub(super) fn named_tuple_list_matches(
    list: &Bound<'_, PyList>,
    prefix: &[Schema],
    element: &Schema,
    members: &[Schema],
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> Option<bool> {
    let ctx = frame.ctx;
    let [
        Schema::Seq {
            container: SeqKind::Tuple,
            shape,
        },
        Schema::Instance(index),
    ] = members
    else {
        return None;
    };
    let positions = {
        let _meet = ctx.descend()?;
        scalar_tuple_positions(prefix, shape, ctx)?
    };
    let class = class_at(ctx, *index, value.py())?;
    Some(match pair_kinds(positions) {
        Some(kinds) => tuples_listed(list, element, value, frame, |item| {
            matches!(item, Value::Py(obj) if is_exactly_a(obj, class)
                && obj.cast::<PyTuple>().is_ok_and(|tuple| pair_holds(tuple, kinds)))
        }),
        None => tuples_listed(list, element, value, frame, |item| {
            matches!(item, Value::Py(obj) if is_exactly_a(obj, class)
                && obj.cast::<PyTuple>().is_ok_and(|tuple| positions_hold(tuple, positions)))
        }),
    })
}

/// Membership for a list whose every element is a union of literals --
/// `list[Literal["a", "b", "c"]]` -- where the union has a table and a level is
/// free under the list, and `None` elsewhere.
///
/// Each element is the table's answer, found once for the list rather than
/// looked up by the union at every element: the general loop paid a call, a
/// dispatch and a lookup of the table around an answer the table gives alone,
/// 208 instructions an element against 30 for a `list[str]`. The table answers
/// exactly what the union's walk answers, wherever it answers -- an exact
/// `int` or `str` -- and needs the levels the walk would take, the union's and
/// its branch's ([`UnionPlan::levels`](crate::check::index::UnionPlan::levels)); an element it does not decide
/// is walked, which may run Python, so a list is read in place unless a
/// snapshot the table admits entirely settles it.
pub(super) fn literal_list_matches(
    list: &Bound<'_, PyList>,
    prefix: &[Schema],
    union: &Schema,
    members: &[Schema],
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> Option<bool> {
    let ctx = frame.ctx;
    if !prefix.is_empty() {
        return None;
    }
    if !may_hold_a_table(members) {
        return if ends_in_a_class(members) {
            class_union_list_matches(list, union, value, frame)
        } else {
            None
        };
    }
    let plan = ctx.index.unions.get(&(members.as_ptr() as usize))?;
    // The union's own level, held as its walk holds it, and its branch's.
    if !ctx.room_for(1 + plan.levels) {
        return None;
    }
    let decided = |item: &Value<'_, '_>| plan.decide(item) == Some(true);
    if ctx.mode.explains() {
        return Some(list_explained(list, union, decided, value, frame));
    }
    if let Some(answer) = admitted_through_snapshot(list, &decided, value, frame) {
        return Some(answer);
    }
    Some(literal_list_loop(list, union, plan, value, frame))
}

/// [`literal_list_matches`] in a walk that decides, an element at a time. Out of line, so the
/// registers the loop holds are saved around it alone: the lookup before it is made for every
/// list of a union, and most have no table.
#[inline(never)]
fn literal_list_loop(
    list: &Bound<'_, PyList>,
    union: &Schema,
    plan: &UnionPlan,
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> bool {
    let mut ok = true;
    let scan = scan_list(list, |_, item| {
        let held = match plan.decide_object(item) {
            Some(answer) => answer,
            None => member(union, &Value::Py(item), frame),
        };
        if child_stops(held, &mut ok, frame) {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    });
    match scan {
        Scan::Complete => ok,
        Scan::Stopped => false,
        Scan::Unreadable => mutated(value, frame),
    }
}

/// A copy of an exact list as a tuple, whose elements are then read borrowed.
///
/// From 3.12 a collection the copy's allocation makes due waits for the next
/// bytecode (gh-97922), so the copy runs no Python. `PyPy`'s copy may run a
/// finalizer, and reads the list through bounds the list itself keeps, so one
/// that moves the list leaves a copy of the list at some moment of the move:
/// another length, which the count compared afterwards reports, or the same,
/// which is answered as a write at the same size is in place.
#[cfg(any(Py_3_12, PyPy))]
#[inline]
fn snapshot_of<'py>(list: &Bound<'py, PyList>) -> PyResult<Bound<'py, PyTuple>> {
    #[cfg(test)]
    super::taken::note(super::taken::Reading::Snapshot);
    list.as_sequence().to_tuple()
}

/// A copy of an exact list as a tuple, taken with the collector held off.
///
/// Below 3.12 allocating the tuple may collect the youngest generation inside
/// the copy, and a collection runs finalizers. `PyList_AsTuple` has read the
/// list's storage and count by then and copies from them after, so a `__del__`
/// or a weakref callback that empties or regrows the list leaves the copy
/// reading memory the list no longer owns, which takes the process down. The
/// collector is held for the copy alone and its state given back, so a
/// collection that falls due inside it runs at the next allocation, where the
/// walk holds the tuple -- as one does after an in-place scan, which allocates
/// nothing. Three calls on functions held once cost about 360 instructions a
/// copy, 7 to 10 ns on 3.11 -- `scripts/perf_gate.py --binding` reads 18% more
/// on sixty-four integers -- against the 3 ns an element the copy saves below
/// 3.14 ([`snapshot_pays`]), so the band's narrowest list pays for it.
#[cfg(not(any(Py_3_12, PyPy)))]
fn snapshot_of<'py>(list: &Bound<'py, PyList>) -> PyResult<Bound<'py, PyTuple>> {
    static IS_ENABLED: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    static DISABLE: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    static ENABLE: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    #[cfg(test)]
    super::taken::note(super::taken::Reading::Snapshot);
    let py = list.py();
    let held = IS_ENABLED
        .import(py, "gc", "isenabled")?
        .call0()?
        .is_truthy()?;
    if held {
        DISABLE.import(py, "gc", "disable")?.call0()?;
    }
    let copy = list.as_sequence().to_tuple();
    if held {
        ENABLE.import(py, "gc", "enable")?.call0()?;
    }
    copy
}

/// The loop [`scalar_list_matches`] and [`scalar_union_list_matches`] share,
/// over the test each hands it.
#[inline]
fn scalar_list_loop(
    list: &Bound<'_, PyList>,
    admits: impl Fn(&Value<'_, '_>) -> bool,
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> bool {
    let ctx = frame.ctx;
    // A snapshot of the list is a tuple, and a tuple's elements are
    // read borrowed. The reading it answers about is the list as it
    // was when the copy was taken, so the count is compared again
    // afterwards and a value that moved reports the move, exactly as
    // the in-place scan does. Only an exact list is copied: a
    // subclass's copy goes through its own `__iter__`, which need not
    // yield what it holds, and the walk reads what a list holds on
    // every interpreter. Copying an exact list runs no Python
    // ([`snapshot_of`]), so the copy fails only where the tuple
    // cannot be allocated, and that `MemoryError` is a fatal signal:
    // recorded, never an answer.
    if snapshot_pays(list.len()) && list.is_exact_instance_of::<PyList>() {
        match snapshot_of(list) {
            Ok(snapshot) => {
                let ok = snapshot
                    .iter_borrowed()
                    .all(|item| admits(&Value::Py(&item)));
                if !ok {
                    return false;
                }
                return if list.len() == snapshot.len() {
                    true
                } else {
                    mutated(value, frame)
                };
            }
            Err(err) => {
                record_fatal(err, ctx);
                return false;
            }
        }
    }
    let mut ok = true;
    let scan = scan_list(list, |_, item| {
        ok &= admits(&Value::Py(item));
        if ok {
            ControlFlow::Continue(())
        } else {
            ControlFlow::Break(())
        }
    });
    match scan {
        Scan::Complete => ok,
        Scan::Stopped => false,
        Scan::Unreadable => mutated(value, frame),
    }
}

/// Membership for a tuple, over the elements the value holds.
fn tuple_matches(
    prefix: &[Schema],
    tail: Option<&Schema>,
    tuple: &Bound<'_, PyTuple>,
    value: &Value<'_, '_>,
    len_code: Code,
    kind_word: &'static str,
    frame: &mut Frame<'_, '_>,
) -> bool {
    let ctx = frame.ctx;
    // A tuple the C accessors read the storage of is read where it lies; any
    // other is copied. `CPython`'s accessors read the storage whatever a
    // subclass overrides, so there every tuple is read where it lies and its
    // type is asked nothing. See `reads_where_it_lies` and `storage_of`.
    #[cfg(PyPy)]
    let copied;
    #[cfg(PyPy)]
    let tuple = if reads_where_it_lies(tuple, ctx) {
        tuple
    } else {
        let Some(storage) = storage_of(tuple, ctx) else {
            return mutated(value, frame);
        };
        copied = storage;
        &copied
    };
    // The list arm's reasoning, for the immutable container: `tuple[int, ...]`
    // tests one scalar at every position, so the walk's per-element bookkeeping
    // is paid once for the tuple. A tuple of fixed positions repeats none, so its
    // length is one comparison and no reading of a tail is asked of it.
    //
    // Both arms borrow their elements rather than owning them. An owned handle
    // is a reference-count increment when it is made and a decrement when it
    // drops, and the walk keeps no element past the test it runs on it: it
    // reads the value and answers. A tuple is frozen and is held for the whole
    // walk by the caller's own handle, so an element cannot be removed or freed
    // underneath the borrow -- which is why `PyO3` offers this iterator for a
    // tuple and for no mutable container.
    // An explaining walk reads a homogeneous tuple through the positions reader
    // below, which walks a position that fails.
    if let Some(element) = tail {
        if tuple.len() < prefix.len() {
            return seq_length_fail(len_code, kind_word, prefix, tail, value, frame);
        }
        if let Some((kind, _)) =
            homogeneous_scalar(prefix, tail, ctx).filter(|_| !ctx.mode.explains())
        {
            for item in tuple.iter_borrowed() {
                if !scalar_admits(kind, &Value::Py(&item)) {
                    return false;
                }
            }
            return true;
        }
        if let Schema::Union(members) = element
            && let Some(ok) = scalar_union_tuple_matches(tuple, prefix, element, members, frame)
        {
            return ok;
        }
    } else if tuple.len() != prefix.len() {
        return seq_length_fail(len_code, kind_word, prefix, tail, value, frame);
    }
    if let Some(ok) = scalar_positions_tuple_matches(tuple, prefix, tail, frame) {
        return ok;
    }
    let mut ok = true;
    for (i, item) in tuple.iter_borrowed().enumerate() {
        let held = seq_element(prefix, tail, i, &Value::Py(&item), frame);
        if child_stops(held, &mut ok, frame) {
            return false;
        }
    }
    ok
}

/// Membership for a tuple of any length whose elements a test read once for the tuple tells
/// with no walk ([`Settled`]) -- `tuple[date, ...]`, `tuple[Literal["a", "b"], ...]` -- each
/// other element walked, at its own location in a walk that explains, and `None` where
/// `element` has no such test.
#[inline(never)]
fn settled_tuple_matches(
    tuple: &Bound<'_, PyTuple>,
    element: &Schema,
    frame: &mut Frame<'_, '_>,
) -> Option<bool> {
    #[cfg(test)]
    super::taken::note(super::taken::Reading::SettledAsked);
    let settled = Settled::of(element, frame.ctx, tuple.py())?;
    if frame.ctx.mode.explains() {
        let admits = |_: usize, item: &Value<'_, '_>| settled.admits(item);
        return Some(tuple_explained(tuple, &[], Some(element), admits, frame));
    }
    Some(tuple.iter_borrowed().all(|item| {
        let item = Value::Py(&item);
        settled.admits(&item) || member(element, &item, frame)
    }))
}

/// Membership for a tuple whose every element is a union of scalars --
/// `tuple[int | None, ...]` -- where [`homogeneous_scalar_union`] reads it so,
/// and `None` where it does not: [`scalar_union_list_matches`] for the frozen
/// container, and out of line for the same reason.
#[inline(never)]
pub(super) fn scalar_union_tuple_matches(
    tuple: &Bound<'_, PyTuple>,
    prefix: &[Schema],
    union: &Schema,
    members: &[Schema],
    frame: &mut Frame<'_, '_>,
) -> Option<bool> {
    let members = homogeneous_scalar_union(prefix, members, frame.ctx)?;
    if frame.ctx.mode.explains() {
        let admits = |_: usize, item: &Value<'_, '_>| scalar_union_admits(members, item);
        return Some(tuple_explained(tuple, &[], Some(union), admits, frame));
    }
    Some(
        tuple
            .iter_borrowed()
            .all(|item| scalar_union_admits(members, &Value::Py(&item))),
    )
}

/// Membership for a tuple whose every position is a scalar --
/// `tuple[int, str, float]`, a `NamedTuple` of builtin fields -- where the walk
/// of it needs no path, and `None` elsewhere.
///
/// The fixed-arity twin of the homogeneous reading: each position is one type
/// test, and the walk around it -- a level, the fatal-signal flag, the dispatch
/// -- is paid once for the tuple rather than once a position. The arity is
/// already admitted, so a position past the prefix is the tail's. A tail that is
/// not a scalar is asked of [`settled_tuple_matches`] where it stands alone, and
/// declines elsewhere, as a prefix position that is not a scalar does.
/// The level is read as [`homogeneous_scalar`] reads it, and for the same
/// reason: the walk would refuse each element where none is free.
///
/// An explaining walk reads it through [`tuple_explained`], and walks a
/// position that fails.
///
/// Out of line, and asked of every tuple the two readings above decline: a
/// tuple holding a record pays a call and a type test of its first position.
/// The settled test is asked here and not in [`tuple_matches`], which the
/// profile-guided build lays out inside the walk's own step: asked there, a list
/// nested twenty-five deep, which holds no tuple, takes 8% more cycles.
#[inline(never)]
pub(super) fn scalar_positions_tuple_matches(
    tuple: &Bound<'_, PyTuple>,
    prefix: &[Schema],
    tail: Option<&Schema>,
    frame: &mut Frame<'_, '_>,
) -> Option<bool> {
    let ctx = frame.ctx;
    if !ctx.room_to_descend() {
        return None;
    }
    let is_read = |schema: &Schema| scalar_of(schema).is_some();
    if !prefix.first().is_none_or(is_read) {
        return None;
    }
    let repeated = match tail {
        Some(schema) => match scalar_of(schema) {
            // Read for one element, the test costs what the walk of that one does.
            None if prefix.is_empty() && tuple.len() > 1 && Settled::may_be_of(schema) => {
                return settled_tuple_matches(tuple, schema, frame);
            }
            kind => Some(kind?),
        },
        None => None,
    };
    if ctx.mode.explains() {
        if !prefix.iter().all(is_read) {
            return None;
        }
        let admits = |at: usize, item: &Value<'_, '_>| {
            let kind = prefix.get(at).map_or(repeated, scalar_of);
            kind.is_some_and(|kind| scalar_admits(kind, item))
        };
        if let (true, Some(kind)) = (prefix.is_empty(), repeated) {
            return Some(homogeneous_tuple_explained(tuple, tail, kind, frame));
        }
        return Some(tuple_explained(tuple, prefix, tail, admits, frame));
    }
    // Each position's kind is read where its item is tested. A position refused ends
    // the walk there as it does here, and one that is not a scalar leaves the tuple to
    // it, with nothing run.
    let mut items = tuple.iter_borrowed();
    for (schema, item) in prefix.iter().zip(items.by_ref()) {
        if !scalar_admits(scalar_of(schema)?, &Value::Py(&item)) {
            return Some(false);
        }
    }
    Some(items.all(|item| repeated.is_some_and(|kind| scalar_admits(kind, &Value::Py(&item)))))
}

/// [`tuple_explained`] for a tuple whose every position is one scalar kind --
/// `tuple[int, ...]` -- with that kind's test a constant inside the loop.
///
/// The positions reader asks each position which schema it holds and matches
/// that schema's kind at every element, which is the dispatch
/// [`scalar_list_matches`] makes once per list. Read through it, `validate` on
/// a thousand integers in a tuple costs two and a half times what `is_valid`
/// does, which reads the kind once.
fn homogeneous_tuple_explained(
    tuple: &Bound<'_, PyTuple>,
    tail: Option<&Schema>,
    kind: Scalar,
    frame: &mut Frame<'_, '_>,
) -> bool {
    match kind {
        Scalar::Int => tuple_explained(tuple, &[], tail, |_, item| item.is_int(), frame),
        Scalar::Str => tuple_explained(tuple, &[], tail, |_, item| item.is_str(), frame),
        Scalar::Float => tuple_explained(tuple, &[], tail, |_, item| item.is_float(), frame),
        Scalar::Bool => tuple_explained(tuple, &[], tail, |_, item| item.is_bool(), frame),
        Scalar::Bytes => tuple_explained(tuple, &[], tail, |_, item| item.is_bytes(), frame),
        Scalar::NoneType => tuple_explained(tuple, &[], tail, |_, item| item.is_none(), frame),
        Scalar::Everything | Scalar::Nothing => {
            tuple_explained(tuple, &[], tail, |_, item| scalar_admits(kind, item), frame)
        }
    }
}

/// Whether `PyPy`'s C accessors read this tuple's storage, so the walk can read
/// it where it lies.
///
/// An exact tuple overrides nothing, and a subclass that inherits
/// `tuple.__len__` -- every `NamedTuple` does -- reports its storage's length.
/// It must inherit `tuple.__iter__` too: `cpyext` fills a subclass's C-level
/// items from its own `__iter__`, so one that overrides it hands the borrowed
/// walk items that are not its storage, fewer than the length beside them, and
/// the walk read past their end -- a subclass whose `__iter__` yields one item
/// over two took `validate` down on `PyPy` 3.11.
///
/// `PyPy` alone. `CPython`'s `PyTuple_GET_SIZE` and `PyTuple_GET_ITEM` read the
/// storage whatever the type overrides, so the question has one answer there,
/// and asking it cost a `NamedTuple` an attribute read of its type per value --
/// a quarter of walking a list of them.
#[cfg(PyPy)]
fn reads_where_it_lies(tuple: &Bound<'_, PyTuple>, ctx: Ctx<'_>) -> bool {
    tuple.is_exact_instance_of::<PyTuple>()
        || (reads_its_elements(tuple, Base::Tuple, ctx)
            && reads_its_length(tuple, Base::Tuple, ctx))
}

/// What a tuple *subclass* holds, as a tuple of its own.
///
/// A tuple's length and its elements have to come from the same place, and for
/// a subclass they can come from two. `PyTuple_Size` reads the storage on
/// `CPython`; on an interpreter that implements it through the object's own
/// `__len__` -- `PyPy`'s `cpyext` does -- a subclass that overrides `__len__`
/// answers whatever it likes, and the borrowed iterator reads that many slots
/// out of a storage holding fewer. That is a read past the end of an
/// allocation, and it takes the process with it: a `tuple` subclass returning
/// ten from `__len__` over one element segfaults `PyPy` 3.11 on
/// `tuple[int, ...]`.
///
/// So a subclass is copied through the base type's own iterator, [`held_iter`],
/// and the walk reads the copy. Not by position over the base's own length:
/// `PyTuple_GetItem` reads the same C-level items the borrowed walk does, which
/// `cpyext` filled from an overridden `__iter__`. The elements are the ones the
/// value holds, which is what the sequence walk promises and what `CPython`
/// reads in place. An exact tuple overrides nothing and is read where it lies:
/// this path costs the common case nothing.
///
/// `None` where the copy cannot be made, which the caller reports as a value it
/// could not read rather than as a membership answer. A fatal signal the copy
/// raises is recorded, and one the type probe recorded before it stops the copy,
/// so the entry point re-raises the signal in place of that report.
///
/// Cold and out of line: an exact tuple and a `NamedTuple` are read where they
/// lie, and only a subclass [`reads_where_it_lies`] refuses is copied.
#[cfg(PyPy)]
#[cold]
#[inline(never)]
fn storage_of<'py>(tuple: &Bound<'py, PyTuple>, ctx: Ctx<'_>) -> Option<Bound<'py, PyTuple>> {
    if ctx.state.signals.fatal_seen.get() {
        return None;
    }
    let copy = || -> PyResult<Bound<'py, PyTuple>> {
        let items = held_iter(tuple, Base::Tuple)?
            .try_iter()?
            .collect::<PyResult<Vec<_>>>()?;
        PyTuple::new(tuple.py(), items)
    };
    copy()
        .map_err(|err| record_if_fatal(err, tuple.py(), ctx))
        .ok()
}

/// Visit a list's items by position, refusing when the list resizes underneath.
///
/// A sequence is walked by position against a length read once, so a list that
/// grows past that length hides its new items from the walk and one that shrinks
/// leaves the walk answering about items that are gone. Either way the reading
/// covers no state the list was ever in, and `is_valid` would return `True`
/// for a value that is not a member -- which the dict and set scans already
/// refuse to do, on the same argument, for the same reason.
///
/// The count is read once and re-read before each item and after the last, which
/// is [`scan_dict`](super::record::scan_dict)'s rule applied to positions
/// instead of entries. A tuple needs none of this: it cannot be resized, so its
/// arm walks the iterator directly over the storage [`tuple_matches`] hands it.
///
/// The loop is spelled once for a build with a global lock and once for a
/// free-threaded one (`scan_held_list`), and the two read the same positions
/// against the same count. Here the count is compared just before each item is
/// asked for, and the compiler reads the iterator's own bound against that
/// comparison and drops it: `is_valid` on a thousand integers read in place on
/// 3.14 costs 20 instructions an element, against 32 through the free-threaded
/// spelling. The critical section is no lock on this build, and its closure
/// stays because the explaining reader inlines the loop differently without
/// it: `validate` on the same list reads 9% more instructions.
#[cfg(not(Py_GIL_DISABLED))]
pub(super) fn scan_list<'py>(
    list: &Bound<'py, PyList>,
    mut visit: impl FnMut(usize, &Bound<'py, PyAny>) -> ControlFlow<()>,
) -> Scan {
    with_critical_section(list.as_any(), || {
        let items = list.len();
        let mut iter = list.iter();
        for at in 0..items {
            if list.len() != items {
                return Scan::Unreadable;
            }
            let Some(item) = iter.next() else {
                break;
            };
            if visit(at, &item).is_break() {
                return Scan::Stopped;
            }
        }
        if list.len() == items {
            Scan::Complete
        } else {
            Scan::Unreadable
        }
    })
}

/// [`scan_list`] on a free-threaded build, where the list is held for the
/// whole scan and read by `scan_held_list`.
#[cfg(Py_GIL_DISABLED)]
pub(super) fn scan_list<'py>(
    list: &Bound<'py, PyList>,
    visit: impl FnMut(usize, &Bound<'py, PyAny>) -> ControlFlow<()>,
) -> Scan {
    with_critical_section(list.as_any(), || scan_held_list(list, 0, list.len(), visit))
}

/// [`scan_list`] from position `start`, at least one, against the count
/// `items` the caller read the list at: an element before `start` is not asked
/// for, and a list whose count is not `items` is unreadable, as one that moves
/// during the scan is. A scan from the start is [`scan_list`].
///
/// The explaining walk reads a list through a snapshot up to the first element
/// the snapshot's test refuses, and from that element in place
/// ([`list_explained`]). Nothing the walk runs comes between the two, so on a
/// build with a global lock the list holds the snapshot's count when the scan
/// starts. The count is compared before each element and where the iterator
/// ends, which is [`scan_list`]'s rule, and the loop is spelled apart from
/// [`scan_list`]: every other reader of a list in place is laid out from that
/// spelling. Here the iterator's own bound ends the loop. Spelled as
/// [`scan_list`] is, against a position that starts where the snapshot
/// stopped, the loop would test both bounds at every element, two
/// instructions an element on the 3.12 wheel.
#[cfg(not(Py_GIL_DISABLED))]
fn scan_list_from<'py>(
    list: &Bound<'py, PyList>,
    start: usize,
    items: usize,
    mut visit: impl FnMut(usize, &Bound<'py, PyAny>) -> ControlFlow<()>,
) -> Scan {
    with_critical_section(list.as_any(), || {
        if list.len() != items {
            return Scan::Unreadable;
        }
        let mut iter = list.iter();
        if iter.nth(start - 1).is_none() {
            return Scan::Unreadable;
        }
        let mut at = start;
        loop {
            if list.len() != items {
                return Scan::Unreadable;
            }
            let Some(item) = iter.next() else {
                return Scan::Complete;
            };
            if visit(at, &item).is_break() {
                return Scan::Stopped;
            }
            at += 1;
        }
    })
}

/// [`scan_list_from`] on a free-threaded build, where another thread may move
/// the list between the snapshot and the scan, and the count taken with the
/// snapshot is held from the scan's first item; the list is held for the
/// scan and read by `scan_held_list`.
#[cfg(Py_GIL_DISABLED)]
fn scan_list_from<'py>(
    list: &Bound<'py, PyList>,
    start: usize,
    items: usize,
    visit: impl FnMut(usize, &Bound<'py, PyAny>) -> ControlFlow<()>,
) -> Scan {
    with_critical_section(list.as_any(), || scan_held_list(list, start, items, visit))
}

/// Visit a list's items by position inside the critical section [`scan_list`]
/// holds on it, on a free-threaded build.
///
/// `PyO3`'s list iterator takes the list's section around every step it is
/// asked for, and inside the section the scan already holds each of those is
/// a re-entry: a call into the interpreter, a compare-and-swap that fails, a
/// second call that finds the section already held, and a third to end it, at
/// every element. Its `find_map` takes the section once and steps inside it,
/// so the scan is spelled through it and pays the re-entry once a list:
/// `is_valid` on a `list[tuple[int, str]]` of a thousand elements reads 12%
/// fewer instructions on 3.14t and 14% fewer on 3.15t, and the 3.14t PGO
/// wheel takes 19% less time over it.
///
/// The count is re-read after each item rather than before it. That is the
/// same reading: nothing runs between taking the count and asking for the
/// first item, and the re-read after the last item is the one the scan ends on.
/// A scan from a later position ([`scan_list_from`]) reads from `start` against
/// the snapshot's count, which another thread may have moved before the section
/// was taken, so the count is read once more where the scan ends without an
/// item: a list cut to `start` or shorter reads none, and without it would
/// read as complete.
#[cfg(Py_GIL_DISABLED)]
fn scan_held_list<'py>(
    list: &Bound<'py, PyList>,
    start: usize,
    items: usize,
    mut visit: impl FnMut(usize, &Bound<'py, PyAny>) -> ControlFlow<()>,
) -> Scan {
    let mut iter = list.iter();
    if let Some(before) = start.checked_sub(1) {
        iter.nth(before);
    }
    let mut at = start;
    iter.find_map(|item| {
        let flow = visit(at, &item);
        at += 1;
        if flow.is_break() {
            Some(Scan::Stopped)
        } else if list.len() != items {
            Some(Scan::Unreadable)
        } else {
            None
        }
    })
    .unwrap_or_else(|| {
        if list.len() == items {
            Scan::Complete
        } else {
            Scan::Unreadable
        }
    })
}

/// Visit a set's or frozenset's elements, reporting rather than panicking when
/// the container changes underneath the scan.
///
/// A set is walked through its own Python iterator, which *raises* on mutation
/// where `PyO3`'s wrapper unwraps that error into a panic. Taking the iterator
/// directly keeps the raise, which is an outcome the walk already knows how to
/// carry: a fatal signal propagates, and anything else means the container did
/// not answer.
pub(super) fn scan_set<'py>(
    set: &Bound<'py, PyAny>,
    ctx: Ctx<'_>,
    mut visit: impl FnMut(&Bound<'py, PyAny>) -> ControlFlow<()>,
) -> Scan {
    with_critical_section(set, || {
        let iter = match storage_iter(set, ctx) {
            Ok(iter) => iter,
            Err(err) => {
                record_if_fatal(err, set.py(), ctx);
                return Scan::Unreadable;
            }
        };
        // Reading the type may have raised a fatal signal, which ends the walk.
        if ctx.state.signals.fatal_seen.get() {
            return Scan::Unreadable;
        }
        for item in iter {
            match item {
                Ok(item) => {
                    if visit(&item).is_break() {
                        return Scan::Stopped;
                    }
                }
                Err(err) => {
                    if is_fatal(&err, set.py()) {
                        record_fatal(err, ctx);
                    }
                    return Scan::Unreadable;
                }
            }
        }
        Scan::Complete
    })
}

/// The members a set-like value *holds*, whatever its type says it yields.
///
/// A set is read through an iterator rather than by position, so this is where
/// its storage is reached. A subclass overriding `__iter__` yields whatever it
/// likes, and a walk believing it decides membership of a set that is not the
/// value: `set[int]` admitted a subclass holding a `str` because its iterator
/// answered with integers.
///
/// Exactness first, then the slot, which is the rule
/// [`stored_len`](super::scalar::stored_len) applies to a length: an exact set
/// overrides nothing, and a subclass that inherits the slot is read where it
/// lies. The iterator the base returns is the builtin one, so mutation during
/// the scan still raises where the caller below expects it to.
fn storage_iter<'py>(set: &Bound<'py, PyAny>, ctx: Ctx<'_>) -> PyResult<Bound<'py, PyIterator>> {
    for held in &HELD {
        if (held.is_exact)(set) {
            return set.try_iter();
        }
        if (held.is_kind)(set) {
            return if reads_its_elements(set, held.base, ctx) {
                set.try_iter()
            } else {
                held_iter(set, held.base)?.try_iter()
            };
        }
    }
    set.try_iter()
}

/// A set-like kind, its exact test and its base, in the order `storage_iter`
/// asks them. The shape [`stored_len`](super::scalar::stored_len) reads a
/// length through, one slot over: a frozenset is not a set, so each is asked
/// for itself.
struct Held {
    is_exact: fn(&Bound<'_, PyAny>) -> bool,
    is_kind: fn(&Bound<'_, PyAny>) -> bool,
    base: Base,
}

const HELD: [Held; 2] = [
    Held {
        is_exact: |value| value.is_exact_instance_of::<PySet>(),
        is_kind: |value| value.is_instance_of::<PySet>(),
        base: Base::Set,
    },
    Held {
        is_exact: |value| value.is_exact_instance_of::<PyFrozenSet>(),
        is_kind: |value| value.is_instance_of::<PyFrozenSet>(),
        base: Base::FrozenSet,
    },
];

/// A set-like container the walk reads: what its type failure reports, and the
/// test that recognizes it.
struct Collection {
    code: Code,
    word: &'static str,
    is_kind: fn(&Bound<'_, PyAny>) -> bool,
}

const SET: Collection = Collection {
    code: SET_TYPE,
    word: "set",
    is_kind: |value| value.is_instance_of::<PySet>(),
};

const FROZEN_SET: Collection = Collection {
    code: FROZEN_SET_TYPE,
    word: "frozenset",
    is_kind: |value| value.is_instance_of::<PyFrozenSet>(),
};

/// A set whose every element matches `element`. Set order is not meaningful, so
/// element failures carry no index segment. JSON has no sets.
pub(super) fn check_set(
    element: &Schema,
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> bool {
    check_elements(&SET, element, value, frame)
}

/// A frozenset whose every element matches `element`. JSON has no frozensets.
pub(super) fn check_frozenset(
    element: &Schema,
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> bool {
    check_elements(&FROZEN_SET, element, value, frame)
}

/// Membership for either set-like container: the value is of the container's
/// kind and every element belongs to `element`. One rule for both, because the
/// two differ only in the type they admit and the code they report.
#[expect(
    clippy::redundant_closure_for_method_calls,
    reason = "the explaining reader takes a test over a `Value` of any \
              lifetime, and the method path names one lifetime; each closure \
              is the method, generic over the lifetime the reader hands it"
)]
fn check_elements(
    collection: &Collection,
    element: &Schema,
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> bool {
    let ctx = frame.ctx;
    let Value::Py(container) = value else {
        return type_fail(
            collection.code,
            collection.word,
            value,
            frame.path,
            frame.ctx,
            frame.out,
        );
    };
    if !(collection.is_kind)(container) {
        return type_fail(
            collection.code,
            collection.word,
            value,
            frame.path,
            frame.ctx,
            frame.out,
        );
    }
    if ctx.mode.explains() {
        let (set, schema) = (container, element);
        return match scalar_of(element).filter(|_| ctx.room_to_descend()) {
            Some(Scalar::Int) => explain_elements(schema, set, |v| v.is_int(), value, frame),
            Some(Scalar::Str) => explain_elements(schema, set, |v| v.is_str(), value, frame),
            Some(Scalar::Float) => explain_elements(schema, set, |v| v.is_float(), value, frame),
            Some(Scalar::Bool) => explain_elements(schema, set, |v| v.is_bool(), value, frame),
            Some(Scalar::Bytes) => explain_elements(schema, set, |v| v.is_bytes(), value, frame),
            Some(Scalar::NoneType) => explain_elements(schema, set, |v| v.is_none(), value, frame),
            Some(kind @ (Scalar::Everything | Scalar::Nothing)) => {
                explain_elements(schema, set, |v| scalar_admits(kind, v), value, frame)
            }
            None => {
                let settled = Settled::of(schema, ctx, set.py());
                let admits = |v: &Value<'_, '_>| settled.as_ref().is_some_and(|s| s.admits(v));
                explain_elements(schema, set, admits, value, frame)
            }
        };
    }
    // A set of one scalar kind, as a sequence of one is: the element schema is
    // read once and each element tested against the kind, a scan per kind with
    // its test a constant inside it, without the walk's per-element signal
    // check and dispatch. The level every element sits at is taken once for
    // the scan rather than skipped, so this answers what the explaining walk
    // beside it answers at the depth bound.
    let scan = match scalar_of(element).filter(|_| ctx.room_to_descend()) {
        Some(Scalar::Int) => elements_admitted(container, ctx, |v| v.is_int()),
        Some(Scalar::Str) => elements_admitted(container, ctx, |v| v.is_str()),
        Some(Scalar::Float) => elements_admitted(container, ctx, |v| v.is_float()),
        Some(Scalar::Bool) => elements_admitted(container, ctx, |v| v.is_bool()),
        Some(Scalar::Bytes) => elements_admitted(container, ctx, |v| v.is_bytes()),
        Some(Scalar::NoneType) => elements_admitted(container, ctx, |v| v.is_none()),
        Some(kind @ (Scalar::Everything | Scalar::Nothing)) => {
            elements_admitted(container, ctx, |v| scalar_admits(kind, v))
        }
        None => {
            let settled = Settled::of(element, ctx, container.py());
            elements_admitted(container, ctx, |v| {
                settled.as_ref().is_some_and(|s| s.admits(v)) || member(element, v, frame)
            })
        }
    };
    match scan {
        Scan::Complete => true,
        Scan::Stopped => false,
        Scan::Unreadable => mutated(value, frame),
    }
}

/// Scan a set until an element does not pass `admits`: the deciding walk's
/// reading, which stops at the first element that refuses.
fn elements_admitted(
    set: &Bound<'_, PyAny>,
    ctx: Ctx<'_>,
    mut admits: impl FnMut(&Value<'_, '_>) -> bool,
) -> Scan {
    scan_set(set, ctx, |item| {
        if admits(&Value::Py(item)) {
            ControlFlow::Continue(())
        } else {
            ControlFlow::Break(())
        }
    })
}

/// Report a set's failing elements in an order that is a property of the value
/// rather than of the run.
///
/// A set has no positions, so an element failure carries no index and the only
/// thing distinguishing two of them is what they say. Iteration order is the
/// interpreter's and moves with the hash seed, so following it means the same
/// schema and the same value report differently between runs — which the error
/// model promises they do not. Every element is walked and the failures are
/// ordered by everything they report ([`reported_order`]); fail-fast then keeps
/// the first of *that* order, which costs a full scan of a set that is already
/// failing. An element the
/// walk would admit reports nothing, so one `admits` answers is passed without
/// a probe of its own: [`admitted_quietly`] for any element schema, and for a
/// scalar kind with a level free under the set the kind's own test, chosen
/// once for the set as the deciding loop chooses it. A test runs no Python, so
/// an element it passes is one the walk passes; asked through
/// [`admitted_quietly`] at every element, it cost `validate` over a `set[str]`
/// a fifth again what `is_valid` pays on 3.14.
fn explain_elements(
    element: &Schema,
    container: &Bound<'_, PyAny>,
    admits: impl Fn(&Value<'_, '_>) -> bool,
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> bool {
    let ctx = frame.ctx;
    let where_it_is = &mut *frame.path;
    let mut failures: Vec<Vec<Violation>> = Vec::new();
    let scan = scan_set(container, ctx, |item| {
        if admits(&Value::Py(item)) {
            return ControlFlow::Continue(());
        }
        let mut reported = Vec::new();
        let held = {
            let mut probe = Frame::new(&mut *where_it_is, &mut reported, ctx);
            member(element, &Value::Py(item), &mut probe)
        };
        if !held {
            failures.push(reported);
        }
        ControlFlow::Continue(())
    });
    if matches!(scan, Scan::Unreadable) {
        return mutated(value, frame);
    }
    elements_reported(failures, frame)
}

/// Report the failures [`explain_elements`] gathered, ordered by what they say.
///
/// Apart from the scan, which takes a test of its own per kind, so the one
/// sort and report serve them all.
fn elements_reported(mut failures: Vec<Vec<Violation>>, frame: &mut Frame<'_, '_>) -> bool {
    let ok = failures.is_empty();
    failures.sort_by(|left, right| reported_order(left, right));
    let reported = if frame.ctx.mode.stops_at_first() {
        1
    } else {
        failures.len()
    };
    for group in failures.into_iter().take(reported) {
        frame.out.extend(group);
    }
    ok
}

/// The order of two elements' reports: what each violation says, in turn, the
/// value it names first, then its code, its path inside the element and the
/// set it expected.
///
/// Every part is read, because the first violation's value and code alone tie
/// wherever two elements fail alike at different places -- `(1.5, 2)` and
/// `(2, 1.5)` against a pair of `int`s each name `1.5` as an `int_type` -- and
/// a tie keeps the order the interpreter handed the elements over. Two reports
/// that tie on every part are the same report, so their order is not visible.
fn reported_order(left: &[Violation], right: &[Violation]) -> Ordering {
    fn says(violation: &Violation) -> (&str, &str, &[PathSegment], &str) {
        (
            &violation.value_summary,
            violation.code,
            &violation.path,
            &violation.expected,
        )
    }
    left.iter().map(says).cmp(right.iter().map(says))
}

/// The narrowest list a snapshot pays for, and the widest.
///
/// A list one test settles element by element is read through a snapshot of it
/// (see [`snapshot_pays`]), and the two ends of that band are where the
/// snapshot stops paying. Below the first, its fixed cost -- one call, one
/// allocation -- outweighs what it saves: sixteen elements is where the two
/// meet, and a four-element list reads thirteen percent dearer through a
/// snapshot on `CPython` 3.12. Above the second, the copy is large enough that
/// walking it costs more cache than the reference counts it avoids: measured on
/// one box, a snapshot reads a hundred thousand elements at 1.68 ns each
/// against 4.57 in place, two hundred thousand at 1.73 against 4.74, four
/// hundred thousand at 3.88 against 4.68, and six hundred thousand at 5.76
/// against 4.61 -- so the crossing is between four and six hundred thousand,
/// and the cap sits below it with margin, at two mebibytes of transient.
///
/// Neither end changes an answer: both sides of each read the same elements and
/// report the same membership. They are where one reading of a value stops
/// being cheaper than another, which is why the walk holds them rather than the
/// frontend refusing anything.
const SNAPSHOT_MIN_ELEMENTS: usize = 16;

/// The widest list a snapshot pays for; see [`SNAPSHOT_MIN_ELEMENTS`].
const SNAPSHOT_MAX_ELEMENTS: usize = 262_144;

/// The lengths of list a snapshot pays for, both ends included, on the
/// interpreter this extension is built against: which reading is cheaper is a
/// property of the interpreter, since what the copy saves is the pair of
/// reference counts an owned handle writes ([`snapshot_pays`]).
///
/// `CPython` 3.14 makes the pair cheap enough that the copy is pure cost -- a
/// ten-thousand element list reads 1.44 ns per element in place there and 1.65
/// through a snapshot -- so its band is empty, the narrowest past the widest,
/// and every list reads in place. Below 3.14 the pair dominates: 4.77 against
/// 1.66, from [`SNAPSHOT_MIN_ELEMENTS`] to [`SNAPSHOT_MAX_ELEMENTS`]. The
/// free-threaded build pays each count of the pair through a call into the
/// interpreter, where the copy writes both inline: 6.63 against 2.05 on 3.14t,
/// with the list held once for the whole scan, and the copy pays at every
/// width -- three elements read 65 ns through it against 77 in place -- so its
/// band starts at the empty list.
pub(super) const SNAPSHOT_BAND: (usize, usize) = if cfg!(Py_GIL_DISABLED) {
    (0, SNAPSHOT_MAX_ELEMENTS)
} else if cfg!(Py_3_14) {
    (1, 0)
} else {
    (SNAPSHOT_MIN_ELEMENTS, SNAPSHOT_MAX_ELEMENTS)
};

/// Whether a list of `len` elements is cheaper read through a snapshot than in
/// place, on the interpreter this extension is built against: whether its
/// length lies in [`SNAPSHOT_BAND`].
///
/// Reading an element out of a list hands back an *owned* handle: a reference
/// count written when it is made and again when it drops, on an object the walk
/// only type-tests. Copying the list into a tuple pays the same two writes in
/// two tight loops inside the interpreter, and the tuple is frozen, so its
/// elements are read borrowed and the walk pays neither.
const fn snapshot_pays(len: usize) -> bool {
    in_band(len, SNAPSHOT_BAND)
}

/// Whether `len` lies between a band's two ends, both included: no length does
/// in a band whose narrowest end is past its widest.
const fn in_band(len: usize, (least, most): (usize, usize)) -> bool {
    least <= len && len <= most
}

#[cfg(test)]
mod tests {
    use super::in_band;

    /// A band holds both its ends and nothing one past either, and an empty
    /// band holds nothing, the lengths at its two ends included.
    #[test]
    fn a_band_holds_its_ends_and_nothing_past_them() {
        let band = (16, 20);
        assert!(!in_band(15, band));
        assert!(in_band(16, band));
        assert!(in_band(20, band));
        assert!(!in_band(21, band));
        assert!(in_band(0, (0, 0)));
        for len in [0, 1, usize::MAX] {
            assert!(!in_band(len, (1, 0)), "{len}");
        }
    }
}
