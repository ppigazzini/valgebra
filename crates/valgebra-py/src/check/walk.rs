//! The validation walk: one membership test of a value against the IR.
//!
//! [`member`] is the single walk. It returns whether the value belongs to the
//! schema's set, and in an *explain* mode (`ctx.mode`) it also aggregates a
//! [`Violation`] for each independent failure into `out` (each record field,
//! each sequence element, each mapping entry), unless the fail-fast mode stops it
//! at the first. In *fast* mode it builds no violation, path or value summary and
//! short-circuits as soon as membership is decided; storage a reading needs for
//! itself, such as a list's snapshot or a copy of a tuple subclass, is allocated
//! at the site that says why.
//!
//! ## Comparison-raises policy
//!
//! Membership reads a value through Python operations that can raise — `__eq__`
//! for a literal, a rich comparison for a bound, `isinstance` for a class,
//! `getattr` for an attribute, `%` and `== 0` for a multiple-of, `__len__` for a
//! length. The single rule across every such site: **a value whose comparison,
//! instance check, or attribute access raises an ordinary exception is treated as
//! a non-member**. This matches pydantic-core: a value that cannot answer "are
//! you in this set?" is not in it. The one ordinary-exception case carved out is
//! a *user predicate*, whose raised error is surfaced as a distinct
//! `predicate_error` rather than folded, so a buggy predicate is visible.
//!
//! A *fatal* interpreter signal is the one error never folded — at every site,
//! the predicate and `getattr` included. [`is_fatal`] classifies it: a base
//! exception that is not an ordinary exception (`KeyboardInterrupt`,
//! `SystemExit`, `GeneratorExit`), and `MemoryError`/`RecursionError` (ordinary
//! exceptions whose meaning is "the interpreter cannot continue"). It is not an
//! answer to "are you in this set?": the interpreter is unwinding. The first such
//! signal is recorded in `ctx.state.fatal`; the walk then short-circuits (every later
//! [`member`] call returns at once) and the entry point re-raises it, so an
//! interrupted check stops instead of being silently reported as a non-member.

use std::cell::Cell;
use std::cmp::{Ordering, Reverse};
use std::collections::hash_map::Entry;
use std::hash::BuildHasher;
use std::mem::ManuallyDrop;
use std::ops::ControlFlow;
use std::slice::Iter;

use jiter::JsonValue;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{
    PyBytes, PyDict, PyFrozenSet, PyFunction, PyInt, PyList, PySet, PyString, PyTuple, PyType,
};
use rustc_hash::{FxBuildHasher, FxHashMap};
use valgebra_core::{
    ClassIx, CollKind, ConstIx, DefIx, Field, MapClause, OperandIx, PathSegment, PredIx, Schema,
    Violation,
};

use crate::build::declares_of_kind;
use crate::check::ctx::{Ctx, Entered, MAX_RECURSION_DEPTH, MAX_WALK_DEPTH, WalkMode};
use crate::check::index::{Tagged, TaggedPlan};
use crate::check::memo::{Answer, Room};
use crate::check::violation::{class_label_in, summarize_in, summarize_value, type_mismatch};
use crate::codes::{
    Code, INSTANCE_TYPE, MUTATED_DURING_VALIDATION, PREDICATE_ERROR, RECURSION_LIMIT,
    RECURSION_LOOP, UNEXPECTED_MATCH, UNION_ERROR, UNRESOLVED_RECURSION,
};
use crate::constant::is_builtin_scalar;
use crate::input::{Exact, Value};
use crate::oracle::special_lookup;

mod record;
mod scalar;
mod sequence;
mod tags;
mod tree;

use record::{
    Decided, check_attr_record, check_keyed_map_apart, keyed_map_explain, keyed_map_matches,
};
use scalar::{
    admit, at_the_predicates, check_literal, check_refine, exact_of, homogeneous_scalar,
    is_of_its_kind, leaf_alone, predicates_hold, refused_by_predicate, scalar_admits,
    scalar_member, scalar_of,
};
use sequence::{check_frozenset, check_seq, check_set};
use tags::read_the_tags;
use tree::tree_member;

pub(crate) use scalar::root_scalar;

/// Where a walk is, and what it has found there, beside the context it reads.
///
/// The three travel together through every arm of the walk, and passing them
/// one at a time put the same three names in fourteen signatures and on every
/// recursive call. They are one value here, and a walk that needs a different
/// one -- a union probing a branch into its own buffer, a complement deciding
/// its inner schema on the fast path -- builds one from the parts it keeps,
/// which is why the three are named rather than folded into methods: what a
/// sub-walk changes differs at every site.
pub(crate) struct Frame<'a, 'ctx> {
    /// Where the walk is in the value: the location a violation is reported at.
    /// Written only in the modes that explain, since a fast walk reports none.
    pub(crate) path: &'a mut Vec<PathSegment>,
    /// What the walk has found. A fast walk writes to a buffer nothing reads.
    pub(crate) out: &'a mut Vec<Violation>,
    /// What the walk may look up, and what it is being run for.
    pub(crate) ctx: Ctx<'ctx>,
}

impl<'a, 'ctx> Frame<'a, 'ctx> {
    /// A frame over a caller's buffers.
    pub(crate) fn new(
        path: &'a mut Vec<PathSegment>,
        out: &'a mut Vec<Violation>,
        ctx: Ctx<'ctx>,
    ) -> Self {
        Frame { path, out, ctx }
    }
}

/// The two buffers a walk that records nothing is handed, and never writes.
///
/// A fast walk pushes no location and no violation, so both stay empty and own
/// no allocation, yet dropping an empty `Vec<PathSegment>` is a call into drop
/// glue written out of line -- a loop over elements that releases each one's
/// shared name -- paid at every entry point a caller crosses and at every
/// record a fast walk reads. Held in `ManuallyDrop`, the pair has no drop code
/// at all, and forgetting a vector that owns nothing frees nothing.
#[derive(Default)]
pub(crate) struct Unwritten {
    path: ManuallyDrop<Vec<PathSegment>>,
    out: ManuallyDrop<Vec<Violation>>,
}

impl Unwritten {
    /// A fast walk's frame over the pair, reading `ctx` in the fast mode.
    pub(crate) fn frame<'a, 'ctx>(&'a mut self, ctx: Ctx<'ctx>) -> Frame<'a, 'ctx> {
        Frame::new(&mut self.path, &mut self.out, fast(ctx))
    }
}

/// Every base container's own `__len__`, and the two bases' own `__iter__`,
/// resolved once per process.
///
/// Two tables rather than one keyed by which slot is wanted: a caller asks for
/// a length or for the elements, never for "whichever of the two", and folding
/// them into one reading put a match on the per-element path of every walk that
/// meets a subclass.
static BASE_LENGTHS: PyOnceLock<Slots> = PyOnceLock::new();
static BASE_ITERS: PyOnceLock<Slots> = PyOnceLock::new();

/// `dict.__getitem__` and `dict.copy`, resolved once per process: the slot
/// `PyPy` reads a dict's values through, and the method that reads its storage.
#[cfg(PyPy)]
static DICT_GETITEM: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
#[cfg(PyPy)]
static DICT_COPY: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

/// Which builtin container a storage question is about.
///
/// The helpers below each ask the same question of one of these, and a `bool`
/// cannot name which: `held_len(value, true)` reads as a length that *is* held,
/// which is what the function does either way. Every member has a name, so it is
/// an enum and the call sites say the name -- the rule this library applies to a
/// Python value it is handed, turned on its own arguments.
///
/// Every container whose contents the walk reads is a member, because the
/// argument below is about all of them alike: read through its own methods, a
/// `set` subclass whose `__iter__` yields values its storage does not hold
/// would be a member of `set[int]` while holding a `str`, and a `str` subclass
/// whose `__len__` answers nine over one character would satisfy `MinLen(3)`
/// over text nothing counts that way.
#[derive(Clone, Copy)]
pub(super) enum Base {
    List,
    Tuple,
    Str,
    Bytes,
    Set,
    FrozenSet,
    Dict,
}

impl Base {
    /// The type this base names.
    fn type_object(self, py: Python<'_>) -> Bound<'_, PyType> {
        match self {
            Base::List => py.get_type::<PyList>(),
            Base::Tuple => py.get_type::<PyTuple>(),
            Base::Str => py.get_type::<PyString>(),
            Base::Bytes => py.get_type::<PyBytes>(),
            Base::Set => py.get_type::<PySet>(),
            Base::FrozenSet => py.get_type::<PyFrozenSet>(),
            Base::Dict => py.get_type::<PyDict>(),
        }
    }
}

/// One attribute of every base, held by name.
///
/// By name rather than by position, so reading one is a field select rather
/// than a bounds-checked load through a heap pointer: this sits on the path of
/// every walk that meets a container subclass, and the answer is a table entry
/// rather than a decision.
struct Slots {
    list: Py<PyAny>,
    tuple: Py<PyAny>,
    string: Py<PyAny>,
    bytes: Py<PyAny>,
    set: Py<PyAny>,
    frozen_set: Py<PyAny>,
    dict: Py<PyAny>,
}

impl Slots {
    /// Resolve `name` on every base, once per process.
    fn of(py: Python<'_>, name: &Bound<'_, PyString>) -> PyResult<Slots> {
        let on = |base: Base| base.type_object(py).getattr(name).map(Bound::unbind);
        Ok(Slots {
            list: on(Base::List)?,
            tuple: on(Base::Tuple)?,
            string: on(Base::Str)?,
            bytes: on(Base::Bytes)?,
            set: on(Base::Set)?,
            frozen_set: on(Base::FrozenSet)?,
            dict: on(Base::Dict)?,
        })
    }

    fn get(&self, base: Base) -> &Py<PyAny> {
        match base {
            Base::List => &self.list,
            Base::Tuple => &self.tuple,
            Base::Str => &self.string,
            Base::Bytes => &self.bytes,
            Base::Set => &self.set,
            Base::FrozenSet => &self.frozen_set,
            Base::Dict => &self.dict,
        }
    }
}

/// The base type's own `__len__`.
fn base_length(py: Python<'_>, base: Base) -> PyResult<&'static Py<PyAny>> {
    let name = intern!(py, "__len__");
    Ok(BASE_LENGTHS
        .get_or_try_init(py, || Slots::of(py, name))?
        .get(base))
}

/// The base type's own `__iter__`.
fn base_iter(py: Python<'_>, base: Base) -> PyResult<&'static Py<PyAny>> {
    let name = intern!(py, "__iter__");
    Ok(BASE_ITERS
        .get_or_try_init(py, || Slots::of(py, name))?
        .get(base))
}

/// How many items a container *subclass* holds.
///
/// The walk counts what the value holds, which is the storage rather than the
/// answer `__len__` gives -- a subclass may override it and say anything, and
/// [`stored_len`](scalar::stored_len) has refused to believe it since a length
/// marker and the shape beside it described two different sets.
///
/// The C accessor is not the way to read the storage either. `PyTuple_Size`
/// reads it on `CPython`; `PyPy`'s `cpyext` implements it *through the object's
/// own* `__len__`, so it is the overridden answer again under another name, and
/// a walk that indexes against it runs off the end of the allocation: a
/// `tuple` subclass reporting ten over one element takes the process down.
/// Asking past the end does not report cleanly there either: the accessor
/// answers with nothing and sets no exception.
///
/// So the length comes from the base type's own slot, called on the value. It
/// is the definition the page already gives ("the items the value holds"), it
/// is what a reader checks by hand with `tuple.__len__(value)`, and it means
/// the same thing on every interpreter.
///
/// Only a subclass that **overrides** `__len__` pays for it. One that inherits
/// the base's slot is read where it lies: see [`reads_its_length`].
fn held_len(value: &Bound<'_, PyAny>, base: Base) -> PyResult<usize> {
    let py = value.py();
    base_length(py, base)?.bind(py).call1((value,))?.extract()
}

/// The items a container *subclass* holds, over the base type's own `__iter__`.
///
/// The set kinds are read through an iterator rather than by position, so this
/// is where their storage is reached: a subclass overriding `__iter__` yields
/// whatever it likes, and a walk believing it decides membership of a set that
/// is not the value. The iterator the base slot returns is the builtin one, so
/// mutation during the scan still raises where [`sequence::scan_set`] expects
/// it to.
fn held_iter<'py>(value: &Bound<'py, PyAny>, base: Base) -> PyResult<Bound<'py, PyAny>> {
    let py = value.py();
    base_iter(py, base)?.bind(py).call1((value,))
}

/// Whether this value's type reports the length of its own storage.
///
/// The accessor is untrustworthy for exactly one reason: `cpyext` implements
/// `PyTuple_Size` through the object's own `__len__`, so a subclass that
/// **overrides** it answers the C level with whatever it likes. A subclass that
/// *inherits* the slot does not -- the overridden answer and the base's answer
/// are the same function -- and the accessor reads the storage on every
/// interpreter, as it does for an exact tuple.
///
/// So the question is not "is this exactly a tuple" but "is this type's
/// `__len__` the base's own", asked by identity. A `NamedTuple` answers yes,
/// which is what makes the common tuple subclass cost what a tuple costs; the
/// subclass that returns ten over one element answers no, and is copied. A
/// length read through `PyObject_Size` asks it on every interpreter; the tuple
/// walk reads `PyTuple_GET_SIZE`, which is the storage on `CPython`, and asks it
/// on `PyPy` alone.
///
/// Asked of the type on every walk that reaches a subclass, and **not
/// remembered**: a map from type to answer costs a dict probe, and a dict
/// probe costs what the type lookup costs -- 67.6 ns against 67.6 on
/// the fixed-arity `NamedTuple` row. A cache that buys nothing is a global
/// mutable object, a bound, and a free-threading argument for nothing.
///
/// A wrong answer here is safe in one direction only, and this errs that way: a
/// type that cannot be read at all is treated as a liar and read through the
/// base, and a fatal signal raised while reading it is recorded.
#[inline]
fn reads_its_length(value: &Bound<'_, PyAny>, base: Base, ctx: Ctx<'_>) -> bool {
    let py = value.py();
    let name = intern!(py, "__len__");
    match BASE_LENGTHS.get_or_try_init(py, || Slots::of(py, name)) {
        Ok(slots) => carries(value, name, slots.get(base), ctx),
        Err(err) => unread(err, py, ctx),
    }
}

/// Whether this value's type yields the elements of its own storage.
///
/// [`reads_its_length`]'s question, one slot over, and it is the one the set
/// kinds turn on: they are read through an iterator rather than by position.
fn reads_its_elements(value: &Bound<'_, PyAny>, base: Base, ctx: Ctx<'_>) -> bool {
    let py = value.py();
    let name = intern!(py, "__iter__");
    match BASE_ITERS.get_or_try_init(py, || Slots::of(py, name)) {
        Ok(slots) => carries(value, name, slots.get(base), ctx),
        Err(err) => unread(err, py, ctx),
    }
}

/// Whether this dict's type reads its values from its own storage.
///
/// [`reads_its_length`]'s question for the slot `PyPy`'s `cpyext` reads a
/// dict's values through: see `record::stored`.
#[cfg(PyPy)]
fn reads_its_values(value: &Bound<'_, PyAny>, ctx: Ctx<'_>) -> bool {
    let py = value.py();
    let name = intern!(py, "__getitem__");
    let own = DICT_GETITEM.get_or_try_init(py, || {
        py.get_type::<PyDict>().getattr(name).map(Bound::unbind)
    });
    match own {
        Ok(own) => carries(value, name, own, ctx),
        Err(err) => unread(err, py, ctx),
    }
}

/// What a dict holds, as an exact dict nothing else reaches: `dict.copy`, the
/// base's own method, called on the value.
#[cfg(PyPy)]
fn held_dict<'py>(value: &Bound<'py, PyDict>) -> PyResult<Bound<'py, PyDict>> {
    let py = value.py();
    let copy = DICT_COPY.get_or_try_init(py, || {
        py.get_type::<PyDict>()
            .getattr(intern!(py, "copy"))
            .map(Bound::unbind)
    })?;
    Ok(copy.bind(py).call1((value,))?.cast_into::<PyDict>()?)
}

/// Whether the value's type carries `name` as the base's own slot, found
/// where `len` and `iter` find it ([`special_lookup`]): a metaclass answering
/// the name is not what the interpreter calls. Reading the class can raise.
fn carries(
    value: &Bound<'_, PyAny>,
    name: &Bound<'_, PyString>,
    of_base: &'static Py<PyAny>,
    ctx: Ctx<'_>,
) -> bool {
    match special_lookup(&value.get_type(), name) {
        Ok(found) => found.is_some_and(|found| found.is(of_base.bind(value.py()))),
        Err(err) => unread(err, value.py(), ctx),
    }
}

/// Answer a type whose slot could not be read as one that overrides it, after
/// recording a fatal signal the read raised.
#[cold]
fn unread(err: PyErr, py: Python<'_>, ctx: Ctx<'_>) -> bool {
    record_if_fatal(err, py, ctx);
    false
}

/// Whether a composite stops after a failing child: at the first in a mode
/// that stops there, and once its report holds the walk's count of failures
/// ([`WalkState::limit`](crate::check::ctx::WalkState::limit)) in one that
/// reports that many. A mode that stops at the first tests one comparison, and
/// the full report reads no count.
///
/// It takes the mode, which the loop's test reads, and the frame, which the
/// loop already holds and the count is read through out of line ([`counted`]):
/// given the state and the report apart, a loop over children holds them live
/// across its scan for a branch it takes only on a failure.
#[inline]
fn stop(mode: WalkMode, frame: &Frame<'_, '_>) -> bool {
    mode.stops_at_first() || (mode == WalkMode::ExplainLimited && counted(frame))
}

/// Fold a child's answer into its composite's `ok`, and say whether the
/// composite stops after it ([`stop`]), asking only after a child that failed.
///
/// A test of the child's answer and a branch, so a loop over children holds
/// that test alone. Folded into `ok` first and then tested beside the stop,
/// the fold compiled to a conditional move and the mode was read in memory on
/// every child: the list scan of a nested list paid two instructions a level.
#[inline]
fn child_stops(held: bool, ok: &mut bool, frame: &Frame<'_, '_>) -> bool {
    if held {
        return false;
    }
    *ok = false;
    stop(frame.ctx.mode, frame)
}

/// Whether `out` already holds every failure the walk reports: one in a mode
/// that stops at the first, and the walk's count
/// ([`WalkState::limit`](crate::check::ctx::WalkState::limit)) in one that
/// reports that many. A fast walk reports none, so it has never reported enough.
/// A limited count is at least two, so a report holding it is not empty, and
/// the emptiness the fail-fast test reads answers both of the modes that stop.
///
/// A loop that asks after every child reads [`WalkMode::may_stop`] once, before
/// it, and asks this only where it is true: the compiler reads the report's
/// length before the mode, so asked of the full report on every child, this
/// loads the length through the frame each time, where a full report needs
/// none.
#[inline]
fn reported_enough(frame: &Frame<'_, '_>) -> bool {
    let mode = frame.ctx.mode;
    mode.may_stop() && !frame.out.is_empty() && (mode.stops_at_first() || counted(frame))
}

/// Whether a limited report holds its count. Out of line and cold, so a loop
/// that asks [`stop`] carries a test of the mode and no read of the count: read
/// inline, the read cost the full report of a refused list of ten thousand
/// integers an instruction an element, its loop laid out around it.
#[cold]
#[inline(never)]
fn counted(frame: &Frame<'_, '_>) -> bool {
    frame.out.len() >= frame.ctx.state.limit()
}

pub(crate) use crate::errors::is_fatal;

/// Record the first fatal signal so the walk unwinds (every later `member` call
/// returns at once) and the entry point re-raises it.
pub(super) fn record_fatal(err: PyErr, ctx: Ctx<'_>) {
    ctx.state.keep_fatal(err);
}

/// Record that the walk stopped with `code` rather than deciding, for a
/// complement above it to read. The first stop is kept, as the first fatal
/// signal is; unlike that signal a stop does not unwind the walk, since a
/// union branch beside it may still decide.
pub(super) fn record_stop(code: Code, ctx: Ctx<'_>) {
    if ctx.state.signals.stopped.get().is_none() {
        ctx.state.signals.stopped.set(Some(code));
    }
}

/// Record that a container moved under the walk: the stop a complement reads,
/// and the move it refuses on whatever the rest decided. Apart from
/// [`record_stop`], which sits inline on the walk's descent, where a test of
/// the code it carries costs every level.
#[cold]
#[inline(never)]
pub(super) fn record_move(ctx: Ctx<'_>) {
    ctx.state.note_move();
    record_stop(MUTATED_DURING_VALIDATION, ctx);
}

/// Stop on a `recursive` placeholder met before its builder returned: the
/// definition it stands for is not built yet, so the walk can say nothing about
/// the value against it. Read as a refusal, the stop would be a verdict about a
/// set that does not exist, and a relation asked inside the builder would
/// believe it: `Literal[1]` refuted below the definition and proved below its
/// complement, while the finished set holds 1. Out of line, since a finished
/// validator holds no marker.
#[cold]
#[inline(never)]
fn unresolved(value: &Value<'_, '_>, frame: &mut Frame<'_, '_>) -> bool {
    let ctx = frame.ctx;
    record_stop(UNRESOLVED_RECURSION, ctx);
    if ctx.mode.explains() {
        frame.out.push(Violation {
            code: UNRESOLVED_RECURSION.as_str(),
            path: frame.path.clone(),
            expected: "a resolved recursive value".to_owned(),
            value_summary: summarize_value(value, ctx),
        });
    }
    stopped(ctx.mode)
}

/// What a walk that stopped answers: a refusal, or `true` in a complement's
/// inner walk, where a stop is the third value and the scans read past it
/// ([`WalkMode::Settle`]). Its code is in the stop cell either way, which is
/// what tells the third value from a member.
///
/// The mode alone, which the walk holds in a register: the whole context
/// passed to a call kept every node's walk holding the frame it is read from.
#[inline]
pub(super) fn stopped(mode: WalkMode) -> bool {
    mode == WalkMode::Settle
}

/// Record `err` if it is a fatal signal, for the walk to unwind and the entry
/// point to re-raise. An ordinary error needs nothing recorded: the site that
/// caught it answers for it.
#[cold]
pub(super) fn record_if_fatal(err: PyErr, py: Python<'_>, ctx: Ctx<'_>) {
    if is_fatal(&err, py) {
        record_fatal(err, ctx);
    }
}

/// Fold a membership probe's result into a boolean. An ordinary exception means
/// the value cannot answer "are you in this set?", so it is a non-member. A fatal
/// interpreter signal is recorded in `ctx.state.fatal` so the walk unwinds and the
/// entry point re-raises it, and reported locally as a non-member so the current
/// frame returns.
pub(super) fn fold(result: PyResult<bool>, py: Python<'_>, ctx: Ctx<'_>) -> bool {
    result.unwrap_or_else(|err| {
        record_if_fatal(err, py, ctx);
        false
    })
}

/// Bind a pooled object by slot, or `None` when the slot is out of range. Every
/// IR index is in range by construction (the builder fills the pool), so a miss is
/// an internal invariant break unreachable from user input; the walk degrades to a
/// non-member rather than panicking across the language boundary.
///
/// Private, and reached only through the four typed accessors below: this is the
/// one place an index space stops being tracked, so the pool's four uses each
/// name themselves at the call site.
fn pool_slot<'a, 'py>(ctx: Ctx<'a>, slot: usize, py: Python<'py>) -> Option<&'a Bound<'py, PyAny>> {
    let obj = ctx.pool.get(slot);
    debug_assert!(obj.is_some(), "pool index {slot} out of range");
    // Borrowed, not cloned: the pool outlives the walk, and a clone here is a
    // reference-count round trip per literal compared and per class checked.
    obj.map(|object| object.bind(py))
}

/// The constant behind a [`Schema::Literal`].
fn const_at<'a, 'py>(
    ctx: Ctx<'a>,
    index: ConstIx,
    py: Python<'py>,
) -> Option<&'a Bound<'py, PyAny>> {
    pool_slot(ctx, index.get(), py)
}

/// The class behind a [`Schema::Instance`].
fn class_at<'a, 'py>(
    ctx: Ctx<'a>,
    index: ClassIx,
    py: Python<'py>,
) -> Option<&'a Bound<'py, PyAny>> {
    pool_slot(ctx, index.get(), py)
}

/// The operand behind a comparison or multiple-of constraint.
fn operand_at<'a, 'py>(
    ctx: Ctx<'a>,
    index: OperandIx,
    py: Python<'py>,
) -> Option<&'a Bound<'py, PyAny>> {
    pool_slot(ctx, index.get(), py)
}

/// The callable behind a [`Constraint::Predicate`](valgebra_core::Constraint::Predicate).
fn predicate_at<'a, 'py>(
    ctx: Ctx<'a>,
    index: PredIx,
    py: Python<'py>,
) -> Option<&'a Bound<'py, PyAny>> {
    pool_slot(ctx, index.get(), py)
}

/// Decide whether `value` is a member of `schema`'s set, the membership
/// predicate of [Cas24, Def. 3] with a stop as a third answer.
///
/// In explain mode a [`Violation`] is pushed into `out` for every independent
/// failure and `path` accumulates the location of the current value; in fast
/// mode nothing is allocated. The returned bool is authoritative: it is the same
/// answer `is_valid` and `validate` report.
pub(crate) fn member(schema: &Schema, value: &Value<'_, '_>, frame: &mut Frame<'_, '_>) -> bool {
    let ctx = frame.ctx;
    // A fatal interpreter signal recorded earlier in the walk unwinds the whole
    // traversal: every remaining node reports a non-member at once, so a large
    // value stops promptly instead of finishing the walk after a KeyboardInterrupt.
    if ctx.state.signals.fatal_seen.get() {
        return false;
    }
    // One level of the walk is one native stack frame, so the walk counts its own
    // levels rather than trusting the value to be shallow. A recursive definition
    // unfolds once per level of the value and descends its whole body each time,
    // so the frames a value demands are the product of the two construction
    // bounds; the counter bounds that product, and a value that reaches it is
    // refused the way an over-deep one already is.
    let Some(_level) = ctx.descend() else {
        record_stop(RECURSION_LIMIT, ctx);
        if ctx.mode.explains() {
            frame.out.push(Violation {
                code: RECURSION_LIMIT.as_str(),
                path: frame.path.clone(),
                // The walk refuses a level past its bound, or, on PyPy, one the
                // interpreter's stack has no room for, which it can meet first.
                // The bound counts the walk's levels, which a recursive body
                // spends several of per level of the value, so the label names
                // the value's own depth beside it: 128 lists around an `int`
                // spend the 384 levels.
                expected: if ctx.state.depth.get() >= MAX_WALK_DEPTH {
                    format!(
                        "a value the walk checks within {MAX_WALK_DEPTH} levels of descent, \
                         which run out {} levels into the value",
                        PathSegment::steps(frame.path)
                    )
                } else {
                    "a value the thread's stack has room to walk".to_owned()
                },
                value_summary: summarize_value(value, ctx),
            });
        }
        return stopped(ctx.mode);
    };
    match schema {
        Schema::Anything(_) => true,
        // Bottom admits nothing.
        Schema::Nothing => admit(false, schema, value, frame),
        Schema::SelfRef(_) => unresolved(value, frame),
        Schema::NoneType => admit(value.is_none(), schema, value, frame),
        Schema::Bool => admit(value.is_bool(), schema, value, frame),
        // bool subclasses int, so True/False are ints: Bool is a subset of Int.
        Schema::Int => admit(value.is_int(), schema, value, frame),
        Schema::Float => admit(value.is_float(), schema, value, frame),
        Schema::Str => admit(value.is_str(), schema, value, frame),
        Schema::Bytes => admit(value.is_bytes(), schema, value, frame),
        Schema::Literal(index) => check_literal(*index, value, frame),
        Schema::Seq { container, shape } => check_seq(*container, shape, value, frame),
        Schema::Coll { container, element } => match container {
            CollKind::Set => check_set(element, value, frame),
            CollKind::FrozenSet => check_frozenset(element, value, frame),
        },
        Schema::KeyedMap { fields, defaults } => {
            check_keyed_map_apart(fields, defaults, value, frame)
        }
        Schema::Union(members) => check_union(members, value, frame),
        Schema::Intersection(members) => {
            if ctx.index.leaves.is_some()
                && let Some(admitted) = told_as_a_leaf(schema, value, frame)
            {
                return admitted;
            }
            check_intersection(members, value, frame)
        }
        Schema::Complement(inner) => {
            if ctx.index.leaves.is_some()
                && let Some(admitted) = told_as_a_leaf(schema, value, frame)
            {
                return admitted;
            }
            check_complement(inner, value, frame)
        }
        Schema::Instance(index) => check_instance(*index, value, frame),
        Schema::AttrRecord { fields } => check_attr_record(fields, value, frame),
        Schema::Refine { base, constraints } => {
            if ctx.index.leaves.is_some()
                && matches!(**base, Schema::Int | Schema::Float)
                && let Some(admitted) = told_as_a_leaf(schema, value, frame)
            {
                return admitted;
            }
            check_refine(base, constraints, value, frame)
        }
        // Every definition entered is counted, and once a node has armed the
        // memo one it may remember is answered there ([`remembered_ref`]).
        // The question is asked here rather than in `check_ref`, which stays
        // the walk of the definition alone: held there, it would make
        // `check_ref` a call the profile-guided build keeps out of `member`,
        // and lay out `member` around the call, which the profiled shape of a
        // list nested twenty-five deep, which enters no definition, reads as
        // 3.6% more.
        //
        // A definition read as a tree of scalars is answered by a Python
        // value's types where a fast walk keeps nothing ([`tree_member`]),
        // which enters the definition where it answers. Two tests here and the
        // rest out of line, since a reference in a validator with no reading,
        // or one the reading declines, pays what this arm carries.
        Schema::Ref(id) => {
            if ctx.index.has_readings()
                && let Value::Py(_) = value
                && let Some(admitted) = tree_member(*id, schema, value, frame)
            {
                return admitted;
            }
            if ctx.state.memo.enter() && ctx.index.memo.remembers(*id) {
                return remembered_ref(*id, value, frame);
            }
            check_ref(*id, value, frame)
        }
    }
}

/// What `schema`, a refinement, a meet or a complement, answers for `value` where it is a
/// leaf the validator holds the plan of ([`leaf_alone`]). Out of line, and called where the
/// validator holds a plan: a validator holding none pays the one test at each such node. It
/// takes the frame, since a context handed on by value is copied at every [`member`].
#[inline(never)]
fn told_as_a_leaf(schema: &Schema, value: &Value<'_, '_>, frame: &Frame<'_, '_>) -> Option<bool> {
    leaf_alone(frame.ctx.index.leaf_node(schema)?, value, frame.ctx)
}

/// What a scan over a container the walk does not own produced.
///
/// A container can change while it is being read: membership runs arbitrary
/// Python at every entry — a predicate, an `__eq__`, an `isinstance` hook — and a
/// free-threaded interpreter lets another thread write to it meanwhile. The scan
/// therefore has a third outcome beside "walked it all" and "stopped early".
enum Scan {
    /// Every entry was visited.
    Complete,
    /// The visitor stopped the scan before the end.
    Stopped,
    /// The container could not be read to the end, so there is no reading of its
    /// contents to answer from. Membership reports a non-member and names the
    /// mutation rather than answering from the part it managed to see.
    Unreadable,
}

/// The code and message a value that changed under the walk reports.
///
/// valgebra-coined, because it describes a failure of the *check* rather than of
/// the value: nothing about the value's contents was decided. Two shapes reach
/// it — a container whose entries move while they are being read, and a value
/// whose two readings disagree because something it runs is not a function of
/// the value.
const MUTATED_CODE: Code = MUTATED_DURING_VALIDATION;
const MUTATED_EXPECTED: &str = "a value that does not change while it is checked";

/// Record that a container changed under the walk, and report a non-member.
fn mutated(value: &Value<'_, '_>, frame: &mut Frame<'_, '_>) -> bool {
    let ctx = frame.ctx;
    record_move(ctx);
    if ctx.mode.explains() {
        frame.out.push(Violation {
            code: MUTATED_CODE.as_str(),
            path: frame.path.clone(),
            expected: MUTATED_EXPECTED.to_owned(),
            value_summary: summarize_value(value, ctx),
        });
    }
    false
}

/// Cap on how many branches the closest-branch error probe re-walks. The
/// membership decision has already scanned every branch to confirm non-matching;
/// this bounds the *second*, explain-mode pass so building the error for a
/// pathologically wide union (a large `Literal[...]`, say) stays linear in the
/// cap rather than the branch count. Beyond the cap the report falls back to the
/// union summary. Error-path only — the membership result is never affected.
const CLOSEST_BRANCH_PROBE_LIMIT: usize = 64;

/// The most labels a union's `expected` names before it truncates.
///
/// A separate bound from the probe above, on a separate quantity. The probe
/// bounds how many branches are *walked*, which costs a descent each; this
/// bounds how many labels are *named*, which costs a string. They are not the
/// same count even for one union: the label pass flattens a nested union, and
/// `Literal[...]` is a union of its constants, so two branches can yield a
/// hundred labels.
const UNION_LABEL_LIMIT: usize = 64;

/// The branch labels of a union, collected until the limit and no further.
struct BranchLabels {
    rendered: Vec<String>,
    truncated: bool,
    /// Whether a label joins a meet's members with `and`, which the `not` of a
    /// complement around it would otherwise read as applying to the first.
    joined: bool,
}

impl BranchLabels {
    fn new() -> Self {
        Self {
            rendered: Vec::new(),
            truncated: false,
            joined: false,
        }
    }

    /// Take `label` unless the limit is reached, in which case record that the
    /// list is short rather than growing it.
    fn push(&mut self, label: String) {
        if self.rendered.len() < UNION_LABEL_LIMIT {
            self.rendered.push(label);
        } else {
            self.truncated = true;
        }
    }

    /// Whether the list holds as many labels as it names. A branch reached past
    /// that point marks it short and renders nothing, since what it rendered
    /// would be dropped, and a literal's label is the `repr` of a constant,
    /// which is code a caller wrote.
    fn is_full(&mut self) -> bool {
        let full = self.rendered.len() >= UNION_LABEL_LIMIT;
        self.truncated |= full;
        full
    }

    fn render(&self) -> String {
        let joined = self.rendered.join(", ");
        if self.truncated {
            format!("one of: {joined}, ...")
        } else {
            format!("one of: {joined}")
        }
    }
}

/// What names a union's branches: the walk's context, and whether a part of the text is one
/// the caller's code answers, so the next refusal may read another.
struct Naming<'a, 'py> {
    ctx: Ctx<'a>,
    py: Python<'py>,
    asked_the_caller: Cell<bool>,
}

impl<'a, 'py> Naming<'a, 'py> {
    fn new(ctx: Ctx<'a>, py: Python<'py>) -> Self {
        Self {
            ctx,
            py,
            asked_the_caller: Cell::new(false),
        }
    }

    /// Note the `repr` of `object`, a constant or a bound: the interpreter's for a builtin
    /// scalar, and any other's its class's. An integer past a machine word is read as the
    /// caller's too, since its text turns on the interpreter's digit limit, which a caller sets.
    fn reads(&self, object: &Bound<'_, PyAny>) {
        let past_a_word =
            object.is_exact_instance_of::<PyInt>() && object.extract::<i64>().is_err();
        if past_a_word || !(object.is_none() || is_builtin_scalar(object)) {
            self.asked_the_caller.set(true);
        }
    }

    /// Note the name of `predicate`: a function's is stored in it, and any other callable's
    /// class answers for it.
    fn calls(&self, predicate: &Bound<'_, PyAny>) {
        if !predicate.is_exact_instance_of::<PyFunction>() {
            self.asked_the_caller.set(true);
        }
    }

    /// The name of the class at `index`: stored in a class `type` made, and any other's
    /// metaclass's to answer.
    fn class(&self, index: ClassIx, schema: &Schema) -> String {
        if !class_at(self.ctx, index, self.py).is_some_and(made_by_type) {
            self.asked_the_caller.set(true);
        }
        class_name(index, schema, self.ctx, self.py)
    }
}

/// Name `schema` the way it names itself when it is the only thing that failed.
///
/// [`Schema::expected`] gives a node's *kind*, which is the least informative
/// thing about a literal or an instance: a union of permitted strings joined by
/// kind reads `one of: literal, literal`. The concrete name needs the pool, and
/// the pool lives in this crate, so the rendering does too and the core keeps
/// the kind as the fallback for every node with nothing better to say.
///
/// A nested union contributes its members rather than itself, because
/// `Literal[...]` builds one: without this, a single-constant `Literal` names
/// itself `union`. A reference contributes the definition's, for the same
/// reason: `recursive(...)` is a `Ref`, and its bare kind is the word `value`.
///
/// `unfolded` bounds the references followed, so a definition naming another
/// names a depth of them rather than running forever. The bound is small
/// because a label is prose: past it the node's own kind is the honest answer.
fn push_branch_label(schema: &Schema, naming: &Naming<'_, '_>, out: &mut BranchLabels) {
    push_branch_label_within(schema, naming, out, 0);
}

/// How many references a branch label follows before naming the node's kind.
const MAX_LABEL_UNFOLDS: u32 = 4;

fn push_branch_label_within(
    schema: &Schema,
    naming: &Naming<'_, '_>,
    out: &mut BranchLabels,
    unfolded: u32,
) {
    let (ctx, py) = (naming.ctx, naming.py);
    if out.is_full() {
        return;
    }
    match schema {
        Schema::Union(members) => {
            for member in members.iter() {
                push_branch_label_within(member, naming, out, unfolded);
            }
        }
        // What a complement excludes, which is what it says when it is the only
        // thing that failed: `not str` rather than the word `complement`.
        Schema::Complement(inner) => out.push(complement_label(inner, naming, unfolded)),
        // The definition's own branches. A reference is the node `recursive`
        // builds, and its kind alone tells a reader nothing about what it admits.
        Schema::Ref(id) => match ctx.defs.get(id.get()) {
            Some(body) if unfolded < MAX_LABEL_UNFOLDS => {
                push_branch_label_within(body, naming, out, unfolded + 1);
            }
            _ => out.push(schema.expected().to_owned()),
        },
        Schema::Literal(index) => {
            let label = const_at(ctx, *index, py).map_or_else(
                || schema.expected().to_owned(),
                |c| {
                    naming.reads(c);
                    format!("the literal {}", summarize_in(c, ctx))
                },
            );
            out.push(label);
        }
        Schema::Instance(index) => out.push(naming.class(*index, schema)),
        // A class with declared attributes is a meet of an atom and a record, and
        // the branch names the class the user wrote rather than the algebra's
        // spelling of it. Any other meet names what each member admits.
        Schema::Intersection(members) => match schema.object_class() {
            Some((class, declaration)) if declares_its_kind(class, declaration, ctx, py) => {
                out.push(naming.class(class, schema));
            }
            _ => {
                out.push(meet_label(members, naming, unfolded));
                out.joined = true;
            }
        },
        // A refinement's set is its base and its bounds, as it names itself alone:
        // `int and >= 10`, where the base would call `5` no int.
        Schema::Refine { base, constraints } => {
            let mut label = operand_label(base, naming, unfolded);
            for constraint in constraints.iter() {
                label.push_str(" and ");
                label.push_str(&scalar::constraint_label(constraint, naming));
            }
            out.push(label);
            out.joined = true;
        }
        other => out.push(other.expected().to_owned()),
    }
}

/// Name a meet by what each of its members admits, joined with `and`:
/// `int and not bool`, where the kind alone would say `intersection` and name no
/// set. A member that is itself a union names its branches joined with `or`, in
/// parentheses, so the meet stays one entry of the list it is a branch of.
fn meet_label(members: &[Schema], naming: &Naming<'_, '_>, unfolded: u32) -> String {
    members
        .iter()
        .map(|member| operand_label(member, naming, unfolded))
        .collect::<Vec<_>>()
        .join(" and ")
}

/// Name what a complement excludes by what its inner schema admits: `not the
/// literal 'admin'`, where the inner node's kind would say `not literal` and
/// name no set.
fn complement_label(inner: &Schema, naming: &Naming<'_, '_>, unfolded: u32) -> String {
    format!("not {}", operand_label(inner, naming, unfolded))
}

/// Name `schema` as one operand of the `and` or the `not` around it: its branch
/// labels joined with `or`, in parentheses where there are several or the one
/// joins a meet's members, so `not (int or str)` and `not (int and not bool)`
/// read over the whole of what they name.
fn operand_label(schema: &Schema, naming: &Naming<'_, '_>, unfolded: u32) -> String {
    if scalar_of(schema).is_some() {
        return schema.expected().to_owned();
    }
    let mut labels = BranchLabels::new();
    push_branch_label_within(schema, naming, &mut labels, unfolded);
    let mut joined = labels.rendered.join(" or ");
    if labels.truncated {
        joined.push_str(" or ...");
    }
    if labels.rendered.len() > 1 || labels.joined {
        format!("({joined})")
    } else {
        joined
    }
}

/// Whether the class at `index` declares a member of `declaration`'s kind, which
/// is what lets a branch label name the meet by the class alone.
///
/// The kind and not the member, which `repr` asks of a build of the class: a
/// label is computed on every refused union, where a build per branch would
/// cost more than the walk, and a label names a record by its kind, `object`,
/// so a record of the kind the class declares adds no word the class's name
/// leaves out. A member of another kind does -- `list` beside a class with no
/// declaration, a record beside a named tuple -- and the meet names it.
fn declares_its_kind(index: ClassIx, declaration: &Schema, ctx: Ctx<'_>, py: Python<'_>) -> bool {
    let Some(Ok(ty)) = class_at(ctx, index, py).map(|class| class.cast::<PyType>()) else {
        return false;
    };
    declares_of_kind(ty, declaration).unwrap_or_else(|err| {
        record_if_fatal(err, py, ctx);
        false
    })
}

/// The pooled class's own name, falling back to the node's kind when the pool
/// cannot be read.
fn class_name(index: ClassIx, schema: &Schema, ctx: Ctx<'_>, py: Python<'_>) -> String {
    class_at(ctx, index, py)
        .map_or_else(|| schema.expected().to_owned(), |c| class_label_in(c, ctx))
}

/// Whether this code says the *walk* stopped rather than that a value is outside
/// a set.
///
/// A union summary stands in for branches that did not match, and each of these
/// is something else: the walk ran out of levels, the value contains itself, it
/// moved while it was read, a predicate raised, or the walk met a `recursive`
/// placeholder before its builder returned. Folding one into "this value
/// matched no branch" drops the only sentence that says what to do about it.
fn walk_declined(code: &str) -> bool {
    // A string rather than a [`Code`], because this reads one back *off* a
    // violation the core owns, where a code is the text it carries. The names
    // are the table's either way, which is what keeps the set here from
    // drifting from the set reported.
    [
        RECURSION_LIMIT,
        RECURSION_LOOP,
        MUTATED_DURING_VALIDATION,
        PREDICATE_ERROR,
        UNRESOLVED_RECURSION,
    ]
    .iter()
    .any(|declined| declined.as_str() == code)
}

/// [`check_union`]'s table answer for a parsed value
/// ([`UnionPlan::decide_parsed`](crate::check::index::UnionPlan::decide_parsed)),
/// at a level the union's branches could open, or `None` for the scan.
#[inline(never)]
fn parsed_union_decides(members: &[Schema], json: &JsonValue<'_>, ctx: Ctx<'_>) -> Option<bool> {
    let plan = ctx.index.unions.get(&(members.as_ptr() as usize))?;
    if !ctx.room_for(plan.levels) {
        return None;
    }
    let decided = plan.decide_parsed(json);
    #[cfg(test)]
    if decided.is_some() {
        taken::note(taken::Reading::ParsedLiteral);
    }
    decided
}

/// [`check_union`]'s table answer for a union of patterns listing their words, or of
/// `None` and literals, where the levels its branches open are free, or `None` for the
/// scan: any other union holding a literal begins with one, which [`check_union`] reads
/// itself.
#[inline(never)]
fn listed_union_decides(members: &[Schema], value: &Value<'_, '_>, ctx: Ctx<'_>) -> Option<bool> {
    let object = match value {
        Value::Json(_, json) => return parsed_union_decides(members, json, ctx),
        Value::Py(object) => object,
    };
    let plan = ctx.index.unions.get(&(members.as_ptr() as usize))?;
    if !ctx.room_for(plan.levels) {
        return None;
    }
    let decided = plan.decide_one(object);
    #[cfg(test)]
    if decided.is_some() {
        taken::note(taken::Reading::ListedUnion);
    }
    decided
}

/// Whether a union of `members` may hold a table of its constants
/// ([`UnionPlan`](crate::check::index::UnionPlan)): it begins with a literal, or
/// with a pattern where it holds none, or with `None` and a literal.
fn may_hold_a_table(members: &[Schema]) -> bool {
    matches!(
        members,
        [Schema::Literal(_) | Schema::Refine { .. }, ..]
            | [Schema::NoneType, Schema::Literal(_), ..]
    )
}

/// Whether `value` is a member of some branch, the union clause of the
/// membership predicate [Cas24, Def. 3], read branch by branch until one
/// admits.
///
/// A walk that explains, or that settles a complement's inner walk, reads the
/// branches in [`union_by_mode`]. The two halves are functions of their own, since the
/// lookup of one is a call the registers are saved for and the scan of the other makes
/// none before it decides.
#[inline]
fn check_union(members: &[Schema], value: &Value<'_, '_>, frame: &mut Frame<'_, '_>) -> bool {
    // A union of nothing is `Nothing` in the normal form. Told here, no reading below asks
    // again whether there is a first branch.
    let Some(first) = members.first() else {
        return union_by_mode(members, value, frame);
    };
    if matches!(first, Schema::Literal(_)) {
        literal_union(members, value, frame)
    } else {
        union_past_literals(members, value, frame)
    }
}

/// [`check_union`] of a union that begins with a literal.
///
/// An all-literal union decides an exact `int` or `str` by a single set lookup. Only
/// the membership decision uses it: the explain walk, and every value type the plan does
/// not cover, fall through to the linear scan, which stays the one source of truth for
/// behavior. A plan is built only for a union whose every member is a literal, so a union
/// whose first member is not one has none, and is not looked up. It answers for the branch
/// walks, so it needs the levels a branch would open: at the walk's bound the scan reports
/// the bound, as the explaining walk does. A parsed value's lookup is a call of its own
/// ([`decided_by_a_table`]): made where an object's is, it is a call the table's pointer
/// lives across, and a list of Python records with a literal field reads three
/// instructions a record more where the walk keeps it on the stack.
#[inline]
fn literal_union(members: &[Schema], value: &Value<'_, '_>, frame: &mut Frame<'_, '_>) -> bool {
    let ctx = frame.ctx;
    if ctx.mode != WalkMode::Fast {
        return union_by_mode(members, value, frame);
    }
    let Value::Py(object) = value else {
        return decided_by_a_table(members, value, frame);
    };
    if let Some(plan) = ctx.index.unions.get(&(members.as_ptr() as usize))
        && ctx.room_for(plan.levels)
        && let Some(decided) = plan.decide_one(object)
    {
        return decided;
    }
    scanned(members, value, frame)
}

/// [`check_union`] of a union that begins with no literal: read by its table where the
/// validator holds one a union beginning as this one does may answer from, and by the scan.
///
/// The table is asked where this walk ends ([`decided_by_a_table`]) and not by a call it
/// goes on from: the scan is inlined into every walk, and what it carries costs the walks
/// that meet no such union.
#[inline]
fn union_past_literals(
    members: &[Schema],
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> bool {
    let ctx = frame.ctx;
    // One comparison and one call for the two walks that are not the plain
    // fast one, so the fast walk's scan below pays nothing for either.
    if ctx.mode != WalkMode::Fast {
        return union_by_mode(members, value, frame);
    }
    if ctx.index.tables_past_literals
        && matches!(
            members,
            [
                Schema::KeyedMap { .. } | Schema::Refine { .. } | Schema::Intersection(_),
                ..
            ] | [Schema::NoneType, Schema::Literal(_), ..]
        )
    {
        return decided_by_a_table(members, value, frame);
    }
    scanned(members, value, frame)
}

/// [`check_union`] of a union that may hold a table of its constants, read there where
/// the table settles `value` and by the scan where it does not.
///
/// A union of literals comes here for a parsed string or machine integer: that lookup made
/// where an object's is, it is a call the table's pointer lives across, and a list of
/// Python records with a literal field reads three instructions a record more where the
/// walk keeps it on the stack. Any other union a table answers begins with a record, with
/// a rule or a meet that may narrow one (`in_its_records`), with a pattern, or with
/// `None` before a literal, in a validator that holds such a table ([`tabled_member`]).
#[inline(never)]
fn decided_by_a_table(
    members: &[Schema],
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> bool {
    #[cfg(test)]
    taken::note(taken::Reading::TableAsked);
    let decided = if let (Some(Schema::Literal(_)), Value::Json(_, json)) = (members.first(), value)
    {
        parsed_union_decides(members, json, frame.ctx)
    } else {
        tabled_member(members, value, frame)
    };
    match decided {
        Some(admitted) => admitted,
        None => past_the_tables(members, value, frame),
    }
}

/// [`check_union`] of a union no table settles `value` for: by its plan where it is a leaf
/// ([`leaf_alone`]), and by the scan. A call of its own, so a union its table answers saves
/// no register for the scan.
#[inline(never)]
fn past_the_tables(members: &[Schema], value: &Value<'_, '_>, frame: &mut Frame<'_, '_>) -> bool {
    if let Some(plan) = frame.ctx.index.leaf_union(members)
        && let Some(admitted) = leaf_alone(plan, value, frame.ctx)
    {
        return admitted;
    }
    scanned(members, value, frame)
}

/// The branches of a union of `members` read in turn, in a fast walk.
///
/// The scalars a union begins with, where its normal form puts them, are asked first: a
/// type test runs no code, so the signal the walk above read has not moved since. From the
/// first branch a walk decides on, [`a_walked_branch_admits`] reads the rest. Whether the
/// value is an object or a parsed one is asked once: asked a branch, it held what tells a
/// parsed scalar across the loop an object takes.
#[inline]
fn scanned(members: &[Schema], value: &Value<'_, '_>, frame: &mut Frame<'_, '_>) -> bool {
    let node = members.as_ptr() as usize;
    let begins_with_a_scalar = members.first().and_then(scalar_of).is_some();
    if !begins_with_a_scalar || !frame.ctx.room_to_descend() {
        return a_walked_branch_admits(members.iter(), node, value, frame);
    }
    let past_the_scalars = match value {
        Value::Py(object) => past_the_scalars(members, &Value::Py(object)),
        Value::Json(py, json) => past_the_scalars(members, &Value::Json(*py, json)),
    };
    match past_the_scalars {
        None => true,
        Some(left) if left.as_slice().is_empty() => false,
        Some(left) => a_walked_branch_admits(left, node, value, frame),
    }
}

/// `None` where one of the scalars `members` begins with admits `value`, and the branches
/// past them where none does.
#[inline]
fn past_the_scalars<'s>(members: &'s [Schema], value: &Value<'_, '_>) -> Option<Iter<'s, Schema>> {
    let mut branches = members.iter();
    loop {
        let left = branches.clone();
        let Some(kind) = branches.next().and_then(scalar_of) else {
            return Some(left);
        };
        if scalar_admits(kind, value) {
            return None;
        }
    }
}

/// [`scanned`] from the first branch a walk decides on: `branches`, the last of the union
/// whose buffer is at `node`.
///
/// Each is walked in this frame: the walk here is a fast one, which writes neither of the
/// frame's buffers, so a frame of its own per branch would be two buffers built and dropped
/// for nothing. A branch walked after one that entered a definition is walked again
/// ([`member_again`]): the definitions entered are read where the first branch is walked, so
/// a union of scalars reads them nowhere. A class enters none.
///
/// Out of line, since what is kept across a branch's walk would be spilled in every walk
/// the scan is inlined into, the ones that hold no union among them.
#[inline(never)]
fn a_walked_branch_admits(
    mut branches: Iter<'_, Schema>,
    node: usize,
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> bool {
    #[cfg(test)]
    taken::note(taken::Reading::BranchesWalked);
    let ctx = frame.ctx;
    let entered = ctx.state.memo.entered();
    branches.any(|branch| {
        if matches!(branch, Schema::Instance(_)) {
            class_branch(branch, value, frame)
        } else if ctx.state.memo.entered() == entered {
            member(branch, value, frame)
        } else {
            member_again(node, branch, value, frame)
        }
    })
}

/// A union's `branch` that is a class, asked of `value`: an instance the class made is told
/// by its type ([`is_exactly_a`]), and any other value is walked. Out of line, so a union
/// that holds no class pays one test of the branch's tag.
#[inline(never)]
fn class_branch(branch: &Schema, value: &Value<'_, '_>, frame: &mut Frame<'_, '_>) -> bool {
    let ctx = frame.ctx;
    if let (Schema::Instance(index), Value::Py(object)) = (branch, value)
        && ctx.room_to_descend()
        && !ctx.state.signals.fatal_seen.get()
        && class_at(ctx, *index, object.py()).is_some_and(|class| is_exactly_a(object, class))
    {
        #[cfg(test)]
        taken::note(taken::Reading::ClassTold);
        return true;
    }
    member(branch, value, frame)
}

/// [`check_union`] of a union that begins with no literal, read by its table: of the
/// words its patterns list or its constants beside `None` ([`listed_union_decides`]), or
/// of its records' tags ([`tagged_member`]), one lookup where the scan makes one a branch.
#[inline(never)]
fn tabled_member(
    members: &[Schema],
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> Option<bool> {
    if may_hold_a_table(members)
        && let Some(decided) = listed_union_decides(members, value, frame.ctx)
    {
        return Some(decided);
    }
    tagged_member(members, value, frame)
}

/// [`check_union`] read by the union's [`TaggedPlan`], or `None` where it has
/// none, or it cannot say for this value, or the walk is at its bound: the
/// scan reads the union then, as it reports the bound.
#[inline(never)]
fn tagged_member(
    members: &[Schema],
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> Option<bool> {
    let ctx = frame.ctx;
    if !ctx.room_to_descend() {
        return None;
    }
    let plan = ctx.index.tagged.get(&(members.as_ptr() as usize))?;
    Some(match tagged_branch(plan, value, ctx)? {
        Tagged::Branch(position) => members
            .get(position)
            .is_some_and(|record| member(record, value, frame)),
        Tagged::Nothing => false,
    })
}

/// The member of a tagged union `value` may belong to, read off its tag, or
/// `None` where the plan cannot say and the scan reads the union.
///
/// An exact dict alone: its lookup reads the storage, as the record walk does.
/// A lookup that raises is the scan's, which reads it as the record walk does,
/// unless what stopped it is a fatal signal, which is recorded and refuses,
/// since the scan would not see it raised again.
#[expect(
    clippy::inline_always,
    reason = "measured: a call of its own from the deciding walk's reading, \
              which the profile-guided build leaves out of line once the \
              explaining walk reads it too, `is_valid` over a tagged union \
              1.85% more instructions"
)]
#[inline(always)]
fn tagged_branch(plan: &TaggedPlan, value: &Value<'_, '_>, ctx: Ctx<'_>) -> Option<Tagged> {
    let Value::Py(value) = value else {
        return None;
    };
    let dict = value.cast_exact::<PyDict>().ok()?;
    match dict.get_item(plan.key.bind(value.py())) {
        Ok(Some(tag)) => {
            // A tag that is a constant the plan pools is found by its address,
            // before its type is read.
            if let Some(position) = plan.constant_at(tag.as_ptr() as usize) {
                #[cfg(test)]
                taken::note(taken::Reading::PooledTag);
                return Some(Tagged::Branch(position));
            }
            plan.branch(&tag)
        }
        Ok(None) => Some(Tagged::Nothing),
        Err(err) if is_fatal(&err, value.py()) => {
            record_fatal(err, ctx);
            Some(Tagged::Nothing)
        }
        Err(_) => None,
    }
}

/// [`check_union`] in a walk that explains, or that settles a complement's
/// inner walk: out of line, so the fast walk's scan is the whole of the union
/// it inlines.
#[inline(never)]
fn union_by_mode(members: &[Schema], value: &Value<'_, '_>, frame: &mut Frame<'_, '_>) -> bool {
    if frame.ctx.mode.explains() {
        explain_union(members, value, frame)
    } else {
        settled_union(members, value, frame)
    }
}

/// [`check_union`]'s scan in [`WalkMode::Settle`]: the union clause of the
/// membership predicate [Cas24, Def. 3] read in Kleene's strong logic, where a
/// stop is a third answer the predicate does not have. A branch that admits
/// decides the union, whatever another branch answered; a refusal beside one
/// that stopped stops; and only refusals refuse.
///
/// A stop answers `true` in this mode, with its code in the stop cell, so each
/// branch is read with the cell cleared, to tell a member from a stop: the
/// first member answers, and the stops beside it are dropped; a stop is kept
/// and the branches after it are read; a refusal's own stops are dropped with
/// it, since something inside it decided. With no member, the branches' stop
/// is the answer, or a refusal where none stopped. Out of line, so the scan
/// every other walk takes keeps its own size.
#[cold]
#[inline(never)]
fn settled_union(members: &[Schema], value: &Value<'_, '_>, frame: &mut Frame<'_, '_>) -> bool {
    let ctx = frame.ctx;
    let room = ctx.room_to_descend();
    let unread = usize::MAX;
    let mut entered = unread;
    let cell = &ctx.state.signals.stopped;
    let earlier = cell.take();
    let mut stop = None;
    for m in members {
        let admitted = match scalar_member(m, value, ctx, room) {
            Some(admitted) => admitted,
            None if entered == unread => {
                entered = ctx.state.memo.entered();
                member(m, value, frame)
            }
            None if ctx.state.memo.entered() == entered => member(m, value, frame),
            None => member_again(members.as_ptr() as usize, m, value, frame),
        };
        let met = cell.take();
        if admitted {
            match met {
                None => {
                    cell.set(earlier);
                    return true;
                }
                Some(code) => stop = stop.or(Some(code)),
            }
        }
    }
    cell.set(earlier.or(stop));
    stop.is_some()
}

/// Run `walk`, one more member's walk of a node that reads one value by
/// several, armed as [`member_again`] arms it: where an earlier member entered
/// a definition since the node read `entered`, and the node's members reach a
/// remembered definition in common.
///
/// For the explaining union, whose walks are not one call each: a record
/// branch's deciding pass, and a branch explained into a buffer of its own.
fn again<R>(node: usize, entered: usize, ctx: Ctx<'_>, walk: impl FnOnce() -> R) -> R {
    if ctx.state.memo.entered() != entered && ctx.index.memo.shares(node) {
        ctx.state.memo.armed(walk)
    } else {
        walk()
    }
}

/// Walk one more member of a node that reads `value` by several, after an
/// earlier member entered a definition: with the memo armed where the node's
/// members reach a remembered definition in common, so what this one walks
/// is kept for the next, and found where the earlier one kept it.
///
/// `node` is the address of the node's member or clause buffer, which is
/// what the plan keys a shared node by. Out of line: a node walks a second
/// member only where the first refused, or, in a meet, admitted.
#[cold]
#[inline(never)]
pub(super) fn member_again(
    node: usize,
    schema: &Schema,
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> bool {
    let ctx = frame.ctx;
    if ctx.index.memo.shares(node) {
        ctx.state.memo.armed(|| member(schema, value, frame))
    } else {
        member(schema, value, frame)
    }
}

/// Decide a union **and** explain it in one walk of each branch.
///
/// Asked separately -- a fast pass over every branch to decide membership,
/// then, on failure, a probe walking every branch again in explain mode to find
/// the closest one -- the two questions would be quadratic in the depth of the
/// value. Each pass is linear in the subtree, and the probe's walk reaches the
/// next union one level down, which would do the same thing to the subtree
/// below *it*.
///
/// A branch walked in explain mode already answers both: it returns whether it
/// matched, and it reports what failed if it did not. Asking once makes the
/// recursion linear, and keeps the walk a second question would throw away.
///
/// A value the union admits is answered before any of that: every branch is
/// decided before any is explained, so a member builds no report and runs no
/// `__repr__`.
///
/// A record is the exception, because its walk is two passes already: one
/// that decides and one that explains, resuming where the first stopped
/// ([`Decided`]). The union asks each record branch's deciding pass with the
/// other branches and explains one of them, [`chosen_record`]: explaining each
/// walked the levels below once per branch.
fn explain_union(members: &[Schema], value: &Value<'_, '_>, frame: &mut Frame<'_, '_>) -> bool {
    match members.first() {
        Some(Schema::KeyedMap { .. } | Schema::Refine { .. } | Schema::Intersection(_))
            if !frame.ctx.index.tagged.is_empty() =>
        {
            explain_past_the_tag(members, value, frame)
        }
        _ => explain_past_one_test(members, value, frame),
    }
}

/// What a union's branches answered before any is walked for a report.
struct Asked<'s> {
    /// Where the walk stood in the definitions it had entered before any of them was
    /// asked, which arms each walk after one that entered another ([`again`]).
    entered: usize,
    /// How many branches, from the first on, were asked what they answer without a walk.
    /// None is asked again, since a class may answer `isinstance` with code of its own.
    branches: usize,
    /// A bit for each of those a walk decides: every other refused.
    walked: u64,
    /// The branch the value's tag names, and how it refused the value.
    named: Option<(usize, Refused<'s>)>,
}

impl Asked<'_> {
    /// No branch asked yet.
    fn nothing(ctx: Ctx<'_>) -> Self {
        Self {
            entered: ctx.state.memo.entered(),
            branches: 0,
            walked: 0,
            named: None,
        }
    }
}

/// [`explain_union`] of a union a table of tags may decide ([`TaggedPlan`]): the record
/// the tag names is decided first, and one that admits the value answers for the union,
/// as the deciding walk reads it. Out of line, so any other union pays no frame for it.
#[inline(never)]
fn explain_past_the_tag(
    members: &[Schema],
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> bool {
    #[cfg(test)]
    taken::note(taken::Reading::TagFirst);
    let ctx = frame.ctx;
    let node = members.as_ptr() as usize;
    let mut asked = Asked::nothing(ctx);
    if let Some(plan) = ctx.index.tagged.get(&node) {
        match named_record_decided(plan, members, value, node, asked.entered, ctx) {
            ControlFlow::Break(()) => return true,
            ControlFlow::Continue(refused) => asked.named = refused,
        }
    }
    explain_the_walked(members, value, &mut asked, frame)
}

/// [`explain_union`] of any other union: every branch is asked what it answers without a
/// walk ([`decided_quietly`]), and where one alone is left, it is the union's answer.
///
/// A value is outside every atom of another kind than its own [FCB08, Lem. 6.21], so the
/// branches its kind or its class tells apart from it are refused by that test, and the
/// value is in the union exactly where it is in one of the others. Left alone, as `T` is in
/// `T | None` and in a union of two classes, that one is walked once, in the caller's mode,
/// and what a report needs is built only where it refuses ([`refused_alone`]).
#[inline(never)]
fn explain_past_one_test(
    members: &[Schema],
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> bool {
    #[cfg(test)]
    taken::note(taken::Reading::OneTestFirst);
    let ctx = frame.ctx;
    let entered = ctx.state.memo.entered();
    let probed = members.get(..CLOSEST_BRANCH_PROBE_LIMIT).unwrap_or(members);
    // The branches a walk decides, one bit each.
    let mut walked = 0_u64;
    for (position, branch_schema) in probed.iter().enumerate() {
        match decided_quietly(branch_schema, value, ctx) {
            Some(true) => return true,
            Some(false) => {}
            None => walked |= 1 << position,
        }
    }
    if walked.is_power_of_two()
        && probed.len() == members.len()
        && let Some(alone) = members.get(walked.trailing_zeros() as usize)
        && tells_its_own_failure(alone, members, value)
    {
        #[cfg(test)]
        taken::note(taken::Reading::LoneBranch);
        // A fatal signal a branch raised while it was asked unwinds the walk.
        if ctx.state.signals.fatal_seen.get() {
            return false;
        }
        let mut branch = Vec::new();
        let mut explaining = Frame::new(&mut *frame.path, &mut branch, ctx);
        return member(alone, value, &mut explaining)
            || refused_alone(members, branch, value, frame);
    }
    let mut asked = Asked {
        entered,
        branches: probed.len(),
        walked,
        named: None,
    };
    explain_the_walked(members, value, &mut asked, frame)
}

/// Whether what a union reports of a refused `value` is what `alone`, the one branch of
/// `members` left to a walk, reports of it, or the union's own label: the union's tags tell
/// nothing ([`read_the_tags`]), and the branch's failure is not one the label holds
/// ([`fails_where_it_stands`]), which is decided before it is explained.
///
/// A value that is no dict has no tag. Of a dict, the one record of a union is reported
/// whatever its tag says; a meet beside it may hold another, which its class refused.
fn tells_its_own_failure(alone: &Schema, members: &[Schema], value: &Value<'_, '_>) -> bool {
    if matches!(value, Value::Py(object) if object.is_instance_of::<PyDict>()) {
        return matches!(alone, Schema::KeyedMap { .. })
            && !members
                .iter()
                .any(|member| matches!(member, Schema::Intersection(_)));
    }
    !fails_where_it_stands(alone, &mut { CLOSEST_BRANCH_PROBE_LIMIT })
}

/// The refusal of a union whose other branches are refused where it stands, by the one that
/// is left, which reported `branch`: that report where it lies inside the value or says the
/// walk stopped, and the union's label where neither.
#[cold]
#[inline(never)]
fn refused_alone(
    members: &[Schema],
    branch: Vec<Violation>,
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> bool {
    let is_its_own =
        |first: &Violation| first.path.len() > frame.path.len() || walk_declined(first.code);
    if branch.first().is_some_and(is_its_own) {
        keep_the_report(branch, frame);
    } else {
        refused_naming(union_text(members, frame.ctx, value.py()), value, frame);
    }
    false
}

/// Report the failures of the branch a refused union chose. A fail-fast walk recorded one
/// violation, the one the full walk leads with; a full walk recorded every one, and all are
/// reported.
fn keep_the_report(branch: Vec<Violation>, frame: &mut Frame<'_, '_>) {
    let reported = if frame.ctx.mode.stops_at_first() {
        1
    } else {
        branch.len()
    };
    frame.out.extend(branch.into_iter().take(reported));
}

/// [`explain_union`] of a value `asked` left to more than one branch, or to one whose
/// failure the value's tags or the union's label may tell. Out of line: a value admitted
/// before it pays nothing for the frame a report needs.
#[inline(never)]
fn explain_the_walked<'s>(
    members: &'s [Schema],
    value: &Value<'_, '_>,
    asked: &mut Asked<'s>,
    frame: &mut Frame<'_, '_>,
) -> bool {
    #[cfg(test)]
    taken::note(taken::Reading::UnionReport);
    let ctx = frame.ctx;
    // The *closest* branch -- the one that descended furthest into the value
    // before failing -- is reported, rather than every branch. "Furthest" is the
    // path depth, past the union's own location, of the branch's first failure,
    // the one its walk records first. Where no branch makes progress (`int |
    // str` against a float, say) a single union error stands for all of them.
    //
    // Each branch is walked in the caller's mode. A fail-fast walk stops at the
    // first failure, which is all the choice reads, so a fail-fast report costs
    // what a fail-fast walk of each branch costs rather than the size of the
    // value; a full report walks each branch whole, and both modes choose the
    // same branch, so the one failure fail-fast keeps is the one the full report
    // leads with. This runs only where a value is being explained.
    let base_depth = frame.path.len();
    let Some(mut refused) = refused_branches(members, value, asked, ctx) else {
        return true;
    };
    // A fatal signal a branch raised while it was decided unwinds the walk
    // before any branch is explained.
    if ctx.state.signals.fatal_seen.get() {
        return false;
    }
    // The record branch the value's tags choose, whose place in the union the
    // report of a tag every record refuses takes.
    let tags = read_the_tags(members, &refused, value, frame);
    let (told, refused_there, mut outside) = match tags {
        Some(tags) => (Some(tags.at), tags.refused_there, tags.report),
        None => (None, 0, None),
    };
    // A branch past the probe, or one a class beside its record refused, was
    // decided and not kept, so it is explained from its first field.
    if let Some(at) = told
        && !refused.iter().any(|(kept, _)| *kept == at)
        && let Some(branch) = members.get(at)
    {
        refused.push((
            at,
            match branch {
                Schema::KeyedMap { fields, defaults } => {
                    Refused::Record(fields, defaults, Decided::default())
                }
                _ => Refused::Pending(branch),
            },
        ));
    }
    let chosen = told.or_else(|| chosen_record(&refused));
    // The branch whose first failure lies furthest past the union's location,
    // in levels of the value. A path longer than the location's goes at least
    // one level past it, since a key's mark, which is no level, follows its
    // key. How far is counted only between two branches that both went past:
    // a union with one such branch reads no path, so a refusal under a union at
    // every level is not counted at each of them.
    let mut best: Option<Vec<Violation>> = None;
    let progress = |branch: &[Violation]| {
        branch
            .first()
            .and_then(|v| v.path.get(base_depth..))
            .map_or(1, |past| PathSegment::steps(past).max(1))
    };
    // The first branch the walk could not answer for at the union's own
    // location, kept aside. A branch that ran out of levels, found the value
    // inside itself, or raised inside a predicate has not said "this value is
    // not a member" -- it has said the walk stopped -- and the progress rule
    // would fold a failure at the location into a summary and drop the reason.
    let mut declined: Option<Vec<Violation>> = None;
    // Each branch explained is one more of the union's, armed as the deciding
    // scan arms it ([`again`]).
    let node = members.as_ptr() as usize;
    let entered = ctx.state.memo.entered();
    for (at, walked) in refused {
        let branch = match walked {
            // A branch the tag is outside of, whatever else it holds.
            _ if told.is_some_and(|told| told != at) && refused_there & (1 << at) != 0 => continue,
            _ if told == Some(at) && outside.is_some() => outside.take().unwrap_or_default(),
            // Told by the union's own error, unless the tag names the branch.
            Refused::Named(..) if told != Some(at) => continue,
            Refused::Named(_, Some(rule)) => {
                let mut branch = Vec::new();
                let mut explaining = Frame::new(&mut *frame.path, &mut branch, ctx);
                refused_by_predicate(rule, value, &mut explaining);
                branch
            }
            Refused::Alone(branch_schema)
            | Refused::Pending(branch_schema)
            | Refused::Named(branch_schema, None) => {
                let mut branch = Vec::new();
                let mut explaining = Frame::new(&mut *frame.path, &mut branch, ctx);
                if again(node, entered, ctx, || {
                    member(branch_schema, value, &mut explaining)
                }) {
                    // The branch left alone is decided by this walk. Any other has refused
                    // the value, which answers two ways where this walk admits it, as a
                    // record's does ([`record_explained`]).
                    if matches!(walked, Refused::Alone(_)) {
                        return true;
                    }
                    mutated(value, &mut explaining);
                }
                branch
            }
            Refused::Record(..) if told.is_none() && Some(at) != chosen => continue,
            Refused::Record(fields, defaults, decided) => {
                let mut branch = Vec::new();
                let mut explaining = Frame::new(&mut *frame.path, &mut branch, ctx);
                record_explained(fields, defaults, value, &mut explaining, &decided);
                branch
            }
        };
        let Some(first) = branch.first() else {
            continue;
        };
        // A rule over the record the tag names refuses at the union's own
        // location, having got as far as the tag.
        if first.path.len() <= base_depth && told != Some(at) {
            if declined.is_none() && walk_declined(first.code) {
                declined = Some(branch);
            }
            continue;
        }
        // The furthest is kept, and on a tie the branch the tag names, or the
        // earliest.
        best = match best {
            Some(held) => match progress(&held).cmp(&progress(&branch)) {
                Ordering::Equal if told == Some(at) => Some(branch),
                Ordering::Less => Some(branch),
                Ordering::Equal | Ordering::Greater => Some(held),
            },
            None => Some(branch),
        };
    }
    if let Some(branch) = best.or(declined) {
        keep_the_report(branch, frame);
    } else {
        refused_naming(union_text(members, ctx, value.py()), value, frame);
    }
    false
}

/// What a refusal by the union of `members`, a node of the validator's schema, names it by.
///
/// The text says what the schema holds and nothing of the value, so it is written at the
/// first refusal and copied at each one after ([`RefusalTexts`](crate::check::index::RefusalTexts)),
/// where no part of it is the caller's code to answer: a refusal by a union of eight patterns
/// writes their texts once a validator and not once a value. A constant's own `repr`, and the
/// name a metaclass or a callable object gives, are asked at every refusal ([`Naming`]).
fn union_text(members: &[Schema], ctx: Ctx<'_>, py: Python<'_>) -> String {
    let node = members.as_ptr() as usize;
    if let Some(text) = ctx.index.texts.held(node, py) {
        return text;
    }
    let naming = Naming::new(ctx, py);
    let text = named_afresh(members.iter(), &naming);
    // A signal the naming met unwinds the walk, and the text it left says so.
    if !naming.asked_the_caller.get() && !ctx.state.signals.fatal_seen.get() {
        ctx.index.texts.keep(node, &text, py);
    }
    text
}

/// The text naming each of `members` as it names itself.
fn named_afresh<'s>(members: impl Iterator<Item = &'s Schema>, naming: &Naming<'_, '_>) -> String {
    let mut labels = BranchLabels::new();
    for member in members {
        push_branch_label(member, naming, &mut labels);
    }
    labels.render()
}

/// `value`'s refusal by a union of `members` gathered from several nodes, naming each as it
/// names itself.
fn refused_as_a_union<'s>(
    members: impl Iterator<Item = &'s Schema>,
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) {
    let expected = named_afresh(members, &Naming::new(frame.ctx, value.py()));
    refused_naming(expected, value, frame);
}

/// `value`'s refusal by the union `expected` names.
fn refused_naming(expected: String, value: &Value<'_, '_>, frame: &mut Frame<'_, '_>) {
    frame.out.push(Violation {
        code: UNION_ERROR.as_str(),
        path: frame.path.clone(),
        expected,
        value_summary: summarize_value(value, frame.ctx),
    });
}

/// The branches of a union that refuse `value`, each with its position and in
/// branch order, for a report to choose among, or `None` where one admits it.
///
/// Every branch is decided before any is explained, so a value the union
/// admits builds no report: explaining a branch renders the value, which runs
/// its `__repr__`, so with the branches explained in turn a member whose
/// matching branch comes after a list, a meet or a named tuple would run it --
/// and raise for a member where that `__repr__` raises. Each branch is asked
/// first what it answers without a walk ([`decided_quietly`]). A branch left
/// unanswered is walked: a record by its own deciding pass, which keeps where
/// it stopped, any other on the fast path -- except where it is the only one,
/// which deciding first protects no other branch from. That one is explained
/// once, as the branch it is: decided first and then explained, a union over a
/// recursive branch, `int | list[T]`, would walk the levels below it twice for
/// every level it explained, so a refused chain would cost the square of its
/// depth.
///
/// A branch the union's own error tells of ([`Refused::Named`]) is not explained: a
/// predicate asked of `value` itself is called once where it refuses, and one that raises
/// twice, the second time for what it raised. No level lies below a branch of tests of the
/// value ([`fails_where_it_stands`]), so the only one is decided first as well.
fn refused_branches<'s>(
    members: &'s [Schema],
    value: &Value<'_, '_>,
    asked: &mut Asked<'s>,
    ctx: Ctx<'_>,
) -> Option<Vec<(usize, Refused<'s>)>> {
    const _: () = assert!(CLOSEST_BRANCH_PROBE_LIMIT <= u64::BITS as usize);
    let node = members.as_ptr() as usize;
    let entered = asked.entered;
    let mut walked = asked.walked;
    let mut named = asked.named.take();
    let probed = members.get(..CLOSEST_BRANCH_PROBE_LIMIT).unwrap_or(members);
    // The probed branches a walk decides, one bit each.
    for (position, branch_schema) in probed.iter().enumerate().skip(asked.branches) {
        match decided_quietly(branch_schema, value, ctx) {
            Some(true) => return None,
            Some(false) => {}
            None => walked |= 1 << position,
        }
    }
    let is_a_dict = matches!(value, Value::Py(object) if object.is_instance_of::<PyDict>());
    // One bit: one branch a walk decides, and none past the probe.
    let first = walked.trailing_zeros() as usize;
    if walked.is_power_of_two()
        && probed.len() == members.len()
        && let Some(alone) = probed.get(first)
        && (is_a_dict || !fails_where_it_stands(alone, &mut { CLOSEST_BRANCH_PROBE_LIMIT }))
    {
        return Some(vec![(first, Refused::Alone(alone))]);
    }
    let mut refused = Vec::new();
    for (position, branch_schema) in members.iter().enumerate() {
        if position >= CLOSEST_BRANCH_PROBE_LIMIT {
            // Past the probe's width the branch is asked the cheap question
            // only: a union this wide reports the closest of the branches
            // already walked, and the rest merely decide membership. The record
            // the tag named has refused already.
            if named.take_if(|(at, _)| *at == position).is_some() {
                continue;
            }
            if again(node, entered, ctx, || {
                member(branch_schema, value, &mut Unwritten::default().frame(ctx))
            }) {
                return None;
            }
            continue;
        }
        if walked & (1 << position) == 0 {
            continue;
        }
        // The branch the tag named was decided first, and is not again.
        let branch = if let Some((_, kept)) = named.take_if(|(at, _)| *at == position) {
            kept
        } else {
            refused_branch(branch_schema, value, node, entered, ctx)?
        };
        // A dict's are kept, since a report reads which of them may hold its tags
        // ([`read_the_tags`]), and `~{"v": str}` may.
        if is_a_dict || !matches!(branch, Refused::Named(..)) {
            refused.push((position, branch));
        }
    }
    Some(refused)
}

/// Decide `branch` of a union, one a walk decides, and tell how it refused `value` for the
/// report to read, or `None` where it admits it.
///
/// A record is decided by its own deciding pass, which keeps where it stopped, in the level
/// [`member`] would open for it, held for the pass alone; where none is free it is walked
/// whole, and reports the bound. Any other is walked on the fast path, and is one the
/// union's error tells ([`Refused::Named`]) only where its walk did not stop, since a stop
/// is what a report names in the union's place.
#[expect(
    clippy::inline_always,
    reason = "measured: a call a branch from the scan reads 3.6% more instructions on a \
              value a union of two lists admits, and 1.2% more on a tagged record's"
)]
#[inline(always)]
fn refused_branch<'s>(
    branch: &'s Schema,
    value: &Value<'_, '_>,
    node: usize,
    entered: usize,
    ctx: Ctx<'_>,
) -> Option<Refused<'s>> {
    let mut unwritten = Unwritten::default();
    let mut frame = unwritten.frame(ctx);
    if let Schema::KeyedMap { fields, defaults } = branch
        && let Some(_level) = ctx.descend()
    {
        let mut decided = Decided::default();
        let admits = again(node, entered, ctx, || {
            keyed_map_matches(fields, defaults, value, &mut frame, Some(&mut decided))
        });
        return (!admits).then_some(Refused::Record(fields, defaults, decided));
    }
    // The cell keeps any earlier stop, for a complement above to read.
    let stopped = &ctx.state.signals.stopped;
    let earlier = stopped.take();
    let decided = again(node, entered, ctx, || {
        decided_to_a_rule(branch, value, &mut frame)
    });
    let met = stopped.get();
    stopped.set(earlier.or(met));
    let rule = match decided {
        ControlFlow::Continue(true) => return None,
        ControlFlow::Continue(false) => None,
        ControlFlow::Break(rule) => Some(rule),
    };
    let is_named = met.is_none()
        && (rule.is_some() || fails_where_it_stands(branch, &mut { CLOSEST_BRANCH_PROBE_LIMIT }));
    Some(if is_named {
        Refused::Named(branch, rule)
    } else {
        Refused::Pending(branch)
    })
}

/// Whether `branch` admits `value`, as [`member`] decides it on the fast path, or a break
/// with the predicate that refused it, asked of `value` itself ([`ruled`]). A branch that
/// asks none pays the one test.
#[inline]
fn decided_to_a_rule(
    branch: &Schema,
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> ControlFlow<PredIx, bool> {
    if branch.asks_a_predicate() {
        ruled(branch, value, frame)
    } else {
        ControlFlow::Continue(member(branch, value, frame))
    }
}

/// [`decided_to_a_rule`] of a branch that asks a predicate of `value`.
///
/// A refinement is its base narrowed by its constraints [JV20, §3.2] and a meet is in each
/// of its members, and both ask a predicate of the value after everything else they hold
/// ([`Schema::asks_a_predicate`]). So where one refuses, the rest has admitted the value,
/// and what a walk that explains the branch would report is that refusal alone, at `value`:
/// the report reads it here, and neither the predicate nor what stands before it is asked
/// again. A predicate on a part of the value refuses the part, and tells nothing here. After a
/// signal the base refuses, so no predicate is asked past one.
#[inline(never)]
fn ruled(
    branch: &Schema,
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> ControlFlow<PredIx, bool> {
    let ctx = frame.ctx;
    if let Value::Py(object) = value
        && let Some(_level) = ctx.descend()
    {
        match branch {
            Schema::Refine { base, constraints } => {
                let (rest, predicates) = at_the_predicates(constraints);
                let admits = if rest.is_empty() {
                    decided_to_a_rule(base, value, frame)?
                } else {
                    check_refine(base, rest, value, frame)
                };
                if !admits {
                    return ControlFlow::Continue(false);
                }
                return predicates_hold(predicates, object, frame);
            }
            Schema::Intersection(members) => {
                let node = members.as_ptr() as usize;
                let entered = ctx.state.memo.entered();
                for part in members.iter() {
                    if !again(node, entered, ctx, || decided_to_a_rule(part, value, frame))? {
                        return ControlFlow::Continue(false);
                    }
                }
                return ControlFlow::Continue(true);
            }
            _ => {}
        }
    }
    ControlFlow::Continue(member(branch, value, frame))
}

/// The deciding pass of the record a tagged union's tag names, read by its
/// `plan`, for a walk that explains ([`refused_branches`]): a break where it
/// admits the value, which the union then admits with no branch explained, as
/// [`check_union`]'s deciding walk reads the union; else the record's position
/// and where its pass stopped, which the union keeps in that record's place
/// rather than deciding it again; and nothing where the tag names no record,
/// the plan cannot say, or no level is free, which leaves every branch to the
/// scan. A rule or a meet narrowing the record is walked whole, and has no place
/// to keep.
///
/// Only the tag's *yes* is taken. Every branch but one refuses a dict the tag
/// names that one for, since the plan is built where no two records share a
/// constant, so a value the named record admits is one the union admits, and
/// a value it refuses is decided and reported by the scan, so every report
/// is the scan's. What a member costs the explaining walk is then what it
/// costs the deciding walk: the tag and one record, where the scan decided
/// each record before the one that admits it and kept each refusal in a
/// table. Out of line, so the scan keeps its layout.
#[inline(never)]
fn named_record_decided<'s>(
    plan: &TaggedPlan,
    members: &'s [Schema],
    value: &Value<'_, '_>,
    node: usize,
    entered: usize,
    ctx: Ctx<'_>,
) -> ControlFlow<(), Option<(usize, Refused<'s>)>> {
    let Some(Tagged::Branch(position)) = tagged_branch(plan, value, ctx) else {
        return ControlFlow::Continue(None);
    };
    let Some(branch) = members.get(position) else {
        return ControlFlow::Continue(None);
    };
    #[cfg(test)]
    if matches!(branch, Schema::KeyedMap { .. }) {
        taken::note(taken::Reading::NamedRecord);
    }
    match refused_branch(branch, value, node, entered, ctx) {
        Some(refused) => ControlFlow::Continue(Some((position, refused))),
        None => ControlFlow::Break(()),
    }
}

/// Which of a union's refused record branches is explained where the value's tags
/// tell nothing ([`read_the_tags`]), as its position in the union: the one whose
/// deciding walk got furthest -- the most fields admitted, then a refusal inside
/// a structured field's value before one at a field itself -- the earliest on a
/// tie ([`Decided::progress`]).
///
/// One is explained. Explaining each walked every field of every branch -- a
/// branch refused at its tag walked its recursive child all the same -- so a
/// union of records explained the levels below it once per branch, and a
/// refused chain of them doubled per level.
fn chosen_record(refused: &[(usize, Refused<'_>)]) -> Option<usize> {
    refused
        .iter()
        .filter_map(|(at, walked)| match walked {
            Refused::Record(_, _, decided) => Some((decided.progress(), Reverse(*at))),
            Refused::Alone(_) | Refused::Pending(_) | Refused::Named(..) => None,
        })
        .max()
        .map(|(_, Reverse(at))| at)
}

/// A union branch that did not admit the value, as the report reads it.
enum Refused<'s> {
    /// The one branch a walk decides, which the walk that explains it decides.
    Alone(&'s Schema),
    /// Refused on the fast path, to be walked in the caller's mode for what it
    /// reports.
    Pending(&'s Schema),
    /// Refused where the union stands, which the union's own error tells: by the predicate
    /// of its own given, or by a branch no failure of which lies inside the value
    /// ([`fails_where_it_stands`]).
    Named(&'s Schema, Option<PredIx>),
    /// A record whose deciding pass refused the value, with where that pass
    /// stopped: explained once the union is refused.
    Record(&'s [Field], &'s [MapClause], Decided),
}

/// The explaining pass of a union's record branch, which the union asks once
/// no branch has admitted the value: what [`member`]'s record arm reports
/// after its deciding pass refuses, read from where that pass stopped.
///
/// The arm's own lines rather than a function both call: drawn out of the
/// arm, they move the register allocation of the recursive walk every shape
/// crosses. [`member`]'s two first questions are asked again because the walk
/// has moved since the deciding pass. A fatal signal another branch raised
/// stops it, as it stops every later [`member`]; the level the deciding pass
/// held is free again at the depth the union walks, so a walk that finds it
/// taken has broken its own bookkeeping, and degrades to an empty report
/// rather than panicking across the boundary.
fn record_explained(
    fields: &[Field],
    defaults: &[MapClause],
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
    decided: &Decided,
) {
    let ctx = frame.ctx;
    if ctx.state.signals.fatal_seen.get() {
        return;
    }
    let Some(_level) = ctx.descend() else {
        debug_assert!(false, "a union's record branch finds its level taken");
        return;
    };
    let before = frame.out.len();
    keyed_map_explain(fields, defaults, value, frame, decided);
    if frame.out.len() == before {
        mutated(value, frame);
    }
}

/// A union branch whose failure, if it fails, is one no report reads: its
/// answer, decided without explaining it, or `None` for a branch to explain.
///
/// A scalar kind or a literal fails at the union's own location, with a
/// mismatch, and so does any branch whose kind refuses the value before its
/// constraints or contents are read. [`explain_union`] reports such a failure
/// only through the union's label, so explaining the branch would build a
/// violation nothing keeps -- and summarizing the value in it runs the value's
/// `__repr__`. A value a union *admits* would have its repr run once for each
/// branch before the one that matched, and a repr that raised a fatal signal
/// would make `validate` raise for a member.
///
/// A bound fails there too, so a refinement of a scalar kind by bounds is decided, and so
/// are a complement and a meet of such tests ([`is_one_test`]): a value refused by eight
/// patterns is summarized once, and each pattern named once.
///
/// A class is such a branch too: it is its instance test, asked once either
/// way. So is a class met with the attributes it declares -- a dataclass --
/// whose class refuses the value, since the meet stops at a member that
/// refuses the value itself; but only where the class's metaclass is `type`.
/// The meet's walk asks the class again when it admits, and `isinstance`
/// against such a class reads nothing of a value it admits -- the type's
/// `__mro__` answers -- where another metaclass's `__instancecheck__` is code
/// that would run twice.
///
/// Each level the branch's own walk would enter is held while it is decided,
/// as [`member`] holds it: at the walk's depth bound the branch records the
/// bound instead, which a report does read, so there it is explained.
fn decided_quietly(schema: &Schema, value: &Value<'_, '_>, ctx: Ctx<'_>) -> Option<bool> {
    if ctx.state.signals.fatal_seen.get() {
        return Some(false);
    }
    let _level = ctx.descend()?;
    if let Some(kind) = scalar_of(schema) {
        return Some(scalar_admits(kind, value));
    }
    match schema {
        Schema::Literal(index) => Some(check_literal(
            *index,
            value,
            &mut Unwritten::default().frame(ctx),
        )),
        Schema::Refine { base, constraints } => {
            let admits = decided_quietly(base, value, ctx)?;
            if !admits || !is_one_test(schema) {
                return Some(admits).filter(|admits| !admits);
            }
            let mut unwritten = Unwritten::default();
            Some(check_refine(
                base,
                constraints,
                value,
                &mut unwritten.frame(ctx),
            ))
        }
        Schema::Complement(inner) if is_one_test(inner) => {
            decided_quietly(inner, value, ctx).map(|admits| !admits)
        }
        Schema::Seq { .. } | Schema::Coll { .. } | Schema::KeyedMap { .. } => {
            (!is_of_its_kind(schema, value)).then_some(false)
        }
        Schema::Instance(index) => {
            let Value::Py(obj) = value else {
                return None;
            };
            let class = class_at(ctx, *index, obj.py())?;
            Some(is_exactly_a(obj, class) || fold(obj.is_instance(class), obj.py(), ctx))
        }
        Schema::Intersection(members) if members.iter().all(is_one_test) => {
            for member in members.iter() {
                if !decided_quietly(member, value, ctx)? {
                    return Some(false);
                }
            }
            Some(true)
        }
        Schema::Intersection(members) => match members.first() {
            Some(first @ Schema::Instance(index))
                if class_at(ctx, *index, value.py()).is_some_and(made_by_type) =>
            {
                decided_quietly(first, value, ctx).filter(|admits| !admits)
            }
            _ => None,
        },
        _ => None,
    }
}

/// Whether `schema` is a test of the value itself, which no part of the value is read for
/// and no predicate is asked in: a scalar kind, a literal, a refinement of a scalar kind by
/// bounds, or the complement of one. Each fails where the union does, with a mismatch.
///
/// A predicate is left out because one that raises is reported by name
/// ([`walk_declined`]), and a refinement of any other base because its walk asks the base
/// again, which a class may answer with code.
fn is_one_test(schema: &Schema) -> bool {
    let tested = match schema {
        Schema::Complement(inner) => inner,
        _ => schema,
    };
    match tested {
        Schema::Literal(_) => true,
        Schema::Refine { base, .. } => scalar_of(base).is_some() && !tested.asks_a_predicate(),
        _ => scalar_of(tested).is_some(),
    }
}

/// Whether every failure of `schema`'s walk lies where the walk began: a scalar kind, a
/// literal, a class, a refinement of one of them by any constraint, a complement, which says
/// nothing of its inner walk, and the unions and meets of these.
///
/// Read of `left` parts at most, and past them the answer is no, which costs the branch the
/// second walk a report makes and changes no report.
fn fails_where_it_stands(schema: &Schema, left: &mut usize) -> bool {
    if *left == 0 {
        return false;
    }
    *left -= 1;
    match schema {
        Schema::Literal(_) | Schema::Instance(_) | Schema::Complement(_) => true,
        Schema::Refine { base, .. } => fails_where_it_stands(base, left),
        Schema::Union(members) | Schema::Intersection(members) => members
            .iter()
            .all(|member| fails_where_it_stands(member, left)),
        _ => scalar_of(schema).is_some(),
    }
}

/// Whether `class` is a class `type` itself made, whose instance test is
/// `type`'s own.
fn made_by_type(class: &Bound<'_, PyAny>) -> bool {
    class.get_type().is(class.py().get_type::<PyType>())
}

/// Whether `value` is a member of every member of the meet, the members' sets
/// intersected [FCB08, Def. 4.1].
///
/// An explaining walk collects each member's failure until one rejects the
/// value itself ([`rejected_the_value`]), and one two members share once
/// ([`Told`]).
fn check_intersection(
    members: &[Schema],
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> bool {
    let ctx = frame.ctx;
    let entered = ctx.state.memo.entered();
    let start = frame.out.len();
    let mut rest = members.iter();
    let Some(first) = rest.next() else {
        return true;
    };
    // The first member is walked after none that entered a definition.
    let mut held = member(first, value, frame);
    while held {
        let Some(next) = rest.next() else {
            return true;
        };
        held = member_of_a_meet(members, next, value, entered, frame);
    }
    if !stop(ctx.mode, frame) && !rejected_the_value(frame.out.get(start..), frame.path.len()) {
        explain_the_rest(members, rest.as_slice(), value, entered, start, frame);
    }
    false
}

/// Walk one member of the meet of `members`: again ([`member_again`]) after one that
/// entered a definition since the meet read `entered`.
#[inline]
fn member_of_a_meet(
    members: &[Schema],
    schema: &Schema,
    value: &Value<'_, '_>,
    entered: usize,
    frame: &mut Frame<'_, '_>,
) -> bool {
    if frame.ctx.state.memo.entered() == entered {
        member(schema, value, frame)
    } else {
        member_again(members.as_ptr() as usize, schema, value, frame)
    }
}

/// Report what the `rest` of a meet's members say of a value one before them refused
/// inside it, from `start` on in the report, until one rejects the value itself.
///
/// A member running a caller's predicate is asked of no value a member before it
/// refused: the meet refuses the value already, and the rule would read the parts the
/// refusing member was there to guarantee. The meet's order puts every such member
/// after the ones that run none. The fast walk stops at the first failure and never
/// gets here.
#[cold]
#[inline(never)]
fn explain_the_rest(
    members: &[Schema],
    rest: &[Schema],
    value: &Value<'_, '_>,
    entered: usize,
    start: usize,
    frame: &mut Frame<'_, '_>,
) {
    let ctx = frame.ctx;
    let mut told = Told::since(start);
    for schema in rest.iter().filter(|schema| !schema.asks_a_predicate()) {
        let mut report = Vec::new();
        let mut own = Frame::new(&mut *frame.path, &mut report, ctx);
        member_of_a_meet(members, schema, value, entered, &mut own);
        let rejected = rejected_the_value(Some(&report), frame.path.len());
        told.join(frame.out, report);
        if rejected || stop(ctx.mode, frame) {
            return;
        }
    }
}

/// The failures the members of a meet have reported, for the next member's to join.
///
/// A value outside two sets for one reason is outside their meet for that one, and a
/// key two records require is missing once; two failures of one member that read alike
/// are two. So the reports join as multisets do, each failure as often as the member
/// that reports it most.
///
/// The member writes a report of its own first, so one cut at a limit holds the count
/// whatever the others reported: each failure held stands in for one of the member's at
/// most, so what they hold and what it adds are never fewer than it reported, and a
/// limited report stays the first of the full one.
struct Told {
    /// Each failure that reads apart, by its hash, or by the next number free where
    /// another has that hash.
    alike: FxHashMap<u64, Alike>,
    /// How much of the report is held.
    until: usize,
    /// The member joining, counted from one.
    member: usize,
}

/// The failures of a meet's report that read alike.
struct Alike {
    /// Where the first stands in the report.
    first: usize,
    times: usize,
    /// How many the member numbered `member` has reported.
    member: usize,
    shared: usize,
}

impl Told {
    /// Nothing held of a report whose failures from `start` on are the meet's.
    fn since(start: usize) -> Self {
        Self {
            alike: FxHashMap::default(),
            until: start,
            member: 0,
        }
    }

    /// Add to `out` the failures of one more member that no member before it reported.
    fn join(&mut self, out: &mut Vec<Violation>, report: Vec<Violation>) {
        if report.is_empty() {
            return;
        }
        for at in self.until..out.len() {
            if let Some(held) = out.get(at) {
                self.is_told(held, out, at);
            }
        }
        self.member += 1;
        for violation in report {
            if !self.is_told(&violation, out, out.len()) {
                out.push(violation);
            }
        }
        self.until = out.len();
    }

    /// Whether one of the failures held stands for `violation`, which the member
    /// joining reports; else it is held, at the place `at` of the report `out`.
    fn is_told(&mut self, violation: &Violation, out: &[Violation], at: usize) -> bool {
        let mut hash = FxBuildHasher.hash_one(violation);
        loop {
            match self.alike.entry(hash) {
                Entry::Vacant(free) => {
                    free.insert(Alike {
                        first: at,
                        times: 1,
                        member: self.member,
                        shared: 1,
                    });
                    return false;
                }
                Entry::Occupied(held) if out.get(held.get().first) != Some(violation) => {
                    hash = hash.wrapping_add(1);
                }
                Entry::Occupied(mut held) => {
                    let alike = held.get_mut();
                    if alike.member != self.member {
                        (alike.member, alike.shared) = (self.member, 0);
                    }
                    alike.shared += 1;
                    let is_told = alike.shared <= alike.times;
                    alike.times = alike.times.max(alike.shared);
                    return is_told;
                }
            }
        }
    }
}

/// Whether the violations a member reported include one about the value at the
/// current path, rather than about something inside it.
///
/// A member that rejects the value *itself* has settled the meet, and what the
/// remaining members would say describes a value that is already the wrong kind
/// of thing: an attribute record beside a class atom reports missing attributes
/// on an object that is not an instance of the class, which is not a second
/// problem with the value but the same one, said again about a value that never
/// had to have those attributes. A member that fails *inside* the value -- an
/// element, a field, an attribute -- leaves the others meaningful, and they are
/// still collected.
///
/// This is the rule [`scalar::check_refine`] already applies between a base and its
/// constraints, said once for the meet: `Annotated[int, Gt(0)]` does not report
/// a bound on a string.
fn rejected_the_value(reported: Option<&[Violation]>, depth: usize) -> bool {
    // The walk only appends to `path` as it descends, so a violation whose path
    // is as long as the current one is at the current one.
    reported.is_some_and(|reported| reported.iter().any(|v| v.path.len() == depth))
}

/// Whether `value` is outside the inner schema: the negation clause of the
/// membership predicate [Cas24, Def. 3] with a third answer the predicate does
/// not have. An inner walk that stopped decided nothing, so the complement
/// refuses the value with the stop's code where `not` would admit it, and a
/// value that moved while it was read is refused whatever the inner walk
/// answered.
fn check_complement(inner: &Schema, value: &Value<'_, '_>, frame: &mut Frame<'_, '_>) -> bool {
    let ctx = frame.ctx;
    // A value matches the complement iff it does not match the inner schema; the
    // inner explanation is irrelevant, so decide it on the fast path.
    //
    // A non-member is an answer only where the inner walk decided it. One that
    // stopped -- at the depth bound, at a value inside itself, at a value that
    // moved, at a predicate that raised -- said nothing about the set, and its
    // negation says nothing either, so the complement refuses the value with
    // the stop's code. The cell is cleared for the inner walk and keeps any
    // earlier stop after it, so a complement above this one reads both.
    let signals = &ctx.state.signals;
    let outer = ctx.mode == WalkMode::Settle;
    let before = signals.stopped.take();
    let moves_before = ctx.state.moves();
    let settling = Ctx {
        mode: WalkMode::Settle,
        ..ctx
    };
    let matched = member(inner, value, &mut Unwritten::default().frame(settling));
    let met = signals.stopped.get();
    let moved = ctx.state.moves() != moves_before;
    // The inner walk is read in Kleene's strong logic, where a stop answers
    // `true` with its code in the cell: a refusal is the inner schema's, and a
    // member or a stop is told apart by the cell. A move is no answer whatever
    // the rest decided, since the value it read is not the one it holds.
    let stop = if moved {
        Some(MUTATED_CODE)
    } else if matched {
        met
    } else {
        signals.stopped.set(before);
        return true;
    };
    signals.stopped.set(before.or(stop));
    let code = stop.unwrap_or(UNEXPECTED_MATCH);
    if ctx.mode.explains() {
        frame.out.push(Violation {
            code: code.as_str(),
            path: frame.path.clone(),
            expected: complement_label(inner, &Naming::new(ctx, value.py()), 0),
            value_summary: summarize_value(value, ctx),
        });
    }
    stop.is_some() && outer
}

fn check_instance(index: ClassIx, value: &Value<'_, '_>, frame: &mut Frame<'_, '_>) -> bool {
    let ctx = frame.ctx;
    let Some(class) = class_at(ctx, index, value.py()) else {
        return false;
    };
    let ok = match value {
        Value::Py(obj) => is_exactly_a(obj, class) || fold(obj.is_instance(class), obj.py(), ctx),
        Value::Json(..) => fold(
            value.to_python().and_then(|obj| obj.is_instance(class)),
            value.py(),
            ctx,
        ),
    };
    if !ok && ctx.mode.explains() {
        frame.out.push(type_mismatch(
            INSTANCE_TYPE,
            &class_label_in(class, ctx),
            value,
            frame.path,
            ctx,
        ));
    }
    ok
}

/// Whether `obj`'s type is `class` itself, which `isinstance` answers yes to
/// without asking the class anything.
///
/// `CPython`'s `PyObject_IsInstance` makes this test first, before it looks up
/// an `__instancecheck__` -- "quick test for an exact match", on every
/// supported release and the current branch -- so it is the same answer read off the type pointer, and a
/// value of the class a schema names pays neither the call nor the result it
/// folds. A list of `date`, of one enumeration, of one dataclass is that case
/// at every element. `PyPy` implements `isinstance` otherwise, so there the
/// call answers.
#[inline]
fn is_exactly_a(obj: &Bound<'_, PyAny>, class: &Bound<'_, PyAny>) -> bool {
    #[cfg(not(PyPy))]
    {
        std::ptr::eq(obj.get_type_ptr().cast(), class.as_ptr())
    }
    #[cfg(PyPy)]
    {
        let _ = (obj, class);
        false
    }
}

/// [`check_ref`] where the memo may hold the answer: found there, or walked
/// and, in a member a node armed, kept.
///
/// An answer found is said again with the stop its walk met, so a complement
/// or a kept walk above reads it as it read that walk. The stop cell is
/// cleared for a walk to keep and keeps an earlier stop after it, as a
/// complement reads it. A fail-fast report reads whether anything is reported
/// yet (`record.rs`), and a report of at most a count of failures
/// ([`WalkState::limit`](crate::check::ctx::WalkState::limit)) how many are,
/// so their walks are answered from the memo only where nothing is, which is
/// where every kept walk began: a report kept after some failures stopped at
/// fewer than one begun before them needs.
///
/// A scalar whose definition alone reads it is walked where it is met: the walk
/// enters no reference below its own, so it reaches what its reference does,
/// and the walk of a container meets it as often as the body names one.
#[cold]
#[inline(never)]
fn remembered_ref(id: DefIx, value: &Value<'_, '_>, frame: &mut Frame<'_, '_>) -> bool {
    let ctx = frame.ctx;
    let memo = &ctx.state.memo;
    let room = Room {
        levels: ctx.state.depth.get(),
        unfolded: ctx.state.guard.borrow().height(),
    };
    if exact_scalar(value).is_some() && ctx.index.memo.alone(id).is_some() {
        note_reach(ctx, own_reach(id, room, ctx));
        return check_ref(id, value, frame);
    }
    if ctx.mode.may_stop() && !frame.out.is_empty() {
        note_reach(ctx, BOUNDS);
        return check_ref(id, value, frame);
    }
    let key = (value.id(), id.get());
    let found = if ctx.mode.explains() {
        let (path, out) = (&*frame.path, &mut *frame.out);
        ctx.state
            .recall(|kept| kept.explained(key, room, path, out))
            .or_else(|| stopped_again(id, value, frame))
    } else {
        ctx.state.recall(|kept| kept.decided(key, room))
    };
    // A settling walk takes an answer, and a stop only where a settling walk
    // met it: a refusal kept with a stop by another walk was met by one that
    // ended its scan there, and reading past it may find a part that decides.
    // A settling walk read past it, so its stop answers one with no more room
    // as the walk that kept it ended, `true` with the stop.
    let settling = ctx.mode == WalkMode::Settle;
    let found = if settling {
        found
            .filter(|found| found.stop().is_none())
            .or_else(|| ctx.state.recall(|kept| kept.settled(key, room)))
    } else {
        found
    };
    if let Some(found) = found {
        note_reach(
            ctx,
            if found.stop().is_some() {
                BOUNDS
            } else {
                shifted(room, BOUNDS, found.deepest)
            },
        );
        if !found.admitted
            && let Some(code) = found.stop()
        {
            record_stop(code, ctx);
            return settling;
        }
        return found.admitted;
    }
    if !memo.is_armed() {
        return check_ref(id, value, frame);
    }
    let start = frame.out.len();
    let (admitted, met, outer) = walked_reaching(id, value, frame, room);
    let fatal = ctx.state.signals.fatal_seen.get();
    let (path, out) = (&*frame.path, &*frame.out);
    // One borrow reads how far the walk reached, puts back the reach of the
    // walk around it, and keeps the answer.
    ctx.state.keep(|kept| {
        let reach = if met.is_some() { BOUNDS } else { kept.reached };
        kept.reached = furthest(outer, reach);
        if fatal {
            return;
        }
        // A walk begun deeper by what this one left of each bound reaches the
        // bounds and no further.
        let deepest = shifted(room, BOUNDS, reach);
        // Kept as a walk that refuses on a stop reads it: a member keeps no
        // stop, a refusal keeps the one it met, and a settling walk's `true`
        // with a stop is that refusal, while its plain refusal decided and
        // keeps none.
        let answer = match (admitted, met) {
            (true, Some(code)) if settling => Answer {
                admitted: false,
                stopped: Some((code, room)),
                deepest,
            },
            (true, _) => Answer {
                admitted: true,
                stopped: None,
                deepest,
            },
            (false, met) => Answer {
                admitted: false,
                stopped: met.filter(|_| !settling).map(|code| (code, room)),
                deepest,
            },
        };
        if ctx.mode.explains() {
            let reported = out.get(start..).unwrap_or_default();
            kept.keep_explained(key, value, answer, path.len(), reported);
        } else {
            kept.keep_decided(key, value, answer, settling);
        }
    });
    admitted
}

/// The exact builtin type of a scalar, a parsed one's as `json.loads` builds it:
/// `None` for a value with parts another walk could be asked of, and for any
/// other type.
#[inline]
fn exact_scalar(value: &Value<'_, '_>) -> Option<Exact> {
    match value {
        // A list and a dict are what the trail and the memo are for, so they are
        // told first.
        Value::Py(held) if held.is_exact_instance_of::<PyList>() => None,
        Value::Py(held) => exact_of(held).filter(|exact| *exact != Exact::Dict),
        Value::Json(_, node) => match node {
            JsonValue::Array(_) | JsonValue::Object(_) => None,
            JsonValue::Null => Some(Exact::None),
            JsonValue::Bool(_) => Some(Exact::Bool),
            JsonValue::Int(_) | JsonValue::BigInt(_) => Some(Exact::Int),
            JsonValue::Float(_) => Some(Exact::Float),
            JsonValue::Str(_) => Some(Exact::Str),
        },
    }
}

/// The definition walked at the value, with the stop cell cleared for it and
/// put back after: its answer, the stop it met, and the reach of the walk
/// around it, which the caller puts back once it reads this walk's own.
///
/// What a walk reaches is read at the references it enters: this one's body to
/// its own depth, read once a validator (`MemoPlan::levels`), and each
/// reference below by this same reading, so no node the walk reads carries a
/// count for it. A walk that met a stop reached the bounds.
fn walked_reaching(
    id: DefIx,
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
    room: Room,
) -> (bool, Option<Code>, Room) {
    let ctx = frame.ctx;
    let own = own_reach(id, room, ctx);
    let mut outer = Room::default();
    ctx.state
        .keep(|kept| outer = std::mem::replace(&mut kept.reached, own));
    let earlier = ctx.state.signals.stopped.take();
    let admitted = walked_on_the_trail(id, value, frame);
    let met = ctx.state.signals.stopped.get();
    ctx.state.signals.stopped.set(earlier.or(met));
    (admitted, met, outer)
}

/// The reach of a walk of the definition `id` begun at `room`: the levels its
/// body can open by itself (`MemoPlan::levels`) and one more unfolding, within
/// the bounds. A walk that enters no reference below reaches this and no
/// further.
fn own_reach(id: DefIx, room: Room, ctx: Ctx<'_>) -> Room {
    Room {
        levels: room
            .levels
            .saturating_add(ctx.index.memo.levels(id))
            .min(MAX_WALK_DEPTH),
        unfolded: (room.unfolded + 1).min(MAX_RECURSION_DEPTH),
    }
}

/// Note, for the walk kept around it, the reach of a reference to `id` that a
/// reading answered at a scalar, at `levels` with `unfolded` pairs on the
/// trail: what [`remembered_ref`] notes where it walks the reference, since a
/// scalar's walk enters no reference below it.
///
/// Wherever a memo arms, in a validator whose definitions the plan holds, a
/// reference no reading answers is walked by [`remembered_ref`].
pub(super) fn note_scalar_reach(id: DefIx, (levels, unfolded): (usize, usize), ctx: Ctx<'_>) {
    note_reach(ctx, own_reach(id, Room { levels, unfolded }, ctx));
}

/// How far a walk inside the one being kept reached, for that walk to read.
fn note_reach(ctx: Ctx<'_>, reach: Room) {
    ctx.state.keep(|kept| {
        kept.reached = furthest(kept.reached, reach);
    });
}

/// `room` moved by what lies from `from` to `to`, count by count: a walk's
/// reach from its room and the deepest room it answers for, and back.
fn shifted(room: Room, to: Room, from: Room) -> Room {
    Room {
        levels: room.levels + to.levels.saturating_sub(from.levels),
        unfolded: room.unfolded + to.unfolded.saturating_sub(from.unfolded),
    }
}

/// Every level and every unfolding the walk's two bounds allow: the reach of
/// a walk that met a stop, whose answer no walk with less room shares.
const BOUNDS: Room = Room {
    levels: MAX_WALK_DEPTH,
    unfolded: MAX_RECURSION_DEPTH,
};

/// The further of two reaches, count by count.
fn furthest(a: Room, b: Room) -> Room {
    Room {
        levels: a.levels.max(b.levels),
        unfolded: a.unfolded.max(b.unfolded),
    }
}

/// The refusal an explaining walk kept where it stopped, said again by an
/// explaining walk with more room than it had, where this walk's deciding walk
/// refuses and stops too.
///
/// Explaining it again would cost what deciding it again costs, and more: a
/// value nested past the bounds is reached with a different room by each path
/// to it, and each explanation copies the path of every violation it reports,
/// so explained again for each, a report of a chain past the bounds costs
/// twelve times its deciding walk. The answer is the deciding walk's, here, so
/// `validate` refuses exactly where `is_valid` does; what the report names is
/// where the first explaining walk met the stop.
fn stopped_again(id: DefIx, value: &Value<'_, '_>, frame: &mut Frame<'_, '_>) -> Option<Answer> {
    let ctx = frame.ctx;
    let key = (value.id(), id.get());
    ctx.state
        .recall(|kept| kept.explained_a_stop(key).then_some(()))?;
    let earlier = ctx.state.signals.stopped.take();
    ctx.state.memo.enter();
    let admitted = remembered_ref(id, value, &mut Unwritten::default().frame(ctx));
    let stopped = ctx.state.signals.stopped.get();
    ctx.state.signals.stopped.set(earlier.or(stopped));
    if admitted || stopped.is_none() || ctx.state.signals.fatal_seen.get() {
        return None;
    }
    let (path, out) = (&*frame.path, &mut *frame.out);
    ctx.state
        .recall(|kept| kept.explained_refusal(key, path, out))
}

/// What a reference refused on the trail answers: a value met inside itself,
/// or one past the trail's bound. The stop is recorded for a complement above
/// and reported where the walk explains. Out of line, so the reference's walk
/// carries one call for both rather than what they build.
#[cold]
#[inline(never)]
fn refused_on_the_trail(
    entered: &Entered,
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> bool {
    let ctx = frame.ctx;
    let cycle = matches!(entered, Entered::Cycle);
    let code = if cycle {
        RECURSION_LOOP
    } else {
        RECURSION_LIMIT
    };
    record_stop(code, ctx);
    if ctx.mode.explains() {
        frame.out.push(Violation {
            code: code.as_str(),
            path: frame.path.clone(),
            expected: if cycle {
                "a finite (non-cyclic) value".to_owned()
            } else {
                format!("a value at most {MAX_RECURSION_DEPTH} recursive levels deep")
            },
            value_summary: summarize_value(value, ctx),
        });
    }
    stopped(ctx.mode)
}

/// Whether this value is a member of the definition the reference names, the
/// reference denoting its definition [AC93, §3.2].
///
/// The reference is entered on the trail for the length of the definition's
/// walk, so a value reached from inside itself meets its own pair and is
/// refused as cyclic rather than walked forever. Each of the three refusals
/// below leaves the trail as it found it: two are refused before a level is
/// opened, and the third closes the level it opened.
///
/// A scalar holds no value, itself included, so where its definition alone
/// reads it ([`MemoPlan::alone`](super::memo::MemoPlan::alone)) no walk below
/// reads the trail, and below the bound none is entered: a trail is read whole
/// for each pair entered, so a value as deep as the trail is long would pay
/// its depth at every scalar. And where its type tells the answer
/// ([`Body::told`](super::memo::Body::told)) and the levels its walk opens are
/// free, there is no walk to make: the refusal alone is walked where it is
/// reported.
fn check_ref(id: DefIx, value: &Value<'_, '_>, frame: &mut Frame<'_, '_>) -> bool {
    let ctx = frame.ctx;
    if let Some(exact) = exact_scalar(value)
        && let Some(body) = ctx.index.memo.alone(id)
        && ctx.state.guard.borrow().height() < MAX_RECURSION_DEPTH
    {
        if let Some(admitted) = body.told(exact)
            && (admitted || !ctx.mode.explains())
            && ctx.state.depth.get() + body.levels <= MAX_WALK_DEPTH
        {
            #[cfg(test)]
            taken::note(taken::Reading::ScalarTold);
            return admitted;
        }
        if let Some(def) = ctx.defs.get(id.get()) {
            return member(def, value, frame);
        }
    }
    walked_on_the_trail(id, value, frame)
}

/// [`check_ref`] of a value the trail is read for: any but a scalar its definition alone
/// reads. [`remembered_ref`] tells the two apart before it reads the memo, so it walks here.
#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "two callers, each out of line: a call here would save the registers twice a level"
)]
fn walked_on_the_trail(id: DefIx, value: &Value<'_, '_>, frame: &mut Frame<'_, '_>) -> bool {
    let ctx = frame.ctx;
    let key = (value.id(), id.get());
    let entered = ctx.state.guard.borrow_mut().enter(key);
    if !matches!(entered, Entered::Open) {
        return refused_on_the_trail(&entered, value, frame);
    }
    let Some(def) = ctx.defs.get(id.get()) else {
        // A reference past the definitions table is an internal invariant break,
        // not reachable from user input; release builds degrade to a non-member
        // rather than panicking across the language boundary.
        debug_assert!(false, "definition index {} out of range", id.get());
        ctx.state.guard.borrow_mut().leave();
        return false;
    };
    let result = member(def, value, frame);
    ctx.state.guard.borrow_mut().leave();
    result
}

/// A copy of `ctx` switched to the membership fast path (no explanation), for the
/// speculative sub-checks of union, complement, and the record fast walk.
/// `ctx` in a mode that writes nothing: the fast one, or the settling one a
/// complement's inner walk is in, which a walk inside it keeps.
fn fast(ctx: Ctx<'_>) -> Ctx<'_> {
    Ctx {
        mode: ctx.mode.max(WalkMode::Fast),
        ..ctx
    }
}

// Read by the index's tests, which check that the literal table the index
// builds decides equality the way the walk does. Declared here, below every
// item of the walk itself, because a `cfg(test)` gate above them hides them
// from the tools that read this file for what it defines.
//
// Gated on the feature its one reader is gated on, not on `test` alone: the
// reader needs a live interpreter, so a default-feature test build compiles
// this re-export and nothing that uses it, and warns on every such build. The
// lint lane passes `--all-features` and sees a file that has one.
#[cfg(all(test, feature = "interpreter-tests"))]
pub(crate) use scalar::literal_matches;

// Needs a live interpreter; compiled and run only under the `interpreter-tests`
// feature, which links an embedded Python. This is the walk's own harness: it
// drives real Python values through `member` so the membership decision — where
// soundness is decided, and the one surface the Python suite covers from outside
// but no `cargo test` reaches — carries evidence a mutation sweep can observe.
#[cfg(all(test, feature = "interpreter-tests"))]
mod interpreter;

#[cfg(all(test, feature = "interpreter-tests"))]
mod memo_tests;

#[cfg(test)]
mod label_tests;

#[cfg(test)]
mod meet_tests;

#[cfg(all(test, feature = "interpreter-tests"))]
mod settled_tests;

// Noted by the readings chosen for their cost, behind `cfg(test)` at each
// site, and read by `taken_tests`: compiled into every test build, since the
// sites are, and into no other.
#[cfg(test)]
mod taken;

#[cfg(all(test, feature = "interpreter-tests"))]
mod taken_tests;
