//! The binding's half of the `LeafRelations` contract: the questions
//! `valgebra-core` cannot decide alone.
//!
//! A class hierarchy and a concrete value are Python facts, and the core cannot
//! see Python. It asks through a trait, and this is the implementation the
//! bindings give it: whether a literal belongs to a set, whether two sets of
//! constants share a value, how two refinement bounds order, whether a class is
//! an enumeration and which values it lists. The section "What the core cannot
//! decide alone" in `docs/dev/decision.md` is this module, and
//! `decision/oracle.rs` is the core's side of the same seam.
//!
//! It lives beside the validator rather than inside it because the theory's
//! fourth question is about placement: a citation can be load-bearing and still
//! sit where nothing it governs lives. The `Validator` holds the pool these
//! answers read; it is not the thing the contract is about.

use std::cell::{Cell, RefCell};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use num_bigint::BigInt;
use pyo3::PyTypeInfo;
use pyo3::exceptions::{PyBaseException, PyOverflowError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::sync::{MutexExt, PyOnceLock};
use pyo3::types::{
    PyBool, PyByteArray, PyBytes, PyComplex, PyDict, PyFloat, PyFrozenSet, PyInt, PyList, PyRange,
    PySet, PyString, PyTuple, PyType, PyTzInfo,
};
use rustc_hash::FxHashMap;
use valgebra_core::descr::classes::{Attributes, Class, Hook, Member, Namespace, Reach};
use valgebra_core::descr::lower::{Constants, Operand, WIDE_BITS};
use valgebra_core::descr::wide::WideInt;
use valgebra_core::{ClassIx, ConstIx, Constraint, Kind, LeafRelations, OperandIx, Schema};

use crate::check::{
    Ctx, Unwritten, ValidatorIndex, WalkMode, WalkState, build_index, forget_unindexed, member,
};
use crate::codes::Code;
use crate::errors::{is_fatal, name_of};
use crate::input::Value;

/// A [`LeafRelations`] oracle backed by a validator's constant pool. It decides
/// a `Literal` subtyping by running membership of the literal's value against
/// the candidate supertype, and an `Instance`-versus-`Instance` subtyping by
/// `issubclass` on the pooled classes.
pub(crate) struct PoolRelations<'py, 'pool> {
    py: Python<'py>,
    literals: &'pool [Py<PyAny>],
    definitions: &'pool [Schema],
    /// The dense id each class has been given, keyed by the type object.
    ///
    /// [`Class`] identifies a class by a small integer, and the only stable name
    /// a Python class has is its address -- which does not fit one. So an id is
    /// handed out on first sight and remembered for the rest of the query, which
    /// is as long as any descriptor built from it lives. The pool holds every
    /// class it names alive, so an address cannot be reused while an id for it
    /// is outstanding.
    classes: RefCell<FxHashMap<usize, u32>>,
    /// What each class's direct instances can carry, read once per class for
    /// the query and keyed by the type object's address on the same argument
    /// as [`Self::classes`]. Both deciders ask it -- the descriptor through the
    /// snapshot, the rules field by field -- and one reading is one answer.
    attributes: RefCell<FxHashMap<usize, Arc<Attributes>>>,
    /// Whether each class compares by identity, read once per class for the
    /// query and keyed by the type object's address on the same argument as
    /// [`Self::classes`]: the constant whose class it is holds the class alive.
    /// Every question about two literals asks it of their class, and a union
    /// of literals read a member at a time asks it of every pair; unread, each
    /// asking walked the class's `__mro__` twice for `__eq__` and read its
    /// flags, which was half of such a query.
    identity: RefCell<FxHashMap<usize, bool>>,
    /// What [`LeafRelations::no_int_between`] answered of each interval the
    /// query asked, by its operands and their strictness. A refinement over the
    /// integers is asked it at every verdict the rules read of the refinement,
    /// and a meet distributed through a fixpoint reads one refinement tens of
    /// thousands of times, each asking a floor or a ceiling of each bound and
    /// the standard library's classes of both in the interpreter. An answer is
    /// a function of the two constants, which the pool holds for the query; a
    /// decline is asked again, as a lookup that raised is.
    intervals: RefCell<FxHashMap<(OperandIx, bool, OperandIx, bool), bool>>,
    /// The first fatal signal a probe raised, for the query to re-raise.
    ///
    /// A probe runs user code -- a predicate, an `__eq__`, a rich comparison, a
    /// metaclass hook -- and one interrupted there has answered nothing. It
    /// reads as a decline to the core, like any probe that raised, and the
    /// signal itself is carried to [`Self::answer`], which hands it back in
    /// place of whatever the core decided without it.
    fatal: RefCell<Option<PyErr>>,
    /// Whether a walk ran for this query, which is what can compile a pattern
    /// outside an index: most relations walk nothing, and an oracle dropped
    /// then touches no thread-local.
    walked: Cell<bool>,
}

impl<'py, 'pool> PoolRelations<'py, 'pool> {
    /// The oracle for one query over one validator's pool.
    ///
    /// The class-id map starts empty and lives as long as the query, which is
    /// what makes an address a safe key: the pool holds every class it names
    /// alive, so none can be freed and its address reused while this answers.
    /// A caller passes what it has and does not have to know that.
    pub(crate) fn new(
        py: Python<'py>,
        literals: &'pool [Py<PyAny>],
        definitions: &'pool [Schema],
    ) -> Self {
        Self {
            py,
            literals,
            definitions,
            classes: RefCell::default(),
            attributes: RefCell::default(),
            identity: RefCell::default(),
            intervals: RefCell::default(),
            fatal: RefCell::default(),
            walked: Cell::new(false),
        }
    }

    /// [`compares_by_identity`] of `ty`, read once for the query. A lookup that
    /// raised has answered nothing and is not kept, so the next asking reads
    /// the class again.
    fn compares_by_identity(&self, ty: &Bound<'py, PyType>) -> Option<bool> {
        let key = ty.as_ptr() as usize;
        if let Some(&known) = self.identity.borrow().get(&key) {
            return Some(known);
        }
        let answer = self.heard(compares_by_identity(ty))?;
        self.identity.borrow_mut().insert(key, answer);
        Some(answer)
    }

    /// The query's answer, or the fatal signal a probe raised while it was
    /// decided. The one way a relation leaves the bindings. By reference: the
    /// oracle's size is past what a move does inline, and it drops at its
    /// caller's end either way.
    pub(crate) fn answer<T>(&self, decided: T) -> PyResult<T> {
        self.fatal.take().map_or(Ok(decided), Err)
    }

    /// A probe's result, or `None` where it raised: a check that raised has
    /// answered nothing, and reading it as a refutation is the unsound
    /// direction. A fatal signal is kept for [`Self::answer`].
    fn heard<T>(&self, result: PyResult<T>) -> Option<T> {
        result.map_err(|err| self.keep_if_fatal(err)).ok()
    }

    /// Keep `err` if it is the query's first fatal signal.
    fn keep_if_fatal(&self, err: PyErr) {
        if is_fatal(&err, self.py) {
            self.fatal.borrow_mut().get_or_insert(err);
        }
    }
}

impl Drop for PoolRelations<'_, '_> {
    /// The programs this query's walks read outside an index are held for it, and go
    /// with it.
    fn drop(&mut self) {
        if self.walked.get() {
            forget_unindexed();
        }
    }
}

/// The deepest structural nesting a constructed schema may reach. A real schema
/// is nowhere near this deep and the annotation frontend caps its own nesting
/// lower, so a validator this deep is one built in an unbounded loop. Every
/// recursive walk over the tree — clone, drop, the decision procedure — descends
/// one native stack frame per level, so building past this bound returns an
/// error rather than overflowing the stack. Structural recursion in a schema is
/// written with `recursive`, whose back edge is a `Ref` leaf and does not count
/// toward this depth.
/// The `math.floor` and `math.ceil` callables, imported once per interpreter for
/// the integer-interval emptiness rule rather than re-imported on every decision.
/// `PyOnceLock` keeps the one-time initialization sound under free-threading.
static MATH_FLOOR_CEIL: PyOnceLock<(Py<PyAny>, Py<PyAny>)> = PyOnceLock::new();

fn math_floor_ceil(py: Python<'_>) -> PyResult<&'static (Py<PyAny>, Py<PyAny>)> {
    MATH_FLOOR_CEIL.get_or_try_init(py, || {
        let math = py.import("math")?;
        Ok((
            math.getattr("floor")?.unbind(),
            math.getattr("ceil")?.unbind(),
        ))
    })
}

/// `enum.EnumMeta`, imported once per interpreter rather than per question.
///
/// The subtype rule asks whether a class is an enumeration for *every* class it
/// cannot place in a union, so importing a module there would put an import on
/// a decision path.
static ENUM_TYPES: PyOnceLock<(Py<PyAny>, Py<PyAny>, Py<PyAny>)> = PyOnceLock::new();

/// `(enum.EnumMeta, enum.Flag, enum.Enum)`, imported once per interpreter.
///
/// All three are needed at the same place and none on any other path, so they
/// share one lock. `Flag` is here because it is the one enumeration whose
/// instances are *not* the members it lists: `P.A | P.B` is an instance of `P`
/// that `list(P)` never yields. `Enum` holds the `_missing_` that makes no
/// instance.
fn enum_types(py: Python<'_>) -> Option<&(Py<PyAny>, Py<PyAny>, Py<PyAny>)> {
    ENUM_TYPES
        .get_or_try_init(py, || {
            let module = py.import("enum")?;
            let meta = module.getattr(intern!(py, "EnumMeta"))?.unbind();
            let flag = module.getattr(intern!(py, "Flag"))?.unbind();
            let base = module.getattr(intern!(py, "Enum"))?.unbind();
            Ok::<_, PyErr>((meta, flag, base))
        })
        .ok()
}

/// Whether every instance an enumeration's class makes is a member it lists:
/// the class lists its members through `EnumMeta`'s `__iter__`, makes an
/// instance only through `EnumMeta`'s `__call__`, which looks a member up, and
/// answers a value it holds no member for with `Enum`'s `_missing_`, which
/// makes none.
///
/// A `_missing_` of its own is the hook a class makes a new instance through
/// -- `E(5)`, a pseudo-member `list(E)` never yields -- and a metaclass's own
/// `__iter__` can leave a member out of the list, or its `__call__` build an
/// instance past the lookup. The two are read where `list(E)` and `E(5)` call
/// them ([`special_lookup`]); `_missing_` as `Enum.__new__` asks for it, an
/// attribute of the class, which a metaclass does answer.
fn lists_every_instance(
    class: &Bound<'_, PyType>,
    meta: &Bound<'_, PyAny>,
    base: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    let py = class.py();
    let metaclass = class.get_type();
    let meta = meta.cast::<PyType>()?;
    for name in [intern!(py, "__iter__"), intern!(py, "__call__")] {
        let (mine, theirs) = (
            special_lookup(&metaclass, name)?,
            special_lookup(meta, name)?,
        );
        if !matches!((mine, theirs), (Some(mine), Some(theirs)) if mine.is(&theirs)) {
            return Ok(false);
        }
    }
    let (missing, function) = (intern!(py, "_missing_"), intern!(py, "__func__"));
    Ok(class
        .getattr(missing)?
        .getattr(function)?
        .is(&base.getattr(missing)?.getattr(function)?))
}

/// `type.__subclasses__`, read once.
static TYPE_SUBCLASSES: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

/// Whether no class derives from `class` as it stands: `type`'s own
/// `__subclasses__`, which a metaclass does not answer for, lists the live
/// ones, each assigned base included.
fn has_no_subclass(class: &Bound<'_, PyType>) -> PyResult<bool> {
    let py = class.py();
    let subclasses = TYPE_SUBCLASSES.get_or_try_init(py, || {
        Ok::<_, PyErr>(
            PyType::type_object(py)
                .getattr(intern!(py, "__dict__"))?
                .get_item(intern!(py, "__subclasses__"))?
                .unbind(),
        )
    })?;
    Ok(subclasses.bind(py).call1((class,))?.len()? == 0)
}

/// The most members an enumeration may have before it is read as an atom.
///
/// Reading one asks a membership question per member, so a class with thousands
/// would turn one relation into thousands of walks. Far past any enumeration
/// anybody writes -- the ones in a contract are error codes and states -- and
/// past it the class stays what it was: an `isinstance` atom, decided as one.
const MAX_ENUM_MEMBERS: usize = 512;

/// Whether values of this type are equal only when they are the same object.
///
/// `object.__eq__` is identity, so a type that neither defines `__eq__` nor
/// inherits one from a type that does compares by identity -- and then two
/// distinct constants of it are two values, which is what a literal needs to be
/// decided against another literal. An `IntEnum` inherits `int.__eq__` and is
/// refused here, which is right: its members are equal to the integers they
/// carry.
///
/// One type defines an `__eq__` and compares by identity all the same: the
/// interpreter's `sentinel` (PEP 661, a builtin from 3.15), whose `__eq__`
/// answers `True` for the sentinel itself and declines every other value, so
/// two sentinels of one name are two values, as two `object()`s are.
///
/// The lookup runs a metaclass's own attribute hook, so it can raise, and the
/// caller hears what it raised: a check that raised has answered nothing, and
/// a signal among it is the query's to raise.
fn compares_by_identity(ty: &Bound<'_, PyType>) -> PyResult<bool> {
    let py = ty.py();
    let eq = intern!(py, "__eq__");
    let theirs = special_lookup(ty, eq)?;
    let inherited = special_lookup(&PyAny::type_object(py), eq)?;
    Ok(
        matches!((theirs, inherited), (Some(theirs), Some(inherited)) if theirs.is(&inherited))
            || is_the_sentinel_type(ty)?,
    )
}

/// Whether `ty` is the interpreter's `sentinel`: a static type, which no class
/// statement makes, named `sentinel` in `builtins`, which its qualified name
/// spells bare. A literal of one is the model's singleton [FCB08, §4.2], as
/// one of an `object()` is. The flag is read first, since every type has one
/// and a class made where no `__name__` is bound has no `__module__`, so its
/// qualified name raises.
fn is_the_sentinel_type(ty: &Bound<'_, PyType>) -> PyResult<bool> {
    Ok(!is_heap_type(ty)? && ty.fully_qualified_name()? == "sentinel")
}

/// Whether `ty` was made at run time, as a class statement and a C type built
/// from a spec make one, rather than defined static in C, as the builtins are.
///
/// The flags are the ones Python set, read through `type`'s own descriptor
/// ([`read_by_type`]): a metaclass answering `__flags__` makes no class
/// static.
fn is_heap_type(ty: &Bound<'_, PyType>) -> PyResult<bool> {
    static TYPE_FLAGS: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    let name = intern!(ty.py(), "__flags__");
    let flags: std::os::raw::c_ulong = read_by_type(&TYPE_FLAGS, name, ty)?.extract()?;
    Ok(flags & pyo3::ffi::Py_TPFLAGS_HEAPTYPE != 0)
}

/// The value types the standard library defines whose order, `%` and length
/// are their equality's, by the module that defines each: two values equal by
/// one's `==` answer a bound, a step and a length alike, but for a `datetime`
/// of a zone that changes its clock ([`has_one_offset`]).
const STDLIB_VALUE_TYPES: &[(&str, &[&str])] = &[
    ("decimal", &["Decimal"]),
    ("fractions", &["Fraction"]),
    ("datetime", &["date", "datetime", "time", "timedelta"]),
    ("uuid", &["UUID"]),
    (
        "ipaddress",
        &[
            "IPv4Address",
            "IPv6Address",
            "IPv4Network",
            "IPv6Network",
            "IPv4Interface",
            "IPv6Interface",
        ],
    ),
    (
        "pathlib",
        &[
            "PurePath",
            "PurePosixPath",
            "PureWindowsPath",
            "Path",
            "PosixPath",
            "WindowsPath",
        ],
    ),
];

/// How the values of a type stand to each other under `<`, where the walk's
/// reading of a bound is the type's own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Line {
    /// Every value on one line, or by inclusion as two sets order: a bound's order
    /// is every value's.
    One,
    /// A `datetime`, by the clock beside one of its own zone and by the instant
    /// beside any other ([`two_dates_stand_alike`]).
    Dated,
    /// An IPv6 address, whose scope `==` reads and `<` does not, so one address in
    /// two scopes is greater than itself each way.
    Scoped,
}

impl Line {
    /// How the class `class` of [`STDLIB_VALUE_TYPES`] orders.
    fn of(class: &str) -> Line {
        match class {
            "datetime" => Line::Dated,
            "IPv6Address" | "IPv6Interface" => Line::Scoped,
            _ => Line::One,
        }
    }
}

/// Whether `ty` is exactly `fractions.Fraction` or `decimal.Decimal`.
pub(crate) fn is_exact_rational(ty: &Bound<'_, PyType>) -> PyResult<bool> {
    let py = ty.py();
    let (module, class) = (intern!(py, "fractions"), intern!(py, "Fraction"));
    Ok(is_stdlib_class(ty, module, class)? || is_the_decimal_class(ty)?)
}

/// `operand` as the walk orders it beside `other`: the `Decimal` an exact float
/// equals where `other` is the standard library's `Decimal`, and itself
/// otherwise. `Decimal.from_float` is exact and reads no context, where a float
/// compared with a `Decimal` reads the thread's, whose `FloatOperation` trap
/// makes the comparison raise.
fn as_the_walk_orders<'py>(
    operand: &Bound<'py, PyAny>,
    other: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    if operand.is_exact_instance_of::<PyFloat>() && is_the_decimal_class(&other.get_type())? {
        return other
            .get_type()
            .call_method1(intern!(operand.py(), "from_float"), (operand,));
    }
    Ok(operand.clone())
}

/// Whether `ty` is exactly the standard library's `Decimal` ([`is_stdlib_class`]).
pub(crate) fn is_the_decimal_class(ty: &Bound<'_, PyType>) -> PyResult<bool> {
    let py = ty.py();
    is_stdlib_class(ty, intern!(py, "decimal"), intern!(py, "Decimal"))
}

/// Values of `class` next to a bound's `operand`, for a bound its own value is
/// outside: each is offered to the walk, which says whether the bounds hold of it.
///
/// A date, a moment or a span is one `resolution` from the next, and one past the
/// last is none. The infinities are `Decimal`s past every finite bound, which the
/// thread's context rounds no sum to, and an `int` bound is the `Decimal` of its
/// number, read up to a machine word so that no long one is converted.
fn values_beside<'py>(
    class: &Bound<'py, PyAny>,
    operand: &Bound<'py, PyAny>,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let py = operand.py();
    if let Ok(class) = class.cast::<PyType>()
        && is_the_decimal_class(class)?
    {
        let mut beside = vec![class.call1(("Infinity",))?, class.call1(("-Infinity",))?];
        if operand.is_exact_instance_of::<PyInt>()
            && let Ok(number) = operand.extract::<i64>()
        {
            beside.push(class.call1((number,))?);
        }
        return Ok(beside);
    }
    let ty = operand.get_type();
    for name in [
        intern!(py, "date"),
        intern!(py, "datetime"),
        intern!(py, "timedelta"),
    ] {
        if is_stdlib_class(&ty, intern!(py, "datetime"), name)? {
            let step = ty.getattr(intern!(py, "resolution"))?;
            let past = [operand.add(&step), operand.sub(&step)];
            return past
                .into_iter()
                .filter(
                    |value| !matches!(value, Err(err) if err.is_instance_of::<PyOverflowError>(py)),
                )
                .collect();
        }
    }
    Ok(Vec::new())
}

/// Whether `ty` is exactly the class `name` the standard-library `module`
/// binds, asked as [`value_type`] asks: by identity, among the modules
/// imported so far, where the module is the interpreter's
/// ([`ships_with_the_interpreter`]).
///
/// The modules are read as the dict they are, whose lookup raises nothing
/// where `module` is not imported. Asked of every bound a refinement over the
/// integers compares, a `KeyError` made and dropped a bound was a third of
/// the time an emptiness over the JSON value took.
///
/// `key` is `module` as the string it is looked up by, and it and `name` are interned
/// by the caller: every enumeration's member a build pools is asked here twice, and
/// neither question makes a string.
fn is_stdlib_class(
    ty: &Bound<'_, PyType>,
    module: &Bound<'_, PyString>,
    name: &Bound<'_, PyString>,
) -> PyResult<bool> {
    match bound_by(ty, module, name)? {
        Some(bound) => ships_with_the_interpreter(module, &bound),
        None => Ok(false),
    }
}

/// Whether the imported module `module` binds `ty` to `name`.
pub(crate) fn binds(
    ty: &Bound<'_, PyType>,
    module: &Bound<'_, PyString>,
    name: &Bound<'_, PyString>,
) -> PyResult<bool> {
    Ok(bound_by(ty, module, name)?.is_some())
}

/// The imported module `module`, where it binds `ty` to `name`.
fn bound_by<'py>(
    ty: &Bound<'py, PyType>,
    module: &Bound<'py, PyString>,
    name: &Bound<'py, PyString>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let modules = SYS_MODULES
        .import(ty.py(), "sys", "modules")?
        .cast::<PyDict>()?;
    let Some(bound) = modules.get_item(module)? else {
        return Ok(None);
    };
    let is_it = bound.getattr_opt(name)?.is_some_and(|class| class.is(ty));
    Ok(is_it.then_some(bound))
}

/// Whether `module`, the module `sys.modules` binds to `name`, is the one the
/// interpreter ships: frozen or built into it, or loaded from the directory
/// the standard library lives in, `sysconfig.get_path("stdlib")`, or from the
/// archive it lives in, which the interpreter's own default path names beside
/// that directory ([`the_interpreters_archive`]).
///
/// A program's own `fractions.py`, beside its script or on its path, is
/// imported under the standard library's name, and the class it binds is the
/// program's: one comparing as `5` and rounding as `0` and `1` would read as a
/// `Fraction` ordering as its `==` says. So a class is a value type only where
/// the module binding it is the interpreter's. The directory is `stdlib` and
/// never `platstdlib`, which in a virtual environment is the environment's own
/// and holds its `site-packages`, and the origin is the one the import system
/// recorded, read resolved and in the platform's case. A module this cannot
/// place, one with no origin or one a freezer packed into an archive of its
/// own, is taken for none of the interpreter's, so its classes order as
/// unknown, the decline.
///
/// What the interpreter's module imports in turn is the interpreter's too:
/// `decimal` binds `_decimal`'s class, and a program replacing that
/// accelerator, or a class the module binds, changes the interpreter
/// (`docs/explanation/soundness.md`).
///
/// Read once for each module object and kept under its name, so a
/// `sys.modules` entry replaced is read again, and the names being those of
/// [`STDLIB_VALUE_TYPES`] and `zoneinfo`, the record holds seven at most. It is a dict, so a
/// module the record lets go of is released with no lock held.
fn ships_with_the_interpreter(
    name: &Bound<'_, PyString>,
    module: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    static READ: PyOnceLock<Py<PyDict>> = PyOnceLock::new();
    let py = module.py();
    let read = READ
        .get_or_try_init(py, || Ok::<_, PyErr>(PyDict::new(py).unbind()))?
        .bind(py);
    if let Some(held) = read.get_item(name)? {
        let held = held.cast_into::<PyTuple>()?;
        if held.get_borrowed_item(0)?.is(module) {
            return held.get_borrowed_item(1)?.is_truthy();
        }
    }
    let verdict = placed_in_the_standard_library(module)?;
    read.set_item(name, (module, verdict))?;
    Ok(verdict)
}

/// The name of the archive the interpreter's default path reads its standard
/// library from, `python315.zip`, which its `getpath` module writes: the digits
/// of its version and, off Windows, the `t` of a free-threaded build. It stands
/// beside the library's directory, and Windows' embeddable package and Pyodide
/// ship the library in it alone.
fn the_interpreters_archive(py: Python<'_>) -> String {
    let version = py.version_info();
    archive_named(
        (version.major, version.minor),
        cfg!(Py_GIL_DISABLED),
        cfg!(windows),
    )
}

/// The archive's name for a version, a free-threaded build and a platform
/// ([`the_interpreters_archive`]).
fn archive_named((major, minor): (u8, u8), free_threaded: bool, windows: bool) -> String {
    let threads = if free_threaded && !windows { "t" } else { "" };
    format!("python{major}{minor}{threads}.zip")
}

/// Whether the import system loaded `module` from the interpreter itself or
/// from the standard library's directory or archive
/// ([`ships_with_the_interpreter`]).
fn placed_in_the_standard_library(module: &Bound<'_, PyAny>) -> PyResult<bool> {
    static ROOT: PyOnceLock<Option<PathBuf>> = PyOnceLock::new();
    let py = module.py();
    let spec = module.getattr_opt(intern!(py, "__spec__"))?;
    let Some(origin) = spec
        .filter(|spec| !spec.is_none())
        .map(|spec| spec.getattr_opt(intern!(py, "origin")))
        .transpose()?
        .flatten()
        .and_then(|origin| origin.extract::<String>().ok())
    else {
        return Ok(false);
    };
    if origin == "frozen" || origin == "built-in" {
        return Ok(true);
    }
    let resolved = |path: &str| -> PyResult<String> {
        let paths = py.import(intern!(py, "os"))?.getattr(intern!(py, "path"))?;
        let real = paths.call_method1(intern!(py, "realpath"), (path,))?;
        paths
            .call_method1(intern!(py, "normcase"), (real,))?
            .extract()
    };
    let root = ROOT.get_or_try_init(py, || {
        let stdlib = py
            .import(intern!(py, "sysconfig"))?
            .call_method1(intern!(py, "get_path"), ("stdlib",))?;
        if stdlib.is_none() {
            return Ok::<_, PyErr>(None);
        }
        Ok(Some(resolved(&stdlib.extract::<String>()?)?.into()))
    })?;
    let Some(root) = root else {
        return Ok(false);
    };
    let origin = PathBuf::from(resolved(&origin)?);
    Ok(origin.starts_with(root)
        || origin.starts_with(root.with_file_name(the_interpreters_archive(py))))
}

/// The digits past which a bound is not rounded to an `int`: the
/// interpreter's own default for the conversions between an `int` and its
/// text, whose time is quadratic in the digits
/// (`sys.int_info.default_max_str_digits`).
///
/// Rounding a `Decimal` to an `int` is such a conversion. It takes 0.3 ms at
/// this many digits, 160 ms at a hundred thousand and 13 s at a million, and a
/// `Decimal` carries an exponent far past that, so an unbounded rounding is a
/// relation that does not end.
const ROUNDED_DIGITS: i64 = 4300;

/// Whether rounding `value` to an `int` is a conversion past
/// [`ROUNDED_DIGITS`]: a `Decimal` whose leading digit sits that far up. An
/// `int`, a `float` and a `Fraction` round in time linear in what they hold.
fn rounds_past_its_digits(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    if !is_the_decimal_class(&value.get_type())? {
        return Ok(false);
    }
    let leading: i64 = value
        .call_method0(intern!(value.py(), "adjusted"))?
        .extract()?;
    Ok(leading >= ROUNDED_DIGITS)
}

/// `sys.modules`, the modules imported so far, read once.
static SYS_MODULES: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

/// How the values of `ty` order, where it is exactly a value type, whose order,
/// `%` and length are its equality's: `complex`, `bytearray`, `range`, a builtin
/// container, or one of [`STDLIB_VALUE_TYPES`].
///
/// Asked by identity with the class the module that defines it binds, never by
/// the `__module__` or the name a class states: a class body can state any.
/// And the module is the interpreter's ([`ships_with_the_interpreter`]): one of
/// the program's own can take a standard-library name. A module not imported
/// defines no class a value has, so it is looked up among the imported ones
/// and never imported here. A subclass is none of these. The name the class
/// states says which one module to ask, and it can only say no: a class of
/// another name is none of them.
fn value_type(ty: &Bound<'_, PyType>) -> PyResult<Option<Line>> {
    let py = ty.py();
    let builtins = [
        PyComplex::type_object(py),
        PyByteArray::type_object(py),
        PyRange::type_object(py),
        PyTuple::type_object(py),
        PyList::type_object(py),
        PyDict::type_object(py),
        PySet::type_object(py),
        PyFrozenSet::type_object(py),
    ];
    if builtins.iter().any(|builtin| ty.is(builtin)) {
        return Ok(Some(Line::One));
    }
    Ok(library_class(ty)?.map(Line::of))
}

/// The name of the class of [`STDLIB_VALUE_TYPES`] that `ty` exactly is.
fn library_class(ty: &Bound<'_, PyType>) -> PyResult<Option<&'static str>> {
    static MODULES: PyOnceLock<Vec<Py<PyString>>> = PyOnceLock::new();
    let py = ty.py();
    let named = name_of(ty)?;
    let name = named.to_cow()?;
    let listed = STDLIB_VALUE_TYPES
        .iter()
        .zip(0..)
        .find_map(|((_, classes), at)| {
            let class = classes.iter().find(|class| **class == name)?;
            Some((at, *class))
        });
    let Some((at, class)) = listed else {
        return Ok(None);
    };
    let modules = MODULES.get_or_init(py, || {
        STDLIB_VALUE_TYPES
            .iter()
            .map(|(module, _)| PyString::intern(py, module).unbind())
            .collect()
    });
    let Some(module) = modules.get::<usize>(at) else {
        return Ok(None);
    };
    Ok(is_stdlib_class(ty, module.bind(py), &named)?.then_some(class))
}

/// What tells two values of one library type apart, each of them a value nothing
/// changes and its `repr` writes whole: what every question asked of one reads, so
/// two it does not tell apart are one [Alu21, App. A.9, p. 399].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Told {
    /// Its `==`: two equal ones are one value under one `repr`.
    Equality,
    /// Its `repr`, which writes what its `==` does not read: a `Decimal`'s exponent,
    /// the sign of a `complex`'s zero, the stop of an empty `range`, and the case of
    /// a Windows path. One may equal nothing, as a `nan` does.
    Text,
    /// Its `repr`, which writes the `fold` its `==` does not read, and its zone
    /// ([`zone_named_by_address`]).
    Zone,
}

impl Told {
    /// What tells two values of `ty` apart, `None` for a type whose values change or
    /// whose `==` is a program's own.
    pub(crate) fn of(ty: &Bound<'_, PyType>) -> PyResult<Option<Told>> {
        let py = ty.py();
        if ty.is(PyComplex::type_object(py)) || ty.is(PyRange::type_object(py)) {
            return Ok(Some(Told::Text));
        }
        Ok(library_class(ty)?.map(|class| match class {
            "datetime" | "time" => Told::Zone,
            "Decimal" | "PurePath" | "PureWindowsPath" | "Path" | "WindowsPath" => Told::Text,
            _ => Told::Equality,
        }))
    }
}

/// The zone of a `datetime` or a `time` whose `repr` does not say which zone it is:
/// any but a `timezone`, whose `repr` is its offset and its name. A `ZoneInfo` read
/// from a file prints the file, and a zone of the program's own prints what it likes.
pub(crate) fn zone_named_by_address<'py>(
    value: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let py = value.py();
    let zone = value.getattr(intern!(py, "tzinfo"))?;
    Ok((!zone.is_none() && !is_the_fixed_zone_class(&zone.get_type())?).then_some(zone))
}

/// Whether the values `==` joins to `value` read alike to a pattern, a length,
/// a bound and a step: [`LeafRelations::equal_values_read_alike`] of its class.
///
/// Those atoms read an `int`, a `float`, a `str` or `bytes` through the
/// builtin's storage, so a subclass of one reads alike where it keeps the
/// builtin's `__eq__` -- an `IntEnum` does -- and not where its `__eq__` is its
/// own. Any other class reads alike where it compares by identity, the equal
/// values being one, or where it is exactly one of the value types whose
/// order, `%` and length are their equality's ([`value_type`]):
/// `Decimal`, `Fraction`, the date types, `complex`. A `datetime` of a zone that
/// changes its clock is the exception ([`has_one_offset`]): the hour an autumn
/// repeats is one hour to its `==` and two instants to a bound in another zone.
/// A user class with an `__eq__` of its own is read as unknown, whatever module
/// it names.
///
/// Asked of the class Python reports, through `issubclass` and attribute
/// lookups a metaclass can answer, so it can raise, and the caller hears what
/// it raised.
fn equal_values_read_alike(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    if kind_of(value).is_some() {
        return Ok(true);
    }
    let py = value.py();
    let ty = value.get_type();
    if let Some(builtin) = builtin_base(&ty)? {
        return keeps(&ty, &builtin, &[intern!(py, "__eq__")]);
    }
    if compares_by_identity(&ty)? {
        return Ok(true);
    }
    answers_for_its_equals(value, value_type(&ty)?)
}

/// Whether a bound or a step on `operand` answers equal values alike:
/// [`LeafRelations::answers_equal_values_alike`] of its class.
///
/// It does where no method of the operand's own is asked: an exact builtin, one
/// keeping its builtin's comparisons and `__rmod__`, or one of the value types,
/// beside a `datetime` with one offset ([`has_one_offset`]).
fn answers_equal_values_alike(operand: &Bound<'_, PyAny>) -> PyResult<bool> {
    if kind_of(operand).is_some() {
        return Ok(true);
    }
    let ty = operand.get_type();
    if let Some(builtin) = builtin_base(&ty)?
        && !keeps(&ty, &builtin, &[intern!(operand.py(), "__rmod__")])?
    {
        return Ok(false);
    }
    answers_for_its_equals(operand, line_the_walk_reads(operand)?)
}

/// Whether `value`, of a type ordering as `line` says, reads as every value equal
/// to it does: one of no known line does not, and a `datetime` does where its zone
/// keeps one offset ([`has_one_offset`]).
fn answers_for_its_equals(value: &Bound<'_, PyAny>, line: Option<Line>) -> PyResult<bool> {
    match line {
        None => Ok(false),
        Some(Line::Dated) => has_one_offset(value),
        Some(Line::One | Line::Scoped) => Ok(true),
    }
}

/// Whether a `datetime` is of no zone that changes its clock: a naive one, or one
/// whose zone keeps one offset at every date, a `timezone` or a `ZoneInfo` such as
/// `UTC`'s.
///
/// Python orders two datetimes of one zone by the clock, without reading `fold`,
/// and two of two zones by the instant. Where every offset is one, the clock and
/// the instant order alike and the values stand on one line. Where a clock is
/// put back, 01:30 names two instants, so a value of that zone and a value of
/// another read a bound there by two orders.
///
/// A zone says it keeps one offset by giving it with no date asked,
/// `utcoffset(None)`. A `tzinfo` of the program's own can say anything, so its
/// word is not taken.
fn has_one_offset(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    let py = value.py();
    let zone = value.getattr(intern!(py, "tzinfo"))?;
    if zone.is_none() {
        return Ok(true);
    }
    let asked = intern!(py, "utcoffset");
    Ok(is_a_library_zone(&zone.get_type())? && !zone.call_method1(asked, (py.None(),))?.is_none())
}

/// Whether `ty` is exactly one of the two zones the standard library defines,
/// `timezone` and `ZoneInfo` ([`is_stdlib_class`]): each has an offset at every
/// date, one Python holds strictly between a day before UTC and a day after.
fn is_a_library_zone(ty: &Bound<'_, PyType>) -> PyResult<bool> {
    let py = ty.py();
    let (module, name) = (intern!(py, "zoneinfo"), intern!(py, "ZoneInfo"));
    Ok(is_the_fixed_zone_class(ty)? || is_stdlib_class(ty, module, name)?)
}

/// Whether two values of one library type are one: under one `repr`, and a `datetime`'s
/// or a `time`'s zones one zone.
///
/// `==` is asked first, since two values written alike are equal, and it compares two
/// `datetime`s of one zone object by their fields, running nothing of the zone's.
pub(crate) fn one_library_value(
    told: Told,
    left: &Bound<'_, PyAny>,
    right: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    let py = left.py();
    let written_alike = || left.repr()?.as_any().eq(right.repr()?);
    match told {
        Told::Equality => left.eq(right),
        Told::Text => Ok(left.eq(right)? && written_alike()?),
        Told::Zone => {
            let zone = intern!(py, "tzinfo");
            if left.getattr(zone)?.is(&right.getattr(zone)?) {
                let fold = intern!(py, "fold");
                return Ok(left.eq(right)? && left.getattr(fold)?.eq(right.getattr(fold)?)?);
            }
            let named = |value| Ok::<_, PyErr>(zone_named_by_address(value)?.is_some());
            Ok(!named(left)? && !named(right)? && written_alike()?)
        }
    }
}

/// Whether `ty` is exactly the standard library's `timezone` ([`is_stdlib_class`]).
fn is_the_fixed_zone_class(ty: &Bound<'_, PyType>) -> PyResult<bool> {
    let py = ty.py();
    let (module, name) = (intern!(py, "datetime"), intern!(py, "timezone"));
    is_stdlib_class(ty, module, name)
}

/// Whether every value reads two operands of `order` by that order, so one bound
/// entails another, as Sub-Base asks of two refinements [JV20, Fig. 3.4], and two
/// leave no value between them. The operands are ones [`line_the_walk_reads`]
/// answers for, and `lines` is what it says of each.
///
/// Of two scopes of one IPv6 address each is greater than the other, so the greater
/// is asked whether the other is less.
fn stand_on_one_line(
    left: &Bound<'_, PyAny>,
    right: &Bound<'_, PyAny>,
    lines: [Line; 2],
    order: core::cmp::Ordering,
) -> PyResult<bool> {
    match lines {
        [Line::Dated, _] => two_dates_stand_alike(left, right, order),
        [Line::Scoped, _] => Ok(order.is_le() || right.lt(left)?),
        _ => Ok(true),
    }
}

/// Whether every `datetime` reads two others by `order`, theirs.
///
/// All do where each of the two has one offset ([`has_one_offset`]). A value is
/// otherwise read by the clock beside one of its own zone and by the instant beside
/// any other, and the two readings of one pair differ by the difference of two
/// offsets, under two days. So two datetimes two days apart are ordered alike by
/// every value, whatever the zones. Two nearer ones of one zone are where the clock
/// and the instant order them alike, since a value reads both by the one or both by
/// the other.
fn two_dates_stand_alike(
    left: &Bound<'_, PyAny>,
    right: &Bound<'_, PyAny>,
    order: core::cmp::Ordering,
) -> PyResult<bool> {
    if has_one_offset(left)? && has_one_offset(right)? {
        return Ok(true);
    }
    let py = left.py();
    let name = intern!(py, "tzinfo");
    let (here, there) = (left.getattr(name)?, right.getattr(name)?);
    if !(is_a_library_zone(&here.get_type())? && is_a_library_zone(&there.get_type())?) {
        return Ok(false);
    }
    let apart = left.sub(right)?.abs()?;
    if apart.getattr(intern!(py, "days"))?.extract::<i64>()? >= 2 {
        return Ok(true);
    }
    if !here.is(&there) {
        return Ok(false);
    }
    let utc = PyTzInfo::utc(py)?;
    let left = left.call_method1(intern!(py, "astimezone"), (&utc,))?;
    let right = right.call_method1(intern!(py, "astimezone"), (&utc,))?;
    Ok(left.compare(right)? == order)
}

/// How a bound's operand orders, where that is as the walk reads it: an exact
/// builtin, a builtin subclass keeping every comparison and rounding method of its
/// builtin, or exactly one of the value types whose order is their equality's
/// ([`value_type`]). Whether two such operands stand on one line is a
/// question of the pair ([`stand_on_one_line`]).
///
/// The walk asks `x >= b` of a value `x`, which reads a builtin subclass's
/// operand through the builtin's storage unless the subclass overrides the
/// reflected method, while the rules order two operands through `==` first
/// and round one through `__floor__` and `__ceil__`. A subclass with its own
/// `__eq__` is one bound to the rules and another to the walk -- `Mod7(1) == 8`,
/// and `1 >= Mod7(1)` reads `1` -- and one with its own order reads the other
/// way round. Any other class orders as unknown: Python implies no
/// relationship among a class's comparison operators (the data model, "Basic
/// customization"), and the walk reads `>=` alone.
fn line_the_walk_reads(value: &Bound<'_, PyAny>) -> PyResult<Option<Line>> {
    if kind_of(value).is_some() {
        return Ok(Some(Line::One));
    }
    let py = value.py();
    let ty = value.get_type();
    let Some(builtin) = builtin_base(&ty)? else {
        return value_type(&ty);
    };
    let kept = keeps(
        &ty,
        &builtin,
        &[
            intern!(py, "__eq__"),
            intern!(py, "__lt__"),
            intern!(py, "__le__"),
            intern!(py, "__gt__"),
            intern!(py, "__ge__"),
            intern!(py, "__floor__"),
            intern!(py, "__ceil__"),
        ],
    )?;
    Ok(kept.then_some(Line::One))
}

/// The builtin whose storage the atoms read a value of `ty` through -- `int`,
/// `float`, `str` or `bytes` -- where `ty` derives from one.
fn builtin_base<'py>(ty: &Bound<'py, PyType>) -> PyResult<Option<Bound<'py, PyType>>> {
    let py = ty.py();
    for builtin in [
        PyInt::type_object(py),
        PyFloat::type_object(py),
        PyString::type_object(py),
        PyBytes::type_object(py),
    ] {
        if ty.is_subclass(&builtin)? {
            return Ok(Some(builtin));
        }
    }
    Ok(None)
}

/// Whether `ty` resolves each of `names` its builtin has to what the builtin
/// resolves it to, each read where Python dispatches it ([`special_lookup`]):
/// a metaclass answering the name with the builtin's keeps no method the
/// class's own namespace replaces. A subclass inherits every name the builtin
/// has, so one the builtin lacks is no method of its to keep.
pub(crate) fn keeps<'py>(
    ty: &Bound<'py, PyType>,
    builtin: &Bound<'py, PyType>,
    names: &[&Bound<'py, PyString>],
) -> PyResult<bool> {
    for name in names {
        if let Some(theirs) = special_lookup(builtin, name)?
            && !special_lookup(ty, name)?.is_some_and(|mine| mine.is(&theirs))
        {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Whether `ty`, a class deriving from `builtin`, answers `name` with a method
/// that is not the builtin's: one written over it, or one the builtin lacks, as
/// a `list` lacks `__mod__`. Read where Python dispatches it, as [`keeps`] is.
pub(crate) fn writes<'py>(
    ty: &Bound<'py, PyType>,
    builtin: &Bound<'py, PyType>,
    name: &Bound<'py, PyString>,
) -> PyResult<bool> {
    let theirs = special_lookup(builtin, name)?;
    let mine = special_lookup(ty, name)?;
    Ok(match (mine, theirs) {
        (Some(mine), Some(theirs)) => !mine.is(&theirs),
        (mine, _) => mine.is_some(),
    })
}

impl PoolRelations<'_, '_> {
    /// The members of an enumeration that *is* the union of them, if this class
    /// is one.
    ///
    /// Reading a class as the union of `list(cls)` is sound only when every
    /// instance of the class is one of the values listed, and that takes each of
    /// these:
    ///
    /// * it is an enumeration, so the members are fixed when the class is
    ///   created;
    /// * it is **not a `Flag`**. A flag's `|` builds instances the class never
    ///   listed: `P.A | P.B` is an instance of `P`, and `list(P)` is
    ///   `[P.A, P.B]`. Reading `P` as that union would make
    ///   `P <= Literal[P.A, P.B]` true with `P.A | P.B` standing against it,
    ///   and would decide `P & ~Literal[P.A, P.B]` empty although it admits
    ///   that value.
    /// * it **has at least one member**. An enumeration with none can still be
    ///   subclassed -- that is how an enum base class is written -- so its
    ///   instances are its subclasses' members, and reading it as the empty
    ///   union would make it a subtype of `nothing`.
    /// * two members are two values, which is the identity check. An `IntEnum`
    ///   fails it because its members equal the integers behind them.
    /// * the class makes no instance but by looking a member up
    ///   ([`lists_every_instance`]). A `_missing_` of its own makes one --
    ///   `E(5)` -- and a metaclass's own `__iter__` or `__call__` can hide a
    ///   member from the list or build an instance past the lookup.
    /// * it **has no subclass** ([`has_no_subclass`]). A class statement
    ///   cannot derive from an enumeration with members, but `__bases__`
    ///   assigned to a plain class can, from `CPython` 3.15, and that class's
    ///   own constructor makes an instance that is no member.
    ///
    /// A class failing any of them stays the `isinstance` atom it was, which is
    /// sound for every enumeration and merely less complete.
    pub(crate) fn enum_members<'py>(
        &self,
        class: &Bound<'py, PyAny>,
    ) -> Option<Vec<Bound<'py, PyAny>>> {
        let py = class.py();
        let class = class.cast::<PyType>().ok()?;
        let (meta, flag, base) = enum_types(py)?;
        // The metaclass Python laid down, which is what lists the members and
        // makes an instance: `isinstance` reads a `__class__` past it on a
        // miss, and this is asked of every class a query reads.
        if !self.heard(class.get_type().is_subclass(meta.bind(py)))? {
            return None;
        }
        if self.heard(class.is_subclass(flag.bind(py)))? {
            return None;
        }
        if !self.compares_by_identity(class)? {
            return None;
        }
        if !self.heard(lists_every_instance(class, meta.bind(py), base.bind(py)))? {
            return None;
        }
        if !self.heard(has_no_subclass(class))? {
            return None;
        }
        let members: Vec<Bound<'py, PyAny>> = self.heard(
            class
                .try_iter()
                .and_then(|members| members.take(MAX_ENUM_MEMBERS + 1).collect()),
        )?;
        (!members.is_empty() && members.len() <= MAX_ENUM_MEMBERS).then_some(members)
    }

    pub(crate) fn is_member(&self, schema: &Schema, value: &Bound<'_, PyAny>) -> Option<bool> {
        // These leaf-subtype probes run on transient schemas during compilation,
        // not on a finished validator, so they carry no precomputed index; the
        // walk falls back to its general path for any record or union here. A
        // fatal signal the walk records is kept for the query, and a query
        // already interrupted runs no more of them.
        self.is_member_under(schema, value, &ValidatorIndex::default())
    }

    /// Whether `schema` admits every one of `values`, in three answers: `false`
    /// where its walk refuses one, `true` where it admits each, and `None`
    /// where it stopped on one and refused none, since a stop decides nothing
    /// ([`Self::is_member_under`]). A refusal decides the answer whatever a
    /// value before it stopped on. One index is built for the values, as
    /// [`Self::strings_admitted`] builds one for its texts.
    pub(crate) fn admits_every(
        &self,
        schema: &Schema,
        values: &[Bound<'_, PyAny>],
    ) -> Option<bool> {
        let index = build_index(self.py, schema, self.definitions, self.literals);
        let mut every = Some(true);
        for value in values {
            match self.is_member_under(schema, value, &index) {
                Some(true) => {}
                Some(false) => return Some(false),
                None => every = None,
            }
        }
        every
    }

    /// Whether `value` is a member of `subject` and not of `supertype`, each walk
    /// finishing without a stop: a value of the difference, which refutes
    /// `subject <= supertype` [FCB08, §4.1].
    ///
    /// Asked in three answers as [`Self::admits_every`] asks: a value the
    /// subject's walk stopped on is no member of it, and one the supertype's
    /// walk stopped on is no value outside it, so neither refutes.
    pub(crate) fn finds_outside(
        &self,
        subject: &Schema,
        supertype: &Schema,
        value: &Bound<'_, PyAny>,
    ) -> bool {
        let is_member = |schema| {
            let index = build_index(self.py, schema, self.definitions, self.literals);
            self.is_member_under(schema, value, &index)
        };
        is_member(supertype) == Some(false) && is_member(subject) == Some(true)
    }

    /// [`Self::is_member`] under an `index` built for `schema`, for a probe
    /// that walks several values through it.
    ///
    /// **A walk that stopped decides nothing**, so the probe answers in three
    /// values. The walk refuses a value it stopped on -- a predicate that raised,
    /// the depth bound -- and refuses it from the set's complement as well
    /// (`docs/explanation/soundness.md`), so a bare refusal is no value outside the set:
    /// read as one, a literal is refuted below `T | ~T`. A refusal is read as a
    /// complement reads its inner walk ([`WalkMode::Settle`]), where a stop is
    /// the third value; an admission needs no such reading, no stop admitting
    /// anything, and where a settling walk met a stop the plain walk is asked
    /// whether a later branch admits.
    fn is_member_under(
        &self,
        schema: &Schema,
        value: &Bound<'_, PyAny>,
        index: &ValidatorIndex,
    ) -> Option<bool> {
        match self.walk(schema, value, index, WalkMode::Settle)? {
            (false, _) => Some(false),
            (true, None) => Some(true),
            (true, Some(_)) => self
                .walk(schema, value, index, WalkMode::Fast)?
                .0
                .then_some(true),
        }
    }

    /// One walk of `value` through `schema` in `mode`: whether it admitted, and
    /// the stop it met, or `None` where a fatal signal ended it or the value
    /// moved while it was read, which is no answer whatever the walk decided.
    fn walk(
        &self,
        schema: &Schema,
        value: &Bound<'_, PyAny>,
        index: &ValidatorIndex,
        mode: WalkMode,
    ) -> Option<(bool, Option<Code>)> {
        if self.fatal.borrow().is_some() {
            return None;
        }
        self.walked.set(true);
        let state = WalkState::new();
        let ctx = Ctx {
            pool: self.literals,
            defs: self.definitions,
            index,
            state: &state,
            mode,
        };
        let admitted = member(
            schema,
            &Value::Py(value),
            &mut Unwritten::default().frame(ctx),
        );
        if let Some(err) = state.take_fatal() {
            self.keep_if_fatal(err);
            return None;
        }
        (state.moves() == 0).then(|| (admitted, state.signals.stopped.get()))
    }
}

/// The kind a constant belongs to, or `None` where the partition does not name
/// one.
///
/// A literal pins `type(x)` exactly, so its kind is its constant's type. Exact
/// types only: a subclass of `int` is not `Kind::Int`'s extension, and any
/// other type is a kind the partition does not name. Both decline, which leaves
/// every reading of this conservative rather than wrong.
///
/// Two callers, and they ask the same question for different reasons. The
/// oracle asks it to tell two literals apart; the frontend asks it to know
/// whether a constraint can be put to a literal's values at all, since
/// `Annotated[Literal[1], MinLen(1)]` is `Annotated[int, MinLen(1)]` one value
/// narrower and has to be refused for the same reason. One reading, so the two
/// cannot come to different answers about what a constant is.
pub(crate) fn kind_of(value: &Bound<'_, PyAny>) -> Option<Kind> {
    if value.is_none() {
        return Some(Kind::NoneType);
    }
    let py = value.py();
    let ty = value.get_type();
    [
        (Kind::Bool, PyBool::type_object(py)),
        (Kind::Int, PyInt::type_object(py)),
        (Kind::Float, PyFloat::type_object(py)),
        (Kind::Str, PyString::type_object(py)),
        (Kind::Bytes, PyBytes::type_object(py)),
    ]
    .into_iter()
    .find_map(|(tag, exact)| ty.is(&exact).then_some(tag))
}

/// The kind whose builtin `value`'s type strictly derives from, and `None` for a
/// value of a builtin itself and for one that derives from none.
///
/// [`kind_of`] asks what a constant *is*; this asks what a subclass's instance
/// *holds*. The kinds a type's flags name are asked before the three a call into
/// the interpreter answers.
pub(crate) fn kind_beneath(value: &Bound<'_, PyAny>) -> Option<Kind> {
    // A `bool` is an `int` that no class derives from: its own builtin.
    if value.is_exact_instance_of::<PyBool>() {
        return None;
    }
    let (kind, exact) = if value.is_instance_of::<PyInt>() {
        (Kind::Int, value.is_exact_instance_of::<PyInt>())
    } else if value.is_instance_of::<PyString>() {
        (Kind::Str, value.is_exact_instance_of::<PyString>())
    } else if value.is_instance_of::<PyBytes>() {
        (Kind::Bytes, value.is_exact_instance_of::<PyBytes>())
    } else if value.is_instance_of::<PyList>() {
        (Kind::List, value.is_exact_instance_of::<PyList>())
    } else if value.is_instance_of::<PyTuple>() {
        (Kind::Tuple, value.is_exact_instance_of::<PyTuple>())
    } else if value.is_instance_of::<PyDict>() {
        (Kind::Dict, value.is_exact_instance_of::<PyDict>())
    } else if value.is_instance_of::<PyFloat>() {
        (Kind::Float, value.is_exact_instance_of::<PyFloat>())
    } else if value.is_instance_of::<PySet>() {
        (Kind::Set, value.is_exact_instance_of::<PySet>())
    } else if value.is_instance_of::<PyFrozenSet>() {
        (Kind::FrozenSet, value.is_exact_instance_of::<PyFrozenSet>())
    } else {
        return None;
    };
    (!exact).then_some(kind)
}

/// The builtin type whose direct values have `kind`.
///
/// The inverse of the table [`layout_of`] scans, and the two are the same fact
/// read in the two directions a class question needs. `NoneType` has no builtin
/// to name here -- its one value is a singleton rather than a constructor's --
/// so it declines.
fn builtin_of(py: Python<'_>, kind: Kind) -> Option<Bound<'_, PyType>> {
    Some(match kind {
        Kind::Bool => PyBool::type_object(py),
        Kind::Int => PyInt::type_object(py),
        Kind::Str => PyString::type_object(py),
        Kind::Bytes => PyBytes::type_object(py),
        Kind::Float => PyFloat::type_object(py),
        Kind::Tuple => PyTuple::type_object(py),
        Kind::FrozenSet => PyFrozenSet::type_object(py),
        Kind::List => PyList::type_object(py),
        Kind::Set => PySet::type_object(py),
        Kind::Dict => PyDict::type_object(py),
        Kind::NoneType => return None,
    })
}

/// The class that lays down `ty`'s instance layout, and the kind that layout
/// confines an instance to.
///
/// Python refuses a class deriving from two others unless the layout one lays
/// down extends the other's: `class C(int, str)` is "multiple bases have
/// instance lay-out conflict", and so is `class C(A, B)` for two classes whose
/// `__slots__` each add a slot over `object`. The class laying down a layout is
/// the first on the `__base__` chain that does -- one of the nine builtins
/// below, or a class that lays down one of its own ([`lays_down_its_own`]) --
/// and a class
/// built on none of them carries no layout, which conflicts with nothing and
/// confines nothing: `class Both(Plain, MyStr)` builds, so a plain class and a
/// `str` subclass do share instances, and those instances are strings.
///
/// The kind is the builtin's alone. A class whose `__slots__` add to a `str`
/// lays down a layout of its own and its instances are still strings; one whose
/// `__slots__` add to `object` lays down a layout and its instances are of no
/// listed kind, which is the reading [`Class::lays_down_a_layout`] carries.
///
/// Reading a class's own `__slots__` runs its code, and an error it raises is
/// the caller's to hear, as every other probe's is.
fn layout_of<'py>(ty: &Bound<'py, PyType>) -> PyResult<(Option<Bound<'py, PyType>>, Option<Kind>)> {
    let py = ty.py();
    let builtins = [
        (PyInt::type_object(py), Kind::Int),
        (PyString::type_object(py), Kind::Str),
        (PyBytes::type_object(py), Kind::Bytes),
        (PyFloat::type_object(py), Kind::Float),
        (PyTuple::type_object(py), Kind::Tuple),
        (PyFrozenSet::type_object(py), Kind::FrozenSet),
        (PyList::type_object(py), Kind::List),
        (PySet::type_object(py), Kind::Set),
        (PyDict::type_object(py), Kind::Dict),
    ];
    // `bool` derives from `int`, so its kind is `Int` and not `Bool`, and a
    // `bool` and an `int` subclass land in one part rather than two -- which is
    // right: `bool` is final, so an `int` subclass is never a boolean, and the
    // pair is disjoint for a reason the layout does not carry.
    //
    // Walked along `__base__`, the chain Python lays an instance out on, and
    // never along `__mro__` or `issubclass`, which read the order a
    // metaclass's `mro()` writes: one that leaves `int` out of it makes no
    // instance of the class less of an `int`.
    let (mut solid, mut kind) = (None, None);
    let mut at = Some(ty.clone());
    while let Some(class) = at {
        if let Some((_, of)) = builtins.iter().find(|(builtin, _)| class.is(builtin)) {
            kind = Some(*of);
            solid.get_or_insert(class);
            break;
        }
        if solid.is_none() && lays_down_its_own(&class)? {
            solid = Some(class.clone());
        }
        at = base_of(&class)?;
    }
    // A type defined in C can derive from a builtin it does not lay out on:
    // numpy's `float64` has `floating` for its `__base__`, `float` on its order,
    // and a `float`'s storage in its instance. A builtin on the order is one the
    // instance holds, since `type` refuses an `mro()` naming a base whose layout
    // the class does not extend. So the two chains part in one direction each: an
    // order can hide a builtin, which is why the walk above is the first reading,
    // and cannot add one.
    if kind.is_none() {
        for class in mro_of(ty.as_any())?.try_iter()? {
            let class = class?;
            if let Some((_, of)) = builtins.iter().find(|(builtin, _)| class.is(builtin)) {
                kind = Some(*of);
                break;
            }
        }
    }
    Ok((solid, kind))
}

/// `type`'s own readers of a class's `__base__`, `__mro__` and `__dict__`:
/// each descriptor's `__get__`, read once.
static TYPE_BASE: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
static TYPE_MRO: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
static TYPE_DICT: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

/// What `type`'s own descriptor `name` reads of `of`, the descriptor kept in
/// `held`: the value Python laid down, which a metaclass defining an attribute
/// of that name does not answer for, as `inspect.getattr_static` reads it. A
/// class whose metaclass is `type` itself is asked by name, which finds those
/// descriptors first, `type`'s being data descriptors: it is nearly every
/// class, and the descriptor's call costs a relation between two dataclasses
/// three percent.
#[inline]
fn read_by_type<'py>(
    held: &'static PyOnceLock<Py<PyAny>>,
    name: &Bound<'py, PyString>,
    of: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    if made_by_type(of) {
        return of.getattr(name);
    }
    read_through_type(held, name, of)
}

/// [`read_by_type`] for a class with a metaclass of its own, out of line.
#[cold]
#[inline(never)]
fn read_through_type<'py>(
    held: &'static PyOnceLock<Py<PyAny>>,
    name: &Bound<'py, PyString>,
    of: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = of.py();
    let get = held.get_or_try_init(py, || {
        Ok::<_, PyErr>(
            PyType::type_object(py)
                .getattr(intern!(py, "__dict__"))?
                .get_item(name)?
                .getattr(intern!(py, "__get__"))?
                .unbind(),
        )
    })?;
    get.bind(py).call1((of,))
}

/// Whether `class`'s metaclass is `type` itself, compared by address: the
/// reference two owned types would take and give back costs more than the
/// lookup this decides to make.
#[inline]
fn made_by_type(class: &Bound<'_, PyAny>) -> bool {
    class.get_type_ptr() == PyType::type_object_raw(class.py())
}

/// The class Python lays `ty`'s instances out on, or `None` for `object`.
fn base_of<'py>(ty: &Bound<'py, PyType>) -> PyResult<Option<Bound<'py, PyType>>> {
    let name = intern!(ty.py(), "__base__");
    Ok(read_by_type(&TYPE_BASE, name, ty)?
        .cast_into::<PyType>()
        .ok())
}

/// The method resolution order Python laid down for `ty`, which `isinstance`
/// and attribute lookup read.
fn mro_of<'py>(ty: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    read_by_type(&TYPE_MRO, intern!(ty.py(), "__mro__"), ty)
}

/// The namespace `ty`'s class statement filled, as Python holds it.
fn namespace_by_type<'py>(ty: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    read_by_type(&TYPE_DICT, intern!(ty.py(), "__dict__"), ty)
}

/// What Python's special-method lookup finds for `name` on `ty`, or `None`
/// where it finds nothing: the first namespace along `ty`'s method resolution
/// order holding the name.
///
/// The interpreter dispatches `len`, `iter`, `==`, a call, `isinstance` and a
/// descriptor's `__set__` through the type's slots, filled from those
/// namespaces, and asks no `__getattribute__` -- not even the metaclass's
/// (the language reference, "Special method lookup"). `getattr` on a class
/// asks its metaclass first, so a metaclass answering the name, by a hook or
/// by a data descriptor of that name, reports a method other than the one
/// Python calls. A class whose metaclass is `type` itself answers `getattr`
/// by exactly this lookup, and is asked that way: it is nearly every class,
/// and one attribute read where the walk below is one a class.
#[inline]
pub(crate) fn special_lookup<'py>(
    ty: &Bound<'py, PyType>,
    name: &Bound<'py, PyString>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    if made_by_type(ty) {
        return ty.getattr_opt(name);
    }
    along_the_mro(ty, name)
}

/// Whether Python's special-method lookup finds `name` on `ty`: the presence
/// [`special_lookup`] reads, asked through [`type_has`] where the metaclass is
/// `type`, since a miss is what most of these questions meet.
#[inline]
fn special_has(ty: &Bound<'_, PyType>, name: &Bound<'_, PyString>) -> PyResult<bool> {
    if made_by_type(ty) {
        return type_has(ty, name);
    }
    Ok(along_the_mro(ty, name)?.is_some())
}

/// The first value of `name` along `ty`'s method resolution order, each
/// namespace read as Python holds it: the lookup for a class with a metaclass
/// of its own, out of line.
#[cold]
#[inline(never)]
fn along_the_mro<'py>(
    ty: &Bound<'py, PyType>,
    name: &Bound<'py, PyString>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    for class in mro_of(ty)?.try_iter()? {
        let namespace = namespace_by_type(&class?)?;
        if namespace.contains(name)? {
            return namespace.get_item(name).map(Some);
        }
    }
    Ok(None)
}

/// `types.MemberDescriptorType`, read once.
static MEMBER_DESCRIPTOR: PyOnceLock<Py<PyType>> = PyOnceLock::new();

/// Whether `value`, found in `ty`'s own namespace, is a slot Python laid down
/// for `ty`: a member descriptor whose `__objclass__` is `ty`. Python makes one
/// for each name a class's `__slots__` lists when it makes the class, and no
/// assignment makes another -- naming `__slots__` afterwards lays nothing down,
/// and one class's descriptor copied into another names its own class.
fn is_own_slot(value: &Bound<'_, PyAny>, ty: &Bound<'_, PyAny>) -> PyResult<bool> {
    let py = value.py();
    let member = MEMBER_DESCRIPTOR.import(py, "types", "MemberDescriptorType")?;
    Ok(value.get_type().is(member) && value.getattr(intern!(py, "__objclass__"))?.is(ty))
}

/// Whether the size of a class made at run time counts the `__dict__` and
/// `__weakref__` pointers of its instances. From 3.12 on they stand before the
/// object, and `shape_differs` in `CPython` compares the sizes alone; below it
/// `extra_ivars` takes them off by offsets no attribute names together.
#[cfg(not(PyPy))]
const SIZE_COUNTS_POINTERS: bool = cfg!(not(Py_3_12));

/// Whether a class lays down an instance layout of its own over the one its
/// base carries.
///
/// It does where its instance is larger than its base's, by `__basicsize__` or
/// by `__itemsize__`: that is the test `CPython` puts to a type in
/// `solid_base`, in `Objects/typeobject.c`, and the layout Python refuses to
/// combine with one that neither extends nor is extended by it. `complex` and
/// `collections.deque` lay down one each, so no class derives from both;
/// `Exception` lays down none, its instance being the one `BaseException` lays
/// down, so `class Both(ValueError, TypeError)` builds and the two share
/// instances. A slot a class defined in Python adds is a pointer more of its
/// size.
///
/// Below 3.12 a class made at run time, in Python or in C, is read by its own
/// `__slots__` instead ([`adds_slots`]): its size counts the `__dict__` and
/// `__weakref__` pointers there ([`SIZE_COUNTS_POINTERS`]), which lay down
/// nothing, so a C one is read as laying down nothing.
///
/// The flags, the base and the two sizes are the ones Python laid down, read
/// through `type`'s own descriptors ([`read_by_type`]) as `solid_base` reads
/// the type object: a metaclass answering any of them lays no layout down.
#[cfg(not(PyPy))]
fn lays_down_its_own(ty: &Bound<'_, PyType>) -> PyResult<bool> {
    static TYPE_BASICSIZE: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    static TYPE_ITEMSIZE: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    let py = ty.py();
    if SIZE_COUNTS_POINTERS && is_heap_type(ty)? {
        return adds_slots(ty);
    }
    let Some(base) = base_of(ty)? else {
        return Ok(false);
    };
    let shape = |of: &Bound<'_, PyType>| -> PyResult<(isize, isize)> {
        Ok((
            read_by_type(&TYPE_BASICSIZE, intern!(py, "__basicsize__"), of)?.extract()?,
            read_by_type(&TYPE_ITEMSIZE, intern!(py, "__itemsize__"), of)?.extract()?,
        ))
    };
    Ok(shape(ty)? != shape(&base)?)
}

/// Whether a class lays down an instance layout of its own: on PyPy, where its
/// own `__slots__` add a slot. PyPy refuses the classes `CPython` refuses but
/// names no size, so a type defined in C is read as laying down nothing, and
/// what `CPython` decides of it PyPy declines.
#[cfg(PyPy)]
fn lays_down_its_own(ty: &Bound<'_, PyType>) -> PyResult<bool> {
    adds_slots(ty)
}

/// Whether a class's own `__slots__` add an instance slot Python laid down.
///
/// Read from the class's own namespace rather than inherited, because a slot is
/// laid down once and a subclass without `__slots__` of its own adds none, and
/// read off the member descriptor each slot is ([`is_own_slot`]) rather than
/// off the names: `__slots__` assigned after the class is made lays nothing
/// down. `__dict__` and `__weakref__` name no slot: they ask for the two
/// pointers a plain instance has anyway, and Python lays down no member for
/// them -- a class listing only those meets any other. A name is one slot, and
/// a sequence of names is each of them; an empty sequence is no slot at all.
///
/// A class without `__slots__` of its own adds none; any other error reading
/// them -- the namespace through a metaclass's hook, the names through an
/// iterable of the class's -- is the caller's.
fn adds_slots(ty: &Bound<'_, PyType>) -> PyResult<bool> {
    let py = ty.py();
    let namespace = namespace_by_type(ty)?;
    // Asked before it is read: most classes declare no slots, and a `KeyError`
    // built for each of them and read for its type costs a relation between
    // two dataclasses more than the rest of its class reading.
    if !namespace.contains(intern!(py, "__slots__"))? {
        return Ok(false);
    }
    let slots = namespace.get_item(intern!(py, "__slots__"))?;
    for name in slot_names(&slots)? {
        let value = namespace.call_method1(intern!(py, "get"), (slot_key(ty, &name)?,))?;
        if is_own_slot(&value, ty)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// The key a slot named `name` is stored under in `ty`'s namespace: the name,
/// or for a private one -- two leading underscores and not two trailing --
/// the name mangled with the class's, as Python stores it.
fn slot_key(ty: &Bound<'_, PyType>, name: &str) -> PyResult<String> {
    if !name.starts_with("__") || name.ends_with("__") {
        return Ok(name.to_owned());
    }
    let owner: String = ty.getattr(intern!(ty.py(), "__name__"))?.extract()?;
    let owner = owner.trim_start_matches('_');
    Ok(if owner.is_empty() {
        name.to_owned()
    } else {
        format!("_{owner}{name}")
    })
}

/// The names a class's own `__slots__` -- one name, or a sequence of them --
/// lists, read once. Iterating them runs the class's code, and what it raises
/// is the caller's; an entry that is not a string names no slot.
fn slot_names(slots: &Bound<'_, PyAny>) -> PyResult<Vec<Box<str>>> {
    let name = |slot: &Bound<'_, PyAny>| {
        slot.cast::<PyString>()
            .ok()
            .and_then(|slot| slot.to_str().ok().map(Box::from))
    };
    if slots.is_instance_of::<PyString>() {
        return Ok(name(slots).into_iter().collect());
    }
    let mut names = Vec::new();
    for slot in slots.try_iter()? {
        names.extend(name(&slot?));
    }
    Ok(names)
}

/// The classes whose own `__getattribute__` is the generic lookup rather than a
/// hook: `object`, which defines it, and the builtins a value's kind is read
/// from, with `BaseException`.
///
/// `CPython` 3.11 to 3.13 put a slot wrapper for the generic lookup in each of
/// those namespaces, and 3.14 puts it in `object`'s alone; read as a hook, it
/// would make every `int` or exception subclass's attributes code's answer on
/// the older releases and not on the newer. The classes whose lookup is their
/// own -- `type`, `super`, a module, `functools.partial` -- are not on the list,
/// and read as hooks on every release: the conservative direction.
const GENERIC_LOOKUP: [fn(Python<'_>) -> Bound<'_, PyType>; 11] = [
    PyAny::type_object,
    PyInt::type_object,
    PyFloat::type_object,
    PyString::type_object,
    PyBytes::type_object,
    PyTuple::type_object,
    PyList::type_object,
    PyDict::type_object,
    PySet::type_object,
    PyFrozenSet::type_object,
    PyBaseException::type_object,
];

/// Where `class` stands in [`GENERIC_LOOKUP`], if it is one of those classes.
fn generic_lookup_position(class: &Bound<'_, PyAny>) -> Option<usize> {
    GENERIC_LOOKUP
        .iter()
        .position(|generic| class.is(generic(class.py())))
}

/// The namespaces of [`GENERIC_LOOKUP`], each read once per process.
///
/// Every one of them is a static type, whose namespace no assignment reaches --
/// `object.x = 1` raises on every interpreter this builds for -- so the reading
/// taken on first sight is the one any later query would take. `object`'s alone
/// holds most of the names a dataclass's `__mro__` defines, which a relation
/// between two classes would otherwise read again for each of them.
static GENERIC_NAMESPACES: [PyOnceLock<NamespaceReading>; GENERIC_LOOKUP.len()] =
    [const { PyOnceLock::new() }; GENERIC_LOOKUP.len()];

/// Whether `ty` has the attribute `name`, as Python's `hasattr` answers.
///
/// From 3.13 that is `PyO3`'s `hasattr`, which calls the interpreter's own.
#[cfg(Py_3_13)]
fn type_has(ty: &Bound<'_, PyType>, name: &Bound<'_, PyString>) -> PyResult<bool> {
    ty.hasattr(name)
}

/// Whether `ty` has the attribute `name`, as Python's `hasattr` answers.
///
/// Before 3.13 `PyO3`'s `hasattr` is a `getattr` whose `AttributeError` is
/// cleared, and on a type object the error's message is formatted before it
/// is. The builtin `hasattr` asks a type through the lookup 3.12 gives it,
/// which answers a miss without building the error; 3.11 builds it either
/// way. On 3.12 that error is most of what reading a dataclass's
/// namespace costs, since every value type that is no data descriptor misses
/// twice.
#[cfg(not(Py_3_13))]
fn type_has(ty: &Bound<'_, PyType>, name: &Bound<'_, PyString>) -> PyResult<bool> {
    static HASATTR: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    let py = ty.py();
    HASATTR
        .get_or_try_init(py, || {
            Ok::<_, PyErr>(py.import("builtins")?.getattr("hasattr")?.unbind())
        })?
        .bind(py)
        .call1((ty, name))?
        .is_truthy()
}

/// Whether each type a class's namespace values have is a data descriptor's,
/// for the one reading of the class's `__mro__`: its namespaces hold a few
/// dozen values of a dozen types, and each type is two `hasattr` questions.
/// Each type is held, so no other takes its address while the reading lasts.
type Descriptors<'py> = Vec<(Bound<'py, PyType>, bool)>;

/// What one class's own namespace contributes to the [`Attributes`] of each
/// class whose `__mro__` it stands on.
#[derive(Clone)]
struct NamespaceReading {
    /// Each name it holds, with what it holds there.
    names: Arc<Namespace>,
    /// Whether it defines `__dict__`, the descriptor serving an instance's
    /// dictionary.
    carries_dict: bool,
    /// Whether it defines `__getattr__`.
    getattr: bool,
    /// Whether it defines a `__getattribute__` other than the generic lookup.
    getattribute: bool,
}

/// Read `base`'s own namespace. A `__getattribute__` it defines is a hook
/// unless `generic` says it is the generic lookup.
///
/// A name is a [`Member::Slot`] where the namespace's own `__slots__` names
/// it and holds the member descriptor Python laid down for it
/// ([`is_own_slot`]), a [`Member::Descriptor`] where its value's type defines
/// `__set__` or `__delete__`, and a [`Member::Plain`] otherwise. A slot whose
/// descriptor an assignment replaced is read as what replaced it: every
/// instance then reads the class's value. A mangled slot name, which
/// `__slots__` spells unmangled, reads as a descriptor: the conservative
/// direction. `__slots__` is found among the items rather than asked for,
/// because asking a namespace without it raises a `KeyError` for every
/// class that has none.
///
/// A class's reading is kept across queries ([`KeptNamespace`]) and handed
/// back where the namespace still holds the same names, each read as the same
/// member: the reading is built from those alone, so it is the one this would
/// build again, and what a fresh reading spends past them -- a copy of each
/// name, their sort, the namespace built from them -- is not spent.
fn read_namespace<'py>(
    base: &Bound<'py, PyAny>,
    generic: bool,
    descriptors: &mut Descriptors<'py>,
) -> PyResult<NamespaceReading> {
    let py = base.py();
    let namespace = namespace_by_type(base)?;
    let kept = if generic {
        None
    } else {
        KeptNamespace::of(base)
    };
    if let Some(kept) = kept
        && kept.holds(&namespace, base, descriptors)?
    {
        return Ok(kept.reading.clone());
    }
    let mut entries = Vec::new();
    for item in namespace.call_method0(intern!(py, "items"))?.try_iter()? {
        let (name, value) = item?.extract::<(Bound<'py, PyAny>, Bound<'py, PyAny>)>()?;
        if let Ok(name) = name.cast_into::<PyString>() {
            entries.push((name, value));
        }
    }
    let mut texts = Vec::with_capacity(entries.len());
    let mut slots = None;
    for (name, value) in &entries {
        let text: Box<str> = name.to_str()?.into();
        if &*text == "__slots__" {
            slots = Some(value);
        }
        texts.push(text);
    }
    // The slots are read before the names they are checked against, so the
    // loop over the namespace runs none of the class's code but its
    // descriptors' types.
    let keep = !generic
        && entries
            .iter()
            .all(|(name, _)| name.is_exact_instance_of::<PyString>())
        && slots.is_none_or(|slots| slots_run_no_code(slots));
    let slots = match slots {
        Some(slots) => slot_names(slots)?,
        None => Vec::new(),
    };
    let (mut carries_dict, mut getattr, mut getattribute) = (false, false, false);
    let mut names = Vec::with_capacity(entries.len());
    let mut members = Vec::with_capacity(if keep { entries.len() } else { 0 });
    for ((name, value), text) in entries.iter().zip(texts) {
        match &*text {
            "__dict__" => carries_dict = true,
            "__getattr__" => getattr = true,
            "__getattribute__" => getattribute = !generic,
            _ => {}
        }
        let member = member_of(&text, value, base, &slots, descriptors)?;
        if keep {
            // A name no slot is read off its value's type alone, so where that
            // type is a builtin one, which no assignment reaches and no
            // release frees, the same type is the same member.
            let ty = value.get_type();
            let builtin = (!slots.contains(&text)
                && &*text != "__slots__"
                && builtin_descriptor(&ty)?.is_some())
            .then(|| ty.as_ptr() as usize);
            members.push((name.clone().unbind(), member, builtin));
        }
        names.push((text, member));
    }
    let reading = NamespaceReading {
        names: Arc::new(Namespace::new(names)),
        carries_dict,
        getattr,
        getattribute,
    };
    if keep {
        let slots_at = entries
            .iter()
            .position(|(name, _)| name.to_str().is_ok_and(|name| name == "__slots__"));
        KeptNamespace::keep(
            base,
            members.into(),
            slots_at,
            slots.into(),
            reading.clone(),
        );
    }
    Ok(reading)
}

/// What `value`, held under `name` in `base`'s namespace, is to an instance:
/// a slot where the namespace's `__slots__` names it and it is the member
/// descriptor Python laid down for `base`, a descriptor where it is a data
/// descriptor, and plain otherwise.
fn member_of<'py>(
    name: &str,
    value: &Bound<'py, PyAny>,
    base: &Bound<'py, PyAny>,
    slots: &[Box<str>],
    descriptors: &mut Descriptors<'py>,
) -> PyResult<Member> {
    Ok(
        if slots.iter().any(|slot| &**slot == name) && is_own_slot(value, base)? {
            Member::Slot
        } else if is_data_descriptor(value, descriptors)? {
            Member::Descriptor
        } else {
            Member::Plain
        },
    )
}

/// Whether `slots`, a namespace's `__slots__`, is read running no code: an
/// exact `str`, or an exact tuple of exact strings. Reading any other runs its
/// iteration, which a check finding a member moved would run a second time
/// before the namespace is read afresh, so a namespace holding one is read
/// afresh every time, as it is without a reading kept.
fn slots_run_no_code(slots: &Bound<'_, PyAny>) -> bool {
    slots.is_exact_instance_of::<PyString>()
        || slots.cast::<PyTuple>().is_ok_and(|names| {
            slots.is_exact_instance_of::<PyTuple>()
                && names
                    .iter()
                    .all(|name| name.is_exact_instance_of::<PyString>())
        })
}

/// How many classes' namespace readings [`KeptNamespace`] holds at once. Past
/// it the readings kept are dropped and kept again as they are read: a program
/// that makes a class per call fills the table with classes it no longer
/// holds, and each entry is a few names and one reading.
pub(crate) const MAX_KEPT_NAMESPACES: usize = 256;

/// A class's own namespace as last read: each name in the namespace's order
/// with the member it was read as, and the reading built from them.
///
/// Kept by the class's address and checked against the namespace each time it
/// is handed back ([`holds`](Self::holds)): an assignment to the class, a
/// deletion or an insertion moves a name or a member, or leaves every name read
/// as it was, and then the reading is the one reading them again builds.
/// It holds strings alone, which reach no class and no value, so a class a
/// program drops is freed as it would be without it, and an address reused by
/// another class is a namespace checked like any other.
struct KeptNamespace {
    /// Each name with the member it was read as, in the namespace's order, and
    /// the address of its value's type where that is a builtin type and the
    /// name no slot.
    members: Box<[KeptMember]>,
    /// Where among them `__slots__` stands, if it does.
    slots_at: Option<usize>,
    /// The names it lists.
    slots: Box<[Box<str>]>,
    /// The reading built from them.
    reading: NamespaceReading,
}

/// One name of a [`KeptNamespace`]: the name, the member it was read as, and
/// the address of its value's type where that is a builtin type and the name
/// no slot.
type KeptMember = (Py<PyString>, Member, Option<usize>);

/// The [`KeptNamespace`] of each class read, by its address.
static KEPT_NAMESPACES: PyOnceLock<Mutex<FxHashMap<usize, Arc<KeptNamespace>>>> = PyOnceLock::new();

impl KeptNamespace {
    /// The reading kept for the class at `base`'s address, if one is.
    fn of(base: &Bound<'_, PyAny>) -> Option<Arc<Self>> {
        let py = base.py();
        let kept = KEPT_NAMESPACES.get_or_init(py, Mutex::default);
        let table = kept.lock_py_attached(py).ok()?;
        table.get(&(base.as_ptr() as usize)).cloned()
    }

    /// Keep `reading`, built from `members`, for the class at `base`'s
    /// address. What the table drops is dropped once the lock is released,
    /// since a string's release is the interpreter's to run.
    fn keep(
        base: &Bound<'_, PyAny>,
        members: Box<[KeptMember]>,
        slots_at: Option<usize>,
        slots: Box<[Box<str>]>,
        reading: NamespaceReading,
    ) {
        let py = base.py();
        let kept = KEPT_NAMESPACES.get_or_init(py, Mutex::default);
        let Ok(mut table) = kept.lock_py_attached(py) else {
            return;
        };
        let key = base.as_ptr() as usize;
        let dropped = if table.len() >= MAX_KEPT_NAMESPACES && !table.contains_key(&key) {
            std::mem::take(&mut *table)
        } else {
            FxHashMap::default()
        };
        let replaced = table.insert(
            key,
            Arc::new(Self {
                members,
                slots_at,
                slots,
                reading,
            }),
        );
        drop(table);
        drop((dropped, replaced));
    }

    /// Whether `namespace`, `base`'s as it stands, holds the names this was
    /// read from, in their order, each read as the same member: then the
    /// reading built from them is the one reading them again would build.
    ///
    /// Read as the namespace is iterated, and over on the first name or member
    /// that moved. A name whose value's type was a builtin one is the same
    /// member where its value's type is that type, and any other is read as a
    /// reading reads it, against the slots this was read with, which the
    /// namespace's `__slots__` is held to where it stands.
    fn holds<'py>(
        &self,
        namespace: &Bound<'py, PyAny>,
        base: &Bound<'py, PyAny>,
        descriptors: &mut Descriptors<'py>,
    ) -> PyResult<bool> {
        let py = base.py();
        let mut at = 0;
        for item in namespace.call_method0(intern!(py, "items"))?.try_iter()? {
            let (name, value) = item?.extract::<(Bound<'py, PyAny>, Bound<'py, PyAny>)>()?;
            let Ok(name) = name.cast_into::<PyString>() else {
                continue;
            };
            let Some((kept, member, builtin)) = self.members.get(at) else {
                return Ok(false);
            };
            let kept = kept.bind(py);
            let same = name.is(kept)
                || (name.is_exact_instance_of::<PyString>() && name.to_str()? == kept.to_str()?);
            if !same
                || (self.slots_at == Some(at)
                    && !(slots_run_no_code(&value) && *slot_names(&value)? == *self.slots))
            {
                return Ok(false);
            }
            at += 1;
            let unchanged = if let Some(ty) = builtin {
                value.get_type_ptr() as usize == *ty
            } else {
                let text = if self.slots.is_empty() {
                    ""
                } else {
                    kept.to_str()?
                };
                member_of(text, &value, base, &self.slots, descriptors)? == *member
            };
            if !unchanged {
                return Ok(false);
            }
        }
        Ok(at == self.members.len())
    }
}

/// Whether `value` is a data descriptor: its type defines `__set__` or
/// `__delete__`, so it answers a read whatever an instance's dictionary holds.
/// Asked of each type once per class read, through `descriptors`, and of the
/// builtin types a namespace's values most often are once per process
/// ([`builtin_descriptor`]).
fn is_data_descriptor<'py>(
    value: &Bound<'py, PyAny>,
    descriptors: &mut Descriptors<'py>,
) -> PyResult<bool> {
    let ty = value.get_type();
    if let Some(answer) = builtin_descriptor(&ty)? {
        return Ok(answer);
    }
    if let Some((_, answer)) = descriptors.iter().find(|(seen, _)| seen.is(&ty)) {
        return Ok(*answer);
    }
    let answer = describes_data(&ty)?;
    descriptors.push((ty, answer));
    Ok(answer)
}

/// Whether `ty` defines `__set__` or `__delete__`, which makes each of its
/// instances a data descriptor. The one reading of it, for a type read once
/// per class and for the builtin types read once per process alike.
fn describes_data(ty: &Bound<'_, PyType>) -> PyResult<bool> {
    Ok(special_has(ty, intern!(ty.py(), "__set__"))?
        || special_has(ty, intern!(ty.py(), "__delete__"))?)
}

/// Whether `ty` is a data descriptor's type, where `ty` is one of the builtin
/// types a class's namespace holds values of -- a function, a string, a dict,
/// the descriptors serving `__dict__`, a slot and a property -- or `None` for
/// any other type.
///
/// Each is a static type, whose namespace no assignment reaches on any
/// interpreter this builds for (`types.FunctionType.__set__ = f` raises on
/// `CPython` 3.11 to 3.15 and `PyPy` 3.11 and 3.12), so the answer read on
/// first sight is the one every later reading would take, and it is read once
/// for the process: a dataclass's namespace holds a dozen values of seven of
/// these types, each of which a reading would otherwise ask in turn.
fn builtin_descriptor(ty: &Bound<'_, PyType>) -> PyResult<Option<bool>> {
    static BUILTIN: PyOnceLock<Box<[(usize, bool)]>> = PyOnceLock::new();
    let py = ty.py();
    let builtin = BUILTIN.get_or_try_init(py, || {
        let types = py.import("types")?;
        let mut read = Vec::new();
        let named = [
            "FunctionType",
            "GetSetDescriptorType",
            "NoneType",
            "MemberDescriptorType",
            "BuiltinFunctionType",
            "MethodDescriptorType",
            "WrapperDescriptorType",
            "ClassMethodDescriptorType",
            "MappingProxyType",
        ];
        let mut classes = vec![
            PyString::type_object(py).into_any(),
            PyDict::type_object(py).into_any(),
            PyTuple::type_object(py).into_any(),
            PyInt::type_object(py).into_any(),
        ];
        for name in named {
            if let Some(class) = types.getattr_opt(name)? {
                classes.push(class);
            }
        }
        for name in ["property", "classmethod", "staticmethod"] {
            classes.push(py.import("builtins")?.getattr(name)?);
        }
        classes.extend([
            PyFloat::type_object(py).into_any(),
            PyBool::type_object(py).into_any(),
            PyBytes::type_object(py).into_any(),
            PyList::type_object(py).into_any(),
            PyFrozenSet::type_object(py).into_any(),
            PySet::type_object(py).into_any(),
        ]);
        for class in classes {
            let class = class.cast_into::<PyType>()?;
            read.push((class.as_ptr() as usize, describes_data(&class)?));
        }
        Ok::<_, PyErr>(read.into_boxed_slice())
    })?;
    let at = ty.as_ptr() as usize;
    Ok(builtin
        .iter()
        .find(|(class, _)| *class == at)
        .map(|(_, answer)| *answer))
}

impl<'py> PoolRelations<'py, '_> {
    /// The dense id this class carries for the rest of the query.
    fn class_id(&self, ty: &Bound<'_, PyType>) -> u32 {
        let mut seen = self.classes.borrow_mut();
        let next = u32::try_from(seen.len()).unwrap_or(u32::MAX);
        *seen.entry(ty.as_ptr() as usize).or_insert(next)
    }

    /// The order snapshot for a class: its own id, its layout, and the id of
    /// every class it derives from.
    ///
    /// Read off `__mro__` once, rather than by asking `issubclass` again later,
    /// because the relation can move -- `ABC.register` rewrites it after a schema
    /// is built -- and a relation that moves is not an order to reason in. The
    /// snapshot is what the descriptor carries instead.
    ///
    /// Declines for a class that does not denote a set, on the same test
    /// [`Self::atom_denotes_a_set`] applies, so an impure class refuses the
    /// lowering rather than entering it as a set it is not.
    fn snapshot(&self, ty: &Bound<'py, PyType>) -> Option<Class> {
        if !self.denotes_a_set(ty)? {
            return None;
        }
        let mut bases = Vec::new();
        for base in self.heard(mro_of(ty).and_then(|mro| mro.try_iter()))? {
            let base = self.heard(base)?;
            let base = base.cast_into::<PyType>().ok()?;
            // A base need not denote a set for the order to hold: what `is_a`
            // reads is which classes an instance is one of, and `__mro__` answers
            // that whatever the metaclass does at a check.
            //
            // Each base enters laying down no layout of its own, because
            // `__mro__` is already closed under derivation -- every ancestor is
            // on this list -- so the union over the list is the whole order, and
            // no base's own layout is read. Reading a base as *plain* rather
            // than as laid out on its own is what says that: a layout here would
            // be a claim about disjointness that this loop is not making.
            if !base.is(ty) {
                bases.push(Class::plain(self.class_id(&base)));
            }
        }
        let (solid, kind) = self.heard(layout_of(ty))?;
        let layout = solid.map(|base| self.class_id(&base));
        let class = Class::new(self.class_id(ty), layout, &bases).carrying(self.attributes_of(ty)?);
        Some(match kind {
            Some(kind) => class.of_kind(kind),
            None => class,
        })
    }

    /// What a direct instance of `ty` can carry, read once for the query.
    fn attributes_of(&self, ty: &Bound<'py, PyType>) -> Option<Arc<Attributes>> {
        let key = ty.as_ptr() as usize;
        if let Some(read) = self.attributes.borrow().get(&key) {
            return Some(Arc::clone(read));
        }
        // An enumeration read as the union of its members has no instance but
        // them, and a member holds what it holds as it stands, which the
        // members' own reading asks (`leaf_subtype`). A direct instance made
        // past them is no value of the set, so no name of one is read: the
        // reading a `__getattribute__` hook gets, as a builtin's instance does.
        let read = Arc::new(if self.enum_members(ty).is_some() {
            Attributes::new(false, Hook::Getattribute)
        } else {
            self.read_attributes(ty)?
        });
        self.attributes.borrow_mut().insert(key, Arc::clone(&read));
        Some(read)
    }

    /// Read the three facts [`Attributes`] holds off the namespaces of
    /// `ty.__mro__`, in order, as an attribute lookup on an instance reads them.
    ///
    /// The instances carry a dictionary where some class defines `__dict__`,
    /// which is where Python puts the descriptor that serves it. A
    /// `__getattribute__` answers every lookup, and a `__getattr__` every lookup
    /// that finds nothing -- except the generic lookup itself, which
    /// [`GENERIC_LOOKUP`] lists the classes of. A name keeps what the
    /// first namespace to define it holds, which is what a lookup finds.
    ///
    /// Any error reading a namespace declines the whole reading: a class whose
    /// namespace cannot be read is not one whose instances this can describe.
    fn read_attributes(&self, ty: &Bound<'py, PyType>) -> Option<Attributes> {
        let mut namespaces = Vec::new();
        let mut descriptors = Vec::new();
        for base in self.heard(mro_of(ty).and_then(|mro| mro.try_iter()))? {
            let base = self.heard(base)?;
            namespaces.push(self.heard(self.namespace_of(&base, &mut descriptors))?);
        }
        let any = |flag: fn(&NamespaceReading) -> bool| namespaces.iter().any(flag);
        let hook = if any(|namespace| namespace.getattribute) {
            Hook::Getattribute
        } else if any(|namespace| namespace.getattr) {
            Hook::Getattr
        } else {
            Hook::Neither
        };
        let mut attributes = Attributes::new(any(|namespace| namespace.carries_dict), hook);
        for namespace in namespaces {
            attributes.inherit(namespace.names);
        }
        Some(attributes)
    }

    /// The reading of `base`'s own namespace: the one [`GENERIC_NAMESPACES`]
    /// holds where `base` is one of [`GENERIC_LOOKUP`], and one taken
    /// here otherwise.
    fn namespace_of(
        &self,
        base: &Bound<'py, PyAny>,
        descriptors: &mut Descriptors<'py>,
    ) -> PyResult<NamespaceReading> {
        match generic_lookup_position(base).and_then(|at| GENERIC_NAMESPACES.get(at)) {
            Some(shared) => shared
                .get_or_try_init(self.py, || read_namespace(base, true, descriptors))
                .cloned(),
            None => read_namespace(base, false, descriptors),
        }
    }

    /// A pooled object as the descriptor reads one, or `None` for a value whose
    /// equality this cannot answer for.
    fn pooled(&self, slot: usize) -> Option<Operand> {
        let value = self.literals.get(slot)?.bind(self.py);
        if value.is_none() {
            return Some(Operand::NoneType);
        }
        if let Ok(ty) = value.cast::<PyType>() {
            return self.snapshot(ty).map(Operand::Instance);
        }
        // Exact types only, as `literal_kind` reads them: a subclass carries its
        // own `__eq__` and its own `__hash__`, and the sets the descriptor holds
        // are equality on the builtin scalars alone.
        let ty = value.get_type();
        if ty.is(PyBool::type_object(self.py)) {
            return value.extract::<bool>().ok().map(Operand::Boolean);
        }
        if ty.is(PyInt::type_object(self.py)) {
            return value.extract::<i64>().ok().map(Operand::Integer);
        }
        if ty.is(PyFloat::type_object(self.py)) {
            return value.extract::<f64>().ok().map(Operand::Float);
        }
        if ty.is(PyString::type_object(self.py)) {
            let text = value.extract::<String>().ok()?;
            return Some(Operand::Word(text.into_bytes(), Kind::Str));
        }
        if ty.is(PyBytes::type_object(self.py)) {
            let raw = value.extract::<Vec<u8>>().ok()?;
            return Some(Operand::Word(raw, Kind::Bytes));
        }
        None
    }

    /// A pooled bound operand that is exactly a `Fraction` or a `Decimal`, or an
    /// exact `int` past the range an `i64` holds, as the integers at its floor
    /// and at its ceiling and the floats beside it: Python compares an `int` and
    /// a `float` with each exactly, so a bound reads what its base holds. One
    /// with no finite value, or past `2 ** WIDE_BITS` of zero ([`WIDE_BITS`]),
    /// is not read. The range is asked by comparison first, so a `Decimal` with
    /// a vast exponent is never made an `int`.
    ///
    /// The float is the nearest one, and comparing it with the value says which
    /// side it landed on. So a value below the smallest float is read beside
    /// zero. A float is compared with a `Decimal` as the `Decimal` it equals
    /// ([`as_the_walk_orders`]), as the walk compares a value with one, so the
    /// reading is the same under the `FloatOperation` trap as outside it.
    fn rational(&self, slot: usize) -> Option<Operand> {
        let value = self.literals.get(slot)?.bind(self.py);
        let ty = value.get_type();
        if !(ty.is(PyInt::type_object(self.py)) || self.heard(is_exact_rational(&ty))?) {
            return None;
        }
        let beside = |number: f64| {
            let float = PyFloat::new(self.py, number).into_any();
            self.heard(as_the_walk_orders(&float, value))
        };
        // Within `2 ** WIDE_BITS` of zero, so its integers take at most that
        // many bits, as the core holds them.
        let wide = BigInt::from(1) << WIDE_BITS;
        if !self.heard(value.gt(-wide.clone()))? {
            return None;
        }
        if !self.heard(value.lt(wide))? {
            return None;
        }
        // An integer `i128` holds is read as one, and only one past it as a
        // `BigInt`, the form `WideInt` keeps.
        let at = |method| {
            let whole = self.heard(value.call_method0(method))?;
            match whole.extract::<i128>() {
                Ok(small) => Some(WideInt::Small(small)),
                Err(_) => whole.extract::<BigInt>().ok().map(WideInt::from_big),
            }
        };
        // Past the largest float, the floats beside a value are the largest
        // and the infinity, and `float()` of it overflows rather than naming
        // them: asked by comparison, so an `int` of 1024 bits is read too.
        if self.heard(value.gt(beside(f64::MAX)?))? {
            return Some(Operand::Rational {
                floor: at(intern!(self.py, "__floor__"))?,
                ceil: at(intern!(self.py, "__ceil__"))?,
                below: f64::MAX,
                above: f64::INFINITY,
            });
        }
        if self.heard(value.lt(beside(f64::MIN)?))? {
            return Some(Operand::Rational {
                floor: at(intern!(self.py, "__floor__"))?,
                ceil: at(intern!(self.py, "__ceil__"))?,
                below: f64::NEG_INFINITY,
                above: f64::MIN,
            });
        }
        let nearest = self
            .heard(value.call_method0(intern!(self.py, "__float__")))?
            .extract::<f64>()
            .ok()?;
        let (below, above) = if self.heard(value.lt(beside(nearest)?))? {
            (nearest.next_down(), nearest)
        } else if self.heard(value.gt(beside(nearest)?))? {
            (nearest, nearest.next_up())
        } else {
            (nearest, nearest)
        };
        Some(Operand::Rational {
            floor: at(intern!(self.py, "__floor__"))?,
            ceil: at(intern!(self.py, "__ceil__"))?,
            below,
            above,
        })
    }

    /// Whether a class denotes a set.
    ///
    /// A class is **pure** when its metaclass leaves both `isinstance` and
    /// `issubclass` alone. Override either and the answer is user code: two
    /// occurrences of one class can disagree, so `A ∩ ¬A` is not empty and the
    /// law that says it is must not fire. `type` itself is the one metaclass
    /// known to answer from the class hierarchy and nothing else.
    ///
    /// An `abc.ABC` is excluded by the same test rather than by a second one:
    /// `ABCMeta` overrides both hooks, which is how `register` can change the
    /// relation after a schema is built.
    fn denotes_a_set(&self, class: &Bound<'_, PyAny>) -> Option<bool> {
        let metaclass = class.get_type();
        let plain = self.py.get_type::<PyType>();
        // A class `type` made reads its hooks off `type` itself, whose
        // namespace no assignment reaches: they are untouched without asking.
        // It is nearly every class, and asking is four attribute lookups.
        if metaclass.is(&plain) {
            return Some(true);
        }
        let untouched = |hook: &Bound<'_, PyString>| -> Option<bool> {
            let mine = self.heard(special_lookup(&metaclass, hook))?;
            let theirs = special_lookup(&plain, hook).ok()?;
            Some(matches!((mine, theirs), (Some(mine), Some(theirs)) if mine.is(&theirs)))
        };
        Some(
            untouched(intern!(self.py, "__instancecheck__"))?
                && untouched(intern!(self.py, "__subclasscheck__"))?,
        )
    }
}

/// The descriptor reads the object pool through the bindings, the one place a
/// Python object can be read at all.
impl Constants for PoolRelations<'_, '_> {
    fn operand(&self, index: OperandIx) -> Option<Operand> {
        self.pooled(index.get())
            .or_else(|| self.rational(index.get()))
    }

    fn constant(&self, index: ConstIx) -> Option<Operand> {
        self.pooled(index.get())
    }

    fn class(&self, index: ClassIx) -> Option<Class> {
        let value = self.literals.get(index.get())?.bind(self.py);
        self.snapshot(value.cast::<PyType>().ok()?)
    }
}

impl LeafRelations for PoolRelations<'_, '_> {
    /// Whether a value of `kind` can be an instance of the pooled class.
    ///
    /// Read from the layout the class lays down. A class deriving from a
    /// builtin holds values of that builtin's kind and of no other, and a
    /// *subclass* of it cannot escape that: Python refuses a class body that
    /// would lay down a second layout, so the kind an instance has is fixed by
    /// the base and inherited by everything below it.
    ///
    /// A class laying down a layout that is no builtin's -- its own `__slots__`,
    /// over `object` -- holds values of no listed kind, and a subclass cannot
    /// escape that either: Python refuses `class Both(Slotted, str)` as it
    /// refuses `class C(int, str)`. That is `Some(false)` for every kind.
    ///
    /// A class laying down no layout is declined rather than answered. Its own
    /// instances are plain objects, but `isinstance` reads the whole subtree
    /// beneath it, and a subclass may derive from a builtin as well -- a class
    /// deriving from a plain class and from `str` is a `str` and an instance of
    /// the plain one. That is the direction a claim would be unsound in, and it
    /// is the case `tests/test_classes.py` was written for.
    ///
    /// A class whose `isinstance` runs user code is declined here as it is
    /// everywhere else: what such a class holds is not a property of a value's
    /// type at all.
    ///
    /// `true` is the conservative answer and is given where the layouts agree,
    /// without asking whether this particular class holds the value: a list is
    /// not an instance of every list subclass, and this question does not need
    /// it to be.
    fn class_admits_kind(&self, class: ClassIx, kind: Kind) -> Option<bool> {
        let value = self.literals.get(class.get())?.bind(self.py);
        let class = value.cast::<PyType>().ok()?;
        if !self.denotes_a_set(class)? {
            return None;
        }
        let (solid, own) = self.heard(layout_of(class))?;
        // `bool` derives from `int`, so a class laid out as an int may be
        // `bool` itself and hold booleans. Sound and coarse: the pair is never
        // refuted here.
        match own {
            Some(own) => Some(own == kind || matches!((own, kind), (Kind::Int, Kind::Bool))),
            // `bool` takes no subclass, so `True` is an instance of a class only
            // through `bool`'s own order, which holds `int` and `object`, and a
            // metaclass of its own may answer otherwise.
            None if kind == Kind::Bool
                && !class.is(self.py.get_type::<PyAny>())
                && class.get_type().is(self.py.get_type::<PyType>()) =>
            {
                Some(false)
            }
            None => solid.map(|_| false),
        }
    }
    /// Whether a value whose *type is* the pooled class has `kind`.
    ///
    /// The narrower question beside `class_admits_kind`, and the one that can
    /// refute. That one reads the whole subtree and so declines a class laying
    /// down no layout, because a subclass of it may derive from a builtin. This
    /// one asks about `type(v) is C`, where no subclass interferes: a direct
    /// instance of such a class is a plain object and has none of the kinds the
    /// partition names, which is `Some(false)` for every kind rather than a
    /// decline.
    ///
    /// A class laid out as a builtin answers by comparing the two, with `bool`
    /// under `int` for the reason the kind gives: a class laid out as an
    /// int may be `bool` itself.
    fn direct_instance_of_kind(&self, class: ClassIx, kind: Kind) -> Option<bool> {
        let value = self.literals.get(class.get())?.bind(self.py);
        let class = value.cast::<PyType>().ok()?;
        if !self.denotes_a_set(class)? {
            return None;
        }
        let (_, own) = self.heard(layout_of(class))?;
        Some(match own {
            Some(own) => own == kind || matches!((own, kind), (Kind::Int, Kind::Bool)),
            // A direct instance of a class that lays down no builtin layout is
            // a plain object: no kind the partition names, and no subclass in
            // the question to widen it.
            None => false,
        })
    }

    /// Whether every value of `kind` is an instance of the pooled class.
    ///
    /// Asked of the kind's own builtin, so the answer is one `issubclass` over
    /// the order. A value of the kind built as that builtin has `type(v)` equal
    /// to it, which is what makes a `false` here a value rather than a guess
    /// about which classes exist.
    fn kind_derives_from(&self, kind: Kind, class: ClassIx) -> Option<bool> {
        let value = self.literals.get(class.get())?.bind(self.py);
        let class = value.cast::<PyType>().ok()?;
        if !self.denotes_a_set(class)? {
            return None;
        }
        let builtin = builtin_of(self.py, kind)?;
        self.heard(builtin.is_subclass(class))
    }

    /// What attribute `name` of a direct instance of the pooled class can be,
    /// from the same reading the class's snapshot carries.
    ///
    /// The default reads it through [`Constants::class`], which builds the
    /// whole order snapshot to read one name; this reads the cached attribute
    /// facts alone, behind the same purity test the snapshot applies.
    fn attribute_reach(&self, class: ClassIx, name: &str) -> Option<Reach> {
        let value = self.literals.get(class.get())?.bind(self.py);
        let class = value.cast::<PyType>().ok()?;
        if !self.denotes_a_set(class)? {
            return None;
        }
        Some(self.attributes_of(class)?.reach(name))
    }

    /// Whether the class behind an `Instance` atom denotes a set, on the test
    /// [`PoolRelations::denotes_a_set`] states.
    fn atom_denotes_a_set(&self, atom: &Schema) -> Option<bool> {
        let Schema::Instance(index) = atom else {
            return None;
        };
        self.denotes_a_set(self.literals.get(index.get())?.bind(self.py))
    }

    fn leaf_subtype(&self, sub: &Schema, sup: &Schema) -> Option<bool> {
        match sub {
            // The constant's membership, which is the literal's where the
            // constant is its one value or nothing in `sup` tells equal values
            // apart; the core asks which, and keeps this proof only there. A
            // walk that stopped on the constant answers neither way.
            Schema::Literal(index) => {
                let value = self.literals.get(index.get())?.bind(self.py);
                self.is_member(sup, value)
            }
            // The `isinstance(., C)` values are a subset of the `isinstance(., D)`
            // values exactly when `C` is a subclass of `D`.
            Schema::Instance(index) => {
                let class = self.literals.get(index.get())?.bind(self.py);
                if let Schema::Instance(superindex) = sup {
                    let superclass = self.literals.get(superindex.get())?.bind(self.py);
                    // Both sides must denote a set before the class order can
                    // answer for them, the way every other class question here
                    // asks first. A metaclass that computes `__subclasscheck__`
                    // makes `issubclass` say something `isinstance` does not --
                    // CPython's instance check reads the real order and never
                    // calls the hook -- and one that computes `__instancecheck__`
                    // gives its class a membership no snapshot of the order
                    // predicts. Neither is a set this algebra holds.
                    if !self.denotes_a_set(class)? || !self.denotes_a_set(superclass)? {
                        return None;
                    }
                    // A check that raises has answered nothing. Reading the
                    // error as `false` turns a question the bindings could not
                    // put into a refutation the rules then believe.
                    return class
                        .cast::<PyType>()
                        .ok()
                        .and_then(|class| self.heard(class.is_subclass(superclass)));
                }
                // A class with one instance and no subclass is the literal of
                // that instance, as `None`'s kind is: `type(...)` and
                // `type(NotImplemented)` refuse a subclass, and calling either
                // returns its one object.
                for only in [self.py.Ellipsis(), self.py.NotImplemented()] {
                    let only = only.into_bound(self.py);
                    if class.is(only.get_type()) {
                        return self.is_member(sup, &only);
                    }
                }
                // An enumeration whose members compare by identity is the union
                // of them: the members are fixed when the class is defined, a
                // class with any cannot be subclassed, and no other value is an
                // instance. So the inclusion is asked of each member, which is
                // what makes `Color` and `Literal[Color.RED, Color.GREEN]` one
                // set rather than two the procedure cannot relate.
                let members = self.enum_members(class)?;
                let mut every = Some(true);
                for member in &members {
                    match self.is_member(sup, member) {
                        Some(false) => return Some(false),
                        Some(true) => {}
                        None => every = None,
                    }
                }
                every
            }
            // `None`'s kind is the literal of its one value: `NoneType` admits
            // no subclass, so the walk of `None` is the kind's. `bool`'s two
            // values are each a pooled literal, which the parts reading asks
            // one at a time, and no kind with more is a set of values to walk.
            Schema::NoneType => self.is_member(sup, &self.py.None().into_bound(self.py)),
            _ => None,
        }
    }

    /// Each text as a fresh `str`, walked through one index built for
    /// `schema`, so a pattern compiles once for the question rather than once
    /// a text. A probe a fatal signal stopped has answered nothing, and so has
    /// one whose walk of a text stopped ([`Self::is_member_under`]).
    fn holds_a_value_of_its_bounds(&self, refinement: &Schema, other: Option<&Schema>) -> bool {
        let Schema::Refine { base, constraints } = refinement else {
            return false;
        };
        let Schema::Instance(class) = &**base else {
            return false;
        };
        let Some(class) = self.literals.get(class.get()) else {
            return false;
        };
        let class = class.bind(self.py);
        constraints.iter().any(|constraint| {
            let (Constraint::Ge(at) | Constraint::Gt(at) | Constraint::Le(at) | Constraint::Lt(at)) =
                constraint
            else {
                return false;
            };
            let Some(operand) = self.literals.get(at.get()) else {
                return false;
            };
            let operand = operand.bind(self.py);
            let beside = self.heard(values_beside(class, operand));
            core::iter::once(operand.clone())
                .chain(beside.into_iter().flatten())
                .any(|value| {
                    self.is_member(refinement, &value) == Some(true)
                        && other.is_none_or(|other| self.is_member(other, &value) == Some(false))
                })
        })
    }

    fn strings_admitted(&self, schema: &Schema, texts: &[&str]) -> Option<Vec<bool>> {
        let index = build_index(self.py, schema, self.definitions, self.literals);
        texts
            .iter()
            .map(|text| self.is_member_under(schema, PyString::new(self.py, text).as_any(), &index))
            .collect()
    }

    fn literal_kind(&self, constant: ConstIx) -> Option<Kind> {
        kind_of(self.literals.get(constant.get())?.bind(self.py))
    }

    /// A constant of no kind is one whose exact type is none of the kinds'
    /// builtin types, which [`kind_of`] answers for the scalars and a
    /// container's own type answers for the rest.
    fn literal_of_no_kind(&self, constant: ConstIx) -> bool {
        self.literals.get(constant.get()).is_some_and(|value| {
            let value = value.bind(self.py);
            let ty = value.get_type();
            kind_of(value).is_none()
                && !(ty.is(PyTuple::type_object(self.py))
                    || ty.is(PyList::type_object(self.py))
                    || ty.is(PyDict::type_object(self.py))
                    || ty.is(PySet::type_object(self.py))
                    || ty.is(PyFrozenSet::type_object(self.py)))
        })
    }

    /// Whether the two constants' literals share no value: constants of two
    /// exact types, or of one type and unequal under an equality this oracle
    /// trusts. A literal is its constant's class under `==` within the type,
    /// the model's singleton [FCB08, §4.2] where `==` joins nothing else to
    /// the constant, so a constant asked against itself is how the core asks
    /// whether its literal holds a value, and `nan`, equal to nothing, holds
    /// none.
    fn literals_disjoint(&self, left: ConstIx, right: ConstIx) -> Option<bool> {
        let left_value = self.literals.get(left.get())?.bind(self.py);
        let right_value = self.literals.get(right.get())?.bind(self.py);
        // A literal admits a value only when `type(x)` matches exactly, so two
        // constants of different types share no value however they compare --
        // `Literal[1]` and `Literal[True]` are disjoint although `1 == True`.
        if !left_value.get_type().is(right_value.get_type()) {
            return Some(true);
        }
        // Same type, so the singletons are disjoint exactly when the constants
        // differ. `==` is the value's own, and a type carrying user-defined
        // equality can admit one value for two distinct constants, so this is
        // asked only where the type's equality is one this oracle can trust: a
        // builtin scalar, whose equality is Python's, or a type that compares by
        // identity, where two distinct objects are two values by definition.
        if self.literal_kind(left).is_none()
            && !self.compares_by_identity(&left_value.get_type())?
        {
            return None;
        }
        self.heard(left_value.eq(right_value)).map(|equal| !equal)
    }

    /// [`literals_disjoint`](LeafRelations::literals_disjoint) over two sets of
    /// constants in one pass: two literals share a value where their constants
    /// are one exact type and equal [FCB08, §4.2], under the equality the pair
    /// form trusts. A constant unequal to itself denotes no value, as the pair
    /// form reads it, so it shares none even with itself.
    fn literal_sets_disjoint(&self, left: &[ConstIx], right: &[ConstIx]) -> Option<bool> {
        // Hash the smaller side and probe with the larger, which turns the
        // core's member-by-member walk into one pass. Keyed by `(type, value)`
        // because a literal pins `type(x)` exactly: `Literal[1]` and
        // `Literal[True]` are disjoint although `1 == True`, and a set keyed by
        // the value alone would call them equal.
        let (probe, held) = if left.len() <= right.len() {
            (right, left)
        } else {
            (left, right)
        };
        let seen = PySet::empty(self.py).ok()?;
        for index in held {
            let value = self.literals.get(index.get())?.bind(self.py);
            // Only where the type's equality is one this oracle can trust,
            // which is the condition `literals_disjoint` applies per pair: a
            // builtin scalar, whose equality is Python's, or a type comparing by
            // identity, where two distinct objects are two values.
            if self.literal_kind(*index).is_none()
                && !self.compares_by_identity(&value.get_type())?
            {
                return None;
            }
            self.heard(seen.add((value.get_type(), value)))?;
        }
        for index in probe {
            let value = self.literals.get(index.get())?.bind(self.py);
            if self.literal_kind(*index).is_none()
                && !self.compares_by_identity(&value.get_type())?
            {
                return None;
            }
            // A set finds a member by identity before it asks `==`, so the
            // one `nan` held on both sides is found; it is a value of neither
            // literal, and only a constant equal to itself is one shared.
            if self.heard(seen.contains((value.get_type(), value)))?
                && self.heard(value.eq(value))?
            {
                return Some(false);
            }
        }
        Some(true)
    }

    /// [`literal_sets_disjoint`](LeafRelations::literal_sets_disjoint)'s one
    /// pass, counting: a set of the constants whose equality this oracle trusts, the
    /// condition the pair form applies, and its size. A number stands in it as it is,
    /// since `==` joins two kinds of them, and any other constant beside its type, so
    /// a text is never compared with the bytes that share its hash, which `python -b`
    /// warns of.
    fn literals_counted_apart(&self, constants: &[ConstIx], booleans: bool) -> usize {
        let numbers: &[bool] = if booleans { &[false, true] } else { &[] };
        let Some(seen) = self.heard(PySet::new(self.py, numbers)) else {
            return numbers.len();
        };
        for value in constants
            .iter()
            .filter_map(|at| self.literals.get(at.get()))
            .map(|value| value.bind(self.py))
        {
            let kind = kind_of(value);
            let trusted = match kind {
                Some(kind) => kind != Kind::NoneType,
                None => self.compares_by_identity(&value.get_type()) == Some(true),
            };
            if !trusted || self.heard(value.eq(value)) != Some(true) {
                continue;
            }
            self.heard(match kind {
                Some(Kind::Bool | Kind::Int | Kind::Float) => seen.add(value),
                _ => seen.add((value.get_type(), value)),
            });
        }
        seen.len()
    }

    /// [`literal_sets_disjoint`](LeafRelations::literal_sets_disjoint)'s one
    /// pass, pairing: the right constants' positions held in one dict by
    /// their `(type, value)` pair, and each left constant found there, so a
    /// pair named shares a value and every other pair is two literals apart.
    /// Only where every constant's equality is one this oracle trusts, the
    /// condition the pair form applies; a constant unequal to itself, `nan`,
    /// is paired with none, being a value of no literal.
    fn literals_paired(&self, left: &[ConstIx], right: &[ConstIx]) -> Option<Vec<(usize, usize)>> {
        let positions = PyDict::new(self.py);
        for (at, index) in right.iter().enumerate() {
            let value = self.literals.get(index.get())?.bind(self.py);
            if self.literal_kind(*index).is_none()
                && !self.compares_by_identity(&value.get_type())?
            {
                return None;
            }
            let key = (value.get_type(), value);
            if let Some(held) = self.heard(positions.get_item(&key))? {
                self.heard(held.cast_into::<PyList>().ok()?.append(at))?;
            } else {
                let held = self.heard(PyList::new(self.py, [at]))?;
                self.heard(positions.set_item(key, held))?;
            }
        }
        let mut pairs = Vec::new();
        for (at, index) in left.iter().enumerate() {
            let value = self.literals.get(index.get())?.bind(self.py);
            if self.literal_kind(*index).is_none()
                && !self.compares_by_identity(&value.get_type())?
            {
                return None;
            }
            let Some(held) = self.heard(positions.get_item((value.get_type(), value)))? else {
                continue;
            };
            if !self.heard(value.eq(value))? {
                continue;
            }
            for other in held.try_iter().ok()? {
                pairs.push((at, self.heard(other)?.extract().ok()?));
            }
        }
        Some(pairs)
    }

    /// Whether the constant is the only value of its exact type that `==` it,
    /// which makes its literal the model's singleton [FCB08, §4.2].
    ///
    /// An exact `int`, `bool`, `str` or `bytes` and `None` are: their `==` is
    /// equality of value, and two equal values are one. A float is unless it
    /// is a zero, since `-0.0 == 0.0` is the one pair of distinct floats `==`
    /// joins and `nan` joins nothing; a complex number likewise, unless a part
    /// is. An instance of a type that compares by identity is, an `Enum`'s
    /// members among them. Anything else is not: `Decimal("1.0")` equals
    /// `Decimal("1.00")`, and a type whose `__eq__` is its own may equal values
    /// that differ.
    fn constant_is_alone(&self, constant: ConstIx) -> bool {
        let Some(value) = self.literals.get(constant.get()) else {
            return false;
        };
        let value = value.bind(self.py);
        let ty = value.get_type();
        if value.is_none()
            || ty.is(PyBool::type_object(self.py))
            || ty.is(PyInt::type_object(self.py))
            || ty.is(PyString::type_object(self.py))
            || ty.is(PyBytes::type_object(self.py))
        {
            return true;
        }
        if ty.is(PyFloat::type_object(self.py)) {
            return value.extract::<f64>().is_ok_and(|float| float != 0.0);
        }
        if let Ok(complex) = value.cast_exact::<PyComplex>() {
            return complex.real() != 0.0 && complex.imag() != 0.0;
        }
        self.compares_by_identity(&ty).unwrap_or(false)
    }

    /// Whether the values the constant's literal holds -- the model's
    /// singleton [FCB08, §4.2] widened to the values `==` joins to the
    /// constant -- read alike to a pattern, a length, a bound and a step, as
    /// [`equal_values_read_alike`] reads the constant's class. A check that
    /// raised has answered nothing.
    fn equal_values_read_alike(&self, constant: ConstIx) -> bool {
        self.literals.get(constant.get()).is_some_and(|value| {
            self.heard(equal_values_read_alike(value.bind(self.py)))
                .unwrap_or(false)
        })
    }

    /// Whether the values a literal holds, its constant's type refined by `==`
    /// [JV20, §3.2], read alike to a bound or a step on the operand, as
    /// [`answers_equal_values_alike`] reads its class. A check that raised has
    /// answered nothing.
    fn answers_equal_values_alike(&self, operand: OperandIx) -> bool {
        self.literals.get(operand.get()).is_some_and(|value| {
            self.heard(answers_equal_values_alike(value.bind(self.py)))
                .unwrap_or(false)
        })
    }

    fn compare(&self, left: OperandIx, right: OperandIx) -> Option<core::cmp::Ordering> {
        // Order two refinement-bound values by Python's own comparison, so the
        // core can decide an unsatisfiable bound conjunction. An incomparable
        // pair (a TypeError) leaves the bound undecided, and so does an operand
        // the walk reads through another order than this one.
        let left = self.literals.get(left.get())?.bind(self.py);
        let right = self.literals.get(right.get())?.bind(self.py);
        let lines = [
            self.heard(line_the_walk_reads(left))??,
            self.heard(line_the_walk_reads(right))??,
        ];
        // A list or a tuple orders item by item, stopping at the first pair
        // that differs, so a value orders against one bound and raises against
        // another: `[2 + 0j] >= [2]` holds, and `[2 + 0j] >= [1]` orders a
        // complex number against an integer. No order between the bounds is an
        // order of the values.
        if [left, right].iter().any(|operand| {
            operand.is_instance_of::<PyList>() || operand.is_instance_of::<PyTuple>()
        }) {
            return None;
        }
        // A float against the standard library's `Decimal` is ordered as the
        // `Decimal` it equals, as the walk compares a value with such a bound,
        // so the order does not read the thread's `Decimal` context.
        let left = self.heard(as_the_walk_orders(left, right))?;
        let right = self.heard(as_the_walk_orders(right, &left))?;
        let order = self.heard(left.compare(&right))?;
        self.heard(stand_on_one_line(&left, &right, lines, order))?
            .then_some(order)
    }

    fn divides(&self, step: OperandIx, multiple: OperandIx) -> Option<bool> {
        // `m % s == 0`, asked of the two steps by the operator the walk asks
        // of a value, reflected operand included: `4 % 2.0` is answered by
        // `float.__rmod__`. A step is whatever a caller wrote, so the operator
        // decides what dividing means: `int`, `float`, `Decimal` and
        // `Fraction` each answer by their own rules, and a pair that cannot be
        // divided at all raises a `TypeError` and leaves the question
        // undecided.
        //
        // The remainder is compared with `==` against the integer `0`, as the
        // walk compares it: a remainder is of the operands' type, and
        // `Decimal("0") == 0` is true while `timedelta(0) == 0` is not. The
        // constructor refuses a step whose remainder equals no zero, which is
        // what makes this comparison the one the build already made.
        let step = self.literals.get(step.get())?.bind(self.py);
        let multiple = self.literals.get(multiple.get())?.bind(self.py);
        self.heard(multiple.rem(step).and_then(|rest| rest.eq(0i64)))
    }

    fn operand_kind(&self, operand: OperandIx) -> Option<Kind> {
        kind_of(self.literals.get(operand.get())?.bind(self.py))
    }

    fn no_int_between(
        &self,
        lo: OperandIx,
        lo_strict: bool,
        hi: OperandIx,
        hi_strict: bool,
    ) -> Option<bool> {
        let key = (lo, lo_strict, hi, hi_strict);
        if let Some(&known) = self.intervals.borrow().get(&key) {
            return Some(known);
        }
        let answer = self.reads_no_int_between(lo, lo_strict, hi, hi_strict)?;
        self.intervals.borrow_mut().insert(key, answer);
        Some(answer)
    }
}

impl PoolRelations<'_, '_> {
    /// [`LeafRelations::no_int_between`] read from the two constants, which
    /// the trait's method keeps for the query.
    fn reads_no_int_between(
        &self,
        lo: OperandIx,
        lo_strict: bool,
        hi: OperandIx,
        hi_strict: bool,
    ) -> Option<bool> {
        // Decide whether the open/half-open interval bounded by the pooled values
        // admits no integer. The least admissible integer is `floor(lo) + 1` when
        // `lo` is excluded and `ceil(lo)` when it is included; the greatest is
        // `ceil(hi) - 1` when `hi` is excluded and `floor(hi)` when included. No
        // integer fits exactly when the least exceeds the greatest. The bounds are
        // compared as Python integers, so arbitrary-precision values stay exact.
        let (floor, ceil) = math_floor_ceil(self.py).ok()?;
        let floor = floor.bind(self.py);
        let ceil = ceil.bind(self.py);
        let lo = self.literals.get(lo.get())?.bind(self.py);
        let hi = self.literals.get(hi.get())?.bind(self.py);
        // An operand the walk orders otherwise than `floor` and `ceil` round it
        // names no interval here, and nor does one rounding it would take time
        // quadratic in more digits than CPython converts.
        self.heard(line_the_walk_reads(lo))??;
        self.heard(line_the_walk_reads(hi))??;
        if self.heard(rounds_past_its_digits(lo))? || self.heard(rounds_past_its_digits(hi))? {
            return None;
        }
        // A non-real bound (`math.floor` raises a `TypeError`) or a non-finite one
        // (an `OverflowError`) leaves the rule undecided rather than guessing.
        let one = 1i64;
        let least = self.heard(if lo_strict {
            floor
                .call1((&lo,))
                .and_then(|low| low.call_method1(intern!(self.py, "__add__"), (one,)))
        } else {
            ceil.call1((&lo,))
        })?;
        let greatest = self.heard(if hi_strict {
            ceil.call1((&hi,))
                .and_then(|high| high.call_method1(intern!(self.py, "__sub__"), (one,)))
        } else {
            floor.call1((&hi,))
        })?;
        // `least > greatest` means the interval skips every integer.
        Some(matches!(
            self.heard(least.compare(&greatest))?,
            core::cmp::Ordering::Greater
        ))
    }
}

/// The oracle's own corpus, under the embedded interpreter.
///
/// Every answer here is a Python fact, so a corpus that could run without an
/// interpreter would be testing something else. The `interpreter-tests` feature
/// links one, which is what `check/walk.rs` and `build.rs` do for the same
/// reason.
#[cfg(all(test, feature = "interpreter-tests"))]
mod interpreter;
