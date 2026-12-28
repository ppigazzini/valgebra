//! `PyO3` bindings for valgebra: compile a Python schema once into the core IR
//! and walk it in Rust — tree walks, key lookups, and bound checks stay in the
//! validator tree; a comparison against a Python object (a literal, a refinement
//! predicate, an instance or attribute check) is the documented step back across
//! the boundary.
//!
//! The crate is split into the frontend (`build`) that reads Python forms into
//! the IR, the walk (`check`) with its explain path and membership fast path,
//! the `render` back to an annotation string, and `errors` that build the
//! Python `ValidationError`.
//!
//! The crate forbids `unsafe`, so the security policy's no-unsafe guarantee is
//! compiler-enforced across the binding boundary too, not merely asserted.
#![forbid(unsafe_code)]

mod build;
mod check;
mod codes;
mod constant;
mod difference;
mod equality;
mod errors;
mod exception;
mod finite;
mod input;
mod oracle;
mod panics;
mod render;
mod validator;
pub mod workload;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyModule, PyTuple, PyType};
// The thread's stack bounds are read on `CPython` before 3.14 alone, off musl
// (`room_for_python` in `check/ctx.rs`), where no interpreter check stops a
// predicate re-entering its validator; elsewhere the crate is linked and
// nothing of it read.
#[cfg(any(PyPy, Py_3_14, target_env = "musl"))]
use stacker as _;
use valgebra_core::{DefIx, Guarded, Schema, fresh_self_token};

use crate::errors::install_lazy_attributes;
pub use crate::exception::ValidationError;
pub use crate::validator::Validator;

use crate::validator::{MAX_DEFINITIONS, MAX_SCHEMA_DEPTH, MAX_SCHEMA_NODES, OpenDefinition};

use crate::build::{Pool, build_instances, build_root, combine};

/// Build a recursive schema as a checked fixpoint.
///
/// `builder` receives a placeholder validator standing for the schema being
/// defined and returns its body. The placeholder's self-reference is resolved
/// to a back edge, and a non-contractive body — one whose recursive reference
/// is not under a structural constructor — is rejected. Until the builder
/// returns, the placeholder denotes no set yet: a question asked of it is
/// answered only where the answer holds whatever set it comes to denote, and is
/// `"undecided"` where the answer turns on that set; a walk that meets it stops
/// with `unresolved_recursion`; and `open()` and `close()` refuse a schema
/// holding it, since the definition they would rewrite is not built.
///
/// Args:
///     builder: Called with a placeholder validator, and returns the body of
///         the fixpoint.
///
/// Returns:
///     A `Validator` for the fixpoint the body defines.
///
/// Raises:
///     `TypeError`: If `builder` is not callable.
///     `NotImplementedError`: If the body uses a form with no set.
///     `ValueError`: If the body is not contractive -- the recursive reference
///         sits outside every structural constructor -- or the fixpoint
///         crosses a size bound: depth, definitions, or nodes.
#[pyfunction]
#[pyo3(signature = (builder, /))]
fn recursive(builder: &Bound<'_, PyAny>) -> PyResult<Validator> {
    let py = builder.py();
    let token = fresh_self_token();
    let placeholder = Py::new(
        py,
        Validator::new(Schema::SelfRef(token), Vec::new(), Vec::new()),
    )?;
    // The placeholder is meaningful for the length of the builder call: the
    // schemas the caller composes inside it carry the marker, and construction
    // has to tell those from a placeholder that outlives the call.
    let body_obj = {
        let _open = OpenDefinition::open(token);
        builder.call1((placeholder,))?
    };
    let mut literals = Pool::default();
    let mut definitions = Vec::new();
    let body = build_root(&body_obj, &mut literals, &mut definitions)?;
    // The body becomes a definition; the self-reference resolves to it.
    let ref_id = DefIx::new(definitions.len());
    // The marker is resolved wherever the build put it. A `recursive` inside the
    // body compiles to a definition of its own, and that definition may name
    // *this* fixpoint, so the body is not the only place the marker lands.
    let mut named = false;
    for definition in &mut definitions {
        if let Some(resolved) = definition.self_resolved(token, ref_id) {
            *definition = resolved;
            named = true;
        }
    }
    // A body that never names the fixpoint is its own set -- `μt. A` is `A`
    // where `t` does not occur in `A` -- and is that body, rather than a
    // definition no reference reaches beside a reference to it.
    let resolved = match body.self_resolved(token, ref_id) {
        Some(resolved) => resolved,
        None if !named => return Validator::checked(body, literals.into_items(), definitions),
        None => body,
    };
    // Contractivity is a property of the whole system of definitions: an inner
    // fixpoint that names this one puts the occurrence behind a `Ref`, which a
    // walk over the body alone reads as a leaf. The definitions the body's build
    // appended are the graph; this definition is not among them and needs not be,
    // since reaching it is the answer rather than a step.
    if resolved.occurs_unguarded_under(ref_id, Guarded::No, &definitions) {
        return Err(PyValueError::new_err(
            "recursive schema is not contractive: the recursive reference must \
             occur under a structural constructor (a list, tuple, set, dict, \
             record, or object)",
        ));
    }
    definitions.push(resolved);
    Validator::checked(Schema::Ref(ref_id), literals.into_items(), definitions)
}

/// The union of the given schemas: a value in at least one of their sets.
///
/// Args:
///     *schemas: The schema specs or validators to join. No argument at all is
///         the empty union, which is `nothing`.
///
/// Returns:
///     A `Validator` for the joined schema.
///
/// Raises:
///     `NotImplementedError`: If an argument uses a form with no set (a set or
///         tuple literal, a callable that is not a class, or a typing construct
///         that is not a type).
///     `ValueError`: If the joined schema crosses a size bound: depth,
///         definitions, or nodes.
#[pyfunction]
#[pyo3(signature = (*schemas))]
fn union(schemas: &Bound<'_, PyTuple>) -> PyResult<Validator> {
    combine(schemas, Schema::union_within)
}

/// The intersection of the given schemas: a value in every one of their sets.
///
/// Args:
///     *schemas: The schema specs or validators to meet. No argument at all is
///         the empty intersection, which is `anything`.
///
/// Returns:
///     A `Validator` for the met schema.
///
/// Raises:
///     `NotImplementedError`: If an argument uses a form with no set (a set or
///         tuple literal, a callable that is not a class, or a typing construct
///         that is not a type).
///     `ValueError`: If the met schema crosses a size bound: depth, definitions,
///         or nodes.
#[pyfunction]
#[pyo3(signature = (*schemas))]
fn intersection(schemas: &Bound<'_, PyTuple>) -> PyResult<Validator> {
    combine(schemas, Schema::meet_within)
}

/// The complement of a schema: every value not in its set.
///
/// Membership is decided by the inner schema: a value belongs to the complement
/// exactly when it is not a member of the inner. When deciding the inner raises
/// an ordinary Python exception — a value whose comparison or `__eq__` throws —
/// that value folds to a non-member of the inner, and therefore a **member** of
/// the complement. A filter of the form `complement(P)` over values whose own
/// methods can raise should not rely on the complement alone to exclude them;
/// intersect with a positive type that pins the shape instead.
///
/// A walk of the inner that stops instead of deciding — past the depth bound,
/// at a value that contains itself, at a value that changes while it is read,
/// or at a predicate that raises — has not said the value is outside the
/// inner, and the complement refuses the value with that walk's code
/// (`recursion_limit`, `recursion_loop`, `mutated_during_validation`,
/// `predicate_error`) rather than admitting it.
///
/// Args:
///     schema: The schema spec or validator to complement.
///
/// Returns:
///     A `Validator` for every value outside the given schema.
///
/// Raises:
///     `NotImplementedError`: If `schema` uses a form with no set (a set or
///         tuple literal, a callable that is not a class, or a typing construct
///         that is not a type).
///     `ValueError`: If the complemented schema crosses a size bound: depth,
///         definitions, or nodes.
#[pyfunction]
#[pyo3(signature = (schema, /))]
fn complement(schema: &Bound<'_, PyAny>) -> PyResult<Validator> {
    let mut literals = Pool::default();
    let mut definitions = Vec::new();
    let inner = build_root(schema, &mut literals, &mut definitions)?;
    Validator::checked(inner.complement(), literals.into_items(), definitions)
}

/// The instances of a class, whatever their fields hold.
///
/// The set `isinstance(x, cls)` answers. `Validator(cls)` reads what a
/// dataclass or a `NamedTuple` declares and checks each field; this reads the
/// class alone, so an instance whose field holds another type, or was never
/// set, is a member. For any other class it is the schema `Validator(cls)`
/// builds: a builtin kind is read by its real type, as there.
///
/// Args:
///     cls: The class.
///
/// Returns:
///     A `Validator` for the instances of `cls`.
///
/// Raises:
///     `TypeError`: If `cls` is not a class, or is a `TypedDict` or a
///         `Protocol`, which have no instances of their own to check.
#[pyfunction]
#[pyo3(signature = (cls, /))]
fn instance_of(cls: &Bound<'_, PyAny>) -> PyResult<Validator> {
    let Ok(ty) = cls.cast::<PyType>() else {
        // A validator prints as the schema it holds, which may be a class's
        // name: say what it is, or the message reads `int is not a class`.
        let what = if cls.is_instance_of::<Validator>() {
            format!("the validator {}", errors::summarize(cls)?)
        } else {
            errors::summarize(cls)?
        };
        return Err(PyTypeError::new_err(format!(
            "instance_of takes a class, and {what} is not one; the instances \
             of several classes are union(instance_of(A), instance_of(B))"
        )));
    };
    let mut literals = Pool::default();
    let mut definitions = Vec::new();
    let schema = build_instances(ty, &mut literals, &mut definitions)?;
    Validator::checked(schema, literals.into_items(), definitions)
}

/// A pool-free validator wrapping a single atom (the `anything`/`nothing`
/// lattice bounds).
fn atom(py: Python<'_>, schema: Schema) -> PyResult<Py<Validator>> {
    Py::new(py, Validator::new(schema, Vec::new(), Vec::new()))
}

/// Refuse to load anywhere but the main interpreter, and there once a process.
///
/// The frontend compares a schema's forms by identity against what it read
/// of `typing`, `annotated_types`, `dataclasses` and the module's own markers,
/// and keeps what it read in cells that live as long as the process. A
/// subinterpreter holds its own `typing`, whose forms those cells do not hold,
/// so its schemas would mean something else: a pattern dropped, `Any` refusing
/// every value. An interpreter started again after `Py_FinalizeEx` would read
/// the cells through objects the first one freed.
///
/// The main interpreter is asked of `_thread` (3.12 on) or of
/// `_xxsubinterpreters` (3.11), and an interpreter with neither, as `PyPy` is,
/// runs one. A second life of the process is told by a mark on the
/// interpreter's own `sys`, which an import in the interpreter that loaded the
/// module carries and an interpreter started again does not, so a reload or a
/// cleared `sys.modules` goes on working. No `intern!` here: its cell is the
/// process's, and what it held went with the interpreter this refuses.
fn the_main_interpreter_once(py: Python<'_>) -> PyResult<()> {
    static LOADED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    const MARK: &str = "_valgebra_loaded_here";
    let sys = py.import("sys")?;
    if sys.hasattr(MARK)? {
        return Ok(());
    }
    if !is_the_main_interpreter(py)? || LOADED.swap(true, std::sync::atomic::Ordering::SeqCst) {
        return Err(pyo3::exceptions::PyImportError::new_err(
            "valgebra loads in the main interpreter of a process, once: it reads \
             `typing` and the rest into cells the process keeps, which a \
             subinterpreter or an interpreter started again after Py_FinalizeEx \
             does not share. Under mod_wsgi, run the application in the main \
             interpreter (WSGIApplicationGroup %{GLOBAL}).",
        ));
    }
    sys.setattr(MARK, true)
}

/// Whether the running interpreter is the process's main one.
fn is_the_main_interpreter(py: Python<'_>) -> PyResult<bool> {
    if let Some(is_main) = py.import("_thread")?.getattr_opt("_is_main_interpreter")? {
        return is_main.call0()?.is_truthy();
    }
    match py.import("_xxsubinterpreters") {
        Ok(interpreters) => interpreters
            .call_method0("get_current")?
            .eq(interpreters.call_method0("get_main")?),
        Err(err) if err.is_instance_of::<pyo3::exceptions::PyImportError>(py) => Ok(true),
        Err(err) => Err(err),
    }
}

/// The `valgebra._valgebra` extension module.
///
/// `gil_used = false` declares the module free-threading-ready, so a
/// free-threaded interpreter keeps the global interpreter lock disabled on
/// import instead of re-enabling it. This is sound because every shared surface
/// is immutable or internally synchronized: a `Validator` is `frozen`, its
/// schema, constants pool, and definitions never change after construction, and
/// its lazy state is three once-cells -- the precompute, whose Python objects
/// are interned `str` keys, immutable, shared and reachable through
/// `__traverse__`; the constants' keys; and the hash -- each initialized once,
/// under the serialization its cell type provides.
/// The validation walk keeps its recursion guard in a per-call local, so no two
/// threads share mutable walk state.
///
/// The module's name is the attribute's, so the function's own carries no
/// leading underscore: Rust reads a function named `_valgebra` as one meant to
/// go unused, and the module's initializer uses it.
#[pymodule(gil_used = false, name = "_valgebra")]
fn extension_module(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = module.py();
    the_main_interpreter_once(py)?;
    #[cfg(PyPy)]
    check::ctx::import_the_questions(py)?;
    // The distribution version, from the crate the wheel is built from.
    //
    // `importlib.metadata.version()` answers the same question and costs 20 ms
    // of the 32 ms `import valgebra` took: it pulls `email`, `zipfile`,
    // `inspect` and the compression modules to read a file that says what
    // `Cargo.toml` already said. `maturin` builds the wheel from that manifest,
    // so the two cannot disagree -- and `tests/test_version.py` holds them to
    // each other rather than trusting that.
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    // Whether this extension was built with debug assertions on, which is what
    // separates a `maturin develop` build from a `--release` or PGO one.
    //
    // A timing harness has to know: a figure taken from a debug build is an
    // order of magnitude off and looks exactly like a regression, and guessing
    // the build from the file's size does not separate them -- the debug
    // extension is eight megabytes against the release three, close enough that
    // a threshold between the two is a coin toss on the next toolchain. The
    // build knows what it is, so it says so rather than being inferred.
    module.add("_debug_build", cfg!(debug_assertions))?;
    let failure = py.get_type::<ValidationError>();
    // The six documented attributes are built on the access that asks for one,
    // from the failures a raised error carries. `__getattr__` runs only when
    // ordinary lookup fails, and it caches what it built on the instance, so the
    // second access is a plain attribute read.
    //
    // The type carries no class defaults, and must not: a default makes ordinary
    // lookup *succeed*, so the hook would never run. The hook is what answers
    // for a hand-built error, which keeps the type one shape rather than two.
    install_lazy_attributes(py)?;
    module.add("ValidationError", failure)?;
    module.add_class::<Validator>()?;
    module.add_function(wrap_pyfunction!(union, module)?)?;
    module.add_function(wrap_pyfunction!(intersection, module)?)?;
    module.add_function(wrap_pyfunction!(complement, module)?)?;
    module.add_function(wrap_pyfunction!(recursive, module)?)?;
    module.add_function(wrap_pyfunction!(instance_of, module)?)?;
    // The lattice bounds: top admits every value, bottom admits none.
    module.add("anything", atom(py, Schema::ANYTHING)?)?;
    module.add("nothing", atom(py, Schema::Nothing)?)?;
    // The construction bounds, published so a caller can size its schemas and a
    // test can assert rejection at the exact edge rather than a hard-coded guess.
    module.add("MAX_SCHEMA_DEPTH", MAX_SCHEMA_DEPTH)?;
    module.add("MAX_DEFINITIONS", MAX_DEFINITIONS)?;
    module.add("MAX_SCHEMA_NODES", MAX_SCHEMA_NODES)?;
    Ok(())
}
