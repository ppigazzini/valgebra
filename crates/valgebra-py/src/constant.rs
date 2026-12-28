//! What makes two Python objects one constant.
//!
//! A pool holds one slot a constant, and `==` between two validators reads the same
//! constants through their slots, so both ask here: [`constant_of`] is the key a pool
//! finds a slot by, [`same_constant`] whether two objects have one key, and
//! [`hash_constant`] the digest that agrees with it.

use std::hash::{Hash, Hasher};
use std::sync::Arc;

use pyo3::intern;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{
    IntoPyDict, PyBool, PyBytes, PyFloat, PyFrozenSet, PyFunction, PyInt, PyString, PyTuple, PyType,
};

use crate::errors::{is_fatal, name_of, unless_fatal};
use crate::oracle::{Told, binds, one_library_value, zone_named_by_address};

/// Whether `obj` is an exact `bool`, `int`, `float`, `str` or `bytes`: a value
/// and never a typing form, whichever reading asks.
pub(crate) fn is_builtin_scalar(obj: &Bound<'_, PyAny>) -> bool {
    obj.is_exact_instance_of::<PyInt>()
        || obj.is_exact_instance_of::<PyString>()
        || obj.is_exact_instance_of::<PyBool>()
        || obj.is_exact_instance_of::<PyFloat>()
        || obj.is_exact_instance_of::<PyBytes>()
}

/// How many tuples and frozen sets, one in another, a key reads into a constant. One
/// past it is keyed by its address, so two equal constants nested deeper are two.
pub(crate) const MAX_CONSTANT_DEPTH: usize = 128;

/// What two pooled objects have to agree on to be one constant, for a pool and
/// for the `==` of two validators alike ([`same_constant`]).
///
/// Two objects under one key answer every question alike, so what is asked of a
/// validator is asked of its class of equal ones [Alu21, App. A.9, p. 399]. An object
/// nothing can change is keyed by its exact type and its state: a builtin scalar, a
/// value type of the standard library, a tuple or a frozen set of constants.
/// `Literal[1]` and `Literal[True]` name different singletons although `1 == True`,
/// and two equal strings name one however they were built. A bound method is keyed by
/// what the interpreter compares one by, since each reading of `rules.allowed` builds
/// another, and a negated predicate by the predicate.
///
/// Anything else is keyed by address. A class's own `==` says what it likes: two
/// instances of a dataclass that leaves a callback out of its comparison are equal
/// and call two functions. And a list, a set, a dict or a `bytearray` equal to
/// another now can differ from it a line later.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Constant {
    /// An object this does not read by value: a class, a callable, a mutable
    /// container, an instance of a class of the program's own.
    Address(usize),
    NoneType,
    Bool(bool),
    Int(i64),
    /// A value by a text its type spells exactly. An `int` past the key above, by its
    /// hexadecimal digits, which take no time a value's size does not and read no
    /// limit on a conversion's digits; and a value type's equal to itself, by its
    /// `repr`: its type, its value, and what its `==` does not read, a `Decimal`'s
    /// exponent, which `%` does, and a `datetime`'s `fold`, which a bound in another
    /// zone does; and a `str` no UTF-8 spells, by its `repr`. No two of the three
    /// meet: a value type's `repr` holds a parenthesis or ends in `j`, a `str`'s
    /// opens with a quote, and the digits do neither.
    Text(Arc<str>),
    /// A `datetime` or a `time` of a zone other than a `timezone`: the zone's
    /// address, since a zone states no more of itself than its name, and the rest
    /// by its `repr`.
    Zoned(Arc<(usize, Box<str>)>),
    /// A float by its bits, with the one value whose bits are not its identity
    /// folded: `0.0 == -0.0`, so the two are one constant, which a pool holds as
    /// `0.0`. A `nan` never reaches here -- it equals nothing, itself included, so
    /// it is keyed by address.
    Float(u64),
    /// Shared rather than owned, so a key a validator holds is handed to a
    /// second pool for a reference count rather than a copy.
    Str(Arc<str>),
    Bytes(Arc<[u8]>),
    /// A tuple, item by item.
    Tuple(Arc<[Constant]>),
    /// A frozen set, its items' keys in their own order.
    FrozenSet(Arc<[Constant]>),
    /// `annotated_types.Not` of the callable under this key.
    Not(Arc<Constant>),
    /// A function's bound method: the addresses of the object and of the function.
    Bound(usize, usize),
    /// A bound method of the interpreter's own: the address of the object it is
    /// bound to, and its hash, which digests that and its function. A digest is no
    /// proof, so the pool that finds one and [`same_constant`] ask the methods'
    /// `==` as well, the interpreter's for each of these types.
    Method(usize, isize),
}

/// Whether two pooled objects are one constant: of one key, and two bound methods
/// equal besides, whose key is a digest.
///
/// What an equality joins must have one image under every question asked of it
/// [Alu21, App. A.9, p. 399], which the keys' does. A scalar and a value type of the
/// library say the same without their keys, which hold the text of a `repr`. A fatal
/// signal raised while one written in Python answers propagates.
pub(crate) fn same_constant(left: &Bound<'_, PyAny>, right: &Bound<'_, PyAny>) -> PyResult<bool> {
    if left.is(right) {
        return Ok(true);
    }
    let ty = left.get_type();
    // A class and a function are each the object they are, which no key says better.
    if !ty.is(right.get_type())
        || left.is_instance_of::<PyType>()
        || left.is_exact_instance_of::<PyFunction>()
    {
        return Ok(false);
    }
    if is_builtin_scalar(left) {
        return left.eq(right);
    }
    let py = left.py();
    if let Some(told) = told_apart(left, &ty)? {
        return unless_fatal(one_library_value(told, left, right), py, false);
    }
    let key = constant_of(left)?;
    Ok(key == constant_of(right)?
        && (!matches!(key, Constant::Method(..)) || unless_fatal(left.eq(right), py, false)?))
}

/// Feed `obj` as a constant to `hasher`, so that one constant is one digest.
///
/// A scalar and a value type of the library give the `hash` their `==` agrees with,
/// and anything else, a `datetime` whose zone would be asked its offset among them,
/// its key.
pub(crate) fn hash_constant<H: Hasher>(obj: &Bound<'_, PyAny>, hasher: &mut H) -> PyResult<()> {
    let ty = obj.get_type();
    let by_value = is_builtin_scalar(obj)
        || match told_apart(obj, &ty)? {
            Some(Told::Zone) => zone_named_by_address(obj)?.is_none(),
            told => told.is_some(),
        };
    match by_value.then(|| obj.hash()) {
        Some(Ok(hash)) => {
            // The address first: a key opens with a small tag, so the two never meet.
            (ty.as_ptr() as usize).hash(hasher);
            hash.hash(hasher);
        }
        // A signaling `nan` has no hash, and equals nothing.
        Some(Err(err)) if is_fatal(&err, obj.py()) => return Err(err),
        _ => constant_of(obj)?.hash(hasher),
    }
    Ok(())
}

/// [`Told::of`] of `obj`'s type, `None` for a class or a callable.
fn told_apart(obj: &Bound<'_, PyAny>, ty: &Bound<'_, PyType>) -> PyResult<Option<Told>> {
    if obj.is_callable() {
        return Ok(None);
    }
    unless_fatal(Told::of(ty), obj.py(), None)
}

/// The key an object interns under. A fatal signal raised while a value type
/// written in Python spells itself propagates; nothing else here raises.
pub(crate) fn constant_of(obj: &Bound<'_, PyAny>) -> PyResult<Constant> {
    match scalar_key(obj) {
        Some(key) => Ok(key),
        None => object_key(obj, MAX_CONSTANT_DEPTH),
    }
}

/// The key of a class, of `None` and of a builtin scalar, which every build pools by
/// the thousand: read off the object with no call that can fail. `None` for any
/// other object, and for the scalars with no value to key by: a `nan`, and a `str`
/// no UTF-8 spells.
fn scalar_key(obj: &Bound<'_, PyAny>) -> Option<Constant> {
    // Exact types only. A subclass carries its own `__eq__`, so two of its
    // instances comparing equal is not the literal rule holding of them.
    if let Ok(text) = obj.cast_exact::<PyString>() {
        return text
            .to_str()
            .ok()
            .map(|text| Constant::Str(Arc::from(text)));
    }
    if obj.is_exact_instance_of::<PyInt>() {
        return match obj.extract::<i64>() {
            Ok(value) => Some(Constant::Int(value)),
            Err(_) => wide_int_key(obj),
        };
    }
    if obj.is_instance_of::<PyType>() {
        return Some(Constant::Address(obj.as_ptr() as usize));
    }
    if obj.is_none() {
        return Some(Constant::NoneType);
    }
    if obj.is_exact_instance_of::<PyBool>() {
        return obj.extract::<bool>().ok().map(Constant::Bool);
    }
    if obj.is_exact_instance_of::<PyFloat>() {
        let value = obj.extract::<f64>().ok().filter(|value| !value.is_nan())?;
        return Some(Constant::Float((value + 0.0).to_bits()));
    }
    let raw = obj.cast_exact::<PyBytes>().ok()?;
    Some(Constant::Bytes(Arc::from(raw.as_bytes())))
}

/// The key of an `int` past sixty-four bits, by its hexadecimal digits.
fn wide_int_key(obj: &Bound<'_, PyAny>) -> Option<Constant> {
    let py = obj.py();
    let digits = obj
        .call_method1(intern!(py, "__format__"), (intern!(py, "x"),))
        .ok()?;
    let digits = digits.cast_exact::<PyString>().ok()?.to_str().ok()?;
    Some(Constant::Text(Arc::from(digits)))
}

/// The key of an object [`scalar_key`] reads no value of, reading `depth` tuples and
/// frozen sets into it, and one further in by its address.
#[inline(never)]
fn object_key(obj: &Bound<'_, PyAny>, depth: usize) -> PyResult<Constant> {
    let ty = obj.get_type();
    let keyed = if obj.is_exact_instance_of::<PyFunction>() {
        None
    } else if obj.is_callable() {
        match method_key(obj, &ty) {
            None => negation_key(obj, &ty, depth)?,
            method => method,
        }
    } else if obj.is_exact_instance_of::<PyString>() {
        // A lone surrogate, which no UTF-8 spells and a `repr` escapes.
        obj.repr()?
            .to_str()
            .ok()
            .map(|text| Constant::Text(Arc::from(text)))
    } else {
        value_key(obj, &ty, depth)?
    };
    Ok(keyed.unwrap_or_else(|| Constant::Address(obj.as_ptr() as usize)))
}

/// The key of a bound method, `None` for any other callable: a function's method, one
/// of a builtin type (`ALLOWED.__contains__`, `PATTERN.fullmatch`) and one behind a
/// slot (`(5).__lt__`).
fn method_key(obj: &Bound<'_, PyAny>, ty: &Bound<'_, PyType>) -> Option<Constant> {
    static METHODS: PyOnceLock<[Py<PyAny>; 3]> = PyOnceLock::new();
    let py = obj.py();
    let [method, builtin, slot] = METHODS
        .get_or_try_init(py, || {
            let types = py.import("types")?;
            Ok::<_, PyErr>([
                types.getattr("MethodType")?.unbind(),
                types.getattr("BuiltinMethodType")?.unbind(),
                types.getattr("MethodWrapperType")?.unbind(),
            ])
        })
        .ok()?;
    let of_a_function = ty.is(method);
    if !(of_a_function || ty.is(builtin) || ty.is(slot)) {
        return None;
    }
    let bound_to = obj.getattr(intern!(py, "__self__")).ok()?.as_ptr() as usize;
    Some(if of_a_function {
        let function = obj.getattr(intern!(py, "__func__")).ok()?;
        Constant::Bound(bound_to, function.as_ptr() as usize)
    } else {
        Constant::Method(bound_to, obj.hash().ok()?)
    })
}

/// The key of an `annotated_types.Not`, which holds a callable and no more: that
/// callable's. `None` for any other object.
fn negation_key(
    obj: &Bound<'_, PyAny>,
    ty: &Bound<'_, PyType>,
    depth: usize,
) -> PyResult<Option<Constant>> {
    let py = obj.py();
    let (module, name) = (intern!(py, "annotated_types"), intern!(py, "Not"));
    let named = unless_fatal(name_of(ty).map(|own| own == "Not"), py, false)?;
    if !(named && unless_fatal(binds(ty, module, name), py, false)?) {
        return Ok(None);
    }
    let Some(negated) = unless_fatal(obj.getattr_opt(intern!(py, "func")), py, None)? else {
        return Ok(None);
    };
    Ok(match depth.checked_sub(1) {
        Some(depth) => Some(Constant::Not(Arc::new(item_key(&negated, depth)?))),
        None => None,
    })
}

/// The key of an object nothing can change that is no scalar: a tuple or a frozen
/// set by its items, and a value type's equal to itself by its `repr`. `None` for
/// any other object, and for a `nan` or a signaling one, which equals nothing. Out
/// of line: rare beside the scalars [`constant_of`] reads first, and every build
/// reads that.
#[inline(never)]
fn value_key(
    obj: &Bound<'_, PyAny>,
    ty: &Bound<'_, PyType>,
    depth: usize,
) -> PyResult<Option<Constant>> {
    let py = obj.py();
    let Some(within) = depth.checked_sub(1) else {
        return Ok(None);
    };
    if let Ok(items) = obj.cast_exact::<PyTuple>() {
        let keys: PyResult<Arc<[_]>> = items.iter().map(|item| item_key(&item, within)).collect();
        return Ok(Some(Constant::Tuple(keys?)));
    }
    if let Ok(items) = obj.cast_exact::<PyFrozenSet>() {
        let keys: PyResult<Vec<_>> = items.iter().map(|item| item_key(&item, within)).collect();
        let mut keys = keys?;
        keys.sort_unstable();
        return Ok(Some(Constant::FrozenSet(keys.into())));
    }
    let zone = match unless_fatal(Told::of(ty), py, None)? {
        Some(Told::Equality) => None,
        Some(Told::Text) if unless_fatal(obj.eq(obj), py, false)? => None,
        None | Some(Told::Text) => return Ok(None),
        Some(Told::Zone) => zone_named_by_address(obj)?,
    };
    let bare = match &zone {
        Some(_) => {
            let no_zone = [(intern!(py, "tzinfo"), py.None())].into_py_dict(py)?;
            &obj.call_method(intern!(py, "replace"), (), Some(&no_zone))?
        }
        None => obj,
    };
    let Some(text) = unless_fatal(bare.repr().map(Some), py, None)? else {
        return Ok(None);
    };
    Ok(text.to_str().ok().map(|text| match zone {
        Some(zone) => Constant::Zoned(Arc::new((zone.as_ptr() as usize, Box::from(text)))),
        None => Constant::Text(Arc::from(text)),
    }))
}

/// The key of an object another holds. Its text is part of the holder's, so a
/// `-0.0` is not the `0.0` it is on its own; and a method's key is a digest, which
/// only a pool can check, so one is keyed by address.
fn item_key(item: &Bound<'_, PyAny>, depth: usize) -> PyResult<Constant> {
    let key = match scalar_key(item) {
        Some(key) => key,
        None => object_key(item, depth)?,
    };
    Ok(match key {
        Constant::Float(_) => Constant::Float(item.extract::<f64>()?.to_bits()),
        Constant::Method(..) => Constant::Address(item.as_ptr() as usize),
        key => key,
    })
}
