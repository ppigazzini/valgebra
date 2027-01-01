//! The per-validator precompute: record-field lookups, literal-union decision
//! tables, and compiled string patterns, built once and reused across calls.

use jiter::JsonValue;
use pyo3::basic::CompareOp;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::sync::MutexExt;
use pyo3::types::{PyBool, PyBytes, PyFloat, PyInt, PyString};
use rustc_hash::{FxHashMap, FxHashSet};
use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::hash_map::Entry;
use std::sync::{Arc, LazyLock, Mutex, Weak};
use valgebra_core::{Constraint, DefIx, Field, MapClause, OperandIx, Schema, SeqKind};

use super::by_text::ByText;
use super::memo::{self, MemoPlan, for_each_child};
use super::pattern::{Regex, compile_pattern};
use crate::input::{Exact, Value};
use crate::oracle::{is_the_decimal_class, kind_beneath};

pub(crate) struct RecordPlan {
    pub(crate) by_name: FxHashMap<Arc<str>, usize>,
    pub(crate) required: usize,
    /// The interned key of each declared field, in field order.
    ///
    /// The same thing [`AttrsPlan`] holds for `getattr`, for the other lookup a
    /// record does. The explain walk asks the dict for each declared key by
    /// name, and a Rust `&str` handed to `get_item` is decoded into a fresh
    /// `PyString` and hashed before the lookup can start -- per field, per
    /// call. An interned key carries its hash with it, so the lookup is the
    /// probe alone. The deciding walk asks by these keys too wherever they
    /// settle the record (`keyed_map_asks_for_its_keys`), and scans the dict
    /// once, resolving each key it finds through `by_name`, where a clause reads
    /// an undeclared key together with its value or a probe raised.
    ///
    /// **Interned rather than merely built, and that is most of what the key
    /// is for.** A dict probe compares the key it is given with the key it
    /// holds by *pointer* first and only then by hash and contents, so two
    /// interned keys settle in one comparison and two equal strings that are
    /// not the same object walk their bytes. Every dict Python writes as a
    /// literal, every `**kwargs`, and every `__dict__` carries interned keys,
    /// so interning this side is what lets the probe take its fast path:
    /// measured on the fifty-field record walk, the two sides interned read
    /// **29.1% cheaper** than neither, and interning one side alone buys about
    /// a percent. Interning costs a hash and a probe of the interpreter's own
    /// table, once per field per validator.
    pub(crate) keys: Vec<Py<PyString>>,
    /// The positions of the fields the deciding walk reads ahead of its
    /// declared loop: in a record read among alternatives
    /// ([`order_alternatives`]), its order ([`read_order`]), which reads every
    /// field and is read in place of the loop ([`ordered`](Self::ordered)); in
    /// any other record, its early fields ([`early_fields`]), which the loop
    /// reads again; and empty where the record reads its declared order alone,
    /// as most do.
    ///
    /// One slice holds both readings, and the flag is read only where the
    /// slice holds a position, so a record read in its declared order alone
    /// tests one length before its loop: tested for the flag as well, a list of
    /// records reads 0.56% more instructions (`--binding-record-list`).
    ///
    /// **An order.** A record holds where every field does, so the order
    /// changes no answer, and it is what a refusal costs: the walk stops at the
    /// first field that refuses, and every field read before it was read for
    /// nothing. A record a union chooses among refuses every value another
    /// branch takes, and there its cheapest fields read first find the refusal
    /// before a walk into a field. Any other record refuses only a value the
    /// whole schema refuses, and reads its declared order after its early
    /// fields: looked up by position, each field of every value the record
    /// admits costs a bound check and an `Option`, where the early fields cost a
    /// second lookup each.
    ///
    /// **Early fields.** Each one decided by its own value and declared after
    /// one that is not, in declared order. Fields are stored sorted by name, so
    /// a tag such as `type` beside a recursive `left` is declared after the
    /// child, and a value the tag refuses walked the whole child first. Read
    /// first, a tag refuses in one comparison whatever it is called. An order
    /// reads them first itself.
    pub(crate) ahead: Box<[usize]>,
    /// Whether [`ahead`](Self::ahead) is the record's order, read in place of
    /// the declared loop, rather than its early fields.
    pub(crate) ordered: bool,
    /// The positions of the required fields that reach a reference, which the
    /// order reads last, in a record that reads another field before them and
    /// holds no tag, a required field decided by its own value; empty for every
    /// other record.
    ///
    /// A key the value does not carry refuses the record for the cost of a
    /// lookup, which is what tells apart most of the records of a JSON Schema's
    /// `oneOf`, and read in the order's place it refused only after every
    /// smaller field: a pattern ran on the `type` of each branch the value lacks
    /// the key of. The deciding walk asks for these keys first wherever it keeps
    /// no count of how far it got. A tag is read first and refuses a value
    /// without its key for the same lookup, so a record holding one asks for
    /// nothing first, which would ask on every value the tag refuses.
    pub(crate) asked_first: Box<[usize]>,
}

/// Whether a field is decided by its own value, without a walk below it: a
/// scalar kind, a literal, or a union of them.
pub(crate) fn decided_by_its_value(schema: &Schema) -> bool {
    match schema {
        Schema::NoneType
        | Schema::Bool
        | Schema::Int
        | Schema::Float
        | Schema::Str
        | Schema::Bytes
        | Schema::Literal(_) => true,
        Schema::Union(members) => members.iter().all(decided_by_its_value),
        _ => false,
    }
}

/// The order the deciding walk reads a record's fields in, where the record
/// is read among alternatives ([`RecordPlan::ahead`]): the fields decided by
/// their own value, then the others by the size of their schema, smallest
/// first, and last the ones that reach a reference, whose size is the
/// definition's and no count here sees. Each group keeps the declared order,
/// and an order that is the declared one is left empty.
///
/// The size of a field's schema stands for what reading its value costs: no
/// value is read to choose the order, so the order is the schema's alone. With
/// the order come the fields whose keys are asked for first
/// ([`RecordPlan::asked_first`]), none where the order is left empty.
fn read_order(fields: &[valgebra_core::Field]) -> (Box<[usize]>, Box<[usize]>) {
    let cost = |at: &usize| {
        fields.get(*at).map_or(0, |field| {
            if decided_by_its_value(&field.schema) {
                0
            } else if field.schema.has_reference() {
                usize::MAX
            } else {
                field.schema.node_count()
            }
        })
    };
    let mut order: Vec<usize> = (0..fields.len()).collect();
    order.sort_by_key(cost);
    if order.iter().copied().eq(0..fields.len()) {
        return (Box::default(), Box::default());
    }
    // A required field decided by its own value, a tag, is read first and
    // refuses a value without its key for the lookup a probe would make. A
    // record holding none reads some other field before its references, or its
    // order would be the declared one, and that field is read for nothing where
    // the value lacks one of their keys.
    let tagged = order
        .iter()
        .any(|at| cost(at) == 0 && fields.get(*at).is_some_and(|field| field.required));
    let asked_first = order
        .iter()
        .copied()
        .filter(|&at| {
            !tagged && cost(&at) == usize::MAX && fields.get(at).is_some_and(|field| field.required)
        })
        .collect();
    (order.into(), asked_first)
}

/// The interned attribute names of one [`Schema::AttrRecord`] node, in field
/// order.
///
/// `getattr` takes a name, and passing a Rust `&str` builds a fresh `PyString`
/// for every attribute of every value checked. The names are a property of the
/// schema, so they are built once here and the walk hands the interpreter the
/// same objects each time.
pub(crate) struct AttrsPlan {
    pub(crate) names: Vec<Py<PyString>>,
}

/// The attribute index for a whole validator, keyed and rebuilt like
/// [`RecordIndex`].
pub(crate) type AttrsIndex = FxHashMap<usize, AttrsPlan>;

/// The record index for a whole validator: each record's `fields`-buffer address
/// mapped to its [`RecordPlan`]. The buffer address is stable for the life of the
/// (immutable) schema, and the index is rebuilt per validator from its own
/// schema, so an entry always refers to the same live node.
pub(crate) type RecordIndex = FxHashMap<usize, RecordPlan>;

/// A precomputed decision table for one union whose members are all literals, or
/// `None` and literals: the `int`-typed literal values that fit a machine integer,
/// and the `str`-typed and the `float`-typed literal values. An exact `int`, `str`
/// or `float` value's membership is then a single set lookup instead of a scan of
/// every branch.
///
/// And the addresses of the pooled constants behind those values, so the
/// constant itself -- an interned string, a cached small integer, which is what
/// a program spelling the literal in its own source holds -- is found by its
/// address, without decoding or hashing its text. The pool holds each constant
/// for as long as the validator lives, so no other object can have its address
/// meanwhile, and an exact `int` or `str` is equal to itself: an address found
/// here is a value the set beside it holds. So are `None`, a `bool` and an exact
/// `bytes`, which are found by their address alone.
///
/// A `float` constant is held by its number ([`float_name`]) and by no address: a
/// `nan` is not equal to itself.
pub(crate) struct UnionPlan {
    ints: FxHashSet<i64>,
    strs: ByText<()>,
    floats: FxHashSet<u64>,
    pooled: Pooled,
    /// Whether the union holds `None`, `True` and `False`, asked of a parsed value,
    /// which has no address.
    null: bool,
    truth: bool,
    falsity: bool,
    /// The addresses of the constants of any other class whose `==` is `object`'s,
    /// `str`'s or `int`'s ([`compares_without_python`]): the members of an
    /// enumeration. One found here is asked its own `==`, which a program may have
    /// put on the class since.
    compared: FxHashSet<usize>,
    /// The levels a member's own walk opens, which the table answers in place of:
    /// a literal's one, and where a pattern is among them its refinement's and its
    /// base's ([`Ctx::room_for`](crate::check::ctx::Ctx::room_for)).
    pub(crate) levels: usize,
}

/// The addresses of a union of literals' pooled `int` and `str` constants.
///
/// A list of literals asks this of every element, so it is asked as
/// [`TaggedPlan::constant_at`] asks a tag: the bit [`address_bit`] sets for an
/// address, and where that bit is set, the addresses compared in turn. A value
/// that is none of them, as a string `json.loads` built is, costs the bit and
/// no comparison, unless another constant's address sets it. Past
/// [`UNION_POOLED_MAX`] addresses the bits are mostly set and the comparisons
/// many, so the addresses are a hash set behind the same bits.
struct Pooled {
    /// The bits [`address_bit`] sets for the addresses held.
    bits: u64,
    /// How many addresses `few` holds.
    held: usize,
    /// The addresses, in the first `held` places, where there are at most
    /// [`UNION_POOLED_MAX`]; none otherwise.
    few: [usize; UNION_POOLED_MAX],
    /// The addresses, where there are more; empty otherwise.
    many: FxHashSet<usize>,
}

impl Pooled {
    fn of(addresses: &[usize]) -> Pooled {
        let bits = addresses
            .iter()
            .fold(0, |bits, address| bits | address_bit(*address));
        let mut few = [0; UNION_POOLED_MAX];
        if addresses.len() > UNION_POOLED_MAX {
            return Pooled {
                bits,
                held: 0,
                few,
                many: addresses.iter().copied().collect(),
            };
        }
        for (place, address) in few.iter_mut().zip(addresses) {
            *place = *address;
        }
        Pooled {
            bits,
            held: addresses.len(),
            few,
            many: FxHashSet::default(),
        }
    }

    /// Whether `address` is one of the constants'.
    #[inline]
    fn holds(&self, address: usize) -> bool {
        if self.bits & address_bit(address) == 0 {
            return false;
        }
        if self.many.is_empty() {
            self.few
                .get(..self.held)
                .is_some_and(|few| few.contains(&address))
        } else {
            self.many.contains(&address)
        }
    }
}

/// The most constants a [`UnionPlan`] finds a value among by comparing their
/// addresses in turn, behind their bits ([`Pooled`]).
pub(crate) const UNION_POOLED_MAX: usize = 8;

impl UnionPlan {
    /// Decide membership of `value` if the value's exact type is one this plan
    /// covers, else `None` to defer to the linear scan. Only an exact `int`
    /// matches `int` literals, only an exact `str` matches `str` literals and only
    /// an exact `float` matches `float` literals (Python's cross-type equality is
    /// excluded by the same-type literal rule), so the set lookup is authoritative
    /// for those three types. `None` and a boolean are each the one object of their
    /// value, so an address decides them. A `bytes` and an enumeration's member are
    /// answered where they are a constant the plan holds. One that is none, a big
    /// integer, another subclass instance, or a JSON value returns `None` and is
    /// scanned linearly, matching `literal_matches` exactly; a parsed value is asked
    /// of [`UnionPlan::decide_parsed`] apart.
    pub(crate) fn decide(&self, value: &Value<'_, '_>) -> Option<bool> {
        let Value::Py(v) = value else { return None };
        self.decide_object(v)
    }

    /// [`UnionPlan::decide`] for a parsed JSON value. A string is the exact `str`
    /// and an integer that fits a machine word the exact `int` that `json.loads`
    /// builds of it, so the two sets answer for it as they answer for that
    /// object: its text is valid UTF-8, so no literal the `str` set leaves out --
    /// one holding a lone surrogate -- equals it, and no big-integer literal
    /// equals a machine word. A `null` and a boolean are the one object of their
    /// value, and a float is the exact `float` of its number. Any other parsed value
    /// is scanned.
    #[inline]
    pub(crate) fn decide_parsed(&self, json: &JsonValue<'_>) -> Option<bool> {
        match json {
            JsonValue::Str(text) => Some(self.strs.contains(text.as_ref())),
            JsonValue::Int(number) => Some(self.ints.contains(number)),
            _ => self.decide_parsed_other(json),
        }
    }

    /// [`UnionPlan::decide_parsed`] for a `null`, a boolean or a float. Out of line, so an
    /// array of strings or integers reads the two sets in place.
    #[inline(never)]
    fn decide_parsed_other(&self, json: &JsonValue<'_>) -> Option<bool> {
        match json {
            JsonValue::Float(number) => Some(self.floats.contains(&float_name(*number))),
            JsonValue::Null => Some(self.null),
            JsonValue::Bool(true) => Some(self.truth),
            JsonValue::Bool(false) => Some(self.falsity),
            _ => None,
        }
    }

    /// [`UnionPlan::decide`] for a Python object, which a reader holding one
    /// asks without making a [`Value`] of it.
    pub(crate) fn decide_object(&self, v: &Bound<'_, PyAny>) -> Option<bool> {
        // Asked before the type: the object at a pooled address is the
        // constant, of a builtin type whose every object equals itself.
        if self.pooled.holds(v.as_ptr() as usize) {
            return Some(true);
        }
        self.decide_by_its_type(v)
    }

    /// [`UnionPlan::decide_object`] for one value and not a list's elements. The reading of
    /// its type is a call, so a constant's own object, which most values here are, is found
    /// with no register saved for the text's.
    #[inline]
    pub(crate) fn decide_one(&self, v: &Bound<'_, PyAny>) -> Option<bool> {
        if self.pooled.holds(v.as_ptr() as usize) {
            return Some(true);
        }
        self.decide_apart(v)
    }

    /// [`UnionPlan::decide_by_its_type`], as a call.
    #[inline(never)]
    fn decide_apart(&self, v: &Bound<'_, PyAny>) -> Option<bool> {
        self.decide_by_its_type(v)
    }

    /// Decide an object that is none of the pooled constants.
    #[inline]
    fn decide_by_its_type(&self, v: &Bound<'_, PyAny>) -> Option<bool> {
        if v.is_exact_instance_of::<PyInt>() {
            // A big integer (outside i64) cannot equal any i64-valued literal, so
            // deferring to the scan handles it against any big-integer literal.
            let i = v.extract::<i64>().ok()?;
            return Some(self.ints.contains(&i));
        }
        if v.is_exact_instance_of::<PyString>() {
            let s = v.cast::<PyString>().ok()?.to_str().ok()?;
            return Some(self.strs.contains(s));
        }
        self.decide_any_other(v)
    }

    /// Decide a constant the plan asks its own `==`, where it equals itself, as the branch
    /// of that constant admits it: an error is no answer, and the scan meets it again. Then
    /// a `float`, by its number, and `None` and a boolean, each the one object of its value,
    /// which its address would have found. Out of line: a list of strings or integers is
    /// read through [`UnionPlan::decide_object`] and pays nothing for it.
    #[inline(never)]
    fn decide_any_other(&self, v: &Bound<'_, PyAny>) -> Option<bool> {
        if self.compared.contains(&(v.as_ptr() as usize)) {
            return v.eq(v).is_ok_and(|equal| equal).then_some(true);
        }
        if let Ok(number) = v.cast_exact::<PyFloat>() {
            return Some(self.floats.contains(&float_name(number.value())));
        }
        (v.is_none() || v.is_exact_instance_of::<PyBool>()).then_some(false)
    }
}

/// The bits a `float` is looked up by among a union's constants, which name one number for
/// each two that are equal: the zeros are one, and no other two numbers are.
#[inline]
fn float_name(number: f64) -> u64 {
    (number + 0.0).to_bits()
}

/// Whether `value` is the pooled `literal` object itself, of a builtin type
/// whose equality holds of every object and runs no Python: an exact `str`,
/// `int`, `bool` or `bytes`, or `None`.
///
/// Such a value has the literal's type and equals it, so `literal_matches`
/// holds of it, and asking costs two type reads and a rich comparison that
/// answer what the pointer already did. A literal a program spells in its own
/// source is usually the very object it validates -- a string constant is
/// interned, a small integer is cached -- so this is the common case, not a
/// curiosity. A float is not among the types: the same `nan` is not equal to
/// itself, so `Literal[nan]` refuses the object it names. Nor is any class with
/// an `__eq__` of its own, whose answer is its own and whose running is a call.
pub(crate) fn is_the_constant(value: &Bound<'_, PyAny>, literal: &Bound<'_, PyAny>) -> bool {
    value.is(literal)
        && (value.is_exact_instance_of::<PyString>()
            || value.is_exact_instance_of::<PyInt>()
            || value.is_exact_instance_of::<PyBool>()
            || value.is_exact_instance_of::<PyBytes>()
            || value.is_none())
}

/// Whether `==` between two objects of the class of `constant` runs no Python: the
/// class takes it from `object`, which compares by identity, or from `str` or `int`,
/// as an enumeration of either does. So which constant is asked first is nothing a
/// program can see.
fn compares_without_python(constant: &Bound<'_, PyAny>) -> bool {
    let py = constant.py();
    let name = intern!(py, "__eq__");
    let bases = [
        py.get_type::<PyAny>(),
        py.get_type::<PyString>(),
        py.get_type::<PyInt>(),
    ];
    constant.get_type().getattr(name).is_ok_and(|own| {
        bases
            .iter()
            .any(|base| base.getattr(name).is_ok_and(|held| own.is(&held)))
    })
}

/// The union index for a whole validator: each all-literal union's members-buffer
/// address mapped to its [`UnionPlan`]. Keyed and rebuilt like [`RecordIndex`].
pub(crate) type UnionIndex = FxHashMap<usize, UnionPlan>;

/// A union of records that each require one key, pinned to `int`, `float` or
/// `str` constants no two records share: the one record a dict can be a member
/// of is the one its value at that key names, so the deciding walk reads the key
/// once and walks that record, where the scan reads it once a record. The design
/// reference is `pydantic-core`'s tagged union, a lookup and then one branch.
///
/// Every record's constants are in the tables, so a tag of an exact `int`,
/// `float` or `str` that no table holds is no record's. Any other tag is the
/// scan's. A number is held by its type and its value: `1` and `1.0` are two
/// constants, which two records may pin, and a record of the two holds both.
pub(crate) struct TaggedPlan {
    /// The key every record requires, interned.
    pub(crate) key: Py<PyString>,
    /// The key's text, which a parsed JSON object's keys are compared with.
    name: Arc<str>,
    ints: FxHashMap<i64, usize>,
    /// The `float` constants, by [`float_name`].
    floats: FxHashMap<u64, usize>,
    strs: ByText<usize>,
    /// The address of each pooled `str` and `int` constant, with its record, so
    /// a tag that is the constant itself -- a name a program spells in its own
    /// source, or one of the small integers the interpreter keeps -- is found
    /// without its text or its value read, as [`UnionPlan`] finds it
    /// ([`TaggedPlan::constant_at`]). Compared in turn, and held only where there
    /// are at most [`TAGGED_POOLED_MAX`] of them, the `str`s alone where the
    /// `int`s are too many beside them.
    pooled: Box<[(usize, usize)]>,
    /// The bits [`address_bit`] sets for the addresses in `pooled`: a tag whose
    /// bit is clear is none of them, and is read with no address compared.
    pooled_bits: u64,
}

/// One of 64 bits for an object's address. An object `pymalloc` serves sits
/// on a 16-byte boundary, so the four bits below carry nothing and the six
/// above them tell neighbors apart.
fn address_bit(address: usize) -> u64 {
    1 << ((address >> 4) & 63)
}

/// The most constants a [`TaggedPlan`] finds a tag among by address.
///
/// A tag that is none of them, as one parsed from JSON text is, costs the bit
/// its address sets, and where another address sets that bit too, a comparison
/// with each, so past this many the tag is read by its text alone. On the
/// profile-guided build, `is_valid` over three hundred values of a union of
/// `TypedDict`s that `json.loads` parsed read 0.26% more instructions with
/// three kinds and 0.74% more with eight; compared in turn with no bit, 1.78%
/// and 4.48% more, and looked up in a hash table of the addresses, 3.26% and
/// 3.35% more.
pub(crate) const TAGGED_POOLED_MAX: usize = 8;

/// What a tag says of a tagged union's members.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Tagged {
    /// The member at this position, the one record whose constants hold it.
    Branch(usize),
    /// No record's constants hold it, so no member admits the dict.
    Nothing,
}

impl Tagged {
    fn of(position: Option<&usize>) -> Tagged {
        position.map_or(Tagged::Nothing, |position| Tagged::Branch(*position))
    }
}

impl TaggedPlan {
    /// The record whose pooled constant is the object at `address`, if one is.
    /// The pool holds each constant for as long as the validator lives, so the
    /// object there is that constant, an exact `str` or `int`, and its record is
    /// the one its value names.
    pub(crate) fn constant_at(&self, address: usize) -> Option<usize> {
        if self.pooled_bits & address_bit(address) == 0 {
            return None;
        }
        self.pooled
            .iter()
            .find(|(at, _)| *at == address)
            .map(|(_, position)| *position)
    }

    /// [`TaggedPlan::branch`] for a parsed JSON object: the record its value at
    /// the key names, the last of a repeated key's values as `json.loads` keeps
    /// it, or `None` where the plan cannot say. A string tag is the exact `str`,
    /// a number written with a point or an exponent the exact `float`, and any
    /// other that fits a machine word the exact `int` that `json.loads` builds of
    /// it, so the tables answer it as they answer that object. An object without
    /// the key is no record's, since every record requires it, and any other tag
    /// is the scan's.
    pub(crate) fn parsed_branch(
        &self,
        entries: &[(Cow<'_, str>, JsonValue<'_>)],
    ) -> Option<Tagged> {
        let Some((_, tag)) = entries.iter().rev().find(|(key, _)| **key == *self.name) else {
            return Some(Tagged::Nothing);
        };
        match tag {
            JsonValue::Str(text) => Some(Tagged::of(self.strs.get(text.as_ref()))),
            JsonValue::Int(number) => Some(Tagged::of(self.ints.get(number))),
            JsonValue::Float(number) => Some(Tagged::of(self.floats.get(&float_name(*number)))),
            _ => None,
        }
    }

    /// What `tag` says of the union's members, or `None` where it is no exact
    /// `int`, `str` or `float`, which the scan reads.
    pub(crate) fn branch(&self, tag: &Bound<'_, PyAny>) -> Option<Tagged> {
        if tag.is_exact_instance_of::<PyInt>() {
            // A big integer equals no constant the table holds, and a record
            // pinning one has no plan, so it is the scan's.
            return Some(Tagged::of(self.ints.get(&tag.extract::<i64>().ok()?)));
        }
        if tag.is_exact_instance_of::<PyString>() {
            let text = tag.cast::<PyString>().ok()?.to_str().ok()?;
            return Some(Tagged::of(self.strs.get(text)));
        }
        let number = tag.cast_exact::<PyFloat>().ok()?;
        Some(Tagged::of(self.floats.get(&float_name(number.value()))))
    }
}

/// Each tagged union's members-buffer address mapped to its [`TaggedPlan`].
pub(crate) type TaggedIndex = FxHashMap<usize, TaggedPlan>;

/// A schema decided by a value's exact builtin type and, for an `int`, a
/// `bool` or a `float`, by the number it holds: a union, meet or complement of
/// scalar kinds, refinements of `int` by order bounds whose operands are exact
/// `int`s a machine word holds, and refinements of `float` by order bounds and
/// steps whose operands a float holds. JSON Schema's `integer`, `(int |
/// Annotated[float, MultipleOf(1)]) & ~bool`, is one, and its `number` another.
///
/// Every node of one reads a value's type before anything in it, and for a
/// value of an exact builtin type none runs Python or reads past the number: a
/// complement's inner walk decides, a refinement's comparison and step are the
/// two numbers' own. So where the levels to its deepest type test are free, a
/// leaf answers as the walk does.
///
/// A reference to a tree of scalars ([`TreePlan`]) is a leaf too: a value of a
/// scalar type is its leaves' answer, and a list or a dict, which the tree reads
/// on, is the walk's to read ([`Leaf::Walk`]). The JSON values met with a
/// keyword's guard, `(~NUMBER | Annotated[int, Ge(0)] | ...) & J`, are one.
#[derive(Clone)]
pub(crate) enum Leaf {
    /// A scalar kind, by the exact type it admits every value of; `int`
    /// admits a `bool` too, which subclasses it.
    Kind(Exact),
    /// A refinement of `int` by order bounds, as the inclusive range they
    /// admit; a `bool` is read as its number, as the comparison reads it.
    Ints(i64, i64),
    /// A refinement of `float`: every test holds of the number.
    Floats(Box<[FloatTest]>),
    /// A union of refinements of `int`, as the sorted list of disjoint ranges they admit.
    /// A plan holds it alone ([`Leaf::gathered`]).
    IntSpans(Box<[(i64, i64)]>),
    /// A union of refinements of `float` by order bounds, as `IntSpans` is of `int`: the
    /// ends of each range are numbers it holds.
    FloatSpans(Box<[(f64, f64)]>),
    /// A complement.
    Not(Box<Leaf>),
    /// A meet: the top, `anything`, where it has no member.
    All(Box<[Leaf]>),
    /// A union: the bottom, `nothing`, where it has no member.
    Any(Box<[Leaf]>),
    /// A reference to a tree of scalars: its leaves over a scalar, and the walk
    /// over a container it reads on.
    Tree(Box<TreeAtom>),
    /// What a tree answers over a container it reads on: the walk's answer,
    /// which no leaf settles. A plan reads it for a list or a dict alone, and no
    /// number is read for either.
    Walk,
}

/// A reference to a tree of scalars, as a leaf reads it.
#[derive(Clone)]
pub(crate) struct TreeAtom {
    /// The tree's members that are leaves, as their union.
    scalars: Leaf,
    /// The containers the tree reads on, their [`Exact`] bits.
    containers: u8,
}

/// One constraint of a refinement of `float`, its operand read as a float.
#[derive(Clone, Copy)]
pub(crate) enum FloatTest {
    /// An order bound.
    Order(CompareOp, f64),
    /// A step, `number % step == 0`: for two floats, the remainder `fmod`
    /// leaves, which is `nan` where Python's raises, for a step of zero.
    Step(f64),
}

impl FloatTest {
    fn holds(self, number: f64) -> bool {
        match self {
            FloatTest::Order(op, operand) => ordered(number, op, operand),
            FloatTest::Step(step) => number % step == 0.0,
        }
    }
}

/// The number a value of an exact numeric type holds, which a refinement reads.
#[derive(Clone, Copy)]
pub(crate) enum Number {
    Int(i64),
    Float(f64),
    /// A value of no numeric type.
    None,
}

impl Leaf {
    /// The leaf `schema` is, its operands read out of `pool` and its references
    /// to a tree of scalars out of `trees`, or `None` where some node of it is
    /// no leaf.
    fn of(
        schema: &Schema,
        pool: &[Py<PyAny>],
        py: Python<'_>,
        trees: &[Option<TreePlan>],
    ) -> Option<Leaf> {
        let operand = |index: OperandIx| Some(pool.get(index.get())?.bind(py));
        Some(match schema {
            Schema::Anything(_) => Leaf::All(Box::default()),
            Schema::Nothing => Leaf::Any(Box::default()),
            Schema::NoneType => Leaf::Kind(Exact::None),
            Schema::Bool => Leaf::Kind(Exact::Bool),
            Schema::Int => Leaf::Kind(Exact::Int),
            Schema::Float => Leaf::Kind(Exact::Float),
            Schema::Str => Leaf::Kind(Exact::Str),
            Schema::Bytes => Leaf::Kind(Exact::Bytes),
            Schema::Refine { base, constraints } => match **base {
                Schema::Int => Leaf::ints(constraints, operand)?,
                Schema::Float => Leaf::floats(constraints, operand)?,
                Schema::Anything(_) => Leaf::Any(
                    [
                        Leaf::ints(constraints, operand)?,
                        Leaf::floats(constraints, operand)?,
                    ]
                    .into(),
                ),
                _ => return None,
            },
            Schema::Union(members) => Leaf::Any(Leaf::each(members, pool, py, trees)?),
            Schema::Intersection(members) => Leaf::All(Leaf::each(members, pool, py, trees)?),
            Schema::Complement(inner) => Leaf::Not(Box::new(Leaf::of(inner, pool, py, trees)?)),
            Schema::Ref(id) => {
                let tree = trees.get(id.get())?.as_ref()?;
                Leaf::Tree(Box::new(TreeAtom {
                    scalars: tree.scalars.clone(),
                    containers: tree.containers,
                }))
            }
            _ => return None,
        })
    }

    /// A refinement of `int` by `constraints`, or `None` where one is no order
    /// bound whose `operand` is an exact `int` a machine word holds.
    fn ints<'p>(
        constraints: &[Constraint],
        operand: impl Fn(OperandIx) -> Option<&'p Bound<'p, PyAny>>,
    ) -> Option<Leaf> {
        let word = |index: OperandIx| {
            let operand = operand(index)?;
            if !operand.is_exact_instance_of::<PyInt>() {
                return None;
            }
            operand.extract::<i64>().ok()
        };
        let (mut least, mut most) = (i64::MIN, i64::MAX);
        for constraint in constraints {
            match constraint {
                Constraint::Ge(i) => least = least.max(word(*i)?),
                Constraint::Gt(i) => least = least.max(word(*i)?.checked_add(1)?),
                Constraint::Le(i) => most = most.min(word(*i)?),
                Constraint::Lt(i) => most = most.min(word(*i)?.checked_sub(1)?),
                _ => return None,
            }
        }
        Some(Leaf::Ints(least, most))
    }

    /// A refinement of `float` by `constraints`, or `None` where one is no order
    /// bound or step whose `operand` a float holds.
    fn floats<'p>(
        constraints: &[Constraint],
        operand: impl Fn(OperandIx) -> Option<&'p Bound<'p, PyAny>>,
    ) -> Option<Leaf> {
        let tests = constraints.iter().map(|constraint| {
            let (index, test): (_, fn(f64) -> FloatTest) = match constraint {
                Constraint::Ge(i) => (i, |f| FloatTest::Order(CompareOp::Ge, f)),
                Constraint::Gt(i) => (i, |f| FloatTest::Order(CompareOp::Gt, f)),
                Constraint::Le(i) => (i, |f| FloatTest::Order(CompareOp::Le, f)),
                Constraint::Lt(i) => (i, |f| FloatTest::Order(CompareOp::Lt, f)),
                Constraint::MultipleOf(i) => (i, FloatTest::Step),
                _ => return None,
            };
            Some(test(float_operand(operand(*index)?)?))
        });
        Some(Leaf::Floats(tests.collect::<Option<_>>()?))
    }

    /// Each of `members` as a leaf, or `None` where one is none.
    fn each(
        members: &[Schema],
        pool: &[Py<PyAny>],
        py: Python<'_>,
        trees: &[Option<TreePlan>],
    ) -> Option<Box<[Leaf]>> {
        members
            .iter()
            .map(|m| Leaf::of(m, pool, py, trees))
            .collect()
    }

    /// The levels the walk opens from this node's own to its deepest type
    /// test: a refinement asks its base a level below itself, and a union asks
    /// a scalar branch where the branch's level is free.
    fn levels(&self) -> usize {
        match self {
            Leaf::Kind(_) => 1,
            Leaf::Ints(..) | Leaf::Floats(_) | Leaf::IntSpans(_) | Leaf::FloatSpans(_) => 2,
            Leaf::Not(inner) => 1 + inner.levels(),
            Leaf::All(parts) | Leaf::Any(parts) => {
                1 + parts.iter().map(Leaf::levels).max().unwrap_or_default()
            }
            // The reference's own level, and the tree's union below it.
            Leaf::Tree(atom) => 1 + atom.scalars.levels(),
            Leaf::Walk => 0,
        }
    }

    /// Whether a reference to a tree is part of this leaf: a walk of it enters a
    /// definition, which the trail bounds and an armed memo keeps.
    fn reaches_a_tree(&self) -> bool {
        match self {
            Leaf::Tree(_) => true,
            Leaf::Not(inner) => inner.reaches_a_tree(),
            Leaf::All(parts) | Leaf::Any(parts) => parts.iter().any(Leaf::reaches_a_tree),
            Leaf::Kind(_)
            | Leaf::Ints(..)
            | Leaf::Floats(_)
            | Leaf::IntSpans(_)
            | Leaf::FloatSpans(_)
            | Leaf::Walk => false,
        }
    }

    /// This leaf over the values of the exact type `exact` alone: each kind
    /// folded to the top or the bottom, which a meet and a union absorb, so
    /// what is left is the test of the number, or a constant where that type
    /// decides it.
    fn specialized(&self, exact: Exact) -> Leaf {
        let constant = |admitted: bool| {
            if admitted {
                Leaf::All(Box::default())
            } else {
                Leaf::Any(Box::default())
            }
        };
        match self {
            Leaf::Kind(kind) => constant(kind.admits(exact)),
            Leaf::Ints(least, most) if Exact::Int.admits(exact) => Leaf::Ints(*least, *most),
            Leaf::Floats(tests) if exact == Exact::Float => Leaf::Floats(tests.clone()),
            Leaf::Ints(..) | Leaf::Floats(_) | Leaf::IntSpans(_) | Leaf::FloatSpans(_) => {
                constant(false)
            }
            Leaf::Not(inner) => match inner.specialized(exact) {
                inner if inner.constant().is_some() => constant(inner.constant() == Some(false)),
                inner => Leaf::Not(Box::new(inner)),
            },
            Leaf::All(parts) => Leaf::joined(parts, exact, false),
            Leaf::Any(parts) => Leaf::joined(parts, exact, true),
            Leaf::Tree(atom) if atom.containers & exact as u8 != 0 => Leaf::Walk,
            Leaf::Tree(atom) => atom.scalars.specialized(exact),
            Leaf::Walk => Leaf::Walk,
        }
    }

    /// The parts of a meet (`deciding` false) or a union (`deciding` true)
    /// specialized and joined: a part that answers `deciding` decides the
    /// whole, one that answers the other is dropped, and one part left is the
    /// whole.
    fn joined(parts: &[Leaf], exact: Exact, deciding: bool) -> Leaf {
        let mut left = Vec::new();
        for part in parts {
            let part = part.specialized(exact);
            match part.constant() {
                Some(answer) if answer == deciding => return part,
                Some(_) => {}
                None => left.push(part),
            }
        }
        if deciding {
            left = Leaf::gathered(left);
        }
        match (left.len(), deciding) {
            (1, _) => left.pop().unwrap_or_else(|| Leaf::Any(Box::default())),
            (_, false) => Leaf::All(left.into()),
            (_, true) => Leaf::Any(left.into()),
        }
    }

    /// The parts of a union over one exact type, with its ranges of numbers one sorted list
    /// of disjoint ranges [LN26, §6.1]. A number is looked up among them by halves, where a
    /// range at a time asks each.
    fn gathered(parts: Vec<Leaf>) -> Vec<Leaf> {
        let ranges = |part: &Leaf| matches!(part, Leaf::Ints(..)) || Interval::of(part).is_some();
        if parts.iter().filter(|part| ranges(part)).count() < 2 {
            return parts;
        }
        let (mut ints, mut floats, mut left) = (Vec::new(), Vec::new(), Vec::new());
        for part in parts {
            match (&part, Interval::of(&part)) {
                (Leaf::Ints(least, most), _) => ints.push((*least, *most)),
                (_, Some(range)) => floats.extend(range.closed()),
                _ => left.push(part),
            }
        }
        // Two ranges of integers with none between them are one.
        let ints = spans(ints, |end, next| next <= end.saturating_add(1));
        let floats = spans(floats, |end, next| next <= end);
        match ints[..] {
            [] => {}
            [(least, most)] => left.push(Leaf::Ints(least, most)),
            _ => left.push(Leaf::IntSpans(ints.into())),
        }
        match floats[..] {
            [] => {}
            [(least, most)] => left.push(Leaf::Floats(
                [
                    FloatTest::Order(CompareOp::Ge, least),
                    FloatTest::Order(CompareOp::Le, most),
                ]
                .into(),
            )),
            _ => left.push(Leaf::FloatSpans(floats.into())),
        }
        left
    }

    /// What this answers whatever the number: a meet of no part admits, and a
    /// union of none refuses.
    fn constant(&self) -> Option<bool> {
        match self {
            Leaf::All(parts) if parts.is_empty() => Some(true),
            Leaf::Any(parts) if parts.is_empty() => Some(false),
            _ => None,
        }
    }

    /// What this answers for a value of the exact type `exact` holding
    /// `number`.
    fn holds(&self, exact: Exact, number: Number) -> bool {
        match self {
            Leaf::Kind(kind) => kind.admits(exact),
            Leaf::Ints(least, most) => {
                matches!(number, Number::Int(number) if *least <= number && number <= *most)
            }
            Leaf::Floats(tests) => {
                matches!(number, Number::Float(number) if tests.iter().all(|test| test.holds(number)))
            }
            Leaf::IntSpans(spans) => {
                matches!(number, Number::Int(number) if lies_in(spans, number))
            }
            Leaf::FloatSpans(spans) => {
                matches!(number, Number::Float(number) if lies_in(spans, number))
            }
            Leaf::Not(inner) => !inner.holds(exact, number),
            Leaf::All(parts) => parts.iter().all(|part| part.holds(exact, number)),
            Leaf::Any(parts) => parts.iter().any(|part| part.holds(exact, number)),
            // Specialized away for every scalar type, and a container's number
            // is never read ([`Leaf::Walk`]).
            Leaf::Tree(_) | Leaf::Walk => false,
        }
    }
}

/// `ranges` as a sorted list of ranges no two of which `touch`, the ones holding no number
/// dropped. No end is `nan`.
fn spans<T: Copy + PartialOrd>(
    mut ranges: Vec<(T, T)>,
    touch: impl Fn(T, T) -> bool,
) -> Vec<(T, T)> {
    ranges.retain(|(least, most)| least <= most);
    ranges.sort_unstable_by(|left, right| {
        let order = left.0.partial_cmp(&right.0);
        order.unwrap_or(std::cmp::Ordering::Equal)
    });
    ranges.dedup_by(|next, held| {
        let one = touch(held.1, next.0);
        if one && held.1.partial_cmp(&next.1) == Some(std::cmp::Ordering::Less) {
            held.1 = next.1;
        }
        one
    });
    ranges
}

/// Whether `number` lies in one of `spans`, sorted and disjoint: in the last that starts at
/// or below it, or in none. A `nan` starts past none and lies in none.
fn lies_in<T: Copy + PartialOrd>(spans: &[(T, T)], number: T) -> bool {
    let past = spans.partition_point(|(least, _)| *least <= number);
    past.checked_sub(1)
        .and_then(|at| spans.get(at))
        .is_some_and(|(_, most)| number <= *most)
}

/// A [`Leaf`] with what it answers for each exact type it decides without the
/// number, read once a validator, and the levels the walk opens to its deepest
/// type test.
pub(crate) struct LeafPlan {
    /// The leaf over the values of each exact type ([`Leaf::specialized`]).
    specialized: [Leaf; 8],
    /// What the leaf answers for every value of each exact type, where it
    /// answers without the number.
    decided: [Option<bool>; 8],
    /// The levels below the level the leaf is asked at, its own included,
    /// that the walk opens to reach its deepest type test.
    pub(crate) levels: usize,
    /// The leaf over `float`s as the interval it admits, where it is order
    /// bounds alone ([`Interval::of`]).
    floats: Option<Interval>,
    /// Whether the leaf holds a reference to a tree of scalars, whose walk
    /// pushes a pair on the trail and is kept where a memo is armed: a reader
    /// reads it where neither can bear on the answer.
    pub(crate) trees: bool,
}

impl LeafPlan {
    fn new(leaf: &Leaf) -> LeafPlan {
        let specialized = Exact::ALL.map(|exact| leaf.specialized(exact));
        let floats = specialized.get(Exact::Float.place()).and_then(Interval::of);
        LeafPlan {
            floats,
            decided: specialized.each_ref().map(Leaf::constant),
            specialized,
            levels: leaf.levels(),
            trees: leaf.reaches_a_tree(),
        }
    }

    /// The plan of `schema`, where it is a leaf.
    fn of(
        schema: &Schema,
        pool: &[Py<PyAny>],
        py: Python<'_>,
        trees: &[Option<TreePlan>],
    ) -> Option<LeafPlan> {
        Leaf::of(schema, pool, py, trees)
            .as_ref()
            .map(LeafPlan::new)
    }

    /// What the leaf answers for every value of the exact type `exact`, or
    /// `None` where the answer is the number's ([`LeafPlan::holds`]).
    #[inline]
    pub(crate) fn decided(&self, exact: Exact) -> Option<bool> {
        self.decided.get(exact.place()).copied().flatten()
    }

    /// The interval a `float` is admitted in, where the leaf over `float`s is
    /// order bounds alone.
    #[inline]
    pub(crate) fn floats(&self) -> Option<Interval> {
        self.floats
    }

    /// What the leaf answers for a value of the exact type `exact` holding
    /// `number`.
    pub(crate) fn holds(&self, exact: Exact, number: Number) -> bool {
        self.specialized
            .get(exact.place())
            .is_some_and(|leaf| leaf.holds(exact, number))
    }
}

/// A definition whose body is a union of which every member is a leaf
/// ([`LeafPlan`]) refusing every list and dict, a list of the definition, or a
/// mapping of `str` keys to it, and one member at least a container: a tree of
/// scalars. The values `json.loads` returns are one, `recursive(lambda j: None
/// | bool | int | str | list[j] | dict[str, j] | Annotated[float,
/// Ge(-inf)])`, and `recursive(lambda t: int | list[t])` is another.
///
/// Every member reads a value's type before anything in it, and only the two
/// containers read further, each of them the definition again for every value
/// it holds. So a value of an exact builtin type is the leaves' answer, and a
/// list or a dict the same question asked of what it holds (`tree_member` in
/// `check/walk/tree.rs`).
/// A leaf over `float`s that is order bounds alone, as the interval they
/// admit: each end a bound or an infinity, closed or open.
///
/// The bounds are tested one by one at every number otherwise, through the
/// leaf's tree; as an interval they are two comparisons. A `nan` is in no
/// interval, as it holds no order bound, and an infinity lies where its bounds
/// put it, so the interval admits exactly the numbers the bounds do. A leaf
/// with no bound, or with a step, a complement or a union in it, is no
/// interval and is read by its tree.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Interval {
    least: f64,
    least_open: bool,
    most: f64,
    most_open: bool,
}

impl Interval {
    /// The interval of every number but `nan`.
    const NUMBERS: Interval = Interval {
        least: f64::NEG_INFINITY,
        least_open: false,
        most: f64::INFINITY,
        most_open: false,
    };

    /// The interval `leaf` admits, or `None` where it is not order bounds alone.
    fn of(leaf: &Leaf) -> Option<Interval> {
        match leaf {
            Leaf::Floats(tests) if !tests.is_empty() => tests
                .iter()
                .try_fold(Interval::NUMBERS, |range, test| range.bounded(*test)),
            Leaf::All(parts) if !parts.is_empty() => {
                parts.iter().try_fold(Interval::NUMBERS, |range, part| {
                    Some(range.meet(Interval::of(part)?))
                })
            }
            _ => None,
        }
    }

    /// The least and the greatest number the interval admits, or `None` where it admits none:
    /// an open end is the float beside it, and an infinity has none past it.
    fn closed(self) -> Option<(f64, f64)> {
        if self.least_open && self.least == f64::INFINITY
            || self.most_open && self.most == f64::NEG_INFINITY
        {
            return None;
        }
        let end =
            |open: bool, end: f64, beside: fn(f64) -> f64| if open { beside(end) } else { end };
        Some((
            end(self.least_open, self.least, f64::next_up),
            end(self.most_open, self.most, f64::next_down),
        ))
    }

    /// This interval narrowed by one test, or `None` where it is no order bound.
    fn bounded(self, test: FloatTest) -> Option<Interval> {
        let FloatTest::Order(op, operand) = test else {
            return None;
        };
        if operand.is_nan() {
            return None;
        }
        let end = |open| Interval {
            least: operand,
            least_open: open,
            ..Interval::NUMBERS
        };
        let top = |open| Interval {
            most: operand,
            most_open: open,
            ..Interval::NUMBERS
        };
        Some(self.meet(match op {
            CompareOp::Ge => end(false),
            CompareOp::Gt => end(true),
            CompareOp::Le => top(false),
            CompareOp::Lt => top(true),
            _ => return None,
        }))
    }

    /// The numbers both intervals admit. No end is `nan`, and two ends at one
    /// number, `-0.0` and `0.0` among them, are one end, open where either is.
    fn meet(self, other: Interval) -> Interval {
        use std::cmp::Ordering::{Equal, Greater, Less};
        let (least, least_open) = match other.least.partial_cmp(&self.least) {
            Some(Greater) => (other.least, other.least_open),
            Some(Equal) => (self.least, self.least_open || other.least_open),
            _ => (self.least, self.least_open),
        };
        let (most, most_open) = match other.most.partial_cmp(&self.most) {
            Some(Less) => (other.most, other.most_open),
            Some(Equal) => (self.most, self.most_open || other.most_open),
            _ => (self.most, self.most_open),
        };
        Interval {
            least,
            least_open,
            most,
            most_open,
        }
    }

    /// Whether `number` lies in the interval.
    #[inline]
    pub(crate) fn holds(self, number: f64) -> bool {
        (if self.least_open {
            number > self.least
        } else {
            number >= self.least
        }) && (if self.most_open {
            number < self.most
        } else {
            number <= self.most
        })
    }
}

pub(crate) struct TreePlan {
    /// The members that are leaves, as their union.
    pub(crate) leaf: LeafPlan,
    /// That union as a leaf, which a leaf referring to the tree reads.
    scalars: Leaf,
    /// The containers among the members, their [`Exact`] bits.
    containers: u8,
}

impl TreePlan {
    /// The plan for the definition at `def` whose body is `body`, or `None`
    /// where it is no tree of scalars.
    fn of(def: usize, body: &Schema, pool: &[Py<PyAny>], py: Python<'_>) -> Option<TreePlan> {
        let Schema::Union(members) = body else {
            return None;
        };
        let itself =
            |schema: Option<&Schema>| matches!(schema, Some(Schema::Ref(id)) if id.get() == def);
        let mut containers = 0;
        let mut leaves = Vec::new();
        for member in members.iter() {
            match member {
                Schema::Seq {
                    container: SeqKind::List,
                    shape,
                } if shape.prefix.is_empty() && itself(shape.tail.as_deref()) => {
                    containers |= Exact::List as u8;
                }
                Schema::KeyedMap { fields, defaults }
                    if fields.is_empty()
                        && matches!(&defaults[..], [clause]
                            if matches!(clause.key, Schema::Str) && itself(Some(&clause.value))) =>
                {
                    containers |= Exact::Dict as u8;
                }
                // A tree's member refers to no other tree: one that did would
                // read a container on, which the tree reads itself.
                _ => leaves.push(Leaf::of(member, pool, py, &[])?),
            }
        }
        let scalars = Leaf::Any(leaves.into());
        let leaf = LeafPlan::new(&scalars);
        let containers_alone = [Exact::List, Exact::Dict]
            .into_iter()
            .all(|container| leaf.decided(container) == Some(false));
        (containers != 0 && containers_alone).then_some(TreePlan {
            leaf,
            scalars,
            containers,
        })
    }

    /// Whether a member reads a value of the container type `container` on.
    #[inline]
    pub(crate) fn reads(&self, container: Exact) -> bool {
        self.containers & container as u8 != 0
    }
}

/// Each `Regex(...)` constraint's pattern-buffer address mapped to its compiled,
/// anchored regex, built once per validator so a string-pattern refinement
/// matches natively without recompiling on every call.
///
/// Keyed by address rather than by the pattern text, as the record and union
/// plans are keyed: the buffer is stable for the life of the (immutable) schema
/// and the index is rebuilt per validator from its own schema, so an entry
/// always refers to the same live constraint. The text is a key that must be
/// hashed in full for every value a pattern refinement checks; the address is
/// one integer. Two occurrences of the same text share one compiled program,
/// and so do two validators holding it ([`program`]).
pub(crate) type RegexIndex = FxHashMap<usize, Arc<Regex>>;

/// The programs a live validator holds, by their text, held weakly
/// ([`program`]).
static PROGRAMS: LazyLock<Mutex<Programs>> = LazyLock::new(Mutex::default);

/// The table [`PROGRAMS`] guards: a program for each text some validator holds,
/// and the length at which the entries of programs gone are dropped.
#[derive(Default)]
struct Programs {
    by_text: FxHashMap<Box<str>, Weak<Regex>>,
    prune_at: usize,
}

impl Programs {
    /// Hold `compiled` as the program of `pattern`, first dropping the entries
    /// of programs gone where the table has reached the length it last doubled
    /// to: the entries left then set the next length, twice theirs.
    fn hold(&mut self, pattern: &str, compiled: &Arc<Regex>) {
        if self.by_text.len() >= self.prune_at {
            self.by_text.retain(|_, held| held.strong_count() > 0);
            self.prune_at = 2 * self.by_text.len().max(1);
        }
        self.by_text
            .insert(pattern.into(), Arc::downgrade(compiled));
    }
}

/// The program of `pattern`, shared with every validator that holds it while
/// one does, or compiled ([`compile_pattern`]) where none does.
///
/// A validator built from another -- a meet, a union, a complement, the same
/// annotation built again -- holds the other's patterns, and compiled for it
/// each would keep a program of its own: twenty over `^\w{1,200}$` kept 240
/// MB, and a few hundred passed the memory there was, where a failed
/// allocation aborts the interpreter. Held weakly, a program lives as long as
/// a validator holds it and no longer, so validators holding one text hold one
/// program, and a text no validator holds any more is compiled again. The
/// table keeps no program alive, and drops the entries of programs gone each
/// time it has doubled, so its upkeep is constant a program.
///
/// Compiled outside the lock: a counted Unicode class takes hundreds of
/// milliseconds, and two threads compiling one text at once each hold a
/// correct program. A poisoned lock shares nothing and compiles.
pub(crate) fn program(pattern: &str) -> Result<Arc<Regex>, regex::Error> {
    let held = PROGRAMS
        .lock()
        .ok()
        .and_then(|programs| programs.by_text.get(pattern).and_then(Weak::upgrade));
    if let Some(held) = held {
        return Ok(held);
    }
    let compiled = Arc::new(compile_pattern(pattern)?);
    if let Ok(mut programs) = PROGRAMS.lock() {
        programs.hold(pattern, &compiled);
    }
    Ok(compiled)
}

/// A validator's patterns, each text compiled once, within [`PATTERNS_HELD`]
/// together.
///
/// A validator keeps the program of every pattern it holds for as long as it
/// lives, so the bound on what one pattern may keep is a bound on one of them
/// only: a hundred patterns of 16 MiB each held a gigabyte, and the allocation
/// past the memory there is aborts the interpreter rather than raising. Read
/// together, the memory each compiled pattern keeps is charged to one
/// allowance, and the pattern that would pass it is refused where the schema is
/// built, with the patterns compiled before it. A text met twice is one
/// program, charged once. A program another validator holds is shared
/// ([`program`]) and charged all the same, so what a schema is refused for does
/// not depend on what else is alive.
///
/// What it returns is the table the walk's index takes, so a validator's
/// patterns compile once, when it is built.
///
/// The patterns are the texts the schema holds, as [`Schema::measure`] reads
/// them off the root and then each definition, which it does in the walk that
/// accepts the validator, so no walk is taken for them alone.
pub(crate) fn compile_patterns(patterns: &[&str]) -> Result<RegexIndex, String> {
    compile_patterns_within(PATTERNS_HELD, patterns)
}

/// [`compile_patterns`] within `allowance` bytes, the figure a test can make
/// small enough to reach with patterns that compile in a millisecond.
pub(crate) fn compile_patterns_within(
    allowance: usize,
    patterns: &[&str],
) -> Result<RegexIndex, String> {
    let mut compiled = RegexIndex::default();
    let mut by_text: FxHashMap<&str, Arc<Regex>> = FxHashMap::default();
    let mut left = allowance;
    for &pattern in patterns {
        let regex = if let Some(regex) = by_text.get(pattern) {
            regex.clone()
        } else {
            let regex = program(pattern)
                .map_err(|err| format!("invalid regular expression {pattern:?}: {err}"))?;
            left = left.checked_sub(regex.memory_usage()).ok_or_else(|| {
                format!(
                    "the patterns of one schema compile to at most {} MiB together, \
                     and {pattern:?} takes them past it: a validator keeps every \
                     pattern's program while it lives",
                    allowance >> 20
                )
            })?;
            by_text.insert(pattern, Arc::clone(&regex));
            regex
        };
        compiled.insert(pattern.as_ptr() as usize, regex);
    }
    Ok(compiled)
}

thread_local! {
    /// The patterns a walk met outside any index, each under its text with its program
    /// ([`program`]), a refusal among them, for the query that walked it.
    static UNINDEXED: RefCell<FxHashMap<Box<str>, Option<Arc<Regex>>>> = RefCell::default();
}

/// Whether `text` is in the language of `pattern`, a pattern no index holds.
///
/// Only the relation oracle walks a schema no validator built an index for,
/// and it walks every constant of a table through one supertype: compiled per
/// value, a table against the alternation of its own words compiles the
/// pattern once a constant, quadratic in the table. So a pattern is read once
/// a query, under its text -- a schema the query builds holds a copy of the
/// text at an address of its own, which no address key would find again -- and
/// [`forget_unindexed`] drops what the query read when its oracle goes. It is
/// read through [`program`], so a text a validator holds, as those a query is
/// asked of do, is compiled by none of the queries over it.
///
/// Out of line and cold: a validator's own walk never reaches it, and inlined
/// into the pattern check every refined value reads, the table and the
/// thread-local around it lay out the walk's hot path anew.
#[cold]
#[inline(never)]
pub(crate) fn matches_unindexed(pattern: &str, text: &str) -> bool {
    UNINDEXED.with_borrow_mut(|compiled| {
        if let Some(regex) = compiled.get(pattern) {
            return regex.as_ref().is_some_and(|regex| regex.is_match(text));
        }
        let regex = program(pattern).ok();
        let matched = regex.as_ref().is_some_and(|regex| regex.is_match(text));
        compiled.insert(pattern.into(), regex);
        matched
    })
}

/// Drop the programs [`matches_unindexed`] holds for this thread: the query
/// that walked them is over, and nothing outside one misses an index.
pub(crate) fn forget_unindexed() {
    UNINDEXED.take();
}

/// How many patterns [`matches_unindexed`] holds on this thread.
#[cfg(test)]
pub(crate) fn unindexed_held() -> usize {
    UNINDEXED.with_borrow(FxHashMap::len)
}

/// The memory a validator's patterns may keep together: 256 MiB, eight programs
/// at [`PATTERN_SIZE_LIMIT`](super::pattern::PATTERN_SIZE_LIMIT) ([`compile_patterns`]).
///
/// A validator keeps every pattern's program while it lives, and the `regex`
/// crate bounds one program, leaving a collection to its caller; pydantic-core
/// keeps each pattern under the crate's bound and none together. Unbounded,
/// a hundred and twenty `\w{1,255}`, 14.3 MB a program, held 1.7 GB, and the
/// allocation past the memory aborted the interpreter. Held to the one
/// program's bound, a record of sixteen string fields each `^[\w.-]{1,n}$`,
/// 2.2 to 3 MB a program, was refused at its twelfth field, a schema every
/// release built. At this figure that record keeps 43 MB and builds, and the
/// `\w{1,255}` union is refused at its nineteenth pattern, built and walked
/// within an address space of 1 GiB.
pub(crate) const PATTERNS_HELD: usize = 256 << 20;

/// The bytes of the texts a validator keeps to refuse by ([`RefusalTexts`]), together: 1 MiB.
///
/// A text repeats what the schema holds, a pattern whole among it, and a union inside another
/// is named in both, so the texts together may be longer than the schema. Past the figure a
/// text is written at each refusal, as one the caller's code names is.
pub(crate) const REFUSAL_TEXTS_HELD: usize = 1 << 20;

/// The text each union and each pattern that refused a value is named by, keyed by the address
/// of the union's members, as [`ValidatorIndex::unions`] is, or of the pattern's text, as
/// [`ValidatorIndex::regexes`] is.
///
/// Filled as the validator refuses, since most schemas refuse little and a text no one reads
/// costs its build. The lock is held for a lookup and a copy, and nothing of the caller's runs
/// under it: the text is written before it is taken.
#[derive(Default)]
pub(crate) struct RefusalTexts(Mutex<KeptTexts>);

#[derive(Default)]
struct KeptTexts {
    texts: FxHashMap<usize, Box<str>>,
    /// The bytes of the texts together.
    held: usize,
}

impl RefusalTexts {
    /// The text the union or the pattern whose buffer is at `node` is named by, where one is
    /// kept.
    pub(crate) fn held(&self, node: usize, py: Python<'_>) -> Option<String> {
        let kept = self.0.lock_py_attached(py).ok()?;
        kept.texts.get(&node).map(|text| String::from(&**text))
    }

    /// Keep `text` for the buffer at `node`, unless the texts together would pass
    /// [`REFUSAL_TEXTS_HELD`]. Two threads may write one text at once, and the first is kept.
    pub(crate) fn keep(&self, node: usize, text: &str, py: Python<'_>) {
        let Ok(mut kept) = self.0.lock_py_attached(py) else {
            return;
        };
        let KeptTexts { texts, held } = &mut *kept;
        let together = *held + text.len();
        if together <= REFUSAL_TEXTS_HELD
            && let Entry::Vacant(free) = texts.entry(node)
        {
            free.insert(Box::from(text));
            *held = together;
        }
    }
}

/// The per-validator precompute: record-field lookups, literal-union decision
/// tables, and compiled string patterns, all built once from the finished schema
/// and reused across calls.
#[derive(Default)]
pub(crate) struct ValidatorIndex {
    /// Per-record declared-field lookups, keyed by the address of each record's
    /// `fields` buffer. The keyed-map fast path reads it instead of rebuilding
    /// the name map on every call; a node absent from it falls back to building
    /// the map.
    pub(crate) records: RecordIndex,
    /// Per-attribute-schema interned names. The attribute walk hands these to
    /// `getattr` instead of building a fresh `PyString` per attribute per value.
    pub(crate) attrs: AttrsIndex,
    /// Per-union value sets for unions whose members are all literals, keyed by
    /// the address of the union's members buffer. It answers only for an exact
    /// int or str value: the deciding walk takes its answer either way instead
    /// of scanning every branch, and the explaining walk takes only its yes, for
    /// the elements of a list of the union, and walks every other element. Any
    /// other case (a non-literal union, a value of another type, a JSON value)
    /// falls back to the linear scan.
    pub(crate) unions: UnionIndex,
    /// Per-union dispatch for unions of records pinned by one key to constants
    /// no two share ([`TaggedPlan`]), keyed as `unions` is. The deciding walk
    /// reads it and the explaining walk scans, so a report is the scan's.
    pub(crate) tagged: TaggedIndex,
    /// Whether a union that begins with no literal holds a table: a plan of
    /// [`Self::tagged`], or one of [`Self::unions`] for patterns that list their
    /// words. A union's scan asks it once for both, so a union of scalars in a
    /// validator with neither pays one test, where a test of its first member for
    /// each kind that may begin a table reads five instructions more a union.
    pub(crate) tables_past_literals: bool,
    /// The leaves the walk reads by themselves, or none where it meets none: one word, which
    /// a meet, a complement and a refinement of a number each ask.
    pub(crate) leaves: Option<Box<LeafIndex>>,
    /// Compiled string patterns, keyed by the address of the pattern's own
    /// text in the schema; the refinement walk reads it for a `Regex(...)`
    /// constraint instead of recompiling.
    pub(crate) regexes: RegexIndex,
    /// What each union and each pattern that refused a value is named by ([`RefusalTexts`]).
    pub(crate) texts: RefusalTexts,
    /// Which definitions a walk may remember at a value, and which nodes arm
    /// the memo ([`MemoPlan`]). Empty for a schema with no definitions.
    pub(crate) memo: MemoPlan,
    /// What each order bound's operand is as a float, at its place in the pool,
    /// where one holds it exactly ([`float_operand`]). A slot past the table
    /// holds none, and a schema with no order bound has no table, so no answer
    /// depends on it: the rich comparison reads what it does not hold.
    float_operands: Vec<Option<f64>>,
    /// What each order bound's operand is to a value compared with it, at its
    /// place in the pool ([`BoundOperand`]). Beside [`Self::float_operands`] rather
    /// than one table of both, so the float reading reads the floats' table
    /// alone; the measurement is at `compared` in `walk/scalar.rs`.
    operands: Vec<BoundOperand>,
    /// The readings of leaves and of trees of scalars ([`Readings`]), none
    /// where the validator holds neither, so the reference's arm asks one word
    /// of a validator with no tree. One word, which the table's alignment
    /// leaves free: a field of two moves every frame that holds a validator.
    /// Not built on `PyPy`, whose walk asks its own stack probe at every level
    /// a reading would pass.
    readings: Option<Box<Readings>>,
}

/// The plan of each leaf the walk meets by itself: the whole schema, a record's field, an
/// attribute, a branch, a member. Nothing below one holds another, and a container's
/// elements are read by the container's own reader ([`Readings::leaves`]).
#[derive(Default)]
pub(crate) struct LeafIndex {
    /// A refinement's, a meet's and a complement's, keyed by the node's address: two
    /// refinements of two kinds may share their constraints, and a meet and a union their
    /// members.
    nodes: FxHashMap<usize, LeafPlan>,
    /// A union's that begins with a refinement or a meet, which the union's tables are asked
    /// for, keyed by its members' address, as [`ValidatorIndex::unions`] is.
    unions: FxHashMap<usize, LeafPlan>,
}

/// The leaves the validator reads by a value's type, the lists of a tagged
/// union it reads by the tag, and its trees of scalars.
#[derive(Default)]
struct Readings {
    /// Each definition's [`TreePlan`] at its place in the definitions table,
    /// and empty where no definition is a tree.
    trees: Vec<Option<TreePlan>>,
    /// The [`ListPlan`] of each list's element that is a union, a meet or a
    /// complement of leaves, or a union of records one key tags, and of each
    /// value a mapping of `str` keys holds that is one of leaves, keyed by its
    /// address.
    leaves: FxHashMap<usize, ListPlan>,
    /// The place of the clause that takes every key the others name none of
    /// ([`rest_of`]), keyed by the address of the map's clauses.
    rests: FxHashMap<usize, usize>,
}

/// How a list's element is read, held by the element's address.
pub(crate) enum ListPlan {
    /// A union, a meet or a complement of leaves, boxed: a plan is eight
    /// leaves and their answers, which the mark beside it does not need.
    Leaf(Box<LeafPlan>),
    /// A union of records one key tags, read off the tag by the
    /// [`TaggedPlan`] the index holds for the union.
    ///
    /// Held beside the leaves, so a list of a union that is neither asks the
    /// one lookup it asked: a test of the union's first member in the readers
    /// of a list of a union cost each such list one to three instructions on
    /// the build without a profile, a list of `int | list[T]` 0.2% of its
    /// walk. The explaining walk declines it, after the lookup: a list of a
    /// tagged union explained reads 0.14% more there, and 0.05% more on the
    /// profiled wheel.
    Tagged,
}

impl ValidatorIndex {
    /// Whether the index holds a reading, of a tree of scalars, a leaf or a
    /// list of a tagged union: one word, which the reference's arm asks before
    /// it asks for a tree. A validator holding leaves and no tree pays a call
    /// that declines at each reference, where asking for the trees themselves
    /// would be a load more in that arm, which every walk of a nested list
    /// reads three instructions a level dearer on the profiled wheel.
    #[inline]
    pub(crate) fn has_readings(&self) -> bool {
        self.readings.is_some()
    }

    /// The plan of the definition `def`, where it is read as a tree of scalars.
    #[inline]
    pub(crate) fn tree(&self, def: DefIx) -> Option<&TreePlan> {
        self.readings.as_ref()?.trees.get(def.get())?.as_ref()
    }

    /// The plan of a list's `element`, where it is a union, a meet or a
    /// complement of leaves.
    #[inline]
    pub(crate) fn leaf(&self, element: &Schema) -> Option<&LeafPlan> {
        match self.list_plan(element)? {
            ListPlan::Leaf(plan) => Some(plan),
            ListPlan::Tagged => None,
        }
    }

    /// The plan of the refinement, meet or complement `schema`, where it is a leaf the walk
    /// reads by itself.
    #[inline]
    pub(crate) fn leaf_node(&self, schema: &Schema) -> Option<&LeafPlan> {
        let nodes = &self.leaves.as_ref()?.nodes;
        nodes.get(&(std::ptr::from_ref(schema) as usize))
    }

    /// The plan of the union of `members`, where it is a leaf the walk reads by itself.
    #[inline]
    pub(crate) fn leaf_union(&self, members: &[Schema]) -> Option<&LeafPlan> {
        let unions = &self.leaves.as_ref()?.unions;
        unions.get(&(members.as_ptr() as usize))
    }

    /// How a list's `element` is read, where it is a union, a meet or a
    /// complement of leaves, or a union of records one key tags.
    #[inline]
    pub(crate) fn list_plan(&self, element: &Schema) -> Option<&ListPlan> {
        self.readings
            .as_ref()?
            .leaves
            .get(&(std::ptr::from_ref(element) as usize))
    }

    /// The place among `defaults` of the clause that takes every key the others
    /// name none of, where the map has one and its other keys are not one scalar
    /// kind.
    #[inline]
    pub(crate) fn rest_clause(&self, defaults: &[MapClause]) -> Option<usize> {
        self.readings
            .as_ref()?
            .rests
            .get(&(defaults.as_ptr() as usize))
            .copied()
    }

    /// Drop every reading of leaves and trees, so the walk reads each node
    /// generally: what the tests hold the readings to.
    #[cfg(all(test, feature = "interpreter-tests"))]
    pub(crate) fn forget_readings(&mut self) {
        self.readings = None;
        self.leaves = None;
    }

    /// Drop every tagged union's plan, so the walk reads each such union by
    /// its scan: what the tests hold the tag's reading to.
    #[cfg(all(test, feature = "interpreter-tests"))]
    pub(crate) fn forget_tags(&mut self) {
        self.tagged.clear();
    }

    /// Drop every union of literals' table, so the walk reads each such union
    /// by its scan: what the tests hold the table's readings to.
    #[cfg(all(test, feature = "interpreter-tests"))]
    pub(crate) fn forget_literal_tables(&mut self) {
        self.unions.clear();
    }

    /// The float the order bound's operand at `slot` is exactly, where the index
    /// holds one.
    #[inline]
    pub(crate) fn float_operand(&self, slot: usize) -> Option<f64> {
        self.float_operands.get(slot).copied().flatten()
    }

    /// What the order bound's operand at `slot` is, and `None` past the table, as
    /// every slot of the empty index a transient probe walks with is, where the
    /// caller asks the operand.
    #[inline]
    pub(crate) fn operand(&self, slot: usize) -> Option<BoundOperand> {
        self.operands.get(slot).copied()
    }

    /// Hold what the operand of the order bound `constraint` is, read out of the
    /// pool: the float it is exactly, and its [`BoundOperand`]. Any other constraint
    /// holds none.
    fn hold_operand(&mut self, constraint: &Constraint, pool: &[Py<PyAny>], py: Python<'_>) {
        let (Constraint::Ge(index)
        | Constraint::Gt(index)
        | Constraint::Le(index)
        | Constraint::Lt(index)) = constraint
        else {
            return;
        };
        let slot = index.get();
        let Some(operand) = pool.get(slot).map(|operand| operand.bind(py)) else {
            return;
        };
        let float = float_operand(operand);
        let held_as = if kind_beneath(operand).is_some() {
            BoundOperand::Derived
        } else if float.is_none() && is_the_decimal_class(&operand.get_type()).unwrap_or(false) {
            BoundOperand::Decimal
        } else {
            BoundOperand::Plain
        };
        if self.float_operands.len() <= slot {
            self.float_operands.resize(slot + 1, None);
            self.operands.resize(slot + 1, BoundOperand::Derived);
        }
        if let Some(held) = self.float_operands.get_mut(slot) {
            *held = float;
        }
        if let Some(held) = self.operands.get_mut(slot) {
            *held = held_as;
        }
    }

    /// Every Python object this index owns, for the validator's `__traverse__`.
    ///
    /// The interned attribute names and the interned record keys: the other
    /// plans hold Rust values -- integer and string sets, compiled patterns --
    /// copied out of the pool rather than referenced. A `str` joins no cycle,
    /// so nothing here can be the edge a collector needs; a traversal that
    /// skipped an owned reference would still be wrong on its own terms, which
    /// is why the keys join this the moment the record plan starts holding
    /// them.
    pub(crate) fn interned_names(&self) -> impl Iterator<Item = &Py<PyString>> {
        self.attrs
            .values()
            .flat_map(|plan| plan.names.iter())
            .chain(self.records.values().flat_map(|plan| plan.keys.iter()))
            .chain(self.tagged.values().map(|plan| &plan.key))
    }
}

/// Build the index for a finished schema plus its recursion definitions. `pool`
/// is the validator's constants pool, needed to read each literal's value while
/// building union plans. A record with no declared fields, and a union with a
/// non-literal member, are skipped; the walk falls back to its general path for
/// anything not indexed, which answers the same membership. A report is the
/// exception: a record with no plan is read by its entries rather than its
/// keys, and which branch of a union of records is explained follows that
/// reading, so the traversal descends into every node a record can sit under.
pub(crate) fn build_index(
    py: Python<'_>,
    schema: &Schema,
    defs: &[Schema],
    pool: &[Py<PyAny>],
) -> ValidatorIndex {
    build_index_from(py, schema, defs, pool, &RegexIndex::default())
}

/// [`build_index`] taking the patterns a validator compiled when it was built
/// ([`compile_patterns`]), so none compiles twice; a pattern the table does
/// not hold is compiled here.
pub(crate) fn build_index_from(
    py: Python<'_>,
    schema: &Schema,
    defs: &[Schema],
    pool: &[Py<PyAny>],
    compiled: &RegexIndex,
) -> ValidatorIndex {
    let mut index = ValidatorIndex::default();
    index.regexes.clone_from(compiled);
    collect(py, schema, pool, &mut index);
    for def in defs {
        collect(py, def, pool, &mut index);
    }
    order_alternatives(schema, defs, &mut index);
    index.memo = memo::plan(schema, defs);
    if !cfg!(PyPy) {
        index.readings = readings(schema, defs, pool, py, &mut index.leaves, &index.tagged);
        let unions = index.leaves.as_ref().map(|leaves| &leaves.unions);
        index.tables_past_literals |= unions.is_some_and(|unions| !unions.is_empty());
    }
    index
}

/// The readings of the leaves, the lists of a tagged union `tagged` holds a
/// plan of and the trees of scalars `schema` and `defs` hold, or `None` where
/// they hold none. Out of line: the index is built
/// where a validator is first used, and inlined there the plans grow the frame
/// of every caller that builds one.
#[inline(never)]
fn readings(
    schema: &Schema,
    defs: &[Schema],
    pool: &[Py<PyAny>],
    py: Python<'_>,
    alone: &mut Option<Box<LeafIndex>>,
    tagged: &FxHashMap<usize, TaggedPlan>,
) -> Option<Box<Readings>> {
    let mut readings = Readings::default();
    let trees: Vec<_> = defs
        .iter()
        .enumerate()
        .map(|(def, body)| TreePlan::of(def, body, pool, py))
        .collect();
    let mut leaves = Leaves {
        pool,
        py,
        trees: &trees,
        tagged,
        readings: &mut readings,
        alone,
    };
    for node in std::iter::once(schema).chain(defs) {
        leaves.hold(node);
    }
    if trees.iter().any(Option::is_some) {
        readings.trees = trees;
    }
    (!readings.trees.is_empty() || !readings.leaves.is_empty() || !readings.rests.is_empty())
        .then(|| Box::new(readings))
}

/// Whether `schema` is a kind or a refinement of one that holds no number, neither of which
/// holds a plan.
fn holds_no_plan(schema: &Schema) -> bool {
    match schema {
        Schema::Refine { base, .. } => matches!(**base, Schema::Str | Schema::Bytes),
        _ => is_a_kind(schema),
    }
}

/// Whether a key schema is one scalar kind, which the walk reads by a type test.
fn is_a_kind(key: &Schema) -> bool {
    matches!(
        key,
        Schema::Anything(_)
            | Schema::Nothing
            | Schema::NoneType
            | Schema::Bool
            | Schema::Int
            | Schema::Float
            | Schema::Str
            | Schema::Bytes
    )
}

/// The place among `defaults` of the clause that takes every key the others name
/// none of: its key is the complement of the union of their keys. A map whose one
/// other key is a scalar kind has none, since the walk reads that key by its type
/// test.
fn rest_of(defaults: &[MapClause]) -> Option<usize> {
    if defaults.len() < 2 {
        return None;
    }
    defaults.iter().enumerate().find_map(|(at, clause)| {
        let MapClause {
            key: Schema::Complement(rest),
            ..
        } = clause
        else {
            return None;
        };
        let (before, after) = (defaults.get(..at)?, defaults.get(at + 1..)?);
        let named = match (before, after) {
            ([other], []) | ([], [other]) => !is_a_kind(&other.key) && **rest == other.key,
            _ => **rest == Schema::union(before.iter().chain(after).map(|c| c.key.clone())),
        };
        named.then_some(at)
    })
}

/// What holding the leaves of a schema reads and writes.
struct Leaves<'a, 'py> {
    pool: &'a [Py<PyAny>],
    py: Python<'py>,
    trees: &'a [Option<TreePlan>],
    tagged: &'a FxHashMap<usize, TaggedPlan>,
    readings: &'a mut Readings,
    /// Made where the first plan is held, since most validators hold none.
    alone: &'a mut Option<Box<LeafIndex>>,
}

impl Leaves<'_, '_> {
    /// Hold the plan of `schema`, where the walk reads it by itself and it is a leaf, or the
    /// plans below it. Below a refinement of a scalar kind there is nothing to hold.
    fn hold(&mut self, schema: &Schema) {
        let ends = matches!(schema, Schema::Refine { base, .. } if is_a_kind(base));
        if !self.hold_alone(schema) && !ends {
            self.hold_below(schema);
        }
    }

    /// Hold the plan of `schema` where it is a leaf the walk asks for by itself: whether it
    /// is one. A scalar kind is read by its type test, and a union that begins with one asks
    /// those tests first, so it holds none of the whole. What is no leaf is told before one
    /// is built of its members.
    fn hold_alone(&mut self, schema: &Schema) -> bool {
        let asked = match schema {
            Schema::Refine { .. } | Schema::Intersection(_) | Schema::Complement(_) => true,
            Schema::Union(members) => matches!(
                members.first(),
                Some(Schema::Refine { .. } | Schema::Intersection(_))
            ),
            _ => false,
        };
        if !asked || !is_a_leaf(schema, self.trees) {
            return false;
        }
        let Some(plan) = LeafPlan::of(schema, self.pool, self.py, self.trees) else {
            return false;
        };
        let alone = self.alone.get_or_insert_default();
        match schema {
            Schema::Union(members) => alone.unions.insert(members.as_ptr() as usize, plan),
            _ => alone
                .nodes
                .insert(std::ptr::from_ref(schema) as usize, plan),
        };
        true
    }

    /// Hold the plan of each leaf below `schema`: of a list's element, by its address, where
    /// it is a union, a meet or a complement of leaves, or a union of records `tagged` holds
    /// a plan of, and of each other child as [`Leaves::hold`] does. A union of scalar kinds
    /// has a reader of its own, and holds none: a validator holding no plan keeps the list's
    /// tail call to that reader. So has a refinement each value of a container is read
    /// against.
    fn hold_below(&mut self, schema: &Schema) {
        if let Schema::KeyedMap { defaults, .. } = schema
            && let Some(rest) = rest_of(defaults)
        {
            let map = defaults.as_ptr() as usize;
            self.readings.rests.insert(map, rest);
        }
        let read = listed(schema).filter(|element| self.hold_listed(schema, element));
        let looped = match schema {
            Schema::Seq { shape, .. } => shape.prefix.is_empty(),
            Schema::Coll { .. } => true,
            Schema::KeyedMap { fields, .. } => fields.is_empty(),
            _ => false,
        };
        for_each_child(schema, &mut |child| {
            if holds_no_plan(child) || read.is_some_and(|element| std::ptr::eq(element, child)) {
                return;
            }
            if looped && matches!(child, Schema::Refine { .. }) {
                self.hold_below(child);
            } else {
                self.hold(child);
            }
        });
    }

    /// Hold how the elements of the list, or the values of the mapping, `schema` are read,
    /// where a leaf's plan reads them: whether one does, so nothing below holds another.
    fn hold_listed(&mut self, schema: &Schema, element: &Schema) -> bool {
        let node = std::ptr::from_ref(element) as usize;
        match element {
            Schema::Union(members)
                if matches!(schema, Schema::Seq { .. })
                    && self.tagged.contains_key(&(members.as_ptr() as usize)) =>
            {
                self.readings.leaves.insert(node, ListPlan::Tagged);
                return false;
            }
            Schema::Union(members) if members.iter().all(is_a_kind) => return false,
            Schema::Union(_) | Schema::Intersection(_) | Schema::Complement(_) => {}
            _ => return false,
        }
        if !is_a_leaf(element, self.trees) {
            return false;
        }
        let Some(plan) = LeafPlan::of(element, self.pool, self.py, self.trees) else {
            return false;
        };
        let plan = ListPlan::Leaf(Box::new(plan));
        self.readings.leaves.insert(node, plan);
        true
    }
}

/// A list's element, or the value a mapping of `str` keys holds. Open to its other keys or
/// not, a mapping's values under a `str` key are the clause's.
fn listed(schema: &Schema) -> Option<&Schema> {
    match schema {
        Schema::Seq {
            container: SeqKind::List,
            shape,
        } if shape.prefix.is_empty() => shape.tail.as_deref(),
        Schema::KeyedMap { fields, defaults } if fields.is_empty() => match &defaults[..] {
            [
                MapClause {
                    key: Schema::Str,
                    value,
                },
            ]
            | [
                MapClause {
                    key: Schema::Str,
                    value,
                },
                MapClause {
                    key: Schema::Complement(_),
                    value: Schema::Anything(_),
                },
            ] => Some(value),
            _ => None,
        },
        _ => None,
    }
}

/// Whether every node of `schema` is one a [`Leaf`] reads: only an operand may leave it none.
fn is_a_leaf(schema: &Schema, trees: &[Option<TreePlan>]) -> bool {
    match schema {
        Schema::Refine { base, constraints } => match **base {
            Schema::Int | Schema::Anything(_) => constraints.iter().all(is_an_order_bound),
            Schema::Float => constraints
                .iter()
                .all(|c| is_an_order_bound(c) || matches!(c, Constraint::MultipleOf(_))),
            _ => false,
        },
        Schema::Union(members) | Schema::Intersection(members) => {
            members.iter().all(|member| is_a_leaf(member, trees))
        }
        Schema::Complement(inner) => is_a_leaf(inner, trees),
        Schema::Ref(id) => trees.get(id.get()).is_some_and(Option::is_some),
        _ => is_a_kind(schema),
    }
}

/// Whether `constraint` bounds a value by the order.
fn is_an_order_bound(constraint: &Constraint) -> bool {
    matches!(
        constraint,
        Constraint::Ge(_) | Constraint::Gt(_) | Constraint::Le(_) | Constraint::Lt(_)
    )
}

fn collect(py: Python<'_>, schema: &Schema, pool: &[Py<PyAny>], index: &mut ValidatorIndex) {
    match schema {
        Schema::KeyedMap { fields, defaults } => {
            if !fields.is_empty() {
                index
                    .records
                    .entry(fields.as_ptr() as usize)
                    .or_insert_with(|| RecordPlan {
                        by_name: fields
                            .iter()
                            .enumerate()
                            .map(|(i, f)| (Arc::clone(&f.name), i))
                            .collect(),
                        required: fields.iter().filter(|f| f.required).count(),
                        keys: fields
                            .iter()
                            .map(|f| PyString::intern(py, &f.name).unbind())
                            .collect(),
                        ahead: early_fields(fields),
                        ordered: false,
                        asked_first: Box::default(),
                    });
            }
            for f in fields.iter() {
                collect(py, &f.schema, pool, index);
            }
            for clause in defaults.iter() {
                collect(py, &clause.key, pool, index);
                collect(py, &clause.value, pool, index);
            }
        }
        Schema::Union(members) => {
            if let Some(plan) = literal_union_plan(py, members, pool) {
                if !matches!(members.first(), Some(Schema::Literal(_))) {
                    index.tables_past_literals = true;
                }
                index
                    .unions
                    .entry(members.as_ptr() as usize)
                    .or_insert(plan);
            } else if let Some(plan) = tagged_union_plan(py, members, pool) {
                index.tables_past_literals = true;
                index
                    .tagged
                    .entry(members.as_ptr() as usize)
                    .or_insert(plan);
            }
            for member in members.iter() {
                collect(py, member, pool, index);
            }
        }
        Schema::Intersection(members) => {
            for member in members.iter() {
                collect(py, member, pool, index);
            }
        }
        Schema::Coll { element: inner, .. } | Schema::Complement(inner) => {
            collect(py, inner, pool, index);
        }
        Schema::Refine { base, constraints } => {
            collect(py, base, pool, index);
            for constraint in constraints.iter() {
                index.hold_operand(constraint, pool, py);
                if let Constraint::Regex(pattern) = constraint
                    && let Entry::Vacant(slot) = index.regexes.entry(pattern.as_ptr() as usize)
                    && let Ok(compiled) = program(pattern)
                {
                    slot.insert(compiled);
                }
            }
        }
        Schema::AttrRecord { fields } => {
            if !fields.is_empty() {
                index
                    .attrs
                    .entry(fields.as_ptr() as usize)
                    .or_insert_with(|| AttrsPlan {
                        names: fields
                            .iter()
                            .map(|f| PyString::intern(py, &f.name).unbind())
                            .collect(),
                    });
            }
            for f in fields.iter() {
                collect(py, &f.schema, pool, index);
            }
        }
        Schema::Seq { shape, .. } => {
            for element in shape.prefix.iter().chain(shape.tail.as_deref()) {
                collect(py, element, pool, index);
            }
        }
        _ => {}
    }
}

/// The fields a record's declared reading reads first ([`RecordPlan::ahead`]).
fn early_fields(fields: &[valgebra_core::Field]) -> Box<[usize]> {
    let decided = |at: &usize| {
        fields
            .get(*at)
            .is_some_and(|f| decided_by_its_value(&f.schema))
    };
    (0..fields.len())
        .skip_while(decided)
        .filter(decided)
        .collect()
}

/// Give a read order ([`read_order`]) to every record read among
/// alternatives: under a member of a union, the operand of a complement or a
/// clause of a map that has more than one. A refusal there sends the value on
/// to the next reading, so a record a union chooses among refuses every value
/// another branch takes, and reading its cheapest fields first finds that
/// refusal before a walk into a field. Every other record refuses only a value
/// the whole schema refuses, and keeps its declared order
/// ([`RecordPlan::ahead`]).
///
/// A branch refused anywhere below it is refused, so the mark holds for every
/// node under the alternative, through fields, elements, intersections,
/// refinements and references. A definition is entered at most once marked and
/// once not, which ends the walk on a recursive one. A schema that holds no
/// record has no order to give, and is not walked. The root is held apart from
/// the worklist, so its children are the first it is sized for.
fn order_alternatives(schema: &Schema, defs: &[Schema], index: &mut ValidatorIndex) {
    if index.records.is_empty() {
        return;
    }
    let mut entered = FxHashSet::default();
    let mut pending = Vec::new();
    let mut next = Some((schema, false));
    while let Some((node, among)) = next {
        match node {
            Schema::KeyedMap { fields, defaults } => {
                if among
                    && let Some(plan) = index.records.get_mut(&(fields.as_ptr() as usize))
                    && !plan.ordered
                {
                    let (order, asked_first) = read_order(fields);
                    if !order.is_empty() {
                        (plan.ahead, plan.asked_first, plan.ordered) = (order, asked_first, true);
                    }
                }
                pending.extend(fields.iter().map(|field| (&field.schema, among)));
                let clauses = among || defaults.len() > 1;
                for clause in defaults.iter() {
                    pending.push((&clause.key, clauses));
                    pending.push((&clause.value, clauses));
                }
            }
            Schema::Union(members) => pending.extend(members.iter().map(|member| (member, true))),
            Schema::Intersection(members) => {
                pending.extend(members.iter().map(|member| (member, among)));
            }
            Schema::Complement(inner) => pending.push((inner, true)),
            Schema::Coll { element, .. } => pending.push((element, among)),
            Schema::Refine { base, .. } => pending.push((base, among)),
            Schema::AttrRecord { fields } => {
                pending.extend(fields.iter().map(|field| (&field.schema, among)));
            }
            Schema::Seq { shape, .. } => pending.extend(
                shape
                    .prefix
                    .iter()
                    .chain(shape.tail.as_deref())
                    .map(|element| (element, among)),
            ),
            Schema::Ref(def) => {
                if entered.insert((def.get(), among))
                    && let Some(body) = defs.get(def.get())
                {
                    pending.push((body, among));
                }
            }
            _ => {}
        }
        next = pending.pop();
    }
}

/// What an order bound's operand is to a value compared with it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BoundOperand {
    /// The standard library's `Decimal`, which a float is compared with as the
    /// `Decimal` it equals.
    Decimal,
    /// Any other value of a builtin, or of a class deriving from none: a value of
    /// the operand's own type is compared as it stands.
    Plain,
    /// An instance of a builtin's subclass: a value of the operand's own type is
    /// read as the builtin value it holds, as any subclass's instance is. What a
    /// slot no order bound names reads as, which asks the most of a value.
    Derived,
}

/// The float `operand` is exactly: an exact `float`, or an exact `int` a float
/// holds without rounding, and `None` for anything else.
///
/// An order bound over an exact `float` compares two numbers, whatever the other
/// is, and asks nothing else of either, so where the operand is one of these the
/// comparison is the two floats' own, `nan` refused by all four bounds as Python
/// refuses it. An `int` up to `2^53` is read as itself, and past it two integers
/// round to one float, which would read a value between them as equal to the
/// bound. A subclass may answer a comparison with code of its own, and a `bool`
/// is left to the comparison for no gain: neither is exact.
pub(crate) fn float_operand(operand: &Bound<'_, PyAny>) -> Option<f64> {
    if let Ok(float) = operand.cast_exact::<PyFloat>() {
        return Some(float.value());
    }
    if !operand.is_exact_instance_of::<PyInt>() {
        return None;
    }
    let whole = operand.extract::<i64>().ok()?;
    #[expect(
        clippy::cast_precision_loss,
        reason = "an integer of at most 2^53 is a float exactly"
    )]
    (whole.unsigned_abs() <= 1 << 53).then_some(whole as f64)
}

/// What the order bound `op` makes of two floats, `number` against `operand`:
/// the comparison an exact `float` and an operand [`float_operand`] holds make
/// in Python, `nan` refused by every bound.
#[inline]
pub(crate) fn ordered(number: f64, op: CompareOp, operand: f64) -> bool {
    match op {
        CompareOp::Ge => number >= operand,
        CompareOp::Gt => number > operand,
        CompareOp::Le => number <= operand,
        _ => number < operand,
    }
}

/// The words of a `str` one pattern refines, where the pattern lists them
/// ([`Regex::words`]): its exact `str` members, and a subclass's by its text.
fn words_of(schema: &Schema) -> Option<Vec<Box<str>>> {
    let Schema::Refine { base, constraints } = schema else {
        return None;
    };
    match (base.as_ref(), &constraints[..]) {
        (Schema::Str, [Constraint::Regex(pattern)]) => program(pattern).ok()?.words(),
        _ => None,
    }
}

/// Build a [`UnionPlan`] when every union member is `None`, a literal or a pattern
/// listing its words ([`words_of`]), bucketing the `int`, `str` and `float` literal values
/// and the words; returns `None` (so the union stays a linear scan) when any
/// member is neither. A big-integer or other-typed literal is not bucketed —
/// values of those types are scanned linearly, and so is a `str` subclass, which a
/// pattern admits by its text and a literal does not.
fn literal_union_plan(py: Python<'_>, members: &[Schema], pool: &[Py<PyAny>]) -> Option<UnionPlan> {
    let mut ints = FxHashSet::default();
    let mut strs = ByText::default();
    let mut floats = FxHashSet::default();
    let mut pooled = Vec::new();
    let mut compared = FxHashSet::default();
    let (mut null, mut truth, mut falsity) = (false, false, false);
    for member in members {
        let idx = match member {
            Schema::Literal(idx) => idx,
            Schema::NoneType => {
                null = true;
                pooled.push(py.None().as_ptr() as usize);
                continue;
            }
            _ => {
                for word in words_of(member)? {
                    strs.insert(&word, ());
                }
                continue;
            }
        };
        // Bounds-check rather than index directly: a corrupt pool index abandons
        // the precompute (no fast path) instead of panicking across the FFI
        // boundary, matching the defensive `.get` posture used elsewhere.
        let constant = pool.get(idx.get()).map(|obj| obj.bind(py))?;
        if constant.is_exact_instance_of::<PyInt>() {
            if let Ok(i) = constant.extract::<i64>() {
                // Sized on its first member for the whole table, so a wide
                // table is one allocation rather than a rehash per doubling.
                if ints.is_empty() {
                    ints.reserve(members.len());
                }
                ints.insert(i);
                pooled.push(constant.as_ptr() as usize);
            }
        } else if constant.is_exact_instance_of::<PyString>()
            && let Some(s) = constant
                .cast::<PyString>()
                .ok()
                .and_then(|s| s.to_str().ok())
        {
            if strs.is_empty() {
                strs.reserve(members.len());
            }
            strs.insert(s, ());
            pooled.push(constant.as_ptr() as usize);
        } else if let Ok(number) = constant.cast_exact::<PyFloat>() {
            // `nan` equals no value, itself included.
            if !number.value().is_nan() {
                if floats.is_empty() {
                    floats.reserve(members.len());
                }
                floats.insert(float_name(number.value()));
            }
        } else if is_the_constant(constant, constant) {
            null |= constant.is_none();
            if let Ok(boolean) = constant.cast::<PyBool>() {
                truth |= boolean.is_true();
                falsity |= !boolean.is_true();
            }
            pooled.push(constant.as_ptr() as usize);
        } else if compares_without_python(constant) {
            compared.insert(constant.as_ptr() as usize);
        }
    }
    let holds_a_pattern = members
        .iter()
        .any(|one| matches!(one, Schema::Refine { .. }));
    Some(UnionPlan {
        levels: 1 + usize::from(holds_a_pattern),
        ints,
        strs,
        floats,
        pooled: Pooled::of(&pooled),
        null,
        truth,
        falsity,
        compared,
    })
}

/// The fewest records a tagged union holds before its plan is built.
///
/// Below it, reading the tag and then the record it names costs more than
/// reading the records in turn, each of which reads the tag first and refuses
/// on it: the record the plan names reads the tag again. Measured on the
/// release build, averaged over the tags a value can carry, two records read in
/// turn take 0.115 us and dispatched 0.128 us, three 0.128 and 0.125, four
/// 0.144 and 0.125, and a thousand 48 and 0.14.
pub(crate) const TAGGED_MIN_RECORDS: usize = 3;

/// Build a [`TaggedPlan`] where at least [`TAGGED_MIN_RECORDS`] members are
/// records, or rules over one ([`in_its_records`]), requiring a key the first
/// requires, each pinning it to exact `int`, `float` or `str` constants, or to
/// the words of a pattern ([`words_of`]), and no two sharing one: the first such
/// key of the first member. `None` where no key is, and the union stays a scan.
///
/// As few records as that told apart by `float`s alone are read in turn: no `float`
/// is found by its address, and hashed it costs a member more than two records read
/// before its own.
fn tagged_union_plan(py: Python<'_>, members: &[Schema], pool: &[Py<PyAny>]) -> Option<TaggedPlan> {
    if members.len() < TAGGED_MIN_RECORDS {
        return None;
    }
    let is_tag = |tag: &Schema| matches!(tag, Schema::Literal(_)) || words_of(tag).is_some();
    in_its_records(members.first()?, &mut |first| {
        first
            .iter()
            .filter(|candidate| candidate.required)
            .find_map(|candidate| {
                let mut ints = FxHashMap::default();
                let mut floats = FxHashMap::default();
                let mut strs = ByText::default();
                let mut pooled = Vec::new();
                let mut numbered = Vec::new();
                for (position, member) in members.iter().enumerate() {
                    let tags = in_its_records(member, &mut |fields| {
                        fields
                            .iter()
                            .filter(|field| field.required && field.name == candidate.name)
                            .find_map(|field| pinned_to(&field.schema, &is_tag))
                    })?;
                    for tag in tags {
                        let is_shared =
                            |other: Option<usize>| other.is_some_and(|at| at != position);
                        let Schema::Literal(constant) = tag else {
                            for word in words_of(tag)? {
                                if is_shared(strs.insert(&word, position)) {
                                    return None;
                                }
                            }
                            continue;
                        };
                        let constant = pool.get(constant.get())?.bind(py);
                        let other = if constant.is_exact_instance_of::<PyInt>() {
                            numbered.push((constant.as_ptr() as usize, position));
                            ints.insert(constant.extract::<i64>().ok()?, position)
                        } else if constant.is_exact_instance_of::<PyString>() {
                            let text = constant.cast::<PyString>().ok()?.to_str().ok()?;
                            pooled.push((constant.as_ptr() as usize, position));
                            strs.insert(text, position)
                        } else {
                            let number = constant.cast_exact::<PyFloat>().ok()?.value();
                            floats.insert(float_name(number), position)
                        };
                        if is_shared(other) {
                            return None;
                        }
                    }
                }
                if members.len() == TAGGED_MIN_RECORDS
                    && !floats.is_empty()
                    && pooled.len() + numbered.len() == 0
                {
                    return None;
                }
                if pooled.len() > TAGGED_POOLED_MAX {
                    pooled.clear();
                }
                if pooled.len() + numbered.len() <= TAGGED_POOLED_MAX {
                    pooled.append(&mut numbered);
                }
                Some(TaggedPlan {
                    key: PyString::intern(py, &candidate.name).unbind(),
                    name: Arc::clone(&candidate.name),
                    ints,
                    floats,
                    strs,
                    pooled_bits: pooled
                        .iter()
                        .fold(0, |bits, (address, _)| bits | address_bit(*address)),
                    pooled: pooled.into_boxed_slice(),
                })
            })
    })
}

/// The first answer `read` gives for the fields of a record every value of
/// `branch` belongs to: its own where it is a record, those of the record a
/// refinement narrows, and those of each record among a meet's members.
///
/// `R & P` is inside `R` for any `P`, a meet being the intersection of its
/// members' sets [FCB08, Def. 4.1], so a key `R` requires and pins, the branch
/// does. pydantic reads a tag through a branch a validator wraps the same way.
pub(crate) fn in_its_records<'s, T>(
    branch: &'s Schema,
    read: &mut impl FnMut(&'s [Field]) -> Option<T>,
) -> Option<T> {
    match branch {
        Schema::KeyedMap { fields, .. } => read(fields),
        Schema::Refine { base, .. } => in_its_records(base, read),
        Schema::Intersection(members) => members
            .iter()
            .find_map(|member| in_its_records(member, read)),
        _ => None,
    }
}

/// The constants every value of `schema` is one of, each a schema `is_constant`
/// says is one: itself, a union of nothing else, or what a refinement or a meet
/// narrows one of the two to, as `intersection(str, Literal["a"])` does. A
/// narrowed one may hold fewer of them.
pub(crate) fn pinned_to<'s>(
    schema: &'s Schema,
    is_constant: &impl Fn(&Schema) -> bool,
) -> Option<&'s [Schema]> {
    match schema {
        one if is_constant(one) => Some(std::slice::from_ref(one)),
        Schema::Union(members) => members.iter().all(is_constant).then_some(members),
        Schema::Refine { base, .. } => pinned_to(base, is_constant),
        Schema::Intersection(members) => members
            .iter()
            .find_map(|member| pinned_to(member, is_constant)),
        _ => None,
    }
}

/// The pool positions of the literals a field is pinned to ([`pinned_to`]).
pub(crate) fn pinned_constants(schema: &Schema) -> Option<Vec<usize>> {
    let literals = pinned_to(schema, &|one| matches!(one, Schema::Literal(_)))?;
    let positions = literals.iter().filter_map(|literal| match literal {
        Schema::Literal(index) => Some(index.get()),
        _ => None,
    });
    Some(positions.collect())
}

#[cfg(test)]
mod tests;
