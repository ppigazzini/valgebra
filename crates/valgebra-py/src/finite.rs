//! A relation from finitely many values, read value by value.
//!
//! `t ⊆ s` holds exactly where no value of `t` lies outside `s` [FCB08, §4.1],
//! so a subject of finitely many values is related by the membership of each:
//! a value outside refutes the pair, and every value inside proves it where the
//! values walked stand for all the subject holds. The relation asks this where
//! the rules decline, before the readings past them, of a subject built from
//! constants -- a literal, `None`, `bool`, and fixed sequences, closed records and
//! unions of them -- the shape JSON Schema means by `const` and `enum`.
//!
//! A value stands for its literal's whole set only where the constant is that
//! set alone (`docs/explanation/soundness.md`, "A literal is its constant's class under
//! `==`"): an exact `int`, `bool`, `str`, `bytes`, `None`, or a nonzero finite
//! `float`; a float zero is read as its two values. And a walk every value passes
//! is a proof only where no atom of the supertype runs code a second call may
//! answer differently: no predicate, no class but one that denotes a set, no
//! attribute, no constant past those types, and no bound or step but an exact
//! `int`, `bool` or `float` or the standard library's `Fraction` or `Decimal`,
//! since another number's comparison runs code of its own ([`walked_alike`]).
//!
//! A container built here is not its shape's whole set. `tuple[None]` holds every
//! instance of a `tuple` subclass whose one item is `None`, and a closed record the
//! dict whose key is an instance of a `str` subclass. Containers inside prove the pair
//! only where the supertype reads no type ([`stand_for_their_shapes`]).
//!
//! A refutation asks less. A value of `t` outside `s` is one whatever a predicate
//! of either answers, where it is in `t` with that predicate refusing every value
//! and outside `s` with it taking every one. So a pair holding such code is read at
//! its bounds, which hold none of it ([`bounded_by_facts`]), and a value found there
//! refutes the pair.

use std::cell::RefCell;
use std::collections::BTreeSet;

use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};
use rustc_hash::{FxHashMap, FxHashSet};
use valgebra_core::{
    Atom, ClassIx, ConstIx, Constraint, DefIx, Field, LeafRelations as _, Polarity, PredIx,
    Relation, Schema, SeqKind,
};

use crate::oracle::{PoolRelations, is_exact_rational};

/// The values a subject may hold for this reading to enumerate them.
///
/// **This bound is cost.** Each value is built as a Python object and walked through the
/// supertype, where the deciders spend no step: one constant is one value, a `Literal` a
/// handful, and a fixed sequence of choices multiplies them. A predicate is asked of as
/// many constants to be read at its bounds ([`bounds_of_code`]).
pub(crate) const FINITE_VALUES: usize = 64;

/// The parts -- items or fields -- one value may hold for this reading to
/// build it: as many as [`FINITE_VALUES`] values of [`FINITE_VALUES`] parts.
///
/// **This bound is cost**, as that one is. A value of `n` parts is `n`
/// objects to build and walk, and the bound is read before anything is built:
/// a length the caller writes, `MinLen(n)` met with `MaxLen(n)`, is otherwise
/// `n` positions allocated before the first value exists -- a panic past
/// `isize::MAX` bytes, and an abort where the allocator refuses less.
pub(crate) const FINITE_PARTS: usize = FINITE_VALUES * FINITE_VALUES;

/// The values `schema` denotes, each built as the Python object it is, where it
/// denotes at most [`FINITE_VALUES`] and every constant in it is its whole set;
/// `None` otherwise.
pub(crate) fn values_of<'py>(
    py: Python<'py>,
    schema: &Schema,
    literals: &[Py<PyAny>],
) -> PyResult<Option<Vec<Bound<'py, PyAny>>>> {
    Ok(match schema {
        Schema::Nothing => Some(Vec::new()),
        Schema::NoneType => Some(vec![py.None().into_bound(py)]),
        Schema::Bool => Some(vec![
            PyBool::new(py, false).to_owned().into_any(),
            PyBool::new(py, true).to_owned().into_any(),
        ]),
        Schema::Literal(index) => {
            let constant = literals.get(index.get()).map(|constant| constant.bind(py));
            constant.and_then(|constant| constant_values(py, constant))
        }
        Schema::Union(members) => {
            let mut all = Vec::new();
            for member in members.iter() {
                let Some(values) = values_of(py, member, literals)? else {
                    return Ok(None);
                };
                all.extend(values);
                if all.len() > FINITE_VALUES {
                    return Ok(None);
                }
            }
            Some(all)
        }
        Schema::Seq { container, shape }
            if shape.tail.is_none() && shape.prefix.len() <= FINITE_PARTS =>
        {
            let mut positions = Vec::with_capacity(shape.prefix.len());
            for item in shape.prefix.iter() {
                let Some(values) = values_of(py, item, literals)? else {
                    return Ok(None);
                };
                positions.push(values);
            }
            sequences(py, *container, &positions)?
        }
        // A sequence of one item schema met with a length bound fixing its length: an
        // array constant spelled as its items and its length,
        // `list[X] & Annotated[list[Any], Len(n, n)]`.
        Schema::Intersection(members) => match exact_length(members) {
            Some((container, item, length)) if length <= FINITE_PARTS => {
                match values_of(py, item, literals)? {
                    Some(values) => sequences(py, container, &vec![values; length])?,
                    None => None,
                }
            }
            _ => None,
        },
        Schema::KeyedMap { fields, defaults }
            if defaults.is_empty() && fields.len() <= FINITE_PARTS =>
        {
            records(py, fields, literals)?
        }
        _ => None,
    })
}

/// The values a literal's constant stands for: the constant where it is its
/// whole set, and both zeros for a float zero, which `==` joins.
fn constant_values<'py>(
    py: Python<'py>,
    constant: &Bound<'py, PyAny>,
) -> Option<Vec<Bound<'py, PyAny>>> {
    if a_whole_set(constant) {
        return Some(vec![constant.clone()]);
    }
    constant
        .cast_exact::<PyFloat>()
        .is_ok_and(|float| float.value() == 0.0)
        .then(|| {
            vec![
                PyFloat::new(py, 0.0).into_any(),
                PyFloat::new(py, -0.0).into_any(),
            ]
        })
}

/// Every sequence of `container` taking one of each position's values, or
/// `None` past the bound.
fn sequences<'py>(
    py: Python<'py>,
    container: SeqKind,
    positions: &[Vec<Bound<'py, PyAny>>],
) -> PyResult<Option<Vec<Bound<'py, PyAny>>>> {
    let mut rows: Vec<Vec<Bound<'py, PyAny>>> = vec![Vec::with_capacity(positions.len())];
    for values in positions {
        let Some(grown) = extended(rows, values) else {
            return Ok(None);
        };
        rows = grown;
    }
    let mut built = Vec::with_capacity(rows.len());
    for row in rows {
        built.push(match container {
            SeqKind::List => PyList::new(py, row)?.into_any(),
            SeqKind::Tuple => PyTuple::new(py, row)?.into_any(),
        });
    }
    Ok(Some(built))
}

/// Every dict a closed record of these fields holds, a field absent or taking
/// one of its values where it is optional, or `None` past the bound.
fn records<'py>(
    py: Python<'py>,
    fields: &[Field],
    literals: &[Py<PyAny>],
) -> PyResult<Option<Vec<Bound<'py, PyAny>>>> {
    let mut rows: Vec<Vec<(usize, Bound<'py, PyAny>)>> = vec![Vec::new()];
    for (at, field) in fields.iter().enumerate() {
        let Some(values) = values_of(py, &field.schema, literals)? else {
            return Ok(None);
        };
        // A row takes its last value in place, as `extended` grows a sequence's.
        let mut next = Vec::new();
        for mut row in rows {
            let Some((last, others)) = values.split_last() else {
                if !field.required {
                    next.push(row);
                }
                continue;
            };
            if !field.required {
                next.push(row.clone());
            }
            for value in others {
                let mut grown = row.clone();
                grown.push((at, value.clone()));
                next.push(grown);
            }
            row.push((at, last.clone()));
            next.push(row);
            if next.len() > FINITE_VALUES {
                return Ok(None);
            }
        }
        rows = next;
    }
    let mut built = Vec::with_capacity(rows.len());
    for row in rows {
        let dict = PyDict::new(py);
        for (at, value) in row {
            if let Some(field) = fields.get(at) {
                dict.set_item(PyString::new(py, &field.name), value)?;
            }
        }
        built.push(dict.into_any());
    }
    Ok(Some(built))
}

/// The container, item schema and length of a meet of two members: a sequence
/// whose every item is one schema, and a refinement of a sequence of anything
/// by a least and a greatest length that are one number, of the same container.
fn exact_length(members: &[Schema]) -> Option<(SeqKind, &Schema, usize)> {
    fn homogeneous(schema: &Schema) -> Option<(SeqKind, &Schema)> {
        match schema {
            Schema::Seq { container, shape } if shape.prefix.is_empty() => {
                Some((*container, shape.tail.as_deref()?))
            }
            _ => None,
        }
    }
    fn bounded(schema: &Schema) -> Option<(SeqKind, usize)> {
        let Schema::Refine { base, constraints } = schema else {
            return None;
        };
        let (container, item) = homogeneous(base)?;
        if !matches!(item, Schema::Anything(_)) {
            return None;
        }
        let least = constraints.iter().find_map(|constraint| match constraint {
            Constraint::MinLen(n) => Some(*n),
            _ => None,
        })?;
        let most = constraints.iter().find_map(|constraint| match constraint {
            Constraint::MaxLen(n) => Some(*n),
            _ => None,
        })?;
        (constraints.len() == 2 && least == most).then_some((container, least))
    }
    let [first, second] = members else {
        return None;
    };
    let ((container, item), (bound_container, length)) = homogeneous(first)
        .zip(bounded(second))
        .or_else(|| homogeneous(second).zip(bounded(first)))?;
    (container == bound_container).then_some((container, item, length))
}

/// Every row of `rows` with one of `values` appended, or `None` past the bound.
///
/// A row takes its last value in place and is copied for the others only, so
/// a position of one value -- every position of a `const` -- copies nothing,
/// and a value of `n` items is built in `n` steps rather than in the square.
fn extended<'py>(
    rows: Vec<Vec<Bound<'py, PyAny>>>,
    values: &[Bound<'py, PyAny>],
) -> Option<Vec<Vec<Bound<'py, PyAny>>>> {
    if rows.len().checked_mul(values.len())? > FINITE_VALUES {
        return None;
    }
    let Some((last, others)) = values.split_last() else {
        return Some(Vec::new());
    };
    let mut grown = Vec::with_capacity(rows.len().saturating_mul(values.len()));
    for mut row in rows {
        for value in others {
            let mut copy = row.clone();
            copy.push(value.clone());
            grown.push(copy);
        }
        row.push(last.clone());
        grown.push(row);
    }
    Some(grown)
}

/// Whether `constant` is the whole set its literal denotes: an exact `int`,
/// `bool`, `str`, `bytes`, `None`, or a nonzero finite `float`. A float zero is
/// both zeros, which [`values_of`] builds and a supertype's constant is not.
fn a_whole_set(constant: &Bound<'_, PyAny>) -> bool {
    if constant.is_none()
        || constant.is_exact_instance_of::<PyInt>()
        || constant.is_exact_instance_of::<PyBool>()
        || constant.is_exact_instance_of::<PyString>()
        || constant.is_exact_instance_of::<PyBytes>()
    {
        return true;
    }
    constant.cast_exact::<PyFloat>().is_ok_and(|float| {
        let value = float.value();
        value.is_finite() && value != 0.0
    })
}

/// Whether `operand` is a bound or a step a walk compares every value with
/// alike on every call: an exact `int`, `bool` or `float`, or the standard
/// library's `Fraction` or `Decimal`, which the walk compares a float with as
/// the `Decimal` it equals rather than through the thread's context. Another
/// class compares by code of its own, which a second call may answer
/// differently, and so may a class a program's own `fractions` or `decimal`
/// binds under the standard library's name.
fn a_number_read_alike(operand: &Bound<'_, PyAny>) -> bool {
    operand.is_exact_instance_of::<PyInt>()
        || operand.is_exact_instance_of::<PyBool>()
        || operand.is_exact_instance_of::<PyFloat>()
        || is_exact_rational(&operand.get_type()).unwrap_or(false)
}

/// Whether a walk reads `atom` as a proof through it would: no predicate, no attribute, no
/// class but one that denotes a set, no constant but one that is its whole set, and no
/// bound or step but a number read alike ([`a_number_read_alike`]).
fn an_atom_read_alike(
    py: Python<'_>,
    oracle: &PoolRelations<'_, '_>,
    atom: Atom<'_>,
    literals: &[Py<PyAny>],
) -> bool {
    match atom {
        Atom::Node(Schema::AttrRecord { .. }) => false,
        Atom::Node(Schema::Literal(index)) => literals
            .get(index.get())
            .is_some_and(|constant| a_whole_set(constant.bind(py))),
        Atom::Constraint(
            Constraint::Ge(at)
            | Constraint::Gt(at)
            | Constraint::Le(at)
            | Constraint::Lt(at)
            | Constraint::MultipleOf(at),
        ) => literals
            .get(at.get())
            .is_some_and(|operand| a_number_read_alike(operand.bind(py))),
        atom => an_atom_is_a_fact(oracle, atom),
    }
}

/// Whether what `atom` answers of a value is a fact about the value: every atom but a
/// predicate, a class whose metaclass answers `isinstance` by code of its own, and a
/// definition still open, the ones the trust base declines, since correct code may answer
/// either of the first two differently on two calls (`docs/explanation/soundness.md`).
fn an_atom_is_a_fact(oracle: &PoolRelations<'_, '_>, atom: Atom<'_>) -> bool {
    match atom {
        Atom::Node(node @ Schema::Instance(_)) => oracle.atom_denotes_a_set(node) == Some(true),
        Atom::Node(Schema::SelfRef(_)) | Atom::Constraint(Constraint::Predicate(_)) => false,
        _ => true,
    }
}

/// Whether a walk of `schema` reads every atom as a proof through it would
/// ([`an_atom_read_alike`]).
pub(crate) fn walked_alike(
    py: Python<'_>,
    oracle: &PoolRelations<'_, '_>,
    schema: &Schema,
    literals: &[Py<PyAny>],
    definitions: &[Schema],
) -> bool {
    holds_no_other(schema, definitions, &|atom| {
        an_atom_read_alike(py, oracle, atom, literals)
    })
}

/// Whether what `supertype` answers of `values` it answers of every value the shapes they
/// were built from denote, `supertype` being one a walk reads alike ([`walked_alike`]).
///
/// The basic type of a constant is a singleton [FCB08, p. 17], and a container's shape is
/// not one: it holds the instances of the container's subclasses, and a field's name every
/// key equal to it. A walk reads an item, a length and a bound off what a value holds, so
/// two atoms alone tell those from the value built: a class, and a constant where a clause
/// reads a key.
pub(crate) fn stand_for_their_shapes(
    values: &[Bound<'_, PyAny>],
    supertype: &Schema,
    definitions: &[Schema],
) -> bool {
    let is_a_container = |value: &Bound<'_, PyAny>| {
        value.is_instance_of::<PyTuple>()
            || value.is_instance_of::<PyList>()
            || value.is_instance_of::<PyDict>()
    };
    !values.iter().any(is_a_container) || !reads_a_type(supertype, definitions)
}

/// Whether a class stands in `schema`, or a constant in the key of a clause, through every
/// definition a reference reaches.
fn reads_a_type(schema: &Schema, definitions: &[Schema]) -> bool {
    let mut pending = vec![(schema, false)];
    let mut seen = FxHashSet::default();
    let mut parts = Vec::new();
    while let Some((node, in_a_key)) = pending.pop() {
        match node {
            Schema::Instance(_) => return true,
            Schema::Literal(_) if in_a_key => return true,
            Schema::Ref(at) if seen.insert((*at, in_a_key)) => {
                parts.extend(definitions.get(at.get()));
            }
            Schema::KeyedMap { defaults, .. } => {
                pending.extend(defaults.iter().map(|clause| (&clause.key, true)));
            }
            _ => {}
        }
        pushed_children(node, &mut parts);
        pending.extend(parts.drain(..).map(|part| (part, in_a_key)));
    }
    false
}

/// The bound of `schema` on the side a pair read for a refuting value takes it: its atoms
/// that are facts about a value as they are ([`an_atom_is_a_fact`]), and every other cut to
/// the bound `side` names ([`Schema::materialized`]), a reference among them where its
/// definitions hold one.
///
/// `t ⊄ s` where a value of `t` narrowed lies outside `s` widened, whatever the code the
/// two hold answers, since the one is within `t` and the other holds `s`: the pair is not
/// a consistent one [CD24, §2.2]. A value found so refutes the pair and none proves it.
pub(crate) fn bounded_by_facts(
    oracle: &PoolRelations<'_, '_>,
    schema: &Schema,
    side: Polarity,
    definitions: &[Schema],
) -> Schema {
    let read: RefCell<FxHashMap<DefIx, bool>> = RefCell::default();
    let is_a_fact = |atom: Atom<'_>| match atom {
        Atom::Node(node @ Schema::Ref(at)) => *read.borrow_mut().entry(*at).or_insert_with(|| {
            holds_no_other(node, definitions, &|atom| an_atom_is_a_fact(oracle, atom))
        }),
        atom => an_atom_is_a_fact(oracle, atom),
    };
    schema
        .materialized(side, &is_a_fact)
        .unwrap_or_else(|| schema.clone())
}

/// The answer of a pair read where the code it holds makes its difference the most it can
/// be and the least; `None` where the two leave it open.
///
/// A decider knows which predicate it reads and little of what it takes, as a type variable
/// is read, and a class that answers `isinstance` itself is a predicate over every value
/// ([`Code`]). So an inclusion it proves holds under every assignment of sets to them
/// [CX11, (7)], and one it refutes fails under every assignment. A difference is empty under
/// every one only where it is with each that grows it taking every value and each that
/// shrinks it taking none [LN26, §5.1], and no assignment leaves it more than that one, or
/// less than the one the other way round. So a pair that holds at the most holds, one that
/// fails at the least fails, and one that fails at the most and holds at the least is one no
/// reading decides, `Unknown` with nothing more asked.
///
/// Code is a variable for each [`Place`] it stands in, since no reading joins its answers in
/// a set and in the set's complement. A place both sides of the pair hold grows the
/// difference on one and shrinks it on the other, and stands for one set, so the assignments
/// that part the pair give it one. What the code answers of a constant bounds the sets they
/// give ([`bounds_of_code`]).
///
/// Where these prove the pair, or refute it, the answer is asked for again of the pair it
/// stands on: each side's place at its own bound, and code a constant is asked of as it
/// stands, for a decider to ask where it reads one. Code may answer two calls apart, so what
/// it answered here is no proof.
///
/// A refutation stands on a value too. One inside the subject at its least and outside the
/// supertype at its most, with each place both sides hold at its own bound, is a value of the
/// difference whatever else the code takes: `{"on": True, "n": True}` is in `{"on": bool,
/// "n": int}` and outside `{"on": bool, "n": P}` for a `P` that refuses `True`. No decider
/// asks `P` of an `int`, which names no constant, so the pair as it stands is left open past
/// every reading, for twenty times what the value takes.
///
/// The pairs that part it hold none of the code, so the rules and the values mostly answer
/// them, for less than the readings past the rules spend to decline the pair. A meet they
/// leave open is asked them again below what it leaves out as well
/// ([`Schema::beside_what_it_leaves_out`]), which a set less itself is answered by. One that
/// is open at the least is left to its own readings, with nothing asked at the most: the most
/// holds the least, so a proof there is one the least was owed. One that
/// holds at the least and is open at the most is asked past the rules there, by the readings
/// that may refute it ([`Schema::relation_past_the_rules`]): a refutation ends the question,
/// where a proof is mostly one the pair's own readings reach. `by_values` reads a pair by its
/// values, where the rules decline it.
pub(crate) fn read_at_the_bounds_of_its_code(
    py: Python<'_>,
    oracle: &PoolRelations<'_, '_>,
    pair: [&Schema; 2],
    literals: &[Py<PyAny>],
    definitions: &[Schema],
    by_values: impl Fn(&Schema, &Schema) -> PyResult<Relation>,
) -> PyResult<Option<Relation>> {
    let (bounds, repeats) = bounds_of_code(py, oracle, pair, literals, definitions);
    if bounds.is_empty() {
        return Ok(None);
    }
    let any_set = [Schema::Nothing, Schema::ANYTHING];
    let asked = bounds.values().filter(|sets| **sets != any_set).count();
    let [subject, supertype] = pair;
    let mut shared = FxHashSet::default();
    if repeats {
        shared = places_of_code(subject);
        let above = places_of_code(supertype);
        shared.retain(|place| bounds.contains_key(&place.0) && above.contains(place));
    }
    let pair_at = |the_most: bool, shared_is_one_set: bool, asked_stands: bool| {
        [(subject, true), (supertype, false)].map(|(side, grows)| {
            let set_of = |atom: Atom<'_>, inside: bool| {
                let code = Code::of(atom)?;
                let sets = bounds.get(&code)?;
                if asked_stands && *sets != any_set {
                    return None;
                }
                let is_one_set = shared_is_one_set && shared.contains(&(code, inside));
                let takes_most = (is_one_set || grows != inside) == the_most;
                let [least, most] = sets;
                Some(if takes_most { most } else { least }.clone())
            };
            side.assigned(&set_of).unwrap_or_else(|| side.clone())
        })
    };
    let by_rules_and_values = |[below, above]: &[Schema; 2]| {
        let mut read = Ok(Relation::Unknown);
        let by_the_rules = below.subtype_relation_beside(above, oracle, definitions, || {
            read = by_values(below, above);
            Some(Relation::Unknown)
        });
        match by_the_rules {
            Relation::Unknown => read,
            answer => oracle.answer(answer),
        }
    };
    let read_at = |the_most: bool, to_stand: bool, past_the_rules: bool| {
        let pair = pair_at(the_most, !to_stand, to_stand);
        let mut answer = by_rules_and_values(&pair)?;
        let [below, above] = &pair;
        if answer == Relation::Unknown
            && let Some(across) = below.beside_what_it_leaves_out(above, oracle, definitions)
        {
            answer = by_rules_and_values(&across)?;
        }
        if answer == Relation::Unknown && past_the_rules {
            return oracle.answer(below.relation_past_the_rules(above, oracle, definitions));
        }
        Ok(answer)
    };
    let stands = |the_most: bool, past_the_rules: bool, answer: Relation| {
        if asked == 0 && shared.is_empty() {
            return Ok(true);
        }
        // Where a constant is asked of all the code, the pair to stand on is the pair itself,
        // and its own readings follow.
        Ok::<_, PyErr>(asked < bounds.len() && read_at(the_most, true, past_the_rules)? == answer)
    };
    let refuted_by_a_value = || {
        let [below, above] = pair_at(false, false, false);
        Ok::<_, PyErr>(by_values(&below, &above)? == Relation::Fails)
    };
    let at_the_least = read_at(false, false, false)?;
    if at_the_least == Relation::Fails
        && (stands(false, false, Relation::Fails)? || refuted_by_a_value()?)
    {
        return Ok(Some(Relation::Fails));
    }
    if at_the_least == Relation::Unknown {
        return Ok(None);
    }
    let holds_at_the_least = at_the_least == Relation::Holds;
    let at_the_most = read_at(true, false, holds_at_the_least)?;
    if at_the_most == Relation::Holds && stands(true, holds_at_the_least, Relation::Holds)? {
        return Ok(Some(Relation::Holds));
    }
    let are_parted = matches!(
        (at_the_least, at_the_most),
        (Relation::Holds, Relation::Fails) | (Relation::Fails, Relation::Holds)
    );
    Ok(are_parted.then_some(Relation::Unknown))
}

/// The answer of a pair with `bool`, and each class whose instances are its listed values,
/// written as the union of its constants; `None` where neither side holds one, or where each
/// atom of the two answers a walk as it answers a proof.
///
/// Each constant has a type of its own [FCB08, §4.2], and a finite set is the union of its
/// constants', so the pair is the same pair, and `bool` is related as `Literal[True, False]`. The deciders ask code
/// of the caller's of the constants a schema names, and `bool` names none: `{"c": bool}`
/// below `{"c": P}` puts no question to `P`, where the record of the two literals puts both.
/// Every reading is asked of the pair written so, and its answer is the pair's.
///
/// A definition keeps its `bool`, which its recursion reads whole.
pub(crate) fn read_by_the_constants_of(
    py: Python<'_>,
    oracle: &PoolRelations<'_, '_>,
    pair: [&Schema; 2],
    literals: &[Py<PyAny>],
    definitions: &[Schema],
    ask: impl FnOnce([&Schema; 2], &[Py<PyAny>]) -> PyResult<Relation>,
) -> PyResult<Option<Relation>> {
    let mut named = BTreeSet::new();
    let mut pending = pair.to_vec();
    while let Some(node) = pending.pop() {
        if matches!(node, Schema::Bool | Schema::Instance(_)) {
            named.insert(node);
        }
        pushed_children(node, &mut pending);
    }
    let mut finite = Vec::new();
    for node in named {
        let values = match node {
            Schema::Instance(at) => literals
                .get(at.get())
                .and_then(|class| the_values_of(oracle, class.bind(py))),
            node => values_of(py, node, literals)?,
        };
        let values = values.filter(|values| values.len() <= FINITE_VALUES);
        finite.extend(values.map(|values| (node, values)));
    }
    let alike = |side: &&Schema| walked_alike(py, oracle, side, literals, definitions);
    if finite.is_empty() || pair.iter().all(alike) {
        return Ok(None);
    }
    // Each is one object, so the slot of one the pool holds is found by identity.
    let mut pool: Vec<_> = literals.iter().map(|one| one.clone_ref(py)).collect();
    let mut constant = |value: &Bound<'_, PyAny>| {
        let held = pool.iter().position(|one| one.is(value));
        Schema::Literal(ConstIx::new(held.unwrap_or_else(|| {
            pool.push(value.clone().unbind());
            pool.len() - 1
        })))
    };
    let listed: FxHashMap<&Schema, Schema> = finite
        .into_iter()
        .map(|(node, values)| (node, Schema::union(values.iter().map(&mut constant))))
        .collect();
    let constants_of = |atom: Atom<'_>, _: bool| match atom {
        Atom::Node(node) => listed.get(node).cloned(),
        Atom::Constraint(_) => None,
    };
    let written = pair.map(|side| side.assigned(&constants_of));
    let [below, above] = &written;
    let [subject, supertype] = pair;
    let below = below.as_ref().unwrap_or(subject);
    let above = above.as_ref().unwrap_or(supertype);
    ask([below, above], &pool).map(Some)
}

/// The values of a class whose instances are listed: the members of an enumeration that is
/// their union, and the one instance of the type of `...` and of `NotImplemented`.
fn the_values_of<'py>(
    oracle: &PoolRelations<'py, '_>,
    class: &Bound<'py, PyAny>,
) -> Option<Vec<Bound<'py, PyAny>>> {
    let py = class.py();
    let alone = [py.Ellipsis(), py.NotImplemented()].map(|one| one.into_bound(py));
    let one = alone.into_iter().find(|one| class.is(one.get_type()));
    one.map(|one| vec![one])
        .or_else(|| oracle.enum_members(class))
}

/// Code of the caller's that an atom asks about a value: a predicate, or a class, whose
/// metaclass may answer `isinstance` itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Code {
    Predicate(PredIx),
    Class(ClassIx),
}

impl Code {
    /// The code `atom` names, a class whether it runs any or not.
    fn of(atom: Atom<'_>) -> Option<Self> {
        match atom {
            Atom::Constraint(Constraint::Predicate(at)) => Some(Self::Predicate(*at)),
            Atom::Node(Schema::Instance(at)) => Some(Self::Class(*at)),
            _ => None,
        }
    }

    /// The code `node` names itself, and none its parts do.
    fn at(node: &Schema) -> impl Iterator<Item = Self> + '_ {
        let constraints: &[Constraint] = match node {
            Schema::Refine { constraints, .. } => constraints,
            _ => &[],
        };
        let constraints = constraints.iter().map(Atom::Constraint);
        constraints.chain([Atom::Node(node)]).filter_map(Self::of)
    }
}

/// Code where it stands in one side of a pair, and whether that is under an odd number of
/// the side's complements.
type Place = (Code, bool);

/// The places `side` holds code in.
fn places_of_code(side: &Schema) -> FxHashSet<Place> {
    let mut places = FxHashSet::default();
    let mut pending = vec![(side, false)];
    let mut children = Vec::new();
    while let Some((node, inside)) = pending.pop() {
        places.extend(Code::at(node).map(|code| (code, inside)));
        let inside = inside != matches!(node, Schema::Complement(_));
        pushed_children(node, &mut children);
        pending.extend(children.drain(..).map(|child| (child, inside)));
    }
    places
}

/// The least and the most the code of `pair` may take, given the answers a reading of the
/// pair has of it; code whose answers are no set of values is left out. Beside them, whether
/// two nodes of the pair hold one code, without which no place is on both sides.
///
/// A decider asks a schema of a value in two ways alone: of a constant the pair names,
/// `None` and the members of an enumeration among them (`PoolRelations::leaf_subtype`),
/// and of a text of a pattern it holds (`PoolRelations::strings_admitted`). Of a class that
/// runs code it is told nothing else, neither its order nor its kinds. So code takes at the
/// least the constants it takes, and at the most every value but the ones it refuses. Code
/// that may be asked of a text is left out, and so is a definition's, which is read as it
/// stands.
pub(crate) fn bounds_of_code(
    py: Python<'_>,
    oracle: &PoolRelations<'_, '_>,
    pair: [&Schema; 2],
    literals: &[Py<PyAny>],
    definitions: &[Schema],
) -> (FxHashMap<Code, [Schema; 2]>, bool) {
    let mut left_out = FxHashSet::default();
    let mut running = Vec::new();
    let mut named = BTreeSet::new();
    let mut holds_a_pattern = false;
    for (mut pending, defined) in [(pair.to_vec(), false), (definitions.iter().collect(), true)] {
        while let Some(node) = pending.pop() {
            let is_a_class = matches!(node, Schema::Instance(_));
            if !(is_a_class && an_atom_is_a_fact(oracle, Atom::Node(node))) {
                let code: Vec<Code> = Code::at(node).collect();
                if defined {
                    left_out.extend(code);
                } else if !code.is_empty() {
                    running.push((node, code));
                }
            }
            match node {
                Schema::Refine { constraints, .. } => {
                    holds_a_pattern |= constraints
                        .iter()
                        .any(|constraint| matches!(constraint, Constraint::Regex(_)));
                }
                Schema::Literal(_) | Schema::Instance(_) | Schema::NoneType => {
                    named.insert(node);
                }
                _ => {}
            }
            pushed_children(node, &mut pending);
        }
    }
    if running.is_empty() {
        return (FxHashMap::default(), false);
    }
    let constants = constants_named(py, oracle, named, literals);
    let mut told: FxHashMap<Code, [Vec<Schema>; 2]> = FxHashMap::default();
    let mut repeats = false;
    for (node, code) in running {
        // Asked of no constant and of no text, code tells nothing of what it takes.
        if constants.is_empty() && !holds_a_pattern {
            for code in code {
                repeats |= told.insert(code, Default::default()).is_some();
            }
            continue;
        }
        let most = bounded_by_facts(oracle, node, Polarity::Widen, definitions);
        // A refusal is the code's where nothing else in the node runs any.
        let refuses_alone = || {
            holds_no_other(node, definitions, &|atom| {
                an_atom_is_a_fact(oracle, atom) || Code::of(atom).as_ref() == code.first()
            })
        };
        let answers = answers_at(oracle, [node, &most], &constants, refuses_alone).filter(|_| {
            !holds_a_pattern || Schema::meet([most, Schema::Str]).is_empty_with(oracle, definitions)
        });
        for code in code {
            let Some(answers) = &answers else {
                left_out.insert(code);
                continue;
            };
            repeats |= told.contains_key(&code);
            for (sets, read) in told.entry(code).or_default().iter_mut().zip(answers) {
                sets.extend(read.iter().cloned());
            }
        }
    }
    let bounds = told
        .into_iter()
        .filter(|(code, [takes, refuses])| {
            !left_out.contains(code) && !takes.iter().any(|set| refuses.contains(set))
        })
        .map(|(code, [takes, refuses])| {
            let bounds = [Schema::union(takes), Schema::union(refuses).complement()];
            (code, bounds)
        })
        .collect();
    (bounds, repeats)
}

/// The constants the schemas of `named` hold, each beside the schema it is the whole set of,
/// or one of the two zeros of; `None` for a member of an enumeration, for the one value of
/// `...` and `NotImplemented`'s classes, and for a constant equal to another object
/// ([`a_whole_set`]).
///
/// Each is asked of every node that runs code, so past [`FINITE_VALUES`] none has its set.
fn constants_named<'a, 'py>(
    py: Python<'py>,
    oracle: &PoolRelations<'py, '_>,
    named: BTreeSet<&'a Schema>,
    literals: &[Py<PyAny>],
) -> Vec<(Option<&'a Schema>, Bound<'py, PyAny>)> {
    let mut constants = Vec::new();
    for schema in named {
        let object_at = |at: usize| literals.get(at).map(|object| object.bind(py));
        match schema {
            Schema::NoneType => constants.push((Some(schema), py.None().into_bound(py))),
            Schema::Literal(at) => {
                if let Some(constant) = object_at(at.get()) {
                    match constant_values(py, constant) {
                        Some(all) => {
                            constants.extend(all.into_iter().map(|one| (Some(schema), one)));
                        }
                        None => constants.push((None, constant.clone())),
                    }
                }
            }
            Schema::Instance(at) => {
                if let Some(class) = object_at(at.get()) {
                    let values = the_values_of(oracle, class).into_iter().flatten();
                    constants.extend(values.map(|one| (None, one)));
                }
            }
            _ => {}
        }
    }
    if constants.len() > FINITE_VALUES {
        for (set, _) in &mut constants {
            *set = None;
        }
    }
    constants
}

/// The sets among `constants` that the code `node` names takes, and the ones it refuses where
/// it `refuses_alone`, of the constants within `most`, what the node holds at the most;
/// `None` where one of those says neither.
fn answers_at(
    oracle: &PoolRelations<'_, '_>,
    [node, most]: [&Schema; 2],
    constants: &[(Option<&Schema>, Bound<'_, PyAny>)],
    refuses_alone: impl Fn() -> bool,
) -> Option<[Vec<Schema>; 2]> {
    let [mut takes, mut refuses] = [Vec::new(), Vec::new()];
    for (set, value) in constants {
        if oracle.is_member(most, value) == Some(false) {
            continue;
        }
        let set = (*set)?.clone();
        match oracle.is_member(node, value) {
            Some(true) => takes.push(set),
            Some(false) if refuses_alone() => refuses.push(set),
            _ => return None,
        }
    }
    Some([takes, refuses])
}

/// Whether every atom of `schema` is one `known` takes, through every definition a
/// reference reaches.
fn holds_no_other(
    schema: &Schema,
    definitions: &[Schema],
    known: &impl Fn(Atom<'_>) -> bool,
) -> bool {
    let mut pending: Vec<&Schema> = vec![schema];
    let mut seen = vec![false; definitions.len()];
    while let Some(node) = pending.pop() {
        match node {
            Schema::Refine { constraints, .. } => {
                if !constraints.iter().all(|one| known(Atom::Constraint(one))) {
                    return false;
                }
            }
            Schema::Ref(at) => {
                let Some(slot) = seen.get_mut(at.get()) else {
                    return false;
                };
                if !*slot {
                    *slot = true;
                    match definitions.get(at.get()) {
                        Some(body) => pending.push(body),
                        None => return false,
                    }
                }
            }
            Schema::Literal(_)
            | Schema::Instance(_)
            | Schema::AttrRecord { .. }
            | Schema::SelfRef(_)
                if !known(Atom::Node(node)) =>
            {
                return false;
            }
            _ => {}
        }
        pushed_children(node, &mut pending);
    }
    true
}

/// The schemas `node` holds directly, pushed onto `pending`.
fn pushed_children<'a>(node: &'a Schema, pending: &mut Vec<&'a Schema>) {
    match node {
        Schema::Union(members) | Schema::Intersection(members) => pending.extend(members.iter()),
        Schema::Complement(inner) => pending.push(inner),
        Schema::Refine { base, .. } => pending.push(base),
        Schema::Seq { shape, .. } => {
            pending.extend(shape.prefix.iter());
            pending.extend(shape.tail.as_deref());
        }
        Schema::Coll { element, .. } => pending.push(element),
        Schema::AttrRecord { fields } => {
            pending.extend(fields.iter().map(|attribute| &attribute.schema));
        }
        Schema::KeyedMap { fields, defaults } => {
            pending.extend(fields.iter().map(|field| &field.schema));
            for clause in defaults.iter() {
                pending.push(&clause.key);
                pending.push(&clause.value);
            }
        }
        _ => {}
    }
}

// Needs a live interpreter; compiled and run only under the `interpreter-tests`
// feature, which links an embedded Python.
#[cfg(all(test, feature = "interpreter-tests"))]
mod tests;
