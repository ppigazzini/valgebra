//! A relation from finitely many values, read value by value.
//!
//! `t ⊆ s` holds exactly where no value of `t` lies outside `s` [FCB08, §4.1],
//! so a subject of finitely many values is related by the membership of each:
//! a value outside refutes the pair, and every value inside proves it. The
//! relation asks this where the rules decline, before the readings past them,
//! of a subject built from constants -- a literal, `None`, `bool`, and fixed
//! sequences, closed records and unions of them -- the shape a translation from
//! JSON Schema writes for `const` and `enum`.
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
//! A refutation asks less. A value of `t` outside `s` is one whatever a predicate
//! of either answers, where it is in `t` with that predicate refusing every value
//! and outside `s` with it taking every one. So a pair holding such code is read at
//! its bounds, which hold none of it ([`bounded_by_facts`]), and a value found there
//! refutes the pair.

use std::cell::RefCell;

use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};
use rustc_hash::{FxHashMap, FxHashSet};
use valgebra_core::{
    Atom, Constraint, DefIx, Field, LeafRelations as _, Polarity, PredIx, Relation, Schema, SeqKind,
};

use crate::oracle::{PoolRelations, is_exact_rational};

/// The values a subject may hold for this reading to enumerate them.
///
/// **This bound is cost.** Each value is built as a Python object and walked
/// through the supertype, where the deciders spend no step: a `const` of a
/// translation from JSON Schema is one value, an `enum` a handful, and a fixed
/// sequence of choices multiplies them.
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
        // A sequence of one item schema met with a length bound fixing its
        // length: the spelling a translation from JSON Schema writes for an
        // array constant, `list[X] & Annotated[list[Any], Len(n, n)]`.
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

/// The answer of a pair read where its predicates make its difference the most it can be
/// and the least; `None` where the two leave it open.
///
/// A decider knows which predicate it reads and nothing of what it takes, as a type
/// variable is read, so an inclusion it proves holds under every assignment of sets to
/// them [CX11, (7)], and one it refutes fails under every assignment. A difference is empty
/// under every one only where it is with each predicate that grows it taking every value
/// and each that shrinks it taking none [LN26, §5.1], and no assignment leaves it more than
/// that one, or less than the one the other way round. So a pair that holds at the most
/// holds, one that fails at the least fails, and one that fails at the most and holds at
/// the least is one no reading decides, `Unknown` with nothing more asked.
///
/// A predicate that grows the difference in one place and shrinks it in another takes every
/// value at the first and none at the second, which are then two assignments and no bounds:
/// a pair they part is `Unknown` all the same, and one they do not is left open.
///
/// Neither pair holds one of those predicates, so the rules and the values mostly answer
/// it, for less than the readings past the rules spend to decline the pair as it stands. A
/// pair that holds at the least and is open at the most is asked past the rules there, by the
/// readings that may refute it ([`Schema::relation_past_the_rules`]): a refutation ends the
/// question, where a proof is mostly one the pair's own readings reach. A predicate a decider
/// may ask of a value is no variable and stays as it is ([`opaque_predicates`]). `by_values`
/// reads a pair by its values, where the rules decline it.
pub(crate) fn read_at_its_predicates_bounds(
    py: Python<'_>,
    oracle: &PoolRelations<'_, '_>,
    pair: [&Schema; 2],
    literals: &[Py<PyAny>],
    definitions: &[Schema],
    by_values: impl Fn(&Schema, &Schema) -> PyResult<Relation>,
) -> PyResult<Option<Relation>> {
    let opaque = opaque_predicates(py, oracle, pair, literals, definitions);
    if opaque.is_empty() {
        return Ok(None);
    }
    let [grow, shrink] = standing_in_the_difference(pair, &opaque);
    let are_bounds = grow.is_disjoint(&shrink);
    let pair_at = |the_most: bool| {
        let takes_all = |atom: Atom<'_>| match atom {
            Atom::Constraint(Constraint::Predicate(at)) if opaque.contains(at) => {
                Some(grow.contains(at) == the_most)
            }
            _ => None,
        };
        pair.map(|side| side.assigned(&takes_all).unwrap_or_else(|| side.clone()))
    };
    let answer_of = |[below, above]: &[Schema; 2]| {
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
    let at_the_least = answer_of(&pair_at(false))?;
    if are_bounds && at_the_least == Relation::Fails {
        return Ok(Some(Relation::Fails));
    }
    let widest = pair_at(true);
    let at_the_most = answer_of(&widest)?;
    let at_the_most = match (at_the_least, at_the_most) {
        (Relation::Holds, Relation::Unknown) => {
            let [below, above] = &widest;
            oracle.answer(below.relation_past_the_rules(above, oracle, definitions))?
        }
        (_, read) => read,
    };
    Ok(match (at_the_least, at_the_most) {
        (_, Relation::Holds) if are_bounds => Some(Relation::Holds),
        (Relation::Holds, Relation::Fails) | (Relation::Fails, Relation::Holds) => {
            Some(Relation::Unknown)
        }
        _ => None,
    })
}

/// The predicates of `opaque` that grow the difference of `pair`, `subject ∧ ¬supertype`,
/// as they take more values, and those that shrink it: the ones standing in it under an
/// even number of complements, and under an odd number. One may stand both ways.
fn standing_in_the_difference(
    [subject, supertype]: [&Schema; 2],
    opaque: &FxHashSet<PredIx>,
) -> [FxHashSet<PredIx>; 2] {
    let [mut grow, mut shrink] = [FxHashSet::default(), FxHashSet::default()];
    let mut pending = vec![(subject, true), (supertype, false)];
    let mut children = Vec::new();
    while let Some((node, grows)) = pending.pop() {
        if let Schema::Refine { constraints, .. } = node {
            let standing = if grows { &mut grow } else { &mut shrink };
            standing.extend(predicates_of(constraints).filter(|at| opaque.contains(at)));
        }
        let grows = grows != matches!(node, Schema::Complement(_));
        pushed_children(node, &mut children);
        pending.extend(children.drain(..).map(|child| (child, grows)));
    }
    [grow, shrink]
}

/// The predicates of `pair` no reading of it asks of a value, so that a decider knows
/// which one each is and nothing of what it takes.
///
/// A decider asks a schema of a value in two ways alone: of a constant the pair names,
/// `None` and the members of an enumeration among them (`PoolRelations::leaf_subtype`),
/// and of a text of a pattern it holds (`PoolRelations::strings_admitted`). So a
/// predicate is opaque where each refinement holding it, whatever its code answers, takes
/// none of those constants, and no text where the pair holds a pattern. One a definition
/// holds is left out, since a definition is read as it stands.
pub(crate) fn opaque_predicates(
    py: Python<'_>,
    oracle: &PoolRelations<'_, '_>,
    pair: [&Schema; 2],
    literals: &[Py<PyAny>],
    definitions: &[Schema],
) -> FxHashSet<PredIx> {
    let mut asked = FxHashSet::default();
    let mut refined = Vec::new();
    let mut named = Vec::new();
    let mut holds_a_pattern = false;
    for (mut pending, defined) in [(pair.to_vec(), false), (definitions.iter().collect(), true)] {
        while let Some(node) = pending.pop() {
            match node {
                Schema::Refine { constraints, .. } => {
                    holds_a_pattern |= constraints
                        .iter()
                        .any(|constraint| matches!(constraint, Constraint::Regex(_)));
                    if defined {
                        asked.extend(predicates_of(constraints));
                    } else if predicates_of(constraints).next().is_some() {
                        refined.push((node, constraints));
                    }
                }
                Schema::Literal(_) | Schema::Instance(_) => named.push(node),
                _ => {}
            }
            pushed_children(node, &mut pending);
        }
    }
    if refined.is_empty() {
        return FxHashSet::default();
    }
    let mut constants: Vec<Bound<'_, PyAny>> = vec![
        py.None().into_bound(py),
        py.Ellipsis().into_bound(py),
        py.NotImplemented().into_bound(py),
    ];
    for node in named {
        match node {
            Schema::Literal(at) => {
                constants.extend(literals.get(at.get()).map(|one| one.bind(py).clone()));
            }
            Schema::Instance(at) => {
                let class = literals.get(at.get()).map(|class| class.bind(py));
                let members = class.and_then(|class| oracle.enum_members(class));
                constants.extend(members.into_iter().flatten());
            }
            _ => {}
        }
    }
    let mut opaque = FxHashSet::default();
    for (node, constraints) in refined {
        let most = bounded_by_facts(oracle, node, Polarity::Widen, definitions);
        let is_asked = constants
            .iter()
            .any(|constant| oracle.is_member(&most, constant) != Some(false))
            || (holds_a_pattern
                && !Schema::meet([most, Schema::Str]).is_empty_with(oracle, definitions));
        if is_asked {
            asked.extend(predicates_of(constraints));
        } else {
            opaque.extend(predicates_of(constraints));
        }
    }
    opaque.retain(|at| !asked.contains(at));
    opaque
}

/// The predicates among `constraints`.
fn predicates_of(constraints: &[Constraint]) -> impl Iterator<Item = PredIx> + '_ {
    constraints
        .iter()
        .filter_map(|constraint| match constraint {
            Constraint::Predicate(at) => Some(*at),
            _ => None,
        })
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
