//! Shared fuzz scaffolding: a depth-bounded `Arbitrary` generator that maps raw
//! fuzzer bytes onto the core schema IR, and the sound invariants the targets
//! assert. Indices into the object pool are kept small so distinct atoms
//! collide often enough for the relational checks to bite. The `decision`
//! target holds no pool, and `decision_oracle` draws one ([`World`]) so the
//! rules that read a constant, a bound or a class are reached too. Recursion is
//! capped so a target exercises algebra and decision logic rather than the
//! stack-depth limits, which the adversarial-bounds work measures separately.
//!
//! The targets assert procedure-agnostic *laws* — panic-freedom and relational
//! soundness (reflexivity, top/bottom bounds, equivalence as mutual inclusion) —
//! over the **full** IR, including the opaque fragment (instances, gradual
//! `Any`, recursion) a value oracle cannot model. Value-level denotation
//! preservation is deliberately not re-checked here: it is oracle-tested against
//! an independent membership predicate over the decidable fragment in the core
//! law suite. Duplicating it here would only cover the sub-fragment the fuzzer's
//! wide generator is built to exceed, so the split is intentional, not a gap.

use std::hint::black_box;
use std::sync::Arc;

use arbitrary::{Arbitrary, Result, Unstructured};
use valgebra_core::{
    Attribute, ClassIx, ConstIx, Constraint, DefIx, Field, Guarded, LeafRelations, MapClause,
    NoLeafRelations, OperandIx, PredIx, Relation, Schema, SeqKind, SeqShape,
};

mod world;

pub use world::World;

const NAMES: [&str; 4] = ["a", "b", "c", "d"];
const PATTERNS: [&str; 3] = ["a+", "[0-9]*", "x"];

/// A small pool slot. Deliberately narrow so distinct atoms collide often enough
/// for the relational checks to bite.
///
/// The four index spaces are minted through their own constructors here, exactly
/// as the frontend does: a fuzzer that produced bare integers would be building
/// schemas the frontend cannot, and the laws under test are about the schemas it
/// can.
fn small(u: &mut Unstructured) -> Result<usize> {
    Ok(usize::from(u.arbitrary::<u8>()?) % 3)
}

fn operand(u: &mut Unstructured) -> Result<OperandIx> {
    Ok(OperandIx::new(small(u)?))
}

fn count(u: &mut Unstructured, max: usize) -> Result<usize> {
    Ok(usize::from(u.arbitrary::<u8>()?) % max)
}

fn build_constraint(u: &mut Unstructured) -> Result<Constraint> {
    Ok(match u.arbitrary::<u8>()? % 9 {
        0 => Constraint::Ge(operand(u)?),
        1 => Constraint::Gt(operand(u)?),
        2 => Constraint::Le(operand(u)?),
        3 => Constraint::Lt(operand(u)?),
        4 => Constraint::MinLen(count(u, 8)?),
        5 => Constraint::MaxLen(count(u, 8)?),
        6 => Constraint::MultipleOf(operand(u)?),
        7 => Constraint::Predicate(PredIx::new(small(u)?)),
        _ => Constraint::Regex(PATTERNS[usize::from(u.arbitrary::<u8>()?) % PATTERNS.len()].into()),
    })
}

/// Build one sequence shape: a prefix of up to four element schemas, and a tail
/// on half the draws.
///
/// The generator covers the shape's whole space -- a prefix and an optional
/// repeated tail -- and builds no form the tree does not, so no draw is spent
/// on a language no value could reach.
fn build_shape(u: &mut Unstructured, depth: u32) -> Result<SeqShape> {
    let arity = if depth == 0 || u.is_empty() {
        0
    } else {
        count(u, 4)?
    };
    let element_depth = depth.saturating_sub(1);
    let mut prefix = Vec::with_capacity(arity);
    for _ in 0..arity {
        prefix.push(build_schema(u, element_depth)?);
    }
    let tail = if u.arbitrary::<bool>()? {
        Some(Arc::new(build_schema(u, element_depth)?))
    } else {
        None
    };
    Ok(SeqShape {
        prefix: prefix.into(),
        tail,
    })
}

/// Build one schema from the fuzzer's bytes, bounded by `depth` recursion levels.
pub fn build_schema(u: &mut Unstructured, depth: u32) -> Result<Schema> {
    // Atoms are always reachable; composites only while the depth budget holds.
    // The universe has one arm, not two: `typing.Any` is the top with a spelling
    // the term keeps for `repr`, and a fuzz target reads verdicts, not spellings.
    // `SelfRef` is an atom: it is the marker a builder leaves behind, and every
    // decider declines it rather than descending, so it costs no depth.
    let atoms = 12u8;
    let composites = 8u8;
    let span = if depth == 0 || u.is_empty() {
        atoms
    } else {
        atoms + composites
    };
    Ok(match u.arbitrary::<u8>()? % span {
        0 => Schema::ANYTHING,
        1 => Schema::Nothing,
        2 => Schema::NoneType,
        3 => Schema::Bool,
        4 => Schema::Int,
        5 => Schema::Float,
        6 => Schema::Str,
        7 => Schema::Bytes,
        8 => Schema::Literal(ConstIx::new(small(u)?)),
        9 => Schema::Instance(ClassIx::new(small(u)?)),
        // The marker an unfinished build carries. A finished schema holds none,
        // and the laws must hold of it anyway: every decider is required to
        // decline it, and a rule that answered instead would be answering about
        // a set nothing defines.
        10 => Schema::SelfRef(u.arbitrary::<u64>()? % 4),
        // A back edge into the definitions table. The index is drawn wider than
        // the table is built, so both a reference that resolves and one that
        // does not are reached -- the second being what a decider meets after a
        // pruned build, where the polarity's cut is the answer.
        11 => Schema::Ref(DefIx::new(usize::from(u.arbitrary::<u8>()? % 6))),
        12 => {
            let n = 1 + count(u, 3)?;
            let mut members = Vec::with_capacity(n);
            for _ in 0..n {
                members.push(build_schema(u, depth - 1)?);
            }
            Schema::Union(members.into())
        }
        13 => {
            let n = 1 + count(u, 3)?;
            let mut members = Vec::with_capacity(n);
            for _ in 0..n {
                members.push(build_schema(u, depth - 1)?);
            }
            Schema::Intersection(members.into())
        }
        14 => Schema::Complement(Arc::new(build_schema(u, depth - 1)?)),
        15 => {
            let base = Arc::new(build_schema(u, depth - 1)?);
            let n = count(u, 3)?;
            let mut constraints = Vec::with_capacity(n);
            for _ in 0..n {
                constraints.push(build_constraint(u)?);
            }
            Schema::Refine {
                base,
                constraints: constraints.into(),
            }
        }
        16 => Schema::set(build_schema(u, depth - 1)?),
        17 => Schema::frozen_set(build_schema(u, depth - 1)?),
        18 => Schema::Seq {
            container: if u.arbitrary()? {
                SeqKind::List
            } else {
                SeqKind::Tuple
            },
            shape: build_shape(u, depth - 1)?,
        },
        19 => {
            // Unique field names are a caller invariant the frontend guarantees
            // (a record's fields come from a Python type-hints dict, keyed by
            // name), and the decision procedures assert it. Drop a field whose
            // name a sibling already took, while still consuming its schema bytes
            // so the byte-to-IR mapping stays total and deterministic.
            let nf = count(u, 3)?;
            let mut fields: Vec<Field> = Vec::with_capacity(nf);
            for _ in 0..nf {
                let name = NAMES[usize::from(u.arbitrary::<u8>()?) % NAMES.len()];
                let schema = build_schema(u, depth - 1)?;
                let required = u.arbitrary()?;
                if fields.iter().any(|f| &*f.name == name) {
                    continue;
                }
                fields.push(Field {
                    name: name.into(),
                    schema,
                    required,
                });
            }
            let nd = count(u, 3)?;
            let mut defaults = Vec::with_capacity(nd);
            for _ in 0..nd {
                defaults.push(MapClause {
                    key: build_schema(u, depth - 1)?,
                    value: build_schema(u, depth - 1)?,
                });
            }
            Schema::KeyedMap {
                fields: fields.into(),
                defaults: defaults.into(),
            }
        }
        _ => {
            // The record of attributes, which is half of what a class with
            // declared fields means. It is drawn on its own rather than only
            // inside the meet the frontend builds, because the split exists so
            // each half is a set the rules know -- and a half only ever seen
            // beside the other is a half nothing tests.
            let n = count(u, 3)?;
            let mut fields: Vec<Attribute> = Vec::with_capacity(n);
            for _ in 0..n {
                let name = NAMES[usize::from(u.arbitrary::<u8>()?) % NAMES.len()];
                let schema = build_schema(u, depth - 1)?;
                if fields.iter().any(|f| &*f.name == name) {
                    continue;
                }
                fields.push(Attribute {
                    name: name.into(),
                    schema,
                });
            }
            Schema::AttrRecord {
                fields: fields.into(),
            }
        }
    })
}

/// One fuzzer-built schema (depth 5).
#[derive(Debug)]
pub struct SchemaPlan(pub Schema);

impl<'a> Arbitrary<'a> for SchemaPlan {
    fn arbitrary(u: &mut Unstructured<'a>) -> Result<Self> {
        Ok(Self(build_schema(u, 5)?))
    }
}

/// A pair of fuzzer-built schemas, and the definitions a reference in them
/// names.
///
/// The table comes first, because a `Ref` is an index into it and a schema
/// drawn without one can only carry references that resolve to nothing. Both
/// are worth reaching -- an unresolvable reference is what a decider meets
/// after a pruned build -- so the table is small and the indices are drawn
/// wider than it, which produces both.
#[derive(Debug)]
pub struct SchemaPair(pub Schema, pub Schema, pub Vec<Schema>);

impl<'a> Arbitrary<'a> for SchemaPair {
    fn arbitrary(u: &mut Unstructured<'a>) -> Result<Self> {
        let n = count(u, 3)?;
        let mut defs = Vec::with_capacity(n);
        for _ in 0..n {
            defs.push(build_schema(u, 2)?);
        }
        Ok(Self(build_schema(u, 4)?, build_schema(u, 4)?, defs))
    }
}

/// A [`SchemaPair`] and the [`World`] its pool indices name.
///
/// The pair is drawn first and the world from what is left, so an input the
/// `decision` target reads builds the same two schemas here: its seeds are
/// this target's seeds too, and a world drawn from an exhausted input is the
/// one every byte zero names rather than a refusal.
#[derive(Debug)]
pub struct WorldPair(pub SchemaPair, pub World);

impl<'a> Arbitrary<'a> for WorldPair {
    fn arbitrary(u: &mut Unstructured<'a>) -> Result<Self> {
        Ok(Self(SchemaPair::arbitrary(u)?, World::arbitrary(u)?))
    }
}

/// [`check_relations`]' laws under an oracle that answers, and the one law
/// between two oracles.
///
/// A proof or a refutation reached knowing nothing of the pool holds of every
/// pool, this world's among them, so the decision asked the same question
/// with and without the world never answers it both ways. That is soundness
/// read across the rules the blind oracle cannot reach: a refutation the
/// literal table or a class reading gives is checked against every answer
/// the rest of the decision gives without them.
pub fn check_relations_in(a: &Schema, b: &Schema, defs: &[Schema], world: &World) {
    let seeing = |sub: &Schema, sup: &Schema| sub.subtype_relation_under(sup, world, defs);
    if !every_definition_is_contractive(defs) {
        // Asked and kept from the optimizer, so a panic is still found.
        for (sub, sup) in [(a, b), (b, a), (a, a)] {
            black_box(seeing(sub, sup));
            black_box(sub.subtype_relation_under(sup, &NoLeafRelations, defs));
            black_box(sub.is_equivalent_under(sup, world, defs));
        }
        black_box(a.is_empty_with(world, defs));
        return;
    }
    let below = |sub: &Schema, sup: &Schema| seeing(sub, sup).holds();
    assert!(below(a, a), "subtyping not reflexive on {a:?} in {world:?}");
    assert!(
        a.is_equivalent_under(a, world, defs),
        "equivalence not reflexive on {a:?} in {world:?}"
    );
    assert!(
        below(a, &Schema::ANYTHING),
        "{a:?} not below the top in {world:?}"
    );
    assert!(
        below(&Schema::Nothing, a),
        "bottom not below {a:?} in {world:?}"
    );
    if a.is_empty_with(world, defs) {
        assert!(below(a, b), "empty {a:?} not below {b:?} in {world:?}");
    }
    if !names_no_definition(a, defs)
        && Schema::Complement(Arc::new(b.clone())).is_empty_with(world, defs)
    {
        assert!(below(a, b), "{a:?} not below universal {b:?} in {world:?}");
    }
    // Each relation is asked once and read twice: for the order laws here,
    // and against the blind answer below. A query that lowers a schema
    // naming a constant is the dear one, and it is the one this target is for.
    let (ab, ba) = (seeing(a, b), seeing(b, a));
    let (sub_ab, sub_ba) = (ab.holds(), ba.holds());
    if a.is_equivalent_under(b, world, defs) {
        assert!(
            sub_ab && sub_ba,
            "equivalent {a:?} and {b:?} are not mutually included in {world:?}"
        );
    }
    if sub_ab && sub_ba {
        assert!(
            a.is_equivalent_under(b, world, defs),
            "mutually included {a:?} and {b:?} are not equivalent in {world:?}"
        );
    }
    let nothing = Schema::Nothing;
    for (sub, sup, seen) in [(a, b, ab), (b, a, ba), (a, &nothing, seeing(a, &nothing))] {
        let blind = sub.subtype_relation_under(sup, &NoLeafRelations, defs);
        assert!(
            !matches!(
                (blind, seen),
                (Relation::Holds, Relation::Fails) | (Relation::Fails, Relation::Holds)
            ),
            "{sub:?} <= {sup:?} is {blind:?} blind and {seen:?} in {world:?}"
        );
    }
    if !names_no_definition(a, defs) && !names_no_definition(b, defs) {
        check_the_order_s_characterizations(a, b, world, defs);
    }
}

/// Whether a reference beneath `schema` names a definition the table does not hold,
/// which denotes no set, so no law of sets is about it. The generator draws them,
/// and the relations are held to run over them without a panic all the same.
fn names_no_definition(schema: &Schema, defs: &[Schema]) -> bool {
    let beneath = |schema: &Schema| names_no_definition(schema, defs);
    match schema {
        Schema::Ref(at) => at.get() >= defs.len(),
        Schema::Union(members) | Schema::Intersection(members) => members.iter().any(beneath),
        Schema::Complement(inner) => beneath(inner),
        Schema::Refine { base, .. } => beneath(base),
        Schema::Coll { element, .. } => beneath(element),
        Schema::Seq { shape, .. } => {
            shape.prefix.iter().any(beneath) || shape.tail.as_deref().is_some_and(beneath)
        }
        Schema::KeyedMap { fields, defaults } => {
            fields.iter().any(|field| beneath(&field.schema))
                || defaults
                    .iter()
                    .any(|clause| beneath(&clause.key) || beneath(&clause.value))
        }
        Schema::AttrRecord { fields } => fields.iter().any(|field| beneath(&field.schema)),
        _ => false,
    }
}

/// Whether every definition in the table is contractive: each reference to it,
/// in its own body or in another's, sits under a structural constructor.
///
/// A table that is not -- `d0 = d0`, or two definitions naming each other with
/// no constructor between -- has no fixpoint or more than one, and the types a
/// theory of recursion reasons about are contractive by definition
/// [LN26, Def. 2.1], and an equation system that is not is rejected rather than
/// read [LN26, §4.7]. Every producer of a table rejects one too (`recursive` and a
/// PEP 695 alias ask `Schema::occurs_unguarded_under`), so no law of sets is
/// about it: the emptiness and the inclusion the rules give it can disagree
/// without either being wrong. The generator draws such tables all the same,
/// and the checks ask the relations over them for panic-freedom alone.
fn every_definition_is_contractive(defs: &[Schema]) -> bool {
    defs.iter()
        .enumerate()
        .all(|(at, body)| !body.occurs_unguarded_under(DefIx::new(at), Guarded::No, defs))
}

/// Sound relational invariants any subtype/equivalence/emptiness procedure must
/// satisfy. A violation is a defect, not conservatism.
pub fn check_relations(a: &Schema, b: &Schema, defs: &[Schema]) {
    if !every_definition_is_contractive(defs) {
        // Asked and kept from the optimizer, so a panic is still found.
        for (sub, sup) in [(a, b), (b, a), (a, a)] {
            black_box(sub.is_subtype_of_under(sup, &NoLeafRelations, defs));
            black_box(sub.is_equivalent_under(sup, &NoLeafRelations, defs));
        }
        black_box(a.is_empty_under(defs));
        return;
    }
    // Reflexivity of the order and the equivalence it induces.
    assert!(
        a.is_subtype_of_under(a, &NoLeafRelations, defs),
        "subtyping not reflexive on {a:?}"
    );
    assert!(
        a.is_equivalent_under(a, &NoLeafRelations, defs),
        "equivalence not reflexive on {a:?}"
    );
    // Top and bottom bound every schema. Stated over the ATOMS...
    assert!(
        a.is_subtype_of_under(&Schema::ANYTHING, &NoLeafRelations, defs),
        "{a:?} not below the top"
    );
    assert!(
        Schema::Nothing.is_subtype_of_under(a, &NoLeafRelations, defs),
        "bottom not below {a:?}"
    );
    // ...and over the PROPERTY, which is the law the atoms are only one case of.
    //
    // Written over the atoms alone this pair confirms the syntactic rule using
    // the syntactic rule: `Nothing` is hardcoded on the left, so a schema that
    // denotes the empty set without being spelled `Nothing` is never the
    // subject, however long the fuzzer runs. Both sides are generated below, so
    // a canceling intersection and an uninhabited record are reached -- and
    // they are common in this generator's space, not rare.
    if a.is_empty_under(defs) {
        assert!(
            a.is_subtype_of_under(b, &NoLeafRelations, defs),
            "empty {a:?} not below {b:?}: the empty set is a subset of every set"
        );
    }
    if !names_no_definition(a, defs) && Schema::Complement(Arc::new(b.clone())).is_empty_under(defs)
    {
        assert!(
            a.is_subtype_of_under(b, &NoLeafRelations, defs),
            "{a:?} not below universal {b:?}: every set is a subset of the universe"
        );
    }
    // Equivalence is exactly mutual inclusion.
    let sub_ab = a.is_subtype_of_under(b, &NoLeafRelations, defs);
    let sub_ba = b.is_subtype_of_under(a, &NoLeafRelations, defs);
    if a.is_equivalent_under(b, &NoLeafRelations, defs) {
        assert!(
            sub_ab && sub_ba,
            "equivalent {a:?} and {b:?} are not mutually included"
        );
    }
    if sub_ab && sub_ba {
        assert!(
            a.is_equivalent_under(b, &NoLeafRelations, defs),
            "mutually included {a:?} and {b:?} are not equivalent"
        );
    }
    if !names_no_definition(a, defs) && !names_no_definition(b, defs) {
        check_the_order_s_characterizations(a, b, &NoLeafRelations, defs);
    }
}

/// The order of a Boolean algebra stated five ways, each asked of the decision.
///
/// `a <= b` holds exactly where `~b <= ~a`, where `a & ~b` is empty, where
/// `a <= a & b` and where `a | b <= b`; and `a & b` is empty exactly where
/// `a <= ~b`. Each pair is one question of sets spelled twice, and the two
/// spellings reach different rules: a meet on the left, a union on the left, a
/// complement on either side, emptiness. A sound decision may decline either
/// spelling. It never proves one and refutes the other.
fn check_the_order_s_characterizations(
    a: &Schema,
    b: &Schema,
    oracle: &dyn LeafRelations,
    defs: &[Schema],
) {
    let relation = |sub: &Schema, sup: &Schema| sub.subtype_relation_under(sup, oracle, defs);
    let opposite = |x: Relation, y: Relation| {
        matches!(
            (x, y),
            (Relation::Holds, Relation::Fails) | (Relation::Fails, Relation::Holds)
        )
    };
    let not = |s: &Schema| s.clone().complement();
    let ab = relation(a, b);
    let spellings = [
        ("~b <= ~a", relation(&not(b), &not(a))),
        (
            "a & ~b <= nothing",
            relation(
                &Schema::meet_within([a.clone(), not(b)], defs),
                &Schema::Nothing,
            ),
        ),
        (
            "a <= a & b",
            relation(a, &Schema::meet_within([a.clone(), b.clone()], defs)),
        ),
        (
            "a | b <= b",
            relation(&Schema::union_within([a.clone(), b.clone()], defs), b),
        ),
    ];
    for (spelled, other) in spellings {
        assert!(
            !opposite(ab, other),
            "a <= b is {ab:?} and {spelled} is {other:?}, a = {a:?}, b = {b:?}"
        );
    }
    let disjoint = relation(
        &Schema::meet_within([a.clone(), b.clone()], defs),
        &Schema::Nothing,
    );
    let below_the_complement = relation(a, &not(b));
    assert!(
        !opposite(disjoint, below_the_complement),
        "a & b <= nothing is {disjoint:?} and a <= ~b is {below_the_complement:?}, a = {a:?}, b = {b:?}"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every record the generator emits has unique field names, the caller
    /// invariant the decision procedures assert. Walking a wide range of byte
    /// inputs covers nested records and the records nested inside catch-all
    /// clauses, the shapes the live crash seed exercises.
    fn assert_unique_field_names(schema: &Schema) {
        // Both record nodes, because both carry fields and the caller
        // invariant is about fields. An attribute record is the half of a
        // class that holds them, and a walk reading only the keyed map lets
        // the generator emit a duplicate there and call the invariant held.
        fn unique<'f>(fields: impl Iterator<Item = (&'f str, &'f Schema)>, schema: &Schema) {
            let mut seen = std::collections::HashSet::new();
            for (name, held) in fields {
                assert!(
                    seen.insert(name),
                    "duplicate field name {name:?} in {schema:?}"
                );
                assert_unique_field_names(held);
            }
        }
        match schema {
            Schema::AttrRecord { fields } => {
                unique(fields.iter().map(|f| (&*f.name, &f.schema)), schema);
            }
            Schema::KeyedMap { fields, defaults } => {
                unique(fields.iter().map(|f| (&*f.name, &f.schema)), schema);
                for clause in defaults.iter() {
                    assert_unique_field_names(&clause.key);
                    assert_unique_field_names(&clause.value);
                }
            }
            Schema::Union(members) | Schema::Intersection(members) => {
                members.iter().for_each(assert_unique_field_names);
            }
            Schema::Complement(inner)
            | Schema::Coll { element: inner, .. }
            | Schema::Refine { base: inner, .. } => assert_unique_field_names(inner),
            Schema::Seq { shape, .. } => {
                for element in shape.prefix.iter().chain(shape.tail.as_deref()) {
                    assert_unique_field_names(element);
                }
            }
            _ => {}
        }
    }

    /// A table with no fixpoint is asked the relations and no law. Over
    /// `d0 = d0` the rules read `~d0` as empty and as the universe at once, and
    /// not below `int`: the emptiness law would report that as a defect where
    /// no set is there to be wrong about.
    #[test]
    fn a_table_with_no_fixpoint_is_asked_no_law() {
        let first = || Schema::Ref(DefIx::new(0));
        let not_first = || Schema::Complement(Arc::new(first()));
        let itself = vec![first()];
        let each_other = vec![Schema::Ref(DefIx::new(1)), first()];
        let world = World::arbitrary(&mut Unstructured::new(&[])).expect("the zero world");
        for defs in [&itself, &each_other] {
            assert!(!every_definition_is_contractive(defs));
            for (a, b) in [
                (not_first(), Schema::Int),
                (Schema::Int, not_first()),
                (first(), first()),
            ] {
                check_relations(&a, &b, defs);
                check_relations_in(&a, &b, defs, &world);
            }
        }
        let guarded = vec![Schema::list(SeqShape::homogeneous(first()))];
        assert!(every_definition_is_contractive(&guarded));
    }

    #[test]
    fn generator_records_have_unique_field_names() {
        // A spread of byte fills drives the generator down different branches;
        // 0xe3-heavy fills mirror the live crash seed that first tripped this.
        for fill in [0x00u8, 0x01, 0x1f, 0x31, 0x9a, 0xb7, 0xe3, 0xff] {
            for len in [4usize, 16, 64, 256, 1024] {
                let bytes = vec![fill; len];
                let mut u = Unstructured::new(&bytes);
                while let Ok(schema) = build_schema(&mut u, 4) {
                    assert_unique_field_names(&schema);
                    if u.is_empty() {
                        break;
                    }
                }
            }
        }
    }
}
