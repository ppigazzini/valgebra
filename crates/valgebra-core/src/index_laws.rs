use std::sync::Arc;

use super::*;
use proptest::prelude::*;

/// One past the highest pool index the generator uses, so an interning table
/// over `0..POOL_LEN` covers every index a generated schema holds. `remap`
/// asserts that coverage in debug, so a table shorter than this fails the
/// test rather than silently keeping an index.
const POOL_LEN: usize = 8;

/// The largest shift the laws compose, small enough that two of them stay
/// far from overflowing and large enough to move every index off its slot.
const MAX_SHIFT: usize = 8;

fn field(schema: Schema) -> Field {
    Field {
        name: "f".into(),
        schema,
        required: true,
    }
}

fn attribute(schema: Schema) -> Attribute {
    Attribute {
        name: "f".into(),
        schema,
    }
}

/// Every index-carrying node, under every structural node that has to pass a
/// remap to its children.
fn indexed_schema() -> impl Strategy<Value = Schema> {
    let leaf = prop_oneof![
        Just(Schema::Int),
        Just(Schema::Literal(ConstIx::new(0))),
        Just(Schema::Literal(ConstIx::new(2))),
        Just(Schema::Instance(ClassIx::new(1))),
        Just(Schema::Ref(DefIx::new(0))),
        Just(Schema::Ref(DefIx::new(3))),
        // Not a pool index: a self-reference token names a `recursive`
        // definition being built, so no shift may touch it.
        Just(Schema::SelfRef(7)),
    ];
    leaf.prop_recursive(4, 48, 3, |inner| {
        prop_oneof![
            inner.clone().prop_map(Schema::set),
            inner.clone().prop_map(Schema::frozen_set),
            inner.clone().prop_map(|s| Schema::Complement(Arc::new(s))),
            proptest::collection::vec(inner.clone(), 1..3).prop_map(|m| Schema::Union(m.into())),
            proptest::collection::vec(inner.clone(), 1..3)
                .prop_map(|m| Schema::Intersection(m.into())),
            inner
                .clone()
                .prop_map(|s| Schema::list(SeqShape::homogeneous(s))),
            (inner.clone(), inner.clone())
                .prop_map(|(a, b)| Schema::tuple(SeqShape::prefix_tail([a], b))),
            proptest::collection::vec(inner.clone(), 0..3)
                .prop_map(|elements| Schema::list(SeqShape::fixed(elements))),
            (inner.clone(), inner.clone())
                .prop_map(|(key, value)| Schema::mapping(MapClause { key, value })),
            inner
                .clone()
                .prop_map(|s| Schema::record(vec![field(s)], Openness::Closed)),
            inner.clone().prop_map(|s| Schema::AttrRecord {
                fields: vec![attribute(s)].into(),
            }),
            inner.prop_map(|s| Schema::Refine {
                base: Arc::new(s),
                constraints: vec![
                    Constraint::Ge(OperandIx::new(5)),
                    Constraint::MultipleOf(OperandIx::new(5)),
                    Constraint::Predicate(PredIx::new(6)),
                    // Neither is a pool index; both must survive untouched.
                    Constraint::MinLen(1),
                    Constraint::Regex("x".to_owned()),
                ]
                .into(),
            }),
        ]
    })
}

/// The same leaves under constructors that leave a set **canonical**, which is
/// what the law below is about: a join or a meet built by hand may hold its
/// members in any order, and only one built by `union` or `meet` promises the
/// order a reader may search. A refinement's constraints and a map's clauses
/// are sets ordered by a key that reads a pool slot too, so they are drawn
/// through `refine` and `keyed_map`.
fn canonical_indexed_schema() -> impl Strategy<Value = Schema> {
    let leaf = prop_oneof![
        Just(Schema::Str),
        Just(Schema::Literal(ConstIx::new(0))),
        Just(Schema::Literal(ConstIx::new(1))),
        Just(Schema::Literal(ConstIx::new(2))),
        Just(Schema::Literal(ConstIx::new(3))),
        Just(Schema::Instance(ClassIx::new(1))),
    ];
    leaf.prop_recursive(3, 24, 3, |inner| {
        prop_oneof![
            proptest::collection::vec(inner.clone(), 1..4).prop_map(Schema::union),
            proptest::collection::vec(inner.clone(), 1..4).prop_map(Schema::meet),
            inner
                .clone()
                .prop_map(|s| Schema::list(SeqShape::homogeneous(s))),
            inner
                .clone()
                .prop_map(|s| Schema::record(vec![field(s)], Openness::Closed)),
            inner.clone().prop_map(|s| Schema::refine(
                s,
                vec![
                    Constraint::Ge(OperandIx::new(0)),
                    Constraint::Ge(OperandIx::new(2)),
                    Constraint::MultipleOf(OperandIx::new(3)),
                ],
            )),
            (inner.clone(), inner).prop_map(|(first, second)| Schema::keyed_map(
                Vec::new(),
                vec![
                    MapClause::of(Schema::Literal(ConstIx::new(0)), first),
                    MapClause::of(Schema::Literal(ConstIx::new(3)), second),
                ],
            )),
        ]
    })
}

/// The definitions [`merging`] sends each of four to, the first three to one.
const MERGED: [usize; 4] = [0, 0, 0, 3];

/// Four definitions, each a list of itself.
fn four_definitions() -> Vec<Schema> {
    (0..4)
        .map(|at| Schema::list(SeqShape::homogeneous(Schema::Ref(DefIx::new(at)))))
        .collect()
}

/// A schema over four definitions, as the constructors build it, beside the one they build
/// where each reference names what [`MERGED`] sends it to.
fn merging() -> impl Strategy<Value = (Schema, Schema)> {
    type Pair = (Schema, Schema);
    fn both(pair: Pair, build: impl Fn(Schema) -> Schema) -> Pair {
        (build(pair.0), build(pair.1))
    }
    let set = |build: fn(Vec<Schema>, &[Schema]) -> Schema| {
        move |members: Vec<Pair>| {
            let (apart, merged) = members.into_iter().unzip();
            let defs = four_definitions();
            (build(apart, &defs), build(merged, &defs))
        }
    };
    let reference = |at: usize| Schema::Ref(DefIx::new(at));
    let leaf = prop_oneof![
        1 => Just((Schema::Str, Schema::Str)),
        4 => (0..4_usize).prop_map(move |at| (reference(at), reference(MERGED[at]))),
    ];
    leaf.prop_recursive(4, 24, 3, move |inner| {
        let members = || proptest::collection::vec(inner.clone(), 1..4);
        prop_oneof![
            members().prop_map(set(Schema::union_within)),
            members().prop_map(set(Schema::meet_within)),
            inner.clone().prop_map(|one| both(one, Schema::complement)),
            inner
                .clone()
                .prop_map(|one| both(one, |one| Schema::list(SeqShape::homogeneous(one)))),
            inner.clone().prop_map(|one| both(one, |one| Schema::record(
                vec![field(one)],
                Openness::Closed
            ))),
            (inner.clone(), 0..3_usize).prop_map(|(one, least)| both(one, |one| {
                Schema::refine(one, vec![Constraint::MinLen(least)])
            })),
        ]
    })
}

/// The interning table that reverses the pool: slot `i` becomes `n - 1 - i`.
///
/// The table two validators produce when one wrote its constants in the other's
/// reverse order, and the one that puts a canonical member list out of order
/// where a shift cannot.
fn reversing_table(n: usize) -> Vec<usize> {
    (0..n).rev().collect()
}

/// Whether every set under `schema` -- a join's or a meet's members, a
/// refinement's constraints, a map's clauses -- is sorted and distinct, the
/// order the constructors leave and a search may rely on.
fn sets_are_canonical(schema: &Schema) -> bool {
    let this = match schema {
        Schema::Union(members) | Schema::Intersection(members) => {
            members.windows(2).all(|pair| pair[0] < pair[1])
        }
        Schema::Refine { constraints, .. } => constraints.windows(2).all(|pair| pair[0] < pair[1]),
        Schema::KeyedMap { defaults, .. } => defaults.windows(2).all(|pair| pair[0] < pair[1]),
        _ => true,
    };
    this && schema.children().all(sets_are_canonical)
}

/// The pool and definition indices under `schema`, each as a **set**: sorted
/// and distinct.
///
/// A set rather than the sequence the walk meets them in, because a join's or
/// a meet's members are a set and a remap that renumbers them puts them back
/// in canonical order -- so two indices that were neighbors may not be after.
/// The laws below ask whether every index moved and by how much, which the
/// set answers as well as the sequence would: an index that stood still keeps
/// a value the image of a shift by one or more does not hold.
fn index_sets(schema: &Schema) -> (Vec<usize>, Vec<usize>) {
    let (mut pool, mut defs) = (Vec::new(), Vec::new());
    indices(schema, &mut pool, &mut defs);
    pool.sort_unstable();
    pool.dedup();
    defs.sort_unstable();
    defs.dedup();
    (pool, defs)
}

/// `values` sent through `f`, as the set they become.
fn image(values: &[usize], f: impl Fn(usize) -> usize) -> Vec<usize> {
    let mut sent: Vec<usize> = values.iter().map(|value| f(*value)).collect();
    sent.sort_unstable();
    sent.dedup();
    sent
}

/// The interning table that sends every pool slot `by` places along, so
/// reindexing through it is a shift and the two operations are comparable.
fn shift_table(by: usize) -> Vec<usize> {
    (0..POOL_LEN).map(|slot| slot + by).collect()
}

/// Every pool index the schema holds, in traversal order, and every
/// definitions index beside it.
///
/// This is a **second, independent** enumeration of the payload sites,
/// written here rather than reached for in the IR on purpose: a law that
/// collects the sites the way the remap visits them cannot notice a site
/// neither of them visits. The compiler holds it complete — the match takes no
/// wildcard, so a new variant stops the tests compiling until its payloads are
/// declared here too.
fn indices(schema: &Schema, pool: &mut Vec<usize>, defs: &mut Vec<usize>) {
    match schema {
        Schema::Anything(_)
        | Schema::Nothing
        | Schema::NoneType
        | Schema::Bool
        | Schema::Int
        | Schema::Float
        | Schema::Str
        | Schema::Bytes
        | Schema::SelfRef(_) => {}
        Schema::Literal(index) => pool.push(index.get()),
        Schema::Instance(index) => pool.push(index.get()),
        Schema::Ref(index) => defs.push(index.get()),
        Schema::Coll { element: inner, .. } | Schema::Complement(inner) => {
            indices(inner, pool, defs);
        }
        Schema::Union(members) | Schema::Intersection(members) => {
            for member in members.iter() {
                indices(member, pool, defs);
            }
        }
        Schema::Seq { shape, .. } => {
            for element in shape.elements() {
                indices(element, pool, defs);
            }
        }
        Schema::KeyedMap { fields, defaults } => {
            for field in fields.iter() {
                indices(&field.schema, pool, defs);
            }
            for clause in defaults.iter() {
                indices(&clause.key, pool, defs);
                indices(&clause.value, pool, defs);
            }
        }
        Schema::AttrRecord { fields } => {
            for field in fields.iter() {
                indices(&field.schema, pool, defs);
            }
        }
        Schema::Refine { base, constraints } => {
            indices(base, pool, defs);
            for constraint in constraints.iter() {
                match constraint {
                    Constraint::Ge(index)
                    | Constraint::Gt(index)
                    | Constraint::Le(index)
                    | Constraint::Lt(index)
                    | Constraint::MultipleOf(index) => pool.push(index.get()),
                    Constraint::Predicate(index) => pool.push(index.get()),
                    Constraint::MinLen(_) | Constraint::MaxLen(_) | Constraint::Regex(_) => {}
                }
            }
        }
    }
}

proptest! {
    /// Renumbering twice equals renumbering once through the composed table,
    /// in both index spaces independently. A site moved twice, or not at all,
    /// breaks this; a site moved by the wrong space's distance breaks it as soon
    /// as the two distances differ, which the generator's range makes likely.
    #[test]
    fn renumbering_twice_is_renumbering_by_the_composed_table(
        schema in indexed_schema(),
        pool_a in 0..MAX_SHIFT,
        pool_b in 0..MAX_SHIFT,
        defs_a in 0..MAX_SHIFT,
        defs_b in 0..MAX_SHIFT,
    ) {
        let first = shift_table(pool_a);
        let second: Vec<usize> = (0..POOL_LEN + MAX_SHIFT).map(|slot| slot + pool_b).collect();
        let composed: Vec<usize> = first.iter().map(|&slot| second[slot]).collect();
        let twice = schema
            .reindexed(&first, DefShift::new(defs_a))
            .reindexed(&second, DefShift::new(defs_b));
        let once = schema.reindexed(&composed, DefShift::new(defs_a + defs_b));
        prop_assert_eq!(twice, once);
    }

    /// Interning sends every pool payload through the table, and every
    /// definitions payload along by the offset.
    ///
    /// This is the law that catches a **missed** site, and the composition law
    /// above cannot: a payload the remap never touches satisfies it, since
    /// standing still composes with itself. It catches one by counting the
    /// sites independently, so it holds however the remap is factored
    /// internally.
    #[test]
    fn interning_sends_every_index_through_the_table(
        schema in indexed_schema(),
        pool_by in 1..MAX_SHIFT,
        defs_by in 1..MAX_SHIFT,
    ) {
        let table = shift_table(pool_by);
        let (pool_before, defs_before) = index_sets(&schema);
        let interned = schema.reindexed(&table, DefShift::new(defs_by));
        let (pool_after, defs_after) = index_sets(&interned);

        prop_assert_eq!(pool_after, image(&pool_before, |slot| table[slot]));
        prop_assert_eq!(defs_after, image(&defs_before, |slot| slot + defs_by));
    }

    /// Every set is canonical after it is renumbered.
    ///
    /// The constructors sort and deduplicate a join's and a meet's members, a
    /// refinement's constraints and a map's clauses, and a reader is entitled
    /// to that: a table of literals is decided as the set it denotes by
    /// *searching* its list, and a union keeps a member once by comparing
    /// terms, so a list in another order is a second spelling it keeps.
    /// Renumbering through a table that reverses the pool is the operation
    /// that puts a canonical list out of order, so the transform that
    /// renumbers is the one that has to put it back. A sequence's prefix is a
    /// list and not a set, and this law does not read it.
    #[test]
    fn a_renumbered_set_is_canonical(schema in canonical_indexed_schema()) {
        prop_assume!(sets_are_canonical(&schema));
        let reversed = schema.reindexed(&reversing_table(4), DefShift::new(0));
        prop_assert!(
            sets_are_canonical(&reversed),
            "renumbering left a set out of order: {reversed:?}"
        );
    }

    // THEORY: a-schema-is-the-least-system-of-its-equations
    /// Sending several definitions to one is building the schema over the one: a union or a
    /// meet keeps a member once, a complement of a complement is what it stands on, and a
    /// definition beside its own complement is everything or nothing.
    #[test]
    fn merging_definitions_is_building_over_the_merged((apart, over_one) in merging()) {
        let table = MERGED.map(|at| Some(DefIx::new(at)));
        prop_assert_eq!(apart.identified(&table, &four_definitions()), over_one);
    }

    /// Interning through the identity table, with no definitions offset,
    /// leaves the schema alone.
    #[test]
    fn reindexing_through_the_identity_table_is_the_identity(
        schema in indexed_schema(),
    ) {
        prop_assert_eq!(
            schema.reindexed(&shift_table(0), DefShift::new(0)),
            schema.clone()
        );
    }
}

/// What stands on a set whose members become one stands on the member, so the complement of
/// a complement is the schema, and a refinement of a refinement is one.
#[test]
fn what_holds_a_merged_set_is_in_its_normal_form() {
    let listed = |at| Schema::list(SeqShape::homogeneous(Schema::Ref(DefIx::new(at))));
    let table = MERGED.map(|at| Some(DefIx::new(at)));
    let merged = |schema: &Schema| schema.identified(&table, &four_definitions());

    let neither = Schema::meet([listed(0).complement(), listed(1).complement()]);
    assert_eq!(merged(&neither), listed(0).complement());
    assert_eq!(merged(&neither.complement()), listed(0));

    let longer = |at| Schema::refine(listed(at), vec![Constraint::MinLen(1)]);
    let bounded = Schema::refine(
        Schema::union([longer(0), longer(2)]),
        vec![Constraint::MaxLen(2)],
    );
    let both = vec![Constraint::MinLen(1), Constraint::MaxLen(2)];
    assert_eq!(merged(&bounded), Schema::refine(listed(0), both));
}
