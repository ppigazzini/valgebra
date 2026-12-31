use rustc_hash::FxHashSet;
use valgebra_core::{DefIx, Field, MapClause, Schema, SeqShape};

use super::{Memo, PLANNED_DEFINITIONS, UNARMED_MEETS, for_each_child, names, plan, through};

/// A reference names its own bit up to the last definition the plan's
/// table holds, and a reference past it names none: a bit past a `u128`'s
/// width is no bit, and shifting to it would wrap or panic.
#[test]
fn a_reference_past_the_plans_table_names_no_definition() {
    let at = |index| Schema::Ref(DefIx::new(index));
    let last = PLANNED_DEFINITIONS - 1;
    assert_eq!(names(&at(last)), 1 << last);
    assert_eq!(names(&at(PLANNED_DEFINITIONS)), 0);
    let both = Schema::Union(vec![at(PLANNED_DEFINITIONS), at(3)].into());
    assert_eq!(names(&both), 1 << 3);
}

/// Arming marks the memo used for the rest of the call and armed for the
/// member's walk, and leaves it armed after as it found it: an inner
/// member returns to an outer one still armed, and a second arming finds
/// the memo used. The count of definitions entered runs through it all.
#[test]
fn arming_keeps_the_use_and_restores_the_flag_it_found() {
    let memo = Memo::default();
    assert!(!memo.enter(), "no node has armed the memo yet");
    memo.armed(|| {
        assert!(memo.is_armed());
        assert!(memo.enter());
        memo.armed(|| assert!(memo.is_armed() && memo.enter()));
        assert!(
            memo.is_armed(),
            "an inner member returns to the outer armed"
        );
    });
    assert!(!memo.is_armed());
    memo.armed(|| assert!(memo.enter(), "a second arming finds the memo used"));
    assert!(!memo.is_armed());
    assert!(memo.enter(), "the memo stays used for the call");
    assert_eq!(memo.entered(), (5 * Memo::ENTERED) | Memo::USED);
}

/// The nodes to record below `schema`, each asked of its own members: how many of
/// them reach a definition another reaches, and, of a meet where two do, how many
/// such nodes the longest path through it holds.
fn asked_of_each(
    schema: &Schema,
    reach: &[u128],
    around: usize,
    shared: &mut FxHashSet<usize>,
) -> usize {
    let (node, members): (usize, Vec<u128>) = match schema {
        Schema::Union(members) | Schema::Intersection(members) => (
            members.as_ptr() as usize,
            members.iter().map(names).collect(),
        ),
        Schema::KeyedMap { defaults, .. } => (
            defaults.as_ptr() as usize,
            (defaults.iter())
                .map(|clause| names(&clause.key) | names(&clause.value))
                .collect(),
        ),
        _ => (0, Vec::new()),
    };
    let reached: Vec<u128> = members.iter().map(|&bits| through(reach, bits)).collect();
    let sharing = (0..reached.len())
        .filter(|&at| (0..reached.len()).any(|by| by != at && reached[at] & reached[by] != 0))
        .count();
    let here = around + usize::from(sharing > 0);
    let mut below = 0;
    for_each_child(schema, &mut |child| {
        below = below.max(asked_of_each(child, reach, here, shared));
    });
    let read_once = matches!(schema, Schema::Intersection(_)) && sharing == 2;
    if sharing > 0 && !(read_once && here + below <= UNARMED_MEETS) {
        shared.insert(node);
    }
    below + usize::from(sharing > 0)
}

/// A schema of three definitions the bits of `drawn` spell, `depth` nodes deep.
fn spelled(drawn: &mut u64, depth: usize) -> Schema {
    let mut next = |choices: u64| {
        *drawn = drawn
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (*drawn >> 33) % choices
    };
    let kind = if depth == 0 { next(5) } else { 3 + next(9) };
    let mut parts = |count: usize| (0..count).map(|_| spelled(drawn, depth - 1)).collect();
    match kind {
        at @ 0..=2 => Schema::Ref(DefIx::new(usize::try_from(at).expect("small"))),
        3 => Schema::Int,
        4 => Schema::Str,
        5 => Schema::Union(parts(2)),
        6 => Schema::Union(parts(3)),
        7 | 8 => Schema::Intersection(parts(2)),
        9 => Schema::Intersection(parts(3)),
        10 => Schema::list(SeqShape::homogeneous(spelled(drawn, depth - 1))),
        _ => Schema::keyed_map(
            vec![Field {
                name: "a".into(),
                schema: spelled(drawn, depth - 1),
                required: true,
            }],
            (0..2)
                .map(|_| MapClause {
                    key: spelled(drawn, 0),
                    value: spelled(drawn, depth - 1),
                })
                .collect(),
        ),
    }
}

/// The one pass records the nodes each node's own members say, in a schema outside
/// every definition and in the bodies, however the definitions name one another.
#[test]
fn one_pass_records_what_each_nodes_members_say() {
    let mut recorded = 0;
    for seed in 0..4_000_u64 {
        let mut drawn = seed;
        let depth = 1 + usize::try_from(seed % 5).expect("small");
        let schema = spelled(&mut drawn, depth);
        let defs = [0, 1, 2].map(|at| match (seed >> at) & 3 {
            0 => Schema::Ref(DefIx::new((at + 1) % 3)),
            1 => Schema::Int,
            _ => spelled(&mut drawn, 2),
        });
        let mut reach: Vec<u128> = defs.iter().map(names).collect();
        for _ in &defs {
            reach = reach.iter().map(|&bits| through(&reach, bits)).collect();
        }
        let mut each = FxHashSet::default();
        for body in &defs {
            asked_of_each(body, &reach, UNARMED_MEETS, &mut each);
        }
        asked_of_each(&schema, &reach, 0, &mut each);
        recorded += each.len();
        assert_eq!(
            plan(&schema, &defs).shared,
            each,
            "{seed}: {schema:?} {defs:?}"
        );
    }
    assert!(recorded > 4_000, "{recorded} nodes recorded");
}
