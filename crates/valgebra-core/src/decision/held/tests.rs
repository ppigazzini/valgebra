use std::hash::BuildHasher;
use std::sync::Arc;

use proptest::prelude::*;
use rustc_hash::FxBuildHasher;

use super::{
    Answered, EMPTINESS, GOALS, GoalHash, Held, Hypotheses, Keyed, NODES_HASHED, goal_held_by,
    resting_on,
};
use crate::decision::emptiness::OpenMeet;
use crate::decision::{
    Budget, Cx, DECISION_BUDGET, DISTRIBUTING, FURTHER_ASKING, NoLeafRelations, READINGS_HELD,
    Reads, asked_distributed, leaves_where,
};
use crate::ir::{Attribute, Constraint, DefIx, Field, MapClause, PredIx, Schema, SeqShape};
use crate::kind::Regions;
use crate::verdict::{Relation, Verdict};

fn hash(schema: &Schema) -> u64 {
    FxBuildHasher.hash_one(Keyed(schema.clone()))
}

fn record(fields: Vec<(&str, Schema, bool)>) -> Schema {
    let fields = fields.into_iter().map(|(name, schema, required)| Field {
        name: name.into(),
        schema,
        required,
    });
    Schema::keyed_map(fields.collect(), Vec::new())
}

/// The strings `pattern` matches.
fn refined_by(pattern: &str) -> Schema {
    Schema::refine(Schema::Str, vec![Constraint::Regex(pattern.into())])
}

fn emptiness(cx: &Cx<'_>, schema: &Schema) -> Option<(Verdict, Regions)> {
    let query = cx.query();
    let at = GoalHash::of(schema, &Schema::Nothing);
    EMPTINESS
        .with_borrow(|held| held.of(query, at, schema, &Schema::Nothing))
        .map(|(answer, _)| answer)
}

/// Two goals of one hash take one slot and each is answered as itself, whichever of their
/// schemas parts them: lists nested past the nodes a key is hashed by, over an integer and
/// over a string. A goal another query answered is no answer of this one's.
#[test]
fn two_goals_of_one_hash_are_told_apart() {
    let nested =
        |leaf| (0..=NODES_HASHED).fold(leaf, |of, _| Schema::list(SeqShape::homogeneous(of)));
    let [ints, texts] = [Schema::Int, Schema::Str].map(nested);
    let or_none = |of| nested(Schema::union([of, Schema::NoneType]));
    let [some, other] = [Schema::Int, Schema::Str].map(or_none);
    let budget = Budget::new(DECISION_BUDGET);
    let mut cx = Cx::asked_further(&NoLeafRelations, &[], &budget);
    let query = cx.query();
    let goals = [
        (&ints, &some, Relation::Holds),
        (&texts, &some, Relation::Fails),
        (&texts, &other, Relation::Holds),
        (&ints, &other, Relation::Fails),
    ];
    let mut before = (&texts, &other);
    for (subject, supertype, answer) in goals.repeat(2) {
        let at = GoalHash::of(subject, supertype);
        assert_eq!(at, GoalHash::of(before.0, before.1));
        assert_eq!(subject.is_subtype_rec(supertype, &mut cx), answer);
        assert_eq!(goal_held_by(&cx, subject, supertype), Some(answer));
        assert_eq!(
            goal_held_by(&cx, before.0, before.1),
            None,
            "the later is held"
        );
        let read =
            |query| GOALS.with_borrow(|held| held.of(query, at, subject, supertype).is_some());
        assert!(read(query) && !read(query + 1));
        before = (subject, supertype);
    }
}

/// The memo is one query's and bounded: started over at [`READINGS_HELD`] answers of a
/// query's, and at another's first, so a question holds what it would asked alone.
#[test]
fn the_goals_held_are_bounded_and_one_querys() {
    let goal = |at| Schema::Ref(DefIx::new(at));
    let mut held = Held::<Relation>::new();
    let keep = |held: &mut Held<Relation>, query, at| {
        let (subject, other) = (goal(at), Schema::Nothing);
        let hash = GoalHash::of(&subject, &other);
        let answered = Answered {
            subject,
            other,
            answer: Relation::Fails,
            read: Reads::ByRules,
        };
        held.keep(query, hash, answered);
        held.answers.len()
    };
    for at in 0..READINGS_HELD {
        assert_eq!(keep(&mut held, 1, at), at + 1);
    }
    assert_eq!(keep(&mut held, 1, READINGS_HELD), 1);
    assert_eq!(keep(&mut held, 1, 0), 2);
    assert_eq!(keep(&mut held, 2, 0), 1);
    let read = |query| {
        let (subject, other) = (goal(0), Schema::Nothing);
        held.of(query, GoalHash::of(&subject, &other), &subject, &other)
    };
    assert_eq!(read(2), Some((Relation::Fails, Reads::ByRules)));
    assert_eq!(read(1), None);
}

// THEORY: a-memo-is-revertible-or-absent
/// The emptiness of a definition's body rests on the definition being read as empty while
/// it is resolved, so it is held nowhere, and the definition's own, whose reading opened
/// that hypothesis and closed it, is held: `T = {"next": T}` holds no finite value.
#[test]
fn an_emptiness_read_under_its_own_definition_is_held_for_the_definition_alone() {
    let link = Schema::Ref(DefIx::new(0));
    let body = record(vec![("next", link.clone(), true)]);
    let defs = [body.clone()];
    asked_distributed(|budget| {
        let mut cx = Cx::asked_further(&NoLeafRelations, &defs, budget);
        let answer = link.empty_and_region(&mut cx);
        assert_eq!(answer.0, Verdict::Empty);
        assert_eq!(emptiness(&cx, &link), Some(answer));
        assert_eq!(emptiness(&cx, &body), None, "it rests on the definition");
        // Asked with nothing open it opens the hypothesis itself, and is held.
        let outside = body.empty_and_region(&mut cx);
        assert_eq!(emptiness(&cx, &body), Some(outside));
        let left = budget.left();
        assert_eq!(body.empty_and_region(&mut cx), outside);
        assert_eq!(left - budget.left(), 1, "read back for a step");
    });
}

// THEORY: a-memo-is-revertible-or-absent
/// A goal answered by the goal it is asked under is held nowhere, and the goal that assumed
/// it is: two spellings of one list of nothing but lists are one at their greatest
/// fixpoint, and the goal between their bodies rests on the goal between the two.
#[test]
fn a_goal_answered_by_hypothesis_is_held_for_the_goal_that_opened_it() {
    let (one, other) = (Schema::Ref(DefIx::new(0)), Schema::Ref(DefIx::new(1)));
    let list = |of: &Schema| Schema::list(SeqShape::homogeneous(of.clone()));
    let bodies = [list(&one), list(&list(&other))];
    asked_distributed(|budget| {
        let mut cx = Cx::asked_further(&NoLeafRelations, &bodies, budget);
        assert_eq!(one.is_subtype_rec(&other, &mut cx), Relation::Holds);
        assert_eq!(goal_held_by(&cx, &one, &other), Some(Relation::Holds));
        assert_eq!(
            goal_held_by(&cx, &bodies[0], &other),
            None,
            "it rests on the goal above it"
        );
        assert_eq!(bodies[0].is_subtype_rec(&other, &mut cx), Relation::Holds);
        assert_eq!(goal_held_by(&cx, &bodies[0], &other), Some(Relation::Holds));
    });
}

/// A reading rests on the hypotheses read below the places open as it began, on each of
/// the three lists alone, and hands what it read to the reading around it.
#[test]
fn a_reading_rests_on_what_was_open_before_it() {
    let budget = Budget::new(DECISION_BUDGET);
    let mut cx = Cx::new(&NoLeafRelations, &[], &budget);
    cx.opening().trail.push((Schema::Int, Schema::Str));
    cx.opening().visiting.push(DefIx::new(0));
    let _open = OpenMeet::open(&budget, vec![Schema::Int]).expect("opened");
    let none = Hypotheses::NONE;
    let goals = |goals| Hypotheses { goals, ..none };
    let definitions = |definitions| Hypotheses {
        definitions,
        ..none
    };
    let meets = |meets| Hypotheses { meets, ..none };
    let mut reads = |places: &[Hypotheses]| {
        let outer = Hypotheses::begin();
        let ((), on_nothing, in_bounds) = resting_on(&mut cx, |_| {
            for place in places {
                Hypotheses::read(*place);
            }
        });
        assert!(in_bounds);
        (on_nothing, Hypotheses::end(outer))
    };
    assert_eq!(reads(&[]), (true, none));
    let lists: [&dyn Fn(usize) -> Hypotheses; 3] = [&goals, &definitions, &meets];
    for at in lists {
        assert_eq!(reads(&[at(0)]), (false, at(0)), "open before it");
        assert_eq!(reads(&[at(1)]), (true, at(1)), "opened by it");
        assert_eq!(reads(&[at(0), at(1)]), (false, at(0)), "the least is kept");
        assert_eq!(reads(&[at(1), at(0)]), (false, at(0)));
    }
    // What the reading around it had read already is kept beside what it reads.
    let outer = Hypotheses::begin();
    Hypotheses::read(goals(3));
    let inner = Hypotheses::begin();
    Hypotheses::read(meets(2));
    assert_eq!(Hypotheses::end(inner), meets(2));
    assert_eq!(
        Hypotheses::end(outer),
        Hypotheses {
            goals: 3,
            meets: 2,
            ..none
        }
    );
}

/// An answer that decides nothing is held where no bound stopped it, and one a bound did
/// is asked again.
#[test]
fn a_goal_a_bound_stopped_is_held_nowhere() {
    let subject = record(vec![("a", record(vec![("b", Schema::Int, true)]), true)]);
    let other = record(vec![("a", record(vec![("b", Schema::Str, true)]), true)]);
    for steps in 0..64 {
        let budget = Budget::new(steps);
        let mut cx = Cx::asked_further(&NoLeafRelations, &[], &budget);
        let answer = subject.is_subtype_rec(&other, &mut cx);
        let held = goal_held_by(&cx, &subject, &other);
        assert_eq!(
            held,
            (answer != Relation::Unknown).then_some(answer),
            "{steps}"
        );
        let budget = Budget::new(steps);
        let mut cx = Cx::asked_further(&NoLeafRelations, &[], &budget);
        let answer = subject.empty_and_region(&mut cx);
        let held = emptiness(&cx, &subject);
        assert_eq!(
            held,
            (answer.0 != Verdict::Unknown).then_some(answer),
            "{steps}"
        );
    }
}

/// A goal declined where its leaves are not read is asked again where they are, since the
/// sets may decide a leaf the rules declined. One decided is read back by either, and so is
/// one declined with them read.
#[test]
fn a_decline_is_read_back_by_an_asking_that_reads_no_more() {
    let words = |pattern: &str| Schema::set(refined_by(pattern));
    let any = || Schema::ANYTHING;
    let dicts = Schema::mapping(MapClause {
        key: any(),
        value: any(),
    });
    let answered = Schema::refine(Schema::Str, vec![Constraint::Predicate(PredIx::new(0))]);
    let named = record(vec![("a", Schema::set(Schema::Int), true)]);
    // A pair and a schema, and what the two read without the leaves and with them.
    let (unread, read) = (
        (Relation::Unknown, Verdict::Unknown),
        (Relation::Holds, Verdict::Inhabited),
    );
    let rows = [
        (
            words("a|b"),
            Schema::set(Schema::union([refined_by("a"), refined_by("b")])),
            dicts.complement(),
            unread,
            read,
        ),
        (words("a"), Schema::set(Schema::Str), named, read, read),
        (
            words("a"),
            Schema::set(answered.clone()),
            answered.complement(),
            unread,
            unread,
        ),
    ];
    for (subject, supertype, schema, without, with) in &rows {
        for first in [false, true] {
            let budget = Budget::new(DECISION_BUDGET);
            let mut cx = Cx::asked_further(&NoLeafRelations, &[], &budget);
            let mut asked = |reads_leaves| {
                cx.reads = leaves_where(reads_leaves);
                let left = budget.left();
                let relation = subject.is_subtype_rec(supertype, &mut cx);
                let between = budget.left();
                let verdict = schema.empty_and_region(&mut cx).0;
                let read_back = (left - between == 1, between - budget.left() == 1);
                ((relation, verdict), read_back)
            };
            let (here, there) = if first { (with, with) } else { (without, with) };
            assert_eq!(asked(first), (*here, (false, false)), "{subject:?}");
            assert_eq!(asked(first), (*here, (true, true)), "{subject:?}");
            let again = *here == unread && !first;
            assert_eq!(asked(!first), (*there, (!again, !again)), "{subject:?}");
        }
    }
}

/// A goal the sets decline is asked again where a reading past them is asked for, and the
/// decline made there is read back by each asking that reads less.
#[test]
fn a_decline_by_the_sets_is_asked_again_by_a_reading_past_them() {
    let answered = Schema::refine(Schema::Str, vec![Constraint::Predicate(PredIx::new(0))]);
    let goal = (Schema::set(refined_by("a")), Schema::set(answered));
    let budget = Budget::new(DECISION_BUDGET);
    let mut cx = Cx::asked_further(&NoLeafRelations, &[], &budget);
    let mut is_read_back = |reads| {
        cx.reads = reads;
        let left = budget.left();
        assert_eq!(goal.0.is_subtype_rec(&goal.1, &mut cx), Relation::Unknown);
        left - budget.left() == 1
    };
    assert!(!is_read_back(Reads::Leaves));
    assert!(is_read_back(Reads::Leaves));
    assert!(!is_read_back(Reads::Apart));
    for reads in [Reads::Apart, Reads::Leaves, Reads::ByRules] {
        assert!(is_read_back(reads), "{reads:?}");
    }
}

/// A further asking has steps of its own, and says it is under way while it is.
#[test]
fn a_further_asking_has_steps_of_its_own() {
    let asked = || DISTRIBUTING.with(std::cell::Cell::get);
    assert!(!asked());
    let steps = asked_distributed(|budget| {
        assert!(asked());
        budget.left()
    });
    assert_eq!(steps, FURTHER_ASKING);
    assert!(!asked() && steps < DECISION_BUDGET);
}

/// A goal is looked up where answering it asks more than its hash: not where its subject
/// joins atoms, nor where both sides are rows of them.
#[test]
fn a_goal_of_atoms_is_not_looked_up() {
    let int = || Schema::Int;
    let list = |of| Schema::list(SeqShape::homogeneous(of));
    let clause = |key, value| Schema::mapping(MapClause { key, value });
    let fields = |count: usize, of: Schema| {
        let names = ["a", "b", "c", "d", "e", "f", "g", "h"];
        record(
            names
                .into_iter()
                .take(count)
                .map(|name| (name, of.clone(), true))
                .collect(),
        )
    };
    let tuple = |count: usize, of: Schema| Schema::tuple(SeqShape::fixed(vec![of; count]));
    let refined = Schema::refine(int(), vec![Constraint::MinLen(1)]);
    let joined = [
        int(),
        Schema::Nothing,
        Schema::ANYTHING,
        int().complement(),
        Schema::union([int(), Schema::Str]),
        Schema::Intersection(vec![int(), Schema::Str.complement()].into()),
    ];
    let full = NODES_HASHED as usize;
    let rows = [
        fields(full, joined[4].clone()),
        clause(Schema::Str, joined[4].clone()),
        tuple(full, int()),
        list(joined[3].clone()),
        Schema::set(int()),
    ];
    let made_of_others = [
        refined.clone(),
        Schema::Ref(DefIx::new(0)),
        refined.clone().complement(),
        Schema::union([int(), refined.clone()]),
        Schema::Intersection(vec![int(), rows[0].clone()].into()),
        fields(full + 1, int()),
        fields(1, refined.clone()),
        clause(refined.clone(), int()),
        clause(Schema::Str, refined.clone()),
        tuple(full + 1, int()),
        tuple(1, refined.clone()),
        list(refined.clone()),
        Schema::set(refined),
    ];
    let budget = Budget::new(DECISION_BUDGET);
    let mut cx = Cx::asked_further(&NoLeafRelations, &[], &budget);
    let mut looked_up = |subject: &Schema, other: &Schema| subject.is_looked_up(other, &mut cx);
    for small in joined.iter().chain(&rows) {
        for atoms in &joined {
            assert!(!looked_up(atoms, small), "{atoms:?} {small:?}");
        }
        for row in &rows {
            assert!(!looked_up(row, small), "{row:?} {small:?}");
        }
        for large in &made_of_others {
            assert!(looked_up(large, small), "{large:?} {small:?}");
        }
    }
    for large in &made_of_others {
        assert!(!looked_up(&joined[4], large), "{large:?}");
        assert!(looked_up(&rows[0], large), "{large:?}");
    }
    cx.was_looked_up = true;
    let (large, other) = (&made_of_others[0], &joined[0]);
    assert!(
        !large.is_looked_up(other, &mut cx),
        "it was, and is answered"
    );
    assert!(
        large.is_looked_up(other, &mut cx),
        "and the goal beneath it is"
    );
}

/// A key is hashed by what its nodes hold: two schemas that differ in one thing within the
/// bound hash apart, and two that differ past it alone hash alike, being told apart by
/// comparing them.
#[test]
fn a_key_is_hashed_by_the_head_of_its_schema() {
    let int = || Schema::Int;
    let list = |of| Schema::list(SeqShape::homogeneous(of));
    let clause = |key, value| Schema::mapping(MapClause { key, value });
    let clauses = |second: Schema| {
        let one = |key, value| MapClause { key, value };
        Schema::keyed_map(
            Vec::new(),
            vec![one(int(), int()), one(Schema::Str, second)],
        )
    };
    let attributes = |second: Schema| {
        let one = |name: &str, schema| Attribute {
            name: name.into(),
            schema,
        };
        Schema::attr_record(vec![one("a", int()), one("b", second)])
    };
    let apart = [
        int(),
        Schema::Str,
        Schema::Ref(DefIx::new(0)),
        Schema::Ref(DefIx::new(1)),
        list(int()),
        list(Schema::Str),
        Schema::tuple(SeqShape::homogeneous(int())),
        Schema::tuple(SeqShape::fixed(vec![int()])),
        Schema::tuple(SeqShape::fixed(vec![int(), int()])),
        Schema::tuple(SeqShape::fixed(vec![int(), Schema::Str])),
        Schema::set(int()),
        Schema::set(Schema::Str),
        Schema::frozen_set(int()),
        Schema::Union(vec![int(), Schema::Str].into()),
        Schema::Union(vec![int(), Schema::Bytes].into()),
        Schema::Union(vec![int(), Schema::Str, Schema::Bytes].into()),
        Schema::Intersection(vec![int(), Schema::Str].into()),
        int().complement(),
        Schema::Str.complement(),
        record(vec![("a", int(), true)]),
        record(vec![("a", int(), false)]),
        record(vec![("b", int(), true)]),
        record(vec![("a", Schema::Str, true)]),
        record(vec![("a", int(), true), ("b", int(), true)]),
        record(vec![("a", int(), true), ("b", Schema::Str, true)]),
        clause(Schema::Str, int()),
        clause(Schema::Str, Schema::Str),
        clause(int(), int()),
        clauses(int()),
        clauses(Schema::Str),
        Schema::attr_record(vec![]),
        attributes(int()),
        attributes(Schema::Str),
        Schema::refine(Schema::Str, vec![Constraint::MinLen(1)]),
        Schema::refine(Schema::Str, vec![Constraint::MinLen(2)]),
        Schema::refine(Schema::Bytes, vec![Constraint::MinLen(1)]),
    ];
    for (at, one) in apart.iter().enumerate() {
        for other in &apart[at + 1..] {
            assert_ne!(hash(one), hash(other), "{one:?} {other:?}");
        }
    }
    let nested = |depth: u32, inner: Schema| (0..depth).fold(inner, |of, _| list(of));
    let pair = |depth| (nested(depth, int()), nested(depth, Schema::set(int())));
    let (one, other) = pair(NODES_HASHED - 1);
    assert_ne!(hash(&one), hash(&other), "the last node hashed");
    let within = |depth| {
        let sets = [int(), Schema::Str].map(|of| nested(depth, Schema::set(of)));
        hash(&sets[0]) == hash(&sets[1])
    };
    assert!(within(NODES_HASHED) && !within(NODES_HASHED - 2));
}

proptest! {
    /// Equal schemas hash alike, whatever of their nodes the two share.
    #[test]
    fn equal_keys_hash_alike(schema in crate::laws::decidable_schema()) {
        fn copied(schema: &Schema) -> Schema {
            match schema {
                Schema::Union(members) => Schema::Union(members.iter().map(copied).collect()),
                Schema::Complement(inner) => Schema::Complement(Arc::new(copied(inner))),
                other => other.map_children(&copied),
            }
        }
        // A rebuilt mapping writes its clauses in the canonical order, another schema than
        // the drawn one and the one a second rebuilding writes.
        let schema = copied(&schema);
        let copy = copied(&schema);
        prop_assert_eq!(&copy, &schema);
        prop_assert_eq!(hash(&copy), hash(&schema));
    }

    // THEORY: a-memo-is-revertible-or-absent
    /// A further asking that holds its goals answers no drawn pair otherwise than one that
    /// asks each again: where both decide they agree, and where no hypothesis is read, as
    /// here where no schema names a definition, they answer alike.
    #[test]
    fn a_goal_read_back_is_a_goal_asked(
        a in crate::laws::decidable_schema(),
        b in crate::laws::decidable_schema(),
        c in crate::laws::decidable_schema(),
    ) {
        let subject = Schema::meet([a.clone(), Schema::union([b.clone(), c.clone()])]);
        for (subject, supertype) in [(&subject, &b), (&subject, &c), (&a, &subject)] {
            let asked = |holds_goals| asked_distributed(|budget| {
                let mut cx = Cx::asked_further(&NoLeafRelations, &[], budget);
                cx.holds_below = if holds_goals { u32::MAX } else { 0 };
                (
                    subject.is_subtype_rec(supertype, &mut cx),
                    subject.empty_and_region(&mut cx),
                )
            });
            prop_assert_eq!(asked(true), asked(false));
        }
    }
}
