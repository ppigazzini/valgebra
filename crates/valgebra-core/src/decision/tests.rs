use std::sync::Arc;

use super::emptiness::UNIONS_BRANCHED;
use super::held::{HELD_AFTER, goal_held_by};
use super::records::{keyed_map_meet_verdict, maps_meeting_in_nothing_beside_a_member};
use super::*;
use crate::descr::classes::{Class, Reach};
use crate::descr::lower::{BUDGET, Operand, lower_widened};
use crate::descr::regular::{Alphabet, RegularSet};
use crate::ir::{Attribute, CollKind, Field, MapClause, OperandIx, SeqKind, Spelling};
use crate::ir::{DefIx, LONGEST, Openness, REACHED};
use crate::kind::Kind;
use crate::oracle::tests::Pure;

/// The structural inclusion procedure alone, with no descriptor beside it.
///
/// `is_subtype_of_under` asks the descriptor where the rules decline, which
/// is what widens the public relations -- and what makes a defect in a rule
/// invisible through them, since the answer comes out right for the other
/// reason. A rule is pinned by asking it on its own.
fn structural(sub: &Schema, sup: &Schema) -> bool {
    let budget = Budget::new(DECISION_BUDGET);
    sub.is_subtype_rec(sup, &mut Cx::new(&NoLeafRelations, &[], &budget))
        .holds()
}

/// The dict kind's top is `dict[anything, anything]` alone: a dict holding its keys or
/// its values to less, one with a field, and any other set are not it.
#[test]
fn the_dicts_top_holds_its_keys_and_its_values_to_nothing() {
    let clause = |key, value| MapClause { key, value };
    let dict = |fields, key, value| Schema::keyed_map(fields, vec![clause(key, value)]);
    let any = || Schema::ANYTHING;
    assert!(the_dicts_top(&dict(Vec::new(), any(), any())));
    let field = Field {
        name: "k".into(),
        schema: Schema::Int,
        required: false,
    };
    for schema in [
        dict(Vec::new(), Schema::Str, any()),
        dict(Vec::new(), any(), Schema::Int),
        dict(vec![field], any(), any()),
        Schema::keyed_map(Vec::new(), Vec::new()),
        Schema::list(SeqShape::homogeneous(any())),
        any(),
    ] {
        assert!(!the_dicts_top(&schema), "{schema:?}");
    }
}

/// Every set is below the universe, however the universe is spelled.
///
/// A refinement with no constraint denotes exactly its base, and a procedure
/// that did not say so would decide the two spellings differently: `Anything`
/// reaches `Refine { base: Anything }` through the refinement rule, and the
/// gradual `Any` would reach `Anything` through the region bound but not the
/// refinement, because only a region set carries that bound. A union holding
/// both shows it.
#[test]
fn every_set_is_below_the_universe_however_it_is_spelled() {
    let bare = Schema::Refine {
        base: Arc::new(Schema::ANYTHING),
        constraints: Vec::new().into(),
    };
    // The complement of the universe is empty, which is the same fact read
    // through the *other* fold: `region_set` decides the inclusion above,
    // and `empty_and_region` decides this. Both carry the rule, so both are
    // asked -- a fix in one of two folds is half a fix.
    assert!(Schema::Complement(Arc::new(bare.clone())).is_empty());
    assert!(!bare.is_empty(), "and the universe itself is not");

    for universe in [
        Schema::ANYTHING,
        bare.clone(),
        Schema::Union(vec![bare].into()),
    ] {
        for sub in [
            Schema::ANY,
            Schema::ANYTHING,
            Schema::Int,
            Schema::Union(vec![Schema::ANY, Schema::ANYTHING].into()),
        ] {
            assert!(
                sub.is_subtype_of(&universe),
                "{sub:?} is below the universe {universe:?}"
            );
        }
    }
}

/// A pair every other reading declines holds where `is_empty` reads its
/// difference empty: `0 | ¬(0 ∧ len ≤ 6 ∧ p)` is the universe, as
/// the refinement is below the literal it refines, and the relation reads the
/// predicate beside it as no set and declines. The two procedures answer the
/// one question one way. Where the predicate itself is what the union is the
/// universe by, `p | ¬p`, neither reads it so: a predicate answering two calls
/// apart does not obey excluded middle.
#[test]
fn a_supertype_read_as_the_universe_holds_every_subject() {
    let zero = Schema::Literal(ConstIx::new(0));
    let refined = |base: Schema, constraints: Vec<Constraint>| Schema::Refine {
        base: Arc::new(base),
        constraints: constraints.into(),
    };
    let tested = refined(
        zero.clone(),
        vec![Constraint::MaxLen(6), Constraint::Predicate(PredIx::new(2))],
    );
    let universe = Schema::Union(vec![zero, Schema::Complement(Arc::new(tested))].into());
    assert!(Schema::Complement(Arc::new(universe.clone())).is_empty_under(&[]));
    for subject in [
        Schema::Int,
        Schema::Str,
        Schema::Coll {
            container: CollKind::FrozenSet,
            element: Arc::new(Schema::Literal(ConstIx::new(1))),
        },
    ] {
        assert_eq!(
            subject.subtype_relation_under(&universe, &NoLeafRelations, &[]),
            Relation::Holds,
            "{subject:?} below {universe:?}"
        );
    }
    let p = refined(
        Schema::ANYTHING,
        vec![Constraint::Predicate(PredIx::new(0))],
    );
    let either = Schema::Union(vec![p.clone(), Schema::Complement(Arc::new(p))].into());
    assert!(!Schema::Complement(Arc::new(either.clone())).is_empty_under(&[]));
    let class = Schema::Instance(ClassIx::new(0));
    for subject in [
        Schema::Int,
        Schema::Intersection(vec![Schema::Int, class].into()),
    ] {
        assert_eq!(
            subject.subtype_relation_under(&either, &NoLeafRelations, &[]),
            Relation::Unknown
        );
    }
}

/// The universe holds objects of no kind, so a set that keeps to the kinds is
/// not it, and the universe reading is not asked below one: the eleven kinds'
/// union is not read universal, and each part of a union, a meet or a
/// refinement counts as the reading states.
#[test]
fn only_a_set_reaching_past_the_kinds_may_be_the_universe() {
    let every = Arc::new(Schema::ANYTHING);
    let any_of = |kind| Schema::Coll {
        container: kind,
        element: Arc::clone(&every),
    };
    let kinds = Schema::Union(
        vec![
            Schema::NoneType,
            Schema::Bool,
            Schema::Int,
            Schema::Float,
            Schema::Str,
            Schema::Bytes,
            Schema::list(SeqShape::homogeneous(Schema::ANYTHING)),
            Schema::tuple(SeqShape::homogeneous(Schema::ANYTHING)),
            any_of(CollKind::Set),
            any_of(CollKind::FrozenSet),
            Schema::keyed_map(
                Vec::new(),
                vec![MapClause {
                    key: Schema::ANYTHING,
                    value: Schema::ANYTHING,
                }],
            ),
            Schema::Literal(ConstIx::new(0)),
        ]
        .into(),
    );
    assert!(!may_hold_an_object_of_no_kind(&kinds));
    assert!(!Schema::Complement(Arc::new(kinds.clone())).is_empty_under(&[]));
    let class = Schema::Instance(ClassIx::new(0));
    let opaque = Schema::Refine {
        base: Arc::new(Schema::ANYTHING),
        constraints: vec![Constraint::Predicate(PredIx::new(0))].into(),
    };
    let text = Schema::Refine {
        base: Arc::new(Schema::Str),
        constraints: vec![Constraint::MaxLen(1)].into(),
    };
    for (schema, may) in [
        (
            Schema::Union(vec![kinds.clone(), class.clone()].into()),
            true,
        ),
        (
            Schema::Intersection(vec![Schema::Int, class.clone()].into()),
            false,
        ),
        (
            Schema::Intersection(vec![opaque.clone(), class].into()),
            true,
        ),
        (opaque, true),
        (text, false),
        (Schema::Complement(Arc::new(Schema::Int)), true),
        (Schema::Ref(DefIx::new(0)), true),
    ] {
        assert_eq!(may_hold_an_object_of_no_kind(&schema), may, "{schema:?}");
    }
}

/// The readings `is_empty` asks of a set after its own, each asked of itself: a
/// meet below the set it complements, a complement of the universe, and a union
/// whose every member is one of these or read empty. The readings past them in
/// `emptiness_on` answer the same sets, so a reading that went wrong would be
/// covered there and not seen.
#[test]
fn a_set_is_read_empty_as_the_relation_below_nothing_reads_it() {
    let budget = Budget::new(DECISION_BUDGET);
    let mut cx = Cx::new(&NoLeafRelations, &[], &budget);
    let none = Schema::Intersection(
        vec![
            Schema::tuple(SeqShape::fixed([Schema::Int])),
            Schema::tuple(SeqShape::fixed([Schema::Str])),
        ]
        .into(),
    );
    let universe = |at: usize| {
        Schema::Union(vec![Schema::Literal(ConstIx::new(at)), none.clone().complement()].into())
    };
    let outside = universe(1).complement();
    let below = Schema::Intersection(
        vec![
            Schema::Int,
            Schema::Complement(Arc::new(Schema::union([Schema::Int, Schema::Str]))),
        ]
        .into(),
    );
    assert!(outside.read_as_a_relation_empty(&mut cx));
    assert!(below.read_as_a_relation_empty(&mut cx));
    let each = Schema::Union(vec![Schema::Nothing, outside, below].into());
    assert!(each.read_as_a_relation_empty(&mut cx));
    assert!(
        !Schema::Union(vec![Schema::Nothing, Schema::Int].into()).read_as_a_relation_empty(&mut cx)
    );
    assert!(!Schema::Int.read_as_a_relation_empty(&mut cx));
    let both = Schema::Union(vec![universe(1).complement(), universe(2).complement()].into());
    assert_eq!(both.emptiness_as_spelled(&mut cx), Verdict::Empty);
}

/// A subject is read below the branches of a union it shares a value with, and
/// below no other: `int` below `int ∪ str` is `int` below `int`, which holds,
/// and a union each branch of which it meets is left to the readings of the
/// whole.
#[test]
fn a_subject_is_read_below_the_branches_it_meets() {
    let budget = Budget::new(DECISION_BUDGET);
    let mut cx = Cx::new(&NoLeafRelations, &[], &budget);
    let union = Schema::Union(vec![Schema::Int, Schema::Str].into());
    assert_eq!(
        Schema::Int.below_the_branches_it_meets(&union, &mut cx),
        Relation::Holds
    );
    let met = Schema::Union(vec![Schema::Int, Schema::ANYTHING].into());
    assert_eq!(
        Schema::Int.below_the_branches_it_meets(&met, &mut cx),
        Relation::Unknown
    );
}

/// At the root of a query the members of a meet supertype the rules place the
/// subject below are kept, a bit at each one's place, and the parts reading
/// reads them back there: `int` below `int` at the second place and, as the
/// rules read it, not below a predicate at the first. A member read so is not
/// asked again, which a class, that the set representation holds no part of,
/// shows: kept at both places, the meet of two is proved by the record alone.
#[test]
fn the_members_placed_at_the_root_are_kept_at_their_places() {
    let budget = Budget::new(DECISION_BUDGET);
    let mut cx = Cx::new(&NoLeafRelations, &[], &budget);
    let tested = Schema::Refine {
        base: Arc::new(Schema::Int),
        constraints: vec![Constraint::Predicate(PredIx::new(0))].into(),
    };
    let members: Members = vec![tested, Schema::Int].into();
    assert_eq!(
        Schema::Int.below_each_member_at_the_root(&members, &mut cx),
        Relation::Unknown
    );
    assert_eq!(cx.held_below(&Schema::Int, &members), Some(0b10));
    let class = Schema::Instance(ClassIx::new(0));
    let classes: Members = vec![class.clone(), class.clone()].into();
    HELD.set(Some((
        cx.query(),
        class.clone(),
        Arc::clone(&classes),
        0b11,
        0,
    )));
    assert_eq!(
        class.decided_by_parts(&Schema::Intersection(classes), &mut cx, false),
        Relation::Holds
    );
}

// THEORY: semantic-subtyping
/// The pair asked as its difference: `(int ∪ str) ∧ ¬str` is below `int`, and below the
/// meet of `int` and a union a conjunct at a time, since the difference of each is empty,
/// and is not below `str`. So is a union holding that meet, a member at a time, and one
/// that holds a member outside is not. The difference is asked where a side holds a meet,
/// alone or under a union, and of a supertype that may be the universe, and of no other
/// pair.
#[test]
fn a_pair_is_asked_as_its_difference() {
    let below = |subject: &Schema, other: &Schema| {
        subject.below_by_its_difference(other, &NoLeafRelations, &[])
    };
    let either = Schema::Union(vec![Schema::Int, Schema::Str].into());
    let subject = Schema::Intersection(
        vec![either.clone(), Schema::Complement(Arc::new(Schema::Str))].into(),
    );
    let numbers = Schema::Union(vec![Schema::Int, Schema::Float].into());
    let meet = Schema::Intersection(vec![either.clone(), numbers].into());
    assert!(below(&subject, &Schema::Int));
    assert!(below(&subject, &meet));
    assert!(!below(&subject, &Schema::Str));
    let half = Schema::Intersection(vec![either, Schema::Str].into());
    assert!(!below(&subject, &half));
    let held = Schema::Union(vec![subject.clone(), Schema::Bool].into());
    let beside = Schema::Union(vec![Schema::Int, Schema::Bytes].into());
    assert!(below(&held, &Schema::Int));
    assert!(below(&held, &beside));
    assert!(!below(
        &Schema::Union(vec![subject, Schema::Float].into()),
        &beside
    ));
    assert!(below(
        &Schema::Int,
        &Schema::Union(vec![meet, Schema::Bytes].into())
    ));
    assert!(!below(&Schema::Int, &Schema::Int), "asked of no such pair");
    assert!(!below(&Schema::Int, &beside), "asked of no such pair");
    let not_text = Schema::Complement(Arc::new(Schema::Str));
    assert!(below(&Schema::Int, &not_text));
}

// THEORY: semantic-subtyping
/// A union is asked as its difference a member at a time, which leaves the emptiness the
/// unions a member holds: over `t = None | int | str | list[t]`, `str` and the lists of
/// `int` or of `t` that are an `int` or no list of `t` are read outside `list[int]` each
/// alone, where the difference of the two together holds a union more than the emptiness
/// reads a branch at a time.
#[test]
fn a_union_is_asked_as_its_difference_a_member_at_a_time() {
    let list = |item: Schema| Schema::list(SeqShape::homogeneous(item));
    let nested = || list(Schema::Ref(DefIx::new(0)));
    let either = |a: Schema, b: Schema| Schema::Union(vec![a, b].into());
    let defs = [Schema::union([
        Schema::NoneType,
        Schema::Int,
        Schema::Str,
        nested(),
    ])];
    let lists = Schema::Intersection(
        vec![
            either(list(Schema::Int), nested()),
            either(nested().complement(), Schema::Int),
        ]
        .into(),
    );
    let subject = either(Schema::Str, lists);
    let other = list(Schema::Int).complement();
    assert!(subject.below_by_its_difference(&other, &NoLeafRelations, &defs));
    let whole = Schema::meet_within([subject, other.complement()], &defs);
    assert!(!whole.is_empty_with(&NoLeafRelations, &defs));
}

/// The pair asked a clause at a time where the subject is a meet holding a
/// union: `(int ∪ str) ∧ ¬str` below `int` is each clause below it. And a clause
/// refutes a pair whose difference holds the complement of a predicate's
/// refinement, which the emptiness leaves open.
#[test]
fn a_meet_holding_a_union_is_asked_a_clause_at_a_time() {
    let subject = Schema::Intersection(
        vec![
            Schema::Union(vec![Schema::Int, Schema::Str].into()),
            Schema::Complement(Arc::new(Schema::Str)),
        ]
        .into(),
    );
    assert_eq!(
        subject.asked_by_its_clauses(&Schema::Int, &NoLeafRelations, &[]),
        Relation::Holds
    );
    let lists = Schema::list(SeqShape::homogeneous(Schema::Int));
    let longer = Schema::refine(lists.clone(), vec![Constraint::MinLen(1)]);
    let shorter = Schema::refine(lists, vec![Constraint::MaxLen(3)]);
    let subject = Schema::meet([
        Schema::union([Schema::NoneType, longer]),
        Schema::union([Schema::Float, Schema::Int, shorter]),
    ]);
    let ruled = Schema::refine(
        Schema::tuple(SeqShape::homogeneous(Schema::Int)),
        vec![Constraint::Predicate(PredIx::new(0))],
    );
    let difference = Schema::meet([subject.clone(), ruled.clone().complement()]);
    assert!(!difference.is_empty());
    assert_eq!(difference.verdict(), Verdict::Unknown);
    assert_eq!(
        subject.subtype_relation_under(&ruled, &NoLeafRelations, &[]),
        Relation::Fails
    );
}

/// A key's value beside what its presence implies: an object whose `t` is an `int` or a
/// `str`, and an `int` where it is present, is one whose `t` is an `int`, over values of a
/// recursive definition as over a plain one. JSON Schema spells the implication
/// `dependentSchemas`, and beside the definition the sets decide neither half of the union.
#[test]
fn a_key_is_read_beside_what_its_presence_implies() {
    let json = Schema::Ref(DefIx::new(0));
    let texts = |value: Schema| MapClause {
        key: Schema::Str,
        value,
    };
    let defs = [Schema::union([
        Schema::NoneType,
        Schema::Int,
        Schema::Str,
        Schema::list(SeqShape::homogeneous(json.clone())),
        Schema::keyed_map(Vec::new(), vec![texts(json.clone())]),
    ])];
    let tagged = |tag: Schema, value: &Schema| {
        Schema::keyed_map(vec![field("t", tag, false)], vec![texts(value.clone())])
    };
    let any_entry = || MapClause {
        key: Schema::ANYTHING,
        value: Schema::ANYTHING,
    };
    let present = Schema::keyed_map(vec![field("t", Schema::ANYTHING, true)], vec![any_entry()]);
    for value in [json, Schema::NoneType] {
        let one = tagged(Schema::Int, &value);
        let either = tagged(Schema::union([Schema::Int, Schema::Str]), &value);
        let implied = Schema::union([one.clone(), present.clone().complement()]);
        let subject = Schema::meet([either.clone(), implied.clone()]);
        let below = |other: &Schema| subject.subtype_relation_under(other, &NoLeafRelations, &defs);
        assert_eq!(below(&one), Relation::Holds, "{value:?}");
        assert_eq!(
            below(&Schema::meet([one.clone(), implied])),
            Relation::Holds,
            "{value:?}"
        );
        assert_eq!(
            either.subtype_relation_under(&subject, &NoLeafRelations, &defs),
            Relation::Fails
        );
        // Where the key's presence refuses every object that holds it, beside the values
        // that are no object, each conjunct of the supertype is asked apart.
        let every = Schema::keyed_map(Vec::new(), vec![any_entry()]);
        let emptied = Schema::refine(every.clone(), vec![Constraint::MaxLen(0)]);
        let emptied = Schema::union([
            Schema::meet([present.clone(), emptied]),
            present.clone().complement(),
        ]);
        let or_no_object = |schema: Schema| Schema::union([schema, every.clone().complement()]);
        let guarded = or_no_object(Schema::meet([every.clone(), emptied]));
        let [wide, narrow] = [either, one].map(|fields| {
            Schema::meet([
                guarded.clone(),
                or_no_object(fields),
                Schema::Ref(DefIx::new(0)),
            ])
        });
        assert_eq!(
            wide.subtype_relation_under(&narrow, &NoLeafRelations, &defs),
            Relation::Holds,
            "{value:?}"
        );
    }
}

/// The respelled reading proves a meet below the set it complements, and a
/// complement of the universe, below any supertype: neither holds a value.
#[test]
fn a_set_with_no_value_is_respelled_below_every_supertype() {
    let budget = Budget::new(DECISION_BUDGET);
    let cx = Cx::new(&NoLeafRelations, &[], &budget);
    let below = Schema::Intersection(
        vec![
            Schema::Int,
            Schema::Complement(Arc::new(Schema::union([Schema::Int, Schema::Str]))),
        ]
        .into(),
    );
    assert_eq!(
        below.decided_as_respelled(&Schema::Bytes, &cx),
        Relation::Holds
    );
    let none = Schema::Intersection(
        vec![
            Schema::tuple(SeqShape::fixed([Schema::Int])),
            Schema::tuple(SeqShape::fixed([Schema::Str])),
        ]
        .into(),
    );
    let outside = Schema::Union(vec![Schema::Literal(ConstIx::new(1)), none.complement()].into())
        .complement();
    assert_eq!(
        outside.decided_as_respelled(&Schema::Bytes, &cx),
        Relation::Holds
    );
}

/// A reference no definition resolves is below a reference to the universe.
///
/// The unresolved reference names a set this query cannot read, so the rule
/// that unfolds the subject has nothing to unfold -- and the rule that unfolds
/// the supertype needs nothing read: every set is below the universe. The set
/// reading decides the pair alone and misses it beside a literal, which the
/// pool has to lower and `NoLeafRelations` cannot, so left to that reading the
/// union would be undecided while the complement of its supertype is proven
/// empty.
#[test]
fn an_unresolved_reference_is_below_a_reference_to_the_universe() {
    let defs = [Schema::Int, Schema::ANYTHING];
    let rules = |sub: &Schema, sup: &Schema| {
        sub.is_subtype_rec(
            sup,
            &mut Cx::new(&NoLeafRelations, &defs, &Budget::new(DECISION_BUDGET)),
        )
    };
    let unresolved = Schema::Ref(DefIx::new(2));
    let universe = Schema::Ref(DefIx::new(1));
    assert!(
        Schema::Complement(Arc::new(universe.clone())).is_empty_under(&defs),
        "the premise: the supertype is the universe"
    );

    // By the rules, since the set reading is not there to decide it beside a
    // member it cannot lower.
    assert_eq!(rules(&unresolved, &universe), Relation::Holds);
    let drawn = Schema::Union(vec![Schema::Literal(ConstIx::new(1)), unresolved.clone()].into());
    assert_eq!(
        drawn.subtype_relation_under(&universe, &NoLeafRelations, &defs),
        Relation::Holds
    );

    // A set nobody can read is below no set but the universe, and refuted by
    // none: the supertype's rule reads the supertype, and an integer is not
    // every set.
    let int = Schema::Ref(DefIx::new(0));
    assert_eq!(rules(&unresolved, &int), Relation::Unknown);
    assert_eq!(
        drawn.subtype_relation_under(&int, &NoLeafRelations, &defs),
        Relation::Unknown
    );
}

/// A refinement carrying no constraint is decided as the base it names, on
/// whichever side of the pair it sits.
///
/// Read through [`by_the_rules`] the two arms are invisible: the reading every
/// pair without a rule gets already carries a *refinement supertype* back to
/// its base for a refutation, and a refinement subtype already reaches its
/// base's proofs through `left_reduces_below`. What each arm adds is
/// the other half of that answer, and only the full relation shows it -- so
/// the relation is what is asserted, and each row is a pair whose answer is
/// `Unknown` without the arm.
///
/// The constructors fold such a node away and the frontend builds one for no
/// annotation, so the node arrives only from a term built by hand -- which the
/// fuzz target does, and that is where the two spellings can decide
/// differently.
#[test]
fn a_refinement_with_no_constraint_is_decided_as_its_base_on_either_side() {
    let rules = |sub: &Schema, sup: &Schema| {
        let budget = Budget::new(DECISION_BUDGET);
        sub.is_subtype_rec(sup, &mut Cx::new(&NoLeafRelations, &[], &budget))
    };
    let bare = |base: Schema| Schema::Refine {
        base: Arc::new(base),
        constraints: Vec::new().into(),
    };
    let set_of = |element: Schema| Schema::Coll {
        container: CollKind::Set,
        element: Arc::new(element),
    };
    let list_of = |prefix: Vec<Schema>| Schema::Seq {
        container: SeqKind::List,
        shape: SeqShape {
            prefix: prefix.into(),
            tail: None,
        },
    };

    // The supertype side. The wrapper holds a complement, and a complement is
    // the shape whose arm *proves*: an integer is outside the empty list, so
    // it is inside the complement of one. Carried back to the base for a
    // refutation alone, that proof is dropped and the pair reads unknown.
    let not_the_empty_list = Schema::Complement(Arc::new(list_of(Vec::new())));
    assert_eq!(
        rules(&Schema::Int, &not_the_empty_list),
        Relation::Holds,
        "the premise: the complement decides this pair"
    );
    assert_eq!(
        rules(&Schema::Int, &bare(not_the_empty_list.clone())),
        Relation::Holds,
        "and the wrapper narrows nothing, so it decides the same"
    );

    // The subtype side, where it is the refutations that are dropped: a
    // refinement inherits its base's proofs and nothing else, so a base the
    // rules refute leaves the pair unknown behind the wrapper. Two shapes,
    // because the refutation has to come from a rule rather than from the
    // disjointness reading -- which sees through the wrapper on its own and
    // would answer for either arm.
    for (sub, sup) in [
        (set_of(Schema::Int), set_of(Schema::Str)),
        (
            list_of(vec![Schema::Int, Schema::Int]),
            list_of(vec![Schema::Int]),
        ),
    ] {
        assert_eq!(
            rules(&sub, &sup),
            Relation::Fails,
            "the premise: {sub:?} is refuted below {sup:?}"
        );
        assert_eq!(
            rules(&bare(sub.clone()), &sup),
            Relation::Fails,
            "and the wrapper narrows nothing, so it is refuted too"
        );
    }
}

/// A refinement with no constraint earns the regions of its base.
///
/// The same reading, in the fold beside the rules, and the one the two arms
/// above take the work from: a pair whose supertype is a bare refinement is
/// decided by those arms before the regions are asked, so every consequence of
/// this arm is answered elsewhere and a mutation dropping it changes no
/// verdict. The reading is therefore asserted directly. What it buys is the
/// scalar shortcut -- a pair decided off two region sets rather than walked --
/// and an `Unknown` here is a cost rather than a wrong answer.
#[test]
fn a_refinement_with_no_constraint_earns_the_regions_of_its_base() {
    let bare = |base: Schema| Schema::Refine {
        base: Arc::new(base),
        constraints: Vec::new().into(),
    };
    for base in [Schema::Int, Schema::Str, Schema::ANYTHING] {
        assert_ne!(
            base.region_set(),
            Regions::Unknown,
            "the premise: {base:?} has regions to lend"
        );
        assert_eq!(
            bare(base.clone()).region_set(),
            base.region_set(),
            "the wrapper narrows nothing, so it reads the same regions"
        );
    }
    // The other half of the same arm: one that *does* narrow reads as unknown,
    // because a narrowed region set read back through a complement would
    // report an inhabited schema empty.
    assert_eq!(
        Schema::Refine {
            base: Arc::new(Schema::Int),
            constraints: vec![Constraint::Ge(OperandIx::new(0))].into(),
        }
        .region_set(),
        Regions::Unknown
    );
}

// THEORY: a-class-is-what-can-be-read
/// The attribute record, asked against every other shape on its own.
///
/// It is the node behind every dataclass, and the frontend never emits it
/// alone: `build_object` writes `Instance(C) ∧ AttrRecord`, so every row that
/// reached it reached it inside a meet. A node tested only inside a meet is a
/// node whose own arms are held by whatever the *other* member decided, which
/// is the shape of a rule that confirms itself.
///
/// The class and the record are split so each half is a set the rules already
/// know. This asks the record half what it knows: a proof, a refutation
/// standing on a value, or a decline -- one of the three per pair, and the
/// decline named rather than left as a row nobody wrote.
#[test]
fn an_attribute_record_relates_to_every_other_node() {
    let relation = |sub: &Schema, sup: &Schema| {
        let budget = Budget::new(DECISION_BUDGET);
        sub.subtype_relation(sup, &NoLeafRelations, &[], &budget)
    };
    let attrs = |fields: Vec<(&str, Schema)>| {
        Schema::attr_record(
            fields
                .into_iter()
                .map(|(name, schema)| attribute(name, schema))
                .collect(),
        )
    };
    let empty = attrs(vec![]);
    let x_int = attrs(vec![("x", Schema::Int)]);
    let x_bool = attrs(vec![("x", Schema::Bool)]);
    let x_int_y_str = attrs(vec![("x", Schema::Int), ("y", Schema::Str)]);

    // Widening by the record's own order: more attributes is a smaller set, and
    // an attribute narrowed is narrower. Both are proofs the arm must give.
    assert_eq!(relation(&x_int_y_str, &x_int), Relation::Holds);
    assert_eq!(relation(&x_int, &empty), Relation::Holds);
    assert_eq!(relation(&x_bool, &x_int), Relation::Holds, "bool is an int");
    // And the reverse of each widening is refuted rather than declined.
    assert_eq!(relation(&x_int, &x_int_y_str), Relation::Fails);
    assert_eq!(relation(&empty, &x_int), Relation::Fails);
    assert_eq!(relation(&x_int, &x_bool), Relation::Fails);

    // The lattice bounds, which every node owes.
    assert_eq!(relation(&x_int, &Schema::ANYTHING), Relation::Holds);
    assert_eq!(relation(&Schema::Nothing, &x_int), Relation::Holds);
    assert_eq!(relation(&x_int, &Schema::Nothing), Relation::Fails);
    // A record with an uninhabited attribute is the empty set, so it is below
    // everything -- decided by emptiness rather than by the shape.
    let impossible = attrs(vec![("x", Schema::Nothing)]);
    assert_eq!(relation(&impossible, &Schema::Str), Relation::Holds);

    // And against every other kind of node it **declines**, in both
    // directions. That is the answer rather than a gap: the record carries no
    // class, so it denotes every value holding these attributes whatever the
    // value is -- and a subclass of any kind may hold them. Without an oracle
    // that can enumerate a kind's values there is no witness either way, and a
    // refutation would be reporting a value nobody has.
    //
    // Named here so the decline is a row rather than a pair nobody wrote. A
    // rule that begins deciding one of these is a change this test sees.
    let others = [
        Schema::Int,
        Schema::Str,
        Schema::NoneType,
        Schema::list(SeqShape::homogeneous(Schema::Int)),
        Schema::set(Schema::Int),
        Schema::record(Vec::new(), Openness::Closed),
        Schema::mapping(MapClause {
            key: Schema::Str,
            value: Schema::Int,
        }),
        Schema::Complement(Arc::new(Schema::Int)),
    ];
    for other in &others {
        assert_eq!(
            relation(&x_int, other),
            Relation::Unknown,
            "an object against {other:?} has no witness either way"
        );
        assert_eq!(
            relation(other, &x_int),
            Relation::Unknown,
            "nor {other:?} against an object"
        );
    }

    // The one shape that does decide through a complement: a record below
    // another is outside that other's complement, which is the contravariant
    // arm reading the proof above rather than the oracle.
    assert_eq!(
        relation(&x_int_y_str, &Schema::Complement(Arc::new(empty.clone()))),
        Relation::Fails,
    );
}

/// A union covers the universe whatever sits beside the pair that covers it,
/// and in whatever order the members are written.
///
/// The sibling of the row above: `~bool | bool` is the universe, and a region
/// fold that stops at the first member the partition cannot read reads the
/// same three members as the universe or as unknown according to where the
/// opaque one falls, since nothing behind that member can reopen the answer. A
/// set of bytes is such a member.
///
/// The subject matters: it carries a length bound over an `int` base, which is
/// a refinement the descriptor refuses to lower, so the second decider cannot
/// answer the pair either and the rules are the whole of the answer.
#[test]
fn a_union_covers_the_universe_behind_a_member_the_partition_cannot_read() {
    let opaque = Schema::Coll {
        container: CollKind::Set,
        element: Arc::new(Schema::Bytes),
    };
    let subject = Schema::Complement(Arc::new(Schema::Seq {
        container: SeqKind::List,
        shape: SeqShape {
            prefix: vec![Schema::Float].into(),
            tail: Some(Arc::new(Schema::Refine {
                base: Arc::new(Schema::Int),
                constraints: vec![Constraint::MinLen(2)].into(),
            })),
        },
    }));
    let not_bool = Schema::Complement(Arc::new(Schema::Bool));

    for members in [
        vec![not_bool.clone(), Schema::Bool, opaque.clone()],
        vec![opaque.clone(), not_bool.clone(), Schema::Bool],
        vec![not_bool.clone(), opaque.clone(), Schema::Bool],
    ] {
        let universe = Schema::Union(members.clone().into());
        // The premise, read through the other fold: this really is the
        // universe. A row whose premise fails asserts nothing.
        assert!(
            Schema::Complement(Arc::new(universe.clone())).is_empty(),
            "{members:?} does not cover the universe"
        );
        assert!(
            subject.is_subtype_of(&universe),
            "{subject:?} is below the universe {members:?}"
        );
    }

    // The reading is the *supertype*'s alone, so a union that does not cover
    // the universe is not swept along with it.
    let partial = Schema::Union(vec![Schema::Bool, opaque.clone()].into());
    assert!(!Schema::Complement(Arc::new(partial.clone())).is_empty());
    assert!(!subject.is_subtype_of(&partial));

    // The same universe under the other two combinators, which is decided
    // without this reading and is why it has no arm for either.
    //
    // A **meet** covers the universe only when every member does, and the rule
    // for a meet on the right asks each member on its own, so each reaches the
    // union reading above by itself. A **complement** covers it only when the
    // schema under it holds no value, which is the question the complement
    // rule already asks. An arm for either would be one nothing can tell from
    // its own deletion, and these two rows are what says why.
    let cannot_hold = Schema::Intersection(vec![opaque.clone(), Schema::Bool, Schema::Str].into());
    // And a union that covers the universe *inside* another union, which the
    // outer one's own members do not cover between them: the member that
    // settles it is one the partition cannot read as a whole, so the outer
    // reading has to ask it the same question rather than pass it over.
    let nested = Schema::Union(
        vec![
            opaque.clone(),
            Schema::Union(members_of_the_universe(&opaque)),
        ]
        .into(),
    );
    for universe in [
        nested,
        Schema::Intersection(vec![Schema::Union(members_of_the_universe(&opaque))].into()),
        Schema::Complement(Arc::new(cannot_hold)),
    ] {
        assert!(
            Schema::Complement(Arc::new(universe.clone())).is_empty(),
            "{universe:?} does not cover the universe"
        );
        assert!(
            subject.is_subtype_of(&universe),
            "{subject:?} is below the universe {universe:?}"
        );
    }
}

/// A union covers the universe where no member's region does the covering:
/// `~None | ~set[Any]` holds every value, because none is both `None` and a
/// set, but `~set[Any]` has no region, so the region walk sees every region
/// save `None` and stops short.
///
/// The nightly laws lane drew it, with a literal subject the descriptor cannot
/// lower without a pool -- so, as in the row above, the rules are the whole of
/// the answer. They read it one De Morgan step in, where the union is the meet
/// `None & set[Any]` of two kinds sharing no value.
#[test]
fn a_union_of_complements_covers_the_universe_where_their_inners_are_disjoint() {
    let not_none = Schema::Complement(Arc::new(Schema::NoneType));
    let not_a_set = Schema::Complement(Arc::new(Schema::Coll {
        container: CollKind::Set,
        element: Arc::new(Schema::ANYTHING),
    }));
    let subject = Schema::Union(
        vec![Schema::Complement(Arc::new(Schema::Literal(ConstIx::new(
            0,
        ))))]
        .into(),
    );
    let not_a_list = Schema::Complement(Arc::new(Schema::Seq {
        container: SeqKind::List,
        shape: SeqShape::homogeneous(Schema::ANYTHING),
    }));
    // One member the walk reads and one it passes over, then two it passes
    // over: the meet is asked wherever the walk skipped a member, however many
    // it read.
    for members in [
        vec![not_none.clone(), not_a_set.clone()],
        vec![not_a_set.clone(), not_a_list],
    ] {
        let universe = Schema::Union(members.clone().into());
        assert!(
            Schema::Complement(Arc::new(universe.clone())).is_empty(),
            "{members:?} does not cover the universe"
        );
        assert_eq!(
            subject.subtype_relation_under(&universe, &NoLeafRelations, &[]),
            Relation::Holds,
            "{subject:?} is below the universe {members:?}"
        );
    }

    // Inners that share a value -- `{1}` is a set and a set of ints -- leave
    // the union short of the universe, and the reading does not sweep it along.
    let not_a_set_of_ints = Schema::Complement(Arc::new(Schema::Coll {
        container: CollKind::Set,
        element: Arc::new(Schema::Int),
    }));
    let partial = Schema::Union(vec![not_a_set, not_a_set_of_ints].into());
    assert!(!Schema::Complement(Arc::new(partial.clone())).is_empty());
    assert!(!subject.is_subtype_of(&partial));
}

/// `~bool | bool | opaque`, the union the row above is written around.
fn members_of_the_universe(opaque: &Schema) -> crate::Members {
    vec![
        Schema::Complement(Arc::new(Schema::Bool)),
        Schema::Bool,
        opaque.clone(),
    ]
    .into()
}

/// A union nested in the union is read as its members: `~c | (c)`, with `(c)`
/// a union of one member, covers the universe as `~c | c` does.
///
/// The fuzzer's pair has an `int` constant and a subject whose unions nest
/// inside one another. The rules are asked alone, so their answer is held
/// whatever the set reading builds. One De Morgan step in, the union taken
/// whole is `c & ~(c)`, which the meet's fold reads as two spellings; read
/// through the nested union it is `c & ~c`.
#[test]
fn a_union_nested_in_the_union_is_read_as_its_members() {
    /// A pool holding the one constant, so the set reading can lower it. The
    /// rules ask the pool nothing.
    struct MinusTwo;
    impl Constants for MinusTwo {
        fn constant(&self, index: ConstIx) -> Option<Operand> {
            (index.get() == 0).then_some(Operand::Integer(-2))
        }
    }
    impl LeafRelations for MinusTwo {
        fn leaf_subtype(&self, _: &Schema, _: &Schema) -> Option<bool> {
            None
        }
    }
    let raw = |members: Vec<Schema>| Schema::Union(members.into());
    let not = |schema: Schema| Schema::Complement(Arc::new(schema));
    let constant = Schema::Literal(ConstIx::new(0));
    let set_of_str = Schema::Coll {
        container: CollKind::Set,
        element: Arc::new(Schema::Str),
    };
    // `~set[str] & (float | (int | (~c | c)))`, as the fuzzer drew it.
    let subject = Schema::Intersection(
        vec![
            not(set_of_str),
            raw(vec![
                Schema::Float,
                raw(vec![
                    Schema::Int,
                    raw(vec![not(constant.clone()), constant.clone()]),
                ]),
            ]),
        ]
        .into(),
    );
    // The drawn supertype, the nesting moved to the complement's side, and a
    // nested union of two members one level further in.
    for universe in [
        raw(vec![not(constant.clone()), raw(vec![constant.clone()])]),
        raw(vec![raw(vec![not(constant.clone())]), constant.clone()]),
        raw(vec![
            not(constant.clone()),
            raw(vec![raw(vec![Schema::Int, constant.clone()])]),
        ]),
    ] {
        assert!(
            not(universe.clone()).is_empty_with(&MinusTwo, &[]),
            "the premise: {universe:?} is the universe"
        );
        let budget = Budget::new(DECISION_BUDGET);
        assert_eq!(
            subject.subtype_relation(&universe, &MinusTwo, &[], &budget),
            Relation::Holds,
            "{subject:?} below {universe:?} by the rules"
        );
        assert_eq!(
            subject.subtype_relation_under(&universe, &MinusTwo, &[]),
            Relation::Holds,
            "{subject:?} below {universe:?}"
        );
    }
}

/// A float refinement holds a value the rules read at its edges, in every asking, so
/// a refutation by kind stands on it where the sets read no constant of the
/// supertype: the bindings hand no `int` past 64 bits to the pool.
#[test]
fn a_float_refinement_holds_a_value_the_rules_read_at_its_edges() {
    /// A `Fraction(5, 16)` bound, a float exactly, and a constant of `int` the pool
    /// cannot read.
    struct Wide;
    impl Constants for Wide {
        fn operand(&self, index: OperandIx) -> Option<Operand> {
            (index.get() == 0).then_some(Operand::Rational {
                floor: crate::descr::wide::WideInt::Small(0),
                ceil: crate::descr::wide::WideInt::Small(1),
                below: 0.3125,
                above: 0.3125,
            })
        }
    }
    impl LeafRelations for Wide {
        fn leaf_subtype(&self, _: &Schema, _: &Schema) -> Option<bool> {
            None
        }
        fn literal_kind(&self, _: ConstIx) -> Option<Kind> {
            Some(Kind::Int)
        }
    }
    let refined = |constraint: Constraint| Schema::Refine {
        base: Arc::new(Schema::Float),
        constraints: vec![constraint].into(),
    };
    let wide = Schema::Literal(ConstIx::new(0));
    let at = OperandIx::new(0);
    assert_eq!(
        refined(Constraint::Ge(at)).subtype_relation_under(&wide, &Wide, &[]),
        Relation::Fails,
        "a float at or past a bound is no int"
    );
    assert_eq!(
        refined(Constraint::Le(at)).subtype_relation_under(&wide, &Wide, &[]),
        Relation::Fails,
        "nor one at or below it"
    );
}

// THEORY: structural-rather-than-reduction, a-set-is-a-powerset
/// The structural inclusion rules, held to their own work.
///
/// The descriptor is asked after these rules and decides much of what they
/// do, so a defect in one is invisible through `is_subtype_of` -- the answer
/// comes out right for the other reason. `is_subtype_of_under` is the
/// structural procedure alone, which is where each rule has to be pinned.
#[test]
fn the_structural_inclusion_rules_decide_without_the_descriptor() {
    // Built raw rather than through the smart constructors, which fold a
    // meet of two kinds before it ever reaches the rule under test.
    let meet = |members: [Schema; 2]| Schema::Intersection(members.into());
    let joined = Schema::union([Schema::Int, Schema::Float]);

    // `A ⊆ (Y ∩ Z)` needs both conjuncts.
    assert!(structural(
        &Schema::Int,
        &meet([Schema::Int, joined.clone()])
    ));
    assert!(!structural(
        &Schema::Int,
        &meet([Schema::Int, Schema::Float])
    ));
    // `(A ∩ B) ⊆ C` when some conjunct already is, and when the meet lands
    // in one branch of a union supertype -- the second half of that arm.
    assert!(structural(&meet([Schema::Int, Schema::Str]), &Schema::Int));
    assert!(structural(
        &meet([Schema::Int, Schema::Bytes]),
        &Schema::union([Schema::Int, Schema::Str])
    ));
    // An inhabited meet that no branch covers: an empty one would be a
    // subtype of everything and would say nothing about the rule.
    assert!(!structural(
        &meet([Schema::Int, joined.clone()]),
        &Schema::union([Schema::Float, Schema::Str])
    ));

    // Set and frozenset inclusion reduces to element inclusion, and the two
    // kinds do not cross.
    let ints = Schema::set(Schema::Int);
    assert!(structural(&ints, &Schema::set(joined.clone())));
    assert!(!structural(&ints, &Schema::frozen_set(joined.clone())));
    assert!(structural(
        &Schema::frozen_set(Schema::Int),
        &Schema::frozen_set(joined.clone())
    ));

    // Each rule above is a *shortcut*: delete it and the general reduction
    // `A ⊆ B` to `A ∩ ¬B = ∅` decides the same thing. What the shortcut is
    // for is the case where that reduction declines -- and an atom carrying
    // a callback is exactly one, since the complement law does not hold of
    // it. So each rule is pinned over a schema the reduction cannot read.
    let opaque = Schema::Refine {
        base: Arc::new(Schema::Int),
        constraints: vec![Constraint::Predicate(PredIx::new(0))].into(),
    };
    assert!(structural(&opaque, &meet([opaque.clone(), opaque.clone()])));
    assert!(structural(&meet([opaque.clone(), Schema::Str]), &opaque));
    assert!(structural(
        &meet([opaque.clone(), Schema::Str]),
        &Schema::union([opaque.clone(), Schema::Float])
    ));

    // Complement is contravariant: the inclusion under it runs the other way.
    let wider = Schema::Complement(Arc::new(Schema::Int));
    let narrower = Schema::Complement(Arc::new(joined));
    assert!(structural(&narrower, &wider));
    assert!(!structural(&wider, &narrower));
    // And over an atom the reduction cannot read, where nothing else does.
    assert!(structural(
        &Schema::Complement(Arc::new(opaque.clone())),
        &Schema::Complement(Arc::new(meet([opaque.clone(), Schema::Str])))
    ));
}

/// A fixed-arity sequence splits across the branches of a union, decided by
/// the product rule rather than by the descriptor beside it.
#[test]
fn a_product_splits_across_a_union_without_the_descriptor() {
    let pair = |a: Schema, b: Schema| Schema::tuple(SeqShape::fixed([a, b]));
    let subject = pair(Schema::union([Schema::Int, Schema::Str]), Schema::Int);
    let split = Schema::union([
        pair(Schema::Int, Schema::Int),
        pair(Schema::Str, Schema::Int),
    ]);

    assert!(structural(&subject, &split), "the branches cover it");
    assert!(
        !structural(
            &subject,
            &Schema::union([
                pair(Schema::Int, Schema::Int),
                pair(Schema::Bytes, Schema::Int),
            ])
        ),
        "and branches that do not cover it decide no"
    );
    // A repeated tail is not a product, so there is nothing to split.
    let variadic = Schema::tuple(SeqShape::homogeneous(Schema::union([
        Schema::Int,
        Schema::Str,
    ])));
    assert!(!structural(
        &variadic,
        &Schema::union([
            Schema::tuple(SeqShape::homogeneous(Schema::Int)),
            Schema::tuple(SeqShape::homogeneous(Schema::Str)),
        ])
    ));
}

/// The keyed-map rule declines where clauses of the supertype cover a clause
/// of the subject only together, and the set representation decides it.
///
/// `dict[int | str, int]` is below `{int: int, str: int}`: an `int` key falls
/// under the first clause and a `str` key under the second, and no one clause
/// holds both. The rule reads one clause of `b` per clause of `a`, which is
/// sound and complete on no shape; the doc says so rather than claiming the
/// pure-mapping case whole.
#[test]
fn a_mapping_covered_by_clauses_together_is_the_sets_to_decide() {
    let clause = |key: Schema, value: Schema| MapClause { key, value };
    let joined = Schema::mapping(clause(
        Schema::union([Schema::Int, Schema::Str]),
        Schema::Int,
    ));
    let apart = Schema::keyed_map(
        Vec::new(),
        vec![
            clause(Schema::Int, Schema::Int),
            clause(Schema::Str, Schema::Int),
        ],
    );
    let budget = Budget::new(DECISION_BUDGET);
    assert_eq!(
        joined.subtype_relation(&apart, &NoLeafRelations, &[], &budget),
        Relation::Unknown,
        "the rule reads one clause of the supertype per clause"
    );
    assert_eq!(
        joined.subtype_relation_under(&apart, &NoLeafRelations, &[]),
        Relation::Holds,
        "and the sets read them together"
    );
}

/// A conjunct that refutes on a value of its own refutes beside one the rules
/// decline.
///
/// A record's required-ness is a conjunct beside each field's depth, not a
/// step after it: the value leaving the key out carries no entry for the
/// depth to judge. A sequence's tail is one beside its prefix: the value
/// repeating a bad element once past the prefix needs the prefix to hold a
/// value, not to align. Read as steps, a depth or a prefix the rules decline
/// hid the refutation beside it.
#[test]
fn a_conjunct_refutes_beside_one_the_rules_decline() {
    let relation = |sub: &Schema, sup: &Schema| {
        let budget = Budget::new(DECISION_BUDGET);
        sub.subtype_relation(sup, &NoLeafRelations, &[], &budget)
    };
    let opaque = |slot: usize| Schema::Refine {
        base: Arc::new(Schema::Int),
        constraints: vec![Constraint::Predicate(PredIx::new(slot))].into(),
    };
    assert_eq!(
        relation(&Schema::Int, &opaque(1)),
        Relation::Unknown,
        "the depth declines on its own"
    );

    let record = |schema: Schema, required: bool| closed(vec![field("a", schema, required)]);
    assert_eq!(
        relation(&record(opaque(0), false), &record(opaque(1), true)),
        Relation::Fails
    );
    assert_eq!(
        relation(&record(Schema::Int, false), &record(opaque(1), true)),
        Relation::Fails
    );

    let repeating =
        |first: Schema, tail: Schema| Schema::list(SeqShape::prefix_tail([first], tail));
    assert_eq!(
        relation(
            &repeating(Schema::Int, Schema::Int),
            &repeating(opaque(1), Schema::Str)
        ),
        Relation::Fails
    );
    // A prefix the rules cannot prove has a value names no value for the tail
    // to stand on, so that one stays declined.
    assert_eq!(
        relation(
            &repeating(opaque(0), Schema::Int),
            &repeating(opaque(1), Schema::Str)
        ),
        Relation::Unknown
    );
}

/// The structural region rules decide without the descriptor, and stay
/// pinned where it would otherwise answer for them.
///
/// `is_empty` asks the descriptor after these rules, so a defect in them is
/// invisible through it -- the answer comes out right for the other reason.
/// `is_empty_under` is the structural procedure alone, which is where a rule
/// has to be held to its own work.
#[test]
fn the_scalar_regions_decide_a_disjoint_meet_without_the_descriptor() {
    for (left, right) in [
        (Schema::NoneType, Schema::Str),
        (Schema::Str, Schema::Float),
        (Schema::NoneType, Schema::Bytes),
    ] {
        let meet = Schema::meet([left.clone(), right.clone()]);
        assert!(
            meet.is_empty_under(&[]),
            "{left:?} and {right:?} share no region"
        );
    }
}

/// A sequence with an uninhabited prefix element admits nothing, decided by
/// the structural rule rather than by the descriptor beside it.
#[test]
fn an_uninhabited_prefix_empties_a_sequence_without_the_descriptor() {
    let empty_element = Schema::list(SeqShape::fixed([Schema::Nothing]));
    assert!(empty_element.is_empty_under(&[]));

    // The tail is not a prefix: a sequence may stop before it, so an
    // uninhabited tail leaves the sequence that ends at the prefix.
    let empty_tail = Schema::list(SeqShape::homogeneous(Schema::Nothing));
    assert!(!empty_tail.is_empty_under(&[]));
}

use crate::ir::{ClassIx, ConstIx, PredIx};
use proptest::prelude::*;

/// A generator mixing the scalar-decidable atoms with opaque leaves (the
/// gradual `Any`, a literal, a content-bearing set) under the Boolean
/// combinators, so both the region-carrying and the `Regions::Unknown` paths and
/// their propagation through every combinator are exercised.
fn schema() -> impl Strategy<Value = Schema> {
    let leaf = prop_oneof![
        Just(Schema::ANYTHING),
        Just(Schema::Nothing),
        Just(Schema::NoneType),
        Just(Schema::Bool),
        Just(Schema::Int),
        Just(Schema::Float),
        Just(Schema::Str),
        Just(Schema::Bytes),
        Just(Schema::ANY),
        Just(Schema::Literal(ConstIx::new(0))),
        Just(Schema::set(Schema::Int)),
    ];
    leaf.prop_recursive(4, 24, 3, |inner| {
        prop_oneof![
            proptest::collection::vec(inner.clone(), 1..4).prop_map(|m| Schema::Union(m.into())),
            proptest::collection::vec(inner.clone(), 1..4)
                .prop_map(|m| Schema::Intersection(m.into())),
            inner.prop_map(|s| Schema::Complement(Arc::new(s))),
        ]
    })
}

proptest! {
    /// Asking whether a schema covers the universe is the same question as
    /// asking whether its complement is empty. The lattice bound
    /// `A subset-of U` is decided the second way in principle and the first way
    /// in the code, because the first builds nothing; this holds the two
    /// together so the cheaper one cannot drift from the rule it stands in for.
    ///
    /// The reading it is held to is [`covers_the_universe`], the complete one,
    /// or a union whose complements, pushed one level in, meet in nothing as
    /// they are built (`pushed_complement_is_placed` below `nothing`), which is
    /// how `¬(¬a ∪ a)` built raw reads as empty where the walk passes over an
    /// opaque member.
    /// The *fast* region fold is a sound lower bound on it and no more: it
    /// stops at the first member the partition cannot read, so `list | object`
    /// covers the universe and folds to an unknown region. Pinning the
    /// complement's emptiness to that fold instead would pin it to the stop,
    /// and a subject denoting nothing would not be below everything. Both
    /// directions are asserted, so the verdict can neither fall behind the
    /// reading nor run ahead of it.
    #[test]
    fn covering_the_universe_is_the_complement_being_empty(s in schema()) {
        let budget = Budget::new(DECISION_BUDGET);
        let via_complement = Schema::Complement(Arc::new(s.clone()))
            .is_empty_rec(&mut Cx::new(&NoLeafRelations, &[], &budget));
        let covered = s.covers_the_universe()
            || (matches!(s, Schema::Union(_))
                && pushed_complement_is_placed(&s, &Schema::Nothing, &[]));
        prop_assert_eq!(via_complement, covered);
        // And the fast fold is below the complete reading, never past it.
        let budget = Budget::new(DECISION_BUDGET);
        let (_, regions) =
            s.empty_and_region(&mut Cx::new(&NoLeafRelations, &[], &budget));
        if regions == Regions::Known(Region::ALL) {
            prop_assert!(s.covers_the_universe());
        }
    }

    /// The bottom-up region folded by `empty_and_region` is exactly the region
    /// `region_set` recomputes from scratch, for every schema. This pins the two
    /// region code paths together so a future change to one cannot silently
    /// diverge from the other (the emptiness decision relies on their agreement).
    #[test]
    fn empty_and_region_folds_the_same_region_as_region_set(s in schema()) {
        let folded = s
            .empty_and_region(&mut Cx::new(&NoLeafRelations, &[], &Budget::new(DECISION_BUDGET)))
            .1;
        prop_assert_eq!(folded, s.region_set());
    }
}

/// A union fold stops only once a member is known inhabited. The stopping rule
/// reads the *inhabited* accumulator, not the empty one: a member that is
/// empty and opaque leaves the verdict open, and breaking there would report a
/// union empty on the strength of the members walked so far.
///
/// The witness needs a member that is empty with an unknown region -- a record
/// with an uninhabited required field -- followed by an inhabited one, because
/// a member that is empty with a *known* region cannot make the accumulator
/// absorbing on its own.
#[test]
fn a_union_fold_stops_only_once_a_member_is_inhabited() {
    let uninhabited = Schema::record(
        vec![Field {
            name: "a".into(),
            schema: Schema::Nothing,
            required: true,
        }],
        crate::ir::Openness::Closed,
    );
    assert!(uninhabited.is_empty());
    assert_eq!(uninhabited.region_set(), Regions::Unknown);

    // The union is inhabited by its second member, which the fold reaches only
    // by not stopping at the first.
    let union = Schema::union([uninhabited.clone(), Schema::Int]);
    assert!(!union.is_empty());
    // Every member uninhabited is still empty, so the stop does not hide that.
    assert!(Schema::union([uninhabited.clone(), uninhabited]).is_empty());
}

#[test]
fn is_empty_decides_complement_and_disjoint_intersections() {
    let list = |e| Schema::list(SeqShape::homogeneous(e));
    let not = |s| Schema::Complement(Arc::new(s));

    // A ∩ ¬A is empty for a structural A the scalar region bitset cannot see.
    let a = list(Schema::Int);
    assert!(Schema::Intersection(vec![a.clone(), not(a)].into()).is_empty());

    // `Any` is the top, spelled, so it obeys the law the top obeys: the
    // spelling is not a set and no rule reads it.
    assert!(Schema::Intersection(vec![Schema::ANY, not(Schema::ANY)].into()).is_empty());
    assert!(Schema::Intersection(vec![Schema::ANY, not(Schema::ANYTHING)].into()).is_empty());

    // Disjoint structural kinds: a list is never a set.
    assert!(
        Schema::Intersection(vec![list(Schema::Int), Schema::set(Schema::Int)].into()).is_empty()
    );

    // A refined int is still an int, disjoint from str.
    assert!(
        Schema::Intersection(
            vec![
                Schema::Refine {
                    base: Arc::new(Schema::Int),
                    constraints: vec![Constraint::Ge(OperandIx::new(0))].into(),
                },
                Schema::Str,
            ]
            .into()
        )
        .is_empty()
    );

    // Sanity: two same-kind lists share the empty list, so not empty.
    assert!(!Schema::Intersection(vec![list(Schema::Int), list(Schema::Bool)].into()).is_empty());
}

/// The two rules that read only the left side -- a reference unfolds, a
/// refinement drops to its base -- and the union rule beside them.
///
/// A union on the right is tried branch by branch, which commits to a
/// branch. Both readings are sound and neither subsumes the other, so where
/// both apply both are asked; these are the cases that separate them.
#[test]
fn a_reference_and_a_refinement_are_read_beside_the_union_rule() {
    let defs = vec![Schema::union([Schema::Int, Schema::Str])];
    let reference = Schema::Ref(DefIx::new(0));
    let body = Schema::union([Schema::Int, Schema::Str]);
    let refined = |base: Schema| Schema::Refine {
        base: Arc::new(base),
        constraints: vec![Constraint::Ge(OperandIx::new(0))].into(),
    };

    // Against a union: only the left-side rule decides these. The reference
    // is in no branch of its own body, and the refinement is in neither
    // branch of the union it refines.
    assert!(reference.is_subtype_of_under(&body, &NoLeafRelations, &defs));
    assert!(refined(body.clone()).is_subtype_of(&body));

    // Against a non-union: the same two rules, reached through their own
    // arms rather than through the union rule.
    assert!(Schema::Ref(DefIx::new(0)).is_subtype_of_under(
        &Schema::union([Schema::Int, Schema::Str, Schema::Bytes]),
        &NoLeafRelations,
        &defs
    ));
    assert!(refined(Schema::Int).is_subtype_of(&Schema::Int));
    let int_def = vec![Schema::Int];
    assert!(Schema::Ref(DefIx::new(0)).is_subtype_of_under(
        &Schema::Int,
        &NoLeafRelations,
        &int_def
    ));

    // The union rule is not replaced by them. A branch equal to the subject
    // settles it, and the base rule would answer no: `int` is not below the
    // refinement, so a subject that IS the refinement is decided only by the
    // branch it equals.
    let narrowed = refined(Schema::Int);
    assert!(narrowed.is_subtype_of(&Schema::union([narrowed.clone(), Schema::Str])));
    // And a subject that neither rule reaches still lands in its branch.
    assert!(Schema::Int.is_subtype_of(&Schema::union([Schema::Int, Schema::Str])));

    // Sound in the other direction: unfolding a reference is not a license.
    assert!(!Schema::Ref(DefIx::new(0)).is_subtype_of_under(
        &Schema::union([Schema::Int, Schema::Bytes]),
        &NoLeafRelations,
        &defs
    ));
    // A reference no definition resolves decides nothing.
    assert!(!Schema::Ref(DefIx::new(9)).is_subtype_of_under(&body, &NoLeafRelations, &defs));
}

/// A field, spelled once rather than at each of the many sites below.
fn field(name: &str, schema: Schema, required: bool) -> Field {
    Field {
        name: name.into(),
        schema,
        required,
    }
}

/// An attribute, spelled once for the same reason.
fn attribute(name: &str, schema: Schema) -> Attribute {
    Attribute {
        name: name.into(),
        schema,
    }
}

/// A record: declared fields and no catch-all clause, so it is closed.
fn closed(fields: Vec<Field>) -> Schema {
    Schema::KeyedMap {
        fields: fields.into(),
        defaults: Vec::new().into(),
    }
}

/// A record with a catch-all clause, which is what makes it open.
fn open(fields: Vec<Field>) -> Schema {
    Schema::KeyedMap {
        fields: fields.into(),
        defaults: vec![MapClause {
            key: Schema::Str,
            value: Schema::ANYTHING,
        }]
        .into(),
    }
}

fn meet_is_empty(members: &[Schema]) -> bool {
    keyed_map_meet_verdict(
        members,
        &mut Cx::new(&NoLeafRelations, &[], &Budget::new(DECISION_BUDGET)),
    )
    .is_empty()
}

/// The complement of a meet holds what a complemented member's inner set
/// holds: pushed in, it is the union of the members' complements.
///
/// `¬(¬{"a": None} ∩ ¬{})` is `{"a": None} ∪ {}`, which holds `{}`, and a record
/// has no region for the partition to read it by. The inner set is read by its
/// shape, and one whose shape names no value says nothing this way.
#[test]
fn the_complement_of_a_meet_holds_a_complemented_member_s_values() {
    let complement = |inner| Schema::Complement(Arc::new(inner));
    let none_at_a = closed(vec![field("a", Schema::NoneType, true)]);
    let pushed = complement(Schema::Intersection(
        vec![complement(none_at_a), complement(closed(Vec::new()))].into(),
    ));
    assert_eq!(pushed.verdict(), Verdict::Inhabited);

    let empty_inner = Schema::Intersection(vec![Schema::Int, Schema::Str].into());
    let met = Schema::Intersection(vec![complement(empty_inner), closed(Vec::new())].into());
    assert_eq!(
        super::emptiness::a_complemented_member_holds_a_value(&met),
        Verdict::Unknown
    );
    assert_ne!(complement(met).verdict(), Verdict::Empty);
}

/// The two rules [Cas23, (11)] and [Cas23, (12)] give for a meet of record
/// atoms, and the guard of [Cas23, fn. 11] that stops each from firing where it
/// must not.
///
/// Driven against the rule rather than through `is_empty`, because the
/// question is which of these shapes the rule answers for: reached through
/// the decision procedure, an intersection has half a dozen other reasons to
/// be reported empty, and a test that only watches the verdict cannot tell
/// which one spoke.
#[test]
fn a_record_meet_is_empty_only_where_a_required_key_cannot_hold() {
    // Rule one: a key required somewhere whose types meet to nothing.
    assert!(meet_is_empty(&[
        closed(vec![field("a", Schema::Int, true)]),
        closed(vec![field("a", Schema::Str, true)]),
    ]));
    // The types must actually meet to nothing. `bool` is below `int`, so
    // these two agree on every bool.
    assert!(!meet_is_empty(&[
        closed(vec![field("a", Schema::Int, true)]),
        closed(vec![field("a", Schema::Bool, true)]),
    ]));

    // Rule two: a key required somewhere and absent from a closed map.
    assert!(meet_is_empty(&[
        closed(vec![field("a", Schema::Int, true)]),
        closed(vec![field("b", Schema::Int, true)]),
    ]));
    // Rule two reads no type: a key one map alone gives a type has no meet to
    // read, the map's own rule reading that type, so the rule spends no step.
    let budget = Budget::new(DECISION_BUDGET);
    assert_eq!(
        keyed_map_meet_verdict(
            &[
                closed(vec![field("a", Schema::Int, true)]),
                closed(vec![field("b", Schema::Int, true)]),
            ],
            &mut Cx::new(&NoLeafRelations, &[], &budget),
        ),
        Verdict::Empty
    );
    assert_eq!(budget.left(), DECISION_BUDGET, "a lone type is met");
    // The map that lacks the key must be closed. A clause admits keys the
    // field list does not name, so an open map is no obstacle.
    assert!(!meet_is_empty(&[
        closed(vec![field("a", Schema::Int, true)]),
        open(vec![]),
    ]));
    // And a closed map that declares the key is no obstacle either, which is
    // the same walk reading the field list the other way.
    assert!(!meet_is_empty(&[
        closed(vec![field("a", Schema::Int, true)]),
        closed(vec![field("a", Schema::ANYTHING, true)]),
    ]));

    // Footnote 11: only a REQUIRED key can empty a meet. Two optional fields
    // whose types share nothing still admit the empty dict, and so does a
    // key absent from a closed map when nothing requires it.
    assert!(!meet_is_empty(&[
        closed(vec![field("a", Schema::Int, false)]),
        closed(vec![field("a", Schema::Str, false)]),
    ]));
    assert!(!meet_is_empty(&[
        closed(vec![field("a", Schema::Int, false)]),
        closed(vec![field("b", Schema::Int, false)]),
    ]));
    // Required on ONE side is enough: the meet must satisfy both maps, so a
    // key one of them demands is a key every value in the meet carries.
    assert!(meet_is_empty(&[
        closed(vec![field("a", Schema::Int, true)]),
        closed(vec![field("a", Schema::Str, false)]),
    ]));

    // Beside a map with clauses the meet is read as one record, R◦, whose
    // required label `a` holds the meet of every map's type for it -- here
    // nothing -- so the meet is empty by the record's own reading
    // [Cas23, (11)], which answers what the keyed-map node's own rule answers
    // of the first map alone.
    assert!(meet_is_empty(&[
        closed(vec![field("a", Schema::Nothing, true)]),
        open(vec![]),
    ]));
    assert!(
        Schema::Intersection(
            vec![
                closed(vec![field("a", Schema::Nothing, true)]),
                open(vec![]),
            ]
            .into()
        )
        .is_empty()
    );

    // Fewer than two maps is not a meet of maps. One map alone is decided by
    // the node's own rule, and a meet with a non-map member says nothing
    // about the keys.
    assert!(!meet_is_empty(&[closed(vec![field(
        "a",
        Schema::Nothing,
        true
    )])]));
    assert!(!meet_is_empty(&[
        closed(vec![field("a", Schema::Int, true)]),
        Schema::Str,
    ]));
    // Three maps: the pair that cannot hold together need not be the first
    // two, so the scan runs over all of them rather than stopping at a count.
    assert!(meet_is_empty(&[
        open(vec![]),
        closed(vec![field("a", Schema::Int, true)]),
        closed(vec![field("a", Schema::Str, true)]),
    ]));
}

// THEORY: regularity-bounds-the-goals
/// A meet of two maps that refer back to it is decided within its unfoldings.
///
/// The key both maps require carries a type that names the fixpoint, so the
/// meet of those types unfolds the fixpoint again, and that unfolding reaches
/// the same meet. It is a required position of the node being decided, so the
/// reference read there is the cycle the field of a single map reads it as. A
/// fresh `visiting` list at the meet reached the rule once per unfolding, and
/// the stack gave out before the budget did.
#[test]
fn a_recursive_meet_of_maps_is_decided_within_its_unfoldings() {
    let this = Schema::Ref(DefIx::new(0));
    let defs = vec![Schema::Intersection(
        vec![
            closed(vec![field(
                "a",
                Schema::union([this.clone(), Schema::Int]),
                true,
            )]),
            closed(vec![field(
                "a",
                Schema::union([this.clone(), Schema::Str]),
                true,
            )]),
        ]
        .into(),
    )];
    let budget = Budget::new(DECISION_BUDGET);
    // The meet holds no finite value: a value of the key is in both unions, so
    // it is in the fixpoint again. Declining is sound, and a claim of a value
    // is not.
    let verdict = this.verdict_rec(&mut Cx::new(&NoLeafRelations, &defs, &budget));
    assert_ne!(verdict, Verdict::Inhabited);
    let spent = DECISION_BUDGET - budget.left();
    assert!(spent < 100, "the meet spent {spent} steps");
}

/// The rules' verdict on `schema` under `defs`, and the steps it spent.
fn rules_verdict(schema: &Schema, defs: &[Schema]) -> (Verdict, u32) {
    let budget = Budget::new(DECISION_BUDGET);
    let verdict = schema.verdict_rec(&mut Cx::new(&NoLeafRelations, defs, &budget));
    (verdict, DECISION_BUDGET - budget.left())
}

// THEORY: two-fixpoints-one-procedure
/// A meet with a reference is decided by unfolding the reference into it.
///
/// `chain = None | {"next": chain}`. Its meet with `{"next": int}` is empty: a
/// link's `next` is `None` or a link, and neither is an `int`. Its meet with
/// `{"next": {"next": None}}` holds that record. Each is the definition's
/// branches met with the record, and a link met with the record asks the meet
/// of the chain with the record's key, which is a meet with a reference again.
/// The rules decide both, so neither waits for the descriptor, which cuts the
/// reference to the top and reads each meet as the record alone.
#[test]
fn a_meet_with_a_reference_is_its_definition_met_with_the_rest() {
    let chain = Schema::Ref(DefIx::new(0));
    let defs = vec![Schema::union([
        Schema::NoneType,
        closed(vec![field("next", chain.clone(), true)]),
    ])];
    let meet = |other: Schema| Schema::Intersection(vec![chain.clone(), other].into());
    let next = |schema: Schema| closed(vec![field("next", schema, true)]);
    assert_eq!(
        rules_verdict(&meet(next(Schema::Int)), &defs).0,
        Verdict::Empty
    );
    assert_eq!(
        rules_verdict(&meet(next(next(Schema::NoneType))), &defs).0,
        Verdict::Inhabited
    );
    // A record that asks what the chain holds three links down, and one that
    // asks a chain longer than any it holds of a kind it does not.
    let deep = next(next(next(Schema::NoneType)));
    assert_eq!(rules_verdict(&meet(deep), &defs).0, Verdict::Inhabited);
    let deep_int = next(next(next(Schema::Int)));
    assert_eq!(rules_verdict(&meet(deep_int), &defs).0, Verdict::Empty);
    // An optional key the record adds is left out of the dict that witnesses it.
    let wider = closed(vec![
        field("next", Schema::NoneType, true),
        field("v", Schema::Int, false),
    ]);
    assert_eq!(rules_verdict(&meet(wider), &defs).0, Verdict::Inhabited);
}

/// The reference a meet unfolds is not the reference resolved alone.
///
/// `t = None | {"a": t}` and `X = {"a": None | {"a": None}}`: `{"a": None}` is
/// in both. Unfolding `t` into the meet asks `t ∧ (None | {"a": None})` of the
/// key, and that `t` is read as a meet of its own. Read as the reference already
/// being resolved -- the cycle a lone reference reads back as empty -- the key
/// and the meet would read empty.
#[test]
fn a_meet_unfolds_a_reference_under_its_own_goal() {
    let t = Schema::Ref(DefIx::new(0));
    let defs = vec![Schema::union([
        Schema::NoneType,
        closed(vec![field("a", t.clone(), true)]),
    ])];
    let x = closed(vec![field(
        "a",
        Schema::union([
            Schema::NoneType,
            closed(vec![field("a", Schema::NoneType, true)]),
        ]),
        true,
    )]);
    let meet = Schema::Intersection(vec![t.clone(), x].into());
    assert_eq!(rules_verdict(&meet, &defs).0, Verdict::Inhabited);
    // Asked from inside the reference's own resolution, the answer is the same.
    let defs = vec![
        Schema::union([Schema::NoneType, closed(vec![field("a", t.clone(), true)])]),
        meet,
    ];
    assert_eq!(
        rules_verdict(&Schema::Ref(DefIx::new(1)), &defs).0,
        Verdict::Inhabited
    );
}

/// Below an unfolding a union is distributed whatever its width, as the
/// definition's own branches are: the bound on a meet's normal form is for a
/// meet no reference reaches.
///
/// `t = None | {"a": t}` met with `{"a": None | int | str | bytes | {"a":
/// None}}` asks of its key `t ∧ (None | int | str | bytes | {"a": None})`, and
/// the `None` branch of `t` meets that union, five clauses, in `None`.
#[test]
fn a_union_below_an_unfolding_is_distributed_past_the_bound() {
    let t = Schema::Ref(DefIx::new(0));
    let defs = vec![Schema::union([
        Schema::NoneType,
        closed(vec![field("a", t.clone(), true)]),
    ])];
    let wide = Schema::union([
        Schema::NoneType,
        Schema::Int,
        Schema::Str,
        Schema::Bytes,
        closed(vec![field("a", Schema::NoneType, true)]),
    ]);
    let Schema::Union(branches) = &wide else {
        unreachable!("a union of five branches")
    };
    assert!(branches.len() > super::emptiness::MAX_DISTRIBUTED_TERMS);
    let meet = Schema::Intersection(vec![t, closed(vec![field("a", wide, true)])].into());
    assert_eq!(rules_verdict(&meet, &defs).0, Verdict::Inhabited);
}

/// A meet the rules unfold reads a goal it holds open as empty, and that is what
/// decides two chains with different ends.
///
/// `t = None | {"a": t}` and `u = int | {"a": u}`: a value of both ends in a
/// value of both, and `None` and `int` share none, so they meet in nothing. The
/// meet unfolds `t`, and the link branch met with `u` asks the meet of the two
/// keys, `t ∧ u`, which is the goal being decided. Read as empty there, the
/// least fixpoint over finite values, the meet is empty. Not read so, each
/// round asks it again until the depth bound declines.
#[test]
fn two_chains_with_different_ends_meet_in_nothing() {
    let (t, u) = (Schema::Ref(DefIx::new(0)), Schema::Ref(DefIx::new(1)));
    let defs = vec![
        Schema::union([Schema::NoneType, closed(vec![field("a", t.clone(), true)])]),
        Schema::union([Schema::Int, closed(vec![field("a", u.clone(), true)])]),
    ];
    let meet = Schema::Intersection(vec![t, u].into());
    assert_eq!(rules_verdict(&meet, &defs).0, Verdict::Empty);
}

/// A meet of closed maps is inhabited where the keys they require meet in a
/// value, whatever its members read as alone.
///
/// The first map requires `a` of a union whose first branch is a bound the core
/// cannot read, and whose second, a reference to `str`, holds a string. Read
/// alone, the map stops at the first branch and is unknown. Its key met with the
/// second map's `anything` distributes over the union and finds the string. The
/// dict holding `a` with that string is in both maps: each declares `a`, and
/// neither requires another key.
#[test]
fn a_meet_of_closed_maps_is_inhabited_where_its_keys_meet() {
    let defs = vec![Schema::Str];
    let opaque = Schema::Refine {
        base: Arc::new(Schema::ANYTHING),
        constraints: vec![Constraint::Ge(OperandIx::new(0))].into(),
    };
    let first = closed(vec![field(
        "a",
        Schema::Union(vec![opaque, Schema::Ref(DefIx::new(0))].into()),
        true,
    )]);
    let second = closed(vec![field("a", Schema::ANYTHING, true)]);
    assert_ne!(
        rules_verdict(&first, &defs).0,
        Verdict::Inhabited,
        "the row stands on a member the rules leave unknown alone"
    );
    let meet = Schema::Intersection(vec![first, second].into());
    assert_eq!(rules_verdict(&meet, &defs).0, Verdict::Inhabited);
}

/// The asking by leaves reads a union past a member it cannot settle to one holding a
/// value, which a refutation of the union stands on, whichever its members' order:
/// the order is their pooled constants', not their reading's.
#[test]
fn the_asking_by_leaves_reads_a_union_past_a_member_it_cannot_settle() {
    let opaque = Schema::Refine {
        base: Arc::new(Schema::ANYTHING),
        constraints: vec![Constraint::Ge(OperandIx::new(0))].into(),
    };
    assert_ne!(
        rules_verdict(&opaque, &[]).0,
        Verdict::Inhabited,
        "the premise"
    );
    for members in [
        vec![opaque.clone(), Schema::Str],
        vec![Schema::Str, opaque.clone()],
    ] {
        let record = closed(vec![field("b", Schema::Union(members.into()), true)]);
        assert_eq!(
            record.subtype_relation_under(&Schema::Nothing, &NoLeafRelations, &[]),
            Relation::Fails,
            "{record:?}"
        );
    }
}

/// A meet the keys of its closed maps would name a value for is not named one
/// where a member is no closed map.
///
/// `{"a": int}` met with `dict[str, str]` holds nothing -- `a` would be an `int`
/// and a `str` -- and the map's clause is what says so, which the rule cannot
/// read off a name. Met with a class, the meet holds what the class's instances
/// are, which the core cannot see. Either way the dict the keys name need not be
/// in the meet, and the rule names none.
#[test]
fn an_open_map_or_a_class_beside_closed_maps_names_no_value() {
    let record = closed(vec![field("a", Schema::Int, true)]);
    let with_a_clause = Schema::Intersection(
        vec![
            record.clone(),
            Schema::mapping(MapClause {
                key: Schema::Str,
                value: Schema::Str,
            }),
        ]
        .into(),
    );
    assert_ne!(rules_verdict(&with_a_clause, &[]).0, Verdict::Inhabited);
    let wider = closed(vec![
        field("a", Schema::Int, true),
        field("b", Schema::Str, false),
    ]);
    let with_a_class =
        Schema::Intersection(vec![record, wider, Schema::Instance(ClassIx::new(0))].into());
    assert_ne!(rules_verdict(&with_a_class, &[]).0, Verdict::Inhabited);
}

/// A narrowed meet is read beside itself once more: a union narrowed to one
/// branch is that branch, and a guard narrowed to what it guards sets that
/// set's conjuncts beside the rest, so a member and the complement of a union
/// holding it can meet with no union left between them. `k`, the meet of
/// `float ∪ c` and `¬float`, met with `¬k ∪ int` and `¬k ∪ ¬(int ∪ c)` narrows
/// to `c ∩ ¬float ∩ int ∩ ¬(int ∪ c)`; met with `¬k ∪ (int ∩ c)` and
/// `¬k ∪ ¬(None ∪ int)` it sets `int` beside the complement holding it. The
/// constant is one the rules cannot read, so the meet is the narrowing's to
/// decide.
#[test]
fn a_narrowed_meet_is_read_beside_itself_once_more() {
    let constant = Schema::Literal(ConstIx::new(0));
    let k = Schema::meet([
        Schema::union([Schema::Float, constant.clone()]),
        Schema::Float.complement(),
    ]);
    let guarded = |xs: [Schema; 2]| {
        let guards = xs
            .into_iter()
            .map(|x| Schema::union([k.clone().complement(), x]));
        Schema::meet(std::iter::once(k.clone()).chain(guards))
    };
    let to_one_branch = guarded([
        Schema::Int,
        Schema::union([Schema::Int, constant.clone()]).complement(),
    ]);
    assert_eq!(rules_verdict(&to_one_branch, &[]).0, Verdict::Empty);
    let to_a_meet = guarded([
        Schema::meet([Schema::Int, constant.clone()]),
        Schema::union([Schema::NoneType, Schema::Int]).complement(),
    ]);
    assert_eq!(rules_verdict(&to_a_meet, &[]).0, Verdict::Empty);
    // A complement holding no member beside it empties nothing.
    let holding_none = guarded([
        Schema::meet([Schema::Int, constant]),
        Schema::union([Schema::NoneType, Schema::Str]).complement(),
    ]);
    assert_ne!(rules_verdict(&holding_none, &[]).0, Verdict::Empty);
}

// THEORY: a-meet-is-distributed-four-clauses-wide
/// A union in a meet is narrowed by the members beside it: `K ∩ (¬K ∪ X)` is
/// `K ∩ X`, read with no clause distributed, so three guards over one kind --
/// eight clauses distributed, past the bound -- decide as their branches do,
/// and a guarded meet as a subject is the record its guard holds. A
/// branch goes beside the member it complements and beside a meet whose
/// conjuncts its complement's are; never on a predicate's complement, which may
/// answer its two occurrences apart.
#[test]
fn a_union_in_a_meet_is_narrowed_by_the_members_beside_it() {
    let object = open(Vec::new());
    let guard = |kind: &Schema, x: Schema| Schema::union([kind.clone().complement(), x]);
    let tagged = |tag: Schema| open(vec![field("tag", tag, true)]);
    let guarded = |tags: &[Schema]| {
        Schema::meet(
            std::iter::once(object.clone())
                .chain(tags.iter().map(|tag| guard(&object, tagged(tag.clone())))),
        )
    };
    let two_tags = guarded(&[Schema::Int, Schema::Str, Schema::ANYTHING]);
    assert_eq!(rules_verdict(&two_tags, &[]).0, Verdict::Empty);
    let one_tag = guarded(&[Schema::Int, Schema::Int, Schema::ANYTHING]);
    assert_eq!(rules_verdict(&one_tag, &[]).0, Verdict::Inhabited);
    let integer = Schema::meet([Schema::Int, Schema::Bool.complement()]);
    let beside_its_conjuncts = Schema::meet([
        integer.clone(),
        guard(&integer, Schema::Str),
        guard(&integer, Schema::Bytes),
        guard(&integer, Schema::Float),
    ]);
    assert_eq!(rules_verdict(&beside_its_conjuncts, &[]).0, Verdict::Empty);
    let odd = Schema::Refine {
        base: Arc::new(Schema::Int),
        constraints: vec![Constraint::Predicate(PredIx::new(0))].into(),
    };
    let beside_a_predicate = Schema::meet([
        odd.clone(),
        guard(&odd, Schema::Str),
        guard(&odd, Schema::Bytes),
        guard(&odd, Schema::Float),
    ]);
    assert_ne!(rules_verdict(&beside_a_predicate, &[]).0, Verdict::Empty);
    // And a complement whose inner is not beside the union drops nothing, which
    // the regions do not settle for records: a record tagged by `bytes` is
    // outside the meet of `object` and a record tagged by `int`, and outside
    // the union of records tagged by `int` and by `float`, so beside either
    // guard it is a value of the meet, and it is no record tagged by `str`.
    let by_bytes = tagged(Schema::Bytes);
    let not_beside = Schema::meet([
        object.clone(),
        by_bytes.clone(),
        guard(
            &Schema::meet([object.clone(), tagged(Schema::Int)]),
            tagged(Schema::Str),
        ),
    ]);
    assert_ne!(rules_verdict(&not_beside, &[]).0, Verdict::Empty);
    let outside_a_union = Schema::meet([
        object.clone(),
        by_bytes,
        guard(
            &Schema::union([tagged(Schema::Int), tagged(Schema::Float)]),
            tagged(Schema::Str),
        ),
    ]);
    assert_ne!(rules_verdict(&outside_a_union, &[]).0, Verdict::Empty);
    // As a subject the meet is asked narrowed, the same set: a guarded record
    // is below the record its guard holds by the rules alone, and outside
    // another.
    let guarded_once = Schema::meet([object.clone(), guard(&object, tagged(Schema::Int))]);
    assert!(structural(&guarded_once, &tagged(Schema::Int)));
    assert!(!structural(&guarded_once, &tagged(Schema::Str)));
}

// THEORY: kinds-decompose-emptiness
/// A guard in a union in a meet that may hold no kind a member beside it may is
/// dropped, the meet being the same set [FCB08, (5)]. The complement of a
/// container of anything holds no value of its kind, so `list[int] & (list[bool]
/// | ~list)` is `list[int] & list[bool]`, and `{"a": int} & ({"a": bool} |
/// ~dict)` the two records. The complement of part of a kind may hold that
/// kind, and is kept, and so is a branch that is no guard, whatever its kind.
#[test]
fn a_branch_of_a_kind_no_member_holds_is_dropped_from_the_meet() {
    let budget = Budget::new(DECISION_BUDGET);
    let cx = Cx::new(&NoLeafRelations, &[], &budget);
    let list = |item: Schema| Schema::list(SeqShape::homogeneous(item));
    let outside = |inner: Schema| Schema::Complement(Arc::new(inner));
    let narrowed = |members: &[Schema]| {
        super::emptiness::narrowed_meet(members, &cx, super::emptiness::ReadFor::Relation)
    };
    let lists = [
        list(Schema::Int),
        Schema::union([list(Schema::Bool), outside(list(Schema::ANYTHING))]),
    ];
    assert_eq!(
        narrowed(&lists),
        Some(Schema::meet_within(
            vec![list(Schema::Int), list(Schema::Bool)],
            &[]
        ))
    );
    let record = |a: Schema| Schema::record(vec![field("a", a, true)], Openness::Closed);
    let every_dict = Schema::keyed_map(
        Vec::new(),
        vec![MapClause {
            key: Schema::ANYTHING,
            value: Schema::ANYTHING,
        }],
    );
    let records = [
        record(Schema::Int),
        Schema::union([record(Schema::Bool), outside(every_dict)]),
    ];
    assert_eq!(
        narrowed(&records),
        Some(Schema::meet_within(
            vec![record(Schema::Int), record(Schema::Bool)],
            &[]
        ))
    );
    let part = [
        list(Schema::Int),
        Schema::union([
            list(Schema::Bool),
            outside(list(Schema::union([Schema::Int, Schema::Str]))),
        ]),
    ];
    assert_eq!(narrowed(&part), None, "a list of strings is outside it");
    let scalar = [
        list(Schema::Int),
        Schema::union([list(Schema::Bool), Schema::NoneType]),
    ];
    assert_eq!(narrowed(&scalar), None, "`None` is no guard");
    let mixed = [
        Schema::union([Schema::Int, list(Schema::Int)]),
        Schema::union([list(Schema::Bool), outside(list(Schema::ANYTHING))]),
    ];
    assert_eq!(narrowed(&mixed), None, "an integer is outside every list");
}

// THEORY: kinds-decompose-emptiness
/// The complement of a container of anything holds no value of the container's
/// kind, every list, tuple, set, frozenset or dict being one of the container's
/// own, and may hold every value of another kind. No other schema is a guard: a
/// container, the complement of a container of part of a kind, of one with a
/// prefix, or of a map with a field or a narrower clause.
#[test]
fn a_guard_holds_no_value_of_the_container_of_anything_it_complements() {
    let any = Schema::ANYTHING;
    let every = any.kinds_possibly_held(&NoLeafRelations, &[]);
    let outside = |inner: &Schema| Schema::Complement(Arc::new(inner.clone()));
    let clause = |key: Schema, value: Schema| MapClause { key, value };
    let wholes = [
        Schema::list(SeqShape::homogeneous(any.clone())),
        Schema::tuple(SeqShape::homogeneous(any.clone())),
        Schema::set(any.clone()),
        Schema::frozen_set(any.clone()),
        Schema::keyed_map(Vec::new(), vec![clause(any.clone(), any.clone())]),
    ];
    for whole in &wholes {
        let own = whole.kinds_possibly_held(&NoLeafRelations, &[]);
        assert_eq!(
            outside(whole).kinds_a_guard_holds(),
            Some(every & !own),
            "{whole:?}"
        );
        assert_eq!(whole.kinds_a_guard_holds(), None, "a container is no guard");
    }
    let parts = [
        Schema::list(SeqShape::homogeneous(Schema::Int)),
        Schema::set(Schema::Int),
        Schema::frozen_set(Schema::Int),
        Schema::tuple(SeqShape {
            prefix: vec![Schema::Int].into(),
            tail: Some(Arc::new(any.clone())),
        }),
        Schema::keyed_map(
            vec![field("a", Schema::Int, true)],
            vec![clause(any.clone(), any.clone())],
        ),
        Schema::keyed_map(Vec::new(), vec![clause(Schema::Str, any.clone())]),
        Schema::keyed_map(Vec::new(), vec![clause(any.clone(), Schema::Int)]),
    ];
    for part in &parts {
        assert_eq!(outside(part).kinds_a_guard_holds(), None, "{part:?}");
    }
}

/// The JSON values beside the shapes a translation from JSON Schema writes over
/// an object: `dict[str, J]`, a record holding `J` in every field, and the
/// guard `~dict` beside it.
mod translated {
    use super::*;

    pub(super) struct Object {
        pub(super) json: Schema,
        pub(super) defs: Vec<Schema>,
        pub(super) guard: Schema,
    }

    impl Object {
        pub(super) fn new() -> Self {
            let json = Schema::Ref(DefIx::new(0));
            let defs = vec![Schema::union([
                Schema::NoneType,
                Schema::Bool,
                Schema::Int,
                Schema::Float,
                Schema::Str,
                Schema::list(SeqShape::homogeneous(json.clone())),
                Schema::keyed_map(
                    Vec::new(),
                    vec![MapClause {
                        key: Schema::Str,
                        value: json.clone(),
                    }],
                ),
            ])];
            let guard = Schema::keyed_map(
                Vec::new(),
                vec![MapClause {
                    key: Schema::ANYTHING,
                    value: Schema::ANYTHING,
                }],
            )
            .complement();
            Self { json, defs, guard }
        }

        /// The objects holding `keys`, each value and every other one a JSON value.
        pub(super) fn holding(&self, keys: &[&str]) -> Schema {
            Schema::keyed_map(
                keys.iter()
                    .map(|key| field(key, self.json.clone(), true))
                    .collect(),
                vec![MapClause {
                    key: Schema::Str,
                    value: self.json.clone(),
                }],
            )
        }

        /// `holding(keys)` guarded to objects, as a keyword applies to its kind.
        pub(super) fn guarded(&self, keys: &[&str]) -> Schema {
            Schema::union([self.holding(keys), self.guard.clone()])
        }

        /// The translation's `not`: the complement met with the JSON values.
        pub(super) fn not(&self, schema: Schema) -> Schema {
            Schema::meet([schema.complement(), self.json.clone()])
        }

        /// The objects carrying `k`, whatever else they carry.
        pub(super) fn carrying_k() -> Schema {
            Schema::keyed_map(
                vec![field("k", Schema::ANYTHING, true)],
                vec![MapClause {
                    key: Schema::Str,
                    value: Schema::ANYTHING,
                }],
            )
        }
    }
}

// THEORY: lattice-theory
/// A complement among a meet's members is read pushed in [FCB08, Lem. 6.2], and
/// the meet narrowed by what that leaves: a complemented union as its branches'
/// complements, and a complemented meet all of whose conjuncts but one are
/// members as that conjunct's complement. `D ∧ ¬(¬(A ∪ ~dict) ∧ J) ∧ J`, the
/// translation of `not not A` over an object `D = dict[str, J]`, is `D ∧ A ∧ J`:
/// within `J`, `¬(¬X ∧ J)` is `X`, and the guard `~dict` meets `D` in nothing.
/// The member read as written still drops the branch it complements, and stays
/// as written where what it reads as narrows nothing; a complement holding a
/// predicate is not pushed in, since a predicate obeys neither law.
#[test]
fn a_complement_among_a_meet_s_members_is_pushed_in() {
    let object = translated::Object::new();
    let budget = Budget::new(DECISION_BUDGET);
    let cx = Cx::new(&NoLeafRelations, &object.defs, &budget);
    let narrowed = |members: &[Schema]| {
        super::emptiness::narrowed_meet(members, &cx, super::emptiness::ReadFor::Relation)
    };
    let d = object.holding(&[]);
    let a = object.holding(&["k"]);
    let twice = [
        d.clone(),
        object.not(object.not(object.guarded(&["k"]))),
        object.json.clone(),
    ];
    let twice = match Schema::meet_within(twice, &object.defs) {
        Schema::Intersection(members) => members.to_vec(),
        other => panic!("{other:?} is no meet"),
    };
    let Some(Schema::Intersection(read)) = narrowed(&twice) else {
        panic!("`not not` is not narrowed");
    };
    assert!(read.contains(&a), "{read:?} holds no record requiring `k`");
    assert!(!read.iter().any(|member| matches!(member, Schema::Union(_))));
    assert_eq!(
        Schema::Intersection(twice.into()).subtype_relation_under(
            &translated::Object::carrying_k(),
            &NoLeafRelations,
            &object.defs
        ),
        Relation::Holds
    );
    // A complemented union read as written drops the union it complements, and
    // stays as written where what it reads as narrows nothing.
    let union = Schema::Union(vec![Schema::Bool, Schema::Str].into());
    let as_written = [
        Schema::Union(vec![union.clone(), Schema::Int].into()),
        union.clone().complement(),
    ];
    assert_eq!(
        narrowed(&as_written),
        Some(Schema::meet_within(
            [Schema::Int, union.complement()],
            &object.defs
        ))
    );
    let odd = Schema::Refine {
        base: Arc::new(Schema::Int),
        constraints: vec![Constraint::Predicate(PredIx::new(0))].into(),
    };
    let beside_a_predicate = [
        odd.clone(),
        Schema::meet([odd.complement(), Schema::Int]).complement(),
    ];
    assert_eq!(narrowed(&beside_a_predicate), None);
    // A complemented union is read as its branches' complements where they
    // narrow and hold no union: `not anyOf [not A, not B]` beside an object is the
    // object holding both. One that stays a union would spell the member wider,
    // so the member stays as written.
    let no_k = object.not(object.guarded(&["k"]));
    let both = |second: Schema| {
        let members = [
            d.clone(),
            Schema::union([no_k.clone(), second]).complement(),
            object.json.clone(),
        ];
        match Schema::meet_within(members, &object.defs) {
            Schema::Intersection(members) => members.to_vec(),
            other => panic!("{other:?} is no meet"),
        }
    };
    let with_j = object.holding(&["j"]);
    assert_eq!(
        narrowed(&both(with_j.clone().complement())),
        Some(Schema::meet_within(
            [d.clone(), a.clone(), with_j.clone(), object.json.clone()],
            &object.defs
        ))
    );
    let either = Schema::union([with_j, object.holding(&["z"])]);
    assert_eq!(narrowed(&both(either.complement())), None);
}

// THEORY: a-meet-is-distributed-four-clauses-wide
/// A union's branch that is a meet is read in the clause it makes with the
/// members beside it [FCB08, Def. 4.1], dropped where a conjunct shares no value
/// with them, and its own unions narrowed. `R ∧ ((¬(R ∪ ~dict) ∧ J) ∪ ((R ∪
/// ~dict) ∧ (A ∪ ~dict) ∧ J))`, the translation of `if R then A` over the
/// record `R` requiring `j`, is `R ∧ A ∧ J`; `D ∧ (((B ∪ ~dict) ∧ J) ∪ ((A ∪
/// ~dict) ∧ J))`, of `anyOf [A, B]`, is `D ∧ ((B ∧ J) ∪ (A ∧ J))`. A branch none
/// of whose conjuncts narrows is kept as written. And the complement of a
/// reference shares no value with a member its definition holds as a branch:
/// `D ∧ (A ∪ ¬J)` is `D ∧ A`.
#[test]
fn a_branch_of_a_union_is_read_in_its_clause() {
    let object = translated::Object::new();
    let budget = Budget::new(DECISION_BUDGET);
    let cx = Cx::new(&NoLeafRelations, &object.defs, &budget);
    let narrowed = |members: &[Schema]| {
        super::emptiness::narrowed_meet(members, &cx, super::emptiness::ReadFor::Relation)
    };
    let meet = |members: Vec<Schema>| Schema::meet_within(members, &object.defs);
    let json = object.json.clone();
    let dicts = object.holding(&[]);
    let with_j = object.holding(&["j"]);
    let with_k = object.holding(&["k"]);
    let with_both = object.holding(&["j", "k"]);
    let if_then = [
        with_j.clone(),
        Schema::union([
            meet(vec![object.guarded(&["j"]).complement(), json.clone()]),
            meet(vec![
                object.guarded(&["j"]),
                object.guarded(&["k"]),
                json.clone(),
            ]),
        ]),
    ];
    assert_eq!(
        narrowed(&if_then),
        Some(meet(vec![with_j.clone(), with_k.clone(), json.clone()]))
    );
    let any_of = [
        dicts.clone(),
        Schema::union([
            meet(vec![object.guarded(&["j", "k"]), json.clone()]),
            meet(vec![object.guarded(&["k"]), json.clone()]),
        ]),
    ];
    assert_eq!(
        narrowed(&any_of),
        Some(meet(vec![
            dicts.clone(),
            Schema::union([
                meet(vec![with_both, json.clone()]),
                meet(vec![with_k.clone(), json.clone()])
            ]),
        ]))
    );
    for members in [&if_then[..], &any_of[..]] {
        assert_eq!(
            Schema::Intersection(members.to_vec().into()).subtype_relation_under(
                &translated::Object::carrying_k(),
                &NoLeafRelations,
                &object.defs
            ),
            Relation::Holds,
            "{members:?}"
        );
    }
    let as_written = [
        dicts.clone(),
        Schema::union([
            meet(vec![with_k.clone(), json.clone()]),
            meet(vec![with_j.clone(), json.clone()]),
        ]),
    ];
    assert_eq!(narrowed(&as_written), None);
    let beside_its_definition = [
        dicts.clone(),
        Schema::union([with_k.clone(), json.clone().complement()]),
    ];
    assert_eq!(
        narrowed(&beside_its_definition),
        Some(meet(vec![dicts.clone(), with_k]))
    );
    let outside_its_definition = [
        Schema::keyed_map(
            Vec::new(),
            vec![MapClause {
                key: Schema::Str,
                value: Schema::Int,
            }],
        ),
        Schema::union([with_j, json.complement()]),
    ];
    assert_eq!(narrowed(&outside_its_definition), None);
}

/// A narrowed meet inside a fixpoint answers. The subject is the JSON-like
/// fixpoint met with the complement of its own lists, `μt. (int | list[t] |
/// dict[str, t]) & ~list[t]`, against `μt. int | dict[str, t]`, the same set:
/// every goal the narrowed meet asks unfolds to the meet again, and a narrowed
/// meet asked inside another's question under an allowance of its own, on a
/// trail of its own, never ended. Asked with the question's steps and trail,
/// the goal met again is an assumption and the pair is proved. The query runs
/// on a thread of its own and is given a minute, so a return of that loop
/// fails here rather than holding the suite.
#[test]
fn a_narrowed_meet_inside_a_fixpoint_answers() {
    let (sender, answers) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let json = |own: usize| {
            Schema::union([
                Schema::Int,
                Schema::list(SeqShape::homogeneous(Schema::Ref(DefIx::new(own)))),
                Schema::mapping(MapClause {
                    key: Schema::Str,
                    value: Schema::Ref(DefIx::new(own)),
                }),
            ])
        };
        let defs = [
            Schema::meet([
                json(0),
                Schema::list(SeqShape::homogeneous(Schema::Ref(DefIx::new(0)))).complement(),
            ]),
            Schema::union([
                Schema::Int,
                Schema::mapping(MapClause {
                    key: Schema::Str,
                    value: Schema::Ref(DefIx::new(1)),
                }),
            ]),
        ];
        let answer = Schema::Ref(DefIx::new(0)).subtype_relation_under(
            &Schema::Ref(DefIx::new(1)),
            &NoLeafRelations,
            &defs,
        );
        let _sent = sender.send(answer);
    });
    let answer = answers.recv_timeout(std::time::Duration::from_secs(60));
    assert_eq!(answer.ok(), Some(Relation::Holds), "no proof in a minute");
}

/// A narrowed meet's question is marked open while it is asked and closed when
/// it returns. `(C0 | int) & ~int` narrows to `C0`, whose question below `C1`
/// asks the oracle about the two classes; the oracle here records the mark each
/// time it is asked, so the question is seen open from inside it, and the mark
/// is gone once the query has answered.
#[test]
fn a_narrowed_meet_marks_its_question_while_it_is_asked() {
    struct Marks(core::cell::RefCell<Vec<u64>>);
    impl crate::descr::lower::Constants for Marks {}
    impl LeafRelations for Marks {
        fn leaf_subtype(&self, _sub: &Schema, _sup: &Schema) -> Option<bool> {
            self.0.borrow_mut().push(NARROWING.with(Cell::get));
            None
        }
    }
    let marks = Marks(core::cell::RefCell::default());
    let class = |index| Schema::Instance(ClassIx::new(index));
    let subject = Schema::meet([
        Schema::union([class(0), Schema::Int]),
        Schema::Int.complement(),
    ]);
    let _answer = subject.subtype_relation_under(&class(1), &marks, &[]);
    assert!(
        marks.0.borrow().iter().any(|mark| *mark != 0),
        "the oracle was asked from inside the narrowed question: {:?}",
        marks.0.borrow()
    );
    assert_eq!(NARROWING.with(Cell::get), 0, "the question is closed");
}

// THEORY: the-decision-is-fuel, a-memo-is-charged-as-read
/// Where the query's steps are spent, the two lattice bounds are read once more
/// under emptiness queries of their own: an empty subject is below anything,
/// and one meeting a set in nothing is below its complement. A query with
/// steps left has read them, and reads neither again.
#[test]
fn a_spent_query_reads_its_bounds_under_steps_of_its_own() {
    let empty = Schema::Intersection(vec![Schema::Int, Schema::Str].into());
    let bounds = |subject: &Schema, other: &Schema, steps: u32| {
        let budget = Budget::new(steps);
        subject.below_by_emptiness(other, &Cx::new(&NoLeafRelations, &[], &budget))
    };
    assert_eq!(bounds(&empty, &Schema::Bytes, 0), Relation::Holds);
    assert_eq!(bounds(&empty, &Schema::Bytes, 1), Relation::Unknown);
    let not_str = Schema::Str.complement();
    assert_eq!(bounds(&Schema::Int, &not_str, 0), Relation::Holds);
    assert_eq!(
        bounds(&Schema::Int, &Schema::Int.complement(), 0),
        Relation::Unknown
    );
    assert_eq!(bounds(&Schema::Int, &Schema::Bytes, 0), Relation::Unknown);
}

// THEORY: a-record-splits-across-a-union
/// A meet holding a record the key partition cannot hold is empty where the
/// set representation finds the rest empty: the meet of the rest is a
/// superset, so it proves emptiness and refutes nothing.
///
/// The record keyed by a literal is one no oracle here places in the
/// partition; beside it, the empty mapping met with the complement of the
/// empty record is empty. A meet the rest leaves inhabited is not refuted.
#[test]
fn a_record_the_partition_cannot_read_is_left_out_of_the_meet() {
    let mapping = |key: Schema, value: Schema| Schema::mapping(MapClause { key, value });
    let unread = Schema::KeyedMap {
        fields: Vec::new().into(),
        defaults: vec![MapClause {
            key: Schema::Literal(ConstIx::new(0)),
            value: Schema::Str,
        }]
        .into(),
    };
    let empty = closed(Vec::new());
    let no_entry = mapping(Schema::Str, Schema::Nothing);
    let meet = |members: Vec<Schema>| Schema::Intersection(members.into());
    let verdict = |schema: &Schema| rules_verdict(schema, &[]).0;
    assert_eq!(
        verdict(&meet(vec![
            no_entry.clone(),
            unread.clone(),
            empty.clone().complement()
        ])),
        Verdict::Empty
    );
    assert_eq!(
        verdict(&meet(vec![
            mapping(Schema::Str, Schema::Int),
            unread,
            empty.complement(),
        ])),
        Verdict::Unknown,
        "the rest holds a value, which refutes nothing"
    );
}

// THEORY: a-record-splits-across-a-union
/// A record against a record past the set representation's node bound as a
/// pair is asked a shared field at a time: a field the set representation
/// refutes refutes the record on a subject that holds a value, and a field
/// below its counterpart refutes nothing.
#[test]
fn a_record_is_refuted_a_shared_field_at_a_time_past_the_node_bound() {
    let pattern = |words: &str| Schema::Refine {
        base: Arc::new(Schema::Str),
        constraints: vec![Constraint::Regex(words.into())].into(),
    };
    let record = |first: Schema| {
        closed(
            (0..BUDGET / 2)
                .map(|at| {
                    let schema = if at == 0 {
                        first.clone()
                    } else {
                        pattern("a+")
                    };
                    field(&format!("f{at:04}"), schema, false)
                })
                .collect(),
        )
    };
    let wide = record(pattern("a*"));
    let narrow = record(pattern("a+"));
    assert_eq!(
        wide.descriptor_contained_in(&narrow, &NoLeafRelations, &[]),
        Relation::Unknown,
        "past the node bound as a pair"
    );
    assert_eq!(
        wide.subtype_relation_under(&narrow, &NoLeafRelations, &[]),
        Relation::Fails
    );
    assert_ne!(
        narrow.subtype_relation_under(&wide, &NoLeafRelations, &[]),
        Relation::Fails,
        "a field below its counterpart refutes nothing"
    );
}

// THEORY: a-meet-is-distributed-four-clauses-wide
/// A chain spelled as a recursive record, its reference inside the key's
/// union, decides as the chain spelled around the union does.
///
/// `Node = {"next": Node | None}`. The meet with `{"next": int}` asks `(Node |
/// None) ∧ int` of the key, which names no reference among its members; the
/// union holds one, and is distributed as the definition was.
#[test]
fn a_union_holding_a_reference_is_distributed_into_the_meet() {
    let node = Schema::Ref(DefIx::new(0));
    let defs = vec![closed(vec![field(
        "next",
        Schema::union([node.clone(), Schema::NoneType]),
        true,
    )])];
    let meet = |other: Schema| Schema::Intersection(vec![node.clone(), other].into());
    let next = |schema: Schema| closed(vec![field("next", schema, true)]);
    assert_eq!(
        rules_verdict(&meet(next(Schema::Int)), &defs).0,
        Verdict::Empty
    );
    assert_eq!(
        rules_verdict(&meet(next(next(Schema::NoneType))), &defs).0,
        Verdict::Inhabited
    );
    // A union that holds no reference is distributed too, where the meet's
    // normal form spans four clauses at most, and left to the rules past them:
    // two unions of two are the bound's four, and a third is past it.
    assert_eq!(super::emptiness::MAX_DISTRIBUTED_TERMS, 4);
    let either =
        |other: Schema| Schema::union([closed(vec![field("next", Schema::Int, true)]), other]);
    let plain = Schema::Intersection(vec![either(Schema::NoneType), next(Schema::Int)].into());
    assert_eq!(rules_verdict(&plain, &[]).0, Verdict::Inhabited);
    let four = Schema::Intersection(
        vec![
            either(Schema::NoneType),
            either(Schema::Bytes),
            next(Schema::Int),
        ]
        .into(),
    );
    assert_eq!(rules_verdict(&four, &[]).0, Verdict::Inhabited);
    let wide = Schema::Intersection(
        vec![
            either(Schema::NoneType),
            either(Schema::Bytes),
            either(Schema::Float),
            next(Schema::Int),
        ]
        .into(),
    );
    assert_eq!(rules_verdict(&wide, &[]).0, Verdict::Unknown);
    // And a union holding a reference is distributed whatever the normal form
    // spans: past the bound, its `None` branch meets the other two in `None`.
    let wide_with_a_reference = Schema::Intersection(
        vec![
            Schema::union([node.clone(), Schema::NoneType]),
            Schema::union([Schema::NoneType, Schema::Bytes]),
            Schema::union([Schema::NoneType, Schema::Float]),
        ]
        .into(),
    );
    assert_eq!(
        rules_verdict(&wide_with_a_reference, &defs).0,
        Verdict::Inhabited
    );
}

/// A meet reached again while it is being decided reads as empty, and the
/// decision ends.
///
/// `s = {"a": s}` and `u = {"a": u}` hold no finite value, and neither does
/// their meet: unfolding `s` meets `{"a": s}` with `u`, unfolding `u` meets two
/// records whose key asks `s ∧ u` again. The goal comes back, and a value of it
/// would need a smaller value of itself.
#[test]
fn a_meet_met_again_while_it_is_open_reads_empty() {
    let s = Schema::Ref(DefIx::new(0));
    let u = Schema::Ref(DefIx::new(1));
    let defs = vec![
        closed(vec![field("a", s.clone(), true)]),
        closed(vec![field("a", u.clone(), true)]),
    ];
    let meet = Schema::Intersection(vec![s, u].into());
    let (verdict, spent) = rules_verdict(&meet, &defs);
    assert_eq!(verdict, Verdict::Empty);
    assert!(spent < 100, "the meet spent {spent} steps");
}

/// The structural rules alone, without the descriptor that widens them.
///
/// A test about a *rule's* scope has to ask the rule: through
/// [`Schema::is_subtype_of`] a decline is invisible, because the descriptor
/// answers behind it and a relation the rule was never meant to reach is
/// decided anyway. Which is a better answer and a worse test.
fn by_the_rules(sub: &Schema, sup: &Schema) -> bool {
    let budget = Budget::new(DECISION_BUDGET);
    sub.is_subtype_rec(sup, &mut Cx::new(&NoLeafRelations, &[], &budget))
        .holds()
}

/// Emptiness by the structural rules alone, for the reason
/// [`by_the_rules`] exists.
fn empty_by_the_rules(schema: &Schema) -> bool {
    empty_by_the_rules_under(schema, &NoLeafRelations)
}

/// [`empty_by_the_rules`] with an oracle, for the arms that need one to
/// order two pooled bounds.
fn empty_by_the_rules_under(schema: &Schema, oracle: &dyn LeafRelations) -> bool {
    schema.is_empty_rec(&mut Cx::new(oracle, &[], &Budget::new(DECISION_BUDGET)))
}

/// A refinement carrying no constraint denotes exactly its base, and both
/// halves of the procedure read it that way.
///
/// Without it the universe would have two spellings that decide differently:
/// `anything` is below `Refine { base: anything }` through the refinement
/// arm, and the gradual `Any` is below `anything`, but would not be below the
/// refinement -- because only a region set says so.
#[test]
fn the_rules_read_a_refinement_with_no_constraint_as_its_base() {
    let bare = |base| Schema::Refine {
        base: Arc::new(base),
        constraints: Vec::new().into(),
    };
    assert!(by_the_rules(&Schema::ANY, &bare(Schema::ANYTHING)));
    assert!(by_the_rules(
        &Schema::Union(vec![Schema::ANY, Schema::ANYTHING].into()),
        &bare(Schema::ANYTHING),
    ));
    // And the same reading on the emptiness side, where it is the *regions*
    // that the base lends: a bare refinement over the universe covers every
    // region, so its complement covers none and the meet below is empty.
    // Without that the complement has no region set and nothing decides it.
    assert!(empty_by_the_rules(&Schema::Intersection(
        vec![
            Schema::ANYTHING,
            Schema::Complement(Arc::new(bare(Schema::ANYTHING))),
        ]
        .into()
    )));
    assert!(empty_by_the_rules(&bare(Schema::Nothing)));
    assert!(!empty_by_the_rules(&bare(Schema::Str)));
}

/// A meet of a schema and its own complement is empty, where the regions
/// cannot say so.
///
/// The emptiness fold has several ways to reach `Empty` and they are read in
/// order, so a member whose regions are opaque is what leaves the
/// complementary-pair rule as the only one that can answer. A constrained
/// refinement is such a member: its regions are unknown, because a narrowed
/// region set read back through a complement would report an inhabited
/// schema empty.
#[test]
fn the_complementary_pair_rule_answers_where_the_regions_cannot() {
    let bounded = Schema::Refine {
        base: Arc::new(Schema::Int),
        constraints: vec![Constraint::Ge(OperandIx::new(0))].into(),
    };
    assert_eq!(bounded.region_set(), Regions::Unknown, "no regions to read");
    assert!(empty_by_the_rules(&Schema::Intersection(
        vec![bounded.clone(), Schema::Complement(Arc::new(bounded)),].into()
    )));
}

/// The two complement arms of the subtyping rules, asked of the rules.
///
/// Both relations are also decided by the descriptor, which holds a
/// complement as a set again -- so through [`Schema::is_subtype_of`] either
/// arm could be deleted and every test would still pass. What the arms are
/// for is deciding them *without* building a descriptor, and that is what is
/// asserted here.
#[test]
fn the_rules_relate_a_complement_on_either_side() {
    // Contravariance: `¬A ≤ ¬B` is `B ≤ A`, read backwards. Over containers,
    // because that is where the arm earns its place -- `list[bool] ≤
    // list[int]` is decided by recursing on the element, while the meet
    // `¬list[int] ∧ list[bool]` is not decided empty, so the arm below
    // cannot answer this.
    let not = |schema| Schema::Complement(Arc::new(schema));
    let list = |element| Schema::list(SeqShape::homogeneous(element));
    assert!(by_the_rules(
        &not(list(Schema::Int)),
        &not(list(Schema::Bool))
    ));
    assert!(!by_the_rules(
        &not(list(Schema::Bool)),
        &not(list(Schema::Int))
    ));

    // A complement on the right alone: the question is whether the two share
    // a value, which is emptiness of the meet.
    assert!(by_the_rules(
        &Schema::list(SeqShape::homogeneous(Schema::Int)),
        &not(Schema::Int),
    ));
    assert!(!by_the_rules(&Schema::Bool, &not(Schema::Bool)));
}

/// Two schemas sharing no value, asked of the rules.
///
/// The cheap half reads two kind discriminants; the general half builds the
/// meet and asks whether it is empty. Both are needed, and neither is
/// visible through a relation the descriptor also answers.
#[test]
fn the_rules_decide_that_two_schemas_share_no_value() {
    // Different kinds, settled by the discriminants.
    assert!(Schema::list(SeqShape::homogeneous(Schema::Int)).disjoint(&Schema::Int));
    // One kind, settled by the meet: a complement on the right sends the
    // subtyping question here.
    assert!(by_the_rules(
        &Schema::Str,
        &Schema::Complement(Arc::new(Schema::Int)),
    ));
    assert!(!by_the_rules(
        &Schema::Union(vec![Schema::Str, Schema::Int].into()),
        &Schema::Complement(Arc::new(Schema::Int)),
    ));
}

/// Each way the emptiness fold reaches a verdict, asked of the rules.
///
/// The descriptor decides most of these too, so through
/// [`Schema::is_empty`] a deleted rule is invisible: the answer is still
/// right, and the test that was meant to hold the rule up holds nothing.
/// Asking the rules is what keeps each of them covered.
#[test]
fn the_rules_reach_each_way_a_meet_is_empty() {
    // A member that is itself empty empties the meet.
    assert!(empty_by_the_rules(&Schema::Intersection(
        vec![Schema::Nothing, Schema::Str,].into()
    )));
    // Two kinds that share no region.
    assert!(empty_by_the_rules(&Schema::Intersection(
        vec![Schema::Str, Schema::Float,].into()
    )));
    // A schema beside its own complement.
    assert!(empty_by_the_rules(&Schema::Intersection(
        vec![Schema::Str, Schema::Complement(Arc::new(Schema::Str)),].into()
    )));
    // Two bounds that no value satisfies, which needs an oracle to order
    // the two pooled operands.
    let bounded = |constraint| Schema::Refine {
        base: Arc::new(Schema::Int),
        constraints: vec![constraint].into(),
    };
    assert!(empty_by_the_rules_under(
        &Schema::Intersection(
            vec![
                bounded(Constraint::Ge(OperandIx::new(1))),
                bounded(Constraint::Le(OperandIx::new(0))),
            ]
            .into()
        ),
        &ByIndex,
    ));
    // And a meet that is inhabited is not reported empty by any of them.
    assert!(!empty_by_the_rules(&Schema::Intersection(
        vec![
            Schema::Str,
            Schema::Union(vec![Schema::Str, Schema::Int].into()),
        ]
        .into()
    )));
}

/// A sequence is empty exactly when a prefix element is, and the rule says
/// so on its own.
///
/// A tail repeats zero times, so an empty *tail* empties nothing: the
/// sequence that stops at the prefix is still a member. Both halves are
/// asserted, because a rule that only ever answers one way is a rule a
/// deletion cannot be seen through.
#[test]
fn the_rules_read_a_sequence_s_emptiness_off_its_prefix() {
    assert!(empty_by_the_rules(&Schema::list(SeqShape::fixed([
        Schema::Nothing
    ]))));
    assert!(!empty_by_the_rules(&Schema::list(SeqShape::homogeneous(
        Schema::Nothing
    ))));
    assert!(!empty_by_the_rules(&Schema::list(SeqShape::fixed([
        Schema::Str
    ]))));
}

/// The descriptor proves an emptiness no rule reaches: a container meet is
/// the meet of the element sets, and the rules never take one.
#[test]
fn the_descriptor_proves_an_emptiness_the_rules_decline() {
    let bools = Schema::list(SeqShape::homogeneous(Schema::Bool));
    let not_ints = Schema::Complement(Arc::new(Schema::list(SeqShape::homogeneous(Schema::Int))));
    let meet = Schema::Intersection(vec![bools, not_ints].into());

    assert!(
        !empty_by_the_rules(&meet),
        "no rule about shapes reaches it"
    );
    assert!(meet.is_empty(), "and the sets decide it");
}

// THEORY: a-sequence-splits-across-a-union
/// A fixed-arity sequence is a product, and a product is decided against a
/// union of products by the backtrack-free `Phi` -- so a value that lands in
/// no single branch is still decided, which is the whole reason the rule
/// exists.
#[test]
fn a_fixed_sequence_splits_across_the_branches_that_share_its_shape() {
    let tuple = |elements: [Schema; 2]| Schema::tuple(SeqShape::fixed(elements));
    let int_or_str = Schema::union([Schema::Int, Schema::Str]);

    // The split: neither branch contains the subject, and together they do.
    let subject = tuple([int_or_str.clone(), Schema::Int]);
    let split = Schema::union([
        tuple([Schema::Int, Schema::Int]),
        tuple([Schema::Str, Schema::Int]),
    ]);
    assert!(subject.is_subtype_of(&split));
    // Sound in the other direction: branches that do not cover it decide no.
    assert!(!subject.is_subtype_of(&Schema::union([
        tuple([Schema::Int, Schema::Int]),
        tuple([Schema::Bytes, Schema::Int]),
    ])));

    // A branch of another container kind shares no value with the subject, so
    // it drops out rather than being read as a component-wise cover.
    let list_branches = Schema::union([
        Schema::list(SeqShape::fixed([Schema::Int, Schema::Int])),
        Schema::list(SeqShape::fixed([Schema::Str, Schema::Int])),
    ]);
    assert!(!subject.is_subtype_of(&list_branches));
    // A branch of another arity drops out the same way.
    assert!(!subject.is_subtype_of(&Schema::union([
        Schema::tuple(SeqShape::fixed([Schema::Int])),
        Schema::tuple(SeqShape::fixed([Schema::Str])),
    ])));
    // With no branch of the subject's shape at all there is nothing to split
    // over, and the rule declines rather than deciding on an empty product.
    assert!(!subject.is_subtype_of(&Schema::union([Schema::Int, Schema::Str])));

    // The subject must be a product. A repeated tail admits every length, so
    // there is no tuple of components to split.
    let variadic = Schema::tuple(SeqShape::homogeneous(int_or_str.clone()));
    assert!(!variadic.is_subtype_of(&Schema::union([
        Schema::tuple(SeqShape::homogeneous(Schema::Int)),
        Schema::tuple(SeqShape::homogeneous(Schema::Str)),
    ])));
    // Nor is a branch with a tail a product, so it drops out of the branches of this
    // rule, and is the pair it holds at the subject's one length.
    let with_a_tail = Schema::union([
        Schema::tuple(SeqShape::prefix_tail([Schema::Int], Schema::Int)),
        tuple([Schema::Str, Schema::Int]),
    ]);
    let budget = Budget::new(DECISION_BUDGET);
    let cx = &mut Cx::new(&NoLeafRelations, &[], &budget);
    let Schema::Union(branches) = &with_a_tail else {
        unreachable!("two branches");
    };
    assert_eq!(subject.splits_across_union(branches, cx), Relation::Unknown);
    assert!(by_the_rules(&subject, &with_a_tail));

    // The empty prefix is the nullary product, and it is covered by itself.
    let nullary = Schema::tuple(SeqShape::fixed([]));
    assert!(nullary.is_subtype_of(&Schema::union([nullary.clone(), Schema::Int])));
}

/// An oracle that kinds a pooled constant by its index and settles a pair of
/// them, standing in for the bindings' reading of two Python objects.
///
/// Index 0 is an `int`, 1 a `str`, 2 a second `int`. Two constants are
/// disjoint when their kinds differ or their indices do -- the same rule the
/// bindings apply to a builtin scalar, whose equality is Python's own.
///
/// It reads classes on the same terms the bindings do: class 0 is laid out as
/// a `list` and holds list values and nothing else, class 1 lays down no
/// layout and is declined -- a subclass of it may derive from a builtin, so
/// its instances are not confined to any kind.
struct Kinded;
impl Constants for Kinded {}

impl LeafRelations for Kinded {
    fn leaf_subtype(&self, _: &Schema, _: &Schema) -> Option<bool> {
        None
    }
    fn literal_kind(&self, constant: ConstIx) -> Option<Kind> {
        match constant.get() {
            0 | 2 => Some(Kind::Int),
            1 => Some(Kind::Str),
            _ => None,
        }
    }
    fn class_admits_kind(&self, class: ClassIx, kind: Kind) -> Option<bool> {
        match class.get() {
            0 => Some(kind == Kind::List),
            _ => None,
        }
    }
    fn literals_disjoint(&self, left: ConstIx, right: ConstIx) -> Option<bool> {
        Some(left != right)
    }
}

/// A class the oracle reads as a set has a value, and a refutation about one
/// is therefore believed.
///
/// The open world the set representation works in says so already: it lowers
/// such a class to an atom holding an object, and every refutation this
/// library makes about a class rests on that -- `A` below `B`, for two classes
/// neither deriving from the other, is reported `not_subset` because the
/// difference is read as holding a value. Declining to say it and deferring to
/// the sets would cost three orders of magnitude for an answer the library has
/// already committed to.
///
/// A class no value can instantiate is where the assumption is wrong, and it
/// is as wrong in the sets: the reading changes only which decider says it.
#[test]
fn a_class_the_oracle_reads_as_a_set_has_a_value() {
    /// An oracle that reads class zero and declines class one, which is what
    /// the bindings do for a class whose metaclass answers `isinstance` with
    /// code of its own.
    struct Pure;
    impl Constants for Pure {}
    impl LeafRelations for Pure {
        fn leaf_subtype(&self, sub: &Schema, sup: &Schema) -> Option<bool> {
            match (sub, sup) {
                (Schema::Instance(a), Schema::Instance(b)) => Some(a == b),
                _ => None,
            }
        }
        fn atom_denotes_a_set(&self, atom: &Schema) -> Option<bool> {
            match atom {
                Schema::Instance(index) => Some(index.get() == 0),
                _ => None,
            }
        }
    }
    let read = Schema::Instance(ClassIx::new(0));
    let hooked = Schema::Instance(ClassIx::new(1));

    assert_eq!(read.verdict_under(&Pure), Verdict::Inhabited);
    assert_eq!(hooked.verdict_under(&Pure), Verdict::Unknown);
    // Without an oracle the core reads no class at all.
    assert_eq!(read.verdict(), Verdict::Unknown);

    // What the reading buys: the oracle refutes the pair, and the refutation is
    // believed rather than handed to the set representation.
    let relation = |sub: &Schema, sup: &Schema, oracle: &dyn LeafRelations| {
        let budget = Budget::new(DECISION_BUDGET);
        sub.subtype_relation(sup, oracle, &[], &budget)
    };
    assert_eq!(relation(&read, &hooked, &Pure), Relation::Fails);
    assert_eq!(relation(&read, &read, &Pure), Relation::Holds);
    // The class the oracle declines to read keeps the answer it had: its
    // refutation stands on a value nothing has shown it to have.
    assert_eq!(relation(&hooked, &read, &Pure), Relation::Unknown);
}

/// What a class contributes to disjointness, and what it may not.
///
/// A class is the atom the core cannot read, so the oracle answers for it: a
/// class laid out as a builtin holds values of that kind and of no other, and
/// a subclass inherits the layout rather than laying down a second. A class
/// laying down none is a different matter -- a subclass of it may derive from
/// a builtin as well -- and the oracle declines, which must leave the pair
/// undecided rather than refuted.
#[test]
fn a_class_is_disjoint_by_the_layout_its_oracle_reads() {
    let laid_out = Schema::Instance(ClassIx::new(0));
    let no_layout = Schema::Instance(ClassIx::new(1));
    let list_of_int = Schema::list(SeqShape::homogeneous(Schema::Int));

    // Laid out as a list: every other kind is disjoint from it, and its own
    // kind is not.
    for other in [
        Schema::Int,
        Schema::Str,
        Schema::set(Schema::Int),
        Schema::tuple(SeqShape::fixed([Schema::Int])),
        Schema::mapping(MapClause {
            key: Schema::Str,
            value: Schema::Int,
        }),
    ] {
        assert!(
            laid_out.disjoint_with(&other, &Kinded),
            "{other:?} shares no value with a class laid out as a list"
        );
        assert!(other.disjoint_with(&laid_out, &Kinded), "{other:?}");
    }
    assert!(!laid_out.disjoint_with(&list_of_int, &Kinded));
    assert!(!list_of_int.disjoint_with(&laid_out, &Kinded));

    // Laying down no layout: the oracle declines and the pair stays undecided
    // in both directions. A class whose instances a subclass may give a builtin
    // layout confines nothing.
    assert!(!no_layout.disjoint_with(&list_of_int, &Kinded));
    assert!(!list_of_int.disjoint_with(&no_layout, &Kinded));
    assert!(!no_layout.disjoint_with(&Schema::Int, &Kinded));

    // And with no oracle at all, a class says nothing either way.
    assert!(!laid_out.disjoint_with(&Schema::Int, &NoLeafRelations));

    // The relation the reading decides: a container below a class of another
    // layout is refuted, and the subject has values to refute with.
    let relation = |sub: &Schema, sup: &Schema| {
        let budget = Budget::new(DECISION_BUDGET);
        sub.subtype_relation(sup, &Kinded, &[], &budget)
    };
    assert_eq!(relation(&list_of_int, &laid_out), Relation::Unknown);
    assert_eq!(
        relation(&Schema::set(Schema::Int), &laid_out),
        Relation::Fails
    );
    assert_eq!(
        relation(&Schema::set(Schema::Int), &no_layout),
        Relation::Unknown
    );
}

/// What a literal contributes to disjointness, and where each answer comes
/// from. Three rules meet at a literal and they are asked in this order: two
/// literals go to the constants, a literal against anything else goes to the
/// kind, and an unkinded constant declines.
#[test]
fn a_literal_is_disjoint_by_its_constants_then_by_its_kind() {
    let lit = |i: usize| Schema::Literal(ConstIx::new(i));

    // Two literals: the constants settle it, and the kind rule never runs --
    // which matters because the kind rule exempts bool/int and would answer
    // differently for two int constants.
    assert!(lit(0).disjoint_with(&lit(1), &Kinded));
    assert!(lit(0).disjoint_with(&lit(2), &Kinded));
    assert!(!lit(0).disjoint_with(&lit(0), &Kinded));
    // An oracle that declines leaves the pair conservative rather than
    // falling through to a rule that would answer for it.
    assert!(!lit(0).disjoint_with(&lit(1), &NoLeafRelations));

    // A literal against a kind: the constant's kind places it in the
    // partition. Without it the literal is opaque and nothing is decided.
    assert!(lit(0).disjoint_with(&Schema::Str, &Kinded));
    assert!(!lit(0).disjoint_with(&Schema::Int, &Kinded));
    assert!(!lit(0).disjoint_with(&Schema::Str, &NoLeafRelations));
    // Read the other way round too: the arms are ordered, and only one of
    // them puts the literal on the left.
    assert!(Schema::Str.disjoint_with(&lit(0), &Kinded));

    // A union is disjoint from a schema when every member is, which is how a
    // `Literal[...]` -- built as a union of its constants -- is reached at
    // all. One overlapping member is enough to decline.
    let table = Schema::union([lit(0), lit(2)]);
    assert!(table.disjoint_with(&Schema::Str, &Kinded));
    assert!(!table.disjoint_with(&Schema::Int, &Kinded));
    assert!(Schema::Str.disjoint_with(&table, &Kinded));
    assert!(!Schema::Int.disjoint_with(&table, &Kinded));
    // An empty union denotes nothing, so it is disjoint from everything --
    // by the bottom rule above these arms, not by "every member is".
    assert!(Schema::union(Vec::new()).disjoint_with(&Schema::Int, &Kinded));
}

proptest! {
    // THEORY: a-constant-is-the-values-equal-to-it
    /// A finite set of constants holds no kind of infinitely many values whole,
    /// and its complement holds a value, whatever its constants are: asked with
    /// no oracle, which reads none of them.
    ///
    /// `None` and `bool` are the kinds a set of constants may hold whole, and
    /// against one the constants are the question, so nothing is refuted
    /// without them.
    #[test]
    fn a_finite_set_of_constants_misses_a_value_of_every_boundless_kind(
        constants in proptest::collection::btree_set(0usize..16, 1..5),
    ) {
        let table = Schema::union(constants.iter().map(|&at| Schema::Literal(ConstIx::new(at))));
        let below = |subject: &Schema| {
            subject.subtype_relation(&table, &NoLeafRelations, &[], &Budget::new(DECISION_BUDGET))
        };
        prop_assert_eq!(
            Schema::Complement(Arc::new(table.clone())).verdict_under(&NoLeafRelations),
            Verdict::Inhabited
        );
        for boundless in [Schema::Int, Schema::Float, Schema::Str, Schema::Bytes, Schema::ANYTHING] {
            prop_assert_eq!(below(&boundless), Relation::Fails, "{:?}", boundless);
        }
        for finite in [Schema::NoneType, Schema::Bool] {
            prop_assert_ne!(below(&finite), Relation::Fails, "{:?}", finite);
        }
    }
}

/// An oracle that answers the *set* question, recording what it was handed.
///
/// `literal_sets_disjoint` is the whole-question form of `literals_disjoint`:
/// an implementor that holds its constants settles two unions in one pass,
/// where the member walk asks it once per pair. Which sets it is handed is
/// therefore part of the contract and not an implementation detail, so this
/// records them for a test to read back.
#[derive(Default)]
struct Sets {
    asked: core::cell::RefCell<Vec<(Vec<usize>, Vec<usize>)>>,
}
impl Constants for Sets {}

impl LeafRelations for Sets {
    fn leaf_subtype(&self, _: &Schema, _: &Schema) -> Option<bool> {
        None
    }
    fn literals_disjoint(&self, left: ConstIx, right: ConstIx) -> Option<bool> {
        Some(left != right)
    }
    fn literal_sets_disjoint(&self, left: &[ConstIx], right: &[ConstIx]) -> Option<bool> {
        let indices = |set: &[ConstIx]| {
            set.iter()
                .map(|constant| constant.get())
                .collect::<Vec<_>>()
        };
        self.asked
            .borrow_mut()
            .push((indices(left), indices(right)));
        Some(left.iter().all(|constant| !right.contains(constant)))
    }
}

/// Two sets of literals are one question, and both sets reach the oracle whole.
///
/// The member walk asks once per pair, which is quadratic across the binding
/// boundary: two twenty-thousand-member unions would be four hundred million
/// calls. So where both sides are nothing but literals the constants are
/// gathered and handed over together. Both halves of that are asserted, because
/// the verdict alone cannot tell the two readings apart -- they agree, which is
/// the point -- and what the optimization *is* is which question gets asked.
#[test]
fn two_sets_of_literals_are_asked_as_sets() {
    let lit = |i: usize| Schema::Literal(ConstIx::new(i));
    let oracle = Sets::default();

    // A bare literal is a one-constant set, and the verdict is the oracle's.
    assert!(lit(0).disjoint_with(&lit(1), &oracle));
    assert!(!lit(0).disjoint_with(&lit(0), &oracle));
    assert_eq!(
        oracle.asked.take(),
        vec![(vec![0], vec![1]), (vec![0], vec![0])]
    );

    // A union of literals is its members' constants, on either side of the
    // question. `Schema::union` orders its members, so these read in order.
    let table = Schema::union([lit(0), lit(2)]);
    assert!(table.disjoint_with(&Schema::union([lit(1), lit(3)]), &oracle));
    assert!(!table.disjoint_with(&lit(2), &oracle));
    assert_eq!(
        oracle.asked.take(),
        vec![(vec![0, 2], vec![1, 3]), (vec![0, 2], vec![2])]
    );

    // A union carrying a member that is not a literal has no set of constants
    // standing for it, so the question is not asked and the walk stands.
    assert!(!Schema::union([lit(0), Schema::Str]).disjoint_with(&lit(1), &oracle));
    // Nor is it asked of a union with no members. That schema denotes nothing
    // and is disjoint from everything, which the arm below these settles; an
    // empty set of constants would be a different question, and one this oracle
    // would answer `true` for whatever stood against it.
    assert!(!Schema::Union(Vec::new().into()).disjoint_with(&lit(0), &oracle));
    assert_eq!(oracle.asked.take(), Vec::new());
}

/// A table of constants below the complement of another is one question, the
/// two tables' disjointness, asked with both tables whole: a shared constant is
/// a value of the subject outside the supertype, and none shared places it.
/// Distributed, the subject asks it once a constant against the whole other
/// table, which is quadratic across the boundary.
#[test]
fn a_table_below_a_complemented_table_is_one_question() {
    let lit = |i: usize| Schema::Literal(ConstIx::new(i));
    let oracle = Sets::default();
    let relation = |sub: &Schema, sup: &Schema| {
        sub.subtype_relation(sup, &oracle, &[], &Budget::new(DECISION_BUDGET))
    };
    let table = Schema::union([lit(0), lit(2)]);

    let apart = Schema::union([lit(1), lit(3)]).complement();
    assert_eq!(relation(&table, &apart), Relation::Holds);
    assert_eq!(oracle.asked.take(), vec![(vec![0, 2], vec![1, 3])]);
    let sharing = Schema::union([lit(2), lit(3)]).complement();
    assert_eq!(relation(&table, &sharing), Relation::Fails);
    assert_eq!(oracle.asked.take(), vec![(vec![0, 2], vec![2, 3])]);
}

/// An oracle treating each pool index as its own value, so comparing indices
/// orders the bound values they stand for.
struct ByIndex;
impl Constants for ByIndex {}

impl LeafRelations for ByIndex {
    fn leaf_subtype(&self, _: &Schema, _: &Schema) -> Option<bool> {
        None
    }
    fn compare(&self, a: OperandIx, b: OperandIx) -> Option<core::cmp::Ordering> {
        Some(a.get().cmp(&b.get()))
    }
    /// The index stands for the value, so one divides another when its number
    /// does -- and index zero divides nothing, which is the pair the real
    /// oracle refuses at the build rather than answering.
    fn divides(&self, step: OperandIx, multiple: OperandIx) -> Option<bool> {
        let (step, multiple) = (step.get(), multiple.get());
        (step != 0).then(|| multiple.is_multiple_of(step))
    }
    /// Every index is an `int`, which is the kind two steps have to share.
    fn operand_kind(&self, _operand: OperandIx) -> Option<Kind> {
        Some(Kind::Int)
    }
}

/// Two steps that divide carry that to the values only where `%` reads the
/// value and both steps as one kind of number.
///
/// Each row is a base and two steps, and the pairs that decline are the ones a
/// value refutes: `2**53 + 1` is a multiple of `4.0` and not of `2`, `2.0**53`
/// is a multiple of `2**53 + 1` and not of `3`, and `Decimal("2E+28")` is a
/// multiple of `4` and raises against `2`.
// THEORY: the-carriers-are-i64-and-f64
#[test]
fn steps_entail_only_where_the_remainder_reads_them_alike() {
    const INT_2: usize = 0;
    const INT_4: usize = 1;
    const FLOAT_2: usize = 2;
    const FLOAT_4: usize = 3;
    const WIDE: usize = 4;
    const WIDER: usize = 5;
    const TRUE: usize = 6;
    const DECIMAL_2: usize = 7;
    const DECIMAL_4: usize = 8;
    const PAST_THE_WORD: usize = 9;
    // The steps by index: the kind, what the pool carries, and the number
    // `divides` reads.
    const STEPS: [(Option<Kind>, Option<Operand>, u128); 10] = [
        (Some(Kind::Int), Some(Operand::Integer(2)), 2),
        (Some(Kind::Int), Some(Operand::Integer(4)), 4),
        (Some(Kind::Float), Some(Operand::Float(2.0)), 2),
        (Some(Kind::Float), Some(Operand::Float(4.0)), 4),
        (Some(Kind::Int), Some(Operand::Integer(1 << 60)), 1 << 60),
        (Some(Kind::Int), Some(Operand::Integer(1 << 61)), 1 << 61),
        (Some(Kind::Bool), Some(Operand::Boolean(true)), 1),
        // A `Decimal`, which the pool declines to kind.
        (None, None, 2),
        (None, None, 4),
        // An `int` past the machine word, which the pool kinds and cannot carry.
        (Some(Kind::Int), None, 1 << 70),
    ];
    struct Steps;
    impl Constants for Steps {
        fn operand(&self, index: OperandIx) -> Option<Operand> {
            STEPS.get(index.get())?.1.clone()
        }
    }
    impl LeafRelations for Steps {
        fn leaf_subtype(&self, _: &Schema, _: &Schema) -> Option<bool> {
            None
        }
        fn operand_kind(&self, index: OperandIx) -> Option<Kind> {
            STEPS.get(index.get())?.0
        }
        fn divides(&self, step: OperandIx, multiple: OperandIx) -> Option<bool> {
            let step = STEPS.get(step.get())?.2;
            Some(STEPS.get(multiple.get())?.2.is_multiple_of(step))
        }
    }
    let entailed = |base: &Schema, step: usize, multiple: usize| {
        constraint_entailed(
            &Constraint::MultipleOf(OperandIx::new(step)),
            base,
            &[Constraint::MultipleOf(OperandIx::new(multiple))],
            &Steps,
        )
    };
    let (int, float) = (Schema::Int, Schema::Float);

    // Over the integers: two integers of any size, or two floats.
    assert!(entailed(&int, INT_2, INT_4));
    assert!(entailed(&int, FLOAT_2, FLOAT_4));
    assert!(entailed(&int, WIDE, WIDER));
    assert!(entailed(&int, WIDE, PAST_THE_WORD));
    assert!(entailed(&Schema::Bool, TRUE, INT_2));
    assert!(!entailed(&int, INT_2, FLOAT_4));
    assert!(!entailed(&int, FLOAT_2, INT_4));

    // Over the floats: any two steps a float holds exactly.
    assert!(entailed(&float, INT_2, INT_4));
    assert!(entailed(&float, FLOAT_2, FLOAT_4));
    assert!(entailed(&float, INT_2, FLOAT_4));
    assert!(entailed(&float, FLOAT_2, INT_4));
    // `True` is the integer 1 and a float holds it exactly, which a `bool`
    // read as an integer past `2**53` would not be.
    assert!(entailed(&float, TRUE, FLOAT_2));
    assert!(!entailed(&float, WIDE, WIDER));
    assert!(!entailed(&float, FLOAT_2, PAST_THE_WORD));

    // Over both, what each of the two allows.
    let both = Schema::union([Schema::Int, Schema::Float]);
    assert!(entailed(&both, INT_2, INT_4));
    assert!(entailed(&both, FLOAT_2, FLOAT_4));
    assert!(!entailed(&both, INT_2, FLOAT_4));
    assert!(!entailed(&both, WIDE, WIDER));

    // A step the pool declines to kind, and a base holding other values.
    assert!(!entailed(&int, DECIMAL_2, DECIMAL_4));
    let class = Schema::Instance(ClassIx::new(0));
    assert!(!entailed(&class, INT_2, INT_4));
    assert!(!entailed(
        &Schema::union([Schema::Int, class]),
        INT_2,
        INT_4
    ));
    assert!(!entailed(&Schema::Str, INT_2, INT_4));
}

/// Every set is below the complement of an empty set.
///
/// The fuzz target's case: a subject nothing can read -- it holds an
/// unresolved back edge -- against the complement of a three-element list
/// refinement bounded to five elements or more, which is empty. The rules ask
/// the universe bound of any pair they decline, and read the refinement as
/// inhabited because its length rule compared `MinLen` with `MaxLen` alone and
/// not with the three lengths the list's shape fixes. The set representation
/// read it empty, and declined on the subject first.
#[test]
fn every_set_is_below_the_complement_of_an_empty_set() {
    let refine = |base: Schema, constraints: Vec<Constraint>| Schema::Refine {
        base: Arc::new(base),
        constraints: constraints.into(),
    };
    let subject = refine(
        refine(
            refine(Schema::SelfRef(2).complement(), Vec::new()),
            vec![Constraint::MinLen(5)],
        ),
        vec![Constraint::MinLen(2)],
    );
    let three = Schema::list(SeqShape::fixed([Schema::Bool, Schema::Bool, Schema::Bool]));
    let empty = refine(three, vec![Constraint::MinLen(5)]);
    assert!(empty.is_empty());
    let universe = Schema::Complement(Arc::new(empty));
    assert!(subject.is_subtype_of(&universe));
}

/// A sequence is never shorter than its fixed positions, and never longer where
/// its tail admits nothing, so a length bound past either end empties it.
#[test]
fn a_length_bound_past_a_shapes_own_lengths_is_empty() {
    let refine = |base: Schema, constraint: Constraint| Schema::Refine {
        base: Arc::new(base),
        constraints: vec![constraint].into(),
    };
    let pair = || [Schema::Int, Schema::Str];
    let exact = Schema::list(SeqShape::fixed(pair()));
    let at_least = Schema::tuple(SeqShape::prefix_tail(pair(), Schema::Int));
    let closed_tail = Schema::list(SeqShape::prefix_tail(pair(), Schema::Nothing));
    for (schema, empty) in [
        (refine(exact.clone(), Constraint::MinLen(3)), true),
        (refine(exact.clone(), Constraint::MaxLen(1)), true),
        (refine(closed_tail, Constraint::MinLen(3)), true),
        (refine(at_least.clone(), Constraint::MaxLen(1)), true),
        // The ends themselves, and a tail that reaches past the prefix.
        (refine(exact.clone(), Constraint::MinLen(2)), false),
        (refine(exact, Constraint::MaxLen(2)), false),
        (refine(at_least, Constraint::MinLen(9)), false),
    ] {
        assert_eq!(schema.verdict() == Verdict::Empty, empty, "{schema:?}");
    }
}

/// A constraint of another kind entails nothing, in every family.
///
/// Each arm of the entailment reads the subtype's set for a constraint of the
/// *same* family, and the arm that says "anything else, no" is the one a sweep
/// finds hardest to reach: every family's fallback is the same two words, and
/// every test about entailment gives it a constraint it can use.
///
/// The families are asked with a length bound, which no bound and no divisor
/// compares to, and with a pattern, which nothing compares to at all.
#[test]
fn a_constraint_of_another_family_entails_nothing() {
    let o = &ByIndex;
    let foreign = [
        Constraint::MinLen(3),
        Constraint::Regex("a+".into()),
        Constraint::Predicate(PredIx::new(1)),
    ];
    for wide in [
        Constraint::Ge(OperandIx::new(1)),
        Constraint::Gt(OperandIx::new(1)),
        Constraint::Le(OperandIx::new(9)),
        Constraint::Lt(OperandIx::new(9)),
        Constraint::MultipleOf(OperandIx::new(2)),
    ] {
        assert!(
            !constraint_entailed(&wide, &Schema::Int, &foreign, o),
            "{wide:?} read a constraint of another family as entailing it"
        );
    }
    // And a divisor entails one it divides, which is the arm the fallback sits
    // beside: a rule that answered `false` throughout would pass the rows above
    // and this is what tells the two apart.
    assert!(constraint_entailed(
        &Constraint::MultipleOf(OperandIx::new(2)),
        &Schema::Int,
        &[Constraint::MultipleOf(OperandIx::new(4))],
        o
    ));
    assert!(!constraint_entailed(
        &Constraint::MultipleOf(OperandIx::new(4)),
        &Schema::Int,
        &[Constraint::MultipleOf(OperandIx::new(2))],
        o
    ));
}

#[test]
fn constraint_entailment_covers_every_ordering_arm() {
    let o = &ByIndex;
    // Ge(w): a tighter-or-equal lower bound, from Ge or Gt, entails a looser one.
    assert!(constraint_entailed(
        &Constraint::Ge(OperandIx::new(3)),
        &Schema::Int,
        &[Constraint::Ge(OperandIx::new(5))],
        o
    ));
    assert!(constraint_entailed(
        &Constraint::Ge(OperandIx::new(3)),
        &Schema::Int,
        &[Constraint::Gt(OperandIx::new(5))],
        o
    ));
    assert!(!constraint_entailed(
        &Constraint::Ge(OperandIx::new(5)),
        &Schema::Int,
        &[Constraint::Ge(OperandIx::new(3))],
        o
    ));
    // Gt(w): Gt(n) with n >= w, or Ge(n) with n > w.
    assert!(constraint_entailed(
        &Constraint::Gt(OperandIx::new(3)),
        &Schema::Int,
        &[Constraint::Gt(OperandIx::new(3))],
        o
    ));
    assert!(constraint_entailed(
        &Constraint::Gt(OperandIx::new(3)),
        &Schema::Int,
        &[Constraint::Ge(OperandIx::new(5))],
        o
    ));
    assert!(!constraint_entailed(
        &Constraint::Gt(OperandIx::new(5)),
        &Schema::Int,
        &[Constraint::Ge(OperandIx::new(5))],
        o
    ));
    // Le(w): Le(n) or Lt(n) with n <= w.
    assert!(constraint_entailed(
        &Constraint::Le(OperandIx::new(5)),
        &Schema::Int,
        &[Constraint::Le(OperandIx::new(3))],
        o
    ));
    assert!(constraint_entailed(
        &Constraint::Le(OperandIx::new(5)),
        &Schema::Int,
        &[Constraint::Lt(OperandIx::new(3))],
        o
    ));
    assert!(!constraint_entailed(
        &Constraint::Le(OperandIx::new(3)),
        &Schema::Int,
        &[Constraint::Le(OperandIx::new(5))],
        o
    ));
    // Lt(w): Lt(n) with n <= w, or Le(n) with n < w.
    assert!(constraint_entailed(
        &Constraint::Lt(OperandIx::new(5)),
        &Schema::Int,
        &[Constraint::Lt(OperandIx::new(5))],
        o
    ));
    assert!(constraint_entailed(
        &Constraint::Lt(OperandIx::new(5)),
        &Schema::Int,
        &[Constraint::Le(OperandIx::new(3))],
        o
    ));
    assert!(!constraint_entailed(
        &Constraint::Lt(OperandIx::new(5)),
        &Schema::Int,
        &[Constraint::Le(OperandIx::new(5))],
        o
    ));
}

/// The arms that are not an order between two pooled values: a length bound
/// counts, and a step divides.
#[test]
fn constraint_entailment_covers_the_counting_arms() {
    let o = &ByIndex;
    // Length bounds compare by their raw counts, no oracle needed.
    assert!(constraint_entailed(
        &Constraint::MinLen(3),
        &Schema::Int,
        &[Constraint::MinLen(5)],
        o
    ));
    assert!(!constraint_entailed(
        &Constraint::MinLen(5),
        &Schema::Int,
        &[Constraint::MinLen(3)],
        o
    ));
    assert!(constraint_entailed(
        &Constraint::MaxLen(5),
        &Schema::Int,
        &[Constraint::MaxLen(3)],
        o
    ));
    assert!(!constraint_entailed(
        &Constraint::MaxLen(3),
        &Schema::Int,
        &[Constraint::MaxLen(5)],
        o
    ));
    // A multiple-of or predicate bound has no order entailment.
    assert!(!constraint_entailed(
        &Constraint::MultipleOf(OperandIx::new(0)),
        &Schema::Int,
        &[Constraint::MultipleOf(OperandIx::new(0))],
        o
    ));
}

/// An oracle that orders pool indices as the values they stand for and reports
/// integer adjacency by the same arithmetic the binding uses, so the
/// discreteness rule can be driven without an interpreter.
struct Adjacent;
impl Constants for Adjacent {}

impl LeafRelations for Adjacent {
    fn leaf_subtype(&self, _: &Schema, _: &Schema) -> Option<bool> {
        None
    }
    fn compare(&self, a: OperandIx, b: OperandIx) -> Option<core::cmp::Ordering> {
        Some(a.get().cmp(&b.get()))
    }
    fn no_int_between(
        &self,
        lo: OperandIx,
        lo_strict: bool,
        hi: OperandIx,
        hi_strict: bool,
    ) -> Option<bool> {
        let least = lo.get() + usize::from(lo_strict);
        let greatest = hi.get().checked_sub(usize::from(hi_strict))?;
        Some(least > greatest)
    }
}

/// One set spelled two ways gets one verdict. The bounds of a refinement and
/// the bounds gathered across an intersection are the same conjunction, so a
/// rule that fires for one fires for the other: an intersection is a subset of
/// every member, and a member bounded to the integers bounds the meet.
#[test]
fn both_meets_ask_the_same_question_of_their_base() {
    let refine = |constraints| Schema::Refine {
        base: Arc::new(Schema::Int),
        constraints,
    };
    let (gt0, lt1) = (
        Constraint::Gt(OperandIx::new(0)),
        Constraint::Lt(OperandIx::new(1)),
    );
    let on_one = refine(vec![gt0.clone(), lt1.clone()].into());
    let across = Schema::meet([refine(vec![gt0].into()), refine(vec![lt1].into())]);
    assert!(on_one.is_empty_with(&Adjacent, &[]));
    assert_eq!(
        on_one.is_empty_with(&Adjacent, &[]),
        across.is_empty_with(&Adjacent, &[])
    );
}

/// A dataclass schema is the meet of an `isinstance` atom and an attribute
/// record, and each half is reachable through the meet: it is below its own
/// class by the conjunct rule, and below a wider record by record inclusion.
/// One node holding both halves could do neither -- the pair only ever
/// related to another pair.
#[test]
fn each_half_of_an_attribute_schema_is_reachable_through_the_meet() {
    let record = |schema| Schema::AttrRecord {
        fields: vec![attribute("a", schema)].into(),
    };
    let object = Schema::meet([Schema::Instance(ClassIx::new(0)), record(Schema::Bool)]);
    assert!(object.is_subtype_of(&Schema::Instance(ClassIx::new(0))));
    // A different class is a nominal question, and the core's default oracle
    // decides nothing, so it stays conservative.
    assert!(!object.is_subtype_of(&Schema::Instance(ClassIx::new(1))));
    // The record half relates on its own, in both directions: `bool` is below
    // `int`, so the narrower attribute is the subtype.
    assert!(object.is_subtype_of(&record(Schema::Int)));
    assert!(!record(Schema::Int).is_subtype_of(&record(Schema::Bool)));
}

/// A set or frozenset holds the empty collection whatever its element admits,
/// so it is proven inhabited rather than left unknown -- the answer a schema the
/// rules cannot read gets, and the one that would leave a record requiring such
/// a field unknown too.
#[test]
fn a_collection_is_inhabited_by_its_empty_value() {
    let opaque = Schema::Instance(ClassIx::new(0));
    for coll in [
        Schema::set(Schema::Nothing),
        Schema::frozen_set(opaque.clone()),
    ] {
        assert_eq!(coll.verdict(), Verdict::Inhabited, "{coll:?}");
    }
    let record = Schema::AttrRecord {
        fields: vec![attribute("a", Schema::set(opaque))].into(),
    };
    assert_eq!(record.verdict(), Verdict::Inhabited);
}

/// An attribute record carries no class, so its fields decide inhabitation
/// as well as emptiness: an object carrying one witness per attribute is a
/// value of it. The class half is the opaque one, and it is a separate
/// conjunct that only the meet is unknown about.
#[test]
fn an_attribute_record_is_inhabited_by_its_fields() {
    let record = |schema| Schema::AttrRecord {
        fields: vec![attribute("a", schema)].into(),
    };
    assert_eq!(record(Schema::Int).verdict(), Verdict::Inhabited);
    assert_eq!(record(Schema::Nothing).verdict(), Verdict::Empty);
    // Meeting it with a class is unknown in the other direction only: the
    // class may have no instances, and that is what the core cannot read.
    let object = Schema::meet([Schema::Instance(ClassIx::new(0)), record(Schema::Int)]);
    assert_eq!(object.verdict(), Verdict::Unknown);
    assert_eq!(
        Schema::meet([Schema::Instance(ClassIx::new(0)), record(Schema::Nothing)]).verdict(),
        Verdict::Empty
    );
}

// THEORY: the-kind-partition-overlaps-at-bool
/// The kinds are a partition but for one pair: `bool` subclasses `int`, so a
/// meet of the two holds every boolean, and `bool` beside a negated `int` holds
/// none. Built as raw meets, so no fold the constructor applies answers for the
/// deciders: the rules read the pair through the kinds and the set
/// representation through the region an integer admits, and each is asked.
#[test]
fn a_boolean_is_the_one_kind_another_kind_holds() {
    let meet = |members: [Schema; 2]| Schema::Intersection(members.into());
    let both = meet([Schema::Bool, Schema::Int]);
    assert_eq!(both.verdict(), Verdict::Inhabited);
    assert!(!both.denotes_no_value(&NoLeafRelations, &[]));
    let apart = meet([Schema::Bool, Schema::Int.complement()]);
    assert!(apart.is_empty());
    assert!(apart.denotes_no_value(&NoLeafRelations, &[]));
    // The other integers remain beside the booleans.
    assert!(!meet([Schema::Int, Schema::Bool.complement()]).is_empty());
    for other in [Schema::NoneType, Schema::Float, Schema::Str, Schema::Bytes] {
        assert_eq!(meet([Schema::Bool, other]).verdict(), Verdict::Empty);
    }
}

/// A boolean base is bounded to the integers, so it counts them too. Sound but
/// not complete: the rule sees the integers in the interval, not the two
/// values `bool` actually has, so an interval holding an integer that is
/// neither 0 nor 1 stays conservatively non-empty.
#[test]
fn a_boolean_base_counts_integers() {
    let refine = |base, constraints| Schema::Refine {
        base: Arc::new(base),
        constraints,
    };
    let open_unit = vec![
        Constraint::Gt(OperandIx::new(0)),
        Constraint::Lt(OperandIx::new(1)),
    ];
    assert!(refine(Schema::Bool, open_unit.into()).is_empty_with(&Adjacent, &[]));
    // A float base is not bounded to the integers, and this rule leaves it
    // inhabited.
    let dense = vec![
        Constraint::Gt(OperandIx::new(0)),
        Constraint::Lt(OperandIx::new(1)),
    ];
    assert!(!refine(Schema::Float, dense.into()).is_empty_with(&Adjacent, &[]));
}

#[test]
fn tighter_refinement_bounds_subtype_looser_ones_through_the_oracle() {
    // The entailment feeds the refinement subtype rule: a tighter bound makes a
    // refinement a subtype of a refinement with a looser one, even when the
    // constraints are not identical (so the verbatim path does not apply).
    let refine = |constraints| Schema::Refine {
        base: Arc::new(Schema::Int),
        constraints,
    };
    let tight = refine(vec![Constraint::Ge(OperandIx::new(5))].into());
    let loose = refine(vec![Constraint::Ge(OperandIx::new(3))].into());
    assert!(tight.is_subtype_of_under(&loose, &ByIndex, &[]));
    assert!(!loose.is_subtype_of_under(&tight, &ByIndex, &[]));
}

#[test]
fn scalar_type_tags_decide_disjointness() {
    // Distinct concrete scalars are provably disjoint; bool is a subtype of
    // int, so the two overlap. This pins each scalar's own type tag: dropping
    // one would make its disjointness with every other scalar undecidable.
    assert!(Schema::Bool.disjoint(&Schema::Str));
    assert!(Schema::Int.disjoint(&Schema::Str));
    assert!(Schema::Float.disjoint(&Schema::Int));
    assert!(Schema::Bytes.disjoint(&Schema::Str));
    assert!(!Schema::Bool.disjoint(&Schema::Int));
    assert!(!Schema::Int.disjoint(&Schema::Int));
}

#[test]
fn equal_bounds_keep_the_strict_end_when_narrowing() {
    // Narrowing two equal lower bounds keeps the strict one: Ge(5) ∩ Gt(5) is
    // Gt(5), so Ge(5) ∩ Gt(5) ∩ Le(5) is x > 5 ∧ x <= 5 — empty. If the strict
    // ends were combined the other way (both-strict rather than either-strict)
    // the lower bound would relax to Ge(5) and the range {5} would look
    // inhabited, so this pins the strictness combination.
    let refine = |constraints| Schema::Refine {
        base: Arc::new(Schema::Int),
        constraints,
    };
    let empty = Schema::Intersection(
        vec![
            refine(vec![Constraint::Ge(OperandIx::new(5))].into()),
            refine(vec![Constraint::Gt(OperandIx::new(5))].into()),
            refine(vec![Constraint::Le(OperandIx::new(5))].into()),
        ]
        .into(),
    );
    assert!(empty.is_empty_with(&ByIndex, &[]));
    // Both bounds non-strict: the singleton {5} is inhabited.
    let inhabited = Schema::Intersection(
        vec![
            refine(vec![Constraint::Ge(OperandIx::new(5))].into()),
            refine(vec![Constraint::Le(OperandIx::new(5))].into()),
        ]
        .into(),
    );
    assert!(!inhabited.is_empty_with(&ByIndex, &[]));
}

#[test]
fn a_union_of_disjoint_complements_is_the_top() {
    // De Morgan: ¬A ∪ ¬B = ¬(A ∩ B), which is ⊤ when A and B are disjoint. int
    // and str are disjoint, so their complements cover the universe.
    let disjoint = Schema::Union(
        vec![
            Schema::Complement(Arc::new(Schema::Int)),
            Schema::Complement(Arc::new(Schema::Str)),
        ]
        .into(),
    );
    assert!(disjoint.is_equivalent(&Schema::ANYTHING));
    // bool is a subtype of int, so int and bool overlap and their complements
    // do not cover the universe.
    let overlapping = Schema::Union(
        vec![
            Schema::Complement(Arc::new(Schema::Int)),
            Schema::Complement(Arc::new(Schema::Bool)),
        ]
        .into(),
    );
    assert!(!Schema::ANYTHING.is_subtype_of(&overlapping));
}

/// A union member that is proven empty but whose region is opaque does not
/// end the fold: the stop is on "not proven empty", and an empty member with
/// an unknown region is neither absorbing nor a verdict on the union.
#[test]
fn an_empty_member_with_an_opaque_region_does_not_decide_the_union() {
    // A refinement over an empty base is empty with an unknown region.
    let emptied = Schema::Refine {
        base: Arc::new(Schema::Intersection(vec![Schema::Int, Schema::Str].into())),
        constraints: vec![Constraint::MinLen(1)].into(),
    };
    assert!(emptied.is_empty());
    let union = Schema::Union(vec![emptied, Schema::Str].into());
    assert!(!union.is_empty());
}

/// A reference on the left is unfolded before the arms that read the right
/// side's shape: against a refinement, whose arm reads the subject's own
/// constraints, a reference is decided through its body rather than declined.
#[test]
fn a_reference_on_the_left_is_read_through_its_body_against_any_right_side() {
    let narrowed = Schema::Refine {
        base: Arc::new(Schema::Int),
        constraints: vec![Constraint::Ge(OperandIx::new(0))].into(),
    };
    let defs = vec![narrowed.clone()];
    let reference = Schema::Ref(DefIx::new(0));
    assert!(reference.is_subtype_of_under(&narrowed, &NoLeafRelations, &defs));
    // And through nothing else: a bound the body does not carry is not entailed.
    let other = Schema::Refine {
        base: Arc::new(Schema::Int),
        constraints: vec![Constraint::Gt(OperandIx::new(0))].into(),
    };
    assert!(!reference.is_subtype_of_under(&other, &NoLeafRelations, &defs));
}

/// An oracle that claims every relation against a union, standing for the one
/// question the union rule may ask it: whether an *instance* is below the union.
struct BelowAnyUnion;

impl Constants for BelowAnyUnion {}

impl LeafRelations for BelowAnyUnion {
    fn leaf_subtype(&self, _sub: &Schema, sup: &Schema) -> Option<bool> {
        matches!(sup, Schema::Union(_)).then_some(true)
    }
}

/// The union rule asks the oracle about an `Instance` subject and about
/// nothing else: a subject the rules already declined is not handed to an
/// oracle that would say yes.
#[test]
fn the_union_rule_asks_the_oracle_only_about_an_instance() {
    let union = Schema::union([Schema::Str, Schema::Bytes]);
    // A subject the region partition cannot settle, so the union rule is the
    // one that answers.
    let narrowed = Schema::Refine {
        base: Arc::new(Schema::Int),
        constraints: vec![Constraint::MinLen(1)].into(),
    };
    assert!(!narrowed.is_subtype_of_under(&union, &BelowAnyUnion, &[]));
    assert!(Schema::Instance(ClassIx::new(0)).is_subtype_of_under(&union, &BelowAnyUnion, &[]));
}

/// A catch-all covers an *optional* field of the supertype, and only an
/// optional one.
///
/// A clause guarantees what a key's value must be if the key is there; it
/// guarantees nothing about the key being there at all. So a mapping is below a
/// record that names an extra *optional* field over the same clause -- every
/// value either lacks that key or carries a value the field admits -- and is
/// not below the same record with the field required, since the mapping admits
/// the value that omits it. Both directions, because a rule that answered the
/// same for the two would be wrong on one of them.
#[test]
fn a_catch_all_covers_an_optional_field_and_not_a_required_one() {
    let clause = || MapClause {
        key: Schema::Str,
        value: Schema::Int,
    };
    let mapping = Schema::mapping(clause());
    let with_field = |required| {
        Schema::keyed_map(
            vec![Field {
                name: "a".into(),
                schema: Schema::Int,
                required,
            }],
            vec![clause()],
        )
    };
    assert!(structural(&mapping, &with_field(false)));
    assert!(!structural(&mapping, &with_field(true)));
    // And the value the second one is about: a mapping admits the empty dict,
    // which a map requiring a key does not.
    assert!(!Schema::meet([mapping, with_field(true).complement()]).is_empty());
}

// THEORY: a-cut-reference-proves, the-descriptor-holds-no-cycle
/// A meet with a recursive schema is decided by unfolding it once: the body
/// names the kinds it admits, and a kind it never admits is disjoint from it.
///
/// This is the row that sees the lowering *unfold*. The two laws beside the
/// claim ask the cut of `Schema::unfolded` directly and the difference for a
/// refutation it must not give, and both are satisfied by a lowering that
/// declines every schema holding a reference -- which is what deleting the
/// fast path's guard in `lower_unfolded` produces. A proof of emptiness over
/// a reference is what only the unfolding can give, so this row is what
/// fails when it stops.
#[test]
fn a_meet_with_a_recursive_schema_is_decided_by_one_unfolding() {
    let defs = vec![Schema::union([
        Schema::Int,
        Schema::list(SeqShape::homogeneous(Schema::Ref(DefIx::new(0)))),
    ])];
    let meet = Schema::Intersection(vec![Schema::Ref(DefIx::new(0)), Schema::Bytes].into());
    assert!(meet.is_empty_under(&defs));
    // And the unfolding is sound in the other direction: a kind the body does
    // admit is not proven disjoint.
    let meet = Schema::Intersection(vec![Schema::Ref(DefIx::new(0)), Schema::Int].into());
    assert!(!meet.is_empty_under(&defs));
}

/// What the rules refute, prove, and decline, enumerated.
///
/// The three-valued answer is only worth its plumbing if the three values can
/// be told apart, and the way a conservative procedure rots is by quietly
/// turning a decline into a refutation -- which no `bool` test can see, because
/// both come out `false` at the boundary. Each row below names a pair and the
/// answer the rules must give it; a rule that starts claiming a proof it does
/// not have moves a row from `Unknown` to `Fails` and fails here.
#[test]
fn a_subject_with_no_value_is_below_a_shape_it_cannot_match() {
    // A rule refutes from a mismatch, and a mismatch is a witness only when the
    // subject has a value to offer. A subject with none is below every set,
    // including one whose shape it could never take.
    let relation = |sub: &Schema, sup: &Schema| {
        let budget = Budget::new(DECISION_BUDGET);
        sub.subtype_relation(sup, &NoLeafRelations, &[], &budget)
    };
    let empty_list = Schema::list(SeqShape::fixed([]));

    // A list of at most zero elements *is* the empty list, and its base is
    // nowhere near it. Reading the refinement through its base reaches the arity
    // rule, which refutes what the constraint has already settled -- so the base
    // is read for its proof alone, and the bound is read for what it says: the
    // empty list alone, which the empty shape holds.
    let bounded = Schema::refine(
        Schema::list(SeqShape::homogeneous(Schema::Int)),
        vec![Constraint::MaxLen(0)],
    );
    assert_eq!(relation(&bounded, &empty_list), Relation::Holds);
    assert!(bounded.is_subtype_of(&empty_list));
    assert!(bounded.is_equivalent(&empty_list));

    // And the mismatch that decides the other way: a fixed sequence whose first
    // position admits no value is empty, so it is below the shape it cannot
    // match. The position is a length bound over a container of nothing, which
    // the fold reads -- a list of at least one element of a set with none has
    // none -- so the arity rule's refutation is read against a subject proven
    // empty and establishes the opposite.
    let unfillable = Schema::list(SeqShape::fixed([
        Schema::refine(
            Schema::list(SeqShape::homogeneous(Schema::Nothing)),
            vec![Constraint::MinLen(1)],
        ),
        Schema::ANYTHING,
    ]));
    assert_eq!(relation(&unfillable, &empty_list), Relation::Holds);
    assert!(unfillable.is_subtype_of(&empty_list));

    // A repeated tail with no value is not a repeat. A list of that same
    // refinement is inhabited -- the empty list is in it whatever the element
    // admits -- so the subject offers a value; but the refutation "a tail
    // repeats past a fixed length" stands on the *element* having one, and this
    // element has none. The tail is dropped and the subject is its prefix,
    // which is the empty list.
    let unrepeating = Schema::list(SeqShape::homogeneous(Schema::refine(
        Schema::list(SeqShape::homogeneous(Schema::Nothing)),
        vec![Constraint::MinLen(1)],
    )));
    assert_eq!(relation(&unrepeating, &empty_list), Relation::Holds);
    assert!(unrepeating.is_subtype_of(&empty_list));
    assert!(unrepeating.is_equivalent(&empty_list));
}

/// A set holds each member once, so a length bound over one asks its element
/// for that many values that differ.
///
/// Reading a set as a sequence -- "any length, by repeating one element" --
/// claimed `set[None]` with `MinLen(2)` inhabited, and an inhabited subject is
/// what lets a kind mismatch refute an inclusion: `Annotated[set[None],
/// MinLen(2)] <= None` answered `not_subset`, which asserts a value that does
/// not exist. The set of two `None`s is a set of one.
#[test]
fn a_length_bound_over_a_set_asks_its_element_for_that_many_values() {
    let bounded = |base: Schema, min: usize| Schema::refine(base, vec![Constraint::MinLen(min)]);
    // One value, so one member: a bound of one is met and a bound of two is not.
    assert_eq!(
        bounded(Schema::set(Schema::NoneType), 1).verdict(),
        Verdict::Inhabited
    );
    assert_eq!(
        bounded(Schema::set(Schema::NoneType), 2).verdict(),
        Verdict::Empty
    );
    // Two values, and the bound moves through them.
    assert_eq!(
        bounded(Schema::frozen_set(Schema::Bool), 2).verdict(),
        Verdict::Inhabited
    );
    assert_eq!(
        bounded(Schema::frozen_set(Schema::Bool), 3).verdict(),
        Verdict::Empty
    );
    // A kind with more values than any bound names supplies every bound.
    assert_eq!(
        bounded(Schema::set(Schema::Int), 9).verdict(),
        Verdict::Inhabited
    );
    // A list repeats, so the same element and the same bound decide the other
    // way: `[None, None]` is a list of two.
    assert_eq!(
        bounded(Schema::list(SeqShape::homogeneous(Schema::NoneType)), 2).verdict(),
        Verdict::Inhabited
    );
    // A union may name one value twice, so its members' counts sum to an upper
    // bound and the largest is a lower one. Neither reaches two here, and the
    // reading declines rather than counting a value twice.
    let two_spellings = Schema::Union(vec![Schema::NoneType, Schema::NoneType].into());
    assert_eq!(
        bounded(Schema::set(two_spellings), 2).verdict(),
        Verdict::Unknown
    );
    // Each side of a union's bounds decides one answer. Three values at most --
    // two booleans and `None` -- so a set of four is empty; two at least, from
    // the widest member alone, so a set of two has members to fill it.
    let bools_or_none = Schema::Union(vec![Schema::Bool, Schema::NoneType].into());
    assert_eq!(
        bounded(Schema::set(bools_or_none), 4).verdict(),
        Verdict::Empty
    );
    let bools_or_nothing = Schema::Union(vec![Schema::Bool, Schema::Nothing].into());
    assert_eq!(
        bounded(Schema::set(bools_or_nothing), 2).verdict(),
        Verdict::Inhabited
    );
    // A collection is a value of its own, and the empty one is a value whatever
    // its element says: one member at least, and no upper bound this reads.
    assert_eq!(
        bounded(Schema::set(Schema::set(Schema::Int)), 1).verdict(),
        Verdict::Inhabited
    );
    // An element with no value at all: the set of one is empty, while the set
    // of none is the empty set and is not.
    assert_eq!(
        bounded(Schema::set(Schema::Nothing), 1).verdict(),
        Verdict::Empty
    );
    assert_eq!(
        bounded(Schema::set(Schema::Nothing), 0).verdict(),
        Verdict::Inhabited
    );
    // An element this cannot count declines in both directions.
    assert_eq!(
        bounded(Schema::set(Schema::Instance(ClassIx::new(0))), 2).verdict(),
        Verdict::Unknown
    );
    // And the inclusion the wrong answer reached: an empty subject is below
    // every schema, vacuously.
    assert!(bounded(Schema::set(Schema::NoneType), 2).is_subtype_of(&Schema::NoneType));
}

/// A length bound is read for the values its base has, not only for the values
/// it cannot have.
///
/// Two length bounds over a list six hundred elements long are compared by the
/// sets: a lower bound is refuted inside a longer one and an upper bound inside
/// a shorter one, each by a list the length of the bound it falls short of.
///
/// The difference is a product of two chains, and the rows of a chain repeat:
/// each state's rest and each pair of guards is the same as the last, so each is
/// asked once, and the allowance outlasts the state bound, which stops a relation
/// at 2,046 elements.
#[test]
fn two_length_bounds_six_hundred_elements_long_are_compared() {
    let bounded = |constraint| {
        Schema::refine(
            Schema::list(SeqShape::homogeneous(Schema::Int)),
            vec![constraint],
        )
    };
    let relation =
        |sub: Schema, sup: Schema| sub.subtype_relation_under(&sup, &NoLeafRelations, &[]);
    assert_eq!(
        relation(
            bounded(Constraint::MinLen(599)),
            bounded(Constraint::MinLen(600))
        ),
        Relation::Fails
    );
    assert_eq!(
        relation(
            bounded(Constraint::MaxLen(600)),
            bounded(Constraint::MaxLen(599))
        ),
        Relation::Fails
    );
}

/// A bound is satisfiable in the abstract and still empty over its base, which
/// is why a refinement is unknown in general. The bases a length bound is
/// *written* for are the exception: a string and a bytes take any length, and a
/// sequence takes any length by repeating one element -- so the string decides
/// itself and the sequence's element decides it. That is also what closes the
/// fixpoint whose every unfolding needs one more element. A set is the case
/// below, since it repeats nothing.
#[test]
fn a_length_bound_over_a_repeated_element_is_decided_by_the_element() {
    let bounded = |base: Schema, min: usize| Schema::refine(base, vec![Constraint::MinLen(min)]);
    let ints = Schema::list(SeqShape::homogeneous(Schema::Int));
    let nothings = Schema::list(SeqShape::homogeneous(Schema::Nothing));
    // A string and a bytes take any length, so a bound their own lengths admit
    // is met by a value: `Annotated[str, MinLen(1)]` is the non-empty string,
    // and it has one.
    assert_eq!(bounded(Schema::Str, 1).verdict(), Verdict::Inhabited);
    assert_eq!(bounded(Schema::Bytes, 4).verdict(), Verdict::Inhabited);
    assert_eq!(
        Schema::refine(Schema::Str, vec![Constraint::MaxLen(0)]).verdict(),
        Verdict::Inhabited,
        "the empty string is a string of at most no characters"
    );
    // Bounds that cannot both hold empty it, which the bounds check reads
    // before this one.
    assert_eq!(
        Schema::refine(
            Schema::Str,
            vec![Constraint::MinLen(3), Constraint::MaxLen(2)]
        )
        .verdict(),
        Verdict::Empty
    );
    // A length bound over a base whose values have no length says nothing the
    // form can read, and the reading declines rather than guessing.
    assert_eq!(bounded(Schema::Int, 1).verdict(), Verdict::Unknown);

    // An element with values: any length is built from it.
    assert_eq!(bounded(ints.clone(), 2).verdict(), Verdict::Inhabited);
    assert_eq!(
        bounded(Schema::set(Schema::Int), 2).verdict(),
        Verdict::Inhabited
    );
    // An element with none: only the empty container is left, and a bound above
    // zero rules it out.
    assert_eq!(bounded(nothings.clone(), 1).verdict(), Verdict::Empty);
    // A bound of zero is met by the empty container whatever the element says.
    assert_eq!(bounded(nothings.clone(), 0).verdict(), Verdict::Inhabited);
    assert_eq!(
        Schema::refine(nothings.clone(), vec![Constraint::MaxLen(3)]).verdict(),
        Verdict::Inhabited
    );
    // A fixed position is not a repeated element: the bound says nothing about
    // what fills it, and the reading declines rather than guessing. The second
    // row is the one that matters -- a shape with a prefix *and* a tail, whose
    // tail has values and whose one fixed position may have none, so reading
    // the tail alone would claim a value the shape may not have.
    assert_eq!(
        bounded(Schema::tuple(SeqShape::fixed([Schema::Int])), 1).verdict(),
        Verdict::Unknown
    );
    assert_eq!(
        bounded(
            Schema::list(SeqShape::prefix_tail(
                [Schema::Instance(ClassIx::new(0))],
                Schema::Int,
            )),
            1,
        )
        .verdict(),
        Verdict::Unknown
    );
    // Nor is a constraint that is not a length: a predicate may refuse every
    // value of the base.
    assert_eq!(
        Schema::refine(
            ints.clone(),
            vec![Constraint::MinLen(1), Constraint::MaxLen(9)]
        )
        .verdict(),
        Verdict::Inhabited
    );
    assert_eq!(
        Schema::refine(ints, vec![Constraint::Predicate(PredIx::new(0))]).verdict(),
        Verdict::Unknown
    );
}

/// What the shallow reading of a value may and may not say.
///
/// The reading answers from a schema's own form, so its boundary is where the
/// form stops deciding: a container that admits an empty one has a value
/// whatever its elements are, and one that must be filled does not. A reading
/// that widened to the whole variant -- every sequence, every record -- would
/// claim a value for a schema that has none, which is the claim a refutation
/// stands on. The search over the value corpus in `laws.rs` makes the same
/// claim over generated schemas; these are the rows that pin the edge.
#[test]
fn the_shallow_reading_answers_for_a_form_and_declines_the_rest() {
    let nothing = Schema::Nothing;
    let has_a_value = [
        Schema::Int,
        Schema::Str,
        Schema::ANYTHING,
        // Every container that admits an empty one: the value is the empty
        // list, tuple, set or mapping, whatever the elements say.
        Schema::list(SeqShape::homogeneous(nothing.clone())),
        Schema::tuple(SeqShape::homogeneous(nothing.clone())),
        Schema::set(nothing.clone()),
        open(vec![field("f", nothing.clone(), false)]),
        closed(vec![]),
        // A union has a value where a member does. Written as the node: the
        // constructor drops a member it can see is empty, and the member this
        // row needs is one only a descent would see is empty.
        Schema::Union(
            vec![
                Schema::list(SeqShape::fixed([nothing.clone()])),
                Schema::Int,
            ]
            .into(),
        ),
    ];
    for schema in has_a_value {
        assert!(
            schema.holds_a_value_shallowly(),
            "{schema:?} has a value by its form"
        );
        assert_ne!(schema.verdict(), Verdict::Empty, "{schema:?}");
    }
    let declines = [
        // A position that must be filled, and a key that must be there: the
        // form does not say, and the descent does.
        Schema::list(SeqShape::fixed([nothing.clone()])),
        Schema::tuple(SeqShape::fixed([Schema::Int])),
        closed(vec![field("f", nothing.clone(), true)]),
        open(vec![field("f", nothing.clone(), true)]),
        // A union of members that do not answer either -- written as the node,
        // since the constructor collapses a union of the empty set to it.
        Schema::Union(
            vec![
                Schema::list(SeqShape::fixed([nothing.clone()])),
                closed(vec![field("f", nothing.clone(), true)]),
            ]
            .into(),
        ),
        // And the shapes with no form of their own to read.
        nothing.clone(),
        Schema::Complement(Arc::new(Schema::Int)),
        Schema::refine(Schema::Int, vec![Constraint::MinLen(1)]),
    ];
    for schema in declines {
        assert!(
            !schema.holds_a_value_shallowly(),
            "{schema:?} is not answered by its form"
        );
    }
}

/// A record shows a value where each field it requires shows one by its own shape,
/// whatever its other fields and clauses say, and any other schema where its own
/// shape does. A required field one level further down is not read.
#[test]
fn a_record_shows_a_value_where_its_required_fields_do() {
    let ints = || Schema::list(SeqShape::homogeneous(Schema::Int));
    let inner = closed(vec![field("k", Schema::Int, true)]);
    for (schema, shows) in [
        (closed(vec![field("a", Schema::Int, true)]), true),
        (
            open(vec![
                field("a", Schema::Int, true),
                field("b", ints(), true),
                field("c", Schema::Nothing, false),
            ]),
            true,
        ),
        (
            closed(vec![
                field("a", Schema::Int, true),
                field("b", Schema::Nothing, true),
            ]),
            false,
        ),
        (closed(vec![field("a", inner.clone(), true)]), false),
        (inner, true),
        (closed(vec![field("a", Schema::Nothing, false)]), true),
        (ints(), true),
        (Schema::Nothing, false),
        (Schema::list(SeqShape::fixed([Schema::Nothing])), false),
    ] {
        assert_eq!(schema.shows_a_value(), shows, "{schema:?}");
        assert!(!(shows && schema.is_empty()), "{schema:?}");
    }
}

/// A refutation about a part is about that part's values, and a part with none
/// refutes nothing.
///
/// The subject of a comparison one level down is a part of the subject above
/// it, and the composition that carries its refutation up is only as good as
/// the values it stands on: a list of an element with no value is the empty
/// list, which is below a list of anything, however the element compares. The
/// reading that settles this is the subject's own emptiness, taken at the level
/// the refutation is made rather than once at the top -- where the list is
/// inhabited by the empty list and says nothing about its element.
#[test]
fn a_refutation_about_a_part_with_no_value_is_not_one() {
    // A part that is empty, and that the rules cannot prove empty: two patterns over
    // every value sharing no word. A rule reads the words of a `str`'s patterns and
    // of no other base's, so proving it empty takes the descriptor -- which is what
    // makes this the case the guard is for.
    let pattern =
        |text: &str| Schema::refine(Schema::ANYTHING, vec![Constraint::Regex(text.to_owned())]);
    let empty = Schema::meet([pattern("a"), pattern("b")]);
    let narrow = closed(vec![field("f", empty.clone(), true)]);
    let wide = closed(vec![
        field("f", empty.clone(), true),
        field("g", Schema::Int, true),
    ]);
    let cases: Vec<(&str, Schema, Schema)> = vec![
        // The part itself: the subject has no value, so the refutation its
        // fields report is about nothing and the inclusion holds vacuously.
        ("the part itself", narrow.clone(), wide.clone()),
        // The same part below each container that carries an element's
        // refutation up. Every one of these subjects has a value -- the empty
        // list, the empty set, the mapping with no keys -- and none of those
        // values is outside the supertype.
        (
            "in a list",
            Schema::list(SeqShape::homogeneous(narrow.clone())),
            Schema::list(SeqShape::homogeneous(wide.clone())),
        ),
        (
            "in a tuple's repeated tail",
            Schema::tuple(SeqShape::homogeneous(narrow.clone())),
            Schema::tuple(SeqShape::homogeneous(wide.clone())),
        ),
        (
            "in a set",
            Schema::set(narrow.clone()),
            Schema::set(wide.clone()),
        ),
        // A record whose field is optional: the record holds the mapping with
        // no keys whatever the field's schema admits, so the field's
        // refutation is about values the record need not have.
        (
            "under an optional field",
            closed(vec![field("k", narrow.clone(), false)]),
            closed(vec![field("k", wide.clone(), false)]),
        ),
    ];
    for (label, sub, sup) in cases {
        let budget = Budget::new(DECISION_BUDGET);
        assert_ne!(
            sub.subtype_relation(&sup, &NoLeafRelations, &[], &budget),
            Relation::Fails,
            "{label}: the rules refuted an inclusion that holds"
        );
        assert_eq!(
            sub.descriptor_contained_in(&sup, &NoLeafRelations, &[]),
            Relation::Holds,
            "{label}: the sets decide it"
        );
        assert!(sub.is_subtype_of(&sup), "{label}");
    }

    // Further down, where neither decider reaches the answer: the rules
    // decline, as above, and the sets decline too -- a record inside lists
    // four deep is past the containers the set representation builds.
    // The pair is unproven, which the relation is allowed to be; what it may
    // not be is refuted.
    let deeper = |record: &Schema| {
        let inner = closed(vec![field("k", record.clone(), true)]);
        (0..4).fold(inner, |inner, _| Schema::list(SeqShape::homogeneous(inner)))
    };
    let budget = Budget::new(DECISION_BUDGET);
    assert_eq!(
        deeper(&narrow).subtype_relation(&deeper(&wide), &NoLeafRelations, &[], &budget),
        Relation::Unknown,
    );
    assert_eq!(
        deeper(&narrow).descriptor_contained_in(&deeper(&wide), &NoLeafRelations, &[]),
        Relation::Unknown,
    );
}

/// The complement of a set only the descriptor proves empty is the universe,
/// and bounds a subject nothing can lower. A literal the null oracle cannot
/// place is such a subject: it has no descriptor, and it meets a string
/// refinement the rules cannot empty, so disjointness declines. The inner set's
/// own emptiness is what settles the pair, asked where disjointness declines. A
/// complement that is not the universe leaves the pair a decline, never a
/// refutation.
#[test]
fn a_complement_only_the_descriptor_empties_bounds_a_subject_with_no_descriptor() {
    let unplaced = Schema::Literal(ConstIx::new(0));
    let complement =
        |constraints| Schema::Complement(Arc::new(Schema::refine(Schema::Str, constraints)));
    let universe = complement(vec![Constraint::Regex("x".into()), Constraint::MaxLen(0)]);
    assert!(Schema::Complement(Arc::new(universe.clone())).is_empty_under(&[]));
    assert_eq!(
        unplaced.subtype_relation_under(&universe, &NoLeafRelations, &[]),
        Relation::Holds
    );
    let all_but_the_empty_string = complement(vec![Constraint::MaxLen(0)]);
    assert_eq!(
        unplaced.subtype_relation_under(&all_but_the_empty_string, &NoLeafRelations, &[]),
        Relation::Unknown
    );
}

/// A union only the set representation reads as the universe bounds a subject
/// it cannot lower. The fuzzer's union holds the empty dict, the complement of
/// the words matching `x`, and the complement of those matching `[0-9]*` under
/// a refinement carrying no constraint: no word matches both patterns, so the
/// complements meet in nothing, which the rules cannot see and the sets can. A
/// literal the null oracle cannot place has no descriptor, so the descriptor
/// route refuses the pair at the subject; the universe bound reads the meet of
/// the complements, the supertype's alone. The neighbor whose two patterns are
/// one is no universe, and the pair stays a decline.
#[test]
fn a_union_only_the_sets_read_as_the_universe_bounds_a_subject_with_no_descriptor() {
    let unplaced = Schema::Literal(ConstIx::new(2));
    let words =
        |pattern: &str| Schema::refine(Schema::Str, vec![Constraint::Regex(pattern.into())]);
    let not = |schema: Schema| Schema::Complement(Arc::new(schema));
    let union = |second: &str| {
        Schema::Union(
            vec![
                closed(Vec::new()),
                not(words("x")),
                Schema::Refine {
                    base: Arc::new(not(words(second))),
                    constraints: Vec::new().into(),
                },
            ]
            .into(),
        )
    };
    let universe = union("[0-9]*");
    assert!(not(universe.clone()).is_empty_under(&[]), "the premise");
    assert_eq!(
        unplaced.subtype_relation_under(&universe, &NoLeafRelations, &[]),
        Relation::Holds
    );
    let short_of_it = union("x");
    assert!(!not(short_of_it.clone()).is_empty_under(&[]));
    assert_eq!(
        unplaced.subtype_relation_under(&short_of_it, &NoLeafRelations, &[]),
        Relation::Unknown
    );
}

/// The same universe bounds a complement with no descriptor. The contravariant
/// rule reads `¬A ⊆ ¬B` as `B ⊆ A`, where the emptiness of `B` is the subject's
/// and the rules cannot reach it, and the descriptor route lowers `¬A` first,
/// which a predicate in `A` refuses. The fuzzer's spelling wraps the universe
/// in a refinement carrying no constraint, which is read as the complement it
/// wraps. A complement that is not the universe leaves the pair a decline.
#[test]
fn a_complement_only_the_descriptor_empties_bounds_a_complement_with_no_descriptor() {
    let complement =
        |constraints| Schema::Complement(Arc::new(Schema::refine(Schema::Str, constraints)));
    let called = complement(vec![
        Constraint::MaxLen(0),
        Constraint::Predicate(PredIx::new(1)),
    ]);
    let universe = complement(vec![Constraint::Regex("x".into()), Constraint::MaxLen(0)]);
    let wrapped = Schema::Refine {
        base: Arc::new(universe.clone()),
        constraints: Vec::new().into(),
    };
    for supertype in [&universe, &wrapped] {
        assert_eq!(
            called.subtype_relation_under(supertype, &NoLeafRelations, &[]),
            Relation::Holds,
            "{supertype:?}"
        );
    }
    let all_but_the_empty_string = complement(vec![Constraint::MaxLen(0)]);
    assert_eq!(
        called.subtype_relation_under(&all_but_the_empty_string, &NoLeafRelations, &[]),
        Relation::Unknown
    );
}

/// A pattern over a base holding `bytes` relates as the strings it holds.
///
/// A pattern matches the text of a `str`, and the walk refuses every other
/// value, so `Annotated[str | bytes, Regex("a*")]` holds exactly the strings
/// `Annotated[str, Regex("a*")]` holds. Read over `bytes` too, the pattern
/// would prove `Annotated[bytes, MaxLen(0)]` below it, with `b""` standing
/// against the proof, and refute its inclusion in `str`, which every member
/// satisfies. Each row below asks one of those answers of the relation the
/// rules and the sets answer together.
#[test]
fn a_pattern_over_text_and_bytes_relates_as_its_strings_do() {
    let pattern = |base| Schema::Refine {
        base: Arc::new(base),
        constraints: vec![Constraint::Regex("a*".into())].into(),
    };
    let wide = pattern(Schema::union([Schema::Str, Schema::Bytes]));
    let text = pattern(Schema::Str);
    let empty_bytes = Schema::Refine {
        base: Arc::new(Schema::Bytes),
        constraints: vec![Constraint::MaxLen(0)].into(),
    };
    let relation =
        |sub: &Schema, sup: &Schema| sub.subtype_relation_under(sup, &NoLeafRelations, &[]);

    assert_eq!(relation(&empty_bytes, &wide), Relation::Fails);
    assert_eq!(relation(&wide, &Schema::Str), Relation::Holds);
    assert_eq!(relation(&wide, &text), Relation::Holds);
    assert_eq!(relation(&text, &wide), Relation::Holds);
    // The byte string outside the pattern is a value of the difference.
    assert!(!Schema::meet([empty_bytes, wide.complement()]).is_empty());
    // And over `bytes` alone the pattern holds nothing.
    assert!(pattern(Schema::Bytes).is_empty());
}

/// A pattern admits no value but a string, so a refinement by one denotes the
/// strings its constraints admit whatever its base holds beside strings: the
/// rules read a refinement and the complement of one with the same pattern as
/// meeting in nothing wherever the complemented base holds every string. The
/// fuzzer drew the pair below -- the set reading proves the union universal,
/// and the rules, comparing `Refine(str, C)` and `Refine(Anything, C)` by
/// spelling, refused a subject the set reading cannot lower.
#[test]
fn a_pattern_over_two_bases_that_hold_every_string_is_one_set() {
    let not = |schema: Schema| Schema::Complement(Arc::new(schema));
    let refined = |base: Schema, constraints: Vec<Constraint>| Schema::Refine {
        base: Arc::new(base),
        constraints: constraints.into(),
    };
    let digits = || vec![Constraint::Regex("[0-9]*".to_owned())];
    let rules_empty = |schema: &Schema| {
        let budget = Budget::new(DECISION_BUDGET);
        schema.is_empty_rec(&mut Cx::new(&NoLeafRelations, &[], &budget))
    };
    let meet = |ours: Schema, theirs: Schema| Schema::Intersection(vec![ours, not(theirs)].into());
    for (ours, theirs) in [
        (Schema::Str, Schema::ANYTHING),
        (Schema::ANYTHING, Schema::Str),
        (Schema::Str, not(Schema::Int)),
    ] {
        let both = meet(refined(ours, digits()), refined(theirs, digits()));
        assert!(rules_empty(&both), "{both:?} by the rules");
    }
    // A complemented base short of the strings leaves values of the first, and
    // a predicate may answer the two occurrences apart: neither meet is empty.
    let short = meet(
        refined(Schema::Str, digits()),
        refined(Schema::Int, digits()),
    );
    assert!(!rules_empty(&short), "{short:?}");
    let called = || {
        let mut constraints = digits();
        constraints.push(Constraint::Predicate(PredIx::new(0)));
        constraints
    };
    let called = meet(
        refined(Schema::Str, called()),
        refined(Schema::ANYTHING, called()),
    );
    assert!(!rules_empty(&called), "{called:?}");

    let universe = Schema::Union(
        vec![
            Schema::KeyedMap {
                fields: Vec::new().into(),
                defaults: Vec::new().into(),
            },
            not(refined(Schema::Str, digits())),
            refined(Schema::ANYTHING, digits()),
        ]
        .into(),
    );
    let subject = Schema::Union(
        vec![
            Schema::NoneType,
            Schema::Literal(ConstIx::new(2)),
            Schema::ANYTHING,
        ]
        .into(),
    );
    assert!(
        not(universe.clone()).is_empty_with(&NoLeafRelations, &[]),
        "the premise: {universe:?} is the universe"
    );
    let budget = Budget::new(DECISION_BUDGET);
    assert_eq!(
        subject.subtype_relation(&universe, &NoLeafRelations, &[], &budget),
        Relation::Holds,
        "{subject:?} below {universe:?} by the rules"
    );
}

/// A union holding the top is the top to the set representation, whatever
/// else it holds, so a member the lowering refuses -- a literal the pool
/// cannot read -- refuses no such union. The fuzzer drew the pair below, held
/// as drawn: `None | <literal> | Any` through a reference, against a union the
/// set reading proves universal because no string fully matches both `x` and
/// `[0-9]*`. `Any` is below that union, and the subject was declined.
#[test]
fn a_union_holding_the_top_is_below_a_universe_the_sets_prove() {
    let not = |schema: Schema| Schema::Complement(Arc::new(schema));
    let refined = |base: Schema, constraints: Vec<Constraint>| Schema::Refine {
        base: Arc::new(base),
        constraints: constraints.into(),
    };
    let pattern = |text: &str| refined(Schema::Str, vec![Constraint::Regex(text.to_owned())]);
    let literal = |index: usize| Schema::Literal(ConstIx::new(index));
    let defs = vec![
        Schema::Coll {
            container: CollKind::Set,
            element: Arc::new(Schema::Intersection(
                vec![Schema::ANYTHING, literal(1), literal(0)].into(),
            )),
        },
        Schema::Union(
            vec![
                Schema::Union(vec![Schema::NoneType, literal(2), Schema::ANYTHING].into()),
                literal(2),
            ]
            .into(),
        ),
    ];
    let universe = Schema::Union(
        vec![
            Schema::KeyedMap {
                fields: Vec::new().into(),
                defaults: Vec::new().into(),
            },
            not(pattern("x")),
            refined(not(pattern("[0-9]*")), Vec::new()),
        ]
        .into(),
    );
    assert!(
        not(universe.clone()).is_empty_under(&defs),
        "the premise: {universe:?} is the universe"
    );
    assert_eq!(
        Schema::Ref(DefIx::new(1)).subtype_relation_under(&universe, &NoLeafRelations, &defs),
        Relation::Holds
    );
}

/// A record below the complement of a union of records is decided at every
/// width.
///
/// The difference meets the subject with the complement's inner set.
/// Complementing the lowered complement instead expands the double negation
/// where a field spans two kinds, and the meet with the expansion spends past
/// the allowance: that path declines a union of two records, where one and
/// three decide.
#[test]
fn a_record_below_the_complement_of_a_record_union_is_decided_at_every_width() {
    let kinds = [Schema::Str, Schema::Bytes, Schema::Float, Schema::NoneType];
    let subject = closed(vec![field("t", Schema::Int, true)]);
    let member = closed(vec![field("t", Schema::Str, true)]);
    for width in 1..=kinds.len() {
        let records = kinds[..width]
            .iter()
            .map(|kind| closed(vec![field("t", kind.clone(), true)]));
        let outside = Schema::complement(Schema::union(records));
        assert_eq!(
            subject.descriptor_contained_in(&outside, &NoLeafRelations, &[]),
            Relation::Holds,
            "a record against the complement of {width} records"
        );
        assert!(subject.is_subtype_of(&outside), "width {width}");
        assert!(!member.is_subtype_of(&outside), "a member, width {width}");
    }
}

/// A key the supertype requires and the subject does not declare refutes the
/// inclusion, whatever the subject's clauses say.
///
/// A clause governs the keys a value carries and never requires one, so a
/// subject admits a value without such a key however open it is: take a value
/// of the subject and drop the key, and every required field is still there
/// and every key left is one a clause already covered. That value is one the
/// supertype rejects. The reading around the rule is what keeps it honest: a
/// subject with no value at all is below every schema, this one included.
#[test]
fn a_required_key_the_subject_does_not_declare_refutes_the_inclusion() {
    let relation = |sub: &Schema, sup: &Schema| {
        let budget = Budget::new(DECISION_BUDGET);
        sub.subtype_relation(sup, &NoLeafRelations, &[], &budget)
    };
    let field = |name: &str, required: bool| Field {
        name: name.into(),
        schema: Schema::Int,
        required,
    };
    let complete = Schema::record(vec![field("f0", true), field("f1", true)], Openness::Closed);
    let closed_without = Schema::record(vec![field("f1", true)], Openness::Closed);
    let open_without = Schema::record(vec![field("f1", true)], Openness::Open);
    assert_eq!(relation(&closed_without, &complete), Relation::Fails);
    // The open subject refutes for the same reason: its clause admits a key it
    // does not declare and requires none, so the value without that key is one
    // it has and the supertype rejects.
    assert_eq!(relation(&open_without, &complete), Relation::Fails);

    // The reading that keeps the refutation honest: a subject whose own
    // required field admits nothing has no value to stand against the
    // inclusion, so the same missing key decides the other way.
    let empty_subject = Schema::record(
        vec![Field {
            name: "f1".into(),
            schema: Schema::Nothing,
            required: true,
        }],
        Openness::Closed,
    );
    assert_eq!(relation(&empty_subject, &complete), Relation::Holds);
}

/// A subject's clause answers for an optional field of the supertype only where
/// its key can spell that name.
///
/// The field is one the subject does not declare, so a value of the subject
/// carries the key only through a clause -- and a clause keyed by another kind
/// never produces a string name. Reading such a clause's value type anyway
/// refutes on a value the subject does not have; declining to read a clause
/// whose key *is* a string loses the refutation on a value it does. The three
/// answers are the three readings of the key, so each is asked of the rules
/// alone: the set representation is a second decider, and a pair it rescues
/// says nothing about the rule under test.
#[test]
fn a_clause_answers_for_an_optional_field_only_where_its_key_admits_the_name() {
    let relation = |sub: &Schema, sup: &Schema| {
        let budget = Budget::new(DECISION_BUDGET);
        sub.subtype_relation(sup, &Kinded, &[], &budget)
    };
    // A record declaring `a?: str` beside a clause that covers the subject's,
    // so every conjunct but the field's own reading proves.
    let optional_beside = |key: Schema| {
        Schema::keyed_map_within(
            vec![Field {
                name: "a".into(),
                schema: Schema::Str,
                required: false,
            }],
            vec![MapClause {
                key,
                value: Schema::Int,
            }]
            .into(),
        )
    };
    let mapping = |key: Schema| {
        Schema::mapping(MapClause {
            key,
            value: Schema::Int,
        })
    };

    // A `str`-keyed clause spells the name, so its value type answers for the
    // field: the subject admits `{"a": 1}`, which the supertype rejects.
    assert_eq!(
        relation(&mapping(Schema::Str), &optional_beside(Schema::Str)),
        Relation::Fails
    );
    // An `int`-keyed clause never spells a string, so it says nothing about the
    // field and the inclusion is proved.
    assert_eq!(
        relation(&mapping(Schema::Int), &optional_beside(Schema::Int)),
        Relation::Holds
    );
    // A literal of the string kind names one string, which may be this one: a
    // proof carries and a refutation does not, so the pair declines.
    assert_eq!(
        relation(
            &mapping(Schema::Literal(ConstIx::new(1))),
            &optional_beside(Schema::ANYTHING)
        ),
        Relation::Unknown
    );
}

/// An arm that answers for a shape and then declines hands the pair on.
///
/// A decline is not an answer: a pair the arm could not settle has had no rule,
/// and what a pair with no rule is worth is the reading at the end of the match
/// -- two sets that share no value, then the oracle, then the supertype's own
/// shape. An arm that ended the match instead would keep its pair from all
/// three, and the set representation would be asked what a discriminant
/// already decides.
#[test]
fn an_arm_that_declines_hands_the_pair_to_the_reading_below() {
    let relation = |sub: &Schema, sup: &Schema| {
        let budget = Budget::new(DECISION_BUDGET);
        sub.subtype_relation(sup, &NoLeafRelations, &[], &budget)
    };
    let bounded = Schema::refine(
        Schema::list(SeqShape::homogeneous(Schema::Int)),
        vec![Constraint::MinLen(2)],
    );
    let mapping = Schema::mapping(MapClause {
        key: Schema::Str,
        value: Schema::Int,
    });

    // A refinement as the subject: its base's supertypes are its own, and a
    // base that proves nothing leaves the pair to the reading, which refutes on
    // the kinds -- a bounded list is still a list, and a list is not a mapping.
    assert_eq!(relation(&bounded, &mapping), Relation::Fails);
    assert_eq!(
        relation(&bounded, &Schema::union([Schema::Int, Schema::Str])),
        Relation::Fails
    );
    // The proof the base does carry is untouched.
    assert_eq!(
        relation(&bounded, &Schema::list(SeqShape::homogeneous(Schema::Int))),
        Relation::Holds
    );

    // A union as the supertype: no branch holds the subject, and the reading
    // refutes because no branch shares a value with it either.
    assert_eq!(
        relation(&mapping, &Schema::union([Schema::Int, Schema::Str])),
        Relation::Fails
    );
    // And a union one of whose branches does hold it is proven, not refuted.
    assert_eq!(
        relation(&Schema::Int, &Schema::union([Schema::Int, Schema::Str])),
        Relation::Holds
    );
}

/// A subject outside a base is outside every refinement of it.
///
/// A refinement is a subset of its base, so the value that refutes the base
/// refutes the refinement -- it is the same value, and it was already found.
/// The proof does not carry the other way: being inside the base says nothing
/// about the constraints, which is what makes this reading refutation-only.
#[test]
fn a_refinement_as_the_supertype_carries_its_base_s_refutation() {
    let relation = |sub: &Schema, sup: &Schema| {
        let budget = Budget::new(DECISION_BUDGET);
        sub.subtype_relation(sup, &NoLeafRelations, &[], &budget)
    };
    let bounded_list = Schema::refine(
        Schema::list(SeqShape::homogeneous(Schema::Int)),
        vec![Constraint::MinLen(2)],
    );
    // Outside the base and *not* by a kind: a list of strings is a list, so the
    // disjointness reading beside this one says nothing, and what refutes the
    // pair is the base's own rule reading the elements. This is the row the
    // reading exists for; the kinds cover the rest.
    assert_eq!(
        relation(
            &Schema::list(SeqShape::homogeneous(Schema::Str)),
            &bounded_list
        ),
        Relation::Fails
    );
    assert_eq!(
        relation(
            &Schema::list(SeqShape::fixed([Schema::Int, Schema::Str])),
            &bounded_list
        ),
        Relation::Fails
    );
    // Outside the base by a kind, which the reading above the refinement
    // settles before this one is asked.
    assert_eq!(
        relation(
            &Schema::tuple(SeqShape::fixed([Schema::Int])),
            &bounded_list
        ),
        Relation::Fails
    );
    assert_eq!(relation(&Schema::Int, &bounded_list), Relation::Fails);
    // Inside the base, and the bound refutes on a value of its own: a list
    // type carrying no bound holds the empty list, which a bound of two does
    // not. Not proven, and not merely unproven.
    assert_eq!(
        relation(
            &Schema::list(SeqShape::homogeneous(Schema::Int)),
            &bounded_list
        ),
        Relation::Fails
    );
    // A shape that holds no empty list holds a list of one, which the bound
    // of two refuses as well: refuted on `[0]`.
    assert_eq!(
        relation(
            &Schema::list(SeqShape::prefix_tail([Schema::Int], Schema::Int)),
            &bounded_list
        ),
        Relation::Fails
    );
    // A refinement of the same base is the refinements' own rule, which reads
    // the constraints rather than this one.
    assert_eq!(
        relation(
            &Schema::refine(
                Schema::list(SeqShape::homogeneous(Schema::Int)),
                vec![Constraint::MinLen(2), Constraint::MaxLen(4)],
            ),
            &bounded_list
        ),
        Relation::Holds
    );
}

/// The oracle is asked before the supertype's shape, because it proves.
///
/// A refinement carries its base's refutation and nothing else, so a reading
/// that answered before the oracle would turn every proof the oracle can make
/// about a refinement into a decline -- and the oracle is the only reader of a
/// constant, which is what decides a literal against a predicate where the
/// constant is its literal's one value.
#[test]
fn the_oracle_answers_a_refinement_before_its_base_is_read() {
    /// An oracle that proves one leaf pair: the constant at index 0 belongs to
    /// every set, which stands in for the bindings running a predicate on it,
    /// and is the only value of its literal, as a `str` constant is.
    struct Proving;
    impl Constants for Proving {}
    impl LeafRelations for Proving {
        fn leaf_subtype(&self, sub: &Schema, _: &Schema) -> Option<bool> {
            matches!(sub, Schema::Literal(index) if index.get() == 0).then_some(true)
        }

        fn constant_is_alone(&self, _: ConstIx) -> bool {
            true
        }
    }
    let literal = Schema::Literal(ConstIx::new(0));
    let refined = Schema::refine(Schema::Str, vec![Constraint::Predicate(PredIx::new(0))]);
    let budget = Budget::new(DECISION_BUDGET);
    assert_eq!(
        literal.subtype_relation(&refined, &Proving, &[], &budget),
        Relation::Holds,
        "the oracle's proof is not taken away by the reading below it"
    );
    // Without that oracle the same pair is unproven: the base is a string and a
    // literal the core cannot read is not outside it.
    let budget = Budget::new(DECISION_BUDGET);
    assert_eq!(
        literal.subtype_relation(&refined, &NoLeafRelations, &[], &budget),
        Relation::Unknown
    );
}

/// A pair whose kinds cannot overlap is refuted, with nothing else read.
///
/// The shapes below have no structural rule between them -- a list is not
/// compared to a tuple position by position, a mapping not to either -- so the
/// pair reaches the end of the match, where disjointness answers it: every
/// value of the subject is outside the supertype. Without that reading the
/// pair would go unproven and the set representation would be asked to lower
/// both sides.
#[test]
fn a_pair_that_shares_no_value_is_refuted() {
    let relation = |sub: &Schema, sup: &Schema| {
        let budget = Budget::new(DECISION_BUDGET);
        sub.subtype_relation(sup, &NoLeafRelations, &[], &budget)
    };
    let list_of_int = Schema::list(SeqShape::homogeneous(Schema::Int));
    let tuple_of_two = Schema::tuple(SeqShape::fixed([Schema::Int, Schema::Int]));
    let mapping = Schema::mapping(MapClause {
        key: Schema::Str,
        value: Schema::Int,
    });
    for (sub, sup) in [
        (&list_of_int, &tuple_of_two),
        (&list_of_int, &mapping),
        (&mapping, &list_of_int),
        (&Schema::set(Schema::Int), &list_of_int),
    ] {
        assert_eq!(relation(sub, sup), Relation::Fails, "{sub:?} <= {sup:?}");
    }
    // The reading that keeps it honest: a subject of one kind with no value is
    // below the other kind, not outside it.
    let empty_list = Schema::list(SeqShape::fixed([Schema::Nothing]));
    assert_eq!(relation(&empty_list, &mapping), Relation::Holds);
    // And a pair the rule must not reach: two lists whose elements differ have
    // a rule of their own, and it refutes on the elements rather than on the
    // kinds -- which are the same.
    assert_eq!(
        relation(
            &list_of_int,
            &Schema::list(SeqShape::homogeneous(Schema::Str))
        ),
        Relation::Fails
    );
}

#[test]
fn the_rules_refute_prove_and_decline_these() {
    let relation = |sub: &Schema, sup: &Schema| {
        let budget = Budget::new(DECISION_BUDGET);
        sub.subtype_relation(sup, &NoLeafRelations, &[], &budget)
    };
    let attr = |name: &str, schema: Schema| Schema::AttrRecord {
        fields: vec![attribute(name, schema)].into(),
    };

    // Proven: the region partition, the lattice bounds, reflexivity.
    assert_eq!(relation(&Schema::Bool, &Schema::Int), Relation::Holds);
    assert_eq!(relation(&Schema::Nothing, &Schema::Str), Relation::Holds);
    assert_eq!(relation(&Schema::Str, &Schema::ANYTHING), Relation::Holds);

    // Refuted: two scalars whose regions are disjoint, an arity that cannot
    // match, and an attribute the subject does not carry.
    assert_eq!(relation(&Schema::Str, &Schema::Int), Relation::Fails);
    assert_eq!(
        relation(
            &Schema::tuple(SeqShape::fixed([Schema::Int])),
            &Schema::tuple(SeqShape::fixed([Schema::Int, Schema::Int])),
        ),
        Relation::Fails
    );
    assert_eq!(
        relation(&attr("a", Schema::Int), &attr("b", Schema::Int)),
        Relation::Fails
    );

    // A length that cannot match refutes whatever the elements are *provided
    // the subject has a value*: the refutation is a value of the subject with
    // the wrong number of positions, and a subject that admits none offers no
    // such value. The pair below carries an opaque class no oracle here can
    // decide inhabited, so the arity rule declines. The same pair with elements
    // the core can read refutes on the shapes alone.
    assert_eq!(
        relation(
            &Schema::tuple(SeqShape::fixed([
                Schema::Instance(ClassIx::new(0)),
                Schema::Int,
            ])),
            &Schema::tuple(SeqShape::fixed([Schema::Instance(ClassIx::new(1))])),
        ),
        Relation::Unknown
    );
    assert_eq!(
        relation(
            &Schema::tuple(SeqShape::fixed([Schema::Str, Schema::Int])),
            &Schema::tuple(SeqShape::fixed([Schema::Str])),
        ),
        Relation::Fails
    );
    // The lengths decide before the elements are asked, and the pair below is
    // what says so: a subject the core can read against a supertype whose one
    // position it cannot relate to anything. Comparing position by position
    // would meet the opaque class first and decline; the arities settle it
    // without looking, and the subject has values, so it refutes.
    assert_eq!(
        relation(
            &Schema::tuple(SeqShape::fixed([Schema::Int, Schema::Int])),
            &Schema::tuple(SeqShape::fixed([Schema::Instance(ClassIx::new(1))])),
        ),
        Relation::Fails
    );

    // Declined: a leaf pair only an oracle can relate, and a class beside a
    // literal. `NoLeafRelations` answers neither, and the rules say so rather
    // than reporting a refutation they have not earned.
    assert_eq!(
        relation(
            &Schema::Instance(ClassIx::new(0)),
            &Schema::Instance(ClassIx::new(1)),
        ),
        Relation::Unknown
    );
    assert_eq!(
        relation(&Schema::Literal(ConstIx::new(0)), &Schema::Int),
        Relation::Unknown
    );
    // A required key the supertype declares and the subject's catch-all cannot
    // guarantee present: refuted, because a clause never requires a key. The
    // mapping holds the value with no keys at all, and the record rejects it.
    assert_eq!(
        relation(
            &Schema::mapping(MapClause {
                key: Schema::Str,
                value: Schema::Int,
            }),
            &Schema::record(
                vec![Field {
                    name: "a".into(),
                    schema: Schema::Int,
                    required: true,
                }],
                Openness::Closed,
            ),
        ),
        Relation::Fails
    );
}

/// A subject disjoint from a meet is below that meet's complement.
///
/// `A <= ~B` and `A & B = {}` are one question asked two ways, and the rules
/// answer them alike only if the meet this rule builds is flat: the emptiness
/// rule that decides most meets compares the members of *one* intersection
/// pairwise, so with `B` held as a nested intersection a tuple and the dict
/// inside it would never be compared. Built through the meet constructor, the
/// members are flattened into one list and the pair meets.
#[test]
fn a_subject_disjoint_from_a_meet_is_below_its_complement() {
    let record = Schema::record(
        vec![Field {
            name: "a".into(),
            schema: Schema::Int,
            required: true,
        }],
        Openness::Closed,
    );
    let dicts = Schema::mapping(MapClause {
        key: Schema::Str,
        value: Schema::Int,
    });
    let inner = Schema::meet([dicts, record.complement()]);
    let tuples = Schema::tuple(SeqShape::fixed([Schema::Int, Schema::Str]));
    // The meet is empty, so the inclusion holds; both readings must say so.
    assert!(Schema::meet([tuples.clone(), inner.clone()]).is_empty());
    assert!(tuples.is_subtype_of(&inner.complement()));
}

/// A pool where the index is the value, except that two indices hold one.
///
/// The duplicate is the whole point. An oracle whose every index holds a
/// different value cannot tell a rule that reads a *set of indices* from one
/// that reads a set of **values**, so the difference the literal oracle exists
/// for is invisible to it -- and a rule refuting a membership by index alone
/// would pass every property written over such a pool.
struct Values;

impl Values {
    /// The value at an index: its own number, except that the last index of the
    /// three below repeats the first.
    fn at(index: ConstIx) -> Option<usize> {
        match index.get() {
            0..=2 => Some(index.get()),
            3 => Some(0),
            _ => None,
        }
    }
}

impl Constants for Values {}

impl LeafRelations for Values {
    fn leaf_subtype(&self, _sub: &Schema, _sup: &Schema) -> Option<bool> {
        None
    }

    fn literals_disjoint(&self, left: ConstIx, right: ConstIx) -> Option<bool> {
        Some(Values::at(left)? != Values::at(right)?)
    }

    fn literal_sets_disjoint(&self, left: &[ConstIx], right: &[ConstIx]) -> Option<bool> {
        let read = |set: &[ConstIx]| {
            set.iter()
                .map(|index| Values::at(*index))
                .collect::<Option<Vec<_>>>()
        };
        let (left, right) = (read(left)?, read(right)?);
        Some(!left.iter().any(|value| right.contains(value)))
    }
}

/// A table of literals against another, decided as the two sets they denote.
///
/// The relation asked here is the rules' alone: the descriptor decides these
/// too, on a table small enough for it to hold, and asking through the public
/// relation would report a right answer for the other reason.
fn table_relation(subject: &[usize], supertype: &[usize], oracle: &dyn LeafRelations) -> Relation {
    let table = |indices: &[usize]| {
        Schema::union(
            indices
                .iter()
                .map(|index| Schema::Literal(ConstIx::new(*index))),
        )
    };
    let (subject, supertype) = (table(subject), table(supertype));
    let budget = Budget::new(DECISION_BUDGET);
    subject.subtype_relation(&supertype, oracle, &[], &budget)
}

/// Every constant found is a proof, and one found nowhere is a refutation.
///
/// The refutation is what a shape rule cannot give: a union of literals is a
/// *finite set*, so a constant of the subject that is in no member of the
/// supertype is a value in one and outside the other, which is the whole of
/// what refuting an inclusion means.
#[test]
fn a_table_of_literals_is_decided_as_the_set_it_denotes() {
    assert_eq!(
        table_relation(&[0, 1], &[0, 1, 2], &Values),
        Relation::Holds
    );
    assert_eq!(table_relation(&[0, 1], &[0, 1], &Values), Relation::Holds);
    assert_eq!(table_relation(&[0, 2], &[0, 1], &Values), Relation::Fails);
    assert_eq!(table_relation(&[2], &[0, 1], &Values), Relation::Fails);
}

/// A table met with complements of tables, the term a record's tag narrows to.
fn table_minus(kept: &[usize], taken: &[&[usize]]) -> Schema {
    let table = |indices: &[usize]| {
        Schema::union(
            indices
                .iter()
                .map(|index| Schema::Literal(ConstIx::new(*index))),
        )
    };
    Schema::meet(
        core::iter::once(table(kept))
            .chain(taken.iter().map(|indices| table(indices).complement())),
    )
}

/// A table minus constants is the set it leaves, decided as a set.
///
/// Every constant a taken table holds by index is out of it, and every other
/// one the oracle reads as a value apart from the taken tables is in it: so
/// the meet is below a table holding what is left, refuted by one that misses
/// a constant left, and empty where every constant is taken.
#[test]
fn a_table_minus_constants_is_the_set_it_leaves() {
    let relation = |subject: &Schema, supertype: &[usize]| {
        let supertype = Schema::union(
            supertype
                .iter()
                .map(|index| Schema::Literal(ConstIx::new(*index))),
        );
        let budget = Budget::new(DECISION_BUDGET);
        subject.subtype_relation(&supertype, &Values, &[], &budget)
    };
    let left = table_minus(&[0, 1, 2], &[&[0]]);
    assert_eq!(relation(&left, &[1, 2]), Relation::Holds);
    assert_eq!(
        relation(&left, &[1]),
        Relation::Fails,
        "2 is left, and not in `1`"
    );
    assert_eq!(
        table_minus(&[0, 1, 2], &[&[0], &[1], &[2]]).verdict_under(&Values),
        Verdict::Empty
    );
    assert_eq!(
        table_minus(&[0, 1, 2], &[&[0], &[1]]).verdict_under(&Values),
        Verdict::Inhabited
    );
    // Two tables kept are the constants both hold.
    let both = Schema::meet([
        Schema::union([
            Schema::Literal(ConstIx::new(0)),
            Schema::Literal(ConstIx::new(1)),
        ]),
        Schema::union([
            Schema::Literal(ConstIx::new(1)),
            Schema::Literal(ConstIx::new(2)),
        ]),
    ]);
    assert_eq!(relation(&both, &[1]), Relation::Holds);
}

/// A constant taken under another index is not read as kept.
///
/// Index 3 is the value at index 0 (`Values`), so `{0, 1} minus {3}` is `{1}`
/// -- and reading by index alone would keep `0` and refute the meet below
/// `{1}` on it. The rule keeps a constant only where the oracle says it is
/// apart from every taken table, so the pair declines rather than refutes,
/// and the meet that takes its last constant that way is not read inhabited.
#[test]
fn a_constant_taken_under_another_index_is_not_read_as_kept() {
    let budget = Budget::new(DECISION_BUDGET);
    assert_ne!(
        table_minus(&[0, 1], &[&[3]]).subtype_relation(
            &Schema::Literal(ConstIx::new(1)),
            &Values,
            &[],
            &budget,
        ),
        Relation::Fails
    );
    assert_ne!(
        table_minus(&[0], &[&[3]]).verdict_under(&Values),
        Verdict::Inhabited
    );
}

/// Deciding one table against another is a walk of two lists, not a product of
/// their members.
///
/// The *answers* below are reachable without this rule: the union arms walk
/// member against member and reach the same verdicts, and the set
/// representation reaches them too. What the rule is for is the work -- the
/// product is a decision step per pair, which is what made a ten-thousand
/// member table take a tenth of a second -- so what pins it is a step count,
/// which is the quantity the bound is about and the same number on every
/// machine, where a wall clock is neither.
///
/// Stated as a property rather than as a ceiling: the work of deciding a table
/// against a wider one does not grow with either width. A rule that walked the
/// members would double when the table doubles.
#[test]
fn a_table_is_decided_without_the_work_growing_with_it() {
    /// An oracle that reads a *set* of constants at once, which is the question
    /// the rule asks when it refutes: the index is the value, so two sets are
    /// disjoint when they share no index.
    struct Sets;
    impl Constants for Sets {}
    impl LeafRelations for Sets {
        fn leaf_subtype(&self, _: &Schema, _: &Schema) -> Option<bool> {
            None
        }
        fn literals_disjoint(&self, left: ConstIx, right: ConstIx) -> Option<bool> {
            Some(left != right)
        }
        fn literal_sets_disjoint(&self, left: &[ConstIx], right: &[ConstIx]) -> Option<bool> {
            Some(!left.iter().any(|index| right.contains(index)))
        }
    }

    let table = |n: usize, from: usize| {
        Schema::union((0..n).map(|index| Schema::Literal(ConstIx::new(from + index))))
    };
    let proof = |n: usize| table(n, 0).subtype_steps(&table(2 * n, 0));
    assert_eq!(
        proof(32),
        proof(64),
        "the proof walks the members rather than looking them up"
    );
    assert_eq!(
        proof(64),
        proof(256),
        "the proof walks the members rather than looking them up"
    );

    // A single constant is a table of one, and is read as one: the subject
    // here is the bare literal the constructor leaves rather than a union of
    // it, and looking it up in the wide table is the same walk of two lists.
    let one = |n: usize| Schema::Literal(ConstIx::new(0)).subtype_steps(&table(n, 0));
    assert_eq!(
        one(32),
        one(64),
        "a constant is looked up in the table rather than compared to each member"
    );
    assert_eq!(one(64), one(256));
    // One step, which is the query itself: the lookup answers before any rule
    // is asked. A constant the rule does not read as a table of one is
    // answered by the union rule instead, which costs a step more.
    assert_eq!(one(256), 1, "the lookup is the whole of the query");

    let refutation = |n: usize| table(n, 0).subtype_steps_under(&table(n, 1_000), &Sets);
    assert_eq!(
        refutation(32),
        refutation(64),
        "the refutation asks the oracle about the two sets, once"
    );
    assert_eq!(refutation(64), refutation(256));
    // And the refutation is the answer, not a decline the descriptor would have
    // to settle: every constant of the subject is outside the supertype.
    let budget = Budget::new(DECISION_BUDGET);
    assert_eq!(
        table(64, 0).subtype_relation(&table(64, 1_000), &Sets, &[], &budget),
        Relation::Fails
    );
}

/// A constant the subject holds and the supertype spells at another index is
/// not missing, and the rule that reads the two lists by index does not say it
/// is. Index three holds the value of index zero.
#[test]
fn a_constant_spelled_at_another_index_is_not_a_refutation() {
    assert_ne!(table_relation(&[3], &[0, 1], &Values), Relation::Fails);
    assert_ne!(table_relation(&[0, 3], &[0, 1], &Values), Relation::Fails);
}

/// Without an oracle the core cannot read a constant, so a member found nowhere
/// is not a refutation: two indices may hold one value, and the rules say only
/// what they can prove.
#[test]
fn a_table_without_an_oracle_proves_and_does_not_refute() {
    assert_eq!(
        table_relation(&[0, 1], &[0, 1, 2], &NoLeafRelations),
        Relation::Holds
    );
    assert_ne!(
        table_relation(&[2], &[0, 1], &NoLeafRelations),
        Relation::Fails
    );
}

/// A union a caller built by hand is not in the canonical order, and reading an
/// unordered list as a set answers by where a member happens to sit. Such a
/// union keeps the member walk it had, which decides the inclusion the slow way
/// and gets it right.
#[test]
fn an_unordered_union_of_literals_is_not_read_as_a_set() {
    let raw = |indices: &[usize]| {
        Schema::Union(
            indices
                .iter()
                .map(|index| Schema::Literal(ConstIx::new(*index)))
                .collect::<Vec<_>>()
                .into(),
        )
    };
    // The list the constructor would order as [0, 1, 2], written backwards. The
    // subject is in it, so the inclusion holds however the list is read -- and
    // a binary search over it would look at the middle, find 1, and go the
    // wrong way for 2.
    let backwards = raw(&[2, 1, 0]);
    assert_eq!(
        finite_set(&backwards),
        None,
        "an unordered list is not a set"
    );
    let budget = Budget::new(DECISION_BUDGET);
    assert_eq!(
        Schema::Literal(ConstIx::new(2)).subtype_relation(&backwards, &Values, &[], &budget),
        Relation::Holds
    );
}

// THEORY: a-constant-is-the-values-equal-to-it
/// A literal denotes the values equal to its constant, which for a constant
/// that does not equal itself is none of them. The oracle answers it as the
/// question it has: a singleton disjoint from itself is the empty set.
#[test]
fn a_constant_that_does_not_equal_itself_denotes_no_value() {
    /// A pool of one constant, which is not equal to itself.
    struct NotAValue;
    impl Constants for NotAValue {}
    impl LeafRelations for NotAValue {
        fn leaf_subtype(&self, _sub: &Schema, _sup: &Schema) -> Option<bool> {
            None
        }
        fn literals_disjoint(&self, _left: ConstIx, _right: ConstIx) -> Option<bool> {
            Some(true)
        }
    }
    let verdict = |oracle: &dyn LeafRelations| {
        Schema::Literal(ConstIx::new(0)).verdict_rec(&mut Cx::new(
            oracle,
            &[],
            &Budget::new(DECISION_BUDGET),
        ))
    };
    assert_eq!(verdict(&NotAValue), Verdict::Empty);
    assert_eq!(verdict(&Values), Verdict::Inhabited);
    let literal = Schema::Literal(ConstIx::new(0));
    // The empty set is below every set, and a refutation over it is not one.
    assert!(literal.is_subtype_of_under(&Schema::Str, &NotAValue, &[]));
}

/// A meet holding a table of constants reads a complement member through its
/// inner set where the oracle walks that and not the complement: the walk's
/// answer under a complement is the inner answer negated. `None` beside the
/// complement of `None`'s kind is empty to an oracle that declines every
/// complement, as it is to one that walks them.
#[test]
fn a_constant_is_read_under_a_complement_through_its_inner_set() {
    /// [`Walked`], declining every walk under a complement.
    struct NoComplements(Walked);
    impl Constants for NoComplements {}
    impl LeafRelations for NoComplements {
        fn leaf_subtype(&self, sub: &Schema, sup: &Schema) -> Option<bool> {
            if matches!(sup, Schema::Complement(_)) {
                return None;
            }
            self.0.leaf_subtype(sub, sup)
        }
        fn literals_disjoint(&self, left: ConstIx, right: ConstIx) -> Option<bool> {
            self.0.literals_disjoint(left, right)
        }
        fn constant_is_alone(&self, constant: ConstIx) -> bool {
            self.0.constant_is_alone(constant)
        }
        fn equal_values_read_alike(&self, constant: ConstIx) -> bool {
            self.0.equal_values_read_alike(constant)
        }
    }
    let none = Schema::Literal(ConstIx::new(4));
    let meet = Schema::Intersection(
        vec![
            Schema::Union(vec![none.clone(), none].into()),
            Schema::Complement(Arc::new(Schema::NoneType)),
            Schema::Complement(Arc::new(Schema::Str)),
        ]
        .into(),
    );
    let verdict = |oracle: &dyn LeafRelations| {
        meet.verdict_rec(&mut Cx::new(oracle, &[], &Budget::new(DECISION_BUDGET)))
    };
    assert_eq!(verdict(&Walked::new()), Verdict::Empty);
    assert_eq!(verdict(&NoComplements(Walked::new())), Verdict::Empty);
}

/// A literal whose constant's equality the oracle does not trust is read by its
/// walk: the constant is a value of its literal where the membership walk of
/// the literal admits it, and a refutation over the literal stands on that
/// value. A walk that refuses the constant, or stops on it, proves neither.
#[test]
fn a_literal_holds_its_constant_where_its_walk_admits_it() {
    /// One constant whose equality is not trusted, whose own literal's walk
    /// answers `.0`, and which no value of `nothing` is.
    struct Untrusted(Option<bool>);
    impl Constants for Untrusted {}
    impl LeafRelations for Untrusted {
        fn leaf_subtype(&self, sub: &Schema, sup: &Schema) -> Option<bool> {
            match (sub, sup) {
                (Schema::Literal(_), Schema::Literal(_)) => self.0,
                (Schema::Literal(_), Schema::Nothing) => Some(false),
                _ => None,
            }
        }
        fn literals_disjoint(&self, _left: ConstIx, _right: ConstIx) -> Option<bool> {
            None
        }
    }
    let literal = Schema::Literal(ConstIx::new(0));
    let verdict = |oracle: &dyn LeafRelations| {
        literal.verdict_rec(&mut Cx::new(oracle, &[], &Budget::new(DECISION_BUDGET)))
    };
    assert_eq!(verdict(&Untrusted(Some(true))), Verdict::Inhabited);
    assert_eq!(verdict(&Untrusted(Some(false))), Verdict::Unknown);
    assert_eq!(verdict(&Untrusted(None)), Verdict::Unknown);
    let below_nothing =
        |oracle: &dyn LeafRelations| literal.subtype_relation_under(&Schema::Nothing, oracle, &[]);
    assert_eq!(below_nothing(&Untrusted(Some(true))), Relation::Fails);
    assert_eq!(below_nothing(&Untrusted(Some(false))), Relation::Unknown);
    assert_eq!(below_nothing(&Untrusted(None)), Relation::Unknown);
}

/// A schema the rules prove **inhabited** is not lowered.
///
/// The descriptor is the second reading of one question, asked where the rules
/// reach neither answer. A proof of inhabitation is an answer: a value of the
/// schema is a value of it, and a sound second reading cannot say otherwise --
/// so asking is work that cannot change a verdict, and a lowering determinizes
/// automata and takes products to do it.
///
/// The instrument is the pool: a lowering reads every constant it meets, so a
/// pool nobody asked is a lowering that did not happen.
#[test]
fn a_schema_proven_inhabited_is_not_lowered() {
    /// A pool that counts what it is asked, and holds one constant that is a
    /// value -- enough for the rules to prove the record inhabited.
    struct Counted(Cell<usize>);

    impl Constants for Counted {
        fn constant(&self, _index: ConstIx) -> Option<Operand> {
            self.0.set(self.0.get() + 1);
            None
        }

        fn operand(&self, _index: OperandIx) -> Option<Operand> {
            self.0.set(self.0.get() + 1);
            None
        }

        fn class(&self, _index: ClassIx) -> Option<Class> {
            self.0.set(self.0.get() + 1);
            None
        }
    }

    impl LeafRelations for Counted {
        fn leaf_subtype(&self, _sub: &Schema, _sup: &Schema) -> Option<bool> {
            None
        }

        fn literals_disjoint(&self, _left: ConstIx, _right: ConstIx) -> Option<bool> {
            Some(false)
        }
    }

    let record = Schema::record(
        vec![Field {
            name: "leaf".into(),
            schema: Schema::Literal(ConstIx::new(0)),
            required: true,
        }],
        Openness::Closed,
    );
    let pool = Counted(Cell::new(0));
    assert!(
        !record.is_empty_with(&pool, &[]),
        "the record holds a value"
    );
    assert_eq!(
        pool.0.get(),
        0,
        "the descriptor was asked to overturn a proof of inhabitation"
    );

    // And the schema the rules cannot read is still asked about, which is what
    // makes the reading above a saving rather than a narrowing.
    let opaque = Schema::Instance(ClassIx::new(0));
    let pool = Counted(Cell::new(0));
    assert!(!opaque.is_empty_with(&pool, &[]));
    assert!(
        pool.0.get() > 0,
        "an unknown verdict left the descriptor unasked"
    );
}

/// The field cache answers the goal it was asked and not one beside it.
///
/// A record whose fields repeat a schema asks one goal per field, and the rule
/// remembers the last pair to answer it once. Both halves of that pair are the
/// goal: a subject field equal to the last one says nothing about the relation
/// when the supertype's field is a different schema, and a cache reading one
/// side would report the second field decided by the first.
#[test]
fn the_field_cache_reads_both_halves_of_the_goal() {
    let record = |fields: Vec<(&str, Schema)>| {
        Schema::record(
            fields
                .into_iter()
                .map(|(name, schema)| Field {
                    name: name.into(),
                    schema,
                    required: true,
                })
                .collect(),
            Openness::Closed,
        )
    };
    // Two fields of one schema, against two fields of two: the first pair holds
    // and the second does not, so the record does not.
    let subject = record(vec![("a", Schema::Int), ("b", Schema::Int)]);
    let mixed = record(vec![("a", Schema::Int), ("b", Schema::Str)]);
    assert!(!structural(&subject, &mixed));
    assert!(!subject.is_subtype_of(&mixed));
    // And the shape the cache exists for still decides: one goal, twice.
    let wider = record(vec![
        ("a", Schema::union([Schema::Int, Schema::Str])),
        ("b", Schema::union([Schema::Int, Schema::Str])),
    ]);
    assert!(structural(&subject, &wider));
    // The other side of the same reading: the supertype's fields repeat and the
    // subject's do not, so the second field is a goal of its own.
    let mixed_subject = record(vec![("a", Schema::Int), ("b", Schema::NoneType)]);
    assert!(!structural(&mixed_subject, &wider));
}

/// The position cache answers the goal it was asked, as the field cache does.
///
/// A tuple whose positions repeat a schema asks one goal per position, and the
/// rule remembers the last pair to answer it once. A position whose element
/// equals the last one says nothing where the other side's element differs, and
/// a cache that read the question as answered would report the second position
/// decided by the first.
#[test]
fn the_position_cache_reads_both_halves_of_the_goal() {
    let tuple = |elements: Vec<Schema>| Schema::tuple(SeqShape::fixed(elements));
    // Two positions of one schema, against two positions of two: the first
    // aligns and the second does not, so the tuple does not.
    let subject = tuple(vec![Schema::Int, Schema::Int]);
    let mixed = tuple(vec![Schema::Int, Schema::Str]);
    assert!(!structural(&subject, &mixed));
    assert!(!subject.is_subtype_of(&mixed));
    // The shape the cache exists for decides: one goal, twice.
    let wider = tuple(vec![
        Schema::union([Schema::Int, Schema::Str]),
        Schema::union([Schema::Int, Schema::Str]),
    ]);
    assert!(structural(&subject, &wider));
    // And the other side: the supertype's positions repeat and the subject's do
    // not, so the second position is a goal of its own.
    assert!(!structural(
        &tuple(vec![Schema::Int, Schema::NoneType]),
        &wider
    ));
    // A repeated tail is the same question past the prefix, so a prefix element
    // equal to the last one does not answer for the tail either.
    let by_tail = Schema::tuple(SeqShape::prefix_tail(vec![Schema::Int], Schema::Str));
    assert!(!structural(
        &tuple(vec![Schema::Int, Schema::Int]),
        &by_tail
    ));
}

/// Two records differing only in the order of their fields decide alike.
///
/// The conjunction over a record's fields is a fold, and reading the first
/// answer that is not a proof would make the pair's answer depend on which
/// field the canonical order happens to put first: a field the rules decline,
/// sorted ahead of the refutation, would end the fold at *unknown* and send the
/// pair to the set representation. The refutation is the same one either way
/// -- a required key the subject does not declare -- so the two orders would
/// differ in cost by two orders of magnitude and, at the boundary, in nothing
/// else.
///
/// The subject here declares no required field, so it holds a value shallowly
/// and the guard believes what the fold reports. With the fold reading the
/// first non-proof again, the declining order answers `Unknown` and the row
/// fails.
#[test]
fn a_record_decides_the_same_whichever_field_sorts_first() {
    // A class the oracle cannot read, so a field carrying it declines.
    let opaque = Schema::Instance(ClassIx::new(0));
    let listed = Schema::list(SeqShape::homogeneous(Schema::Int));
    let relation = |sub: &Schema, sup: &Schema| {
        let budget = Budget::new(DECISION_BUDGET);
        sub.subtype_relation(sup, &NoLeafRelations, &[], &budget)
    };

    // `left` sorts first and declines; `zz` is the required key that refutes.
    let declines_first = relation(
        &closed(vec![field("left", opaque.clone(), false)]),
        &closed(vec![
            field("left", listed.clone(), false),
            field("zz", Schema::Int, true),
        ]),
    );
    // The same pair with the two names swapped, so the refutation sorts first.
    let refutes_first = relation(
        &closed(vec![field("zz", opaque, false)]),
        &closed(vec![
            field("aa", Schema::Int, true),
            field("zz", listed, false),
        ]),
    );

    assert_eq!(refutes_first, Relation::Fails);
    assert_eq!(declines_first, Relation::Fails);
}

/// A sequence whose length is at most zero is the empty sequence alone, and a
/// sequence shape is refuted past a supertype's maximum length.
///
/// `list[None]` bounded to length zero is `[]`, which every list of no prefix
/// holds, whatever its element -- the step over floats below is one no rule
/// reads. And `list[int]` holds `[0, 0]`, which `MaxLen(1)` refuses whatever
/// the base it bounds; a list of an element no value has is `[]` alone, and is
/// not refuted so.
#[test]
fn a_length_is_read_off_a_sequence_shape_at_both_ends() {
    let relation = |sub: &Schema, sup: &Schema| {
        let budget = Budget::new(DECISION_BUDGET);
        sub.subtype_relation(sup, &NoLeafRelations, &[], &budget)
    };
    let list_of = |element: Schema| Schema::list(SeqShape::homogeneous(element));
    let refine = |base: Schema, constraints: Vec<Constraint>| Schema::Refine {
        base: Arc::new(base),
        constraints: constraints.into(),
    };
    let float_step = refine(
        Schema::Float,
        vec![Constraint::MultipleOf(OperandIx::new(0))],
    );
    let empty = refine(
        list_of(Schema::NoneType),
        vec![Constraint::MinLen(0), Constraint::MaxLen(0)],
    );
    assert_eq!(
        relation(&empty, &list_of(float_step.clone())),
        Relation::Holds
    );
    assert_eq!(
        relation(&empty, &Schema::union([list_of(Schema::Int), Schema::Str])),
        Relation::Holds
    );
    assert_eq!(
        relation(
            &empty,
            &refine(list_of(float_step.clone()), vec![Constraint::MaxLen(3)])
        ),
        Relation::Holds,
        "a bound that admits zero keeps the empty list"
    );
    assert_ne!(
        relation(
            &empty,
            &refine(list_of(float_step.clone()), vec![Constraint::MinLen(1)])
        ),
        Relation::Holds,
        "a minimum of one leaves the empty list out"
    );
    assert_ne!(
        relation(
            &empty,
            &Schema::tuple(SeqShape::homogeneous(Schema::ANYTHING))
        ),
        Relation::Holds,
        "a list is no tuple"
    );

    let at_most_one = refine(list_of(Schema::Int), vec![Constraint::MaxLen(1)]);
    assert_eq!(
        relation(&list_of(Schema::Int), &at_most_one),
        Relation::Fails
    );
    let integer = Schema::union([Schema::Int, float_step]);
    assert_eq!(
        relation(
            &list_of(integer.clone()),
            &refine(list_of(integer), vec![Constraint::MaxLen(1)])
        ),
        Relation::Fails
    );
    assert_ne!(
        relation(&list_of(Schema::Nothing), &at_most_one),
        Relation::Fails
    );
}

/// A meet of sequences each holding the empty one holds it, with no element
/// read.
///
/// `RI = int | list[RI]`: `[] & RI` holds `[]`, the branch `list[RI]` met with
/// `[]` reading as the empty list whatever `RI` is; and `t = [] & list[t]` holds
/// `[]` though `t`, resolved, reads as empty inside its own body. A member
/// with a prefix holds no empty sequence, and the reading leaves the meet to the
/// others.
#[test]
fn a_meet_of_sequences_holding_the_empty_one_holds_it() {
    let verdict = |schema: &Schema, defs: &[Schema]| {
        let budget = Budget::new(DECISION_BUDGET);
        schema.verdict_rec(&mut Cx::new(&NoLeafRelations, defs, &budget))
    };
    let empty = Schema::list(SeqShape::fixed([]));
    let t = Schema::Ref(DefIx::new(0));
    let list_of_t = Schema::list(SeqShape::homogeneous(t.clone()));

    let ri = vec![Schema::Union(vec![Schema::Int, list_of_t.clone()].into())];
    let meet = Schema::Intersection(vec![empty.clone(), t.clone()].into());
    assert_eq!(verdict(&meet, &ri), Verdict::Inhabited);

    let itself = vec![Schema::Intersection(
        vec![empty.clone(), list_of_t.clone()].into(),
    )];
    assert_eq!(verdict(&t, &itself), Verdict::Inhabited);

    let a_pair = Schema::list(SeqShape::fixed([Schema::Int, Schema::Int]));
    let prefixed = Schema::Intersection(vec![empty, a_pair].into());
    assert_ne!(verdict(&prefixed, &[]), Verdict::Inhabited);
}

/// A subject whose regions are exact is refuted by a bound on the other side.
///
/// The scalar rule decides a pair only where both region sets are known, and a
/// container's is not: `list[int]` is a proper part of the lists, so it earns
/// no region. A container has a *kind*, though, and a kind bounds the regions
/// its values occupy -- so a subject whose regions are exact and reach outside
/// that bound holds a value the supertype rejects. `¬int` is every region but
/// two, and a list is one of them.
///
/// The bound is the regions a kind *admits* rather than its own, which is what
/// keeps `bool` inside a bounded `int`: `bool` subclasses `int`, so the pair
/// has every value it needs and refuting it would be wrong.
#[test]
fn a_region_outside_a_kind_bound_refutes() {
    let not_int = Schema::complement(Schema::Int);
    let listed = Schema::list(SeqShape::homogeneous(Schema::Int));
    let relation = |sub: &Schema, sup: &Schema| {
        let budget = Budget::new(DECISION_BUDGET);
        sub.subtype_relation(sup, &NoLeafRelations, &[], &budget)
    };

    // Every region but two, against a kind that is one of them.
    assert_eq!(relation(&not_int, &listed), Relation::Fails);
    assert_eq!(relation(&not_int, &closed(vec![])), Relation::Fails);
    // A scalar supertype is the rule the region pair already decided, and it
    // answers the same: this adds a reading, it does not replace one.
    assert_eq!(relation(&not_int, &Schema::Str), Relation::Fails);
    // A meet of complements is exact in its regions and is no complement, so
    // the reading of a kind held whole, which reads the universe and a
    // complement, passes it by: `¬int ∧ ¬str` holds `None`, which no list is,
    // and this is the reading that names it.
    let neither = Schema::meet([
        Schema::complement(Schema::Int),
        Schema::complement(Schema::Str),
    ]);
    assert!(
        matches!(neither, Schema::Intersection(_)),
        "the meet is not folded to a complement"
    );
    assert_eq!(relation(&neither, &listed), Relation::Fails);

    // `bool` is an `int`, so a schema whose values are integers holds every
    // boolean. The kind's own region would refuse this pair; the regions it
    // admits do not. A refinement is the shape that reaches the reading: it
    // carries its base's kind and earns no region of its own.
    let bounded = Schema::Refine {
        base: Arc::new(Schema::Int),
        constraints: vec![Constraint::MultipleOf(OperandIx::new(0))].into(),
    };
    assert_eq!(
        bounded.region_set(),
        Regions::Unknown,
        "the rule is reached"
    );
    assert_ne!(relation(&Schema::Bool, &bounded), Relation::Fails);

    // And a subject with no exact region set has nothing to spill: a list
    // against a class the oracle cannot read still declines, where the
    // disjointness reading beside this one also has no answer.
    let opaque = Schema::Instance(ClassIx::new(0));
    assert_eq!(relation(&listed, &opaque), Relation::Unknown);
}

/// A reference under a union carries its definition's refutation.
///
/// A reference denotes exactly its definition, so a definition holding a value
/// the union rejects names a value of the reference outside it. The arm for a
/// non-union supertype reads the reduction that way, and so does the union
/// arm: reading it for its proof alone would drop the refutation and cost every
/// recursive schema against a scalar union a trip to the set representation.
///
/// The refutation cannot come from the coinductive hypothesis: a goal on the
/// trail answers `Holds`, never `Fails`.
#[test]
fn a_reference_under_a_union_carries_its_refutation() {
    // A recursive record: `{value: int, next?: <self>}`.
    let defs = vec![closed(vec![
        field("value", Schema::Int, true),
        field("next", Schema::Ref(DefIx::new(0)), false),
    ])];
    let node = Schema::Ref(DefIx::new(0));
    let relation = |sup: &Schema| {
        let budget = Budget::new(DECISION_BUDGET);
        node.subtype_relation(sup, &NoLeafRelations, &defs, &budget)
    };

    // A record is no scalar, so every branch of the union rejects it.
    assert_eq!(
        relation(&Schema::union([Schema::Int, Schema::Str])),
        Relation::Fails
    );
    assert_eq!(
        relation(&Schema::union([Schema::Int, Schema::NoneType])),
        Relation::Fails
    );
    // And the proof is unchanged where the definition lands in a branch.
    assert_eq!(
        relation(&Schema::union([Schema::Int, defs[0].clone()])),
        Relation::Holds
    );
}

/// An oracle over a fixed pool of numbers, so the integer-bound reading can be
/// driven without an interpreter.
///
/// Index 0 is `0`, index 1 is `10`, index 2 is `0.5`, index 3 is infinity. The
/// third is the bound that lies strictly between two integers and the fourth is
/// the one no arithmetic places on the line, which is where the binding's own
/// answer raises and becomes a decline.
struct Numbers;
impl Constants for Numbers {}

impl Numbers {
    const POOL: [f64; 4] = [0.0, 10.0, 0.5, f64::INFINITY];

    fn value(at: OperandIx) -> Option<f64> {
        Numbers::POOL
            .get(at.get())
            .copied()
            .filter(|n| n.is_finite())
    }
}

impl LeafRelations for Numbers {
    fn leaf_subtype(&self, _: &Schema, _: &Schema) -> Option<bool> {
        None
    }

    fn compare(&self, a: OperandIx, b: OperandIx) -> Option<core::cmp::Ordering> {
        Numbers::value(a)?.partial_cmp(&Numbers::value(b)?)
    }

    fn no_int_between(
        &self,
        lo: OperandIx,
        lo_strict: bool,
        hi: OperandIx,
        hi_strict: bool,
    ) -> Option<bool> {
        let (lo, hi) = (Numbers::value(lo)?, Numbers::value(hi)?);
        let least = if lo_strict {
            (lo + 1.0).floor()
        } else {
            lo.ceil()
        };
        let greatest = if hi_strict {
            (hi - 1.0).ceil()
        } else {
            hi.floor()
        };
        Some(least > greatest)
    }
}

/// A bound over the integers is met by an integer the oracle names.
///
/// The question is the one the oracle already answers for emptiness -- whether
/// an integer lies between two bounds -- read for its other answer: a `false`
/// there is a value of the refinement. One bound is the degenerate interval on
/// the bound itself, because the integers are unbounded the other way.
///
/// The refusals are the point of the row. A bound the oracle cannot place on
/// the integer line declines rather than guessing, and so does a constraint
/// that is not an order bound at all.
#[test]
fn a_bound_over_the_integers_has_a_value_where_the_oracle_names_one() {
    let bounded = |constraints: Vec<Constraint>| Schema::Refine {
        base: Arc::new(Schema::Int),
        constraints: constraints.into(),
    };
    let at = OperandIx::new;
    let verdict = |schema: &Schema| schema.verdict_under(&Numbers);

    assert_eq!(verdict(&bounded(Vec::new())), Verdict::Inhabited);
    assert_eq!(
        verdict(&bounded(vec![Constraint::Ge(at(0))])),
        Verdict::Inhabited
    );
    assert_eq!(
        verdict(&bounded(vec![Constraint::Gt(at(0))])),
        Verdict::Inhabited
    );
    assert_eq!(
        verdict(&bounded(vec![Constraint::Le(at(0))])),
        Verdict::Inhabited
    );
    assert_eq!(
        verdict(&bounded(vec![Constraint::Ge(at(0)), Constraint::Le(at(1))])),
        Verdict::Inhabited
    );

    // A bound strictly between two integers has values and this cannot name
    // one, which is the miss the question is worth having.
    assert_eq!(
        verdict(&bounded(vec![Constraint::Ge(at(2))])),
        Verdict::Unknown
    );
    // A constraint that is not an order bound narrows by something unreadable.
    assert_eq!(
        verdict(&bounded(vec![Constraint::MultipleOf(at(0))])),
        Verdict::Unknown
    );
    assert_eq!(
        verdict(&bounded(vec![Constraint::Lt(at(1))])),
        Verdict::Inhabited
    );

    // Two bounds on one side: the *tighter* is the one that decides, and
    // keeping the looser would name a value the tighter excludes. Index 2 is
    // the bound off the integer line, so which one is kept is visible, and the
    // two orders are both drawn because the fold reads them one at a time.
    assert_eq!(
        verdict(&bounded(vec![Constraint::Ge(at(0)), Constraint::Ge(at(2))])),
        Verdict::Unknown,
        "the tighter lower bound is the one off the line"
    );
    assert_eq!(
        verdict(&bounded(vec![Constraint::Ge(at(2)), Constraint::Ge(at(0))])),
        Verdict::Unknown
    );
    assert_eq!(
        verdict(&bounded(vec![Constraint::Le(at(1)), Constraint::Le(at(2))])),
        Verdict::Unknown,
        "the tighter upper bound is the one off the line"
    );
    assert_eq!(
        verdict(&bounded(vec![Constraint::Le(at(2)), Constraint::Le(at(1))])),
        Verdict::Unknown
    );

    // Two bounds on one side the oracle *can* order leave a value named: the
    // tighter of the two is an integer, so the refinement has one.
    assert_eq!(
        verdict(&bounded(vec![Constraint::Ge(at(0)), Constraint::Ge(at(1))])),
        Verdict::Inhabited,
        "two comparable lower bounds still name the tighter one's value"
    );
    // And one pair the oracle cannot order takes the answer away, even though
    // the bound that is kept is an integer: which of the two is tighter was
    // never settled, so naming a value under either would be a guess.
    assert_eq!(
        verdict(&bounded(vec![Constraint::Ge(at(0)), Constraint::Ge(at(3))])),
        Verdict::Unknown,
        "a comparison the oracle declines takes the value away"
    );

    // Two bounds of equal value, one strict: the strict one holds, and the
    // interval it leaves has no integer in it -- which the emptiness half of
    // the same fold reads as empty rather than as a value.
    assert_eq!(
        verdict(&bounded(vec![
            Constraint::Ge(at(0)),
            Constraint::Gt(at(0)),
            Constraint::Le(at(0)),
        ])),
        Verdict::Empty,
        "a strict bound beside an equal loose one is the one that holds"
    );
}

/// The core alone neither names an integer under an order bound nor proves
/// there is none.
///
/// `no_int_between` is read both ways: `Some(true)` empties an integer
/// refinement and `Some(false)` names a value of one. `NoLeafRelations` places
/// no operand on the integer line, and an operand it cannot read may be
/// anything: a default of `Some(false)` names a value under `Ge(inf)`, which
/// holds none, and one of `Some(true)` empties `Ge(0)` with `Le(10)`, which
/// holds eleven integers. So a bounded `int` stays unknown without an oracle,
/// on one bound or on two.
#[test]
fn the_core_alone_decides_no_order_bound_over_the_integers() {
    let bounded = |constraints: Vec<Constraint>| Schema::Refine {
        base: Arc::new(Schema::Int),
        constraints: constraints.into(),
    };
    let at = OperandIx::new;

    for constraints in [
        vec![Constraint::Ge(at(0))],
        vec![Constraint::Gt(at(0))],
        vec![Constraint::Le(at(0))],
        vec![Constraint::Lt(at(0))],
        vec![Constraint::Gt(at(0)), Constraint::Lt(at(1))],
        vec![Constraint::Ge(at(0)), Constraint::Le(at(1))],
    ] {
        assert_eq!(
            bounded(constraints.clone()).verdict_under(&NoLeafRelations),
            Verdict::Unknown,
            "{constraints:?} is decided without an oracle"
        );
    }
}

/// A field no clause of the supertype can admit refutes the map.
///
/// A field the subtype declares and the supertype does not is read by the
/// supertype through a catch-all. Where every clause whose key plainly admits
/// a string name rejects the field's values -- and where the supertype carries
/// no clause whose key the rules cannot read, which might have admitted it --
/// a value of the subtype carrying that key is one the supertype rejects.
/// Fields are independent, so such a value exists wherever the field does.
///
/// A closed supertype is the same reading with no clause at all: every value
/// carrying an undeclared key is rejected.
#[test]
fn a_field_no_clause_admits_refutes_the_map() {
    let listed = Schema::list(SeqShape::homogeneous(Schema::Int));
    let relation = |sub: &Schema, sup: &Schema| {
        let budget = Budget::new(DECISION_BUDGET);
        sub.subtype_relation(sup, &NoLeafRelations, &[], &budget)
    };
    let with_extra = closed(vec![field("extra", Schema::Int, true)]);

    // A closed supertype admits no key it does not declare.
    assert_eq!(relation(&with_extra, &closed(Vec::new())), Relation::Fails);
    // A catch-all that rejects the field's values is the same answer.
    let str_to_list = Schema::KeyedMap {
        fields: Vec::new().into(),
        defaults: vec![MapClause {
            key: Schema::Str,
            value: listed.clone(),
        }]
        .into(),
    };
    assert_eq!(relation(&with_extra, &str_to_list), Relation::Fails);
    // And one that accepts them proves it.
    let str_to_int = Schema::KeyedMap {
        fields: Vec::new().into(),
        defaults: vec![MapClause {
            key: Schema::Str,
            value: Schema::Int,
        }]
        .into(),
    };
    assert_eq!(relation(&with_extra, &str_to_int), Relation::Holds);

    // A field with no value carries no key, so an *optional* one refutes
    // nothing: every value of the subtype leaves the key out.
    let empty_optional = closed(vec![field("extra", Schema::Nothing, false)]);
    assert_ne!(
        relation(&empty_optional, &closed(Vec::new())),
        Relation::Fails
    );
}

/// A subject proved inside a schema is outside that schema's complement.
///
/// `A ⊆ ¬B` is disjointness, which the rules prove or fail to prove. The
/// opposite proof refutes it: `A ⊆ B` holding means every value of `A` is in
/// `B`, so a value of `A` is one outside `¬B` -- and `A` having a value is
/// what the reading around the rule settles.
#[test]
fn a_subject_inside_a_schema_is_outside_its_complement() {
    let relation = |sub: &Schema, sup: &Schema| {
        let budget = Budget::new(DECISION_BUDGET);
        sub.subtype_relation(sup, &NoLeafRelations, &[], &budget)
    };
    assert_eq!(
        relation(&Schema::Bool, &Schema::complement(Schema::Int)),
        Relation::Fails
    );
    // Disjoint stays proven, which is the rule this reading is added beside.
    assert_eq!(
        relation(&Schema::Str, &Schema::complement(Schema::Int)),
        Relation::Holds
    );
    // An empty subject is below everything, the complement included.
    assert_eq!(
        relation(&Schema::Nothing, &Schema::complement(Schema::Int)),
        Relation::Holds
    );
}

/// An oracle over two classes, so the readings about a *direct* instance can
/// be driven without an interpreter.
///
/// Class 0 lays down no builtin layout, which is what a dataclass is: its
/// direct instances are plain objects, so they have none of the kinds the
/// partition names and no builtin derives from it. Class 1 is laid out as a
/// string. Neither derives from the other, and neither defines a name a record
/// here asks about.
struct Classes;
impl Constants for Classes {}

impl Classes {
    const PLAIN: ClassIx = ClassIx::new(0);
    const STRINGY: ClassIx = ClassIx::new(1);
}

impl LeafRelations for Classes {
    fn leaf_subtype(&self, sub: &Schema, sup: &Schema) -> Option<bool> {
        match (sub, sup) {
            (Schema::Instance(a), Schema::Instance(b)) => Some(a == b),
            // A class is not below a union of scalars, which is true of the
            // class and says nothing about a *meet* holding it: the value that
            // stands against the class may be one the attributes exclude.
            (Schema::Instance(_), Schema::Union(_)) => Some(false),
            _ => None,
        }
    }

    fn atom_denotes_a_set(&self, atom: &Schema) -> Option<bool> {
        matches!(atom, Schema::Instance(_)).then_some(true)
    }

    fn direct_instance_of_kind(&self, class: ClassIx, kind: Kind) -> Option<bool> {
        Some(class == Classes::STRINGY && kind == Kind::Str)
    }

    fn kind_derives_from(&self, _kind: Kind, _class: ClassIx) -> Option<bool> {
        Some(false)
    }

    /// Both classes leave every attribute a record here asks about free: their
    /// instances carry a dictionary, and neither defines such a name.
    fn attribute_reach(&self, _class: ClassIx, _name: &str) -> Option<Reach> {
        Some(Reach::Anything)
    }
}

// THEORY: a-class-is-what-can-be-read
/// A class met with its attributes has a value when its fields do, and that
/// value is what every refutation about a dataclass stands on.
///
/// A dataclass lowers to exactly this meet, and neither half has a region, so
/// without a reading of its own the meet is opaque and the guard drops every
/// refutation the rules compute about it. The value is a *direct* instance of
/// the class carrying whatever the fields admit, which is why one class is
/// read and a second leaves the answer to the regions.
#[test]
fn a_class_met_with_its_attributes_has_a_value_when_its_fields_do() {
    let attributes = |fields: Vec<Attribute>| Schema::AttrRecord {
        fields: fields.into(),
    };
    let dataclass = |class: ClassIx, fields: Vec<Attribute>| {
        Schema::meet([Schema::Instance(class), attributes(fields)])
    };

    let plain = dataclass(Classes::PLAIN, vec![attribute("x", Schema::Int)]);
    assert_eq!(plain.verdict_under(&Classes), Verdict::Inhabited);

    // An attribute with no value empties it, as it does for the record.
    let barren = dataclass(Classes::PLAIN, vec![attribute("x", Schema::Nothing)]);
    assert_eq!(barren.verdict_under(&Classes), Verdict::Empty);

    // Two classes need one deriving from both, which is the open world the
    // atom rule declines; the meet stays opaque.
    let two = Schema::meet([
        Schema::Instance(Classes::PLAIN),
        Schema::Instance(Classes::STRINGY),
        attributes(vec![attribute("x", Schema::Int)]),
    ]);
    assert_eq!(two.verdict_under(&Classes), Verdict::Unknown);
}

/// A class met with its attributes is outside what its class is outside.
///
/// The witness is a direct instance of the class, so `type(v) is C` settles
/// `isinstance(v, D)` through the order and a value of one kind through the
/// layout. Both readings refute; neither claims.
#[test]
fn a_class_met_with_its_attributes_is_outside_what_its_class_is() {
    let dataclass = |class: ClassIx| {
        Schema::meet([
            Schema::Instance(class),
            Schema::AttrRecord {
                fields: vec![attribute("x", Schema::Int)].into(),
            },
        ])
    };
    let relation = |sub: &Schema, sup: &Schema| {
        let budget = Budget::new(DECISION_BUDGET);
        sub.subtype_relation(sup, &Classes, &[], &budget)
    };
    let plain = dataclass(Classes::PLAIN);

    // Against a class it does not derive from.
    assert_eq!(
        relation(&plain, &Schema::Instance(Classes::STRINGY)),
        Relation::Fails
    );
    // Against a supertype every value of which has one kind.
    assert_eq!(
        relation(&plain, &Schema::list(SeqShape::homogeneous(Schema::Int))),
        Relation::Fails
    );
    assert_eq!(relation(&plain, &Schema::Str), Relation::Fails);
    // And its own class is the one it is below.
    assert_eq!(
        relation(&plain, &Schema::Instance(Classes::PLAIN)),
        Relation::Holds
    );
    // A class laid out as the kind is not refuted against it.
    assert_ne!(
        relation(&dataclass(Classes::STRINGY), &Schema::Str),
        Relation::Fails
    );

    // The dual: a kind whose builtin derives from no such class.
    assert_eq!(
        relation(&Schema::Str, &Schema::Instance(Classes::PLAIN)),
        Relation::Fails
    );

    // A union is read branch by branch, because the witness is one value and
    // it is the same value in every branch: a direct instance of a class
    // laying down no layout has neither kind, so it is in neither branch and
    // so outside the union.
    assert_eq!(
        relation(&plain, &Schema::union([Schema::Int, Schema::Str])),
        Relation::Fails
    );
    // A branch with no kind of its own ends it: the witness may be in that
    // branch for all this reads, so the union says nothing.
    assert_ne!(
        relation(
            &plain,
            &Schema::union([Schema::Int, Schema::Instance(Classes::STRINGY)])
        ),
        Relation::Fails
    );

    // What the class's own refutation does *not* carry. The oracle refutes the
    // class against a union of scalars through `leaf_subtype`, and the meet is
    // a smaller set: the value that reading stands on may be one the
    // attributes exclude. That arm is asked only of a supertype that is a
    // class, which is why the union above is decided by the kinds instead.
    assert_ne!(
        relation(
            &dataclass(Classes::STRINGY),
            &Schema::union([Schema::Int, Schema::Str])
        ),
        Relation::Fails
    );
}

/// The two-class oracle, with every attribute of a direct instance answering
/// one [`Reach`]: the class questions as [`Classes`] answers them, and the one
/// question about what the direct instance carries set by the row.
struct Carrying(Reach);
impl Constants for Carrying {}

impl LeafRelations for Carrying {
    fn leaf_subtype(&self, sub: &Schema, sup: &Schema) -> Option<bool> {
        Classes.leaf_subtype(sub, sup)
    }

    fn atom_denotes_a_set(&self, atom: &Schema) -> Option<bool> {
        Classes.atom_denotes_a_set(atom)
    }

    fn direct_instance_of_kind(&self, class: ClassIx, kind: Kind) -> Option<bool> {
        Classes.direct_instance_of_kind(class, kind)
    }

    fn kind_derives_from(&self, kind: Kind, class: ClassIx) -> Option<bool> {
        Classes.kind_derives_from(kind, class)
    }

    fn attribute_reach(&self, _class: ClassIx, _name: &str) -> Option<Reach> {
        Some(self.0)
    }
}

/// A class met with a record is read as holding a direct instance that
/// carries the record, and only where the class leaves room for one.
///
/// The value every reading of the meet stands on is a direct instance with a
/// witness in each attribute. Where the class rules it out -- no dictionary to
/// hold the attribute, or code answering for it -- the meet is unknown, and the
/// witness guard turns the kind refutation the rule makes into a decline. Where
/// the class allows the witness, the reading is the one the plain class gets.
#[test]
fn a_class_that_leaves_no_room_for_a_field_is_not_read_as_carrying_it() {
    let met = |schema: Schema| {
        Schema::meet([
            Schema::Instance(Classes::PLAIN),
            Schema::AttrRecord {
                fields: vec![attribute("x", schema)].into(),
            },
        ])
    };
    let relation = |sub: &Schema, oracle: &Carrying| {
        let budget = Budget::new(DECISION_BUDGET);
        sub.subtype_relation(&Schema::Str, oracle, &[], &budget)
    };
    let holds_an_int = met(Schema::Int);

    // Never there: a direct instance cannot carry the attribute.
    let never = Carrying(Reach::Missing);
    assert_eq!(holds_an_int.verdict_under(&never), Verdict::Unknown);
    assert_eq!(relation(&holds_an_int, &never), Relation::Unknown);

    // Defined on the class: any value, and never missing.
    let defined = Carrying(Reach::AnyValue);
    assert_eq!(holds_an_int.verdict_under(&defined), Verdict::Inhabited);
    assert_eq!(relation(&holds_an_int, &defined), Relation::Fails);

    // Code's answer: nothing is assumed of the direct instance.
    let unread = Carrying(Reach::Unread);
    assert_eq!(holds_an_int.verdict_under(&unread), Verdict::Unknown);
    assert_eq!(relation(&holds_an_int, &unread), Relation::Unknown);

    // Free: the reading the plain class gets, refutation included.
    let free = Carrying(Reach::Anything);
    assert_eq!(holds_an_int.verdict_under(&free), Verdict::Inhabited);
    assert_eq!(relation(&holds_an_int, &free), Relation::Fails);

    // And an attribute nothing satisfies empties the meet whatever the class
    // says.
    let barren = met(Schema::Nothing);
    assert_eq!(barren.verdict_under(&never), Verdict::Empty);
}

/// An oracle that declines the class questions leaves the meet undecided.
///
/// The two readings above rest on answers about a *direct* instance, and the
/// defaults decline so a core with no oracle keeps every class conservative. A
/// default that answered would refute every class the bindings cannot read,
/// which is the direction that would be unsound.
#[test]
fn a_meet_whose_class_the_oracle_declines_is_not_refuted() {
    let plain = Schema::meet([
        Schema::Instance(ClassIx::new(0)),
        Schema::AttrRecord {
            fields: vec![attribute("x", Schema::Int)].into(),
        },
    ]);
    // `Pure` answers that the class denotes a set -- so the meet has a value
    // and the guard believes what the rules report -- and declines every
    // question about which kinds that value has.
    let budget = Budget::new(DECISION_BUDGET);
    assert_eq!(plain.verdict_under(&Pure), Verdict::Inhabited);
    assert_eq!(
        plain.subtype_relation(&Schema::Str, &Pure, &[], &budget),
        Relation::Unknown
    );
}

/// A lookup after the cursor has given up still finds its own field.
///
/// Once a lookup has missed and the order has been read as "not sorted", every
/// later lookup on either cursor takes a scan. That scan is a second way to
/// answer the same question, and a permutation law does not always reach it:
/// it needs a miss with lookups still to come after it, which is a query list
/// out of order and long enough.
///
/// The supertype's names run `z`, `a`, `b`. The cursor finds `z`, walks off the
/// end looking for `a` and misses, and the two lookups after that are the ones
/// the scan answers.
#[test]
fn a_lookup_after_the_cursor_gives_up_finds_its_own_field() {
    let unordered = |fields: Vec<Field>| Schema::KeyedMap {
        fields: fields.into(),
        defaults: Vec::new().into(),
    };
    // The fields differ in type, so a scan that returned the wrong one would
    // compare `a`'s integer against `b`'s string and refute the pair.
    let subject = unordered(vec![
        field("a", Schema::Int, true),
        field("b", Schema::Str, true),
        field("z", Schema::Int, true),
    ]);
    let supertype = unordered(vec![
        field("z", Schema::Int, true),
        field("a", Schema::Int, true),
        field("b", Schema::Str, true),
    ]);
    let budget = Budget::new(DECISION_BUDGET);
    assert_eq!(
        subject.subtype_relation(&supertype, &NoLeafRelations, &[], &budget),
        Relation::Holds
    );
}

/// Every spelling of one record decides as every other, whatever the order.
///
/// The cursor over a field list moves forward only, and it reads whether the
/// two lists are in name order *lazily* -- on the first lookup that finds
/// nothing, because that is the only answer the order can change. A lookup
/// that finds a field is right whatever the order: names are unique and the
/// walk stops on an equal name, so it cannot stop on the wrong one.
///
/// That argument is worth more than a row of examples, so this draws every
/// permutation of a small record's fields against every permutation of
/// another's and asks that all of them answer alike. A list the constructor
/// built is in order; `KeyedMap` is a public variant and one built by hand is
/// not, which is the case the lazy reading has to survive.
#[test]
fn every_order_of_one_record_decides_as_every_other() {
    fn permutations(fields: &[Field]) -> Vec<Vec<Field>> {
        if fields.len() <= 1 {
            return vec![fields.to_vec()];
        }
        let mut out = Vec::new();
        for (at, field) in fields.iter().enumerate() {
            let mut rest = fields.to_vec();
            rest.remove(at);
            for mut tail in permutations(&rest) {
                tail.insert(0, field.clone());
                out.push(tail);
            }
        }
        out
    }

    let listed = Schema::list(SeqShape::homogeneous(Schema::Int));
    let left = vec![
        field("a", Schema::Int, true),
        field("b", listed.clone(), false),
        field("c", Schema::Str, true),
        field("d", Schema::Int, false),
    ];
    let right = vec![
        field("a", Schema::Int, false),
        field("b", Schema::Int, true),
        field("d", listed, true),
    ];
    let relation = |sub: &Schema, sup: &Schema| {
        let budget = Budget::new(DECISION_BUDGET);
        sub.subtype_relation(sup, &NoLeafRelations, &[], &budget)
    };
    let record = |fields: Vec<Field>, open: bool| Schema::KeyedMap {
        fields: fields.into(),
        defaults: if open {
            vec![MapClause {
                key: Schema::Str,
                value: Schema::Int,
            }]
        } else {
            Vec::new()
        }
        .into(),
    };

    for open in [false, true] {
        // The spelling the constructor would build, which is the answer the
        // permutations below are held to.
        let mut ordered_left = left.clone();
        ordered_left.sort_by(|one, two| one.name.cmp(&two.name));
        let mut ordered_right = right.clone();
        ordered_right.sort_by(|one, two| one.name.cmp(&two.name));
        let forward = relation(
            &record(ordered_left.clone(), open),
            &record(ordered_right.clone(), open),
        );
        let backward = relation(&record(ordered_right, open), &record(ordered_left, open));

        for one in permutations(&left) {
            for two in permutations(&right) {
                let (a, b) = (record(one.clone(), open), record(two, open));
                assert_eq!(relation(&a, &b), forward, "{a:?} <= {b:?}");
                assert_eq!(relation(&b, &a), backward, "{b:?} <= {a:?}");
            }
        }
    }
}

/// A field list a caller built out of order is read by a scan, not a cursor.
///
/// The cursor over one field list moves forward only, so it answers correctly
/// exactly when both lists are in name order: the list it indexes, and the list
/// whose names it is asked for. A query out of order would look past a field
/// sitting behind the cursor and report the list does not carry it. `KeyedMap`
/// is a public variant, so a list built by hand may be in any order at all.
#[test]
fn a_record_built_out_of_order_decides_as_one_in_order() {
    let relation = |sub: &Schema, sup: &Schema| {
        let budget = Budget::new(DECISION_BUDGET);
        sub.subtype_relation(sup, &NoLeafRelations, &[], &budget)
    };
    let unordered = |fields: Vec<Field>| Schema::KeyedMap {
        fields: fields.into(),
        defaults: Vec::new().into(),
    };

    // The subject is in order; the supertype's names descend, so a cursor over
    // the subject would be asked for `b` after `z` and answer that it has none.
    let subject = unordered(vec![
        field("a", Schema::Int, true),
        field("b", Schema::Int, true),
        field("z", Schema::Int, true),
    ]);
    let descending = unordered(vec![
        field("z", Schema::Int, true),
        field("b", Schema::Int, true),
        field("a", Schema::Int, true),
    ]);
    assert_eq!(relation(&subject, &descending), Relation::Holds);
    assert_eq!(relation(&descending, &subject), Relation::Holds);

    // And the same pair where one field does not narrow: still refuted, in
    // either order, because the answer is about the fields and not the walk.
    let wider = unordered(vec![
        field("z", Schema::Int, true),
        field("b", Schema::list(SeqShape::homogeneous(Schema::Int)), true),
        field("a", Schema::Int, true),
    ]);
    assert_ne!(relation(&subject, &wider), Relation::Holds);
}

/// A clause whose key the rules cannot read might admit the name.
///
/// A field the subtype declares and the supertype does not is refuted when
/// every clause whose key holds every string rejects it, and every other
/// clause holds none. A clause keyed by something between -- a literal, a
/// union carrying one, a refinement -- may admit the name or may not, and the
/// rules do not ask. Such a supertype gets a proof or nothing, never a
/// refutation.
#[test]
fn a_clause_key_the_rules_cannot_read_leaves_the_field_unproven() {
    let relation = |sub: &Schema, sup: &Schema| {
        let budget = Budget::new(DECISION_BUDGET);
        sub.subtype_relation(sup, &NoLeafRelations, &[], &budget)
    };
    let mapping = |key: Schema, value: Schema| Schema::KeyedMap {
        fields: Vec::new().into(),
        defaults: vec![MapClause { key, value }].into(),
    };
    let with_extra = closed(vec![field("extra", Schema::Int, true)]);
    let listed = Schema::list(SeqShape::homogeneous(Schema::Int));

    // A readable key that rejects the field refutes.
    assert_eq!(
        relation(&with_extra, &mapping(Schema::Str, listed.clone())),
        Relation::Fails
    );
    // The same clause under a key the rules do not read declines instead: the
    // literal may or may not be the name, so the clause may govern no key of
    // the subject at all.
    assert_eq!(
        relation(
            &with_extra,
            &mapping(
                Schema::union([Schema::Literal(ConstIx::new(0)), Schema::Int]),
                listed
            )
        ),
        Relation::Unknown
    );
}

/// A clause reads a field by whether its key holds every string or none.
///
/// The extra-field rule asks which of the supertype's clauses read the field's
/// name. A key holding every string -- `str`, `anything`, a union with `str`
/// in it, the complement of a kind that is not `str` -- reads it; a key
/// holding no string -- another kind, the `complement(str)` that frees the
/// other keys of a mapping -- never does, and a literal reads its exact constant
/// alone, so the witness's key is a `str` subclass's instance equal to the
/// name. Only a key the rules cannot place leaves the field undecided. Asked of
/// the rules alone.
#[test]
fn a_clause_reads_a_field_by_whether_its_key_holds_every_string_or_none() {
    let relation = |sub: &Schema, sup: &Schema| {
        let budget = Budget::new(DECISION_BUDGET);
        sub.subtype_relation(sup, &NoLeafRelations, &[], &budget)
    };
    let not_str = Schema::Complement(Arc::new(Schema::Str));
    let clauses = |pairs: Vec<(Schema, Schema)>| Schema::KeyedMap {
        fields: Vec::new().into(),
        defaults: pairs
            .into_iter()
            .map(|(key, value)| MapClause { key, value })
            .collect::<Vec<_>>()
            .into(),
    };
    let with_str = closed(vec![field("a", Schema::Str, true)]);
    let with_int = closed(vec![field("extra", Schema::Int, true)]);
    let listed = Schema::list(SeqShape::homogeneous(Schema::Int));

    // `{"a": str}` against `{str: int, complement(str): anything}`: the
    // complement reads no name, so `str: int` alone does, and `{"a": ""}` is
    // outside.
    assert_eq!(
        relation(
            &with_str,
            &clauses(vec![
                (Schema::Str, Schema::Int),
                (not_str.clone(), Schema::ANYTHING)
            ])
        ),
        Relation::Fails
    );
    // The same supertype with a clause that takes the field proves it.
    assert_eq!(
        relation(
            &with_str,
            &clauses(vec![
                (Schema::Str, Schema::Str),
                (not_str.clone(), Schema::ANYTHING)
            ])
        ),
        Relation::Holds
    );
    // A union holding every string reads the name, so its value answers.
    assert_eq!(
        relation(
            &with_int,
            &clauses(vec![(Schema::union([Schema::Str, Schema::Int]), listed)])
        ),
        Relation::Fails
    );
    // Two clauses that read the name cover `int | str` between them, so
    // refuting each in turn names no value: `{"f": int | str}` is below
    // `{str: int, Any: str}`, and the rules decline rather than refute.
    assert_eq!(
        relation(
            &closed(vec![field(
                "f",
                Schema::union([Schema::Int, Schema::Str]),
                true
            )]),
            &clauses(vec![
                (Schema::Str, Schema::Int),
                (Schema::ANYTHING, Schema::Str)
            ])
        ),
        Relation::Unknown
    );
    // A literal reads its exact constant alone, so beside one the witness
    // takes a `str` subclass's `"a"` as its key, which the field reads and the
    // literal does not: `str: int` reads it, and refutes.
    assert_eq!(
        relation(
            &with_str,
            &clauses(vec![
                (Schema::Str, Schema::Int),
                (Schema::Literal(ConstIx::new(0)), Schema::ANYTHING)
            ])
        ),
        Relation::Fails
    );
    // A key the rules cannot place leaves the field to a proof or nothing.
    assert_eq!(
        relation(
            &with_str,
            &clauses(vec![
                (Schema::Str, Schema::Int),
                (Schema::Instance(ClassIx::new(0)), Schema::ANYTHING)
            ])
        ),
        Relation::Unknown
    );
}

/// A nested map is refuted by its values at any depth, as a list is by its
/// elements.
///
/// The value a clause gives a key is asked against the one clause of the
/// supertype that reads it, which is a goal the subsumption search has asked
/// already. Asked twice it doubles at every level, so the budget ran out at
/// twenty `dict[str, ...]` deep on a refutation one reading names; asked once
/// the pair costs a step a level and refutes at forty.
#[test]
fn a_nested_map_is_refuted_by_its_values_at_any_depth() {
    let nest = |leaf: Schema, depth: usize| {
        (0..depth).fold(leaf, |inner, _| {
            Schema::mapping(MapClause {
                key: Schema::Str,
                value: inner,
            })
        })
    };
    for depth in [1, 5, 20, 40] {
        let budget = Budget::new(DECISION_BUDGET);
        assert_eq!(
            nest(Schema::Int, depth).subtype_relation(
                &nest(Schema::Str, depth),
                &NoLeafRelations,
                &[],
                &budget
            ),
            Relation::Fails,
            "{depth} deep"
        );
    }
    let spent = |depth: usize| {
        let budget = Budget::new(DECISION_BUDGET);
        let (ints, texts) = (nest(Schema::Int, depth), nest(Schema::Str, depth));
        let _refuted = ints.subtype_relation(&texts, &NoLeafRelations, &[], &budget);
        DECISION_BUDGET - budget.left()
    };
    assert_eq!(
        spent(4) - spent(3),
        spent(2) - spent(1),
        "a level costs what the one above it does"
    );
}

/// What a key schema holds of a kind, constructor by constructor.
///
/// Every value of the kind, or none of it: the two readings the clause rules
/// choose a witness key by, and duals through a complement. Each row is one
/// arm of one of the two, so a mutation of an arm is a row that fails. `false`
/// is "not seen" in both, never the opposite claim, so the rows that read
/// `false` on a set that does hold the kind -- `Literal[True, False]`, a
/// refinement -- are the incompleteness the readings declare.
#[test]
fn the_kind_readings_of_a_key_schema() {
    let every = |schema: &Schema, kind: Kind| schema.holds_every_value_of(kind, &Kinded);
    let none = |schema: &Schema, kind: Kind| schema.holds_no_value_of(kind, &Kinded);
    let not = |schema: Schema| Schema::Complement(Arc::new(schema));
    let any_tuple = Schema::tuple(SeqShape::homogeneous(Schema::ANYTHING));
    let int_tuple = Schema::tuple(SeqShape::homogeneous(Schema::Int));
    let fixed_tuple = Schema::tuple(SeqShape::fixed([Schema::ANYTHING]));
    let any_list = Schema::list(SeqShape::homogeneous(Schema::ANYTHING));
    let any_frozenset = Schema::frozen_set(Schema::ANYTHING);
    let int_frozenset = Schema::frozen_set(Schema::Int);
    let any_set = Schema::set(Schema::ANYTHING);

    // The top holds every value of every kind; the bottom none.
    for kind in Kind::ALL {
        assert!(every(&Schema::ANYTHING, kind) && !none(&Schema::ANYTHING, kind));
        assert!(!every(&Schema::Nothing, kind) && none(&Schema::Nothing, kind));
    }
    // A scalar atom holds its own kind, and `int` holds the booleans too.
    for (atom, kind) in [
        (Schema::NoneType, Kind::NoneType),
        (Schema::Bool, Kind::Bool),
        (Schema::Int, Kind::Int),
        (Schema::Float, Kind::Float),
        (Schema::Str, Kind::Str),
        (Schema::Bytes, Kind::Bytes),
    ] {
        for other in Kind::ALL {
            let held = other == kind || (atom == Schema::Int && other == Kind::Bool);
            assert_eq!(every(&atom, other), held, "{atom:?} every {other:?}");
            assert_eq!(
                none(&atom, other),
                !kind.shares_values_with(other),
                "{atom:?} none {other:?}"
            );
        }
    }
    // A container holds its kind whole only as the top shape of it.
    assert!(every(&any_tuple, Kind::Tuple));
    assert!(!every(&int_tuple, Kind::Tuple) && !every(&fixed_tuple, Kind::Tuple));
    assert!(!every(&any_list, Kind::Tuple) && !every(&any_tuple, Kind::List));
    assert!(every(&any_frozenset, Kind::FrozenSet));
    assert!(!every(&int_frozenset, Kind::FrozenSet) && !every(&any_set, Kind::FrozenSet));
    assert!(!every(&any_frozenset, Kind::Set));
    assert!(none(&any_tuple, Kind::Str) && !none(&int_tuple, Kind::Tuple));
    // The connectives, and the complement turning one reading into the other.
    let int_or_str = Schema::union([Schema::Int, Schema::Str]);
    assert!(every(&int_or_str, Kind::Str) && every(&int_or_str, Kind::Int));
    assert!(!none(&int_or_str, Kind::Str) && none(&int_or_str, Kind::Bytes));
    let meet = Schema::Intersection([Schema::Str, not(Schema::Int)].into());
    assert!(every(&meet, Kind::Str) && !every(&meet, Kind::Int));
    assert!(none(&meet, Kind::Int) && !none(&meet, Kind::Str));
    assert!(every(&not(Schema::Str), Kind::Int) && !every(&not(Schema::Str), Kind::Str));
    assert!(none(&not(Schema::Str), Kind::Str) && !none(&not(Schema::Str), Kind::Int));
    // `bool` shares the integers, so `~bool` is not seen to hold them.
    assert!(!every(&not(Schema::Bool), Kind::Int));
    // A refinement is read through its base for exclusion, and never as whole.
    let short = Schema::Refine {
        base: Arc::new(Schema::Str),
        constraints: vec![Constraint::MaxLen(1)].into(),
    };
    assert!(!every(&short, Kind::Str) && none(&short, Kind::Int) && !none(&short, Kind::Str));
    let refined_complement = Schema::Refine {
        base: Arc::new(not(Schema::Str)),
        constraints: vec![Constraint::MaxLen(1)].into(),
    };
    assert!(none(&refined_complement, Kind::Str));
    // A literal is read by its kind through the oracle, and never as whole.
    let literal_str = Schema::Literal(ConstIx::new(1));
    assert!(!every(&literal_str, Kind::Str) && none(&literal_str, Kind::Int));
    assert!(!none(&literal_str, Kind::Str));
    assert!(!none(&Schema::Literal(ConstIx::new(9)), Kind::Int));
    // A class is read by its layout, where the oracle has one.
    let list_class = Schema::Instance(ClassIx::new(0));
    let open_class = Schema::Instance(ClassIx::new(1));
    assert!(none(&list_class, Kind::Str) && !every(&list_class, Kind::List));
    assert!(!none(&list_class, Kind::List) && !none(&open_class, Kind::Str));
}

/// A clause that holds no string answers for no optional field of the
/// supertype.
///
/// A subject's clause can put a key the subject does not declare into a
/// value, and an optional field of the supertype reads that key only if the
/// clause can spell its name. `complement(str)` cannot, so `{~str: int}`
/// carries no `"a"` and is below `{"a"?: str, ~str: int}` whatever `"a"` maps
/// to.
#[test]
fn a_clause_holding_no_string_answers_for_no_optional_field() {
    let relation = |sub: &Schema, sup: &Schema| {
        let budget = Budget::new(DECISION_BUDGET);
        sub.subtype_relation(sup, &NoLeafRelations, &[], &budget)
    };
    let not_str = Schema::Complement(Arc::new(Schema::Str));
    let subject = Schema::mapping(MapClause {
        key: not_str.clone(),
        value: Schema::Int,
    });
    let supertype = Schema::keyed_map_within(
        vec![field("a", Schema::Str, false)],
        vec![MapClause {
            key: not_str,
            value: Schema::Int,
        }]
        .into(),
    );
    assert_eq!(relation(&subject, &supertype), Relation::Holds);
}

/// The rules' answer alone, under the oracle that kinds the pool's constants.
fn clause_rule_answer(sub: &Schema, sup: &Schema) -> Relation {
    let budget = Budget::new(DECISION_BUDGET);
    sub.subtype_relation(sup, &Kinded, &[], &budget)
}

/// A map of clauses and no fields.
fn clauses(pairs: Vec<(Schema, Schema)>) -> Schema {
    Schema::KeyedMap {
        fields: Vec::new().into(),
        defaults: pairs
            .into_iter()
            .map(|(key, value)| MapClause { key, value })
            .collect::<Vec<_>>()
            .into(),
    }
}

/// A subject's clause is refuted by a key it admits that the supertype reads
/// one way only, a key kind at a time [Cas23, Lem. 4.7].
///
/// Each row names the dict it stands on. Asked of the rules alone.
#[test]
fn a_clause_is_refuted_by_a_key_the_supertype_reads_one_way() {
    let relation = clause_rule_answer;
    let not = |schema: Schema| Schema::Complement(Arc::new(schema));
    let str_to_int = clauses(vec![(Schema::Str, Schema::Int)]);
    let any_tuple = Schema::tuple(SeqShape::homogeneous(Schema::ANYTHING));
    let any_frozenset = Schema::frozen_set(Schema::ANYTHING);
    let int_or_str = Schema::union([Schema::Int, Schema::Str]);

    // No clause reads the key: `{7: "x"}`, `{(): 1}`, `{frozenset(): 1}`.
    for (subject, witness) in [
        (
            clauses(vec![
                (Schema::Str, Schema::Int),
                (not(Schema::Str), Schema::ANYTHING),
            ]),
            "{7: 'x'}",
        ),
        (
            clauses(vec![(Schema::ANYTHING, Schema::ANYTHING)]),
            "{None: None}",
        ),
        (clauses(vec![(any_tuple, Schema::Int)]), "{(): 1}"),
        (
            clauses(vec![(any_frozenset, Schema::Int)]),
            "{frozenset(): 1}",
        ),
    ] {
        assert_eq!(
            relation(&subject, &str_to_int),
            Relation::Fails,
            "{witness}"
        );
    }
    // One clause reads it, and forbids a value the subject allows.
    assert_eq!(
        relation(
            &clauses(vec![(not(Schema::Str), Schema::Int)]),
            &clauses(vec![(not(Schema::Str), Schema::Str)])
        ),
        Relation::Fails,
        "{{7: 1}}"
    );
    assert_eq!(
        relation(
            &clauses(vec![(not(Schema::Int), int_or_str.clone())]),
            &clauses(vec![(not(Schema::Int), Schema::Str)])
        ),
        Relation::Fails,
        "{{'fresh': 1}}"
    );
    // A `str` key is a name no field of either map takes.
    assert_eq!(
        relation(
            &Schema::keyed_map_within(
                vec![field("next", Schema::NoneType, true)],
                vec![MapClause {
                    key: Schema::Str,
                    value: Schema::ANYTHING,
                }]
                .into(),
            ),
            &closed(vec![field("next", Schema::NoneType, true)])
        ),
        Relation::Fails,
        "{{'next': None, 'fresh': 1}}"
    );
}

/// The pairs the clause rule must not refute.
///
/// Either the pair holds -- a key type with no hashable value admits only
/// `{}` -- or a refutation would need a reading the rule does not make: a key
/// read by two clauses, or by one that holds part of its kind, or a key read
/// off a constant rather than a kind. Asked of the rules alone.
#[test]
fn a_clause_is_not_refuted_where_no_key_is_read_one_way() {
    let relation = clause_rule_answer;
    let str_to_int = clauses(vec![(Schema::Str, Schema::Int)]);
    let int_or_str = Schema::union([Schema::Int, Schema::Str]);
    // Pairs the rule must not refute. A tuple holding a list and a list are
    // never keys, so those subjects admit `{}` alone and are below every map;
    // a class is read by its instances, which may be unhashable, so it is
    // never read as a kind.
    for subject in [
        clauses(vec![(
            Schema::tuple(SeqShape::fixed([Schema::list(SeqShape::homogeneous(
                Schema::Int,
            ))])),
            Schema::Int,
        )]),
        clauses(vec![(
            Schema::list(SeqShape::homogeneous(Schema::ANYTHING)),
            Schema::Int,
        )]),
        clauses(vec![(Schema::Instance(ClassIx::new(0)), Schema::Int)]),
    ] {
        assert_ne!(
            relation(&subject, &str_to_int),
            Relation::Fails,
            "{subject:?}"
        );
    }
    // A string literal names one string, which may be a field name of the
    // supertype -- `{Literal["a"]: int}` is below `{"a"?: int}` -- so a key
    // read off its value and not its kind declines, whichever string it is.
    assert_eq!(
        relation(
            &clauses(vec![(Schema::Literal(ConstIx::new(1)), Schema::Int)]),
            &Schema::keyed_map_within(vec![field("a", Schema::Int, false)], Vec::new().into())
        ),
        Relation::Unknown
    );
    // Two clauses read every key: each refutes on a value of its own.
    assert_eq!(
        relation(
            &clauses(vec![(Schema::ANYTHING, int_or_str)]),
            &clauses(vec![
                (Schema::ANYTHING, Schema::Int),
                (Schema::ANYTHING, Schema::Str)
            ])
        ),
        Relation::Unknown
    );
    // `bool` holds part of the integers, so no integer kind is read one way.
    assert_eq!(
        relation(
            &clauses(vec![(Schema::Int, Schema::Str)]),
            &clauses(vec![(Schema::Bool, Schema::Str)])
        ),
        Relation::Unknown
    );
    // A value type with no value puts no entry in a dict.
    assert_ne!(
        relation(
            &clauses(vec![(Schema::Str, Schema::Nothing)]),
            &closed(Vec::new())
        ),
        Relation::Fails
    );
}

/// A meet with an empty member is empty, whatever the meet is made of.
///
/// The class-and-attributes reading answers from its members' verdicts, and
/// that is one shape; every other meet reads its regions, which say nothing
/// for two opaque halves. An empty member has to empty the meet on its own,
/// or a meet of a record with an unfillable field and anything at all would
/// be reported to hold a value.
#[test]
fn a_meet_with_an_empty_member_is_empty() {
    let barren = closed(vec![field("x", Schema::Nothing, true)]);
    assert!(barren.verdict_under(&Pure) == Verdict::Empty, "the member");

    let met = Schema::meet([Schema::Instance(ClassIx::new(0)), barren]);
    assert_eq!(met.verdict_under(&Pure), Verdict::Empty);
}

/// An oracle over constants that each denote one value, distinct from the
/// others -- the shape a pool of small integers has.
struct Distinct;
impl Constants for Distinct {}

impl LeafRelations for Distinct {
    fn leaf_subtype(&self, _: &Schema, _: &Schema) -> Option<bool> {
        None
    }

    fn literal_sets_disjoint(&self, left: &[ConstIx], right: &[ConstIx]) -> Option<bool> {
        Some(!left.iter().any(|one| right.contains(one)))
    }

    // Every constant here denotes one value, so a constant shares one with
    // itself and with no other. The refutation needs it: a literal has a value
    // only where the bindings say the constant does.
    fn literals_disjoint(&self, left: ConstIx, right: ConstIx) -> Option<bool> {
        Some(left != right)
    }
}

/// A single literal is a set of one constant.
///
/// The literal-table rule reads both sides as sets of constants, and a bare
/// `Literal` is the one-element case -- which is what decides it against a
/// table, in one comparison rather than through the general member walk.
#[test]
fn a_single_literal_is_a_table_of_one() {
    let table = Schema::union([
        Schema::Literal(ConstIx::new(0)),
        Schema::Literal(ConstIx::new(1)),
        Schema::Literal(ConstIx::new(2)),
    ]);
    let one = Schema::Literal(ConstIx::new(1));
    let outside = Schema::Literal(ConstIx::new(9));

    assert!(structural(&one, &table));
    assert!(!structural(&outside, &table));

    // And the rule *refutes* the constant the table does not carry, which is
    // what reading a bare literal as a one-element table is for: the member
    // walk beside it only ever proves.
    let budget = Budget::new(DECISION_BUDGET);
    assert_eq!(
        outside.subtype_relation(&table, &Distinct, &[], &budget),
        Relation::Fails
    );
}

/// Two fixed lengths that differ share no value.
///
/// A sequence with no repeated tail admits exactly one length, so two such
/// shapes of different lengths are disjoint and the pair is refuted by the
/// arity alone -- before any element is compared.
#[test]
fn two_fixed_lengths_that_differ_are_refuted() {
    let fixed = |elements: Vec<Schema>| Schema::tuple(SeqShape::fixed(elements));
    let pair = fixed(vec![Schema::Int, Schema::Int]);
    let single = fixed(vec![Schema::Int]);
    let budget = Budget::new(DECISION_BUDGET);
    assert_eq!(
        pair.subtype_relation(&single, &NoLeafRelations, &[], &budget),
        Relation::Fails
    );
    let budget = Budget::new(DECISION_BUDGET);
    assert_eq!(
        single.subtype_relation(&pair, &NoLeafRelations, &[], &budget),
        Relation::Fails
    );
}

/// A refinement pair the constraint rule cannot prove is read on, not dropped.
///
/// [`refinement_subtype`] only ever proves: it reduces to `Relation::proven`,
/// which is `Holds` or `Unknown` and never `Fails`. An arm returning it
/// directly would make a refinement on *both* sides the one pair kept from the
/// reading every other pair reaches -- a refinement against a non-refinement
/// already gets it, and that reading has a branch written for a refinement
/// supertype.
///
/// What it finds here is disjointness, which is the one refutation that
/// survives narrowing on both sides: a subset of the lists shares no value
/// with a subset of the strings, whatever either constraint says. The
/// refutation still stands on a value of the subject, so a subject carrying a
/// predicate -- which nothing can prove inhabited -- keeps its `Unknown`.
#[test]
fn a_refinement_pair_with_disjoint_bases_is_refuted_by_the_rules() {
    let refined = |base: Schema, constraint: Constraint| Schema::Refine {
        base: Arc::new(base),
        constraints: vec![constraint].into(),
    };
    let relation = |sub: &Schema, sup: &Schema| {
        let budget = Budget::new(DECISION_BUDGET);
        sub.subtype_relation(sup, &NoLeafRelations, &[], &budget)
    };
    let ints = Schema::list(SeqShape::homogeneous(Schema::Int));
    let long = refined(ints.clone(), Constraint::MinLen(2));
    let text = refined(Schema::Str, Constraint::MinLen(1));

    assert_eq!(relation(&long, &text), Relation::Fails);
    assert_eq!(relation(&text, &long), Relation::Fails);

    // A predicate is the constraint no reading can see through, so the
    // subject is never proven to hold a value and the guard drops the
    // refutation -- while the same pair the other way round keeps it.
    let opaque = refined(ints.clone(), Constraint::Predicate(PredIx::new(0)));
    assert_eq!(relation(&opaque, &text), Relation::Unknown);
    assert_eq!(relation(&text, &opaque), Relation::Fails);

    // The constraint rule still decides the pairs it can: it is asked first,
    // and only a pair it leaves unproven reaches the reading above.
    let longer = refined(ints, Constraint::MinLen(3));
    assert_eq!(relation(&longer, &long), Relation::Holds);
}

/// Two sequences of one container meet in the sequences of their elements' meet.
///
/// `a* ∩ b* = (a ∩ b)*`, reading a homogeneous sequence as a regular
/// expression type over its element [HVP05, §2.4]. Where the elements
/// share no value that is `∅*`, which is not empty -- it holds the empty
/// sequence, and so do both sides. So disjointness needs one more thing than
/// disjoint elements: something that rules the empty sequence out.
///
/// A length bound is that thing, and a prefix is too, since the prefix is what
/// every value of the shape begins with. A shape carrying a prefix is also the
/// one this reading does not apply to element-wise, which is why the star is
/// read off the tail of a prefix-free shape alone.
#[test]
fn sequences_whose_elements_are_disjoint_meet_only_in_the_empty_one() {
    let list = |element| Schema::list(SeqShape::homogeneous(element));
    let set = |element| Schema::Coll {
        container: CollKind::Set,
        element: Arc::new(element),
    };
    let at_least = |base: Schema, least: usize| Schema::Refine {
        base: Arc::new(base),
        constraints: vec![Constraint::MinLen(least)].into(),
    };
    let meet = |a: Schema, b: Schema| Schema::Intersection(vec![a, b].into());

    // The empty list belongs to both, so the pair is not disjoint.
    assert!(!empty_by_the_rules(&meet(
        list(Schema::Int),
        list(Schema::Str)
    )));
    assert!(!empty_by_the_rules(&meet(
        set(Schema::Int),
        set(Schema::Str)
    )));

    // A bound that rules it out leaves nothing, on either side of the meet.
    assert!(empty_by_the_rules(&meet(
        at_least(list(Schema::Int), 1),
        list(Schema::Str)
    )));
    assert!(empty_by_the_rules(&meet(
        list(Schema::Str),
        at_least(list(Schema::Int), 1)
    )));
    assert!(empty_by_the_rules(&meet(
        at_least(set(Schema::Int), 1),
        set(Schema::Str)
    )));

    // A bound of zero rules nothing out, and elements that share a value are
    // not separated however long the sequences are.
    assert!(!empty_by_the_rules(&meet(
        at_least(list(Schema::Int), 0),
        list(Schema::Str)
    )));
    assert!(!empty_by_the_rules(&meet(
        at_least(list(Schema::Int), 2),
        list(Schema::Int)
    )));

    // Two containers of different kinds are already disjoint by their kinds;
    // this reading is asked only where the kinds agree.
    assert!(empty_by_the_rules(&meet(
        at_least(list(Schema::Int), 1),
        set(Schema::Int)
    )));

    // A shape with a prefix is not a star, and reading its tail as though it
    // were would claim a disjointness the prefix denies: every value of this
    // one begins with an integer, so `[5]` is in it and in `list[int]` both,
    // however far its tail is from the other's element.
    let prefixed = Schema::list(SeqShape::prefix_tail([Schema::Int], Schema::Str));
    assert!(!empty_by_the_rules(&meet(
        at_least(prefixed.clone(), 1),
        list(Schema::Int)
    )));
    assert!(!empty_by_the_rules(&meet(
        list(Schema::Int),
        at_least(prefixed, 1)
    )));
}

/// A meet is read against the kind of what a reference names.
///
/// A reference denotes its definition's set, so it has that set's kind -- and
/// without following it a recursive record reaches the kind reading as a node
/// with no kind at all, which is why a dataclass against the recursive record
/// of the documentation walked two descriptors.
///
/// The unfolding is one step. What it reaches is read for its kind and not
/// followed further, so the walk descends only into union branches -- the
/// schema's own finite tree -- and ends without a trail to keep.
#[test]
fn a_meet_is_read_against_what_a_reference_names() {
    let dataclass = Schema::meet([
        Schema::Instance(Classes::PLAIN),
        Schema::AttrRecord {
            fields: vec![attribute("x", Schema::Int)].into(),
        },
    ]);
    let record = Schema::KeyedMap {
        fields: vec![field("value", Schema::Int, true)].into(),
        defaults: Vec::new().into(),
    };
    // 0 names a record, and 1 names a union.
    let defs = vec![record.clone(), Schema::union([record, Schema::Str])];
    let relation = |sup: &Schema| {
        let budget = Budget::new(DECISION_BUDGET);
        dataclass.subtype_relation(sup, &Classes, &defs, &budget)
    };

    // A direct instance of a class laying down no layout is a plain object,
    // and the record's values are dicts.
    assert_eq!(relation(&Schema::Ref(DefIx::new(0))), Relation::Fails);
    // Through a union, and through a reference to one.
    assert_eq!(
        relation(&Schema::union([Schema::Ref(DefIx::new(0)), Schema::Str])),
        Relation::Fails
    );

    // The kind reading unfolds one step: a reference naming a union is not
    // followed into its branches by it, so it says nothing there and owes
    // termination no argument about cycles. The pair is decided all the same,
    // by the reference arm the meet falls to: the goal goes on the trail, the
    // union is read branch by branch, and the direct instance refutes each.
    assert_eq!(relation(&Schema::Ref(DefIx::new(1))), Relation::Fails);

    // A reference to no definition is not an answer either.
    assert_ne!(relation(&Schema::Ref(DefIx::new(9))), Relation::Fails);
}

/// Every kind's values are instances of the class, except booleans'.
///
/// The shape that separates the kind a complement may name from the one it may
/// not: `bool` is the only kind whose values are all of another kind too.
struct AllButBool;
impl Constants for AllButBool {}

impl LeafRelations for AllButBool {
    fn leaf_subtype(&self, _sub: &Schema, _sup: &Schema) -> Option<bool> {
        None
    }

    fn kind_derives_from(&self, kind: Kind, _class: ClassIx) -> Option<bool> {
        Some(kind != Kind::Bool)
    }
}

/// A complement holds a value of every kind its inner schema's is not.
///
/// The reading against a class asked one question, of the subject's own kind,
/// and a complement has none -- so `~int` against a class walked two
/// descriptors. It has better than a kind: it has every kind but one, and any
/// of them the class's order refutes names the witness. A value built as that
/// kind's builtin is outside the class, and outside the inner schema because
/// its kind is not that one.
///
/// `bool` is the kind that may not be named that way. Every boolean is an
/// integer, so `~int` holds no booleans and a boolean is no witness for it --
/// the one pair in the partition that shares values, and the reason the search
/// skips more than the excluded kind itself.
#[test]
fn a_complement_names_a_witness_from_the_kinds_its_inner_schema_is_not() {
    let class = Schema::Instance(ClassIx::new(0));
    // Beneath the witness guard, which is a question about the subject rather
    // than about this rule: proving a complement inhabited needs an oracle
    // that reads the classes, and the oracle here answers one question so that
    // the row can say which kind the search may name. The guard has its own
    // rows, and the query applies it to this answer as it does to every other.
    let relation = |sub: &Schema, oracle: &dyn LeafRelations| {
        let budget = Budget::new(DECISION_BUDGET);
        sub.subtype_by_rules(&class, &mut Cx::new(oracle, &[], &budget))
    };
    let not = |schema| Schema::Complement(Arc::new(schema));

    // Booleans are the only kind this class does not hold, and `~int` holds no
    // booleans, so it names no witness and the pair is undecided.
    assert_eq!(relation(&not(Schema::Int), &AllButBool), Relation::Unknown);
    // `~bool` is the same pair the other way: an integer that is not a boolean
    // is a value of kind `Int`, and this class holds every one of those.
    assert_eq!(relation(&not(Schema::Bool), &AllButBool), Relation::Unknown);

    // Against any other kind the boolean is a witness, because a boolean is
    // not a string and the class does not hold it.
    assert_eq!(relation(&not(Schema::Str), &AllButBool), Relation::Fails);
    assert_eq!(
        relation(
            &not(Schema::list(SeqShape::homogeneous(Schema::Int))),
            &AllButBool
        ),
        Relation::Fails
    );

    // A complement of a schema with no kind names no kinds to search, and an
    // oracle that declines the question answers nothing either.
    assert_eq!(
        relation(&not(Schema::Instance(ClassIx::new(1))), &AllButBool),
        Relation::Unknown
    );
    assert_eq!(
        relation(&not(Schema::Str), &NoLeafRelations),
        Relation::Unknown
    );
}

// THEORY: a-cut-reference-proves, the-decision-has-three-answers, the-descriptor-holds-no-cycle
/// A difference over a cut reference proves an inclusion, and refutes only
/// at a kind no cut reaches.
///
/// The descriptor holds no cycle, so a recursive schema reaches it unfolded
/// once with a lattice bound where the reference was -- the top on the subject's
/// side, the bottom on the supertype's. That widens the difference the reading
/// takes: `self⁺ ∧ ¬other⁻` contains `self ∧ ¬other` and is not contained by it.
/// An empty widening still proves the inclusion, and an inhabited one names a
/// value of the wider set rather than of the real one, so it decides nothing
/// at a kind a cut reaches.
///
/// The pair below is that shape: every list of `a`-strings is a value of the
/// fixpoint, and the cut leaves the supertype's own element empty, so the
/// widened difference holds the very lists the inclusion is about. A string
/// the pattern refuses is outside it at the strings, which the cut beneath the
/// lists leaves as they are, and that refutes.
#[test]
fn an_inhabited_difference_over_a_cut_reference_refutes_only_past_the_cut() {
    let words = |pattern: &str| Schema::Refine {
        base: Arc::new(Schema::Str),
        constraints: vec![Constraint::Regex(pattern.into())].into(),
    };
    // μX. list[X] | a*
    let defs = vec![Schema::union([
        Schema::list(SeqShape::homogeneous(Schema::Ref(DefIx::new(0)))),
        words("a*"),
    ])];
    let fixpoint = Schema::Ref(DefIx::new(0));
    let lists = Schema::list(SeqShape::homogeneous(words("a+")));

    assert_ne!(
        lists.subtype_relation_under(&fixpoint, &NoLeafRelations, &defs),
        Relation::Fails,
        "no list of a-strings lies outside the fixpoint"
    );
    assert_eq!(
        lists.descriptor_contained_in(&fixpoint, &NoLeafRelations, &defs),
        Relation::Unknown,
        "the widened difference holds lists, which the cut reaches"
    );
    assert_eq!(
        Schema::Str.descriptor_contained_in(&fixpoint, &NoLeafRelations, &defs),
        Relation::Fails,
        "\"b\" is a string outside the fixpoint, and no cut reaches the strings"
    );

    // Definitions in scope are not by themselves a cut. Neither side below
    // names one, so the difference is the real one and its inhabitant is a
    // counterexample -- the same refutation the pair earns with no definitions
    // at all. Widening what the cut covers to every pair asked alongside a
    // recursive schema would forfeit that refutation.
    let bounded = Schema::Refine {
        base: Arc::new(Schema::list(SeqShape::homogeneous(Schema::Int))),
        constraints: vec![Constraint::MinLen(2)].into(),
    };
    assert_eq!(
        Schema::list(SeqShape::homogeneous(Schema::Int)).descriptor_contained_in(
            &bounded,
            &NoLeafRelations,
            &defs
        ),
        Relation::Fails,
        "the empty list is a list of ints and is shorter than two"
    );
}

// THEORY: a-cut-reference-proves
/// A cut reaches the kind of the constructor nearest the root above it, and
/// every part of the universe where no constructor is: a reference cut at the
/// root of an unfolding, or beneath a refinement, a complement or an attribute
/// record, none of which builds values of one kind.
#[test]
fn a_cut_reaches_the_kind_of_the_constructor_above_it() {
    use crate::descr::lower::parts_a_cut_reaches;
    use crate::descr::{EVERY_PART, part};
    let at = |index| Schema::Ref(DefIx::new(index));
    let missing = at(9);
    let defs = [
        Schema::union([Schema::Int, Schema::list(SeqShape::homogeneous(at(0)))]),
        Schema::union([Schema::NoneType, at(0)]),
    ];
    let reach = |schema: &Schema| parts_a_cut_reaches(schema, &defs);
    let collection = |container, element: Schema| Schema::Coll {
        container,
        element: Arc::new(element),
    };
    assert_eq!(reach(&Schema::Int), 0, "no reference, no cut");
    assert_eq!(reach(&at(0)), part(Kind::List));
    assert_eq!(
        reach(&Schema::SelfRef(0)),
        EVERY_PART,
        "a build marker is cut"
    );
    assert_eq!(
        reach(&Schema::list(SeqShape::homogeneous(Schema::SelfRef(0)))),
        part(Kind::List)
    );
    assert_eq!(reach(&at(1)), EVERY_PART, "a definition named at the root");
    // A definition naming itself under no constructor unfolds once and is
    // cut, and a definition naming a wide union of itself stays inside the
    // walk's guard.
    let wide = Schema::union((0..100_usize).map(|least| Schema::Refine {
        base: Arc::new(Schema::list(SeqShape::homogeneous(at(0)))),
        constraints: vec![Constraint::MinLen(least)].into(),
    }));
    assert_eq!(
        reach(&wide),
        part(Kind::List),
        "a wide schema is walked whole"
    );
    let past_the_guard = Schema::union((0..40_000_usize).map(|least| Schema::Refine {
        base: Arc::new(Schema::Str),
        constraints: vec![Constraint::MinLen(least)].into(),
    }));
    // `CUT_WALK` is the figure the walk reads up to.
    assert_eq!(reach(&past_the_guard), EVERY_PART, "past the walk's guard");
    assert_eq!(
        reach(&Schema::tuple(SeqShape::homogeneous(at(1)))),
        part(Kind::Tuple),
        "the constructor nearest the root names the part"
    );
    assert_eq!(
        reach(&collection(CollKind::Set, missing.clone())),
        part(Kind::Set)
    );
    assert_eq!(
        reach(&collection(CollKind::FrozenSet, missing.clone())),
        part(Kind::FrozenSet)
    );
    assert_eq!(
        reach(&closed(vec![field("a", missing.clone(), true)])),
        part(Kind::Dict)
    );
    assert_eq!(
        reach(&Schema::Complement(Arc::new(at(0)))),
        part(Kind::List)
    );
    assert_eq!(
        reach(&Schema::AttrRecord {
            fields: vec![attribute("a", missing.clone())].into(),
        }),
        EVERY_PART
    );
    assert_eq!(
        reach(&Schema::Refine {
            base: Arc::new(missing),
            constraints: Vec::new().into(),
        }),
        EVERY_PART
    );
}

// THEORY: semantic-subtyping
/// A meet supertype is asked a member at a time where both deciders decline it
/// whole: a member the set representation refutes refutes the meet beside a
/// member no lowering reads, and a member that holds proves nothing beside it.
///
/// `str` is outside a pattern of `a`s at `""`, which the set representation
/// reads and the rules do not, and the predicate beside it refuses the whole
/// meet a lowering.
#[test]
fn a_meet_supertype_is_decided_a_member_at_a_time() {
    let refine = |base: Schema, constraint| Schema::Refine {
        base: Arc::new(base),
        constraints: vec![constraint].into(),
    };
    let pattern = refine(Schema::Str, Constraint::Regex("a+".into()));
    let opaque = refine(Schema::ANYTHING, Constraint::Predicate(PredIx::new(0)));
    let meet = Schema::Intersection(vec![pattern.clone(), opaque.clone()].into());
    assert!(
        !structural(&Schema::Str, &pattern),
        "the rules do not refute it"
    );
    assert_eq!(
        Schema::Str.descriptor_contained_in(&meet, &NoLeafRelations, &[]),
        Relation::Unknown,
        "the predicate refuses the meet a lowering"
    );
    assert_eq!(
        Schema::Str.subtype_relation_under(&meet, &NoLeafRelations, &[]),
        Relation::Fails
    );
    // A member neither reads, beside one that holds, leaves the meet open.
    assert_eq!(
        pattern.subtype_relation_under(&meet, &NoLeafRelations, &[]),
        Relation::Unknown
    );
}

/// The parts reading of a meet supertype reads what the rules answered of each
/// member at the root of the query rather than asking them again, so no goal
/// of the query is asked twice: the member the rules declined is read by the
/// set representation as before, and refutes the meet, and a member the rules
/// placed beside one nothing reads leaves it open. A meet wider than
/// [`MEMBERS_HELD`] keeps nothing, and its members are asked again.
#[test]
fn a_meet_supertypes_members_are_asked_once_a_query() {
    let refine = |base: Schema, constraint| Schema::Refine {
        base: Arc::new(base),
        constraints: vec![constraint].into(),
    };
    let pattern = refine(Schema::Str, Constraint::Regex("a+".into()));
    let opaque = refine(Schema::ANYTHING, Constraint::Predicate(PredIx::new(0)));
    let meet = Schema::Intersection(vec![pattern.clone(), opaque.clone()].into());
    for (subject, relation) in [
        (Schema::Str, Relation::Fails),
        (pattern.clone(), Relation::Unknown),
    ] {
        let (answer, counts) = goal_tests::goals::counted(|| {
            subject.subtype_relation_under(&meet, &NoLeafRelations, &[])
        });
        assert_eq!(answer, relation, "{subject:?}");
        assert!(counts.asked >= 2, "{subject:?}: {counts:?}");
        assert_eq!(counts.repeated, 0, "{subject:?}: {counts:?}");
    }
    // A member the rules placed is read as placed, though no set reading
    // reads it: `opaque` is a member of the subject, and the subject's pattern
    // is inside the meet's by the set reading alone.
    let holding = Schema::Intersection(
        vec![
            refine(Schema::Str, Constraint::Regex("a|aa+".into())),
            opaque.clone(),
        ]
        .into(),
    );
    let subject = Schema::Intersection(vec![opaque.clone(), pattern.clone()].into());
    assert_eq!(
        subject.subtype_relation_under(&holding, &NoLeafRelations, &[]),
        Relation::Holds
    );
    // The member refuted first, at the width kept and one past it.
    let first = refine(Schema::Str, Constraint::Regex("a+".into()));
    for (width, times) in [(MEMBERS_HELD, 1), (MEMBERS_HELD + 1, 2)] {
        let members: Vec<Schema> = [first.clone()]
            .into_iter()
            .chain(
                // Each holds `a`, so the members beside the opaque one meet in a
                // set, and no reading settles the meet before it asks them.
                (1..width - 1)
                    .map(|at| refine(Schema::Str, Constraint::Regex(format!("a+|b{{{at}}}")))),
            )
            .chain([opaque.clone()])
            .collect();
        assert_eq!(members.len(), width);
        let meet = Schema::Intersection(members.into());
        let (answer, asked) = goal_tests::goals::tabled(|| {
            Schema::Str.subtype_relation_under(&meet, &NoLeafRelations, &[])
        });
        assert_eq!(answer, Relation::Fails, "{width}");
        assert_eq!(
            asked.get(&(Schema::Str, first.clone())),
            Some(&times),
            "{width}"
        );
    }
}

/// The parts reading of a union subject reads what the rules answered of each
/// member at the root of the query rather than asking them again: each
/// member's goal against the supertype is asked once a query. The member the
/// rules placed -- a predicate's refinement, which is a branch of the
/// supertype -- is read as placed, and the member they declined is read past
/// the whole pair: `a+` is below the `a*` branch, which the narrowed pair
/// reads, and `str` is below no branch, which nothing reads.
#[test]
fn a_union_subjects_members_are_asked_once_a_query() {
    let refine = |base: Schema, constraint| Schema::Refine {
        base: Arc::new(base),
        constraints: vec![constraint].into(),
    };
    let opaque = refine(Schema::ANYTHING, Constraint::Predicate(PredIx::new(0)));
    let words = refine(Schema::Str, Constraint::Regex("a*".into()));
    let supertype = Schema::Union(vec![opaque.clone(), words].into());
    let a_plus = refine(Schema::Str, Constraint::Regex("a+".into()));
    for (members, read) in [
        (vec![opaque.clone(), Schema::Str], Relation::Unknown),
        (vec![opaque.clone(), a_plus], Relation::Holds),
    ] {
        let subject = Schema::Union(members.clone().into());
        let (answer, asked) = goal_tests::goals::tabled(|| {
            subject.subtype_relation_under(&supertype, &NoLeafRelations, &[])
        });
        assert_eq!(answer, read, "{subject:?}");
        for member in members {
            assert_eq!(
                asked.get(&(member.clone(), supertype.clone())),
                Some(&1),
                "{member:?}"
            );
        }
    }
}

/// A union is below where each member is, and outside where one is: a member
/// the rules decline does not end the reading while the query has a step left,
/// so a member after it that is refuted refutes the union -- below the root, a
/// member at a time, and at the root, where the members placed are kept.
#[test]
fn a_declined_member_leaves_the_rest_of_a_union_read() {
    let opaque = Schema::Refine {
        base: Arc::new(Schema::ANYTHING),
        constraints: vec![Constraint::Predicate(PredIx::new(0))].into(),
    };
    let members: Members = vec![opaque, Schema::Int].into();
    let budget = Budget::new(DECISION_BUDGET);
    let mut cx = Cx::new(&NoLeafRelations, &[], &budget);
    assert_eq!(
        Schema::each_below(members.iter(), &Schema::Str, &mut cx),
        Relation::Fails
    );
    budget.depth.set(1);
    assert_eq!(
        Schema::each_member_below_at_the_root(&members, &Schema::Str, &mut cx),
        Relation::Fails
    );
}

/// A union's record is read a bit a member: the parts reading takes a member
/// the rules placed as below the supertype and asks the set representation of
/// the rest, which reads no predicate, so the union holds where every member
/// was placed and declines where one was not. The root arm keeps the bit of
/// each member it placed, the second here.
#[test]
fn a_kept_union_is_read_a_member_at_a_time() {
    let opaque = |at| Schema::Refine {
        base: Arc::new(Schema::ANYTHING),
        constraints: vec![Constraint::Predicate(PredIx::new(at))].into(),
    };
    let members: Members = vec![opaque(0), opaque(1)].into();
    let union = Schema::Union(Arc::clone(&members));
    let other = opaque(2);
    for (placed, relation) in [
        (0b11, Relation::Holds),
        (0b01, Relation::Unknown),
        (0b10, Relation::Unknown),
        (0b00, Relation::Unknown),
    ] {
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&NoLeafRelations, &[], &budget);
        let query = cx.query();
        HELD.with_borrow_mut(|held| {
            *held = Some((query, other.clone(), Arc::clone(&members), placed, 0));
        });
        assert_eq!(
            union.decided_by_parts(&other, &mut cx, true),
            relation,
            "{placed:#b}"
        );
    }
    let below = Schema::Union(vec![opaque(1), opaque(3)].into());
    let budget = Budget::new(DECISION_BUDGET);
    let mut cx = Cx::new(&NoLeafRelations, &[], &budget);
    budget.depth.set(1);
    assert_eq!(
        Schema::each_member_below_at_the_root(&members, &below, &mut cx),
        Relation::Unknown
    );
    let kept = HELD.with_borrow_mut(Option::take);
    assert_eq!(
        kept.map(|(at, of, _, placed, refuted)| (at, of, placed, refuted)),
        Some((cx.query(), below, 0b10, 0))
    );
}

/// What the rules answered of a meet's members at a query's root is read back
/// by that query alone, for that subject and those members alone: another
/// query's record, another subject's and another meet's are none of its.
#[test]
fn a_kept_meet_is_read_back_by_its_own_query_and_pair() {
    let members: Members = vec![Schema::Int, Schema::Str].into();
    let budget = Budget::new(DECISION_BUDGET);
    let cx = Cx::new(&NoLeafRelations, &[], &budget);
    let query = cx.query();
    let keep = |number: u64, subject: &Schema, members: &Members| {
        HELD.with_borrow_mut(|held| {
            *held = Some((number, subject.clone(), Arc::clone(members), 0b10, 0));
        });
    };
    keep(query, &Schema::Bool, &members);
    assert_eq!(cx.held_below(&Schema::Bool, &members), Some(0b10));
    assert_eq!(
        cx.held_below(&Schema::Bool, &members),
        None,
        "taken as read"
    );
    keep(query + 1, &Schema::Bool, &members);
    assert_eq!(
        cx.held_below(&Schema::Bool, &members),
        None,
        "another query's"
    );
    keep(query, &Schema::Float, &members);
    assert_eq!(
        cx.held_below(&Schema::Bool, &members),
        None,
        "another subject's"
    );
    let spelled_alike: Members = vec![Schema::Int, Schema::Str].into();
    keep(query, &Schema::Bool, &spelled_alike);
    assert_eq!(
        cx.held_below(&Schema::Bool, &members),
        None,
        "another meet's"
    );
}

// THEORY: a-cut-reference-proves
/// A value of no kind refutes a pair past a cut as a value of a kind does, read
/// from the difference already built: a direct instance of a plain class is
/// outside a fixpoint holding every kind whole but the lists its cut sits under,
/// in one reading of the sets.
#[test]
fn a_value_of_no_kind_refutes_past_a_cut() {
    use super::goal_tests::goals::pairs_read_by_the_sets;
    struct Plain;
    impl Constants for Plain {
        fn class(&self, _index: ClassIx) -> Option<Class> {
            Some(Class::plain(0))
        }
    }
    impl LeafRelations for Plain {
        fn leaf_subtype(&self, _sub: &Schema, _sup: &Schema) -> Option<bool> {
            None
        }
        fn atom_denotes_a_set(&self, _atom: &Schema) -> Option<bool> {
            Some(true)
        }
    }
    let any = || Arc::new(Schema::ANYTHING);
    let defs = [Schema::union([
        Schema::NoneType,
        Schema::Int,
        Schema::Float,
        Schema::Str,
        Schema::Bytes,
        Schema::tuple(SeqShape::homogeneous(Schema::ANYTHING)),
        Schema::Coll {
            container: CollKind::Set,
            element: any(),
        },
        Schema::Coll {
            container: CollKind::FrozenSet,
            element: any(),
        },
        Schema::mapping(MapClause {
            key: Schema::ANYTHING,
            value: Schema::ANYTHING,
        }),
        Schema::list(SeqShape::homogeneous(Schema::Ref(DefIx::new(0)))),
    ])];
    let instance = Schema::Instance(ClassIx::new(0));
    let before = pairs_read_by_the_sets();
    assert_eq!(
        instance.descriptor_contained_in(&Schema::Ref(DefIx::new(0)), &Plain, &defs),
        Relation::Fails
    );
    assert_eq!(pairs_read_by_the_sets() - before, 1);
}

/// The goals holding a reference that one query declines are lowered from one
/// pool of [`GOALS_WORK`](super::GOALS_WORK) units between them: a query whose
/// pool is spent reads no such goal by the sets and leaves it unknown, a reading
/// draws the pool down by what its builds spent, and the next query starts a
/// pool of its own. A goal holding a reference on either side draws on it, and
/// one holding none draws on no pool.
#[test]
fn a_query_s_declined_goals_are_lowered_from_one_pool() {
    use super::goal_tests::goals::pairs_read_by_the_sets;
    let word = |pattern: &str| Schema::refine(Schema::Str, vec![Constraint::Regex(pattern.into())]);
    let defs = [Schema::union([
        Schema::Int,
        Schema::list(SeqShape::homogeneous(Schema::Ref(DefIx::new(0)))),
    ])];
    let holding = |pattern: &str| Schema::union([word(pattern), Schema::Ref(DefIx::new(0))]);
    let (plain, plain_other) = (word("a+"), word("b+"));
    let (subject, supertype) = (holding("a+"), holding("b+"));
    let budget = Budget::new(DECISION_BUDGET);
    let mut cx = Cx::new(&NoLeafRelations, &defs, &budget);
    cx.reads_leaves = true;
    super::GOALS_POOL.set((cx.query(), 0));
    let before = pairs_read_by_the_sets();
    assert_eq!(
        subject.a_goal_declined(&supertype, &mut cx),
        Relation::Unknown
    );
    assert_eq!(
        pairs_read_by_the_sets(),
        before,
        "a spent pool reads nothing"
    );
    for (one, other) in [(&subject, &plain_other), (&plain, &supertype)] {
        assert_eq!(one.a_goal_declined(other, &mut cx), Relation::Unknown);
        assert_eq!(
            pairs_read_by_the_sets(),
            before,
            "a reference on one side draws on the pool"
        );
    }
    assert_eq!(
        plain.a_goal_declined(&plain_other, &mut cx),
        Relation::Fails,
        "a goal holding no reference draws on no pool"
    );
    assert_eq!(pairs_read_by_the_sets() - before, 1);
    let budget = Budget::new(DECISION_BUDGET);
    let mut cx = Cx::new(&NoLeafRelations, &defs, &budget);
    cx.reads_leaves = true;
    assert_eq!(
        subject.a_goal_declined(&supertype, &mut cx),
        Relation::Fails
    );
    assert_eq!(
        pairs_read_by_the_sets() - before,
        2,
        "a new query, a new pool"
    );
    let (owner, left) = super::GOALS_POOL.get();
    assert_eq!(owner, cx.query());
    assert!(left < super::GOALS_WORK, "the reading drew the pool down");
}

/// A goal that spends what it is given leaves nothing of the pool in a question's first
/// asking and half of it in the second, so a goal behind it is read there. The half is
/// rounded up, so the last unit is drawn and the pool ends.
#[test]
fn a_goal_leaves_half_the_pool_in_a_second_asking() {
    let word = |pattern: &str| Schema::refine(Schema::Str, vec![Constraint::Regex(pattern.into())]);
    let defs = [Schema::union([
        Schema::Int,
        Schema::list(SeqShape::homogeneous(Schema::Ref(DefIx::new(0)))),
    ])];
    let holding = |pattern: &str| Schema::union([word(pattern), Schema::Ref(DefIx::new(0))]);
    let (subject, supertype) = (holding("a+"), holding("b+"));
    let left_of = |units: u64| {
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&NoLeafRelations, &defs, &budget);
        cx.reads_leaves = true;
        super::GOALS_POOL.set((cx.query(), units));
        assert_eq!(
            subject.a_goal_declined(&supertype, &mut cx),
            Relation::Unknown,
            "{units} units read no such goal"
        );
        super::GOALS_POOL.get().1
    };
    assert_eq!([left_of(1), left_of(4), left_of(5)], [0, 0, 0]);
    let again = super::SecondAsking::open();
    assert_eq!([left_of(1), left_of(4), left_of(5)], [0, 2, 2]);
    drop(again);
    assert_eq!(left_of(4), 0, "the first asking again");
}

// THEORY: emptiness-and-the-relation-below-nothing-are-two-procedures
/// A meet read empty is read empty with one more member, whatever the member is. The
/// records of a `flag` that is `on`, written as `on | off` less `off`, lie inside the JSON
/// values whose `flag` is absent or `on`. A complement beside the two hands the sets a goal
/// that spends the pool, before the one that settles the meet.
#[test]
fn a_meet_read_empty_stays_empty_beside_one_more_complement() {
    let (json, defs) = a_part_at_a_time::json();
    let word = |pattern: &str| Schema::refine(Schema::Str, vec![Constraint::Regex(pattern.into())]);
    let clause = |key: Schema, value: Schema| vec![MapClause { key, value }];
    let flagged = |schema: Schema, required: bool, rest: Schema| {
        let field = Field {
            name: "flag".into(),
            schema,
            required,
        };
        Schema::keyed_map(vec![field], clause(Schema::Str, rest))
    };
    let meet_of = |members: Vec<Schema>| Schema::meet_within(members, &defs);
    let on = meet_of(vec![word("off").complement(), word("off|on")]);
    let objects = Schema::keyed_map(Vec::new(), clause(Schema::Str, json.clone()));
    let dicts = Schema::keyed_map(Vec::new(), clause(Schema::ANYTHING, Schema::ANYTHING));
    let guarded = Schema::union([flagged(word("on"), false, json.clone()), dicts.complement()]);
    let empty = vec![
        objects,
        flagged(on, true, Schema::ANYTHING),
        meet_of(vec![guarded, json]).complement(),
    ];
    let is_read_empty = |members: Vec<Schema>| {
        let asked = meet_of(members);
        let below = asked.subtype_relation_under(&Schema::Nothing, &NoLeafRelations, &defs);
        (below, asked.is_empty_with(&NoLeafRelations, &defs))
    };
    assert_eq!(is_read_empty(empty.clone()), (Relation::Holds, true));
    for beside in [
        Schema::Int,
        Schema::list(SeqShape::homogeneous(Schema::Int)),
        Schema::keyed_map(Vec::new(), clause(Schema::Int, Schema::Int)),
    ] {
        let mut members = empty.clone();
        members.push(beside.clone().complement());
        assert_eq!(
            is_read_empty(members),
            (Relation::Holds, true),
            "{beside:?}"
        );
    }
}

/// A goal the asking by leaves hands the sets is read once a query, and charged as read
/// each time it is asked, so the memo changes no answer and no allowance; another
/// query reads it again.
#[test]
fn a_declined_goal_is_read_by_the_sets_once_a_query() {
    use super::goal_tests::goals::pairs_read_by_the_sets;
    let word = |pattern: &str| Schema::refine(Schema::Str, vec![Constraint::Regex(pattern.into())]);
    let (subject, supertype) = (word("a+"), word("b+"));
    let budget = Budget::new(DECISION_BUDGET);
    let mut cx = Cx::new(&NoLeafRelations, &[], &budget);
    cx.reads_leaves = true;
    let before = pairs_read_by_the_sets();
    let first = subject.a_goal_declined(&supertype, &mut cx);
    let once = DECISION_BUDGET - budget.left();
    // A second pair between the two asks: the memo holds both.
    let between = word("c+");
    assert_eq!(subject.a_goal_declined(&between, &mut cx), Relation::Fails);
    let again = subject.a_goal_declined(&supertype, &mut cx);
    assert_eq!(first, Relation::Fails, "the sets refute it");
    assert_eq!(again, first, "the memo's answer is the reading's");
    assert_eq!(pairs_read_by_the_sets() - before, 2, "each pair read once");
    assert_eq!(
        DECISION_BUDGET - budget.left(),
        3 * once,
        "charged each time"
    );
    let other = Budget::new(DECISION_BUDGET);
    let mut cx = Cx::new(&NoLeafRelations, &[], &other);
    cx.reads_leaves = true;
    assert_eq!(subject.a_goal_declined(&supertype, &mut cx), first);
    assert_eq!(
        pairs_read_by_the_sets() - before,
        3,
        "another query reads it again"
    );
}

/// A meet two of whose members share no value is below anything, read before
/// a member is asked against the supertype: a float and a mapping meet in
/// nothing, so the meet is below a fixpoint of lists and mappings in one step
/// rather than after each member has walked it.
#[test]
fn an_empty_meet_is_below_anything_before_its_members_are_asked() {
    let fixpoint = Schema::Ref(DefIx::new(0));
    let defs = [Schema::union([
        Schema::list(SeqShape::homogeneous(fixpoint.clone())),
        Schema::mapping(MapClause {
            key: Schema::Str,
            value: fixpoint.clone(),
        }),
    ])];
    let empty = Schema::Intersection(
        vec![
            Schema::Float,
            Schema::mapping(MapClause {
                key: Schema::Str,
                value: fixpoint.clone(),
            }),
        ]
        .into(),
    );
    let budget = Budget::new(DECISION_BUDGET);
    let answer = empty.is_subtype_rec(&fixpoint, &mut Cx::new(&NoLeafRelations, &defs, &budget));
    assert_eq!(answer, Relation::Holds);
    assert_eq!(
        DECISION_BUDGET - budget.left(),
        1,
        "one step, the pair's own"
    );
}

/// A set of one literal is counted by the oracle, not by the node.
///
/// A set holds each member once, so `MinLen(n)` over an element asks it for `n`
/// values that differ -- and how many a `Literal` denotes is the oracle's
/// answer. `Literal[c]` is the values of `c`'s type equal to `c`, which is one
/// where that type's equality is the one the oracle reads, more than one where
/// `__eq__` answers for its siblings, and none where the constant equals
/// nothing. Counting every literal as one proved a set of two of them empty
/// while a two-member set validated against it, and proved a set of one
/// *inhabited* where the constant denotes no value at all.
///
/// The question asked is the one the oracle already answers for a pair, put to
/// the constant against itself: `Some(false)` is "a value, and equality here is
/// one I read", `Some(true)` is the empty singleton, and a decline leaves the
/// count unread.
#[test]
fn a_set_of_literals_is_counted_by_what_the_oracle_reads() {
    /// Constant zero is an ordinary value; constant one equals nothing, as
    /// `nan` does; constant two is of a type whose equality this cannot read.
    struct Counted;

    impl Constants for Counted {}

    impl LeafRelations for Counted {
        fn leaf_subtype(&self, _: &Schema, _: &Schema) -> Option<bool> {
            None
        }
        fn literals_disjoint(&self, left: ConstIx, right: ConstIx) -> Option<bool> {
            match (left.get(), right.get()) {
                (0, 0) => Some(false),
                (1, 1) => Some(true),
                _ => None,
            }
        }
    }

    let set_of = |constant: usize, least: usize| {
        Schema::refine(
            Schema::set(Schema::Literal(ConstIx::new(constant))),
            vec![Constraint::MinLen(least)],
        )
    };

    // One value, so one member: a bound of one is met and a bound of two is not.
    assert_eq!(set_of(0, 1).verdict_under(&Counted), Verdict::Inhabited);
    assert_eq!(set_of(0, 2).verdict_under(&Counted), Verdict::Empty);

    // A constant equal to nothing denotes no value, so even one member is too
    // many -- and reading it as one would report this inhabited, which is a
    // refutation standing on a value that does not exist.
    assert_eq!(set_of(1, 1).verdict_under(&Counted), Verdict::Empty);

    // A constant the oracle cannot read leaves the count unread, in both
    // directions: neither bound is decided.
    assert_eq!(set_of(2, 1).verdict_under(&Counted), Verdict::Unknown);
    assert_eq!(set_of(2, 2).verdict_under(&Counted), Verdict::Unknown);

    // And a bound of zero is met by the empty set, whatever the element says.
    let none_at_all = Schema::refine(
        Schema::set(Schema::Literal(ConstIx::new(1))),
        vec![Constraint::MaxLen(3)],
    );
    assert_eq!(none_at_all.verdict_under(&Counted), Verdict::Inhabited);
}

/// An exhausted budget declines; it never refutes.
///
/// The contract the three-valued answer exists for. A `Fails` claims a value of
/// the subject lies outside the other schema, and a bail-out has found no such
/// value -- it has run out of allowance. Reading the boolean cannot tell the two
/// apart, so a test asking `is_subtype_of` sees the conservative answer without
/// saying which of the two it is, and a budget that refuted would be unsound in
/// exactly the direction nothing would look.
///
/// The allowance is a parameter, so it is driven rather than provoked: each pair
/// is asked twice, once with the allowance a caller gets and once with one too
/// small to reach any arm. The first answer is what the rules decide and the
/// second is what running out gives, and the rows are chosen so the first is a
/// **refutation** -- which is what makes the second a change of answer rather
/// than a pair that declines either way.
#[test]
fn an_exhausted_budget_declines_and_does_not_refute() {
    let pairs: Vec<(Schema, Schema)> = vec![
        // Two disjoint kinds: refuted by the regions.
        (Schema::Int, Schema::Str),
        // A container against a scalar, refuted by the kinds.
        (
            Schema::list(SeqShape::homogeneous(Schema::Int)),
            Schema::Int,
        ),
        // A union whose second member leaves the supertype.
        (Schema::union(vec![Schema::Int, Schema::Str]), Schema::Int),
        // A fixed sequence against one of another arity.
        (
            Schema::tuple(SeqShape::fixed([Schema::Int, Schema::Int])),
            Schema::tuple(SeqShape::fixed([Schema::Int])),
        ),
        // A record missing a key the supertype requires.
        (
            Schema::record(Vec::new(), Openness::Open),
            Schema::record(
                vec![Field {
                    name: "a".into(),
                    schema: Schema::Int,
                    required: true,
                }],
                Openness::Closed,
            ),
        ),
    ];
    for (subject, supertype) in pairs {
        let full = Budget::new(DECISION_BUDGET);
        assert_eq!(
            subject.subtype_relation(&supertype, &NoLeafRelations, &[], &full),
            Relation::Fails,
            "the row is chosen because the rules refute it: {subject:?}"
        );
        // And with nothing to spend, the same pair declines rather than
        // reporting the refutation it has not reached.
        let spent = Budget::new(0);
        assert_eq!(
            subject.subtype_relation(&supertype, &NoLeafRelations, &[], &spent),
            Relation::Unknown,
            "an exhausted budget refuted {subject:?} against {supertype:?}"
        );
    }
}

/// Two directions sharing one allowance leave the second declining, and the
/// equivalence that reads both is conservative rather than a claim.
#[test]
fn a_shared_budget_declines_the_direction_it_cannot_reach() {
    // A pair the terms alone do not place, so each direction needs a rule: a
    // member of the union would be placed in it with nothing to spend.
    let left = Schema::union(vec![Schema::Int, Schema::Str]);
    let right = Schema::Bool;
    // One budget for both directions, which is the shape `is_equivalent` spends.
    let shared = Budget::new(0);
    assert_eq!(
        left.subtype_relation(&right, &NoLeafRelations, &[], &shared),
        Relation::Unknown
    );
    assert_eq!(
        right.subtype_relation(&left, &NoLeafRelations, &[], &shared),
        Relation::Unknown,
        "a direction with nothing left to spend declines"
    );
    // With an allowance the two answer, and they answer differently -- which is
    // what says the declines above are the budget rather than the pair.
    let full = Budget::new(DECISION_BUDGET);
    assert_eq!(
        right.subtype_relation(&left, &NoLeafRelations, &[], &full),
        Relation::Holds
    );
}

/// A self-reference is the marker a builder leaves behind, and every decider
/// declines it.
///
/// `ir.rs` gives it the empty set and says in the same breath that "every
/// decider reads it as a schema it cannot relate". Both halves are deliberate: a
/// finished schema holds none, so deciding it buys nothing, and declining is
/// sound whatever it denotes. The row exists because nothing else in the suite
/// asks -- the node is unreachable through the frontend, so a rule that started
/// answering for it would be a widening nobody chose.
#[test]
fn a_self_reference_is_declined_by_every_decider() {
    let marker = Schema::SelfRef(7);
    let others = [
        Schema::Int,
        Schema::list(SeqShape::homogeneous(Schema::Int)),
    ];
    for other in &others {
        assert_eq!(
            marker.subtype_relation_under(other, &NoLeafRelations, &[]),
            Relation::Unknown,
            "a marker related to {other:?}"
        );
        assert_eq!(
            other.subtype_relation_under(&marker, &NoLeafRelations, &[]),
            Relation::Unknown,
            "{other:?} related to a marker"
        );
    }
    // The two lattice bounds are the pairs decided without reading it at all:
    // everything is below the top and the bottom is below everything, whatever
    // the schema on the other side denotes.
    assert_eq!(
        marker.subtype_relation_under(&Schema::ANYTHING, &NoLeafRelations, &[]),
        Relation::Holds
    );
    assert_eq!(
        Schema::Nothing.subtype_relation_under(&marker, &NoLeafRelations, &[]),
        Relation::Holds
    );
    // And the other halves of those two pairs are declines, since deciding one
    // would mean reading the marker.
    assert_eq!(
        Schema::ANYTHING.subtype_relation_under(&marker, &NoLeafRelations, &[]),
        Relation::Unknown
    );
    assert_eq!(
        marker.subtype_relation_under(&Schema::Nothing, &NoLeafRelations, &[]),
        Relation::Unknown
    );
    // And emptiness declines it too, rather than claiming the set its doc gives.
    assert_eq!(marker.verdict(), Verdict::Unknown);
    assert!(!marker.is_empty(), "a decline folds to `not proven empty`");
}

/// An attribute record relates through the values that carry its attributes.
///
/// The node behind every dataclass, and the one with the fewest relation rows.
/// It carries no kind of its own -- it constrains a value *within* whatever kind
/// the value has -- so a pair naming it is decided by whether an object carrying
/// those attributes must be of the other schema's kind. Each row below names the
/// value that settles it, in the comment, and `tests/test_theory_matrix.py`
/// carries the ones a walk can check. A builtin kind's own values carry no
/// `__dict__`, so a record is never read as satisfied by one: which names the
/// builtin defines is not something the core holds.
#[test]
fn an_attribute_record_relates_through_the_objects_that_carry_it() {
    let attrs = Schema::attr_record(vec![attribute("x", Schema::Int)]);
    // Refuted: an object carrying an `x` need not be an integer, a string or a
    // list, and a value of each kind is the witness.
    for other in [
        Schema::Int,
        Schema::Str,
        Schema::list(SeqShape::homogeneous(Schema::Int)),
    ] {
        assert_eq!(
            attrs.subtype_relation_under(&other, &NoLeafRelations, &[]),
            Relation::Fails,
            "an object with an `x` is not always {other:?}"
        );
    }
    // The other direction declines. The witness would be an exact integer, the
    // value the kind holds without a subclass being assumed, and whether it
    // lacks an attribute is its builtin's namespace -- it has no `x` and it has
    // a `real` -- which the core does not hold.
    assert_eq!(
        Schema::Int.subtype_relation_under(&attrs, &NoLeafRelations, &[]),
        Relation::Unknown
    );
    // Proven: itself, the top above it, and the bottom below it.
    assert_eq!(
        attrs.subtype_relation_under(&attrs, &NoLeafRelations, &[]),
        Relation::Holds
    );
    assert_eq!(
        attrs.subtype_relation_under(&Schema::ANYTHING, &NoLeafRelations, &[]),
        Relation::Holds
    );
    assert_eq!(
        Schema::Nothing.subtype_relation_under(&attrs, &NoLeafRelations, &[]),
        Relation::Holds
    );
    // A wider attribute record asks for more, so the narrower one is not below
    // it: an object with only an `x` is the witness.
    let wider = Schema::attr_record(vec![
        attribute("x", Schema::Int),
        attribute("y", Schema::Int),
    ]);
    assert_eq!(
        wider.subtype_relation_under(&attrs, &NoLeafRelations, &[]),
        Relation::Holds
    );
    assert_ne!(
        attrs.subtype_relation_under(&wider, &NoLeafRelations, &[]),
        Relation::Holds
    );
}

// THEORY: recursive-subtyping, the-trail-holds-terms, the-assumption-set-is-popped
/// The trail a decision carries is left exactly as it was found.
///
/// The coinductive rule is that a goal already under way is *assumed*: the pair
/// is pushed before the definition is entered and popped after. The pop is what
/// makes the assumption scoped to the branch that made it, and nothing had
/// asserted it happens. An unbalanced trail is not a crash and not a wrong
/// answer on the branch that leaked -- it is a wrong answer on a *sibling*,
/// which inherits an assumption it never made and proves a goal coinductively
/// that has no proof. That is unsoundness reachable only through a second query.
///
/// Driven over pairs that make the rule work: a reference against a reference,
/// a definition that names another, a union of them, and a pair the rules
/// refute rather than prove, since a refutation returns by a different path.
#[test]
fn a_decision_leaves_the_trail_it_was_given() {
    let defs = vec![
        // 0: a list of itself, the fixpoint a `recursive` builds.
        Schema::list(SeqShape::homogeneous(Schema::Ref(DefIx::new(0)))),
        // 1: the same set written through a second definition.
        Schema::list(SeqShape::homogeneous(Schema::Ref(DefIx::new(1)))),
        // 2: a definition naming another, so the trail grows by two.
        Schema::list(SeqShape::homogeneous(Schema::Ref(DefIx::new(0)))),
    ];
    let reference = |index| Schema::Ref(DefIx::new(index));
    let pairs: Vec<(Schema, Schema)> = vec![
        (reference(0), reference(1)),
        (reference(0), reference(2)),
        (reference(2), reference(0)),
        (
            Schema::union(vec![Schema::Int, reference(0)]),
            Schema::union(vec![Schema::Int, reference(1)]),
        ),
        // Refuted rather than proved: the return path is the other one.
        (reference(0), Schema::Int),
        (Schema::Int, reference(0)),
    ];
    for (sub, sup) in pairs {
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&NoLeafRelations, &defs, &budget);
        let _ = sub.is_subtype_rec(&sup, &mut cx);
        assert!(
            cx.trail().is_empty(),
            "{sub:?} <= {sup:?} left {} assumption(s) behind",
            cx.trail().len()
        );
    }
}

// THEORY: recursive-subtyping, the-assumption-set-is-popped
/// A trail that was not empty to begin with comes back as it was.
///
/// The same property, asked where a caller has already assumed something: the
/// decision may add to the trail and must leave the caller's entries in place
/// and in order. A rule that cleared the trail instead of popping its own
/// entries passes the test above and fails this one.
#[test]
fn a_decision_leaves_an_assumption_it_did_not_make() {
    let defs = vec![Schema::list(SeqShape::homogeneous(Schema::Ref(
        DefIx::new(0),
    )))];
    let seeded: Vec<(Schema, Schema)> =
        vec![(Schema::Str, Schema::Bytes), (Schema::Int, Schema::Float)];
    let budget = Budget::new(DECISION_BUDGET);
    let mut cx = Cx::new(&NoLeafRelations, &defs, &budget);
    cx.opening().trail = seeded.clone();
    let _ = Schema::Ref(DefIx::new(0)).is_subtype_rec(&Schema::Ref(DefIx::new(0)), &mut cx);
    assert_eq!(
        cx.trail(),
        seeded,
        "the caller's assumptions did not survive"
    );
}

proptest! {
    // A bounded shrink, so a broken bound cannot turn a caught mutation into a
    // run that outlasts a sweep: see `budget::law`.
    #![proptest_config(ProptestConfig {
        max_shrink_time: 2_000,
        ..ProptestConfig::default()
    })]

    // THEORY: the-assumption-set-is-popped
    /// A query gives the context's two stacks back as it was given them, over
    /// drawn schemas and drawn definitions.
    ///
    /// The rows above hold the trail on fixed pairs. The context carries
    /// `visiting` beside it a whole query long, so a frame of either recursion
    /// that left an entry behind would hand every later question in the query a
    /// hypothesis it never made: a goal discharged with no proof, or a
    /// reference read as a cycle it is not on. Both recursions are asked from a
    /// context seeded with entries of its own, so a rule that cleared a stack
    /// instead of popping its own entries fails as surely as one that leaked.
    #[test]
    fn a_query_gives_its_stacks_back_as_it_was_given_them(
        a in crate::laws::recursive_schema(),
        b in crate::laws::recursive_schema(),
        defs in crate::laws::drawn_defs(),
    ) {
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&NoLeafRelations, &defs, &budget);
        let trail = vec![(Schema::Str, Schema::Bytes)];
        // A definition no drawn table holds, so the seed is never read as a
        // cycle and the verdict below is the one an empty list reaches.
        let visiting = vec![DefIx::new(defs.len())];
        cx.opening().trail.clone_from(&trail);
        let _ = a.is_subtype_rec(&b, &mut cx);
        prop_assert_eq!(cx.trail(), &trail);
        prop_assert!(cx.visiting().is_empty());
        cx.opening().visiting.clone_from(&visiting);
        let _ = a.verdict_rec(&mut cx);
        prop_assert_eq!(cx.visiting(), &visiting);
        prop_assert_eq!(cx.trail(), &trail);
    }

    // THEORY: two-fixpoints-one-procedure
    /// A reference being resolved is read as empty at positive positions only,
    /// over drawn schemas and drawn definitions.
    ///
    /// Read there, it can only shrink what a question asks about: the meet
    /// `S ∧ ¬T` a goal decides, or the schema an emptiness reads. So an answer
    /// with a definition on `visiting` is a proof about a smaller set or a
    /// refutation standing on one of its values, which is a value of the real
    /// one, and a goal proved with nothing being resolved is never refuted with
    /// a definition on the list, nor an emptiness proved found inhabited. A
    /// hypothesis read at a negative position -- a reference in a supertype, or
    /// under a complement, read as empty -- refutes what holds, and fails this.
    #[test]
    fn a_reference_being_resolved_refutes_nothing_that_holds(
        a in crate::laws::recursive_schema(),
        b in crate::laws::recursive_schema(),
        defs in crate::laws::drawn_defs(),
        which in 0usize..2,
    ) {
        let read = |hypothesis: bool| {
            let budget = Budget::new(DECISION_BUDGET);
            let mut cx = Cx::new(&NoLeafRelations, &defs, &budget);
            if hypothesis {
                cx.opening().visiting.push(DefIx::new(which));
            }
            let relation = a.is_subtype_rec(&b, &mut cx);
            let budget = Budget::new(DECISION_BUDGET);
            let mut cx = Cx::new(&NoLeafRelations, &defs, &budget);
            if hypothesis {
                cx.opening().visiting.push(DefIx::new(which));
            }
            (relation, a.verdict_rec(&mut cx))
        };
        let (relation, verdict) = read(false);
        let (relation_under, verdict_under) = read(true);
        prop_assert!(
            relation != Relation::Holds || relation_under != Relation::Fails,
            "{a:?} <= {b:?} is proved, and refuted with {which} on `visiting`, under {defs:?}"
        );
        prop_assert!(
            verdict != Verdict::Empty || verdict_under != Verdict::Inhabited,
            "{a:?} is proved empty, and inhabited with {which} on `visiting`, under {defs:?}"
        );
    }
}

// THEORY: two-fixpoints-one-procedure
/// A supertype's branch is not dropped by reading a definition being resolved
/// as empty.
///
/// `D0 = set | list[D0]` and `D1 = frozenset | list[D0]`, so `D1` is below
/// `frozenset | D0`: its list branch is one of `D0`'s. With `D0` on `visiting`
/// the meet of `D1`'s list branch and the supertype's branch `D0` reads that
/// `D0` as empty, the branch is dropped, and the pair is refuted -- the
/// hypothesis read at a negative position the law above draws. A supertype's
/// part is told apart from the subject by kinds alone while a definition is
/// being resolved, and the pair is not refuted.
#[test]
fn a_definition_being_resolved_drops_no_branch_of_the_supertype() {
    let list_of_d0 = Schema::list(SeqShape::homogeneous(Schema::Ref(DefIx::new(0))));
    let frozen = Schema::frozen_set(Schema::ANYTHING);
    let defs = vec![
        Schema::Union(vec![Schema::set(Schema::ANYTHING), list_of_d0.clone()].into()),
        Schema::Union(vec![frozen.clone(), list_of_d0].into()),
    ];
    let subject = Schema::Ref(DefIx::new(1));
    let supertype = Schema::Union(vec![frozen, Schema::Ref(DefIx::new(0))].into());
    for resolving in [false, true] {
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&NoLeafRelations, &defs, &budget);
        if resolving {
            cx.opening().visiting.push(DefIx::new(0));
        }
        let relation = subject.is_subtype_rec(&supertype, &mut cx);
        if resolving {
            assert_ne!(relation, Relation::Fails, "refuted with D0 being resolved");
        } else {
            assert_eq!(relation, Relation::Holds);
        }
    }
}

// THEORY: two-fixpoints-one-procedure
/// While a definition is being resolved, a part of the supertype is told apart
/// from the subject by the kinds each may hold, a reference read through its
/// definition.
///
/// `t = ({"a": list[list[[]]]} | dict[str, t]) & ~dict[str, t]` holds the
/// record: its field is a list, and every value of `t` is a dict. Resolving `t`
/// asks whether the record is below `dict[str, t]`, which turns on whether the
/// list is apart from `t` -- asked while `t` is being resolved, so its meet is
/// not built, and the kinds answer: a list against the dicts `t` holds.
#[test]
fn a_part_of_the_supertype_is_told_apart_by_kinds_while_a_definition_is_resolved() {
    let by_str = |value: Schema| Schema::KeyedMap {
        fields: Vec::new().into(),
        defaults: vec![MapClause::of(Schema::Str, value)].into(),
    };
    let empty_list = Schema::list(SeqShape {
        prefix: Vec::new().into(),
        tail: None,
    });
    let nested = Schema::list(SeqShape::homogeneous(Schema::list(SeqShape::homogeneous(
        empty_list,
    ))));
    let t = Schema::Ref(DefIx::new(0));
    let defs = vec![Schema::Intersection(
        vec![
            Schema::Union(vec![closed(vec![field("a", nested, true)]), by_str(t.clone())].into()),
            Schema::Complement(Arc::new(by_str(t.clone()))),
        ]
        .into(),
    )];
    let budget = Budget::new(DECISION_BUDGET);
    let mut cx = Cx::new(&NoLeafRelations, &defs, &budget);
    assert_eq!(t.verdict_rec(&mut cx), Verdict::Inhabited);
}

// THEORY: two-fixpoints-one-procedure
/// A union a meet holds twice, once bare and once inside another member, is
/// distributed with every copy of it taken out of the branch.
///
/// A fractional number met with `None | NUMBER` and a recursive universe: the
/// universe's reference opens the meet, and every union in it is then
/// distributed. `int | float` is a member and also sits inside `NUMBER`, so the
/// `float` branch of the copy inside `NUMBER`, met with the rest, is the meet
/// already open when the bare copy is left in it -- reached again without a
/// constructor between, and read as empty as a cycle under one is. A branch of
/// a union is inside it, so the copies go, and the meet holds `0.5`.
#[test]
fn a_union_met_twice_is_distributed_once() {
    let not_bool = Schema::Complement(Arc::new(Schema::Bool));
    let number = Schema::Intersection(
        vec![
            Schema::union([Schema::Int, Schema::Float]),
            not_bool.clone(),
        ]
        .into(),
    );
    let integral = Schema::Refine {
        base: Arc::new(Schema::Float),
        constraints: vec![Constraint::MultipleOf(OperandIx::new(0))].into(),
    };
    let integer =
        Schema::Intersection(vec![Schema::union([Schema::Int, integral]), not_bool.clone()].into());
    let universe = Schema::union([
        Schema::Float,
        Schema::list(SeqShape::homogeneous(Schema::Ref(DefIx::new(0)))),
    ]);
    let defs = vec![universe];
    let meet = Schema::Intersection(
        vec![
            Schema::union([Schema::NoneType, number]),
            Schema::union([Schema::Int, Schema::Float]),
            not_bool,
            Schema::Complement(Arc::new(integer)),
            Schema::Ref(DefIx::new(0)),
        ]
        .into(),
    );
    assert!(!meet.is_empty_under(&defs), "{meet:?} holds 0.5");
}

// THEORY: two-fixpoints-one-procedure
/// A record minus records met inside a definition asks its goals while the
/// definition is being resolved, and answers as the set does.
///
/// The definition's one branch without a back edge is a closed record of an
/// optional `a` met with the complement of the `str`-keyed mapping, which holds
/// every dict the record holds, so the meet is empty and the definition has no
/// base case. Deciding the meet subtracts the mapping from the record, asking
/// whether each of the record's slots is below the mapping's with the
/// definition on `visiting`. The deep law suite drew it.
#[test]
fn a_record_minus_records_inside_a_definition_asks_its_goals_there() {
    let any = Schema::Anything(Spelling::Any);
    let mapping = Schema::keyed_map(
        Vec::new(),
        vec![MapClause {
            key: Schema::Str,
            value: any.clone(),
        }],
    );
    let record = Schema::record(
        vec![Field {
            name: "a".into(),
            schema: any,
            required: false,
        }],
        Openness::Closed,
    );
    let body = Schema::Union(
        vec![
            Schema::Intersection(vec![Schema::Complement(Arc::new(mapping)), record].into()),
            Schema::tuple(SeqShape::fixed([Schema::Int, Schema::Ref(DefIx::new(0))])),
        ]
        .into(),
    );
    let other = Schema::Union(
        vec![
            Schema::record(Vec::new(), Openness::Closed),
            Schema::record(
                vec![Field {
                    name: "n".into(),
                    schema: Schema::Ref(DefIx::new(1)),
                    required: false,
                }],
                Openness::Closed,
            ),
        ]
        .into(),
    );
    let defs = vec![body.clone(), other];
    let reference = Schema::Ref(DefIx::new(0));
    assert!(reference.is_empty_under(&defs));
    assert!(body.is_empty_under(&defs));
    for (sub, sup) in [(&reference, &body), (&body, &reference)] {
        assert_eq!(
            sub.subtype_relation_under(sup, &NoLeafRelations, &defs),
            Relation::Holds,
            "{sub:?} <= {sup:?}"
        );
    }
}

// THEORY: recursive-subtyping, the-trail-holds-terms
/// The assumption rule fires on the pair it was given and on no other.
///
/// A goal on the trail is assumed to hold: that is the coinduction, and it is
/// sound because a pair only reaches the trail by being entered through a
/// reference, which the frontend refuses to build unguarded. The risk is not
/// that the rule fires -- it is that it fires on the *wrong* pair, through an
/// assumption read positionally, or by a test coarser than equality, or by one
/// side alone. Any of those lets an unrelated goal discharge a real one, and
/// the answer is then a proof of something with no proof.
///
/// Asked in two groups, because the trail is consulted at one place and the
/// decision does not always reach it.
///
/// A pair the **regions settle** is settled before any assumption is read:
/// `int <= str` is refuted by the kinds, and stays refuted with the goal itself
/// on the trail. That is the stronger property of the two, and the one worth
/// having -- a descriptor answer is not a thing a hypothesis can overturn.
///
/// A pair the rules **descend into** is where the trail is consulted, and there
/// the pair is assumed. The four readings below say it is keyed by the pair:
/// the converse, one side alone, and an unrelated pair each move nothing, while
/// the pair itself discharges the goal. Without that last line the four would
/// be evidence that the rule never fires rather than evidence of what it fires
/// on.
#[test]
fn an_assumption_is_read_as_the_pair_it_is() {
    let list = |element| Schema::list(SeqShape::homogeneous(element));
    let decide = |sub: &Schema, sup: &Schema, seed: Vec<(Schema, Schema)>| {
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&NoLeafRelations, &[], &budget);
        cx.opening().trail = seed;
        sub.is_subtype_rec(sup, &mut cx)
    };

    // Settled by the regions: no hypothesis reaches them.
    for (sub, sup) in [
        (Schema::Int, Schema::Int),
        (Schema::Int, Schema::Str),
        (
            Schema::union(vec![Schema::Int, Schema::Str]),
            Schema::ANYTHING,
        ),
    ] {
        let bare = decide(&sub, &sup, Vec::new());
        for seed in [
            vec![(Schema::Bytes, Schema::Float)],
            vec![(sup.clone(), sub.clone())],
            vec![(sub.clone(), sup.clone())],
        ] {
            assert_eq!(
                bare,
                decide(&sub, &sup, seed),
                "a hypothesis moved {sub:?} <= {sup:?}, which the regions settle"
            );
        }
    }

    // Descended into, which is where the trail is read.
    let (sub, sup) = (list(Schema::Int), list(Schema::Str));
    let bare = decide(&sub, &sup, Vec::new());
    assert!(
        !bare.holds(),
        "the row is chosen because the rules refute it"
    );
    for (seed, what) in [
        (vec![(Schema::Bytes, Schema::Float)], "an unrelated pair"),
        (vec![(sup.clone(), sub.clone())], "the converse"),
        (vec![(sub.clone(), Schema::Bytes)], "a shared subject"),
        (vec![(Schema::Bytes, sup.clone())], "a shared supertype"),
    ] {
        assert_eq!(
            bare,
            decide(&sub, &sup, seed),
            "{what} discharged {sub:?} <= {sup:?}"
        );
    }
    assert!(
        decide(&sub, &sup, vec![(sub.clone(), sup.clone())]).holds(),
        "the pair itself did not discharge the goal, so the rule never fired"
    );
}

// THEORY: the-decision-has-three-answers
/// A union narrowed to one branch carries that branch's refutation.
///
/// `A ⊆ X ∪ Y` with `A ∩ Y = ∅` is `A ⊆ X`, and the branch left over answers
/// for the whole union in both directions. The refutation is the direction that
/// needs the narrowing: the rules refute against a single supertype and carry
/// no arm that refutes against a union, so a subject handed the branch it has
/// left is refuted where the same subject handed a union of that one branch
/// comes back undecided.
///
/// The branch that remains is one the subject *meets*, because a branch it
/// shares no value with is dropped by the same pass and the two arms answer
/// for different reasons. `{"a": int}` and `{"a": bool}` share every dict whose
/// `a` is a bool, so neither drops the other, and the wider one is still not
/// below the narrower. Beside it, the row where every branch goes: a subject
/// outside all of them is outside the union, and refutes on any value it holds.
///
/// Each row is asked at a query's root and a level below it, since the root
/// asks a union's branches out of line (`each_branch_at_the_root`) and a goal
/// below it asks them in the rule itself.
#[test]
fn a_union_narrowed_to_one_branch_refutes_where_that_branch_does() {
    let relation = |sub: &Schema, sup: &Schema| {
        let budget = Budget::new(DECISION_BUDGET);
        let at_the_root = sub.subtype_relation(sup, &NoLeafRelations, &[], &budget);
        let budget = Budget::new(DECISION_BUDGET);
        budget.depth.set(1);
        let below_it = sub.subtype_relation(sup, &NoLeafRelations, &[], &budget);
        assert_eq!(at_the_root, below_it, "{sub:?} <= {sup:?} below the root");
        at_the_root
    };
    let record = |ty: Schema| closed(vec![field("a", ty, true)]);
    let subject = record(Schema::Int);

    assert_eq!(
        relation(&subject, &record(Schema::Bool)),
        Relation::Fails,
        "the branch alone refutes, which is what the narrowing has to keep"
    );
    assert_eq!(
        relation(
            &subject,
            &Schema::union([record(Schema::Bool), Schema::NoneType])
        ),
        Relation::Fails,
        "and the `None` branch shares no value with a record, so it drops out"
    );
    assert_eq!(
        relation(
            &subject,
            &Schema::union([record(Schema::Str), Schema::NoneType])
        ),
        Relation::Fails,
        "and a branch that refutes on the field's kind rather than its width"
    );
    assert_eq!(
        relation(
            &Schema::Int,
            &Schema::union([Schema::Str, Schema::NoneType])
        ),
        Relation::Fails,
        "every branch dropped is a subject outside the union altogether"
    );
    assert_eq!(
        relation(
            &subject,
            &Schema::union([record(Schema::Int), Schema::NoneType])
        ),
        Relation::Holds,
        "a branch the subject meets is not dropped"
    );
}

/// The width of the fragment the set reading decides is the allowance, and the
/// difference is what spends it.
///
/// A record whose fields each take several types *is* the union of the records
/// that fix them, and the set reading answers it by building `subject ∧
/// ¬corners` and reading whether it holds a value. Both widths below lower well
/// inside the node and nesting bounds; what separates them is what the
/// difference costs, which grows with the number of corners because a meet
/// against a complemented union removes one part at a time and each removal
/// multiplies.
///
/// Sixteen corners decide, two fields over four types. Twenty-five, over five,
/// spend the whole allowance and decline -- `Unknown` rather than `Fails`: the
/// relation holds, and a decline is "not proven within what a build may
/// spend". The set reading is asked alone, because the record rule decides
/// both (`a_record_below_a_union_of_records_is_the_rules_answer`), and which
/// width it stops at moves with the members' keys and openness, so the figure
/// is this pair's.
#[test]
fn a_difference_past_the_allowance_declines() {
    let split = |types: &[Schema]| {
        Schema::record(
            ["a", "b"]
                .into_iter()
                .map(|name| field(name, Schema::union(types.to_vec()), true))
                .collect(),
            Openness::Closed,
        )
    };
    let corners = |types: &[Schema]| {
        Schema::union(
            types
                .iter()
                .flat_map(|first| {
                    types.iter().map(move |second| {
                        Schema::record(
                            vec![
                                field("a", first.clone(), true),
                                field("b", second.clone(), true),
                            ],
                            Openness::Closed,
                        )
                    })
                })
                .collect::<Vec<_>>(),
        )
    };
    let sets = |types: &[Schema]| {
        split(types).descriptor_contained_in(&corners(types), &NoLeafRelations, &[])
    };

    assert_eq!(
        sets(&[Schema::Int, Schema::Str, Schema::Bool, Schema::Bytes]),
        Relation::Holds,
        "sixteen corners are inside what a build may spend"
    );
    assert_eq!(
        sets(&[
            Schema::Int,
            Schema::Str,
            Schema::Bool,
            Schema::Bytes,
            Schema::NoneType
        ]),
        Relation::Unknown,
        "twenty-five are past it, and what is past it declines rather than refutes"
    );
}

/// A record whose fields each take one of two types, against the union of the
/// records that fix every field: `{a: A|B, b: A|B}` below `{a:A,b:A} | ... `.
fn record_and_its_corners(width: usize) -> (Schema, Schema) {
    let either = || Schema::union([Schema::Int, Schema::Str]);
    let subject = closed(
        (0..width)
            .map(|i| field(&format!("f{i}"), either(), true))
            .collect(),
    );
    // Every assignment of the two types to the `width` fields, as a union.
    let corners = (0..1usize << width).map(|mask| {
        closed(
            (0..width)
                .map(|i| {
                    let leaf = if mask >> i & 1 == 0 {
                        Schema::Int
                    } else {
                        Schema::Str
                    };
                    field(&format!("f{i}"), leaf, true)
                })
                .collect(),
        )
    });
    (subject, Schema::union(corners))
}

/// The same union with its first corner left out, which the subject's value of
/// that corner stands outside.
fn without_the_first(corners: &Schema) -> Schema {
    match corners {
        Schema::Union(members) => {
            Schema::union(members.iter().skip(1).cloned().collect::<Vec<_>>())
        }
        other => other.clone(),
    }
}

// THEORY: a-record-splits-across-a-union
/// A record below a union of records is decided by a rule, in both directions.
///
/// `keyed_map_splits_across_union` is the paper's `Φ` [Cas23, (22)]. No corner
/// contains the
/// subject, so the rule that tries each member alone declines, and the split
/// narrows one label at a time. The rules are asked alone, with a budget of
/// their own, so the answer is theirs and not the set reading's -- which
/// declines from twenty-five corners (`a_difference_past_the_allowance_declines`).
#[test]
fn a_record_below_a_union_of_records_is_the_rules_answer() {
    for width in 2..=4 {
        let (subject, corners) = record_and_its_corners(width);
        let budget = Budget::new(DECISION_BUDGET);
        assert_eq!(
            subject.subtype_relation(&corners, &NoLeafRelations, &[], &budget),
            Relation::Holds,
            "the rules did not split the record across its {} corners",
            1usize << width
        );
        let budget = Budget::new(DECISION_BUDGET);
        assert_eq!(
            subject.subtype_relation(&without_the_first(&corners), &NoLeafRelations, &[], &budget),
            Relation::Fails,
            "a corner left out did not refute at {width} fields"
        );
    }
}

// THEORY: a-record-splits-across-a-union
/// The width the split reaches is the decision budget's, as the product rule's
/// is.
///
/// Every corner the split cannot set aside is a level it narrows by, and each
/// level asks a goal per field, so the work grows with the corners: six
/// fields against their sixty-four decide, seven against their hundred and
/// twenty-eight spend the budget, which is where six tuple components decide
/// and seven decline (`docs/explanation/decidability.md`). A decline is sound, so the
/// number is what this holds.
#[test]
fn a_record_split_stops_where_the_decision_budget_does() {
    let (narrow, its_corners) = record_and_its_corners(6);
    let budget = Budget::new(DECISION_BUDGET);
    assert_eq!(
        narrow.subtype_relation(&its_corners, &NoLeafRelations, &[], &budget),
        Relation::Holds
    );
    let (wide, its_corners) = record_and_its_corners(7);
    let budget = Budget::new(DECISION_BUDGET);
    assert_eq!(
        wide.subtype_relation(&its_corners, &NoLeafRelations, &[], &budget),
        Relation::Unknown,
        "seven fields decided, so the recorded width has moved"
    );
}

/// A record whose tag takes three kinds, and records that each fix the tag.
///
/// The shape a union of tagged records is written in: `order` shared, the
/// tag's kinds standing for the literals a caller writes, which the rules read
/// through the oracle (`a_table_minus_constants_is_the_set_it_leaves`).
fn tagged(tag: Schema, extra: Option<&str>) -> Schema {
    let mut fields = vec![field("kind", tag, true), field("order", Schema::Int, true)];
    if let Some(name) = extra {
        fields.push(field(name, Schema::Int, true));
    }
    open(fields)
}

// THEORY: a-record-splits-across-a-union
/// A union of tagged records covers the record whose tag takes their tags only
/// where no member asks for more, and a member that does refutes it.
///
/// The refutation is the case the set reading declines at three members: a
/// member requiring a key the subject leaves free has a value of the subject
/// outside it, `{"kind": 0, "order": 0}`, and the rule names it by narrowing
/// the tag and the key in turn.
#[test]
fn a_record_splits_across_the_records_that_fix_its_tag() {
    let subject = tagged(
        Schema::union([Schema::Int, Schema::Str, Schema::Bytes]),
        None,
    );
    let relation = |members: Vec<Schema>| {
        let budget = Budget::new(DECISION_BUDGET);
        subject.subtype_relation(&Schema::union(members), &NoLeafRelations, &[], &budget)
    };
    assert_eq!(
        relation(vec![
            tagged(Schema::Int, None),
            tagged(Schema::Str, None),
            tagged(Schema::Bytes, None),
        ]),
        Relation::Holds
    );
    assert_eq!(
        relation(vec![
            tagged(Schema::Int, Some("amount")),
            tagged(Schema::Str, Some("reason")),
            tagged(Schema::Bytes, None),
        ]),
        Relation::Fails
    );
    // A member of another kind shares no value with a dict, so the refutation
    // stands beside it; a class may hold a dict, so beside one it does not.
    assert_eq!(
        relation(vec![
            tagged(Schema::Int, Some("x0")),
            tagged(Schema::Str, None),
            tagged(Schema::Bytes, None),
            Schema::Int,
        ]),
        Relation::Fails
    );
    assert_eq!(
        relation(vec![
            tagged(Schema::Int, Some("x0")),
            tagged(Schema::Str, None),
            tagged(Schema::Bytes, None),
            Schema::Instance(ClassIx::new(0)),
        ]),
        Relation::Unknown
    );
}

// THEORY: a-record-splits-across-a-union
/// A record split on whether a key is present.
///
/// `{a: int, c?: bool}` closed lands in `{c: int | str}` where `c` is there and
/// in `{c?: Literal}` where it is not, and in neither alone: the split narrows
/// `c` in `T⊥`, where absence is one of the values an optional key holds.
#[test]
fn a_record_splits_on_whether_a_key_is_present() {
    let subject = closed(vec![
        field("a", Schema::Int, true),
        field("c", Schema::Bool, false),
    ]);
    let present = open(vec![field(
        "c",
        Schema::union([Schema::Int, Schema::Str]),
        true,
    )]);
    let absent = open(vec![field("c", Schema::Bytes, false)]);
    let budget = Budget::new(DECISION_BUDGET);
    assert_eq!(
        subject.subtype_relation(
            &Schema::union([present.clone(), absent.clone()]),
            &NoLeafRelations,
            &[],
            &budget,
        ),
        Relation::Holds
    );
    let budget = Budget::new(DECISION_BUDGET);
    assert_eq!(
        subject.subtype_relation(&present, &NoLeafRelations, &[], &budget),
        Relation::Fails,
        "`{{\"a\": 0}}` is outside the member requiring `c`"
    );
    // Two members that each require `c` cover no dict leaving it out, so the
    // split refutes on `{"a": 0}`: absence is a value the narrowing keeps.
    let budget = Budget::new(DECISION_BUDGET);
    assert_eq!(
        subject.subtype_relation(
            &Schema::union([
                open(vec![field("c", Schema::Int, true)]),
                open(vec![field("c", Schema::Str, true)]),
            ]),
            &NoLeafRelations,
            &[],
            &budget,
        ),
        Relation::Fails
    );
}

// THEORY: a-record-splits-across-a-union
/// A member is dropped where a label shares no value with it, an optional
/// label included.
///
/// A record whose optional fields each take `int` or `str` is below the
/// records fixing every field's type, each field optional there too. Narrowing
/// by a member makes a field required -- the value outside the member is one
/// carrying the key -- and a later member whose optional field holds the other
/// type shares no value with it there: neither slot holds the other's type, and
/// only the member's admits absence. Dropping that member is what keeps four
/// fields inside the budget; read without it they spend it all.
#[test]
fn a_member_apart_at_an_optional_label_is_dropped() {
    let width = 4;
    let either = || Schema::union([Schema::Int, Schema::Str]);
    let subject = closed(
        (0..width)
            .map(|i| field(&format!("f{i}"), either(), false))
            .collect(),
    );
    let corners = Schema::union(
        (0..1usize << width)
            .map(|mask| {
                closed(
                    (0..width)
                        .map(|i| {
                            let leaf = if mask >> i & 1 == 0 {
                                Schema::Int
                            } else {
                                Schema::Str
                            };
                            field(&format!("f{i}"), leaf, false)
                        })
                        .collect(),
                )
            })
            .collect::<Vec<_>>(),
    );
    let budget = Budget::new(DECISION_BUDGET);
    assert_eq!(
        subject.subtype_relation(&corners, &NoLeafRelations, &[], &budget),
        Relation::Holds
    );
}

// THEORY: a-record-splits-across-a-union
/// A member set aside on a default that escapes it refutes only through an
/// infinite part of the key partition.
///
/// The subject maps the key `None` to an `int` or a `str`. Two members split
/// that between them -- one maps it to an `int`, the other to a `str` -- and
/// every dict of the subject has one `None` key at most, so the union covers
/// it. Each member's default is narrower than the subject's, so `Φ` sets both
/// aside and reaches its base case: read exactly, that refutes, because the
/// proof of [Cas23, Lem. 4.7] takes a key of the escaping part that no label
/// names [Cas23, App. C.1], and `None` has one key to give. The same split
/// over `int` keys is refuted, and is:
/// `{1: 1, 2: "x"}` is in neither member.
#[test]
fn a_member_set_aside_on_a_finite_part_keeps_only_the_proof() {
    let keyed = |key: Schema, value: Schema| Schema::KeyedMap {
        fields: Vec::new().into(),
        defaults: vec![MapClause { key, value }].into(),
    };
    let either = || Schema::union([Schema::Int, Schema::Str]);
    for (key, refuted) in [(Schema::NoneType, false), (Schema::Int, true)] {
        let subject = keyed(key.clone(), either());
        let members = Schema::union([
            keyed(key.clone(), Schema::Int),
            keyed(key.clone(), Schema::Str),
        ]);
        let budget = Budget::new(DECISION_BUDGET);
        let rules = subject.subtype_relation(&members, &NoLeafRelations, &[], &budget);
        if refuted {
            assert_eq!(rules, Relation::Fails, "the split over {key:?} keys");
        } else {
            assert_ne!(rules, Relation::Fails, "the split over {key:?} keys");
            assert_eq!(
                subject.subtype_relation_under(&members, &NoLeafRelations, &[]),
                Relation::Holds,
                "the set reading decides the {key:?} split, and it holds"
            );
        }
    }
}

// THEORY: a-record-splits-across-a-union
/// A member whose default the rules cannot relate to the subject's is set
/// aside, keeping only the proof the rest give.
///
/// The subject's unnamed keys hold an instance of class 0, the first member's
/// an instance of class 1, and an oracle that reads no class cannot say
/// whether one is the other: the subject's `{"a": 1, "x": c}` is in the member
/// exactly where `c` is. Split across that member's labels, the record would
/// read as covered; set aside, the second member covers nothing of it, so the
/// rules decline rather than prove.
#[test]
fn a_member_whose_default_the_rules_cannot_relate_is_set_aside() {
    let with_rest = |value: Schema, rest: Schema| Schema::KeyedMap {
        fields: vec![field("a", value, true)].into(),
        defaults: vec![MapClause {
            key: Schema::Str,
            value: rest,
        }]
        .into(),
    };
    let subject = with_rest(Schema::Int, Schema::Instance(ClassIx::new(0)));
    let members = Schema::union([
        with_rest(Schema::Int, Schema::Instance(ClassIx::new(1))),
        with_rest(Schema::Str, Schema::ANYTHING),
    ]);
    let budget = Budget::new(DECISION_BUDGET);
    assert_ne!(
        subject.subtype_relation(&members, &NoLeafRelations, &[], &budget),
        Relation::Holds
    );
}

// THEORY: a-record-splits-across-a-union
/// A clause the rule cannot place in the key partition declines the split.
///
/// A literal key names one constant, which is a label rather than a part, and
/// the rule's labels are field names; two clauses reading one part are a
/// disjunction (`clauses-may-overlap`) the rule does not take apart. Either
/// leaves the pair to the set reading.
#[test]
fn a_clause_the_partition_does_not_hold_declines_the_split() {
    let (subject, corners) = record_and_its_corners(2);
    let with = |clauses: Vec<MapClause>| match &subject {
        Schema::KeyedMap { fields, .. } => Schema::KeyedMap {
            fields: fields.clone(),
            defaults: clauses.into(),
        },
        other => other.clone(),
    };
    for clauses in [
        vec![MapClause {
            key: Schema::Literal(ConstIx::new(0)),
            value: Schema::Int,
        }],
        vec![
            MapClause {
                key: Schema::Str,
                value: Schema::Int,
            },
            MapClause {
                key: Schema::Str,
                value: Schema::Bytes,
            },
        ],
    ] {
        let budget = Budget::new(DECISION_BUDGET);
        let subject = with(clauses);
        let Schema::Union(members) = &corners else {
            panic!("the corners are a union");
        };
        assert_eq!(
            super::records::keyed_map_splits_across_union(
                &subject,
                members,
                &mut Cx::new(&NoLeafRelations, &[], &budget),
            ),
            Relation::Unknown,
            "{subject:?} was split"
        );
    }
}

// THEORY: a-record-splits-across-a-union
/// The split read as emptiness: a record minus the records that cover it is
/// empty, and one a member is missing from holds the value it leaves out.
///
/// The two routes to `a <= b` -- the rules and the emptiness of `a ∧ ¬b` --
/// answer alike here, so the chain the set reading declines at thirteen links
/// is decided one complement at a time.
#[test]
fn a_record_minus_the_records_that_cover_it_is_empty() {
    let subject = tagged(
        Schema::union([Schema::Int, Schema::Str, Schema::Bytes]),
        None,
    );
    let minus = |members: Vec<Schema>| {
        Schema::meet(
            core::iter::once(subject.clone()).chain(members.into_iter().map(Schema::complement)),
        )
        .verdict()
    };
    assert_eq!(
        minus(vec![
            tagged(Schema::Int, None),
            tagged(Schema::Str, None),
            tagged(Schema::Bytes, None),
        ]),
        Verdict::Empty
    );
    assert_eq!(
        minus(vec![tagged(Schema::Int, None), tagged(Schema::Str, None)]),
        Verdict::Inhabited
    );
    // Two maps met, minus a third: each holds a value the third does not, and
    // their meet holds none, since `a` is an `int` in both and the third takes
    // every `int`. The reading takes one map as its subject, so it declines a
    // meet of two rather than read either alone.
    let a = |schema: Schema| open(vec![field("a", schema, true)]);
    let two_maps = Schema::meet([
        a(Schema::union([Schema::Int, Schema::Bytes])),
        a(Schema::union([Schema::Int, Schema::Str])),
        a(Schema::Int).complement(),
    ]);
    assert_ne!(two_maps.verdict(), Verdict::Inhabited);
}

/// `int | str | bytes | float | None`, the five kinds the product rows spread over.
fn kinds(width: usize) -> Vec<Schema> {
    [
        Schema::Int,
        Schema::Str,
        Schema::Bytes,
        Schema::Float,
        Schema::NoneType,
    ]
    .into_iter()
    .take(width)
    .collect()
}

fn pair(first: Schema, second: Schema) -> Schema {
    Schema::Seq {
        container: SeqKind::Tuple,
        shape: SeqShape::fixed([first, second]),
    }
}

/// `tuple[K, K]` and the union of its `width * width` corners, one corner held back.
fn product_and_corners(width: usize, held_back: usize) -> (Schema, Vec<Schema>) {
    let each = Schema::Union(kinds(width).into());
    let corners = kinds(width)
        .into_iter()
        .flat_map(|a| kinds(width).into_iter().map(move |b| pair(a.clone(), b)))
        .collect::<Vec<_>>();
    let kept = corners.len() - held_back;
    (
        pair(each.clone(), each),
        corners.into_iter().take(kept).collect(),
    )
}

// THEORY: a-sequence-splits-across-a-union
/// A product is below the union of its corners, and refuted when one is missing.
///
/// `tuple[K, K]` for five kinds against its twenty-five corners is an inclusion
/// that holds; the product rule narrowed by every branch at every position and
/// ran out of budget on it. A branch that shares no value with the narrowed
/// product is dropped, which is exact, and the rule answers in three values, so
/// the corner held back is a refutation rather than a decline.
#[test]
fn a_product_is_below_its_corners_and_refuted_by_a_missing_one() {
    let (product, corners) = product_and_corners(5, 0);
    assert_eq!(
        product.subtype_relation_under(&Schema::Union(corners.into()), &NoLeafRelations, &[]),
        Relation::Holds
    );
    let (product, corners) = product_and_corners(5, 1);
    assert_eq!(
        product.subtype_relation_under(&Schema::Union(corners.into()), &NoLeafRelations, &[]),
        Relation::Fails
    );
    // No corner at all: the union of none is the empty set, and a product with
    // a value is outside it. Read by the rules alone, since the set
    // representation refutes it as well and would answer for a rule that
    // declined.
    let (product, _) = product_and_corners(5, 0);
    assert_eq!(
        product.subtype_relation(
            &Schema::Union(Vec::new().into()),
            &NoLeafRelations,
            &[],
            &Budget::new(DECISION_BUDGET),
        ),
        Relation::Fails
    );
}

// THEORY: a-sequence-splits-across-a-union
/// The rule's refutation is withheld where a member it sets aside may hold the value.
///
/// The corner held back is `(None, None)`, and `tuple[None, ...]` holds it. The
/// rule reads fixed products of this kind and sets that member aside, so what
/// it finds outside the branches is not outside the union: the inclusion holds,
/// and a `Fails` here would be a refutation with no value under it.
#[test]
fn a_member_the_product_rule_sets_aside_withholds_its_refutation() {
    let (product, mut corners) = product_and_corners(5, 1);
    corners.push(Schema::Seq {
        container: SeqKind::Tuple,
        shape: SeqShape::homogeneous(Schema::NoneType),
    });
    assert_ne!(
        product.subtype_relation_under(&Schema::Union(corners.into()), &NoLeafRelations, &[]),
        Relation::Fails
    );
}

/// The rule refutes a product outside its branches, read by the rules alone.
///
/// The set representation refutes the corner held back as well, and answers for
/// a rule that declines, so only the rules can show this answer. Every member is
/// a fixed sequence of the subject's kind, so none the rule sets aside holds a
/// value of its arity, and a tuple of another arity changes nothing.
#[test]
fn the_product_rule_alone_refutes_a_product_missing_a_corner() {
    let rules = |product: &Schema, members: Vec<Schema>| {
        product.subtype_relation(
            &Schema::Union(members.into()),
            &NoLeafRelations,
            &[],
            &Budget::new(DECISION_BUDGET),
        )
    };
    let (product, corners) = product_and_corners(5, 1);
    assert_eq!(rules(&product, corners), Relation::Fails);
    let (product, mut corners) = product_and_corners(5, 1);
    corners.push(Schema::Seq {
        container: SeqKind::Tuple,
        shape: SeqShape::fixed(vec![Schema::NoneType]),
    });
    assert_eq!(rules(&product, corners), Relation::Fails);
}

/// The rules decide a product against its corners in steps polynomial in the width.
///
/// Read off the budget the structural rules spend, without the second decider:
/// with the disjoint branches dropped the work follows the ways the corners
/// can be ordered rather than arity to the power of their count.
#[test]
fn the_product_rule_decides_its_corners_in_a_bounded_number_of_steps() {
    let mut spent = Vec::new();
    for width in 2..=5 {
        let (product, corners) = product_and_corners(width, 0);
        let budget = Budget::new(DECISION_BUDGET);
        let answer = product.subtype_relation(
            &Schema::Union(corners.into()),
            &NoLeafRelations,
            &[],
            &budget,
        );
        assert_eq!(answer, Relation::Holds, "width {width}");
        spent.push(DECISION_BUDGET - budget.left());
    }
    assert!(
        spent.last().is_some_and(|&five| five < 60_000),
        "steps by width 2..=5: {spent:?}"
    );
}

/// An oracle naming constants by value: indices 0 and 2 are the string `"a"`,
/// 1 is `"b"`, and 3 is the integer 1, so two indices name one value.
pub(super) struct Words;

impl Words {
    fn at(index: ConstIx) -> Option<Operand> {
        match index.get() {
            0 | 2 => Some(Operand::Word(b"a".to_vec(), Kind::Str)),
            1 => Some(Operand::Word(b"b".to_vec(), Kind::Str)),
            3 => Some(Operand::Integer(1)),
            _ => None,
        }
    }
}

impl Constants for Words {
    fn constant(&self, index: ConstIx) -> Option<Operand> {
        Words::at(index)
    }
}

impl LeafRelations for Words {
    fn leaf_subtype(&self, _: &Schema, _: &Schema) -> Option<bool> {
        None
    }
    fn literal_kind(&self, constant: ConstIx) -> Option<Kind> {
        Some(match Words::at(constant)? {
            Operand::Word(_, kind) => kind,
            _ => Kind::Int,
        })
    }
    fn literals_disjoint(&self, left: ConstIx, right: ConstIx) -> Option<bool> {
        Some(Words::at(left)? != Words::at(right)?)
    }
    fn literal_sets_disjoint(&self, left: &[ConstIx], right: &[ConstIx]) -> Option<bool> {
        let read = |set: &[ConstIx]| {
            set.iter()
                .map(|i| Words::at(*i))
                .collect::<Option<Vec<_>>>()
        };
        let (left, right) = (read(left)?, read(right)?);
        Some(!left.iter().any(|value| right.contains(value)))
    }
}

/// A mapping keyed by the literal at `index`, its values `value`.
fn keyed_by(index: usize, value: Schema) -> Schema {
    Schema::KeyedMap {
        fields: Vec::new().into(),
        defaults: vec![MapClause {
            key: Schema::Literal(ConstIx::new(index)),
            value,
        }]
        .into(),
    }
}

/// Under the rules alone, with an oracle that names constants.
fn by_words(subject: &Schema, other: &Schema) -> Relation {
    let budget = Budget::new(DECISION_BUDGET);
    subject.subtype_relation(other, &Words, &[], &budget)
}

/// A reading that cannot decide a meet hands it to the next.
///
/// Each of a meet's readings is sound on its own, so `Unknown` from one says
/// only that it cannot read the meet. Two meets of mappings keyed by `"a"` are
/// empty, each read by the reading after one that ends undecided: the
/// distribution of `~DN | DB` cannot read `(~DN | DB) & {"a": int} & ~dict`
/// and the difference of the records can -- every member but `~dict` is a set
/// of dicts -- and the narrowing that drops `DAA` beside `~(OF | DAA)` cannot
/// read what it leaves, which the difference of the records reads.
#[test]
fn a_reading_that_cannot_decide_a_meet_hands_it_to_the_next() {
    let empty = |meet: &Schema| {
        let budget = Budget::new(DECISION_BUDGET);
        meet.empty_and_region(&mut Cx::new(&Words, &[], &budget)).0
    };
    let dict = Schema::KeyedMap {
        fields: Vec::new().into(),
        defaults: vec![MapClause::top()].into(),
    };

    let records_beside_a_complement = Schema::meet([
        Schema::union([
            keyed_by(0, Schema::NoneType).complement(),
            keyed_by(0, Schema::Bytes),
        ]),
        closed(vec![field("a", Schema::Int, true)]),
        dict.complement(),
    ]);
    assert!(matches!(
        records_beside_a_complement,
        Schema::Intersection(_)
    ));
    assert_eq!(empty(&records_beside_a_complement), Verdict::Empty);

    let tagged = keyed_by(0, Schema::Literal(ConstIx::new(0)));
    let opened = open(vec![field("a", Schema::Float, false)]);
    let by_str = |value: Schema| Schema::KeyedMap {
        fields: Vec::new().into(),
        defaults: vec![MapClause::of(Schema::Str, value)].into(),
    };
    let narrowed_then_distributed = Schema::meet([
        Schema::union([tagged.clone(), keyed_by(0, Schema::NoneType)]),
        Schema::union([opened, tagged]).complement(),
        Schema::union([
            Schema::meet([
                by_str(Schema::Literal(ConstIx::new(3))),
                Schema::Str.complement(),
            ]),
            by_str(Schema::Literal(ConstIx::new(0))),
        ]),
        closed(vec![field("a", Schema::Float, true)]),
    ]);
    assert!(matches!(narrowed_then_distributed, Schema::Intersection(_)));
    assert_eq!(empty(&narrowed_then_distributed), Verdict::Empty);
}

/// Two mappings keyed by one literal, apart under it, are refuted on that key
/// at any depth.
///
/// The constant itself is the key: the subject's literal clause admits it, and
/// the supertype's clause naming it reads it, whatever index it is pooled at.
/// The set reading descends a bounded nesting; the rules read one level a goal.
#[test]
fn a_literal_keyed_mapping_is_refuted_under_the_constant_it_names() {
    let nested = |index: usize, leaf: Schema| (0..20).fold(leaf, |inner, _| keyed_by(index, inner));
    assert_eq!(
        by_words(&nested(0, Schema::Int), &nested(0, Schema::Str)),
        Relation::Fails
    );
    assert_eq!(
        by_words(&nested(0, Schema::Int), &nested(2, Schema::Str)),
        Relation::Fails,
        "index 2 names the value index 0 does"
    );
    assert_eq!(
        by_words(&nested(0, Schema::Int), &nested(2, Schema::Int)),
        Relation::Holds
    );
    // A supertype clause the partition cannot place might read the key, so
    // nothing is refuted beside it.
    let beside_a_class = Schema::KeyedMap {
        fields: Vec::new().into(),
        defaults: vec![
            MapClause {
                key: Schema::Literal(ConstIx::new(0)),
                value: Schema::Str,
            },
            MapClause {
                key: Schema::Instance(ClassIx::new(0)),
                value: Schema::Str,
            },
        ]
        .into(),
    };
    assert_ne!(
        by_words(&keyed_by(0, Schema::Int), &beside_a_class),
        Relation::Fails
    );
}

/// A leaf oracle answering, of every literal's constant and every schema,
/// whether the constant is a member, holding every constant a value, and
/// saying nothing of whether a constant is the only value of its literal,
/// which the core reads as no. `reads_alike` is whether the values equal to a
/// constant answer a pattern, a length, a bound and a step alike.
struct EveryConstant {
    member: bool,
    reads_alike: bool,
}

impl Constants for EveryConstant {}

impl LeafRelations for EveryConstant {
    fn leaf_subtype(&self, sub: &Schema, _: &Schema) -> Option<bool> {
        matches!(sub, Schema::Literal(_)).then_some(self.member)
    }

    fn literals_disjoint(&self, left: ConstIx, right: ConstIx) -> Option<bool> {
        (left == right).then_some(false)
    }

    fn equal_values_read_alike(&self, _: ConstIx) -> bool {
        self.reads_alike
    }
}

/// The same oracle, where every constant is the only value of its literal.
struct EveryConstantAlone {
    member: bool,
}

impl Constants for EveryConstantAlone {}

impl LeafRelations for EveryConstantAlone {
    fn leaf_subtype(&self, sub: &Schema, _: &Schema) -> Option<bool> {
        matches!(sub, Schema::Literal(_)).then_some(self.member)
    }

    fn literals_disjoint(&self, left: ConstIx, right: ConstIx) -> Option<bool> {
        (left == right).then_some(false)
    }

    fn constant_is_alone(&self, _: ConstIx) -> bool {
        true
    }
}

/// [`EveryConstant`] reading values apart, beside classes whose `isinstance`
/// runs no hook.
struct ReadApartPlainClasses;

impl Constants for ReadApartPlainClasses {}

impl LeafRelations for ReadApartPlainClasses {
    fn leaf_subtype(&self, sub: &Schema, _: &Schema) -> Option<bool> {
        matches!(sub, Schema::Literal(_)).then_some(true)
    }

    fn literals_disjoint(&self, left: ConstIx, right: ConstIx) -> Option<bool> {
        (left == right).then_some(false)
    }

    fn atom_denotes_a_set(&self, atom: &Schema) -> Option<bool> {
        matches!(atom, Schema::Instance(_)).then_some(true)
    }
}

// THEORY: a-constant-is-the-values-equal-to-it
/// A constant speaks for its literal where it is the only value, or where the
/// supertype asks nothing that tells two equal values apart.
///
/// The oracle proves the literal below every schema by the constant's
/// membership. Where the constant is the literal's one value that proof
/// stands; where it is not, a predicate or an attribute record may refuse a
/// value equal to the constant, so the proof through either is no answer,
/// and a supertype with neither keeps it. A kind reads the type, which every
/// value of the literal shares, so it keeps the proof whatever the constant's
/// equality, and a bound does not. A refutation stands whatever the
/// constant's class: the constant is a value of its literal.
#[test]
fn a_constant_speaks_for_its_literal_where_nothing_tells_equal_values_apart() {
    let literal = Schema::Literal(ConstIx::new(0));
    let predicate = Schema::Refine {
        base: Arc::new(Schema::Float),
        constraints: vec![Constraint::Predicate(PredIx::new(1))].into(),
    };
    let bounded = Schema::Refine {
        base: Arc::new(Schema::Float),
        constraints: vec![Constraint::Ge(OperandIx::new(1))].into(),
    };
    let attributes = Schema::attr_record(vec![Attribute {
        name: "y".into(),
        schema: Schema::Int,
    }]);
    let relation = |oracle: &dyn LeafRelations, sup: &Schema| {
        let budget = Budget::new(DECISION_BUDGET);
        literal.subtype_relation(sup, oracle, &[], &budget)
    };
    let alone = EveryConstantAlone { member: true };
    let not_alone = EveryConstant {
        member: true,
        reads_alike: true,
    };
    for sup in [&predicate, &attributes, &Schema::Float] {
        assert_eq!(relation(&alone, sup), Relation::Holds, "{sup:?}");
    }
    for sup in [&predicate, &attributes] {
        assert_eq!(relation(&not_alone, sup), Relation::Unknown, "{sup:?}");
    }
    assert_eq!(
        relation(&not_alone, &Schema::Float),
        Relation::Holds,
        "a supertype that tells no two equal values apart keeps the proof"
    );
    assert_eq!(relation(&not_alone, &bounded), Relation::Holds);
    // A builtin subclass with an equality of its own: the values equal to the
    // constant may differ in the storage a pattern, a bound or a length reads,
    // and share the type a kind reads.
    let read_apart = EveryConstant {
        member: true,
        reads_alike: false,
    };
    assert_eq!(relation(&read_apart, &bounded), Relation::Unknown);
    let kinds = Schema::union(vec![Schema::Float, Schema::complement(Schema::Int)]);
    for sup in [&Schema::Float, &kinds] {
        assert_eq!(relation(&read_apart, sup), Relation::Holds, "{sup:?}");
    }
    // A class reads the type too, where its `isinstance` runs no hook; a hook
    // is handed the value.
    let class = Schema::Instance(ClassIx::new(0));
    assert_eq!(relation(&ReadApartPlainClasses, &class), Relation::Holds);
    assert_eq!(relation(&read_apart, &class), Relation::Unknown);
    // A refutation stands on the leaf alone against an attribute record, which
    // has no base to refute it through, so the guard must leave it be.
    for refuting in [
        &EveryConstant {
            member: false,
            reads_alike: false,
        } as &dyn LeafRelations,
        &EveryConstantAlone { member: false },
    ] {
        for sup in [&predicate, &attributes] {
            assert_eq!(relation(refuting, sup), Relation::Fails, "{sup:?}");
        }
    }
}

/// A literal clause meets a record's field through the constant that is its
/// name, in both directions.
///
/// `dict[Literal["a"], int]` holds the key `"a"` alone, which the field `a`
/// reads: below `{"a?": int}`, refuted against `{"a?": str}` on `{"a": 1}`. The
/// other way, `{"a": int}` is outside `dict[Literal["a"], int]` on a `str`
/// subclass's `"a"`, which the field reads and the literal, pinning the type,
/// does not.
#[test]
fn a_literal_clause_meets_a_field_through_its_name() {
    let optional_a = |schema: Schema| closed(vec![field("a", schema, false)]);
    assert_eq!(
        by_words(&keyed_by(0, Schema::Int), &optional_a(Schema::Int)),
        Relation::Holds
    );
    assert_eq!(
        by_words(&keyed_by(0, Schema::Int), &optional_a(Schema::Str)),
        Relation::Fails
    );
    // The literal `"b"` never spells the name `a`, and is a key the closed
    // record has nowhere to put.
    assert_eq!(
        by_words(&keyed_by(1, Schema::Int), &optional_a(Schema::Int)),
        Relation::Fails
    );
    // A clause of `b` taking `a`'s literal clause whole reads no key a field of
    // `b` names: the field does, so the literal meets the field, which refuses
    // its value, and not the clause.
    let field_beside_a_clause = Schema::KeyedMap {
        fields: vec![field("a", Schema::Str, false)].into(),
        defaults: vec![MapClause {
            key: Schema::ANYTHING,
            value: Schema::Int,
        }]
        .into(),
    };
    assert_eq!(
        by_words(&keyed_by(0, Schema::Int), &field_beside_a_clause),
        Relation::Fails
    );
    let required_a = closed(vec![field("a", Schema::Int, true)]);
    assert_eq!(
        by_words(&required_a, &keyed_by(0, Schema::Int)),
        Relation::Fails
    );
    assert_eq!(
        by_words(&required_a, &open(Vec::new())),
        Relation::Holds,
        "a clause holding every string reads the subclass's key as it reads the name"
    );
}

/// An oracle that walks a constant through a schema, in Kleene's strong logic,
/// over the shapes the rows below build, and records every schema it walks.
///
/// Constants 0 and 1 are two strings, each the one value of its literal;
/// constant 2 is a float zero, whose literal `==` joins to the other zero; and
/// constant 3 is a `nan`, whose literal holds no value; and `None`, the one
/// value of its kind, is walked as constant 4. The predicate at index
/// 0 admits constant 1 alone, and the one at index 1 raises on every value: the
/// walk stops there, and a stop is neither a member of the set nor of its
/// complement. The definition at index 0 is `str | float | list[t]`.
struct Walked {
    walked: std::cell::RefCell<Vec<Schema>>,
}

impl Walked {
    fn new() -> Self {
        Self {
            walked: std::cell::RefCell::default(),
        }
    }

    fn universe() -> Schema {
        Schema::union([
            Schema::Str,
            Schema::Float,
            Schema::list(SeqShape::homogeneous(Schema::Ref(DefIx::new(0)))),
        ])
    }

    /// The walk's three answers: admitted, refused, or stopped (`None`).
    fn walk(constant: usize, schema: &Schema) -> Option<bool> {
        match schema {
            Schema::Anything(_) => Some(true),
            Schema::Literal(index) => Some(index.get() == constant && constant != 3),
            Schema::Str => Some(constant < 2),
            Schema::Float => Some((2..4).contains(&constant)),
            Schema::NoneType => Some(constant == 4),
            Schema::Ref(_) => Self::walk(constant, &Self::universe()),
            Schema::Refine { base, constraints } => {
                let base = Self::walk(constant, base)?;
                constraints
                    .iter()
                    .try_fold(base, |held, constraint| match constraint {
                        Constraint::Predicate(slot) if slot.get() == 0 => {
                            Some(held && constant == 1)
                        }
                        _ => None,
                    })
            }
            Schema::Union(members) => members.iter().try_fold(false, |held, member| {
                Some(held || Self::walk(constant, member)?)
            }),
            Schema::Intersection(members) => members.iter().try_fold(true, |held, member| {
                Some(held && Self::walk(constant, member)?)
            }),
            Schema::Complement(inner) => Self::walk(constant, inner).map(|held| !held),
            _ => Some(false),
        }
    }
}

impl Constants for Walked {}

impl LeafRelations for Walked {
    /// What the bindings' walk answers: admitted or not, a stop refused.
    fn leaf_subtype(&self, sub: &Schema, sup: &Schema) -> Option<bool> {
        let constant = match sub {
            Schema::Literal(constant) => constant.get(),
            Schema::NoneType => 4,
            _ => return None,
        };
        self.walked.borrow_mut().push(sup.clone());
        Some(Self::walk(constant, sup) == Some(true))
    }
    fn literals_disjoint(&self, left: ConstIx, right: ConstIx) -> Option<bool> {
        Some(left != right || left.get() == 3)
    }
    fn constant_is_alone(&self, constant: ConstIx) -> bool {
        constant.get() != 2
    }
    fn equal_values_read_alike(&self, _: ConstIx) -> bool {
        true
    }
}

// THEORY: a-constant-is-the-values-equal-to-it
/// A meet holding a table is read one constant at a time, through the walk.
///
/// The meet is the union of each constant's literal met with the other members
/// [FCB08, Lem. 6.2], and a literal meets a set exactly where a value of it is
/// a member [FCB08, §4.2]. The rows hold each answer to the walk: a constant
/// admitted everywhere inhabits the meet, a constant refused for certain is
/// out, and a stop, a constant `==` joins to another value, and a constant
/// whose literal is empty each answer as the set they stand for does.
#[test]
fn a_meet_holding_a_table_is_read_by_its_constants() {
    let literal = |index| Schema::Literal(ConstIx::new(index));
    let predicate = |slot| Schema::Refine {
        base: Arc::new(Schema::ANYTHING),
        constraints: vec![Constraint::Predicate(PredIx::new(slot))].into(),
    };
    let not = |schema: Schema| Schema::Complement(Arc::new(schema));
    let meet = |members: Vec<Schema>| Schema::Intersection(members.into());
    let table = Schema::Union(vec![literal(0), literal(1)].into());
    let defs = [Walked::universe()];
    let verdict = |schema: &Schema, oracle: &Walked| {
        schema.verdict_rec(&mut Cx::new(oracle, &defs, &Budget::new(DECISION_BUDGET)))
    };
    let rows = [
        // `Literal[a] & ~(Literal[a] & t)`, the meet a universe met into each
        // member builds: the constant is in the inner meet, so out of its
        // complement, read through the inner meet itself.
        (
            meet(vec![
                literal(0),
                not(meet(vec![literal(0), Schema::Ref(DefIx::new(0))])),
            ]),
            Verdict::Empty,
        ),
        // The predicate admits constant 1 and refuses constant 0.
        (meet(vec![table.clone(), predicate(0)]), Verdict::Inhabited),
        (meet(vec![literal(0), predicate(0)]), Verdict::Empty),
        (
            meet(vec![literal(0), not(predicate(0))]),
            Verdict::Inhabited,
        ),
        // A stop is in neither the set nor its complement.
        (meet(vec![literal(0), predicate(1)]), Verdict::Unknown),
        (meet(vec![literal(0), not(predicate(1))]), Verdict::Unknown),
        (meet(vec![table.clone(), predicate(1)]), Verdict::Unknown),
        // The zero is refused, and its literal holds the other zero, which a
        // predicate may answer apart.
        (meet(vec![literal(2), predicate(0)]), Verdict::Unknown),
        (meet(vec![literal(2), Schema::Float]), Verdict::Inhabited),
        // The walk admits the `nan`, and its literal holds no value.
        (
            meet(vec![literal(3), predicate(0).complement()]),
            Verdict::Empty,
        ),
        // `None`'s kind is the table of its one value, and `None` is alone in
        // its literal, so a refusal speaks for the kind.
        (
            meet(vec![Schema::NoneType, not(literal(0))]),
            Verdict::Inhabited,
        ),
        (meet(vec![Schema::NoneType, predicate(0)]), Verdict::Empty),
        (meet(vec![Schema::NoneType, predicate(1)]), Verdict::Unknown),
    ];
    for (schema, expected) in &rows {
        assert_eq!(verdict(schema, &Walked::new()), *expected, "{schema:?}");
    }

    // A member `~Y` is refused through `Y`, never through a complement built
    // over it, and a positive member through its complement.
    let oracle = Walked::new();
    let inner = meet(vec![literal(0), Schema::Ref(DefIx::new(0))]);
    verdict(&rows[0].0, &oracle);
    assert!(oracle.walked.borrow().contains(&inner));
    assert!(!oracle.walked.borrow().contains(&not(not(inner))));
    let oracle = Walked::new();
    verdict(&meet(vec![literal(0), predicate(0)]), &oracle);
    assert!(oracle.walked.borrow().contains(&not(predicate(0))));

    // A meet of tables and complements of tables is the finite meet's, read
    // by index: the reading declines it and walks nothing.
    let oracle = Walked::new();
    let finite = [table, not(literal(1))];
    assert_eq!(
        literals::a_meet_read_by_its_constants(&finite, &oracle, &defs),
        Verdict::Unknown,
    );
    assert!(oracle.walked.borrow().is_empty());
}

/// The bindings' reading of an enumeration, cut to what a meet asks of it.
/// Class 0 is read as its two members, an `int` and a `float`, each walked
/// through the set asked; class 1 is a class neither member is an instance
/// of, and class 2 raises on every value, where the walk stops. No other class
/// is read as its members. Every set class 0 is asked against is kept.
struct Enumerated {
    asked: std::cell::RefCell<Vec<Schema>>,
}

impl Enumerated {
    fn new() -> Self {
        Self {
            asked: std::cell::RefCell::default(),
        }
    }

    /// Whether the member (`float` or the `int`) is in `schema`, or `None`
    /// where the walk stops.
    fn walk(float: bool, schema: &Schema) -> Option<bool> {
        match schema {
            Schema::Anything(_) => Some(true),
            Schema::Int => Some(!float),
            Schema::Float => Some(float),
            Schema::Instance(class) => match class.get() {
                0 => Some(true),
                2 => None,
                _ => Some(false),
            },
            Schema::Union(members) => members.iter().try_fold(false, |held, member| {
                Some(held || Self::walk(float, member)?)
            }),
            Schema::Intersection(members) => members.iter().try_fold(true, |held, member| {
                Some(held && Self::walk(float, member)?)
            }),
            Schema::Complement(inner) => Self::walk(float, inner).map(|held| !held),
            _ => Some(false),
        }
    }
}

impl Constants for Enumerated {}

impl LeafRelations for Enumerated {
    /// Class 0 is below a set where both members are in it, refuted where one
    /// is out, and unread where the walk of either stops.
    fn leaf_subtype(&self, sub: &Schema, sup: &Schema) -> Option<bool> {
        if *sub != Schema::Instance(ClassIx::new(0)) {
            return None;
        }
        self.asked.borrow_mut().push(sup.clone());
        [false, true]
            .into_iter()
            .try_fold(true, |every, float| Some(every && Self::walk(float, sup)?))
    }
}

// THEORY: semantic-subtyping
/// A meet holding a class is empty where the class is below the complement of
/// the other members' meet, `a ⊆ b` being `a ∧ ¬b = ∅` [FCB08, §4.1].
///
/// Only the proof is read: a class refuted below that complement may have its
/// member outside the set by a stopped walk, and a class the bindings do not
/// read as its members answers nothing.
#[test]
fn a_meet_holding_a_class_is_empty_below_the_complement_beside_it() {
    let class = |index| Schema::Instance(ClassIx::new(index));
    let not = |schema: Schema| Schema::Complement(Arc::new(schema));
    let meet = |members: Vec<Schema>| Schema::Intersection(members.into());
    let verdict = |schema: &Schema, oracle: &Enumerated| {
        schema.verdict_rec(&mut Cx::new(oracle, &[], &Budget::new(DECISION_BUDGET)))
    };
    let rows = [
        // Neither member is an instance of class 1.
        (meet(vec![class(0), class(1)]), Verdict::Empty),
        (meet(vec![class(1), class(0)]), Verdict::Empty),
        // `~int` refuses the `int` and `~float` the `float`: the meet of the
        // two refuses both, where neither alone refuses either.
        (
            meet(vec![class(0), not(Schema::Int), not(Schema::Float)]),
            Verdict::Empty,
        ),
        // The `int` is in the set, so the class is refuted below its
        // complement, which is no proof the meet is inhabited.
        (meet(vec![class(0), Schema::Int]), Verdict::Unknown),
        // A walk that stops answers nothing.
        (meet(vec![class(0), class(2)]), Verdict::Unknown),
        // A class not read as its members answers nothing.
        (meet(vec![class(1), class(3)]), Verdict::Unknown),
    ];
    for (schema, expected) in &rows {
        assert_eq!(verdict(schema, &Enumerated::new()), *expected, "{schema:?}");
    }

    // The class is asked against the complement of the members beside it.
    let oracle = Enumerated::new();
    verdict(&rows[0].0, &oracle);
    assert_eq!(*oracle.asked.borrow(), [not(class(1))]);
}

// THEORY: a-cut-reference-proves
/// A meet the set representation proves empty stays proved beside a conjunct
/// it does not read, and a reading that left one out refutes nothing.
///
/// `a+ & b+` holds no string, so neither does it beside a predicate, which no
/// lowering reads, or beside a member nested past the depth bound -- as a meet
/// of three and as one refinement holding all three constraints, the two
/// spellings `Annotated` gives one set. The reading that left the predicate
/// out is a superset, so it proves emptiness and only emptiness: `str & P` is
/// no refutation of `<= nothing`, since `P` may admit no string.
#[test]
fn a_meet_is_proved_empty_beside_a_conjunct_the_lowering_refuses() {
    let words = |pattern: &str| Schema::Refine {
        base: Arc::new(Schema::Str),
        constraints: vec![Constraint::Regex(pattern.into())].into(),
    };
    let predicate = Constraint::Predicate(PredIx::new(0));
    let opaque = Schema::Refine {
        base: Arc::new(Schema::Str),
        constraints: vec![predicate.clone()].into(),
    };
    let deep = (0..6).fold(Schema::Int, |inner, _| {
        Schema::list(SeqShape::homogeneous(inner))
    });
    let meet = |members: Vec<Schema>| Schema::Intersection(members.into());
    let rules = |schema: &Schema| schema.verdict_under(&NoLeafRelations);

    let pair = meet(vec![words("^a+$"), words("^b+$")]);
    assert!(pair.is_empty());
    for (beside, read) in [
        (opaque.clone(), Verdict::Unknown),
        // Narrowed to the two patterns over `str`, whose words a rule reads.
        (Schema::union([Schema::Str, deep.clone()]), Verdict::Empty),
        (deep.clone().complement(), Verdict::Unknown),
    ] {
        let three = meet(vec![words("^a+$"), words("^b+$"), beside]);
        assert_eq!(rules(&three), read, "{three:?}");
        assert!(three.is_empty(), "{three:?}");
    }
    let one = Schema::Refine {
        base: Arc::new(Schema::Str),
        constraints: vec![
            Constraint::Regex("^a+$".into()),
            Constraint::Regex("^b+$".into()),
            predicate.clone(),
        ]
        .into(),
    };
    assert!(one.is_empty());

    let relation =
        |sub: &Schema, sup: &Schema| sub.subtype_relation_under(sup, &NoLeafRelations, &[]);
    let thinned = meet(vec![Schema::Str, opaque]);
    assert_eq!(relation(&thinned, &Schema::Nothing), Relation::Unknown);
    assert!(!thinned.is_empty());
    let a_and_p = Schema::Refine {
        base: Arc::new(Schema::Str),
        constraints: vec![Constraint::Regex("^a+$".into()), predicate].into(),
    };
    assert_eq!(relation(&a_and_p, &words("^a+$")), Relation::Holds);
    assert_eq!(relation(&a_and_p, &words("^b+$")), Relation::Unknown);

    // The reading keeps the members it read, and only where it left one out.
    let pool = NoLeafRelations;
    let mut kept = None;
    let thinned = meet(vec![words("^a+$"), deep.clone()]);
    assert!(lower_widened(&thinned, &[], &pool, &mut kept, |_| true).is_some());
    assert_eq!(kept, Some(vec![words("^a+$")]));
    let mut kept = None;
    assert!(lower_widened(&pair, &[], &pool, &mut kept, |_| true).is_some());
    assert_eq!(kept, None);
}

// THEORY: a-cut-reference-proves
/// A reference on the supertype's side is unfolded for the set reading, as one
/// on the subject's side is: a pattern refinement is below a fixpoint whose
/// definition holds every string, which only the unfolded supertype says.
#[test]
fn a_reference_above_is_unfolded_for_the_sets() {
    let defs = vec![Schema::union([
        Schema::Str,
        Schema::list(SeqShape::homogeneous(Schema::Ref(DefIx::new(0)))),
    ])];
    let words = Schema::Refine {
        base: Arc::new(Schema::Str),
        constraints: vec![Constraint::Regex("^a+$".into())].into(),
    };
    assert_eq!(
        words.descriptor_contained_in(&Schema::Ref(DefIx::new(0)), &NoLeafRelations, &defs),
        Relation::Holds,
    );
}

// THEORY: a-record-splits-across-a-union
/// Keyed maps met in a meet are one record, their pointwise meet, and the
/// record rule splits it as it splits one map.
///
/// Two open records whose catch-all is a recursive universe meet in a record
/// whose `tier` is a string: below a third record holding a string `tier`,
/// asked as an inclusion, as the emptiness of the difference, and as the meet
/// of one with the complement below the other's complement. The set
/// representation cuts the universe and cannot prove any of the three. Two
/// closed records meet in one the rule also refutes against a record whose
/// `tier` is an integer. A member of another shape beside the maps is left
/// out: the proof stands, and the refutation does not, since the member may
/// admit nothing.
#[test]
fn keyed_maps_met_are_one_record() {
    let universe = Schema::Ref(DefIx::new(0));
    let defs = [Schema::union([
        Schema::Str,
        Schema::Int,
        Schema::list(SeqShape::homogeneous(universe.clone())),
    ])];
    let open = |fields: Vec<(&str, Schema)>| {
        Schema::keyed_map(
            fields
                .into_iter()
                .map(|(name, schema)| Field {
                    name: name.into(),
                    schema,
                    required: true,
                })
                .collect(),
            vec![MapClause {
                key: Schema::Str,
                value: universe.clone(),
            }],
        )
    };
    let user = open(vec![
        ("id", Schema::Str),
        ("tier", Schema::union([Schema::Int, Schema::Str])),
    ]);
    let required = open(vec![("tier", Schema::union([Schema::Str, Schema::Bytes]))]);
    let pro = open(vec![("tier", Schema::Str)]);
    let counted = open(vec![("tier", Schema::Int)]);
    let raw = |members: Vec<Schema>| Schema::Intersection(members.into());
    let opaque = Schema::Refine {
        base: Arc::new(Schema::ANYTHING),
        constraints: vec![Constraint::Predicate(PredIx::new(0))].into(),
    };
    let rules = |sub: &Schema, sup: &Schema| {
        let budget = Budget::new(DECISION_BUDGET);
        sub.subtype_relation(sup, &NoLeafRelations, &defs, &budget)
    };
    let both = raw(vec![user.clone(), required.clone()]);

    assert_eq!(rules(&both, &pro), Relation::Holds);
    assert_eq!(
        raw(vec![
            user.clone(),
            required.clone(),
            pro.clone().complement()
        ])
        .verdict_under_defs(&defs),
        Verdict::Empty,
    );
    assert_eq!(
        rules(
            &raw(vec![user.clone(), pro.clone().complement()]),
            &required.clone().complement()
        ),
        Relation::Holds,
    );
    // A refutation stands on a value of the meet, which the meet rule proves
    // of open maps too, by the record they meet in: `{"id": "x", "tier": "y"}`
    // is in both and outside `counted`.
    assert_eq!(rules(&both, &counted), Relation::Fails);
    let closed = |tier: Schema| {
        Schema::record(
            vec![
                Field {
                    name: "id".into(),
                    schema: Schema::Str,
                    required: true,
                },
                Field {
                    name: "tier".into(),
                    schema: tier,
                    required: true,
                },
            ],
            Openness::Closed,
        )
    };
    let closed_both = raw(vec![
        closed(Schema::union([Schema::Int, Schema::Str])),
        closed(Schema::union([Schema::Str, Schema::Bytes])),
    ]);
    assert_eq!(rules(&closed_both, &closed(Schema::Str)), Relation::Holds);
    assert_eq!(rules(&closed_both, &closed(Schema::Int)), Relation::Fails);

    let beside = raw(vec![user, required, opaque.clone()]);
    assert_eq!(rules(&beside, &pro), Relation::Holds);
    let closed_beside = raw(vec![
        closed(Schema::union([Schema::Int, Schema::Str])),
        closed(Schema::union([Schema::Str, Schema::Bytes])),
        opaque.clone(),
    ]);
    assert_ne!(rules(&closed_beside, &closed(Schema::Int)), Relation::Fails);
}

/// A star sequence or a set below a refinement requiring an element is
/// refuted by the rules on the empty one, whatever the element and the
/// refinement's base: an element with no value leaves the empty container a
/// value, and a reference, whose empty container no reading of the shapes
/// answers for, is no obstacle, the bound alone leaving the empty one out.
#[test]
fn the_empty_container_refutes_a_bound_requiring_an_element_over_any_base() {
    let ints = Schema::list(SeqShape::homogeneous(Schema::Int));
    let defs = [ints.clone()];
    let none_of = |element: Schema| Schema::list(SeqShape::homogeneous(element));
    let at_least_one = Schema::Refine {
        base: Arc::new(Schema::Ref(DefIx::new(0))),
        constraints: vec![Constraint::MinLen(1)].into(),
    };
    for subject in [
        ints,
        Schema::set(Schema::Int),
        none_of(Schema::Nothing),
        Schema::set(Schema::Nothing),
    ] {
        let budget = Budget::new(DECISION_BUDGET);
        assert_eq!(
            subject.subtype_relation(&at_least_one, &NoLeafRelations, &defs, &budget),
            Relation::Fails,
            "{subject:?}"
        );
    }
}

/// The rule relating a meet of keyed maps as one record, asked itself, where
/// another reading may answer the pair first: two closed records whose `tier`
/// meets in a string are refuted below the record whose `tier` is an integer,
/// and beside a member of another shape the rule gives no refutation, since
/// the member may admit nothing.
#[test]
fn the_keyed_map_rule_refutes_where_the_maps_are_all_the_meet_holds() {
    let closed = |tier: Schema| {
        Schema::record(
            vec![field("id", Schema::Str, true), field("tier", tier, true)],
            Openness::Closed,
        )
    };
    let members = [
        closed(Schema::union([Schema::Int, Schema::Str])),
        closed(Schema::union([Schema::Str, Schema::Bytes])),
    ];
    let rule = |members: &[Schema]| {
        let budget = Budget::new(DECISION_BUDGET);
        keyed_meet_below(
            members,
            &closed(Schema::Int),
            &mut Cx::new(&NoLeafRelations, &[], &budget),
        )
    };
    assert_eq!(rule(&members), Relation::Fails);
    let opaque = Schema::Refine {
        base: Arc::new(Schema::ANYTHING),
        constraints: vec![Constraint::Predicate(PredIx::new(0))].into(),
    };
    let beside = [members[0].clone(), members[1].clone(), opaque];
    assert_eq!(rule(&beside), Relation::Unknown);
}

// THEORY: a-record-splits-across-a-union
/// A map minus a map it is below is empty beside a member no rule reads.
///
/// `dict[str, ~int]` is below `dict[str, ~(int >= 0)]`, so the meet of one with
/// the other's complement is empty, and so is that meet beside a predicate:
/// the record rule leaves the predicate out, a meet being below the members it
/// keeps.
#[test]
fn a_map_minus_a_map_above_it_is_empty_beside_a_predicate() {
    let opaque = Schema::Refine {
        base: Arc::new(Schema::ANYTHING),
        constraints: vec![Constraint::Predicate(PredIx::new(0))].into(),
    };
    let raw = |members: Vec<Schema>| Schema::Intersection(members.into());
    let mapping = |value: Schema| {
        Schema::keyed_map(
            Vec::new(),
            vec![MapClause {
                key: Schema::Str,
                value,
            }],
        )
    };
    let positive = Schema::Refine {
        base: Arc::new(Schema::Int),
        constraints: vec![Constraint::Ge(OperandIx::new(0))].into(),
    };
    let apart = raw(vec![
        mapping(positive.complement()).complement(),
        mapping(Schema::Int.complement()),
        opaque,
    ]);
    assert_eq!(apart.verdict_under_defs(&[]), Verdict::Empty);
}

// THEORY: a-record-splits-across-a-union
/// The record rule answers a meet beside a member of another shape with a
/// proof or nothing, and a meet of three records as one.
///
/// `{a: int}` minus `{a: str}` holds `{"a": 1}`, and beside a predicate the
/// rule names no value: the split finds one in the records' meet, which the
/// predicate may refuse. Beside a union of records the meet is proved
/// inhabited, its union distributed into clauses of records, so a refutation
/// of the records' meet alone would be believed: `{a: int | str} & {a: int |
/// str | bytes}` is not below `{a: int}`, and its meet with `{a: int} | {a:
/// None}` is. Three closed records whose `a` meets in `str` are below
/// the record holding a string `a`, R◦ being the meet of every positive record
/// [Cas23, §4.3] and not of two alone.
#[test]
fn a_meet_of_records_beside_another_member_proves_or_declines() {
    let closed = |ty: Schema| {
        Schema::record(
            vec![Field {
                name: "a".into(),
                schema: ty,
                required: true,
            }],
            Openness::Closed,
        )
    };
    let opaque = Schema::Refine {
        base: Arc::new(Schema::ANYTHING),
        constraints: vec![Constraint::Predicate(PredIx::new(0))].into(),
    };
    let raw = |members: Vec<Schema>| Schema::Intersection(members.into());

    let minus = raw(vec![closed(Schema::Int), closed(Schema::Str).complement()]);
    assert_eq!(minus.verdict_under_defs(&[]), Verdict::Inhabited);
    let beside = raw(vec![
        closed(Schema::Int),
        closed(Schema::Str).complement(),
        opaque,
    ]);
    assert_eq!(beside.verdict_under_defs(&[]), Verdict::Unknown);
    let narrowed = raw(vec![
        closed(Schema::union([Schema::Int, Schema::Str])),
        closed(Schema::union([Schema::Int, Schema::Str, Schema::Bytes])),
        Schema::union([closed(Schema::Int), closed(Schema::NoneType)]),
    ]);
    assert_eq!(narrowed.verdict_under_defs(&[]), Verdict::Inhabited);
    assert_eq!(
        narrowed.subtype_relation_under(&closed(Schema::Int), &NoLeafRelations, &[]),
        Relation::Holds,
    );

    let three = raw(vec![
        closed(Schema::union([Schema::Int, Schema::Str])),
        closed(Schema::union([Schema::Str, Schema::Bytes])),
        closed(Schema::union([Schema::Str, Schema::NoneType])),
    ]);
    let budget = Budget::new(DECISION_BUDGET);
    assert_eq!(
        three.subtype_relation(&closed(Schema::Str), &NoLeafRelations, &[], &budget),
        Relation::Holds,
    );
}

// THEORY: kinds-decompose-emptiness
/// A meet shares no value with what one of its members shares none with, and a
/// union is read against it branch by branch first.
///
/// A pattern guarded to its kind, `str & (~str | P)`, is how a translation from
/// JSON Schema applies a keyword to its own kind alone. `int` is disjoint from
/// it by the meet's `str`, so `int` met with a union of two such guards is
/// empty by the rules' first pass, where the set representation refuses the
/// whole for its depth. `int & str` is disjoint from `str | int` only when the
/// union is read first: each branch by the other member, and neither member
/// from the whole union. A member is read where it has a kind of its own or is
/// a union of such, one level in and no further, which bounds the walk on a
/// shared tower: `(int | bytes) & (int | str)`, which is `int`, shares no value
/// with `str | bytes`, each word kind by the member that lacks it, while a
/// member that is a meet is not opened. And a complement member reads nothing:
/// `int & ~str` shares every integer with `int`.
#[test]
fn a_meet_is_disjoint_from_what_one_of_its_members_is() {
    let pattern = |words: &str| Schema::Refine {
        base: Arc::new(Schema::Str),
        constraints: vec![Constraint::Regex(words.into())].into(),
    };
    let guarded = |words: &str| {
        Schema::Intersection(
            vec![
                Schema::Str,
                Schema::Union(
                    vec![Schema::Complement(Arc::new(Schema::Str)), pattern(words)].into(),
                ),
            ]
            .into(),
        )
    };
    assert!(Schema::Int.disjoint(&guarded("^ga_[a-z0-9]{6}$")));
    assert!(guarded("^ga_[a-z0-9]{6}$").disjoint(&Schema::Int));
    let either =
        Schema::Union(vec![guarded("^ga_[a-z0-9]{6}$"), guarded("^gb_[a-z0-9]{6}$")].into());
    let meet = Schema::Intersection(vec![Schema::Int, either.clone()].into());
    assert_eq!(meet.verdict_under(&NoLeafRelations), Verdict::Empty);
    assert_ne!(either.verdict_under(&NoLeafRelations), Verdict::Empty);

    let both = Schema::Intersection(vec![Schema::Int, Schema::Str].into());
    let kinds = Schema::Union(vec![Schema::Str, Schema::Int].into());
    assert!(both.disjoint(&kinds));
    assert!(kinds.disjoint(&both));
    let ints_or = |other: Schema| Schema::Union(vec![Schema::Int, other].into());
    let unions_met =
        Schema::Intersection(vec![ints_or(Schema::Bytes), ints_or(Schema::Str)].into());
    let words = Schema::Union(vec![Schema::Str, Schema::Bytes].into());
    assert!(unions_met.disjoint(&words));
    // One level and no further: a union holding that meet is not opened, so a
    // meet of it declines though it is `int | float` and shares no word.
    let opened_twice =
        Schema::Intersection(vec![Schema::Union(vec![unions_met, Schema::Float].into())].into());
    assert!(!opened_twice.disjoint(&words));

    let not_str =
        Schema::Intersection(vec![Schema::Int, Schema::Complement(Arc::new(Schema::Str))].into());
    assert!(!not_str.disjoint(&Schema::Int));
    assert!(!Schema::Int.disjoint(&not_str));
}

// THEORY: a-record-splits-across-a-union
/// Keyed maps that meet in nothing meet in nothing beside another member, the meet
/// being below them [FCB08, Def. 4.1], and a value they share is claimed of no meet
/// holding another member, which may leave it out.
///
/// The label that empties the maps is one map's field and the other's clause, which the
/// two rules over the fields do not read.
#[test]
fn maps_that_meet_in_nothing_are_empty_beside_a_member() {
    let universe = Schema::Ref(DefIx::new(0));
    let defs = [Schema::union([
        Schema::Str,
        Schema::Int,
        Schema::list(SeqShape::homogeneous(universe.clone())),
    ])];
    let verdict = |members: &[Schema]| {
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&NoLeafRelations, &defs, &budget);
        let verdict = keyed_map_meet_verdict(members, &mut cx);
        (verdict, DECISION_BUDGET - budget.left())
    };
    let beside_a_member = |members: &[Schema]| {
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&NoLeafRelations, &defs, &budget);
        let empty = maps_meeting_in_nothing_beside_a_member(members, &mut cx);
        (empty, budget.left() < DECISION_BUDGET)
    };
    let class = Schema::Instance(ClassIx::new(0));
    let over = Schema::mapping(MapClause {
        key: Schema::Str,
        value: universe.clone(),
    });
    let holding = |schema, required| closed(vec![field("k", schema, required)]);

    let bytes = [over.clone(), holding(Schema::Bytes, true)];
    assert_eq!(verdict(&bytes).0, Verdict::Empty);
    let beside = [&bytes[..], std::slice::from_ref(&class)].concat();
    assert_eq!(beside_a_member(&beside), (true, true));
    assert!(Schema::meet(beside.clone()).is_empty_under(&defs));
    assert_eq!(
        Schema::meet(beside.clone()).subtype_relation_under(
            &Schema::Nothing,
            &NoLeafRelations,
            &defs
        ),
        Relation::Holds
    );
    // Left to the end of a question: the meet's own reading spends no step on it.
    assert_eq!(verdict(&beside), (Verdict::Unknown, 0));

    // An optional label empties nothing, so its maps are not read, and one beside a
    // label required leaves them to be.
    let optional = [over.clone(), holding(Schema::Bytes, false), class.clone()];
    assert_eq!(beside_a_member(&optional), (false, false));
    let one_required = closed(vec![
        field("j", Schema::Int, false),
        field("k", Schema::Bytes, true),
    ]);
    let one_required = [over.clone(), one_required, class.clone()];
    assert_eq!(beside_a_member(&one_required), (true, true));
    // A label with a value empties nothing, and neither does one no rule reads.
    let unread = Schema::Instance(ClassIx::new(1));
    let unread = [over.clone(), holding(unread, true), class.clone()];
    assert_eq!(beside_a_member(&unread), (false, true));
    let shared = [over, holding(Schema::Int, true)];
    assert_eq!(verdict(&shared).0, Verdict::Inhabited);
    let beside = [&shared[..], std::slice::from_ref(&class)].concat();
    assert_eq!(beside_a_member(&beside), (false, true));
    // No member stands beside these maps, and the meet's own reading holds them.
    assert_eq!(beside_a_member(&bytes), (false, false));
    // One map meets no other, and its own reading holds it.
    let bytes_alone = Schema::keyed_map(
        vec![field("k", Schema::Bytes, true)],
        vec![MapClause {
            key: Schema::Str,
            value: Schema::Int,
        }],
    );
    assert_eq!(
        beside_a_member(&[bytes_alone, class.clone()]),
        (false, false)
    );

    // Closed maps are read by their fields alone, beside a member as without one.
    let closed_maps = [holding(Schema::Int, true), holding(universe, true)];
    let (alone, steps) = verdict(&closed_maps);
    assert_eq!(alone, Verdict::Inhabited);
    let beside = [&closed_maps[..], &[class]].concat();
    assert_eq!(verdict(&beside), (Verdict::Unknown, steps));
    assert_eq!(beside_a_member(&beside), (false, false));
}

// THEORY: a-record-splits-across-a-union
/// Keyed maps met in a meet, one of them with clauses, are one record for
/// their values too: the meet is empty where a label it requires has no value,
/// and inhabited where each has one [Cas23, (11)], R◦ being their pointwise
/// meet [Cas23, (12)].
///
/// A label's value is read through the field of that name or through the
/// clause its kind falls under, so `{"tag": str}` met with `dict[str, int]` is
/// empty, a name a mapping over integers cannot hold is empty with it, and two
/// open records over a recursive universe requiring two different fields meet
/// in the dict holding both. A predicate in a label's type declines, and so
/// does a clause keyed by constants, which the partition of key kinds does not
/// read.
#[test]
fn a_meet_of_maps_is_inhabited_where_the_record_they_meet_in_is() {
    let verdict = |members: Vec<Schema>, defs: &[Schema]| {
        keyed_map_meet_verdict(
            &members,
            &mut Cx::new(&NoLeafRelations, defs, &Budget::new(DECISION_BUDGET)),
        )
    };
    let mapping = |key: Schema, value: Schema| Schema::KeyedMap {
        fields: Vec::new().into(),
        defaults: vec![MapClause { key, value }].into(),
    };
    let universe = Schema::Ref(DefIx::new(0));
    let defs = [Schema::union([
        Schema::Str,
        Schema::Int,
        Schema::list(SeqShape::homogeneous(universe.clone())),
    ])];
    let open_over = |fields: Vec<Field>| Schema::KeyedMap {
        fields: fields.into(),
        defaults: vec![MapClause {
            key: Schema::Str,
            value: universe.clone(),
        }]
        .into(),
    };

    let two_fields = vec![
        open_over(vec![field("a", Schema::Int, true)]),
        open_over(vec![field("b", Schema::Str, true)]),
    ];
    assert_eq!(verdict(two_fields, &defs), Verdict::Inhabited);
    let tagged = closed(vec![field("tag", Schema::Str, true)]);
    assert_eq!(
        verdict(vec![tagged.clone(), mapping(Schema::Str, Schema::Int)], &[]),
        Verdict::Empty
    );
    assert_eq!(
        verdict(vec![tagged.clone(), mapping(Schema::Int, Schema::Str)], &[]),
        Verdict::Empty
    );
    assert_eq!(
        verdict(vec![tagged.clone(), mapping(Schema::Str, Schema::Str)], &[]),
        Verdict::Inhabited
    );

    let opaque = Schema::Refine {
        base: Arc::new(Schema::Int),
        constraints: vec![Constraint::Predicate(PredIx::new(0))].into(),
    };
    assert_eq!(
        verdict(
            vec![open(vec![field("a", opaque, true)]), open(vec![])],
            &[]
        ),
        Verdict::Unknown
    );
    let by_constant = mapping(Schema::Literal(ConstIx::new(0)), Schema::Int);
    assert_eq!(verdict(vec![tagged, by_constant], &[]), Verdict::Unknown);
}

// THEORY: a-cut-reference-proves
/// A thinned reading whose conjuncts the rules find a value of is not built
/// for an emptiness question: an inhabited superset proves nothing empty.
///
/// The conjuncts kept are an open map and a guard over it, `{str: ⊤} & (~{str:
/// ⊤} | {"tag": ⊤, str: ⊤})`, a meet no one of them holds a value of alone and
/// the rules find one of once the guard is distributed: its complement branch
/// meets the map in nothing, and its record branch meets it in one record. A
/// map whose values nest past the depth bound is the member left out, and the
/// meet holds `{"tag": []}`.
#[test]
fn a_thinned_reading_the_rules_find_a_value_of_is_not_built() {
    let object = Schema::KeyedMap {
        fields: Vec::new().into(),
        defaults: vec![MapClause {
            key: Schema::Str,
            value: Schema::ANYTHING,
        }]
        .into(),
    };
    let tagged = open(vec![field("tag", Schema::ANYTHING, true)]);
    let guard = Schema::Union(vec![object.clone().complement(), tagged].into());
    let lists = (0..5).fold(Schema::Int, |inner, _| {
        Schema::list(SeqShape::homogeneous(inner))
    });
    let deep = Schema::KeyedMap {
        fields: Vec::new().into(),
        defaults: vec![MapClause {
            key: Schema::Str,
            value: lists,
        }]
        .into(),
    };
    let kept = [object.clone(), guard.clone()];
    assert!(super::emptiness::the_rules_find_a_value(&kept));
    let meet = Schema::Intersection(vec![object, guard, deep].into());
    let mut read = None;
    assert!(
        lower_widened(&meet, &[], &NoLeafRelations, &mut read, |kept| {
            !super::emptiness::the_rules_find_a_value(kept)
        })
        .is_none()
    );
    assert_eq!(read, None);
    assert!(!meet.is_empty());
}

/// A kind reading reads at most `KIND_WALK` nodes, and past them answers as
/// though the schema might hold any kind: a union of `bytes` one short of the
/// bound is read to hold bytes alone, and one at it is read to hold anything;
/// a member past it holds no kind whole, so a meet whose last member is past
/// it holds none. The walk ends with the term without the bound; the bound
/// caps a tower of unions of meets, whose tree is exponential in a term of
/// linear size. A
/// literal spends no node, so `int` beside a table of as many integer
/// constants as the bound, and four times as many, is read to hold integers
/// alone, and the same table holds no kind whole.
#[test]
fn a_kind_reading_stops_at_its_node_bound() {
    use super::readings::KIND_WALK;
    let union_of =
        |members: u32| Schema::Union(vec![Schema::Bytes; usize::try_from(members).unwrap()].into());
    let every_kind = (1u16 << Kind::ALL.len()) - 1;
    assert_eq!(
        union_of(KIND_WALK - 1).kinds_possibly_held(&NoLeafRelations, &[]),
        1 << Kind::Bytes.position()
    );
    assert_eq!(
        union_of(KIND_WALK).kinds_possibly_held(&NoLeafRelations, &[]),
        every_kind
    );
    let past = Schema::Intersection(vec![union_of(KIND_WALK), Schema::Bytes].into());
    assert_eq!(past.kinds_held_whole(&NoLeafRelations, &[]), 0);
    let integers = (1u16 << Kind::Int.position()) | (1 << Kind::Bool.position());
    for constants in [KIND_WALK, 4 * KIND_WALK] {
        let table = |beside: Option<Schema>| {
            Schema::Union(
                beside
                    .into_iter()
                    .chain((0..constants).map(|_| Schema::Literal(ConstIx::new(2))))
                    .collect::<Vec<_>>()
                    .into(),
            )
        };
        assert_eq!(
            table(Some(Schema::Int)).kinds_possibly_held(&Apart, &[]),
            integers,
            "{constants} constants beside int"
        );
        assert_eq!(table(None).kinds_held_whole(&Apart, &[]), 0);
    }
}

/// [`Shifted`]'s integers, ordered, beside constant 0 an `int`, constant 1 a `str` and
/// constant 2 of a type the oracle does not kind.
struct Ranged;

impl Constants for Ranged {
    fn operand(&self, index: OperandIx) -> Option<Operand> {
        Shifted.operand(index)
    }
}

impl LeafRelations for Ranged {
    fn leaf_subtype(&self, _: &Schema, _: &Schema) -> Option<bool> {
        None
    }
    fn literal_kind(&self, constant: ConstIx) -> Option<Kind> {
        [Kind::Int, Kind::Str].get(constant.get()).copied()
    }
    fn compare(&self, a: OperandIx, b: OperandIx) -> Option<core::cmp::Ordering> {
        Some(Shifted::value(a)?.cmp(&Shifted::value(b)?))
    }
    fn no_int_between(
        &self,
        lo: OperandIx,
        lo_strict: bool,
        hi: OperandIx,
        hi_strict: bool,
    ) -> Option<bool> {
        let least = Shifted::value(lo)? + i64::from(lo_strict);
        Some(least > Shifted::value(hi)? - i64::from(hi_strict))
    }
}

/// The reading of the meet of `members` by a plain value of one kind, over [`Ranged`],
/// and the steps it spends.
fn read_by_a_plain_value(members: &[Schema], defs: &[Schema]) -> (Verdict, u32) {
    let budget = Budget::new(DECISION_BUDGET);
    let mut cx = Cx::new(&Ranged, defs, &budget);
    let meet = Schema::Intersection(members.into());
    let verdict = meet.a_plain_value_of_one_kind(u16::MAX, &mut cx);
    (verdict, DECISION_BUDGET - budget.left())
}

/// `base` between two integers, both ends in it.
fn from_to(base: Schema, least: i64, most: i64) -> Schema {
    Schema::refine(
        base,
        vec![
            Constraint::Ge(Shifted::index(least)),
            Constraint::Le(Shifted::index(most)),
        ],
    )
}

// THEORY: kinds-decompose-emptiness, a-refinement-narrows-its-base
/// A meet of unions holds a value where every member keeps one plain value of one kind,
/// and the reading names one across as many unions as the meet has: the bounds each
/// member puts on the kind are one refinement, and the members' other kinds are left out.
///
/// A meet no plain value is in is never read so: an integer above the bound beside it, a
/// `None` a length is asked of, bytes a pattern is asked of, a number met with a text.
#[test]
fn a_meet_of_unions_is_read_at_a_plain_value_of_one_kind() {
    let not = |schema: Schema| schema.complement();
    let either = |branches: Vec<Schema>| Schema::Union(branches.into());
    let whole = Schema::refine(
        Schema::Float,
        vec![Constraint::MultipleOf(Shifted::index(1))],
    );
    let ranged = |least: i64, most: i64| {
        either(vec![
            from_to(Schema::Float, least, most),
            from_to(Schema::Int, least, most),
        ])
    };
    let integer = either(vec![Schema::Int, whole]);
    let texts = Schema::refine(Schema::ANYTHING, vec![Constraint::Regex("a".into())]);
    let sized = Schema::refine(Schema::ANYTHING, vec![Constraint::MinLen(1)]);
    let link = Schema::Ref(DefIx::new(0));
    let defs = [either(vec![
        Schema::list(SeqShape::homogeneous(link.clone())),
        Schema::Int,
    ])];
    let held = [
        // A bounded integer as a translation from JSON Schema writes it, and between 0
        // and 1, where `0` and `1` are plain integers `~bool` holds.
        vec![ranged(1, 200), integer.clone(), not(Schema::Bool)],
        vec![ranged(0, 1), integer.clone(), not(Schema::Bool)],
        // As many unions as the meet holds, each naming one interval of the kind.
        vec![
            ranged(1, 200),
            ranged(3, 9),
            ranged(9, 12),
            ranged(-4, 9),
            ranged(8, 40),
            integer.clone(),
            not(Schema::Bool),
        ],
        // Kinds a member holds none of are left out, literals and containers with them.
        vec![
            either(vec![
                from_to(Schema::Int, 1, 2),
                Schema::Literal(ConstIx::new(1)),
            ]),
            not(either(vec![Schema::Literal(ConstIx::new(1)), Schema::Str])),
        ],
        vec![
            either(vec![Schema::set(Schema::Int), Schema::NoneType]),
            not(Schema::mapping(MapClause {
                key: Schema::Str,
                value: Schema::Int,
            })),
        ],
        // A nested meet, a refined union and a reference are read through.
        vec![
            Schema::Intersection(vec![from_to(Schema::Int, 1, 9), not(Schema::Str)].into()),
            Schema::refine(
                either(vec![Schema::Int, Schema::Str]),
                vec![Constraint::Ge(Shifted::index(9))],
            ),
        ],
        vec![link.clone(), from_to(Schema::Int, 1, 9), not(Schema::Bool)],
        vec![texts.clone(), not(Schema::Bytes)],
        vec![sized.clone(), Schema::Bytes],
        vec![],
    ];
    for members in &held {
        assert_eq!(
            read_by_a_plain_value(members, &defs).0,
            Verdict::Inhabited,
            "{members:?}"
        );
    }
    let empty = [
        vec![
            ranged(1, 2),
            ranged(3, 4),
            integer.clone(),
            not(Schema::Bool),
        ],
        vec![from_to(Schema::Bool, 2, 9), Schema::ANYTHING],
        vec![Schema::Int, Schema::Bool, not(Schema::Bool)],
        vec![sized, either(vec![Schema::NoneType, Schema::Float])],
        vec![texts, either(vec![Schema::Bytes, Schema::Int])],
        vec![link, Schema::Str],
        vec![Schema::Nothing, Schema::Int],
        vec![Schema::Literal(ConstIx::new(0)), Schema::Str],
    ];
    for members in &empty {
        assert_eq!(
            read_by_a_plain_value(members, &defs).0,
            Verdict::Unknown,
            "{members:?}"
        );
    }
}

/// A meet with a member that keeps no plain scalar the reading names is left open with
/// nothing asked of the members beside it, and one without such a member is read. The
/// constant stands last, where a kind's walk of the members starts.
#[test]
fn a_member_no_plain_scalar_is_read_of_leaves_the_meet_unread() {
    /// Counts the constants whose kind is asked.
    struct Asked(core::cell::Cell<usize>);
    impl Constants for Asked {}
    impl LeafRelations for Asked {
        fn leaf_subtype(&self, _: &Schema, _: &Schema) -> Option<bool> {
            None
        }
        fn literal_kind(&self, _: ConstIx) -> Option<Kind> {
            self.0.set(self.0.get() + 1);
            None
        }
    }
    let asked = |member: Schema| {
        let oracle = Asked(core::cell::Cell::new(0));
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&oracle, &[], &budget);
        let meet = Schema::Intersection(vec![member, Schema::Literal(ConstIx::new(0))].into());
        let verdict = meet.a_plain_value_of_one_kind(u16::MAX, &mut cx);
        assert_eq!(verdict, Verdict::Unknown);
        oracle.0.get()
    };
    let list = Schema::list(SeqShape::homogeneous(Schema::Int));
    let predicate = vec![Constraint::MinLen(1), Constraint::Predicate(PredIx::new(0))];
    for member in [
        list.clone(),
        Schema::set(Schema::Int),
        Schema::mapping(MapClause {
            key: Schema::Str,
            value: Schema::Int,
        }),
        Schema::Instance(ClassIx::new(0)),
        Schema::attr_record(vec![crate::ir::Attribute {
            name: "k".into(),
            schema: Schema::Int,
        }]),
        Schema::refine(list.clone(), vec![Constraint::MinLen(1)]),
        Schema::refine(Schema::Str, predicate),
    ] {
        assert_eq!(asked(member.clone()), 0, "{member:?}");
    }
    for member in [
        Schema::Int,
        list.complement(),
        Schema::refine(Schema::Str, vec![Constraint::MinLen(1)]),
    ] {
        assert!(asked(member.clone()) > 0, "{member:?}");
    }
}

// THEORY: a-meet-is-distributed-four-clauses-wide
/// A plain value of a meet of unions is read for the steps its one refinement takes,
/// however many unions the meet holds, where the distribution takes a clause for each
/// product of their branches.
#[test]
fn a_plain_value_costs_no_clause_of_the_distribution() {
    let spent = |unions: i64| {
        let ranged = |least: i64| {
            Schema::Union(
                vec![
                    from_to(Schema::Float, least, 40),
                    from_to(Schema::Int, least, 40),
                ]
                .into(),
            )
        };
        let members: Vec<Schema> = (0..unions)
            .map(ranged)
            .chain([Schema::Bool.complement()])
            .collect();
        let (verdict, steps) = read_by_a_plain_value(&members, &[]);
        assert_eq!(verdict, Verdict::Inhabited, "{unions} unions");
        steps
    };
    let one = spent(1);
    for unions in 2..=8 {
        assert_eq!(spent(unions), one, "{unions} unions");
    }
}

/// The reading names a value of the kinds it is asked, and of no other, and reads a schema
/// that is no meet as its one member.
#[test]
fn a_plain_value_is_of_a_kind_the_reading_is_asked() {
    let either = Schema::Union(vec![Schema::Float, from_to(Schema::Int, 1, 2)].into());
    for kind in Kind::ALL {
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&Ranged, &[], &budget);
        // `True` is an `int` from 1 to 2, and a `bool` under bounds is left open.
        let held = matches!(kind, Kind::Int | Kind::Float);
        let verdict = either.a_plain_value_of_one_kind(1 << kind.position(), &mut cx);
        assert_eq!(verdict == Verdict::Inhabited, held, "{kind:?}");
    }
}

/// A plain value is not named past what the reading reads: a predicate, a class, an
/// attribute, a literal of the kind and one of no kind known, a union that keeps two
/// intervals of the kind, the complement of a refinement, a reference no definition
/// answers, and a union past `KIND_WALK` nodes, one node more than the bound. Nothing is
/// asked of the bounds beside one, so no step is spent.
#[test]
fn a_plain_value_is_not_named_past_a_member_left_unread() {
    let opaque = [
        Schema::refine(Schema::Int, vec![Constraint::Predicate(PredIx::new(0))]),
        Schema::Instance(ClassIx::new(0)),
        Schema::attr_record(vec![crate::ir::Attribute {
            name: "real".into(),
            schema: Schema::Int,
        }]),
        Schema::Literal(ConstIx::new(0)),
        Schema::Literal(ConstIx::new(2)),
        Schema::Union(vec![from_to(Schema::Int, 1, 2), from_to(Schema::Int, 4, 5)].into()),
        from_to(Schema::Int, 1, 2).complement(),
        Schema::Ref(DefIx::new(7)),
    ];
    let numbers = Schema::Intersection(vec![Schema::Int, Schema::Bool.complement()].into());
    for unread in opaque {
        for member in [unread.clone(), Schema::Complement(Arc::new(unread))] {
            assert_eq!(
                read_by_a_plain_value(&[numbers.clone(), member.clone()], &[]),
                (Verdict::Unknown, 0),
                "{member:?}"
            );
            // Nor beside a kind the meet leaves out.
            let either = Schema::Union(vec![member.clone(), Schema::Str].into());
            assert_eq!(
                read_by_a_plain_value(&[numbers.clone(), either], &[]),
                (Verdict::Unknown, 0),
                "{member:?}"
            );
            // A member that settles the kind beside it does so in a union as in a meet.
            let settled = Schema::Union(vec![member.clone(), Schema::Int].into());
            assert_eq!(
                read_by_a_plain_value(&[numbers.clone(), settled], &[]).0,
                Verdict::Inhabited,
                "{member:?}"
            );
        }
    }

    let bound = usize::try_from(super::readings::KIND_WALK).unwrap();
    // The union, its members, and the complement and the `str` in it.
    let beside = |strings: usize| {
        let members = vec![Schema::Str; strings].into_iter().chain([Schema::Int]);
        [
            Schema::Union(members.collect()),
            Schema::Complement(Arc::new(Schema::Str)),
        ]
    };
    assert_eq!(
        read_by_a_plain_value(&beside(bound - 4), &[]).0,
        Verdict::Inhabited
    );
    assert_eq!(
        read_by_a_plain_value(&beside(bound - 3), &[]).0,
        Verdict::Unknown
    );
}

/// A subject holding every value of a kind the supertype holds none of is
/// refuted by the rules alone, at a value of that kind: the universe against
/// the JSON values at `b""`, the complement of the JSON values against them at
/// `b""` too, and the universe against that complement at `None`.
///
/// The kinds are read through the reference to the fixpoint, whose body holds
/// `None`, the booleans, the integers, the floats and the strings whole, and
/// may hold those, lists and dicts. A union holds what either branch holds
/// whole, so `int | bool` holds both kinds, every boolean being an integer.
///
/// A complement whose inner schema may hold every kind is not read as holding
/// one. Every string has a length, so `¬(str≥1 ∪ str≤0 ∪ ¬str)` is empty, and
/// its mismatch with the empty set stands on no value.
#[test]
fn a_kind_the_supertype_holds_none_of_refutes() {
    let json = Schema::Ref(DefIx::new(0));
    let defs = vec![Schema::union([
        Schema::NoneType,
        Schema::Bool,
        Schema::Int,
        Schema::Float,
        Schema::Str,
        Schema::list(SeqShape::homogeneous(json.clone())),
        Schema::mapping(MapClause {
            key: Schema::Str,
            value: json.clone(),
        }),
    ])];
    let kinds = |kinds: &[Kind]| -> u16 { kinds.iter().map(|kind| 1 << kind.position()).sum() };
    let scalars = [
        Kind::NoneType,
        Kind::Bool,
        Kind::Int,
        Kind::Float,
        Kind::Str,
    ];
    assert_eq!(
        json.kinds_held_whole(&NoLeafRelations, &defs),
        kinds(&scalars)
    );
    assert_eq!(
        json.kinds_possibly_held(&NoLeafRelations, &defs),
        kinds(&scalars) | kinds(&[Kind::List, Kind::Dict])
    );
    assert_eq!(
        Schema::Union(vec![Schema::Int, Schema::Bool].into())
            .kinds_held_whole(&NoLeafRelations, &[]),
        kinds(&[Kind::Bool, Kind::Int])
    );

    let rules = |sub: &Schema, sup: &Schema| {
        let budget = Budget::new(DECISION_BUDGET);
        sub.subtype_relation(sup, &NoLeafRelations, &defs, &budget)
    };
    let not_json = Schema::Complement(Arc::new(json.clone()));
    assert_eq!(rules(&Schema::ANYTHING, &json), Relation::Fails);
    assert_eq!(rules(&not_json, &json), Relation::Fails);
    assert_eq!(rules(&Schema::ANYTHING, &not_json), Relation::Fails);

    let length = |bound: Constraint| Schema::Refine {
        base: Arc::new(Schema::Str),
        constraints: vec![bound].into(),
    };
    let empty = Schema::Complement(Arc::new(Schema::Union(
        vec![
            length(Constraint::MinLen(1)),
            length(Constraint::MaxLen(0)),
            Schema::Complement(Arc::new(Schema::Str)),
        ]
        .into(),
    )));
    assert_ne!(rules(&empty, &Schema::Nothing), Relation::Fails);
}

/// A class is read for the kinds it lays down by the per-kind readings, where a
/// dict key's class is the question, and as holding any kind by the walk the
/// kind refutation reads, where `outside_the_class` asks about the one kind a
/// subject has. Class 0 of [`Kinded`] is laid out as a list.
#[test]
fn a_class_is_read_for_its_kinds_by_the_per_kind_readings_alone() {
    let class = Schema::Instance(ClassIx::new(0));
    assert!(class.holds_no_value_of(Kind::Dict, &Kinded));
    assert!(!class.holds_no_value_of(Kind::List, &Kinded));
    let every_kind = (1u16 << Kind::ALL.len()) - 1;
    assert_eq!(class.kinds_possibly_held(&Kinded, &[]), every_kind);
}

/// A query whose steps the pair spent asks no part. Every part is a reading of
/// the set representation that no step counts, and a pair the rules spent the
/// budget on has as many parts as members and branches. Forty patterns below a
/// pattern each is below are proved a member at a time with steps left, and
/// declined with none.
#[test]
fn a_spent_query_asks_no_part() {
    let pattern = |words: &str| Schema::Refine {
        base: Arc::new(Schema::Str),
        constraints: vec![Constraint::Regex(words.into())].into(),
    };
    let some = Schema::union((0..40).map(|i| pattern(&format!("p{i}"))));
    let digits = pattern("p[0-9]+");
    let parts = |steps| {
        let budget = Budget::new(steps);
        some.decided_by_parts(&digits, &mut Cx::new(&NoLeafRelations, &[], &budget), true)
    };
    assert_eq!(parts(DECISION_BUDGET), Relation::Holds);
    assert_eq!(parts(0), Relation::Unknown);
}

/// A branch the rules refute does not hold the subject, so where nothing
/// narrows the parts reading lowers no branch the rules refuted at the root:
/// a `str` of at least 255 characters meets each of four bounds on its length, the
/// rules refute it below each alone, and the record they keep is read back. A
/// query whose root kept no record lowers every branch. One past the widest union
/// the record holds asks the rules of each, and lowers the branches they decline.
/// The record is read as no member placed by the readings of a union subject and
/// a meet.
#[test]
fn a_branch_the_rules_refute_is_not_lowered() {
    use super::goal_tests::goals::pairs_read_by_the_sets;
    let text = |constraints: Vec<Constraint>| Schema::Refine {
        base: Arc::new(Schema::Str),
        constraints: constraints.into(),
    };
    let subject = text(vec![Constraint::MinLen(255)]);
    let branches: Members = vec![
        text(vec![Constraint::MaxLen(2048)]),
        text(vec![Constraint::MinLen(511)]),
        text(vec![Constraint::MinLen(64), Constraint::MaxLen(1000)]),
        text(vec![Constraint::MinLen(257), Constraint::MaxLen(300)]),
    ]
    .into();
    let union = Schema::Union(Arc::clone(&branches));
    let lowered = |root: bool| {
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&NoLeafRelations, &[], &budget);
        if root {
            assert_eq!(subject.is_subtype_rec(&union, &mut cx), Relation::Unknown);
        }
        let before = pairs_read_by_the_sets();
        let answer = subject.decided_by_parts(&union, &mut cx, true);
        (answer, pairs_read_by_the_sets() - before)
    };
    assert_eq!(lowered(true), (Relation::Unknown, 0), "read back");
    assert_eq!(lowered(false), (Relation::Unknown, 4), "no record kept");
    let short = text(vec![Constraint::MinLen(5)]);
    let wide = Schema::Union(
        (0..=MEMBERS_HELD)
            .map(|k| text(vec![Constraint::MaxLen(6 + k)]))
            .collect::<Vec<_>>()
            .into(),
    );
    let budget = Budget::new(DECISION_BUDGET);
    let mut cx = Cx::new(&NoLeafRelations, &[], &budget);
    let _root = short.is_subtype_rec(&wide, &mut cx);
    let before = pairs_read_by_the_sets();
    let _parts = short.decided_by_parts(&wide, &mut cx, true);
    assert_eq!(
        pairs_read_by_the_sets() - before,
        0,
        "a union wider than the record lowers no branch the rules refute"
    );
    // Over every value, since the rules read the words of a `str`'s patterns.
    let pattern = |text: String| Schema::Refine {
        base: Arc::new(Schema::ANYTHING),
        constraints: vec![Constraint::Regex(text)].into(),
    };
    let word = pattern("a+".into());
    let declined = Schema::Union(
        (0..=MEMBERS_HELD)
            .map(|k| pattern(format!("a{{1,{}}}", k + 2)))
            .collect::<Vec<_>>()
            .into(),
    );
    let budget = Budget::new(DECISION_BUDGET);
    let mut cx = Cx::new(&NoLeafRelations, &[], &budget);
    let _root = word.is_subtype_rec(&declined, &mut cx);
    let before = pairs_read_by_the_sets();
    let _parts = word.decided_by_parts(&declined, &mut cx, true);
    assert_eq!(
        pairs_read_by_the_sets() - before,
        MEMBERS_HELD as u64 + 1,
        "and every branch they decline"
    );
    let budget = Budget::new(DECISION_BUDGET);
    let mut cx = Cx::new(&NoLeafRelations, &[], &budget);
    let _root = subject.is_subtype_rec(&union, &mut cx);
    assert_eq!(
        cx.held_below(&subject, &branches),
        Some(0),
        "no member placed"
    );
}

/// The branches the rules refuted are kept at a query's root alone, for at
/// most [`MEMBERS_HELD`] branches, and read back by that query, for that
/// subject and those branches alone. A list of at least 255 items is refuted
/// below every list of at most `k` items: sixty-four such branches are kept
/// whole and sixty-five are not, and a union asked a level below the root
/// keeps nothing.
#[test]
fn the_refuted_branches_are_kept_at_the_root_alone() {
    let list = |constraints: Vec<Constraint>| Schema::Refine {
        base: Arc::new(Schema::list(SeqShape::homogeneous(Schema::ANYTHING))),
        constraints: constraints.into(),
    };
    let subject = list(vec![Constraint::MinLen(255)]);
    let shorter = |width: usize| -> Members {
        (0..width)
            .map(|k| list(vec![Constraint::MaxLen(k)]))
            .collect::<Vec<_>>()
            .into()
    };
    let kept = |branches: &Members, depth: u32| {
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&NoLeafRelations, &[], &budget);
        budget.depth.set(depth);
        let union = Schema::Union(Arc::clone(branches));
        assert_eq!(subject.is_subtype_rec(&union, &mut cx), Relation::Fails);
        cx.refuted_at_the_root(&subject, branches)
    };
    let widest = shorter(MEMBERS_HELD);
    assert_eq!(kept(&widest, 0), u64::MAX, "every branch kept");
    assert_eq!(kept(&shorter(MEMBERS_HELD + 1), 0), 0, "past the widest");
    assert_eq!(kept(&widest, 1), 0, "a level below the root");
    let budget = Budget::new(DECISION_BUDGET);
    let cx = Cx::new(&NoLeafRelations, &[], &budget);
    let query = cx.query();
    let keep = |number: u64, of: &Schema, branches: &Members| {
        HELD.with_borrow_mut(|held| {
            *held = Some((number, of.clone(), Arc::clone(branches), 0, 0b10));
        });
    };
    keep(query, &subject, &widest);
    assert_eq!(cx.refuted_at_the_root(&subject, &widest), 0b10);
    assert_eq!(
        cx.refuted_at_the_root(&subject, &widest),
        0,
        "taken as read"
    );
    keep(query + 1, &subject, &widest);
    assert_eq!(
        cx.refuted_at_the_root(&subject, &widest),
        0,
        "another query's"
    );
    keep(query, &Schema::Int, &widest);
    assert_eq!(
        cx.refuted_at_the_root(&subject, &widest),
        0,
        "another subject's"
    );
    keep(query, &subject, &shorter(MEMBERS_HELD));
    assert_eq!(
        cx.refuted_at_the_root(&subject, &widest),
        0,
        "another union's"
    );
}

// THEORY: semantic-subtyping
/// A union is decided a part at a time where both deciders decline it whole.
///
/// Four exits, each on a pair only that exit decides. Patterns past the set
/// representation's node bound are below a pattern each is below, asked a member
/// at a time, and a digit pattern is equivalent to as many patterns, one of them
/// the same set spelled in a group and each below it, both ways round. A member
/// the set representation empties is below patterns too wide for it to lower,
/// which are lowered once rather than once a member.
/// `str` against a fixpoint of lists beside a pattern is the pattern's
/// question once the fixpoint, which shares no value with `str`, is dropped,
/// and the set representation refutes it at a string the pattern refuses,
/// where the whole pair holds a reference cut at the root of its unfolding --
/// a definition naming another beside `None` -- and could only be proved. A
/// subject below one branch of those is proved by that branch where nothing
/// narrows.
///
/// And the rules' own exit: a union is refuted by a member whose refutation
/// stands, although the union's emptiness, read from the pattern first, is
/// unknown to them.
#[test]
fn a_union_is_decided_a_part_at_a_time() {
    let pattern = |words: &str| Schema::Refine {
        base: Arc::new(Schema::Str),
        constraints: vec![Constraint::Regex(words.into())].into(),
    };
    // Two nodes a pattern, so this many are past the bound however they are met.
    let wide = BUDGET as usize / 2 + 1;
    let numbered =
        |prefix: &str| Schema::union((0..wide).map(|i| pattern(&format!("{prefix}{i}"))));
    let some = numbered("p");
    let whole =
        |sub: &Schema, sup: &Schema| sub.descriptor_contained_in(sup, &NoLeafRelations, &[]);
    assert_eq!(whole(&some, &pattern("p[0-9]+")), Relation::Unknown);
    assert_eq!(
        some.subtype_relation_under(&pattern("p[0-9]+"), &NoLeafRelations, &[]),
        Relation::Holds
    );
    let digit = pattern("p[0-9]");
    let spelled = Schema::union(
        (0..10)
            .flat_map(|i| {
                (0..=wide / 10)
                    .map(move |groups| format!("{}p{i}{}", "(".repeat(groups), ")".repeat(groups)))
            })
            .chain(["(p[0-9])".to_owned(), "p1|p2".to_owned()])
            .map(|words| pattern(&words)),
    );
    assert_eq!(whole(&digit, &spelled), Relation::Unknown);
    assert!(digit.is_equivalent_under(&spelled, &NoLeafRelations, &[]));
    let no_string = Schema::Refine {
        base: Arc::new(Schema::Str),
        constraints: vec![Constraint::Regex("a".into()), Constraint::MinLen(2)].into(),
    };
    let with_none = Schema::Union(vec![no_string, pattern("p1")].into());
    assert_eq!(whole(&with_none, &some), Relation::Unknown);
    assert_eq!(
        with_none.subtype_relation_under(&some, &NoLeafRelations, &[]),
        Relation::Holds
    );

    let nested = Schema::Ref(DefIx::new(0));
    let defs = [
        Schema::union([Schema::NoneType, Schema::Ref(DefIx::new(1))]),
        Schema::list(SeqShape::homogeneous(nested.clone())),
    ];
    let beside = Schema::Union(vec![pattern("a"), nested].into());
    assert_eq!(
        Schema::Str.descriptor_contained_in(&beside, &NoLeafRelations, &defs),
        Relation::Unknown
    );
    assert_eq!(
        Schema::Str.subtype_relation_under(&beside, &NoLeafRelations, &defs),
        Relation::Fails
    );

    let branches = Schema::union(
        (0..wide - 1)
            .map(|i| pattern(&format!("q{i}")))
            .chain([pattern("p[0-9]")]),
    );
    assert_eq!(whole(&pattern("p1|p2"), &branches), Relation::Unknown);
    assert_eq!(
        pattern("p1|p2").subtype_relation_under(&branches, &NoLeafRelations, &[]),
        Relation::Holds
    );

    let budget = Budget::new(DECISION_BUDGET);
    assert_eq!(
        beside.subtype_relation(&Schema::Nothing, &NoLeafRelations, &defs, &budget),
        Relation::Fails
    );
}

/// `is_empty` reads a union a member at a time, as the relation below
/// `nothing` does, so the two answer alike: `bool & ~((bool | list) & ~str)` is
/// empty, every `bool` being in the inner meet, and so is `str & int`, and the
/// union of the two is empty to both.
#[test]
fn a_union_of_empty_members_is_read_empty_as_it_is_below_nothing() {
    let list = Schema::list(SeqShape::homogeneous(Schema::ANYTHING));
    let inner = Schema::meet_within(
        [
            Schema::union_within([Schema::Bool, list], &[]),
            Schema::Str.complement(),
        ],
        &[],
    );
    let empty = Schema::meet_within([Schema::Bool, inner.complement()], &[]);
    assert!(empty.is_empty());
    let union = Schema::union_within(
        [empty, Schema::meet_within([Schema::Str, Schema::Int], &[])],
        &[],
    );
    assert_eq!(
        union.subtype_relation_under(&Schema::Nothing, &NoLeafRelations, &[]),
        Relation::Holds
    );
    assert!(
        union.is_empty(),
        "{union:?} is below nothing and not read empty"
    );
}

/// An oracle carrying operand `i` as the integer `i - 64`, which reads every
/// operand as an `int` and divides two the way `%` does.
struct Shifted;

impl Shifted {
    fn index(value: i64) -> OperandIx {
        OperandIx::new(usize::try_from(value + 64).unwrap())
    }

    fn value(index: OperandIx) -> Option<i64> {
        Some(i64::try_from(index.get()).ok()? - 64)
    }
}

impl Constants for Shifted {
    fn operand(&self, index: OperandIx) -> Option<Operand> {
        Shifted::value(index).map(Operand::Integer)
    }
}

impl LeafRelations for Shifted {
    fn leaf_subtype(&self, _: &Schema, _: &Schema) -> Option<bool> {
        None
    }
    fn operand_kind(&self, _: OperandIx) -> Option<Kind> {
        Some(Kind::Int)
    }
    fn divides(&self, step: OperandIx, multiple: OperandIx) -> Option<bool> {
        let step = Shifted::value(step).filter(|&step| step != 0)?;
        Some(Shifted::value(multiple)? % step == 0)
    }
}

/// A refinement of `int` by a step and integer bounds, against another step.
fn stepped(step: i64, bounds: &[Constraint]) -> Schema {
    Schema::Refine {
        base: Arc::new(Schema::Int),
        constraints: [Constraint::MultipleOf(Shifted::index(step))]
            .into_iter()
            .chain(bounds.iter().cloned())
            .collect::<Vec<_>>()
            .into(),
    }
}

/// A step is refuted by one of its own multiples that the other step does not
/// divide: 30 below 7 at 30, 6 below 25 at 6, and between 4 and 6 the multiples
/// of 2 are 4 and 6, and 6 is no multiple of 4. One multiple between the
/// bounds is asked alone: 4 is a multiple of 4, so nothing refutes it, and 6
/// is not. Two steps on one subject are their least common multiple: no
/// multiple of 3 and 2 lies at 2.
///
/// The emptiness of the same refinements is read exactly: no multiple of 10
/// lies strictly between 0 and 10, and 10 lies at or under it.
///
/// And against an oracle that divides nothing: a multiple of 3 from 0.5 up is 3, which
/// is odd, a step the other divides is proved, and `True` is the step 1.
#[test]
fn a_step_is_refuted_by_one_of_its_multiples() {
    /// Operand 0 is the float 0.5 and operand 1 is `True`, and the oracle
    /// divides nothing.
    struct Mixed;
    impl Constants for Mixed {
        fn operand(&self, index: OperandIx) -> Option<Operand> {
            Some(match Shifted::value(index)? {
                0 => Operand::Float(0.5),
                1 => Operand::Boolean(true),
                value => Operand::Integer(value),
            })
        }
    }
    impl LeafRelations for Mixed {
        fn leaf_subtype(&self, _: &Schema, _: &Schema) -> Option<bool> {
            None
        }
    }

    let at = |value: i64| Shifted::index(value);
    let rules = |sub: &Schema, sup: &Schema| {
        sub.subtype_relation(sup, &Shifted, &[], &Budget::new(DECISION_BUDGET))
    };
    let between = |low: i64, high: i64| [Constraint::Ge(at(low)), Constraint::Le(at(high))];
    assert_eq!(rules(&stepped(30, &[]), &stepped(7, &[])), Relation::Fails);
    assert_eq!(rules(&stepped(6, &[]), &stepped(25, &[])), Relation::Fails);
    assert_eq!(rules(&stepped(4, &[]), &stepped(2, &[])), Relation::Holds);
    assert_eq!(
        rules(&stepped(2, &between(4, 6)), &stepped(4, &[])),
        Relation::Fails
    );
    assert_ne!(
        rules(&stepped(2, &between(4, 4)), &stepped(4, &[])),
        Relation::Fails
    );
    assert_eq!(
        rules(&stepped(2, &between(6, 6)), &stepped(4, &[])),
        Relation::Fails
    );
    assert_eq!(
        rules(&stepped(2, &between(-6, -6)), &stepped(4, &[])),
        Relation::Fails
    );
    let strictly = [Constraint::Gt(at(0)), Constraint::Lt(at(10))];
    assert_eq!(
        stepped(10, &strictly).verdict_under(&Shifted),
        Verdict::Empty
    );
    let closed = [Constraint::Gt(at(0)), Constraint::Le(at(10))];
    assert_eq!(
        stepped(10, &closed).verdict_under(&Shifted),
        Verdict::Inhabited
    );
    assert_eq!(
        rules(&stepped(10, &closed), &stepped(4, &[])),
        Relation::Fails
    );

    let two_steps = Schema::Refine {
        base: Arc::new(Schema::Int),
        constraints: [Constraint::MultipleOf(at(3)), Constraint::MultipleOf(at(2))]
            .into_iter()
            .chain(between(2, 2))
            .collect::<Vec<_>>()
            .into(),
    };
    assert_eq!(two_steps.verdict_under(&Shifted), Verdict::Empty);

    let mixed = |sub: &Schema, sup: &Schema| {
        sub.subtype_relation(sup, &Mixed, &[], &Budget::new(DECISION_BUDGET))
    };
    let above_a_half = stepped(3, &[Constraint::Ge(at(0))]);
    assert_eq!(mixed(&above_a_half, &stepped(2, &[])), Relation::Fails);
    assert_eq!(mixed(&stepped(4, &[]), &stepped(2, &[])), Relation::Holds);
    assert_eq!(mixed(&stepped(1, &[]), &stepped(2, &[])), Relation::Fails);
}

proptest! {
    // THEORY: a-refinement-narrows-its-base, a-multiple-is-found-through-the-gcd
    /// A refinement of `int` by one step and integer bounds is refuted below
    /// another step exactly where one of its multiples is no multiple of that
    /// step, and its emptiness is read exactly.
    ///
    /// The values are read in a window past every bound drawn, wide enough to
    /// hold a run of multiples of each step on an open side: two steps of at
    /// most thirty between two hundred and its negation.
    #[test]
    fn a_step_is_refuted_where_one_of_its_multiples_is_outside(
        step in 1i64..=30,
        other in 1i64..=30,
        low in proptest::option::of((-40i64..=40, any::<bool>())),
        high in proptest::option::of((-40i64..=40, any::<bool>())),
    ) {
        let at = |value: i64| Shifted::index(value);
        let mut bounds = Vec::new();
        if let Some((value, strict)) = low {
            bounds.push(if strict { Constraint::Gt(at(value)) } else { Constraint::Ge(at(value)) });
        }
        if let Some((value, strict)) = high {
            bounds.push(if strict { Constraint::Lt(at(value)) } else { Constraint::Le(at(value)) });
        }
        let subject = stepped(step, &bounds);
        let lowest = low.map_or(-200, |(value, strict)| value + i64::from(strict));
        let highest = high.map_or(200, |(value, strict)| value - i64::from(strict));
        let held: Vec<i64> = (lowest..=highest).filter(|value| value % step == 0).collect();
        let outside = held.iter().any(|value| value % other != 0);
        let answer =
            subject.subtype_relation(&stepped(other, &[]), &Shifted, &[], &Budget::new(DECISION_BUDGET));
        prop_assert_eq!(answer == Relation::Fails, outside, "{:?}", answer);
        let verdict = subject.verdict_under(&Shifted);
        prop_assert_eq!(verdict == Verdict::Empty, held.is_empty(), "{:?}", verdict);
        prop_assert_ne!(verdict, Verdict::Unknown);
    }
}

/// The numbers the law below draws its bounds and steps from: a half for each, by its
/// index, an `int` where it is whole and the index is even and a `float` elsewhere, and past
/// a hundred on either side the infinity there.
struct Halves;

impl Halves {
    fn index(halves: i64, as_float: bool) -> OperandIx {
        OperandIx::new(usize::try_from((halves + 200) * 2 + i64::from(as_float)).unwrap())
    }

    fn value(index: OperandIx) -> (f64, bool) {
        let halves = i32::try_from(index.get() / 2).unwrap() - 200;
        if halves.abs() == 200 {
            return (f64::from(halves) * f64::INFINITY, true);
        }
        let is_float = index.get() % 2 == 1 || halves % 2 != 0;
        (f64::from(halves) / 2.0, is_float)
    }
}

impl Constants for Halves {
    fn operand(&self, index: OperandIx) -> Option<Operand> {
        Some(match Halves::value(index) {
            (value, true) => Operand::Float(value),
            #[expect(clippy::cast_possible_truncation, reason = "a whole number under 200")]
            (value, false) => Operand::Integer(value as i64),
        })
    }
}

impl LeafRelations for Halves {
    fn leaf_subtype(&self, _: &Schema, _: &Schema) -> Option<bool> {
        None
    }
}

/// One bound or step, beside up to two bounds and one step more, the steps whole where
/// `whole`.
fn number_constraints(whole: bool) -> impl Strategy<Value = Vec<Constraint>> {
    let bound = (0..4, -30i64..=30, any::<bool>()).prop_map(|(which, halves, as_float)| {
        let at = Halves::index(halves, as_float);
        match which {
            0 => Constraint::Ge(at),
            1 => Constraint::Gt(at),
            2 => Constraint::Le(at),
            _ => Constraint::Lt(at),
        }
    });
    let step = (1i64..=9).prop_map(move |step| {
        let halves = if whole { step * 2 } else { step };
        Constraint::MultipleOf(Halves::index(halves, !whole))
    });
    (
        prop_oneof![bound.clone(), step.clone()],
        proptest::collection::vec(bound, 0..3),
        proptest::option::of(step),
    )
        .prop_map(|(first, bounds, step)| {
            let mut constraints = vec![first];
            constraints.extend(bounds);
            constraints.extend(step);
            constraints
        })
}

fn meets_every(value: f64, constraints: &[Constraint]) -> bool {
    constraints.iter().all(|constraint| match constraint {
        Constraint::Ge(at) => value >= Halves::value(*at).0,
        Constraint::Gt(at) => value > Halves::value(*at).0,
        Constraint::Le(at) => value <= Halves::value(*at).0,
        Constraint::Lt(at) => value < Halves::value(*at).0,
        Constraint::MultipleOf(at) => value.rem_euclid(Halves::value(*at).0) == 0.0,
        _ => false,
    })
}

proptest! {
    // THEORY: a-refinement-narrows-its-base, a-multiple-is-found-through-the-gcd
    /// A refinement of `int`, of `float` or of both by bounds and steps is below another
    /// exactly where each of its numbers is, and empty exactly where it holds none, with no
    /// answer left open: alone, and beside the complement of a kind of no number, where a
    /// pair that fails is left open and no wrong one is given.
    ///
    /// The numbers are read a quarter apart in a window past every bound drawn and two of
    /// the greatest common multiples, and at the floats beside each half, which tell a list
    /// of no step from one of some.
    #[test]
    fn a_number_refinement_is_below_another_where_each_of_its_numbers_is(
        base in 0usize..3,
        narrow in number_constraints(true),
        of_halves in number_constraints(false),
        wide in number_constraints(true),
        by_halves in number_constraints(false),
        whole in any::<bool>(),
    ) {
        let whole = whole || base != 1;
        let (narrow, wide) = if whole { (narrow, wide) } else { (of_halves, by_halves) };
        let both = Schema::union([Schema::Int, Schema::Float]);
        let base = [Schema::Int, Schema::Float, both][base].clone();
        let mut held = Vec::new();
        for quarters in -1200i32..=1200 {
            let value = f64::from(quarters) / 4.0;
            if quarters % 4 == 0 || base != Schema::Int {
                held.push(value);
            }
            if quarters % 2 == 0 && base != Schema::Int {
                held.extend([value.next_up(), value.next_down()]);
            }
        }
        held.retain(|value| meets_every(*value, &narrow));
        let below = held.iter().all(|value| meets_every(*value, &wide));
        let of = |constraints: &Vec<Constraint>| Schema::Refine {
            base: Arc::new(base.clone()),
            constraints: constraints.clone().into(),
        };
        let ask = |sub: &Schema, sup: &Schema| sub.subtype_relation_under(sup, &Halves, &[]);
        let (sub, sup) = (of(&narrow), of(&wide));
        prop_assert_eq!(ask(&sub, &sup), Relation::decided(below), "{:?} {:?}", sub, sup);
        prop_assert_eq!(
            sub.verdict_under(&Halves),
            if held.is_empty() { Verdict::Empty } else { Verdict::Inhabited },
            "{:?}",
            sub,
        );
        let apart: Vec<Schema> = narrow
            .iter()
            .map(|constraint| of(&vec![constraint.clone()]))
            .chain([Schema::Str.complement()])
            .collect();
        let beside = ask(&Schema::Intersection(apart.into()), &sup);
        prop_assert!(beside == Relation::decided(below) || !below, "{:?} {:?}", sub, sup);
        prop_assert_ne!(beside, Relation::decided(!below), "{:?} {:?}", sub, sup);
    }
}

/// The constraints of a pair of number refinements answer for its bases only where one lies
/// within the other, and refute it by a number whatever they are: `Annotated[float,
/// MultipleOf(2)]` meets `MultipleOf(1)` everywhere and no `float` is an `int`, and the 2 of
/// `int` is outside `MultipleOf(4)` over `object`. A constraint of the supertype that is not
/// read leaves a refutation by one that is, and no proof. An infinity bounds nothing from one
/// side and leaves no number of a step on the other.
#[test]
fn the_numbers_of_a_pair_answer_for_its_constraints_alone() {
    let of = |base: Schema, constraints: Vec<Constraint>| Schema::Refine {
        base: Arc::new(base),
        constraints: constraints.into(),
    };
    let ask = |sub: &Schema, sup: &Schema| {
        sub.subtype_relation(sup, &Halves, &[], &Budget::new(DECISION_BUDGET))
    };
    let step = |whole: i64| Constraint::MultipleOf(Halves::index(whole * 2, false));
    let floats = of(Schema::Float, vec![step(2)]);
    assert_eq!(
        ask(&floats, &of(Schema::Float, vec![step(1)])),
        Relation::Holds
    );
    assert_ne!(
        ask(&floats, &of(Schema::Int, vec![step(1)])),
        Relation::Holds
    );
    let ints = of(Schema::Int, vec![step(2)]);
    assert_eq!(
        ask(&ints, &of(Schema::ANYTHING, vec![step(4)])),
        Relation::Fails
    );
    let unread = Constraint::Predicate(PredIx::new(0));
    let beside = |whole| of(Schema::Int, vec![step(whole), unread.clone()]);
    assert_eq!(ask(&ints, &beside(4)), Relation::Fails);
    assert_eq!(ask(&ints, &beside(1)), Relation::Unknown);
    assert_eq!(
        ask(&beside(2), &of(Schema::Int, vec![step(4)])),
        Relation::Unknown
    );
    // No integer is over 0 and under 1, so each of them is a multiple of 4.
    let between = |low: i64, high: i64| {
        let at = |whole: i64| Halves::index(whole * 2, false);
        vec![Constraint::Gt(at(low)), Constraint::Lt(at(high))]
    };
    let kept = super::constraints::numbers_keep_to;
    // Every integer from a half up is from 1 up, and a half is not.
    let both = Schema::union([Schema::Int, Schema::Float]);
    let from = |halves: i64| [Constraint::Ge(Halves::index(halves, true))];
    assert_eq!(
        kept(&Schema::Int, &from(1), &from(2), &Halves),
        Relation::Holds
    );
    assert_eq!(kept(&both, &from(1), &from(2), &Halves), Relation::Fails);
    let four = [step(4)];
    assert_eq!(
        kept(&Schema::Int, &between(0, 1), &four, &Halves),
        Relation::Holds
    );
    assert_eq!(
        kept(&Schema::Int, &between(0, 2), &four, &Halves),
        Relation::Fails
    );
    let (none, every) = (Halves::index(-200, true), Halves::index(200, true));
    for base in [Schema::Int, Schema::Float] {
        let beside = |bound| of(base.clone(), vec![step(4), bound]).verdict_under(&Halves);
        assert_eq!(beside(Constraint::Ge(every)), Verdict::Empty);
        assert_eq!(beside(Constraint::Lt(none)), Verdict::Empty);
        assert_eq!(beside(Constraint::Le(every)), Verdict::Inhabited);
        assert_eq!(beside(Constraint::Gt(none)), Verdict::Inhabited);
    }
}

/// A bound at the least `i128`, whose negation is none: the least even number from it up is
/// it, and the least multiple of 3 is the one after it, so the ones to 0 are some.
#[test]
fn a_step_is_read_from_the_least_bound_the_arithmetic_holds() {
    struct Least;
    impl Constants for Least {
        fn operand(&self, index: OperandIx) -> Option<Operand> {
            Some(match index.get() {
                0 => Operand::Float((-2f64).powi(127)),
                step => Operand::Integer(i64::try_from(step).unwrap() - 1),
            })
        }
    }
    impl LeafRelations for Least {
        fn leaf_subtype(&self, _: &Schema, _: &Schema) -> Option<bool> {
            None
        }
    }
    let kept = super::constraints::numbers_keep_to;
    let least = Constraint::Ge(OperandIx::new(0));
    let past = Constraint::Gt(OperandIx::new(0));
    let to_zero = Constraint::Le(OperandIx::new(1));
    for (step, is_a_multiple) in [(1, true), (2, true), (3, false)] {
        let step = Constraint::MultipleOf(OperandIx::new(step + 1));
        let from_it = [step.clone(), least.clone()];
        let ask =
            |wide: &Constraint| kept(&Schema::Int, &from_it, std::slice::from_ref(wide), &Least);
        assert_eq!(ask(&least), Relation::Holds);
        assert_eq!(ask(&past), Relation::decided(!is_a_multiple));
        assert_eq!(ask(&to_zero), Relation::Fails);
        let some = Schema::refine(Schema::Int, vec![step, least.clone(), to_zero.clone()]);
        assert_eq!(some.verdict_under(&Least), Verdict::Inhabited);
    }
}

/// The refinements of one base a meet holds beside members of another shape are read as one:
/// the first base two of them refine, whichever members stand between, and nothing where no
/// two are of one base or no step stands on either side. `-4.5` and no other float is at
/// least and at most `-4.5`, and it is a multiple of `1.5`.
#[test]
fn the_refinements_of_one_base_are_read_together_beside_other_members() {
    let below = super::emptiness::the_refinements_of_one_base;
    let read = |members: &[Schema]| below(members, &Schema::Int);
    let (low, step) = (
        Constraint::Ge(OperandIx::new(0)),
        Constraint::MultipleOf(OperandIx::new(1)),
    );
    let over =
        |base: Schema, constraint: &Constraint| Schema::refine(base, vec![constraint.clone()]);
    let beside = Schema::Bool.complement();
    let (first, second) = (over(Schema::Int, &low), over(Schema::Int, &step));
    let one = Schema::refine(Schema::Int, vec![low.clone(), step]);
    let other = over(Schema::Float, &low);
    assert_eq!(
        read(&[other.clone(), first.clone(), beside.clone(), second]),
        Some(one)
    );
    assert_eq!(read(&[other, first.clone(), beside.clone()]), None);
    let high = over(Schema::Int, &Constraint::Le(OperandIx::new(1)));
    let bounded = [first, beside.clone(), high];
    assert_eq!(read(&bounded), None);
    let steps = over(Schema::Int, &Constraint::MultipleOf(OperandIx::new(1)));
    assert!(below(&bounded, &steps).is_some());
    let at = |halves| Halves::index(halves, true);
    let float = |constraint| over(Schema::Float, &constraint);
    let point = [float(Constraint::Ge(at(-9))), float(Constraint::Le(at(-9)))];
    let point = Schema::Intersection([point.to_vec(), vec![beside]].concat().into());
    let below = |step| {
        let steps = float(Constraint::MultipleOf(at(step)));
        point.subtype_relation_under(&steps, &Halves, &[])
    };
    assert_eq!(below(3), Relation::Holds);
    assert_ne!(below(4), Relation::Holds);
}

/// Bounds alone are left to the sets, which hold a bound whole, and the numbers are read
/// where a step stands on either side: refuted by the rules, a range is asked beside every
/// branch of a union it meets. The question answers both either way.
#[test]
fn the_rules_read_the_numbers_of_a_pair_where_it_holds_a_step() {
    let at = |whole: i64| Halves::index(whole * 2, false);
    let of = |constraints: &[Constraint]| Schema::refine(Schema::Int, constraints.to_vec());
    let (low, high) = (Constraint::Ge(at(0)), Constraint::Ge(at(1)));
    let step = Constraint::MultipleOf(at(1));
    let by_the_rules = |sub: &Schema, sup: &Schema| {
        sub.subtype_relation(sup, &Halves, &[], &Budget::new(DECISION_BUDGET))
    };
    for (narrow, wide, read) in [
        (vec![low.clone()], vec![high.clone()], Relation::Unknown),
        (
            vec![low.clone(), step.clone()],
            vec![high.clone()],
            Relation::Fails,
        ),
        (vec![low], vec![high, step], Relation::Fails),
    ] {
        let (sub, sup) = (of(&narrow), of(&wide));
        assert_eq!(by_the_rules(&sub, &sup), read, "{sub:?} {sup:?}");
        assert_eq!(
            sub.subtype_relation_under(&sup, &Halves, &[]),
            Relation::Fails
        );
    }
}

/// The one refinement of some members of a meet is wider than the meet, so a number of it
/// outside a set refutes nothing: 0 is a multiple of 60 from -1 up, and the meet with the
/// integers over 0 leaves it out.
#[test]
fn the_refinements_of_one_base_prove_a_meet_and_refute_none() {
    let at = |whole: i64| Halves::index(whole * 2, false);
    let over = |constraint: Constraint| Schema::refine(Schema::Int, vec![constraint]);
    let some = [Constraint::MultipleOf(at(60)), Constraint::Ge(at(-1))].map(over);
    let rest = over(Constraint::Le(at(0))).complement();
    let members: Members = [some.to_vec(), vec![rest]].concat().into();
    let budget = Budget::new(DECISION_BUDGET);
    let ask = |wide: Constraint| {
        let mut cx = Cx::new(&Halves, &[], &budget);
        a_meet_rewritten_below(&members, &over(wide), &mut cx)
    };
    assert_eq!(ask(Constraint::Ge(at(0))), Relation::Holds);
    assert_ne!(ask(Constraint::Ge(at(1))), Relation::Fails);
}

/// A supertype union holding a complement is read as one union holds its
/// members, a union nested in it read as its members. The fuzzer's universal
/// union -- `None`, a complement of the top a union deep, `int` two unions deep,
/// `¬bool` under a refinement with no constraint, a record -- holds every value,
/// and the top and a refinement of a union of the top are below it; without
/// `int` it holds no `bool`, and the top is not placed below it. The oracle
/// kinds every constant as `None`, as the fuzzer's world did. The respelling
/// reads a complement and the dict kind's top a union deep, asked alone.
#[test]
fn a_union_holding_a_complement_is_read_through_its_nested_members() {
    struct Nones;
    impl crate::descr::lower::Constants for Nones {}
    impl LeafRelations for Nones {
        fn leaf_subtype(&self, _sub: &Schema, _sup: &Schema) -> Option<bool> {
            None
        }
        fn literal_kind(&self, _constant: ConstIx) -> Option<Kind> {
            Some(Kind::NoneType)
        }
    }
    let literal = |index| Schema::Literal(ConstIx::new(index));
    let raw = |members: Vec<Schema>| Schema::Union(members.into());
    let not_bool = Schema::Refine {
        base: Arc::new(Schema::Bool.complement()),
        constraints: Vec::new().into(),
    };
    let universal = |with_int: bool| {
        let mut numbers = vec![literal(0), Schema::Nothing];
        if with_int {
            numbers.push(Schema::Int);
        }
        raw(vec![
            Schema::NoneType,
            raw(vec![
                Schema::Complement(Arc::new(raw(vec![literal(2), Schema::ANYTHING]))),
                raw(vec![
                    Schema::list(SeqShape::homogeneous(Schema::Bytes)),
                    raw(numbers),
                    Schema::Bytes,
                ]),
                not_bool.clone(),
            ]),
            closed(vec![field("a", Schema::Bool, true)]),
        ])
    };
    let refined = Schema::Refine {
        base: Arc::new(raw(vec![
            raw(vec![Schema::ANYTHING, literal(0)]),
            Schema::Int,
        ])),
        constraints: vec![Constraint::MaxLen(0)].into(),
    };
    for subject in [Schema::ANYTHING, refined] {
        assert_eq!(
            subject.subtype_relation_under(&universal(true), &Nones, &[]),
            Relation::Holds,
            "{subject:?}"
        );
    }
    assert_ne!(
        Schema::ANYTHING.subtype_relation_under(&universal(false), &Nones, &[]),
        Relation::Holds
    );
    // Asked of the respelling itself, so a reading that answers before it, the
    // complements read against each other, stands in for neither answer: the
    // complement and the dict kind's top a union deep are each found there.
    let budget = Budget::new(DECISION_BUDGET);
    let cx = Cx::new(&Nones, &[], &budget);
    assert_eq!(
        Schema::ANYTHING.decided_as_respelled(&universal(true), &cx),
        Relation::Holds
    );
    let dicts = Schema::mapping(MapClause {
        key: Schema::ANYTHING,
        value: Schema::ANYTHING,
    });
    let not_a_record = |name: &str| closed(vec![field(name, Schema::Int, true)]).complement();
    let neither_record = Schema::Intersection(vec![not_a_record("a"), not_a_record("b")].into());
    let the_top_nested = raw(vec![
        neither_record,
        raw(vec![
            Schema::list(SeqShape::homogeneous(Schema::Int)),
            dicts,
        ]),
    ]);
    assert_eq!(
        Schema::ANYTHING.decided_as_respelled(&the_top_nested, &cx),
        Relation::Holds
    );
    let the_complement_nested = raw(vec![Schema::Int, raw(vec![Schema::Str, not_a_record("a")])]);
    assert_eq!(
        Schema::ANYTHING.decided_as_respelled(&the_complement_nested, &cx),
        Relation::Fails
    );
}

// THEORY: semantic-subtyping
/// A pair every decider declines as written is asked in the spellings the
/// algebra gives it, and each pair here is one the rules alone decline.
///
/// The difference holding a whole kind: a meet holding every tuple beside a
/// fixpoint of dicts is outside `str` at `()`. Against a complement, the
/// meet of the two and the pair from its other side, either of which decides
/// both pairs below: the universe is outside the complement of a list of JSON
/// values at the empty list, and the tuples are outside the complement of the
/// tuples and the JSON values at any tuple.
#[test]
fn a_pair_declined_as_written_is_asked_in_its_other_spellings() {
    let dicts = Schema::Ref(DefIx::new(0));
    let json = Schema::Ref(DefIx::new(1));
    let defs = [
        Schema::mapping(MapClause {
            key: Schema::Str,
            value: dicts.clone(),
        }),
        Schema::union([
            Schema::NoneType,
            Schema::Bool,
            Schema::Int,
            Schema::Float,
            Schema::Str,
            Schema::list(SeqShape::homogeneous(json.clone())),
            Schema::mapping(MapClause {
                key: Schema::Str,
                value: json.clone(),
            }),
        ]),
    ];
    let rules = |sub: &Schema, sup: &Schema| {
        sub.subtype_relation(sup, &NoLeafRelations, &defs, &Budget::new(DECISION_BUDGET))
    };
    let both =
        |sub: &Schema, sup: &Schema| sub.subtype_relation_under(sup, &NoLeafRelations, &defs);
    let not = |schema: Schema| Schema::Complement(Arc::new(schema));

    let tuples = Schema::tuple(SeqShape::homogeneous(Schema::ANYTHING));
    let only_tuples = Schema::Intersection(
        vec![
            Schema::Union(vec![tuples, dicts.clone()].into()),
            not(dicts.clone()),
        ]
        .into(),
    );
    assert_eq!(rules(&only_tuples, &Schema::Str), Relation::Unknown);
    assert_eq!(both(&only_tuples, &Schema::Str), Relation::Fails);

    // Against a complement, the meet of the universe with the arrays is
    // inhabited, which the rules read as the refutation it is.
    let not_an_array = not(Schema::list(SeqShape::homogeneous(json.clone())));
    assert_eq!(rules(&Schema::ANYTHING, &not_an_array), Relation::Fails);

    let neither = not(Schema::Union(vec![only_tuples.clone(), json].into()));
    assert_eq!(rules(&only_tuples, &neither), Relation::Unknown);
    assert_eq!(both(&only_tuples, &neither), Relation::Fails);
}

/// A union holding a complement is asked as the meet the difference is.
///
/// `a ⊆ b ∨ ¬c` is `(a ∧ c) ∧ ¬b = ∅`, which is `a ∧ c ⊆ b`, both ways. The
/// universe below the complement of the dicts beside a meet of records is the
/// dicts below that meet, which the rules refute where the pair as written
/// declines: the union `dict | ~dict | x` construction folds to the universe
/// is that pair.
#[test]
fn a_union_holding_a_complement_is_asked_as_its_difference() {
    let both = |sub: &Schema, sup: &Schema| sub.subtype_relation_under(sup, &NoLeafRelations, &[]);
    let not = |schema: Schema| Schema::Complement(Arc::new(schema));
    let dicts = Schema::mapping(MapClause {
        key: Schema::ANYTHING,
        value: Schema::ANYTHING,
    });
    let with_b = open(vec![field("b", Schema::Int, true)]);
    let a_not_int = Schema::KeyedMap {
        fields: vec![field("a", not(Schema::Int), false)].into(),
        defaults: vec![MapClause {
            key: Schema::ANYTHING,
            value: Schema::ANYTHING,
        }]
        .into(),
    };
    let a_int = closed(vec![field("a", Schema::Int, true)]);
    let neither = Schema::Union(vec![not(a_not_int), not(a_int)].into());
    let meet = Schema::Intersection(vec![with_b.clone(), neither.clone()].into());
    let beside = Schema::Union(vec![not(dicts.clone()), meet].into());
    assert_eq!(both(&Schema::ANYTHING, &beside), Relation::Fails);
    // And proved where the dicts are below the rest: the two records the
    // complements name share no value, so their meet's complement is the
    // universe, and every value is outside the dicts or a dict.
    let every_dict = Schema::Intersection(vec![dicts.clone(), neither].into());
    let whole = Schema::Union(vec![not(dicts.clone()), every_dict].into());
    assert_eq!(both(&Schema::ANYTHING, &whole), Relation::Holds);

    let with_c = open(vec![field("c", Schema::Str, true)]);
    let with_both = open(vec![
        field("b", Schema::Int, true),
        field("c", Schema::Str, true),
    ]);
    let split = Schema::Union(vec![not(with_c), with_both].into());
    assert_eq!(both(&with_b, &split), Relation::Holds);

    // And read as the difference where the rules decline the meet below the
    // rest: a meet holding a constant or an empty meet is below the constant
    // beside a complement, the union's complement dropping that branch.
    let constant = |at: usize| Schema::Literal(ConstIx::new(at));
    let one = |of: Schema| {
        Schema::tuple(SeqShape {
            prefix: vec![of].into(),
            tail: None,
        })
    };
    let read_empty = Schema::Intersection(vec![one(Schema::Int), one(Schema::Str)].into());
    let a_constant_or_none = Schema::Intersection(
        vec![
            Schema::list(SeqShape::homogeneous(Schema::NoneType)),
            Schema::Union(vec![constant(2), read_empty].into()),
        ]
        .into(),
    );
    let beside_a_complement = Schema::Union(vec![constant(2), not(constant(1))].into());
    assert_eq!(
        both(&a_constant_or_none, &beside_a_complement),
        Relation::Holds
    );
    assert_eq!(both(&constant(3), &beside_a_complement), Relation::Unknown);

    // A member holding a whole kind and nothing else is the complement of the
    // kind's complement, and is asked as one: `anything <= ¬R ∪ dict` is
    // `¬dict <= ¬R`, which holds where `R` is a record, and so for a list.
    // The meet of two complements of a kind's shapes holds every value but that
    // kind's, which the kind walk does not read whole beside the kind's top.
    let everything_but = |a: Schema, b: Schema, top: Schema| {
        let rest = Schema::Intersection(vec![not(a), not(b)].into());
        both(&Schema::ANYTHING, &Schema::Union(vec![rest, top].into()))
    };
    let a_int = closed(vec![field("a", Schema::Int, true)]);
    let b_str = closed(vec![field("b", Schema::Str, true)]);
    assert_eq!(
        everything_but(a_int.clone(), b_str.clone(), dicts.clone()),
        Relation::Holds
    );
    // Asked of the respelling itself, so the complements read against each
    // other first, which spell `¬a ∧ ¬b` as `¬(a ∪ b)`, stand in for neither
    // answer: the dict kind's top is the one member asked as a complement.
    let budget = Budget::new(DECISION_BUDGET);
    let cx = Cx::new(&NoLeafRelations, &[], &budget);
    let neither_record = Schema::Intersection(vec![not(a_int), not(b_str)].into());
    let beside_the_top = Schema::Union(vec![neither_record, dicts].into());
    assert_eq!(
        Schema::ANYTHING.decided_as_respelled(&beside_the_top, &cx),
        Relation::Holds
    );
    let list = |of: Schema| Schema::list(SeqShape::homogeneous(of));
    let lists = everything_but(list(Schema::Int), list(Schema::Str), list(Schema::ANYTHING));
    assert_eq!(lists, Relation::Holds);
    let set = Schema::set;
    let sets = everything_but(set(Schema::Int), set(Schema::Str), set(Schema::ANYTHING));
    assert_eq!(sets, Relation::Holds);

    // Excluded middle on a predicate is no law: the union of one with its
    // complement is not the top, so the pair is not read as the predicate
    // below itself.
    let called = Schema::Refine {
        base: Arc::new(Schema::Int),
        constraints: vec![Constraint::Predicate(PredIx::new(0))].into(),
    };
    let either = Schema::Union(vec![called.clone(), not(called)].into());
    assert_ne!(both(&Schema::ANYTHING, &either), Relation::Holds);
    // Nor is the difference read empty by a predicate's complement beside it.
    let nones = Schema::list(SeqShape::homogeneous(Schema::NoneType));
    let called = Schema::Refine {
        base: Arc::new(nones.clone()),
        constraints: vec![Constraint::Predicate(PredIx::new(0))].into(),
    };
    let read_empty = Schema::Intersection(vec![one(Schema::Int), one(Schema::Str)].into());
    let a_call_or_none = Schema::Intersection(
        vec![
            nones,
            Schema::Union(vec![called.clone(), read_empty].into()),
        ]
        .into(),
    );
    let the_call_beside = Schema::Union(vec![called, not(constant(1))].into());
    // A list is no constant, whatever the call answers: the goal is a leaf of its
    // own, and the sets read it.
    assert_eq!(both(&a_call_or_none, &the_call_beside), Relation::Holds);
}

/// No value is longer than [`LONGEST`], `sys.maxsize`: the data model has
/// `len()` raise past it. So a bound at it leaves no length out, and nothing is
/// refuted below it for holding a longer value. Nor below the bound one short
/// of it: a container of the longest length is one no interpreter builds, and a
/// witness is given a length at most [`REACHED`], which every container
/// reaches. A list, a set of integers and a word longer than three are each
/// declined below `LONGEST - 1` and below `REACHED`, and refuted below
/// `REACHED - 1` by a value of the reached length. A subject bounded past
/// `LONGEST` is read as reaching it and no further.
#[test]
fn no_value_is_longer_than_the_longest_length() {
    let relation =
        |sub: &Schema, sup: &Schema| sub.subtype_relation_under(sup, &NoLeafRelations, &[]);
    let bounded = |base: Schema, constraints: Vec<Constraint>| Schema::Refine {
        base: Arc::new(base),
        constraints: constraints.into(),
    };
    let ints = Schema::list(SeqShape::homogeneous(Schema::Int));
    let set_of_ints = Schema::set(Schema::Int);
    let long_words = bounded(Schema::Str, vec![Constraint::MinLen(3)]);
    for (subject, base) in [
        (ints.clone(), ints.clone()),
        (set_of_ints.clone(), set_of_ints.clone()),
        (long_words.clone(), Schema::Str),
    ] {
        let at_most = |most| bounded(base.clone(), vec![Constraint::MaxLen(most)]);
        assert_ne!(
            relation(&subject, &at_most(LONGEST)),
            Relation::Fails,
            "{subject:?} holds no value longer than the longest"
        );
        for unbuilt in [LONGEST - 1, REACHED] {
            assert_ne!(
                relation(&subject, &at_most(unbuilt)),
                Relation::Fails,
                "{subject:?} is refuted by a value no interpreter builds"
            );
        }
        assert_eq!(
            relation(&subject, &at_most(REACHED - 1)),
            Relation::Fails,
            "{subject:?} holds a value of the reached length"
        );
    }
    let unbounded_past = bounded(Schema::Str, vec![Constraint::MaxLen(usize::MAX)]);
    assert_ne!(
        relation(
            &unbounded_past,
            &bounded(Schema::Str, vec![Constraint::MaxLen(LONGEST)])
        ),
        Relation::Fails
    );
}

// THEORY: a-refinement-narrows-its-base
/// A sized base written bare is its refinement under no bound, and is read as
/// one: refuted below a bound leaving one of its lengths out. A set holds a set
/// of each length up to the values its element holds apart, and a subject
/// holding the empty container of its kind is refuted below a supertype
/// refusing it, through a refinement whose bounds admit zero.
#[test]
fn a_sized_base_written_bare_reads_as_its_refinement() {
    let relation =
        |sub: &Schema, sup: &Schema| sub.subtype_relation_under(sup, &NoLeafRelations, &[]);
    let bounded = |base: Schema, constraints: Vec<Constraint>| Schema::Refine {
        base: Arc::new(base),
        constraints: constraints.into(),
    };
    let names = Schema::mapping(MapClause {
        key: Schema::Str,
        value: Schema::Int,
    });
    let any_map = Schema::mapping(MapClause {
        key: Schema::ANYTHING,
        value: Schema::ANYTHING,
    });
    let any_set = Schema::set(Schema::ANYTHING);
    for (subject, supertype) in [
        (
            Schema::Str,
            bounded(Schema::Str, vec![Constraint::MaxLen(1000)]),
        ),
        (
            names.clone(),
            bounded(any_map.clone(), vec![Constraint::MaxLen(2)]),
        ),
        (
            bounded(Schema::set(Schema::Int), vec![Constraint::MinLen(0)]),
            bounded(any_set.clone(), vec![Constraint::MaxLen(2)]),
        ),
        (
            bounded(Schema::set(Schema::Int), vec![Constraint::MaxLen(10)]),
            bounded(any_set.clone(), vec![Constraint::MinLen(1)]),
        ),
        (
            bounded(any_map, vec![Constraint::MaxLen(0)]),
            Schema::record(
                vec![Field {
                    name: "a".into(),
                    schema: Schema::Int,
                    required: true,
                }],
                Openness::Closed,
            ),
        ),
    ] {
        assert_eq!(
            relation(&subject, &supertype),
            Relation::Fails,
            "{subject:?} <= {supertype:?}"
        );
    }
    // A set of an element holding two values apart has no set of three.
    assert_eq!(
        relation(
            &bounded(Schema::set(Schema::Bool), vec![Constraint::MinLen(0)]),
            &bounded(any_set, vec![Constraint::MaxLen(2)])
        ),
        Relation::Holds
    );
}

// THEORY: a-refinement-narrows-its-base
/// A refinement holding a value of every length its bounds admit is refuted
/// below a bound leaving one of those lengths out, at any size: a word, a
/// sequence with a repeated element and a mapping keyed by every name hold a
/// value of each length from their least. A constraint other than a length --
/// a pattern -- may leave such a value out, and an empty interval holds none,
/// so neither is read.
#[test]
fn a_length_the_supertype_leaves_out_refutes_at_any_size() {
    let relation =
        |sub: &Schema, sup: &Schema| sub.subtype_relation_under(sup, &NoLeafRelations, &[]);
    let bounded = |base: Schema, constraints: Vec<Constraint>| Schema::Refine {
        base: Arc::new(base),
        constraints: constraints.into(),
    };
    let names = Schema::mapping(MapClause {
        key: Schema::Str,
        value: Schema::Int,
    });
    let ints = Schema::list(SeqShape::homogeneous(Schema::Int));
    for (base, short, long) in [
        (Schema::Str, 64, 256),
        (Schema::Bytes, 64, 32_768),
        (ints, 64, 5_000),
        (names, 1, 2),
    ] {
        let at_most = |most| bounded(base.clone(), vec![Constraint::MaxLen(most)]);
        let at_least = |least| bounded(base.clone(), vec![Constraint::MinLen(least)]);
        assert_eq!(
            relation(&at_most(long), &at_most(short)),
            Relation::Fails,
            "{base:?}"
        );
        assert_eq!(
            relation(&at_least(short), &at_least(long)),
            Relation::Fails,
            "{base:?}"
        );
        assert_eq!(
            relation(&at_least(long), &at_least(short)),
            Relation::Holds,
            "{base:?}"
        );
        // A subject of one length the supertype's bound leaves out.
        let exactly = bounded(
            base.clone(),
            vec![Constraint::MinLen(long), Constraint::MaxLen(long)],
        );
        assert_eq!(
            relation(&exactly, &at_most(short)),
            Relation::Fails,
            "{base:?}"
        );
    }
    // A mapping holds a value of every length only where its one clause is
    // keyed by every value of a kind with no end of them, its value holds one,
    // and no field stands beside it: `dict[bool, int]` holds two keys at most
    // and a mapping of `str` to nothing only `{}`, so neither is refuted by a
    // length it cannot reach, and a record requiring `a` holds one key at
    // least, so it holds no value of none.
    let at_most = |base: &Schema, most| bounded(base.clone(), vec![Constraint::MaxLen(most)]);
    let few_keys = Schema::mapping(MapClause {
        key: Schema::Bool,
        value: Schema::Int,
    });
    let to_nothing = Schema::KeyedMap {
        fields: Vec::new().into(),
        defaults: vec![MapClause {
            key: Schema::Str,
            value: Schema::Nothing,
        }]
        .into(),
    };
    let requiring_a = Schema::KeyedMap {
        fields: vec![field("a", Schema::Int, true)].into(),
        defaults: vec![MapClause {
            key: Schema::Str,
            value: Schema::Int,
        }]
        .into(),
    };
    assert_ne!(
        relation(&at_most(&few_keys, 5), &at_most(&few_keys, 2)),
        Relation::Fails
    );
    assert_ne!(
        relation(&at_most(&to_nothing, 5), &at_most(&to_nothing, 0)),
        Relation::Fails
    );
    assert_ne!(
        relation(&at_most(&requiring_a, 0), &Schema::Nothing),
        Relation::Fails
    );
    // Nor is it refuted below the mappings of a key at least, where a
    // predicate beside the bound leaves the rules no proof: it has no `{}`.
    let one_key_at_least = bounded(
        Schema::mapping(MapClause {
            key: Schema::Str,
            value: Schema::Int,
        }),
        vec![Constraint::MinLen(1), Constraint::Predicate(PredIx::new(0))],
    );
    assert_ne!(relation(&requiring_a, &one_key_at_least), Relation::Fails);
    let short_words = bounded(
        Schema::Str,
        vec![Constraint::Regex("a{0,3}".into()), Constraint::MaxLen(300)],
    );
    let at_most_64 = bounded(Schema::Str, vec![Constraint::MaxLen(64)]);
    assert_ne!(relation(&short_words, &at_most_64), Relation::Fails);
    let none = bounded(
        Schema::Str,
        vec![Constraint::MinLen(300), Constraint::MaxLen(200)],
    );
    assert_ne!(relation(&none, &at_most_64), Relation::Fails);
}

/// A container's own lengths bound a refinement of it: a set of an element
/// with no value is the empty set alone, a mapping holds no more keys than its
/// fields and what each clause with a value can take, and a closed record no
/// more than its fields. A bound past those lengths empties the refinement,
/// and one they reach does not.
#[test]
fn a_container_holds_no_more_items_than_its_shape_can_name() {
    let at_least = |base: Schema, least: usize| {
        Schema::Refine {
            base: Arc::new(base),
            constraints: vec![Constraint::MinLen(least)].into(),
        }
        .verdict()
    };
    let none = Schema::Intersection(vec![Schema::Int, Schema::Str].into());
    let mapping = |key: Schema, value: Schema| Schema::mapping(MapClause { key, value });
    assert_eq!(at_least(Schema::set(none.clone()), 1), Verdict::Empty);
    assert_eq!(at_least(mapping(Schema::Str, none), 1), Verdict::Empty);
    assert_eq!(
        at_least(mapping(Schema::Bool, Schema::Int), 3),
        Verdict::Empty
    );
    assert_eq!(
        at_least(mapping(Schema::NoneType, Schema::Int), 2),
        Verdict::Empty
    );
    let closed = Schema::record(vec![field("a", Schema::Int, false)], Openness::Closed);
    assert_eq!(at_least(closed.clone(), 2), Verdict::Empty);
    assert_ne!(at_least(closed, 1), Verdict::Empty);
    assert_ne!(
        at_least(mapping(Schema::Bool, Schema::Int), 2),
        Verdict::Empty
    );
    assert_ne!(
        at_least(mapping(Schema::Str, Schema::Int), 9),
        Verdict::Empty
    );
    assert_ne!(at_least(Schema::set(Schema::Int), 9), Verdict::Empty);
}

/// Two records requiring one key share no value where the key's schemas share
/// none, so two unions of records told apart by that key are disjoint a record
/// pair at a time: thirty-two records a side meet in nothing, read without
/// distributing the meet into a thousand record meets. A key one side does not
/// require, or schemas that share a value, prove nothing.
#[test]
fn records_told_apart_by_a_required_key_share_no_value() {
    let record = |key: Schema, other: &str, required: bool| {
        Schema::record(
            vec![
                Field {
                    name: "k".into(),
                    schema: key,
                    required,
                },
                Field {
                    name: other.into(),
                    schema: Schema::Int,
                    required: true,
                },
            ],
            Openness::Closed,
        )
    };
    let side = |key: Schema, prefix: &str| {
        Schema::Union(
            (0..32)
                .map(|at| record(key.clone(), &format!("{prefix}{at}"), true))
                .collect::<Vec<_>>()
                .into(),
        )
    };
    let (ints, strs) = (side(Schema::Int, "a"), side(Schema::Str, "b"));
    assert!(ints.disjoint(&strs));
    assert_eq!(
        Schema::Intersection(vec![ints.clone(), strs].into()).verdict(),
        Verdict::Empty
    );
    assert!(
        !ints.disjoint(&side(Schema::Int, "b")),
        "the keys share a value"
    );
    assert!(
        !record(Schema::Int, "a", true).disjoint(&record(Schema::Str, "a", false)),
        "the other record does not require the key"
    );
}

/// Two unions of records each pinning a required key to a constant are read
/// at that key: the oracle pairs the constants sharing a value, those pairs
/// are read whole, and every other pair is apart by its tag. Fifty records a
/// side told apart meet in nothing with no pairwise question asked; a shared
/// constant is read through the rest of its two records, apart where another
/// required key is and sharing a value where none is; and an oracle that
/// declines to pair leaves the pairwise reading, which answers alike. The
/// tag is the second key each record requires, `a` sorting first.
#[test]
fn two_tagged_unions_are_read_at_their_tag() {
    struct Tags(core::cell::Cell<usize>, bool);
    impl Constants for Tags {}
    impl LeafRelations for Tags {
        fn leaf_subtype(&self, _: &Schema, _: &Schema) -> Option<bool> {
            None
        }
        fn literals_disjoint(&self, left: ConstIx, right: ConstIx) -> Option<bool> {
            self.0.set(self.0.get() + 1);
            Some(left != right)
        }
        fn literals_paired(
            &self,
            left: &[ConstIx],
            right: &[ConstIx],
        ) -> Option<Vec<(usize, usize)>> {
            self.1.then(|| {
                left.iter()
                    .enumerate()
                    .flat_map(|(at, mine)| {
                        right
                            .iter()
                            .enumerate()
                            .filter(move |(_, theirs)| *theirs == mine)
                            .map(move |(other, _)| (at, other))
                    })
                    .collect()
            })
        }
    }
    let record = |tag: usize, other: &str, value: Schema| {
        Schema::record(
            vec![
                field(
                    "k",
                    Schema::Union(vec![Schema::Literal(ConstIx::new(tag))].into()),
                    true,
                ),
                field(other, value, true),
            ],
            Openness::Closed,
        )
    };
    let side = |tags: std::ops::Range<usize>, value: Schema| {
        Schema::Union(
            tags.map(|tag| record(tag, "a", value.clone()))
                .collect::<Vec<_>>()
                .into(),
        )
    };
    let asked = |pairs: bool, left: &Schema, right: &Schema| {
        let oracle = Tags(core::cell::Cell::new(0), pairs);
        (left.disjoint_with(right, &oracle), oracle.0.get())
    };
    let (low, high) = (side(0..50, Schema::Int), side(50..100, Schema::Int));
    assert_eq!(
        asked(true, &low, &high),
        (true, 0),
        "apart, by the tags alone"
    );
    let (answer, pairwise) = asked(false, &low, &high);
    assert!(
        answer && pairwise >= 2500,
        "the pairwise reading, {pairwise} asks"
    );
    let shared_apart = side(49..99, Schema::Str);
    assert!(
        asked(true, &low, &shared_apart).0,
        "tag 49 shared, `a` apart"
    );
    assert!(asked(false, &low, &shared_apart).0);
    let shared = side(49..99, Schema::Int);
    assert!(
        !asked(true, &low, &shared).0,
        "tag 49 shared, and its records meet"
    );
    assert!(!asked(false, &low, &shared).0);
    // Below the complement, a member is read only where a pair names it.
    let below = |left: &Schema, right: &Schema| {
        let oracle = Tags(core::cell::Cell::new(0), true);
        let budget = Budget::new(DECISION_BUDGET);
        let answer = left.subtype_relation(&right.clone().complement(), &oracle, &[], &budget);
        (answer, oracle.0.get())
    };
    assert_eq!(below(&low, &high), (Relation::Holds, 0));
    // The pairs are read under one key on both sides, never under whichever
    // key a record pins first: `b` pins a constant on one side alone.
    let pinning = |key: &str, tag: usize| field(key, Schema::Literal(ConstIx::new(tag)), true);
    let wider = Schema::record(
        vec![
            field("a", Schema::Int, true),
            pinning("b", 7),
            pinning("k", 0),
        ],
        Openness::Closed,
    );
    let oracle = Tags(core::cell::Cell::new(0), true);
    assert_eq!(
        tag_pairs(&[record(0, "a", Schema::Int)], &[wider], &oracle),
        Some(vec![(0, 0)])
    );
    let (answer, pairwise) = below(&low, &shared);
    assert_ne!(answer, Relation::Holds, "tag 49's records meet");
    assert!(pairwise <= 100, "one member read whole, {pairwise} asks");
}

/// A union refuses a length each branch leaves out, so the length rule reads
/// one at any size: a refinement branch admits no length outside its bounds,
/// whatever its base, and a branch of another kind admits none. The length
/// asked is the least the subject holds that no branch admits, so a gap
/// between two branches refutes and bounds covering every length do not. A
/// complement holding none of the subject's kind is such a branch too, and no
/// rule drops it before the length is read. A branch of the subject's kind
/// with no bound leaves the union unread, a meet as much as a shape -- the
/// lists past a length, spelled with a complement -- and a short interval read
/// after a longer one covers no length the longer did not: neither union,
/// each holding every list the subject does, is refuted.
#[test]
fn a_length_every_branch_leaves_out_refutes_a_union_at_any_size() {
    let relation =
        |sub: &Schema, sup: &Schema| sub.subtype_relation_under(sup, &NoLeafRelations, &[]);
    let ints = Schema::list(SeqShape::homogeneous(Schema::Int));
    let bounded = |constraints: Vec<Constraint>| Schema::Refine {
        base: Arc::new(ints.clone()),
        constraints: constraints.into(),
    };
    let union = |branches: Vec<Schema>| Schema::Union(branches.into());
    let nonempty = bounded(vec![Constraint::MinLen(1)]);
    for most in [1_000, 5_000, 1 << 20] {
        assert_eq!(
            relation(
                &nonempty,
                &union(vec![
                    bounded(vec![Constraint::MaxLen(1)]),
                    bounded(vec![Constraint::MaxLen(most)]),
                ])
            ),
            Relation::Fails,
            "{most}"
        );
    }
    let gap = union(vec![
        bounded(vec![Constraint::MaxLen(2)]),
        bounded(vec![Constraint::MinLen(4_000)]),
    ]);
    assert_eq!(relation(&nonempty, &gap), Relation::Fails);
    let covered = union(vec![
        bounded(vec![Constraint::MaxLen(3_000)]),
        bounded(vec![Constraint::MinLen(3_001)]),
    ]);
    assert_ne!(relation(&nonempty, &covered), Relation::Fails);
    let other_kind = union(vec![Schema::Int, bounded(vec![Constraint::MaxLen(5_000)])]);
    assert_eq!(relation(&nonempty, &other_kind), Relation::Fails);
    // The length rule's own answers, read apart from the relation, whose set
    // reading refutes these pairs a step later at a cost that grows with them.
    let by_length = |sub: &Schema, sup: &Schema| {
        let budget = Budget::new(DECISION_BUDGET);
        sub.read_by_length(sup, &mut Cx::new(&NoLeafRelations, &[], &budget))
    };
    assert_eq!(by_length(&nonempty, &gap), Relation::Fails);
    assert_eq!(by_length(&nonempty, &other_kind), Relation::Fails);
    let words = |constraints: Vec<Constraint>| Schema::Refine {
        base: Arc::new(Schema::Str),
        constraints: constraints.into(),
    };
    let beside_a_complement = union(vec![
        Schema::Complement(Arc::new(Schema::union([Schema::Str, Schema::Int]))),
        words(vec![Constraint::MaxLen(5_000)]),
    ]);
    assert_eq!(
        relation(&words(vec![Constraint::MinLen(1)]), &beside_a_complement),
        Relation::Fails
    );
    let unbounded = union(vec![
        Schema::list(SeqShape::homogeneous(Schema::ANYTHING)),
        bounded(vec![Constraint::MaxLen(5_000)]),
    ]);
    assert_ne!(relation(&nonempty, &unbounded), Relation::Fails);
    let longer = Schema::Intersection(
        vec![
            ints.clone(),
            Schema::Complement(Arc::new(bounded(vec![Constraint::MaxLen(5_000)]))),
        ]
        .into(),
    );
    let past_and_within = union(vec![longer, bounded(vec![Constraint::MaxLen(5_000)])]);
    assert_ne!(relation(&nonempty, &past_and_within), Relation::Fails);
    let ten = bounded(vec![Constraint::MinLen(1), Constraint::MaxLen(10)]);
    let overlapping = union(vec![
        bounded(vec![Constraint::MaxLen(6)]),
        bounded(vec![Constraint::MinLen(4), Constraint::MaxLen(10)]),
        bounded(vec![Constraint::MinLen(5), Constraint::MaxLen(5)]),
    ]);
    assert_ne!(relation(&ten, &overlapping), Relation::Fails);
}

// THEORY: the-decision-is-fuel
/// A root question is asked again under [`RESPELLING_AGAIN`] only where its
/// first asking ended undecided at a bound with steps of its own left: one
/// decided, one no bound stopped, and one that spent every step of its own are
/// asked once. A question asked inside the second asking is asked once, under
/// its allowance, and the first allowance is the thread's again after.
#[test]
fn a_question_declined_at_a_bound_is_asked_again_with_more() {
    let asked = |first: Relation, bound: bool, spends_all: bool| {
        let allowances = core::cell::RefCell::new(Vec::new());
        let ask = |budget: &Budget| {
            allowances.borrow_mut().push(respelling());
            if respelling() == RESPELLING_AGAIN {
                return Relation::Holds;
            }
            if bound {
                a_bound_is_met();
            }
            if spends_all {
                budget.steps.set(0);
            }
            first
        };
        let met = bounds_met();
        let budget = Budget::new(DECISION_BUDGET);
        let mut answer = ask(&budget);
        if answer == Relation::Unknown && asks_again(met, &budget) {
            answer = asked_again(ask);
        }
        (answer, allowances.into_inner())
    };
    assert_eq!(
        asked(Relation::Unknown, true, false),
        (Relation::Holds, vec![RESPELLING, RESPELLING_AGAIN])
    );
    assert_eq!(
        asked(Relation::Fails, true, false),
        (Relation::Fails, vec![RESPELLING])
    );
    assert_eq!(
        asked(Relation::Unknown, false, false),
        (Relation::Unknown, vec![RESPELLING])
    );
    assert_eq!(
        asked(Relation::Unknown, true, true),
        (Relation::Unknown, vec![RESPELLING])
    );
    assert_eq!(respelling(), RESPELLING, "the first allowance is back");
    let nested = asked_again(|_| {
        let met = bounds_met();
        a_bound_is_met();
        asks_again(met, &Budget::new(DECISION_BUDGET))
    });
    assert!(!nested, "a question inside a second asking is asked once");
    assert_eq!(respelling(), RESPELLING);
}

// THEORY: the-decision-is-fuel
/// A reading beside the rules is asked where they decline, once, and before the
/// readings past them; a pair they decide asks it nothing.
///
/// `str` is below a union of two lengths that between them hold every text, which the
/// rules decline, as a text is below neither length alone, and the lengths read as
/// sets prove. The reading handed in answers `Fails` against that proof, so its
/// answer standing shows it was asked first: an answer is read off the first reading
/// that gives one, and `Unknown` handed in is an answer, which ends the asking.
#[test]
fn a_reading_beside_the_rules_is_asked_only_where_they_decline() {
    let lengths = Schema::union([
        Schema::refine(Schema::Str, vec![Constraint::MinLen(3)]),
        Schema::refine(Schema::Str, vec![Constraint::MaxLen(5)]),
    ]);
    let budget = Budget::new(DECISION_BUDGET);
    let rules = Schema::Str.is_subtype_rec(&lengths, &mut Cx::new(&NoLeafRelations, &[], &budget));
    assert_eq!(rules, Relation::Unknown, "the rules decline the pair");
    let asked = core::cell::Cell::new(0);
    let beside = |answer| {
        let asked = &asked;
        move || {
            asked.set(asked.get() + 1);
            answer
        }
    };
    let relation = |sub: &Schema, sup: &Schema, answer: Option<Relation>| {
        sub.subtype_relation_beside(sup, &NoLeafRelations, &[], beside(answer))
    };
    assert_eq!(relation(&Schema::Str, &lengths, None), Relation::Holds);
    assert_eq!(
        asked.replace(0),
        1,
        "a pair the rules decline asks the reading once"
    );
    for answer in [Relation::Fails, Relation::Unknown] {
        assert_eq!(relation(&Schema::Str, &lengths, Some(answer)), answer);
        assert_eq!(asked.replace(0), 1, "its answer is read before the sets'");
    }
    let int = Schema::Int;
    let either = Schema::union([Schema::Int, Schema::Str]);
    let (holds, fails) = (Some(Relation::Holds), Some(Relation::Fails));
    assert_eq!(relation(&int, &either, fails), Relation::Holds);
    assert_eq!(relation(&either, &int, holds), Relation::Fails);
    assert_eq!(
        asked.get(),
        0,
        "a pair the rules decide asks the reading nothing"
    );
    assert_eq!(
        Schema::Str.subtype_relation_under(&lengths, &NoLeafRelations, &[]),
        Relation::Holds,
        "the relation with no reading beside the rules is the one asked so",
    );
}

// THEORY: the-decision-is-fuel
/// A bound met inside a reading beside the rules is none of the question's, so a pair
/// they left open is asked again only where a reading of its own met one, whatever a
/// question before it met.
#[test]
fn a_bound_met_beside_the_rules_asks_no_question_again() {
    /// Decides nothing, at a bound where `0`, and counts the second askings that reach it.
    struct Open(bool, core::cell::Cell<u32>);
    impl crate::descr::lower::Constants for Open {}
    impl LeafRelations for Open {
        fn leaf_subtype(&self, _sub: &Schema, _sup: &Schema) -> Option<bool> {
            if self.0 {
                a_bound_is_met();
            }
            self.1
                .set(self.1.get() + u32::from(respelling() == RESPELLING_AGAIN));
            None
        }
    }
    let class = |index| Schema::Instance(ClassIx::new(index));
    a_bound_is_met();
    for meets_one in [false, true] {
        let oracle = Open(meets_one, core::cell::Cell::new(0));
        let beside = || {
            a_bound_is_met();
            a_bound_is_met();
            None
        };
        let relation = class(0).subtype_relation_beside(&class(1), &oracle, &[], beside);
        assert_eq!(relation, Relation::Unknown);
        assert_eq!(oracle.1.get() > 0, meets_one, "asked again: {meets_one}");
    }
}

/// Each root asks a question again where its first asking ends undecided at a
/// bound, and only there: an oracle that answers whether class 0 is below
/// class 1 (or below its double complement) only under the second allowance,
/// and records a bound under the first, leaves the first asking undecided, and
/// the relation, the emptiness and the equivalence each answer from the
/// second. Answering at once while it records a bound, it leaves the first
/// asking decided, and no root asks under the second allowance.
#[test]
fn every_root_asks_a_question_declined_at_a_bound_again() {
    /// Answers only under the second allowance where `0`, at once where `1`;
    /// counts the questions asked under the second allowance.
    struct Tiered(bool, core::cell::Cell<u32>);
    impl crate::descr::lower::Constants for Tiered {}
    impl LeafRelations for Tiered {
        fn leaf_subtype(&self, sub: &Schema, sup: &Schema) -> Option<bool> {
            let sup = match sup {
                Schema::Complement(inner) => match &**inner {
                    Schema::Complement(twice) => &**twice,
                    _ => sup,
                },
                _ => sup,
            };
            let (Schema::Instance(below), Schema::Instance(above)) = (sub, sup) else {
                return None;
            };
            if (below.get(), above.get()) != (0, 1) {
                return None;
            }
            if respelling() == RESPELLING_AGAIN {
                self.1.set(self.1.get() + 1);
                return Some(true);
            }
            a_bound_is_met();
            self.0.then_some(true)
        }
    }
    let class = |index| Schema::Instance(ClassIx::new(index));
    let outside = Schema::Intersection(vec![class(0), class(1).complement()].into());
    let both = Schema::Intersection(vec![class(0), class(1)].into());
    let roots = |oracle: &Tiered| {
        (
            class(0).subtype_relation_under(&class(1), oracle, &[]),
            outside.is_empty_with(oracle, &[]),
            class(0).is_equivalent_under(&both, oracle, &[]),
        )
    };
    for at_once in [false, true] {
        let oracle = Tiered(at_once, core::cell::Cell::new(0));
        assert_eq!(
            roots(&oracle),
            (Relation::Holds, true, true),
            "at once: {at_once}"
        );
        assert_eq!(
            oracle.1.get() == 0,
            at_once,
            "asked again only where the first asking declined"
        );
    }
    assert_eq!(respelling(), RESPELLING);
}

// THEORY: the-decision-is-fuel, a-memo-is-charged-as-read
/// A respelled pair spends no more than [`RESPELLING`] steps.
///
/// Towers over themselves reach each level twice under the goal assumed between the two,
/// so no goal is held and their inclusion costs twice the steps a level: the one asked as
/// the complement of its supertype against the complement of its subject is decided by the
/// respelling at two levels and declined at three, where the larger allowance of a second
/// asking decides it, although the plain question decides both.
#[test]
fn a_respelled_pair_stops_at_its_allowance() {
    let not = |schema: &Schema| Schema::Complement(Arc::new(schema.clone()));
    let tower = |depth: usize, leaf: Schema| {
        (0..depth).fold(Schema::set(leaf), |node, _| {
            let or = |atom| Schema::Union(vec![node.clone(), Schema::set(atom)].into());
            Schema::Intersection(vec![or(Schema::Str), or(Schema::Bytes)].into())
        })
    };
    let (sub, sup) = (Schema::Ref(DefIx::new(0)), Schema::Ref(DefIx::new(1)));
    for (depth, fits) in [(2, true), (3, false)] {
        let wider = Schema::union([sup.clone(), Schema::Float]);
        let defs = [tower(depth, sub.clone()), tower(depth, wider)];
        let budget = Budget::new(DECISION_BUDGET);
        assert_eq!(
            sub.subtype_relation(&sup, &NoLeafRelations, &defs, &budget),
            Relation::Holds
        );
        let respelled = |budget: &Budget| {
            not(&sup).decided_as_respelled(&not(&sub), &Cx::new(&NoLeafRelations, &defs, budget))
        };
        assert_eq!(respelled(&budget).holds(), fits, "depth {depth}");
        assert_eq!(asked_again(respelled), Relation::Holds, "depth {depth}");
    }
}

/// The universe is below the complement of a set read empty. `anything ∧ s`
/// is `s`, so the respelled pair asks `s` below `nothing`, and where the rules
/// decline that, it reads `s` empty as `is_empty` does: a union a member at a
/// time. One member is two patterns no word matches both of, which only the
/// set representation empties. The other is a list and a set met beside a class
/// nothing reads, which the rules empty by their kinds and the set
/// representation cannot lower, so neither reading empties the union whole.
#[test]
fn the_universe_is_below_the_complement_of_a_set_read_empty() {
    let pattern = |words: &str| Schema::Refine {
        base: Arc::new(Schema::Str),
        constraints: vec![Constraint::Regex(words.into())].into(),
    };
    let list = Schema::list(SeqShape::homogeneous(Schema::Int));
    let unread = Schema::Instance(ClassIx::new(0));
    let no_word = Schema::Intersection(vec![pattern("x.*"), pattern("[^x]*")].into());
    let no_list = Schema::Intersection(vec![list, Schema::set(Schema::Int), unread].into());
    let both = Schema::Union(vec![no_word, no_list].into());
    let outside = both.clone().complement();
    assert_eq!(
        Schema::ANYTHING.descriptor_contained_in(&outside, &NoLeafRelations, &[]),
        Relation::Unknown
    );
    assert!(both.is_empty());
    assert_eq!(
        both.subtype_relation_under(&Schema::Nothing, &NoLeafRelations, &[]),
        Relation::Holds
    );
    assert_eq!(
        Schema::ANYTHING.subtype_relation_under(&outside, &NoLeafRelations, &[]),
        Relation::Holds
    );
}

/// Two branches splitting a set by another are the set they split:
/// `(R ∩ B) ∪ (R ∩ ¬B)` is `R` where `B` is a set, so the rules place below the
/// union what is below `R` and refute what `R` refutes, a meet subject as well
/// as any other. A split by a meet holds its conjuncts in the branch, a split
/// three ways merges a pair at a time, and a predicate, which answers its two
/// occurrences apart, merges nothing.
#[test]
fn two_branches_splitting_a_set_are_the_set() {
    let json = Schema::Ref(DefIx::new(0));
    let defs = vec![Schema::union([
        Schema::NoneType,
        Schema::Bool,
        Schema::Int,
        Schema::Str,
        Schema::list(SeqShape::homogeneous(json.clone())),
    ])];
    let split = |of: &Schema, by: &Schema| {
        Schema::union_within(
            [
                Schema::meet_within([of.clone(), by.clone().complement()], &defs),
                Schema::meet_within([of.clone(), by.clone()], &defs),
            ],
            &defs,
        )
    };
    let rules = |sub: &Schema, sup: &Schema| {
        let budget = Budget::new(DECISION_BUDGET);
        sub.is_subtype_rec(sup, &mut Cx::new(&NoLeafRelations, &defs, &budget))
    };
    assert_eq!(rules(&json, &split(&json, &Schema::Bool)), Relation::Holds);
    assert_eq!(
        rules(&Schema::Str, &split(&Schema::Int, &Schema::Bool)),
        Relation::Fails
    );
    let integer = Schema::meet([Schema::Int, Schema::Bool.complement()]);
    let number = Schema::meet([
        Schema::union([Schema::Int, Schema::Float]),
        Schema::Bool.complement(),
    ]);
    assert_eq!(
        rules(&integer, &split(&integer, &Schema::Str)),
        Relation::Holds
    );
    assert_eq!(
        rules(&Schema::Int, &split(&Schema::Int, &number)),
        Relation::Holds
    );
    let three_ways = Schema::union_within(
        [
            Schema::meet_within([json.clone(), Schema::Bool], &defs),
            Schema::meet_within(
                [json.clone(), Schema::Bool.complement(), Schema::Str],
                &defs,
            ),
            Schema::meet_within(
                [
                    json.clone(),
                    Schema::Bool.complement(),
                    Schema::Str.complement(),
                ],
                &defs,
            ),
        ],
        &defs,
    );
    assert_eq!(rules(&json, &three_ways), Relation::Holds);
    let odd = Schema::Refine {
        base: Arc::new(Schema::Int),
        constraints: vec![Constraint::Predicate(PredIx::new(0))].into(),
    };
    assert_eq!(
        rules(&Schema::Int, &split(&Schema::Int, &odd)),
        Relation::Unknown
    );
}

/// A meet subject is refuted against a meet supertype it shares no value with,
/// where it holds a value: `a ⊆ b` with `a ∩ b = ∅` holds only of an empty `a`.
/// Two objects guarded to their kind, `OBJ ∩ (¬OBJ ∪ R)`, each `R` a record
/// requiring a tag of its own kind and a recursive field, are that pair: no rule
/// reads the two meets together, and the sets find no value of the subject, the
/// cut of the required field emptying what they narrow it to. A subject with no
/// value is below everything, and a pair whose meet holds a value is no such
/// pair.
#[test]
fn a_meet_disjoint_from_a_meet_it_holds_a_value_of_is_refuted() {
    let object = open(Vec::new());
    let tags = [Schema::Int, Schema::Str, Schema::Bytes];
    let nested = Schema::Ref(DefIx::new(tags.len()));
    let defs: Vec<Schema> = tags
        .iter()
        .map(|tag| {
            open(vec![
                field("tag", tag.clone(), true),
                field("kid", nested.clone(), true),
            ])
        })
        .chain([Schema::union([
            Schema::Int,
            Schema::list(SeqShape::homogeneous(nested.clone())),
        ])])
        .collect();
    let guarded = |at: usize| {
        Schema::meet([
            object.clone(),
            Schema::union([object.clone().complement(), Schema::Ref(DefIx::new(at))]),
        ])
    };
    let relation =
        |sub: &Schema, sup: &Schema| sub.subtype_relation_under(sup, &NoLeafRelations, &defs);
    assert_eq!(
        guarded(0).descriptor_contained_in(&guarded(1), &NoLeafRelations, &defs),
        Relation::Unknown,
        "the sets leave the pair to this reading"
    );
    // The meets are read together on their own: a recursive subject narrowed
    // through two unfoldings is refuted below the other meet as well, and would
    // answer for this reading in the relation.
    let budget = Budget::new(DECISION_BUDGET);
    assert_eq!(
        guarded(0).decided_as_respelled(&guarded(1), &Cx::new(&NoLeafRelations, &defs, &budget)),
        Relation::Fails
    );
    assert_eq!(relation(&guarded(0), &guarded(1)), Relation::Fails);
    assert_eq!(relation(&guarded(1), &guarded(0)), Relation::Fails);
    let empty = Schema::meet([guarded(0), guarded(1)]);
    assert_eq!(relation(&empty, &guarded(2)), Relation::Holds);
    let wider = Schema::meet([
        object.clone(),
        Schema::union([object.clone().complement(), open(Vec::new())]),
    ]);
    assert_ne!(relation(&guarded(0), &wider), Relation::Fails);
    // A pair every decider declines whose meet is not proved empty is no such
    // pair, however surely the subject holds a value.
    let unread = Schema::meet([
        object.clone(),
        Schema::Refine {
            base: Arc::new(object.clone()),
            constraints: vec![Constraint::Predicate(PredIx::new(0))].into(),
        },
    ]);
    assert_eq!(relation(&guarded(0), &unread), Relation::Unknown);
}

/// A reference and its complement meet in nothing where its definition is a
/// set: the decision reads the reference through the definitions it holds, as
/// construction does, so a meet built raw from a recursive schema and the
/// complement of it -- or of a meet holding it, beside that meet's members --
/// is empty. A definition holding a predicate is no set, and the pair stands.
#[test]
fn the_complement_law_reads_a_reference_through_its_definition() {
    let reference = Schema::Ref(DefIx::new(0));
    let set = vec![Schema::union([
        Schema::NoneType,
        Schema::list(SeqShape::homogeneous(reference.clone())),
    ])];
    let raw = |members: Vec<Schema>| Schema::Intersection(members.into());
    let negated = |schema: &Schema| Schema::Complement(Arc::new(schema.clone()));
    let with_itself = raw(vec![reference.clone(), negated(&reference)]);
    assert_eq!(rules_verdict(&with_itself, &set).0, Verdict::Empty);
    let held = raw(vec![reference.clone(), Schema::Str]);
    let beside_its_members = raw(vec![reference.clone(), Schema::Str, negated(&held)]);
    assert_eq!(rules_verdict(&beside_its_members, &set).0, Verdict::Empty);
    let odd = vec![Schema::union([
        Schema::Refine {
            base: Arc::new(Schema::Int),
            constraints: vec![Constraint::Predicate(PredIx::new(0))].into(),
        },
        Schema::list(SeqShape::homogeneous(reference.clone())),
    ])];
    assert_ne!(rules_verdict(&with_itself, &odd).0, Verdict::Empty);
}

/// The walk, for a schema of string patterns, lengths and kinds: the `regex`
/// matcher over the whole text, as the bindings run it, and a predicate that
/// admits every text. It counts the questions it is asked.
#[derive(Default)]
struct Walk {
    asked: core::cell::Cell<usize>,
}

impl Constants for Walk {
    fn operand(&self, _index: OperandIx) -> Option<Operand> {
        None
    }

    fn constant(&self, _index: ConstIx) -> Option<Operand> {
        None
    }
}

impl LeafRelations for Walk {
    fn leaf_subtype(&self, _sub: &Schema, _sup: &Schema) -> Option<bool> {
        None
    }

    fn strings_admitted(&self, schema: &Schema, texts: &[&str]) -> Option<Vec<bool>> {
        fn admits(schema: &Schema, text: &str) -> Option<bool> {
            match schema {
                Schema::Str | Schema::Anything(_) => Some(true),
                Schema::Nothing | Schema::Int | Schema::Instance(_) => Some(false),
                Schema::Refine { base, constraints } if matches!(**base, Schema::Str) => {
                    constraints.iter().try_fold(true, |held, constraint| {
                        Some(
                            held && match constraint {
                                Constraint::Regex(pattern) => {
                                    regex::Regex::new(&format!(r"\A(?:{pattern})\z"))
                                        .ok()?
                                        .is_match(text)
                                }
                                Constraint::MinLen(n) => text.chars().count() >= *n,
                                Constraint::MaxLen(n) => text.chars().count() <= *n,
                                Constraint::Predicate(_) => true,
                                _ => return None,
                            },
                        )
                    })
                }
                Schema::Complement(inner) => admits(inner, text).map(|held| !held),
                Schema::Union(members) => members
                    .iter()
                    .try_fold(false, |held, member| Some(held | admits(member, text)?)),
                Schema::Intersection(members) => members
                    .iter()
                    .try_fold(true, |held, member| Some(held & admits(member, text)?)),
                _ => None,
            }
        }
        self.asked.set(self.asked.get() + 1);
        texts.iter().map(|text| admits(schema, text)).collect()
    }
}

/// A string subject is read by its texts, each put to the walk, where its
/// pattern's table is past the build's limit.
///
/// `(?:\w{3,4})+` builds no table, and the walk reads one text of it as fast as
/// any other pattern. `Regex("a")` holds the one text `a`, which the walk
/// refuses to it, so the pair is refuted; `abc` it admits, and both sides read
/// the text alone, so that pair is proved, and `a | abc` refuted by `a`. A
/// supertype holding a class or a predicate judges a `str` subclass apart from
/// the `str` of its text, so a pair every text admits is not proved there; a
/// union with a kind no `str` is, and a complement, judge by the text. A
/// pattern of more texts than are read is read by a guess, which refutes and
/// proves nothing, and a guess the walk refuses -- `ab` of `a\bb` -- names no
/// value. A pattern over `bytes` holds no text and asks the walk nothing, and
/// the oracle that cannot run the walk answers nothing.
#[test]
fn a_string_subject_is_read_by_its_texts() {
    use super::readings::TEXTS_READ;
    let pattern = |text: &str| Schema::Refine {
        base: Arc::new(Schema::Str),
        constraints: vec![Constraint::Regex(text.into())].into(),
    };
    let wide = pattern(r"(?:\w{3,4})+");
    assert!(RegularSet::pattern(r"(?:\w{3,4})+", Alphabet::Text).is_none());
    let walk = Walk::default();
    let relation = |sub: &Schema, sup: &Schema| sub.decided_by_its_texts(sup, &walk);

    assert_eq!(relation(&pattern("a"), &wide), Relation::Fails);
    assert_eq!(relation(&pattern("abc"), &wide), Relation::Holds);
    assert_eq!(relation(&pattern("a|abc"), &wide), Relation::Fails);
    for (text, answer) in [("a", Relation::Fails), ("abc", Relation::Holds)] {
        let root = pattern(text).subtype_relation_under(&wide, &walk, &[]);
        assert_eq!(root, answer, "a root question reads them too");
    }
    assert_eq!(
        relation(&pattern("abc"), &wide.clone().complement()),
        Relation::Fails
    );
    let classed = Schema::Union(vec![wide.clone(), Schema::Instance(ClassIx::new(0))].into());
    assert_eq!(relation(&pattern("abc"), &classed), Relation::Unknown);

    assert_eq!(relation(&wide, &Schema::Nothing), Relation::Fails);
    let both = Schema::Intersection(vec![pattern("a"), wide.clone()].into());
    assert_eq!(relation(&both, &Schema::Nothing), Relation::Holds);
    assert_eq!(relation(&pattern("[a-z]{3}"), &wide), Relation::Unknown);
    assert_eq!(
        relation(&pattern("[a-z]{3}"), &pattern("[a-y]+")),
        Relation::Unknown
    );
    assert_eq!(
        relation(&pattern(r"a\bb"), &Schema::Nothing),
        Relation::Unknown
    );

    // A supertype the text alone places: a union with a kind no `str` is, and a
    // complement. One whose predicate reads the value proves nothing.
    let with_a_kind = Schema::Union(vec![pattern("a"), Schema::Int].into());
    assert_eq!(relation(&pattern("a"), &with_a_kind), Relation::Holds);
    assert_eq!(
        relation(&pattern("a"), &wide.clone().complement()),
        Relation::Holds
    );
    let predicated = Schema::Refine {
        base: Arc::new(Schema::Str),
        constraints: vec![
            Constraint::Regex("a".into()),
            Constraint::Predicate(PredIx::new(0)),
        ]
        .into(),
    };
    assert_eq!(relation(&pattern("a"), &predicated), Relation::Unknown);

    // A pattern over `bytes` holds no text, and the walk is asked nothing.
    let bytes = Schema::Refine {
        base: Arc::new(Schema::Bytes),
        constraints: vec![Constraint::Regex("a".into())].into(),
    };
    let asked = walk.asked.get();
    assert_eq!(relation(&bytes, &wide), Relation::Unknown);
    assert_eq!(walk.asked.get(), asked);

    // Every text is read up to the bound, and a pattern of one more is guessed.
    let a_run = |longest: usize| pattern(&format!("a{{1,{longest}}}"));
    assert_eq!(
        relation(&a_run(TEXTS_READ), &pattern("a+")),
        Relation::Holds
    );
    assert_eq!(
        relation(&a_run(TEXTS_READ + 1), &pattern("a+")),
        Relation::Unknown
    );

    assert_eq!(
        pattern("a").decided_by_its_texts(&wide, &NoLeafRelations),
        Relation::Unknown
    );
}

/// The rules alone, under an oracle: what a length reading answers before the
/// descriptor is asked.
fn under_lengths(sub: &Schema, sup: &Schema, oracle: &dyn LeafRelations) -> Relation {
    let budget = Budget::new(DECISION_BUDGET);
    sub.subtype_relation(sup, oracle, &[], &budget)
}

/// A refinement of `base` under `constraints`.
fn length_bounded(base: Schema, constraints: &[Constraint]) -> Schema {
    Schema::refine(base, constraints.to_vec())
}

/// `dict[str, int]`.
fn str_to_int() -> Schema {
    Schema::mapping(MapClause {
        key: Schema::Str,
        value: Schema::Int,
    })
}

// THEORY: a-refinement-narrows-its-base
/// A set holds each member once, so it is never longer than the values its
/// element holds apart, and is as long as that many where the element holds
/// them.
///
/// The most is a bound the shape keeps to without writing it, so it entails a
/// written maximum as a narrower written one does; the least of what the
/// element holds apart names a set the bound refuses. Under [`Kinded`], `0` and
/// `2` are two integers, so a set of them is at most two long and `{0, 2}` is
/// a value `MaxLen(1)` refuses.
#[test]
fn a_set_is_as_long_as_the_values_its_element_holds_apart() {
    let two_ints = Schema::union([
        Schema::Literal(ConstIx::new(0)),
        Schema::Literal(ConstIx::new(2)),
    ]);
    for set in [Schema::set, Schema::frozen_set] {
        let of_ints = |most: usize| length_bounded(set(Schema::Int), &[Constraint::MaxLen(most)]);
        let subject = set(two_ints.clone());
        // The base is the subject's own, so the proof turns on the length alone.
        let of_them = length_bounded(subject.clone(), &[Constraint::MaxLen(2)]);
        assert_eq!(under_lengths(&subject, &of_them, &Kinded), Relation::Holds);
        assert_eq!(
            under_lengths(&subject, &of_ints(1), &Kinded),
            Relation::Fails
        );
        // Without the oracle the two constants may be one value, and the set
        // one member long: neither answer stands.
        assert_eq!(
            under_lengths(&subject, &of_ints(1), &NoLeafRelations),
            Relation::Unknown
        );
        // `bool` holds two values with no constant to ask.
        let flags = set(Schema::Bool);
        let of_flags = |most: usize| length_bounded(set(Schema::Bool), &[Constraint::MaxLen(most)]);
        assert_eq!(
            under_lengths(&flags, &of_flags(2), &NoLeafRelations),
            Relation::Holds
        );
        assert_eq!(
            under_lengths(&flags, &of_flags(1), &NoLeafRelations),
            Relation::Fails
        );
        // An integer element holds as many values as any bound names, and an
        // element with none holds no member: the empty set alone.
        assert_eq!(
            under_lengths(&set(Schema::Int), &of_ints(5), &NoLeafRelations),
            Relation::Fails
        );
        assert_eq!(
            under_lengths(&set(Schema::Nothing), &of_ints(0), &NoLeafRelations),
            Relation::Holds
        );
        // And a refinement's base lends its lengths to the refinement's own --
        // the lengths it holds, and no bound past them.
        let narrowed = length_bounded(subject.clone(), &[Constraint::MinLen(1)]);
        assert_eq!(under_lengths(&narrowed, &of_them, &Kinded), Relation::Holds);
        let at_least =
            |least: usize| length_bounded(set(Schema::Int), &[Constraint::MinLen(least)]);
        assert_ne!(
            under_lengths(&at_least(1), &at_least(2), &NoLeafRelations),
            Relation::Holds
        );
    }
}

/// An oracle each of whose constants is an integer of its own.
struct Integers;
impl Constants for Integers {}

impl LeafRelations for Integers {
    fn leaf_subtype(&self, _: &Schema, _: &Schema) -> Option<bool> {
        None
    }
    fn literal_kind(&self, _: ConstIx) -> Option<Kind> {
        Some(Kind::Int)
    }
    fn literals_disjoint(&self, left: ConstIx, right: ConstIx) -> Option<bool> {
        Some(left != right)
    }
}

/// [`readings::an_escape_fits_the_lengths`] over the integers' oracle.
///
/// [`readings::an_escape_fits_the_lengths`]: super::readings::an_escape_fits_the_lengths
fn fits_the_lengths(base: &Schema, constraints: &[Constraint], other: &Schema) -> bool {
    let budget = Budget::new(DECISION_BUDGET);
    let mut cx = Cx::new(&Integers, &[], &budget);
    super::readings::an_escape_fits_the_lengths(base, constraints, other, &mut cx)
}

/// The union of the literals of the constants below `count` whose bits `mask` sets.
fn literals_of(mask: u8, count: usize) -> Schema {
    Schema::union(
        (0..count)
            .filter(|place| mask & (1 << place) != 0)
            .map(|place| Schema::Literal(ConstIx::new(place))),
    )
}

// THEORY: a-set-is-a-powerset
/// A set is outside another under its lengths exactly where some set of an admitted
/// length is, over every two elements of four integers, every least length and every
/// most.
///
/// The sets are listed, so the answer is read against them both ways: a refutation where
/// a set escapes and none where no set does. A least length of every value the element
/// holds is among them, which leaves the one that escapes no room to be spare.
#[test]
fn a_set_under_lengths_is_outside_another_where_a_set_of_them_is() {
    let of = |mask: u8| literals_of(mask, 4);
    for set in [Schema::set, Schema::frozen_set] {
        for (held, other) in (0..16u8).flat_map(|held| (0..16u8).map(move |other| (held, other))) {
            for (least, most) in (0..=5).flat_map(|least| (0..=5).map(move |most| (least, most))) {
                let escapes = (0..16u8).any(|members| {
                    let length = members.count_ones() as usize;
                    members & !held == 0
                        && members & !other != 0
                        && least <= length
                        && length <= most
                });
                let subject = length_bounded(
                    set(of(held)),
                    &[Constraint::MinLen(least), Constraint::MaxLen(most)],
                );
                let pair = format!("{held:04b} {least}..={most} {other:04b}");
                let answer = under_lengths(&subject, &set(of(other)), &Integers);
                assert_eq!(answer == Relation::Fails, escapes, "{pair}");
                // Of a value that escapes, the element holds as many apart as the
                // lengths ask for, and one is the value itself.
                let bounds = [Constraint::MinLen(least), Constraint::MaxLen(most)];
                let room = most > 0 && (least <= 1 || least <= held.count_ones() as usize);
                let read = fits_the_lengths(&set(of(held)), &bounds, &set(of(other)));
                assert_eq!(read, room, "{pair}");
            }
        }
    }
}

// THEORY: a-sequence-is-a-language
/// A sequence of one item type is outside another under its lengths exactly where some
/// sequence of an admitted length is, over every two items of three integers, every least
/// length and every most.
///
/// The sequences are listed, so a refutation is read where one escapes and none where none
/// does. An item repeated is what escapes at every length, and the empty sequence alone
/// escapes nothing.
#[test]
fn a_sequence_under_lengths_is_outside_another_where_a_sequence_of_them_is() {
    let of = |mask: u8| SeqShape::homogeneous(literals_of(mask, 3));
    let words = |length: u32| {
        (0..3usize.pow(length)).map(move |word| {
            (0..length).fold(0u8, |held, place| {
                held | 1 << (word / 3usize.pow(place) % 3)
            })
        })
    };
    for sequence in [Schema::list, Schema::tuple] {
        for (held, other) in (0..8u8).flat_map(|held| (0..8u8).map(move |other| (held, other))) {
            for (least, most) in (0..=3).flat_map(|least| (0..=3).map(move |most| (least, most))) {
                let escapes = (least..=most)
                    .flat_map(|length| words(u32::try_from(length).expect("a short word")))
                    .any(|items| items & !held == 0 && items & !other != 0);
                let bounds = [Constraint::MinLen(least), Constraint::MaxLen(most)];
                let subject = length_bounded(sequence(of(held)), &bounds);
                let other = sequence(of(other));
                let answer = under_lengths(&subject, &other, &Integers);
                let pair = format!("{held:03b} {least}..={most} {other:?}");
                assert_eq!(answer == Relation::Fails, escapes, "{pair}");
                let read = fits_the_lengths(&sequence(of(held)), &bounds, &other);
                assert_eq!(read, most > 0, "{pair}");
            }
        }
    }
    // A position of either shape is its own item or asks for one, and a list is no tuple.
    let (few, some) = ([Constraint::MaxLen(2)], of(1));
    let placed = || SeqShape::fixed(vec![literals_of(2, 3)]);
    let read = |base: Schema, other: Schema| fits_the_lengths(&base, &few, &other);
    assert!(read(
        Schema::list(some.clone()),
        Schema::list(SeqShape::fixed(Vec::new()))
    ));
    assert!(!read(Schema::list(placed()), Schema::list(some.clone())));
    assert!(!read(Schema::list(some.clone()), Schema::list(placed())));
    assert!(!read(Schema::list(some.clone()), Schema::tuple(some)));
}

/// An item the set representation does not lower refutes a list at every length: the
/// guard `{"k": J, str: J} | ~dict`, for `J` the JSON value, holds values no integer is.
#[test]
fn a_list_of_a_guard_is_outside_another_under_a_length() {
    let (json, defs) = a_part_at_a_time::json();
    let rest = MapClause {
        key: Schema::Str,
        value: json.clone(),
    };
    let record = Schema::keyed_map(vec![field("k", json, true)], vec![rest]);
    let every_dict = Schema::mapping(MapClause {
        key: Schema::ANYTHING,
        value: Schema::ANYTHING,
    });
    let guard = Schema::union([record, every_dict.complement()]);
    let list = |item| Schema::list(SeqShape::homogeneous(item));
    for least in 1..=4 {
        let subject = length_bounded(list(guard.clone()), &[Constraint::MinLen(least)]);
        let below = |other| subject.subtype_relation_under(&other, &NoLeafRelations, &defs);
        assert_eq!(below(list(Schema::Int)), Relation::Fails, "{least}");
        assert_eq!(below(list(guard.clone())), Relation::Holds, "{least}");
    }
}

// THEORY: a-set-is-a-powerset
/// No answer about a meet of two sets, or of two mappings, under a least and a greatest
/// length contradicts the values it holds, over every element of three integers and every
/// key and value of two.
///
/// The meet is asked as the one container of its parts' meets, and the values are listed,
/// so the answer is read against them and not against that reading.
#[test]
fn a_meet_of_containers_under_lengths_answers_as_its_values_do() {
    let every = |bound| length_bounded(Schema::ANYTHING, &[bound]);
    let agrees = |meet: [Schema; 2], other: &Schema, least, most, below: bool| {
        let [left, right] = meet;
        let subject = Schema::meet([
            length_bounded(left, &[Constraint::MinLen(least)]),
            right,
            every(Constraint::MaxLen(most)),
        ]);
        let wrong = if below {
            Relation::Fails
        } else {
            Relation::Holds
        };
        let answer = under_lengths(&subject, other, &Integers);
        assert_ne!(answer, wrong, "{subject:?} below {other:?}");
    };
    let bounds = || (0..=3).flat_map(|least| (0..=3).map(move |most| (least, most)));
    let part = |all: u16, at: u16, mask: u16| u8::try_from(all >> at & mask).expect("a few bits");

    for set in [Schema::set, Schema::frozen_set] {
        for (left, right, other) in
            (0..512).map(|all| (part(all, 0, 7), part(all, 3, 7), part(all, 6, 7)))
        {
            let of = |mask| set(literals_of(mask, 3));
            for (least, most) in bounds() {
                let below = (0..8u8).all(|members| {
                    let length = members.count_ones() as usize;
                    members & !(left & right) != 0
                        || members & !other == 0
                        || !(least..=most).contains(&length)
                });
                agrees([of(left), of(right)], &of(other), least, most, below);
            }
        }
    }
    // A dict over two keys and two values, as the value its each key holds, if any.
    let dicts: Vec<[Option<u8>; 2]> = [None, Some(0), Some(1)]
        .into_iter()
        .flat_map(|first| [None, Some(0), Some(1)].map(|second| [first, second]))
        .collect();
    for all in 0..4096 {
        let [left, right, other] = [0, 4, 8].map(|at| (part(all, at, 3), part(all, at + 2, 3)));
        let holds = |(keys, values): (u8, u8), dict: &[Option<u8>; 2]| {
            (0..).zip(dict).all(|(key, held): (u8, _)| {
                held.is_none_or(|value| keys & (1 << key) != 0 && values & (1 << value) != 0)
            })
        };
        let of = |(keys, values)| {
            Schema::mapping(MapClause {
                key: literals_of(keys, 2),
                value: literals_of(values, 2),
            })
        };
        for (least, most) in bounds() {
            let below = dicts.iter().all(|dict| {
                let length = dict.iter().flatten().count();
                !holds(left, dict)
                    || !holds(right, dict)
                    || holds(other, dict)
                    || !(least..=most).contains(&length)
            });
            agrees([of(left), of(right)], &of(other), least, most, below);
        }
    }
}

/// The one container a meet of sets or of mappings is read as: its element or its key and
/// value met, under every bound, with a member of another shape kept beside it. Nothing is
/// read of one container alone, or of containers of two kinds.
#[test]
fn a_meet_of_containers_is_read_as_one_under_every_bound() {
    let read =
        |members: &[Schema]| super::readings::a_meet_of_containers_as_one(members, &[], false);
    let map = |key, value| Schema::mapping(MapClause { key, value });
    let mixed = || Schema::union([Schema::Int, Schema::Str]);
    let (some, few) = (Constraint::MinLen(1), Constraint::MaxLen(3));
    let chosen = Constraint::Predicate(PredIx::new(0));
    let class = || Schema::Instance(ClassIx::new(0));

    for set in [Schema::set, Schema::frozen_set] {
        let any = length_bounded(set(Schema::ANYTHING), core::slice::from_ref(&some));
        let few_of_all = length_bounded(Schema::ANYTHING, core::slice::from_ref(&few));
        assert_eq!(
            read(&[set(Schema::Int), any.clone(), few_of_all.clone()]),
            Some(length_bounded(
                set(Schema::Int),
                &[some.clone(), few.clone()]
            ))
        );
        assert_eq!(
            read(&[set(Schema::Int), class(), few_of_all]),
            Some(Schema::meet([
                class(),
                length_bounded(set(Schema::Int), core::slice::from_ref(&few))
            ]))
        );
        assert_eq!(
            read(&[set(mixed()), set(Schema::Int)]),
            Some(set(Schema::Int))
        );
        assert_eq!(read(&[any, class()]), None);
    }
    assert_eq!(
        read(&[Schema::set(mixed()), Schema::frozen_set(mixed())]),
        None
    );
    assert_eq!(
        read(&[Schema::set(mixed()), map(Schema::Str, Schema::Int)]),
        None
    );

    let refined = length_bounded(map(mixed(), Schema::Int), &[some.clone(), chosen.clone()]);
    assert_eq!(
        read(&[map(Schema::Str, mixed()), refined]),
        Some(length_bounded(
            map(Schema::Str, Schema::Int),
            &[some.clone(), chosen.clone()]
        ))
    );
    // A predicate over every value is no length, and two lengths name no container.
    let over_every = |bound| length_bounded(Schema::ANYTHING, &[bound]);
    assert_eq!(read(&[map(Schema::Str, mixed()), over_every(chosen)]), None);
    assert_eq!(read(&[over_every(some), over_every(few)]), None);
}

// THEORY: a-set-is-a-powerset
/// One record, or one mapping of several clauses, met with mappings of one clause: each
/// name and each clause takes the meet of what the mappings give it, a name stays required
/// where the record requires it, and a clause left no value is left out.
#[test]
fn a_record_met_with_mappings_is_one_record() {
    let read =
        |members: &[Schema]| super::readings::a_meet_of_containers_as_one(members, &[], false);
    let map = |key, value| Schema::mapping(MapClause { key, value });
    let mixed = || Schema::union([Schema::Int, Schema::Str]);
    let clause = |key, value| MapClause { key, value };
    let record = |value: Schema, clauses| {
        let fields = vec![
            field("a", value.clone(), true),
            field("b", value.clone(), false),
        ];
        Schema::keyed_map(fields, clauses)
    };
    let some = || vec![Constraint::MinLen(1)];
    let word = || Schema::Literal(ConstIx::new(0));

    let wide = || record(mixed(), vec![clause(Schema::Str, Schema::ANYTHING)]);
    let narrow = record(Schema::Int, vec![clause(Schema::Str, Schema::Int)]);
    for key in [Schema::Str, Schema::ANYTHING] {
        let bounded = length_bounded(map(key, Schema::Int), &some());
        for members in [[wide(), bounded.clone()], [bounded, wide()]] {
            assert_eq!(
                read(&members),
                Some(length_bounded(narrow.clone(), &some()))
            );
        }
    }
    let two = Schema::keyed_map(
        Vec::new(),
        vec![clause(word(), mixed()), clause(Schema::Bytes, Schema::Int)],
    );
    let both = Schema::keyed_map(
        Vec::new(),
        vec![
            clause(word(), Schema::Int),
            clause(Schema::Bytes, Schema::Int),
        ],
    );
    let of_int = map(Schema::ANYTHING, Schema::Int);
    for members in [[two.clone(), of_int.clone()], [of_int, two.clone()]] {
        assert_eq!(read(&members), Some(both.clone()));
    }
    // A mapping with no clause holds `{}` alone, which lacks the name required.
    let empty = closed(Vec::new());
    assert_eq!(
        read(&[wide(), empty.clone()]),
        Some(record(Schema::Nothing, Vec::new()))
    );

    // A key of some names alone is not placed, nor one of no name, and neither are two
    // such mappings. The mappings of one clause are one beside them.
    for key in [word(), Schema::Int, Schema::Bytes] {
        assert_eq!(read(&[wide(), map(key, Schema::Int)]), None);
    }
    let words = map(Schema::union([word(), Schema::Int]), Schema::Int);
    assert_eq!(
        read(&[wide(), words.clone(), map(Schema::ANYTHING, mixed())]),
        Some(Schema::meet([wide(), words]))
    );
    assert_eq!(read(&[wide(), two.clone()]), None);
    assert_eq!(read(&[wide(), wide(), empty]), None);
}

// THEORY: a-set-is-a-powerset
/// The words a pattern or a length leaves of the strings are counted apart, every one of
/// them a value, and a language that ends is counted as far as its words are listed.
#[test]
fn the_words_a_schema_narrows_the_strings_to_are_counted_apart() {
    let most = |schema: &Schema| {
        (0..=80)
            .take_while(|wanted| super::emptiness::holds_apart(schema, *wanted, &Pure))
            .count()
            - 1
    };
    let words =
        |pattern: &str| Schema::refine(Schema::Str, vec![Constraint::Regex(pattern.into())]);
    let but = |schema: Schema| Schema::meet([Schema::Str, schema.complement()]);
    assert_eq!(most(&words("a|b|")), 3);
    assert_eq!(most(&words("a{0,63}")), 64);
    assert_eq!(most(&words("a{0,70}")), 64);
    for endless in [words("x.*"), words("(ab)+"), but(words("x.*"))] {
        assert!(super::emptiness::holds_apart(&endless, usize::MAX, &Pure));
    }
    assert_eq!(
        most(&length_bounded(Schema::Str, &[Constraint::MaxLen(0)])),
        1
    );
    assert_eq!(
        most(&length_bounded(Schema::Str, &[Constraint::MinLen(3)])),
        80
    );
    // A union holds each member's, and a meet those of both.
    assert_eq!(most(&Schema::union([words("a"), words("b|c")])), 3);
    assert_eq!(most(&Schema::meet([words("a|b"), words("b|c")])), 1);
    assert_eq!(most(&Schema::meet([words("a"), words("b")])), 0);
    // What a complement holds of the strings is text: none where the inner schema holds
    // every string, its other values left uncounted.
    let sized = length_bounded(Schema::ANYTHING, &[Constraint::MinLen(0)]);
    assert_eq!(most(&sized.complement()), 0);
    // A union holding a member no language reads is not counted.
    let mixed = Schema::union([
        words("x.*"),
        Schema::list(SeqShape::homogeneous(Schema::Int)),
    ]);
    assert_eq!(most(&mixed), 0);
}

/// The keys a mapping holds beside those it requires are counted once each: by its
/// optional names that hold a value, and by one clause whose value does, whose keys are
/// held apart from every name.
#[test]
fn a_mapping_holds_the_keys_its_names_and_one_clause_count() {
    let holds = |base: &Schema, length| {
        let Schema::KeyedMap { fields, defaults } = base else {
            unreachable!("a mapping is asked")
        };
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&Integers, &[], &budget);
        super::emptiness::a_dict_of(fields, defaults, length, &mut cx)
    };
    // The longest length the mapping is proved to hold a dict of, and the longest it is
    // not proved to hold none of.
    let most = |base: &Schema| {
        let up_to = |read: &dyn Fn(Verdict) -> bool| {
            (0..=12)
                .take_while(|length| read(holds(base, *length)))
                .count()
                - 1
        };
        let proved = up_to(&|verdict| verdict == Verdict::Inhabited);
        (proved, up_to(&|verdict| verdict != Verdict::Empty))
    };
    let of = |fields, clauses| Schema::keyed_map(fields, clauses);
    let clause = |key, value| MapClause { key, value };
    let opt = |name, value| field(name, value, false);

    let named = || {
        vec![
            opt("a", Schema::Int),
            opt("b", Schema::Nothing),
            opt("c", Schema::Str),
        ]
    };
    // A name of no value is no key.
    assert_eq!(most(&of(named(), Vec::new())), (2, 2));
    // Five keys apart less the three names, beside the two that hold a value.
    let five = |value| clause(literals_of(31, 5), value);
    assert_eq!(most(&of(named(), vec![five(Schema::Int)])), (4, 7));
    assert_eq!(most(&of(named(), vec![five(Schema::Nothing)])), (2, 2));
    // Two clauses may hold one key, so the wider is counted and not their sum.
    let two = clause(Schema::Bool, Schema::Str);
    assert_eq!(
        most(&of(Vec::new(), vec![five(Schema::Int), two.clone()])),
        (5, 7)
    );
    assert_eq!(most(&of(Vec::new(), vec![two])), (2, 2));
    // A name required counts as one, and empties the mapping where it holds no value.
    let required = |value| of(vec![field("a", value, true)], vec![five(Schema::Int)]);
    assert_eq!(most(&required(Schema::Int)), (5, 6));
    assert_eq!(holds(&required(Schema::Nothing), 1), Verdict::Empty);
    // A key type no count reads holds one key where it holds a value, and not two.
    let uncounted = Schema::tuple(SeqShape::fixed(vec![Schema::Int]));
    let of_uncounted = Schema::mapping(clause(uncounted.clone(), Schema::Int));
    assert_eq!(most(&of_uncounted), (1, 12));
    assert_eq!(
        most(&of(
            vec![opt("a", Schema::Int)],
            vec![clause(uncounted, Schema::Int)]
        )),
        (1, 12)
    );
    let every = Schema::mapping(clause(Schema::Str, Schema::Int));
    assert_eq!(holds(&every, usize::MAX), Verdict::Inhabited);
    // A value no rule reads is neither a key the mapping holds nor one it lacks, under a
    // name and under a clause.
    let opaque = || Schema::refine(Schema::Int, vec![Constraint::Predicate(PredIx::new(0))]);
    assert_eq!(most(&of(vec![opt("a", opaque())], Vec::new())), (0, 1));
    assert_eq!(most(&of(Vec::new(), vec![five(opaque())])), (0, 5));
}

// THEORY: a-set-is-a-powerset
/// A dict outside a mapping is outside it under a length that leaves room for what
/// escapes: the entry, beside others under keys of their own, or the absence of a key the
/// mapping requires, which a length is met without where the key type holds one key more.
#[test]
fn a_mapping_under_lengths_is_outside_another_where_an_entry_is() {
    let map = |key, value| Schema::mapping(MapClause { key, value });
    let mixed = || Schema::union([Schema::Int, Schema::Str]);
    let (min, max) = (Constraint::MinLen, Constraint::MaxLen);
    let requires_a = || Schema::KeyedMap {
        fields: vec![field("a", Schema::Int, true)].into(),
        defaults: vec![MapClause {
            key: Schema::Str,
            value: Schema::Int,
        }]
        .into(),
    };
    for bounds in [
        vec![min(1)],
        vec![min(2)],
        vec![max(1)],
        vec![min(3), max(3)],
    ] {
        let outside = |low, high| under_lengths(&length_bounded(low, &bounds), &high, &Integers);
        assert_eq!(
            outside(map(Schema::Str, mixed()), str_to_int()),
            Relation::Fails
        );
        assert_eq!(
            outside(map(mixed(), Schema::Int), str_to_int()),
            Relation::Fails
        );
        assert_eq!(outside(str_to_int(), requires_a()), Relation::Fails);
    }
    // A base the rules cannot place leaves the refinement unplaced: no integer is named
    // that the predicate refuses.
    let chosen = Schema::refine(Schema::Int, vec![Constraint::Predicate(PredIx::new(0))]);
    for set in [Schema::set, Schema::frozen_set] {
        let some = length_bounded(set(Schema::Int), &[min(1)]);
        assert_eq!(
            under_lengths(&some, &set(chosen.clone()), &Integers),
            Relation::Unknown
        );
    }

    // A key type of two keys fills a length of two, and leaves none of them out of it.
    let fits = |constraints: &[Constraint], other: &Schema| {
        let flags = map(Schema::Bool, mixed());
        fits_the_lengths(&flags, constraints, other)
    };
    assert!(fits(&[min(2)], &str_to_int()));
    assert!(!fits(&[min(3)], &str_to_int()));
    assert!(fits(&[min(1)], &requires_a()));
    // A key the supertype leaves optional is none a dict has to lack.
    let reads_a = Schema::keyed_map(vec![field("a", Schema::Int, false)], Vec::new());
    assert!(fits(&[min(2)], &reads_a));
    assert!(!fits(&[min(2)], &requires_a()));
    assert!(!fits(&[min(usize::MAX)], &requires_a()));
    // `{}` alone, which no entry escapes from.
    assert!(!fits(&[max(0)], &str_to_int()));
    // One entry needs no other, so its key type is not counted; two do, and a tuple
    // type is one no count reads.
    let pair = Schema::tuple(SeqShape::fixed(vec![Schema::Int]));
    let of_pairs = |constraints: &[Constraint]| {
        let pairs = map(pair.clone(), mixed());
        fits_the_lengths(&pairs, constraints, &str_to_int())
    };
    assert!(of_pairs(&[min(1)]));
    assert!(!of_pairs(&[min(2)]));
    // So beside a key the mapping requires, and one entry past it.
    let record = Schema::keyed_map(
        vec![field("a", Schema::Int, true)],
        vec![MapClause {
            key: pair.clone(),
            value: mixed(),
        }],
    );
    assert!(fits_the_lengths(&record, &[min(2)], &str_to_int()));
    assert!(!fits_the_lengths(&record, &[min(3)], &str_to_int()));
    assert!(!fits_the_lengths(&record, &[max(1)], &str_to_int()));
    // A bound that is no length may leave out every value that escapes.
    assert!(!fits(
        &[min(1), Constraint::Predicate(PredIx::new(0))],
        &str_to_int()
    ));
    // Two containers of two kinds share no value, which is another rule's answer.
    let sets = |set: fn(Schema) -> Schema| set(mixed());
    assert!(!fits_the_lengths(
        &sets(Schema::set),
        &[min(1)],
        &sets(Schema::frozen_set)
    ));
}

// THEORY: a-set-is-a-powerset
/// A record is outside another under its lengths exactly where a dict of an admitted
/// length is, over every two records of two names, each left out, optional or required,
/// with and without a clause of every other name.
///
/// The dicts over those names and three more are listed, so the answer is read against
/// them both ways. Among the bounds are one that leaves no key beside the required ones,
/// one that counts every name, and one that asks for more keys than a record requires.
#[test]
fn a_record_under_lengths_is_outside_another_where_a_dict_of_them_is() {
    const NAMES: [&str; 5] = ["a", "b", "x", "y", "z"];
    let mixed = || Schema::union([Schema::Int, Schema::Str]);
    // A type by whether it holds the second of a dict's two values, `Int`'s and `Str`'s.
    let part = |wide: bool| if wide { mixed() } else { Schema::Int };
    let slots = [
        None,
        Some((false, false)),
        Some((false, true)),
        Some((true, false)),
        Some((true, true)),
    ];
    let dicts: Vec<[Option<bool>; 5]> = (0..243)
        .map(|at| {
            core::array::from_fn(|name| {
                [None, Some(false), Some(true)][at / [1, 3, 9, 27, 81][name] % 3]
            })
        })
        .collect();
    let mut records = Vec::new();
    for (a, b) in slots.into_iter().flat_map(|a| slots.map(|b| (a, b))) {
        for rest in [None, Some(false), Some(true)] {
            let fields = NAMES.into_iter().zip([a, b]).filter_map(|(name, slot)| {
                let (required, wide) = slot?;
                Some(field(name, part(wide), required))
            });
            let clauses = rest.map(|wide| MapClause {
                key: Schema::Str,
                value: part(wide),
            });
            let held: Vec<bool> = dicts
                .iter()
                .map(|dict| {
                    let slots = [a, b, None, None, None];
                    dict.iter()
                        .zip(slots)
                        .all(|(value, slot)| match (value, slot) {
                            (None, slot) => !slot.is_some_and(|(required, _)| required),
                            (Some(str_held), Some((_, wide))) => wide || !str_held,
                            (Some(str_held), None) => rest.is_some_and(|wide| wide || !str_held),
                        })
                })
                .collect();
            records.push((
                Schema::keyed_map(fields.collect(), clauses.into_iter().collect()),
                held,
            ));
        }
    }
    let bounds = (0..=3).flat_map(|least| [0, 1, 2, 5].map(|most| (least, most)));
    for (least, most) in bounds {
        let admitted: Vec<bool> = dicts
            .iter()
            .map(|dict| (least..=most).contains(&dict.iter().flatten().count()))
            .collect();
        let lengths = [Constraint::MinLen(least), Constraint::MaxLen(most)];
        for (record, held) in &records {
            let subject = length_bounded(record.clone(), &lengths);
            for (other, theirs) in &records {
                let escapes = held
                    .iter()
                    .zip(theirs)
                    .zip(&admitted)
                    .any(|((held, theirs), admitted)| *admitted && *held && !theirs);
                assert_eq!(
                    under_lengths(&subject, other, &Integers) == Relation::Fails,
                    escapes,
                    "{subject:?} below {other:?}"
                );
            }
        }
    }
}

/// An oracle over five constants, for the count of literals apart: `0` and `1`
/// are one integer written twice, `2` another, `3` a string, and `4` an integer
/// constant equal to nothing, so its literal has no value.
struct Apart;
impl Constants for Apart {}

impl LeafRelations for Apart {
    fn leaf_subtype(&self, _: &Schema, _: &Schema) -> Option<bool> {
        None
    }
    fn literal_kind(&self, constant: ConstIx) -> Option<Kind> {
        Some(if constant.get() == 3 {
            Kind::Str
        } else {
            Kind::Int
        })
    }
    fn literals_disjoint(&self, left: ConstIx, right: ConstIx) -> Option<bool> {
        let value = |constant: ConstIx| match constant.get() {
            0 | 1 => Some(0),
            4 => None,
            other => Some(other),
        };
        Some(match (value(left), value(right)) {
            (Some(left), Some(right)) => left != right,
            _ => true,
        })
    }
}

/// [`Apart`], counting a kind's constants in one question, and recording the
/// pairs it is asked besides: two distinct constants asked of each other.
struct Counted(Cell<usize>);
impl Constants for Counted {}

impl LeafRelations for Counted {
    fn leaf_subtype(&self, _: &Schema, _: &Schema) -> Option<bool> {
        None
    }
    fn literal_kind(&self, constant: ConstIx) -> Option<Kind> {
        Apart.literal_kind(constant)
    }
    fn literals_disjoint(&self, left: ConstIx, right: ConstIx) -> Option<bool> {
        if left != right {
            self.0.set(self.0.get() + 1);
        }
        Apart.literals_disjoint(left, right)
    }
    fn literals_counted_apart(&self, constants: &[ConstIx]) -> Option<usize> {
        let mut values: Vec<usize> = constants
            .iter()
            .map(|constant| match constant.get() {
                1 => 0,
                other => other,
            })
            .collect();
        values.sort_unstable();
        values.dedup();
        Some(values.len())
    }
}

/// A union's literals count as members a set holds apart only where they are
/// values of one kind and no two of them equal.
///
/// Two constants written apart may be one value, and a set keeps one of them;
/// a constant equal to nothing is no value at all; and two kinds are not added,
/// since `1 == True` across them. Each of those leaves a set of two members
/// unproven, and the emptiness of one that needs two follows the count. The
/// count is the same asked a pair at a time and asked of a kind's constants at
/// once, and an oracle that counts them is asked no pair.
#[test]
fn literals_count_apart_within_one_kind() {
    let literals = |constants: &[usize]| {
        Schema::union(
            constants
                .iter()
                .map(|constant| Schema::Literal(ConstIx::new(*constant))),
        )
    };
    let counted = Counted(Cell::new(0));
    let oracles: [&dyn LeafRelations; 2] = [&Apart, &counted];
    for oracle in oracles {
        let two_long = |constants: &[usize]| {
            length_bounded(Schema::set(literals(constants)), &[Constraint::MinLen(2)])
                .verdict_under(oracle)
        };
        assert_eq!(two_long(&[0, 2]), Verdict::Inhabited);
        assert_eq!(
            two_long(&[0, 1]),
            Verdict::Unknown,
            "one value, written twice"
        );
        assert_eq!(
            two_long(&[0, 4, 1]),
            Verdict::Unknown,
            "a literal with no value"
        );
        assert_eq!(two_long(&[0, 3]), Verdict::Unknown, "two kinds, not added");
        assert_eq!(two_long(&[0, 1, 2]), Verdict::Inhabited);
        // Three need three apart, and the most the union names is the bound.
        let three_long = length_bounded(Schema::set(literals(&[0, 2])), &[Constraint::MinLen(3)]);
        assert_eq!(three_long.verdict_under(oracle), Verdict::Empty);
    }
    assert_eq!(counted.0.get(), 0, "a counted kind is asked no pair");
}

// THEORY: a-refinement-narrows-its-base
/// A record's lengths are its field counts: every value holds its required
/// fields, and a closed one nothing past its declared fields.
///
/// So a closed record below a mapping is below a length bound on the mapping
/// wherever its counts keep to it, and a record whose required fields alone
/// are a length the bound refuses is refuted by the value holding just those.
#[test]
fn a_record_is_as_long_as_its_fields() {
    let closed = |fields: Vec<Field>| Schema::record(fields, Openness::Closed);
    let exactly = |length: usize| {
        length_bounded(
            str_to_int(),
            &[Constraint::MinLen(length), Constraint::MaxLen(length)],
        )
    };
    let one = closed(vec![field("a", Schema::Int, true)]);
    assert_eq!(
        under_lengths(&one, &exactly(1), &NoLeafRelations),
        Relation::Holds
    );
    assert_eq!(
        under_lengths(&closed(vec![]), &exactly(0), &NoLeafRelations),
        Relation::Holds
    );
    // Two required fields are one past `MaxLen(1)`; an optional field alone
    // leaves the empty dict, one short of `MinLen(1)`.
    let two = closed(vec![
        field("a", Schema::Int, true),
        field("b", Schema::Int, true),
    ]);
    let at_most_one = length_bounded(str_to_int(), &[Constraint::MaxLen(1)]);
    assert_eq!(
        under_lengths(&two, &at_most_one, &NoLeafRelations),
        Relation::Fails
    );
    let maybe = closed(vec![field("a", Schema::Int, false)]);
    let at_least_one = length_bounded(str_to_int(), &[Constraint::MinLen(1)]);
    assert_eq!(
        under_lengths(&maybe, &at_least_one, &NoLeafRelations),
        Relation::Fails
    );
    // A record exactly as long as the minimum is no value the bound refuses,
    // asked where the base leaves the pair open: a class the rules cannot read.
    let classed = length_bounded(Schema::Instance(ClassIx::new(0)), &[Constraint::MinLen(1)]);
    assert_eq!(
        under_lengths(&one, &classed, &NoLeafRelations),
        Relation::Unknown
    );
    // A refinement of a mapping is no shorter than its written minimum, and a
    // longer one is not entailed.
    let keys = |least: usize| length_bounded(str_to_int(), &[Constraint::MinLen(least)]);
    assert_ne!(
        under_lengths(&keys(1), &keys(2), &NoLeafRelations),
        Relation::Holds
    );
    // An open record has no most, so a maximum is not entailed.
    let open = Schema::record(vec![field("a", Schema::Int, true)], Openness::Open);
    let anything = length_bounded(Schema::mapping(MapClause::top()), &[Constraint::MaxLen(1)]);
    assert_ne!(
        under_lengths(&open, &anything, &NoLeafRelations),
        Relation::Holds
    );
    // A record with no value refutes nothing: the value of its required fields
    // is not there to stand on.
    let barren = closed(vec![
        field("a", Schema::Nothing, true),
        field("b", Schema::Int, true),
    ]);
    assert_ne!(
        under_lengths(&barren, &at_most_one, &NoLeafRelations),
        Relation::Fails
    );
    // The most counts an optional field that can hold no value, so this record
    // of one key is not proved below `MaxLen(1)` -- and its required field
    // alone is no length the bound refuses.
    let never = closed(vec![
        field("a", Schema::Int, true),
        field("b", Schema::Nothing, false),
    ]);
    assert_eq!(
        under_lengths(&never, &at_most_one, &NoLeafRelations),
        Relation::Unknown
    );
}

/// A refinement admits its base's empty container only where the base admits
/// it and every bound admits zero: a minimum of one leaves it out over a base
/// holding it, and no maximum puts it back where the base has a position to
/// fill. Built as written, so no fold settles a bound before it is read.
#[test]
fn a_refinement_admits_the_empty_container_where_its_base_and_bounds_do() {
    let refined = |base: Schema, constraint: Constraint| Schema::Refine {
        base: Arc::new(base),
        constraints: vec![constraint].into(),
    };
    let list = Schema::list(SeqShape::homogeneous(Schema::Int));
    let one = Schema::list(SeqShape::fixed([Schema::Int]));
    let record = |required| closed(vec![field("a", Schema::Int, required)]);
    assert!(refined(record(false), Constraint::MaxLen(1)).admits_the_empty(Kind::Dict));
    assert!(
        !record(true).admits_the_empty(Kind::Dict),
        "a field required"
    );
    assert!(
        !record(false).admits_the_empty(Kind::List),
        "a dict is no list"
    );
    assert!(refined(list.clone(), Constraint::MaxLen(1)).admits_the_empty(Kind::List));
    assert!(
        !refined(list, Constraint::MinLen(1)).admits_the_empty(Kind::List),
        "the bound leaves it out"
    );
    assert!(
        !refined(one, Constraint::MaxLen(1)).admits_the_empty(Kind::List),
        "the base leaves it out"
    );
}

/// The exact empty container is read three ways: held, refused, or unread.
///
/// The top holds it, and so does `Any` of at most zero. A complement negates
/// its inner answer, so `~{"a": int}` holds `{}`; a least length above zero
/// refuses it and a predicate leaves it unread; a union holds it where one
/// member does, and a meet refuses it where one member does. A
/// meet whose members each hold it is inhabited by it -- two set refinements,
/// and a length-zero dict beside the complement of a record requiring a key --
/// and one member left unread leaves the meet undecided.
#[test]
fn the_exact_empty_container_is_held_refused_or_unread() {
    let refined = |base: Schema, constraint: Constraint| Schema::Refine {
        base: Arc::new(base),
        constraints: vec![constraint].into(),
    };
    let not = |schema: Schema| Schema::Complement(Arc::new(schema));
    let ints = Schema::mapping(MapClause {
        key: Schema::Str,
        value: Schema::Int,
    });
    let requiring = Schema::record(
        vec![Field {
            name: "a".into(),
            schema: Schema::Int,
            required: true,
        }],
        Openness::Open,
    );
    let called = refined(
        Schema::set(Schema::Int),
        Constraint::Predicate(PredIx::new(0)),
    );
    assert_eq!(requiring.holds_the_exact_empty(Kind::Dict), Some(false));
    assert_eq!(
        not(requiring.clone()).holds_the_exact_empty(Kind::Dict),
        Some(true)
    );
    assert_eq!(
        refined(Schema::set(Schema::Int), Constraint::MinLen(1)).holds_the_exact_empty(Kind::Set),
        Some(false)
    );
    assert_eq!(called.holds_the_exact_empty(Kind::Set), None);
    assert_eq!(not(called.clone()).holds_the_exact_empty(Kind::Set), None);
    assert_eq!(
        refined(Schema::ANYTHING, Constraint::MaxLen(0)).holds_the_exact_empty(Kind::List),
        Some(true)
    );
    assert_eq!(Schema::Int.holds_the_exact_empty(Kind::Set), Some(false));
    assert_eq!(
        Schema::Union(vec![Schema::Int, called.clone(), Schema::set(Schema::Str)].into())
            .holds_the_exact_empty(Kind::Set),
        Some(true)
    );
    assert_eq!(
        Schema::Intersection(vec![called.clone(), Schema::Int].into())
            .holds_the_exact_empty(Kind::Set),
        Some(false)
    );
    let verdict = |members: Vec<Schema>| Schema::Intersection(members.into()).verdict();
    assert_eq!(
        verdict(vec![
            refined(Schema::set(Schema::Str), Constraint::MaxLen(0)),
            refined(Schema::set(Schema::ANYTHING), Constraint::MaxLen(1)),
        ]),
        Verdict::Inhabited
    );
    assert_eq!(
        verdict(vec![refined(ints, Constraint::MaxLen(0)), not(requiring)]),
        Verdict::Inhabited
    );
    assert_eq!(
        verdict(vec![
            refined(Schema::set(Schema::Str), Constraint::MaxLen(0)),
            called
        ]),
        Verdict::Unknown
    );
}

/// A refinement at most zero long is the empty container of its base's kind,
/// below every supertype holding that container; and a meet of members that
/// each hold it is inhabited by it, though the elements share nothing.
#[test]
fn the_empty_set_and_the_empty_dict_are_read_off_the_shapes() {
    let no_set = length_bounded(Schema::set(Schema::Int), &[Constraint::MaxLen(0)]);
    assert_eq!(
        under_lengths(&no_set, &Schema::set(Schema::Str), &NoLeafRelations),
        Relation::Holds
    );
    assert_ne!(
        under_lengths(&no_set, &Schema::frozen_set(Schema::Int), &NoLeafRelations),
        Relation::Holds,
        "another kind's empty container"
    );
    let no_dict = length_bounded(str_to_int(), &[Constraint::MaxLen(0)]);
    assert_eq!(
        under_lengths(
            &no_dict,
            &Schema::record(vec![field("a", Schema::Str, false)], Openness::Closed),
            &NoLeafRelations
        ),
        Relation::Holds
    );
    assert_ne!(
        under_lengths(
            &no_dict,
            &Schema::record(vec![field("a", Schema::Str, true)], Openness::Closed),
            &NoLeafRelations
        ),
        Relation::Holds,
        "a required field the empty dict lacks"
    );

    let met = Schema::meet([
        Schema::set(Schema::Literal(ConstIx::new(1))),
        length_bounded(Schema::set(Schema::Int), &[Constraint::MaxLen(1)]),
    ]);
    assert_eq!(met.verdict_under(&Kinded), Verdict::Inhabited);
    let maps = Schema::meet([
        Schema::record(vec![field("a", Schema::Int, false)], Openness::Closed),
        length_bounded(str_to_int(), &[Constraint::MaxLen(1)]),
    ]);
    assert_eq!(maps.verdict(), Verdict::Inhabited);
    let without = Schema::meet([
        Schema::set(Schema::Str),
        length_bounded(Schema::set(Schema::Int), &[Constraint::MinLen(1)]),
    ]);
    assert_ne!(
        without.verdict(),
        Verdict::Inhabited,
        "the bound leaves it out"
    );
}

/// A string between three and one long: a refinement the set representation
/// proves empty and the rules do not.
fn three_to_one_long() -> Schema {
    Schema::Refine {
        base: Arc::new(Schema::Str),
        constraints: vec![Constraint::MinLen(3), Constraint::MaxLen(1)].into(),
    }
}

/// The meet of a clause's items reads each once, a union holding another of them as a
/// branch dropped, whether it is written there or through its definition.
#[test]
fn a_clauses_items_are_met_once_each() {
    let values = Schema::union([Schema::Str, Schema::Int, Schema::Bytes]);
    let (reference, defs) = (Schema::Ref(DefIx::new(0)), [values.clone()]);
    let met = |items: &[&Schema]| super::readings::absorbed(items, &defs);
    assert_eq!(met(&[&Schema::Str, &Schema::Str]), Schema::Str);
    assert_eq!(met(&[&values, &values]), values);
    assert_eq!(met(&[&values, &Schema::Str, &values]), Schema::Str);
    assert_eq!(met(&[&reference, &Schema::Str]), Schema::Str);
    let apart = Schema::meet_within([values.clone(), Schema::Float], &defs);
    assert_eq!(met(&[&values, &Schema::Float, &values]), apart);
    assert_eq!(met(&[]), Schema::ANYTHING);
}

/// A question reads its definitions for whether each denotes a set once, and answers of any
/// schema what a walk through their bodies does: a predicate a reference reaches is found
/// under it, and another question reads its own definitions.
#[test]
fn a_schema_denotes_a_set_where_its_definitions_do() {
    let (one, other) = (Schema::Ref(DefIx::new(0)), Schema::Ref(DefIx::new(1)));
    let hidden = Schema::refine(Schema::Int, vec![Constraint::Predicate(PredIx::new(0))]);
    let list = |of: &Schema| Schema::list(SeqShape::homogeneous(of.clone()));
    let tables = [
        vec![],
        vec![list(&one)],
        vec![list(&one), list(&one)],
        vec![list(&other), Schema::union([hidden.clone(), list(&one)])],
        vec![list(&one), hidden.clone()],
    ];
    let schemas = [
        one.clone(),
        other.clone(),
        closed(vec![
            field("a", one.clone(), true),
            field("b", Schema::Int, true),
        ]),
        closed(vec![field("a", one, true), field("b", hidden, true)]),
        Schema::SelfRef(0),
        Schema::Int,
    ];
    let budget = Budget::new(DECISION_BUDGET);
    for defs in &tables {
        let cx = Cx::new(&NoLeafRelations, defs, &budget);
        for schema in schemas.iter().chain(&schemas) {
            assert_eq!(
                cx.denotes_a_set(schema),
                denotes_a_set_within(schema, &NoLeafRelations, defs),
                "{schema:?} under {defs:?}"
            );
            if !defs.is_empty() {
                let each_does = defs
                    .iter()
                    .all(|body| denotes_a_set_within(body, &NoLeafRelations, defs));
                assert_eq!(
                    EACH_DEFINITION_DENOTES_A_SET.get(),
                    (cx.query(), each_does),
                    "what the question read of {defs:?} is kept"
                );
            }
        }
    }
}

/// A query reads an emptiness once, keeps the answer under its own number, and
/// shares it with the parts of itself and with no other query.
///
/// The memo's claim is that an answer read back is the one a reading again
/// would give, so it is held to the query that read it: a part of the query
/// reads the same sets under the same number, and another query, which may read
/// another pool at the same addresses, has a number of its own.
#[test]
fn a_query_keeps_its_readings_to_itself() {
    let budget = Budget::new(DECISION_BUDGET);
    let first = Cx::new(&NoLeafRelations, &[], &budget);
    let schema = three_to_one_long();
    assert!(first.denotes_no_value(&schema));
    let held = |cx: &Cx<'_>| {
        READINGS.with(|readings| {
            readings
                .borrow()
                .get(&(cx.query(), Keyed(schema.clone())))
                .copied()
        })
    };
    assert_eq!(
        held(&first),
        Some(true),
        "the answer is held under the query"
    );
    let part = first.within_this_query(&budget);
    assert_eq!(
        part.query(),
        first.query(),
        "a part of the query shares its number"
    );
    assert_eq!(held(&part), Some(true));
    let second = Cx::new(&NoLeafRelations, &[], &budget);
    assert_ne!(
        second.query(),
        first.query(),
        "another query has a number of its own"
    );
    assert_eq!(held(&second), None, "and reads no answer of the first");
    assert!(second.denotes_no_value(&schema));
}

/// The memo is emptied when it holds its bound, and what it holds after is the
/// answer that found it full.
#[test]
fn the_readings_held_are_bounded() {
    READINGS.with(|readings| {
        let mut readings = readings.borrow_mut();
        readings.clear();
        for query in 0..READINGS_HELD {
            readings.insert((u64::MAX - query as u64, Keyed(Schema::Int)), false);
        }
    });
    let budget = Budget::new(DECISION_BUDGET);
    let cx = Cx::new(&NoLeafRelations, &[], &budget);
    assert!(cx.denotes_no_value(&three_to_one_long()));
    assert_eq!(READINGS.with(|readings| readings.borrow().len()), 1);
}

/// A narrowed meet's verdict is held for the query that read it with nothing
/// assumed, where it is decided or no bound stopped the reading, and read back
/// for no step; a reading a bound stopped, or one read under a goal or a
/// definition being resolved, is held nowhere, and under a narrowed question,
/// which lends none, a decided one is held. `object & (~object | {tag: int})`
/// narrows to an inhabited record, and `int & (~int | odd)` to the integers a
/// predicate keeps, an `Unknown` no bound stopped.
// THEORY: a-memo-is-revertible-or-absent
#[test]
fn a_narrowed_meet_is_held_where_it_rests_on_nothing() {
    use super::emptiness::{ReadFor, VERDICTS, narrowed_by_its_members};
    let object = open(Vec::new());
    let guarded = [
        object.clone(),
        Schema::union([
            object.complement(),
            open(vec![field("tag", Schema::Int, true)]),
        ]),
    ];
    let odd = Schema::Refine {
        base: Arc::new(Schema::Int),
        constraints: vec![Constraint::Predicate(PredIx::new(0))].into(),
    };
    let predicate = [Schema::Int, Schema::union([Schema::Int.complement(), odd])];
    let held = |members: &[Schema], cx: &Cx<'_>| {
        let narrowed = narrowed_meet(members, cx, ReadFor::Emptiness).expect("the guard narrows");
        VERDICTS.with_borrow(|held| {
            held.get(&(cx.query(), Keyed(narrowed)))
                .map(|&(verdict, _)| verdict)
        })
    };
    for (members, verdict) in [
        (&guarded, Verdict::Inhabited),
        (&predicate, Verdict::Unknown),
    ] {
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&NoLeafRelations, &[], &budget);
        assert_eq!(narrowed_by_its_members(members, &mut cx), Some(verdict));
        assert_eq!(held(members, &cx), Some(verdict), "held for the query");
        let left = budget.left();
        assert_eq!(narrowed_by_its_members(members, &mut cx), Some(verdict));
        assert_eq!(budget.left(), left, "read back for no step");
    }
    let none = Budget::new(0);
    let mut spent = Cx::new(&NoLeafRelations, &[], &none);
    assert_eq!(
        narrowed_by_its_members(&guarded, &mut spent),
        Some(Verdict::Unknown)
    );
    assert_eq!(held(&guarded, &spent), None, "a bound stopped it");
    let assuming = |assume: &dyn Fn(&mut Cx<'_>)| {
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&NoLeafRelations, &[], &budget);
        assume(&mut cx);
        let verdict = narrowed_by_its_members(&guarded, &mut cx);
        (verdict, held(&guarded, &cx))
    };
    let decided = (Some(Verdict::Inhabited), None);
    assert_eq!(
        assuming(&|cx| cx.opening().trail.push((Schema::Int, Schema::Str))),
        decided,
        "a goal assumed"
    );
    assert_eq!(
        assuming(&|cx| cx.opening().visiting.push(DefIx::new(0))),
        decided,
        "a definition being resolved"
    );
    let narrowing = Cell::new(None);
    assert_eq!(
        assuming(&|cx| narrowing.set(Some(Narrowing::open(cx.query())))),
        (Some(Verdict::Inhabited), Some(Verdict::Inhabited)),
        "a narrowed question open"
    );
    drop(narrowing);
    assert_eq!(NARROWING.with(Cell::get), 0);
}

/// Under a meet open for the query's budget, a verdict is held where it is
/// decided and its reading met no meet open before it began, and only a
/// decided one is read back there. `chain = None | {"next": chain}` met with
/// `{"next": {"next": None}}` holds that record, and is held beside another
/// meet open; with its own goal open before it is read, it meets that goal
/// again and reads it as empty, the hypothesis, and is held nowhere. Two
/// chains written link first meet each other again inside their own reading,
/// a hypothesis that reading settles, and their meet is held. `int & odd` is
/// an `Unknown` no bound stopped, held with nothing open and not under the
/// open meet. Planted, a decided verdict is read back under the open meet and
/// an `Unknown` is read again.
// THEORY: a-memo-is-revertible-or-absent
#[test]
fn a_meet_read_under_an_open_one_is_held_where_it_met_none_again() {
    use super::emptiness::{OpenMeet, ReadBack, VERDICTS, held_verdict};
    let chain = Schema::Ref(DefIx::new(0));
    let defs = vec![Schema::union([
        Schema::NoneType,
        closed(vec![field("next", chain.clone(), true)]),
    ])];
    let next = |schema: Schema| closed(vec![field("next", schema, true)]);
    let members = vec![chain, next(next(Schema::NoneType))];
    let meet = Schema::Intersection(members.clone().into());
    let odd = Schema::Intersection(
        vec![
            Schema::Int,
            Schema::Refine {
                base: Arc::new(Schema::Int),
                constraints: vec![Constraint::Predicate(PredIx::new(0))].into(),
            },
        ]
        .into(),
    );
    let read_planted = |schema: &Schema, open: Option<Vec<Schema>>, planted: Option<Verdict>| {
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&NoLeafRelations, &defs, &budget);
        let _open = open.map(|goal| OpenMeet::open(&budget, goal).expect("opened"));
        // The meet stands open above a constructor, as a path below it reads it.
        let _crossing = super::goal_tests::goals::crossing();
        if let Some(planted) = planted {
            VERDICTS.with_borrow_mut(|held| {
                held.insert((cx.query(), Keyed(schema.clone())), (planted, 0));
            });
        }
        let verdict = held_verdict(schema.clone(), ReadBack::Spared, &mut cx);
        let held = VERDICTS.with_borrow(|held| {
            held.get(&(cx.query(), Keyed(schema.clone())))
                .map(|&(verdict, _)| verdict)
        });
        (verdict, held)
    };
    let read = |schema: &Schema, open: Option<Vec<Schema>>| read_planted(schema, open, None);
    let inhabited = Some(Verdict::Inhabited);
    assert_eq!(read(&meet, None), (Verdict::Inhabited, inhabited));
    assert_eq!(
        read(&meet, Some(vec![Schema::Int])),
        (Verdict::Inhabited, inhabited),
        "another meet open"
    );
    let mut goal = members;
    goal.sort();
    assert_eq!(
        read(&meet, Some(goal)),
        (Verdict::Empty, None),
        "its own goal open"
    );
    assert_eq!(read(&odd, None), (Verdict::Unknown, Some(Verdict::Unknown)));
    assert_eq!(
        read(&odd, Some(vec![Schema::Int])),
        (Verdict::Unknown, None),
        "an Unknown under the open meet"
    );
    assert_eq!(
        read_planted(&meet, Some(vec![Schema::Int]), Some(Verdict::Empty)).0,
        Verdict::Empty,
        "a decided verdict read back"
    );
    assert_eq!(
        read_planted(&meet, Some(vec![Schema::Int]), Some(Verdict::Unknown)).0,
        Verdict::Inhabited,
        "an Unknown read again"
    );
    // `link = {"next": link} | None` and `tie = {"next": tie} | None`, each
    // written link first: their meet unfolds `link`, meets `{"next": link}`
    // with `tie`, unfolds `tie`, and meets the two again at the key, the goal
    // the reading opened; the `None` branch then holds the value.
    let (link, tie) = (Schema::Ref(DefIx::new(0)), Schema::Ref(DefIx::new(1)));
    let chained = |at: &Schema| {
        Schema::Union(
            vec![
                closed(vec![field("next", at.clone(), true)]),
                Schema::NoneType,
            ]
            .into(),
        )
    };
    let defs = vec![chained(&link), chained(&tie)];
    let ties = Schema::Intersection(vec![link, tie].into());
    let budget = Budget::new(DECISION_BUDGET);
    let mut cx = Cx::new(&NoLeafRelations, &defs, &budget);
    let _open = OpenMeet::open(&budget, vec![Schema::Int]).expect("opened");
    assert_eq!(
        held_verdict(ties.clone(), ReadBack::Spared, &mut cx),
        Verdict::Inhabited
    );
    assert_eq!(
        VERDICTS.with_borrow(|held| held.get(&(cx.query(), Keyed(ties))).map(|&(v, _)| v)),
        Some(Verdict::Inhabited),
        "a meet met again inside its own reading"
    );
}

/// The meets open are counted, and a reading says whether it met again one open before
/// it: one it opened itself is its own to settle.
// THEORY: a-memo-is-revertible-or-absent
#[test]
fn the_meets_open_are_counted() {
    use super::emptiness::OpenMeet;
    let budget = Budget::new(DECISION_BUDGET);
    let open = |schema: Schema| OpenMeet::open(&budget, vec![schema]);
    let twice = |schema: Schema| {
        let ((), met_again) = OpenMeet::reading(|| {
            let _below = super::goal_tests::goals::crossing();
            let _first = open(schema.clone());
            let _further = super::goal_tests::goals::crossing();
            assert!(open(schema.clone()).is_none(), "open already");
        });
        met_again
    };
    assert_eq!(OpenMeet::open_now(), 0);
    assert!(!twice(Schema::Int), "its own, with none open before it");
    let _one = open(Schema::Int).expect("opened");
    assert_eq!(OpenMeet::open_now(), 1);
    assert!(!twice(Schema::Str), "its own, past the one open");
    let _two = open(Schema::Str).expect("opened");
    assert_eq!(OpenMeet::open_now(), 2);
    assert!(
        twice(Schema::Int) && twice(Schema::Str),
        "each open before it"
    );
    assert!(!twice(Schema::Bytes));
}

/// The narrowed meets held are emptied at the readings' bound, and what is
/// held after is the verdict that found the table full; below the bound, a
/// second verdict is held beside the first.
#[test]
fn the_narrowed_meets_held_are_bounded() {
    use super::emptiness::{VERDICTS, narrowed_by_its_members};
    let budget = Budget::new(DECISION_BUDGET);
    let mut cx = Cx::new(&NoLeafRelations, &[], &budget);
    let held = || VERDICTS.with_borrow(std::collections::HashMap::len);
    let _bool = narrowed_by_its_members(&guarded_by_a_tag(Schema::Bool), &mut cx);
    assert_eq!(held(), 1);
    VERDICTS.with_borrow_mut(|held| {
        for at in 1..READINGS_HELD {
            let key = (cx.query(), Keyed(Schema::Ref(DefIx::new(at))));
            held.insert(key, (Verdict::Unknown, 0));
        }
    });
    let _int = narrowed_by_its_members(&guarded_by_a_tag(Schema::Int), &mut cx);
    assert_eq!(held(), 1, "emptied");
    let _str = narrowed_by_its_members(&guarded_by_a_tag(Schema::Str), &mut cx);
    assert_eq!(held(), 2, "held beside");
}

/// The verdicts held are one query's: another's first starts the table over, so a question
/// spares the steps it would asked alone, whatever was asked before it.
#[test]
fn the_verdicts_held_are_one_querys() {
    use super::emptiness::{VERDICTS, narrowed_by_its_members};
    let held = || VERDICTS.with_borrow(std::collections::HashMap::len);
    let budget = Budget::new(DECISION_BUDGET);
    for _ in 0..2 {
        let mut cx = Cx::new(&NoLeafRelations, &[], &budget);
        for (at, tag) in [Schema::Int, Schema::Str].into_iter().enumerate() {
            let _read = narrowed_by_its_members(&guarded_by_a_tag(tag), &mut cx);
            assert_eq!(held(), at + 1);
        }
    }
}

/// `object & (~object | {tag: t})`, which narrows to the record.
fn guarded_by_a_tag(tag: Schema) -> [Schema; 2] {
    let object = open(Vec::new());
    let record = open(vec![field("tag", tag, true)]);
    [object.clone(), Schema::union([object.complement(), record])]
}

/// The meet a pair builds to ask whether the two share a value is held for the
/// query that read it with nothing assumed, with the steps its reading spent,
/// and read back for those steps, which a reading of it spends now
/// ([`emptiness::ReadBack::AsRead`]); where fewer are left, it is read again. Read under a hypothesis it
/// is held nowhere. Two open records naming different fields share the record
/// carrying both, a meet the kinds leave open, and an odd integer beside `int`
/// is an `Unknown` no bound stopped.
// THEORY: a-memo-is-revertible-or-absent
#[test]
fn a_pairs_meet_is_held_where_it_rests_on_nothing() {
    use super::emptiness::VERDICTS;
    let odd = Schema::Refine {
        base: Arc::new(Schema::Int),
        constraints: vec![Constraint::Predicate(PredIx::new(0))].into(),
    };
    let records = (
        open(vec![field("a", Schema::Int, true)]),
        open(vec![field("b", Schema::Str, true)]),
    );
    let key = |pair: &(Schema, Schema), cx: &Cx<'_>| {
        let meet = Schema::meet_within([pair.0.clone(), pair.1.clone()], cx.defs);
        (cx.query(), Keyed(meet))
    };
    let held = |pair: &(Schema, Schema), cx: &Cx<'_>| {
        VERDICTS.with_borrow(|held| held.get(&key(pair, cx)).copied())
    };
    for (pair, verdict) in [
        (&records, Verdict::Inhabited),
        (&(odd, Schema::Int), Verdict::Unknown),
    ] {
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&NoLeafRelations, &[], &budget);
        assert_eq!(pair.0.verdict_beside(&pair.1, &mut cx), verdict);
        let spent = DECISION_BUDGET - budget.left();
        assert!(spent > 0);
        assert_eq!(
            held(pair, &cx),
            Some((verdict, spent)),
            "held for the query"
        );
        let left = budget.left();
        assert_eq!(pair.0.verdict_beside(&pair.1, &mut cx), verdict);
        assert_eq!(
            left - budget.left(),
            spent,
            "read back for the steps it spent"
        );
    }
    // A held verdict is what is read back, for the steps held beside it, and
    // one asking more steps than are left is read again: planted with a
    // verdict the reading does not give, the two are told apart.
    let plant = |steps: u32| {
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&NoLeafRelations, &[], &budget);
        let planted = key(&records, &cx);
        VERDICTS.with_borrow_mut(|held| held.insert(planted, (Verdict::Empty, steps)));
        let verdict = records.0.verdict_beside(&records.1, &mut cx);
        (verdict, DECISION_BUDGET - budget.left())
    };
    assert_eq!(plant(7), (Verdict::Empty, 7), "read back");
    assert_eq!(plant(u32::MAX).0, Verdict::Inhabited, "read again");
    let budget = Budget::new(DECISION_BUDGET);
    let mut cx = Cx::new(&NoLeafRelations, &[], &budget);
    cx.opening().trail.push((Schema::Int, Schema::Str));
    assert_eq!(
        records.0.verdict_beside(&records.1, &mut cx),
        Verdict::Inhabited
    );
    assert_eq!(held(&records, &cx), None, "a goal assumed");
}

proptest! {
    #![proptest_config(ProptestConfig {
        max_shrink_time: 2_000,
        ..ProptestConfig::default()
    })]

    /// The decision is fuel, and what it decides is monotone in its steps only
    /// where no bound stopped it. A drawn pair asked of both deciders, as the
    /// public relation asks them, under a budget of 8 to 8,192 steps and under
    /// twice that: a query no bound stopped, which ended with steps left, took
    /// no path that turns on the steps, so with more it asks the same goals,
    /// answers alike and spends alike. One a bound stopped may answer otherwise
    /// with more steps, and both answers stand: neither proves what the other
    /// refutes.
    // THEORY: the-decision-is-fuel
    #[test]
    fn a_query_no_bound_stopped_answers_alike_with_more_steps(
        a in crate::laws::decidable_schema(),
        b in crate::laws::decidable_schema(),
        scale in 3u32..=13,
    ) {
        let _allowance = crate::descr::budget::law();
        let ask = |steps: u32| {
            let budget = Budget::new(steps);
            let met = bounds_met();
            let mut cx = Cx::new(&NoLeafRelations, &[], &budget);
            let answer = a
                .is_subtype_rec(&b, &mut cx)
                .or_else(|| a.decided_by_sets(&b, &mut cx, true));
            (answer, steps - budget.left(), budget.left(), bounds_met() != met)
        };
        let steps = 1 << scale;
        let (answer, spent, left, stopped) = ask(steps);
        let (more, spent_more, _, _) = ask(2 * steps);
        prop_assert!(
            !matches!(
                (answer, more),
                (Relation::Holds, Relation::Fails) | (Relation::Fails, Relation::Holds)
            ),
            "{answer:?} at {steps} steps, {more:?} at twice that"
        );
        if !stopped && left > 0 {
            prop_assert_eq!((answer, spent), (more, spent_more));
        }
    }
}

proptest! {
    /// A meet read back from the memo is what a reading of it gives now, in
    /// its verdict and in the steps it spends, over drawn pairs: the read-back
    /// charges the steps a reading spends now ([`emptiness::ReadBack::AsRead`]),
    /// and no drawn reading comes near the steps where a path turns on what is
    /// left, so the two spend alike exactly. About four drawn pairs in ten
    /// reach the memo; a narrowed meet held below a pair's meet,
    /// which the charge subtracts, is
    /// `a_meet_read_back_spends_what_a_reading_of_it_spends_now`'s to hold.
    // THEORY: a-memo-is-revertible-or-absent, a-memo-is-charged-as-read
    #[test]
    fn a_meet_read_back_is_a_reading_of_it(
        a in crate::laws::decidable_schema(),
        b in crate::laws::decidable_schema(),
    ) {
        use super::emptiness::VERDICTS;
        // Emptied first, so a table filled by earlier cases is not emptied
        // between the two readings compared, which would read again what the
        // first reading held below the meet.
        VERDICTS.with_borrow_mut(std::collections::HashMap::clear);
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&NoLeafRelations, &[], &budget);
        let first = a.verdict_beside(&b, &mut cx);
        let left = budget.left();
        let back = a.verdict_beside(&b, &mut cx);
        let read_back = left - budget.left();
        let meet = (cx.query(), Keyed(Schema::meet_within([a.clone(), b.clone()], cx.defs)));
        VERDICTS.with_borrow_mut(|held| held.remove(&meet));
        let left = budget.left();
        let again = a.verdict_beside(&b, &mut cx);
        let read_again = left - budget.left();
        prop_assert_eq!((first, back), (again, again));
        prop_assert_eq!(read_back, read_again);
    }
}

/// A meet held to be read back as read spends what a reading of it spends
/// now: its reading's steps less those of the narrowed meet held under it,
/// which a reading now reads back for none. `object` beside `~object | {tag:
/// int}` is a guarded record, whose meet is read through its narrowing.
// THEORY: a-memo-is-revertible-or-absent, a-memo-is-charged-as-read
#[test]
fn a_meet_read_back_spends_what_a_reading_of_it_spends_now() {
    use super::emptiness::VERDICTS;
    let object = open(Vec::new());
    let guard = Schema::union([
        object.clone().complement(),
        open(vec![field("tag", Schema::Int, true)]),
    ]);
    let budget = Budget::new(DECISION_BUDGET);
    let mut cx = Cx::new(&NoLeafRelations, &[], &budget);
    let verdict = object.verdict_beside(&guard, &mut cx);
    let total = DECISION_BUDGET - budget.left();
    let meet = (
        cx.query(),
        Keyed(Schema::meet_within(
            [object.clone(), guard.clone()],
            cx.defs,
        )),
    );
    let (held, spent) = VERDICTS
        .with_borrow(|held| held.get(&meet).copied())
        .expect("held for the query");
    assert_eq!(held, verdict);
    assert!(
        spent < total,
        "the narrowed meet's steps are not charged again"
    );
    VERDICTS.with_borrow_mut(|held| held.remove(&meet));
    let left = budget.left();
    assert_eq!(object.verdict_beside(&guard, &mut cx), verdict);
    assert_eq!(left - budget.left(), spent, "what a reading spends now");
    // Read again where the first reading spared steps before it began, it is
    // held for what it spent: the steps spared under it are those that moved
    // while it read, here none.
    assert_eq!(
        VERDICTS.with_borrow(|held| held.get(&meet).copied()),
        Some((verdict, spent)),
        "held again for what it spent"
    );
}

/// A reading run on a part of the steps left holds its goals where it would outside it: the
/// steps a cap withholds are not steps the question spent. `~frozenset[float]` beside
/// `frozenset[float]` or a value a predicate admits is distributed under such a cap a few
/// steps into a question. With its goals held there, the meet is charged thirteen steps where a
/// reading of it spends seven.
// THEORY: a-memo-is-revertible-or-absent, a-memo-is-charged-as-read
#[test]
fn a_cap_is_not_steps_spent() {
    use super::emptiness::VERDICTS;
    let budget = Budget::new(DECISION_BUDGET);
    let mut cx = Cx::new(&NoLeafRelations, &[], &budget);
    for past in [false, true] {
        while past && !cx.holds_goals() {
            assert!(spend(&budget));
        }
        for cap in [1, HELD_AFTER, DECISION_BUDGET] {
            assert_eq!(cx.within(cap, |cx| cx.holds_goals()), past, "{cap}");
        }
        assert_eq!(cx.holds_goals(), past, "and after it");
    }
    let mut further = Cx::asked_further(&NoLeafRelations, &[], &budget);
    assert!(further.within(1, |cx| cx.holds_goals()));

    let floats = Schema::frozen_set(Schema::Float);
    let ruled = Schema::refine(Schema::ANY, vec![Constraint::Predicate(PredIx::new(0))]);
    let (apart, either) = (
        floats.clone().complement(),
        Schema::Union(vec![floats, ruled].into()),
    );
    let budget = Budget::new(DECISION_BUDGET);
    let mut cx = Cx::new(&NoLeafRelations, &[], &budget);
    let mut spent = || {
        let left = budget.left();
        assert_eq!(apart.verdict_beside(&either, &mut cx), Verdict::Unknown);
        left - budget.left()
    };
    let (_first, read_back) = (spent(), spent());
    VERDICTS.with_borrow_mut(|held| {
        held.retain(|(_, meet), _| {
            !matches!(&meet.0, Schema::Intersection(parts) if parts.contains(&either))
        });
    });
    assert_eq!(spent(), read_back);
}

/// A reading stopped at a bound is counted wherever it stops: a step refused,
/// a level refused, the parts left unread for want of a step, and the members
/// of a union left unasked for want of one, counted beside what its first
/// member's own refusal counts. A step spent is no stop.
#[test]
fn every_stop_at_a_bound_is_counted() {
    let moved = |stop: &dyn Fn()| {
        let before = bounds_met();
        stop();
        bounds_met() - before
    };
    assert_eq!(
        moved(&|| {
            let _spent = spend(&Budget::new(1));
        }),
        0,
        "a step spent"
    );
    assert_eq!(
        moved(&|| {
            let _refused = spend(&Budget::new(0));
        }),
        1,
        "a step refused"
    );
    let deep = Budget::new(DECISION_BUDGET);
    deep.depth.set(MAX_DECISION_DEPTH);
    assert_eq!(
        moved(&|| descending(&deep, (), || ())),
        1,
        "a level refused"
    );
    let none = Budget::new(0);
    let parts = || {
        let mut cx = Cx::new(&NoLeafRelations, &[], &none);
        let _answer = Schema::Int.decided_by_parts(&Schema::Str, &mut cx, false);
    };
    assert_eq!(moved(&parts), 1, "the parts unread");
    let odd = |index| Schema::Refine {
        base: Arc::new(Schema::Int),
        constraints: vec![Constraint::Predicate(PredIx::new(index))].into(),
    };
    let alone = || {
        let mut cx = Cx::new(&NoLeafRelations, &[], &none);
        let _answer = odd(0).is_subtype_rec(&Schema::Str, &mut cx);
    };
    let members = [odd(0), odd(1)];
    let union = Schema::union(members.clone());
    let unasked = || {
        let mut cx = Cx::new(&NoLeafRelations, &[], &none);
        let _answer = union.union_below(&members, &Schema::Str, &mut cx);
    };
    assert_eq!(moved(&unasked), moved(&alone) + 1, "the members unasked");
}

/// A reading run within a cap spends no more than the cap, and the query is
/// charged what it spent: the steps left after it are the steps left before it
/// less those, whatever the cap was.
#[test]
fn a_capped_reading_is_charged_to_the_query() {
    let budget = Budget::new(100);
    let left_inside = budget.within(10, || {
        for _ in 0..25 {
            spend(&budget);
        }
        budget.left()
    });
    assert_eq!(left_inside, 0, "the reading stops at its cap");
    assert_eq!(budget.left(), 90);
    let short = Budget::new(4);
    short.within(10, || spend(&short));
    assert_eq!(short.left(), 3, "a cap past what is left caps nothing");
}

/// A complement of a union is the meet of its branches' complements, whatever
/// the supertype: `¬(¬(M ∩ ¬N) ∪ S)` is `M ∩ ¬N ∩ ¬S`, below the dicts by `M`
/// and outside the words, where no other reading places the complement of the
/// union against either.
#[test]
fn a_complemented_union_is_asked_as_the_meet_of_its_branches_complements() {
    let not = |schema: Schema| Schema::Complement(Arc::new(schema));
    let words_to = |value: Schema| {
        Schema::mapping(MapClause {
            key: Schema::Str,
            value,
        })
    };
    let dicts = Schema::mapping(MapClause {
        key: Schema::ANYTHING,
        value: Schema::ANYTHING,
    });
    let no_bytes = Schema::Intersection(
        vec![words_to(not(Schema::Bytes)), not(words_to(Schema::Bytes))].into(),
    );
    let pushed_in = not(Schema::Union(
        vec![not(no_bytes), words_to(Schema::Str)].into(),
    ));
    let relation = |sup: &Schema| pushed_in.subtype_relation_under(sup, &NoLeafRelations, &[]);
    assert_eq!(relation(&dicts), Relation::Holds);
    assert_eq!(relation(&Schema::Str), Relation::Fails);
}

// THEORY: subtyping-is-inclusion
/// The relation and `is_empty` read alike at the root: a meet read empty by
/// the relation of its members below the set its one complement takes out, a
/// complement read empty as the universe below its inner set, and a subject
/// below a table of constants whose meet with the table's complement is read
/// empty. The draws are the laws' (`what_is_read_empty_bounds_the_relation`,
/// `below_nothing_exactly_where_read_empty`), with no oracle to kind the
/// constants.
#[test]
fn a_meet_read_empty_at_the_root_bounds_the_relation() {
    let constant = |at: usize| Schema::Literal(ConstIx::new(at));
    let relation =
        |sub: &Schema, sup: &Schema| sub.subtype_relation_under(sup, &NoLeafRelations, &[]);
    let none_and_zero = Schema::Intersection(
        vec![
            Schema::Intersection(vec![Schema::NoneType, constant(0)].into()),
            Schema::Complement(Arc::new(Schema::Union(
                vec![constant(0), constant(1)].into(),
            ))),
        ]
        .into(),
    );
    assert!(
        Schema::meet_within([none_and_zero.clone(), Schema::NoneType], &[])
            .is_empty_with(&NoLeafRelations, &[])
    );
    assert_eq!(
        relation(&none_and_zero, &Schema::NoneType.complement()),
        Relation::Holds
    );
    let empty = Schema::meet([
        constant(1),
        constant(2),
        Schema::union([constant(0), constant(2), constant(3)]).complement(),
    ]);
    assert!(empty.is_empty_with(&NoLeafRelations, &[]));
    let list = Schema::list(SeqShape::homogeneous(Schema::union([
        constant(1),
        constant(3),
    ])));
    assert_eq!(relation(&empty, &list), Relation::Holds);
    assert_eq!(
        relation(&Schema::ANYTHING, &empty.clone().complement()),
        Relation::Holds
    );
    // Below a table of constants, a subject whose meet with the table's
    // complement is read empty: `None ∧ (int ∪ 1)` below `1`.
    let none_or_one = Schema::meet([Schema::NoneType, Schema::union([Schema::Int, constant(1)])]);
    assert!(
        Schema::meet_within([none_or_one.clone(), constant(1).complement()], &[])
            .is_empty_with(&NoLeafRelations, &[])
    );
    assert_eq!(relation(&none_or_one, &constant(1)), Relation::Holds);
    // A complement whose inner set holds every value, the complement of an
    // empty meet among its branches: empty to `is_empty`, below `nothing` and
    // below every supertype, as `anything` is below its complement.
    let tuple_of = |item: Schema| Schema::tuple(SeqShape::fixed([item]));
    let no_value = Schema::Complement(Arc::new(Schema::Union(
        vec![
            constant(0),
            Schema::Complement(Arc::new(Schema::Intersection(
                vec![tuple_of(Schema::Int), tuple_of(Schema::Str)].into(),
            ))),
        ]
        .into(),
    )));
    assert!(no_value.is_empty_with(&NoLeafRelations, &[]));
    assert_eq!(relation(&no_value, &Schema::Nothing), Relation::Holds);
    assert_eq!(relation(&no_value, &Schema::NoneType), Relation::Holds);
    assert_eq!(
        relation(&Schema::ANYTHING, &no_value.clone().complement()),
        Relation::Holds
    );
}

/// Below `nothing`, a meet holding one complement is asked as the relation it
/// is: `R ∩ ¬I` holds no value exactly where `R ⊆ I`, and a value of `R`
/// outside `I` is a value of the meet. Asked of the respelling itself, so a
/// reading of the meet elsewhere that answers first stands in for neither
/// answer: `int ∩ ¬(int ∪ str)` is below `nothing`, and `int ∩ ¬str` is refuted
/// there, on an integer.
#[test]
fn a_meet_below_nothing_is_asked_below_the_set_it_complements() {
    let budget = Budget::new(DECISION_BUDGET);
    let cx = Cx::new(&NoLeafRelations, &[], &budget);
    let meet = |inner: Schema| {
        Schema::Intersection(vec![Schema::Int, Schema::Complement(Arc::new(inner))].into())
    };
    let below_nothing = |subject: &Schema| subject.decided_as_respelled(&Schema::Nothing, &cx);
    assert_eq!(
        below_nothing(&meet(Schema::union([Schema::Int, Schema::Str]))),
        Relation::Holds
    );
    assert_eq!(below_nothing(&meet(Schema::Str)), Relation::Fails);
}

// THEORY: an-opaque-part-has-two-bounds
/// A complement of a set a class or a predicate stands in is read at the least the set
/// holds, each of them taking nothing: `[]` is a list of `C` whatever `C` is, and an `int`
/// one of `int | C`, so beside the complement neither leaves a value, and `is_empty`, the
/// relation below `nothing` and `anything` below the complement say so. What only the
/// class answering its two occurrences alike would empty is left open, `C ∩ ¬C` and an
/// `int` beside `¬(C ∪ ¬C)`, and so is a meet with a value outside the least of the set,
/// which the class may take.
#[test]
fn a_complement_of_a_callback_is_read_at_the_least_it_holds() {
    let class = || Schema::Instance(ClassIx::new(0));
    let ruled = Schema::refine(Schema::Str, vec![Constraint::Predicate(PredIx::new(0))]);
    let list = |item: Schema| Schema::list(SeqShape::homogeneous(item));
    let either = |a: Schema, b: Schema| Schema::Union(vec![a, b].into());
    let excluded_middle = either(class(), Schema::Complement(Arc::new(class())));
    let relation = |subject: &Schema, other: &Schema| {
        subject.subtype_relation_under(other, &NoLeafRelations, &[])
    };
    for (rest, inner, empty) in [
        (list(Schema::Nothing), list(class()), true),
        (list(Schema::Int), list(either(Schema::Int, class())), true),
        (
            list(Schema::Int),
            list(either(Schema::Int, ruled.clone())),
            true,
        ),
        (class(), class(), false),
        (ruled.clone(), ruled, false),
        (list(class()), list(class()), false),
        (Schema::Int, excluded_middle, false),
        (list(Schema::Int), list(class()), false),
    ] {
        let complement = Schema::Complement(Arc::new(inner));
        let meet = Schema::Intersection(vec![rest, complement].into());
        let expected = if empty {
            Relation::Holds
        } else {
            Relation::Unknown
        };
        assert_eq!(meet.is_empty_with(&NoLeafRelations, &[]), empty, "{meet:?}");
        assert_eq!(relation(&meet, &Schema::Nothing), expected, "{meet:?}");
        let outside = relation(&Schema::ANYTHING, &meet.clone().complement());
        assert_eq!(outside, expected, "{meet:?}");
    }
    // So the pair is proved wherever its difference is, where no rule reads the bound.
    let at_most = |item: Schema| Schema::refine(list(item), vec![Constraint::MaxLen(3)]);
    let none = Schema::list(SeqShape::fixed(Vec::<Schema>::new()));
    assert_eq!(relation(&none, &at_most(class())), Relation::Holds);
    let of_two = Schema::list(SeqShape::fixed(vec![Schema::Int, Schema::Int]));
    let either = either(Schema::Int, class());
    assert_eq!(relation(&of_two, &at_most(either)), Relation::Holds);
    assert_eq!(relation(&of_two, &at_most(class())), Relation::Unknown);
}

// THEORY: a-sequence-splits-across-a-union
/// The branches of a union that agree in every part but one are one branch holding the
/// union of what they hold there: at a field, a position, an attribute, a conjunct and a
/// refinement's base, a class whose `isinstance` is code among them.
#[test]
fn branches_apart_in_one_part_are_joined_there() {
    let shapes = shapes_holding_a_part();
    let opaque = Schema::Instance(ClassIx::new(1));
    for (name, held) in &shapes {
        for (one, other) in [
            (Schema::Int, Schema::Str),
            (opaque.clone(), Schema::Bytes),
            (Schema::Int, opaque.clone().complement()),
        ] {
            let both = Schema::union([one.clone(), other.clone()]);
            let branches = [held(one.clone()), held(other.clone())];
            assert!(two_hold_parts(&branches), "{name}");
            assert_eq!(
                joined_at_a_part(&branches, &[]),
                Some(vec![held(both.clone())]),
                "{name}"
            );
            assert!(splits_at_a_part(&held(both), &branches), "{name}");
            // Each in turn, the third with what the first two are, and past a branch that
            // joins none of them.
            let third = held(Schema::NoneType);
            let beside = Schema::set(Schema::Int);
            for (branches, left) in [
                (
                    vec![held(one.clone()), third.clone(), held(other.clone())],
                    1,
                ),
                (vec![held(one), beside.clone(), held(other), beside], 3),
            ] {
                let joined = joined_at_a_part(&branches, &[]);
                assert_eq!(joined.map(|joined| joined.len()), Some(left), "{name}");
            }
            assert!(!two_hold_parts(&[
                third.clone(),
                Schema::Int,
                Schema::NoneType
            ]));
            assert_eq!(joined_at_a_part(&[third], &[]), None, "{name}");
        }
    }
}

/// Holds that the two branches of each pair join at no part, in either order.
fn assert_joined_nowhere(pairs: Vec<[Schema; 2]>) {
    for branches in pairs {
        assert_eq!(joined_at_a_part(&branches, &[]), None, "{branches:?}");
        let [one, other] = &branches;
        for (one, other) in [(one, other), (other, one), (one, one)] {
            assert_eq!(the_part_apart(one, other), None, "{one:?} and {other:?}");
        }
    }
}

// THEORY: a-sequence-splits-across-a-union
/// Sequences and sets join at no part a value repeats, and at none of two they are apart
/// in: `[1, "a"]` is in `list[int | str]` and in neither of the two lists.
#[test]
fn branches_apart_elsewhere_are_not_joined() {
    let int = || Schema::Int;
    let text = || Schema::Str;
    let lists = |item: Schema| Schema::list(SeqShape::homogeneous(item));
    let list = |items: Vec<Schema>| Schema::list(SeqShape::fixed(items));
    let ahead = |first: Schema, tail: Schema| {
        Schema::list(SeqShape {
            prefix: vec![first].into(),
            tail: Some(tail.into()),
        })
    };
    let least = |base: Schema, n| Schema::refine(base, vec![Constraint::MinLen(n)]);
    assert_joined_nowhere(vec![
        [lists(int()), lists(text())],
        [Schema::set(int()), Schema::set(text())],
        [ahead(int(), int()), ahead(int(), text())],
        [ahead(int(), int()), ahead(text(), text())],
        [list(vec![int()]), Schema::tuple(SeqShape::fixed([text()]))],
        [list(vec![int()]), list(vec![int(), text()])],
        [list(vec![int()]), list(vec![text(), int()])],
        [least(lists(int()), 1), least(lists(text()), 2)],
        [int(), text()],
    ]);
    // A subject one branch is apart from at one part, and another at another, is not split.
    let pair = |one: Schema, two: Schema| Schema::tuple(SeqShape::fixed([one, two]));
    let either = Schema::union([int(), text()]);
    let subject = pair(either.clone(), either.clone());
    let crossed = [pair(int(), either.clone()), pair(either, text())];
    assert!(!splits_at_a_part(&subject, &crossed));
    assert_eq!(
        subject.subtype_relation_under(&Schema::union(crossed), &NoLeafRelations, &[]),
        Relation::Fails
    );
}

// THEORY: a-sequence-splits-across-a-union
/// Records join at no clause, at no field one of them lacks or requires alone, and at none
/// of two; attributes and the members of a meet alike.
#[test]
fn records_and_meets_apart_elsewhere_are_not_joined() {
    let int = || Schema::Int;
    let text = || Schema::Str;
    let map = |key, value| Schema::mapping(MapClause { key, value });
    let open = |value: Schema, rest: Schema| {
        let clause = MapClause {
            key: Schema::Str,
            value: rest,
        };
        Schema::keyed_map(vec![field("a", value, true)], vec![clause])
    };
    let closed = |fields: Vec<Field>| Schema::record(fields, Openness::Closed);
    let attributes = |held: Vec<(&str, Schema)>| {
        let held = held.into_iter().map(|(name, schema)| Attribute {
            name: name.into(),
            schema,
        });
        Schema::attr_record(held.collect())
    };
    let class = |at| Schema::Instance(ClassIx::new(at));
    let written = |members: [Schema; 3]| Schema::Intersection(members.to_vec().into());
    let one_field = || closed(vec![field("a", int(), true)]);
    assert_joined_nowhere(vec![
        [map(text(), int()), map(text(), text())],
        [map(int(), int()), map(text(), int())],
        [open(int(), int()), open(int(), text())],
        [open(int(), int()), open(text(), text())],
        [one_field(), closed(vec![field("a", text(), false)])],
        [one_field(), closed(vec![field("b", int(), true)])],
        [
            one_field(),
            closed(vec![field("a", text(), true), field("b", int(), true)]),
        ],
        [
            attributes(vec![("a", int()), ("b", int())]),
            attributes(vec![("a", text()), ("b", text())]),
        ],
        [
            attributes(vec![("a", int()), ("b", int())]),
            attributes(vec![("a", int()), ("c", int())]),
        ],
        [
            attributes(vec![("a", int())]),
            attributes(vec![("a", text()), ("b", int())]),
        ],
        [
            Schema::meet([class(0), int()]),
            Schema::meet([class(1), text()]),
        ],
        [
            Schema::meet([class(0), int()]),
            Schema::meet([class(0), class(1), text()]),
        ],
        [
            written([class(0), class(0), int()]),
            written([class(0), class(1), text()]),
        ],
    ]);
}

// THEORY: a-sequence-splits-across-a-union
/// A container is placed against a union cut at one part as against the one branch the
/// union is, whether a fixpoint, a wide record or a meet stands beside the part, and
/// however deep the cut is nested: a refusal is a refusal at every level, in a number of
/// steps that grows with the depth and not with its powers.
#[test]
fn a_union_cut_at_one_part_is_asked_as_the_branch_it_is() {
    let either = Schema::union([Schema::Int, Schema::Str]);
    for (name, held) in shapes_holding_a_part() {
        let split = Schema::union([held(Schema::Int), held(Schema::Str)]);
        for (part, expected) in [
            (either.clone(), Relation::Holds),
            (Schema::Int, Relation::Holds),
            (
                Schema::union([either.clone(), Schema::Bytes]),
                held(Schema::union([either.clone(), Schema::Bytes])).subtype_relation_under(
                    &held(either.clone()),
                    &NoLeafRelations,
                    &[],
                ),
            ),
        ] {
            let answer = held(part.clone()).subtype_relation_under(&split, &NoLeafRelations, &[]);
            assert_eq!(answer, expected, "{name} holding {part:?}");
        }
    }
    let record = |part: Schema| {
        Schema::record(
            vec![field("a", part, true), field("b", Schema::Int, true)],
            Openness::Closed,
        )
    };
    let steps = |depth: usize| {
        let (mut subject, mut split) = (
            Schema::union([either.clone(), Schema::Bytes]),
            either.clone(),
        );
        for _ in 0..depth {
            let halves = [split.clone(), Schema::NoneType].map(record);
            subject = record(Schema::union([subject, Schema::NoneType]));
            split = Schema::union(halves);
        }
        let budget = Budget::new(DECISION_BUDGET);
        let answer = subject.subtype_relation(&split, &NoLeafRelations, &[], &budget);
        assert_eq!(answer, Relation::Fails, "at depth {depth}");
        DECISION_BUDGET - budget.left()
    };
    let (four, eight) = (steps(4), steps(8));
    assert!(
        eight <= 3 * four,
        "{four} steps at depth 4 and {eight} at 8"
    );
}

/// A subject apart from every branch in more than the part the union is cut at is asked
/// below the joined branch too, once the union as written declines: attributes and a
/// refined base are cut by no rule of their own.
#[test]
fn a_subject_apart_elsewhere_is_asked_below_the_joined_branch() {
    let either = || Schema::union([Schema::Int, Schema::Str]);
    let attributes = |one: Schema, two: Schema| {
        Schema::attr_record(
            [("a", one), ("b", two)]
                .map(|(name, schema)| Attribute {
                    name: name.into(),
                    schema,
                })
                .to_vec(),
        )
    };
    let ruled = |base: Schema, rules: &[usize]| {
        let rules = rules.iter();
        Schema::refine(
            base,
            rules
                .map(|at| Constraint::Predicate(PredIx::new(*at)))
                .collect(),
        )
    };
    for (subject, split) in [
        (
            attributes(either(), Schema::Bool),
            [Schema::Int, Schema::Str].map(|part| attributes(part, Schema::Int)),
        ),
        (
            ruled(either(), &[0, 1]),
            [Schema::Int, Schema::Str].map(|base| ruled(base, &[0])),
        ),
    ] {
        assert!(!splits_at_a_part(&subject, &split));
        let split = Schema::union(split);
        let answer = subject.subtype_relation_under(&split, &NoLeafRelations, &[]);
        assert_eq!(answer, Relation::Holds, "{subject:?}");
    }
}

/// A meet below a union of meets apart in one member is asked below the joined one: a
/// guarded record met with the JSON values, as a translation from JSON Schema writes an
/// object with no `type`, one of whose fields a predicate reads and another of whose is
/// split.
#[test]
fn a_meet_is_asked_below_the_meets_apart_in_one_member_joined() {
    let json = Schema::Ref(DefIx::new(0));
    let map = |key, value| Schema::mapping(MapClause { key, value });
    let defs = [Schema::union([
        Schema::NoneType,
        Schema::Str,
        Schema::list(SeqShape::homogeneous(json.clone())),
        map(Schema::Str, json.clone()),
    ])];
    let rule = Schema::refine(Schema::Int, vec![Constraint::Predicate(PredIx::new(0))]);
    let object = |part: Schema| {
        let record = Schema::keyed_map(
            vec![field("a", part, false), field("b", rule.clone(), false)],
            vec![MapClause {
                key: Schema::Str,
                value: Schema::ANYTHING,
            }],
        );
        let guard = map(Schema::ANYTHING, Schema::ANYTHING).complement();
        Schema::meet([Schema::union([record, guard]), json.clone()])
    };
    let short = Schema::refine(Schema::Str, vec![Constraint::MaxLen(1)]);
    let split = Schema::union([object(short.clone()), object(short.complement())]);
    let answer = object(Schema::ANYTHING).subtype_relation_under(&split, &NoLeafRelations, &defs);
    assert_eq!(answer, Relation::Holds);
}

/// The union past [`BRANCHES_JOINED`] branches is read as written.
#[test]
fn a_union_past_the_widest_kept_is_not_joined() {
    let field_of = |at: usize| {
        Schema::record(
            vec![field("a", Schema::Literal(ConstIx::new(at)), true)],
            Openness::Closed,
        )
    };
    let wide = |width: usize| (0..width).map(field_of).collect::<Vec<_>>();
    let joined = |width| joined_at_a_part(&wide(width), &[]).map(|joined| joined.len());
    assert_eq!(joined(BRANCHES_JOINED), Some(1));
    assert_eq!(joined(BRANCHES_JOINED + 1), None);
}

/// A container or a combinator, given the one part it holds.
type Holder = Box<dyn Fn(Schema) -> Schema>;

/// The containers and combinators holding one part a union may be cut at, by name.
fn shapes_holding_a_part() -> Vec<(&'static str, Holder)> {
    let json = || Schema::list(SeqShape::homogeneous(Schema::ANYTHING));
    vec![
        (
            "a field",
            Box::new(|part| {
                Schema::record(
                    vec![field("a", part, true), field("b", Schema::Int, true)],
                    Openness::Closed,
                )
            }),
        ),
        (
            "an optional field",
            Box::new(move |part| {
                Schema::keyed_map(
                    vec![field("a", part, false)],
                    vec![MapClause {
                        key: Schema::Str,
                        value: json(),
                    }],
                )
            }),
        ),
        (
            "a position",
            Box::new(|part| Schema::tuple(SeqShape::fixed([Schema::Int, part]))),
        ),
        (
            "a position before a tail",
            Box::new(|part| {
                Schema::list(SeqShape {
                    prefix: vec![part].into(),
                    tail: Some(Schema::Int.into()),
                })
            }),
        ),
        (
            "an attribute",
            Box::new(|part| {
                Schema::attr_record(vec![Attribute {
                    name: "a".into(),
                    schema: part,
                }])
            }),
        ),
        (
            "a conjunct",
            Box::new(|part| Schema::meet([Schema::Instance(ClassIx::new(0)), part])),
        ),
        (
            "a refinement's base",
            Box::new(|part| Schema::refine(part, vec![Constraint::Predicate(PredIx::new(1))])),
        ),
    ]
}

// THEORY: an-opaque-part-has-two-bounds
/// No record and no tuple is proved below its split by a callback, a predicate or a class
/// whose `isinstance` is code, however wide the split: a value the callback answers apart is
/// in neither half. Its split by a set beside the callback is proved, the callback being one
/// answer on both sides, and so is a cover by what a branch holds whatever the callback
/// answers. A value outside every branch refutes the pair as it does without one.
#[test]
fn a_part_is_split_by_a_set_and_by_no_callback() {
    let predicate =
        |base: Schema| Schema::refine(base, vec![Constraint::Predicate(PredIx::new(0))]);
    let class = Schema::Instance(ClassIx::new(0));
    let field = |name: &str, required: bool, schema: Schema| Field {
        name: name.into(),
        required,
        schema,
    };
    let record = |fields: Vec<Field>| Schema::KeyedMap {
        fields: fields.into(),
        defaults: Vec::new().into(),
    };
    let either = Schema::union([Schema::Int, Schema::Str]);
    let holders: [&dyn Fn(Schema) -> Schema; 4] = [
        &|part| record(vec![field("a", true, part)]),
        &|part| {
            record(vec![
                field("a", false, part),
                field("b", true, either.clone()),
            ])
        },
        &|part| Schema::tuple(SeqShape::fixed(vec![part])),
        &|part| Schema::list(SeqShape::fixed(vec![Schema::Bytes, part])),
    ];
    let relation = |subject: &Schema, branches: Vec<Schema>| {
        subject.subtype_relation_under(&Schema::union(branches), &NoLeafRelations, &[])
    };
    for held in holders {
        for callback in [
            predicate(Schema::ANYTHING),
            predicate(Schema::Int),
            class.clone(),
        ] {
            for part in [Schema::ANYTHING, Schema::Int, either.clone()] {
                let half = |half: Schema| held(Schema::meet([part.clone(), half]));
                let (whole, outside) = (held(part.clone()), callback.clone().complement());
                for halves in [
                    vec![held(callback.clone()), held(outside.clone())],
                    vec![half(callback.clone()), half(outside.clone())],
                    vec![half(outside.clone()), half(callback.clone())],
                    vec![
                        half(Schema::meet([callback.clone(), Schema::Int])),
                        half(Schema::meet([callback.clone(), Schema::Int.complement()])),
                        half(outside),
                    ],
                ] {
                    assert_eq!(
                        relation(&whole, halves.clone()),
                        Relation::Unknown,
                        "{halves:?}"
                    );
                    let difference =
                        Schema::meet([whole.clone(), Schema::union(halves).complement()]);
                    assert!(
                        !difference.is_empty_with(&NoLeafRelations, &[]),
                        "{difference:?}"
                    );
                }
            }
            let beside = |set: Schema| held(Schema::meet([callback.clone(), set]));
            for set in [Schema::NoneType, Schema::Int, Schema::Str] {
                let ruled = Schema::meet([callback.clone(), set.clone()]);
                for outside in [set.clone().complement(), ruled.complement()] {
                    let mut halves = vec![beside(set.clone()), beside(outside)];
                    for _ in 0..2 {
                        halves.reverse();
                        assert_eq!(
                            relation(&held(callback.clone()), halves.clone()),
                            Relation::Holds,
                            "{halves:?}"
                        );
                    }
                }
            }
            let at_the_least = vec![
                held(Schema::union([Schema::Int, callback.clone()])),
                held(Schema::Str),
            ];
            assert_eq!(
                relation(&held(either.clone()), at_the_least),
                Relation::Holds
            );
        }
        let ruled = predicate(Schema::Int);
        let outside = Schema::meet([predicate(Schema::ANYTHING), ruled.clone().complement()]);
        assert_eq!(
            relation(
                &held(predicate(Schema::ANYTHING)),
                vec![held(outside), held(ruled.clone())]
            ),
            Relation::Holds
        );
        // The pair holds where the class takes every `int`, and fails where it takes none.
        let of_the_class = Schema::meet([Schema::Int, class.clone()]);
        let halves = vec![held(of_the_class), held(Schema::Int.complement())];
        assert_eq!(relation(&held(Schema::ANYTHING), halves), Relation::Unknown);
        let short = vec![held(ruled), held(Schema::Int)];
        assert_eq!(relation(&held(either.clone()), short), Relation::Fails);
    }
}

/// A base of each kind a length bound counts over: a word, a byte string, a
/// list and a tuple of one element type.
fn bases_counting_lengths() -> [Schema; 4] {
    [
        Schema::Str,
        Schema::Bytes,
        Schema::list(SeqShape::homogeneous(Schema::Int)),
        Schema::tuple(SeqShape::homogeneous(Schema::Int)),
    ]
}

// THEORY: a-length-is-a-count-beside-the-automaton
/// A Boolean term of length bounds over one base is the lengths it holds, read
/// past the descriptor's state bound: a value of 5,000 or more is one of 4,000
/// or more and not the other way round, the meet of the one with the other's
/// complement holds no value, and a length between 3,000 and 9,000 is at most
/// 5,000 or at least 4,000. The public relation and `is_empty` read it so.
#[test]
fn a_term_of_length_bounds_is_decided_as_the_lengths_it_holds() {
    for base in bases_counting_lengths() {
        let bounded = |constraints| Schema::refine(base.clone(), constraints);
        let long = bounded(vec![Constraint::MinLen(5000)]);
        let longer_than_four = bounded(vec![Constraint::MinLen(4000)]);
        assert_eq!(
            long.related_by_lengths(&longer_than_four, |_| true),
            Some(Relation::Holds)
        );
        assert_eq!(
            longer_than_four.related_by_lengths(&long, |_| true),
            Some(Relation::Fails)
        );
        let difference = Schema::meet([long.clone(), longer_than_four.clone().complement()]);
        assert!(
            difference
                .read_as_lengths(|_| true)
                .is_some_and(|read| read.holds_none())
        );
        assert!(difference.is_empty());
        let other_way = Schema::meet([longer_than_four.clone(), long.clone().complement()]);
        assert!(
            other_way
                .read_as_lengths(|_| true)
                .is_some_and(|read| !read.holds_none())
        );
        assert!(!other_way.is_empty());
        let between = bounded(vec![Constraint::MinLen(3000), Constraint::MaxLen(9000)]);
        let either = Schema::union([bounded(vec![Constraint::MaxLen(5000)]), longer_than_four]);
        assert_eq!(
            between.related_by_lengths(&either, |_| true),
            Some(Relation::Holds)
        );
        assert_eq!(
            between.subtype_relation_under(&either, &NoLeafRelations, &[]),
            Relation::Holds
        );
        assert_eq!(
            either.subtype_relation_under(&between, &NoLeafRelations, &[]),
            Relation::Fails
        );
    }
}

/// A complement holds every value outside its base, which a refinement of the
/// base leaves out: the byte strings shorter than 9,999 or anything but a byte
/// string hold the complement of the long ones, and the short byte strings do
/// not, `None` being one of the complement's values. The complement of the
/// base alone holds a value though it holds no length of the base.
#[test]
fn a_complement_of_length_bounds_holds_the_values_outside_its_base() {
    let at_least = Schema::refine(Schema::Bytes, vec![Constraint::MinLen(9999)]);
    let at_most = Schema::refine(Schema::Bytes, vec![Constraint::MaxLen(9998)]);
    let outside = at_least.complement();
    let short_or_other = Schema::union([at_most.clone(), Schema::Bytes.complement()]);
    assert_eq!(
        outside.related_by_lengths(&short_or_other, |_| true),
        Some(Relation::Holds)
    );
    assert_eq!(
        outside.related_by_lengths(&at_most, |_| true),
        Some(Relation::Fails)
    );
    assert_eq!(
        at_most.related_by_lengths(&outside, |_| true),
        Some(Relation::Holds)
    );
    assert!(
        Schema::Bytes
            .complement()
            .read_as_lengths(|_| true)
            .is_some_and(|read| !read.holds_none())
    );
}

/// A difference holding only lengths past [`REACHED`], the longest container
/// every interpreter builds, is declined, as a length bound past it is; one at
/// it refutes; and a length past [`LONGEST`] is no value's.
#[test]
fn a_difference_of_lengths_past_the_reached_length_is_declined() {
    for base in bases_counting_lengths() {
        let at_least = |least| Schema::refine(base.clone(), vec![Constraint::MinLen(least)]);
        assert_eq!(
            at_least(REACHED + 1).related_by_lengths(&Schema::Nothing, |_| true),
            Some(Relation::Unknown)
        );
        assert_eq!(
            at_least(REACHED).related_by_lengths(&Schema::Nothing, |_| true),
            Some(Relation::Fails)
        );
        let none_longer = Schema::meet([
            base.clone(),
            Schema::refine(base.clone(), vec![Constraint::MaxLen(LONGEST)]).complement(),
        ]);
        assert!(
            none_longer
                .read_as_lengths(|_| true)
                .is_some_and(|read| read.holds_none())
        );
    }
}

/// The reading counts over one base whose values hold every length, and the
/// universe or nothing beside it: bounds over two bases, a tuple with a
/// prefix, and a list whose element holds no value are left to the other
/// readings, and so is a term naming no base.
#[test]
fn a_term_of_length_bounds_is_read_over_one_base_holding_every_length() {
    let word = Schema::refine(Schema::Str, vec![Constraint::MinLen(5)]);
    let bytes = Schema::refine(Schema::Bytes, vec![Constraint::MinLen(5)]);
    assert_eq!(word.related_by_lengths(&bytes, |_| true), None);
    assert!(
        Schema::union([word.clone(), bytes.clone()])
            .read_as_lengths(|_| true)
            .is_none()
    );
    assert!(
        Schema::meet([word.clone(), bytes.complement()])
            .read_as_lengths(|_| true)
            .is_none()
    );
    let prefixed = Schema::tuple(SeqShape {
        prefix: vec![Schema::Int].into(),
        tail: Some(Arc::new(Schema::Str)),
    });
    assert!(
        Schema::refine(prefixed, vec![Constraint::MinLen(1)])
            .read_as_lengths(|_| true)
            .is_none()
    );
    let of_no_value = Schema::list(SeqShape::homogeneous(Schema::meet([
        Schema::Int,
        Schema::Str,
    ])));
    assert!(
        Schema::refine(of_no_value, vec![Constraint::MinLen(1)])
            .read_as_lengths(|_| true)
            .is_none()
    );
    assert!(Schema::Nothing.read_as_lengths(|_| true).is_none());
    assert_eq!(
        Schema::ANYTHING.related_by_lengths(&Schema::Nothing, |_| true),
        None
    );
    assert_eq!(
        Schema::ANYTHING.related_by_lengths(&word, |_| true),
        Some(Relation::Fails)
    );
    assert_eq!(
        Schema::Nothing.related_by_lengths(&word, |_| true),
        Some(Relation::Holds)
    );
}

// THEORY: a-length-is-a-count-beside-the-automaton
/// A base asking a callback is one set to a reading holding no complement, which reads each
/// occurrence on one side of the question, and none to a reading holding one: a list the
/// callback answers apart is in the base and in its complement, so their meet is not read as
/// holding no length, nor the base as none of the lengths its complement holds.
#[test]
fn a_base_asking_a_callback_is_read_as_lengths_beside_no_complement() {
    let callback = Schema::refine(
        Schema::ANYTHING,
        vec![Constraint::Predicate(PredIx::new(0))],
    );
    let base = Schema::list(SeqShape::homogeneous(Schema::list(SeqShape::homogeneous(
        callback,
    ))));
    let is_a_set = |base: &Schema| denotes_a_set_within(base, &NoLeafRelations, &[]);
    let long = Schema::refine(base.clone(), vec![Constraint::MinLen(9)]);
    assert!(long.read_as_lengths(is_a_set).is_some());
    assert_eq!(
        long.related_by_lengths(&base, is_a_set),
        Some(Relation::Holds)
    );
    let outside = base.clone().complement();
    let both = Schema::meet([base.clone(), outside.clone()]);
    assert!(both.read_as_lengths(is_a_set).is_none());
    assert_eq!(base.related_by_lengths(&outside, is_a_set), None);
    assert_eq!(outside.related_by_lengths(&base, is_a_set), None);
    assert!(!both.is_empty());
    let of_a_set = Schema::list(SeqShape::homogeneous(Schema::Int));
    let outside = of_a_set.clone().complement();
    assert!(
        Schema::meet([
            Schema::refine(of_a_set, vec![Constraint::MinLen(9)]),
            outside
        ])
        .read_as_lengths(is_a_set)
        .is_some_and(|read| read.holds_none())
    );
}

/// A term nested past [`MAX_DECISION_DEPTH`], or holding more nodes than the
/// lowering's allowance, is not read, and one within both is.
#[test]
fn a_term_read_as_lengths_is_bounded_by_its_depth_and_its_nodes() {
    let bound = |most| Schema::refine(Schema::Str, vec![Constraint::MaxLen(most)]);
    let nested = |levels: usize| {
        (0..levels).fold(Schema::Str, |term, level| {
            let members: crate::Members = vec![term, bound(level)].into();
            if level % 2 == 0 {
                Schema::Union(members)
            } else {
                Schema::Intersection(members)
            }
        })
    };
    let levels = usize::try_from(MAX_DECISION_DEPTH).expect("the depth bound is small");
    assert!(nested(levels - 1).read_as_lengths(|_| true).is_some());
    assert!(nested(levels).read_as_lengths(|_| true).is_none());
    let wide = |members: u64| {
        Schema::Union(
            (0..members)
                .map(|most| bound(usize::try_from(most).expect("a small bound")))
                .collect::<Vec<_>>()
                .into(),
        )
    };
    let work = crate::descr::lower::WORK;
    assert!(wide(work - 1).read_as_lengths(|_| true).is_some());
    assert!(wide(work).read_as_lengths(|_| true).is_none());
}

/// The members of a meet the narrowing reads: `(int | str) & ~str`, which
/// narrows to the integers.
fn a_meet_the_narrowing_reads() -> Members {
    vec![
        Schema::union([Schema::Int, Schema::Str]),
        Schema::Str.complement(),
    ]
    .into()
}

/// A narrowed meet asked outside another's question is asked once a query for
/// a supertype and an allowance: an answer held for it is read back by the
/// query that holds it, under the allowance and for the supertype it is held
/// for, and asked again under another allowance, for another supertype, inside
/// another narrowed question and by another query. A question spends none of
/// the query's steps, and one inside another spends that question's.
// THEORY: a-memo-is-revertible-or-absent
#[test]
fn a_narrowed_meet_is_asked_once_a_query_an_allowance() {
    let members = a_meet_the_narrowing_reads();
    let address = Arc::as_ptr(&members).cast::<Schema>().addr();
    let ask = |steps: u32, held: Option<(u32, Schema)>, inside: bool| {
        let budget = Budget::new(steps);
        let mut cx = Cx::new(&NoLeafRelations, &[], &budget);
        let query = cx.query();
        if let Some((given, supertype)) = held {
            ASKED_NARROWED.with_borrow_mut(|asked| {
                asked.entry((query, address, given)).or_default().push((
                    Arc::clone(&members),
                    supertype,
                    Relation::Fails,
                ));
            });
        }
        let _open = inside.then(|| Narrowing::open(query));
        let answer = a_meet_respelled_below(&members, &Schema::Int, &mut cx);
        assert_eq!(
            budget.left() < steps,
            inside,
            "a question spends the steps of the question it is asked inside, and none of a query's"
        );
        answer
    };
    assert_eq!(ask(DECISION_BUDGET, None, false), Relation::Holds);
    assert_eq!(
        ask(DECISION_BUDGET, Some((RESPELLING, Schema::Int)), false),
        Relation::Fails,
        "read back"
    );
    assert_eq!(
        ask(DECISION_BUDGET, Some((RESPELLING - 1, Schema::Int)), false),
        Relation::Holds,
        "another allowance"
    );
    assert_eq!(
        ask(RESPELLING - 1, Some((RESPELLING - 1, Schema::Int)), false),
        Relation::Fails,
        "the allowance a query with fewer steps left asks under"
    );
    assert_eq!(
        ask(DECISION_BUDGET, Some((RESPELLING, Schema::Str)), false),
        Relation::Holds,
        "another supertype"
    );
    assert_eq!(
        ask(DECISION_BUDGET, Some((RESPELLING, Schema::Int)), true),
        Relation::Holds,
        "inside a narrowed question"
    );
}

/// The narrowed questions held are emptied at their bound, and what is held after
/// is the question that found the table full.
#[test]
fn the_narrowed_questions_held_are_bounded() {
    let members = a_meet_the_narrowing_reads();
    ASKED_NARROWED.with_borrow_mut(|asked| {
        asked.clear();
        for query in 0..READINGS_HELD {
            asked.insert((u64::MAX - query as u64, 0, RESPELLING), Vec::new());
        }
    });
    let budget = Budget::new(DECISION_BUDGET);
    let mut cx = Cx::new(&NoLeafRelations, &[], &budget);
    assert_eq!(
        a_meet_respelled_below(&members, &Schema::Int, &mut cx),
        Relation::Holds
    );
    assert_eq!(ASKED_NARROWED.with_borrow(FxHashMap::len), 1);
}

proptest! {
    /// A narrowed meet read back is what asking it again gives, over drawn
    /// meets of a member, a union, and the complement of one of the union's
    /// branches, and drawn supertypes: the question runs on a trail and steps
    /// of its own, so its answer rests on nothing the query holds, and none of
    /// the query's steps is spent asking it or reading it back.
    // THEORY: a-memo-is-revertible-or-absent
    #[test]
    fn a_narrowed_meet_read_back_is_a_reading_of_it(
        a in crate::laws::decidable_schema(),
        b in crate::laws::decidable_schema(),
        c in crate::laws::decidable_schema(),
        d in crate::laws::decidable_schema(),
    ) {
        ASKED_NARROWED.with_borrow_mut(FxHashMap::clear);
        let members: Members = vec![a, Schema::union([b.clone(), c]), b.complement()].into();
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&NoLeafRelations, &[], &budget);
        let first = a_meet_respelled_below(&members, &d, &mut cx);
        let back = a_meet_respelled_below(&members, &d, &mut cx);
        ASKED_NARROWED.with_borrow_mut(FxHashMap::clear);
        let again = a_meet_respelled_below(&members, &d, &mut cx);
        prop_assert_eq!((first, back), (again, again));
        prop_assert_eq!(budget.left(), DECISION_BUDGET);
    }
}

/// A meet that may hold a value of no kind is placed below any supertype before
/// a member is asked against it, a supertype no member is below among them:
/// the integers met with the complement of
/// "anything but a `str`, or a `str` of at most one character", which holds
/// `str`s alone, and two members of kinds apart against a reference. A meet
/// holding a complement that leaves a kind open is not placed so: the integers
/// met with the complement of `str` are the integers, which no `str` holds.
#[test]
fn a_meet_that_may_hold_no_kind_is_placed_below_any_set() {
    let budget = Budget::new(DECISION_BUDGET);
    let integer = Schema::meet([
        Schema::union([
            Schema::Int,
            Schema::refine(
                Schema::Float,
                vec![Constraint::MultipleOf(OperandIx::new(0))],
            ),
        ]),
        Schema::Bool.complement(),
    ]);
    let short_words = Schema::union([
        Schema::Str.complement(),
        Schema::refine(Schema::Str, vec![Constraint::MaxLen(1)]),
    ]);
    let members: Vec<Schema> = vec![integer, short_words.complement()];
    let meet = Schema::Intersection(members.clone().into());
    let mut cx = Cx::new(&NoLeafRelations, &[], &budget);
    assert_eq!(
        meet.meet_below(&Schema::Bytes, &members, &mut cx),
        Relation::Holds
    );
    assert_eq!(
        meet.subtype_relation_under(&Schema::Nothing, &NoLeafRelations, &[]),
        Relation::Holds
    );
    let apart = vec![Schema::Int, Schema::Str];
    let defs = [Schema::Bytes];
    let mut cx = Cx::new(&NoLeafRelations, &defs, &budget);
    assert_eq!(
        Schema::Intersection(apart.clone().into()).meet_below(
            &Schema::Ref(DefIx::new(0)),
            &apart,
            &mut cx
        ),
        Relation::Holds
    );
    let open = vec![Schema::Int, Schema::Str.complement()];
    let mut cx = Cx::new(&NoLeafRelations, &[], &budget);
    assert_ne!(
        Schema::Intersection(open.clone().into()).meet_below(&Schema::Str, &open, &mut cx),
        Relation::Holds
    );
}

// THEORY: emptiness-and-the-relation-below-nothing-are-two-procedures
/// A meet that may hold a value of no kind is read empty, as it is read below
/// `nothing`: the two questions of one set answer alike. The integers met with
/// the complement of "anything but a `str`, or a `str` of at most one
/// character" hold `str`s alone, and the union among the integers leaves every
/// other emptiness reading open. The integers met with the complement of `str`
/// keep their kind, and are not read empty. The reading is the walk's, so it
/// reads the meet wherever it sits: a list of one item, the meet, is read empty
/// and below `nothing` too, where the item is read by the walk alone and the
/// reading of a meet's complements one at a time, which empties the meet at the
/// root as well, is not asked.
#[test]
fn a_meet_that_may_hold_no_kind_is_read_empty() {
    let integer = Schema::union([
        Schema::Int,
        Schema::refine(
            Schema::Float,
            vec![Constraint::MultipleOf(OperandIx::new(0))],
        ),
    ]);
    let short_words = Schema::union([
        Schema::Str.complement(),
        Schema::refine(Schema::Str, vec![Constraint::MaxLen(1)]),
    ]);
    let meet = Schema::meet([integer, Schema::Bool.complement(), short_words.complement()]);
    assert_eq!(
        meet.subtype_relation_under(&Schema::Nothing, &NoLeafRelations, &[]),
        Relation::Holds
    );
    assert!(meet.is_empty_with(&NoLeafRelations, &[]));
    let item = Schema::list(SeqShape::fixed([meet]));
    assert!(item.is_empty_with(&NoLeafRelations, &[]));
    assert_eq!(
        item.subtype_relation_under(&Schema::Nothing, &NoLeafRelations, &[]),
        Relation::Holds
    );
    let open = Schema::meet([Schema::Int, Schema::Str.complement()]);
    assert!(!open.is_empty_with(&NoLeafRelations, &[]));
}

/// A mapping holds no more keys than its fields and as many as each clause's
/// key type holds apart, one count the relation and the emptiness reading both
/// read: `dict[bool, int]` and `dict[None, int]` are below a mapping of at most
/// two keys and of at most one, and `dict[bool, int]` under `MinLen(3)` holds no
/// value. A key type with no end of values leaves no most, and a mapping of at
/// most one key is not proved to hold `dict[bool, int]`, whose two keys are one
/// past it.
#[test]
fn a_mapping_holds_no_more_keys_than_its_key_types_hold_apart() {
    let keyed = |key: Schema| {
        Schema::mapping(MapClause {
            key,
            value: Schema::Int,
        })
    };
    let at_most = |most: usize| length_bounded(str_to_int(), &[Constraint::MaxLen(most)]);
    let any_dict = |most: usize| {
        length_bounded(
            Schema::mapping(MapClause::top()),
            &[Constraint::MaxLen(most)],
        )
    };
    assert_eq!(
        keyed(Schema::Bool).lengths_held(&NoLeafRelations),
        Some((0, Some(2)))
    );
    assert_eq!(
        keyed(Schema::NoneType).lengths_held(&NoLeafRelations),
        Some((0, Some(1)))
    );
    assert_eq!(str_to_int().lengths_held(&NoLeafRelations), Some((0, None)));
    assert_eq!(
        under_lengths(&keyed(Schema::Bool), &any_dict(2), &NoLeafRelations),
        Relation::Holds
    );
    assert_eq!(
        under_lengths(&keyed(Schema::NoneType), &any_dict(1), &NoLeafRelations),
        Relation::Holds
    );
    assert_ne!(
        under_lengths(&keyed(Schema::Bool), &any_dict(1), &NoLeafRelations),
        Relation::Holds
    );
    assert_ne!(
        under_lengths(&str_to_int(), &at_most(5), &NoLeafRelations),
        Relation::Holds
    );
    assert!(
        length_bounded(keyed(Schema::Bool), &[Constraint::MinLen(3)])
            .is_empty_with(&NoLeafRelations, &[])
    );
}

/// A member whose shape keeps its lengths outside the bounds of a refinement
/// beside it empties the meet: `{"a?": int}` holds at most one key, so the
/// record met with `Annotated[dict, MinLen(2)]` holds none. Under `MinLen(1)`
/// the record holds `{"a": 0}`, and the meet is not read empty. The
/// refinement is no member beside itself, and a mapping of any length beside
/// it misses no bound. A sequence's tail is read without a step of the
/// query's, whether it holds a value or not: two integers and a tail of
/// `int & str` miss `MinLen(3)`, and a list of integers misses no bound.
#[test]
fn a_member_shaped_past_the_bounds_beside_it_empties_the_meet() {
    let optional_a = closed(vec![field("a", Schema::Int, false)]);
    let at_least = |least| {
        Schema::refine(
            Schema::mapping(MapClause::top()),
            vec![Constraint::MinLen(least)],
        )
    };
    let meet = |least| Schema::Intersection(vec![optional_a.clone(), at_least(least)].into());
    assert!(meet(2).is_empty_with(&NoLeafRelations, &[]));
    assert!(!meet(1).is_empty_with(&NoLeafRelations, &[]));
    assert_eq!(
        meet(2).subtype_relation_under(&Schema::Nothing, &NoLeafRelations, &[]),
        Relation::Holds
    );
    let budget = Budget::new(DECISION_BUDGET);
    let mut cx = Cx::new(&NoLeafRelations, &[], &budget);
    let alone = [at_least(2), Schema::mapping(MapClause::top())];
    assert!(!super::emptiness::a_member_shaped_past_the_bounds_beside_it(&alone, &mut cx));
    let any_list = |bound| {
        Schema::refine(
            Schema::list(SeqShape::homogeneous(Schema::ANYTHING)),
            vec![bound],
        )
    };
    let pair = Schema::list(SeqShape::prefix_tail(
        [Schema::Int, Schema::Int],
        Schema::Intersection(vec![Schema::Int, Schema::Str].into()),
    ));
    let integers = Schema::list(SeqShape::homogeneous(Schema::Int));
    let left = budget.left();
    assert!(super::emptiness::a_member_shaped_past_the_bounds_beside_it(
        &[pair, any_list(Constraint::MinLen(3))],
        &mut cx
    ));
    assert!(
        !super::emptiness::a_member_shaped_past_the_bounds_beside_it(
            &[integers, any_list(Constraint::MaxLen(1))],
            &mut cx
        )
    );
    assert_eq!(budget.left(), left, "the shapes are read without a step");
}

/// A refinement of a union holds a value where a branch under its constraints
/// does, and a branch so refined that holds a value of a kind the supertype
/// holds none of refutes the pair on that value: `Annotated[int | str,
/// MaxLen(1)]` holds `""`, so it is no subset of `int` and not empty, and
/// `Annotated[str | bytes, MaxLen(256)]` is no subset of `bytes`. Below `str`
/// the short word is no witness, `str` holding it. `int` below the refined
/// union is not refuted, its every value being an integer the
/// union's `int` branch holds where the bound reads it. A union of a
/// one-element tuple and a record of at most one key holds no value of two.
#[test]
fn a_refined_union_holds_what_its_refined_branches_hold() {
    let refined = |branches: [Schema; 2], constraint| {
        Schema::refine(Schema::union(branches), vec![constraint])
    };
    let int_or_str = refined([Schema::Int, Schema::Str], Constraint::MaxLen(1));
    let budget = Budget::new(DECISION_BUDGET);
    let mut cx = Cx::new(&NoLeafRelations, &[], &budget);
    assert_eq!(int_or_str.verdict_rec(&mut cx), Verdict::Inhabited);
    assert_eq!(
        int_or_str.subtype_relation_under(&Schema::Int, &NoLeafRelations, &[]),
        Relation::Fails
    );
    assert_eq!(
        int_or_str.subtype_relation_under(&Schema::Nothing, &NoLeafRelations, &[]),
        Relation::Fails
    );
    let words = refined([Schema::Str, Schema::Bytes], Constraint::MaxLen(256));
    assert_eq!(
        words.subtype_relation_under(&Schema::Bytes, &NoLeafRelations, &[]),
        Relation::Fails
    );
    assert_ne!(
        Schema::Int.subtype_relation_under(&int_or_str, &NoLeafRelations, &[]),
        Relation::Fails
    );
    assert_ne!(
        int_or_str.subtype_relation_under(&Schema::Str, &NoLeafRelations, &[]),
        Relation::Fails,
        "a branch of a kind the supertype holds refutes nothing"
    );
    let short_shapes = refined(
        [
            Schema::tuple(SeqShape::fixed([Schema::Int])),
            closed(vec![field("a", Schema::Int, false)]),
        ],
        Constraint::MinLen(2),
    );
    assert_eq!(short_shapes.verdict_rec(&mut cx), Verdict::Empty);
}

// THEORY: a-cut-reference-proves
/// A cut beneath an attribute record changes values of every kind, whatever
/// constructor stands between the two, so the widened difference it leaves
/// refutes nothing: `μt. list[t]` and the same set split over two length bounds
/// are one set, and a value carrying either as `x` is no value outside the other.
/// A constructor above the record keeps the cut at its own kind.
#[test]
fn a_cut_beneath_an_attribute_record_reaches_every_part() {
    use crate::descr::lower::parts_a_cut_reaches;
    use crate::descr::{EVERY_PART, part};
    let at = |index| Schema::Ref(DefIx::new(index));
    let bounded = |constraint: Constraint, element: Schema| Schema::Refine {
        base: Arc::new(Schema::list(SeqShape::homogeneous(element))),
        constraints: vec![constraint].into(),
    };
    let defs = [
        Schema::list(SeqShape::homogeneous(at(0))),
        Schema::union([
            bounded(Constraint::MaxLen(3), at(1)),
            bounded(Constraint::MinLen(2), at(1)),
        ]),
    ];
    let carrying = |schema: Schema| Schema::AttrRecord {
        fields: Arc::from([Attribute {
            name: Arc::from("x"),
            schema,
        }]),
    };
    let (plain, split) = (carrying(at(0)), carrying(at(1)));
    assert_eq!(parts_a_cut_reaches(&plain, &defs), EVERY_PART);
    assert_eq!(parts_a_cut_reaches(&split, &defs), EVERY_PART);
    assert_eq!(
        parts_a_cut_reaches(&Schema::list(SeqShape::homogeneous(plain.clone())), &defs),
        part(Kind::List)
    );
    assert_ne!(
        plain.descriptor_contained_in(&split, &NoLeafRelations, &defs),
        Relation::Fails,
        "the two carry one set, so no value refutes the pair"
    );
    assert_ne!(
        plain.subtype_relation_under(&split, &NoLeafRelations, &defs),
        Relation::Fails,
        "the relation stands on what the set reading stands on"
    );
}

// THEORY: a-cut-reference-proves
/// A value of the difference cut the other way refutes at a kind a cut reaches,
/// and a supertype read through its complement is read cut the other way too.
///
/// A record carrying `μt. list[t]` is below no list, on an object whose `x` is
/// `[]`: the cut reaches every kind, so the widened difference refutes nothing,
/// and the subject cut to nothing still holds that object. Below the complement
/// of a record it shares that value with, the same. And `{"a": t}` over a chain
/// ending in an integer is below the complement of `{"a": {"a": str}}`: the widened
/// meet holds a value, the narrowed one holds none, and the pair is no refutation.
#[test]
fn a_value_of_the_narrowed_difference_refutes_at_a_kind_a_cut_reaches() {
    let at = |index| Schema::Ref(DefIx::new(index));
    let list = |element| Schema::list(SeqShape::homogeneous(element));
    let carrying = |schema: Schema| Schema::AttrRecord {
        fields: Arc::from([Attribute {
            name: Arc::from("x"),
            schema,
        }]),
    };
    let record = |schema: Schema| {
        Schema::record(
            vec![Field {
                name: "a".into(),
                schema,
                required: true,
            }],
            Openness::Closed,
        )
    };
    let defs = [list(at(0)), Schema::union([Schema::Int, record(at(1))])];
    let nested = carrying(at(0));
    let answer = |a: &Schema, b: &Schema| a.descriptor_contained_in(b, &NoLeafRelations, &defs);
    assert_eq!(answer(&nested, &Schema::Int), Relation::Fails);
    assert_eq!(answer(&nested, &list(Schema::Int)), Relation::Fails);
    assert_eq!(answer(&Schema::ANYTHING, &nested), Relation::Fails);
    assert_eq!(
        answer(&nested, &carrying(list(Schema::Int)).complement()),
        Relation::Fails
    );
    assert_eq!(
        answer(&record(at(1)), &record(record(Schema::Str)).complement()),
        Relation::Unknown,
        "the two share no value, so the difference holds none"
    );
}

// THEORY: a-cut-reference-proves
/// A value at a kind no cut reaches is read from the difference already built,
/// and the pair is not read a second time: `str` below a fixpoint of integers
/// and lists, the cut beneath the lists, is one reading of the sets.
#[test]
fn a_value_no_cut_reaches_refutes_without_a_second_reading() {
    use super::goal_tests::goals::pairs_read_by_the_sets;
    let defs = [Schema::union([
        Schema::Int,
        Schema::list(SeqShape::homogeneous(Schema::Ref(DefIx::new(0)))),
    ])];
    let before = pairs_read_by_the_sets();
    assert_eq!(
        Schema::Str.descriptor_contained_in(&Schema::Ref(DefIx::new(0)), &NoLeafRelations, &defs),
        Relation::Fails
    );
    assert_eq!(pairs_read_by_the_sets() - before, 1);
}

/// A value of one item is what refutes a sequence or a mapping below a union every
/// branch of which holds its empty value.
mod one_item {
    use super::*;

    fn list_of(item: Schema) -> Schema {
        Schema::list(SeqShape::homogeneous(item))
    }

    fn map_of(key: Schema, value: Schema) -> Schema {
        Schema::keyed_map(Vec::new(), vec![MapClause { key, value }])
    }

    fn refutes(subject: &Schema, members: &[Schema], defs: &[Schema]) -> bool {
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&NoLeafRelations, defs, &budget);
        readings::an_item_outside(subject, members, &mut cx)
    }

    #[test]
    fn an_item_outside_every_branch_refutes() {
        let branches = [list_of(Schema::Str), list_of(Schema::Bytes)];
        assert!(refutes(&list_of(Schema::Int), &branches, &[]));
        let pair = Schema::union(branches);
        assert_eq!(
            list_of(Schema::Int).subtype_relation_under(&pair, &NoLeafRelations, &[]),
            Relation::Fails
        );
    }

    #[test]
    fn an_item_inside_a_branch_refutes_nothing() {
        let branches = [list_of(Schema::Str), list_of(Schema::Int)];
        assert!(!refutes(&list_of(Schema::Int), &branches, &[]));
        // One of the two items lies in every branch, so nothing is outside each.
        let wide = [list_of(Schema::union([Schema::Int, Schema::Str]))];
        let either = list_of(Schema::union([Schema::Int, Schema::Str]));
        assert!(!refutes(&either, &wide, &[]));
        let [ints, words] = branches;
        assert!(!refutes(&either, &[ints, words, wide[0].clone()], &[]));
    }

    /// `[1, "s"]` is in neither of `list[int]` and `list[str]`: one item outside each
    /// branch, in one sequence the subject's bounds admit, and in one mapping under as many
    /// keys. A branch that holds other sets at other positions, or reads other keys, may
    /// hold that value.
    #[test]
    fn an_item_outside_each_branch_refutes_a_container_holding_them_all() {
        let either = Schema::union([Schema::Int, Schema::Str]);
        let branches = [list_of(Schema::Str), list_of(Schema::Int)];
        assert!(refutes(&list_of(either.clone()), &branches, &[]));
        let bounded = |bounds: Vec<Constraint>| Schema::refine(list_of(either.clone()), bounds);
        for (bound, refuted) in [
            (Constraint::MaxLen(1), false),
            (Constraint::MaxLen(2), true),
            (Constraint::MinLen(3), true),
            (Constraint::Regex("a".into()), false),
        ] {
            let subject = bounded(vec![bound]);
            assert_eq!(refutes(&subject, &branches, &[]), refuted, "{subject:?}");
        }
        // Two items for two branches, and three for three.
        let three = [branches.to_vec(), vec![list_of(Schema::NoneType)]].concat();
        let subject = bounded(vec![Constraint::MaxLen(2)]);
        assert!(!refutes(&subject, &three, &[]));
        // The first position alone is the branch's own, and `[1, "s"]` is in it.
        let first = Schema::list(SeqShape {
            prefix: vec![Schema::Int].into(),
            tail: Some(either.clone().into()),
        });
        let words = list_of(Schema::Str);
        assert!(!refutes(&list_of(either.clone()), &[first, words], &[]));
        let maps = [Schema::Str, Schema::Int].map(|value| map_of(Schema::Str, value));
        assert!(refutes(&map_of(Schema::Str, either.clone()), &maps, &[]));
        // `{1: 1, "k": "s"}` is a value of the subject and no key of the second branch is
        // an integer: which of the two keys the subject spells is not read.
        let keys = Schema::union([Schema::Int, Schema::Str]);
        let maps = [
            map_of(keys.clone(), Schema::Int),
            map_of(Schema::Str, either.clone()),
        ];
        assert!(!refutes(&map_of(keys, either.clone()), &maps, &[]));
        let named = Schema::keyed_map(
            vec![field("k", Schema::Int, false)],
            vec![MapClause {
                key: Schema::Str,
                value: Schema::Str,
            }],
        );
        let ints = map_of(Schema::Str, Schema::Int);
        assert!(!refutes(&map_of(Schema::Str, either), &[named, ints], &[]));
    }

    /// A subject of at least two items holds no list of one, so a branch asking for two
    /// positions is read at its first, and one holding what the subject repeats refutes
    /// nothing: `[1, 1]` is in `[int, int]`.
    #[test]
    fn a_subject_of_two_items_is_read_against_the_branches_that_hold_two() {
        let two = Schema::list(SeqShape::fixed([Schema::Int, Schema::Int]));
        let words = Schema::list(SeqShape::fixed([Schema::Str, Schema::Int]));
        let pairs = Schema::refine(
            list_of(Schema::Int),
            vec![Constraint::MinLen(2), Constraint::MaxLen(2)],
        );
        assert!(!refutes(&pairs, &[two.clone(), list_of(Schema::Str)], &[]));
        assert!(refutes(&pairs, &[words, list_of(Schema::Str)], &[]));
        let split = Schema::union([two, list_of(Schema::Str)]);
        assert_ne!(
            pairs.subtype_relation_under(&split, &NoLeafRelations, &[]),
            Relation::Fails
        );
        let none = Schema::refine(list_of(Schema::Int), vec![Constraint::MaxLen(0)]);
        assert!(!refutes(&none, &[list_of(Schema::Str)], &[]));
    }

    #[test]
    fn a_position_past_the_first_holds_no_item_of_one() {
        let two = Schema::list(SeqShape::fixed([Schema::Int, Schema::Int]));
        let empty = Schema::list(SeqShape::fixed([]));
        assert!(refutes(&list_of(Schema::Int), &[two, empty], &[]));
        let first = Schema::list(SeqShape::fixed([Schema::Int]));
        assert!(!refutes(&list_of(Schema::Int), &[first], &[]));
    }

    #[test]
    fn a_subject_holding_no_value_of_one_item_is_not_read() {
        let two = Schema::list(SeqShape::fixed([Schema::Int, Schema::Int]));
        assert!(!refutes(&two, &[list_of(Schema::Str)], &[]));
        let first = Schema::list(SeqShape::fixed([Schema::Int]));
        assert!(refutes(&first, &[list_of(Schema::Str)], &[]));
        // One item, of either kind, is in one of the two.
        let either = Schema::union([Schema::Int, Schema::Str]);
        let first = Schema::list(SeqShape::fixed([either]));
        let branches = [list_of(Schema::Int), list_of(Schema::Str)];
        assert!(!refutes(&first, &branches, &[]));
    }

    #[test]
    fn a_container_of_another_kind_holds_no_such_value() {
        let tuples = Schema::tuple(SeqShape::homogeneous(Schema::Int));
        assert!(refutes(
            &list_of(Schema::Int),
            &[tuples, list_of(Schema::Str)],
            &[]
        ));
    }

    #[test]
    fn a_refinement_is_read_as_its_base() {
        let bounded = Schema::refine(list_of(Schema::Str), vec![Constraint::MinLen(1)]);
        assert!(refutes(&list_of(Schema::Int), &[bounded], &[]));
        let of_ints = Schema::refine(list_of(Schema::Int), vec![Constraint::MinLen(1)]);
        assert!(!refutes(&list_of(Schema::Int), &[of_ints], &[]));
    }

    #[test]
    fn a_reference_is_read_through_its_definition_once() {
        let defs = [Schema::union([
            Schema::Str,
            list_of(Schema::Ref(DefIx::new(0))),
        ])];
        let reference = Schema::Ref(DefIx::new(0));
        assert!(refutes(
            &list_of(Schema::Int),
            &[reference.clone(), list_of(Schema::Bytes)],
            &defs
        ));
        assert!(!refutes(
            &list_of(Schema::Str),
            core::slice::from_ref(&reference),
            &defs
        ));
        // One no definition resolves holds what nothing here can read.
        assert!(!refutes(&list_of(Schema::Int), &[reference], &[]));
    }

    #[test]
    fn a_branch_neither_reading_places_declines() {
        let unread = list_of(Schema::Str).complement();
        assert!(!refutes(
            &list_of(Schema::Int),
            &[unread, list_of(Schema::Str)],
            &[]
        ));
    }

    /// A branch is read as its base, a refinement holding no value its base does not.
    /// A maximum leaves it the empty list, so it is no branch the kinds drop.
    #[test]
    fn a_refined_branch_is_read_as_its_base() {
        let bounded = Schema::refine(list_of(Schema::Str), vec![Constraint::MaxLen(3)]);
        assert!(refutes(
            &list_of(Schema::Int),
            std::slice::from_ref(&bounded),
            &[]
        ));
        assert!(!refutes(&list_of(Schema::Str), &[bounded], &[]));
    }

    /// A subject with a field holds that field in every value, so its one entry is
    /// not the value this reads, however its clause compares.
    #[test]
    fn a_mapping_with_a_field_is_not_read_at_one_entry() {
        let with_a_field = Schema::keyed_map(
            vec![Field {
                name: "a".into(),
                schema: Schema::Int,
                required: true,
            }],
            vec![MapClause {
                key: Schema::Str,
                value: Schema::Int,
            }],
        );
        assert!(!refutes(
            &with_a_field,
            &[map_of(Schema::Str, Schema::Str)],
            &[]
        ));
    }

    #[test]
    fn a_mapping_is_read_at_one_entry_under_a_key_it_can_hold() {
        let strings = map_of(Schema::Str, Schema::Str);
        let bytes = map_of(Schema::Int, Schema::Bytes);
        let subject = map_of(Schema::Str, Schema::Int);
        assert!(refutes(&subject, &[strings.clone(), bytes.clone()], &[]));
        // A field holds what it holds under its one name, which is read wide.
        let with_a_field = Schema::keyed_map(
            vec![Field {
                name: "a".into(),
                schema: Schema::Int,
                required: false,
            }],
            Vec::new(),
        );
        assert!(!refutes(&subject, &[with_a_field], &[]));
        // A key of no kind with no end of them may be one a dict cannot hold.
        let unhashable = map_of(list_of(Schema::Int), Schema::Int);
        assert!(!refutes(&unhashable, &[strings], &[]));
    }
}

/// A goal the rules decline is read by the sets where a reference beside it stopped
/// the pair's own reading, after everything else declined.
mod leaves {
    use super::*;

    fn below(subject: &Schema, other: &Schema, defs: &[Schema]) -> Relation {
        subject.subtype_relation_under(other, &Pure, defs)
    }

    fn list_of(item: Schema) -> Schema {
        Schema::list(SeqShape::homogeneous(item))
    }

    /// A list of itself, `μt. list[t]`, which the sets cut.
    fn lists() -> ([Schema; 1], Schema) {
        let at = Schema::Ref(DefIx::new(0));
        ([Schema::list(SeqShape::homogeneous(at.clone()))], at)
    }

    fn pattern(text: &str) -> Schema {
        Schema::refine(Schema::Str, vec![Constraint::Regex(text.into())])
    }

    /// A pattern over every value, two of which no rule meets.
    fn over_any(text: &str) -> Schema {
        Schema::refine(Schema::ANYTHING, vec![Constraint::Regex(text.into())])
    }

    fn beside(leaf: Schema, reference: &Schema) -> Schema {
        Schema::tuple(SeqShape::fixed([leaf, reference.clone()]))
    }

    #[test]
    fn a_leaf_beside_a_reference_is_read_by_the_sets() {
        let (defs, at) = lists();
        let (narrow, wide) = (pattern("a"), pattern("[ab]"));
        assert_eq!(
            below(
                &beside(narrow.clone(), &at),
                &beside(wide.clone(), &at),
                &defs
            ),
            Relation::Holds,
            "the position's pair is the sets' alone"
        );
        assert_eq!(
            below(&beside(wide, &at), &beside(narrow, &at), &defs),
            Relation::Fails,
            "and a value of the position refutes the tuple, the list beside it holding one"
        );
    }

    /// A goal holding a reference with a constructor or a reference at its top
    /// on both sides is the rules' to take apart, so the sets do not read it: a
    /// cut reading of `μt. list[t]` against `int` spends no step and answers
    /// nothing here. Against a union the sets read it, and prove it.
    #[test]
    fn a_goal_holding_a_reference_is_read_by_the_sets_where_a_connective_tops_it() {
        let (defs, at) = lists();
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&Pure, &defs, &budget);
        cx.reads_leaves = true;
        let goal = Schema::list(SeqShape::homogeneous(at.clone()));
        assert_eq!(
            goal.a_goal_declined(&Schema::Int, &mut cx),
            Relation::Unknown,
            "a constructor tops the goal"
        );
        assert_eq!(budget.left(), DECISION_BUDGET, "and spends no step");
        assert_eq!(Schema::Int.a_goal_declined(&at, &mut cx), Relation::Unknown);
        // A connective on the other side is read: every value is `int` or not.
        let every =
            Schema::Union(vec![Schema::Int, Schema::Complement(Arc::new(Schema::Int))].into());
        assert_eq!(goal.a_goal_declined(&every, &mut cx), Relation::Holds);
        assert_eq!(budget.left(), DECISION_BUDGET - LEAF_READING);
    }

    // THEORY: a-cut-reference-proves
    /// A meet the rules decline whose branch a member's kind empties, beside a
    /// fixpoint: `list[int] & (list[bool] | ~list) & J` is `list[bool]`'s, `J`
    /// being `μt. int | list[t]`. The rules read the union beside the list by
    /// its spelling alone, and the sets read `list[int] & ~list` empty by kind
    /// [FCB08, (5)], with `J` cut to every value, which only widens the
    /// subject.
    #[test]
    fn a_goal_the_rules_decline_beside_a_fixpoint_is_proved_by_the_sets() {
        let defs = [Schema::union([
            Schema::Int,
            list_of(Schema::Ref(DefIx::new(0))),
        ])];
        let goal = Schema::Intersection(
            vec![
                list_of(Schema::Int),
                Schema::union([
                    list_of(Schema::Bool),
                    Schema::Complement(Arc::new(list_of(Schema::union([
                        Schema::Int,
                        Schema::Str,
                    ])))),
                ]),
                Schema::Ref(DefIx::new(0)),
            ]
            .into(),
        );
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&Pure, &defs, &budget);
        assert_eq!(
            goal.is_subtype_rec(&list_of(Schema::Bool), &mut cx),
            Relation::Unknown,
            "the rules decline it"
        );
        cx.reads_leaves = true;
        assert_eq!(
            goal.a_goal_declined(&list_of(Schema::Bool), &mut cx),
            Relation::Holds
        );
    }

    // THEORY: a-record-splits-across-a-union, a-cut-reference-proves
    /// Two records met are related as one record, their field-by-field meet
    /// [Cas23, (12)], where the field's meet holds a fixpoint: `{tags:
    /// list[int]}` met with `{tags: (list[bool] | ~list) & J}` is below `{tags:
    /// list[bool]}`, as the one record holding the field's meet is. The pair is
    /// past the sets' depth whole, the outer meet a level of it, and the field
    /// is not.
    #[test]
    fn records_met_over_a_fixpoint_are_related_as_their_one_record() {
        let defs = [Schema::union([
            Schema::Int,
            list_of(Schema::Ref(DefIx::new(0))),
        ])];
        let guard = Schema::meet([
            Schema::union([
                list_of(Schema::Bool),
                Schema::Complement(Arc::new(list_of(Schema::ANYTHING))),
            ]),
            Schema::Ref(DefIx::new(0)),
        ]);
        let record =
            |tags: Schema| Schema::record(vec![field("tags", tags, true)], Openness::Closed);
        let met =
            Schema::Intersection(vec![record(list_of(Schema::Int)), record(guard.clone())].into());
        let one = record(Schema::meet([list_of(Schema::Int), guard]));
        let supertype = record(list_of(Schema::Bool));
        assert_eq!(below(&one, &supertype, &defs), Relation::Holds);
        assert_eq!(below(&met, &supertype, &defs), Relation::Holds);
        assert_eq!(
            met.descriptor_contained_in(&supertype, &Pure, &defs),
            Relation::Unknown,
            "the whole pair is past the depth"
        );
    }

    #[test]
    fn a_goal_is_read_only_where_the_query_reads_its_leaves() {
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&Pure, &[], &budget);
        let (narrow, wide) = (pattern("a"), pattern("[ab]"));
        assert_eq!(narrow.a_goal_declined(&wide, &mut cx), Relation::Unknown);
        assert_eq!(budget.left(), DECISION_BUDGET);
        cx.reads_leaves = true;
        assert_eq!(narrow.a_goal_declined(&wide, &mut cx), Relation::Holds);
        assert_eq!(budget.left(), DECISION_BUDGET - LEAF_READING);
    }

    /// The pair the sets read whole reads alike, so it spends no step and is not
    /// read again. Named by its address: an equal pair elsewhere in the schema has
    /// not been asked.
    #[test]
    fn a_pair_the_sets_read_whole_is_not_read_again() {
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&Pure, &[], &budget);
        cx.reads_leaves = true;
        let (narrow, wide) = (pattern("a"), pattern("[ab]"));
        cx.read_whole = (core::ptr::from_ref(&narrow), core::ptr::from_ref(&wide));
        assert_eq!(narrow.a_goal_declined(&wide, &mut cx), Relation::Unknown);
        assert_eq!(budget.left(), DECISION_BUDGET);
        let elsewhere = wide.clone();
        assert_eq!(narrow.a_goal_declined(&elsewhere, &mut cx), Relation::Holds);
    }

    /// Two meets and two complements the rules leave open, each holding a value only
    /// the sets read: two patterns' words met with kinds, a pattern's met with another's
    /// complement, and the complement of a pattern or of a list of one.
    fn read_by_the_sets_alone() -> [Schema; 4] {
        let kinds = Schema::meet([
            Schema::union([pattern("a"), pattern("b"), Schema::Int]),
            Schema::union([Schema::Str, Schema::Float]),
            Schema::Bool.complement(),
        ]);
        let patterns = Schema::meet([pattern("a+"), pattern("a?").complement()]);
        let list = Schema::list(SeqShape::homogeneous(pattern("a")));
        [
            kinds,
            patterns,
            pattern("a").complement(),
            list.complement(),
        ]
    }

    /// A meet and a complement the rules leave open hold a value by the sets in the
    /// asking by leaves, as a refinement does, and in no other asking.
    #[test]
    fn a_meet_and_a_complement_are_read_by_the_sets_for_a_value() {
        for leaf in read_by_the_sets_alone() {
            let budget = Budget::new(DECISION_BUDGET);
            let mut cx = Cx::new(&Pure, &[], &budget);
            assert_eq!(leaf.verdict_rec(&mut cx), Verdict::Unknown, "{leaf:?}");
            cx.reads_leaves = true;
            assert_eq!(leaf.verdict_rec(&mut cx), Verdict::Inhabited, "{leaf:?}");
        }
    }

    // THEORY: a-sequence-splits-across-a-union, records-maps-and-structs
    /// A product holds a value where each component does [FCB08, Lem. 6.5], and a
    /// record where each required field does [Cas23, (11)], read a component at a
    /// time where the set of the whole is refused: a string of at most 584 code
    /// points is a table past the state bound, so beside it only the components are
    /// read, and beside one of at most 583 the whole product is.
    #[test]
    fn a_product_beside_a_component_past_the_bounds_holds_a_value_by_its_components() {
        let empty = Schema::record(Vec::new(), Openness::Closed);
        for leaf in read_by_the_sets_alone() {
            for most in [583, 584, 5120] {
                let words = Schema::refine(Schema::Str, vec![Constraint::MaxLen(most)]);
                let pair = Schema::tuple(SeqShape::fixed([words.clone(), leaf.clone()]));
                let field = |name: &str, schema: &Schema| Field {
                    name: name.into(),
                    schema: schema.clone(),
                    required: true,
                };
                let record = Schema::record(
                    vec![field("a", &words), field("b", &leaf)],
                    Openness::Closed,
                );
                for (subject, other) in [
                    (&pair, &Schema::Nothing),
                    (&record, &Schema::Nothing),
                    (&record, &empty),
                ] {
                    assert_eq!(
                        subject.subtype_relation_under(other, &Pure, &[]),
                        Relation::Fails,
                        "{subject:?} below {other:?}"
                    );
                }
            }
        }
    }

    // THEORY: a-sequence-splits-across-a-union, records-maps-and-structs
    /// A product is empty where a component is [FCB08, Lem. 6.5], and a record where
    /// a required field is [Cas23, (11)], read a component at a time where the set of
    /// the whole is refused: two patterns over every value sharing no word meet in a set only
    /// the sets empty, and beside a string of at most 584 code points, a table past the state
    /// bound, the product is read empty by its components, by `is_empty` and by the
    /// relation alike, below `nothing` and below every other set.
    #[test]
    fn a_product_beside_a_component_past_the_bounds_is_empty_by_its_components() {
        let none = Schema::meet([over_any("a+"), over_any("b+")]);
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&Pure, &[], &budget);
        assert_eq!(
            none.verdict_rec(&mut cx),
            Verdict::Unknown,
            "the rules leave it open"
        );
        assert!(none.is_empty_with(&Pure, &[]), "and the sets empty it");
        let empty = Schema::record(Vec::new(), Openness::Closed);
        let pairs = Schema::tuple(SeqShape::fixed([Schema::Int, Schema::Int]));
        for most in [583, 584, 5120] {
            let words = Schema::refine(Schema::Str, vec![Constraint::MaxLen(most)]);
            let pair = Schema::tuple(SeqShape::fixed([words.clone(), none.clone()]));
            let field = |name: &str, schema: &Schema| Field {
                name: name.into(),
                schema: schema.clone(),
                required: true,
            };
            let record = Schema::record(
                vec![field("a", &words), field("b", &none)],
                Openness::Closed,
            );
            let attribute = |name: &str, schema: &Schema| Attribute {
                name: name.into(),
                schema: schema.clone(),
            };
            let attributes =
                Schema::attr_record(vec![attribute("a", &words), attribute("b", &none)]);
            for subject in [&pair, &record, &attributes] {
                assert!(subject.is_empty_with(&Pure, &[]), "{subject:?}");
                for other in [&Schema::Nothing, &empty, &pairs] {
                    assert_eq!(
                        subject.subtype_relation_under(other, &Pure, &[]),
                        Relation::Holds,
                        "{subject:?} below {other:?}"
                    );
                }
            }
        }
        let optional = Schema::record(
            vec![Field {
                name: "b".into(),
                schema: none,
                required: false,
            }],
            Openness::Closed,
        );
        assert!(
            !optional.is_empty_with(&Pure, &[]),
            "an absent key is a value"
        );
    }

    /// A union is empty where each member is, read a member at a time where the
    /// set of the whole is refused, and a product holding it is empty by that
    /// component: the union of two patterns over every value sharing no word, which only the
    /// sets empty, and of a product beside a string of at most 584 code points, which
    /// only its components do, holds no value, so a tuple of it holds none either.
    #[test]
    fn a_union_beside_a_component_past_the_bounds_is_empty_by_its_members() {
        let none = Schema::meet([over_any("a+"), over_any("b+")]);
        let words = Schema::refine(Schema::Str, vec![Constraint::MaxLen(584)]);
        let pair = Schema::tuple(SeqShape::fixed([words, none.clone()]));
        let either = Schema::union([none, pair]);
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&Pure, &[], &budget);
        assert_eq!(
            either.verdict_rec(&mut cx),
            Verdict::Unknown,
            "the rules leave it open"
        );
        assert!(
            !either.denotes_no_value(&Pure, &[]),
            "and the sets refuse it whole"
        );
        let holding = Schema::tuple(SeqShape::fixed([either]));
        assert!(holding.is_empty_with(&Pure, &[]));
        assert_eq!(
            holding.subtype_relation_under(&Schema::Nothing, &Pure, &[]),
            Relation::Holds
        );
    }

    /// A value the sets read is held for the query and charged each time it is asked,
    /// so the memo changes no allowance, and what is held is what is read back.
    #[test]
    fn a_value_the_sets_read_is_held_for_the_query() {
        let leaf = pattern("a").complement();
        let budget = Budget::new(DECISION_BUDGET);
        let cx = Cx::new(&Pure, &[], &budget);
        assert_eq!(leaf.a_value_the_sets_read(&cx), Verdict::Inhabited);
        let spent = DECISION_BUDGET - budget.left();
        let key = (cx.query(), Keyed(leaf.clone()));
        assert_eq!(
            VALUES.with_borrow(|held| held.get(&key).copied()),
            Some(true)
        );
        assert_eq!(leaf.a_value_the_sets_read(&cx), Verdict::Inhabited);
        assert_eq!(DECISION_BUDGET - budget.left(), 2 * spent);
        VALUES.with_borrow_mut(|held| held.insert(key, false));
        assert_eq!(leaf.a_value_the_sets_read(&cx), Verdict::Unknown);
        let another = Cx::new(&Pure, &[], &budget);
        assert_eq!(leaf.a_value_the_sets_read(&another), Verdict::Inhabited);
        let second = pattern("b").complement();
        assert_eq!(second.a_value_the_sets_read(&another), Verdict::Inhabited);
        let held = |schema: &Schema| {
            VALUES.with_borrow(|held| held.contains_key(&(another.query(), Keyed(schema.clone()))))
        };
        assert!(held(&leaf) && held(&second), "the memo keeps both answers");
    }

    /// The values held are emptied at the bound the other readings are, so the
    /// finished queries' answers do not pile up on a thread.
    #[test]
    fn the_values_held_are_bounded() {
        VALUES.with_borrow_mut(|held| {
            held.clear();
            for query in 0..READINGS_HELD {
                held.insert((u64::MAX - query as u64, Keyed(Schema::Int)), false);
            }
        });
        let budget = Budget::new(DECISION_BUDGET);
        let cx = Cx::new(&Pure, &[], &budget);
        assert_eq!(
            pattern("a").complement().a_value_the_sets_read(&cx),
            Verdict::Inhabited
        );
        assert_eq!(VALUES.with_borrow(std::collections::HashMap::len), 1);
    }

    /// A second asking starts past the whole pair's reading, which spends no step
    /// and so declines alike: two lists of lists around a back edge meet the depth
    /// bound, and no part of the pair is read by the sets, so the query reads what
    /// its first asking does, and the subject narrowed twice once
    /// ([`Schema::refuted_narrowed_deeper`]), past both.
    #[test]
    fn a_second_asking_does_not_read_the_whole_pair_again() {
        use super::super::goal_tests::goals::pairs_read_by_the_sets;
        fn nested(depth: usize, at: DefIx) -> Schema {
            (0..depth).fold(Schema::Ref(at), |inner, _| {
                Schema::list(SeqShape::homogeneous(inner))
            })
        }
        let defs = [nested(100, DefIx::new(0)), nested(99, DefIx::new(1))];
        let (mine, theirs) = (Schema::Ref(DefIx::new(0)), Schema::Ref(DefIx::new(1)));
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&Pure, &defs, &budget);
        let met = bounds_met();
        let before = pairs_read_by_the_sets();
        let first = mine
            .is_subtype_rec(&theirs, &mut cx)
            .or_else(|| mine.decided_by_sets(&theirs, &mut cx, true));
        let read = pairs_read_by_the_sets() - before;
        assert_eq!(first, Relation::Unknown);
        assert!(read > 0 && asks_again(met, &budget), "{read}");
        let before = pairs_read_by_the_sets();
        assert_eq!(
            mine.subtype_relation_under(&theirs, &Pure, &defs),
            Relation::Unknown
        );
        assert_eq!(pairs_read_by_the_sets() - before, read + 1);
    }

    /// A refinement only the sets read holds a value there, in the asking by leaves
    /// alone, and the half read is the value: one the sets read empty stays open.
    #[test]
    fn a_refinement_is_read_by_the_sets_for_a_value() {
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&Pure, &[], &budget);
        // Over every value, since the rules read the words of a `str`'s patterns.
        let over = |constraints| Schema::refine(Schema::ANYTHING, constraints);
        let word = || Constraint::Regex("a".into());
        let a = over(vec![word()]);
        let none = over(vec![word(), Constraint::MinLen(2)]);
        assert_eq!(a.verdict_rec(&mut cx), Verdict::Unknown);
        cx.reads_leaves = true;
        assert_eq!(a.verdict_rec(&mut cx), Verdict::Inhabited);
        assert_ne!(none.verdict_rec(&mut cx), Verdict::Inhabited);
    }

    /// A step for eight nodes, and none to spend is a stop the second asking reads.
    #[test]
    fn a_refinement_read_for_a_value_is_charged_by_its_nodes() {
        use super::emptiness::NODES_A_STEP;
        let charged = |schema: &Schema| {
            let budget = Budget::new(DECISION_BUDGET);
            let cx = Cx::new(&Pure, &[], &budget);
            schema.a_value_the_sets_read(&cx);
            DECISION_BUDGET - budget.left()
        };
        let a = pattern("a");
        assert!(a.node_count() < NODES_A_STEP);
        assert_eq!(charged(&a), 1);
        // One node short of the figure is one step, and the figure itself two.
        let positions = |n: usize| {
            Schema::refine(
                Schema::tuple(SeqShape::fixed(vec![Schema::Int; n])),
                vec![Constraint::MinLen(n)],
            )
        };
        let around = positions(1).node_count() - 1;
        let (short, at) = (
            positions(NODES_A_STEP - 1 - around),
            positions(NODES_A_STEP - around),
        );
        assert_eq!(short.node_count(), NODES_A_STEP - 1);
        assert_eq!(at.node_count(), NODES_A_STEP);
        assert_eq!(charged(&short), 1);
        assert_eq!(charged(&at), 2);
        let spent = Budget::new(0);
        let cx = Cx::new(&Pure, &[], &spent);
        let met = bounds_met();
        assert_eq!(a.a_value_the_sets_read(&cx), Verdict::Unknown);
        assert_ne!(bounds_met(), met);
    }

    /// A recursion holds a value through a leaf only the sets read, so a shape's
    /// refutation stands. A leaf the sets read empty leaves no value of it to stand
    /// on, and a reference is what they cut.
    #[test]
    fn a_recursion_over_a_leaf_only_the_sets_read_is_refuted() {
        let below = |leaf: Schema| {
            let tuple = Schema::tuple(SeqShape::fixed(vec![Schema::Ref(DefIx::new(0))]));
            let defs = [Schema::union([leaf, tuple])];
            Schema::Ref(DefIx::new(0)).subtype_relation_under(&Schema::Str, &Pure, &defs)
        };
        assert_eq!(below(pattern("a")), Relation::Fails);
        let none = Schema::refine(pattern("a"), vec![Constraint::MinLen(2)]);
        assert_ne!(below(none), Relation::Fails);
        let budget = Budget::new(DECISION_BUDGET);
        let defs = [pattern("a")];
        let mut cx = Cx::new(&Pure, &defs, &budget);
        cx.reads_leaves = true;
        let held = Schema::refine(Schema::Ref(DefIx::new(0)), vec![Constraint::MinLen(1)]);
        assert_eq!(held.a_value_the_sets_read(&cx), Verdict::Unknown);
    }

    /// No step counts a lowering, so this charge is what bounds how many one
    /// asking reads.
    #[test]
    fn a_goal_past_the_steps_left_is_not_read() {
        let budget = Budget::new(LEAF_READING - 1);
        let mut cx = Cx::new(&Pure, &[], &budget);
        cx.reads_leaves = true;
        let (narrow, wide) = (pattern("a"), pattern("[ab]"));
        assert_eq!(narrow.a_goal_declined(&wide, &mut cx), Relation::Unknown);
    }

    #[test]
    fn a_refutation_of_a_goal_stands_on_its_subject() {
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&Pure, &[], &budget);
        cx.reads_leaves = true;
        let (narrow, wide) = (pattern("a"), pattern("[ab]"));
        assert_eq!(wide.a_goal_declined(&narrow, &mut cx), Relation::Fails);
        let none = Schema::refine(pattern("a"), vec![Constraint::MinLen(2)]);
        assert_ne!(none.a_goal_declined(&wide, &mut cx), Relation::Fails);
    }

    #[test]
    fn a_pair_with_no_part_is_not_asked_again() {
        let (narrow, wide) = (pattern("a"), pattern("[ab]"));
        assert!(!narrow.holds_parts());
        assert!(!Schema::union([narrow.clone(), wide]).holds_parts());
        assert!(!narrow.clone().complement().holds_parts());
        for parted in [
            Schema::list(SeqShape::homogeneous(Schema::Int)),
            Schema::tuple(SeqShape::fixed([Schema::Int])),
            Schema::keyed_map(Vec::new(), Vec::new()),
            Schema::Ref(DefIx::new(0)),
        ] {
            assert!(parted.holds_parts(), "{parted:?}");
            assert!(parted.clone().complement().holds_parts(), "{parted:?}");
            assert!(Schema::Union(vec![narrow.clone(), parted].into()).holds_parts());
        }
    }

    /// A meet holding one complement reads the relation it is, so the two routes
    /// to one question answer alike.
    #[test]
    fn the_emptiness_of_the_difference_reads_the_leaf_too() {
        let (defs, at) = lists();
        let (narrow, wide) = (pattern("a"), pattern("[ab]"));
        let (subject, other) = (beside(narrow, &at), beside(wide, &at));
        assert_eq!(below(&subject, &other, &defs), Relation::Holds);
        let difference = Schema::Intersection(vec![subject, other.complement()].into());
        assert!(difference.is_empty_with(&Pure, &defs));
    }
}

/// A supertype proved empty is the bottom, read before the sets read the difference.
mod a_supertype_with_no_value {
    use super::*;

    /// `μt. attr{y: t}`, which no finite value is in.
    fn definition() -> [Schema; 1] {
        [Schema::AttrRecord {
            fields: Arc::from([Attribute {
                name: Arc::from("y"),
                schema: Schema::Ref(DefIx::new(0)),
            }]),
        }]
    }

    #[test]
    fn the_pair_is_the_subjects_own_emptiness() {
        let defs = definition();
        let none = Schema::Ref(DefIx::new(0));
        assert_eq!(
            Schema::Str.subtype_relation_under(&none, &Pure, &defs),
            Relation::Fails
        );
        assert_eq!(
            Schema::Nothing.subtype_relation_under(&none, &Pure, &defs),
            Relation::Holds
        );
        let carrying = Schema::AttrRecord {
            fields: Arc::from([Attribute {
                name: Arc::from("x"),
                schema: none,
            }]),
        };
        assert_eq!(
            Schema::Int.subtype_relation_under(&carrying, &Pure, &defs),
            Relation::Fails,
            "a record of a field with no value holds none"
        );
    }

    #[test]
    fn a_supertype_holding_a_value_or_cut_nowhere_is_not_read() {
        let budget = Budget::new(DECISION_BUDGET);
        let defs = [Schema::union([
            Schema::NoneType,
            Schema::list(SeqShape::homogeneous(Schema::Ref(DefIx::new(0)))),
        ])];
        let mut cx = Cx::new(&Pure, &defs, &budget);
        // Inhabited at `None`.
        let holds = Schema::Ref(DefIx::new(0));
        assert_eq!(
            Schema::Str.a_side_with_no_value(&holds, &mut cx),
            Relation::Unknown
        );
        // Empty, with no reference, and so the sets' own.
        let cut_nowhere = Schema::AttrRecord {
            fields: Arc::from([Attribute {
                name: Arc::from("y"),
                schema: Schema::Nothing,
            }]),
        };
        assert_eq!(
            Schema::Str.a_side_with_no_value(&cut_nowhere, &mut cx),
            Relation::Unknown
        );
    }

    /// The complement of a set with no value is every value.
    #[test]
    fn the_complement_of_a_side_with_no_value_is_the_universe() {
        let defs = definition();
        let everything = Schema::Ref(DefIx::new(0)).complement();
        for (other, answer) in [
            (Schema::Nothing, Relation::Fails),
            (Schema::Int, Relation::Fails),
            (Schema::ANYTHING, Relation::Holds),
        ] {
            assert_eq!(
                everything.subtype_relation_under(&other, &Pure, &defs),
                answer,
                "{other:?}"
            );
        }
    }

    /// A subject only the sets read is refuted through them, and one neither reading
    /// places is left to the readings after this one: answered here, an undecided
    /// subject lost a hundred answers those readings give.
    #[test]
    fn a_subject_read_as_neither_goes_on_to_the_readings_after() {
        let defs = definition();
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&Pure, &defs, &budget);
        let none = Schema::Ref(DefIx::new(0));
        let pattern = Schema::refine(Schema::Str, vec![Constraint::Regex("a".into())]);
        assert_eq!(
            pattern.a_side_with_no_value(&none, &mut cx),
            Relation::Fails
        );
        let opaque = Schema::Refine {
            base: Arc::new(Schema::Int),
            constraints: vec![Constraint::Predicate(PredIx::new(0))].into(),
        };
        assert_eq!(
            opaque.a_side_with_no_value(&none, &mut cx),
            Relation::Unknown
        );
    }
}

/// A table of constants beside what holds them answers as the table.
mod a_table_in_a_meet {
    use super::*;

    fn lit(at: usize) -> Schema {
        Schema::Literal(ConstIx::new(at))
    }

    /// Constants 0 and 2 are integers and 1 a string, and two apart are unequal.
    struct Words;
    impl Constants for Words {}
    impl LeafRelations for Words {
        fn leaf_subtype(&self, sub: &Schema, sup: &Schema) -> Option<bool> {
            match (sub, sup) {
                (Schema::Literal(at), Schema::Int) => Some(at.get() != 1),
                (Schema::Literal(at), Schema::Str) => Some(at.get() == 1),
                (Schema::Literal(at), Schema::Literal(other)) => Some(at == other),
                _ => None,
            }
        }
        fn literals_disjoint(&self, left: ConstIx, right: ConstIx) -> Option<bool> {
            Some(left != right)
        }
    }

    fn read(meet: &[Schema], other: &Schema) -> Relation {
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&Words, &[], &budget);
        the_member_that_is_the_meet(meet, &mut cx).map_or(Relation::Unknown, |member| {
            member.is_subtype_rec(other, &mut cx)
        })
    }

    #[test]
    fn the_tables_own_answer_is_the_meets() {
        let (ints, one) = (Schema::union([lit(0), lit(2)]), lit(0));
        let wider = Schema::union([lit(0), lit(2), lit(1)]);
        assert_eq!(read(&[Schema::Int, one.clone()], &wider), Relation::Holds);
        assert_eq!(read(&[Schema::Int, one], &lit(2)), Relation::Fails);
        assert_eq!(read(&[ints.clone(), Schema::Int], &wider), Relation::Holds);
        assert_eq!(read(&[ints, Schema::Int], &lit(2)), Relation::Fails);
    }

    #[test]
    fn a_member_not_holding_the_table_leaves_the_meet_unread() {
        // The string `1` is no integer, so the meet is smaller than the table.
        assert_eq!(read(&[Schema::Int, lit(1)], &lit(1)), Relation::Unknown);
    }

    #[test]
    fn a_meet_holding_no_table_is_not_read() {
        assert_eq!(
            read(&[Schema::Int, Schema::Str], &lit(0)),
            Relation::Unknown
        );
        let mixed = Schema::union([lit(0), Schema::Str]);
        assert_eq!(read(&[Schema::Int, mixed], &lit(0)), Relation::Unknown);
    }
}

/// A meet is read as a member below all the others where nothing is assumed.
mod a_member_of_a_meet {
    use super::*;

    fn lists() -> (Schema, Schema) {
        let either = Schema::union([Schema::Int, Schema::Str]);
        (
            Schema::list(SeqShape::homogeneous(Schema::Int)),
            Schema::list(SeqShape::homogeneous(either)),
        )
    }

    #[test]
    fn a_member_past_a_table_is_read_only_where_the_query_reads_its_leaves() {
        let (narrow, wide) = lists();
        let members = [wide, narrow.clone()];
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&Pure, &[], &budget);
        assert_eq!(the_member_that_is_the_meet(&members, &mut cx), None);
        cx.reads_leaves = true;
        assert_eq!(
            the_member_that_is_the_meet(&members, &mut cx),
            Some(&narrow)
        );
    }

    #[test]
    fn no_member_is_below_the_others_where_they_are_apart() {
        let lists_of = |item| Schema::list(SeqShape::homogeneous(item));
        let members = [lists_of(Schema::Int), lists_of(Schema::Str)];
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&Pure, &[], &budget);
        cx.reads_leaves = true;
        assert_eq!(the_member_that_is_the_meet(&members, &mut cx), None);
    }

    /// A proof resting on a hypothesis would name a value of the member as a value
    /// of the meet: three open states each decline, with the reading right beside.
    #[test]
    fn no_member_is_read_with_a_hypothesis_open() {
        let (narrow, wide) = lists();
        let members = [wide, narrow.clone()];
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&Pure, &[], &budget);
        cx.reads_leaves = true;
        cx.opening().trail.push((Schema::Int, Schema::Str));
        assert_eq!(the_member_that_is_the_meet(&members, &mut cx), None);
        cx.opening().trail.clear();
        cx.opening().visiting.push(DefIx::new(0));
        assert_eq!(the_member_that_is_the_meet(&members, &mut cx), None);
        cx.opening().visiting.clear();
        assert_eq!(
            the_member_that_is_the_meet(&members, &mut cx),
            Some(&narrow)
        );
    }

    /// The witness guard reads the member: a meet proved to be a member holding no
    /// value holds none, whatever shape refuted it.
    #[test]
    fn a_meet_read_by_its_member_holds_what_the_member_holds() {
        let none = Schema::list(SeqShape::fixed([Schema::Nothing]));
        let wide = Schema::list(SeqShape::homogeneous(Schema::ANYTHING));
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&Pure, &[], &budget);
        cx.reads_leaves = true;
        let meet = Schema::Intersection(vec![wide, none].into());
        assert_ne!(meet.a_meet_read_by_its_member(&mut cx), Relation::Fails);
        assert_eq!(
            Schema::Int.a_meet_read_by_its_member(&mut cx),
            Relation::Unknown,
            "and only a meet is read"
        );
    }
}

/// What a length bound leaves of a set of one member and of a mapping's required
/// fields.
mod one_member {
    use super::*;

    fn at_least(base: Schema, least: usize) -> Schema {
        Schema::refine(base, vec![Constraint::MinLen(least)])
    }

    fn holding(schema: &Schema) -> Relation {
        schema.subtype_relation_under(&Schema::Nothing, &Pure, &[])
    }

    fn set_of(element: Schema) -> Schema {
        Schema::set(element)
    }

    /// One member asks nothing to be apart: the element's own value is the set's,
    /// where it can hash or a subclass of its kind can.
    #[test]
    fn a_set_of_one_member_holds_a_value_of_its_element() {
        let word = at_least(Schema::Str, 1);
        assert_eq!(a_value_can_hash_and_holds(word), Relation::Fails);
        let item = Schema::tuple(SeqShape::fixed(vec![Schema::Int]));
        assert_eq!(a_value_can_hash_and_holds(item), Relation::Fails);
        let record = Schema::keyed_map(vec![field("a", Schema::Int, true)], Vec::new());
        assert_eq!(a_value_can_hash_and_holds(record), Relation::Fails);
        let rows = Schema::list(SeqShape::homogeneous(Schema::Int));
        assert_eq!(
            a_value_can_hash_and_holds(at_least(rows, 1)),
            Relation::Fails,
            "a refinement holds values of its base"
        );
        let hidden = Schema::refine(
            Schema::Instance(ClassIx::new(0)),
            vec![Constraint::MinLen(0)],
        );
        assert_ne!(a_value_can_hash_and_holds(hidden), Relation::Fails);
    }

    fn a_value_can_hash_and_holds(element: Schema) -> Relation {
        holding(&at_least(set_of(element), 1))
    }

    /// A union of what can hash, the verdict's value being any branch's, and so a
    /// union holding a class declines.
    #[test]
    fn a_set_of_one_member_reads_a_union_of_what_can_hash() {
        let pair = |item: Schema| Schema::tuple(SeqShape::fixed(vec![item]));
        let either = Schema::union([pair(Schema::Int), pair(Schema::Str)]);
        assert_eq!(a_value_can_hash_and_holds(either), Relation::Fails);
        let with_a_class = Schema::union([pair(Schema::Int), Schema::Instance(ClassIx::new(0))]);
        assert_ne!(a_value_can_hash_and_holds(with_a_class), Relation::Fails);
    }

    /// A class's values need not hash, so one is no member and no key.
    #[test]
    fn a_set_of_a_class_is_not_read_by_one_value() {
        let class = Schema::Instance(ClassIx::new(0));
        assert_ne!(
            holding(&at_least(set_of(class.clone()), 1)),
            Relation::Fails
        );
        let keyed_by = |key| {
            Schema::mapping(MapClause {
                key,
                value: Schema::Int,
            })
        };
        assert_ne!(holding(&at_least(keyed_by(class), 1)), Relation::Fails);
        let word = at_least(Schema::Str, 1);
        assert_eq!(holding(&at_least(keyed_by(word), 1)), Relation::Fails);
    }

    fn field(name: &str, schema: Schema, required: bool) -> Field {
        Field {
            name: name.into(),
            schema,
            required,
        }
    }

    /// Constants of one kind, each its own value.
    struct Numbers;

    impl Constants for Numbers {}

    impl LeafRelations for Numbers {
        fn leaf_subtype(&self, _: &Schema, _: &Schema) -> Option<bool> {
            None
        }

        fn literal_kind(&self, _: ConstIx) -> Option<Kind> {
            Some(Kind::Int)
        }

        fn literals_disjoint(&self, left: ConstIx, right: ConstIx) -> Option<bool> {
            Some(left != right)
        }
    }

    /// A set's own lengths leave a length out as a written bound does: each item of
    /// the pair is in a branch, so only its length refutes.
    #[test]
    fn a_set_refuses_a_length_its_element_does_not_hold() {
        let constant = |index| Schema::Literal(ConstIx::new(index));
        let pair = Schema::set(Schema::union([constant(0), constant(1)]));
        let each = Schema::union([Schema::set(constant(0)), Schema::set(constant(1))]);
        assert_eq!(
            pair.subtype_relation_under(&each, &Numbers, &[]),
            Relation::Fails
        );
        let any_number = Schema::union([Schema::set(constant(0)), Schema::set(Schema::Int)]);
        assert_ne!(
            pair.subtype_relation_under(&any_number, &Numbers, &[]),
            Relation::Holds
        );
        let either = Schema::union([constant(0), constant(1), constant(2)]);
        assert_eq!(
            pair.subtype_relation_under(&Schema::set(either), &Numbers, &[]),
            Relation::Holds
        );
    }

    /// A mapping's own lengths leave a length out as a written bound does, of a
    /// subject holding every length.
    #[test]
    fn a_mapping_refuses_a_length_its_shape_does_not_hold() {
        let dict = Schema::keyed_map(
            Vec::new(),
            vec![MapClause {
                key: Schema::Str,
                value: Schema::Int,
            }],
        );
        let below =
            |subject: &Schema, other: &Schema| subject.subtype_relation_under(other, &Pure, &[]);
        let empty = Schema::keyed_map(Vec::new(), Vec::new());
        let one = Schema::keyed_map(vec![field("a", Schema::Int, false)], Vec::new());
        assert_eq!(below(&at_least(dict.clone(), 1), &empty), Relation::Fails);
        assert_eq!(below(&at_least(dict.clone(), 2), &one), Relation::Fails);
        // Bounds the supertype's lengths take in leave nothing out.
        let at_most_one = Schema::refine(dict.clone(), vec![Constraint::MaxLen(1)]);
        assert_ne!(below(&at_most_one, &one), Relation::Holds);
        let none = Schema::refine(dict, vec![Constraint::MaxLen(0)]);
        assert_eq!(below(&none, &empty), Relation::Holds);
    }

    /// The value holding the required fields alone, under bounds admitting that many.
    #[test]
    fn a_mapping_under_bounds_admitting_its_required_fields_holds_them() {
        let optional = Schema::keyed_map(vec![field("a", Schema::Int, false)], Vec::new());
        assert_eq!(holding(&at_least(optional.clone(), 0)), Relation::Fails);
        let required = Schema::keyed_map(vec![field("a", Schema::Int, true)], Vec::new());
        let exactly = Schema::refine(required, vec![Constraint::MinLen(1), Constraint::MaxLen(1)]);
        assert_eq!(holding(&exactly), Relation::Fails);
        // The rules read it so before any reading of the leaves: a greatest
        // length equal to the required count admits them.
        assert_eq!(exactly.verdict_under(&Pure), Verdict::Inhabited);
        // A maximum past the required fields leaves them the value.
        let at_most = Schema::refine(optional.clone(), vec![Constraint::MaxLen(1)]);
        assert_eq!(holding(&at_most), Relation::Fails);
        // A least length counting every name of a closed record leaves the
        // record requiring them, whose value it holds.
        assert_eq!(holding(&at_least(optional, 1)), Relation::Fails);
        // Past the required fields, and short of every name, as many optional ones
        // as the bound asks for hold a value, and one with no reading of a value is
        // not counted.
        let opaque = Schema::refine(
            Schema::ANYTHING,
            vec![Constraint::Predicate(PredIx::new(0))],
        );
        let four = Schema::keyed_map(
            vec![
                field("a", Schema::Int, false),
                field("b", opaque.clone(), false),
                field("c", Schema::Int, false),
                field("d", opaque.clone(), false),
            ],
            Vec::new(),
        );
        assert_eq!(holding(&at_least(four.clone(), 2)), Relation::Fails);
        assert_ne!(holding(&at_least(four, 3)), Relation::Fails);
        // A required field with no reading of a value leaves the mapping open.
        let unread = Schema::keyed_map(vec![field("a", opaque, true)], Vec::new());
        assert_ne!(holding(&at_least(unread, 1)), Relation::Fails);
    }
}

/// What a position or a clause holding no value leaves of a container, and what two
/// sequences hold where a position they share meets in nothing.
mod an_empty_position {
    use super::emptiness::sequences_meeting_in_nothing;
    use super::*;
    use crate::ir::ClassIx;

    /// `μt. tuple[t]`, which no finite value is in.
    fn no_value() -> (Schema, [Schema; 1]) {
        let at = Schema::Ref(DefIx::new(0));
        let tuple = Schema::tuple(SeqShape::fixed(vec![at.clone()]));
        (at, [tuple])
    }

    fn list_of(element: Schema) -> Schema {
        Schema::list(SeqShape::homogeneous(element))
    }

    /// An element with no value leaves the empty list, inside a maximum of zero, and
    /// a minimum it misses declines.
    #[test]
    fn a_list_of_no_value_holds_the_empty_list_alone() {
        let (at, defs) = no_value();
        let empty = Schema::refine(list_of(Schema::Int), vec![Constraint::MaxLen(0)]);
        let subject = list_of(at);
        assert_eq!(
            subject.subtype_relation_under(&empty, &Pure, &defs),
            Relation::Holds
        );
        let some = Schema::refine(list_of(Schema::Int), vec![Constraint::MinLen(1)]);
        assert_ne!(
            subject.subtype_relation_under(&some, &Pure, &defs),
            Relation::Holds
        );
    }

    #[test]
    fn the_prefix_alone_is_read_only_of_a_tail_with_no_value() {
        let (at, defs) = no_value();
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&Pure, &defs, &budget);
        let most = [Constraint::MaxLen(0)];
        assert!(list_of(at).holds_its_prefix_alone_within(&most, &mut cx));
        assert!(!list_of(Schema::Int).holds_its_prefix_alone_within(&most, &mut cx));
        assert!(!Schema::Int.holds_its_prefix_alone_within(&most, &mut cx));
        let fixed = Schema::list(SeqShape::fixed(vec![Schema::Int]));
        assert!(!fixed.holds_its_prefix_alone_within(&most, &mut cx));
        // A prefix meets a minimum up to its own length, and no further.
        let (defs_at, defs) = no_value();
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&Pure, &defs, &budget);
        let prefixed = Schema::list(SeqShape {
            prefix: vec![Schema::Int].into(),
            tail: Some(Arc::new(defs_at)),
        });
        let within = |least: usize| [Constraint::MinLen(least), Constraint::MaxLen(1)];
        assert!(prefixed.holds_its_prefix_alone_within(&within(1), &mut cx));
        assert!(!prefixed.holds_its_prefix_alone_within(&within(2), &mut cx));
    }

    /// A clause whose key holds no value names no key, and carries no entry: the
    /// mapping holds `{}` alone, below the closed record and below a mapping of
    /// another key. A key holding a value is refused as before.
    #[test]
    fn a_clause_whose_key_holds_no_value_carries_no_entry() {
        let (at, defs) = no_value();
        let closed = Schema::keyed_map(Vec::new(), Vec::new());
        let keyed = |key: Schema| {
            Schema::keyed_map(
                Vec::new(),
                vec![MapClause {
                    key,
                    value: Schema::Int,
                }],
            )
        };
        let apart = Schema::Intersection(vec![Schema::Str, Schema::Int].into());
        for key in [at, apart] {
            assert_eq!(
                keyed(key.clone()).subtype_relation_under(&closed, &Pure, &defs),
                Relation::Holds,
                "{key:?}"
            );
        }
        assert_eq!(
            keyed(Schema::Str).subtype_relation_under(&closed, &Pure, &defs),
            Relation::Fails
        );
    }

    /// An optional field holding no value is never present, so a supertype with no
    /// clause reading its name holds the record; a clause the rules cannot read
    /// declined it.
    #[test]
    fn an_optional_field_holding_no_value_is_never_present() {
        let (at, defs) = no_value();
        let field = |schema: Schema| {
            Schema::keyed_map(
                vec![Field {
                    name: "a".into(),
                    schema,
                    required: false,
                }],
                Vec::new(),
            )
        };
        let unread = Schema::keyed_map(
            Vec::new(),
            vec![MapClause {
                key: Schema::Instance(ClassIx::new(0)),
                value: Schema::Bool,
            }],
        );
        assert_eq!(
            field(at).subtype_relation_under(&unread, &Pure, &defs),
            Relation::Holds
        );
        assert_ne!(
            field(Schema::Int).subtype_relation_under(&unread, &Pure, &defs),
            Relation::Holds
        );
    }

    /// A clause with no value carries no entry, so nothing is left for the supertype
    /// to refuse. A clause holding a value is refused as before.
    #[test]
    fn a_clause_of_no_value_carries_no_entry() {
        let (at, defs) = no_value();
        let closed = Schema::keyed_map(Vec::new(), Vec::new());
        let clause = |value: Schema| {
            Schema::keyed_map(
                Vec::new(),
                vec![MapClause {
                    key: Schema::Str,
                    value,
                }],
            )
        };
        assert_eq!(
            clause(at).subtype_relation_under(&closed, &Pure, &defs),
            Relation::Holds
        );
        assert_eq!(
            clause(Schema::Int).subtype_relation_under(&closed, &Pure, &defs),
            Relation::Fails
        );
    }

    /// A position both hold of every value meets in nothing: each item of `μt.
    /// list[t]` is a list, which `int` is not. A list that may be empty shares `[]`
    /// with it, and a meet at a position past one prefix reads the other's tail.
    /// A bound names the positions a value holds as a prefix does, on either side,
    /// and past every prefix the two tails are read once, however many it asks for.
    #[test]
    fn a_bound_names_the_positions_its_values_hold() {
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&NoLeafRelations, &[], &budget);
        let least = |item, n| Schema::refine(list_of(item), vec![Constraint::MinLen(n)]);
        let most = |item, n| Schema::refine(list_of(item), vec![Constraint::MaxLen(n)]);
        for pair in [
            [least(Schema::Int, 1), list_of(Schema::Str)],
            [list_of(Schema::Int), least(Schema::Str, 1)],
            [least(Schema::Int, 1), most(Schema::Str, 3)],
            [most(Schema::Int, 3), least(Schema::Str, 1)],
            [least(Schema::Int, crate::ir::LONGEST), list_of(Schema::Str)],
        ] {
            assert_eq!(
                sequences_meeting_in_nothing(&pair, &mut cx),
                Verdict::Empty,
                "{pair:?}"
            );
        }
        for pair in [
            [most(Schema::Int, 3), list_of(Schema::Str)],
            [least(Schema::Int, 0), list_of(Schema::Str)],
            [most(Schema::Int, 1), most(Schema::Str, 3)],
            [least(Schema::Int, crate::ir::LONGEST), list_of(Schema::Int)],
        ] {
            assert_eq!(
                sequences_meeting_in_nothing(&pair, &mut cx),
                Verdict::Unknown,
                "{pair:?}"
            );
        }
    }

    /// A bound reaches a tail past a prefix, and only as far as it asks: the first
    /// item of `(int, *str)` is an `int`, and the second is what a list of `int` holds
    /// no value of, which one item does not reach.
    #[test]
    fn a_bound_reaches_a_tail_past_a_prefix() {
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&NoLeafRelations, &[], &budget);
        let mixed = Schema::list(SeqShape {
            prefix: vec![Schema::Int].into(),
            tail: Some(Arc::new(Schema::Str)),
        });
        let least = |n| Schema::refine(list_of(Schema::Int), vec![Constraint::MinLen(n)]);
        assert_eq!(
            sequences_meeting_in_nothing(&[mixed.clone(), least(2)], &mut cx),
            Verdict::Empty
        );
        assert_eq!(
            sequences_meeting_in_nothing(&[mixed, least(1)], &mut cx),
            Verdict::Unknown
        );
    }

    #[test]
    fn two_sequences_meet_in_nothing_at_a_position_both_hold() {
        let at = Schema::Ref(DefIx::new(0));
        let defs = [list_of(at.clone())];
        let fixed = Schema::list(SeqShape::fixed(vec![Schema::Int, Schema::NoneType]));
        assert_eq!(
            fixed.subtype_relation_under(&at.clone().complement(), &Pure, &defs),
            Relation::Holds
        );
        assert_ne!(
            list_of(Schema::Int).subtype_relation_under(&at.clone().complement(), &Pure, &defs),
            Relation::Holds
        );
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&Pure, &[], &budget);
        let ints = list_of(Schema::Int);
        assert_eq!(
            sequences_meeting_in_nothing(&[fixed.clone(), list_of(Schema::Str)], &mut cx),
            Verdict::Empty
        );
        assert_eq!(
            sequences_meeting_in_nothing(&[fixed, ints.clone()], &mut cx),
            Verdict::Empty,
            "the second position holds a None in one and an int in the other"
        );
        let two = Schema::list(SeqShape::fixed(vec![Schema::Int, Schema::Int]));
        assert_eq!(
            sequences_meeting_in_nothing(&[two, ints], &mut cx),
            Verdict::Unknown
        );
    }

    /// Every sequence of a meet is read at once: the bound that names a position
    /// may sit on a member whose items meet the others'. Each pair of `list[int]`,
    /// `list[str]` and a list of at least one item holds `[]` or `[1]` or `["s"]`,
    /// and the three hold none -- the shape a translation from JSON Schema writes
    /// for `minItems` beside the items' own type.
    #[test]
    fn every_sequence_of_a_meet_is_read_at_once() {
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&NoLeafRelations, &[], &budget);
        let any = Schema::Anything(Spelling::Any);
        let least = Schema::refine(list_of(any.clone()), vec![Constraint::MinLen(1)]);
        let three = [list_of(Schema::Int), list_of(Schema::Str), least.clone()];
        for pair in [[0, 1], [0, 2], [1, 2]] {
            let pair = [three[pair[0]].clone(), three[pair[1]].clone()];
            assert_eq!(
                sequences_meeting_in_nothing(&pair, &mut cx),
                Verdict::Unknown,
                "{pair:?}"
            );
        }
        assert_eq!(
            sequences_meeting_in_nothing(&three, &mut cx),
            Verdict::Empty
        );
        let either = list_of(Schema::union([Schema::Int, Schema::Str]));
        assert_eq!(
            sequences_meeting_in_nothing(&[list_of(Schema::Int), either, least], &mut cx),
            Verdict::Unknown
        );
        let tuples = |item| Schema::tuple(SeqShape::homogeneous(item));
        let at_least_one = Schema::refine(tuples(any), vec![Constraint::MinLen(1)]);
        assert_eq!(
            sequences_meeting_in_nothing(
                &[tuples(Schema::Bytes), at_least_one, tuples(Schema::Float)],
                &mut cx
            ),
            Verdict::Empty
        );
    }

    /// A member of fixed shape that ends before a position every value of the meet
    /// holds holds no value of the meet: `(int,)` has one item, and a list of at
    /// least two has two.
    #[test]
    fn a_fixed_shape_ending_before_a_held_position_holds_none() {
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&NoLeafRelations, &[], &budget);
        let one = Schema::list(SeqShape::fixed(vec![Schema::Int]));
        let least = |n| Schema::refine(list_of(Schema::Int), vec![Constraint::MinLen(n)]);
        assert_eq!(
            sequences_meeting_in_nothing(&[one.clone(), least(2)], &mut cx),
            Verdict::Empty
        );
        assert_eq!(
            sequences_meeting_in_nothing(&[one, least(1)], &mut cx),
            Verdict::Unknown
        );
    }

    /// The census of the MCP reference servers met this meet in a thousand cells:
    /// a list of at least one item, a list of words, and a list of records over the
    /// JSON values with a required key. It holds no value.
    #[test]
    fn a_list_of_words_of_at_least_one_item_meets_a_list_of_records_in_nothing() {
        // The JSON values, `μj. None | bool | int | float | str | list[j] | dict[str, j]`.
        let json = Schema::Ref(DefIx::new(0));
        let defs = [Schema::union([
            Schema::NoneType,
            Schema::Bool,
            Schema::Int,
            Schema::Float,
            Schema::Str,
            list_of(json.clone()),
            Schema::keyed_map(
                Vec::new(),
                vec![MapClause {
                    key: Schema::Str,
                    value: json.clone(),
                }],
            ),
        ])];
        let record = Schema::meet([
            Schema::keyed_map(
                Vec::new(),
                vec![MapClause {
                    key: Schema::Str,
                    value: json,
                }],
            ),
            Schema::record(vec![field("t", Schema::Str, true)], Openness::Closed),
        ]);
        let least = Schema::refine(
            list_of(Schema::Anything(Spelling::Any)),
            vec![Constraint::MinLen(1)],
        );
        let cell = Schema::meet([list_of(Schema::Str), least, list_of(record)]);
        assert!(cell.is_empty_under(&defs));
    }
}

/// A subject of a builtin kind against a table of constants, a literal pinning its
/// constant's exact type.
mod a_plain_value {
    use super::*;

    /// A table: a word, a second word, a constant of no builtin kind and an `int`.
    pub(super) struct Table;

    pub(super) const WORD: ConstIx = ConstIx::new(0);
    const MEMBER: ConstIx = ConstIx::new(2);
    const BIG: ConstIx = ConstIx::new(3);

    impl Constants for Table {
        fn constant(&self, index: ConstIx) -> Option<Operand> {
            match index.get() {
                0 => Some(Operand::Word(b"a".to_vec(), Kind::Str)),
                1 => Some(Operand::Word(b"b".to_vec(), Kind::Str)),
                _ => None,
            }
        }
    }

    impl LeafRelations for Table {
        fn leaf_subtype(&self, _: &Schema, _: &Schema) -> Option<bool> {
            None
        }

        fn literal_kind(&self, constant: ConstIx) -> Option<Kind> {
            match constant.get() {
                0 | 1 => Some(Kind::Str),
                3 => Some(Kind::Int),
                _ => None,
            }
        }
        fn literal_of_no_kind(&self, constant: ConstIx) -> bool {
            constant == MEMBER
        }
    }

    fn read(subject: &Schema, other: &Schema) -> Relation {
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&Table, &[], &budget);
        subject.a_plain_value_outside_a_table(other, &mut cx)
    }

    /// Every kind but `left_out`, held by a schema the walk reads kind by kind.
    fn all_but(left_out: &[Kind]) -> Schema {
        Schema::union(
            [
                (Kind::NoneType, Schema::NoneType),
                (Kind::Bool, Schema::Bool),
                (Kind::Int, Schema::Int),
                (Kind::Float, Schema::Float),
                (Kind::Str, Schema::Str),
                (Kind::Bytes, Schema::Bytes),
                (
                    Kind::List,
                    Schema::list(SeqShape::homogeneous(Schema::ANYTHING)),
                ),
                (
                    Kind::Tuple,
                    Schema::tuple(SeqShape::homogeneous(Schema::ANYTHING)),
                ),
                (Kind::Set, Schema::set(Schema::ANYTHING)),
                (Kind::FrozenSet, Schema::frozen_set(Schema::ANYTHING)),
                (
                    Kind::Dict,
                    Schema::keyed_map(
                        Vec::new(),
                        vec![MapClause {
                            key: Schema::ANYTHING,
                            value: Schema::ANYTHING,
                        }],
                    ),
                ),
            ]
            .into_iter()
            .filter(|(kind, _)| !left_out.contains(kind))
            .map(|(_, schema)| schema),
        )
    }

    /// A constant the oracle declines may be of any kind, the subject's among
    /// them, so it refutes nothing: `None` is not outside a table of one, which
    /// is below `Literal[None]` where the constant is `None`, and the table's
    /// complement is not outside every value but `None` on `None`, which it
    /// holds only where the constant is not `None`.
    #[test]
    fn a_constant_the_oracle_declines_refutes_nothing() {
        let table = Schema::Literal(ConstIx::new(0));
        assert_ne!(
            Schema::NoneType.subtype_relation_under(&table, &NoLeafRelations, &[]),
            Relation::Fails
        );
        assert_ne!(
            table.complement().subtype_relation_under(
                &Schema::NoneType.complement(),
                &NoLeafRelations,
                &[]
            ),
            Relation::Fails
        );
    }

    #[test]
    fn the_complement_of_a_table_holds_a_plain_value_of_a_kind_it_has_no_constant_of() {
        let beside = table(&[MEMBER]).complement();
        assert_eq!(read(&beside, &Schema::Str), Relation::Fails);
        assert_eq!(
            read(&beside, &all_but(&[Kind::Bytes])),
            Relation::Fails,
            "the last kind read"
        );
        assert_eq!(read(&beside, &all_but(&[])), Relation::Unknown);
        assert_eq!(read(&beside, &Schema::ANYTHING), Relation::Unknown);
    }

    /// A constant of a kind leaves that kind unread, and a supertype that may hold a
    /// kind leaves it unread, so what is left is a kind neither has.
    #[test]
    fn a_kind_the_table_or_the_supertype_holds_is_not_read() {
        let words = table(&[WORD, MEMBER]).complement();
        assert_eq!(read(&words, &all_but(&[Kind::Str])), Relation::Unknown);
        assert_eq!(
            read(&words, &all_but(&[Kind::Int, Kind::Bool])),
            Relation::Fails,
            "every boolean being an integer, a supertype holding either may hold both"
        );
        let two_words = table(&[WORD, ConstIx::new(1)]).complement();
        assert_eq!(read(&two_words, &all_but(&[Kind::Str])), Relation::Unknown);
        let big = table(&[BIG]).complement();
        assert_eq!(read(&big, &all_but(&[Kind::Int])), Relation::Unknown);
        assert_eq!(read(&big, &all_but(&[Kind::Str])), Relation::Fails);
    }

    /// A class on the right is asked of the oracle, kind by kind: one laying down
    /// lists alone holds no plain `None`, and one the oracle cannot say holds any.
    #[test]
    fn the_kinds_of_a_class_on_the_right_are_the_oracles() {
        let budget = Budget::new(DECISION_BUDGET);
        let cx = Cx::new(&Kinded, &[], &budget);
        let member = Schema::Literal(ConstIx::new(0));
        assert!(member.plain_kind_beside_a_table(&Schema::Instance(ClassIx::new(0)), &cx));
        assert!(!member.plain_kind_beside_a_table(&Schema::Instance(ClassIx::new(1)), &cx));
    }

    #[test]
    fn the_complement_of_what_is_no_table_is_not_read() {
        assert_eq!(
            read(&Schema::Int.complement(), &Schema::Str),
            Relation::Unknown
        );
    }

    fn table(constants: &[ConstIx]) -> Schema {
        Schema::Union(
            constants
                .iter()
                .map(|constant| Schema::Literal(*constant))
                .collect::<Vec<_>>()
                .into(),
        )
    }

    /// A plain value is of its exact type, which no constant here is.
    #[test]
    fn a_value_of_a_kind_no_constant_is_of_is_outside() {
        let list = Schema::list(SeqShape::homogeneous(Schema::Str));
        assert_eq!(read(&list, &Schema::Literal(MEMBER)), Relation::Fails);
        assert_eq!(
            read(&Schema::Str, &Schema::Literal(MEMBER)),
            Relation::Fails
        );
        assert_eq!(read(&Schema::Bool, &Schema::Literal(BIG)), Relation::Fails);
        assert_eq!(read(&Schema::Str, &table(&[MEMBER, BIG])), Relation::Fails);
    }

    /// One constant of the subject's exact type leaves the value's equality to read.
    #[test]
    fn a_constant_of_the_subjects_kind_says_nothing() {
        assert_eq!(
            read(&Schema::Str, &Schema::Literal(WORD)),
            Relation::Unknown
        );
        assert_eq!(
            read(&Schema::Str, &table(&[MEMBER, WORD])),
            Relation::Unknown
        );
        assert_eq!(read(&Schema::Int, &Schema::Literal(BIG)), Relation::Unknown);
    }

    /// A subject with no value refutes nothing, and neither a class nor another
    /// shape of supertype is read.
    #[test]
    fn a_subject_with_no_value_or_no_kind_is_not_read() {
        let none = Schema::refine(
            Schema::Str,
            vec![Constraint::MinLen(2), Constraint::MaxLen(1)],
        );
        assert_eq!(read(&none, &Schema::Literal(MEMBER)), Relation::Unknown);
        let class = Schema::Instance(ClassIx::new(0));
        assert_eq!(read(&class, &Schema::Literal(MEMBER)), Relation::Unknown);
        assert_eq!(read(&Schema::Str, &Schema::Int), Relation::Unknown);
    }
}

/// A mapping's clauses read beside a table, and over a language of keys.
mod a_clause_beside_a_table {
    use super::a_plain_value::{Table, WORD};
    use super::records::{
        a_constant_of_theirs_refuted, a_word_no_clause_reads, leaves_the_name_out_of_a_table,
    };
    use super::*;

    const WORD_B: ConstIx = ConstIx::new(1);

    fn field(name: &str) -> Field {
        Field {
            name: name.into(),
            schema: Schema::Int,
            required: false,
        }
    }

    fn clause(key: Schema, value: Schema) -> MapClause {
        MapClause { key, value }
    }

    fn word(text: &str) -> Schema {
        Schema::refine(Schema::Str, vec![Constraint::Regex(text.to_owned())])
    }

    fn a_constant(mine: &MapClause, fa: &[Field], fb: &[Field], db: &[MapClause]) -> Relation {
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&Table, &[], &budget);
        a_constant_of_theirs_refuted(mine, fa, fb, db, &mut None, &mut Vec::new(), &mut cx)
    }

    fn a_word(mine: &MapClause, fa: &[Field], fb: &[Field], db: &[MapClause]) -> Relation {
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&Table, &[], &budget);
        a_word_no_clause_reads(mine, fa, fb, db, &mut None, &mut cx)
    }

    /// A key of every word beside keys that are tables of constants alone holds a word
    /// none names, with no set built: a table of 4,096 words, which the sets' reading
    /// of the language declines, is refuted as a table of one word is.
    #[test]
    fn a_key_of_every_word_escapes_a_table_of_any_size() {
        /// A pool reading constant `i` as the word `w{i}`.
        struct Words;
        impl Constants for Words {
            fn constant(&self, index: ConstIx) -> Option<Operand> {
                Some(Operand::Word(
                    format!("w{}", index.get()).into_bytes(),
                    Kind::Str,
                ))
            }
        }
        impl LeafRelations for Words {
            fn leaf_subtype(&self, _: &Schema, _: &Schema) -> Option<bool> {
                None
            }
            fn literal_kind(&self, _: ConstIx) -> Option<Kind> {
                Some(Kind::Str)
            }
        }
        let table = Schema::Union(
            (0..4096)
                .map(|at| Schema::Literal(ConstIx::new(at)))
                .collect(),
        );
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&Words, &[], &budget);
        let every_word = clause(Schema::Str, Schema::Int);
        let theirs = [clause(table, Schema::Int)];
        assert_eq!(
            a_word_no_clause_reads(&every_word, &[], &[], &theirs, &mut None, &mut cx),
            Relation::Fails
        );
        // A key of one word the table names, and keys holding every word, leave none.
        let one_word = clause(word("w0"), Schema::Int);
        assert_eq!(
            a_word_no_clause_reads(&one_word, &[], &[], &theirs, &mut None, &mut cx),
            Relation::Unknown
        );
        let every_key = [clause(Schema::Str, Schema::Int)];
        assert_eq!(
            a_word_no_clause_reads(&every_word, &[], &[], &every_key, &mut None, &mut cx),
            Relation::Unknown
        );
    }

    /// A constant of `b`'s, of a kind `mine` holds whole, carries a value `mine`
    /// allows and that clause forbids, whatever other fields either side declares.
    #[test]
    fn a_constant_of_theirs_refutes_a_clause_holding_its_kind() {
        let mine = clause(Schema::Str, Schema::Str);
        let theirs = [clause(Schema::Literal(WORD), Schema::Bool)];
        assert_eq!(a_constant(&mine, &[], &[], &theirs), Relation::Fails);
        let other = [field("z")];
        assert_eq!(a_constant(&mine, &other, &[], &theirs), Relation::Fails);
        assert_eq!(a_constant(&mine, &[], &other, &theirs), Relation::Fails);
    }

    /// A key a field names is the field's, on either side, and a clause not holding
    /// the constant's kind has no such entry.
    #[test]
    fn a_constant_a_field_names_or_a_clause_does_not_hold_reads_nothing() {
        let theirs = [clause(Schema::Literal(WORD), Schema::Bool)];
        let mine = clause(Schema::Str, Schema::Str);
        let named = [field("a")];
        assert_eq!(a_constant(&mine, &named, &[], &theirs), Relation::Unknown);
        assert_eq!(a_constant(&mine, &[], &named, &theirs), Relation::Unknown);
        let bytes = clause(Schema::Bytes, Schema::Str);
        assert_eq!(a_constant(&bytes, &[], &[], &theirs), Relation::Unknown);
    }

    /// Two clauses reading the constant decline, each refuting on a value of its
    /// own, and a value inside the one reader refutes nothing.
    #[test]
    fn a_constant_read_twice_or_inside_its_reader_refutes_nothing() {
        let mine = clause(Schema::Str, Schema::Str);
        let twice = [
            clause(Schema::Literal(WORD), Schema::Bool),
            clause(Schema::Literal(WORD), Schema::Bytes),
        ];
        assert_eq!(a_constant(&mine, &[], &[], &twice), Relation::Unknown);
        let inside = [clause(Schema::Literal(WORD), Schema::Str)];
        assert_eq!(a_constant(&mine, &[], &[], &inside), Relation::Unknown);
    }

    /// A word the keys of `b` leave out is an entry no clause reads, with no field
    /// beside it to read the word first.
    #[test]
    fn a_word_no_clause_reads_refutes() {
        let mine = clause(word("a|b"), Schema::Int);
        let theirs = [clause(word("a"), Schema::Int)];
        assert_eq!(a_word(&mine, &[], &[], &theirs), Relation::Fails);
        let named = [field("z")];
        assert_eq!(a_word(&mine, &named, &[], &theirs), Relation::Unknown);
        assert_eq!(a_word(&mine, &[], &named, &theirs), Relation::Unknown);
        // Inside the keys of `b` no word is left out, and a key of another kind may
        // not hash.
        let inside = clause(word("a"), Schema::Int);
        let wider = [clause(word("a|b"), Schema::Int)];
        assert_eq!(a_word(&inside, &[], &[], &wider), Relation::Unknown);
        let items = clause(
            Schema::list(SeqShape::homogeneous(Schema::Int)),
            Schema::Int,
        );
        assert_eq!(a_word(&items, &[], &[], &theirs), Relation::Unknown);
    }

    /// The complement of a table holds a name the table leaves out, and of a whole
    /// kind it says nothing a name can read.
    #[test]
    fn a_tables_complement_holds_a_name_it_leaves_out() {
        let outside = Schema::Literal(WORD).complement();
        assert!(leaves_the_name_out_of_a_table(&outside, "b", &Table));
        assert!(!leaves_the_name_out_of_a_table(&outside, "a", &Table));
        let both =
            Schema::Union(vec![Schema::Literal(WORD), Schema::Literal(WORD_B)].into()).complement();
        assert!(!leaves_the_name_out_of_a_table(&both, "b", &Table));
        assert!(!leaves_the_name_out_of_a_table(
            &Schema::Str.complement(),
            "b",
            &Table
        ));
        assert!(!leaves_the_name_out_of_a_table(&Schema::Str, "b", &Table));
    }
}

mod one_refinement {
    use super::*;

    fn map() -> Schema {
        Schema::keyed_map(
            Vec::new(),
            vec![MapClause {
                key: Schema::Str,
                value: Schema::Int,
            }],
        )
    }

    fn words() -> Schema {
        Schema::keyed_map(
            Vec::new(),
            vec![MapClause {
                key: Schema::Str,
                value: Schema::Str,
            }],
        )
    }

    fn list_of(item: Schema) -> Schema {
        Schema::list(SeqShape::homogeneous(item))
    }

    fn lengths(base: &Schema, least: usize, most: usize) -> Schema {
        Schema::refine(
            base.clone(),
            vec![Constraint::MinLen(least), Constraint::MaxLen(most)],
        )
    }

    fn at_least(base: &Schema, least: usize) -> Schema {
        Schema::refine(base.clone(), vec![Constraint::MinLen(least)])
    }

    fn at_most(base: &Schema, most: usize) -> Schema {
        Schema::refine(base.clone(), vec![Constraint::MaxLen(most)])
    }

    fn verdict(schema: &Schema) -> Verdict {
        schema.verdict_under(&NoLeafRelations)
    }

    #[test]
    fn a_meet_of_bounds_over_one_map_holds_what_the_one_refinement_holds() {
        let meet = Schema::meet([at_most(&map(), 2), lengths(&map(), 2, 3)]);
        assert!(matches!(meet, Schema::Intersection(_)));
        assert_eq!(verdict(&meet), Verdict::Inhabited);
        assert_eq!(
            meet.subtype_relation_under(&Schema::Nothing, &NoLeafRelations, &[]),
            Relation::Fails
        );
    }

    /// A mapping of `str` to `int` and one of `str` to `str` share only the empty
    /// dict, which a length of one leaves out, and no reading before this one says
    /// so: read as one refinement of the first base, the meet would hold a value.
    #[test]
    fn a_meet_over_two_bases_is_no_one_refinement() {
        let meet = Schema::meet([at_least(&map(), 1), at_least(&words(), 1)]);
        assert_ne!(verdict(&meet), Verdict::Inhabited);
    }

    #[test]
    fn a_member_of_another_base_is_not_read_past() {
        let meet = Schema::meet([
            at_least(&map(), 1),
            at_most(&map(), 3),
            at_least(&words(), 1),
        ]);
        assert_ne!(verdict(&meet), Verdict::Inhabited);
    }

    #[test]
    fn a_refined_branch_of_a_union_is_read_with_what_narrows_it() {
        let ints = list_of(Schema::Int);
        let three = |branches: [Schema; 2]| {
            let item = lengths(&Schema::union(branches), 3, 3);
            lengths(&list_of(item), 1, 1)
        };
        assert_eq!(
            verdict(&three([lengths(&ints, 1, 1), at_least(&ints, 2)])),
            Verdict::Inhabited
        );
        assert_eq!(
            verdict(&three([lengths(&ints, 1, 1), lengths(&ints, 2, 2)])),
            Verdict::Empty
        );
    }
}

mod attributes_apart {
    use super::*;

    fn carrying(fields: Vec<(&str, Schema)>) -> Schema {
        Schema::attr_record(
            fields
                .into_iter()
                .map(|(name, schema)| attribute(name, schema))
                .collect(),
        )
    }

    fn apart(left: &Schema, right: &Schema) -> bool {
        left.disjoint_with(right, &NoLeafRelations)
    }

    #[test]
    fn two_records_of_attributes_share_no_value_where_a_shared_one_holds_none() {
        let (ints, words) = (
            carrying(vec![("x", Schema::Int)]),
            carrying(vec![("x", Schema::Str)]),
        );
        assert!(apart(&ints, &words));
        assert_eq!(
            ints.subtype_relation_under(&words.clone().complement(), &NoLeafRelations, &[]),
            Relation::Holds
        );
        let both = carrying(vec![("w", Schema::Int), ("x", Schema::Int)]);
        let last = carrying(vec![("x", Schema::Str), ("y", Schema::Str)]);
        assert!(apart(&both, &last));
        assert!(apart(&last, &both));
    }

    #[test]
    fn an_attribute_only_one_carries_or_both_can_hold_leaves_them_a_value() {
        let ints = carrying(vec![("x", Schema::Int)]);
        assert!(!apart(&ints, &carrying(vec![("y", Schema::Str)])));
        assert!(!apart(&ints, &carrying(vec![("x", Schema::Bool)])));
        assert!(!apart(
            &carrying(vec![("w", Schema::Str), ("x", Schema::Int)]),
            &carrying(vec![("w", Schema::Str), ("x", Schema::Bool)]),
        ));
    }
}

mod a_name_as_a_word {
    use super::records::holds_the_name_as_a_word;
    use super::*;

    fn short() -> Schema {
        Schema::refine(Schema::Str, vec![Constraint::MaxLen(1)])
    }

    /// `μt. int | {key: t}`, whose every value the sets cut at the reference.
    fn recursion_over(keys: Vec<Schema>) -> ([Schema; 1], Schema) {
        let at = Schema::Ref(DefIx::new(0));
        let clauses = keys
            .into_iter()
            .map(|key| MapClause {
                key,
                value: at.clone(),
            })
            .collect();
        (
            [Schema::union([
                Schema::Int,
                Schema::keyed_map(Vec::new(), clauses),
            ])],
            at,
        )
    }

    fn record(names: &[&str]) -> Schema {
        Schema::keyed_map(
            names
                .iter()
                .map(|name| field(name, Schema::Int, true))
                .collect(),
            Vec::new(),
        )
    }

    fn below(subject: &Schema, keys: Vec<Schema>) -> Relation {
        let (defs, at) = recursion_over(keys);
        subject.subtype_relation_under(&at, &Pure, &defs)
    }

    #[test]
    fn a_name_a_narrowed_clause_holds_is_read_by_that_clause() {
        assert_eq!(below(&record(&["a"]), vec![short()]), Relation::Holds);
        let long = Schema::refine(Schema::Str, vec![Constraint::MinLen(2)]);
        assert_eq!(
            below(&record(&["a", "bb"]), vec![short(), long]),
            Relation::Holds
        );
        let pattern = Schema::refine(Schema::Str, vec![Constraint::Regex("a".into())]);
        assert_eq!(
            below(&record(&["a"]), vec![pattern.clone()]),
            Relation::Holds
        );
        // A record two levels down is read past the one unfolding the sets
        // take, so its outer field is read by the record rule reading the name
        // and by nothing else.
        let nested = Schema::keyed_map(vec![field("a", record(&["a"]), true)], Vec::new());
        assert_eq!(below(&nested, vec![short()]), Relation::Holds);
        assert_eq!(below(&nested, vec![pattern]), Relation::Holds);
    }

    #[test]
    fn a_name_no_clause_holds_is_not_read_by_one() {
        assert_ne!(below(&record(&["bb"]), vec![short()]), Relation::Holds);
        let pattern = Schema::refine(Schema::Str, vec![Constraint::Regex("b".into())]);
        assert_ne!(below(&record(&["a"]), vec![pattern]), Relation::Holds);
    }

    fn pattern(regex: &str) -> Schema {
        Schema::refine(Schema::Str, vec![Constraint::Regex(regex.into())])
    }

    fn meet(members: Vec<Schema>) -> Schema {
        Schema::Intersection(members.into())
    }

    /// A key spelled as a meet or a complement of languages holds a name as the
    /// languages do, so a recursion keyed by `str & P` and `str & ~P` reads every
    /// field through the one holding its name.
    #[test]
    fn a_name_a_meet_or_a_complement_of_languages_holds_is_read() {
        let a = pattern("a");
        assert_eq!(
            below(&record(&["a"]), vec![meet(vec![Schema::Str, short()])]),
            Relation::Holds
        );
        assert_eq!(
            below(&record(&["b"]), vec![a.clone().complement()]),
            Relation::Holds
        );
        let split = vec![
            meet(vec![Schema::Str, a.clone()]),
            meet(vec![Schema::Str, a.clone().complement()]),
        ];
        assert_eq!(below(&record(&["a", "b"]), split.clone()), Relation::Holds);
        let nested = Schema::keyed_map(vec![field("b", record(&["a"]), true)], Vec::new());
        assert_eq!(below(&nested, split), Relation::Holds);
        assert_ne!(
            below(&record(&["a"]), vec![a.clone().complement()]),
            Relation::Holds
        );
        assert_ne!(
            below(
                &record(&["a"]),
                vec![meet(vec![Schema::Str, a.complement()])]
            ),
            Relation::Holds
        );
    }

    /// A key reads a `str` by its text where each of its atoms does: a word, a length
    /// or a pattern over one, a node of another kind, the top and the bottom, and
    /// their unions, meets and complements. A literal pins a type, a class may hold a
    /// subclass, and a predicate or a reference reads past the text.
    #[test]
    fn a_key_reads_a_word_by_its_text_where_each_of_its_atoms_does() {
        use super::records::reads_a_word_by_its_text as by_text;
        let literal = Schema::Literal(ConstIx::new(0));
        let class = Schema::Instance(ClassIx::new(0));
        let predicate = Schema::refine(Schema::Str, vec![Constraint::Predicate(PredIx::new(0))]);
        let ordered = |base| Schema::refine(base, vec![Constraint::Ge(OperandIx::new(0))]);
        let by_their_text = [
            Schema::ANYTHING,
            Schema::Nothing,
            Schema::Str,
            Schema::Int,
            short(),
            pattern("a"),
            Schema::refine(Schema::ANYTHING, vec![Constraint::MinLen(2)]),
            ordered(Schema::Int),
            meet(vec![Schema::Str, pattern("a")]),
            Schema::Union(vec![Schema::Bytes, pattern("a")].into()),
            pattern("a").complement(),
        ];
        for key in &by_their_text {
            assert!(by_text(key), "{key:?}");
        }
        let past_their_text = [
            literal.clone(),
            class.clone(),
            Schema::Ref(DefIx::new(0)),
            predicate.clone(),
            ordered(Schema::ANYTHING),
            meet(vec![Schema::Str, literal.clone()]),
            Schema::Union(vec![Schema::Str, class].into()),
            Schema::Complement(Arc::new(predicate)),
            Schema::Complement(Arc::new(literal)),
        ];
        for key in &past_their_text {
            assert!(!by_text(key), "{key:?}");
        }
    }

    /// A literal is read by the sets as every key equal to its word, which holds a
    /// `str` subclass's instance the literal does not, so the name is not read
    /// through it.
    #[test]
    fn a_name_is_not_read_through_a_literal() {
        use super::a_plain_value::{Table, WORD};
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&Table, &[], &budget);
        cx.reads_leaves = true;
        let read = |key: &Schema| holds_the_name_as_a_word(key, "a", &cx);
        assert_eq!(read(&Schema::Literal(WORD)), Relation::Unknown);
        assert_eq!(
            read(&meet(vec![Schema::Str, Schema::Literal(WORD)])),
            Relation::Unknown
        );
        assert_eq!(read(&meet(vec![Schema::Str, short()])), Relation::Holds);
    }

    /// A narrowed clause leaves the fields only proofs, so the first unproved settles
    /// them: the fields after it read nothing, whatever their number.
    #[test]
    fn a_field_unproved_under_a_narrowed_clause_ends_the_reading() {
        let keyed = Schema::keyed_map(
            Vec::new(),
            vec![MapClause {
                key: short(),
                value: Schema::Int,
            }],
        );
        let spent = |names: &[&str]| {
            let budget = Budget::new(DECISION_BUDGET);
            let mut cx = Cx::new(&Pure, &[], &budget);
            cx.reads_leaves = true;
            assert!(!record(names).is_subtype_rec(&keyed, &mut cx).holds());
            DECISION_BUDGET - budget.left()
        };
        let (one, more) = (spent(&["bb"]), spent(&["bb", "cc", "dd", "ee"]));
        assert!(
            more - one < crate::decision::LEAF_READING,
            "{one} steps for one field, {more} for four"
        );
    }

    /// `{key: value, ..}` for each of `clauses`, beside `fields`.
    fn map(fields: Vec<Field>, clauses: Vec<(Schema, Schema)>) -> Schema {
        let clauses = clauses
            .into_iter()
            .map(|(key, value)| MapClause { key, value })
            .collect();
        Schema::keyed_map(fields, clauses)
    }

    /// The pair by the rules of the asking by leaves.
    fn by_the_rules(subject: &Schema, other: &Schema) -> Relation {
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&Pure, &[], &budget);
        cx.reads_leaves = true;
        subject.is_subtype_rec(other, &mut cx)
    }

    /// A clause known not to hold a name leaves its entry to the others, so one clause
    /// holding it alone refutes the field, and none does as a closed record does. Two
    /// may cover it between them, a key no set reads may hold it, and each leaves the
    /// field a proof or nothing.
    #[test]
    fn a_field_is_refuted_by_the_one_clause_holding_its_name() {
        let a = record(&["a"]);
        let of = |clauses| by_the_rules(&a, &map(Vec::new(), clauses));
        assert_eq!(of(vec![(pattern("b"), Schema::Int)]), Relation::Fails);
        assert_eq!(of(vec![(short(), Schema::Str)]), Relation::Fails);
        let (defs, at) = recursion_over(vec![short()]);
        let over_a_recursion = |key: Schema, value: &Schema| {
            let budget = Budget::new(DECISION_BUDGET);
            let mut cx = Cx::new(&super::a_plain_value::Table, &defs, &budget);
            cx.reads_leaves = true;
            let subject = map(vec![field("zz", at.clone(), true)], Vec::new());
            subject.is_subtype_rec(&map(Vec::new(), vec![(key, value.clone())]), &mut cx)
        };
        for key in [
            Schema::Int,
            Schema::Literal(super::a_plain_value::WORD),
            short(),
        ] {
            assert_eq!(
                over_a_recursion(key.clone(), &at),
                Relation::Fails,
                "{key:?}"
            );
        }
        // The complement of a table holds every name the table leaves out.
        let past_a_table = Schema::Literal(super::a_plain_value::WORD).complement();
        assert_eq!(over_a_recursion(past_a_table.clone(), &at), Relation::Holds);
        assert_eq!(
            over_a_recursion(past_a_table, &Schema::Str),
            Relation::Fails
        );
        assert_eq!(
            of(vec![
                (pattern("b"), Schema::Int),
                (Schema::Str, Schema::Str)
            ]),
            Relation::Fails
        );
        assert_eq!(
            of(vec![(short(), Schema::Str), (pattern("a"), Schema::Int)]),
            Relation::Holds
        );
        let either = map(
            vec![field("a", Schema::union([Schema::Int, Schema::Str]), true)],
            Vec::new(),
        );
        let between_them = vec![(short(), Schema::Str), (pattern("a"), Schema::Int)];
        assert_ne!(
            by_the_rules(&either, &map(Vec::new(), between_them)),
            Relation::Fails
        );
        let unread = Schema::refine(Schema::Str, vec![Constraint::Predicate(PredIx::new(0))]);
        assert_eq!(of(vec![(unread, Schema::Str)]), Relation::Unknown);
        let no_value = map(vec![field("a", Schema::Nothing, false)], Vec::new());
        assert_ne!(
            by_the_rules(
                &no_value,
                &map(Vec::new(), vec![(pattern("b"), Schema::Int)])
            ),
            Relation::Fails
        );
    }

    /// A field the subject leaves to its clauses is held to the ones whose key holds its
    /// name: a clause of other words carries no such entry, and one holding the name
    /// refutes on it. Over a recursion, which the sets do not read whole.
    #[test]
    fn a_clause_is_held_to_a_field_where_its_key_holds_the_name() {
        use super::a_plain_value::{Table, WORD};
        let below = |key: Schema, value: Schema| {
            let (defs, at) = recursion_over(vec![short()]);
            let budget = Budget::new(DECISION_BUDGET);
            let mut cx = Cx::new(&Table, &defs, &budget);
            cx.reads_leaves = true;
            let clauses = || vec![(key.clone(), at.clone())];
            map(Vec::new(), clauses())
                .is_subtype_rec(&map(vec![field("a", value, false)], clauses()), &mut cx)
        };
        let at = || Schema::Ref(DefIx::new(0));
        assert_eq!(below(pattern("b"), Schema::Str), Relation::Holds);
        assert_eq!(below(short(), Schema::Str), Relation::Fails);
        assert_eq!(below(short(), at()), Relation::Holds);
        assert_eq!(below(Schema::Literal(WORD), Schema::Str), Relation::Fails);
        let named = |name: &str| {
            let (defs, at) = recursion_over(vec![short()]);
            let budget = Budget::new(DECISION_BUDGET);
            let mut cx = Cx::new(&Table, &defs, &budget);
            cx.reads_leaves = true;
            let clauses = || vec![(Schema::Literal(WORD), at.clone())];
            map(Vec::new(), clauses()).is_subtype_rec(
                &map(vec![field(name, Schema::Str, false)], clauses()),
                &mut cx,
            )
        };
        assert_eq!(named("zz"), Relation::Holds);
        let unread = Schema::refine(Schema::Str, vec![Constraint::Predicate(PredIx::new(0))]);
        assert_eq!(below(unread.clone(), Schema::Str), Relation::Unknown);
        assert_eq!(below(unread, at()), Relation::Holds);
    }

    /// The name is read only where the values are not below alone, so a proof spends no
    /// reading of the sets on it.
    #[test]
    fn a_name_is_read_where_the_values_do_not_settle_the_field() {
        let spent = |value: Schema| {
            let budget = Budget::new(DECISION_BUDGET);
            let mut cx = Cx::new(&Pure, &[], &budget);
            cx.reads_leaves = true;
            let clauses = || vec![(short(), Schema::Int)];
            let subject = map(Vec::new(), clauses());
            subject.is_subtype_rec(&map(vec![field("a", value, false)], clauses()), &mut cx);
            DECISION_BUDGET - budget.left()
        };
        assert!(spent(Schema::Int) < crate::decision::LEAF_READING);
        assert!(spent(Schema::Str) >= crate::decision::LEAF_READING);
    }

    /// Where a witness stands, one field's decline leaves the next to refute.
    #[test]
    fn a_field_declined_under_a_witness_leaves_the_next_to_refute() {
        let every_word = Schema::keyed_map(
            Vec::new(),
            vec![MapClause {
                key: Schema::Str,
                value: Schema::Str,
            }],
        );
        let subject = Schema::keyed_map(
            vec![
                field("a", Schema::Instance(ClassIx::new(9)), false),
                field("b", Schema::Int, true),
            ],
            Vec::new(),
        );
        assert_eq!(
            subject.subtype_relation_under(&every_word, &NoLeafRelations, &[]),
            Relation::Fails
        );
    }

    /// Only the asking by leaves reads the sets, only a key of words holds a name, and the
    /// query pays for it.
    #[test]
    fn the_reading_is_the_asking_by_leaves_and_is_paid_for() {
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&Pure, &[], &budget);
        assert_eq!(
            holds_the_name_as_a_word(&short(), "a", &cx),
            Relation::Unknown
        );
        cx.reads_leaves = true;
        assert_eq!(
            holds_the_name_as_a_word(&short(), "a", &cx),
            Relation::Holds
        );
        assert_eq!(
            holds_the_name_as_a_word(&short(), "aa", &cx),
            Relation::Fails
        );
        let unread = Schema::refine(Schema::Str, vec![Constraint::Predicate(PredIx::new(0))]);
        assert_eq!(
            holds_the_name_as_a_word(&unread, "a", &cx),
            Relation::Unknown
        );
        let bytes = Schema::refine(Schema::Bytes, vec![Constraint::MaxLen(1)]);
        let left = budget.left();
        assert_eq!(
            holds_the_name_as_a_word(&bytes, "a", &cx),
            Relation::Unknown
        );
        assert_eq!(budget.left(), left, "a key of no words pays for nothing");
        let spent = Budget::new(0);
        let mut poor = Cx::new(&Pure, &[], &spent);
        poor.reads_leaves = true;
        let met = bounds_met();
        assert_eq!(
            holds_the_name_as_a_word(&short(), "a", &poor),
            Relation::Unknown
        );
        assert_ne!(bounds_met(), met, "a reading refused meets a bound");
    }
}

/// A clause of the subject's key covered by several clauses of the supertype.
mod a_split_key {
    use super::*;

    /// Two clauses holding the value cover no key they do not hold between them:
    /// `dict[Literal["a"] | P, int]` is not below `{Literal["a"]: int, Q: int}`
    /// for two patterns `P` and `Q`, where a word of `P` reaches neither clause.
    /// The sets leave a pattern beside a literal to the rules, so the pair reaches
    /// the asking by leaves, where the cover is read.
    #[test]
    fn clauses_holding_the_value_cover_only_their_keys() {
        let mapping = |clauses: Vec<(Schema, Schema)>| {
            Schema::keyed_map(
                Vec::new(),
                clauses
                    .into_iter()
                    .map(|(key, value)| MapClause { key, value })
                    .collect::<Vec<_>>(),
            )
        };
        let pattern =
            |text: &str| Schema::refine(Schema::Str, vec![Constraint::Regex(text.into())]);
        let subject = mapping(vec![(
            Schema::union([Schema::Literal(a_plain_value::WORD), pattern("b")]),
            Schema::Int,
        )]);
        let apart = mapping(vec![
            (Schema::Literal(a_plain_value::WORD), Schema::Int),
            (pattern("c"), Schema::Int),
        ]);
        assert_ne!(
            subject.subtype_relation_under(&apart, &a_plain_value::Table, &[]),
            Relation::Holds
        );
    }

    /// A clause's key split between two clauses of the supertype, each reading its
    /// value, is covered: `dict[Literal["a"] | P, int]` is below `{Literal["a"]: int,
    /// P: int}` for a pattern `P`, which the sets leave to the rules. A value one
    /// part's clause refuses is not.
    #[test]
    fn a_key_split_between_two_clauses_is_covered() {
        let mapping = |clauses: Vec<(Schema, Schema)>| {
            Schema::keyed_map(
                Vec::new(),
                clauses
                    .into_iter()
                    .map(|(key, value)| MapClause { key, value })
                    .collect::<Vec<_>>(),
            )
        };
        let word = Schema::Literal(a_plain_value::WORD);
        let pattern = Schema::refine(Schema::Str, vec![Constraint::Regex("b".into())]);
        let subject = mapping(vec![(
            Schema::union([word.clone(), pattern.clone()]),
            Schema::Int,
        )]);
        let split = mapping(vec![
            (word.clone(), Schema::Int),
            (pattern.clone(), Schema::Int),
        ]);
        let table = a_plain_value::Table;
        assert_eq!(
            subject.subtype_relation_under(&split, &table, &[]),
            Relation::Holds
        );
        let refusing = mapping(vec![(word, Schema::Int), (pattern, Schema::Str)]);
        assert_ne!(
            subject.subtype_relation_under(&refusing, &table, &[]),
            Relation::Holds
        );
    }
}

/// A meet supertype read a member at a time, where the pair whole declines.
mod a_part_at_a_time {
    use super::*;

    /// A union of two complements of the universe is empty, each member read as
    /// the complement of the universe it is. `L ∪ ¬(tuple[int] ∩ tuple[str])`
    /// holds every value, its meet holding none, and beside a literal no
    /// constant oracle lowers, the sets read neither complement: each is asked as
    /// the universe below its inner set.
    #[test]
    fn a_union_of_complements_of_the_universe_is_empty() {
        let none = Schema::Intersection(
            vec![
                Schema::tuple(SeqShape::fixed([Schema::Int])),
                Schema::tuple(SeqShape::fixed([Schema::Str])),
            ]
            .into(),
        );
        let universe = |at: usize| {
            Schema::Union(vec![Schema::Literal(ConstIx::new(at)), none.clone().complement()].into())
        };
        let union = Schema::Union(vec![universe(1).complement(), universe(2).complement()].into());
        assert!(union.is_empty_with(&NoLeafRelations, &[]));
        // And the relation below `nothing` reads one of them the same way.
        assert_eq!(
            universe(1).complement().subtype_relation_under(
                &Schema::Nothing,
                &NoLeafRelations,
                &[]
            ),
            Relation::Holds
        );
    }

    /// The respelled reading asks a complement below `nothing` as the universe
    /// below its inner set, here a reference to the universe, which no other
    /// respelling of it reads.
    #[test]
    fn a_complement_below_nothing_is_respelled_as_the_universe_below_its_inner_set() {
        let defs = [Schema::ANYTHING];
        let budget = Budget::new(DECISION_BUDGET);
        let cx = Cx::new(&NoLeafRelations, &defs, &budget);
        let none = Schema::Complement(Arc::new(Schema::Ref(DefIx::new(0))));
        assert_eq!(
            none.decided_as_respelled(&Schema::Nothing, &cx),
            Relation::Holds
        );
    }

    /// The JSON values, `μj. None | bool | int | float | str | list[j] | dict[str, j]`.
    pub(super) fn json() -> (Schema, Vec<Schema>) {
        let at = Schema::Ref(DefIx::new(0));
        let body = Schema::union([
            Schema::NoneType,
            Schema::Bool,
            Schema::Int,
            Schema::Float,
            Schema::Str,
            Schema::list(SeqShape::homogeneous(at.clone())),
            Schema::keyed_map(
                Vec::new(),
                vec![MapClause {
                    key: Schema::Str,
                    value: at.clone(),
                }],
            ),
        ]);
        (at, vec![body])
    }

    /// A meet of sets the whole reading declines, one member of which refutes
    /// alone: `list[int]` holds `[1, 1, 1]`, outside a list of at most two met
    /// with the JSON values, and inside both of a list of one.
    #[test]
    fn a_meet_of_sets_is_refuted_by_one_member() {
        let (json, defs) = json();
        let list_of = |element: Schema| Schema::list(SeqShape::homogeneous(element));
        let at_most_two = Schema::refine(list_of(Schema::ANYTHING), vec![Constraint::MaxLen(2)]);
        let guard = Schema::union([list_of(json.clone()).complement(), at_most_two]);
        let meet = Schema::Intersection(vec![guard, json].into());
        assert_eq!(
            list_of(Schema::Int).subtype_relation_under(&meet, &Pure, &defs),
            Relation::Fails
        );
        let one = Schema::refine(list_of(Schema::Int), vec![Constraint::MaxLen(1)]);
        assert_ne!(
            one.subtype_relation_under(&meet, &Pure, &defs),
            Relation::Fails
        );
    }
}

/// A meet holding complements, read as its rest below each complement's inner
/// set in turn: `R ∩ ¬I ∩ ¬J` is empty exactly where `R ∩ ¬I ⊆ J`, and exactly
/// where `R ∩ ¬J ⊆ I` [FCB08, §4.1].
mod a_meet_holding_complements {
    use super::a_part_at_a_time::json;
    use super::*;

    fn list_of(item: Schema) -> Schema {
        Schema::list(SeqShape::homogeneous(item))
    }

    fn str_map(value: Schema) -> Schema {
        Schema::keyed_map(
            Vec::new(),
            vec![MapClause {
                key: Schema::Str,
                value,
            }],
        )
    }

    /// The meet as written, the complements in the order given.
    fn met(members: Vec<Schema>) -> Schema {
        Schema::Intersection(members.into())
    }

    // THEORY: semantic-subtyping
    /// A container, the complement of another and the complement of the JSON
    /// values: empty, the container being below the JSON values once the other
    /// complement is beside it, a fixpoint's relation the emptiness of the
    /// difference alone does not settle. `is_empty` and the relation below
    /// `nothing` read it alike, whichever complement comes first.
    #[test]
    fn a_meet_holding_the_complement_of_the_json_values_is_empty_below_them() {
        let (json, defs) = json();
        for (base, other) in [
            (list_of(json.clone()), list_of(Schema::Int)),
            (str_map(Schema::Int), str_map(Schema::Bool)),
        ] {
            let complements = [other.complement(), json.clone().complement()];
            for (first, second) in [(0, 1), (1, 0)] {
                let meet = met(vec![
                    base.clone(),
                    complements[first].clone(),
                    complements[second].clone(),
                ]);
                assert!(meet.is_empty_with(&NoLeafRelations, &defs), "{meet:?}");
                assert_eq!(
                    meet.subtype_relation_under(&Schema::Nothing, &NoLeafRelations, &defs),
                    Relation::Holds,
                    "{meet:?}"
                );
            }
        }
    }

    // THEORY: semantic-subtyping
    /// The rest keeps the other complements: `(dict[str, int] ∪ bytes) ∩ ¬bytes
    /// ∩ ¬J` is empty because the map is below the JSON values once `¬bytes`
    /// leaves the byte strings out, and `dict[str, int] ∪ bytes` alone is not
    /// below them.
    #[test]
    fn the_rest_holds_the_other_complements() {
        let (json, defs) = json();
        let bytes = Schema::Bytes;
        let either = Schema::union([str_map(Schema::Int), bytes.clone()]);
        let meet = met(vec![
            either.clone(),
            bytes.complement(),
            json.clone().complement(),
        ]);
        assert!(meet.is_empty_with(&NoLeafRelations, &defs), "{meet:?}");
        assert_ne!(
            either.subtype_relation_under(&json, &NoLeafRelations, &defs),
            Relation::Holds
        );
    }

    // THEORY: semantic-subtyping
    /// A meet whose rest holds a value outside a complement's inner set holds
    /// that value: `dict[str, int] ∩ ¬dict[str, bool] ∩ ¬list[int]` holds
    /// `{"a": 1}`, and is neither empty nor below `nothing`.
    #[test]
    fn a_value_of_the_rest_outside_one_inner_set_is_a_value_of_the_meet() {
        let meet = met(vec![
            str_map(Schema::Int),
            str_map(Schema::Bool).complement(),
            list_of(Schema::Int).complement(),
        ]);
        assert!(!meet.is_empty_with(&NoLeafRelations, &[]));
        assert_ne!(
            meet.subtype_relation_under(&Schema::Nothing, &NoLeafRelations, &[]),
            Relation::Holds
        );
    }

    // THEORY: semantic-subtyping
    /// The complement of a predicate is never taken as `¬I`, and stays in the
    /// rest: `p ∩ ¬p ∩ ¬str` may hold an integer, a callback answering its two
    /// occurrences apart, so taking `¬p` would read the rest `p ∩ ¬str` below
    /// `p` and call the meet empty.
    #[test]
    fn the_complement_of_a_predicate_is_kept_in_the_rest() {
        let opaque = Schema::Refine {
            base: Arc::new(Schema::Int),
            constraints: vec![Constraint::Predicate(PredIx::new(0))].into(),
        };
        let meet = met(vec![
            opaque.clone(),
            opaque.complement(),
            Schema::Str.complement(),
        ]);
        assert!(!meet.is_empty_with(&NoLeafRelations, &[]));
        assert_ne!(
            meet.subtype_relation_under(&Schema::Nothing, &NoLeafRelations, &[]),
            Relation::Holds
        );
    }

    /// A pool reading each operand as its own index and ordering two bounds by
    /// it, so the set representation reads what a bound names.
    struct Indexed;
    impl crate::descr::lower::Constants for Indexed {
        fn operand(&self, index: OperandIx) -> Option<Operand> {
            i64::try_from(index.get()).ok().map(Operand::Integer)
        }
    }
    impl LeafRelations for Indexed {
        fn leaf_subtype(&self, _: &Schema, _: &Schema) -> Option<bool> {
            None
        }
        fn compare(&self, a: OperandIx, b: OperandIx) -> Option<core::cmp::Ordering> {
            Some(a.get().cmp(&b.get()))
        }
    }

    fn bounded(base: Schema, low: usize, high: usize) -> Schema {
        Schema::refine(
            base,
            vec![
                Constraint::Ge(OperandIx::new(low)),
                Constraint::Le(OperandIx::new(high)),
            ],
        )
    }

    /// `{"type": "integer", "minimum": low, "maximum": high}`, as a translation
    /// from JSON Schema writes it: a bounded `float` or `int`, met with
    /// `int | float & MultipleOf(1)` and the complement of `bool`.
    fn number(low: usize, high: usize) -> Schema {
        Schema::meet([
            Schema::union([
                bounded(Schema::Float, low, high),
                bounded(Schema::Int, low, high),
            ]),
            Schema::union([
                Schema::Int,
                Schema::refine(
                    Schema::Float,
                    vec![Constraint::MultipleOf(OperandIx::new(1))],
                ),
            ]),
            Schema::Bool.complement(),
        ])
    }

    /// `number(500, 1000)` met with the complements of `n` ranges ending below
    /// 1000, so 1000 is a value of it; `covered`, two of them cover
    /// `[450, 1001]`, and the meet is empty.
    fn cell(n: usize, covered: bool) -> Schema {
        let mut members = vec![number(500, 1000)];
        for i in 0..n {
            let (low, high) = match (covered, i) {
                (true, 0) => (450, 800),
                (true, 1) => (780, 1001),
                _ => (37 * i % 400, 37 * i % 400 + 200 + 53 * i % 399),
            };
            members.push(number(low, high).complement());
        }
        met(members)
    }

    /// A meet holding a union and no complement is not asked of the sets: the
    /// readings after the rules are dear only for a complement, read a complement
    /// at a time and again in each meet the further asking distributes a union
    /// into, so a meet holding none is left to them. A predicate leaves each meet
    /// here undecided by the rules, so each reaches those readings.
    #[test]
    fn a_meet_holding_a_union_and_no_complement_is_not_asked_of_the_sets() {
        let passing = |base| Schema::refine(base, vec![Constraint::Predicate(PredIx::new(0))]);
        let ints_or_words = || Schema::union([Schema::Int, Schema::Str]);
        for meet in [
            met(vec![ints_or_words(), passing(Schema::Int)]),
            met(vec![
                ints_or_words(),
                bounded(Schema::Int, 3, 3),
                passing(Schema::Int),
            ]),
        ] {
            assert_eq!(meet.verdict(), Verdict::Unknown, "{meet:?}");
            let before = goal_tests::goals::pairs_read_by_the_sets();
            assert!(!meet.is_empty_with(&Indexed, &[]), "{meet:?}");
            assert_eq!(
                goal_tests::goals::pairs_read_by_the_sets(),
                before,
                "{meet:?}"
            );
        }
    }

    // THEORY: emptiness-and-the-relation-below-nothing-are-two-procedures
    /// A meet the set representation finds a value in is inhabited before it is
    /// read a complement at a time: one holding three complements or more, and
    /// one holding a complement beside a union, which the further asking reads
    /// again. The relation below `nothing` refutes each by the same reading, and
    /// covered, the meet is still read empty.
    #[test]
    fn a_meet_the_sets_find_a_value_in_is_not_read_a_complement_at_a_time() {
        // Its rules leave it undecided, so the reading of the sets is reached.
        let beside_a_union = met(vec![
            Schema::union([
                bounded(Schema::Float, 500, 1000),
                bounded(Schema::Int, 500, 1000),
            ]),
            number(450, 800).complement(),
        ]);
        assert_eq!(beside_a_union.verdict(), Verdict::Unknown);
        // The bound, and the three it is, so a bound moved either way fails.
        let at_the_bound = cell(super::emptiness::COMPLEMENTS_READ_DEARLY, false);
        for meet in [at_the_bound, cell(3, false), cell(8, false), beside_a_union] {
            let before = goal_tests::goals::complements_read();
            assert!(!meet.is_empty_with(&Indexed, &[]), "{meet:?}");
            assert_eq!(goal_tests::goals::complements_read(), before, "{meet:?}");
            assert_eq!(
                meet.subtype_relation_under(&Schema::Nothing, &Indexed, &[]),
                Relation::Fails,
                "{meet:?}"
            );
        }
        assert!(cell(8, true).is_empty_with(&Indexed, &[]));
    }

    /// A bound over a number as a translation from JSON Schema writes one when it
    /// spells each kind apart: `int` and `float` each under `op`.
    fn per_kind(op: Constraint) -> Schema {
        Schema::union([
            Schema::refine(Schema::Int, vec![op.clone()]),
            Schema::refine(Schema::Float, vec![op]),
        ])
    }

    /// The integers between `lows`' greatest and `highs`' least, every bound a
    /// member of its own, as the cells of a model checker's abstraction write
    /// them: `int | float & MultipleOf(1)` met with a bound per kind and the
    /// complement of `bool`.
    fn integers_within(lows: &[usize], highs: &[usize]) -> Vec<Schema> {
        let mut members = vec![Schema::union([
            Schema::Int,
            Schema::refine(
                Schema::Float,
                vec![Constraint::MultipleOf(OperandIx::new(1))],
            ),
        ])];
        members.extend(
            lows.iter()
                .map(|&low| per_kind(Constraint::Ge(OperandIx::new(low)))),
        );
        members.extend(
            highs
                .iter()
                .map(|&high| per_kind(Constraint::Le(OperandIx::new(high)))),
        );
        members.push(Schema::Bool.complement());
        members
    }

    // THEORY: emptiness-and-the-relation-below-nothing-are-two-procedures
    /// A meet of sixty complements past the nodes one lowering reads is read
    /// empty by the one complement whose inner set holds its bounds, the fourth.
    /// The sets do not lower it, so no reading of the whole meet settles it, and
    /// the complements around that one read as its rest: a reading that passed
    /// over a meet of more complements than a count names would leave it
    /// undecided.
    #[test]
    fn a_meet_past_the_node_budget_is_read_empty_by_one_complement() {
        let mut members = integers_within(
            &[500, 497, 494, 491, 488, 485, 482],
            &[1000, 1003, 1006, 1009, 1012, 1015, 1018],
        );
        for i in 0..59 {
            let (low, high) = if i == 2 {
                (450, 1001)
            } else {
                (37 * i % 400, 37 * i % 400 + 200 + 53 * i % 399)
            };
            members.push(met(integers_within(&[low], &[high])).complement());
        }
        let meet = met(members);
        assert!(crate::descr::lower::lower(&meet, &Indexed).is_none());
        let before = goal_tests::goals::complements_read();
        assert!(meet.is_empty_with(&Indexed, &[]));
        assert!(goal_tests::goals::complements_read() > before);
    }

    // THEORY: emptiness-and-the-relation-below-nothing-are-two-procedures
    /// A meet of a hundred and fifty complements past the nodes one lowering
    /// reads, and past twice them, with a value outside every complement, is
    /// refuted by the set reading of the whole meet under the nodes a complement
    /// that reading gives it, before any complement is read, and the relation
    /// below `nothing` refutes it by the same reading.
    #[test]
    fn a_meet_past_the_node_budget_is_lowered_under_it_a_complement() {
        let mut members = integers_within(
            &[500, 497, 494, 491, 488, 485, 482],
            &[1000, 1003, 1006, 1009, 1012, 1015, 1018],
        );
        for i in 0..149 {
            let low = 37 * i % 400;
            members.push(met(integers_within(&[low], &[low + 200 + 53 * i % 399])).complement());
        }
        let meet = met(members);
        let nodes = crate::descr::lower::Bounds {
            nodes: 2 * crate::descr::lower::BUDGET,
            ..crate::descr::lower::Bounds::DEFAULT
        };
        assert!(crate::descr::lower::lower_within(nodes, &meet, &Indexed).is_none());
        let before = goal_tests::goals::complements_read();
        assert!(!meet.is_empty_with(&Indexed, &[]));
        assert_eq!(goal_tests::goals::complements_read(), before);
        assert_eq!(
            meet.subtype_relation_under(&Schema::Nothing, &Indexed, &[]),
            Relation::Fails
        );
        assert_eq!(goal_tests::goals::complements_read(), before);
    }

    /// The same meet covered, with a predicate beside it, is proved below
    /// `nothing` by the set reading the predicate leaves: the whole meet's
    /// lowering refuses at the predicate, and the members read whole, past twice
    /// the nodes one lowering reads, are lowered under the nodes a complement
    /// and read empty, before any complement is read. A reading of fewer members
    /// holds more values, so its emptiness proves the meet's.
    #[test]
    fn a_meet_past_the_node_budget_beside_a_predicate_is_read_without_it() {
        let mut members = integers_within(
            &[500, 497, 494, 491, 488, 485, 482],
            &[1000, 1003, 1006, 1009, 1012, 1015, 1018],
        );
        for i in 0..149 {
            let (low, high) = if i == 2 {
                (450, 1001)
            } else {
                let low = 37 * i % 400;
                (low, low + 200 + 53 * i % 399)
            };
            members.push(met(integers_within(&[low], &[high])).complement());
        }
        members.push(Schema::refine(
            Schema::Int,
            vec![Constraint::Predicate(PredIx::new(0))],
        ));
        let meet = met(members);
        let before = goal_tests::goals::complements_read();
        assert_eq!(
            meet.subtype_relation_under(&Schema::Nothing, &Indexed, &[]),
            Relation::Holds
        );
        assert_eq!(goal_tests::goals::complements_read(), before);
        assert!(meet.is_empty_with(&Indexed, &[]));
    }

    // THEORY: emptiness-and-the-relation-below-nothing-are-two-procedures, a-pair-is-split-on-one-set
    /// `list[J] & ~((~C & J) | C)` is empty: `list[J]` is below the union, as
    /// the relation proves by splitting it on `C`, and `is_empty` reads the
    /// same pair through the split among a complement's readings. The split
    /// proves it for a one-element `list[int]`, a `list[bool]` and a `list[int]`
    /// alike, the fixpoint `J` beside each.
    #[test]
    fn a_meet_below_an_excluded_middle_is_read_empty_by_its_split() {
        let (json, defs) = json();
        let one = Schema::refine(
            list_of(Schema::Int),
            vec![Constraint::MinLen(1), Constraint::MaxLen(1)],
        );
        for split_on in [one, list_of(Schema::Bool), list_of(Schema::Int)] {
            let whole = Schema::union([
                met(vec![split_on.clone().complement(), json.clone()]),
                split_on.clone(),
            ]);
            assert_eq!(
                list_of(json.clone()).subtype_relation_under(&whole, &NoLeafRelations, &defs),
                Relation::Holds,
                "{split_on:?}"
            );
            let meet = met(vec![list_of(json.clone()), whole.complement()]);
            assert!(meet.is_empty_with(&NoLeafRelations, &defs), "{split_on:?}");
        }
    }

    // THEORY: emptiness-and-the-relation-below-nothing-are-two-procedures
    /// Below the bound a meet is read a complement at a time with no lowering
    /// asked first: `list[J] & ~list[int] & ~J` is proved empty by the rest below
    /// `J`, a fixpoint's relation the set representation does not settle, and
    /// `int & ~bool & ~[3, 3]` declines, each read through its complements. From
    /// the bound up, a meet the sets find no value in is read so too.
    #[test]
    fn a_meet_of_two_complements_is_read_a_complement_at_a_time() {
        let (json, defs) = json();
        let below_the_fixpoint = met(vec![
            list_of(json.clone()),
            list_of(Schema::Int).complement(),
            json.clone().complement(),
        ]);
        let before = goal_tests::goals::complements_read();
        assert!(below_the_fixpoint.is_empty_with(&Indexed, &defs));
        assert!(goal_tests::goals::complements_read() > before);
        let two = met(vec![
            Schema::Int,
            Schema::Bool.complement(),
            bounded(Schema::Int, 3, 3).complement(),
        ]);
        let before = goal_tests::goals::complements_read();
        assert!(!two.is_empty_with(&Indexed, &[]));
        assert!(goal_tests::goals::complements_read() > before);
        // From the bound up, a meet the sets find no value in is read a
        // complement at a time as before: three complements, the set
        // representation unable to settle the fixpoint, empty below `J`.
        let three = met(vec![
            list_of(json.clone()),
            list_of(Schema::Int).complement(),
            json.clone().complement(),
            Schema::Str.complement(),
        ]);
        let before = goal_tests::goals::complements_read();
        assert!(three.is_empty_with(&Indexed, &defs));
        assert!(goal_tests::goals::complements_read() > before);
    }
}

// THEORY: a-refinement-narrows-its-base, a-record-splits-across-a-union
/// A length bound over every mapping, beside keyed maps, leaves the record they
/// meet into narrowed by the lengths it counts [JV20, §3.2]. A least length
/// counting every name of a closed record requires each, and a greatest length
/// counting the required names closes the record to them. A bound counting
/// fewer names than the record has, a constraint other than a length, or a bound
/// over part of the mappings leaves nothing to read.
#[test]
fn a_length_bound_beside_a_record_leaves_the_record_it_counts() {
    use super::records::the_record_a_length_leaves;
    let budget = Budget::new(DECISION_BUDGET);
    let cx = Cx::new(&NoLeafRelations, &[], &budget);
    let every = |key: Schema| {
        Schema::keyed_map(
            Vec::new(),
            vec![MapClause {
                key,
                value: Schema::ANYTHING,
            }],
        )
    };
    let bounded = |constraint: Constraint| Schema::refine(every(Schema::Str), vec![constraint]);
    let closed = |fields: Vec<Field>| Schema::keyed_map(fields, Vec::new());
    let open = |fields: Vec<Field>| {
        Schema::keyed_map(
            fields,
            vec![MapClause {
                key: Schema::Str,
                value: Schema::Int,
            }],
        )
    };
    let read = |members: Vec<Schema>| the_record_a_length_leaves(&members, &cx);
    let optional_a = closed(vec![field("a", Schema::Int, false)]);
    assert_eq!(
        read(vec![optional_a.clone(), bounded(Constraint::MinLen(1))]),
        Some(closed(vec![field("a", Schema::Int, true)]))
    );
    assert_eq!(
        read(vec![
            open(vec![field("a", Schema::Int, true)]),
            bounded(Constraint::MaxLen(1))
        ]),
        Some(closed(vec![field("a", Schema::Int, true)]))
    );
    assert_eq!(
        read(vec![
            optional_a.clone(),
            open(vec![field("b", Schema::Int, false)]),
            Schema::refine(every(Schema::ANYTHING), vec![Constraint::MaxLen(0)]),
        ]),
        Some(closed(Vec::new()))
    );
    let two = closed(vec![
        field("a", Schema::Int, false),
        field("b", Schema::Int, false),
    ]);
    assert_eq!(
        read(vec![two.clone(), bounded(Constraint::MinLen(1))]),
        None
    );
    assert_eq!(
        read(vec![two, bounded(Constraint::MinLen(2))]),
        Some(closed(vec![
            field("a", Schema::Int, true),
            field("b", Schema::Int, true)
        ]))
    );
    assert_eq!(
        read(vec![open(Vec::new()), bounded(Constraint::MinLen(1))]),
        None
    );
    let predicate = Schema::refine(
        every(Schema::Str),
        vec![Constraint::Predicate(PredIx::new(0))],
    );
    assert_eq!(read(vec![optional_a.clone(), predicate]), None);
    let part = Schema::refine(
        Schema::keyed_map(
            Vec::new(),
            vec![MapClause {
                key: Schema::Str,
                value: Schema::Int,
            }],
        ),
        vec![Constraint::MinLen(1)],
    );
    assert_eq!(read(vec![optional_a.clone(), part]), None);
    assert_eq!(read(vec![optional_a.clone()]), None);
    assert_eq!(
        read(vec![
            optional_a.clone(),
            bounded(Constraint::MinLen(1)),
            bounded(Constraint::MaxLen(1))
        ]),
        Some(closed(vec![field("a", Schema::Int, true)]))
    );
    assert_eq!(
        read(vec![
            optional_a.clone(),
            bounded(Constraint::MinLen(2)),
            bounded(Constraint::MaxLen(1))
        ]),
        None
    );
}

// THEORY: a-refinement-narrows-its-base
/// A record refined by lengths alone is the record they leave: a least length
/// counting every name of a closed record requires each, a greatest length
/// counting the required names closes it to them, and bounds that cross leave
/// nothing to read.
#[test]
fn a_record_refined_by_lengths_is_the_record_they_leave() {
    use super::records::the_record_a_refinement_leaves;
    let budget = Budget::new(DECISION_BUDGET);
    let cx = Cx::new(&NoLeafRelations, &[], &budget);
    let closed = |fields: Vec<Field>| Schema::keyed_map(fields, Vec::new());
    let open = |fields: Vec<Field>| {
        Schema::keyed_map(
            fields,
            vec![MapClause {
                key: Schema::Str,
                value: Schema::Int,
            }],
        )
    };
    let optional_a = closed(vec![field("a", Schema::Int, false)]);
    let refined = |base: Schema, constraints: Vec<Constraint>| {
        the_record_a_refinement_leaves(&Schema::refine(base, constraints), &cx)
    };
    assert_eq!(
        refined(optional_a.clone(), vec![Constraint::MinLen(1)]),
        Some(closed(vec![field("a", Schema::Int, true)]))
    );
    assert_eq!(
        refined(
            optional_a.clone(),
            vec![Constraint::MinLen(1), Constraint::MaxLen(1)]
        ),
        Some(closed(vec![field("a", Schema::Int, true)]))
    );
    assert_eq!(
        refined(
            optional_a,
            vec![Constraint::MinLen(2), Constraint::MaxLen(1)]
        ),
        None
    );
    assert_eq!(
        refined(
            open(vec![field("a", Schema::Int, true)]),
            vec![Constraint::MaxLen(1)]
        ),
        Some(closed(vec![field("a", Schema::Int, true)]))
    );
}

// THEORY: records-maps-and-structs
/// Closed records met are empty where a key they require has types meeting in
/// nothing, and a field type that is itself a meet is spliced into that meet, so
/// a union among its conjuncts is a member the readings of a meet narrow. `{a: list[int]}`, `{a?: (list[None] | ~list) &
/// ~float}` and `{a: list[bool]}` of at least one item meet in nothing: the guard
/// holds no list beside the lists, so the items are `int`, `None` and `bool` at
/// once. Without the guarded field the meet holds `{"a": [True]}`.
#[test]
fn a_meet_among_a_key_s_types_is_spliced_into_theirs() {
    let list = |item: Schema| Schema::list(SeqShape::homogeneous(item));
    let record = |schema: Schema, required: bool| {
        Schema::record(vec![field("a", schema, required)], Openness::Closed)
    };
    let guarded = Schema::meet([
        Schema::union([list(Schema::NoneType), list(Schema::ANYTHING).complement()]),
        Schema::Float.complement(),
    ]);
    let at_least_one = || Schema::refine(list(Schema::Bool), vec![Constraint::MinLen(1)]);
    let budget = Budget::new(DECISION_BUDGET);
    let mut cx = Cx::new(&NoLeafRelations, &[], &budget);
    let members = [
        record(list(Schema::Int), true),
        record(guarded, false),
        record(at_least_one(), true),
    ];
    assert_eq!(keyed_map_meet_verdict(&members, &mut cx), Verdict::Empty);
    let unguarded = [
        record(list(Schema::Int), true),
        record(at_least_one(), true),
    ];
    assert_ne!(keyed_map_meet_verdict(&unguarded, &mut cx), Verdict::Empty);
}

/// A mapping keyed by words under a length that counts every word, read as the
/// record of those names.
mod a_counted_mapping {
    use super::*;

    /// A map with a field beside its clauses is no mapping of words: the count
    /// counts the field's name too, and the record of the clauses alone would
    /// leave it out.
    #[test]
    fn a_field_beside_the_clauses_is_no_record() {
        let budget = Budget::new(DECISION_BUDGET);
        let cx = Cx::new(&a_plain_value::Table, &[], &budget);
        let fielded = Schema::refine(
            Schema::keyed_map(
                vec![Field {
                    name: "c".into(),
                    schema: Schema::Int,
                    required: true,
                }],
                vec![MapClause {
                    key: word(0),
                    value: Schema::Int,
                }],
            ),
            vec![Constraint::MinLen(1)],
        );
        assert!(records::the_record_a_count_requires(&fielded, &cx).is_none());
    }

    fn word(at: usize) -> Schema {
        Schema::Literal(ConstIx::new(at))
    }

    /// `dict[key, int]` under these constraints.
    fn mapping(key: Schema, constraints: Vec<Constraint>) -> Schema {
        Schema::refine(
            Schema::keyed_map(
                Vec::new(),
                vec![MapClause {
                    key,
                    value: Schema::Int,
                }],
            ),
            constraints,
        )
    }

    /// `{name: int, ...}`, each required.
    fn record(names: &[&str]) -> Schema {
        Schema::keyed_map(
            names
                .iter()
                .map(|name| Field {
                    name: (*name).into(),
                    schema: Schema::Int,
                    required: true,
                })
                .collect::<Vec<_>>(),
            Vec::new(),
        )
    }

    fn relation(subject: &Schema, other: &Schema) -> Relation {
        subject.subtype_relation_under(other, &a_plain_value::Table, &[])
    }

    /// Every value holds each word the length counts, so the mapping is below the
    /// record of the words, and holds a value, which a refutation against another
    /// kind stands on.
    #[test]
    fn a_length_counting_every_word_is_the_record() {
        let one = mapping(word(0), vec![Constraint::MinLen(1)]);
        assert_eq!(relation(&one, &record(&["a"])), Relation::Holds);
        assert_eq!(relation(&one, &Schema::Nothing), Relation::Fails);
        let ints = Schema::list(SeqShape::homogeneous(Schema::Int));
        assert_eq!(relation(&one, &ints), Relation::Fails);
        let exactly = mapping(word(0), vec![Constraint::MinLen(1), Constraint::MaxLen(1)]);
        assert_eq!(relation(&exactly, &record(&["a"])), Relation::Holds);
        let two = mapping(
            Schema::union([word(0), word(1)]),
            vec![Constraint::MinLen(2)],
        );
        assert_eq!(relation(&two, &record(&["a", "b"])), Relation::Holds);
    }

    /// A length short of the words leaves a value missing one, and the record is
    /// not read: the pair stays the rules' as it was.
    #[test]
    fn a_length_short_of_the_words_is_no_record() {
        let budget = Budget::new(DECISION_BUDGET);
        let cx = Cx::new(&a_plain_value::Table, &[], &budget);
        let short = mapping(
            Schema::union([word(0), word(1)]),
            vec![Constraint::MinLen(1)],
        );
        assert!(records::the_record_a_count_requires(&short, &cx).is_none());
        assert_ne!(relation(&short, &record(&["a", "b"])), Relation::Holds);
        let kind = mapping(Schema::Str, vec![Constraint::MinLen(1)]);
        assert!(records::the_record_a_count_requires(&kind, &cx).is_none());
        let counted = mapping(word(0), vec![Constraint::MinLen(1)]);
        assert!(records::the_record_a_count_requires(&counted, &cx).is_some());
    }

    // THEORY: a-refinement-narrows-its-base
    /// One mapping of words beside a bound over every dict is the mapping under
    /// that bound, so a least length counting every word leaves the record of
    /// the words, and a shorter one leaves nothing to read.
    #[test]
    fn a_bound_beside_a_mapping_of_words_counts_its_words() {
        let budget = Budget::new(DECISION_BUDGET);
        let cx = Cx::new(&a_plain_value::Table, &[], &budget);
        let words = |key: Schema| {
            Schema::keyed_map(
                Vec::new(),
                vec![MapClause {
                    key,
                    value: Schema::Int,
                }],
            )
        };
        let every = |constraints: Vec<Constraint>| {
            Schema::refine(
                Schema::keyed_map(
                    Vec::new(),
                    vec![MapClause {
                        key: Schema::Str,
                        value: Schema::ANYTHING,
                    }],
                ),
                constraints,
            )
        };
        let one = [words(word(0)), every(vec![Constraint::MinLen(1)])];
        assert_eq!(
            records::the_record_a_length_leaves(&one, &cx)
                .map(|record| relation(&record, &record_a())),
            Some(Relation::Holds)
        );
        let short = [
            words(Schema::union([word(0), word(1)])),
            every(vec![Constraint::MinLen(1)]),
        ];
        assert_eq!(records::the_record_a_length_leaves(&short, &cx), None);
    }

    fn record_a() -> Schema {
        record(&["a"])
    }
}

/// A supertype's clause of constants the subject never spells, beside the pair.
mod an_unspelled_clause {
    use super::*;

    /// A clause of constants is beside a record where no field of it names one
    /// and no clause of it holds one: `Literal["b"]` beside `{a: str}`, and not
    /// `Literal["a"]`, nor `Literal["b"]` beside a record whose own clause holds
    /// `b`.
    #[test]
    fn a_clause_is_beside_a_record_naming_none_of_its_constants() {
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&a_plain_value::Table, &[], &budget);
        let clause = |key: Schema| MapClause {
            key,
            value: Schema::Bytes,
        };
        let named_a = [Field {
            name: "a".into(),
            schema: Schema::Str,
            required: true,
        }];
        assert!(records::names_no_key_of(
            &clause(Schema::Literal(ConstIx::new(1))),
            &named_a,
            &[],
            &mut cx
        ));
        assert!(!records::names_no_key_of(
            &clause(Schema::Literal(ConstIx::new(0))),
            &named_a,
            &[],
            &mut cx
        ));
        let holding_b = [MapClause {
            key: Schema::Literal(ConstIx::new(1)),
            value: Schema::Int,
        }];
        assert!(!records::names_no_key_of(
            &clause(Schema::Literal(ConstIx::new(1))),
            &[],
            &holding_b,
            &mut cx
        ));
        // A clause of a kind names no constants, and is never set beside.
        assert!(!records::names_no_key_of(
            &clause(Schema::Str),
            &[],
            &[],
            &mut cx
        ));
    }

    /// One constant, the word `a`, read against the pattern `c` as the bindings'
    /// matcher reads it: outside.
    struct WordA;
    impl Constants for WordA {
        fn constant(&self, index: ConstIx) -> Option<Operand> {
            (index.get() == 0).then(|| Operand::Word(b"a".to_vec(), Kind::Str))
        }
    }
    impl LeafRelations for WordA {
        fn leaf_subtype(&self, sub: &Schema, sup: &Schema) -> Option<bool> {
            let (Schema::Literal(_), Schema::Refine { constraints, .. }) = (sub, sup) else {
                return None;
            };
            matches!(&**constraints, [Constraint::Regex(pattern)] if pattern == "c")
                .then_some(false)
        }
        fn literal_kind(&self, constant: ConstIx) -> Option<Kind> {
            (constant.get() == 0).then_some(Kind::Str)
        }
    }

    /// `dict[Regex("c"), str]` is below `{"c?": int | None | str, Literal["a"]:
    /// bytes}`: the subject's keys are the word `c`, the field reads it, and the
    /// literal clause reads no key the subject holds.
    #[test]
    fn a_clause_of_constants_the_subject_never_spells_is_beside_the_pair() {
        let words = Schema::refine(Schema::Str, vec![Constraint::Regex("c".into())]);
        let subject = Schema::keyed_map(
            Vec::new(),
            vec![MapClause {
                key: words,
                value: Schema::Str,
            }],
        );
        let field = Field {
            name: "c".into(),
            schema: Schema::union([Schema::Int, Schema::NoneType, Schema::Str]),
            required: false,
        };
        let beside = |value: Schema| {
            Schema::keyed_map(
                vec![field.clone()],
                vec![MapClause {
                    key: Schema::Literal(ConstIx::new(0)),
                    value,
                }],
            )
        };
        let table = WordA;
        assert_eq!(
            subject.subtype_relation_under(&beside(Schema::Bytes), &table, &[]),
            Relation::Holds
        );
        // A field refusing the subject's value is not read past.
        let refusing = Schema::keyed_map(
            vec![Field {
                name: "c".into(),
                schema: Schema::Int,
                required: false,
            }],
            vec![MapClause {
                key: Schema::Literal(ConstIx::new(0)),
                value: Schema::Bytes,
            }],
        );
        assert_ne!(
            subject.subtype_relation_under(&refusing, &table, &[]),
            Relation::Holds
        );
    }
}

/// A pair asked through a complement, read by the parts of the pair it turns to.
mod a_turned_pair {
    use super::*;

    /// Two integer bounds, `2` and `3`, compared as Python compares them.
    struct Bounds;
    impl Constants for Bounds {
        fn operand(&self, index: OperandIx) -> Option<Operand> {
            [2, 3]
                .get(index.get())
                .map(|value| Operand::Integer(*value))
        }
    }
    impl LeafRelations for Bounds {
        fn leaf_subtype(&self, _: &Schema, _: &Schema) -> Option<bool> {
            None
        }
        fn operand_kind(&self, index: OperandIx) -> Option<Kind> {
            (index.get() < 2).then_some(Kind::Int)
        }
        fn compare(&self, left: OperandIx, right: OperandIx) -> Option<core::cmp::Ordering> {
            Some(left.get().cmp(&right.get()))
        }
    }

    /// `int >= 2 | int <= 3 | Annotated[dict, MaxLen(2)]`: the two bounds cover
    /// the integers, and the dict branch holds none, which the sets cannot read
    /// for the length over a map of anything.
    fn covering() -> Schema {
        let bound = |constraint| Schema::refine(Schema::Int, vec![constraint]);
        let dicts = Schema::keyed_map(
            Vec::new(),
            vec![MapClause {
                key: Schema::ANYTHING,
                value: Schema::ANYTHING,
            }],
        );
        Schema::union([
            bound(Constraint::Ge(OperandIx::new(0))),
            bound(Constraint::Le(OperandIx::new(1))),
            Schema::refine(dicts, vec![Constraint::MaxLen(2)]),
        ])
    }

    /// `¬B ⊆ ¬int` is `int ⊆ B`, which the parts of that pair decide.
    #[test]
    fn a_complement_below_a_complement_is_read_turned() {
        let covering = covering();
        assert_eq!(
            Schema::Int.subtype_relation_under(&covering, &Bounds, &[]),
            Relation::Holds
        );
        assert_eq!(
            covering
                .complement()
                .subtype_relation_under(&Schema::Int.complement(), &Bounds, &[]),
            Relation::Holds
        );
    }

    /// `int ∧ ¬B` is empty where `int ⊆ B`, the branch sharing no integer left out.
    #[test]
    fn a_meet_with_a_complement_is_read_below_the_branches_it_meets() {
        let meet = Schema::Intersection(vec![Schema::Int, covering().complement()].into());
        assert_eq!(
            meet.subtype_relation_under(&Schema::Nothing, &Bounds, &[]),
            Relation::Holds
        );
    }
}

/// A word's length range against a table of constants, by how many words a
/// length holds.
mod a_length_past_a_table {
    use super::*;

    /// The spill reads a refinement of a word's length, which its two arms hand
    /// it, and nothing else by its lengths: a union of two is read by its
    /// branches, each a refinement, though its lengths spill too.
    #[test]
    fn the_spill_reads_a_refinement_alone_by_its_lengths() {
        let budget = Budget::new(DECISION_BUDGET);
        let cx = Cx::new(&a_plain_value::Table, &[], &budget);
        let table = Schema::Literal(a_plain_value::WORD);
        let refined = words(Schema::Str, 2, 3);
        assert!(literals::spills_past_a_table(&refined, &table, &cx));
        let joined = Schema::Union(vec![words(Schema::Str, 0, 0), refined].into());
        assert!(
            joined.read_as_lengths(|_| true).is_some(),
            "the premise: its lengths read"
        );
        assert!(!literals::spills_past_a_table(&joined, &table, &cx));
    }

    fn words(base: Schema, least: usize, most: usize) -> Schema {
        Schema::refine(
            base,
            vec![Constraint::MinLen(least), Constraint::MaxLen(most)],
        )
    }

    /// One length of a `str` holds more words than a table of one constant, and a
    /// range past the automaton's state bound is refuted by that count alone.
    #[test]
    fn a_length_range_holding_more_words_than_a_table_is_outside_it() {
        let table = Schema::Literal(a_plain_value::WORD);
        let oracle = a_plain_value::Table;
        for most in [1, 1000] {
            assert_eq!(
                words(Schema::Str, 1, most).subtype_relation_under(&table, &oracle, &[]),
                Relation::Fails,
                "{most}"
            );
        }
    }

    /// The count, read off the lengths: a `bytes` of length two holds 65,536
    /// words and one of length three 16,777,216.
    #[test]
    fn a_length_holds_the_alphabet_to_its_power_in_words() {
        let two = words(Schema::Bytes, 2, 2);
        let two = two.read_as_lengths(|_| true).expect("a length bound");
        assert!(two.holds_more_words_than(65_535));
        assert!(!two.holds_more_words_than(65_536));
        let three = words(Schema::Bytes, 2, 3);
        let three = three.read_as_lengths(|_| true).expect("a length bound");
        assert!(three.holds_more_words_than(65_536));
        let empty = words(Schema::Str, 0, 0);
        let empty = empty.read_as_lengths(|_| true).expect("a length bound");
        assert!(!empty.holds_more_words_than(0));
        let one = words(Schema::Str, 1, 1);
        let one = one.read_as_lengths(|_| true).expect("a length bound");
        assert!(one.holds_more_words_than(1_114_111));
        assert!(!one.holds_more_words_than(1_114_112));
    }
}

/// Readings asked directly, each a mechanism a later reading answers the same
/// pairs by another route: through the relation alone none of them is seen.
mod readings_another_route_shadows {
    use super::*;

    /// The bounds of a meet's refined members read together: `int >= 3` and
    /// `int <= 2` hold no value between them, and a meet with no refined
    /// member has no bounds to read. The sets read the same pair, so the
    /// relation alone does not show this reading.
    #[test]
    fn a_meets_refined_bounds_are_read_together() {
        struct Two;
        impl Constants for Two {
            fn operand(&self, index: OperandIx) -> Option<Operand> {
                [2, 3]
                    .get(index.get())
                    .map(|value| Operand::Integer(*value))
            }
        }
        impl LeafRelations for Two {
            fn leaf_subtype(&self, _: &Schema, _: &Schema) -> Option<bool> {
                None
            }
            fn operand_kind(&self, index: OperandIx) -> Option<Kind> {
                (index.get() < 2).then_some(Kind::Int)
            }
            fn compare(&self, left: OperandIx, right: OperandIx) -> Option<core::cmp::Ordering> {
                Some(left.get().cmp(&right.get()))
            }
        }
        let at_least_three = refine(Schema::Int, Constraint::Ge(OperandIx::new(1)));
        let at_most_two = refine(Schema::Int, Constraint::Le(OperandIx::new(0)));
        assert!(emptiness::intersection_bounds_unsatisfiable(
            &[at_least_three.clone(), at_most_two],
            &Two
        ));
        assert!(!emptiness::intersection_bounds_unsatisfiable(
            &[at_least_three, Schema::Int],
            &Two
        ));
        assert!(!emptiness::intersection_bounds_unsatisfiable(
            &[Schema::Int, Schema::Str],
            &Two
        ));
    }

    fn word(at: usize) -> Schema {
        Schema::Literal(ConstIx::new(at))
    }

    fn refine(base: Schema, constraint: Constraint) -> Schema {
        Schema::refine(base, vec![constraint])
    }

    /// A union refuted is refuted by a value one of its members holds, whatever its own
    /// emptiness reads as: of two members a predicate hides neither is read to hold a
    /// value, and the refutation stands. Of one such member it does not.
    #[test]
    fn a_unions_refutation_is_read_already() {
        let hidden = |index| refine(Schema::Int, Constraint::Predicate(PredIx::new(index)));
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&NoLeafRelations, &[], &budget);
        let mut witnessed = |schema: &Schema| schema.witnessed(Relation::Fails, &mut cx);
        let either = Schema::Union(vec![hidden(0), hidden(1)].into());
        assert_eq!(witnessed(&either), Relation::Fails);
        assert_eq!(witnessed(&hidden(0)), Relation::Unknown);
    }

    /// A union is the universe where the rules read its complements' meet empty and the sets
    /// cannot lower it: two records apart at a field, beside a class.
    #[test]
    fn a_unions_complement_is_read_empty_by_the_rules_alone() {
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&NoLeafRelations, &[], &budget);
        let mut read = |met: &[Schema]| {
            let meet = Schema::meet_within(met.iter().cloned(), &[]);
            let by_the_rules = meet.is_empty_rec(&mut cx);
            let by_the_sets = cx.denotes_no_value(&meet);
            let union = Schema::Union(met.iter().cloned().map(Schema::complement).collect());
            let empty = union.union_complement_is_empty(&mut cx);
            (by_the_rules, by_the_sets, empty)
        };
        let tagged = |schema| open(vec![field("tag", schema, true)]);
        let class = Schema::Instance(ClassIx::new(0));
        let records = [tagged(Schema::Int), tagged(Schema::Str), class.clone()];
        assert_eq!(read(&records), (true, false, true));
        assert_eq!(read(&[tagged(Schema::Int), class]), (false, false, false));
    }

    // THEORY: kinds-decompose-emptiness
    /// A union that holds no value of some kind is not everything, and is read so for no
    /// step: a refined number beside a text holds no `None`. A union that may hold a value
    /// of every kind is asked its complements' meet, here a refined number.
    #[test]
    fn a_union_short_of_a_kind_is_not_the_universe() {
        let numbers = refine(Schema::Int, Constraint::Ge(OperandIx::new(0)));
        let read = |members: &[Schema]| {
            let budget = Budget::new(DECISION_BUDGET);
            let mut cx = Cx::new(&NoLeafRelations, &[], &budget);
            let empty = Schema::Union(members.into()).union_complement_is_empty(&mut cx);
            (empty, DECISION_BUDGET - budget.left())
        };
        assert_eq!(read(&[numbers.clone(), Schema::Str]), (false, 0));
        let (empty, steps) = read(&[numbers.clone().complement(), Schema::Str]);
        assert!(!empty);
        assert!(steps > 0);
        let everything = [numbers.clone(), numbers.complement()];
        assert!(read(&everything).0);
    }

    /// A subject below a table is one whose meet with the table's complement is
    /// empty, and a meet that is not is no proof: `a | b` against `a` meets
    /// `¬a` in `b`.
    #[test]
    fn a_meet_with_the_tables_complement_proves_only_where_it_is_empty() {
        let budget = Budget::new(DECISION_BUDGET);
        let cx = Cx::new(&a_plain_value::Table, &[], &budget);
        let both = Schema::Union(vec![word(0), word(1)].into());
        assert_ne!(both.decided_as_respelled(&word(0), &cx), Relation::Holds);
    }

    /// The two readings a subject's meet with a table's complement is asked,
    /// as `is_empty` asks them, each under the allowance the table's reading
    /// gives it: the walk's emptiness, and the relation of a meet holding a
    /// complement, the rest below the complement's inner set.
    fn the_meet_with_the_tables_complement(
        subject: &Schema,
        table: &Schema,
        cx: &Cx<'_>,
    ) -> (bool, Relation) {
        let difference =
            Schema::meet_within([subject.clone(), table.clone().complement()], cx.defs);
        let allowance = Budget::new(cx.budget.left().min(respelling()));
        let walked = difference.empty_under(&mut cx.within_this_query(&allowance));
        let allowance = Budget::new(cx.budget.left().min(respelling()));
        let related = difference.below_the_set_it_complements(&cx.within_this_query(&allowance));
        (walked, related)
    }

    // THEORY: semantic-subtyping
    /// A subject is below a table where the walk reads its meet with the
    /// table's complement empty and the relation declines that meet: `"a" ∧ 3`,
    /// two constants of two kinds, meets `¬"b"` in nothing, and the relation
    /// does not place `"a" ∧ 3` below `"b"`. Each reading decides a meet the
    /// other declines, so each is held by a pair it alone decides, and the
    /// test asserts that the other declines: a reading that later decides the
    /// pair too fails it here, where a mutant of the two readings' join would
    /// survive every test.
    #[test]
    fn a_meet_with_the_tables_complement_the_walk_alone_reads_empty_proves() {
        let budget = Budget::new(DECISION_BUDGET);
        let cx = Cx::new(&a_plain_value::Table, &[], &budget);
        let subject = Schema::meet([word(0), word(3)]);
        let (walked, related) = the_meet_with_the_tables_complement(&subject, &word(1), &cx);
        assert!(walked);
        assert_eq!(related, Relation::Unknown);
        assert_eq!(subject.decided_as_respelled(&word(1), &cx), Relation::Holds);
    }

    // THEORY: semantic-subtyping
    /// And where the relation places the meet and the walk declines it:
    /// `str ∧ "a"` is below `"a" | c` as a meet is below a member, and the walk
    /// does not read `str ∧ "a" ∧ ¬("a" | c)` empty, `c` a constant of no
    /// builtin kind.
    #[test]
    fn a_meet_with_the_tables_complement_the_relation_alone_places_proves() {
        let budget = Budget::new(DECISION_BUDGET);
        let cx = Cx::new(&a_plain_value::Table, &[], &budget);
        let subject = Schema::meet([Schema::Str, word(0)]);
        let table = Schema::union([word(0), word(2)]);
        let (walked, related) = the_meet_with_the_tables_complement(&subject, &table, &cx);
        assert!(!walked);
        assert_eq!(related, Relation::Holds);
        assert_eq!(subject.decided_as_respelled(&table, &cx), Relation::Holds);
    }

    /// A collection holds the empty one whatever its element, and no bound on
    /// how many: one value at least.
    #[test]
    fn a_collection_counts_one_value_at_least() {
        let oracle = a_plain_value::Table;
        assert_eq!(
            emptiness::value_count_bounds(&Schema::set(Schema::Int), &oracle),
            (1, usize::MAX)
        );
    }

    /// A set of an empty element holds the empty set alone, so a length of one
    /// at least misses its shape.
    #[test]
    fn a_set_of_nothing_is_missed_by_a_length_of_one() {
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&a_plain_value::Table, &[], &budget);
        let constraints: crate::ir::Constraints = vec![Constraint::MinLen(1)].into();
        assert!(emptiness::lengths_miss_the_shape(
            &Schema::set(Schema::Nothing),
            &constraints,
            &mut cx,
            |_, _| false
        ));
        assert!(!emptiness::lengths_miss_the_shape(
            &Schema::set(Schema::Int),
            &constraints,
            &mut cx,
            |_, _| false
        ));
    }

    /// A sized base whose bounds admit zero holds the empty value, which a
    /// supertype refusing zero refuses: `Annotated[set[int], MinLen(0)]` against
    /// `Annotated[set[int], MinLen(1)]`.
    #[test]
    fn the_empty_value_refused_is_read_through_a_refinement() {
        let sets = Schema::set(Schema::Int);
        let any = refine(sets.clone(), Constraint::MinLen(0));
        let some = refine(sets, Constraint::MinLen(1));
        assert!(any.the_empty_refused(&some));
        assert!(!some.the_empty_refused(&any));
    }

    /// A field two records share is refuted by the sets where its types share
    /// no value, and not where they agree.
    #[test]
    fn a_shared_field_is_refuted_where_its_types_part() {
        let budget = Budget::new(DECISION_BUDGET);
        let cx = Cx::new(&a_plain_value::Table, &[], &budget);
        let field = |schema: Schema| {
            vec![Field {
                name: "x".into(),
                schema,
                required: true,
            }]
        };
        assert!(records::a_shared_field_refuted_by_the_sets(
            &field(Schema::Int),
            &field(Schema::Str),
            &cx
        ));
        assert!(!records::a_shared_field_refuted_by_the_sets(
            &field(Schema::Int),
            &field(Schema::Int),
            &cx
        ));
    }

    /// A subject sharing no value with any branch of a union is refuted below
    /// it, by the cheap disjointness and by the full reading alike, where the
    /// union of no branches left is a pair the rules decline: a pattern's words
    /// against `int | float`.
    #[test]
    fn a_subject_meeting_no_branch_is_refuted_below_the_union() {
        let words = refine(Schema::Str, Constraint::Regex("a+".into()));
        let branches = [Schema::Int, Schema::Float];
        for full in [false, true] {
            let budget = Budget::new(DECISION_BUDGET);
            let mut cx = Cx::new(&NoLeafRelations, &[], &budget);
            assert_eq!(
                words.below_the_branches_it_can_meet(&branches, full, &mut cx),
                Relation::Fails,
                "full: {full}"
            );
        }
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&NoLeafRelations, &[], &budget);
        assert_eq!(
            words.is_subtype_rec(&Schema::Union(Vec::new().into()), &mut cx),
            Relation::Unknown,
            "the union of no branch is declined"
        );
    }
}

/// A pool holding a float step, `0.5`, at slot 0, and an exact `Decimal('2.5')` at
/// slot 1, with a slot 2 it cannot read, as a subclass of either is to the bindings.
struct Steps;
impl Constants for Steps {
    fn operand(&self, index: OperandIx) -> Option<Operand> {
        match index.get() {
            0 => Some(Operand::Float(0.5)),
            1 => Some(Operand::Rational {
                floor: crate::descr::wide::WideInt::Small(2),
                ceil: crate::descr::wide::WideInt::Small(3),
                below: 2.5,
                above: 2.5,
            }),
            _ => None,
        }
    }
}
impl LeafRelations for Steps {
    fn leaf_subtype(&self, _: &Schema, _: &Schema) -> Option<bool> {
        None
    }
    fn operand_kind(&self, operand: OperandIx) -> Option<Kind> {
        (operand.get() == 0).then_some(Kind::Float)
    }
}

/// `Annotated[int, MultipleOf(step)]`, the step at `slot` of [`Steps`].
fn an_int_step(slot: usize) -> Schema {
    Schema::Refine {
        base: Arc::new(Schema::Int),
        constraints: vec![Constraint::MultipleOf(OperandIx::new(slot))].into(),
    }
}

/// A meet of a whole kind with members of that kind alone holds what they hold:
/// `int` met with an `int` refined by a float step holds `0`, as the refinement does,
/// and `int` holds `bool`. A member of another kind keeps the kind's own reading: `str`
/// met with the refinement holds nothing.
#[test]
fn a_meet_of_a_kind_with_members_of_it_is_the_meet_of_the_members() {
    let below_nothing =
        |schema: &Schema| schema.subtype_relation_under(&Schema::Nothing, &Steps, &[]);
    let meet = |members: Vec<Schema>| Schema::Intersection(members.into());
    assert_eq!(
        below_nothing(&an_int_step(0)),
        Relation::Fails,
        "the premise: 0 is a value"
    );
    assert_eq!(
        below_nothing(&meet(vec![Schema::Int, an_int_step(0)])),
        Relation::Fails,
        "the meet with its base holds 0 too"
    );
    assert_eq!(
        below_nothing(&meet(vec![Schema::Int, Schema::Bool])),
        Relation::Fails,
        "an int is a boolean's kind"
    );
    assert_ne!(
        below_nothing(&meet(vec![Schema::Str, an_int_step(0)])),
        Relation::Fails,
        "no str is an int"
    );
}

/// Zero is a multiple of an exact `Fraction` or `Decimal` step, `0 % q` being an
/// exact zero, and a step the pool hands over as no exact rational declines.
#[test]
fn zero_is_a_multiple_of_an_exact_rational_step() {
    let below_nothing =
        |schema: &Schema| schema.subtype_relation_under(&Schema::Nothing, &Steps, &[]);
    assert_eq!(
        below_nothing(&an_int_step(1)),
        Relation::Fails,
        "an exact Decimal step"
    );
    assert_eq!(
        below_nothing(&an_int_step(2)),
        Relation::Unknown,
        "a step read as nothing"
    );
}

/// A set the deciders place inside `c`, and that holds a value, is refuted below
/// `¬c` [FCB08, §4.1], where only the readings past the rules prove it inside.
///
/// The record a translation from JSON Schema writes for an object of named
/// properties and a property pattern. The constant `{"foo": 1, "vroom": 1}` lies
/// inside it, which the rules cannot prove under an oracle that matches no
/// pattern, and the set representation does, reading the pattern as the
/// language it denotes. The pair below the record's complement is asked bare and
/// as the translation writes `not`, the complement met with the JSON values.
#[test]
fn a_set_inside_c_that_holds_a_value_is_refuted_below_the_complement_of_c() {
    let json = Schema::Ref(DefIx::new(0));
    let defs = vec![Schema::union([
        Schema::NoneType,
        Schema::Bool,
        Schema::Int,
        Schema::Float,
        Schema::Str,
        Schema::list(SeqShape::homogeneous(json.clone())),
        Schema::keyed_map(
            Vec::new(),
            vec![MapClause {
                key: Schema::Str,
                value: json.clone(),
            }],
        ),
    ])];
    let pattern = Schema::meet([
        Schema::Str,
        Schema::refine(
            Schema::Str,
            vec![Constraint::Regex("(?s:.*)(?:^v)(?s:.*)".into())],
        ),
    ]);
    let record = Schema::keyed_map(
        vec![field("foo", json.clone(), false)],
        vec![MapClause {
            key: pattern,
            value: json.clone(),
        }],
    );
    let one = || Schema::Literal(ConstIx::new(3));
    let constant = Schema::record(
        vec![field("foo", one(), true), field("vroom", one(), true)],
        Openness::Closed,
    );
    let budget = Budget::new(DECISION_BUDGET);
    let mut cx = Cx::new(&Words, &defs, &budget);
    let outside = record.clone().complement();
    assert!(!by_the_rules(&constant, &record));
    assert_eq!(
        constant.inside_what_it_complements(&outside, &mut cx),
        Relation::Fails,
        "a value of the constant lies inside the record"
    );
    // An empty subject is below every complement, and the reading says so.
    assert_eq!(
        Schema::Nothing.inside_what_it_complements(&outside, &mut cx),
        Relation::Holds
    );
    // It reads a complement alone, and a subject outside the inner set is not its
    // question.
    assert_eq!(
        constant.inside_what_it_complements(&record, &mut cx),
        Relation::Unknown
    );
    let elsewhere = Schema::record(vec![field("bar", one(), true)], Openness::Closed);
    assert_eq!(
        elsewhere.inside_what_it_complements(&outside, &mut cx),
        Relation::Unknown
    );
    let relation = |sup: &Schema| constant.subtype_relation_under(sup, &Words, &defs);
    assert_eq!(relation(&outside), Relation::Fails);
    assert_eq!(
        relation(&Schema::meet([json.clone(), outside])),
        Relation::Fails
    );
}

// THEORY: a-pair-is-split-on-one-set
/// A pair every decider declines is split on a set its supertype negates: `U ⊆ T`
/// is `U ∧ C ⊆ T` and `U ∧ ¬C ⊆ T`, `U` being the union of its halves
/// [LN26, §3.1, Def. 3.3] and a union below `T` where each member is
/// [FCB08, Def. 4.1].
///
/// `J ⊆ 1 ∪ (J ∧ ¬1)` is the excluded middle a translation from JSON Schema
/// writes for `anyOf [Y, not Y]`, `J` the JSON values, and holds for every `J`;
/// the negated set may be a union whose members the supertype holds flattened.
/// A half refuted refutes the pair. A half already holding the set is not split
/// on it again, and a set a predicate answers is not split on at all, since a
/// predicate answering two calls apart obeys no excluded middle.
#[test]
fn a_declined_pair_is_split_on_a_set_its_supertype_negates() {
    let json = Schema::Ref(DefIx::new(0));
    let defs = vec![Schema::union([
        Schema::NoneType,
        Schema::Bool,
        Schema::Int,
        Schema::Float,
        Schema::Str,
        Schema::list(SeqShape::homogeneous(json.clone())),
        Schema::keyed_map(
            Vec::new(),
            vec![MapClause {
                key: Schema::Str,
                value: json.clone(),
            }],
        ),
    ])];
    let one = Schema::Literal(ConstIx::new(3));
    let word = Schema::Literal(ConstIx::new(1));
    let either = Schema::union([one.clone(), word.clone()]);
    // Each pair asked as a query of its own, which holds no goal of the one before.
    let split = |sub: &Schema, sup: &Schema| {
        let budget = Budget::new(DECISION_BUDGET);
        sub.split_on_a_set_it_negates(sup, &mut Cx::new(&Words, &defs, &budget))
    };
    let middle = |set: &Schema| {
        Schema::union([
            set.clone(),
            Schema::meet([json.clone(), set.clone().complement()]),
        ])
    };
    assert_eq!(split(&json, &middle(&one)), Relation::Holds);
    assert_eq!(split(&json, &middle(&either)), Relation::Holds);
    assert_eq!(
        json.subtype_relation_under(&middle(&either), &Words, &defs),
        Relation::Holds
    );
    // The half outside `1` holds every other integer, which `Str ∧ ¬1` does not.
    let narrower = Schema::union([
        one.clone(),
        Schema::meet([Schema::Str, one.clone().complement()]),
    ]);
    assert_eq!(split(&json, &narrower), Relation::Fails);
    // A subject already met with the set is not split on it again.
    let held = Schema::meet([json.clone(), one.clone()]);
    assert_eq!(split(&held, &middle(&one)), Relation::Unknown);
    let negated = Schema::meet([json.clone(), one.clone().complement()]);
    assert_eq!(split(&negated, &middle(&one)), Relation::Unknown);
    // A meet holding another set is split as any subject is.
    let but_a_word = Schema::meet([json.clone(), word.clone().complement()]);
    assert_eq!(split(&but_a_word, &middle(&one)), Relation::Holds);
    // A set a predicate answers obeys no excluded middle.
    let answered = Schema::refine(Schema::Int, vec![Constraint::Predicate(PredIx::new(0))]);
    assert_eq!(split(&json, &middle(&answered)), Relation::Unknown);
    // The sets a pair is split on stop at `SPLITS`: members ahead of the excluded
    // middle negate kinds whose splits decide nothing alone, since the half
    // outside each still needs the split on `list[int]`.
    let ints = Schema::list(SeqShape::homogeneous(Schema::Int));
    let kinds = [Schema::NoneType, Schema::Bool, Schema::Float, Schema::Str];
    assert!(kinds.len() >= super::SPLITS);
    let past = |ahead: usize| {
        let mut members: Vec<Schema> = kinds
            .iter()
            .take(ahead)
            .map(|kind| Schema::meet([Schema::Bytes, kind.clone().complement()]))
            .collect();
        members.push(middle(&ints));
        Schema::union(members)
    };
    assert_eq!(split(&json, &past(super::SPLITS - 1)), Relation::Holds);
    assert_eq!(split(&json, &past(super::SPLITS)), Relation::Unknown);
    // A half the rules and the set representation decline is asked of its
    // parts, once every set's halves were asked of the two: `J ⊆ {ref: a} ∪
    // (J ∧ ¬{ref: b})` is refuted on `{ref: b}`, the half inside `{ref: b}`
    // meeting the second branch alone and being a value of the set it complements.
    let record = |word: Schema| Schema::record(vec![field("ref", word, true)], Openness::Closed);
    let renamed = Schema::union([
        record(Schema::Literal(ConstIx::new(0))),
        Schema::meet([json.clone(), record(word).complement()]),
    ]);
    assert_eq!(split(&json, &renamed), Relation::Fails);
    assert_eq!(
        json.subtype_relation_under(&renamed, &Words, &defs),
        Relation::Fails
    );
}

// THEORY: a-cut-reference-proves
/// A recursive subject is narrowed twice where once finds no value, past every
/// other reading: the JSON values below the same values but mappings of `None`.
///
/// One unfolding cuts the subject's mappings to the empty one, which the
/// supertype holds; two hold `{str: None | bool | ...}`, among them `{"a": 1}`,
/// which it does not. The second unfolding lies inside the fixpoint as the first
/// does [FCB08, §4.3], so the value refutes.
#[test]
fn a_recursive_subject_is_narrowed_twice_where_once_finds_no_value() {
    let json = Schema::Ref(DefIx::new(0));
    let body = |mapped: Schema| {
        Schema::union([
            Schema::NoneType,
            Schema::Bool,
            Schema::Int,
            Schema::Float,
            Schema::Str,
            Schema::list(SeqShape::homogeneous(json.clone())),
            Schema::keyed_map(
                Vec::new(),
                vec![MapClause {
                    key: Schema::Str,
                    value: mapped,
                }],
            ),
        ])
    };
    let defs = vec![body(json.clone())];
    let nones = body(Schema::NoneType);
    let (read, side) = nones.read_as_a_supertype();
    assert_eq!(
        json.refuted_narrowed(read, side, &defs, &Words),
        Relation::Unknown
    );
    assert_eq!(
        json.refuted_narrowed_deeper(&nones, &Words, &defs),
        Relation::Fails
    );
    assert_eq!(
        json.subtype_relation_under(&nones, &Words, &defs),
        Relation::Fails
    );
    // The supertype holding the subject's own mappings is the subject, and no
    // unfolding finds a value outside it.
    assert_eq!(
        json.refuted_narrowed_deeper(&body(json.clone()), &Words, &defs),
        Relation::Unknown
    );
}

/// A meet of sequences is the one sequence of their items' meet under their bounds,
/// the spelling the rules read a refinement of a sequence in.
mod a_meet_of_sequences {
    use super::*;

    fn list_of(item: Schema) -> Schema {
        Schema::list(SeqShape::homogeneous(item))
    }

    fn at_least(base: Schema, n: usize) -> Schema {
        Schema::refine(base, vec![Constraint::MinLen(n)])
    }

    /// The JSON values, `μj. None | bool | int | float | str | list[j] | dict[str, j]`.
    fn json() -> (Schema, Vec<Schema>) {
        let at = Schema::Ref(DefIx::new(0));
        let map = Schema::keyed_map(
            Vec::new(),
            vec![MapClause {
                key: Schema::Str,
                value: at.clone(),
            }],
        );
        let body = Schema::union([
            Schema::NoneType,
            Schema::Bool,
            Schema::Int,
            Schema::Float,
            Schema::Str,
            list_of(at.clone()),
            map,
        ]);
        (at, vec![body])
    }

    #[test]
    fn a_bound_over_every_list_stands_on_the_items_list() {
        let any = list_of(Schema::Anything(Spelling::Any));
        let members = [list_of(Schema::Str), at_least(any, 1)];
        assert_eq!(
            readings::a_meet_of_sequences_as_one(&members, &[]),
            Some(at_least(list_of(Schema::Str), 1))
        );
        assert_eq!(
            readings::a_meet_of_sequences_as_one(&members[..1], &[]),
            None
        );
        let tuples = Schema::tuple(SeqShape::homogeneous(Schema::Str));
        assert_eq!(
            readings::a_meet_of_sequences_as_one(&[list_of(Schema::Str), tuples], &[]),
            None
        );
    }

    // THEORY: a-sequence-splits-across-a-union
    /// The meet a translation from JSON Schema writes for `minItems` beside the items:
    /// the union of `[]` and the items' list is distributed, the `[]` branch holds
    /// none of the bound's values, and the JSON values absorb `str`.
    #[test]
    fn the_json_spelling_of_min_items_is_one_refined_list() {
        let (json, defs) = json();
        let empty = Schema::list(SeqShape::fixed([]));
        let members = [
            list_of(json),
            Schema::union([empty, list_of(Schema::Str)]),
            at_least(list_of(Schema::Anything(Spelling::Any)), 1),
        ];
        assert_eq!(
            readings::a_meet_of_sequences_as_one(&members, &defs),
            Some(at_least(list_of(Schema::Str), 1))
        );
    }

    /// A fixed shape shorter than another's prefix holds no value of the meet.
    #[test]
    fn a_fixed_shape_shorter_than_a_prefix_is_nothing() {
        let one = Schema::list(SeqShape::fixed([Schema::Int]));
        let two = Schema::list(SeqShape::fixed([Schema::Int, Schema::Int]));
        assert_eq!(
            readings::a_meet_of_sequences_as_one(&[one, two], &[]),
            Some(Schema::Nothing)
        );
    }

    /// A fixed shape is kept under a bound its one length meets and is nothing under
    /// one it misses, and a union branch of another container leaves the meet unread.
    #[test]
    fn a_fixed_shape_is_read_under_the_bounds_its_length_meets() {
        let any = || list_of(Schema::Anything(Spelling::Any));
        let pair = Schema::list(SeqShape::fixed([Schema::Int, Schema::Int]));
        let read = |bound: Constraint| {
            readings::a_meet_of_sequences_as_one(
                &[pair.clone(), Schema::refine(any(), vec![bound.clone()])],
                &[],
            )
        };
        let kept = |bound: Constraint| Some(Schema::refine(pair.clone(), vec![bound]));
        for bound in [
            Constraint::MinLen(2),
            Constraint::MaxLen(2),
            Constraint::MaxLen(3),
        ] {
            assert_eq!(read(bound.clone()), kept(bound));
        }
        for bound in [Constraint::MinLen(3), Constraint::MaxLen(1)] {
            assert_eq!(read(bound), Some(Schema::Nothing));
        }
        let tuples = Schema::tuple(SeqShape::homogeneous(Schema::Str));
        let members = [
            list_of(Schema::Str),
            at_least(any(), 1),
            Schema::union([tuples, list_of(Schema::Int)]),
        ];
        assert_eq!(readings::a_meet_of_sequences_as_one(&members, &[]), None);
    }

    /// A union with a branch that is no sequence is not distributed: it stays a member
    /// of the meet beside the one sequence the others are read as.
    #[test]
    fn a_union_with_a_branch_that_is_no_sequence_stays_a_member() {
        let words = at_least(list_of(Schema::Str), 1);
        for union in [
            Schema::union([Schema::NoneType, list_of(Schema::Int)]),
            Schema::union([list_of(Schema::Int), Schema::Str]),
        ] {
            let members = [
                list_of(Schema::Str),
                at_least(list_of(Schema::Anything(Spelling::Any)), 1),
                union.clone(),
            ];
            assert_eq!(
                readings::a_meet_of_sequences_as_one(&members, &[]),
                Some(Schema::meet([union, words.clone()])),
            );
        }
    }

    // THEORY: a-sequence-splits-across-a-union
    /// A list of at least one word, as a translation from JSON
    /// Schema writes it, is refuted below a list of records with a required key, on
    /// `["x"]`, and is still proved below the list of words it refines.
    #[test]
    fn a_list_of_at_least_one_word_is_refuted_below_a_list_of_records() {
        let (json, defs) = json();
        let empty = Schema::list(SeqShape::fixed([]));
        let record = Schema::meet([
            Schema::keyed_map(
                Vec::new(),
                vec![MapClause {
                    key: Schema::Str,
                    value: json.clone(),
                }],
            ),
            Schema::record(vec![field("t", Schema::Str, true)], Openness::Closed),
        ]);
        let words = Schema::meet([
            list_of(json.clone()),
            Schema::union([empty.clone(), list_of(Schema::Str)]),
            at_least(list_of(Schema::Anything(Spelling::Any)), 1),
        ]);
        let records = Schema::meet([list_of(json), Schema::union([empty, list_of(record)])]);
        assert_eq!(
            words.subtype_relation_under(&records, &NoLeafRelations, &defs),
            Relation::Fails
        );
        assert_eq!(
            words.subtype_relation_under(
                &at_least(list_of(Schema::Str), 1),
                &NoLeafRelations,
                &defs
            ),
            Relation::Holds
        );
    }

    fn at_most(base: Schema, n: usize) -> Schema {
        Schema::refine(base, vec![Constraint::MaxLen(n)])
    }

    /// The meet a translation from JSON Schema writes for an array of words under one
    /// length bound: the items' list, the union of `[]` and the words' list, and the
    /// bound over every list.
    fn words_under(json: &Schema, bound: Schema) -> Schema {
        Schema::meet([
            list_of(json.clone()),
            Schema::union([Schema::list(SeqShape::fixed([])), list_of(Schema::Str)]),
            bound,
        ])
    }

    /// `dict[str, J] & {"a?": field}`, a closed object as the translation writes it.
    fn object_of(json: &Schema, value: Schema) -> Schema {
        let map = Schema::keyed_map(
            Vec::new(),
            vec![MapClause {
                key: Schema::Str,
                value: json.clone(),
            }],
        );
        Schema::meet([
            map,
            Schema::record(vec![field("a", value, false)], Openness::Closed),
        ])
    }

    // THEORY: a-sequence-splits-across-a-union
    /// One sequence beside a union of sequences is read with the union distributed:
    /// `list[str | int] & (list[int | bytes] | list[str | bytes])` is the lists of
    /// integers or of words, which no member of the meet is below alone.
    #[test]
    fn one_sequence_beside_a_union_of_them_is_read_as_their_union() {
        let subject = Schema::meet([
            list_of(Schema::union([Schema::Str, Schema::Int])),
            Schema::union([
                list_of(Schema::union([Schema::Int, Schema::Bytes])),
                list_of(Schema::union([Schema::Str, Schema::Bytes])),
            ]),
        ]);
        let supertype = Schema::union([list_of(Schema::Int), list_of(Schema::Str)]);
        let budget = Budget::new(DECISION_BUDGET);
        assert_eq!(
            subject.subtype_relation(&supertype, &NoLeafRelations, &[], &budget),
            Relation::Holds
        );
    }

    // THEORY: a-sequence-splits-across-a-union
    /// A meet of sequences below a meet is a goal of its own, read as its one sequence
    /// there by the rules alone: as a list's item, a mapping's value and an object's
    /// field, each below the refined list it is, where no member of it is below alone.
    #[test]
    fn a_meet_of_sequences_below_a_meet_is_read_as_its_one_sequence() {
        let (json, defs) = json();
        let any = || Schema::Anything(Spelling::Any);
        let words = || at_most(list_of(Schema::Str), 5);
        let words_meet = Schema::meet([
            list_of(json.clone()),
            list_of(Schema::Str),
            at_most(list_of(any()), 5),
        ]);
        let a_map_of = |value: Schema| {
            Schema::keyed_map(
                Vec::new(),
                vec![MapClause {
                    key: Schema::Str,
                    value,
                }],
            )
        };
        let rules = |subject: &Schema, supertype: &Schema| {
            let budget = Budget::new(DECISION_BUDGET);
            subject.subtype_relation(supertype, &NoLeafRelations, &defs, &budget)
        };
        let record =
            |value: Schema| Schema::record(vec![field("a", value, false)], Openness::Closed);
        for (subject, supertype) in [
            (
                Schema::meet([list_of(any()), list_of(words_meet.clone())]),
                list_of(words()),
            ),
            (
                Schema::meet([a_map_of(any()), a_map_of(words_meet.clone())]),
                a_map_of(words()),
            ),
            (
                Schema::meet([a_map_of(any()), record(words_meet)]),
                record(words()),
            ),
            (
                object_of(&json, words_under(&json, at_most(list_of(any()), 5))),
                record(words()),
            ),
        ] {
            assert_eq!(rules(&subject, &supertype), Relation::Holds, "{subject:?}");
        }
    }

    // THEORY: a-sequence-splits-across-a-union
    /// A length bound tightened below a meet is refuted, in an object's field and in a
    /// list's items, on a value of the one sequence: six words, and one.
    #[test]
    fn a_length_bound_tightened_below_a_meet_is_refuted() {
        let (json, defs) = json();
        let any = || list_of(Schema::Anything(Spelling::Any));
        let field = |bound: Schema| object_of(&json, words_under(&json, bound));
        let items = |bound: Schema| {
            Schema::meet([list_of(json.clone()), list_of(words_under(&json, bound))])
        };
        for (wide, narrow) in [
            (field(at_most(any(), 6)), field(at_most(any(), 5))),
            (field(at_least(any(), 1)), field(at_least(any(), 2))),
            (items(at_most(any(), 6)), items(at_most(any(), 5))),
            (items(at_least(any(), 1)), items(at_least(any(), 2))),
        ] {
            assert_eq!(
                wide.subtype_relation_under(&narrow, &NoLeafRelations, &defs),
                Relation::Fails,
                "{wide:?}"
            );
            assert_eq!(
                narrow.subtype_relation_under(&wide, &NoLeafRelations, &defs),
                Relation::Holds,
                "{narrow:?}"
            );
        }
    }

    // THEORY: a-sequence-splits-across-a-union
    /// A meet of sequences met inside another one sequence's question is read as its
    /// own one sequence with that question's steps: `list[F1] & list[F2]`, whose items
    /// meet in `list[J] & list[str] & Annotated[list[Any], MaxLen(5)]`, is below the
    /// lists of at most five words, and with `MinLen` bounds a tightened one is refuted
    /// on the item's value, where no member is below alone.
    #[test]
    fn a_meet_of_sequences_inside_a_one_sequence_question_is_read_as_one() {
        let (json, defs) = json();
        let any = || list_of(Schema::Anything(Spelling::Any));
        let rules = |subject: &Schema, supertype: &Schema| {
            let budget = Budget::new(DECISION_BUDGET);
            subject.subtype_relation(supertype, &NoLeafRelations, &defs, &budget)
        };
        let proved = Schema::meet([
            list_of(Schema::meet([list_of(json.clone()), list_of(Schema::Str)])),
            list_of(at_most(any(), 5)),
        ]);
        assert_eq!(
            rules(&proved, &list_of(at_most(list_of(Schema::Str), 5))),
            Relation::Holds
        );
        let empty = Schema::list(SeqShape::fixed([]));
        let refuted = Schema::meet([
            list_of(Schema::meet([
                list_of(json),
                Schema::union([empty, list_of(Schema::Str)]),
            ])),
            list_of(at_least(any(), 1)),
        ]);
        assert_eq!(
            rules(&refuted, &list_of(at_least(any(), 2))),
            Relation::Fails
        );
    }

    /// The witness guard reads a meet's one sequence under an allowance of its own
    /// outside a respelled meet's question, so the query's steps are left as they
    /// were, and with the question's steps inside one.
    #[test]
    fn the_one_sequence_is_read_on_the_query_s_steps_only_inside_a_question() {
        let (json, defs) = json();
        let words = words_under(&json, at_least(list_of(Schema::Anything(Spelling::Any)), 1));
        let outside = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&NoLeafRelations, &defs, &outside);
        assert_eq!(words.verdict_as_one_container(&mut cx), Verdict::Inhabited);
        assert_eq!(outside.left(), DECISION_BUDGET);
        let inside = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&NoLeafRelations, &defs, &inside);
        let _open = Narrowing::open(cx.query());
        assert_eq!(words.verdict_as_one_container(&mut cx), Verdict::Inhabited);
        assert!(inside.left() < DECISION_BUDGET);
    }

    // THEORY: a-sequence-splits-across-a-union
    /// A refutation the one sequence reaches stands on its value where the meet as
    /// written reads as neither empty nor inhabited: `[""]` is a value of the words'
    /// list of at least one, outside every list of at least two.
    #[test]
    fn a_refutation_through_the_one_sequence_stands_on_its_value() {
        let (json, defs) = json();
        let any = || list_of(Schema::Anything(Spelling::Any));
        let words = words_under(&json, at_least(any(), 1));
        let budget = Budget::new(DECISION_BUDGET);
        assert_eq!(
            words.verdict_rec(&mut Cx::new(&NoLeafRelations, &defs, &budget)),
            Verdict::Unknown
        );
        let budget = Budget::new(DECISION_BUDGET);
        assert_eq!(
            words.subtype_relation(&at_least(any(), 2), &NoLeafRelations, &defs, &budget),
            Relation::Fails
        );
    }
}

/// Patterns over `{a, b}`: letters, a class, an empty branch, concatenation,
/// alternation and every repetition, the shapes whose lengths a table reads.
fn a_pattern_over_two_letters() -> impl Strategy<Value = String> {
    let leaf = prop_oneof![
        Just(String::new()),
        Just("a".to_owned()),
        Just("b".to_owned()),
        Just("[ab]".to_owned()),
    ];
    leaf.prop_recursive(3, 12, 2, |inner| {
        prop_oneof![
            (inner.clone(), inner.clone()).prop_map(|(x, y)| format!("{x}{y}")),
            (inner.clone(), inner.clone()).prop_map(|(x, y)| format!("(?:{x}|{y})")),
            (
                inner,
                prop::sample::select(vec!["*", "+", "?", "{1,2}", "{2}"])
            )
                .prop_map(|(x, quantifier)| format!("(?:{x}){quantifier}")),
        ]
    })
}

proptest! {
    /// A pattern against a length bound is answered by the pattern's lengths and
    /// agrees with the walk: a proof leaves no word the pattern matches, of every
    /// word over `{a, b}` up to eight letters, outside the bound, and a refutation
    /// stands on one, or on a language of infinitely many words, which holds one
    /// of every length past some. Where the pattern's lengths read, the pair is
    /// decided.
    #[test]
    fn a_pattern_against_a_length_bound_is_decided_by_its_lengths(
        pattern in a_pattern_over_two_letters(),
        bound in 0usize..=6,
        at_most in any::<bool>(),
    ) {
        let subject = Schema::refine(Schema::Str, vec![Constraint::Regex(pattern.clone())]);
        let constraint = if at_most { Constraint::MaxLen(bound) } else { Constraint::MinLen(bound) };
        let breaks = |length: usize| if at_most { length > bound } else { length < bound };
        let supertype = Schema::refine(Schema::Str, vec![constraint]);
        let matcher = regex::Regex::new(&format!(r"\A(?:{pattern})\z")).expect("a drawn pattern compiles");
        let matched: Vec<usize> = (0..=8u32)
            .flat_map(|length| {
                (0..1u32 << length).map(move |bits| {
                    (0..length).map(|at| if bits >> at & 1 == 1 { 'b' } else { 'a' }).collect::<String>()
                })
            })
            .filter(|word| matcher.is_match(word))
            .map(|word| word.len())
            .collect();
        let lengths = RegularSet::pattern(&pattern, Alphabet::Text)
            .and_then(|set| set.lengths(Alphabet::Text));
        let answer = subject.subtype_relation_under(&supertype, &ByIndex, &[]);
        match answer {
            Relation::Holds => prop_assert!(matched.iter().all(|&length| !breaks(length))),
            Relation::Fails => prop_assert!(
                matched.iter().any(|&length| breaks(length))
                    || lengths.is_some_and(|lengths| at_most && lengths.most.is_none())
            ),
            Relation::Unknown => {}
        }
        if lengths.is_some() {
            prop_assert_ne!(answer, Relation::Unknown);
        }
    }
}

proptest! {
    // THEORY: a-long-word-passes-a-state-twice
    /// What a pattern's table says of a word between two lengths agrees with the words over
    /// `{a, b}` of those lengths: one is there or none is, and it always says which.
    #[test]
    fn a_word_between_two_lengths_is_one_the_pattern_matches(
        pattern in a_pattern_over_two_letters(),
        least in 0usize..=8,
        width in 0usize..=8,
    ) {
        let most = (least + width).min(8);
        let matcher = regex::Regex::new(&format!(r"\A(?:{pattern})\z")).expect("a drawn pattern compiles");
        // The word it writes is one it matches.
        if let Some(word) = RegularSet::word_written(&format!("^{pattern}$")) {
            prop_assert!(matcher.is_match(&word), "{word} of {pattern}");
        }
        let matched = (least..=most).any(|length| {
            (0..1u32 << length).any(|bits| {
                let word: String =
                    (0..length).map(|at| if bits >> at & 1 == 1 { 'b' } else { 'a' }).collect();
                matcher.is_match(&word)
            })
        });
        if let Some(words) = RegularSet::pattern(&pattern, Alphabet::Text) {
            match words.a_word_of_length(least, Some(most), Alphabet::Text) {
                Verdict::Inhabited => prop_assert!(matched),
                Verdict::Empty => prop_assert!(!matched),
                Verdict::Unknown => prop_assert!(false, "{pattern} at {least} to {most}"),
            }
        }
    }
}

/// A pattern beside a length bound it keeps to lowers as the pattern alone, at a
/// bound the counted automaton past its states would refuse lowered on its own,
/// in one refinement and in a meet of two.
#[test]
fn a_bound_a_pattern_keeps_to_lowers_as_the_pattern() {
    let pattern = || Constraint::Regex("[a-f0-9]{24}".into());
    let alone = Schema::refine(Schema::Str, vec![pattern()]);
    let bound = Schema::refine(Schema::Str, vec![Constraint::MaxLen(5120)]);
    let pool = NoLeafRelations;
    assert!(
        crate::descr::lower::lower(&bound, &pool).is_none(),
        "the bound lowered alone fits no table"
    );
    let both = Schema::refine(Schema::Str, vec![pattern(), Constraint::MaxLen(5120)]);
    let meet = Schema::meet([alone.clone(), bound]);
    let lowered = crate::descr::lower::lower(&alone, &pool).expect("the pattern lowers");
    assert_eq!(
        crate::descr::lower::lower(&both, &pool).as_ref(),
        Some(&lowered)
    );
    assert_eq!(
        crate::descr::lower::lower(&meet, &pool).as_ref(),
        Some(&lowered)
    );
}

/// A pattern on a `str` entails a length bound its words keep to and refutes one
/// a word breaks, read off its lengths: 24 characters, at and past each bound,
/// and an unbounded tail, which keeps to no `MaxLen` and breaks every one.
#[test]
fn a_patterns_lengths_entail_and_break_bounds_at_their_edges() {
    let hex = [Constraint::Regex("[a-f0-9]{24}".into())];
    let tail = [Constraint::Regex(".*-x".into())];
    let entails = |narrow: &[Constraint], wide: Constraint| {
        constraints::constraint_entailed(&wide, &Schema::Str, narrow, &NoLeafRelations)
    };
    let breaks = |narrow: &[Constraint], wide: Constraint| {
        constraints::words_keep_to(&Schema::Str, narrow, &[wide]) == Relation::Fails
    };
    for (bound, kept) in [(23, false), (24, true), (25, true)] {
        assert_eq!(
            entails(&hex, Constraint::MaxLen(bound)),
            kept,
            "MaxLen({bound})"
        );
        assert_eq!(
            breaks(&hex, Constraint::MaxLen(bound)),
            !kept,
            "MaxLen({bound})"
        );
    }
    for (bound, kept) in [(23, true), (24, true), (25, false)] {
        assert_eq!(
            entails(&hex, Constraint::MinLen(bound)),
            kept,
            "MinLen({bound})"
        );
        assert_eq!(
            breaks(&hex, Constraint::MinLen(bound)),
            !kept,
            "MinLen({bound})"
        );
    }
    assert!(!entails(&tail, Constraint::MaxLen(1_000_000)));
    assert!(breaks(&tail, Constraint::MaxLen(1_000_000)));
    assert!(entails(&tail, Constraint::MinLen(2)) && !entails(&tail, Constraint::MinLen(3)));
    // Over `bytes`, or beside a constraint that is neither, nothing is read.
    assert!(!constraints::constraint_entailed(
        &Constraint::MaxLen(30),
        &Schema::Bytes,
        &hex,
        &NoLeafRelations
    ));
    let beside = [hex[0].clone(), Constraint::Predicate(PredIx::new(0))];
    let wide = [Constraint::MaxLen(5)];
    let read = constraints::words_keep_to(&Schema::Str, &beside, &wide);
    assert_eq!(read, Relation::Unknown);
    // A pattern holding a word witnesses a refutation on it; one holding none does not.
    let refined =
        |pattern: &str| Schema::refine(Schema::Str, vec![Constraint::Regex(pattern.into())]);
    assert!(constraints::a_pattern_holds_a_word(&refined(
        "[a-f0-9]{24}"
    )));
    assert!(!constraints::a_pattern_holds_a_word(&refined("[a&&b]")));
    assert!(!constraints::a_pattern_holds_a_word(&Schema::Str));
}

// THEORY: a-long-word-passes-a-state-twice
/// A word of a length from `least` to `most` is found on the shortest word, on the
/// longest, past them where the bounds admit as many lengths as the table has states, and
/// otherwise on the states each length reaches; none is where every length is left out.
/// `(?:aaa)+` has words of three, six, nine letters, and so on, so 4,000 and 4,001 hold
/// none and 4,002 does. Those states repeat with the period of the pattern's lengths, so a
/// length no walk could count to is answered as a short one is.
#[test]
fn a_word_of_a_length_is_found_by_the_states_of_its_table() {
    let read = |pattern: &str, least, most| {
        RegularSet::pattern(pattern, Alphabet::Text)
            .expect("the pattern builds")
            .a_word_of_length(least, most, Alphabet::Text)
    };
    for (pattern, least, most, verdict) in [
        ("a{2,4}", 0, Some(1), Verdict::Empty),
        ("a{2,4}", 0, Some(2), Verdict::Inhabited),
        ("a{2,4}", 3, Some(3), Verdict::Inhabited),
        ("a{2}|a{4}", 3, Some(3), Verdict::Empty),
        ("a{2,4}", 4, None, Verdict::Inhabited),
        ("a{2,4}", 5, None, Verdict::Empty),
        ("a{2,4}", 4, Some(3), Verdict::Empty),
        ("a*", 4000, Some(3999), Verdict::Empty),
        ("a*", 1, None, Verdict::Inhabited),
        ("(?:aaa)+", 4000, Some(4004), Verdict::Inhabited),
        ("(?:aaa)+", 4000, Some(4003), Verdict::Inhabited),
        ("(?:aaa)+", 4000, Some(4001), Verdict::Empty),
        (
            "(?:aaa)+",
            usize::MAX - 2,
            Some(usize::MAX - 1),
            Verdict::Empty,
        ),
        (
            "(?:aaa)+",
            usize::MAX - 2,
            Some(usize::MAX),
            Verdict::Inhabited,
        ),
        ("b?(?:aa)*", 1 << 40, Some(1 << 40), Verdict::Inhabited),
        ("b(?:aa)*", 1 << 40, Some(1 << 40), Verdict::Empty),
        ("(?:é{7}|a{5})*c", 24, Some(24), Verdict::Empty),
        ("(?:é{7}|a{5})*c", 25, Some(25), Verdict::Inhabited),
        ("(?:aaa)+", 0, Some(usize::MAX), Verdict::Inhabited),
        ("[a&&b]", 0, None, Verdict::Empty),
        // `b` and cycles of 7, 11 and 13 letters, whose lengths repeat after 1,001, and of 17
        // and 19 beside them, after 323,323: the second is past `LENGTH_STEPS` before it
        // repeats.
        (
            "b(?:a{7})*|c(?:a{11})*|d(?:a{13})*",
            (1 << 40) + 1,
            Some((1 << 40) + 1),
            Verdict::Empty,
        ),
        (
            "b(?:a{7})*|c(?:a{11})*|d(?:a{13})*",
            1 << 40,
            Some(1 << 40),
            Verdict::Inhabited,
        ),
        (
            "b(?:a{7})*|c(?:a{11})*|d(?:a{13})*|e(?:a{17})*|f(?:a{19})*",
            (1 << 40) + 1,
            Some((1 << 40) + 1),
            Verdict::Unknown,
        ),
    ] {
        assert_eq!(
            read(pattern, least, most),
            verdict,
            "{pattern} {least} {most:?}"
        );
    }
}

// THEORY: a-long-word-passes-a-state-twice
/// A `str` narrowed by patterns and lengths is outside another where a word of it breaks a
/// constraint of the other, at lengths whose own table the sets do not build.
#[test]
fn a_word_under_lengths_breaks_a_constraint_at_any_length() {
    let breaks = |narrow: &[Constraint], wide: Constraint| {
        constraints::words_keep_to(&Schema::Str, narrow, &[wide]) == Relation::Fails
    };
    let regex = |pattern: &str| Constraint::Regex(pattern.into());
    let (least, most) = (Constraint::MinLen, Constraint::MaxLen);
    let words = [regex("[a-z]+"), most(4000)];
    assert!(breaks(&words, most(1500)) && !breaks(&words, most(4000)));
    assert!(breaks(&words, least(2)) && !breaks(&words, least(1)));
    assert!(!breaks(&words, least(0)) && !breaks(&words, most(usize::MAX)));
    assert!(breaks(&words, regex("[a-y]+")) && !breaks(&words, regex("[a-z]*")));
    // The words a pattern leaves out are all past the lengths.
    assert!(!breaks(&[regex("a+"), most(3)], regex("a{1,3}")));
    assert!(breaks(&[regex("a+"), most(4000)], regex("a{1,3}")));
    // Two patterns are one, and every bound is read.
    let both = [
        regex("[a-m]+"),
        regex("[h-z]+"),
        least(3000),
        most(4000),
        most(5000),
    ];
    assert!(breaks(&both, regex("[a-h]+")) && !breaks(&both, regex("[h-m]+")));
    assert!(breaks(&both, most(3500)) && breaks(&both, least(3500)));
    assert!(!breaks(&both, least(3000)) && !breaks(&both, most(4000)));
    // Two patterns no word matches leave none at any length.
    let word_of = |constraints: &[Constraint]| constraints::a_word_of(&Schema::Str, constraints);
    // The word one pattern writes is read where the lengths admit it, and the table where
    // they do not or a second pattern stands beside it.
    for (least_length, most_length) in [(0, 1), (1, 1), (1, 4000), (2, 4000)] {
        let within = [regex("[a-z]+"), least(least_length), most(most_length)];
        assert_eq!(word_of(&within), Verdict::Inhabited, "{within:?}");
    }
    assert_eq!(word_of(&[regex("[a-z]+"), most(0)]), Verdict::Empty);
    assert_eq!(word_of(&[regex("a"), regex("b")]), Verdict::Empty);
    let apart = [regex("a+"), regex("b+"), most(4000)];
    assert_eq!(word_of(&apart), Verdict::Empty);
    assert_eq!(word_of(&[regex("a{0,2}"), least(3)]), Verdict::Empty);
    assert_eq!(word_of(&both), Verdict::Inhabited);
    assert_eq!(word_of(&[most(4000)]), Verdict::Unknown);
    // With no pattern the lengths are the rules' to read against a length, and are every word
    // of those lengths against a pattern. Another kind is no word.
    assert!(!breaks(&[most(4000)], most(1500)));
    assert!(breaks(&[most(4000)], regex("[a-z]*")) && !breaks(&[most(0)], regex("a*")));
    // No pattern matches a lone surrogate, which is a word of each length.
    assert!(breaks(&[most(4000)], regex("(?s).*")));
    assert!(breaks(&[least(3), most(3)], regex("(?s)..")));
    let read = constraints::words_keep_to(&Schema::Bytes, &words, &[most(1500)]);
    assert_eq!(read, Relation::Unknown);
}

// THEORY: semantic-subtyping
/// A pattern listing more words than a table holds is read a word at a time: inside
/// another where each is a word of it, outside where one is not, and open where a
/// constraint of either side reads nothing of a word that would settle it.
#[test]
fn a_list_past_every_table_is_read_a_word_at_a_time() {
    let regex = |pattern: &str| Constraint::Regex(pattern.into());
    let words = |numbers: core::ops::Range<u32>| -> String {
        let each: Vec<String> = numbers
            .map(|word| format!("{:x}", u64::from(word) * 0x9e37_79b9))
            .collect();
        format!("^(?:{})$", each.join("|"))
    };
    let (some, most) = (regex(&words(100..3000)), regex(&words(0..3000)));
    let Constraint::Regex(pattern) = &some else {
        unreachable!("a pattern was written");
    };
    assert!(
        crate::descr::regular::RegularSet::pattern(pattern, crate::descr::regular::Alphabet::Text)
            .is_none()
    );
    let keeps = |narrow: &[&Constraint], wide: &[&Constraint]| {
        let own = |each: &[&Constraint]| each.iter().map(|one| (*one).clone()).collect::<Vec<_>>();
        constraints::words_keep_to(&Schema::Str, &own(narrow), &own(wide))
    };
    let hidden = Constraint::Predicate(PredIx::new(0));
    let (short, long) = (Constraint::MaxLen(12), Constraint::MinLen(9));
    assert_eq!(keeps(&[&some], &[&most]), Relation::Holds);
    assert_eq!(keeps(&[&most], &[&some]), Relation::Fails);
    assert_eq!(keeps(&[&some], &[&regex("[0-9a-f]+")]), Relation::Holds);
    assert_eq!(keeps(&[&some], &[&regex("[0-9a-e]+")]), Relation::Fails);
    assert_eq!(keeps(&[&some], &[&short]), Relation::Holds);
    assert_eq!(keeps(&[&some], &[&long]), Relation::Holds);
    assert_eq!(keeps(&[&some], &[&Constraint::MinLen(12)]), Relation::Fails);
    assert_eq!(keeps(&[&some], &[&Constraint::MaxLen(9)]), Relation::Fails);
    // A word another constraint of the subject leaves out settles nothing.
    let first = regex(&words(0..100));
    assert_eq!(keeps(&[&most, &first], &[&first]), Relation::Holds);
    assert_eq!(keeps(&[&most, &regex("[a-z]+")], &[&some]), Relation::Holds);
    // A constraint nothing here reads settles nothing beside one that refuses.
    assert_eq!(keeps(&[&some], &[&hidden]), Relation::Unknown);
    assert_eq!(keeps(&[&some], &[&hidden, &first]), Relation::Fails);
    assert_eq!(keeps(&[&most, &hidden], &[&some]), Relation::Unknown);
    assert_eq!(keeps(&[&some, &hidden], &[&most]), Relation::Holds);
    let wide = regex(r"(?:\w{3,4})+");
    assert_eq!(keeps(&[&some], &[&wide]), Relation::Unknown);
    assert_eq!(keeps(&[&wide], &[&some]), Relation::Unknown);
    // A word may be no value of a class, whichever pattern lists it.
    let class = Schema::Instance(ClassIx::new(0));
    let (either, one) = ([regex("a|b")], [regex("a")]);
    assert_eq!(
        constraints::words_keep_to(&Schema::Str, &either, &one),
        Relation::Fails
    );
    assert_eq!(
        constraints::words_keep_to(&class, &either, &one),
        Relation::Unknown
    );
}

// THEORY: a-long-word-passes-a-state-twice
/// A `str` narrowed by patterns and lengths is inside another where every word of it keeps
/// to each constraint of the other: no word breaks one, and one that is no length and no
/// pattern leaves the pair open.
#[test]
fn words_under_lengths_keep_to_a_constraint_at_any_length() {
    let keeps = |narrow: &[Constraint], wide: &[Constraint]| {
        constraints::words_keep_to(&Schema::Str, narrow, wide)
    };
    let regex = |pattern: &str| Constraint::Regex(pattern.into());
    let (least, most) = (Constraint::MinLen, Constraint::MaxLen);
    let threes = [regex("(?:aaa)+"), most(4000)];
    assert_eq!(keeps(&threes, &[most(3999), least(3)]), Relation::Holds);
    assert_eq!(keeps(&threes, &[most(3999), least(4)]), Relation::Fails);
    assert_eq!(
        keeps(&threes, &[most(usize::MAX), least(0)]),
        Relation::Holds
    );
    assert_eq!(keeps(&threes, &[regex("a{3}(?:aaa)*")]), Relation::Holds);
    assert_eq!(
        keeps(&[regex("a+"), most(3)], &[regex("a{1,3}")]),
        Relation::Holds
    );
    let hidden = Constraint::Predicate(PredIx::new(0));
    for wide in [[hidden.clone(), most(3999)], [most(3999), hidden.clone()]] {
        assert_eq!(keeps(&threes, &wide), Relation::Unknown);
    }
    assert_eq!(keeps(&threes, &[hidden, most(5)]), Relation::Fails);
    // The base is the rules' to ask of: the words are strings, and no bytes.
    let ask = |sup: &Schema| {
        Schema::refine(Schema::Str, threes.to_vec()).subtype_relation_under(
            sup,
            &NoLeafRelations,
            &[],
        )
    };
    assert_eq!(
        ask(&Schema::refine(Schema::Str, vec![most(3999)])),
        Relation::Holds
    );
    assert_ne!(
        ask(&Schema::refine(Schema::Bytes, vec![most(3999)])),
        Relation::Holds
    );
}

/// A pattern is outside another on the word it writes, with no table of the two built, which
/// the allowance here refuses. A word the other matches, and one the lengths leave out, prove
/// nothing, and the table is asked.
#[test]
fn a_written_word_tells_two_patterns_apart_with_no_table_of_the_two() {
    let regex = |pattern: &str| Constraint::Regex(pattern.into());
    let breaks = |narrow: &[Constraint], pattern: &str| {
        let ask = || {
            constraints::words_keep_to(&Schema::Str, narrow, &[regex(pattern)]) == Relation::Fails
        };
        (crate::descr::budget::under(0, ask), ask())
    };
    assert_eq!(breaks(&[regex(r"a\w*")], r"b\w*"), (true, true));
    assert_eq!(breaks(&[regex(r"\w*")], r"b?\w?"), (false, true));
    assert_eq!(
        breaks(&[regex(r"a\w*"), Constraint::MinLen(2)], r"b\w*"),
        (false, true)
    );
    assert_eq!(breaks(&[regex(r"a\w*")], r"\w*"), (false, false));
    assert_eq!(breaks(&[regex(r"a\w*")], "("), (false, false));
}

/// The word one pattern writes answers for the refinement where the lengths beside it
/// admit it, with no table asked; two patterns, a length it falls outside of and a
/// constraint of another kind are left to the table and the rules.
#[test]
fn a_word_is_written_where_one_pattern_stands_beside_lengths() {
    let regex = |pattern: &str| Constraint::Regex(pattern.into());
    let (least, most) = (Constraint::MinLen, Constraint::MaxLen);
    let written = |constraints: &[Constraint]| constraints::a_word_written(constraints).is_some();
    assert!(written(&[regex("[a-z]{3}")]));
    assert!(written(&[least(3), regex("[a-z]{3}"), most(3)]));
    assert!(!written(&[regex("[a-z]{3}"), least(4)]));
    assert!(!written(&[regex("[a-z]{3}"), most(2)]));
    assert!(!written(&[regex("a"), regex("a")]));
    assert!(!written(&[least(0), most(4000)]));
    let hidden = Constraint::Predicate(PredIx::new(0));
    assert!(!written(&[regex("a"), hidden]));
}

// THEORY: a-long-word-passes-a-state-twice
/// A `str` under a pattern and a length past the sets is related as one refinement and as
/// the meet a translation writes, and a record requiring it as its other fields part.
#[test]
fn a_pattern_beside_a_length_past_the_sets_is_related() {
    let ask = |sub: &Schema, sup: &Schema| sub.subtype_relation_under(sup, &NoLeafRelations, &[]);
    let over = |constraint: Constraint| Schema::refine(Schema::Str, vec![constraint]);
    let regex = |pattern: &str| Constraint::Regex(pattern.into());
    let bound = Constraint::MaxLen(4000);
    let one = Schema::refine(Schema::Str, vec![regex("[a-z]+"), bound.clone()]);
    let meet =
        Schema::Intersection([Schema::Str, over(bound.clone()), over(regex("[a-z]+"))].into());
    let apart = Schema::refine(Schema::Str, vec![regex("a+"), regex("b+"), bound.clone()]);
    assert_eq!(ask(&apart, &Schema::Nothing), Relation::Holds);
    for word in [&one, &meet] {
        assert_eq!(ask(word, &Schema::Nothing), Relation::Fails);
        assert_eq!(ask(word, &over(Constraint::MaxLen(1500))), Relation::Fails);
        assert_eq!(ask(word, &over(Constraint::MaxLen(3999))), Relation::Fails);
        assert_eq!(ask(word, &over(regex("[a-y]+"))), Relation::Fails);
        assert_eq!(ask(word, &over(bound.clone())), Relation::Holds);
        let record = |beside: Schema| {
            let fields = vec![field("a", word.clone(), true), field("b", beside, true)];
            Schema::keyed_map(fields, Vec::new())
        };
        let wider = record(Schema::union([Schema::Int, Schema::Str]));
        assert_eq!(ask(&wider, &record(Schema::Str)), Relation::Fails);
        assert_eq!(ask(&record(Schema::Str), &wider), Relation::Holds);
    }
}

// THEORY: a-refinement-narrows-its-base
/// A meet of refinements of one base, the base itself among them or not, is the one
/// refinement of their constraints, and a meet of two bases or of another shape is none.
#[test]
fn a_meet_of_refinements_of_one_base_is_one_refinement() {
    let read = super::emptiness::one_refinement_of;
    let (some, few) = (Constraint::MinLen(1), Constraint::MaxLen(3));
    let over =
        |base: Schema, constraint: &Constraint| Schema::refine(base, vec![constraint.clone()]);
    let both = Schema::refine(Schema::Str, vec![some.clone(), few.clone()]);
    let (first, second) = (over(Schema::Str, &some), over(Schema::Str, &few));
    assert_eq!(read(&[first.clone(), second.clone()]), Some(both.clone()));
    assert_eq!(read(&[Schema::Str, first.clone(), second]), Some(both));
    assert_eq!(read(&[first.clone(), Schema::Str]), Some(first.clone()));
    assert_eq!(read(&[first.clone(), over(Schema::Bytes, &few)]), None);
    assert_eq!(read(&[first, Schema::Bytes]), None);
    assert_eq!(read(&[Schema::Str, Schema::Str]), None);
}

/// Past the counted automaton's states a length bound lowered alone fits no table,
/// and the relation reads the pattern's lengths instead: a pattern of 24 characters
/// is below every `MaxLen` from 24 and outside a `MinLen` past them, and an unbounded
/// one outside every `MaxLen`.
#[test]
fn a_pattern_against_a_bound_past_the_counted_states_is_decided() {
    let refined = |constraint: Constraint| Schema::refine(Schema::Str, vec![constraint]);
    let hex = refined(Constraint::Regex("[a-f0-9]{24}".into()));
    let tail = refined(Constraint::Regex(".*-x".into()));
    let ask = |sub: &Schema, sup: &Schema| sub.subtype_relation_under(sup, &NoLeafRelations, &[]);
    for bound in [581, 5120, 100_000] {
        let at_most = refined(Constraint::MaxLen(bound));
        assert_eq!(ask(&hex, &at_most), Relation::Holds, "MaxLen({bound})");
        assert_eq!(ask(&tail, &at_most), Relation::Fails, "MaxLen({bound})");
        assert_eq!(
            ask(&hex, &refined(Constraint::MinLen(bound))),
            Relation::Fails,
            "MinLen({bound})"
        );
    }
}

/// A union's branch is one clause of the normal form where it holds no union and
/// no meet: an atom, or a meet of atoms spliced into its clause. A branch that is
/// a union, or a meet holding a union or a meet, is not, the tower the width
/// bounds, and a product of widths past the bound is refused.
// THEORY: a-meet-is-distributed-four-clauses-wide
#[test]
fn a_meet_of_atoms_is_one_clause_and_a_meet_of_unions_is_not() {
    use super::emptiness::normal_form_within;
    let union_of = |branches: Vec<Schema>| Schema::Union(branches.into());
    let meet_of = |members: Vec<Schema>| Schema::Intersection(members.into());
    let atoms = meet_of(vec![Schema::Int, Schema::Str]);
    let pair = || union_of(vec![atoms.clone(), Schema::Bool]);
    assert!(normal_form_within(&[pair(), pair()], 4));
    assert!(!normal_form_within(&[pair(), pair(), pair()], 4));
    let holding_a_union = meet_of(vec![Schema::Int, union_of(vec![Schema::Str, Schema::Bool])]);
    assert!(!normal_form_within(
        &[union_of(vec![holding_a_union, Schema::Bool])],
        4
    ));
    let holding_a_meet = meet_of(vec![Schema::Int, atoms.clone()]);
    assert!(!normal_form_within(
        &[union_of(vec![holding_a_meet, Schema::Bool])],
        4
    ));
    let nested = union_of(vec![union_of(vec![Schema::Int, Schema::Str]), Schema::Bool]);
    assert!(!normal_form_within(&[nested], 4));
}

/// Records over objects as a translation from JSON Schema writes them: each holding
/// `rest` at any other key and guarded to its kind with `| ~dict`, over two disjoint
/// values,
/// the condition `I` of an `if`, its branches `T` and `E`, and the record `Z` requiring
/// both keys.
fn guarded_records(rest: &Schema) -> [Schema; 6] {
    let every_dict = Schema::mapping(MapClause {
        key: Schema::ANYTHING,
        value: Schema::ANYTHING,
    })
    .complement();
    let guarded = |fields: Vec<Field>| {
        Schema::union([
            Schema::keyed_map(
                fields,
                vec![MapClause {
                    key: Schema::Str,
                    value: rest.clone(),
                }],
            ),
            every_dict.clone(),
        ])
    };
    let (x, y) = (Schema::Int, Schema::Str);
    [
        guarded(vec![
            field("a", x.clone(), false),
            field("b", x.clone(), false),
        ]),
        guarded(vec![
            field("a", y.clone(), false),
            field("b", y.clone(), false),
        ]),
        guarded(vec![field("a", x.clone(), false)]),
        guarded(vec![field("b", x, false)]),
        guarded(vec![field("b", y, false)]),
        guarded(vec![
            field("a", rest.clone(), true),
            field("b", rest.clone(), true),
        ]),
    ]
}

/// Two records of `a` and `b`, one whose sides differ and one whose sides match,
/// each a record of two `int | str` fields met with a union of guarded records met
/// with their kind, `({a?, b?} | ~dict) & dict`, the shape a translation of an
/// `anyOf` of records beside `properties` writes: a meet holding a union whose
/// every branch is a meet holding a union.
fn sides(pairs: &[(Schema, Schema)]) -> Schema {
    let every_dict = Schema::mapping(MapClause {
        key: Schema::ANYTHING,
        value: Schema::ANYTHING,
    });
    let side = Schema::union([Schema::Int, Schema::Str]);
    let branches = pairs.iter().map(|(a, b)| {
        Schema::meet([
            Schema::union([
                closed(vec![
                    field("a", a.clone(), false),
                    field("b", b.clone(), false),
                ]),
                every_dict.clone().complement(),
            ]),
            every_dict.clone(),
        ])
    });
    Schema::meet([
        closed(vec![field("a", side.clone(), true), field("b", side, true)]),
        Schema::union(branches),
    ])
}

/// The meet of the records whose sides differ with those whose sides match, the
/// pair a translation of two `anyOf`s writes.
fn sides_that_differ_and_match() -> Schema {
    let differ = sides(&[(Schema::Int, Schema::Str), (Schema::Str, Schema::Int)]);
    let matching = sides(&[(Schema::Int, Schema::Int)]);
    Schema::meet([differ, matching])
}

/// A meet holding a union whose branches are meets holding a union is read empty
/// by its clauses, a meet distributing over a union [FCB08, Def. 4.1], in the
/// further asking `is_empty`, the relation below `nothing` and the universe below
/// the meet's complement each ask, so the three answer alike. Its clauses are past
/// the four the first askings distribute, so each of the three declined it.
// THEORY: a-meet-is-distributed-four-clauses-wide
#[test]
fn a_meet_whose_union_s_branches_hold_a_union_is_read_empty_by_its_clauses() {
    let meet = sides_that_differ_and_match();
    assert!(matches!(&meet, Schema::Intersection(members)
        if members.iter().any(|member| matches!(member, Schema::Union(branches)
            if branches.iter().all(|branch| matches!(branch, Schema::Intersection(_)))))));
    assert!(meet.is_empty_with(&NoLeafRelations, &[]));
    assert!(!DISTRIBUTING.with(Cell::get));
    assert_eq!(
        meet.subtype_relation_under(&Schema::Nothing, &NoLeafRelations, &[]),
        Relation::Holds
    );
    assert_eq!(
        Schema::ANYTHING.subtype_relation_under(&meet.clone().complement(), &NoLeafRelations, &[]),
        Relation::Holds
    );
    assert!(!DISTRIBUTING.with(Cell::get));
}

/// The values of a definition and the dicts the two tests below meet: `J`, the integers, the
/// texts and the lists and dicts of them, then `{"t?": int, str: anything}` and
/// `{"t?": anything, str: J}`, whose meet is below `J`.
fn values_and_two_records() -> (Vec<Schema>, Schema, Schema) {
    let values = Schema::Ref(DefIx::new(0));
    let clause = MapClause {
        key: Schema::Str,
        value: values.clone(),
    };
    let body = Schema::union([
        Schema::Int,
        Schema::Str,
        Schema::list(SeqShape::homogeneous(values)),
        Schema::mapping(clause.clone()),
    ]);
    let any_tag = vec![field("t", Schema::ANYTHING, false)];
    let of_values = Schema::keyed_map(any_tag, vec![clause]);
    (
        vec![body],
        open(vec![field("t", Schema::Int, false)]),
        of_values,
    )
}

/// A meet holding a union only once its complements are pushed to their atoms is asked
/// further as one that spells the union: `R ∧ ¬(¬(int ∪ S) ∪ J)` is
/// `R ∧ (int ∪ S) ∧ ¬J` [FCB08, Lem. 6.2], empty where `R ∧ S` is below `J`, and so is the
/// complement of a union that is the same set. With `list[J]` for `J` it holds a dict.
#[test]
fn a_union_a_complement_hides_is_asked_further() {
    let (defs, tagged, of_values) = values_and_two_records();
    let values = Schema::Ref(DefIx::new(0));
    let not = |schema: &Schema| Schema::Complement(Arc::new(schema.clone()));
    let either = Schema::union([Schema::Int, of_values]);
    let beside = |outside: &Schema| {
        let hidden = not(&Schema::union([not(&either), outside.clone()]));
        [
            Schema::Intersection(vec![tagged.clone(), hidden].into()),
            not(&Schema::union([
                not(&tagged),
                not(&either),
                outside.clone(),
            ])),
        ]
    };
    for spelled in beside(&values) {
        assert!(!a_meet_holding_a_union(&spelled), "{spelled:?}");
        assert_eq!(
            spelled.emptiness_asked_further(&NoLeafRelations, &defs),
            Verdict::Empty,
            "{spelled:?}"
        );
        assert!(
            spelled.is_empty_with(&NoLeafRelations, &defs),
            "{spelled:?}"
        );
    }
    for spelled in beside(&Schema::list(SeqShape::homogeneous(values))) {
        assert!(
            !spelled.is_empty_with(&NoLeafRelations, &defs),
            "{spelled:?}"
        );
    }
}

/// A value a further asking finds in a set refutes it below `nothing`, as it refutes it
/// below any set apart from it: a record of a class and an integer, under two rules
/// admitting what is not the empty dict and a third asking the integer to be a `bool` there,
/// holds a dict of an instance and `False`, and every asking before that one leaves it open.
#[test]
fn a_value_a_further_asking_finds_refutes_its_set_below_nothing() {
    let record = |fields: Vec<(&str, Schema)>, openness| {
        let fields = fields
            .into_iter()
            .map(|(name, read)| field(name, read, true));
        Schema::record(fields.collect(), openness)
    };
    let closed = |name| record(vec![(name, Schema::Int)], Openness::Closed);
    let empty = record(vec![], Openness::Closed);
    let not_empty = empty.clone().complement();
    let class = Schema::Instance(ClassIx::new(0));
    let set = Schema::meet([
        record(vec![("at", class), ("gone", Schema::Int)], Openness::Closed),
        Schema::union([not_empty.clone(), closed("yellow")]),
        Schema::union([not_empty.clone(), closed("green")]),
        Schema::union([
            Schema::meet([empty, closed("tasks")]),
            Schema::meet([
                not_empty,
                record(vec![("gone", Schema::Bool)], Openness::Open),
            ]),
        ]),
    ]);
    assert!(!set.is_empty_with(&Pure, &[]));
    for apart in [Schema::Str, Schema::Nothing] {
        let below = set.subtype_relation_under(&apart, &Pure, &[]);
        assert_eq!(below, Relation::Fails, "{apart:?}");
    }
    let past_the_rules = set.relation_past_the_rules(&Schema::Nothing, &Pure, &[]);
    assert_eq!(past_the_rules, Relation::Fails);
}

/// A pair the rules leave open is refuted past them where a reading there finds a value:
/// `set[int | str]` holds one outside `set[int] | set[str]`.
#[test]
fn a_pair_the_rules_leave_open_is_refuted_past_them_by_a_value() {
    let either = Schema::union([Schema::Int, Schema::Str]);
    let apart = Schema::union([Schema::set(Schema::Int), Schema::set(Schema::Str)]);
    let mixed = Schema::set(either);
    let budget = Budget::new(DECISION_BUDGET);
    let by_the_rules = mixed.is_subtype_rec(&apart, &mut Cx::new(&NoLeafRelations, &[], &budget));
    assert_eq!(by_the_rules, Relation::Unknown);
    let past_them = mixed.relation_past_the_rules(&apart, &NoLeafRelations, &[]);
    assert_eq!(past_them, Relation::Fails);
}

/// The asking by leaves is given a meet for two sets of one container it leaves out where
/// each can move across it, which the complement of what runs a callback cannot, being no
/// set's: `list[object]` less the lists of integers and those of texts, and not less those
/// of the integers a predicate takes. A predicate among the other members changes nothing.
#[test]
fn a_meet_is_asked_by_its_leaves_for_two_complements_that_move() {
    let ruled =
        |schema: Schema| Schema::refine(schema, vec![Constraint::Predicate(PredIx::new(0))]);
    let lists_of = |item: Schema| Schema::list(SeqShape::homogeneous(item));
    let less = |held: Schema, left_out: [Schema; 2]| {
        let meet = Schema::meet([held].into_iter().chain(left_out.map(Schema::complement)));
        meet.leaves_out_two_of_one_container(&NoLeafRelations, &[])
    };
    let [ints, texts] = [Schema::Int, Schema::Str].map(lists_of);
    let any_list = || lists_of(Schema::ANYTHING);
    assert!(less(any_list(), [ints.clone(), texts.clone()]));
    assert!(less(ruled(any_list()), [ints.clone(), texts.clone()]));
    assert!(!less(any_list(), [lists_of(ruled(Schema::Int)), texts]));
    assert!(!less(any_list(), [ints, Schema::Str]));
}

/// A meet is read by the branches of [`UNIONS_BRANCHED`] of its unions, one inside a clause
/// of the other: `(int ∪ list[int]) ∧ (dict ∪ ¬J) ∧ list[int]` is empty by two, of `list[int]`
/// below `J`. A set that is empty by a third is left open, and one is read by none with no
/// step left.
#[test]
fn a_meet_is_read_by_the_branches_of_two_of_its_unions() {
    let (defs, tagged, _) = values_and_two_records();
    let ints = Schema::list(SeqShape::homogeneous(Schema::Int));
    let values = Schema::Ref(DefIx::new(0));
    let past_values = Schema::Union(vec![tagged, values.complement()].into());
    let or_ints = |other: Schema| Schema::Union(vec![other, ints.clone()].into());
    let two =
        Schema::Intersection(vec![or_ints(Schema::Int), past_values.clone(), ints.clone()].into());
    let by = |set: &Schema, unions: usize, steps: u32| {
        set.empty_a_branch_at_a_time(unions, &NoLeafRelations, &defs, &Budget::new(steps))
    };
    let three =
        Schema::Intersection(vec![or_ints(Schema::Int), or_ints(Schema::Str), past_values].into());
    assert_eq!(UNIONS_BRANCHED, 2);
    assert_eq!(
        [1, 2].map(|unions| by(&two, unions, FURTHER_ASKING)),
        [false, true]
    );
    assert_eq!(
        [2, 3].map(|unions| by(&three, unions, FURTHER_ASKING)),
        [false, true]
    );
    assert!(!by(&two, 2, 0));
    assert!(two.is_empty_with(&NoLeafRelations, &defs));
}

/// A union is empty where each member is, and the further asking reads it a member at a
/// time: two such meets are read empty by it, and by `is_empty`, below `nothing` and as the
/// complement the universe is asked below. One member holding a value holds the union open.
#[test]
fn a_union_of_such_meets_is_asked_further_a_member_at_a_time() {
    let union = Schema::union([
        sides_that_differ_and_match(),
        Schema::meet([
            sides(&[(Schema::Str, Schema::Str)]),
            sides(&[(Schema::Int, Schema::Int), (Schema::Int, Schema::Str)]),
        ]),
    ]);
    assert!(matches!(&union, Schema::Union(_)));
    let further = |schema: &Schema| schema.emptiness_asked_further(&NoLeafRelations, &[]);
    assert_eq!(further(&union), Verdict::Empty);
    let beside = Schema::Union(vec![union.clone(), Schema::Int].into());
    assert_ne!(further(&beside), Verdict::Empty);
    assert!(union.is_empty_with(&NoLeafRelations, &[]));
    let outside = union.clone().complement();
    for (sub, sup) in [(&union, &Schema::Nothing), (&Schema::ANYTHING, &outside)] {
        let relation = sub.subtype_relation_under(sup, &NoLeafRelations, &[]);
        assert_eq!(relation, Relation::Holds, "{sub:?} below {sup:?}");
    }
}

/// A mapping's clauses beside the fields of a record.
fn beside(fields: Vec<Field>, mapping: Schema) -> Schema {
    match mapping {
        Schema::KeyedMap { defaults, .. } => Schema::keyed_map(fields, defaults.to_vec()),
        other => other,
    }
}

/// The containers every value of which holds a value of `part`, each named by the form it
/// is written in.
fn containers_of(part: &Schema) -> Vec<(&'static str, Schema)> {
    let words = || clauses(vec![(Schema::Str, part.clone())]);
    let at_least = |base: Schema, least| Schema::refine(base, vec![Constraint::MinLen(least)]);
    let list = |prefix: &[Schema]| {
        Schema::list(SeqShape {
            prefix: prefix.into(),
            tail: Some(part.clone().into()),
        })
    };
    let tuple = |parts: [Schema; 2]| Schema::tuple(SeqShape::fixed(parts));
    let attributes = |name: &str| {
        Schema::attr_record(vec![Attribute {
            name: name.into(),
            schema: part.clone(),
        }])
    };
    vec![
        ("a last position", tuple([Schema::Int, part.clone()])),
        ("a first position", tuple([part.clone(), Schema::Int])),
        ("a list of one", at_least(list(&[]), 1)),
        (
            "a list past its prefix",
            at_least(list(&[Schema::Int, Schema::Int]), 3),
        ),
        ("a set of one", at_least(Schema::set(part.clone()), 1)),
        (
            "a required field",
            closed(vec![field("a", part.clone(), true)]),
        ),
        ("a mapping of one", at_least(words(), 1)),
        (
            "a mapping keyed by it",
            at_least(clauses(vec![(part.clone(), Schema::Int)]), 1),
        ),
        (
            "a record past its required field",
            at_least(
                beside(
                    vec![
                        field("a", Schema::Int, true),
                        field("b", part.clone(), false),
                    ],
                    words(),
                ),
                2,
            ),
        ),
        ("an attribute", attributes("a")),
        (
            "a position of a position",
            tuple([Schema::Int, tuple([Schema::Int, part.clone()])]),
        ),
        (
            "a field of a position",
            tuple([Schema::Int, closed(vec![field("a", part.clone(), true)])]),
        ),
    ]
}

/// The containers holding a value whatever `part` holds, beside the forms of
/// [`containers_of`]: the part may be left out of each.
fn containers_that_may_leave_out(part: &Schema) -> Vec<(&'static str, Schema)> {
    let at_least = |base: Schema, least| Schema::refine(base, vec![Constraint::MinLen(least)]);
    let list = |prefix: &[Schema]| {
        Schema::list(SeqShape {
            prefix: prefix.into(),
            tail: Some(part.clone().into()),
        })
    };
    let one_field = beside(
        vec![field("a", Schema::Int, true)],
        clauses(vec![(Schema::Str, part.clone())]),
    );
    let two_clauses = clauses(vec![
        (Schema::Str, part.clone()),
        (Schema::Int, Schema::Int),
    ]);
    let optional = beside(
        vec![
            field("a", Schema::Int, true),
            field("b", Schema::Int, false),
        ],
        clauses(vec![(Schema::Str, part.clone())]),
    );
    vec![
        ("a list", list(&[])),
        ("a list of its prefix", at_least(list(&[Schema::Int]), 1)),
        (
            "an optional field",
            closed(vec![field("a", part.clone(), false)]),
        ),
        ("a record of its required field", at_least(one_field, 1)),
        ("a mapping of another clause", at_least(two_clauses, 1)),
        ("a record of an optional field", at_least(optional, 2)),
        (
            "a branch",
            Schema::union([Schema::Int, Schema::tuple(SeqShape::fixed([part.clone()]))]),
        ),
    ]
}

/// `R ∪ ¬J` and `(int ∪ list[int]) ∧ list[int]` over the definition of `J`: each holds a
/// value, and their meet is empty by the branches of its two unions and by no asking before
/// the last (`a_meet_is_read_by_the_branches_of_two_of_its_unions`).
fn two_sets_their_branches_alone_part() -> (Vec<Schema>, Schema, Schema) {
    let (defs, tagged, _) = values_and_two_records();
    let ints = Schema::list(SeqShape::homogeneous(Schema::Int));
    let past_values = Schema::union([tagged, Schema::Ref(DefIx::new(0)).complement()]);
    let either = Schema::union([Schema::Int, ints.clone()]);
    (defs, past_values, Schema::meet([either, ints]))
}

// THEORY: a-sequence-splits-across-a-union, records-maps-and-structs
/// A container is empty where a part each of its values holds is [FCB08, Lem. 6.5]
/// [Cas23, (11)], the part asked as `is_empty` asks a set alone, its last asking among
/// them. `is_empty`, the relation below `nothing` and the one below a set of another kind
/// read it, of the part written whole, of its members written in two containers that meet,
/// with a third set beside them, in a union of such meets and in a meet of unions of them.
#[test]
fn a_container_is_empty_where_a_part_asked_alone_is() {
    let (defs, one_part, other_part) = two_sets_their_branches_alone_part();
    let part = Schema::meet([one_part.clone(), other_part.clone()]);
    let budget = Budget::new(DECISION_BUDGET);
    let first = part.emptiness_as_spelled(&mut Cx::new(&NoLeafRelations, &defs, &budget));
    assert_eq!(first, Verdict::Unknown, "the first asking leaves it open");
    assert!(part.is_empty_with(&NoLeafRelations, &defs));
    for side in [&one_part, &other_part] {
        assert!(!side.is_empty_with(&NoLeafRelations, &defs), "{side:?}");
    }
    let empty = |form: &str, schema: &Schema| {
        assert!(
            schema.is_empty_with(&NoLeafRelations, &defs),
            "{form}: {schema:?}"
        );
        for other in [&Schema::Nothing, &Schema::Str] {
            assert_eq!(
                schema.subtype_relation_under(other, &NoLeafRelations, &defs),
                Relation::Holds,
                "{form} below {other:?}"
            );
        }
    };
    let both = containers_of(&one_part)
        .into_iter()
        .zip(containers_of(&other_part));
    let mut each = Vec::new();
    for ((form, whole), ((_, one), (_, other))) in containers_of(&part).into_iter().zip(both) {
        empty(form, &whole);
        let meet = Schema::meet([one.clone(), other.clone()]);
        empty(form, &meet);
        let kept = Schema::tuple(SeqShape::fixed([Schema::Str, Schema::Str])).complement();
        empty(form, &Schema::meet([meet.clone(), kept.clone()]));
        empty(form, &Schema::meet([whole, kept]));
        // A value of any kind may carry an attribute, `bytes` among them.
        if form != "an attribute" {
            let either = [(one, Schema::Bytes), (other, Schema::Bool)];
            let either = either.map(|(form, beside)| Schema::union([form, beside]));
            empty(form, &Schema::meet(either));
        }
        each.push(meet);
    }
    empty("a union of them", &Schema::union(each));
}

// THEORY: semantic-subtyping
/// A union with a branch empty by a part is below a set each other branch is below, by the
/// rules or by the sets alone, as `[a-m]` is below `[a-f]` and `[g-m]` between them, and
/// not below one a branch holds a value outside of, nor read below one a branch stays open
/// against.
#[test]
fn a_branch_empty_by_a_part_is_left_out_of_a_subject() {
    let (defs, one_part, other_part) = two_sets_their_branches_alone_part();
    let part = Schema::meet([one_part, other_part]);
    let words =
        |pattern: &str| Schema::refine(Schema::Str, vec![Constraint::Regex(pattern.to_owned())]);
    let halves = Schema::union([words("[a-f]"), words("[g-m]")]);
    for (form, empty) in containers_of(&part) {
        for (beside, below) in [("[b-e]", true), ("[a-m]", true), ("[a-n]", false)] {
            let either = Schema::Union(vec![empty.clone(), words(beside)].into());
            let relation = either.subtype_relation_under(&halves, &NoLeafRelations, &defs);
            assert_eq!(relation == Relation::Holds, below, "{form} or {beside}");
        }
        let open = Schema::Union(vec![empty, Schema::Instance(ClassIx::new(0))].into());
        let relation = open.subtype_relation_under(&Schema::Str, &NoLeafRelations, &defs);
        assert_eq!(relation, Relation::Unknown, "{form} or a class");
    }
}

/// A container whose values may leave the empty part out holds one, and the reading by
/// parts, asked of it beside no other reading, finds no part empty: an item past those a
/// length asks for, an optional field, a clause another stands beside, a branch. Two
/// attributes of two names are two parts, whatever their types would share.
#[test]
fn a_container_that_may_leave_out_a_part_is_not_empty_by_it() {
    let (defs, one_part, other_part) = two_sets_their_branches_alone_part();
    let part = Schema::meet([one_part.clone(), other_part.clone()]);
    let of = |schema: &Schema| {
        let budget = Budget::new(FURTHER_ASKING);
        schema.a_part_is_empty_alone(&NoLeafRelations, &defs, &budget)
    };
    for (form, holds) in containers_that_may_leave_out(&part) {
        assert!(!of(&holds), "{form}");
        assert!(!holds.is_empty_with(&NoLeafRelations, &defs), "{form}");
        let relation = holds.subtype_relation_under(&Schema::Nothing, &NoLeafRelations, &defs);
        assert_ne!(relation, Relation::Holds, "{form}");
    }
    let named = |names: [&str; 2], schemas: [&Schema; 2]| {
        let fields = names.into_iter().zip(schemas);
        Schema::AttrRecord {
            fields: fields
                .map(|(name, schema)| attribute(name, schema.clone()))
                .collect::<Vec<_>>()
                .into(),
        }
    };
    let whole = &Schema::ANYTHING;
    let first = named(["a", "b"], [whole, &one_part]);
    let apart = named(["b", "c"], [whole, &other_part]);
    assert!(!of(&Schema::meet([first.clone(), apart])), "two attributes");
    let shared = named(["a", "b"], [whole, &other_part]);
    assert!(of(&Schema::meet([first, shared])), "one attribute of two");
    let of_length = |length: usize| Schema::tuple(SeqShape::fixed(vec![Schema::Int; length]));
    let of_two = Schema::Intersection(vec![of_length(1), of_length(2)].into());
    assert!(of(&of_two), "tuples of two lengths");
}

proptest! {
    // THEORY: a-sequence-splits-across-a-union, records-maps-and-structs
    /// Over drawn sets, a meet of two containers is read empty wherever the meet of the
    /// part each of their values holds is, the part drawn as a set less another met with
    /// that other, which is empty, or as two drawn sets, which mostly is not. And none is
    /// read empty whose part is refuted below `nothing`, nor one that may leave the part out.
    #[test]
    fn a_meet_of_containers_is_empty_where_its_parts_meet_is(
        rest in schema(), taken in schema(), other in schema(), split in any::<bool>(),
    ) {
        let (one, other) = if split {
            let less = Schema::meet([rest, taken.clone().complement()]);
            (less, Schema::meet([taken, other]))
        } else {
            (rest, other)
        };
        let part = Schema::meet([one.clone(), other.clone()]);
        let alone = part.is_empty_with(&NoLeafRelations, &[]);
        let refuted = part.subtype_relation_under(&Schema::Nothing, &NoLeafRelations, &[])
            == Relation::Fails;
        for ((form, one), (_, other)) in containers_of(&one).into_iter().zip(containers_of(&other)) {
            let read = Schema::meet([one, other]).is_empty_with(&NoLeafRelations, &[]);
            prop_assert!(read || !alone, "{form} of {part:?} is left open");
            prop_assert!(!(read && refuted), "{form} of {part:?} holds a value");
        }
        for (form, holds) in containers_that_may_leave_out(&part) {
            prop_assert!(!holds.is_empty_with(&NoLeafRelations, &[]), "{form} of {part:?}");
        }
    }
}

/// The parts of one container are asked under one budget, whose steps each part left open
/// spends before the part that is empty is asked, and none is asked with no step left.
#[test]
fn the_parts_of_a_container_share_the_steps_of_one_asking() {
    let part = sides_that_differ_and_match();
    let left_open = Schema::refine(Schema::Int, vec![Constraint::Predicate(PredIx::new(0))]);
    let asked = |before: usize, steps: u32| {
        let budget = Budget::new(steps);
        let parts = std::iter::repeat_n(left_open.clone(), before).chain([part.clone()]);
        let tuple = Schema::tuple(SeqShape::fixed(parts.collect::<Vec<_>>()));
        let empty = tuple.a_part_is_empty_alone(&NoLeafRelations, &[], &budget);
        (empty, steps - budget.left())
    };
    let (alone, beside) = (asked(0, FURTHER_ASKING), asked(40, FURTHER_ASKING));
    assert!(alone.0 && beside.0);
    assert!(beside.1 >= alone.1 + 40, "{beside:?} beside {alone:?}");
    assert!(!asked(40, 20).0, "the parts before it spent every step");
    assert_eq!(asked(0, 0), (false, 0));
}

// THEORY: lattice-theory
/// A set met with a complement of complements is the union of its meets with what they
/// complement, the complement of a meet of unions the union of their complements', and
/// that of a conditional the conditional of the complements, for a recursive set and a
/// class, which the set representation holds no part of: the relation proves each both
/// ways, and `is_empty` reads each difference empty.
#[test]
fn complements_of_meets_and_of_complements_are_their_unions() {
    let record = |name: &str, schema: Schema| {
        Schema::record(vec![field(name, schema, true)], Openness::Closed)
    };
    let defs = [Schema::union([
        Schema::NoneType,
        record("next", Schema::Ref(DefIx::new(0))),
    ])];
    let (one, two, three) = (
        record("k", Schema::Int),
        Schema::Ref(DefIx::new(0)),
        Schema::Instance(ClassIx::new(0)),
    );
    let not = |schema: &Schema| schema.clone().complement();
    let neither = Schema::meet([not(&two), not(&three)]);
    let apart = Schema::meet([
        Schema::union([Schema::NoneType, not(&one)]),
        Schema::union([not(&two), one.clone()]),
    ]);
    let (some, outside) = (not(&Schema::NoneType), not(&one));
    let when = |x: &Schema, y: &Schema, z: &Schema| {
        let (held, missed) = ([x.clone(), y.clone()], [not(x), z.clone()]);
        Schema::union([Schema::meet(held), Schema::meet(missed)])
    };
    let numbers = Schema::list(SeqShape::homogeneous(Schema::Int));
    let pairs = [
        (
            when(&numbers, &three, &two).complement(),
            when(&numbers, &not(&three), &not(&two)),
        ),
        (
            when(&Schema::NoneType, &numbers, &two).complement(),
            when(&Schema::NoneType, &not(&numbers), &not(&two)),
        ),
        (
            Schema::meet([one.clone(), neither.complement()]),
            Schema::union([
                Schema::meet([one.clone(), two.clone()]),
                Schema::meet([one.clone(), three]),
            ]),
        ),
        (
            apart.complement(),
            Schema::union([Schema::meet([some, one]), Schema::meet([two, outside])]),
        ),
    ];
    for (sub, sup) in pairs.iter().flat_map(|(a, b)| [(a, b), (b, a)]) {
        let relation = sub.subtype_relation_under(sup, &ReadApartPlainClasses, &defs);
        assert_eq!(relation, Relation::Holds, "{sub:?} below {sup:?}");
        let difference = Schema::meet([sub.clone(), sup.clone().complement()]);
        assert!(
            difference.is_empty_with(&ReadApartPlainClasses, &defs),
            "{difference:?}"
        );
    }
}

/// A meet the emptiness reads empty by its clauses is below `nothing` too: the
/// relation's further asking below `nothing` is the emptiness's, so the two
/// procedures answer alike. The meet's only common value of its two unions,
/// the empty bytes, lies in the union its complement excludes.
#[test]
fn a_meet_read_empty_by_its_clauses_is_below_nothing() {
    let _allowance = crate::descr::budget::law();
    let meet = Schema::meet(vec![
        Schema::complement(Schema::union(vec![
            Schema::Int,
            Schema::refine(Schema::Bytes, vec![Constraint::MaxLen(2)]),
        ])),
        Schema::union(vec![
            Schema::Int,
            Schema::Float,
            Schema::refine(Schema::Int, vec![Constraint::MultipleOf(OperandIx::new(0))]),
            Schema::refine(Schema::Bytes, vec![Constraint::MaxLen(0)]),
        ]),
        Schema::union(vec![Schema::Str, Schema::Bytes]),
    ]);
    assert!(meet.is_empty_with(&NoLeafRelations, &[]));
    let below = meet.subtype_relation_under(&Schema::Nothing, &NoLeafRelations, &[]);
    assert_eq!(below, Relation::Holds, "{meet:?} below nothing");
}

/// A further asking opened inside another leaves the outer one open when it
/// closes, and the outer one closes to none: an emptiness asked inside a further
/// asking asks one of its own.
#[test]
fn a_further_asking_inside_another_leaves_it_open() {
    assert!(!DISTRIBUTING.with(Cell::get));
    {
        let _outer = Distributing::open();
        {
            let _inner = Distributing::open();
            assert!(DISTRIBUTING.with(Cell::get));
        }
        assert!(DISTRIBUTING.with(Cell::get));
    }
    assert!(!DISTRIBUTING.with(Cell::get));
}

/// A meet subject holding a union is below a supertype where each clause of its
/// distribution is, the rule [BBC+26, (anyOf-l)] states: `Z & (X | Y)` is below `if
/// a = x then b = x else b = y`, which no reading of the meet as written decides, and
/// below the meet of that with `Z`, for records holding any value or the JSON values
/// at their other keys. The further asking that distributes it is closed once it
/// returns.
// THEORY: a-meet-is-distributed-four-clauses-wide
#[test]
fn a_meet_holding_a_union_is_asked_as_its_clauses() {
    let json = Schema::Ref(DefIx::new(0));
    let defs = [Schema::union([
        Schema::NoneType,
        Schema::Bool,
        Schema::Int,
        Schema::Float,
        Schema::Str,
        Schema::list(SeqShape::homogeneous(json.clone())),
        Schema::mapping(MapClause {
            key: Schema::Str,
            value: json.clone(),
        }),
    ])];
    for rest in [Schema::ANYTHING, json] {
        let [both_x, both_y, cond, then, otherwise, both] = guarded_records(&rest);
        let ite = Schema::union([
            Schema::meet([cond.clone(), then]),
            Schema::meet([cond.complement(), otherwise]),
        ]);
        let subject = Schema::meet([both.clone(), Schema::union([both_x, both_y])]);
        let ask = |sup: &Schema| subject.subtype_relation_under(sup, &NoLeafRelations, &defs);
        assert_eq!(ask(&ite), Relation::Holds, "{rest:?}");
        assert!(!DISTRIBUTING.with(Cell::get));
        assert_eq!(ask(&Schema::meet([ite, both])), Relation::Holds, "{rest:?}");
        assert!(!DISTRIBUTING.with(Cell::get));
    }
}

/// The boundary page's meet of unions: for `a = μt. None | list[t]`, `(a | str) & (a |
/// bytes)` is `a | (str & bytes)` by distributivity, which is `a`, and each clause is
/// below `a`, the one beside `a` by its member and the other empty.
// THEORY: a-meet-is-distributed-four-clauses-wide
#[test]
fn a_meet_of_unions_is_below_what_each_clause_is_below() {
    let defs = [Schema::union([
        Schema::NoneType,
        Schema::list(SeqShape::homogeneous(Schema::Ref(DefIx::new(0)))),
    ])];
    let a = Schema::Ref(DefIx::new(0));
    let subject = Schema::meet([
        Schema::union([a.clone(), Schema::Str]),
        Schema::union([a.clone(), Schema::Bytes]),
    ]);
    assert_eq!(
        subject.subtype_relation_under(&a, &NoLeafRelations, &defs),
        Relation::Holds
    );
    assert!(!DISTRIBUTING.with(Cell::get));
    assert_eq!(
        a.subtype_relation_under(&subject, &NoLeafRelations, &defs),
        Relation::Holds
    );
}

/// Equivalence is mutual inclusion where only the relation's further asking
/// proves an inclusion: the meet of unions above is equivalent to `a`, though the
/// first asking, both directions on one budget, declines it. The fuzz target
/// found the pair's like, and `fuzz/seeds/decision/` keeps its input.
// THEORY: subtyping-is-inclusion
#[test]
fn a_pair_only_the_further_asking_relates_is_equivalent_by_its_two_inclusions() {
    let defs = [Schema::union([
        Schema::NoneType,
        Schema::list(SeqShape::homogeneous(Schema::Ref(DefIx::new(0)))),
    ])];
    let a = Schema::Ref(DefIx::new(0));
    let subject = Schema::meet([
        Schema::union([a.clone(), Schema::Str]),
        Schema::union([a.clone(), Schema::Bytes]),
    ]);
    assert_eq!(
        subject.equivalence_relation(&a, &NoLeafRelations, &defs, &Budget::new(DECISION_BUDGET)),
        Relation::Unknown,
        "the first asking decides the pair, so the test reads no further asking"
    );
    assert!(subject.is_equivalent_under(&a, &NoLeafRelations, &defs));
    assert!(a.is_equivalent_under(&subject, &NoLeafRelations, &defs));
    // And a pair the first asking declines, one inclusion of which the further
    // asking proves and the other fails, is not equivalent.
    let wider = Schema::union([a.clone(), Schema::Int]);
    assert_eq!(
        subject.equivalence_relation(
            &wider,
            &NoLeafRelations,
            &defs,
            &Budget::new(DECISION_BUDGET)
        ),
        Relation::Unknown
    );
    assert_eq!(
        subject.subtype_relation_under(&wider, &NoLeafRelations, &defs),
        Relation::Holds
    );
    assert_ne!(
        wider.subtype_relation_under(&subject, &NoLeafRelations, &defs),
        Relation::Holds
    );
    assert!(!subject.is_equivalent_under(&wider, &NoLeafRelations, &defs));
}

/// The deeper reading is asked only of a subject holding a reference, with the
/// definitions it names: an undecided pair naming none reads the sets as often
/// beside a definition as without one.
#[test]
fn a_subject_naming_no_definition_is_asked_no_deeper_reading() {
    use super::goal_tests::goals::pairs_read_by_the_sets;
    let literal = |at: usize| Schema::Literal(ConstIx::new(at));
    let list_of = |item: Schema| Schema::list(SeqShape::homogeneous(item));
    for (sub, sup) in [
        (literal(0), literal(1)),
        (list_of(literal(0)), list_of(literal(1))),
    ] {
        let reads = |defs: &[Schema]| {
            let before = pairs_read_by_the_sets();
            let answer = sub.subtype_relation_under(&sup, &NoLeafRelations, defs);
            (answer, pairs_read_by_the_sets() - before)
        };
        let (alone, read_alone) = reads(&[]);
        assert_eq!(alone, Relation::Unknown);
        assert_eq!(reads(&[Schema::Int]), (alone, read_alone));
    }
}

// THEORY: the-decision-is-fuel
/// The complements a meet's reading takes share the asking's respelling
/// allowance a complement, never more than the question has left, and a meet of
/// more complements than a step count names is held to what is left.
#[test]
fn the_complements_of_a_meet_share_a_respelling_allowance_each() {
    use super::emptiness::complements_allowance;
    assert_eq!(
        complements_allowance(1_000_000, 3, RESPELLING),
        3 * RESPELLING
    );
    assert_eq!(
        complements_allowance(3 * RESPELLING, 3, RESPELLING),
        3 * RESPELLING
    );
    assert_eq!(complements_allowance(10_000, 3, RESPELLING), 10_000);
    assert_eq!(
        complements_allowance(1_000_000, 1, RESPELLING_AGAIN),
        RESPELLING_AGAIN
    );
    assert_eq!(complements_allowance(1_000_000, 0, RESPELLING), 0);
    assert_eq!(
        complements_allowance(u32::MAX, usize::MAX, RESPELLING),
        u32::MAX
    );
}

// THEORY: emptiness-and-the-relation-below-nothing-are-two-procedures
/// A union holding a scalar atom is inhabited at its fold's first step: the
/// members beside the atom are read for their regions alone, so a member whose
/// emptiness takes many steps costs none, as the relation below `nothing` reads
/// the atom and refutes. The region is the one `region_set` reads.
#[test]
fn a_union_holding_a_scalar_atom_reads_its_other_members_for_their_regions_alone() {
    // A pair is empty where a component is, so its fold reads every level.
    let mut deep = Schema::Int;
    for _ in 0..32 {
        deep = Schema::tuple(SeqShape::fixed([deep, Schema::Int]));
    }
    assert!(deep.empty_steps() > 32);
    let union = Schema::union([deep, Schema::Str]);
    assert_eq!(union.empty_steps(), 1);
    assert_eq!(union.verdict(), Verdict::Inhabited);
    assert!(!union.is_empty());
    assert_eq!(
        union.subtype_relation_under(&Schema::Nothing, &NoLeafRelations, &[]),
        Relation::Fails
    );
}

/// A question whose subject is made of parts is asked by its leaves, with steps of the
/// asking's own ([`Schema::asked_by_its_leaves`]): schemas as a translation from JSON
/// Schema writes them with no `type`, a guard at every level.
mod the_asking_by_leaves {
    use super::super::readings::{
        a_meet_as_one_container, a_meet_of_containers_as_one, two_of_one_container,
    };
    use super::super::{
        Cx, DISTRIBUTING, a_meet_below_what_it_leaves_out, a_meet_without_what_a_member_implies,
        asked_distributed,
    };
    use super::a_part_at_a_time::json;
    use super::*;

    /// The JSON values met with `shape`, or with any value that is no container of its
    /// kind: what a keyword of one kind says of the others.
    fn guarded(shape: Schema) -> Schema {
        let (json, _) = json();
        let top = match shape {
            Schema::KeyedMap { .. } => Schema::mapping(MapClause {
                key: Schema::ANYTHING,
                value: Schema::ANYTHING,
            }),
            _ => list_of(Schema::ANYTHING),
        };
        Schema::meet([Schema::union([shape, top.complement()]), json])
    }

    fn list_of(element: Schema) -> Schema {
        Schema::list(SeqShape::homogeneous(element))
    }

    /// An object of `fields` whose other keys hold any JSON value.
    fn open(fields: Vec<Field>) -> Schema {
        let (value, _) = json();
        let rest = MapClause {
            key: Schema::Str,
            value,
        };
        Schema::keyed_map(fields, vec![rest])
    }

    /// `{"properties": {"under": inner}}`.
    fn property(inner: Schema) -> Schema {
        guarded(open(vec![field("under", inner, false)]))
    }

    /// `{"items": inner}`.
    fn items(inner: Schema) -> Schema {
        guarded(list_of(inner))
    }

    /// `{"items": inner, "minItems": 1}`.
    fn some_items(inner: Schema) -> Schema {
        let some = Schema::refine(list_of(Schema::ANYTHING), vec![Constraint::MinLen(1)]);
        Schema::meet([items(inner), guarded(some)])
    }

    /// `{"properties": {"under": inner}, "required": ["beside"]}`.
    fn property_beside_a_required_name(inner: Schema) -> Schema {
        let (value, _) = json();
        let beside = guarded(open(vec![field("beside", value, true)]));
        Schema::meet([property(inner), beside])
    }

    /// Pairs the first of which holds a JSON value the second does not.
    fn parted() -> Vec<(Schema, Schema)> {
        let (value, _) = json();
        let string = || guarded(open(vec![field("new", Schema::Str, false)]));
        let holding = |name| guarded(open(vec![field(name, value.clone(), true)]));
        let closed_on = |fields| guarded(closed(fields));
        vec![
            (guarded(open(Vec::new())), string()),
            (holding("old"), string()),
            (holding("old"), holding("new")),
            (
                closed_on(vec![field("new", value.clone(), false)]),
                closed_on(Vec::new()),
            ),
            (Schema::union([Schema::Int, Schema::Str]), Schema::Str),
        ]
    }

    fn relation(subject: &Schema, supertype: &Schema) -> Relation {
        let (_, defs) = json();
        subject.subtype_relation_under(supertype, &NoLeafRelations, &defs)
    }

    /// The asking by leaves of `subject` below `supertype` alone, and the steps it spent.
    fn asked_last(subject: &Schema, supertype: &Schema) -> (Relation, u32) {
        let (_, defs) = json();
        asked_distributed(|budget| {
            let mut cx = Cx::asked_further(&NoLeafRelations, &defs, budget);
            cx.reads_leaves = true;
            let answer = subject.is_subtype_rec(supertype, &mut cx);
            (answer, FURTHER_ASKING - budget.left())
        })
    }

    // THEORY: a-meet-is-distributed-four-clauses-wide
    /// A pair that parts under a property, an item or a mix of them is refuted at every
    /// depth, whatever stands beside the part, and its converse is never refuted where
    /// the second of the pair is inside the first.
    #[test]
    fn a_pair_that_parts_under_nested_guards_is_refuted() {
        type Around = fn(Schema) -> Schema;
        let around: [(&str, usize, Around); 5] = [
            ("property", 3, property),
            ("items", 3, items),
            ("some items", 2, some_items),
            ("beside a name", 2, property_beside_a_required_name),
            ("a property of items", 1, |inner| {
                property(some_items(inner))
            }),
        ];
        for (at, (subject, supertype)) in parted().into_iter().enumerate() {
            for (name, deepest, around) in around {
                let (mut subject, mut supertype) = (subject.clone(), supertype.clone());
                for depth in 1..=deepest {
                    (subject, supertype) = (around(subject), around(supertype));
                    let pair = format!("pair {at} under {depth} of {name}");
                    assert_eq!(relation(&subject, &supertype), Relation::Fails, "{pair}");
                    if depth > 1 {
                        continue;
                    }
                    assert_ne!(
                        asked_last(&subject, &supertype).0,
                        Relation::Holds,
                        "{pair}"
                    );
                    if at != 1 && at != 2 {
                        assert_ne!(relation(&supertype, &subject), Relation::Fails, "{pair}");
                        assert_ne!(
                            asked_last(&supertype, &subject).0,
                            Relation::Fails,
                            "{pair}"
                        );
                    }
                }
            }
        }
    }

    // THEORY: a-meet-is-distributed-four-clauses-wide
    /// A subject that states its kinds is refuted below one that states none, where the
    /// refutation stands on the one container a field's meet is, read with the asking's
    /// own steps: an allowance's question reads no leaf.
    #[test]
    fn a_subject_of_stated_kinds_is_refuted_below_nested_guards() {
        let (value, _) = json();
        let typed = |fields| Schema::meet([open(fields), value.clone()]);
        let some = |inner| {
            let some = Schema::refine(list_of(Schema::ANYTHING), vec![Constraint::MinLen(1)]);
            Schema::meet([list_of(inner), some, value.clone()])
        };
        let under = |inner| typed(vec![field("under", inner, false)]);
        let string = || guarded(open(vec![field("new", Schema::Str, false)]));
        let one = |of| typed(vec![field("old", of, true)]);
        let words = Schema::refine(Schema::Str, vec![Constraint::Regex("a+".into())]);
        let rows = [
            (under(some(value.clone())), property(items(string()))),
            (under(some(one(words.clone()))), property(items(string()))),
            (
                under(typed(vec![field("to", some(one(words)), true)])),
                property(guarded(open(vec![field("new", value.clone(), true)]))),
            ),
        ];
        for (at, (subject, supertype)) in rows.iter().enumerate() {
            assert_eq!(relation(subject, supertype), Relation::Fails, "row {at}");
        }
    }

    // THEORY: a-memo-is-charged-as-read
    /// A goal a level asks from several places is asked of the level below once, so the
    /// steps of a question grow by a factor under three a level.
    #[test]
    fn a_nested_goal_is_asked_once_a_query() {
        let (subject, supertype) = parted().swap_remove(1);
        let (mut subject, mut supertype) = (property(subject), property(supertype));
        let (_, mut before) = asked_last(&subject, &supertype);
        for depth in 2..=5 {
            (subject, supertype) = (property(subject), property(supertype));
            let (answer, steps) = asked_last(&subject, &supertype);
            assert_eq!(answer, Relation::Fails, "{depth} levels");
            assert!(steps < before * 3, "{depth} levels: {before} to {steps}");
            before = steps;
        }
    }

    // THEORY: a-memo-is-revertible-or-absent, a-memo-is-charged-as-read
    /// A goal a further asking answered is read back for the step of asking it, under an
    /// assumption it did not rest on too, and one that declined with no bound met beside
    /// it. A first asking holds none before its [`HELD_AFTER`] steps and every one after
    /// them, as a part of its query does.
    #[test]
    fn a_goal_is_held_for_its_asking() {
        let (value, defs) = json();
        let subject = Schema::meet([open(vec![field("a", Schema::Int, true)]), value]);
        let below = open(Vec::new());
        let hidden = Schema::refine(below.clone(), vec![Constraint::Predicate(PredIx::new(0))]);
        let twice = |cx: &mut Cx<'_>, other: &Schema| {
            let first = subject.is_subtype_rec(other, cx);
            let kept = goal_held_by(cx, &subject, other).is_some();
            let left = cx.budget.left();
            assert_eq!(subject.is_subtype_rec(other, cx), first);
            (first, kept, left - cx.budget.left() == 1)
        };
        for (other, answer) in [(&below, Relation::Holds), (&hidden, Relation::Unknown)] {
            for assumed in [false, true] {
                asked_distributed(|budget| {
                    let mut cx = Cx::asked_further(&NoLeafRelations, &defs, budget);
                    if assumed {
                        cx.opening().trail.push((Schema::Int, Schema::Str));
                    }
                    assert_eq!(twice(&mut cx, other), (answer, true, true), "{assumed}");
                });
            }
        }
        // Read back for a step, so a spent asking reads nothing back.
        asked_distributed(|budget| {
            let mut cx = Cx::asked_further(&NoLeafRelations, &defs, budget);
            assert_eq!(subject.is_subtype_rec(&below, &mut cx), Relation::Holds);
            while spend(budget) {}
            assert_eq!(subject.is_subtype_rec(&below, &mut cx), Relation::Unknown);
        });

        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&NoLeafRelations, &defs, &budget);
        cx.reads_leaves = true;
        assert_eq!(twice(&mut cx, &below), (Relation::Holds, false, false));
        let allowance = Budget::new(DECISION_BUDGET);
        assert!(!cx.within_this_query(&allowance).holds_goals());
        while DECISION_BUDGET - budget.left() < HELD_AFTER {
            assert!(!cx.holds_goals() && spend(&budget));
        }
        assert!(!cx.holds_goals() && spend(&budget) && cx.holds_goals());
        assert!(cx.within_this_query(&allowance).holds_goals());
        assert_eq!(twice(&mut cx, &below), (Relation::Holds, true, true));
    }

    /// What a translation writes for `{"type": "object", "oneOf": [{"required": [name]},
    /// ...]}`, over the JSON values or over `value`: each alternative a guard beside the
    /// complements of the others.
    fn one_of(names: &[&str], value: &Schema) -> Schema {
        let clause = |key| MapClause {
            key,
            value: value.clone(),
        };
        let top = Schema::mapping(MapClause {
            key: Schema::ANYTHING,
            value: Schema::ANYTHING,
        });
        let requires = |name: &str| {
            let record = Schema::keyed_map(
                vec![field(name, value.clone(), true)],
                vec![clause(Schema::Str)],
            );
            Schema::union([record, top.clone().complement()])
        };
        let alternatives = names.iter().map(|own| {
            let others = names.iter().filter(|name| *name != own);
            let outside = others.map(|name| requires(name).complement());
            Schema::meet(core::iter::once(requires(own)).chain(outside))
        });
        Schema::meet([
            Schema::mapping(clause(Schema::Str)),
            Schema::union(alternatives),
        ])
    }

    // THEORY: semantic-subtyping
    /// Alternatives that leave one another out are related to a record by its fields: a
    /// property the second states apart from the first is a value outside it, with two
    /// alternatives and with three.
    #[test]
    fn an_object_of_one_alternative_is_told_from_one_of_another_property() {
        let (value, defs) = json();
        let ask =
            |sub: &Schema, sup: &Schema| sub.subtype_relation_under(sup, &NoLeafRelations, &defs);
        for names in [&["a", "b"][..], &["a", "b", "c"]] {
            let one = one_of(names, &value);
            let stated = open(vec![field("z", Schema::Str, false)]);
            let both = Schema::meet([one.clone(), stated.clone()]);
            assert_eq!(ask(&one, &stated), Relation::Fails, "{names:?}");
            assert_eq!(ask(&one, &both), Relation::Fails, "{names:?}");
            assert_eq!(ask(&both, &one), Relation::Holds, "{names:?}");
            assert_eq!(ask(&one, &open(Vec::new())), Relation::Holds, "{names:?}");
            assert!(!one.is_empty_with(&NoLeafRelations, &defs));
        }
    }

    // THEORY: semantic-subtyping
    /// A meet holding a guard's complement is its other members below that guard and the
    /// supertype, and empty where they are below the guard alone, in the asking by leaves, and
    /// so is one holding the complement of a set of the supertype's container. A meet of
    /// complements alone is every value below them. A complement of another container and a
    /// predicate's are asked no such thing.
    #[test]
    fn a_meet_is_asked_below_what_it_leaves_out() {
        let (value, defs) = json();
        let holding = |name| open(vec![field(name, value.clone(), true)]);
        let top = Schema::mapping(MapClause {
            key: Schema::ANYTHING,
            value: Schema::ANYTHING,
        });
        let guard = |name| Schema::union([holding(name), top.clone().complement()]);
        let stated = open(vec![field("z", Schema::Str, false)]);
        let read = |members: &[Schema], other: &Schema, last: bool| {
            asked_distributed(|budget| {
                let mut cx = Cx::new(&NoLeafRelations, &defs, budget);
                cx.reads_leaves = last;
                a_meet_below_what_it_leaves_out(members, other, &mut cx)
            })
        };
        let beside = [holding("a"), guard("b").complement()];
        assert_eq!(read(&beside, &stated, true), Relation::Fails);
        assert_eq!(read(&beside, &holding("a"), true), Relation::Holds);
        assert_eq!(read(&beside, &stated, false), Relation::Unknown);
        assert_eq!(read(&beside, &Schema::Nothing, true), Relation::Fails);
        let empty = [holding("a"), guard("a").complement()];
        assert_eq!(read(&empty, &Schema::Nothing, true), Relation::Holds);
        let written = [holding("a"), holding("b").complement()];
        assert_eq!(read(&written, &stated, true), Relation::Fails);
        assert_eq!(read(&written, &holding("a"), true), Relation::Holds);
        assert_eq!(read(&written, &Schema::Nothing, true), Relation::Unknown);
        assert_eq!(
            read(&written, &list_of(Schema::Int), true),
            Relation::Unknown
        );
        let both = [
            holding("a"),
            holding("b").complement(),
            holding("a").complement(),
        ];
        assert_eq!(read(&both, &Schema::Nothing, true), Relation::Holds);
        // Below its own predicate's union as written, and not read empty by it: the code
        // may answer the two calls apart.
        let passing = Schema::refine(holding("a"), vec![Constraint::Predicate(PredIx::new(0))]);
        let hidden = Schema::union([passing.clone(), Schema::Int]).complement();
        assert_eq!(
            read(&[passing, hidden], &Schema::Nothing, true),
            Relation::Unknown
        );
        let alone = [guard("a").complement(), guard("b").complement()];
        assert_eq!(read(&alone, &top, true), Relation::Holds);
        assert_eq!(read(&alone, &Schema::Int, true), Relation::Fails);

        let verdict = |members: &[Schema], last: bool| {
            asked_distributed(|budget| {
                let mut cx = Cx::new(&NoLeafRelations, &defs, budget);
                cx.reads_leaves = last;
                Schema::Intersection(members.into()).verdict_as_one_container(&mut cx)
            })
        };
        assert_eq!(verdict(&beside, true), Verdict::Inhabited);
        assert_eq!(verdict(&empty, true), Verdict::Empty);
        assert_eq!(verdict(&beside, false), Verdict::Unknown);
    }

    // THEORY: semantic-subtyping
    /// Two sets hold values of one container where they are two lists, two tuples, two sets of
    /// one type or two maps, each alone, refined, a branch of a union or named; two containers
    /// of two types, two scalars and a union beside a scalar it holds are not.
    #[test]
    fn two_sets_of_one_container_are_told_from_two_of_two() {
        let (value, defs) = json();
        let int = || SeqShape::homogeneous(Schema::Int);
        let coll = |container| Schema::Coll {
            container,
            element: Arc::new(Schema::Int),
        };
        let containers = [
            Schema::list(int()),
            Schema::tuple(int()),
            coll(CollKind::Set),
            coll(CollKind::FrozenSet),
            open(vec![field("a", Schema::Int, true)]),
        ];
        let two =
            |one: &Schema, other: &Schema| two_of_one_container(&[one, other].into_iter(), &defs);
        for (at, one) in containers.iter().enumerate() {
            for (beside, other) in containers.iter().enumerate() {
                assert_eq!(two(one, other), at == beside, "{one:?} beside {other:?}");
                let some = Schema::refine(other.clone(), vec![Constraint::MinLen(1)]);
                assert_eq!(two(one, &some), at == beside, "{one:?} beside {some:?}");
                let either = Schema::Union(vec![Schema::Str, some].into());
                assert_eq!(two(&either, one), at == beside, "{either:?} beside {one:?}");
            }
            assert!(
                !two_of_one_container(&core::iter::once(one), &defs),
                "{one:?} alone"
            );
        }
        // The JSON values, by name, hold lists and maps and no tuple, set or scalar twice.
        let beside_json = containers.each_ref().map(|one| two(&value, one));
        assert_eq!(beside_json, [true, false, false, false, true]);
        assert!(!two(&Schema::Int, &Schema::Int));
        assert!(!two(&value, &Schema::Str));
        let named = [list_of(Schema::Int), Schema::Int];
        let by_name = [0, 1].map(|at| Schema::Ref(DefIx::new(at)));
        let two_named =
            |at: usize| two_of_one_container(&[&by_name[at], &containers[0]].into_iter(), &named);
        assert_eq!(
            [two_named(0), two_named(1)],
            [true, false],
            "one set, by name"
        );
        let unnamed = Schema::Ref(DefIx::new(defs.len()));
        assert!(!two(&unnamed, &unnamed), "a name no definition has");
    }

    // THEORY: emptiness-and-the-relation-below-nothing-are-two-procedures
    /// A meet holding the complements of two lists is asked by its leaves whether it is empty,
    /// as the relation asks whether what one leaves out lies in the other: three items under a
    /// length, the first a text of either of two patterns, less the two lists of one each.
    /// Less a list of one and a list of a text of the other, it holds a value, which refutes
    /// it below `nothing`.
    #[test]
    fn a_meet_less_two_lists_is_read_by_its_leaves() {
        let word = |text: &str| Schema::refine(Schema::Str, vec![Constraint::Regex(text.into())]);
        let some = |first: Schema, second: Schema| {
            let items = Schema::list(SeqShape::fixed([first, second, Schema::Int]));
            Schema::refine(items, vec![Constraint::MinLen(1)])
        };
        let either = Schema::union([Schema::Bool, list_of(Schema::Str)]);
        let words = [word("a+"), word("a*b")];
        let all = some(Schema::union(words.clone()), Schema::Bool);
        let [one, other] = words.map(|first| some(first, either.clone()));
        let left = |less: &[&Schema]| {
            let less = less.iter().map(|set| (*set).clone().complement());
            Schema::meet(core::iter::once(all.clone()).chain(less))
        };
        let read = |set: &Schema| set.is_empty_with(&NoLeafRelations, &[]);
        assert!(read(&left(&[&one, &other])));
        assert!(!read(&left(&[&one])) && !read(&left(&[&other])));
        let one_text = some(word("ab"), either.clone());
        let held = left(&[&one, &one_text]);
        let below = held.subtype_relation_under(&Schema::Nothing, &NoLeafRelations, &[]);
        assert_eq!(below, Relation::Fails);
        let below = left(&[&one]).subtype_relation_under(&other, &NoLeafRelations, &[]);
        assert_eq!(below, Relation::Holds);
    }

    // THEORY: recursive-subtyping
    /// A chain is of an even length or an odd one: the goal under a link is the goal, met
    /// again on the trail. With the chain of one link out of the odd ones it is refuted, and
    /// so it is below either half alone.
    #[test]
    fn a_chain_lies_below_the_chains_of_even_and_of_odd_length() {
        let next = |schema: Schema| closed(vec![field("next", schema, true)]);
        let two_more = |at| next(next(Schema::Ref(DefIx::new(at))));
        let defs = vec![
            Schema::union([Schema::NoneType, next(Schema::Ref(DefIx::new(0)))]),
            Schema::union([Schema::NoneType, two_more(1)]),
            Schema::union([next(Schema::NoneType), two_more(2)]),
            Schema::union([next(next(next(Schema::NoneType))), two_more(3)]),
        ];
        let [chain, even, odd, odd_past_one] = [0, 1, 2, 3].map(|at| Schema::Ref(DefIx::new(at)));
        let ask =
            |sub: &Schema, sup: &Schema| sub.subtype_relation_under(sup, &NoLeafRelations, &defs);
        let either = |odd: &Schema| Schema::union([even.clone(), odd.clone()]);
        assert_eq!(ask(&chain, &either(&odd)), Relation::Holds);
        assert_ne!(ask(&chain, &either(&odd_past_one)), Relation::Holds);
        assert_ne!(ask(&chain, &even), Relation::Holds);
        assert_ne!(ask(&chain, &odd), Relation::Holds);
        let left = Schema::meet([chain, even.clone().complement()]);
        assert_eq!(ask(&left, &odd), Relation::Holds);
        assert_ne!(ask(&left, &odd_past_one), Relation::Holds);
    }

    /// The dicts of integers under words, and those of a `k` in them, required or not.
    fn counts_and_a_name() -> (Schema, Schema, Schema) {
        let map = |value| {
            Schema::mapping(MapClause {
                key: Schema::Str,
                value,
            })
        };
        let named = |required| {
            let rest = MapClause {
                key: Schema::Str,
                value: Schema::ANYTHING,
            };
            Schema::keyed_map(vec![field("k", Schema::Int, required)], vec![rest])
        };
        (map(Schema::Int), named(true), named(false))
    }

    /// `set` below the union of `branches` by what one of them leaves out, in a question's
    /// asking by leaves.
    fn by_what_one_leaves_out(set: &Schema, branches: &[Schema]) -> Relation {
        let (_, defs) = json();
        asked_distributed(|budget| {
            let mut cx = Cx::asked_further(&NoLeafRelations, &defs, budget);
            cx.reads_leaves = true;
            set.inside_what_a_branch_leaves_out(branches, &mut cx)
        })
    }

    /// A container's name and what builds it of its repeated part.
    type Repeats = (&'static str, fn(Schema) -> Schema);

    /// The containers of one repeated part.
    fn repeated() -> [Repeats; 5] {
        let map = |part| {
            Schema::mapping(MapClause {
                key: Schema::Str,
                value: part,
            })
        };
        let keys = |part| {
            Schema::mapping(MapClause {
                key: Schema::meet([part, Schema::union([Schema::Int, Schema::Str])]),
                value: json().0,
            })
        };
        [
            ("a list", list_of),
            ("a tuple", |part| Schema::tuple(SeqShape::homogeneous(part))),
            ("a frozenset", |part| Schema::Coll {
                container: CollKind::FrozenSet,
                element: part.into(),
            }),
            ("a mapping's values", map),
            ("a mapping's keys", keys),
        ]
    }

    /// `schema` of `least` to `most` items.
    fn sized(schema: &Schema, least: usize, most: Option<usize>) -> Schema {
        let bounds = [Constraint::MinLen(least)]
            .into_iter()
            .filter(|_| least > 0)
            .chain(most.map(Constraint::MaxLen));
        Schema::refine(schema.clone(), bounds.collect())
    }

    /// `subject` below the union of `branches`, a length at a time.
    fn by_length(subject: &Schema, branches: &[Schema]) -> Relation {
        let (_, defs) = json();
        let budget = Budget::new(DECISION_BUDGET);
        subject.below_at_each_length(branches, &mut Cx::new(&NoLeafRelations, &defs, &budget))
    }

    // THEORY: a-sequence-is-a-language
    /// A container of any number of JSON values is itself at each of its lengths: below the
    /// containers that hold every length between them, and at one item below those of one
    /// item cut in two. Left without a length, it is outside where a value of that length is
    /// found, and a list of two items holds one of each half.
    #[test]
    fn a_container_is_below_what_holds_it_at_each_length() {
        let (value, _) = json();
        let half = |part: Schema| Schema::meet([value.clone(), part]);
        let (words, rest) = (half(Schema::Str), half(Schema::Str.complement()));
        for (name, of) in repeated() {
            let [whole, one, other] = [&value, &words, &rest].map(|part| of(part.clone()));
            let held: [(&str, Schema, Vec<Schema>); 9] = [
                (
                    "one or none, cut",
                    sized(&whole, 0, Some(1)),
                    vec![sized(&one, 0, Some(1)), sized(&other, 0, Some(1))],
                ),
                (
                    "one, cut",
                    sized(&whole, 1, Some(1)),
                    vec![one.clone(), sized(&other, 1, Some(2))],
                ),
                (
                    "by two bounds",
                    sized(&whole, 1, Some(3)),
                    vec![sized(&whole, 1, Some(1)), sized(&whole, 2, Some(3))],
                ),
                (
                    "bounds that meet",
                    sized(&whole, 1, None),
                    vec![sized(&whole, 1, Some(2)), sized(&whole, 2, None)],
                ),
                (
                    "of every length",
                    whole.clone(),
                    vec![sized(&whole, 0, Some(1)), sized(&whole, 2, None)],
                ),
                (
                    "a narrower part",
                    sized(&one, 1, Some(3)),
                    vec![sized(&whole, 1, Some(1)), sized(&whole, 2, Some(3))],
                ),
                (
                    "none and the rest",
                    whole.clone(),
                    vec![sized(&whole, 1, None), sized(&one, 0, Some(1))],
                ),
                (
                    "cut at one alone",
                    whole.clone(),
                    vec![
                        sized(&whole, 2, None),
                        sized(&one, 0, Some(1)),
                        sized(&other, 1, Some(1)),
                    ],
                ),
                (
                    "beside another kind",
                    sized(&whole, 1, None),
                    vec![
                        Schema::Int,
                        sized(&whole, 1, Some(1)),
                        sized(&whole, 2, None),
                    ],
                ),
            ];
            for (what, subject, branches) in held {
                assert_eq!(
                    by_length(&subject, &branches),
                    Relation::Holds,
                    "{name}: {what}"
                );
                let union = Schema::union(branches);
                assert_eq!(
                    relation(&subject, &union),
                    Relation::Holds,
                    "{name}: {what}"
                );
                let (subject, union) = (list_of(subject), list_of(union));
                assert_eq!(
                    relation(&subject, &union),
                    Relation::Holds,
                    "{name}: {what}"
                );
            }
            let short = [sized(&whole, 1, Some(2)), sized(&whole, 4, None)];
            assert_ne!(
                by_length(&sized(&whole, 1, None), &short),
                Relation::Holds,
                "{name}"
            );
            let empty = [sized(&one, 1, None), sized(&other, 1, None)];
            assert_ne!(
                by_length(&sized(&whole, 0, Some(1)), &empty),
                Relation::Holds,
                "{name}"
            );
            let two = [sized(&one, 0, Some(2)), sized(&other, 0, Some(2))];
            assert_ne!(
                by_length(&sized(&whole, 0, Some(2)), &two),
                Relation::Holds,
                "{name}"
            );
        }
    }

    // THEORY: a-sequence-is-a-language, a-sequence-splits-across-a-union
    /// A list of a written length is the product of its items, and one with items at
    /// positions of their own holds a list where each item does. A length past the last one
    /// asked, a branch that is no container, and a constraint that is no length leave the
    /// pair open.
    #[test]
    fn a_sequence_of_one_length_is_the_product_of_its_items() {
        use super::super::counted::LONGEST_ASKED;
        let (value, _) = json();
        let fixed = |items: Vec<Schema>| Schema::list(SeqShape::fixed(items));
        let from = |first: Schema, rest: Schema| {
            Schema::list(SeqShape {
                prefix: vec![first].into(),
                tail: Some(rest.into()),
            })
        };
        let list = list_of(value.clone());
        let words = Schema::meet([value.clone(), Schema::Str]);
        let rest = Schema::meet([value.clone(), Schema::Str.complement()]);
        let pair = |one: &Schema, two: &Schema| fixed(vec![one.clone(), two.clone()]);
        let two = sized(&list, 2, Some(2));
        let whole = pair(&value, &value);
        for (subject, branches, answer) in [
            (&two, vec![whole.clone()], Relation::Holds),
            (&whole, vec![two.clone()], Relation::Holds),
            (
                &two,
                vec![pair(&words, &value), pair(&rest, &value)],
                Relation::Holds,
            ),
            (
                &two,
                vec![pair(&words, &value), pair(&rest, &words)],
                Relation::Fails,
            ),
            (
                &list,
                vec![fixed(vec![]), from(value.clone(), value.clone())],
                Relation::Holds,
            ),
            (
                &list,
                vec![fixed(vec![]), from(value.clone(), words.clone())],
                Relation::Fails,
            ),
            (
                &list,
                vec![from(value.clone(), value.clone())],
                Relation::Fails,
            ),
            (
                &from(words.clone(), value.clone()),
                vec![sized(&list, 1, None)],
                Relation::Holds,
            ),
            (
                &from(value.clone(), words.clone()),
                vec![from(words.clone(), value.clone())],
                Relation::Fails,
            ),
            // Two products are the product rule's, and two bare repetitions each branch's.
            (&whole, vec![pair(&words, &value)], Relation::Unknown),
            (&list, vec![list.clone()], Relation::Unknown),
        ] {
            assert_eq!(
                by_length(subject, &branches),
                answer,
                "{subject:?} in {branches:?}"
            );
        }
        let at = |length| sized(&list, length, Some(length));
        let written = |length| fixed(vec![value.clone(); length]);
        let past = LONGEST_ASKED + 1;
        let halves = |length: usize| {
            let first =
                |one: &Schema| [vec![one.clone()], vec![value.clone(); length - 1]].concat();
            vec![fixed(first(&words)), fixed(first(&rest))]
        };
        assert_eq!(
            by_length(&at(LONGEST_ASKED), &halves(LONGEST_ASKED)),
            Relation::Holds
        );
        assert_eq!(by_length(&at(past), &halves(past)), Relation::Unknown);
        assert_eq!(by_length(&at(past), &[written(past)]), Relation::Holds);
        // What is no length bound is no reading of lengths, on either side.
        let rule = Schema::refine(
            list.clone(),
            vec![Constraint::MaxLen(1), Constraint::Predicate(PredIx::new(0))],
        );
        assert_eq!(
            by_length(&rule, &[sized(&list, 0, Some(1))]),
            Relation::Unknown
        );
        let beside = [sized(&list, 1, None), rule];
        assert_eq!(by_length(&list, &beside), Relation::Unknown);
        assert_eq!(by_length(&Schema::Int, &[at(1)]), Relation::Unknown);
    }

    // THEORY: a-sequence-is-a-language, a-set-is-a-powerset
    /// A set or a mapping is read at none and at one item, and what is no container of its
    /// kind holds none of it. A refutation at one item is none of the set's, its element
    /// holding values no set can: `set[list[int] | int]` of one member is read open. A mapping
    /// that declares a key is no pair of a key and a value.
    #[test]
    fn a_container_of_one_item_is_read_by_that_item() {
        let (value, _) = json();
        let words = Schema::meet([value.clone(), Schema::Str]);
        let map = |fields: Vec<Field>, value: &Schema| Schema::KeyedMap {
            fields: fields.into(),
            defaults: vec![MapClause {
                key: Schema::Str,
                value: value.clone(),
            }]
            .into(),
        };
        let named = |schema: &Schema| {
            vec![Field {
                name: "a".into(),
                schema: schema.clone(),
                required: true,
            }]
        };
        let set = |element: Schema| Schema::set(element);
        let (list, tuple) = (
            list_of(value.clone()),
            Schema::tuple(SeqShape::homogeneous(value.clone())),
        );
        let at = |schema: &Schema, least, most| sized(schema, least, Some(most));
        let (any, text) = (map(vec![], &value), map(vec![], &words));
        for (subject, branches, answer) in [
            // The empty mapping is under the bounds of one that requires a key, and none of it.
            (
                at(&any, 0, 1),
                vec![map(named(&value), &value), sized(&any, 1, None)],
                Relation::Unknown,
            ),
            (
                at(&map(named(&value), &words), 1, 1),
                vec![at(&text, 1, 1)],
                Relation::Unknown,
            ),
            (
                at(&any, 1, 1),
                vec![at(&map(named(&value), &value), 1, 1)],
                Relation::Unknown,
            ),
            (
                at(&set(Schema::union([list.clone(), Schema::Int])), 1, 1),
                vec![at(&set(Schema::Int), 1, 1)],
                Relation::Unknown,
            ),
            (
                at(&set(Schema::Int), 1, 4),
                vec![at(&set(Schema::Int), 1, 2), at(&set(Schema::Int), 4, 4)],
                Relation::Fails,
            ),
            (at(&list, 0, 1), vec![at(&tuple, 0, 1)], Relation::Fails),
            (
                at(&list, 0, 1),
                vec![at(&set(value.clone()), 0, 1)],
                Relation::Fails,
            ),
            (
                at(&set(value.clone()), 0, 1),
                vec![at(&any, 0, 1)],
                Relation::Fails,
            ),
            (
                at(&list, 1, 3),
                vec![Schema::Int, at(&list, 1, 2)],
                Relation::Fails,
            ),
        ] {
            assert_eq!(
                by_length(&subject, &branches),
                answer,
                "{subject:?} in {branches:?}"
            );
        }
    }

    // THEORY: semantic-subtyping
    /// A union one branch of which is the set less another holds the set where the other
    /// branches hold what was left out, and holds it so inside a container: `A ⊆ (A ∩ ¬C) ∪ D`
    /// is `A ∩ C ⊆ D`. The other branch is written `C ∩ J`, which is no `C`, so no two
    /// branches merge, and one that leaves out more than the other holds proves nothing.
    #[test]
    fn a_part_is_below_a_branch_that_leaves_out_what_another_holds() {
        let (value, _) = json();
        let (counts, name, maybe) = counts_and_a_name();
        let every = Schema::mapping(MapClause {
            key: Schema::ANYTHING,
            value: Schema::ANYTHING,
        });
        let word = Schema::refine(Schema::Str, vec![Constraint::MaxLen(1)]);
        let class = Schema::meet([Schema::Instance(ClassIx::new(0)), counts.clone()]);
        // The set, what a branch leaves out of it, and what holds more than that.
        let sets = [
            (counts.clone(), vec![name.clone()], maybe.clone()),
            (counts, vec![name.clone(), Schema::NoneType], maybe.clone()),
            (every.complement(), vec![word], Schema::Str),
            (class, vec![name], maybe),
        ];
        let around: [&dyn Fn(Schema) -> Schema; 5] = [
            &|part| part,
            &list_of,
            &|part| open(vec![field("a", part, false)]),
            &|part| Schema::tuple(SeqShape::fixed([part, value.clone()])),
            &|part| {
                Schema::mapping(MapClause {
                    key: Schema::Str,
                    value: part,
                })
            },
        ];
        for (set, left_out, wider) in sets {
            let less = |sets: &[Schema]| {
                let out = sets.iter().map(|set| set.clone().complement());
                Schema::Intersection(std::iter::once(set.clone()).chain(out).collect())
            };
            let inside = Schema::meet([set.clone(), left_out[0].clone(), value.clone()]);
            let branches = [less(&left_out), inside.clone()];
            assert_eq!(by_what_one_leaves_out(&set, &branches), Relation::Holds);
            let whole = Schema::Union(branches.to_vec().into());
            for shape in around {
                let answer = relation(&shape(set.clone()), &shape(whole.clone()));
                assert_eq!(answer, Relation::Holds, "{set:?} in {whole:?}");
            }
            let short = [less(&[wider]), inside];
            assert_ne!(by_what_one_leaves_out(&set, &short), Relation::Holds);
            let short = Schema::Union(short.to_vec().into());
            assert_ne!(relation(&list_of(set), &list_of(short)), Relation::Holds);
        }
    }

    // THEORY: semantic-subtyping
    /// A branch is read so where its other conjuncts hold the set, where what it leaves out is
    /// a set, and in the asking by leaves alone.
    #[test]
    fn a_branch_that_may_leave_out_more_is_passed_over() {
        let (value, defs) = json();
        let (counts, name, _) = counts_and_a_name();
        let inside = Schema::meet([counts.clone(), name.clone(), value]);
        let less = |held| Schema::Intersection(vec![held, name.clone().complement()].into());
        // `~name` and no float is less than the dicts of integers but for a `k`.
        for apart in [less(Schema::Float), Schema::NoneType, less(name.clone())] {
            let answer = by_what_one_leaves_out(&counts, &[apart.clone(), inside.clone()]);
            assert_eq!(answer, Relation::Unknown, "{apart:?}");
        }
        // A value a predicate answers two ways is in no branch.
        let rule = Schema::refine(Schema::Int, vec![Constraint::Predicate(PredIx::new(0))]);
        let no_rule = Schema::meet([Schema::Int, rule.clone().complement()]);
        let answer = by_what_one_leaves_out(&Schema::Int, &[no_rule, rule]);
        assert_eq!(answer, Relation::Unknown);
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(&NoLeafRelations, &defs, &budget);
        let branches = [less(counts.clone()), inside];
        let answer = counts.inside_what_a_branch_leaves_out(&branches, &mut cx);
        assert_eq!(answer, Relation::Unknown);
        assert_eq!(by_what_one_leaves_out(&counts, &branches), Relation::Holds);
    }

    // THEORY: recursive-subtyping
    /// The chains of each length modulo `n` hold every chain between them, each written in a
    /// definition of its own: a link is asked once, for the union of what follows it in each.
    /// Two branches a definition, thirty-two of them are the widest union read so.
    #[test]
    fn a_chain_lies_below_the_chains_by_their_length() {
        let next = |schema: Schema| closed(vec![field("next", schema, true)]);
        let links = |count, end: Schema| (0..count).fold(end, |end, _| next(end));
        for (step, answer) in [
            (5, Relation::Holds),
            (32, Relation::Holds),
            (33, Relation::Unknown),
        ] {
            let chain = Schema::Ref(DefIx::new(0));
            let mut defs = vec![Schema::union([Schema::NoneType, next(chain.clone())])];
            defs.extend((0..step).map(|start| {
                let longer = links(step, Schema::Ref(DefIx::new(start + 1)));
                Schema::union([links(start, Schema::NoneType), longer])
            }));
            let lengths = |of| Schema::union((of..=step).map(|at| Schema::Ref(DefIx::new(at))));
            let ask = |sup| chain.subtype_relation_under(&sup, &NoLeafRelations, &defs);
            assert_eq!(ask(lengths(1)), answer, "{step}");
            assert_eq!(
                ask(lengths(2)),
                Relation::Fails,
                "{step}, and no chain of none"
            );
        }
    }

    // THEORY: lattice-theory, semantic-subtyping
    /// A field holds a list of integers that is short, beside the JSON values, or one that is
    /// not: what the split leaves of the lists outside the first part is `ints` met with the
    /// complement of a meet, which is read a member of that meet at a time, and those outside
    /// the JSON values are none, a definition naming the union a list is a branch of.
    #[test]
    fn a_field_lies_below_its_split_by_a_keyword_of_json_schema() {
        let json = Schema::Ref(DefIx::new(0));
        let list = |item: Schema| Schema::list(SeqShape::homogeneous(item));
        let defs = [Schema::union([
            Schema::NoneType,
            Schema::Int,
            Schema::Str,
            list(json.clone()),
        ])];
        let lists = list(Schema::ANYTHING);
        let bound = |bound| Schema::refine(lists.clone(), vec![bound]);
        let short = Schema::union([lists.clone().complement(), bound(Constraint::MaxLen(1))]);
        let ints = list(Schema::Int);
        let part = |of: &Schema| Schema::meet([ints.clone(), of.clone(), json.clone()]);
        let (one, other) = (part(&short), part(&short.clone().complement()));
        let longer = part(&bound(Constraint::MinLen(3)));
        let shapes: [&dyn Fn(&Schema) -> Schema; 3] = [
            &|part| closed(vec![field("d", part.clone(), true)]),
            &|part| closed(vec![field("d", part.clone(), false)]),
            &|part| Schema::tuple(SeqShape::fixed([part.clone(), json.clone()])),
        ];
        let ask =
            |sub: &Schema, sup: &Schema| sub.subtype_relation_under(sup, &NoLeafRelations, &defs);
        for shape in shapes {
            let whole = shape(&ints);
            let below = |other: &Schema| Schema::union([shape(&one), shape(other)]);
            assert_eq!(ask(&whole, &below(&other)), Relation::Holds);
            assert_ne!(ask(&whole, &below(&longer)), Relation::Holds);
            assert_ne!(ask(&whole, &shape(&one)), Relation::Holds);
            assert_ne!(ask(&whole, &shape(&other)), Relation::Holds);
        }
        // What lies outside a definition's union is asked below the union and the supertype.
        let outside = |set: &Schema| Schema::meet([set.clone(), json.clone().complement()]);
        let by_leaves = |sub: &Schema, sup: &Schema| {
            asked_distributed(|budget| {
                let mut cx = Cx::asked_further(&NoLeafRelations, &defs, budget);
                cx.reads_leaves = true;
                sub.is_subtype_rec(sup, &mut cx)
            })
        };
        assert_eq!(by_leaves(&outside(&ints), &Schema::Str), Relation::Holds);
        assert_ne!(by_leaves(&outside(&lists), &Schema::Str), Relation::Holds);
    }

    // THEORY: lattice-theory
    /// A field is below its split by a set whatever the atoms of the two are: a constant no
    /// oracle kinds and an attribute record are related to nothing, and what the split
    /// leaves cancels, or is read empty with its complements pushed.
    #[test]
    fn a_field_lies_below_its_split_by_atoms_nothing_relates() {
        let x = Schema::attr_record(vec![Attribute {
            name: "x".into(),
            schema: Schema::Int,
        }]);
        let one = Schema::Literal(ConstIx::new(0));
        let even = Schema::refine(Schema::Int, vec![Constraint::MultipleOf(OperandIx::new(0))]);
        let least = Schema::refine(Schema::Int, vec![Constraint::Ge(OperandIx::new(0))]);
        let sized = Schema::refine(Schema::ANYTHING, vec![Constraint::MinLen(1)]);
        let (either, both) = (
            |members: [&Schema; 2]| Schema::union(members.map(Clone::clone)),
            |members: [&Schema; 2]| Schema::meet(members.map(Clone::clone)),
        );
        let not = |schema: &Schema| schema.clone().complement();
        let pairs = [
            (either([&even, &both([&Schema::Float, &x])]), not(&x)),
            (both([&Schema::Bytes, &either([&one, &sized])]), not(&x)),
            (both([&even, &either([&one, &x])]), not(&both([&x, &least]))),
            (either([&Schema::Int, &one]), not(&both([&least, &x]))),
        ];
        let field_of = |part: Schema| closed(vec![field("d", part, true)]);
        for (whole, by) in pairs {
            let split = [both([&whole, &by]), both([&whole, &not(&by)])].map(field_of);
            let answer = field_of(whole.clone()).subtype_relation_under(
                &Schema::union(split),
                &NoLeafRelations,
                &[],
            );
            assert_eq!(answer, Relation::Holds, "{whole:?} by {by:?}");
        }
    }

    // THEORY: lattice-theory
    /// A meet is read by the sets it complements: less a meet, it is below what the members
    /// of that meet leave out between them, and is empty where they leave out nothing. A
    /// predicate may answer its two places apart, so beside itself it cancels nothing.
    #[test]
    fn a_meet_is_read_by_the_meets_it_complements() {
        let list = |item: Schema| Schema::list(SeqShape::homogeneous(item));
        let lists = list(Schema::ANYTHING);
        let short = Schema::refine(lists.clone(), vec![Constraint::MaxLen(1)]);
        let (ints, bools) = (list(Schema::Int), list(Schema::Bool));
        let less = |set: &Schema, parts: [&Schema; 2]| {
            let out = Schema::meet(parts.map(Clone::clone)).complement();
            Members::from([set.clone(), out])
        };
        let ask = |members: &Members, other: &Schema| {
            asked_distributed(|budget| {
                let mut cx = Cx::asked_further(&NoLeafRelations, &[], budget);
                cx.reads_leaves = true;
                a_meet_distributed_below(members, other, &mut cx)
            })
        };
        // Outside `short & list[int]` a list of booleans is not short, being of integers.
        let long = less(&bools, [&short, &ints]);
        assert_eq!(ask(&long, &short.clone().complement()), Relation::Holds);
        assert_ne!(ask(&long, &short), Relation::Holds);
        assert_ne!(
            ask(&less(&ints, [&short, &bools]), &short.clone().complement()),
            Relation::Holds
        );
        let odd = Schema::refine(
            Schema::ANYTHING,
            vec![Constraint::Predicate(PredIx::new(0))],
        );
        let beside = less(&odd, [&odd, &Schema::Int]);
        assert_ne!(ask(&beside, &Schema::Int.complement()), Relation::Holds);
        let sets = less(&Schema::Str, [&Schema::Str, &lists]);
        assert_eq!(ask(&sets, &lists.complement()), Relation::Holds);
    }

    // THEORY: a-record-splits-across-a-union
    /// A record whose key may be absent splits across the one requiring it and the values of
    /// JSON, which hold the objects without it behind a name, and is told from a union that
    /// covers one half alone.
    #[test]
    fn a_record_splits_across_a_union_a_definition_names() {
        let (value, defs) = json();
        let ask =
            |sub: &Schema, sup: &Schema| sub.subtype_relation_under(sup, &NoLeafRelations, &defs);
        let anything = |required| open(vec![field("t", Schema::ANYTHING, required)]);
        let (may, must) = (anything(false), anything(true));
        for beside in [Vec::new(), vec![Schema::Int], vec![list_of(value.clone())]] {
            let with = |set: &Schema| {
                Schema::union(
                    [set.clone(), value.clone()]
                        .into_iter()
                        .chain(beside.clone()),
                )
            };
            assert_eq!(ask(&may, &with(&must)), Relation::Holds, "{beside:?}");
            let (one, other) = (list_of(may.clone()), list_of(with(&must)));
            assert_eq!(ask(&one, &other), Relation::Holds, "lists, {beside:?}");
            assert_eq!(
                ask(&with(&may), &with(&must)),
                Relation::Holds,
                "{beside:?}"
            );
        }
        assert_eq!(
            ask(&may, &Schema::union([must, Schema::Int])),
            Relation::Fails
        );
        let word = open(vec![field("t", Schema::Str, true)]);
        assert_ne!(ask(&may, &Schema::union([word, value])), Relation::Holds);
    }

    // THEORY: a-meet-is-distributed-four-clauses-wide
    /// A guard leaves out every shape of the container it complements, whatever its parts,
    /// and no shape of another kind, nor a schema of no one kind.
    #[test]
    fn a_guard_leaves_out_its_own_kind() {
        let (value, _) = json();
        let dict = Schema::mapping(MapClause {
            key: Schema::ANYTHING,
            value: Schema::ANYTHING,
        });
        let guards = [list_of(Schema::ANYTHING).complement(), dict.complement()];
        let shapes = [list_of(value.clone()), open(vec![field("a", value, true)])];
        for (own, shape) in shapes.iter().enumerate() {
            for (at, guard) in guards.iter().enumerate() {
                assert_eq!(
                    shape.a_guard_leaves_out(guard),
                    own == at,
                    "{shape:?} {guard:?}"
                );
            }
        }
        assert!(!Schema::ANYTHING.a_guard_leaves_out(&guards[0]));
        assert!(!shapes[0].a_guard_leaves_out(&shapes[0]));
        assert!(!shapes[0].a_guard_leaves_out(&shapes[0].clone().complement()));
    }

    /// Past the rules a root question is split first, then asked by its leaves, then put to
    /// the sets whole: the excluded middle a translation writes is proved with no asking
    /// by leaves begun, and two lists of words, which the sets relate whole, by one.
    #[test]
    fn the_readings_past_the_rules_are_asked_in_order() {
        let (value, defs) = json();
        let one = Schema::Literal(ConstIx::new(3));
        let outside = Schema::meet([value.clone(), one.clone().complement()]);
        let either = Schema::union([one, outside]);
        let words =
            |pattern: &str| Schema::refine(Schema::Str, vec![Constraint::Regex(pattern.into())]);
        let few = list_of(words("a|b"));
        let many = list_of(Schema::union([words("a"), words("b")]));
        assert_eq!(
            few.descriptor_contained_in(&many, &Words, &defs),
            Relation::Holds
        );
        for (subject, supertype, askings) in [(&value, &either, 0), (&few, &many, 1)] {
            let budget = Budget::new(DECISION_BUDGET);
            let mut cx = Cx::new(&Words, &defs, &budget);
            assert_eq!(
                subject.is_subtype_rec(supertype, &mut cx),
                Relation::Unknown
            );
            let before = cx.query().max(super::super::QUERIES.with(Cell::get));
            let answer = subject.read_past_the_rules(supertype, &mut cx);
            assert_eq!(answer, Relation::Holds, "{subject:?}");
            let begun = super::super::QUERIES.with(Cell::get) - before;
            assert_eq!(begun, askings, "{subject:?}");
        }
    }

    /// The asking is asked where the subject is made of parts: a scalar's question and a
    /// universe's ask none, nor does any below `nothing`, and the flag is down after
    /// every answer.
    #[test]
    fn the_asking_by_leaves_is_asked_of_a_subject_made_of_parts() {
        let (value, defs) = json();
        let hidden = Schema::refine(
            Schema::ANYTHING,
            vec![Constraint::Predicate(PredIx::new(0))],
        );
        for (subject, asked) in [
            (property(value.clone()), true),
            (list_of(Schema::Int), true),
            (
                length_bounded(list_of(Schema::Int), &[Constraint::MinLen(1)]),
                true,
            ),
            (Schema::Int, false),
            (Schema::ANYTHING, false),
            (
                Schema::refine(Schema::Int, vec![Constraint::MinLen(1)]),
                false,
            ),
        ] {
            let before = super::super::QUERIES.with(Cell::get);
            let answer = subject.asked_by_its_leaves(&hidden, &NoLeafRelations, &defs);
            assert_eq!(answer, Relation::Unknown, "{subject:?}");
            let read = super::super::QUERIES.with(Cell::get) != before;
            assert_eq!(read, asked, "{subject:?}");
            assert_eq!(subject.is_asked_by_its_leaves(&hidden), asked);
            assert!(!subject.is_asked_by_its_leaves(&Schema::Nothing));
            assert!(!DISTRIBUTING.with(Cell::get));
        }
    }

    /// A meet is read without the members another of them is below, one of two equal sets
    /// kept, and only where the asking is the last and nothing is assumed.
    #[test]
    fn a_meet_drops_a_member_another_is_below() {
        let (value, defs) = json();
        let holding = |name| open(vec![field(name, value.clone(), true)]);
        let read = |members: &[Schema], last: bool, assumed: bool| {
            asked_distributed(|budget| {
                let mut cx = Cx::new(&NoLeafRelations, &defs, budget);
                cx.reads_leaves = last;
                if assumed {
                    cx.opening().trail.push((Schema::Int, Schema::Str));
                }
                a_meet_without_what_a_member_implies(members, &mut cx)
            })
        };
        let (a, b) = (holding("a"), holding("b"));
        let beside = [a.clone(), b.clone(), value.clone()];
        let both = Schema::meet([a.clone(), b.clone()]);
        assert_eq!(read(&beside, true, false), Some(both));
        assert_eq!(read(&beside, false, false), None);
        assert_eq!(read(&beside, true, true), None);
        assert_eq!(read(&[a.clone(), b], true, false), None);
        assert_eq!(read(&[value, a.clone()], true, false), Some(a.clone()));
        let spelled = |first: Schema, second: Schema| Schema::Union(vec![first, second].into());
        let (one, other) = (
            spelled(Schema::Int, Schema::Str),
            spelled(Schema::Str, Schema::Int),
        );
        assert_eq!(read(&[one, other.clone()], true, false), Some(other));

        // The meet's emptiness is read so, where no one container is the meet.
        let guard = list_of(Schema::ANYTHING).complement();
        let held = |last: bool| {
            asked_distributed(|budget| {
                let mut cx = Cx::new(&NoLeafRelations, &defs, budget);
                cx.reads_leaves = last;
                let meet = Schema::Intersection([a.clone(), guard.clone()].into());
                assert_eq!(
                    a_meet_as_one_container(&[a.clone(), guard.clone()], &cx),
                    None
                );
                meet.verdict_as_one_container(&mut cx)
            })
        };
        assert_eq!(held(true), Verdict::Inhabited);
        assert_eq!(held(false), Verdict::Unknown);
    }

    // THEORY: a-set-is-a-powerset
    /// Two records of one clause or none read as one hold the dicts both hold, over every
    /// pair of records of two names, two values and a third name neither declares.
    #[test]
    fn two_records_are_the_record_of_their_meet() {
        fn admits(schema: &Schema, value: usize) -> bool {
            match schema {
                Schema::Nothing => false,
                Schema::Literal(constant) => constant.get() == value,
                Schema::Union(members) => members.iter().any(|m| admits(m, value)),
                Schema::Intersection(members) => members.iter().all(|m| admits(m, value)),
                other => panic!("no table: {other:?}"),
            }
        }
        fn holds(record: &Schema, dict: &[(&str, Option<usize>)]) -> bool {
            let Schema::KeyedMap { fields, defaults } = record else {
                panic!("no record: {record:?}")
            };
            dict.iter().all(|&(name, value)| {
                let declared = fields.iter().find(|field| *field.name == *name);
                match (declared, value) {
                    (Some(field), Some(value)) => admits(&field.schema, value),
                    (Some(field), None) => !field.required,
                    (None, Some(value)) => defaults.iter().any(|rest| admits(&rest.value, value)),
                    (None, None) => true,
                }
            })
        }
        let declared = |name: &'static str| {
            let read = (1..4u8).flat_map(move |mask| {
                [true, false].map(|required| vec![field(name, literals_of(mask, 2), required)])
            });
            core::iter::once(Vec::new()).chain(read)
        };
        let records: Vec<Schema> = declared("a")
            .flat_map(|a| declared("b").map(move |b| [a.clone(), b].concat()))
            .filter(|fields| !fields.is_empty())
            .flat_map(|fields| {
                (0..4u8).map(move |mask| {
                    let rest = MapClause {
                        key: Schema::Str,
                        value: literals_of(mask, 2),
                    };
                    let rest = (mask != 0).then_some(rest);
                    Schema::keyed_map(fields.clone(), rest.into_iter().collect())
                })
            })
            .collect();
        let values = [None, Some(0), Some(1)];
        let dicts: Vec<[(&str, Option<usize>); 3]> = values
            .into_iter()
            .flat_map(|a| values.into_iter().map(move |b| (a, b)))
            .flat_map(|(a, b)| values.map(|c| [("a", a), ("b", b), ("c", c)]))
            .collect();
        for (left, right) in records
            .iter()
            .flat_map(|left| records.iter().map(move |right| (left, right)))
        {
            let members = [left.clone(), right.clone()];
            assert_eq!(a_meet_of_containers_as_one(&members, &[], false), None);
            let one = a_meet_of_containers_as_one(&members, &[], true).expect("two records");
            for dict in &dicts {
                assert_eq!(
                    holds(&one, dict),
                    holds(left, dict) && holds(right, dict),
                    "{left:?} and {right:?} on {dict:?}"
                );
            }
        }
        // A clause whose key leaves names out gives a name the other declares no one type.
        let (value, _) = json();
        let beside = |key| {
            let rest = MapClause {
                key,
                value: value.clone(),
            };
            Schema::keyed_map(vec![field("a", Schema::Int, true)], vec![rest])
        };
        let read = |key| {
            let members = [beside(key), open(vec![field("b", Schema::Int, true)])];
            a_meet_of_containers_as_one(&members, &[], true).is_some()
        };
        assert!(read(Schema::Str) && read(Schema::ANYTHING));
        assert!(!read(Schema::Int));
    }

    /// Two records are read as one where the asking is a question's last, and stay the
    /// record the rules read in every other; a record beside a mapping is one in each.
    #[test]
    fn two_records_are_one_in_the_asking_by_leaves_alone() {
        let (value, defs) = json();
        let records = ["a", "b"].map(|name| open(vec![field(name, value.clone(), true)]));
        let beside = [records[0].clone(), open(Vec::new())];
        let read = |members: &[Schema], last: bool| {
            asked_distributed(|budget| {
                let mut cx = Cx::new(&NoLeafRelations, &defs, budget);
                cx.reads_leaves = last;
                a_meet_as_one_container(members, &cx).is_some()
            })
        };
        assert!(read(&records, true) && !read(&records, false));
        assert!(read(&beside, true) && read(&beside, false));
    }
}
