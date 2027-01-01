//! What the shared laws decide, and where each declines.
//!
//! The two laws below `oracle.rs` are read by two callers -- the
//! constructors in `ir.rs` and the emptiness decision -- so their tests sit
//! with the law rather than with either of them. A test in a caller's module holds the caller; these hold the law.

use std::sync::Arc;

use super::*;
use crate::descr::lower::Constants;
use crate::ir::{Attribute, DefIx, Field, MapClause, PredIx, SeqShape};

/// A callback hides behind every container, and the walk that looks for one
/// must enter each.
///
/// `A ∩ ¬A = ∅` is declined for an atom that is not a set, and a predicate
/// nested inside a container makes the whole container one -- so each way a
/// schema holds another is a way the search must descend. The union's other
/// branch is `str`: beside `int`, the union holds every integer whatever the
/// predicate answers, and the kinds a meet may hold read it empty against its
/// complement, where the law is not what decides.
#[test]
fn a_callback_is_found_through_every_container() {
    let predicate = Schema::Refine {
        base: Arc::new(Schema::Int),
        constraints: vec![Constraint::Predicate(PredIx::new(0))].into(),
    };
    let field = |schema: Schema| Field {
        name: "x".into(),
        schema,
        required: true,
    };
    let attribute = |schema: Schema| Attribute {
        name: "x".into(),
        schema,
    };
    let wrappers: [Schema; 11] = [
        predicate.clone(),
        Schema::set(predicate.clone()),
        Schema::frozen_set(predicate.clone()),
        Schema::Complement(Arc::new(predicate.clone())),
        Schema::union([predicate.clone(), Schema::Str]),
        Schema::list(SeqShape::fixed([predicate.clone()])),
        Schema::list(SeqShape::homogeneous(predicate.clone())),
        Schema::KeyedMap {
            fields: vec![field(predicate.clone())].into(),
            defaults: Vec::new().into(),
        },
        Schema::KeyedMap {
            fields: Vec::new().into(),
            defaults: vec![MapClause {
                key: Schema::Str,
                value: predicate.clone(),
            }]
            .into(),
        },
        Schema::KeyedMap {
            fields: Vec::new().into(),
            defaults: vec![MapClause {
                key: predicate.clone(),
                value: Schema::Str,
            }]
            .into(),
        },
        Schema::AttrRecord {
            fields: vec![attribute(predicate.clone())].into(),
        },
    ];
    for wrapper in wrappers {
        assert!(
            !denotes_a_set_within(&wrapper, &NoLeafRelations, &[]),
            "a predicate inside {wrapper:?} is still a predicate"
        );
        let meet = Schema::Intersection(
            vec![
                wrapper.clone(),
                Schema::Complement(Arc::new(wrapper.clone())),
            ]
            .into(),
        );
        assert!(
            !meet.is_empty_under(&[]),
            "so the law must decline {wrapper:?}"
        );
    }

    // Without one, the same shapes are sets and the law still decides.
    let plain = Schema::set(Schema::Int);
    assert!(denotes_a_set_within(&plain, &NoLeafRelations, &[]));
    assert!(
        Schema::Intersection(vec![plain.clone(), Schema::Complement(Arc::new(plain))].into())
            .is_empty_under(&[])
    );
}

/// An oracle that reports every atom it is asked about as a set, standing
/// for the bindings' answer about a pure class.
///
/// Defined here because it is a double for *this* trait: every test that needs
/// a core which can answer about a class needs this one, and a second copy
/// beside the decision tests would be two doubles that could drift apart.
pub(crate) struct Pure;

impl Constants for Pure {}

impl LeafRelations for Pure {
    fn leaf_subtype(&self, _sub: &Schema, _sup: &Schema) -> Option<bool> {
        None
    }

    fn atom_denotes_a_set(&self, _atom: &Schema) -> Option<bool> {
        Some(true)
    }

    /// And every attribute a record asks about as one a plain class leaves
    /// free: its instances carry a dictionary, and it defines no such name.
    fn attribute_reach(&self, _class: ClassIx, _name: &str) -> Option<Reach> {
        Some(Reach::Anything)
    }
}

/// A reference is refused by the fold whatever it stands for. The law asks
/// `A` twice, and a back edge is not a set until it is unfolded -- which the
/// syntactic fold does not do, and which a self-reference has not yet been
/// resolved enough to allow.
#[test]
fn a_reference_is_not_a_set_the_fold_may_cancel() {
    for reference in [Schema::Ref(DefIx::new(0)), Schema::SelfRef(0)] {
        assert!(
            !denotes_a_set_within(&reference, &NoLeafRelations, &[]),
            "{reference:?}"
        );
        // Nested, so a reference reached through a constructor refuses too.
        let nested = Schema::set(reference.clone());
        assert!(!denotes_a_set_within(&nested, &NoLeafRelations, &[]));
        // And the constructors decline the two canceling laws for it.
        let not = |s: Schema| Schema::Complement(Arc::new(s));
        assert_ne!(
            Schema::union([reference.clone(), not(reference.clone())]),
            Schema::ANYTHING
        );
        assert_ne!(
            Schema::meet([reference.clone(), not(reference)]),
            Schema::Nothing
        );
    }
}

// THEORY: lattice-theory, guarded-recursion
/// A reference the definitions resolve is read, and read at its fixpoint.
///
/// The fold refuses a bare reference because a callback may hide behind a
/// body it does not hold. Given the body it walks in, and the reference it
/// meets again *inside* that body is assumed to be a set -- the greatest
/// fixpoint, and the only reading that terminates. Both halves are here
/// because each is a separate line of the walk: the resolution, and the
/// revisit.
///
/// Without this the walk's recursive half would run in production -- the
/// constructors pass their definitions -- and in no test, so the reading the
/// doc comment states would be held by nothing.
#[test]
fn a_reference_the_definitions_resolve_is_read_at_its_fixpoint() {
    // `t = int | list[t]`: the body names the reference, so the walk reaches
    // it twice and the second meeting is the one the fixpoint reading is for.
    let reference = Schema::Ref(DefIx::new(0));
    let definitions = [Schema::union([
        Schema::Int,
        Schema::list(SeqShape::homogeneous(reference.clone())),
    ])];

    assert!(
        !denotes_a_set_within(&reference, &NoLeafRelations, &[]),
        "a body not in hand may hide a callback"
    );
    assert!(
        denotes_a_set_within(&reference, &NoLeafRelations, &definitions),
        "the body holds no callback, and the back edge is a set by assumption"
    );

    // And the law the reading serves: the constructors cancel a fixpoint
    // against its own complement exactly where they can read one.
    let not = |schema: Schema| Schema::Complement(Arc::new(schema));
    assert_eq!(
        Schema::union_within([reference.clone(), not(reference.clone())], &definitions),
        Schema::ANYTHING
    );
    assert_eq!(
        Schema::meet_within([reference.clone(), not(reference.clone())], &definitions),
        Schema::Nothing
    );
    // The same two without the table decline, which is what makes the pair
    // above a statement about the definitions rather than about the spelling.
    assert_ne!(
        Schema::union([reference.clone(), not(reference)]),
        Schema::ANYTHING
    );
}

// THEORY: lattice-theory
/// A callback inside a resolved body is found through the reference.
///
/// The companion to the test above, and what stops it from being a walk that
/// answers `true` for every table: the descent has to *read* the body it
/// resolved, so a predicate one branch in refuses the whole fixpoint.
#[test]
fn a_callback_inside_a_resolved_body_refuses_the_reference() {
    let reference = Schema::Ref(DefIx::new(0));
    let predicate = Schema::Refine {
        base: Arc::new(Schema::Int),
        constraints: vec![Constraint::Predicate(PredIx::new(0))].into(),
    };
    let definitions = [Schema::union([
        predicate,
        Schema::list(SeqShape::homogeneous(reference.clone())),
    ])];

    assert!(!denotes_a_set_within(
        &reference,
        &NoLeafRelations,
        &definitions
    ));
    let not = |schema: Schema| Schema::Complement(Arc::new(schema));
    assert_ne!(
        Schema::union_within([reference.clone(), not(reference)], &definitions),
        Schema::ANYTHING
    );
}

/// A class is referred to the oracle, and a core with none declines it.
///
/// The default answers nothing, which is what makes an unwired core
/// conservative rather than wrong: `Instance ∩ ¬Instance` is not decided
/// empty until the bindings say the class is pure.
#[test]
fn a_class_without_an_oracle_is_not_a_set() {
    let class = Schema::Instance(ClassIx::new(0));
    assert_eq!(NoLeafRelations.atom_denotes_a_set(&class), None);
    assert!(!denotes_a_set_within(&class, &NoLeafRelations, &[]));

    assert!(denotes_a_set_within(&class, &Pure, &[]));
}

/// The default oracle answers no question, which is what makes it sound.
///
/// `NoLeafRelations` is the core's own, and every question it declines is one
/// the rules have to stay conservative about. A default that answered would be
/// a claim about values the core cannot see -- which class holds an instance,
/// how two constants compare, whether one step divides another -- so the
/// declining is the contract rather than an omission.
///
/// Held for each question, because a new one is added by writing a default and
/// a body that answers it, and the body is the half a reviewer reads.
#[test]
fn the_default_oracle_declines_every_question() {
    use crate::ir::{ClassIx, ConstIx};

    let oracle = NoLeafRelations;
    let one = OperandIx::new(0);
    let two = OperandIx::new(1);

    assert_eq!(oracle.leaf_subtype(&Schema::Int, &Schema::Int), None);
    assert_eq!(oracle.compare(one, two), None);
    assert_eq!(oracle.divides(one, two), None);
    assert_eq!(oracle.no_int_between(one, true, two, true), None);
    assert_eq!(oracle.atom_denotes_a_set(&Schema::Int), None);
    assert_eq!(
        oracle.literal_sets_disjoint(&[ConstIx::new(0)], &[ConstIx::new(1)]),
        None
    );
    assert_eq!(
        oracle.literals_disjoint(ConstIx::new(0), ConstIx::new(1)),
        None
    );
    assert_eq!(
        [false, true].map(|booleans| oracle.literals_counted_apart(&[ConstIx::new(0)], booleans)),
        [0, 2]
    );
    assert_eq!(
        oracle.literals_paired(&[ConstIx::new(0)], &[ConstIx::new(1)]),
        None
    );
    assert_eq!(oracle.literal_kind(ConstIx::new(0)), None);
    assert!(!oracle.holds_a_value_of_its_bounds(&Schema::Int, None));
    assert!(!oracle.literal_of_no_kind(ConstIx::new(0)));
    assert_eq!(oracle.operand_kind(one), None);
    assert_eq!(oracle.class_admits_kind(ClassIx::new(0), Kind::Int), None);
    assert_eq!(
        oracle.direct_instance_of_kind(ClassIx::new(0), Kind::Int),
        None
    );
    assert_eq!(oracle.kind_derives_from(Kind::Int, ClassIx::new(0)), None);
    assert!(!oracle.constant_is_alone(ConstIx::new(0)));
    assert!(!oracle.equal_values_read_alike(ConstIx::new(0)));
    assert!(!oracle.answers_equal_values_alike(one));
    assert_eq!(oracle.strings_admitted(&Schema::Str, &["a"]), None);
}

/// The default answers what an attribute of a direct instance can be from the
/// snapshot the oracle gives, so an oracle that reads its classes once answers
/// both deciders alike; one that gives no snapshot answers nothing.
#[test]
fn the_attribute_question_reads_the_snapshot_by_default() {
    use crate::descr::classes::{Attributes, Class, Hook};

    struct Snapshots;
    impl Constants for Snapshots {
        fn class(&self, index: ClassIx) -> Option<Class> {
            (index.get() == 0)
                .then(|| Class::plain(0).carrying(Arc::new(Attributes::new(false, Hook::Neither))))
        }
    }
    impl LeafRelations for Snapshots {
        fn leaf_subtype(&self, _sub: &Schema, _sup: &Schema) -> Option<bool> {
            None
        }
    }

    assert_eq!(
        Snapshots.attribute_reach(ClassIx::new(0), "x"),
        Some(Reach::Missing)
    );
    assert_eq!(Snapshots.attribute_reach(ClassIx::new(1), "x"), None);
}
