use std::sync::Arc;

use super::*;
use crate::carries::{
    Carries, OrderGroup, StepGroup, carries_division, carries_length, carries_order,
};
use crate::decision::{DECISION_BUDGET, LeafRelations, NoLeafRelations};
use crate::descr::Descr;
use crate::descr::budget;
use crate::descr::classes::{Attributes, Class, Hook, Member};
use crate::descr::lower::{Constants, Operand, lower, lower_widened};
use crate::descr::symbolic::Guard;
use crate::ir::{Atom, Clauses, Polarity};
use crate::kind::Kind;
use crate::verdict::Relation;
use proptest::prelude::*;

/// A small schema generator: atoms combined by union, intersection, and
/// complement. Pool indices are arbitrary but consistent across a value.
fn schema() -> impl Strategy<Value = Schema> {
    let atom = prop_oneof![
        Just(Schema::ANYTHING),
        Just(Schema::Nothing),
        Just(Schema::ANY),
        Just(Schema::NoneType),
        Just(Schema::Bool),
        Just(Schema::Int),
        Just(Schema::Float),
        Just(Schema::Str),
        Just(Schema::Bytes),
        Just(Schema::Literal(ConstIx::new(0))),
        Just(Schema::Instance(ClassIx::new(1))),
    ];
    atom.prop_recursive(4, 24, 3, |inner| {
        prop_oneof![
            proptest::collection::vec(inner.clone(), 1..4).prop_map(|m| Schema::Union(m.into())),
            proptest::collection::vec(inner.clone(), 1..4)
                .prop_map(|m| Schema::Intersection(m.into())),
            inner.prop_map(|s| Schema::Complement(Arc::new(s))),
        ]
    })
}

/// [`schema`]'s draw over the atoms construction reads as sets: every one but
/// the class, whose `isinstance` hook construction cannot see. Drawn rather
/// than filtered from [`schema`], which a class reaches in about one draw in
/// six -- past the rejects a run of the nightly's case count allows.
///
/// The attribute record, the bound, the length and the step are drawn beside
/// the literal because the trust base reads each as a set, a value's answer to
/// it being a fact about the value (`docs/explanation/soundness.md`), and construction
/// folds each with its complement on that ground alone.
fn set_schema() -> impl Strategy<Value = Schema> {
    let atom = prop_oneof![
        Just(Schema::ANYTHING),
        Just(Schema::Nothing),
        Just(Schema::ANY),
        Just(Schema::NoneType),
        Just(Schema::Bool),
        Just(Schema::Int),
        Just(Schema::Float),
        Just(Schema::Str),
        Just(Schema::Bytes),
        Just(Schema::Literal(ConstIx::new(0))),
        Just(Schema::attr_record(vec![Attribute {
            name: "x".into(),
            schema: Schema::Int,
        }])),
        Just(Schema::refine(
            Schema::Int,
            vec![Constraint::Ge(OperandIx::new(0))]
        )),
        Just(Schema::refine(
            Schema::ANYTHING,
            vec![Constraint::MinLen(1)]
        )),
        Just(Schema::refine(
            Schema::Int,
            vec![Constraint::MultipleOf(OperandIx::new(0))]
        )),
    ];
    atom.prop_recursive(4, 24, 3, |inner| {
        prop_oneof![
            proptest::collection::vec(inner.clone(), 1..4).prop_map(|m| Schema::Union(m.into())),
            proptest::collection::vec(inner.clone(), 1..4)
                .prop_map(|m| Schema::Intersection(m.into())),
            inner.prop_map(|s| Schema::Complement(Arc::new(s))),
        ]
    })
}

/// A set with no value that no rule proves empty.
///
/// Two sequences of one position each whose positions share no value. Every
/// rule that reads a meet reads its members, and none reads two shapes for the
/// values they hold *together*, so proving this empty takes the descriptor --
/// which is the whole point: a refutation is read against the subject's own
/// emptiness, and the reading that cannot see this one is the reading a law
/// must attack.
///
/// Named rather than waited for. The generators draw every piece of it, and the
/// laws holding the two deciders to one answer can run many times without
/// drawing the combination.
fn without_a_value() -> impl Strategy<Value = Schema> {
    (0usize..2).prop_map(|which| {
        let sides = [Schema::Int, Schema::Str];
        Schema::Intersection(
            (0..sides.len())
                .map(|i| Schema::tuple(SeqShape::fixed([sides[(i + which) % sides.len()].clone()])))
                .collect::<Vec<_>>()
                .into(),
        )
    })
}

/// The containers that carry an element's refutation up to their own, each as
/// a rule that wraps one schema.
///
/// A list and a set take any number of elements, a tuple repeats one, and a
/// record's optional field need not be there -- so each of these holds a value
/// (the empty one) whatever the schema inside it admits. That is what makes
/// them the shapes where a refutation about the part says nothing about the
/// whole.
fn carriers() -> Vec<fn(Schema) -> Schema> {
    vec![
        |s| Schema::list(SeqShape::homogeneous(s)),
        |s| Schema::tuple(SeqShape::homogeneous(s)),
        Schema::set,
        |s| {
            Schema::record(
                vec![Field {
                    name: "k".into(),
                    schema: s,
                    required: false,
                }],
                Openness::Closed,
            )
        },
    ]
}

/// The Boolean fragment with the shapes a *rule* reads: sequences by arity, and
/// the length-bounded refinements that denote the same sets a different way.
///
/// [`schema`] is the corpus the laws above are written over, and it reaches no
/// rule that looks at a shape. That is where the two deciders can disagree: an
/// arm reducing a refinement to its base can answer a refutation it has no
/// grounds for -- a list of at most zero elements is the empty list, and its
/// base is nowhere near it -- and no pair drawn from atoms and connectives would
/// show it. The laws are left over the fragment they were written for, because
/// their claim is structural equality of the normal form construction builds
/// and a sequence is ordered into a normal form differently; the claim here is
/// about answers.
fn shaped_schema() -> impl Strategy<Value = Schema> {
    let atom = prop_oneof![
        Just(Schema::ANYTHING),
        Just(Schema::Nothing),
        Just(Schema::NoneType),
        Just(Schema::Bool),
        Just(Schema::Int),
        Just(Schema::Str),
        // The two atoms only an oracle can read: a class, and a constant. The
        // corpus reached neither, so every property over it asked its question
        // where nothing could be looked up.
        (0usize..3).prop_map(|i| Schema::Instance(ClassIx::new(i))),
        (0usize..4).prop_map(|i| Schema::Literal(ConstIx::new(i))),
    ];
    // A table of codes: a union of nothing but literals, in the canonical order
    // its constructor leaves it in, which is the shape read as a *set* rather
    // than walked as a list. Built through `Schema::union` and not the variant,
    // so what the rule is asked about is what a frontend builds; the raw unions
    // below stay raw, and a rule that reads an unordered list as a set would
    // answer one of the two wrongly.
    let table = proptest::collection::vec(0usize..4, 1..5).prop_map(|indices| {
        Schema::union(
            indices
                .into_iter()
                .map(|i| Schema::Literal(ConstIx::new(i))),
        )
    });
    let atom = prop_oneof![atom, table];
    let atom = prop_oneof![9 => atom, 1 => without_a_value()];
    atom.prop_recursive(3, 24, 3, |inner| {
        prop_oneof![
            proptest::collection::vec(inner.clone(), 1..3).prop_map(|m| Schema::Union(m.into())),
            proptest::collection::vec(inner.clone(), 1..3)
                .prop_map(|m| Schema::Intersection(m.into())),
            inner.clone().prop_map(|s| Schema::Complement(Arc::new(s))),
            inner
                .clone()
                .prop_map(|s| Schema::list(SeqShape::homogeneous(s))),
            proptest::collection::vec(inner.clone(), 0..3)
                .prop_map(|e| Schema::list(SeqShape::fixed(e))),
            (inner.clone(), 0usize..3, proptest::bool::ANY).prop_map(|(s, n, upper)| {
                let bound = if upper {
                    Constraint::MaxLen(n)
                } else {
                    Constraint::MinLen(n)
                };
                Schema::refine(Schema::list(SeqShape::homogeneous(s)), vec![bound])
            }),
            // A closed record over the same elements, with each field required
            // or not. A record refutes by a key one side requires and the other
            // does not carry, which is a mismatch like an arity: the same claim
            // as the sequences above, reached by a different rule, and the
            // corpus reaches both since both are believed.
            proptest::collection::vec((inner, proptest::bool::ANY), 0..3).prop_map(|fields| {
                Schema::record(
                    fields
                        .into_iter()
                        .enumerate()
                        .map(|(i, (schema, required))| Field {
                            name: format!("f{i}").into(),
                            schema,
                            required,
                        })
                        .collect(),
                    Openness::Closed,
                )
            }),
        ]
    })
}

/// Whether a direct instance of corpus class `class` can hold any value under
/// `name`, written from the class's description on [`CorpusOracle`] rather
/// than read through [`Attributes`]: the second opinion a refutation about a
/// class and its record is checked against.
fn corpus_carries(class: usize, name: &str) -> bool {
    match (class, name) {
        // A value fixed on the class, with no dictionary to replace it, and a
        // property: what either holds is not a thing to stand a value on.
        (3 | 4, "f1") => false,
        // No dictionary: a slot holds what is assigned to it, and a name
        // nothing defines is never there.
        (3, name) => name == "f0",
        // A dictionary, which replaces a value defined on the class.
        _ => true,
    }
}

/// A corpus class met with a record over some of the names `f0` to `f2`: the
/// shape a dataclass lowers to, and the one a record meets a class in.
fn class_with_record() -> impl Strategy<Value = (usize, Vec<Attribute>)> {
    let schema = prop_oneof![
        Just(Schema::Int),
        Just(Schema::Str),
        Just(Schema::ANYTHING),
        Just(Schema::Nothing),
    ];
    (
        0usize..5,
        proptest::collection::vec(proptest::option::of(schema), 3),
    )
        .prop_map(|(class, drawn)| {
            let fields = drawn
                .into_iter()
                .enumerate()
                .filter_map(|(i, schema)| {
                    schema.map(|schema| Attribute {
                        name: format!("f{i}").into(),
                        schema,
                    })
                })
                .collect();
            (class, fields)
        })
}

/// A small, self-consistent oracle: five classes and three constants.
///
/// Every property in this file that compares the two deciders runs with no
/// oracle, and an oracle is the only place the core learns anything about
/// Python -- where a class becomes a kind, a constant becomes a value, and two
/// literals become disjoint or not. So the one question this pair of properties
/// exists to ask, whether the rules and the set representation ever contradict
/// each other, would be asked only where neither of them can look anything up.
///
/// The two halves are consistent *by construction* rather than by agreement
/// between hand-written tables: `leaf_subtype` answers about a pair of
/// instances with `Class::derives_from`, which is the same relation the set
/// representation reads out of [`Constants::class`]. An oracle whose halves
/// disagreed would fail these properties by itself and say nothing about the
/// deciders, which is the trap a throwaway oracle in this tree fell into.
///
/// Class 0 derives from class 1 and neither lays down a layout; class 2 lays
/// one down and confines its instances to the tuple kind, which is the shape a
/// class deriving from a builtin has. Classes 3 and 4 are plain and say what a
/// direct instance carries, which [`corpus_carries`] spells out by hand: 3's
/// instances have no dictionary, a slot `f0` and a value `f1` fixed on the
/// class; 4's have one, a value `f0` on the class and a property `f1`. Constant
/// 3 repeats constant 0's value, so an index and a value are two things here.
struct CorpusOracle;

impl CorpusOracle {
    fn class_at(index: ClassIx) -> Option<Class> {
        let base = Class::plain(1);
        match index.get() {
            0 => Some(Class::new(0, None, &[base])),
            1 => Some(base),
            2 => Some(Class::laid_out(2, 9).of_kind(Kind::Tuple)),
            3 => {
                let mut closed = Attributes::new(false, Hook::Neither);
                closed.define("f0", Member::Slot);
                closed.define("f1", Member::Plain);
                Some(Class::plain(3).carrying(Arc::new(closed)))
            }
            4 => {
                let mut defining = Attributes::new(true, Hook::Neither);
                defining.define("f0", Member::Plain);
                defining.define("f1", Member::Descriptor);
                Some(Class::plain(4).carrying(Arc::new(defining)))
            }
            _ => None,
        }
    }
}

impl Constants for CorpusOracle {
    fn constant(&self, index: ConstIx) -> Option<Operand> {
        match index.get() {
            // Index 3 repeats index 0's value. A pool whose every index holds
            // a different value cannot tell a rule that reads a set of
            // *indices* from one that reads a set of values, and telling those
            // apart is what a literal oracle is for.
            0 | 3 => Some(Operand::Integer(0)),
            1 => Some(Operand::Integer(1)),
            2 => Some(Operand::Word(b"a".to_vec(), Kind::Str)),
            _ => None,
        }
    }

    fn operand(&self, index: OperandIx) -> Option<Operand> {
        self.constant(ConstIx::new(index.get()))
    }

    fn class(&self, index: ClassIx) -> Option<Class> {
        Self::class_at(index)
    }
}

impl LeafRelations for CorpusOracle {
    fn leaf_subtype(&self, sub: &Schema, sup: &Schema) -> Option<bool> {
        match (sub, sup) {
            (Schema::Instance(a), Schema::Instance(b)) => {
                Some(Self::class_at(*a)?.derives_from(&Self::class_at(*b)?))
            }
            _ => None,
        }
    }

    /// Each of the three classes is one the bindings would read: a plain
    /// metaclass, so `isinstance` answers from the hierarchy. An index past
    /// them names no class, and declines.
    fn atom_denotes_a_set(&self, atom: &Schema) -> Option<bool> {
        match atom {
            Schema::Instance(index) => Some(CorpusOracle::class_at(*index).is_some()),
            _ => None,
        }
    }

    fn literal_kind(&self, constant: ConstIx) -> Option<Kind> {
        Some(match self.constant(constant)? {
            Operand::Integer(_) => Kind::Int,
            Operand::Word(_, kind) => kind,
            _ => return None,
        })
    }

    fn literals_disjoint(&self, left: ConstIx, right: ConstIx) -> Option<bool> {
        Some(self.constant(left)? != self.constant(right)?)
    }

    /// The pool's two integers are the ones `==` joins to the booleans.
    fn literals_counted_apart(&self, constants: &[ConstIx], booleans: bool) -> usize {
        let named = |index: usize| {
            constants
                .iter()
                .any(|constant| self.constant(*constant) == self.constant(ConstIx::new(index)))
        };
        let numbers = [0, 1].iter().filter(|index| booleans || named(**index));
        numbers.count() + usize::from(named(2))
    }

    /// The same relation over two sets, which is the form the finite-set rule
    /// asks it in. Answered here rather than left to the default so that rule's
    /// *refutation* is under the properties below: an oracle that declines it
    /// leaves the rule proving and never refuting, and the agreement between
    /// the two deciders would be held over half of what the rule does.
    fn literal_sets_disjoint(&self, left: &[ConstIx], right: &[ConstIx]) -> Option<bool> {
        let read = |set: &[ConstIx]| {
            set.iter()
                .map(|index| self.constant(*index))
                .collect::<Option<Vec<_>>>()
        };
        let (left, right) = (read(left)?, read(right)?);
        Some(!left.iter().any(|value| right.contains(value)))
    }

    /// The pairs form of the same relation, which two tagged unions ask, so
    /// the reading at their tag is under the properties too.
    fn literals_paired(&self, left: &[ConstIx], right: &[ConstIx]) -> Option<Vec<(usize, usize)>> {
        let read = |set: &[ConstIx]| {
            set.iter()
                .map(|index| self.constant(*index))
                .collect::<Option<Vec<_>>>()
        };
        let (left, right) = (read(left)?, read(right)?);
        Some(
            left.iter()
                .enumerate()
                .flat_map(|(at, value)| {
                    right
                        .iter()
                        .enumerate()
                        .filter(move |(_, other)| *other == value)
                        .map(move |(other, _)| (at, other))
                })
                .collect(),
        )
    }
}

fn union(a: Schema, b: Schema) -> Schema {
    Schema::Union(vec![a, b].into())
}
fn intersection(a: Schema, b: Schema) -> Schema {
    Schema::Intersection(vec![a, b].into())
}
fn not(a: Schema) -> Schema {
    Schema::Complement(Arc::new(a))
}

/// The schema `raw` spells, built the way a caller builds one: every join,
/// meet, complement and refinement through its constructor, so the folds
/// construction applies -- flattening, the bounds, order and repeats, a
/// complement and its double, a member beside its own complement -- are applied
/// at every level. The three builders above leave a term as written, so a law
/// comparing two built forms is a law of the constructors.
fn built(raw: &Schema) -> Schema {
    match raw {
        Schema::Union(members) => Schema::union(members.iter().map(built)),
        Schema::Intersection(members) => Schema::meet(members.iter().map(built)),
        Schema::Complement(inner) => built(inner).complement(),
        Schema::Refine { base, constraints } => Schema::refine(built(base), constraints.to_vec()),
        _ => raw.map_children(&built),
    }
}

/// One representative value per distinguishable scalar region. The five
/// container kinds and `OTHER` are indistinguishable to a scalar schema (no
/// scalar atom touches them, and a complement includes them together), so a
/// single `Other` sample stands for that whole class.
#[derive(Clone, Copy)]
enum Sample {
    None,
    Bool,
    Int,
    Float,
    Str,
    Bytes,
    Other,
}

const SAMPLES: [Sample; 7] = [
    Sample::None,
    Sample::Bool,
    Sample::Int,
    Sample::Float,
    Sample::Str,
    Sample::Bytes,
    Sample::Other,
];

/// A reference membership predicate for the scalar fragment, independent of
/// the region-set decision under test, used as its oracle.
fn member(schema: &Schema, value: Sample) -> bool {
    match schema {
        Schema::Anything(_) => true,
        Schema::Nothing => false,
        Schema::NoneType => matches!(value, Sample::None),
        Schema::Bool => matches!(value, Sample::Bool),
        Schema::Int => matches!(value, Sample::Bool | Sample::Int), // bool ⊆ int
        Schema::Float => matches!(value, Sample::Float),
        Schema::Str => matches!(value, Sample::Str),
        Schema::Bytes => matches!(value, Sample::Bytes),
        Schema::Union(members) => members.iter().any(|m| member(m, value)),
        Schema::Intersection(members) => members.iter().all(|m| member(m, value)),
        Schema::Complement(inner) => !member(inner, value),
        other => unreachable!("oracle is scalar-only, got {other:?}"),
    }
}

/// A generator over the scalar-decidable fragment: scalar atoms combined by
/// union, intersection, and complement.
fn scalar_schema() -> impl Strategy<Value = Schema> {
    let atom = prop_oneof![
        Just(Schema::ANYTHING),
        Just(Schema::Nothing),
        Just(Schema::NoneType),
        Just(Schema::Bool),
        Just(Schema::Int),
        Just(Schema::Float),
        Just(Schema::Str),
        Just(Schema::Bytes),
    ];
    atom.prop_recursive(4, 24, 3, |inner| {
        prop_oneof![
            proptest::collection::vec(inner.clone(), 1..4).prop_map(|m| Schema::Union(m.into())),
            proptest::collection::vec(inner.clone(), 1..4)
                .prop_map(|m| Schema::Intersection(m.into())),
            inner.prop_map(|s| Schema::Complement(Arc::new(s))),
        ]
    })
}

#[test]
fn decides_scalar_emptiness_subtyping_and_equivalence() {
    // Multi-way emptiness the pairwise checks cannot reach.
    assert!(
        Schema::Intersection(vec![Schema::Int, not(Schema::Bool), not(Schema::Int)].into())
            .is_empty()
    );
    assert!(
        Schema::Intersection(
            vec![
                Schema::Union(vec![Schema::Int, Schema::Str].into()),
                not(Schema::Int),
                not(Schema::Str),
            ]
            .into()
        )
        .is_empty()
    );
    assert!(!Schema::Intersection(vec![Schema::Int, not(Schema::Bool)].into()).is_empty());
    // Subtyping, with bool ⊆ int.
    assert!(Schema::Bool.is_subtype_of(&Schema::Int));
    assert!(!Schema::Int.is_subtype_of(&Schema::Bool));
    assert!(!Schema::Float.is_subtype_of(&Schema::Int));
    // Equivalence between structurally different schemas: bool ∪ int = int.
    assert!(Schema::Union(vec![Schema::Bool, Schema::Int].into()).is_equivalent(&Schema::Int));
}

#[test]
fn is_empty_and_subtype_are_sound_off_the_scalar_fragment() {
    // Non-scalar leaves are never decided empty.
    assert!(!Schema::Literal(ConstIx::new(0)).is_empty());
    assert!(!Schema::Instance(ClassIx::new(0)).is_empty());
    assert!(!Schema::set(Schema::Int).is_empty());
    assert!(!Schema::list(SeqShape::homogeneous(Schema::Int)).is_empty());
    // A scalar mixed with a non-scalar leaf is undecidable here, so it is
    // never claimed empty (an instance could subclass the scalar's type).
    assert!(
        !Schema::Intersection(vec![Schema::Int, Schema::Instance(ClassIx::new(0))].into())
            .is_empty()
    );
    // Subtyping off the fragment is reflexive only.
    assert!(Schema::Instance(ClassIx::new(0)).is_subtype_of(&Schema::Instance(ClassIx::new(0))));
    assert!(!Schema::Instance(ClassIx::new(0)).is_subtype_of(&Schema::Instance(ClassIx::new(1))));
}

#[test]
fn decides_structural_container_emptiness() {
    // A fixed sequence with an impossible element matches no sequence.
    let empty_pair = Schema::tuple(SeqShape::fixed([Schema::Int, Schema::Nothing]));
    assert!(empty_pair.is_empty());
    // A list or tuple that admits the empty sequence is never empty.
    assert!(!Schema::list(SeqShape::homogeneous(Schema::Nothing)).is_empty());
    assert!(!Schema::tuple(SeqShape::fixed([Schema::Int])).is_empty());
    // A set or frozenset is never empty: the empty collection is a member.
    assert!(!Schema::set(Schema::Nothing).is_empty());
    assert!(!Schema::frozen_set(Schema::Nothing).is_empty());
    // A keyed map is empty exactly when a required field is impossible.
    let field = |required| Field {
        name: "x".into(),
        schema: Schema::Nothing,
        required,
    };
    assert!(
        Schema::KeyedMap {
            fields: vec![field(true)].into(),
            defaults: Vec::new().into(),
        }
        .is_empty()
    );
    assert!(
        !Schema::KeyedMap {
            fields: vec![field(false)].into(),
            defaults: Vec::new().into(),
        }
        .is_empty()
    );
    // A union is empty only when every member is.
    assert!(Schema::Union(vec![Schema::Nothing, empty_pair.clone()].into()).is_empty());
    assert!(!Schema::Union(vec![Schema::Int, empty_pair].into()).is_empty());
}

#[test]
fn decides_structural_subtyping_between_containers() {
    let set = |s| Schema::set(s);
    let frozenset = |s| Schema::frozen_set(s);
    // Sets and frozensets reduce to element inclusion (bool ⊆ int).
    assert!(set(Schema::Bool).is_subtype_of(&set(Schema::Int)));
    assert!(!set(Schema::Int).is_subtype_of(&set(Schema::Bool)));
    assert!(frozenset(Schema::Bool).is_subtype_of(&frozenset(Schema::Int)));
    // Different container kinds are never subtypes.
    assert!(!set(Schema::Int).is_subtype_of(&frozenset(Schema::Int)));
    // Homogeneous sequences: list[bool] ⊆ list[int], not list[int] ⊆ list[str].
    let list = |r| Schema::list(r);
    let tuple = |r| Schema::tuple(r);
    assert!(
        list(SeqShape::homogeneous(Schema::Bool))
            .is_subtype_of(&list(SeqShape::homogeneous(Schema::Int)))
    );
    assert!(
        !list(SeqShape::homogeneous(Schema::Int))
            .is_subtype_of(&list(SeqShape::homogeneous(Schema::Str)))
    );
    // Fixed sequences compare pointwise; a tuple is not a list.
    assert!(
        tuple(SeqShape::fixed([Schema::Bool, Schema::Str]))
            .is_subtype_of(&tuple(SeqShape::fixed([Schema::Int, Schema::Str])))
    );
    assert!(
        !tuple(SeqShape::fixed([Schema::Int]))
            .is_subtype_of(&list(SeqShape::homogeneous(Schema::Int)))
    );
    // A fixed list is a subtype of a homogeneous list when each element is.
    assert!(
        list(SeqShape::fixed([Schema::Bool, Schema::Int]))
            .is_subtype_of(&list(SeqShape::homogeneous(Schema::Int)))
    );
    // Equivalence between structurally different container schemas.
    assert!(
        set(Schema::Union(vec![Schema::Bool, Schema::Int].into())).is_equivalent(&set(Schema::Int))
    );
}

#[test]
fn decides_record_and_mapping_subtyping() {
    let field = |name: &str, schema, required| Field {
        name: name.into(),
        schema,
        required,
    };
    let record = |fields| Schema::KeyedMap {
        fields,
        defaults: Vec::new().into(),
    };
    let mapping = |k, v| Schema::KeyedMap {
        fields: Vec::new().into(),
        defaults: vec![MapClause { key: k, value: v }].into(),
    };

    // Width: a closed record with fewer keys is a subtype of one with more.
    let narrow = record(vec![field("x", Schema::Int, true)].into());
    let wide = record(
        vec![
            field("x", Schema::Int, true),
            field("y", Schema::Str, false),
        ]
        .into(),
    );
    assert!(narrow.is_subtype_of(&wide));
    assert!(!wide.is_subtype_of(&narrow)); // wide admits key y; narrow (closed) forbids it
    // Depth: shared field schemas covary (bool ⊆ int).
    assert!(
        record(vec![field("x", Schema::Bool, true)].into())
            .is_subtype_of(&record(vec![field("x", Schema::Int, true)].into()))
    );
    // Required: a field the supertype requires must be required in the subtype.
    let required = record(vec![field("x", Schema::Int, true)].into());
    let optional = record(vec![field("x", Schema::Int, false)].into());
    assert!(required.is_subtype_of(&optional));
    assert!(!optional.is_subtype_of(&required));
    // Mappings covary in key and value.
    assert!(mapping(Schema::Str, Schema::Bool).is_subtype_of(&mapping(Schema::Str, Schema::Int)));
    assert!(!mapping(Schema::Str, Schema::Int).is_subtype_of(&mapping(Schema::Str, Schema::Bool)));
    // A closed record is below a mapping whose catch-all covers each of its
    // keys: `{"x": int}` places an `int` at a `str` key and nothing else.
    assert!(narrow.is_subtype_of(&mapping(Schema::Str, Schema::Int)));
    // ...and the value type still has to hold.
    assert!(!narrow.is_subtype_of(&mapping(Schema::Str, Schema::Str)));
}

#[test]
fn decides_sequence_subtyping_with_prefix_tail_and_alternation() {
    // A list `[head, tail*]`: a one-element fixed prefix then a repeated tail.
    let prefix_tail = |head, tail| Schema::list(SeqShape::prefix_tail([head], tail));
    // Prefix and tail covary (bool ⊆ int), in both positions.
    assert!(
        prefix_tail(Schema::Bool, Schema::Bool)
            .is_subtype_of(&prefix_tail(Schema::Int, Schema::Int))
    );
    assert!(
        !prefix_tail(Schema::Int, Schema::Int)
            .is_subtype_of(&prefix_tail(Schema::Int, Schema::Bool))
    );
    // A fixed-length list is a subtype of a prefix-and-tail one it fits.
    assert!(
        Schema::list(SeqShape::fixed([Schema::Bool, Schema::Int]))
            .is_subtype_of(&prefix_tail(Schema::Int, Schema::Int))
    );
    // ...and is NOT one it is too short for. `[int]` does not fit
    // `[int, int, int*]`: the supertype's fixed prefix is longer than the
    // subtype's whole length, so no alignment exists. The two halves of the
    // alignment test are a conjunction for exactly this case -- the element
    // comparisons that DO happen all succeed, so a disjunction there reports
    // a subtype relation that does not hold.
    assert!(
        !Schema::list(SeqShape::fixed([Schema::Int])).is_subtype_of(&Schema::list(
            SeqShape::prefix_tail([Schema::Int, Schema::Int], Schema::Int)
        ))
    );
    // Two fixed lists of the SAME length whose elements do not relate. Equal
    // lengths are necessary and not sufficient, so the length test and the
    // element test are a conjunction here too.
    assert!(
        !Schema::list(SeqShape::fixed([Schema::Int]))
            .is_subtype_of(&Schema::list(SeqShape::fixed([Schema::Str])))
    );
    assert!(
        Schema::list(SeqShape::fixed([Schema::Bool]))
            .is_subtype_of(&Schema::list(SeqShape::fixed([Schema::Int])))
    );
    // A union of sequences is a union of schemas, which the lattice rules
    // already distribute over: (bool* | int*) <= int*, and int* is in
    // neither branch of (bool* | str*).
    let alternation = |a, b| {
        Schema::union([
            Schema::list(SeqShape::homogeneous(a)),
            Schema::list(SeqShape::homogeneous(b)),
        ])
    };
    assert!(
        alternation(Schema::Bool, Schema::Int)
            .is_subtype_of(&Schema::list(SeqShape::homogeneous(Schema::Int)))
    );
    assert!(
        !Schema::list(SeqShape::homogeneous(Schema::Int))
            .is_subtype_of(&alternation(Schema::Bool, Schema::Str))
    );
}

#[test]
fn decides_tuple_prefix_tail_distinctly_from_lists() {
    // The same prefix-plus-tail regex carried by the tuple container. The
    // decision procedure shares the regex with lists, so this pins that the
    // container is honored throughout subtyping, emptiness, and equivalence.
    let tup = |head, tail| Schema::tuple(SeqShape::prefix_tail([head], tail));

    // Subtyping is covariant in both the prefix and the repeated tail.
    assert!(tup(Schema::Bool, Schema::Bool).is_subtype_of(&tup(Schema::Int, Schema::Int)));
    assert!(!tup(Schema::Int, Schema::Int).is_subtype_of(&tup(Schema::Int, Schema::Bool)));
    // A fixed-length tuple is a subtype of a prefix-and-tail one it fits.
    assert!(
        Schema::tuple(SeqShape::fixed([Schema::Bool, Schema::Int]))
            .is_subtype_of(&tup(Schema::Int, Schema::Int))
    );

    // The container is part of the type: a list is never a tuple, even with
    // an identical element regex.
    assert!(
        !Schema::list(SeqShape::prefix_tail([Schema::Int], Schema::Int))
            .is_subtype_of(&tup(Schema::Int, Schema::Int))
    );
    assert!(
        !tup(Schema::Int, Schema::Int).is_subtype_of(&Schema::list(SeqShape::prefix_tail(
            [Schema::Int],
            Schema::Int
        )))
    );

    // Emptiness reasons about position: an uninhabited prefix empties the
    // whole tuple, but an uninhabited *tail* only forbids the repeats, so a
    // single-element tuple matching the prefix still inhabits it.
    assert!(tup(Schema::Nothing, Schema::Int).is_empty());
    assert!(!tup(Schema::Int, Schema::Nothing).is_empty());

    // Equivalence collapses a redundant union in the tail (bool ⊆ int).
    assert!(
        tup(
            Schema::Int,
            Schema::Union(vec![Schema::Bool, Schema::Int].into())
        )
        .is_equivalent(&tup(Schema::Int, Schema::Int))
    );
}

/// Refinement subtyping decides a supertype bound by *entailment* through the
/// ordering oracle, not only a verbatim constraint match: a tighter lower,
/// upper, or length bound is a subtype of a looser one. Soundness negatives
/// confirm a looser bound is not a subtype of a tighter one, and a non-strict
/// bound does not entail its strict form at the same value.
#[test]
fn refinement_subtyping_decides_bound_entailment() {
    use core::cmp::Ordering;
    struct ByIndex;
    impl crate::descr::lower::Constants for ByIndex {}

    impl LeafRelations for ByIndex {
        fn leaf_subtype(&self, _: &Schema, _: &Schema) -> Option<bool> {
            None
        }
        fn compare(&self, a: OperandIx, b: OperandIx) -> Option<Ordering> {
            Some(a.get().cmp(&b.get()))
        }
    }
    let refine = |constraints: Vec<Constraint>| Schema::Refine {
        base: Arc::new(Schema::Int),
        constraints: constraints.into(),
    };
    let sub = |a: Vec<Constraint>, b: Vec<Constraint>| {
        refine(a).is_subtype_of_under(&refine(b), &ByIndex, &[])
    };
    assert!(sub(
        vec![Constraint::Ge(OperandIx::new(5))],
        vec![Constraint::Ge(OperandIx::new(0))]
    ));
    assert!(sub(
        vec![Constraint::Gt(OperandIx::new(5))],
        vec![Constraint::Ge(OperandIx::new(0))]
    ));
    assert!(sub(
        vec![Constraint::Le(OperandIx::new(0))],
        vec![Constraint::Le(OperandIx::new(5))]
    ));
    assert!(sub(
        vec![Constraint::Lt(OperandIx::new(0))],
        vec![Constraint::Lt(OperandIx::new(5))]
    ));
    assert!(sub(
        vec![Constraint::MinLen(5)],
        vec![Constraint::MinLen(2)]
    ));
    assert!(sub(
        vec![Constraint::MaxLen(2)],
        vec![Constraint::MaxLen(5)]
    ));
    // Soundness negatives.
    assert!(!sub(
        vec![Constraint::Ge(OperandIx::new(0))],
        vec![Constraint::Ge(OperandIx::new(5))]
    ));
    assert!(!sub(
        vec![Constraint::Le(OperandIx::new(5))],
        vec![Constraint::Le(OperandIx::new(0))]
    ));
    assert!(!sub(
        vec![Constraint::Ge(OperandIx::new(5))],
        vec![Constraint::Gt(OperandIx::new(5))]
    ));
}

/// An integer-discrete refinement is empty when its bounds leave no integer
/// between them, even though the endpoints themselves are ordered. The rule is
/// gated on the integer base and on the value oracle: a float base, or a core
/// with no value oracle, keeps the interval conservatively non-empty.
#[test]
fn refinement_emptiness_decides_integer_adjacency() {
    use core::cmp::Ordering;
    // The pool index doubles as the integer bound value.
    struct ByValue;
    impl crate::descr::lower::Constants for ByValue {}

    impl LeafRelations for ByValue {
        fn leaf_subtype(&self, _: &Schema, _: &Schema) -> Option<bool> {
            None
        }
        fn compare(&self, a: OperandIx, b: OperandIx) -> Option<Ordering> {
            Some(a.get().cmp(&b.get()))
        }
        fn no_int_between(
            &self,
            lo: OperandIx,
            lo_strict: bool,
            hi: OperandIx,
            hi_strict: bool,
        ) -> Option<bool> {
            let least = i64::try_from(lo.get()).unwrap() + i64::from(lo_strict);
            let greatest = i64::try_from(hi.get()).unwrap() - i64::from(hi_strict);
            Some(least > greatest)
        }
    }
    let refine = |base, constraints: Vec<Constraint>| Schema::Refine {
        base: Arc::new(base),
        constraints: constraints.into(),
    };
    // Gt(0) & Lt(1): the open interval (0, 1) holds no integer, so it is empty.
    assert!(
        refine(
            Schema::Int,
            vec![
                Constraint::Gt(OperandIx::new(0)),
                Constraint::Lt(OperandIx::new(1))
            ]
        )
        .is_empty_with(&ByValue, &[])
    );
    // Gt(0) & Lt(2): the integer 1 fits, so it is not empty.
    assert!(
        !refine(
            Schema::Int,
            vec![
                Constraint::Gt(OperandIx::new(0)),
                Constraint::Lt(OperandIx::new(2))
            ]
        )
        .is_empty_with(&ByValue, &[])
    );
    // A float base is not integer-discrete: the discreteness rule must
    // not fire, or it would unsoundly empty a populated interval.
    assert!(
        !refine(
            Schema::Float,
            vec![
                Constraint::Gt(OperandIx::new(0)),
                Constraint::Lt(OperandIx::new(1))
            ]
        )
        .is_empty_with(&ByValue, &[])
    );
    // With no value oracle the default `no_int_between` is `None`, so even an
    // integer base stays conservative.
    assert!(
        !refine(
            Schema::Int,
            vec![
                Constraint::Gt(OperandIx::new(0)),
                Constraint::Lt(OperandIx::new(1))
            ]
        )
        .is_empty()
    );
}

// Trapping on overflow is a property of the profile, not of the code, so
// this exists only in the profiles that promise it. `cargo test --release`
// builds with `overflow-checks = false` by the manifest's own decision, and
// an unconditional `#[should_panic]` would read an honest release run as a
// broken one. There is no stable `cfg(overflow_checks)`; the manifest sets
// the checks and the assertions together in every profile, so this is the
// condition it can be asked under.
#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "attempt to add with overflow")]
fn the_dev_and_test_profiles_trap_an_overflowing_add() {
    // The policy, driven rather than read off the manifest: `overflow-checks`
    // is on in dev and test, so a bare `+` that wraps is a defect those
    // profiles catch. Every intended saturation in this tree is spelled, so
    // nothing legitimate trips it.
    let _ = std::hint::black_box(usize::MAX) + std::hint::black_box(1);
}

#[test]
fn an_intersection_is_empty_when_any_member_is() {
    // The member verdicts are folded with a disjunction, and the fold is the
    // ONLY thing that sees this case: an empty member whose region is opaque
    // (a sequence whose element language is empty) intersected with the top.
    // No region cancels, no pair is complementary or disjoint, and no bound
    // contradicts, so a fold that lost a member's verdict would report a
    // non-empty intersection.
    let empty_list = Schema::list(SeqShape::fixed([Schema::Nothing]));
    assert!(empty_list.is_empty());
    assert!(Schema::Intersection(vec![empty_list.clone(), Schema::ANYTHING].into()).is_empty());
    // Order does not matter: the fold runs over every member.
    assert!(Schema::Intersection(vec![Schema::ANYTHING, empty_list].into()).is_empty());
    // And an intersection of two inhabited members with an opaque region is
    // not reported empty, so the fold is not merely answering true.
    let list_of_int = Schema::list(SeqShape::homogeneous(Schema::Int));
    assert!(!Schema::Intersection(vec![list_of_int, Schema::ANYTHING].into()).is_empty());
}

#[test]
fn only_the_bottom_is_disjoint_from_itself() {
    // `disjoint` compares two schemas, and the pairwise scan over an
    // intersection's members deliberately skips the self-comparison. That
    // skip is only observable for a schema disjoint from ITSELF, and bottom
    // is the only one: every other kind carries a type tag equal to its own.
    assert!(Schema::Nothing.disjoint(&Schema::Nothing));
    for schema in [
        Schema::NoneType,
        Schema::Bool,
        Schema::Int,
        Schema::Float,
        Schema::Str,
        Schema::Bytes,
        Schema::list(SeqShape::homogeneous(Schema::Int)),
        Schema::tuple(SeqShape::fixed([Schema::Int])),
        Schema::set(Schema::Int),
        Schema::frozen_set(Schema::Int),
        Schema::mapping(MapClause {
            key: Schema::Str,
            value: Schema::Int,
        }),
        Schema::ANYTHING,
        Schema::ANY,
    ] {
        assert!(
            !schema.disjoint(&schema),
            "{schema:?} is disjoint from itself"
        );
    }
    // A refinement takes its base's disjointness, so it is not self-disjoint
    // either -- unless its base is bottom, which is the same one case.
    let refined = Schema::Refine {
        base: Arc::new(Schema::Int),
        constraints: vec![Constraint::MinLen(1)].into(),
    };
    assert!(!refined.disjoint(&refined));
}

proptest! {
    // THEORY: kinds-decompose-emptiness
    /// A schema read to hold every value of a kind admits each sampled value of
    /// it, and one read to hold none admits none, over drawn schemas: the two
    /// readings a refutation by kind stands on, and the one a complement's
    /// inhabitance does.
    #[test]
    fn a_kind_read_whole_or_absent_agrees_with_membership(a in decidable_schema()) {
        let pool = const_pool();
        let universe = boundary_values(&[&a]);
        for kind in Kind::ALL {
            let every = crate::decision::kind_reading(&a, kind, &[], true);
            let none = crate::decision::kind_reading(&a, kind, &[], false);
            prop_assert!(!(every && none), "{a:?} is read to hold every value of {kind:?} and none");
            for value in universe.iter().filter(|value| is_of_kind(value, kind)) {
                let held = member_full(&a, value, &pool);
                prop_assert!(!every || held, "{a:?} holds every {kind:?} and not {value:?}");
                prop_assert!(!none || !held, "{a:?} holds no {kind:?} and holds {value:?}");
            }
        }
    }

    // THEORY: an-opaque-part-has-two-bounds
    /// A schema lies between its bounds whichever of its atoms are unknown, its maximal and
    /// minimal materializations [CD24, §2.2]. A value it holds is in the widened one, and a value of the narrowed one is in it. The
    /// schema as drawn is one reading of the atoms a draw calls unknown, so the law needs no
    /// other reading of them.
    #[test]
    fn a_schema_lies_between_its_bounds_whatever_is_unknown(
        a in decidable_schema(),
        unknown in proptest::collection::vec(proptest::bool::ANY, 8),
    ) {
        use crate::ir::{Atom, Polarity};
        let pool = const_pool();
        let is_unknown = |at: usize| unknown.get(at % unknown.len()).copied().unwrap_or(false);
        let known = |atom: Atom<'_>| match atom {
            Atom::Node(Schema::Literal(at)) => !is_unknown(at.get()),
            Atom::Node(_) => false,
            Atom::Constraint(Constraint::MinLen(at) | Constraint::MaxLen(at)) => !is_unknown(*at),
            Atom::Constraint(
                Constraint::Ge(at) | Constraint::Gt(at) | Constraint::Le(at) | Constraint::Lt(at),
            ) => !is_unknown(at.get() + 1),
            Atom::Constraint(_) => !is_unknown(0),
        };
        let widened = a.materialized(Polarity::Widen, &known).unwrap_or_else(|| a.clone());
        let narrowed = a.materialized(Polarity::Narrow, &known).unwrap_or_else(|| a.clone());
        for value in boundary_values(&[&a, &widened, &narrowed]) {
            let held = member_full(&a, &value, &pool);
            prop_assert!(!held || member_full(&widened, &value, &pool), "{a:?} within {widened:?}: {value:?}");
            prop_assert!(held || !member_full(&narrowed, &value, &pool), "{narrowed:?} within {a:?}: {value:?}");
        }
    }

    // THEORY: kinds-decompose-emptiness
    /// Two schemas read as disjoint share no value: over the scalar fragment's
    /// unions, meets and complements, a meet nested in a union's branch among
    /// them, every sampled value is a member of one of the two at most.
    #[test]
    fn a_pair_read_disjoint_shares_no_value(a in scalar_schema(), b in scalar_schema()) {
        if a.disjoint(&b) {
            for (at, value) in SAMPLES.into_iter().enumerate() {
                prop_assert!(
                    !(member(&a, value) && member(&b, value)),
                    "{a:?} and {b:?} are read disjoint and share sample {at}"
                );
            }
        }
    }

    // THEORY: kinds-decompose-emptiness
    /// A complement is told apart from what is told apart from every value, and from nothing
    /// else, so the pairs of a meet are read among its other members alone: over drawn schemas,
    /// on either side of the pair.
    #[test]
    fn a_complement_is_told_apart_from_the_empty_alone(
        a in decidable_schema(),
        b in decidable_schema(),
    ) {
        let all_but = Schema::Complement(a.into());
        let told = b.disjoint(&Schema::ANYTHING);
        prop_assert_eq!(all_but.disjoint(&b), told, "{:?} and {:?}", all_but, b);
        prop_assert_eq!(b.disjoint(&all_but), told, "{:?} and {:?}", b, all_but);
    }
}

#[test]
fn decision_arms_are_pinned_independently_of_the_python_suite() {
    // Each assertion fails under a specific mutation of a decision arm, so the
    // core's own unit tests catch a defect without relying on the Python layer.
    use core::cmp::Ordering;
    struct ByIndex;
    impl crate::descr::lower::Constants for ByIndex {}

    impl LeafRelations for ByIndex {
        fn leaf_subtype(&self, _: &Schema, _: &Schema) -> Option<bool> {
            None
        }
        fn compare(&self, a: OperandIx, b: OperandIx) -> Option<Ordering> {
            Some(a.get().cmp(&b.get()))
        }
    }
    let list = |element| Schema::list(SeqShape::homogeneous(element));
    // A mapping in one call, so an assertion still reads as one line.
    let map = |key, value| Schema::mapping(MapClause { key, value });
    // Short spellings of the pooled bounds, so an assertion still reads as
    // one line: the operand index names its space at the constructor.
    let ge = |n: usize| Constraint::Ge(OperandIx::new(n));
    let gt = |n: usize| Constraint::Gt(OperandIx::new(n));
    let le = |n: usize| Constraint::Le(OperandIx::new(n));
    let lt = |n: usize| Constraint::Lt(OperandIx::new(n));

    // Bottom-below and top-above on a non-scalar (region_set is None there, so
    // the dedicated arms decide it).
    assert!(Schema::Nothing.is_subtype_of(&list(Schema::Int)));
    assert!(list(Schema::Int).is_subtype_of(&Schema::ANYTHING));
    // Below a complement, which is the emptiness reduction rather than a
    // structural arm: a list shares no value with an int, so it lies inside
    // the complement of int. Nothing structural can see this -- there is no
    // shape on the right to recurse into.
    let not = |s| Schema::Complement(Arc::new(s));
    assert!(list(Schema::Int).is_subtype_of(&not(Schema::Int)));
    assert!(map(Schema::Str, Schema::Int).is_subtype_of(&not(Schema::Str)));
    // ...and it stays sound where the two do share values.
    assert!(!list(Schema::Int).is_subtype_of(&not(list(Schema::Bool))));
    assert!(!Schema::Bool.is_subtype_of(&not(Schema::Int)));
    // A meet is below a member of a join, and a conjunct decides a meet's
    // supertype.
    assert!(list(Schema::Bool).is_subtype_of(&Schema::Intersection(
        vec![list(Schema::Int), Schema::ANYTHING].into()
    )));
    assert!(
        Schema::Intersection(vec![list(Schema::Bool), list(Schema::Int)].into())
            .is_subtype_of(&list(Schema::Int))
    );
    // Complement is contravariant, on a non-scalar so the region check does
    // not decide it before the complement arm.
    assert!(not(list(Schema::Int)).is_subtype_of(&not(list(Schema::Bool))));
    assert!(!not(list(Schema::Bool)).is_subtype_of(&not(list(Schema::Int))));
    // A schema is below the empty set exactly when it is empty, decided through
    // the oracle for a refinement with unsatisfiable bounds.
    assert!(
        Schema::Refine {
            base: Arc::new(Schema::Int),
            constraints: vec![ge(10), le(0)].into(),
        }
        .is_subtype_of_under(&Schema::Nothing, &ByIndex, &[])
    );

    // Refinement bounds: equal closed bounds are a singleton (not empty), and
    // a strict pair at the same value is empty; a length window that is exactly
    // satisfiable is not empty.
    let refine = |constraints| Schema::Refine {
        base: Arc::new(Schema::Int),
        constraints,
    };
    assert!(!refine(vec![ge(5), le(5)].into()).is_empty_with(&ByIndex, &[]));
    assert!(refine(vec![gt(5), lt(5)].into()).is_empty_with(&ByIndex, &[]));
    assert!(!refine(vec![Constraint::MinLen(5), Constraint::MaxLen(5)].into()).is_empty());
    // An intersection's refinement bounds are joined: both sides are needed.
    assert!(
        Schema::Intersection(vec![refine(vec![ge(5)].into()), refine(vec![le(0)].into()),].into())
            .is_empty_with(&ByIndex, &[])
    );
    assert!(
        !Schema::Intersection(vec![refine(vec![ge(0)].into()), refine(vec![le(5)].into()),].into())
            .is_empty_with(&ByIndex, &[])
    );
}

/// The keyed-map arm of the same pinning, split out because the rule is a
/// conjunction of four independent halves: field depth, required-coverage,
/// the extra fields a catch-all must reach, and clause subsumption. Each
/// assertion below fails under a mutation of exactly one of them.
#[test]
fn keyed_map_arms_are_pinned_independently_of_the_python_suite() {
    // Keyed maps: each branch's conjunction is needed -- a depth failure is not
    // rescued by the required-coverage holding.
    let map = |key, value| Schema::mapping(MapClause { key, value });
    let field = |name: &str, schema, required| Field {
        name: name.into(),
        schema,
        required,
    };
    let closed = |fields| Schema::record(fields, Openness::Closed);
    // Closed record: a depth failure is not rescued by required-coverage.
    assert!(
        !closed(vec![field("x", Schema::Int, true)]).is_subtype_of(&closed(vec![field(
            "x",
            Schema::Str,
            true
        )]))
    );
    // Closed record: an optional field is not a subtype of the same field made
    // required (required-coverage must hold on top of width and depth).
    assert!(
        !closed(vec![field("x", Schema::Int, false)]).is_subtype_of(&closed(vec![field(
            "x",
            Schema::Int,
            true
        )]))
    );
    // Pure mapping: a clause is subsumed only when both key and value narrow;
    // a key mismatch is not rescued by the value matching.
    assert!(!map(Schema::Str, Schema::Int).is_subtype_of(&map(Schema::Bytes, Schema::Int)));
    // Mixed record-and-catch-all: required-coverage must hold there too.
    let mixed = |required| Schema::KeyedMap {
        fields: vec![field("x", Schema::Int, required)].into(),
        defaults: vec![MapClause {
            key: Schema::Str,
            value: Schema::Int,
        }]
        .into(),
    };
    assert!(!mixed(false).is_subtype_of(&mixed(true)));
    // A pure mapping is not a subtype of a mixed map that requires a field it
    // lacks: the pure-mapping branch must need both sides field-free.
    assert!(
        !map(Schema::Str, Schema::Int).is_subtype_of(&Schema::KeyedMap {
            fields: vec![field("x", Schema::Int, true)].into(),
            defaults: vec![MapClause {
                key: Schema::Str,
                value: Schema::Int
            }]
            .into(),
        })
    );
    // A mixed map is not a subtype of one with an extra field whose catch-all
    // would admit an incompatible value: the mixed rule needs matching field
    // names, so its guard needs both an equal count and a name match.
    assert!(
        !Schema::KeyedMap {
            fields: vec![field("x", Schema::Int, false)].into(),
            defaults: vec![MapClause {
                key: Schema::Str,
                value: Schema::Int
            }]
            .into(),
        }
        .is_subtype_of(&Schema::KeyedMap {
            fields: vec![
                field("x", Schema::Int, false),
                field("z", Schema::Bool, false),
            ]
            .into(),
            defaults: vec![MapClause {
                key: Schema::Str,
                value: Schema::Int
            }]
            .into(),
        })
    );
}

/// A mixed record with a catch-all is a subtype of one that declares an extra
/// *optional* field, when the catch-all's value type fits that field. The
/// soundness negatives confirm a *required* extra field stays undecided (a
/// catch-all never guarantees a key's presence) and an optional field the
/// catch-all value does not fit is not a subtype.
#[test]
fn keyed_map_subtyping_decides_supertype_extra_field() {
    let field = |name: &str, schema, required| Field {
        name: name.into(),
        schema,
        required,
    };
    let with_catch_all = |fields| Schema::KeyedMap {
        fields,
        defaults: vec![MapClause {
            key: Schema::Str,
            value: Schema::Int,
        }]
        .into(),
    };
    let base = || with_catch_all(vec![field("x", Schema::Int, true)].into());
    let plus_y = |schema, required| {
        with_catch_all(vec![field("x", Schema::Int, true), field("y", schema, required)].into())
    };
    // Optional extra field whose type the catch-all value (int) fits.
    assert!(base().is_subtype_of(&plus_y(Schema::Int, false)));
    // Required extra field: decided FALSE, and correctly -- the subtype admits
    // a value with no such key, so a catch-all over the key space cannot stand
    // in for the field's presence. Not a gap; naming it one hides where the
    // real gap is.
    assert!(!base().is_subtype_of(&plus_y(Schema::Int, true)));
    // Optional extra field the catch-all value type does not fit.
    assert!(!base().is_subtype_of(&plus_y(Schema::Str, false)));
}

#[test]
fn decides_refinement_subtyping_structurally() {
    let refine = |base, constraints: Vec<Constraint>| Schema::Refine {
        base: Arc::new(base),
        constraints: constraints.into(),
    };

    // A refinement is a subtype of its base, and of anything its base subtypes.
    assert!(
        refine(Schema::Bool, vec![Constraint::Ge(OperandIx::new(0))]).is_subtype_of(&Schema::Int)
    );
    // More constraints denote a smaller set: a superset of constraints (with
    // the supertype's constraints all present) is a subtype.
    assert!(
        refine(
            Schema::Int,
            vec![
                Constraint::Ge(OperandIx::new(0)),
                Constraint::Le(OperandIx::new(1))
            ]
        )
        .is_subtype_of(&refine(
            Schema::Int,
            vec![Constraint::Ge(OperandIx::new(0))]
        ))
    );
    // The looser refinement is not a subtype of the tighter one.
    assert!(
        !refine(Schema::Int, vec![Constraint::Ge(OperandIx::new(0))]).is_subtype_of(&refine(
            Schema::Int,
            vec![
                Constraint::Ge(OperandIx::new(0)),
                Constraint::Le(OperandIx::new(1))
            ]
        ))
    );
    // The base must still subtype: a refined int is not a str.
    assert!(
        !refine(Schema::Int, vec![Constraint::Ge(OperandIx::new(0))]).is_subtype_of(&Schema::Str)
    );
    // An empty base empties the refinement; an inhabited base does not (bound
    // contradictions need value comparison and stay conservative here).
    assert!(refine(Schema::Nothing, vec![Constraint::Ge(OperandIx::new(0))]).is_empty());
    assert!(
        !refine(
            Schema::Int,
            vec![
                Constraint::Ge(OperandIx::new(0)),
                Constraint::Le(OperandIx::new(0))
            ]
        )
        .is_empty()
    );
}

#[test]
fn reindexed_remaps_pool_and_definition_indices() {
    // Composing a validator concatenates pools and definitions: `reindexed`
    // remaps each pooled index through the intern map and offsets each `Ref`.
    let schema = Schema::Union(
        vec![
            Schema::Literal(ConstIx::new(0)),
            Schema::Instance(ClassIx::new(1)),
            Schema::Ref(DefIx::new(0)),
            Schema::set(Schema::Literal(ConstIx::new(1))),
        ]
        .into(),
    );
    // The second pool interned into the first: old 0 -> 5, old 1 -> 6. The
    // members come back in canonical order -- a remap that renumbers a member
    // set sorts it again -- so the expectation is written through the
    // constructor rather than as the list the schema above was written as.
    let lit_map = [5, 6];
    let remapped = schema.reindexed(&lit_map, DefShift::new(3));
    let expected = Schema::union([
        Schema::Literal(ConstIx::new(5)),
        Schema::Instance(ClassIx::new(6)),
        Schema::Ref(DefIx::new(3)),
        Schema::set(Schema::Literal(ConstIx::new(6))),
    ]);
    assert_eq!(remapped, expected);

    // A constraint operand index is remapped too.
    let refined = Schema::Refine {
        base: Arc::new(Schema::Int),
        constraints: vec![Constraint::Ge(OperandIx::new(0))].into(),
    };
    assert_eq!(
        refined.reindexed(&lit_map, DefShift::new(0)),
        Schema::Refine {
            base: Arc::new(Schema::Int),
            constraints: vec![Constraint::Ge(OperandIx::new(5))].into(),
        }
    );
}

#[test]
fn a_refinement_is_built_with_its_constraints_ordered_and_once() {
    let at_least = Constraint::Ge(OperandIx::new(0));
    let at_most = Constraint::Le(OperandIx::new(1));
    let canonical = Schema::Refine {
        base: Arc::new(Schema::Int),
        constraints: vec![at_least.clone(), at_most.clone()].into(),
    };
    // A repeated constraint collapses (idempotence over the conjunction).
    assert_eq!(
        Schema::refine(Schema::Int, vec![at_least.clone(), at_least.clone()]),
        Schema::refine(Schema::Int, vec![at_least.clone()])
    );
    // Constraint order does not matter: both spellings build one term.
    assert_eq!(
        Schema::refine(Schema::Int, vec![at_most.clone(), at_least.clone()]),
        canonical
    );
    assert_eq!(
        Schema::refine(
            Schema::Int,
            vec![at_most.clone(), at_least.clone(), at_least.clone()]
        ),
        canonical
    );
    // A refinement of a refinement is one, read as the conjunction of the two.
    assert_eq!(
        Schema::refine(
            Schema::refine(Schema::Int, vec![at_most.clone()]),
            vec![at_least.clone()]
        ),
        canonical
    );
    assert_eq!(
        Schema::refine(
            Schema::refine(Schema::Int, vec![at_least.clone()]),
            vec![at_least.clone()]
        ),
        Schema::refine(Schema::Int, vec![at_least.clone()]),
        "a bound both write is one bound"
    );
    // With no constraint there is nothing to narrow, and the base comes back.
    assert_eq!(Schema::refine(Schema::Int, Vec::new()), Schema::Int);
}

#[test]
fn a_transform_over_a_sequence_keeps_its_shape() {
    // The structure-preserving transforms map over elements without moving
    // one between the prefix and the tail. That is the whole invariant the
    // decision procedure needs: it reads a sequence's arity off the prefix
    // length and its unbounded part off the tail, and a transform that
    // shuffled them would change which lengths the schema admits.
    let shape = SeqShape::prefix_tail([Schema::Str], Schema::Int);
    // Nothing changed, so nothing is rebuilt and the shape answers for itself.
    assert_eq!(shape.mapped_elems(&|_| None), None);

    let complemented = shape
        .mapped_elems(&|s| Some(Schema::Complement(Arc::new(s.clone()))))
        .expect("every element changed");
    assert_eq!(
        complemented.prefix.to_vec(),
        vec![Schema::Complement(Arc::new(Schema::Str))]
    );
    assert_eq!(
        complemented.tail.as_deref(),
        Some(&Schema::Complement(Arc::new(Schema::Int)))
    );
}

#[test]
fn decides_multi_clause_mapping_subtyping() {
    let map = |clauses: Vec<MapClause>| Schema::keyed_map(Vec::new(), clauses);
    // A mapping is a subtype of one with more clauses that subsume its own.
    assert!(
        map(vec![MapClause {
            key: Schema::Str,
            value: Schema::Int
        }])
        .is_subtype_of(&map(vec![
            MapClause {
                key: Schema::Str,
                value: Schema::Int
            },
            MapClause {
                key: Schema::Int,
                value: Schema::Bool
            },
        ]))
    );
    // The reverse fails: the extra int-keyed clause is not covered.
    assert!(
        !map(vec![
            MapClause {
                key: Schema::Str,
                value: Schema::Int
            },
            MapClause {
                key: Schema::Int,
                value: Schema::Bool
            }
        ])
        .is_subtype_of(&map(vec![MapClause {
            key: Schema::Str,
            value: Schema::Int
        }]))
    );
    // A clause is subsumed only when both key and value narrow.
    assert!(
        map(vec![MapClause {
            key: Schema::Str,
            value: Schema::Bool
        }])
        .is_subtype_of(&map(vec![MapClause {
            key: Schema::Str,
            value: Schema::Int
        }]))
    );
    assert!(
        !map(vec![MapClause {
            key: Schema::Str,
            value: Schema::Int
        }])
        .is_subtype_of(&map(vec![MapClause {
            key: Schema::Str,
            value: Schema::Bool
        }]))
    );
}

/// The same rule where a map carries fields as well as clauses: the field
/// half and the clause half must both hold, and each is checked against the
/// other side's catch-all where the two field lists differ.
#[test]
fn decides_a_record_beside_its_catch_all() {
    // A closed record is a subtype of an open one that declares its fields.
    let closed = |fields| Schema::record(fields, Openness::Closed);
    let field = |name: &str, schema, required| Field {
        name: name.into(),
        schema,
        required,
    };
    assert!(
        closed(vec![field("x", Schema::Int, true)]).is_subtype_of(&Schema::record(
            vec![field("x", Schema::Int, true)],
            Openness::Open
        ))
    );

    // A record mixed with a catch-all narrows field-wise and clause-wise when
    // the field names match; a widening field or value, or differing field
    // names, are not subtypes.
    let mixed = |value_field, value_default| Schema::KeyedMap {
        fields: vec![field("a", value_field, true)].into(),
        defaults: vec![MapClause {
            key: Schema::Str,
            value: value_default,
        }]
        .into(),
    };
    assert!(mixed(Schema::Bool, Schema::Bool).is_subtype_of(&mixed(Schema::Int, Schema::Int)));
    assert!(!mixed(Schema::Int, Schema::Int).is_subtype_of(&mixed(Schema::Int, Schema::Bool)));
    assert!(!mixed(Schema::Int, Schema::Bool).is_subtype_of(&mixed(Schema::Bool, Schema::Bool)));
    let mixed_b = Schema::KeyedMap {
        fields: vec![field("b", Schema::Int, true)].into(),
        defaults: vec![MapClause {
            key: Schema::Str,
            value: Schema::Int,
        }]
        .into(),
    };
    assert!(!mixed(Schema::Int, Schema::Int).is_subtype_of(&mixed_b));

    // A mixed map with an extra field is a subtype when a supertype catch-all
    // over all string keys covers that field's value.
    let with_extra = Schema::KeyedMap {
        fields: vec![field("a", Schema::Int, true), field("b", Schema::Str, true)].into(),
        defaults: vec![MapClause {
            key: Schema::Str,
            value: Schema::Bytes,
        }]
        .into(),
    };
    let covering = Schema::KeyedMap {
        fields: vec![field("a", Schema::Int, true)].into(),
        defaults: vec![MapClause {
            key: Schema::Str,
            value: Schema::ANYTHING,
        }]
        .into(),
    };
    assert!(with_extra.is_subtype_of(&covering));
    // The extra field is not covered when the catch-all value is too narrow,
    // even though the catch-all clauses subsume (so only the extra-field
    // coverage decides it -- the "extra" set must be the fields not shared).
    let extra_uncovered = Schema::KeyedMap {
        fields: vec![
            field("a", Schema::Int, true),
            field("b", Schema::Bytes, true),
        ]
        .into(),
        defaults: vec![MapClause {
            key: Schema::Str,
            value: Schema::Int,
        }]
        .into(),
    };
    let str_catch_all = Schema::KeyedMap {
        fields: vec![field("a", Schema::Int, true)].into(),
        defaults: vec![MapClause {
            key: Schema::Str,
            value: Schema::Int,
        }]
        .into(),
    };
    assert!(!extra_uncovered.is_subtype_of(&str_catch_all));
    // The catch-all key must admit the field name: an int-keyed catch-all does
    // not cover a string field name even when its value would.
    let extra_str = Schema::KeyedMap {
        fields: vec![field("a", Schema::Int, true), field("b", Schema::Str, true)].into(),
        defaults: vec![MapClause {
            key: Schema::Int,
            value: Schema::Int,
        }]
        .into(),
    };
    let int_catch_all = Schema::KeyedMap {
        fields: vec![field("a", Schema::Int, true)].into(),
        defaults: vec![MapClause {
            key: Schema::Int,
            value: Schema::ANYTHING,
        }]
        .into(),
    };
    assert!(!extra_str.is_subtype_of(&int_catch_all));
    // The reverse direction -- the supertype declaring a *required* field the
    // subtype lacks -- is decided FALSE, and correctly: the subtype admits a
    // value without that key.
    assert!(!covering.is_subtype_of(&with_extra));
}

#[test]
fn decides_refinement_bound_emptiness_with_an_ordering_oracle() {
    use core::cmp::Ordering;
    // A mock oracle that treats each pool index as its own value, so
    // comparing indices orders the bounds those indices stand for.
    struct ByIndex;
    impl crate::descr::lower::Constants for ByIndex {}

    impl LeafRelations for ByIndex {
        fn leaf_subtype(&self, _: &Schema, _: &Schema) -> Option<bool> {
            None
        }
        fn compare(&self, a: OperandIx, b: OperandIx) -> Option<Ordering> {
            Some(a.get().cmp(&b.get()))
        }
    }
    let refine = |constraints| Schema::Refine {
        base: Arc::new(Schema::Int),
        constraints,
    };
    // A lower bound above the upper bound is empty.
    assert!(
        refine(
            vec![
                Constraint::Ge(OperandIx::new(10)),
                Constraint::Le(OperandIx::new(0))
            ]
            .into()
        )
        .is_empty_with(&ByIndex, &[])
    );
    // Equal bounds with one strict end are empty; both closed is a singleton.
    assert!(
        refine(
            vec![
                Constraint::Ge(OperandIx::new(5)),
                Constraint::Lt(OperandIx::new(5))
            ]
            .into()
        )
        .is_empty_with(&ByIndex, &[])
    );
    assert!(
        !refine(
            vec![
                Constraint::Ge(OperandIx::new(5)),
                Constraint::Le(OperandIx::new(5))
            ]
            .into()
        )
        .is_empty_with(&ByIndex, &[])
    );
    // A satisfiable range is not empty.
    assert!(
        !refine(
            vec![
                Constraint::Ge(OperandIx::new(0)),
                Constraint::Le(OperandIx::new(10))
            ]
            .into()
        )
        .is_empty_with(&ByIndex, &[])
    );
    // A length contradiction needs no value comparison.
    assert!(refine(vec![Constraint::MinLen(5), Constraint::MaxLen(3)].into()).is_empty());
    // Refinements with contradictory bounds across an intersection are empty.
    let intersection = Schema::Intersection(
        vec![
            refine(vec![Constraint::Ge(OperandIx::new(5))].into()),
            refine(vec![Constraint::Lt(OperandIx::new(5))].into()),
        ]
        .into(),
    );
    assert!(intersection.is_empty_with(&ByIndex, &[]));
    // Without an ordering oracle the numeric bounds stay conservative.
    assert!(
        !refine(
            vec![
                Constraint::Ge(OperandIx::new(10)),
                Constraint::Le(OperandIx::new(0))
            ]
            .into()
        )
        .is_empty()
    );
}

// THEORY: two-fixpoints-one-procedure
#[test]
fn detects_uninhabited_recursive_schemas() {
    let field = |name: &str, schema, required| Field {
        name: name.into(),
        schema,
        required,
    };
    // t = {value: int, next: t} — a mandatory self-reference, no base case:
    // no finite value satisfies it.
    let uninhabited = [Schema::KeyedMap {
        fields: vec![
            field("value", Schema::Int, true),
            field("next", Schema::Ref(DefIx::new(0)), true),
        ]
        .into(),
        defaults: Vec::new().into(),
    }];
    assert!(Schema::Ref(DefIx::new(0)).is_empty_under(&uninhabited));
    // t = None | {next: t} — a base case makes it inhabited.
    let inhabited = [Schema::Union(
        vec![
            Schema::NoneType,
            Schema::KeyedMap {
                fields: vec![field("next", Schema::Ref(DefIx::new(0)), true)].into(),
                defaults: Vec::new().into(),
            },
        ]
        .into(),
    )];
    assert!(!Schema::Ref(DefIx::new(0)).is_empty_under(&inhabited));
    // t = {next?: t} — an optional self-reference is inhabited by the empty map.
    let optional = [Schema::KeyedMap {
        fields: vec![field("next", Schema::Ref(DefIx::new(0)), false)].into(),
        defaults: Vec::new().into(),
    }];
    assert!(!Schema::Ref(DefIx::new(0)).is_empty_under(&optional));
    // t = [t] — a list of itself is inhabited by the empty list.
    let list_of_self = [Schema::list(SeqShape::homogeneous(Schema::Ref(
        DefIx::new(0),
    )))];
    assert!(!Schema::Ref(DefIx::new(0)).is_empty_under(&list_of_self));
    // An unresolved reference stays conservative.
    assert!(!Schema::Ref(DefIx::new(9)).is_empty_under(&uninhabited));
    // Without the definitions, recursion is not resolved (no-arg is_empty).
    assert!(!Schema::Ref(DefIx::new(0)).is_empty());
}

#[test]
fn decides_complement_subtyping_contravariantly() {
    let not = |s| Schema::Complement(Arc::new(s));
    // ¬A ⊆ ¬B iff B ⊆ A: ¬int ⊆ ¬bool because bool ⊆ int.
    assert!(not(Schema::Int).is_subtype_of(&not(Schema::Bool)));
    assert!(!not(Schema::Bool).is_subtype_of(&not(Schema::Int)));
    // Reflexivity holds for a complement.
    assert!(not(Schema::Int).is_subtype_of(&not(Schema::Int)));
    assert!(
        not(Schema::Literal(ConstIx::new(0))).is_subtype_of(&not(Schema::Literal(ConstIx::new(0))))
    );
}

// THEORY: recursive-subtyping, two-fixpoints-one-procedure
// THEORY: recursive-subtyping, a-reference-denotes-its-definition
#[test]
fn decides_recursive_subtyping_coinductively() {
    let field = |name: &str, schema, required| Field {
        name: name.into(),
        schema,
        required,
    };
    let list_of = |value, next| {
        Schema::Union(
            vec![
                Schema::NoneType,
                Schema::KeyedMap {
                    fields: vec![
                        field("value", value, true),
                        field("next", Schema::Ref(next), true),
                    ]
                    .into(),
                    defaults: Vec::new().into(),
                },
            ]
            .into(),
        )
    };
    // Two structurally identical recursive linked-list types are equivalent.
    let identical = [
        list_of(Schema::Int, DefIx::new(0)),
        list_of(Schema::Int, DefIx::new(1)),
    ];
    assert!(Schema::Ref(DefIx::new(0)).is_equivalent_under(
        &Schema::Ref(DefIx::new(1)),
        &NoLeafRelations,
        &identical
    ));
    // Depth covariance through the recursion: a bool-valued list is a subtype
    // of an int-valued one (bool ⊆ int), but not the reverse.
    let covary = [
        list_of(Schema::Bool, DefIx::new(0)),
        list_of(Schema::Int, DefIx::new(1)),
    ];
    assert!(Schema::Ref(DefIx::new(0)).is_subtype_of_under(
        &Schema::Ref(DefIx::new(1)),
        &NoLeafRelations,
        &covary
    ));
    assert!(!Schema::Ref(DefIx::new(1)).is_subtype_of_under(
        &Schema::Ref(DefIx::new(0)),
        &NoLeafRelations,
        &covary
    ));
}

/// A sample value for the subtyping oracle: a scalar, or a set whose element
/// kinds are listed. Sets suffice to exercise the container rule without a
/// regex matcher; sequence rules are covered by the unit test above.
#[derive(Clone)]
enum Val {
    Scalar(Sample),
    SetOf(Vec<Sample>),
}

fn samples_v() -> Vec<Val> {
    let mut values: Vec<Val> = SAMPLES.iter().map(|&s| Val::Scalar(s)).collect();
    values.push(Val::SetOf(vec![]));
    values.push(Val::SetOf(vec![Sample::Bool]));
    values.push(Val::SetOf(vec![Sample::Int]));
    values.push(Val::SetOf(vec![Sample::Str]));
    values.push(Val::SetOf(vec![Sample::Int, Sample::Str]));
    values
}

/// Reference membership for the scalar-and-set fragment, the oracle the
/// structural subtyping decision is checked against.
fn member_v(schema: &Schema, value: &Val) -> bool {
    match schema {
        Schema::Anything(_) => true,
        Schema::Nothing => false,
        Schema::Coll { element, .. } => match value {
            Val::SetOf(elements) => elements.iter().all(|&e| member(element, e)),
            Val::Scalar(_) => false,
        },
        Schema::Union(members) => members.iter().any(|m| member_v(m, value)),
        Schema::Intersection(members) => members.iter().all(|m| member_v(m, value)),
        Schema::Complement(inner) => !member_v(inner, value),
        scalar => match value {
            Val::Scalar(sample) => member(scalar, *sample),
            Val::SetOf(_) => false,
        },
    }
}

/// A generator over scalars, sets of scalar schemas, and their Boolean
/// combinations — the fragment the `member_v` oracle covers.
fn scalar_or_set_schema() -> impl Strategy<Value = Schema> {
    let leaf = prop_oneof![
        Just(Schema::ANYTHING),
        Just(Schema::Nothing),
        Just(Schema::NoneType),
        Just(Schema::Bool),
        Just(Schema::Int),
        Just(Schema::Float),
        Just(Schema::Str),
        Just(Schema::Bytes),
        scalar_schema().prop_map(Schema::set),
    ];
    leaf.prop_recursive(3, 16, 3, |inner| {
        prop_oneof![
            proptest::collection::vec(inner.clone(), 1..3).prop_map(|m| Schema::Union(m.into())),
            proptest::collection::vec(inner.clone(), 1..3)
                .prop_map(|m| Schema::Intersection(m.into())),
            inner.prop_map(|s| Schema::Complement(Arc::new(s))),
        ]
    })
}

fn constraint() -> impl Strategy<Value = Constraint> {
    prop_oneof![
        (0usize..3).prop_map(|i| Constraint::Ge(OperandIx::new(i))),
        (0usize..3).prop_map(|i| Constraint::Le(OperandIx::new(i))),
        (0usize..8).prop_map(Constraint::MinLen),
        (0usize..8).prop_map(Constraint::MaxLen),
        Just(Constraint::Regex("a+".into())),
    ]
}

/// A generator over the whole structural fragment — sequences, sets, records,
/// and refinements as well as scalars and Boolean combinations. The decision
/// procedures stay conservative here, so this drives the *sound* invariants
/// (termination, idempotent normalization, the order laws) rather than the
/// value oracle, mirroring on the stable gate what the coverage-guided fuzz
/// targets explore.
fn structural_schema() -> impl Strategy<Value = Schema> {
    let leaf = prop_oneof![
        Just(Schema::ANYTHING),
        Just(Schema::ANY),
        Just(Schema::Nothing),
        Just(Schema::NoneType),
        Just(Schema::Bool),
        Just(Schema::Int),
        Just(Schema::Float),
        Just(Schema::Str),
        Just(Schema::Bytes),
        (0usize..3).prop_map(|i| Schema::Literal(ConstIx::new(i))),
        (0usize..3).prop_map(|i| Schema::Instance(ClassIx::new(i))),
    ];
    leaf.prop_recursive(4, 32, 3, |inner| {
        prop_oneof![
            proptest::collection::vec(inner.clone(), 1..3).prop_map(|m| Schema::Union(m.into())),
            proptest::collection::vec(inner.clone(), 1..3)
                .prop_map(|m| Schema::Intersection(m.into())),
            inner.clone().prop_map(|s| Schema::Complement(Arc::new(s))),
            inner.clone().prop_map(Schema::set),
            inner.clone().prop_map(Schema::frozen_set),
            (inner.clone(), proptest::collection::vec(constraint(), 0..3)).prop_map(
                |(base, constraints)| Schema::Refine {
                    base: Arc::new(base),
                    constraints: constraints.into(),
                }
            ),
            inner.clone().prop_map(|s| Schema::Seq {
                container: SeqKind::List,
                shape: SeqShape::homogeneous(s),
            }),
            (inner.clone(), inner).prop_map(|(field, default)| Schema::KeyedMap {
                fields: vec![Field {
                    name: "a".into(),
                    schema: field,
                    required: true,
                }]
                .into(),
                defaults: vec![MapClause {
                    key: Schema::Str,
                    value: default
                }]
                .into(),
            }),
        ]
    })
}

/// A universe no walk reads as one, beside a subject with no widening.
///
/// The covering split for
/// [`a_universal_supertype_bounds_a_subject_that_does_not_lower`], drawn
/// deliberately. Both halves have to arrive together and the pair is out of
/// reach by drawing: eight thousand pairs over [`structural_schema`] built it
/// not once, and the nightly fuzzer took an accumulated corpus and a night.
///
/// **The supertype.** `⊤` beside anything is the universe and the fast region
/// fold says so -- until a member whose region it cannot read stops the fold,
/// and a member behind that one cannot reopen the answer. Two negations then
/// wrap the union, and the contravariant rule turns `¬X ⊆ ¬Y` into `Y ⊆ X`,
/// which moves the inner complement to the *subject* side. What answers there
/// is the empty-subject bound, and it answers only if the emptiness fold reads
/// `¬(list | ⊤)` as empty -- which takes the complete region reading, not the
/// fast one that stops on the sequence.
///
/// **The subject.** A class the pool cannot order has no floor to narrow to,
/// so a complement of one has no widening to complement, and the set
/// representation cannot form a difference for the pair at all. That is what
/// makes the pair the covering one: the second decider is not merely dearer
/// here, it is unavailable, so whatever answers has to be a rule.
///
/// **Why the stopping member is a sequence of no positions and nothing else.**
/// The property asserts its own premise rather than guarding on it, so every
/// draw has to be one the emptiness decider *proves* universal, and it proves
/// `¬¬¬(X | ⊤)` empty only where it can build `X`'s complement. A list or set
/// of an element type is where that stops -- `list[int]` leaves the premise
/// undecided, which is a conservatism of its own and not this pair's -- so the
/// draw is over the two containers whose empty shape it settles.
fn a_pair_only_the_supertype_settles() -> impl Strategy<Value = (Schema, Schema)> {
    let opaque = (0usize..3).prop_map(|i| Schema::Instance(ClassIx::new(i)));
    let subject = prop_oneof![
        opaque
            .clone()
            .prop_map(|class| Schema::Complement(Arc::new(class))),
        opaque.prop_map(|class| Schema::Complement(Arc::new(Schema::Intersection(
            vec![class].into()
        )))),
    ];
    let stops_the_fold =
        prop_oneof![Just(SeqKind::List), Just(SeqKind::Tuple)].prop_map(|container| Schema::Seq {
            container,
            shape: SeqShape::default(),
        });
    (subject, stops_the_fold).prop_map(|(subject, member)| {
        let universe = Schema::Union(vec![member, Schema::ANYTHING].into());
        let spelled = Schema::Complement(Arc::new(Schema::Complement(Arc::new(universe))));
        (subject, spelled)
    })
}

/// A complement with no descriptor, below the complement of a pattern only the
/// set representation empties.
///
/// **The supertype** is a pattern beside a length shorter than the pattern's
/// shortest match, which no string satisfies and the rules cannot empty, under
/// a complement: bare, in a refinement carrying no constraint, or in a union of
/// one. **The subject** is the complement of a predicate's refinement, a
/// class or a literal, none of which `NoLeafRelations` lets the set
/// representation build, so the pair goes to the contravariant rule, and the
/// emptiness it needs is the supertype's inner set's alone.
fn a_complement_below_the_complement_of_an_empty_pattern() -> impl Strategy<Value = (Schema, Schema)>
{
    let opaque = prop_oneof![
        (0usize..2, 0usize..3).prop_map(|(length, predicate)| Schema::refine(
            Schema::Str,
            vec![
                Constraint::MaxLen(length),
                Constraint::Predicate(PredIx::new(predicate)),
            ]
        )),
        (0usize..3).prop_map(|i| Schema::Instance(ClassIx::new(i))),
        (0usize..3).prop_map(|i| Schema::Literal(ConstIx::new(i))),
    ];
    let empty = prop_oneof![Just(("x", 0usize)), Just(("ab+", 1)), Just(("[0-9]{3}", 2))]
        .prop_flat_map(|(pattern, shortest)| {
            (0..=shortest).prop_map(move |length| {
                Schema::refine(
                    Schema::Str,
                    vec![
                        Constraint::Regex(pattern.to_owned()),
                        Constraint::MaxLen(length),
                    ],
                )
            })
        });
    (opaque, empty, 0usize..3).prop_map(|(opaque, empty, spelling)| {
        let universe = Schema::Complement(Arc::new(empty));
        let spelled = match spelling {
            0 => universe,
            1 => Schema::Refine {
                base: Arc::new(universe),
                constraints: Vec::new().into(),
            },
            _ => Schema::Union(vec![universe].into()),
        };
        (Schema::Complement(Arc::new(opaque)), spelled)
    })
}

/// A subject holding a reference past the end of the table, beside a literal.
///
/// **The reference** names a set no query can read, so the rule that unfolds
/// the subject has no definition to descend into. **The literal** keeps the
/// set reading out: lowering it takes a pool and `NoLeafRelations` has none,
/// so the union as a whole goes to the rules. Without the literal the set
/// reading decides the pair by itself -- it widens a reference it cannot
/// resolve to the top, and the top is below the universe -- and the pair
/// holds whatever the rules say, which is a law that cannot fail.
///
/// Each sits at a drawn depth of one-member unions, beside members that
/// resolve or need no table, in a drawn order: the fuzzer's pair nested the
/// reference three unions deep, and a rule that reads the top-level members
/// alone is a rule about the spelling.
fn a_subject_holding_a_reference_nothing_resolves() -> impl Strategy<Value = Schema> {
    let nested = |leaf: BoxedStrategy<Schema>| {
        (leaf, 0usize..4).prop_map(|(leaf, depth)| {
            (0..depth).fold(leaf, |inner, _| Schema::Union(vec![inner].into()))
        })
    };
    let unresolved = (2usize..6).prop_map(|i| Schema::Ref(DefIx::new(i)));
    let literal = (0usize..3).prop_map(|i| Schema::Literal(ConstIx::new(i)));
    let beside = prop_oneof![
        Just(Schema::Str),
        Just(Schema::Bool),
        Just(Schema::Ref(DefIx::new(0))),
        Just(Schema::Ref(DefIx::new(1))),
    ];
    (
        nested(unresolved.boxed()),
        nested(literal.boxed()),
        prop::collection::vec(beside, 0..3),
    )
        .prop_flat_map(|(reference, literal, rest)| {
            let mut members = vec![reference, literal];
            members.extend(rest);
            Just(members).prop_shuffle()
        })
        .prop_map(|members| Schema::Union(members.into()))
}

/// A universe spelled as a member beside its complement, each at a drawn
/// depth of unions, beside members the set reading builds, in a drawn order.
///
/// **The member** is a sequence of no positions, which the region partition
/// cannot read, so the walk passes it over and the rules read the union one
/// De Morgan step in. It is one level deep and the set reading builds it
/// without a pool, which keeps the premise provable under `NoLeafRelations`:
/// the premise lowers the supertype's complement, and a union nested past a
/// level more would put that complement past [`DEPTH`](crate::descr::lower::DEPTH)
/// and fail the premise rather than the conclusion. **The depths** are drawn
/// on both sides, as in [`a_subject_holding_a_reference_nothing_resolves`]:
/// the fuzzer's supertype nests the member in a union of one, and a rule
/// that reads the top-level members alone is a rule about the spelling.
fn a_universe_through_nested_unions() -> impl Strategy<Value = Schema> {
    let nested = |leaf: Schema, depth: usize| {
        (0..depth).fold(leaf, |inner, _| Schema::Union(vec![inner].into()))
    };
    let member =
        prop_oneof![Just(SeqKind::List), Just(SeqKind::Tuple)].prop_map(|container| Schema::Seq {
            container,
            shape: SeqShape::default(),
        });
    let beside = prop_oneof![Just(Schema::Str), Just(Schema::Bool)];
    (
        member,
        0usize..2,
        0usize..2,
        prop::collection::vec(beside, 0..3),
    )
        .prop_flat_map(move |(member, outer, inner, rest)| {
            let mut members = vec![
                nested(Schema::Complement(Arc::new(member.clone())), outer),
                nested(member, inner),
            ];
            members.extend(rest);
            Just(members).prop_shuffle()
        })
        .prop_map(|members| Schema::Union(members.into()))
}

/// A structural schema nested in unions of one, one level past the depth the
/// set reading descends, so the rules answer for it, as they did for the
/// fuzzer's subject.
fn a_subject_past_the_set_readings_depth() -> impl Strategy<Value = Schema> {
    structural_schema().prop_map(|schema| {
        (0..=crate::descr::lower::DEPTH).fold(schema, |inner, _| Schema::Union(vec![inner].into()))
    })
}

/// The universe as a definition spells it: the top, the gradual `Any`, and
/// the top beside a member the fast region fold stops on, in either order.
fn a_universe_spelling() -> impl Strategy<Value = Schema> {
    let set_of_str = Schema::Coll {
        container: CollKind::Set,
        element: Arc::new(Schema::Str),
    };
    prop_oneof![
        Just(Schema::ANYTHING),
        Just(Schema::ANY),
        Just(Schema::Union(
            vec![Schema::ANYTHING, set_of_str.clone()].into()
        )),
        Just(Schema::Union(vec![set_of_str, Schema::ANYTHING].into())),
    ]
}

/// A refinement by a pattern beside the complement of one with the same
/// constraints, each over `str` or `Anything`, shuffled among a few other
/// members: the universe, since a pattern admits only strings and both denote
/// the strings the constraints admit, however the two bases are spelled.
fn a_universe_through_a_pattern_over_two_bases() -> impl Strategy<Value = Schema> {
    // The bases the set reading lowers a pattern over, so the premise below is
    // proved; the rule itself reads any base that holds every string.
    let base = prop_oneof![Just(Schema::Str), Just(Schema::ANYTHING)];
    let constraints = (
        prop_oneof![Just("[0-9]*"), Just("a+"), Just("x|y")],
        prop::option::of(0usize..3),
    )
        .prop_map(|(pattern, shortest)| {
            let mut constraints = vec![Constraint::Regex(pattern.to_owned())];
            constraints.extend(shortest.map(Constraint::MinLen));
            constraints
        });
    let beside = prop_oneof![
        Just(Schema::Int),
        Just(Schema::Bool),
        Just(Schema::NoneType)
    ];
    (
        base.clone(),
        base,
        constraints,
        prop::collection::vec(beside, 0..3),
    )
        .prop_flat_map(|(ours, theirs, constraints, rest)| {
            let refined = |base: Schema| Schema::Refine {
                base: Arc::new(base),
                constraints: constraints.clone().into(),
            };
            let mut members = vec![Schema::Complement(Arc::new(refined(ours))), refined(theirs)];
            members.extend(rest);
            Just(members).prop_shuffle()
        })
        .prop_map(|members| Schema::Union(members.into()))
}

/// A schema with a `Ref(0)` reachable somewhere inside it, for the
/// guardedness property below: the reference is what the check looks for, so
/// a generator that never produces one proves nothing.
fn schema_holding_a_ref() -> impl Strategy<Value = Schema> {
    let leaf = prop_oneof![
        Just(Schema::Ref(DefIx::new(0))),
        Just(Schema::Int),
        Just(Schema::Str),
        Just(Schema::ANYTHING),
    ];
    leaf.prop_recursive(4, 24, 3, |inner| {
        prop_oneof![
            prop::collection::vec(inner.clone(), 1..3).prop_map(|m| Schema::Union(m.into())),
            prop::collection::vec(inner.clone(), 1..3).prop_map(|m| Schema::Intersection(m.into())),
            inner.clone().prop_map(|s| Schema::Complement(Arc::new(s))),
            inner.clone().prop_map(|s| Schema::Refine {
                base: Arc::new(s),
                constraints: vec![Constraint::MinLen(1)].into(),
            }),
            inner.clone().prop_map(Schema::set),
            inner
                .clone()
                .prop_map(|s| Schema::list(SeqShape::homogeneous(s))),
            inner.prop_map(|s| Schema::record(
                vec![Field {
                    name: "f".into(),
                    schema: s,
                    required: true,
                }],
                Openness::Closed,
            )),
        ]
    })
}

proptest! {
    // THEORY: guarded-recursion
    /// `Guarded::Yes` absorbs: once a structural constructor has been crossed,
    /// no reference below it is ever reported unguarded, however the algebraic
    /// combinators nest underneath.
    ///
    /// This is the argument the check rests on: `occurs_unguarded` states no
    /// arm per constructor, only one rule joining each node's own guard
    /// (`guards_children`) onto the one it inherited, and the absorption is
    /// what makes that one rule enough. Pinned as a property rather than
    /// asserted in a comment, so a change to the join that breaks it fails
    /// here.
    #[test]
    fn structural_constructors_absorb_the_guard(s in schema_holding_a_ref()) {
        prop_assert!(!s.occurs_unguarded(DefIx::new(0), Guarded::Yes));
    }

    // THEORY: guarded-recursion
    /// The same schema read from the top is unguarded exactly when some
    /// occurrence of the reference is reachable through algebraic combinators
    /// alone -- the observable half of the check, and the one a recursive
    /// definition's soundness rests on.
    #[test]
    fn a_reference_under_only_combinators_is_unguarded(s in schema_holding_a_ref()) {
        fn reachable_through_combinators(s: &Schema) -> bool {
            match s {
                Schema::Ref(id) => *id == DefIx::new(0),
                Schema::Union(es) | Schema::Intersection(es) => {
                    es.iter().any(reachable_through_combinators)
                }
                Schema::Complement(e) => reachable_through_combinators(e),
                Schema::Refine { base, .. } => reachable_through_combinators(base),
                _ => false,
            }
        }
        prop_assert_eq!(
            s.occurs_unguarded(DefIx::new(0), Guarded::No),
            reachable_through_combinators(&s)
        );
    }

    // THEORY: a-sequence-splits-across-a-union
    /// A pair of scalars against a union of pairs of scalars decides exactly as
    /// the values do: the pair is below the union when every pair of samples it
    /// holds lies in some branch, and refuted when one does not.
    ///
    /// The product rule's own fragment, and the one where a sample per kind is
    /// an exact oracle, so the law holds both answers and admits no decline.
    /// The union is built raw so its branches reach the rule unfolded.
    #[test]
    fn the_product_rule_decides_scalar_pairs_as_the_values_do(
        subject in proptest::collection::vec(scalar_schema(), 2),
        branches in proptest::collection::vec(
            proptest::collection::vec(scalar_schema(), 2),
            0..6,
        ),
    ) {
        let pair = |parts: &[Schema]| Schema::Seq {
            container: SeqKind::Tuple,
            shape: SeqShape::fixed(parts.iter().cloned()),
        };
        let covered = SAMPLES.iter().all(|&x| {
            SAMPLES.iter().all(|&y| {
                !(member(&subject[0], x) && member(&subject[1], y))
                    || branches
                        .iter()
                        .any(|branch| member(&branch[0], x) && member(&branch[1], y))
            })
        });
        let union = Schema::Union(branches.iter().map(|b| pair(b)).collect::<Vec<_>>().into());
        prop_assert_eq!(
            pair(&subject).subtype_relation_under(&union, &NoLeafRelations, &[]),
            Relation::decided(covered)
        );
    }

    #[test]
    fn scalar_decision_matches_the_value_oracle(a in scalar_schema(), b in scalar_schema()) {
        let a_empty = SAMPLES.iter().all(|&v| !member(&a, v));
        prop_assert_eq!(a.is_empty(), a_empty);

        let a_sub_b = SAMPLES.iter().all(|&v| !member(&a, v) || member(&b, v));
        let b_sub_a = SAMPLES.iter().all(|&v| !member(&b, v) || member(&a, v));
        prop_assert_eq!(a.is_subtype_of(&b), a_sub_b);
        prop_assert_eq!(a.is_equivalent(&b), a_sub_b && b_sub_a);
    }

    /// The lattice bounds, stated over the PROPERTY rather than over the
    /// atoms. `Nothing ≤ b` and `a ≤ Anything` are the cases everything
    /// else already asserted, and asserting only those is a rule confirming
    /// itself: a schema that denotes the empty set without being spelled
    /// `Nothing` is never the subject. This generator produces such schemas
    /// constantly -- a canceling intersection is two leaves away.
    ///
    /// This is a COMPLETENESS assertion, which the procedure does not make
    /// in general; it is assertable here because emptiness is decided on
    /// this fragment, so the premise is a proof rather than a guess.
    #[test]
    fn the_lattice_bounds_hold_over_emptiness_not_over_the_atoms(
        a in scalar_or_set_schema(),
        b in scalar_or_set_schema(),
    ) {
        if a.is_empty() {
            prop_assert!(a.is_subtype_of(&b), "empty {a:?} not below {b:?}");
        }
        if Schema::Complement(Arc::new(b.clone())).is_empty() {
            prop_assert!(a.is_subtype_of(&b), "{a:?} not below universal {b:?}");
        }
    }

    /// The two bounds again, over the fragment the value oracle cannot decide.
    ///
    /// The law above is stated where emptiness is *exact*, so its premise is a
    /// proof by construction. Here the premise is a proof for a different
    /// reason: `is_empty` is sound, so a `true` from it is a proof whatever
    /// fragment it was asked on -- and the conclusion is then a completeness
    /// claim about the procedure over records, sequences, collections and
    /// refinements, which is where the atoms-only reading has nothing to say.
    ///
    /// Neither half needs a value: both sides are the procedure answering
    /// about itself, which is what lets this run over a fragment no oracle
    /// models.
    #[test]
    fn the_lattice_bounds_hold_over_the_shaped_fragment(
        a in decidable_schema(),
        b in decidable_schema(),
    ) {
        if a.is_empty() {
            prop_assert!(a.is_subtype_of(&b), "empty {a:?} not below {b:?}");
        }
        if Schema::Complement(Arc::new(b.clone())).is_empty() {
            prop_assert!(a.is_subtype_of(&b), "{a:?} not below universal {b:?}");
        }
    }

    /// The universe bound where the **subject takes no part in it**.
    ///
    /// `A ⊆ U` for every `A`, including the `A` no reading can build. The
    /// premise is a proof of emptiness and emptiness is sound, so the
    /// supertype here really is the universe however it was spelled -- which
    /// makes the conclusion a completeness claim, and the one the fuzz target
    /// asserts of every pair it draws.
    #[test]
    fn a_universal_supertype_bounds_a_subject_that_does_not_lower(
        (a, b) in a_pair_only_the_supertype_settles(),
    ) {
        prop_assert!(
            Schema::Complement(Arc::new(b.clone())).is_empty(),
            "the premise: {b:?} is the universe"
        );
        prop_assert!(a.is_subtype_of(&b), "{a:?} not below universal {b:?}");
    }

    /// The universe bound where the subject is **a complement no reading
    /// builds**.
    ///
    /// The contravariant rule turns `¬A ⊆ ¬B` into `B ⊆ A`, so the emptiness
    /// that makes `¬B` the universe becomes the subject's, which the rules
    /// cannot read off a pattern beside a length. The premise is a proof of
    /// emptiness, so the conclusion is the completeness claim the fuzz target
    /// asserts of every pair it draws.
    #[test]
    fn the_complement_of_an_empty_pattern_bounds_a_complement_that_does_not_lower(
        (a, b) in a_complement_below_the_complement_of_an_empty_pattern(),
    ) {
        prop_assert!(
            Schema::Complement(Arc::new(b.clone())).is_empty(),
            "the premise: {b:?} is the universe"
        );
        prop_assert!(a.is_subtype_of(&b), "{a:?} not below universal {b:?}");
    }

    /// The universe bound where the subject names a set **no table resolves**.
    ///
    /// The supertype is a reference whose definition is the universe, so the
    /// bound is read by unfolding the *supertype*, and that reading needs
    /// nothing from the subject -- every set is below the universe, one nobody
    /// can read included. The premise is a proof of emptiness under the same
    /// table, so the conclusion is the completeness claim the fuzz target
    /// asserts of every pair it draws, and a declined reference fails it.
    #[test]
    fn a_reference_to_the_universe_bounds_a_subject_no_table_resolves(
        a in a_subject_holding_a_reference_nothing_resolves(),
        universe in a_universe_spelling(),
    ) {
        let defs = [Schema::Int, universe];
        let b = Schema::Ref(DefIx::new(1));
        prop_assert!(
            Schema::Complement(Arc::new(b.clone())).is_empty_under(&defs),
            "the premise: {b:?} is the universe under {defs:?}"
        );
        prop_assert!(
            a.is_subtype_of_under(&b, &NoLeafRelations, &defs),
            "{a:?} not below universal {b:?} under {defs:?}"
        );
    }

    /// The universe bound where the supertype's pair sits in **nested
    /// unions**.
    ///
    /// `X ∪ (Y ∪ Z)` is `X ∪ Y ∪ Z`, so a member beside its own complement
    /// covers the universe at whatever depth of unions either sits. The
    /// premise is a proof of emptiness, the set reading's, and the subject is
    /// past that reading, so the conclusion is the rules' alone: the
    /// completeness claim the fuzz target asserts of every pair it draws.
    #[test]
    fn a_universe_through_nested_unions_bounds_a_subject_past_the_sets(
        a in a_subject_past_the_set_readings_depth(),
        b in a_universe_through_nested_unions(),
    ) {
        prop_assert!(
            Schema::Complement(Arc::new(b.clone())).is_empty(),
            "the premise: {b:?} is the universe"
        );
        prop_assert!(a.is_subtype_of(&b), "{a:?} not below universal {b:?}");
    }

    #[test]
    fn structural_subtyping_is_sound(a in scalar_or_set_schema(), b in scalar_or_set_schema()) {
        prop_assert!(a.is_subtype_of(&a)); // reflexivity holds everywhere
        // Soundness: a claimed subtype never accepts a sample the supertype rejects.
        if a.is_subtype_of(&b) {
            for value in &samples_v() {
                prop_assert!(!member_v(&a, value) || member_v(&b, value));
            }
        }
    }

    /// Construction reaches its normal form in one pass: building a built
    /// schema again gives the same term.
    #[test]
    fn construction_is_idempotent(a in schema()) {
        let once = built(&a);
        prop_assert_eq!(once.clone(), built(&once));
    }

    // THEORY: lattice-theory, property-testing, each-kind-is-closed
    /// The laws, as statements about the *sets* two schemas denote.
    ///
    /// The properties below them compare two built schemas for structural
    /// equality, which is a property of the constructors: it says the normal
    /// form does not depend on the order the members were written in. That is
    /// worth holding and it is not the law. The law is that the two sides admit
    /// the same values, and over the fragment the oracle decides exactly, that
    /// is what this checks.
    #[test]
    fn the_lattice_laws_hold_of_the_sets(
        a in scalar_or_set_schema(),
        b in scalar_or_set_schema(),
        c in scalar_or_set_schema(),
    ) {
        let same = |left: &Schema, right: &Schema| {
            samples_v().iter().all(|value| member_v(left, value) == member_v(right, value))
        };
        // Commutativity.
        prop_assert!(same(&union(a.clone(), b.clone()), &union(b.clone(), a.clone())));
        prop_assert!(same(
            &intersection(a.clone(), b.clone()),
            &intersection(b.clone(), a.clone()),
        ));
        // Associativity.
        prop_assert!(same(
            &union(a.clone(), union(b.clone(), c.clone())),
            &union(union(a.clone(), b.clone()), c.clone()),
        ));
        prop_assert!(same(
            &intersection(a.clone(), intersection(b.clone(), c.clone())),
            &intersection(intersection(a.clone(), b.clone()), c.clone()),
        ));
        // Idempotence.
        prop_assert!(same(&union(a.clone(), a.clone()), &a));
        prop_assert!(same(&intersection(a.clone(), a.clone()), &a));
        // The bounds.
        prop_assert!(same(&union(a.clone(), Schema::Nothing), &a));
        prop_assert!(same(&intersection(a.clone(), Schema::ANYTHING), &a));
        prop_assert!(same(&union(a.clone(), Schema::ANYTHING), &Schema::ANYTHING));
        prop_assert!(same(&intersection(a.clone(), Schema::Nothing), &Schema::Nothing));
        // Distributivity, which the constructors do not apply at all, so no
        // structural property below could state it.
        prop_assert!(same(
            &intersection(a.clone(), union(b.clone(), c.clone())),
            &union(intersection(a.clone(), b.clone()), intersection(a.clone(), c.clone())),
        ));
        prop_assert!(same(
            &union(a.clone(), intersection(b.clone(), c.clone())),
            &intersection(union(a.clone(), b.clone()), union(a.clone(), c.clone())),
        ));
        // Absorption, likewise.
        prop_assert!(same(&union(a.clone(), intersection(a.clone(), b.clone())), &a));
        prop_assert!(same(&intersection(a.clone(), union(a.clone(), b.clone())), &a));
    }

    // THEORY: kinds-decompose-emptiness
    /// A difference is the meet with the complement, to the form: a kind the
    /// subject holds no line of holds no line of either, and every other kind is
    /// that one meet. It charges fewer units, so a draw that spent the allowance
    /// may land on another spelling of one set and is not compared.
    #[test]
    fn a_difference_is_the_meet_with_the_complement(
        a in decidable_schema(),
        b in decidable_schema(),
    ) {
        let _held = budget::law();
        let (Some(a), Some(b)) = (lower(&a, &CorpusOracle), lower(&b, &CorpusOracle)) else {
            return Ok(());
        };
        let (minus, met) = (a.minus(&b), a.intersect(&b.complement()));
        if budget::spend() {
            prop_assert_eq!(minus, met);
        }
    }

    // THEORY: kinds-decompose-emptiness
    /// What a set leaves reads as its complement's emptiness does, a part at a
    /// time, however few of the parts it holds.
    #[test]
    fn what_a_set_leaves_is_what_its_complement_holds(a in decidable_schema()) {
        let _held = budget::law();
        let Some(a) = lower(&a, &CorpusOracle) else {
            return Ok(());
        };
        let a = Arc::new(a);
        let (left, read) = (Guard::leaves(&a), Descr::complement(&a).emptiness());
        if budget::spend() {
            prop_assert_eq!(left, read);
        }
    }

    /// The complement laws, as statements about the sets.
    #[test]
    fn the_complement_laws_hold_of_the_sets(
        a in scalar_or_set_schema(),
        b in scalar_or_set_schema(),
    ) {
        let same = |left: &Schema, right: &Schema| {
            samples_v().iter().all(|value| member_v(left, value) == member_v(right, value))
        };
        prop_assert!(same(&not(not(a.clone())), &a));
        prop_assert!(same(&union(a.clone(), not(a.clone())), &Schema::ANYTHING));
        prop_assert!(same(&intersection(a.clone(), not(a.clone())), &Schema::Nothing));
        prop_assert!(same(
            &not(union(a.clone(), b.clone())),
            &intersection(not(a.clone()), not(b.clone())),
        ));
        prop_assert!(same(
            &not(intersection(a.clone(), b.clone())),
            &union(not(a.clone()), not(b.clone())),
        ));
    }

    // THEORY: a-universe-is-a-set
    /// The sets below a set are a Boolean algebra whose top is that set and whose
    /// complement of `s` is `u ∧ ¬s`, and inclusion read there is one question of
    /// the whole model: a universe needs no parameter on the algebra.
    #[test]
    fn the_sets_below_a_universe_are_a_boolean_algebra(
        u in scalar_or_set_schema(),
        a in scalar_or_set_schema(),
        b in scalar_or_set_schema(),
    ) {
        let same = |left: &Schema, right: &Schema| {
            samples_v().iter().all(|value| member_v(left, value) == member_v(right, value))
        };
        let within = |s: &Schema| intersection(u.clone(), s.clone());
        let outside = |s: &Schema| intersection(u.clone(), not(s.clone()));
        prop_assert!(same(&union(within(&a), outside(&a)), &u));
        prop_assert!(same(&intersection(within(&a), outside(&a)), &Schema::Nothing));
        prop_assert!(same(
            &outside(&union(a.clone(), b.clone())),
            &intersection(outside(&a), outside(&b)),
        ));
        prop_assert!(same(
            &outside(&intersection(a.clone(), b.clone())),
            &union(outside(&a), outside(&b)),
        ));
        // A proof below the universe holds of every sample inside it, and a meet
        // proved empty holds none: both readings of `u ∧ a ∧ ¬b = ∅`.
        if within(&a).is_subtype_of(&within(&b)) {
            for value in &samples_v() {
                prop_assert!(!member_v(&within(&a), value) || member_v(&b, value));
            }
        }
        if intersection(within(&a), not(b.clone())).is_empty() {
            for value in &samples_v() {
                prop_assert!(!member_v(&within(&a), value) || member_v(&b, value));
            }
        }
    }

    /// Building two sides of a law reaches one normal form. A property of the
    /// constructors, not of the algebra: the law itself is above.
    #[test]
    fn union_and_intersection_commute(a in schema(), b in schema()) {
        let (a, b) = (built(&a), built(&b));
        prop_assert_eq!(
            Schema::union([a.clone(), b.clone()]),
            Schema::union([b.clone(), a.clone()])
        );
        prop_assert_eq!(Schema::meet([a.clone(), b.clone()]), Schema::meet([b, a]));
    }

    /// The complement laws, as construction folds them: a join holding a set
    /// and its complement is the top, and a meet holding them the bottom, as
    /// terms -- `==` and `hash` read the fold. Whatever the set is built from,
    /// a union flattened into the join or a meet into the meet included. A
    /// schema construction cannot read as a set, a class among its atoms,
    /// declines, which is the one exception the page states, so the draw
    /// holds no class.
    /// A refinement of a refinement holds what the one refinement of their
    /// constraints holds [JV20, §3.2], however the two are written apart.
    #[test]
    fn refining_a_refinement_is_refining_once(
        base in set_schema(),
        split in 0usize..=3,
    ) {
        let base = built(&base);
        let all = vec![
            Constraint::MinLen(1),
            Constraint::MaxLen(9),
            Constraint::Regex("a".to_owned()),
        ];
        let (first, second) = all.split_at(split.min(all.len()));
        let apart = Schema::refine(Schema::refine(base.clone(), first.to_vec()), second.to_vec());
        prop_assert_eq!(apart, Schema::refine(base.clone(), all.clone()));
    }

    #[test]
    fn construction_folds_a_set_and_its_complement(a in set_schema()) {
        let a = built(&a);
        // The detector: a draw construction does not read as a set would make
        // the two equalities below a claim the page does not make.
        prop_assert!(crate::oracle::denotes_a_set_within(&a, &NoLeafRelations, &[]));
        prop_assert_eq!(
            Schema::union([a.clone(), a.clone().complement()]),
            Schema::ANYTHING,
            "{:?} | its complement stood", a
        );
        prop_assert_eq!(
            Schema::meet([a.clone(), a.clone().complement()]),
            Schema::Nothing,
            "{:?} & its complement stood", a
        );
    }

    #[test]
    fn union_and_intersection_associate(a in schema(), b in schema(), c in schema()) {
        let (a, b, c) = (built(&a), built(&b), built(&c));
        prop_assert_eq!(
            Schema::union([a.clone(), Schema::union([b.clone(), c.clone()])]),
            Schema::union([Schema::union([a.clone(), b.clone()]), c.clone()])
        );
        prop_assert_eq!(
            Schema::meet([a.clone(), Schema::meet([b.clone(), c.clone()])]),
            Schema::meet([Schema::meet([a, b]), c])
        );
    }

    #[test]
    fn idempotence(a in schema()) {
        let a = built(&a);
        prop_assert_eq!(Schema::union([a.clone(), a.clone()]), a.clone());
        prop_assert_eq!(Schema::meet([a.clone(), a.clone()]), a);
    }

    #[test]
    fn identities(a in schema()) {
        let a = built(&a);
        prop_assert_eq!(Schema::union([a.clone(), Schema::Nothing]), a.clone());
        prop_assert_eq!(Schema::meet([a.clone(), Schema::ANYTHING]), a.clone());
        prop_assert_eq!(Schema::union([a.clone(), Schema::ANYTHING]), Schema::ANYTHING);
        prop_assert_eq!(Schema::meet([a, Schema::Nothing]), Schema::Nothing);
    }

    #[test]
    fn double_negation(a in schema()) {
        prop_assert_eq!(built(&not(not(a.clone()))), built(&a));
    }

    /// De Morgan, asserted over the values rather than over the two forms.
    ///
    /// The constructors do not push a complement inward, and their normal form
    /// is not canonical -- so `built(a) == built(b)` is not an equivalence
    /// test, and a law that spells it as one is asserting *confluence*: that
    /// two rewrite sequences reach one form. The two sides here are two terms:
    /// the left complements a join, and the right meets the complements, and
    /// any sound fold that fires on one side only fails such a law.
    ///
    /// What de Morgan actually claims is about the values, and that is what
    /// this asserts: both forms, written and built, admit the same values over
    /// the corpus. The deciders are asked too, in the one direction that
    /// is a defect rather than a decline -- neither may *refute* a pair the law
    /// says is one set.
    #[test]
    fn de_morgan(a in decidable_schema(), b in decidable_schema()) {
        let pool = const_pool();
        // Both forms: the complement of a join is the meet of the complements,
        // and the complement of a meet is the join of the complements.
        let pairs = [
            (
                not(union(a.clone(), b.clone())),
                intersection(not(a.clone()), not(b.clone())),
            ),
            (
                not(intersection(a.clone(), b.clone())),
                union(not(a.clone()), not(b.clone())),
            ),
        ];
        let universe = boundary_values(&[&a, &b]);
        for (left, right) in pairs {
            for value in &universe {
                let held = member_full(&left, value, &pool);
                prop_assert_eq!(
                    held,
                    member_full(&right, value, &pool),
                    "{:?} tells {:?} and {:?} apart",
                    value, left, right
                );
                // And building moves no value of either, which is the
                // property the structural form stands in for.
                prop_assert_eq!(held, member_full(&built(&left), value, &pool));
                prop_assert_eq!(held, member_full(&built(&right), value, &pool));
            }
            prop_assert_ne!(
                left.subtype_relation(
                    &right,
                    &NoLeafRelations,
                    &[],
                    &crate::decision::Budget::new(DECISION_BUDGET),
                ),
                Relation::Fails,
                "the rules refuted one side of de Morgan against the other"
            );
            prop_assert_ne!(
                right.subtype_relation(
                    &left,
                    &NoLeafRelations,
                    &[],
                    &crate::decision::Budget::new(DECISION_BUDGET),
                ),
                Relation::Fails,
                "the rules refuted one side of de Morgan against the other"
            );
        }
    }

    // THEORY: semantic-subtyping
    /// The placements the terms make on their own hold with no step to spend:
    /// `S ⊆ S ∪ T` and `S ∩ T ⊆ S`, over drawn schemas and the raw join and
    /// meet, which no fold reaches. A rule that spends before the placement is
    /// asked refuses both here -- the shape of an answer starved by rules ahead
    /// of it that have nothing to say about the pair.
    #[test]
    fn a_placement_by_identity_spends_no_step(a in schema(), b in schema()) {
        let spent = crate::decision::Budget::new(0);
        prop_assert_eq!(
            a.subtype_relation(&union(a.clone(), b.clone()), &NoLeafRelations, &[], &spent),
            Relation::Holds,
            "{:?} is a branch of the union and was not placed in it",
            a
        );
        prop_assert_eq!(
            intersection(a.clone(), b.clone()).subtype_relation(&a, &NoLeafRelations, &[], &spent),
            Relation::Holds,
            "{:?} is a member of the meet and the meet was not placed below it",
            a
        );
    }

    /// A schema read empty is below every schema [BBC+26, (uninhabited)], and
    /// one whose meet with another is read empty is below that one's
    /// complement [FCB08, §4.1]. The relation answers what the emptiness
    /// reading says of the same terms, over drawn shaped schemas, wherever the
    /// rules spent their steps on the way.
    #[test]
    fn what_is_read_empty_bounds_the_relation(a in shaped_schema(), b in shaped_schema()) {
        let _allowance = crate::descr::budget::law();
        let (a, b) = (built(&a), built(&b));
        if a.is_empty_with(&NoLeafRelations, &[]) {
            let below = a.subtype_relation_under(&b, &NoLeafRelations, &[]);
            prop_assert_eq!(below, Relation::Holds, "{:?} is read empty, below {:?}", a, b);
        }
        let meet = Schema::meet_within([a.clone(), b.clone()], &[]);
        if meet.is_empty_with(&NoLeafRelations, &[]) {
            let below = a.subtype_relation_under(&b.clone().complement(), &NoLeafRelations, &[]);
            prop_assert_eq!(below, Relation::Holds, "{:?} meets {:?} in nothing", a, b);
        }
    }

    // THEORY: emptiness-and-the-relation-below-nothing-are-two-procedures
    /// The relation below `nothing` and the emptiness reading ask one question
    /// by two procedures, and answer it alike: a schema is proved below
    /// `nothing` exactly where it is read empty, over a drawn schema and over
    /// the union of two, which the relation reads a member at a time. So is the
    /// universe proved below its complement, the same question one De Morgan
    /// step away, since `a ⊆ ¬s` is `a ∧ s = ∅` [FCB08, §4.1] and `anything ∧
    /// s` is `s`; the respelled pair reads that meet's emptiness as `is_empty`
    /// does.
    #[test]
    fn below_nothing_exactly_where_read_empty(a in shaped_schema(), b in shaped_schema()) {
        let _allowance = crate::descr::budget::law();
        for held in [built(&a), Schema::union_within([built(&a), built(&b)], &[])] {
            let empty = held.is_empty_with(&NoLeafRelations, &[]);
            let below = held.subtype_relation_under(&Schema::Nothing, &NoLeafRelations, &[]);
            prop_assert_eq!(below.holds(), empty, "{:?}: below nothing {:?}", held, below);
            let outside = Schema::ANYTHING.subtype_relation_under(
                &held.clone().complement(),
                &NoLeafRelations,
                &[],
            );
            prop_assert_eq!(
                outside.holds(),
                empty,
                "{:?}: anything below its complement {:?}",
                held,
                outside
            );
        }
    }

    // THEORY: an-opaque-part-has-two-bounds
    /// A meet of a set and the complement of another is read empty only where no answer of
    /// a class gives it a value: each class taken as every value where it widens the meet
    /// and as none under a complement, two occurrences of one class apart from each other,
    /// the meet still holds no sampled value.
    #[test]
    fn a_meet_read_empty_holds_nothing_whatever_a_class_answers(
        a in shaped_schema(),
        b in shaped_schema(),
    ) {
        let _allowance = crate::descr::budget::law();
        let meet = Schema::meet_within([built(&a), built(&b).complement()], &[]);
        if meet.is_empty_with(&NoLeafRelations, &[]) {
            let known = |atom: Atom<'_>| !matches!(atom, Atom::Node(Schema::Instance(_)));
            let widened = meet
                .materialized(Polarity::Widen, &known)
                .unwrap_or_else(|| meet.clone());
            let pool = const_pool();
            for value in boundary_values(&[&widened]) {
                prop_assert!(
                    !member_full(&widened, &value, &pool),
                    "{meet:?} is read empty and {widened:?} holds {value:?}"
                );
            }
        }
    }

    // THEORY: semantic-subtyping, emptiness-and-the-relation-below-nothing-are-two-procedures
    /// A meet holding two complements is its rest below either inner set,
    /// `a ∧ ¬b ∧ ¬c = ∅` exactly where `a ∧ ¬b ⊆ c` [FCB08, §4.1]. Over three
    /// drawn schemas the relation below `nothing` and the emptiness reading
    /// answer the meet alike, and neither reads it empty where the relation
    /// refutes the rest below `c`, a value of the rest outside `c` being a
    /// value of the meet.
    #[test]
    fn a_meet_holding_two_complements_is_its_rest_below_either(
        a in shaped_schema(),
        b in shaped_schema(),
        c in shaped_schema(),
    ) {
        let _allowance = crate::descr::budget::law();
        let (a, b, c) = (built(&a), built(&b), built(&c));
        let meet = Schema::meet_within(
            [a.clone(), b.clone().complement(), c.clone().complement()],
            &[],
        );
        let empty = meet.is_empty_with(&NoLeafRelations, &[]);
        let below = meet.subtype_relation_under(&Schema::Nothing, &NoLeafRelations, &[]);
        prop_assert_eq!(below.holds(), empty, "{:?}: below nothing {:?}", meet, below);
        let rest = Schema::meet_within([a, b.complement()], &[]);
        let refuted = rest.subtype_relation_under(&c, &NoLeafRelations, &[]) == Relation::Fails;
        prop_assert!(!(empty && refuted), "{:?} read empty, its rest refuted below {:?}", meet, c);
    }

    // THEORY: lattice-theory
    /// A reference and its complement meet in nothing, the decision reading the
    /// reference through its definition: over a definition holding a drawn set,
    /// `t = None ∪ list[t] ∪ x`, the raw meet `t ∩ ¬t` is empty, as the meet
    /// constructor holding the same definitions folds it.
    #[test]
    fn a_reference_and_its_complement_meet_in_nothing(x in set_schema()) {
        let reference = Schema::Ref(DefIx::new(0));
        let defs = [union(
            union(Schema::NoneType, Schema::list(SeqShape::homogeneous(reference.clone()))),
            built(&x),
        )];
        let met = intersection(reference.clone(), not(reference));
        prop_assert_eq!(met.verdict_under_defs(&defs), Verdict::Empty);
    }

    // THEORY: a-refinement-narrows-its-base
    /// The record a length bound leaves beside a record holds every value the
    /// meet holds. Over a drawn record of up to three fields, closed or open, met
    /// with a bound over every mapping that counts all its names or its required
    /// ones, every sampled value of the meet is a value of the record read.
    #[test]
    fn the_record_a_length_bound_leaves_holds_the_values_of_its_meet(
        fields in proptest::collection::vec((decidable_schema(), proptest::bool::ANY), 1..4),
        open in proptest::bool::ANY,
        least in proptest::bool::ANY,
    ) {
        let pool = const_pool();
        let named: Vec<Field> = ["a", "b", "c"]
            .iter()
            .zip(&fields)
            .map(|(name, (schema, required))| Field {
                name: (*name).into(),
                schema: built(schema),
                required: *required,
            })
            .collect();
        let required = named.iter().filter(|field| field.required).count();
        let count = named.len();
        let clauses = if open {
            vec![MapClause { key: Schema::Str, value: Schema::ANYTHING }]
        } else {
            Vec::new()
        };
        let record = Schema::keyed_map(named, clauses);
        let bound = if least { Constraint::MinLen(count) } else { Constraint::MaxLen(required) };
        let every = Schema::keyed_map(
            Vec::new(),
            vec![MapClause { key: Schema::Str, value: Schema::ANYTHING }],
        );
        let members = vec![record.clone(), Schema::refine(every, vec![bound])];
        if let Some(read) = crate::decision::the_record_a_length_leaves_of(&members) {
            let meet = Schema::Intersection(members.into());
            for value in boundary_values(&[&record, &read]) {
                prop_assert!(
                    !member_full(&meet, &value, &pool) || member_full(&read, &value, &pool),
                    "{:?} holds {:?} and {:?} does not",
                    meet,
                    value,
                    read
                );
            }
        }
    }

    // THEORY: lattice-theory
    /// A narrowed meet holds the values its meet holds. Over drawn `x`, `y`, `z`
    /// and `w`, built as a caller builds them, four meets each narrow by one of
    /// the readings: a complement of a meet pushed in, `x ∩ ¬(¬y ∩ x)`; one of a
    /// union, `x ∩ ¬((¬y ∩ x) ∪ z)`; a branch read in its clause, `x ∩ ((¬(x ∪ z)
    /// ∩ w) ∪ y)`; and a guard in a branch's union, `list[x] ∩ (((list[y] ∪
    /// ¬list[Any]) ∩ w) ∪ z)`. Wherever the narrowing reads one, every sampled
    /// value is a member of both or of neither.
    #[test]
    fn a_narrowed_meet_holds_the_values_its_meet_holds(
        x in decidable_schema(),
        y in decidable_schema(),
        z in decidable_schema(),
        w in decidable_schema(),
    ) {
        let pool = const_pool();
        let (x, y, z, w) = (built(&x), built(&y), built(&z), built(&w));
        let list = |item: Schema| Schema::list(SeqShape::homogeneous(item));
        let meets = [
            vec![x.clone(), not(intersection(not(y.clone()), x.clone()))],
            vec![
                x.clone(),
                not(union(intersection(not(y.clone()), x.clone()), z.clone())),
            ],
            vec![
                x.clone(),
                union(intersection(not(union(x.clone(), z.clone())), w.clone()), y.clone()),
            ],
            vec![
                list(x.clone()),
                union(
                    intersection(union(list(y.clone()), not(list(Schema::ANYTHING))), w.clone()),
                    z.clone(),
                ),
            ],
        ];
        for members in meets {
            let Some(narrowed) = crate::decision::narrowed_meet_of(&members) else {
                continue;
            };
            let meet = Schema::Intersection(members.clone().into());
            let parts: Vec<&Schema> = members.iter().collect();
            for value in boundary_values(&parts) {
                prop_assert_eq!(
                    member_full(&meet, &value, &pool),
                    member_full(&narrowed, &value, &pool),
                    "{:?} narrowed to {:?} at {:?}",
                    meet,
                    narrowed,
                    value
                );
            }
        }
    }

    // THEORY: lattice-theory
    /// A meet of a set and three guards over it reads as the meet of the set
    /// and the guards' branches: `k ∩ (¬k ∪ x₁) ∩ (¬k ∪ x₂) ∩ (¬k ∪ x₃)` is
    /// `k ∩ x₁ ∩ x₂ ∩ x₃`, eight clauses distributed, past the bound, over a
    /// drawn set `k` and three drawn schemas, built as a caller builds them,
    /// the meets built and each guard written raw. Where the emptiness reading
    /// decides the plain meet, it decides the guarded one alike.
    #[test]
    fn a_meet_of_guards_reads_as_the_meet_of_their_branches(
        // A guard over the universe or the empty set guards nothing: its
        // complement is the other bound, and the meet drops `k` itself.
        k in set_schema().prop_filter("a bound guards nothing", |k| {
            !matches!(built(k), Schema::Anything(_) | Schema::Nothing)
        }),
        x1 in schema(),
        x2 in schema(),
        x3 in schema(),
    ) {
        let (k, xs) = (built(&k), [built(&x1), built(&x2), built(&x3)]);
        let plain = Schema::meet_within(std::iter::once(k.clone()).chain(xs.iter().cloned()), &[]);
        // Each guard written raw, so no constructor folds it -- `x` holding `k`
        // would make `¬k ∪ x` the universe -- and the guarded meet is the
        // plain one respelled.
        let guards = xs.iter().map(|x| union(k.clone().complement(), x.clone()));
        let guarded = Schema::meet_within(std::iter::once(k.clone()).chain(guards), &[]);
        let verdict = plain.verdict();
        if verdict != Verdict::Unknown {
            prop_assert_eq!(guarded.verdict(), verdict, "{:?} against {:?}", guarded, plain);
        }
    }

    // THEORY: lattice-theory
    /// Emptiness reads a complemented union as the relation reads it below
    /// `nothing`: where the relation proves `¬(¬a ∪ ¬(y ∩ ¬a))` below the
    /// empty set, pushing the complement in, the emptiness reading proves it
    /// empty, over a drawn set `a` and a drawn `y`, each built as a caller
    /// builds it, which leaves the complement of the union standing.
    #[test]
    fn a_complement_the_relation_empties_is_read_empty(a in set_schema(), y in schema()) {
        let (a, y) = (built(&a), built(&y));
        let held = Schema::union_within(
            [a.clone().complement(), Schema::meet_within([y, a.complement()], &[]).complement()],
            &[],
        )
        .complement();
        let budget = crate::decision::Budget::new(crate::decision::DECISION_BUDGET);
        if held.subtype_relation(&Schema::Nothing, &NoLeafRelations, &[], &budget).holds() {
            prop_assert!(
                held.is_empty_with(&NoLeafRelations, &[]),
                "{:?} is below nothing and not read empty",
                held
            );
        }
    }

    // THEORY: lattice-theory
    /// A complemented union or meet is below its complements pushed one level
    /// in, with one step to spend: `¬(A ∪ B) ⊆ ¬A ∩ ¬B` and
    /// `¬(A ∩ B) ⊆ ¬A ∪ ¬B`, the subject written raw and the supertype built as
    /// a caller builds it, over drawn schemas. The step is the query's own; a
    /// rule that read the pushed term only after the arms by shape would spend
    /// it on them and decline.
    #[test]
    fn a_complement_is_below_its_complements_pushed_in(a in schema(), b in schema()) {
        let one = || crate::decision::Budget::new(1);
        let complements = [a.clone().complement(), b.clone().complement()];
        prop_assert_eq!(
            not(union(a.clone(), b.clone())).subtype_relation(
                &Schema::meet_within(complements.clone(), &[]),
                &NoLeafRelations,
                &[],
                &one(),
            ),
            Relation::Holds,
            "the complement of {:?} | {:?} is not below the meet of the complements",
            a,
            b
        );
        prop_assert_eq!(
            not(intersection(a.clone(), b.clone())).subtype_relation(
                &Schema::union_within(complements, &[]),
                &NoLeafRelations,
                &[],
                &one(),
            ),
            Relation::Holds,
            "the complement of {:?} & {:?} is not below the union of the complements",
            a,
            b
        );
    }

    // THEORY: semantic-subtyping
    /// A meet is refuted below a meet it shares no value with, where it holds a
    /// value: `a ⊆ b` with `a ∩ b = ∅` holds only of an empty `a`. Over objects
    /// guarded to their kind, `OBJ ∩ (¬OBJ ∪ R)`, each `R` a record tagged by a
    /// drawn kind and requiring a recursive field -- a pair no rule reads
    /// together, whose subject the sets find no value of, the cut of that field
    /// emptying what they narrow it to -- the relation refutes every pair whose
    /// tags share no value and holds every pair whose tags are one.
    #[test]
    fn a_meet_disjoint_from_a_meet_is_refuted(
        first in prop_oneof![
            Just(Schema::Int), Just(Schema::Str), Just(Schema::Bytes),
            Just(Schema::Float), Just(Schema::NoneType)
        ],
        second in prop_oneof![
            Just(Schema::Int), Just(Schema::Str), Just(Schema::Bytes),
            Just(Schema::Float), Just(Schema::NoneType)
        ],
    ) {
        let open = |fields: Vec<Field>| Schema::KeyedMap {
            fields: fields.into(),
            defaults: vec![MapClause { key: Schema::Str, value: Schema::ANYTHING }].into(),
        };
        let nested = Schema::Ref(DefIx::new(2));
        let defs: Vec<Schema> = [&first, &second]
            .into_iter()
            .map(|tag| {
                open(vec![
                    Field { name: "tag".into(), schema: tag.clone(), required: true },
                    Field { name: "kid".into(), schema: nested.clone(), required: true },
                ])
            })
            .chain([Schema::union([
                Schema::Int,
                Schema::list(SeqShape::homogeneous(nested.clone())),
            ])])
            .collect();
        let object = open(Vec::new());
        let guarded = |at: usize| {
            Schema::meet([
                object.clone(),
                Schema::union([object.clone().complement(), Schema::Ref(DefIx::new(at))]),
            ])
        };
        let answer = guarded(0).subtype_relation_under(&guarded(1), &NoLeafRelations, &defs);
        let expected = if first == second { Relation::Holds } else { Relation::Fails };
        prop_assert_eq!(answer, expected, "tagged {:?} against {:?}", first, second);
    }

    // THEORY: lattice-theory, a-sequence-splits-across-a-union
    /// A container is below its split by a set of one part: `{d: R}` below `{d: R ∩ B}` and
    /// `{d: R ∩ ¬B}` over two drawn sets, as a field, an optional one and a position. The
    /// split of the container asks each part of `R` outside one half below the other, so a
    /// meet it leaves holding the complement of a meet is read as the set it is. Drawn of
    /// atoms the rules relate: a constant no oracle kinds is told from no other.
    #[test]
    fn a_part_is_below_its_own_split(r in scalar_or_set_schema(), b in scalar_or_set_schema()) {
        let r = built(&r);
        let halves = [built(&not(b.clone())), built(&b)].map(|half| Schema::meet([r.clone(), half]));
        let record = |part: &Schema, required| {
            Schema::keyed_map(
                vec![Field { name: "d".into(), schema: part.clone(), required }],
                Vec::new(),
            )
        };
        let shapes: [&dyn Fn(&Schema) -> Schema; 3] = [
            &|part| record(part, true),
            &|part| record(part, false),
            &|part| Schema::tuple(SeqShape::fixed([part.clone(), Schema::Int])),
        ];
        for shape in shapes {
            let split = Schema::union(halves.iter().map(shape));
            let answer = shape(&r).subtype_relation_under(&split, &NoLeafRelations, &[]);
            prop_assert_eq!(answer, Relation::Holds, "{:?} split by {:?}", r, b);
        }
    }

    // THEORY: a-sequence-is-a-language
    /// A container under drawn lengths, below up to three of its kind under others: a proof
    /// read a length at a time holds at every boundary value, no answer of it is refuted or
    /// proved the other way by the relation, and a refutation is the relation's too where
    /// the sets read the pair.
    #[test]
    fn a_container_read_at_each_length_is_the_container(
        parts in proptest::array::uniform4(decidable_schema()),
        first in proptest::option::of(decidable_schema()),
        shape in 0usize..5,
        lengths in proptest::array::uniform4((0usize..4, 0usize..5)),
        products in proptest::array::uniform4(0usize..6),
        branches in 1usize..4,
    ) {
        let pool = const_pool();
        let first = first.as_ref().map(built);
        let held = |at: usize| {
            let part = built(&parts[at]);
            let items = |length| SeqShape::fixed(vec![part.clone(); length]);
            let base = match (shape, products[at], &first) {
                (0, length @ 0..2, _) => return Schema::list(items(length + 1)),
                (0, 2, Some(first)) => Schema::list(SeqShape::prefix_tail([first.clone()], part)),
                (0, ..) => Schema::list(SeqShape::homogeneous(part)),
                (1, ..) => Schema::tuple(SeqShape::homogeneous(part)),
                (2, ..) => Schema::frozen_set(part),
                (3, ..) => Schema::mapping(MapClause { key: Schema::Str, value: part }),
                _ => Schema::mapping(MapClause { key: part, value: Schema::ANYTHING }),
            };
            let (least, most) = lengths[at];
            let bounds = (least > 0).then_some(Constraint::MinLen(least)).into_iter();
            let bounds = bounds.chain((most < 4).then_some(Constraint::MaxLen(most)));
            Schema::refine(base, bounds.collect())
        };
        let subject = held(0);
        let theirs: Vec<Schema> = (1..=branches).map(held).collect();
        let answer = crate::decision::at_each_length(&subject, &theirs);
        let whole = Schema::Union(theirs.clone().into());
        if answer == Relation::Holds {
            for value in boundary_values(&[&subject, &whole]) {
                prop_assert!(
                    !member_full(&subject, &value, &pool) || member_full(&whole, &value, &pool),
                    "{:?} below {:?} at {:?}", subject, whole, value
                );
            }
        }
        let related = subject.subtype_relation_under(&Schema::union(theirs), &NoLeafRelations, &[]);
        prop_assert!(
            answer == related || answer == Relation::Unknown || related == Relation::Unknown,
            "{:?} below {:?} is {:?} at each length and {:?}", subject, whole, answer, related
        );
    }

    // THEORY: semantic-subtyping
    /// A union one branch of which is a drawn set less another is read by what that branch
    /// leaves out, alone and as the items of a list: a proof of either holds at every
    /// boundary value, and no proof of one stands beside a refutation of the other.
    #[test]
    fn a_branch_that_leaves_a_set_out_is_read_by_what_it_leaves_out(
        set in decidable_schema(),
        wider in decidable_schema(),
        left_out in decidable_schema(),
        others in (decidable_schema(), decidable_schema()),
        shape in 0usize..4,
    ) {
        let pool = const_pool();
        let [set, wider, left_out] = [&set, &wider, &left_out].map(built);
        let held = match shape {
            0 => Schema::union([set.clone(), wider]),
            1 => wider,
            _ => set.clone(),
        };
        let less = Schema::Intersection(vec![held, left_out.clone().complement()].into());
        let other = if shape == 2 {
            Schema::union([left_out, built(&others.0)])
        } else {
            Schema::meet([Schema::union([left_out, built(&others.0)]), built(&others.1)])
        };
        let whole = Schema::Union(vec![less, other].into());
        let list = |item: &Schema| Schema::list(SeqShape::homogeneous(item.clone()));
        let answers = [(set.clone(), whole.clone()), (list(&set), list(&whole))]
            .map(|(sub, sup)| sub.subtype_relation_under(&sup, &NoLeafRelations, &[]));
        prop_assert!(
            answers[0] == answers[1] || answers.contains(&Relation::Unknown),
            "{:?} below {:?} is {:?}", set, whole, answers
        );
        if answers.contains(&Relation::Holds) {
            for value in boundary_values(&[&set, &whole]) {
                prop_assert!(
                    !member_full(&set, &value, &pool) || member_full(&whole, &value, &pool),
                    "{:?} below {:?} at {:?}", set, whole, value
                );
            }
        }
        prop_assert!(shape != 2 || !answers.contains(&Relation::Fails), "{:?} below {:?}", set, whole);
    }

    // THEORY: a-sequence-splits-across-a-union
    /// The branches of a union that agree in every part but one are one branch: over three
    /// drawn schemas at a field, an optional field, a position, a position before a tail, a
    /// conjunct and a refinement's base, the joined union holds the values the union holds,
    /// and a fourth schema is never proved below one and refuted below the other. Two of the
    /// three are held under one and the same rest, and the third under that rest or another.
    #[test]
    fn branches_joined_at_a_part_hold_the_values_of_their_union(
        parts in (decidable_schema(), decidable_schema(), decidable_schema()),
        rest in (decidable_schema(), decidable_schema()),
        shape in 0usize..6,
        asked in schema(),
    ) {
        let pool = const_pool();
        let held = |part: &Schema, rest: &Schema| {
            let (part, rest) = (built(part), built(rest));
            let field = |name: &str, schema, required| Field { name: name.into(), schema, required };
            match shape {
                0 => Schema::keyed_map(vec![field("a", part, true), field("b", rest, true)], Vec::new()),
                1 => Schema::keyed_map(
                    vec![field("a", part, false)],
                    vec![MapClause { key: Schema::Str, value: rest }],
                ),
                2 => Schema::tuple(SeqShape::fixed([part, rest])),
                3 => Schema::list(SeqShape { prefix: vec![part].into(), tail: Some(rest.into()) }),
                4 => Schema::Intersection(vec![rest, part].into()),
                _ => Schema::refine(part, vec![Constraint::MinLen(1)]),
            }
        };
        let (one, two, three) = parts;
        let branches = [held(&one, &rest.0), held(&two, &rest.0), held(&three, &rest.1)];
        let Some(joined) = crate::decision::joined_at_a_part(&branches, &[]) else {
            return Ok(());
        };
        let (split, one_set) = (Schema::Union(branches.to_vec().into()), Schema::union(joined));
        for value in boundary_values(&[&split, &one_set]) {
            prop_assert_eq!(
                member_full(&split, &value, &pool),
                member_full(&one_set, &value, &pool),
                "{:?} joined to {:?} at {:?}", split, one_set, value
            );
        }
        for subject in [asked, held(&one, &rest.0)] {
            let below = [&split, &one_set].map(|supertype| {
                subject.subtype_relation_under(supertype, &NoLeafRelations, &[])
            });
            prop_assert!(
                below[0] == below[1] || below.contains(&Relation::Unknown),
                "{:?} is {:?} below {:?} and {:?}", subject, below, split, one_set
            );
        }
    }

    // THEORY: lattice-theory
    /// A set is below its own split: `R ⊆ (R ∩ ¬B) ∪ (R ∩ B)` over a drawn `R`,
    /// built as a caller builds it, and a drawn set `B`, the split written raw
    /// and built, which no fold merges. And a third schema is placed against
    /// the split as against `R`: never proved below one and refuted below the
    /// other. A rule that read the union a branch at a time declines wherever
    /// `B` cuts `R`, and one that merged two branches splitting no set would
    /// answer for a set the union is not.
    #[test]
    fn a_set_is_below_its_own_split(r in schema(), b in set_schema(), s in schema()) {
        let whole = built(&r);
        let raw = union(intersection(whole.clone(), not(b.clone())), intersection(whole.clone(), b));
        for split in [built(&raw), raw] {
            let relation = |sub: &Schema, sup: &Schema| {
                let budget = crate::decision::Budget::new(crate::decision::DECISION_BUDGET);
                sub.subtype_relation(sup, &NoLeafRelations, &[], &budget)
            };
            prop_assert_eq!(relation(&whole, &split), Relation::Holds, "{:?} below {:?}", whole, split);
            let (against_split, against_whole) = (relation(&s, &split), relation(&s, &whole));
            prop_assert!(
                !matches!(
                    (against_split, against_whole),
                    (Relation::Holds, Relation::Fails) | (Relation::Fails, Relation::Holds)
                ),
                "{:?} is {:?} below {:?} and {:?} below {:?}",
                s, against_split, split, against_whole, whole
            );
        }
    }

    // THEORY: lattice-theory
    /// A schema with its complements read against each other is the set it was, has fewer
    /// nodes, and is left with nothing to read: the first is what a relation asked in its
    /// place stands on, and the other two end the rewriting. A set is never read beside
    /// another where none is settled.
    #[test]
    fn complements_canceled_keep_the_set_in_fewer_nodes(drawn in scalar_or_set_schema()) {
        let schema = built(&drawn);
        let Some(read) = schema.complements_canceled(&|_| true) else {
            return Ok(());
        };
        for value in &samples_v() {
            prop_assert_eq!(member_v(&read, value), member_v(&schema, value), "{:?} as {:?}", schema, read);
        }
        prop_assert!(read.node_count() < schema.node_count(), "{schema:?} as {read:?}");
        prop_assert_eq!(read.complements_canceled(&|_| true), None);
    }

    // THEORY: lattice-theory
    /// A schema with its complements pushed to its atoms is the set it was, which a
    /// relation asked in its place stands on, and is left with none to push, which ends
    /// the rewriting.
    #[test]
    fn complements_pushed_to_atoms_keep_the_set(drawn in scalar_or_set_schema()) {
        let schema = built(&drawn);
        let Some(read) = schema.complements_pushed_to_atoms() else {
            return Ok(());
        };
        for value in &samples_v() {
            prop_assert_eq!(member_v(&read, value), member_v(&schema, value), "{:?} as {:?}", schema, read);
        }
        prop_assert_eq!(read.complements_pushed_to_atoms(), None);
    }

    // THEORY: subtyping-is-inclusion
    /// A schema read at its kinds holds the set it was widened and lies inside it narrowed,
    /// which a refutation of the two so read stands on, and is at its kinds then, which ends
    /// the asking.
    #[test]
    fn a_schema_at_its_kinds_bounds_the_set(drawn in scalar_or_set_schema()) {
        let schema = built(&drawn);
        for side in [Polarity::Widen, Polarity::Narrow] {
            let Some(read) = schema.at_its_kinds(side) else {
                continue;
            };
            for value in &samples_v() {
                let [written, read_whole] = [&schema, &read].map(|set| member_v(set, value));
                let [inner, outer] = match side {
                    Polarity::Widen => [written, read_whole],
                    Polarity::Narrow => [read_whole, written],
                };
                prop_assert!(!inner || outer, "{schema:?} as {read:?}");
            }
            prop_assert_eq!(read.at_its_kinds(side), None);
        }
    }

    /// Construction preserves membership, not just structural shape. Over the
    /// scalar-and-set fragment the `member_v` oracle decides exactly, so a
    /// built schema must admit each sample value exactly when the term as
    /// written does. This catches an unsound fold that the structural-equality
    /// laws above cannot, since they only compare two built forms. The
    /// value-aware oracle below holds the same over refinements, literals and
    /// records.
    #[test]
    fn construction_preserves_membership(a in scalar_or_set_schema()) {
        let constructed = built(&a);
        for value in &samples_v() {
            prop_assert_eq!(member_v(&constructed, value), member_v(&a, value));
        }
    }

    /// The sound invariants over the whole structural fragment: every
    /// procedure terminates without panicking, construction reaches its normal
    /// form in one pass, the order is reflexive with the lattice bounds
    /// above and below every schema, and equivalence is exactly mutual
    /// inclusion. These hold despite the conservatism, so a violation is a
    /// defect; this is the stable-toolchain mirror of the fuzz targets.
    #[test]
    fn structural_decision_invariants(a in structural_schema(), b in structural_schema()) {
        let once = built(&a);
        prop_assert_eq!(once.clone(), built(&once));
        prop_assert!(a.is_subtype_of(&a));
        prop_assert!(a.is_equivalent(&a));
        prop_assert!(a.is_subtype_of(&Schema::ANYTHING));
        prop_assert!(Schema::Nothing.is_subtype_of(&a));
        let ab = a.is_subtype_of(&b);
        let ba = b.is_subtype_of(&a);
        prop_assert_eq!(a.is_equivalent(&b), ab && ba);
        let _ = a.is_empty();
    }

    /// A pattern's set holds strings and nothing else, whatever its base.
    ///
    /// A pattern matches the text of a `str`, and the walk refuses every other
    /// value. A lowering holding a value of another kind is a set larger than
    /// the schema denotes, and on the supertype side that is a subtype proof
    /// no value supports. The base is drawn over the structural fragment,
    /// `bytes`, the universe, literals and classes among it, and three of the
    /// patterns match the empty word, the shortest byte string a `bytes`
    /// reading would add.
    #[test]
    fn a_patterns_set_holds_only_strings(
        base in structural_schema(),
        pattern in prop::sample::select(vec!["a*", "a+", "", "(?s:.)*"]),
    ) {
        let refined = Schema::Refine {
            base: Arc::new(base),
            constraints: vec![Constraint::Regex(pattern.to_owned())].into(),
        };
        if let Some(set) = lower(&refined, &CorpusOracle) {
            prop_assert!(set.within(&[Kind::Str]), "{:?} lowered past `str`", refined);
        }
    }

    /// The universe bound where the supertype's pair is a **pattern over two
    /// bases**.
    ///
    /// A pattern admits no value but a string, so `Refine(str, C)` and
    /// `Refine(Anything, C)` are one set, and a union holding one beside the
    /// other's complement is the universe. The premise is the set reading's,
    /// which lowers both to one language, and the subject is one that reading
    /// cannot lower, so the conclusion is the rules' alone: the completeness
    /// claim the fuzz target asserts of every pair it draws.
    #[test]
    fn a_universe_through_a_pattern_over_two_bases_bounds_a_subject_the_sets_refuse(
        a in a_subject_holding_a_reference_nothing_resolves(),
        b in a_universe_through_a_pattern_over_two_bases(),
    ) {
        let defs = [Schema::Int, b.clone()];
        prop_assert!(
            Schema::Complement(Arc::new(b.clone())).is_empty_under(&defs),
            "the premise: {b:?} is the universe"
        );
        prop_assert!(
            a.is_subtype_of_under(&b, &NoLeafRelations, &defs),
            "{a:?} not below universal {b:?} under {defs:?}"
        );
    }

    #[test]
    fn complement_laws_on_the_scalar_fragment(a in scalar_schema()) {
        // On the decidable scalar fragment the complement laws hold exactly:
        // a meet its complement is empty, and a join its complement is the
        // universe. The decision procedure folds both to the lattice bounds.
        prop_assert!(intersection(a.clone(), not(a.clone())).is_empty());
        prop_assert!(not(union(a.clone(), not(a))).is_empty());
    }
}

/// A tower of intersections of unions, whose every level reaches the one below
/// twice. The leaves are sets so the scalar region fast path does not
/// short-circuit the descent.
fn intersection_of_unions_tower(depth: usize, leaf: Schema) -> Schema {
    let mut node = Schema::set(leaf);
    for _ in 0..depth {
        node = Schema::Intersection(
            vec![
                Schema::Union(vec![node.clone(), Schema::set(Schema::Str)].into()),
                Schema::Union(vec![node, Schema::set(Schema::Bytes)].into()),
            ]
            .into(),
        );
    }
    node
}

/// Two towers over themselves, `R = tower(R)` and `S = tower(S | float)`, `R` below
/// `S`. Each goal between their levels rests on the goal between the two, which is
/// assumed while they are compared, so none is held and the decision asks twice as many
/// a level.
fn towers_over_themselves(depth: usize) -> [Schema; 2] {
    let over = |leaf| intersection_of_unions_tower(depth, leaf);
    let (one, other) = (Schema::Ref(DefIx::new(0)), Schema::Ref(DefIx::new(1)));
    [over(one), over(union(other, Schema::Float))]
}

/// The steps the rules spend on `subject` below `supertype`, references resolved
/// through `defs`.
fn steps_under(subject: &Schema, supertype: &Schema, defs: &[Schema]) -> u32 {
    let budget = crate::decision::Budget::new(DECISION_BUDGET);
    subject.subtype_relation(supertype, &NoLeafRelations, defs, &budget);
    DECISION_BUDGET - budget.left()
}

/// Two fixed lengths that differ are refuted by the lengths, before a position
/// is compared.
///
/// The positions the shorter tuple has are a pair the budget cannot afford:
/// the towers below exhaust it alone. The refutation spends a handful of steps
/// all the same, and the branch beside it is left the budget to prove the
/// subject in. Comparing the positions first would answer the pair alike and
/// leave the union undecided.
#[test]
fn a_length_mismatch_is_refuted_before_a_position_is_compared() {
    let defs = towers_over_themselves(18);
    let over = |tower| union(Schema::set(Schema::Int), Schema::Ref(DefIx::new(tower)));
    let (narrow, wide) = (over(0), over(1));
    // The premise, asserted rather than assumed: the towers alone spend the
    // whole budget, or comparing the positions would cost nothing to see. It
    // runs them until the budget stops them, so it asks first that a spent
    // budget refuses a step: one that did not would leave the towers' search
    // unbounded, and the test would never return. And it asks that a verdict
    // short of a proof proves nothing empty: one that did would have the rules
    // hold and compare the towers' meets whole, a quarter of a million nodes
    // apiece and none of it charged to the budget, and the premise would run
    // for minutes rather than half a second.
    assert!(
        !crate::decision::spend(&crate::decision::Budget::new(0)),
        "a spent budget refuses the next step"
    );
    assert!(
        !Verdict::Unknown.is_empty() && !Verdict::Inhabited.is_empty(),
        "a verdict short of a proof proves nothing empty"
    );
    let premise = steps_under(&narrow, &wide, &defs);
    assert!(
        premise >= DECISION_BUDGET,
        "the towers decide in {premise} steps"
    );
    let subject = Schema::tuple(SeqShape::fixed([narrow, Schema::Int]));
    let shorter = Schema::tuple(SeqShape::fixed([wide]));
    let steps = steps_under(&subject, &shorter, &defs);
    assert!(steps < 100, "the length refutation spent {steps} steps");
    let either = Schema::Union(
        vec![
            shorter,
            Schema::tuple(SeqShape::fixed([Schema::ANYTHING, Schema::Int])),
        ]
        .into(),
    );
    assert!(subject.is_subtype_of_under(&either, &NoLeafRelations, &defs));
}

/// A decision says which of the three things it established, and an exhausted
/// budget is never mistaken for a proof.
///
/// This is the whole point of the third value. `is_empty` answering `false`
/// covers a schema proven to admit values and a schema the work bound
/// stopped, and nothing outside the procedure can tell them apart -- so a
/// budget hit at a realistic size would read as a confident answer. It reads
/// as `Unknown`, and this fails if it ever reads as either proof.
#[test]
fn an_exhausted_budget_proves_nothing_in_either_direction() {
    // Proven, both ways, on the fragment the regions decide exactly.
    assert_eq!(Schema::Int.verdict(), Verdict::Inhabited);
    assert_eq!(Schema::Nothing.verdict(), Verdict::Empty);
    assert_eq!(
        intersection(Schema::Int, Schema::Str).verdict(),
        Verdict::Empty
    );
    assert_eq!(
        union(Schema::Int, Schema::Str).verdict(),
        Verdict::Inhabited
    );
    assert_eq!(
        intersection(Schema::Int, not(Schema::Int)).verdict(),
        Verdict::Empty
    );

    // Not proven, because the core cannot read the leaf. A literal's constant
    // may be `nan`, which is equal to nothing and denotes the empty set.
    assert_eq!(Schema::Literal(ConstIx::new(0)).verdict(), Verdict::Unknown);
    assert_eq!(
        Schema::Instance(ClassIx::new(0)).verdict(),
        Verdict::Unknown
    );

    // Not proven, because the budget stopped the descent: a nesting whose leaf
    // decides it, given a step for each level and then one fewer.
    for (leaf, verdict) in [
        (Schema::Int, Verdict::Inhabited),
        (Schema::Nothing, Verdict::Empty),
    ] {
        let nested = (0..20).fold(leaf, |inner, _| Schema::tuple(SeqShape::fixed([inner])));
        let steps = nested.empty_steps();
        assert_eq!(steps, 21, "a step a level");
        assert_eq!(nested.verdict_within(steps), verdict);
        for fewer in 0..steps {
            assert_eq!(
                nested.verdict_within(fewer),
                Verdict::Unknown,
                "an exhausted budget must not read as a proof"
            );
        }
    }
}

// THEORY: the-assumption-set-is-popped
/// The subtyping decision terminates on a deeply nested
/// intersection-of-unions over itself, where the union and intersection distribution
/// rules re-explore the schema exponentially in its depth, each goal resting on the one
/// assumed around them all. The work budget stops the descent and returns the
/// conservative answer instead of running for minutes; this guards against a regression
/// that removes the bound. Over a leaf that assumes nothing the same tower is decided,
/// each goal held once it is answered.
///
/// The bound is read as a step count rather than as a duration. What the
/// budget promises is that no query spends more than `DECISION_BUDGET`
/// steps, and that is the same number on a quiet laptop and on a loaded CI
/// runner. A wall-clock assertion tests the machine alongside the algorithm
/// and fails for reasons that have nothing to do with the code.
// SWEEP-SKIP: this case exists to prove a bound, so a mutation that removes
// the bound leaves it an exponential search that outlasts the sweep's timeout.
// It stays in the test lane and leaves the mutation sweep, where a run that
// returns no verdict is a rig fault.
#[test]
fn subtyping_terminates_on_a_distributed_tower() {
    let narrow = intersection_of_unions_tower(18, Schema::Int);
    let wide = intersection_of_unions_tower(18, union(Schema::Int, Schema::Float));
    let steps = narrow.subtype_steps(&wide);
    assert!(steps < 4096, "a tower that assumes nothing spent {steps}");
    assert!(narrow.is_subtype_of(&wide) && !wide.is_subtype_of(&narrow));

    let defs = towers_over_themselves(18);
    let (narrow, wide) = (Schema::Ref(DefIx::new(0)), Schema::Ref(DefIx::new(1)));
    // The verdict on this adversarial shape may be conservative; the property
    // under test is that the decision stops rather than the answer.
    let steps = steps_under(&narrow, &wide, &defs);
    assert!(
        steps <= DECISION_BUDGET,
        "is_subtype_of on a depth-18 distributed tower spent {steps} steps, \
         past the {DECISION_BUDGET}-step budget"
    );
    // The shape really does exhaust the budget: a bound this case never
    // reaches would pass with the bound removed.
    assert_eq!(
        steps, DECISION_BUDGET,
        "the tower stopped short of the budget, so it no longer drives it"
    );
}

/// Structural depth counts one level per nested constructor, takes the max
/// over a node's children rather than the sum, and treats a `Ref` back edge
/// as a leaf so a recursive schema has finite depth. The composition guard
/// relies on this to bound the native stack every recursive walk descends.
#[test]
fn depth_counts_nesting_and_treats_refs_as_leaves() {
    assert_eq!(Schema::Int.depth(), 1);
    assert_eq!(Schema::Ref(DefIx::new(0)).depth(), 1);
    assert_eq!(Schema::Complement(Arc::new(Schema::Int)).depth(), 2);
    assert_eq!(union(Schema::Int, Schema::Str).depth(), 2);
    // The max over members, not their sum: one branch is two deep.
    let branchy = union(Schema::Int, Schema::Complement(Arc::new(Schema::Str)));
    assert_eq!(branchy.depth(), 3);
    // A left-nested tower grows by exactly one level per composition.
    let mut tower = Schema::Int;
    for _ in 0..10 {
        tower = union(tower, Schema::Str);
    }
    assert_eq!(tower.depth(), 11);
    // A list whose element is a recursive back edge is finite: the `Ref` is a
    // leaf, so the depth does not follow it into the definitions table.
    let recursive_list = Schema::list(SeqShape::homogeneous(Schema::Ref(DefIx::new(0))));
    assert!(recursive_list.depth() < 10);
}

/// The work budget must not change a verdict a real schema needs, including
/// under recursion: a recursive list of ints is a subtype of itself and of a
/// wider recursive list, and the wider one is not a subtype of the narrower.
#[test]
fn budgeted_subtyping_decides_recursive_relations() {
    let int_list = Schema::Seq {
        container: SeqKind::List,
        shape: SeqShape::homogeneous(Schema::Ref(DefIx::new(0))),
    };
    let wide_list = Schema::Seq {
        container: SeqKind::List,
        shape: SeqShape::homogeneous(Schema::Ref(DefIx::new(1))),
    };
    let defs = vec![
        union(Schema::Int, int_list.clone()),
        union(union(Schema::Int, Schema::Str), wide_list.clone()),
    ];
    let oracle = NoLeafRelations;
    assert!(int_list.is_subtype_of_under(&int_list, &oracle, &defs));
    assert!(int_list.is_subtype_of_under(&wide_list, &oracle, &defs));
    assert!(!wide_list.is_subtype_of_under(&int_list, &oracle, &defs));
}

/// The shared budget threads through the subtype-into-bottom path (which calls
/// the emptiness decision) and through both directions of equivalence without
/// changing a real verdict, including an uninhabited recursive reference
/// reached via `A ⊆ ∅`.
#[test]
fn the_shared_budget_decides_real_emptiness_and_equivalence() {
    // `A ⊆ ∅` reaches the budgeted emptiness check.
    assert!(intersection(Schema::Int, Schema::Str).is_subtype_of(&Schema::Nothing));
    assert!(!Schema::Int.is_subtype_of(&Schema::Nothing));
    // Equivalence runs both directions against one budget and still decides.
    assert!(union(Schema::Int, Schema::Str).is_equivalent(&union(Schema::Str, Schema::Int)));
    assert!(!Schema::Int.is_equivalent(&Schema::Str));
    // An uninhabited recursive reference is empty, decided through the
    // subtype-into-bottom crossing under the shared budget.
    let defs = vec![Schema::tuple(SeqShape::fixed([Schema::Ref(DefIx::new(0))]))];
    assert!(Schema::Ref(DefIx::new(0)).is_subtype_of_under(
        &Schema::Nothing,
        &NoLeafRelations,
        &defs
    ));
}

/// Querying a deep schema against bottom routes through the emptiness check,
/// which shares the subtyping budget, so it stops promptly rather than running
/// the decision unbounded down a side door.
// SWEEP-SKIP: this case exists to prove a bound, so a mutation that removes
// the bound leaves it an exponential search that outlasts the sweep's timeout.
// It stays in the test lane and leaves the mutation sweep, where a run that
// returns no verdict is a rig fault.
#[test]
fn deep_subtype_into_bottom_terminates() {
    let deep = intersection_of_unions_tower(18, Schema::Int);
    let steps = deep.subtype_steps(&Schema::Nothing);
    assert!(
        steps <= DECISION_BUDGET,
        "subtype-into-bottom on a depth-18 tower spent {steps} steps, past \
         the {DECISION_BUDGET}-step budget"
    );
}

/// The bottom-up region the emptiness pass folds from a node's children
/// detects a *collective* cancellation — one where no single member is empty
/// but their regions cancel — through nesting. Two disjoint scalar unions
/// cancel; wrapping the result deeper must not lose that.
#[test]
fn emptiness_folds_collective_region_cancellation_through_nesting() {
    // Neither member is empty alone; their regions are disjoint, so the
    // intersection is empty — decided by the folded region, not by a member.
    let cancel = intersection(
        union(Schema::Int, Schema::Str),
        union(Schema::Float, Schema::Bytes),
    );
    assert!(cancel.is_empty());
    // The same cancellation, buried under more Boolean structure, still folds
    // up: the region reaches zero at the outer intersection.
    let nested = intersection(
        intersection(cancel.clone(), Schema::ANYTHING),
        not(Schema::NoneType),
    );
    assert!(nested.is_empty());
    // A complement chain over scalars keeps the non-scalar region, so it is not
    // empty — the fold must preserve that, not over-report empty.
    let surviving = intersection(not(Schema::Int), not(Schema::Str));
    assert!(!surviving.is_empty());
}

/// The emptiness decision derives each intersection's region from its children
/// instead of re-walking the whole subtree at every level, so a deeply nested
/// intersection is decided in work linear in its size. The pre-fix quadratic
/// re-walk visited the subtree once per level, which is the growth this
/// pins. Run on a large stack because the schema is intentionally
/// left-nested to this depth.
///
/// Linearity is asserted on the step count at two depths rather than on a
/// duration. Doubling the depth doubles the steps of a linear pass and
/// quadruples the steps of the re-walk, so the ratio separates the two
/// exactly, on any machine and under any load. A wall-clock bound separates
/// them only where the machine is fast enough, which is a property of the
/// runner.
#[test]
fn emptiness_decides_a_deep_intersection_in_linear_time() {
    /// ¬Int ∩ ¬Str ∩ … : region-decidable, never empty (the non-scalar
    /// region survives), so the walk visits every level — the worst case.
    fn left_nested_complements(depth: usize) -> Schema {
        let mut deep = Schema::Complement(Arc::new(Schema::Int));
        for _ in 0..depth {
            deep =
                Schema::Intersection(vec![deep, Schema::Complement(Arc::new(Schema::Str))].into());
        }
        deep
    }

    let worker = std::thread::Builder::new()
        .stack_size(256 * 1024 * 1024)
        .spawn(|| {
            let shallow = left_nested_complements(10_000);
            let deep = left_nested_complements(20_000);
            assert!(!shallow.is_empty());
            assert!(!deep.is_empty());
            let (small, large) = (shallow.empty_steps(), deep.empty_steps());
            // Linear growth doubles the work; the quadratic re-walk would
            // quadruple it. Three is the midpoint that tells the two apart
            // and leaves room for the constant per-level overhead.
            assert!(
                u64::from(large) < 3 * u64::from(small),
                "doubling the depth took {small} steps to {large}; a linear \
                 fold roughly doubles, a per-level re-walk quadruples"
            );
        })
        .expect("spawn worker thread");
    worker.join().expect("deep emptiness worker panicked");
}

/// A meet the rules distribute for a small normal form leaves the meets below
/// it to the same bound, so a level of a tower costs twice the level below it.
///
/// Each level of the tower is `(N | set[str]) & (N | set[bytes])`, which reads
/// `N` once in each union. Counted by its unions' widths alone, a level is four
/// clauses and `N`'s own unions are distributed inside each of them; and a
/// union of two sets met with the tower, two clauses, would have the tower
/// distributed below it if it held itself open as a goal. Either way a level
/// multiplies the steps by more than four, and three is the midpoint.
#[test]
fn a_distributed_meet_leaves_the_meets_below_it_to_the_bound() {
    let beside = |tower: Schema| {
        Schema::Intersection(
            vec![
                union(Schema::set(Schema::Str), Schema::set(Schema::Bytes)),
                tower,
            ]
            .into(),
        )
    };
    let tower = |depth| intersection_of_unions_tower(depth, Schema::Int);
    for (name, small, large) in [
        ("the tower", tower(6), tower(7)),
        ("a union beside it", beside(tower(6)), beside(tower(7))),
    ] {
        let (small, large) = (small.empty_steps(), large.empty_steps());
        assert!(
            large < DECISION_BUDGET && u64::from(large) < 3 * u64::from(small),
            "{name} spent {small} steps at six levels and {large} at seven; a \
             level that reads the one below twice doubles them"
        );
    }
}

/// An attribute record with an uninhabited attribute is empty: no value can
/// carry that attribute, so the dataclass-style schema denotes
/// nothing. The symmetric keyed-map rule already held; this closes the
/// asymmetry.
#[test]
fn an_uninhabited_attribute_empties_the_schema() {
    let record = |schema| Schema::AttrRecord {
        fields: vec![Attribute {
            name: "x".into(),
            schema,
        }]
        .into(),
    };
    let empty_field = record(intersection(Schema::Int, Schema::Str));
    assert!(empty_field.is_empty());
    assert!(!record(Schema::Int).is_empty());
    // The class the frontend meets with the record does not rescue it: an
    // empty conjunct empties the meet.
    assert!(Schema::meet([Schema::Instance(ClassIx::new(0)), empty_field]).is_empty());
}

/// A class with declared attributes is read back out of the meet the
/// frontend builds it as, so `repr` and a union's branch label can name the
/// class the user wrote. A meet that is not that pair names no class, and a
/// meet of two objects names neither.
#[test]
fn an_object_meet_knows_which_class_it_is() {
    let record = Schema::AttrRecord {
        fields: vec![Attribute {
            name: "x".into(),
            schema: Schema::Int,
        }]
        .into(),
    };
    let other_record = Schema::AttrRecord {
        fields: vec![Attribute {
            name: "y".into(),
            schema: Schema::Str,
        }]
        .into(),
    };
    let class = |index| Schema::Instance(ClassIx::new(index));
    let object = Schema::meet([class(3), record.clone()]);
    assert_eq!(object.object_class(), Some((ClassIx::new(3), &record)));
    // A later meet may flatten other members in beside the pair; it is still
    // the same class.
    assert_eq!(
        Schema::meet([class(3), record.clone(), Schema::Int]).object_class(),
        Some((ClassIx::new(3), &record))
    );
    // A sequence is the declaration where the fields are positions.
    let positions = Schema::tuple(SeqShape::fixed(vec![Schema::Int]));
    assert_eq!(
        Schema::meet([class(3), positions.clone()]).object_class(),
        Some((ClassIx::new(3), &positions))
    );
    assert_eq!(
        Schema::meet([class(3), positions, record.clone()]).object_class(),
        None
    );
    // Each half alone, and a meet of two objects, name no single class.
    assert_eq!(class(3).object_class(), None);
    assert_eq!(record.object_class(), None);
    assert_eq!(
        Schema::meet([class(3), class(4), record.clone()]).object_class(),
        None
    );
    // Two *different* records are two records; one written twice is one,
    // because a meet is idempotent where the schema is built.
    assert_eq!(
        Schema::meet([class(3), record.clone(), other_record]).object_class(),
        None
    );
    assert_eq!(
        Schema::meet([class(3), record.clone(), record.clone()]).object_class(),
        Some((ClassIx::new(3), &record))
    );
}

/// Attribute records relate by width and depth: a record carrying every
/// attribute of the supertype with a narrower schema is a subtype. The class
/// is a separate conjunct, so a record over one class relates to a record
/// over another -- and the meets stay conservative, because the nominal
/// hierarchy is not decided in the core.
#[test]
fn attribute_records_subtype_by_width_and_depth() {
    let narrow = Schema::AttrRecord {
        fields: vec![
            Attribute {
                name: "x".into(),
                schema: Schema::Bool,
            },
            Attribute {
                name: "y".into(),
                schema: Schema::Str,
            },
        ]
        .into(),
    };
    let wide = Schema::AttrRecord {
        fields: vec![Attribute {
            name: "x".into(),
            schema: Schema::Int, // bool ⊆ int, and x is narrower; y is extra
        }]
        .into(),
    };
    assert!(narrow.is_subtype_of(&wide));
    assert!(!wide.is_subtype_of(&narrow)); // wide lacks y
    let object = |class, record: &Schema| Schema::meet([Schema::Instance(class), record.clone()]);
    // Same records, different classes: conservative, and the record half is
    // what the meet rule reaches for on the way there.
    assert!(!object(ClassIx::new(0), &narrow).is_subtype_of(&object(ClassIx::new(1), &wide)));
    assert!(object(ClassIx::new(0), &narrow).is_subtype_of(&wide));
}

/// A sequence whose repeated tail is empty only under the recursive
/// definitions matches just its fixed prefix, so it is a subtype of the bare
/// prefix sequence. The tail's emptiness is decided with the active context,
/// not the public no-context check, which would miss it.
#[test]
fn a_tail_empty_under_defs_reduces_to_the_prefix() {
    // def 0 is a tuple of itself: an uninhabited recursive schema.
    let defs = vec![Schema::tuple(SeqShape::fixed([Schema::Ref(DefIx::new(0))]))];
    let with_phantom_tail = Schema::Seq {
        container: SeqKind::List,
        shape: SeqShape::prefix_tail([Schema::Int], Schema::Ref(DefIx::new(0))),
    };
    let just_int = Schema::Seq {
        container: SeqKind::List,
        shape: SeqShape::fixed([Schema::Int]),
    };
    let oracle = NoLeafRelations;
    // The phantom tail never repeats, so the two denote the same language.
    assert!(with_phantom_tail.is_subtype_of_under(&just_int, &oracle, &defs));
    assert!(just_int.is_subtype_of_under(&with_phantom_tail, &oracle, &defs));
}

/// The union-covers-the-universe reading is a live decision, not dead code: the
/// complement of a scalar carries the non-scalar region, so a complement beside
/// a covering scalar is the top even when no complementary pair is present,
/// and construction leaves the join standing for the decision to read.
#[test]
fn a_complement_plus_a_covering_scalar_is_the_universe() {
    // ¬bool covers everything except bools; int adds the bools back.
    let everything = union(not(Schema::Bool), Schema::Int);
    assert!(matches!(built(&everything), Schema::Union(_)));
    assert!(Schema::ANYTHING.is_subtype_of(&everything));
    assert!(everything.is_equivalent(&Schema::ANYTHING));
}

// -- An independent, value-aware denotation oracle ----------------------------
//
// The scalar oracle above models kinds, so it cannot tell `Literal[1]` from
// `Literal[2]` or `Ge(0)` from `Ge(5)`. This oracle carries concrete values
// and a fixed constant pool, so it decides membership for the whole
// non-opaque fragment — literals, refinement bounds and lengths, sequences,
// sets, and records — and is the ground truth construction and the decision
// procedure are checked against over that fragment. It is a direct
// transcription of each node's denotation, sharing no code with either.

/// A concrete Python-shaped value.
#[derive(Clone, Debug, PartialEq)]
enum Obj {
    None,
    Bool(bool),
    /// An integer, as wide as the component that represents one.
    ///
    /// A corpus narrower than the representation cannot reach the ends of it,
    /// and the ends are where the lift a modulus takes stops being exact: the
    /// subtraction it performs is the operation that leaves the range.
    Int(i64),
    Float(f64),
    Str(&'static str),
    /// An instance of a `str` subclass whose text is this. It is a `str`, so a
    /// clause keyed by the kind holds it, and it is not the exact type a
    /// literal pins, so `Literal["a"]` does not.
    SubStr(&'static str),
    /// A byte string, as its length: a length bound over the kind is decided at
    /// a count, and a kind with one value has no count to be decided at.
    Bytes(usize),
    List(Vec<Obj>),
    Tuple(Vec<Obj>),
    Set(Vec<Obj>),
    FrozenSet(Vec<Obj>),
    Map(Vec<(Key, Obj)>),
    /// A value of no listed kind, hashable: `object()`, the key a dict keyed
    /// by a complement of kinds may carry and a dict keyed by kinds may not.
    Object,
    /// An instance of a subclass of the value's kind, which holds what it holds and equals
    /// nothing else: a set keeps two of them, told apart by their number, and a literal
    /// takes neither. `None` and a `bool` have none, no class deriving from theirs.
    Copy(usize, Box<Obj>),
}

/// A mapping's key: a name, spelled as the exact `str` or as an instance of a
/// `str` subclass equal to it. A record's field reads both, since a dict's
/// lookup finds either under the name; a literal reads the first alone, which
/// is the key a refutation of a record against a literal-keyed map stands on.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Key {
    Exact(&'static str),
    Subclass(&'static str),
}

impl Key {
    /// The name the key is equal to.
    fn name(self) -> &'static str {
        match self {
            Key::Exact(name) | Key::Subclass(name) => name,
        }
    }

    /// The key as a value, which is what a clause's key schema reads.
    fn value(self) -> Obj {
        match self {
            Key::Exact(name) => Obj::Str(name),
            Key::Subclass(name) => Obj::SubStr(name),
        }
    }
}

/// The fixed constant pool that generated `Literal` and bound indices point
/// into. Indices 0..=2 are numbers (usable as bounds); 3 and 4 add a string
/// and a bool so the typed-singleton distinction is exercised.
fn const_pool() -> Vec<Obj> {
    vec![
        Obj::Int(0),
        Obj::Int(1),
        Obj::Int(5),
        Obj::Str("a"),
        Obj::Bool(true),
    ]
}
const POOL_LEN: usize = 5;

fn as_num(v: &Obj) -> Option<f64> {
    match v {
        // bool is an int in Python, so it orders numerically.
        Obj::Bool(b) => Some(f64::from(u8::from(*b))),
        #[expect(
            clippy::cast_precision_loss,
            reason = "the model's own comparison, which rounds as Python's float() does"
        )]
        Obj::Int(i) => Some(*i as f64),
        Obj::Float(f) => Some(*f),
        Obj::Copy(_, storage) => as_num(storage),
        _ => None,
    }
}

fn val_len(v: &Obj) -> Option<usize> {
    match v {
        Obj::Str(s) | Obj::SubStr(s) => Some(s.chars().count()),
        Obj::Bytes(len) => Some(*len),
        Obj::List(xs) | Obj::Tuple(xs) | Obj::Set(xs) | Obj::FrozenSet(xs) => Some(xs.len()),
        Obj::Map(m) => Some(m.len()),
        Obj::Copy(_, storage) => val_len(storage),
        _ => None,
    }
}

/// Typed-singleton equality: same type *and* equal, so `Literal[1]` admits
/// neither `True` nor `1.0`, and `Literal["a"]` no `str` subclass's `"a"`.
fn typed_eq(constant: &Obj, v: &Obj) -> bool {
    match (constant, v) {
        (Obj::None, Obj::None) => true,
        (Obj::Bytes(a), Obj::Bytes(b)) => a == b,
        (Obj::Bool(a), Obj::Bool(b)) => a == b,
        (Obj::Int(a), Obj::Int(b)) => a == b,
        (Obj::Float(a), Obj::Float(b)) => a == b,
        (Obj::Str(a), Obj::Str(b)) => a == b,
        _ => false,
    }
}

fn bound_holds(constraint: &Constraint, value: &Obj, pool: &[Obj]) -> bool {
    use core::cmp::Ordering;
    let cmp_to = |index: &OperandIx, ok: fn(Ordering) -> bool| {
        match (as_num(value), as_num(&pool[index.get()])) {
            (Some(lhs), Some(rhs)) => lhs.partial_cmp(&rhs).is_some_and(ok),
            _ => false, // a numeric bound on a non-numeric value raises: non-member
        }
    };
    match constraint {
        Constraint::Ge(index) => cmp_to(index, |ord| ord != Ordering::Less),
        Constraint::Gt(index) => cmp_to(index, |ord| ord == Ordering::Greater),
        Constraint::Le(index) => cmp_to(index, |ord| ord != Ordering::Greater),
        Constraint::Lt(index) => cmp_to(index, |ord| ord == Ordering::Less),
        Constraint::MinLen(min) => val_len(value).is_some_and(|len| len >= *min),
        Constraint::MaxLen(max) => val_len(value).is_some_and(|len| len <= *max),
        Constraint::MultipleOf(index) => match (as_num(value), as_num(&pool[index.get()])) {
            (Some(lhs), Some(rhs)) if rhs != 0.0 => lhs % rhs == 0.0,
            _ => false,
        },
        // Not generated for this oracle (opaque user code); never reached.
        Constraint::Predicate(_) | Constraint::Regex(_) => false,
    }
}

/// Match a sequence's items against its shape with the oracle's *own* matcher,
/// sharing no code with the decision procedure under test.
///
/// The denotation, written out: the first `prefix.len()` items must belong to
/// the prefix schemas positionally, and every item past them to the tail --
/// with no such item at all when there is no tail. It is short enough to read
/// against the definition, which is what makes it an oracle rather than a
/// second implementation of the same walk.
fn seq_matches(shape: &SeqShape, items: &[Obj], pool: &[Obj]) -> bool {
    let fits = match &shape.tail {
        Some(_) => items.len() >= shape.prefix.len(),
        None => items.len() == shape.prefix.len(),
    };
    fits && items.iter().enumerate().all(|(i, item)| {
        let element = shape.prefix.get(i).or(shape.tail.as_deref());
        element.is_some_and(|schema| member_full(schema, item, pool))
    })
}

/// Reference membership over the non-opaque fragment, transcribing each node's
/// denotation directly.
/// Whether `value` is of `kind`: its type derives from the kind's builtin, so a
/// boolean is of `int`'s kind too.
fn is_of_kind(value: &Obj, kind: Kind) -> bool {
    matches!(
        (value, kind),
        (Obj::None, Kind::NoneType)
            | (Obj::Bool(_), Kind::Bool | Kind::Int)
            | (Obj::Int(_), Kind::Int)
            | (Obj::Float(_), Kind::Float)
            | (Obj::Str(_) | Obj::SubStr(_), Kind::Str)
            | (Obj::Bytes(_), Kind::Bytes)
            | (Obj::List(_), Kind::List)
            | (Obj::Tuple(_), Kind::Tuple)
            | (Obj::Set(_), Kind::Set)
            | (Obj::FrozenSet(_), Kind::FrozenSet)
            | (Obj::Map(_), Kind::Dict)
    )
}

fn member_full(schema: &Schema, value: &Obj, pool: &[Obj]) -> bool {
    // A kind and its parts read a value by what it holds, and a literal the value itself.
    let value = match (schema, value) {
        (
            Schema::Literal(_)
            | Schema::Union(_)
            | Schema::Intersection(_)
            | Schema::Complement(_)
            | Schema::Refine { .. },
            _,
        ) => value,
        (_, Obj::Copy(_, storage)) => storage,
        _ => value,
    };
    match schema {
        Schema::Anything(_) => true,
        Schema::Nothing => false,
        Schema::NoneType => matches!(value, Obj::None),
        Schema::Bool => matches!(value, Obj::Bool(_)),
        Schema::Int => matches!(value, Obj::Bool(_) | Obj::Int(_)), // bool ⊆ int
        Schema::Float => matches!(value, Obj::Float(_)),
        Schema::Str => matches!(value, Obj::Str(_) | Obj::SubStr(_)),
        Schema::Bytes => matches!(value, Obj::Bytes(_)),
        Schema::Literal(index) => typed_eq(&pool[index.get()], value),
        Schema::Coll { container, element } => match (container, value) {
            (CollKind::Set, Obj::Set(items)) | (CollKind::FrozenSet, Obj::FrozenSet(items)) => {
                items.iter().all(|item| member_full(element, item, pool))
            }
            _ => false,
        },
        Schema::Seq { container, shape } => match (container, value) {
            (SeqKind::List, Obj::List(items)) | (SeqKind::Tuple, Obj::Tuple(items)) => {
                seq_matches(shape, items, pool)
            }
            _ => false,
        },
        Schema::KeyedMap { fields, defaults } => match value {
            Obj::Map(entries) => {
                let fields_ok = fields.iter().all(|field| {
                    match entries.iter().find(|(key, _)| &*field.name == key.name()) {
                        Some((_, val)) => member_full(&field.schema, val, pool),
                        None => !field.required,
                    }
                });
                let rest_ok = entries.iter().all(|(key, val)| {
                    if fields.iter().any(|field| &*field.name == key.name()) {
                        return true;
                    }
                    defaults.iter().any(|clause| {
                        member_full(&clause.key, &key.value(), pool)
                            && member_full(&clause.value, val, pool)
                    })
                });
                fields_ok && rest_ok
            }
            _ => false,
        },
        Schema::Refine { base, constraints } => {
            member_full(base, value, pool)
                && constraints
                    .iter()
                    .all(|constraint| bound_holds(constraint, value, pool))
        }
        Schema::Union(members) => members
            .iter()
            .any(|member| member_full(member, value, pool)),
        Schema::Intersection(members) => members
            .iter()
            .all(|member| member_full(member, value, pool)),
        Schema::Complement(inner) => !member_full(inner, value, pool),
        // The opaque leaves are excluded from the generator below.
        other => unreachable!("oracle does not model {other:?}"),
    }
}

/// The values at the edge of every kind, which no schema has to name.
fn kind_edges() -> Vec<Obj> {
    vec![
        Obj::None,
        Obj::Bool(true),
        Obj::Bool(false),
        Obj::Int(0),
        Obj::Int(1),
        Obj::Int(2),
        Obj::Int(5),
        Obj::Int(i64::MIN),
        Obj::Int(i64::MIN + 1),
        Obj::Int(i64::MAX),
        Obj::Float(1.0),
        Obj::Float(2.5),
        Obj::Float(f64::NAN),
        Obj::Float(9_007_199_254_740_992.0),
        Obj::Str("a"),
        Obj::Str("b"),
        Obj::Str(""),
        // The values at the edge of a kind's universe, which is where a
        // representation built by hand stops describing the set it names: the
        // newline a length bound must count, the end of the integer range a
        // residue class is lifted across, the first float that is no integer's
        // equal, and the value outside every order.
        Obj::Str("\n"),
        Obj::Str("a\nb"),
        Obj::Bytes(0),
        Obj::Bytes(1),
        Obj::List(vec![]),
        Obj::List(vec![Obj::Int(1)]),
        Obj::List(vec![Obj::Int(1), Obj::Str("a")]),
        Obj::Set(vec![]),
        Obj::Set(vec![Obj::Int(1)]),
        Obj::FrozenSet(vec![]),
        Obj::FrozenSet(vec![Obj::Int(1)]),
        Obj::Tuple(vec![]),
        Obj::Tuple(vec![Obj::Int(1)]),
        Obj::Tuple(vec![Obj::Int(1), Obj::Str("a")]),
        Obj::Map(vec![]),
        Obj::Map(vec![(Key::Exact("a"), Obj::Int(1))]),
        Obj::Map(vec![
            (Key::Exact("a"), Obj::Int(1)),
            (Key::Exact("b"), Obj::Str("a")),
        ]),
        // An entry whose key is not a declared field exercises the open-record
        // `defaults` arm against both a matching and a non-matching value.
        Obj::Map(vec![(Key::Exact("c"), Obj::Int(1))]),
        Obj::Map(vec![
            (Key::Exact("a"), Obj::Int(1)),
            (Key::Exact("c"), Obj::Str("a")),
        ]),
    ]
}

/// Strings of each small length, so a length bound has a word on both sides.
const SIZED: [&str; 7] = ["", "a", "ab", "abc", "abcd", "abcde", "abcdef"];
/// Field names in the order the generator declares them.
const NAMES: [&str; 6] = ["a", "b", "c", "d", "e", "f"];

/// The corpus's own spelling of a field name, since a value's keys are static.
///
/// A record admits a mapping whose keys are *its* names, so a value built with
/// any other name is a non-member however well it is shaped -- which reads as a
/// universe too thin rather than as the bug it is.
fn static_name(name: &str) -> Option<&'static str> {
    NAMES.into_iter().find(|known| *known == name)
}
/// How far past a schema's own width the derived universe reaches.
const EDGE_SPAN: usize = 1;

/// The universe a property is judged over: every kind's edge, and every value
/// the schemas drawn put a boundary at.
///
/// A corpus written by hand holds the values its author thought of, and a
/// generator draws schemas whose boundaries that author never saw: a length
/// bound at three decides on sequences of two, three and four, and a universe
/// holding none of them reports the relation sound because nothing in it can
/// say otherwise. So each schema contributes its own edges -- the operand of
/// every bound with its two neighbors, a container of each kind at each side
/// of every length, the constant of every literal with the values beside it,
/// and a mapping at each side of every record's width -- and the property is
/// judged over the union of those with the fixed kind edges.
fn boundary_values(schemas: &[&Schema]) -> Vec<Obj> {
    let mut pool = kind_edges();
    // Twice over the same pool. The first pass is what each schema contributes
    // on its own; the second builds the composites again with every schema's
    // contribution already in the pool, so a node is probed with values the
    // other schema put there. One pass cannot: the pair is read left to right,
    // and the left schema's nodes are built before the right has contributed.
    let mut sources: Vec<Vec<Obj>> = Vec::new();
    for _ in 0..2 {
        sources.clear();
        for schema in schemas {
            sources.push(edges_of(schema, &mut pool));
        }
    }
    sources.push(crossed_sequences(schemas, &mut pool));
    // The fixed edges first, then the sources round-robin.
    //
    // Round-robin rather than concatenated, and the reason is the cap below: a
    // universe read off a concatenation spends its budget on whichever source
    // came first, and the cross pass -- which is last, and which is the only
    // source holding one schema's head beside another's tail -- filled the
    // budget on its own. A pair whose subject contributed nothing that
    // survived then read as "no value refutes it" while the universe held 768
    // values of the other schema.
    let mut values = kind_edges();
    values.extend(interleaved(&sources));
    // The cap is read after the duplicates leave, so a node that repeats a
    // value cannot push another node's own values past the end.
    deduplicated(values, CAP_UNIVERSE)
}

/// The values in order, each kept the first time it is seen, up to `cap`.
///
/// Read before a cap, because a cap spent on a value the list already holds
/// buys nothing and costs the value behind it. It stops at the cap, since a
/// value past it would be cut and each one read is compared with every value
/// kept. The universe's cap is read this way, and a *node's* cap needs it for
/// the same reason and at a shape where it decides the answer. `candidates`
/// round-robins three sources that overlap by construction -- the pool the
/// inherited values are strided from already
/// holds the node's own -- so without it a variadic tuple over the top spends
/// four of its first twenty on one repeated single-element tuple, and the
/// tuple holding a `bool` falls past the quarter-cap. That is the value which
/// separates the shape from a tuple over the complement of `bool`, and a
/// refutation between the two would then have no witness in the universe.
///
/// Compared rather than rendered to a key. A key per value is what the
/// universe could afford at one call; this is read once per node, and a node
/// builds a member from every candidate of its element, so spelling a tree of
/// values at each of them costs four times the laws' running time -- measured,
/// against one-and-a-third for the comparison. Two NaNs compare unequal and
/// both stay, which is the only repeat a rendered key would have dropped and
/// this keeps.
fn deduplicated(values: Vec<Obj>, cap: usize) -> Vec<Obj> {
    let mut kept: Vec<Obj> = Vec::with_capacity(values.len().min(cap));
    for value in values {
        if kept.len() == cap {
            break;
        }
        if !kept.contains(&value) {
            kept.push(value);
        }
    }
    kept
}

/// A tailed shape at its first element past the prefix, where its tail begins,
/// against a bound the other shape puts on its element there.
///
/// A value of the tail grown past the bound ([`sized_past`]) tells them apart:
/// `list[set[float]]` below a list of `Any` of at most one is refuted by
/// `[{0.0, 1.0}]`, and neither side spells a set of two -- the bound builds its
/// widths out of one item, and the subject's tail builds its own member at no
/// width. [`crossed_sequences`]' crossing fills fixed shapes alone, so this runs
/// beside it, ahead of the crossings that can fill the cap, since its values
/// are few as the sized ones are.
fn tails_grown_past_bounds(shapes: &[(SeqKind, &SeqShape)], cap: usize, made: &mut Vec<Obj>) {
    for (container, mine) in shapes {
        let Some(tail) = mine.tail.as_deref() else {
            continue;
        };
        let Some(base): Option<Vec<Obj>> = mine
            .prefix
            .iter()
            .map(|element| a_member(element, MEMBER_FUEL))
            .collect()
        else {
            continue; // a position with no member of its own builds no value
        };
        for (_, theirs) in shapes {
            let Some(element) = theirs.prefix.get(base.len()).or(theirs.tail.as_deref()) else {
                continue;
            };
            for value in sized_past(tail, element) {
                let mut items = base.clone();
                items.push(value);
                made.push(hold(*container, items));
                if made.len() >= cap {
                    return;
                }
            }
        }
    }
}

/// Values of one sequence whose positions come from another's.
///
/// The construction a per-schema universe cannot reach, and a refutation about
/// a sequence needs it. A pair of sequences is separated at a position: a value
/// of `a` whose position *i* lies outside `b`'s element there. Building each
/// schema's values on its own gives `a`'s positions filled from `a` and `b`'s
/// from `b`, and the witness is one schema's head beside the other's tail -- a
/// combination neither builds.
///
/// `list[not None, X] <= list[not tuple[Any, Float], Y]` is such a pair. It is
/// refuted, because a two-element tuple ending in a float is not `None` and is
/// not outside `tuple[Any, Float]`. Built per schema, the universe holds
/// `[that tuple, None]` from the right schema and `[a small tuple, an int]`
/// from the left, and never `[that tuple, an int]`, which is the value under
/// the refutation.
///
/// Bounded the way everything here is: each ordered pair, each position of the
/// one with a fixed width, each of a capped set of candidates.
fn crossed_sequences(schemas: &[&Schema], out: &mut Vec<Obj>) -> Vec<Obj> {
    let mut shapes: Vec<(SeqKind, &SeqShape)> = Vec::new();
    for schema in schemas {
        shapes_named_by(schema, &mut shapes);
    }
    // The schema at one position of a shape: the prefix where it reaches, and
    // the repeating tail past it. A tailed shape has a schema at every width,
    // which is what lets a fixed one be crossed against it.
    let at = |shape: &SeqShape, position: usize| {
        shape
            .prefix
            .get(position)
            .or(shape.tail.as_deref())
            .cloned()
    };
    // Built until the cap is full and no further: what is made past it is cut
    // below, and nothing reads the pool after this pass.
    let cap = CAP_PER_NODE * 4;
    let mut made = Vec::new();
    // A set or a record a schema names, at the widths a bound in either
    // schema names ([`sized_past`]): `dict[str, set[Any]]` below `Any` of at
    // most one is refuted by a dict of two keys whose values are sets. First,
    // because they are few and the crossings below can fill the cap.
    let mut sized: Vec<&Schema> = Vec::new();
    for schema in schemas {
        sized_named_by(schema, &mut sized);
    }
    for mine in sized {
        for theirs in schemas {
            made.extend(sized_past(mine, theirs));
        }
    }
    tails_grown_past_bounds(&shapes, cap, &mut made);
    'crossed: for (container, mine) in &shapes {
        if mine.tail.is_some() {
            continue; // no fixed width to fill
        }
        let Some(base): Option<Vec<Obj>> = mine
            .prefix
            .iter()
            .map(|element| a_member(element, MEMBER_FUEL))
            .collect()
        else {
            continue; // a position with no member of its own builds no value
        };
        for (_, theirs) in &shapes {
            for position in 0..base.len() {
                let Some(element) = at(theirs, position) else {
                    continue;
                };
                let mut fill: Vec<Obj> = candidates(&element, out)
                    .into_iter()
                    .take(CAP_PER_NODE / 4)
                    .collect();
                fill.extend(crossed_position(
                    &mine.prefix[position],
                    &element,
                    out,
                    CROSS_DEPTH,
                ));
                fill.extend(sized_past(&mine.prefix[position], &element));
                for value in fill {
                    let mut items = base.clone();
                    items[position] = value;
                    made.push(hold(*container, items));
                    if made.len() == cap {
                        break 'crossed;
                    }
                }
            }
        }
    }
    // And the widths a *length bound* separates, filled from the other schema's
    // elements. A bound is told from the shape it narrows by a value of that
    // shape at a width the bound refuses, and the elements have to come from
    // the schema the value must be a member of: `list[set[Any]]` below
    // `list[Any]` of at most two is refuted by a three-element list of sets,
    // and neither the bound -- which builds its widths out of a fixed item --
    // nor the subject -- which reaches two past its own prefix -- spells one.
    // A bound over the top, a complement, a union or a meet narrows every
    // sequence its base holds, so its widths are built in the container of the
    // shape they are filled from: `list[float]` below `None | (Any of at most
    // two)`, or below `not None` of at most two, is refuted by a list of three
    // floats.
    'bounded: for (container, len) in bounded_widths(schemas) {
        for (shaped, theirs) in &shapes {
            if made.len() >= cap {
                break 'bounded;
            }
            for element in theirs
                .elements()
                .flat_map(|element| candidates(element, out))
                .take(CAP_PER_NODE / 4)
            {
                for width in len.saturating_sub(EDGE_SPAN)..=(len + EDGE_SPAN) {
                    if made.len() >= cap {
                        break 'bounded;
                    }
                    made.push(hold(
                        container.unwrap_or(*shaped),
                        vec![element.clone(); width],
                    ));
                }
            }
        }
    }
    made.truncate(cap);
    out.extend(made.iter().cloned());
    made
}

/// Values of `mine` at each width a length bound in `theirs` names, and the
/// widths beside it: the values a bound is told from a sized schema by.
///
/// A bound narrows what its base holds, and a base holding every container
/// narrows a set and a record too, so a sized schema is told from it by a
/// value of its own at a width the bound refuses. The bound builds its widths
/// out of a fixed item, which is no member of the schema, and the schema
/// builds its own widths alone: `list[set[int], R]` below the same list whose
/// first position is `Any` of at most one is refuted by a list whose head is a
/// set of two integers, and neither side spells one. The members come from
/// [`sized_like`], so a set's are distinct, and each value is kept only where
/// it is a member of `mine`, since a value of `mine` is the one a refutation
/// stands on. A bound on a set's element is told the same way a level in, by a
/// set holding a value of `mine`'s element at a width the bound refuses:
/// `frozenset[set[float]]` below `frozenset[Any]` of members of at most one is
/// refuted by a frozenset holding a set of two floats, whose class hashes.
fn sized_past(mine: &Schema, theirs: &Schema) -> Vec<Obj> {
    let pool = const_pool();
    let mut widths = Vec::new();
    every_bound_width(theirs, &mut widths);
    let mut values: Vec<Obj> = widths
        .into_iter()
        .flat_map(|len| len.saturating_sub(EDGE_SPAN)..=(len + EDGE_SPAN))
        .flat_map(|width| sized_like(mine, width, MEMBER_FUEL))
        .filter(|value| member_full(mine, value, &pool))
        .collect();
    if let (
        Schema::Coll { container, element },
        Schema::Coll {
            container: other,
            element: bounded,
        },
    ) = (unrefined(mine), unrefined(theirs))
        && container == other
    {
        values.extend(
            sized_past(element, bounded)
                .into_iter()
                .map(|value| gather(*container, vec![value]))
                .filter(|value| member_full(mine, value, &pool)),
        );
    }
    if let (
        Schema::KeyedMap { fields, .. },
        Schema::KeyedMap {
            fields: named,
            defaults,
        },
    ) = (unrefined(mine), unrefined(theirs))
    {
        values.extend(sized_past_a_field(fields, named, defaults, mine));
    }
    values
}

/// Each record of `fields` holding, under one of its names, a value past a
/// bound the other record reads that name with -- by its field of that name
/// or by a clause holding it -- and a member of its own under each other name
/// it requires: `{"a?": tuple[float, ...]}` below a record reading `a` as
/// anything of at most two items is refuted by `{"a": (0.0, 0.0, 0.0)}`, which
/// only the field's own bound-crossing values build.
fn sized_past_a_field(
    fields: &Fields,
    named: &Fields,
    defaults: &Clauses,
    mine: &Schema,
) -> Vec<Obj> {
    let pool = const_pool();
    let mut values = Vec::new();
    for field in fields.iter() {
        let Some(name) = static_name(&field.name) else {
            continue;
        };
        let Some(theirs) = schema_at(named, defaults, name) else {
            continue;
        };
        let Some(rest): Option<Vec<(Key, Obj)>> = fields
            .iter()
            .filter(|other| other.required && other.name != field.name)
            .map(|other| {
                Some((
                    Key::Exact(static_name(&other.name)?),
                    a_member(&other.schema, MEMBER_FUEL)?,
                ))
            })
            .collect()
        else {
            continue; // a required name with no member of its own builds no record
        };
        for value in sized_past(&field.schema, &theirs) {
            let mut entries = rest.clone();
            entries.push((Key::Exact(name), value));
            let record = Obj::Map(entries);
            if member_full(mine, &record, &pool) {
                values.push(record);
            }
        }
    }
    values
}

/// Every length bound a schema names, over any base, through the wrappers
/// [`widths_named_by`] looks through.
///
/// [`widths_named_by`] keeps the bounds a sequence is built at, with their
/// container, and so skips a bound over a set or a mapping. A sized schema is
/// told from such a bound by a value of its own at the bound's width just the
/// same: `dict[str, None]` below `dict[str, Any]` of at most one entry is
/// refuted by a dict of two `None`s, which only the subject builds and only at
/// a width the other schema names.
fn every_bound_width(schema: &Schema, out: &mut Vec<usize>) {
    match schema {
        Schema::Refine { base, constraints } => {
            for constraint in constraints.iter() {
                if let Constraint::MinLen(len) | Constraint::MaxLen(len) = constraint {
                    out.push(*len);
                }
            }
            every_bound_width(base, out);
        }
        Schema::Complement(inner) => every_bound_width(inner, out),
        Schema::Union(members) | Schema::Intersection(members) => {
            for member in members.iter() {
                every_bound_width(member, out);
            }
        }
        _ => {}
    }
}

/// How deep the crossing goes past the position it starts at.
///
/// One level reaches the pair that asked for it, and the generator draws
/// shapes one deeper again -- a sequence inside a tuple inside a list is a
/// draw, and the two schemas are separated wherever they nest. A level costs a
/// capped set of values per position of a shape both sides nest that far, and
/// two of them cost nothing that a thousand cases over this module can measure
/// -- 174 seconds against 180, inside the spread of a run.
const CROSS_DEPTH: usize = 2;

/// The same crossing, one position *inside* a position.
///
/// [`crossed_sequences`] fills a position of one shape from the other's
/// element there, which separates the pair where the element schemas differ at
/// the top. They differ one level down as often: `list[tuple[None, Any], X]`
/// is refuted below `list[tuple[*not float], X]` because the subject's tuple
/// admits a float at its second position, and the witness is a list whose head
/// is `(None, 1.0)`. Neither half of the flat crossing builds it -- a value of
/// the *other* schema's tuple is not the subject's tuple at all, and the
/// subject's own tuple is filled from its own positions, where a cap divided
/// by the width and again by the depth reaches five kinds of the ten.
///
/// So the fill recurses: the value at a position is the subject's member
/// *there* with one of its positions taken from the other schema's element at
/// that position. Bounded the way the flat crossing is -- each position, a
/// capped set of candidates, and [`CROSS_DEPTH`] levels of it.
///
/// A tailed shape is filled at one slot of its tail as well, the one past its
/// prefix that [`a_member`] builds, since a member carries the tail's values
/// only there. A variadic tuple inside a list is separated on that slot alone:
/// `list[tuple[M, ...], t]`, with `M` a map whose `str` keys take floats, is
/// refuted below `list[tuple[{}, ...], t]` by a list whose head is
/// `({"a": 1.0},)`. The subject's own tuple holds that value, behind the empty
/// map and the non-members a clause admitting no value is probed with, and the
/// quarter-cap a position reads through cut it.
fn crossed_position(mine: &Schema, theirs: &Schema, out: &mut Vec<Obj>, fuel: usize) -> Vec<Obj> {
    if fuel == 0 {
        return Vec::new();
    }
    match (mine, theirs) {
        (
            Schema::Seq {
                container,
                shape: ours,
            },
            Schema::Seq { shape: other, .. },
        ) => crossed_shape(*container, ours, other, out, fuel),
        (
            Schema::KeyedMap { fields, defaults },
            Schema::KeyedMap {
                fields: their_fields,
                defaults: their_defaults,
            },
        ) => crossed_record(
            (fields, defaults),
            (their_fields, their_defaults),
            out,
            fuel,
        ),
        _ => Vec::new(),
    }
}

/// [`crossed_position`] at a pair of sequence shapes.
fn crossed_shape(
    container: SeqKind,
    ours: &SeqShape,
    other: &SeqShape,
    out: &mut Vec<Obj>,
    fuel: usize,
) -> Vec<Obj> {
    let Some(mut base): Option<Vec<Obj>> = ours
        .prefix
        .iter()
        .map(|element| a_member(element, MEMBER_FUEL))
        .collect()
    else {
        return Vec::new(); // a position with no member of its own builds no value
    };
    // The tail's slot where the tail has a member; one it has none of is a
    // slot no member of the shape fills.
    base.extend(
        ours.tail
            .as_deref()
            .and_then(|tail| a_member(tail, MEMBER_FUEL)),
    );
    let mut made = Vec::new();
    for position in 0..base.len() {
        let Some(element) = other
            .prefix
            .get(position)
            .or(other.tail.as_deref())
            .cloned()
        else {
            continue;
        };
        let Some(own) = ours.prefix.get(position).or(ours.tail.as_deref()) else {
            continue;
        };
        let mut fill: Vec<Obj> = candidates(&element, out)
            .into_iter()
            .take(CAP_PER_NODE / 4)
            .collect();
        fill.extend(crossed_position(own, &element, out, fuel - 1));
        for value in fill {
            let mut items = base.clone();
            items[position] = value;
            made.push(hold(container, items));
        }
    }
    made.truncate(CAP_PER_NODE);
    made
}

/// The same crossing at a key of a record, as [`crossed_shape`] makes it at a
/// position of a sequence.
///
/// A record is separated from another at a key one level down as often as a
/// sequence is at a position: `list[{a?: {str: Any}}, X]` is refuted below
/// `list[{str: {"a": Any, str: None}}, X]` by a list whose head is
/// `{"a": {"b": 0}}`, the subject's inner record holding a name its clause
/// takes anything at and the other's takes only `None` at. The subject's own
/// record holds that value two levels down, behind the probes and inherited
/// values each level interleaves with its own, and caps read at three levels
/// cut it at the second.
///
/// So the value at a key is the subject's record with that key filled from the
/// other record's schema there, and the crossing recurses into the two schemas
/// the records read the key with. The keys are the subject's own -- each
/// field's name and the names [`record_edges`] probes its clauses under -- and
/// a key the other record reads with nothing is skipped, since every value
/// there separates the two and [`record_edges`] builds one.
fn crossed_record(
    (fields, defaults): (&Fields, &Clauses),
    (their_fields, their_defaults): (&Fields, &Clauses),
    out: &mut Vec<Obj>,
    fuel: usize,
) -> Vec<Obj> {
    let base = required_entries(fields);
    let names = fields
        .iter()
        .filter_map(|field| static_name(&field.name))
        .chain(undeclared_names(fields));
    let mut made = Vec::new();
    for name in names {
        let (Some(own), Some(element)) = (
            schema_at(fields, defaults, name),
            schema_at(their_fields, their_defaults, name),
        ) else {
            continue;
        };
        let mut fill: Vec<Obj> = candidates(&element, out)
            .into_iter()
            .take(CAP_PER_NODE / 4)
            .collect();
        fill.extend(crossed_position(&own, &element, out, fuel - 1));
        made.extend(
            fill.into_iter()
                .map(|value| probed(&base, Key::Exact(name), value)),
        );
    }
    made.truncate(CAP_PER_NODE);
    made
}

/// Each length bound a sequence in `schemas` carries, with its container.
///
/// Read through the refinement, because a bound is a node above the shape it
/// narrows and the shape is what a value of that width has to be built as.
fn bounded_widths(schemas: &[&Schema]) -> Vec<(Option<SeqKind>, usize)> {
    let mut found = Vec::new();
    for schema in schemas {
        widths_named_by(schema, &mut found);
    }
    found
}

/// The sequence shapes a schema *names*: its own, and those under the
/// wrappers a pair is spelled through.
///
/// A pair of sequences is rarely two bare `Seq` nodes. `tuple[*Any]` of at
/// least three below `¬tuple[*None]` is refuted by `(None, None, None)`, and
/// that value is one the crossing builds -- the subject's width, filled from
/// the other schema's element -- if it sees the two shapes at all. Read off
/// the top node alone, it would see neither: one sits under a refinement and
/// the other under a complement, and the pair would go uncrossed with both in
/// plain sight. So a wrapper is looked through, and the members of a union or
/// meet are each looked at. Elements are not: a sequence *inside* a position
/// is [`crossed_position`]'s.
fn shapes_named_by<'a>(schema: &'a Schema, out: &mut Vec<(SeqKind, &'a SeqShape)>) {
    match schema {
        Schema::Seq { container, shape } => out.push((*container, shape)),
        Schema::Refine { base, .. } => shapes_named_by(base, out),
        Schema::Complement(inner) => shapes_named_by(inner, out),
        Schema::Union(members) | Schema::Intersection(members) => {
            for member in members.iter() {
                shapes_named_by(member, out);
            }
        }
        _ => {}
    }
}

/// The sets and the records a schema names, through the wrappers
/// [`shapes_named_by`] looks through: the sized schemas whose own values tell
/// them from a length bound, where a sequence is crossed with the other
/// schema's elements instead.
fn sized_named_by<'a>(schema: &'a Schema, out: &mut Vec<&'a Schema>) {
    match schema {
        Schema::Coll { .. } | Schema::KeyedMap { .. } => out.push(schema),
        Schema::Refine { base, .. } => sized_named_by(base, out),
        Schema::Complement(inner) => sized_named_by(inner, out),
        Schema::Union(members) | Schema::Intersection(members) => {
            for member in members.iter() {
                sized_named_by(member, out);
            }
        }
        _ => {}
    }
}

/// The length bounds a schema names, through the same wrappers, each with the
/// container it narrows: `None` for a bound over a base that holds a sequence
/// of any container -- the top, a complement, a union, a meet -- which narrows
/// every sequence its base holds and is built in the container of the shape
/// it is filled from.
fn widths_named_by(schema: &Schema, out: &mut Vec<(Option<SeqKind>, usize)>) {
    match schema {
        Schema::Refine { base, constraints } => {
            let narrowed = match base.as_ref() {
                Schema::Seq { container, .. } => Some(Some(*container)),
                Schema::Anything(_)
                | Schema::Complement(_)
                | Schema::Union(_)
                | Schema::Intersection(_) => Some(None),
                _ => None,
            };
            if let Some(container) = narrowed {
                for constraint in constraints.iter() {
                    if let Constraint::MinLen(len) | Constraint::MaxLen(len) = constraint {
                        out.push((container, *len));
                    }
                }
            }
            widths_named_by(base, out);
        }
        Schema::Complement(inner) => widths_named_by(inner, out),
        Schema::Union(members) | Schema::Intersection(members) => {
            for member in members.iter() {
                widths_named_by(member, out);
            }
        }
        _ => {}
    }
}

// THEORY: each-kind-is-closed
/// The universe separates a pair at a position *inside* a shape.
///
/// What this universe is for, asked at the depth its caps govern rather than
/// at the top. `list[tuple[*Any], list[float]]` is refuted below the same list
/// whose tuple runs over a complement, and it is refuted at the first
/// position: the witness is a list whose head is a tuple carrying a value the
/// complement excludes, and every part of that is a value some node of the
/// pair already names.
///
/// A universe can miss all of them for one reason with two faces: a scalar
/// placed behind twelve sized containers in the one-per-kind probes, or one
/// single-element tuple repeated over four of the first twenty places of a
/// candidate list, spends the quarter-cap a position reads through before the
/// tuple is reached. A cap spent on what it does not need to buy is what this
/// asserts against.
#[test]
fn the_universe_separates_a_pair_inside_a_shape() {
    let pool = const_pool();
    let defs = fixpoint_defs();
    let variadic = |element: Schema| Schema::Seq {
        container: SeqKind::Tuple,
        shape: SeqShape::homogeneous(element),
    };
    let floats = Schema::Seq {
        container: SeqKind::List,
        shape: SeqShape::homogeneous(Schema::Float),
    };
    let a = Schema::Seq {
        container: SeqKind::List,
        shape: SeqShape::fixed([variadic(Schema::ANYTHING), floats]),
    };
    for excluded in [Schema::NoneType, Schema::Bool, Schema::Int, Schema::Str] {
        let b = Schema::Seq {
            container: SeqKind::List,
            shape: SeqShape::fixed([
                variadic(Schema::Complement(Arc::new(excluded.clone()))),
                Schema::Ref(DefIx::new(1)),
            ]),
        };
        // The premise the law carries: a row whose pair is not refuted asserts
        // nothing about the universe.
        assert_eq!(
            a.subtype_relation_under(&b, &NoLeafRelations, &defs),
            Relation::Fails,
            "the pair excluding {excluded:?} is not refuted"
        );
        let subject = unfold_for_oracle(&a, &defs, ORACLE_UNFOLDS);
        let other = unfold_for_oracle(&b, &defs, ORACLE_UNFOLDS);
        assert!(
            boundary_values(&[&subject, &other]).iter().any(|value| {
                member_full(&subject, value, &pool) && !member_full(&other, value, &pool)
            }),
            "no value of the universe refutes the pair excluding {excluded:?}"
        );
    }
}

// THEORY: each-kind-is-closed
/// The universe separates a pair at a position *inside a position*.
///
/// The row above is this one level up: the pair is told apart at a position of
/// the outer shape, and the value that tells them apart is the subject's
/// member with that position filled from the other schema's element there.
/// They differ one level further down as often. `list[tuple[None, Any], t]` is
/// refuted below `list[tuple[*not float], t]` because the subject's tuple
/// admits a float at its second position and the other's tuple admits one
/// nowhere, so the witness is a list whose head is `(None, 1.0)` -- the
/// subject's tuple carrying the kind the other's excludes.
///
/// The flat crossing builds neither half of it. A value of the *other*
/// schema's tuple is not a tuple of the subject's shape at all, and the
/// subject's own tuple is filled from its own positions, where a cap divided
/// by the width and again by the depth reaches five kinds of the ten and need
/// not reach `float`. That is what [`crossed_position`] is for.
///
/// Held as drawn, with the reference at the second position: it unfolds into a
/// large schema, and crowding the caps is part of what the pair exercises.
#[test]
fn the_universe_separates_a_pair_inside_a_position() {
    let pool = const_pool();
    let defs = fixpoint_defs();
    let a = Schema::Seq {
        container: SeqKind::List,
        shape: SeqShape::fixed([
            Schema::Seq {
                container: SeqKind::Tuple,
                shape: SeqShape::fixed([Schema::NoneType, Schema::ANY]),
            },
            Schema::Ref(DefIx::new(1)),
        ]),
    };
    let b = Schema::Seq {
        container: SeqKind::List,
        shape: SeqShape::fixed([
            Schema::Seq {
                container: SeqKind::Tuple,
                shape: SeqShape::homogeneous(not(Schema::Float)),
            },
            Schema::Ref(DefIx::new(1)),
        ]),
    };
    // The premise the law carries: a pair that is not refuted asserts nothing.
    assert_eq!(
        a.subtype_relation_under(&b, &NoLeafRelations, &defs),
        Relation::Fails,
        "the pair is not refuted"
    );
    let subject = unfold_for_oracle(&a, &defs, ORACLE_UNFOLDS);
    let other = unfold_for_oracle(&b, &defs, ORACLE_UNFOLDS);
    assert!(
        boundary_values(&[&subject, &other]).iter().any(|value| {
            member_full(&subject, value, &pool) && !member_full(&other, value, &pool)
        }),
        "no value of the universe refutes the pair"
    );
}

// THEORY: each-kind-is-closed
/// The universe separates a pair at the tail of a position.
///
/// The row above with a variadic tuple at the outer position. Its members
/// carry the tail's values at the slots past the prefix and nowhere else, so
/// the pair is told apart there or not at all: `list[tuple[M, ...], t]`, with
/// `M` a map whose `str` keys take floats, is refuted below `list[tuple[{},
/// ...], t]` because a dict of `M` with an entry is not the empty one, and the
/// witness is a list whose head is `({"a": 1.0},)`.
///
/// A crossing that stops at a shape with a tail, as having no fixed width to
/// fill, leaves the map that separates them to the subject's own tuple, behind
/// the empty one and the non-members of `M`'s first clause, which admits no
/// value -- and there the quarter-cap a position reads through cuts it. The
/// pair is held as drawn: the clause admitting no value ahead of the one that
/// admits floats is what crowds the caps.
#[test]
fn the_universe_separates_a_pair_at_the_tail_of_a_position() {
    let pool = const_pool();
    let defs = fixpoint_defs();
    let head = |map: Schema| Schema::Seq {
        container: SeqKind::List,
        shape: SeqShape::fixed([
            Schema::Seq {
                container: SeqKind::Tuple,
                shape: SeqShape::homogeneous(map),
            },
            Schema::Ref(DefIx::new(1)),
        ]),
    };
    let a = head(Schema::KeyedMap {
        fields: Vec::new().into(),
        defaults: vec![
            MapClause {
                key: Schema::Literal(ConstIx::new(3)),
                value: Schema::Nothing,
            },
            MapClause {
                key: Schema::Str,
                value: Schema::Float,
            },
        ]
        .into(),
    });
    let b = head(Schema::KeyedMap {
        fields: Vec::new().into(),
        defaults: Vec::new().into(),
    });
    // The premise the law carries: a pair that is not refuted asserts nothing.
    assert_eq!(
        a.subtype_relation_under(&b, &NoLeafRelations, &defs),
        Relation::Fails,
        "the pair is not refuted"
    );
    let subject = unfold_for_oracle(&a, &defs, ORACLE_UNFOLDS);
    let other = unfold_for_oracle(&b, &defs, ORACLE_UNFOLDS);
    assert!(
        boundary_values(&[&subject, &other]).iter().any(|value| {
            member_full(&subject, value, &pool) && !member_full(&other, value, &pool)
        }),
        "no value of the universe refutes the pair"
    );
}

// THEORY: each-kind-is-closed
/// The universe separates a pair at a key of a record inside a position.
///
/// The rows above at a record rather than a sequence. `list[{a?: R}, t]`, with
/// `R` taking anything under every name, is refuted below `list[{str: S}, t]`,
/// with `S` taking anything under `"a"` and only `None` under any other name,
/// because `R` admits `{"b": 1}` and `S` does not. The witness is a list whose
/// head is `{"a": {"b": 1}}`: the subject's record with its field filled from
/// the schema the other record reads that key with.
///
/// The subject's own record holds that value two records down, behind the
/// probes and inherited values each level interleaves with its own, and the
/// caps cut it at the second level. That is what [`crossed_record`] is for.
/// Held as drawn, with the reference at the second position crowding the caps.
#[test]
fn the_universe_separates_a_pair_at_a_key_of_a_position() {
    let pool = const_pool();
    let defs = fixpoint_defs();
    let record = |fields: Vec<Field>, defaults: Vec<MapClause>| Schema::KeyedMap {
        fields: fields.into(),
        defaults: defaults.into(),
    };
    let optional = |schema: Schema| Field {
        name: "a".into(),
        schema,
        required: false,
    };
    let any_name = |value: Schema| MapClause {
        key: Schema::Str,
        value,
    };
    let head = |map: Schema| Schema::Seq {
        container: SeqKind::List,
        shape: SeqShape::fixed([map, Schema::Ref(DefIx::new(1))]),
    };
    let anything = record(vec![optional(Schema::ANY)], vec![any_name(Schema::ANY)]);
    let a = head(record(vec![optional(anything)], Vec::new()));
    let none_past_a = record(
        Vec::new(),
        vec![
            MapClause {
                key: Schema::Literal(ConstIx::new(3)),
                value: Schema::ANY,
            },
            any_name(Schema::NoneType),
        ],
    );
    let b = head(record(Vec::new(), vec![any_name(none_past_a)]));
    // The premise the law carries: a pair that is not refuted asserts nothing.
    assert_eq!(
        a.subtype_relation_under(&b, &NoLeafRelations, &defs),
        Relation::Fails,
        "the pair is not refuted"
    );
    let subject = unfold_for_oracle(&a, &defs, ORACLE_UNFOLDS);
    let other = unfold_for_oracle(&b, &defs, ORACLE_UNFOLDS);
    assert!(
        boundary_values(&[&subject, &other]).iter().any(|value| {
            member_full(&subject, value, &pool) && !member_full(&other, value, &pool)
        }),
        "no value of the universe refutes the pair"
    );
}

// THEORY: each-kind-is-closed
/// A length bound over a record is separated by a mapping of that many keys
/// holding what the record reads them with.
///
/// The pair: `dict[str, None]` of at least two keys, against `set[Any]`. It is
/// refuted by `{"a": None, "b": None}`, a dict and no set. The bound names the
/// width, and a mapping of two integers is no value of the record: the
/// subject's member is the mapping of two keys whose values the clause takes.
#[test]
fn a_length_bound_over_a_record_is_separated_by_a_mapping_it_admits() {
    let pool = const_pool();
    let defs = fixpoint_defs();
    let a = Schema::Refine {
        base: Arc::new(Schema::KeyedMap {
            fields: Vec::new().into(),
            defaults: vec![MapClause {
                key: Schema::Str,
                value: Schema::NoneType,
            }]
            .into(),
        }),
        constraints: vec![Constraint::MinLen(2)].into(),
    };
    let b = Schema::Coll {
        container: CollKind::Set,
        element: Arc::new(Schema::ANYTHING),
    };
    assert_eq!(
        a.subtype_relation_under(&b, &NoLeafRelations, &defs),
        Relation::Fails,
        "the pair is not refuted"
    );
    let subject = unfold_for_oracle(&a, &defs, ORACLE_UNFOLDS);
    let other = unfold_for_oracle(&b, &defs, ORACLE_UNFOLDS);
    assert!(
        boundary_values(&[&subject, &other]).iter().any(|value| {
            member_full(&subject, value, &pool) && !member_full(&other, value, &pool)
        }),
        "no value of the universe refutes the pair"
    );
}

// THEORY: each-kind-is-closed
/// A length bound over the top is separated from a record by a mapping of the
/// record's own at a width the bound refuses.
///
/// The pair, as the law drew it: `dict[str, set[Any]]` against `Any` of at
/// most one. It is refuted by `{"a": set(), "b": set()}`, a dict of two keys
/// whose values the clause takes. The bound builds its widths from one integer
/// repeated, which the clause does not take, and the record builds its own
/// member at the width of none.
#[test]
fn a_length_bound_over_the_top_is_separated_by_a_record_of_its_own() {
    let pool = const_pool();
    let defs = fixpoint_defs();
    let a = Schema::KeyedMap {
        fields: Vec::new().into(),
        defaults: vec![MapClause {
            key: Schema::Str,
            value: Schema::Coll {
                container: CollKind::Set,
                element: Arc::new(Schema::ANYTHING),
            },
        }]
        .into(),
    };
    let b = Schema::Refine {
        base: Arc::new(Schema::ANYTHING),
        constraints: vec![Constraint::MaxLen(1)].into(),
    };
    assert_eq!(
        a.subtype_relation_under(&b, &NoLeafRelations, &defs),
        Relation::Fails,
        "the pair is not refuted"
    );
    let subject = unfold_for_oracle(&a, &defs, ORACLE_UNFOLDS);
    let other = unfold_for_oracle(&b, &defs, ORACLE_UNFOLDS);
    assert!(
        boundary_values(&[&subject, &other]).iter().any(|value| {
            member_full(&subject, value, &pool) && !member_full(&other, value, &pool)
        }),
        "no value of the universe refutes the pair"
    );
}

// THEORY: each-kind-is-closed
/// A length bound at a position is separated from a set there by a set of the
/// position's own at a width the bound refuses.
///
/// The pair, as the law drew it: `list[set[int], R]` against the same list
/// whose first position is a meet of one member, `Any` of at most one. It is
/// refuted by a list whose head is a set of two integers. The bound builds its
/// widths from one integer repeated, and a set of those is one member long;
/// the subject's position builds its own member at the width of none.
#[test]
fn a_length_bound_at_a_position_is_separated_by_a_set_of_its_own() {
    let pool = const_pool();
    let defs = fixpoint_defs();
    let list = |head: Schema| Schema::Seq {
        container: SeqKind::List,
        shape: SeqShape {
            prefix: vec![head, Schema::Ref(DefIx::new(1))].into(),
            tail: None,
        },
    };
    let a = list(Schema::Coll {
        container: CollKind::Set,
        element: Arc::new(Schema::Int),
    });
    let b = list(Schema::Intersection(
        vec![Schema::Refine {
            base: Arc::new(Schema::ANYTHING),
            constraints: vec![Constraint::MaxLen(1)].into(),
        }]
        .into(),
    ));
    assert_eq!(
        a.subtype_relation_under(&b, &NoLeafRelations, &defs),
        Relation::Fails,
        "the pair is not refuted"
    );
    let subject = unfold_for_oracle(&a, &defs, ORACLE_UNFOLDS);
    let other = unfold_for_oracle(&b, &defs, ORACLE_UNFOLDS);
    assert!(
        boundary_values(&[&subject, &other]).iter().any(|value| {
            member_full(&subject, value, &pool) && !member_full(&other, value, &pool)
        }),
        "no value of the universe refutes the pair"
    );
}

/// A length bound on a tail's element is told by the subject's tail grown past
/// it.
///
/// The pair: `list[set[float]]`, its element a union of the one kind, against
/// a list of `Any` of at most one member. It is refuted by `[{0.0, 1.0}]`, and
/// neither side spells a set of two: the bound builds its widths out of one
/// item, the subject's tail builds its own member at no width, and a tailed
/// shape has no fixed position for the crossing to fill. Drawn by
/// `a_refutation_is_a_value` on a push lane.
#[test]
fn a_length_bound_on_a_tail_is_separated_by_the_tail_grown_past_it() {
    let defs = fixpoint_defs();
    let a = Schema::list(SeqShape::homogeneous(Schema::Coll {
        container: CollKind::Set,
        element: Arc::new(Schema::Union(vec![Schema::Float].into())),
    }));
    let b = Schema::list(SeqShape::homogeneous(Schema::Refine {
        base: Arc::new(Schema::ANYTHING),
        constraints: vec![Constraint::MaxLen(1)].into(),
    }));
    assert_eq!(
        a.subtype_relation_under(&b, &NoLeafRelations, &defs),
        Relation::Fails,
        "the pair is not refuted"
    );
    let subject = unfold_for_oracle(&a, &defs, ORACLE_UNFOLDS);
    let other = unfold_for_oracle(&b, &defs, ORACLE_UNFOLDS);
    assert!(
        a_value_parts(&subject, &other),
        "no list holding a set of two floats is built"
    );
}

// THEORY: each-kind-is-closed
/// A union of length bounds is separated by a sequence one longer than every
/// branch admits.
///
/// The pair: `list[int]` of at least one element, against the union of the
/// same list bounded to none and to two. It is refuted by a list of three
/// integers, which no branch's bound admits.
#[test]
fn a_union_of_length_bounds_is_separated_by_a_length_no_branch_admits() {
    let pool = const_pool();
    let defs = fixpoint_defs();
    let ints = Schema::list(SeqShape::homogeneous(Schema::Int));
    let bounded = |constraint: Constraint| Schema::Refine {
        base: Arc::new(ints.clone()),
        constraints: vec![constraint].into(),
    };
    let a = bounded(Constraint::MinLen(1));
    let b = Schema::Union(
        vec![
            bounded(Constraint::MaxLen(0)),
            bounded(Constraint::MaxLen(2)),
        ]
        .into(),
    );
    assert_eq!(
        a.subtype_relation_under(&b, &NoLeafRelations, &defs),
        Relation::Fails,
        "the pair is not refuted"
    );
    let subject = unfold_for_oracle(&a, &defs, ORACLE_UNFOLDS);
    let other = unfold_for_oracle(&b, &defs, ORACLE_UNFOLDS);
    assert!(
        boundary_values(&[&subject, &other]).iter().any(|value| {
            member_full(&subject, value, &pool) && !member_full(&other, value, &pool)
        }),
        "no value of the universe refutes the pair"
    );
}

// THEORY: each-kind-is-closed
/// The universe separates a pair whose sequences sit under a wrapper.
///
/// `tuple[*Any]` of at least three is refuted below `¬tuple[*None]`: a tuple
/// of three `None`s satisfies the bound and is exactly what the complement
/// excludes. The crossing builds that value -- a width the bound names, filled
/// from the other schema's element -- when it sees the two shapes, and read
/// off the top node alone it would see neither: the subject is a refinement
/// over its tuple and the other schema a complement over its own.
#[test]
fn the_universe_separates_a_pair_spelled_through_a_wrapper() {
    let pool = const_pool();
    let defs = fixpoint_defs();
    let variadic = |element: Schema| Schema::Seq {
        container: SeqKind::Tuple,
        shape: SeqShape::homogeneous(element),
    };
    let a = Schema::Refine {
        base: Arc::new(variadic(Schema::ANY)),
        constraints: vec![Constraint::MinLen(3)].into(),
    };
    let b = not(variadic(Schema::NoneType));
    // The premise the law carries: a pair that is not refuted asserts nothing.
    assert_eq!(
        a.subtype_relation_under(&b, &NoLeafRelations, &defs),
        Relation::Fails,
        "the pair is not refuted"
    );
    let subject = unfold_for_oracle(&a, &defs, ORACLE_UNFOLDS);
    let other = unfold_for_oracle(&b, &defs, ORACLE_UNFOLDS);
    assert!(
        boundary_values(&[&subject, &other]).iter().any(|value| {
            member_full(&subject, value, &pool) && !member_full(&other, value, &pool)
        }),
        "no value of the universe refutes the pair"
    );
}

/// A union contributes a value of *each* branch, not sixty-four of the first.
///
/// The pair: `list[float] | {"b": anything, str => nothing}` against the
/// fixpoint `μt. int | list[¬t]`. The refutation is the record branch -- the
/// map `{"b": 1}` is a member of the union and is neither an `int` nor a list,
/// so it is outside the fixpoint -- and the sequence branch has no witness at
/// all, because every list of floats the universe spells is a value of the
/// fixpoint too.
///
/// A node's cap read off the branches **concatenated** lets the sequence
/// branch spend it before the record branch contributes anything, so the
/// universe holds sixty-four values of the union and not one map, and the
/// record's own edges -- which lead with exactly the witness -- never reach
/// it. A record spending part of its own cap twice over the same map is the
/// second half of the same cause.
#[test]
fn a_union_contributes_a_value_of_every_branch() {
    let pool = const_pool();
    let defs = fixpoint_defs();
    let a = union(
        Schema::Seq {
            container: SeqKind::List,
            shape: SeqShape::homogeneous(Schema::Float),
        },
        Schema::keyed_map(
            vec![Field {
                name: "b".into(),
                schema: Schema::ANYTHING,
                required: true,
            }],
            vec![MapClause {
                key: Schema::Str,
                value: Schema::Nothing,
            }],
        ),
    );
    let b = Schema::Ref(DefIx::new(1));
    // The premise the law carries: a pair that is not refuted asserts nothing.
    assert_eq!(
        a.subtype_relation_under(&b, &NoLeafRelations, &defs),
        Relation::Fails,
        "the pair is not refuted"
    );
    let subject = unfold_for_oracle(&a, &defs, ORACLE_UNFOLDS);
    let other = unfold_for_oracle(&b, &defs, ORACLE_UNFOLDS);
    assert!(
        boundary_values(&[&subject, &other]).iter().any(|value| {
            member_full(&subject, value, &pool) && !member_full(&other, value, &pool)
        }),
        "no value of the universe refutes the pair"
    );
}

/// A length bound is separated by a value of the shape it narrows.
///
/// The pair: `list[set[Any]]` against `list[Any]` of at most two. It is refuted
/// by a **three-element list of sets** -- a member of the subject, one element
/// too long for the bound -- and nothing else separates them, because every
/// shorter list of sets is a value of both.
///
/// Neither side built one. The bound makes its widths out of a fixed item, so
/// the universe held three-element lists of *integers*, which are not members
/// of the subject. The subject reaches two elements past its own prefix, which
/// is what tells a tailed shape from a fixed one and is one short of what tells
/// it from a bound of two. The value has to be crossed: the width from the
/// bound, the element from the schema it must be a member of.
#[test]
fn a_length_bound_is_separated_by_the_shape_it_narrows() {
    let pool = const_pool();
    let defs = fixpoint_defs();
    let a = Schema::Seq {
        container: SeqKind::List,
        shape: SeqShape::homogeneous(Schema::Coll {
            container: CollKind::Set,
            element: Arc::new(Schema::ANYTHING),
        }),
    };
    let b = Schema::Refine {
        base: Arc::new(Schema::Seq {
            container: SeqKind::List,
            shape: SeqShape::homogeneous(Schema::ANYTHING),
        }),
        constraints: vec![Constraint::MaxLen(2)].into(),
    };
    assert_eq!(
        a.subtype_relation_under(&b, &NoLeafRelations, &defs),
        Relation::Fails,
        "the pair is not refuted"
    );
    let subject = unfold_for_oracle(&a, &defs, ORACLE_UNFOLDS);
    let other = unfold_for_oracle(&b, &defs, ORACLE_UNFOLDS);
    assert!(
        boundary_values(&[&subject, &other]).iter().any(|value| {
            member_full(&subject, value, &pool) && !member_full(&other, value, &pool)
        }),
        "no value of the universe refutes the pair"
    );
}

/// A length bound over the top is separated by a sequence of the subject's
/// own elements one past it.
///
/// The pair: `list[float]` against `None` or any value of at most two. It is
/// refuted by a list of three floats, and the bound sits on no sequence, so
/// it names a width in no container of its own: its widths are built in the
/// container of the subject's shape, from the subject's elements.
#[test]
fn a_length_bound_over_the_top_is_separated_by_a_sequence_past_it() {
    let pool = const_pool();
    let defs = fixpoint_defs();
    let a = Schema::Seq {
        container: SeqKind::List,
        shape: SeqShape::homogeneous(Schema::Float),
    };
    let b = Schema::Union(
        vec![
            Schema::Refine {
                base: Arc::new(Schema::ANYTHING),
                constraints: vec![Constraint::MaxLen(2)].into(),
            },
            Schema::NoneType,
        ]
        .into(),
    );
    assert_eq!(
        a.subtype_relation_under(&b, &NoLeafRelations, &defs),
        Relation::Fails,
        "the pair is not refuted"
    );
    let subject = unfold_for_oracle(&a, &defs, ORACLE_UNFOLDS);
    let other = unfold_for_oracle(&b, &defs, ORACLE_UNFOLDS);
    assert!(
        boundary_values(&[&subject, &other]).iter().any(|value| {
            member_full(&subject, value, &pool) && !member_full(&other, value, &pool)
        }),
        "no value of the universe refutes the pair"
    );
}

/// A literal is separated from its kind at a position of a record.
///
/// The pair: `{a?: list[int]}` against `{a?: list[Literal[1]]}`, both closed.
/// It is refuted by `{"a": [0]}`. Each record probes its field with its
/// list's values, and each list is built from its element's: an `int` builds
/// `1`, and so does the literal, so neither record holds a list of any other
/// integer unless the literal names the numbers beside it.
#[test]
fn a_literal_is_separated_from_its_kind_at_a_position_of_a_record() {
    let pool = const_pool();
    let defs = fixpoint_defs();
    let record = |element: Schema| Schema::KeyedMap {
        fields: vec![Field {
            name: "a".into(),
            schema: Schema::Seq {
                container: SeqKind::List,
                shape: SeqShape::homogeneous(element),
            },
            required: false,
        }]
        .into(),
        defaults: Vec::new().into(),
    };
    let a = record(Schema::Int);
    let b = record(Schema::Literal(ConstIx::new(1)));
    assert_eq!(
        a.subtype_relation_under(&b, &NoLeafRelations, &defs),
        Relation::Fails,
        "the pair is not refuted"
    );
    let subject = unfold_for_oracle(&a, &defs, ORACLE_UNFOLDS);
    let other = unfold_for_oracle(&b, &defs, ORACLE_UNFOLDS);
    assert!(
        boundary_values(&[&subject, &other]).iter().any(|value| {
            member_full(&subject, value, &pool) && !member_full(&other, value, &pool)
        }),
        "no value of the universe refutes the pair"
    );
}

/// A length bound on `bytes` is separated by a byte string one past it.
///
/// The pair: `bytes` against `bytes` of at most one. It is refuted by a
/// **two-byte string** and by nothing shorter, and a byte string is a value
/// only the bound puts in the universe: the kind edges carry the empty one and
/// one of a single byte, which are members of both sides. The bound has to
/// contribute a byte string at each of its neighboring lengths, as it does a
/// string and a container of each kind, because `bytes` is a kind a length is
/// read from.
#[test]
fn a_length_bound_on_bytes_is_separated_one_past_it() {
    let pool = const_pool();
    let defs = fixpoint_defs();
    let a = Schema::Bytes;
    let b = Schema::Refine {
        base: Arc::new(Schema::Bytes),
        constraints: vec![Constraint::MaxLen(1)].into(),
    };
    assert_eq!(
        a.subtype_relation_under(&b, &NoLeafRelations, &defs),
        Relation::Fails,
        "the pair is not refuted"
    );
    let subject = unfold_for_oracle(&a, &defs, ORACLE_UNFOLDS);
    let other = unfold_for_oracle(&b, &defs, ORACLE_UNFOLDS);
    assert!(
        boundary_values(&[&subject, &other]).iter().any(|value| {
            member_full(&subject, value, &pool) && !member_full(&other, value, &pool)
        }),
        "no value of the universe refutes the pair"
    );
}

/// A length bound over a union is met by a member of the union grown to it.
///
/// The pair: a list of two, a list of at least three floats under a union of one
/// and a reference, against `None`. It is refuted by `[[1.0, 1.0, 1.0], 1]`, and
/// the universe holds that value only where the three floats are read off the
/// union's member: the union itself names no element to grow.
#[test]
fn a_length_bound_over_a_union_is_met_by_a_member_of_the_union_grown_to_it() {
    let defs = fixpoint_defs();
    let bounded = Schema::Refine {
        base: Arc::new(union_of(vec![Schema::list(SeqShape::homogeneous(
            Schema::Float,
        ))])),
        constraints: vec![Constraint::MinLen(3)].into(),
    };
    let a = Schema::list(SeqShape::fixed([bounded, Schema::Ref(DefIx::new(1))]));
    let b = Schema::NoneType;
    assert_eq!(
        a.subtype_relation_under(&b, &NoLeafRelations, &defs),
        Relation::Fails,
        "the pair is not refuted"
    );
    let subject = unfold_for_oracle(&a, &defs, ORACLE_UNFOLDS);
    let other = unfold_for_oracle(&b, &defs, ORACLE_UNFOLDS);
    assert!(
        a_value_parts(&subject, &other),
        "no value of three floats and an integer is built"
    );
}

/// A length bound over a refinement is met by what the refinement refines,
/// grown to it.
///
/// The pair: a list of two, a frozenset of at least two floats under a bound
/// over a frozenset of floats, and a reference, against `None`. It is refuted by
/// `[frozenset({0.0, 1.0}), 1]`, and the universe holds that value only where
/// the floats are read off the frozenset under both refinements: the inner one
/// names no element to grow, and two integers are no floats.
#[test]
fn a_length_bound_over_a_refinement_is_met_by_what_it_refines_grown_to_it() {
    let defs = fixpoint_defs();
    let floats = Schema::Coll {
        container: CollKind::FrozenSet,
        element: Arc::new(Schema::Float),
    };
    let bounded = Schema::Refine {
        base: Arc::new(Schema::Refine {
            base: Arc::new(floats),
            constraints: vec![Constraint::MinLen(0)].into(),
        }),
        constraints: vec![Constraint::MinLen(2)].into(),
    };
    let a = Schema::list(SeqShape::fixed([bounded, Schema::Ref(DefIx::new(1))]));
    let b = Schema::NoneType;
    assert_eq!(
        a.subtype_relation_under(&b, &NoLeafRelations, &defs),
        Relation::Fails,
        "the pair is not refuted"
    );
    let subject = unfold_for_oracle(&a, &defs, ORACLE_UNFOLDS);
    let other = unfold_for_oracle(&b, &defs, ORACLE_UNFOLDS);
    assert!(
        a_value_parts(&subject, &other),
        "no value of a frozenset of two floats and an integer is built"
    );
}

/// A length bound over a meet is met by a member of the meet grown to it.
///
/// The pair: a list of two, a list of at least three floats under a bound over
/// a meet whose one member is a list of floats, and a reference, against
/// `None`. It is refuted by `[[1.0, 1.0, 1.0], 1]`, and the universe holds that
/// value only where the floats are read off the meet's member: the meet names
/// no element to grow, and three integers are no floats.
#[test]
fn a_length_bound_over_a_meet_is_met_by_a_member_of_the_meet_grown_to_it() {
    let defs = fixpoint_defs();
    let floats = Schema::list(SeqShape::homogeneous(Schema::Float));
    let bounded = Schema::Refine {
        base: Arc::new(Schema::Intersection(vec![floats].into())),
        constraints: vec![Constraint::MinLen(3)].into(),
    };
    let a = Schema::list(SeqShape::fixed([bounded, Schema::Ref(DefIx::new(1))]));
    let b = Schema::NoneType;
    assert_eq!(
        a.subtype_relation_under(&b, &NoLeafRelations, &defs),
        Relation::Fails,
        "the pair is not refuted"
    );
    let subject = unfold_for_oracle(&a, &defs, ORACLE_UNFOLDS);
    let other = unfold_for_oracle(&b, &defs, ORACLE_UNFOLDS);
    assert!(
        a_value_parts(&subject, &other),
        "no value of a list of three floats and an integer is built"
    );
}

/// A map with a catch-all is separated from a closed record by a key neither
/// declares.
///
/// The pair: `{str: set[Any]}` against the closed record `{"a"?: Any, "b"?:
/// Any}`. It is refuted by a mapping under a key the record does not declare,
/// `{"z": set()}`, and by nothing under `"a"` or `"b"`: the record's two
/// optional fields admit any value there. The catch-all's probes therefore go
/// under a name no drawn record declares as well as under the first the map
/// itself leaves free -- probing under the map's own first two free names
/// reaches exactly the two the record declares, and the universe holds no
/// witness.
#[test]
fn a_catch_all_is_separated_from_a_closed_record_by_a_key_neither_declares() {
    let pool = const_pool();
    let defs = fixpoint_defs();
    let a = Schema::keyed_map(
        Vec::new(),
        vec![MapClause {
            key: Schema::Str,
            value: Schema::set(Schema::ANYTHING),
        }],
    );
    let optional = |name: &str| Field {
        name: name.into(),
        schema: Schema::ANYTHING,
        required: false,
    };
    let b = Schema::keyed_map(vec![optional("a"), optional("b")], Vec::new());
    assert_eq!(
        a.subtype_relation_under(&b, &NoLeafRelations, &defs),
        Relation::Fails,
        "the pair is not refuted"
    );
    let subject = unfold_for_oracle(&a, &defs, ORACLE_UNFOLDS);
    let other = unfold_for_oracle(&b, &defs, ORACLE_UNFOLDS);
    assert!(
        boundary_values(&[&subject, &other]).iter().any(|value| {
            member_full(&subject, value, &pool) && !member_full(&other, value, &pool)
        }),
        "no value of the universe refutes the pair"
    );
}

/// Every value of `len` items, in each container a length is read from.
fn containers_of(len: usize, out: &mut Vec<Obj>) {
    let items = vec![Obj::Int(1); len];
    let entries = NAMES
        .iter()
        .take(len)
        .map(|name| (Key::Exact(name), Obj::Int(1)))
        .collect();
    out.push(Obj::Str(SIZED[len.min(SIZED.len() - 1)]));
    out.push(Obj::Bytes(len));
    out.push(Obj::List(items.clone()));
    out.push(Obj::Tuple(items.clone()));
    out.push(Obj::Set(items.clone()));
    out.push(Obj::FrozenSet(items));
    out.push(Obj::Map(entries));
}

/// The values beside a literal's constant: what separates the literal from
/// the rest of its kind.
///
/// A literal is a point of its kind, as a bound's operand is a point of an
/// order, and is separated from the kind by the values next to it. A position
/// is probed with each schema's own member, and a kind's member is one value:
/// `{a?: list[int]}` is refuted below `{a?: list[Literal[1]]}` by a list
/// holding any integer but `1`, and `1` is the integer both build. So a
/// literal contributes the numbers around its constant and another value of
/// its own kind, and the shapes around it are built from those as from any
/// value of it: the literal's record holds `{"a": [0]}`, which the subject
/// admits.
fn beside(constant: &Obj, out: &mut Vec<Obj>) {
    numbers_around(constant, out);
    match constant {
        Obj::Bool(value) => out.push(Obj::Bool(!value)),
        Obj::Str(text) => out.push(Obj::Str(if text.is_empty() { "a" } else { "" })),
        _ => {}
    }
}

/// The numbers on both sides of a constant, and the floats beside them.
fn numbers_around(constant: &Obj, out: &mut Vec<Obj>) {
    let Some(operand) = as_num(constant) else {
        return;
    };
    #[expect(
        clippy::cast_possible_truncation,
        reason = "every pool operand is a small integer or a bool"
    )]
    let whole = operand as i64;
    for step in -1..=1 {
        out.push(Obj::Int(whole.saturating_add(step)));
    }
    out.push(Obj::Float(operand));
    out.push(Obj::Float(operand + 0.5));
    out.push(Obj::Float(operand * 2.0));
}

/// The length a constraint asks a container for, where it asks for one.
fn length_wanted(constraint: &Constraint) -> Option<usize> {
    match constraint {
        Constraint::MinLen(len) | Constraint::MaxLen(len) => Some(*len),
        _ => None,
    }
}
/// The lengths a refinement's bounds ask for, through every refinement stacked
/// on it; none where the schema refines nothing.
fn lengths_wanted(schema: &Schema) -> Vec<usize> {
    match schema {
        Schema::Refine { base, constraints } => constraints
            .iter()
            .filter_map(length_wanted)
            .chain(lengths_wanted(base))
            .collect(),
        _ => Vec::new(),
    }
}

/// The schema under every refinement stacked on `schema`: what a length bound
/// over it grows. A bound over `frozenset[float]` under `MinLen(0)` grows a set
/// of floats, and read at the inner refinement the element is no schema at all.
fn unrefined(schema: &Schema) -> &Schema {
    match schema {
        Schema::Refine { base, .. } => unrefined(base),
        _ => schema,
    }
}

/// Containers of `len` members of the schema's element, in every shape a length
/// is read from.
///
/// A set holds its members once, so its `len` members are *distinct*: padding
/// one with a repeat would claim a value the interpreter reads as shorter. Where
/// the kinds supply fewer, a member the element takes copies of ([`Obj::Copy`])
/// fills the rest, and where it takes none there is no such set and none is built.
/// A union names no element of its own, and neither does a meet, so each of
/// their members is grown. A refinement grows the schema it refines
/// ([`unrefined`]), and its bounds are the callers': each keeps only the
/// members of the schema it asked about, so a value grown from one member of a
/// meet is kept where the others hold it too.
fn sized_like(schema: &Schema, len: usize, fuel: usize) -> Vec<Obj> {
    let schema = unrefined(schema);
    if let Schema::Union(members) | Schema::Intersection(members) = schema {
        return members
            .iter()
            .flat_map(|member| sized_like(member, len, fuel))
            .collect();
    }
    let element = match schema {
        Schema::Seq { shape, .. } => shape.elements().next().unwrap_or(&Schema::ANYTHING),
        Schema::Coll { element, .. } => element,
        _ => &Schema::ANYTHING,
    };
    let pool = const_pool();
    let mut distinct: Vec<Obj> = Vec::new();
    let mut seen: Vec<String> = Vec::new();
    // A series per scalar kind, because a set of three `bytes` needs three byte
    // strings and a fixed corpus carries two: the kinds with more values than a
    // bound names have to supply them on demand.
    let series = (0..len.min(SIZED.len())).flat_map(|index| {
        #[expect(
            clippy::cast_precision_loss,
            clippy::cast_possible_wrap,
            reason = "the index is a small count, exact in both carriers"
        )]
        let (whole, float) = (index as i64, index as f64);
        [
            Obj::Int(whole),
            Obj::Float(float),
            Obj::Str(SIZED[index]),
            Obj::Bytes(index),
        ]
    });
    for candidate in a_member(element, fuel.saturating_sub(1))
        .into_iter()
        .chain(series)
        .chain(kind_edges())
    {
        let key = format!("{candidate:?}");
        if !seen.contains(&key) && member_full(element, &candidate, &pool) {
            seen.push(key);
            distinct.push(candidate);
        }
        if distinct.len() == len {
            break;
        }
    }
    let Some(first) = distinct.first().cloned() else {
        return Vec::new(); // an element with no member builds no container
    };
    // A sequence repeats, so one member fills every position. A set does not, and
    // takes copies of a member, each unequal to the rest, as the emptiness decision
    // reads it.
    let has_copies = |item: &&Obj| {
        !matches!(item, Obj::None | Obj::Bool(_))
            && member_full(element, &Obj::Copy(0, Box::new((*item).clone())), &pool)
    };
    if let Some(copied) = distinct.iter().find(has_copies).cloned() {
        let copies = distinct.len()..len;
        distinct.extend(copies.map(|number| Obj::Copy(number, Box::new(copied.clone()))));
    }
    let repeated = vec![first.clone(); len];
    let mut built = vec![
        Obj::Str(SIZED[len.min(SIZED.len() - 1)]),
        Obj::Bytes(len),
        Obj::List(repeated.clone()),
        Obj::Tuple(repeated),
        Obj::Map(
            NAMES
                .iter()
                .take(len)
                .map(|name| (Key::Exact(name), first.clone()))
                .collect(),
        ),
    ];
    // A record's mapping of `len` keys holds what the record reads each key
    // with, as its member does: a mapping of `len` integers is no value of a
    // record whose clause takes `None`, so the width a bound names would have
    // no member and a refutation standing on one no witness.
    if let Schema::KeyedMap { fields, defaults } = schema {
        built.extend(record_of_width(fields, defaults, len, fuel));
    }
    if distinct.len() == len {
        built.push(Obj::Set(distinct.clone()));
        built.push(Obj::FrozenSet(distinct));
    }
    built
}

/// A mapping of `len` keys a record reads, each holding a member of the schema
/// the record reads it with ([`schema_at`]): its required fields first, then
/// the names in order. `None` where fewer than `len` names have one.
fn record_of_width(fields: &Fields, defaults: &Clauses, len: usize, fuel: usize) -> Option<Obj> {
    let required = fields
        .iter()
        .filter(|field| field.required)
        .filter_map(|field| static_name(&field.name));
    let mut entries: Vec<(Key, Obj)> = Vec::with_capacity(len);
    for name in required.chain(NAMES) {
        if entries.len() == len {
            break;
        }
        if entries.iter().any(|(key, _)| key.name() == name) {
            continue;
        }
        if let Some(value) = schema_at(fields, defaults, name)
            .and_then(|read| a_member(&read, fuel.saturating_sub(1)))
        {
            entries.push((Key::Exact(name), value));
        }
    }
    (entries.len() == len).then_some(Obj::Map(entries))
}

/// How deep a constructed member is built before the attempt is given up.
const MEMBER_FUEL: usize = 4;

/// The record a meet of records holds where its members' fields meet: each
/// name's field is the meet of what every member reads that name with, its
/// field or the clause holding the name where it declares none ([`schema_at`]),
/// and required where any member requires it. `None` where a member is no
/// record.
///
/// What it holds is one record a meet's own members do not offer, since a
/// member's record carries only that member's fields and their own values. It
/// is a candidate, read by the oracle like the rest, so a record that is not a
/// member of the meet after all -- a closed member refusing another's field --
/// is dropped there.
fn fields_met(members: &[Schema]) -> Option<Schema> {
    let mut met: Vec<Field> = Vec::new();
    for member in members {
        let Schema::KeyedMap { fields, .. } = member else {
            return None;
        };
        for field in fields.iter() {
            match met.iter_mut().find(|held| held.name == field.name) {
                Some(held) => {
                    held.schema = Schema::Intersection(
                        vec![held.schema.clone(), field.schema.clone()].into(),
                    );
                    held.required |= field.required;
                }
                None => met.push(field.clone()),
            }
        }
    }
    for held in &mut met {
        let Some(name) = static_name(&held.name) else {
            continue;
        };
        for member in members {
            let Schema::KeyedMap { fields, defaults } = member else {
                continue;
            };
            if fields.iter().all(|field| field.name != held.name)
                && let Some(read) = schema_at(fields, defaults, name)
            {
                held.schema = Schema::Intersection(vec![held.schema.clone(), read].into());
            }
        }
    }
    Some(Schema::KeyedMap {
        fields: met.into(),
        defaults: Vec::new().into(),
    })
}

/// The sequence a meet of sequences holds where its members' positions meet:
/// each position is the meet of what every member reads there, its prefix or its
/// tail, out to the widest prefix. `None` where a member is no sequence or the
/// members are of two containers.
///
/// What it holds is one sequence a meet's own members do not offer, as
/// [`fields_met`] does of a record: `tuple[bool, Any]` and `tuple[bool, ...]` each
/// hold a tuple the other refuses, and their meet holds `(True, True)`. It is a
/// candidate, so a sequence a member refuses for its length is dropped by the
/// oracle.
fn positions_met(members: &[Schema]) -> Option<Schema> {
    let shapes = members
        .iter()
        .map(|member| match member {
            Schema::Seq { container, shape } => Some((*container, shape)),
            _ => None,
        })
        .collect::<Option<Vec<_>>>()?;
    let (container, _) = *shapes.first()?;
    if shapes.iter().any(|(held, _)| *held != container) {
        return None;
    }
    let width = shapes.iter().map(|(_, shape)| shape.prefix.len()).max()?;
    let prefix: Vec<Schema> = (0..width)
        .map(|at| {
            let read: Vec<Schema> = shapes
                .iter()
                .filter_map(|(_, shape)| shape.prefix.get(at).or(shape.tail.as_deref()))
                .cloned()
                .collect();
            Schema::Intersection(read.into())
        })
        .collect();
    Some(Schema::Seq {
        container,
        shape: SeqShape {
            prefix: prefix.into(),
            tail: None,
        },
    })
}

/// A record holding what it may hold as well, for a meet the empty record is refused
/// by: its optional fields, `{"b": 1}` of `~{} & {"b?": Any}`, and an entry under a
/// clause, `{"b": None}` of `~{} & dict[str, None]`. The oracle reads what this builds.
fn a_record_of_every_field(schema: &Schema, fuel: usize) -> Option<Obj> {
    let Schema::KeyedMap { fields, defaults } = schema else {
        return None;
    };
    let mut entries = fields
        .iter()
        .map(|field| {
            Some((
                Key::Exact(static_name(&field.name)?),
                a_member(&field.schema, fuel)?,
            ))
        })
        .collect::<Option<Vec<(Key, Obj)>>>()?;
    if entries.is_empty() {
        entries.push((Key::Exact("b"), a_member(&defaults.first()?.value, fuel)?));
    }
    Some(Obj::Map(entries))
}

/// A value of the schema, built from the schema's own denotation.
///
/// The universe's other half. The kind edges and the derived boundaries are
/// values a *reader* would think of; a refutation, though, asserts that a value
/// of the subject lies outside the other schema, and the subject may be a shape
/// no fixed corpus spells -- a list of a set of a record. So each subterm is
/// asked for one member of itself, and what it answers joins the universe.
///
/// `None` is honest rather than convenient: an empty schema has no member, and
/// a leaf the oracle does not model (a class, a reference, an attribute record)
/// is one this cannot build. A law reads the answer as "no witness here", never
/// as "no witness exists".
fn a_member(schema: &Schema, fuel: usize) -> Option<Obj> {
    if fuel == 0 {
        return None;
    }
    let pool = const_pool();
    match schema {
        // The top is answered by any value at all, and an integer is the
        // shortest one to read in a failure message.
        Schema::Anything(_) | Schema::Int => Some(Obj::Int(1)),
        Schema::NoneType => Some(Obj::None),
        Schema::Bool => Some(Obj::Bool(true)),
        Schema::Float => Some(Obj::Float(1.0)),
        Schema::Str => Some(Obj::Str("a")),
        Schema::Bytes => Some(Obj::Bytes(1)),
        Schema::Literal(index) => Some(pool[index.get()].clone()),
        Schema::Seq { container, shape } => {
            let mut items = shape
                .prefix
                .iter()
                .map(|element| a_member(element, fuel - 1))
                .collect::<Option<Vec<Obj>>>()?;
            if let Some(tail) = shape.tail.as_deref() {
                // One element past the prefix where the tail admits one, so a
                // length bound over the shape has a value on the long side.
                items.extend(a_member(tail, fuel - 1));
            }
            Some(match container {
                SeqKind::List => Obj::List(items),
                SeqKind::Tuple => Obj::Tuple(items),
            })
        }
        Schema::Coll {
            container, element, ..
        } => {
            let items = a_member(element, fuel - 1).map_or_else(Vec::new, |item| vec![item]);
            Some(match container {
                CollKind::Set => Obj::Set(items),
                CollKind::FrozenSet => Obj::FrozenSet(items),
            })
        }
        Schema::KeyedMap { fields, .. } => Some(Obj::Map(
            fields
                .iter()
                .filter(|field| field.required)
                .map(|field| {
                    Some((
                        Key::Exact(static_name(&field.name)?),
                        a_member(&field.schema, fuel - 1)?,
                    ))
                })
                .collect::<Option<Vec<(Key, Obj)>>>()?,
        )),
        Schema::Union(members) => members.iter().find_map(|member| a_member(member, fuel - 1)),
        // A meet and a complement are asked of the candidates rather than
        // constructed: the oracle decides membership, so a value that answers
        // is a member and one that does not is dropped. A meet of records has
        // one candidate more, a record whose fields meet those of every member
        // by name: `{"b?": None}` and `{"b": Any}` each hold a record the
        // other refuses, and their meet holds `{"b": None}` alone. A meet of
        // sequences has one too, read last so a meet that held a member keeps it.
        // Last of all, the meet grown to each length its refined members ask
        // for: `bytes & MinLen(2)` holds `b"ab"`, and its members offer `b"a"`
        // and a two-character `str`, each refused by the other.
        Schema::Intersection(members) => members
            .iter()
            .filter_map(|member| a_member(member, fuel - 1))
            .chain(fields_met(members).and_then(|record| a_member(&record, fuel - 1)))
            .chain(
                members
                    .iter()
                    .filter_map(|member| a_record_of_every_field(member, fuel - 1)),
            )
            .chain(kind_edges())
            .chain(positions_met(members).and_then(|sequence| a_member(&sequence, fuel - 1)))
            .chain(
                members
                    .iter()
                    .flat_map(lengths_wanted)
                    .flat_map(|length| sized_like(schema, length, fuel - 1)),
            )
            .find(|value| member_full(schema, value, &pool)),
        // A refinement is asked of candidates rather than constructed: the
        // base's own member, that member grown to each length a constraint
        // names, and the kind edges. A length bound is the constraint a fixed
        // corpus cannot answer -- a set of two is no kind's edge -- so it is
        // the one the candidates are built for.
        Schema::Refine { base, constraints } => {
            let mut candidates: Vec<Obj> = a_member(base, fuel - 1).into_iter().collect();
            for length in constraints.iter().filter_map(length_wanted) {
                candidates.extend(sized_like(base, length, fuel));
            }
            candidates.extend(kind_edges());
            candidates
                .into_iter()
                .find(|value| member_full(schema, value, &pool))
        }
        // A complement of a complement has the members of the set inside it,
        // read last for the reason a meet's sequence is.
        Schema::Complement(inner) => kind_edges()
            .into_iter()
            .chain(match &**inner {
                Schema::Complement(kept) => a_member(kept, fuel - 1),
                _ => None,
            })
            .find(|value| member_full(schema, value, &pool)),
        // The empty set has no member, and a leaf this does not model is one
        // no member can be built for. A law reads either as "no witness here".
        Schema::Nothing
        | Schema::Ref(_)
        | Schema::SelfRef(_)
        | Schema::Instance(_)
        | Schema::AttrRecord { .. } => None,
    }
}

/// How many pairs of subterms one walk of [`parted`] reads.
const PARTED_PAIRS: usize = 256;

/// Values of `subject` outside `other`, built by walking the two together.
///
/// A refutation parts two schemas wherever they differ, and they can differ
/// positions deep: `list[frozenset[tuple[str, bytes]], R]` below
/// `list[frozenset[tuple["a", bytes]], R]` is parted by a word other than `"a"`
/// three levels down, which a universe built a node at a time and capped at each
/// one does not reach. Here no place is spent on what the other schema agrees
/// with: a shape the two share is descended a position at a time, and what comes
/// back is set in a member of the subject. Each value is read by the oracle, so
/// one built wrongly is dropped rather than counted.
fn parted(subject: &Schema, other: &Schema, left: &mut usize) -> Vec<Obj> {
    if *left == 0 {
        return Vec::new();
    }
    *left -= 1;
    let (subject, other) = (
        kept_by_two_complements(subject),
        kept_by_two_complements(other),
    );
    let mut found = Vec::new();
    match (subject, other) {
        (Schema::Union(members), _) => {
            for member in members.iter() {
                found.extend(parted(member, other, left));
            }
        }
        (Schema::Intersection(members), _) => {
            for member in members.iter() {
                found.extend(parted(member, other, left));
            }
            if let Some(met) = positions_met(members).or_else(|| fields_met(members)) {
                found.extend(parted(&met, other, left));
            }
        }
        (Schema::Refine { base, constraints }, _) => {
            for value in parted(base, other, left) {
                for len in constraints.iter().filter_map(length_wanted) {
                    found.extend(filled(&value, base, len));
                }
                found.push(value);
            }
        }
        (_, Schema::Union(members) | Schema::Intersection(members)) => {
            for member in members.iter() {
                found.extend(parted(subject, member, left));
            }
        }
        (_, Schema::Complement(inner)) => {
            let both = vec![subject.clone(), (**inner).clone()];
            found.extend(a_member(&Schema::Intersection(both.into()), MEMBER_FUEL));
        }
        (
            Schema::Seq { container, shape },
            Schema::Seq {
                container: beside,
                shape: theirs,
            },
        ) if container == beside => found = parted_positions(*container, shape, theirs, left),
        (
            Schema::Coll { container, element },
            Schema::Coll {
                container: beside,
                element: theirs,
            },
        ) if container == beside => {
            for value in parted(element, theirs, left) {
                found.push(gather(*container, vec![value]));
            }
        }
        (
            Schema::KeyedMap { fields, defaults },
            Schema::KeyedMap {
                fields: their_fields,
                defaults: their_defaults,
            },
        ) => {
            found = parted_fields(
                subject,
                (fields, defaults),
                (their_fields, their_defaults),
                left,
            );
        }
        _ => {}
    }
    let pool = const_pool();
    let parts =
        |value: &Obj| member_full(subject, value, &pool) && !member_full(other, value, &pool);
    found.retain(parts);
    if found.is_empty() {
        // Past what the two share: a member of the subject, and the values each puts
        // a boundary at.
        let mut seen = kind_edges();
        found = edges_of(subject, &mut seen);
        found.extend(edges_of(other, &mut seen));
        found.extend(seen);
        found.extend(a_member(subject, MEMBER_FUEL));
        found.retain(parts);
    }
    deduplicated(found, CAP_PER_NODE)
}

/// `value`, a container, with members of `base` beside its own up to `len` of them: a value
/// that parts two bases may be shorter than a bound on one asks, as `{b""}` parts `set[Any]`
/// from `set[~bytes]` and is no set of two.
///
/// A set holds one of two members Python's `==` makes one, so a number is not set beside a
/// number equal to it.
fn filled(value: &Obj, base: &Schema, len: usize) -> Vec<Obj> {
    let number = |item: &Obj| match item {
        Obj::Bool(one) => Some(f64::from(u8::from(*one))),
        #[expect(clippy::cast_precision_loss, reason = "the corpus' integers are small")]
        Obj::Int(whole) => Some(*whole as f64),
        Obj::Float(float) => Some(*float),
        _ => None,
    };
    let one_member = |a: &Obj, b: &Obj| match (number(a), number(b)) {
        (Some(a), Some(b)) => a.total_cmp(&b).is_eq(),
        _ => a == b,
    };
    let in_order = |mine: &[Obj], like: Vec<Obj>| {
        let more = like.into_iter().skip(mine.len());
        mine.iter().cloned().chain(more).collect::<Vec<_>>()
    };
    let apart = |mine: &[Obj], like: Vec<Obj>| {
        let mut held = mine.to_vec();
        for item in like {
            if held.len() < len && !held.iter().any(|one| one_member(one, &item)) {
                held.push(item);
            }
        }
        held
    };
    sized_like(base, len, MEMBER_FUEL)
        .into_iter()
        .filter_map(|like| match (value, like) {
            (Obj::List(mine), Obj::List(like)) => Some(Obj::List(in_order(mine, like))),
            (Obj::Tuple(mine), Obj::Tuple(like)) => Some(Obj::Tuple(in_order(mine, like))),
            (Obj::Set(mine), Obj::Set(like)) => Some(Obj::Set(apart(mine, like))),
            (Obj::FrozenSet(mine), Obj::FrozenSet(like)) => Some(Obj::FrozenSet(apart(mine, like))),
            (Obj::Map(mine), Obj::Map(like)) => {
                let mut entries = mine.clone();
                for (key, item) in like {
                    if entries.len() < len && !entries.iter().any(|(held, _)| *held == key) {
                        entries.push((key, item));
                    }
                }
                Some(Obj::Map(entries))
            }
            _ => None,
        })
        .collect()
}

/// The set inside a complement of a complement, and any other schema as it stands.
fn kept_by_two_complements(schema: &Schema) -> &Schema {
    match schema {
        Schema::Complement(inner) => match &**inner {
            Schema::Complement(kept) => kept_by_two_complements(kept),
            _ => schema,
        },
        _ => schema,
    }
}

/// A member of the shape with one position parted from what the other shape reads
/// there: each position of its prefix, and one past it where it has a tail.
fn parted_positions(
    container: SeqKind,
    shape: &SeqShape,
    theirs: &SeqShape,
    left: &mut usize,
) -> Vec<Obj> {
    let base: Option<Vec<Obj>> = shape
        .prefix
        .iter()
        .map(|element| a_member(element, MEMBER_FUEL))
        .collect();
    let Some(base) = base else {
        return Vec::new();
    };
    let read_at = |at: usize| theirs.prefix.get(at).or(theirs.tail.as_deref());
    let mut found = Vec::new();
    for (at, element) in shape.prefix.iter().enumerate() {
        let Some(read) = read_at(at) else { continue };
        for value in parted(element, read, left) {
            let mut items = base.clone();
            items[at] = value;
            found.push(hold(container, items));
        }
    }
    if let (Some(tail), Some(read)) = (shape.tail.as_deref(), read_at(base.len())) {
        for value in parted(tail, read, left) {
            let mut items = base.clone();
            items.push(value);
            found.push(hold(container, items));
        }
    }
    found
}

/// A member of the record with one name's value parted from what the other record
/// reads that name with, or holding a name it reads nothing with. A name is read
/// by a field or by a clause, so two records can differ at a key neither declares:
/// `{"b": list, str: Any}` and `{"b?": Any, str: ~float}` part at a float under
/// another key.
///
/// Ahead of those, the member holding every name the record reads at once, each
/// at the first value built for it or at a member of its own. A union of records
/// is parted only by a value carrying each member's difference together, and one
/// differing at a single name lies inside another member: `{"a?": Any, "b?":
/// bool}` is outside `{"a?": Any} | {str: bool}` at `{"a": 1, "b": True}`, whose
/// `"b"` the first member reads nothing with and whose `1` the second refuses.
fn parted_fields(
    subject: &Schema,
    (fields, defaults): (&Fields, &Clauses),
    (their_fields, their_defaults): (&Fields, &Clauses),
    left: &mut usize,
) -> Vec<Obj> {
    let Some(Obj::Map(base)) = a_member(subject, MEMBER_FUEL) else {
        return Vec::new();
    };
    let mut found = Vec::new();
    let mut every = base.clone();
    let mut set_any = false;
    for name in NAMES {
        let Some(mine) = schema_at(fields, defaults, name) else {
            continue;
        };
        let values = match schema_at(their_fields, their_defaults, name) {
            Some(read) => parted(&mine, &read, left),
            None => a_member(&mine, MEMBER_FUEL).into_iter().collect(),
        };
        if let Some(value) = values
            .first()
            .cloned()
            .or_else(|| a_member(&mine, MEMBER_FUEL))
        {
            every.retain(|(key, _)| key.name() != name);
            every.push((Key::Exact(name), value));
            set_any = true;
        }
        for value in values {
            let mut entries = base.clone();
            entries.retain(|(key, _)| key.name() != name);
            entries.push((Key::Exact(name), value));
            found.push(Obj::Map(entries));
        }
    }
    if set_any {
        found.insert(0, Obj::Map(every));
    }
    found
}

/// Whether a value parts the two: one of the universe, or one [`parted`] builds
/// where the universe holds none.
fn a_value_parts(subject: &Schema, other: &Schema) -> bool {
    let pool = const_pool();
    boundary_values(&[subject, other])
        .iter()
        .any(|value| member_full(subject, value, &pool) && !member_full(other, value, &pool))
        || !parted(subject, other, &mut PARTED_PAIRS.clone()).is_empty()
}

/// The values every container arm is probed with, whatever its element says.
///
/// One per kind at each small width, so a container of a schema and a container
/// of its complement are told apart by an element that belongs to one of them.
///
/// A kind missing here leaves a position excluding it unseparated -- a
/// position excluding tuples is separated only by a tuple -- and a refutation
/// about such a position reads as "no value refutes it" while the value
/// exists. The widths matter one step in, because an empty tuple is outside
/// `tuple[Any, Any]` as surely as an integer is.
fn probes() -> Vec<Obj> {
    // Round-robin over the two groups, for the reason [`interleaved`] gives: a
    // cap read over a concatenation spends itself on whichever came first.
    //
    // Sized containers ahead of the scalars would rest on the argument that a
    // scalar is separated by a value `kind_edges` already holds and a
    // two-element tuple is not. That holds of a position at the top and fails
    // of one inside a shape: `kind_edges` carrying `None` does not put
    // `(None,)` in the universe, and a variadic tuple over the top is
    // separated from one over the complement of `None` by exactly that value.
    // Both groups are wanted at every depth, so the cap cuts them equally.
    let mut sized = Vec::new();
    for width in 0..=2 {
        let items = vec![Obj::Int(1); width];
        sized.push(Obj::Tuple(items.clone()));
        sized.push(Obj::List(items.clone()));
        sized.push(Obj::Set(items.clone()));
        sized.push(Obj::FrozenSet(items));
    }
    let scalars = vec![
        Obj::None,
        Obj::Bool(true),
        Obj::Int(1),
        Obj::Float(1.0),
        Obj::Str("a"),
        Obj::Bytes(0),
        Obj::Bytes(1),
        Obj::Map(vec![]),
    ];
    interleaved(&[sized, scalars])
}

/// How many values one node contributes, so a nested shape stays bounded.
const CAP_PER_NODE: usize = 64;
/// How many values the whole universe holds.
const CAP_UNIVERSE: usize = 768;

fn hold(container: SeqKind, items: Vec<Obj>) -> Obj {
    match container {
        SeqKind::List => Obj::List(items),
        SeqKind::Tuple => Obj::Tuple(items),
    }
}

fn gather(container: CollKind, items: Vec<Obj>) -> Obj {
    match container {
        CollKind::Set => Obj::Set(items),
        CollKind::FrozenSet => Obj::FrozenSet(items),
    }
}

/// The values one schema puts a boundary at: its own, and its subterms' lifted
/// into it.
///
/// Composed bottom-up, which is the half a flat corpus cannot have. A list of
/// anything and a list of everything-but-`None` are separated by `[None]` and
/// by nothing else, so a container arm builds itself around each value its
/// element schemas contributed -- and around a fixed probe per kind, so the
/// separation survives an element the oracle builds no member of. Every node is
/// capped: a shape three deep would otherwise multiply its levels together.
fn edges_of(schema: &Schema, out: &mut Vec<Obj>) -> Vec<Obj> {
    let mut mine: Vec<Obj> = a_member(schema, MEMBER_FUEL).into_iter().collect();
    match schema {
        Schema::Literal(index) => {
            let constant = &const_pool()[index.get()];
            mine.push(constant.clone());
            beside(constant, &mut mine);
        }
        Schema::Refine { base, constraints } => {
            // The bound's values first, then the base's. A bound is what the
            // refinement adds to its base, and the base's edges, read first, fill
            // the node's cap before a neighbor past the bound is built: a map of
            // three entries under `MaxLen(2)` was cut that way, and a list of
            // three floats under `MinLen(2)` at a position of a fixed shape.
            for constraint in constraints.iter() {
                match constraint {
                    Constraint::Ge(index)
                    | Constraint::Gt(index)
                    | Constraint::Le(index)
                    | Constraint::Lt(index)
                    | Constraint::MultipleOf(index) => {
                        numbers_around(&const_pool()[index.get()], &mut mine);
                    }
                    Constraint::MinLen(len) | Constraint::MaxLen(len) => {
                        mine.extend(sequences_around(base, *len));
                        for width in len.saturating_sub(EDGE_SPAN)..=(len + EDGE_SPAN) {
                            containers_of(width, &mut mine);
                        }
                    }
                    Constraint::Predicate(_) | Constraint::Regex(_) => {}
                }
            }
            mine.extend(edges_of(base, out));
        }
        Schema::Seq { container, shape } => {
            mine.extend(sequence_edges(*container, shape, out));
        }
        Schema::Coll {
            container, element, ..
        } => {
            let elements = candidates(element, out);
            mine.push(gather(*container, vec![]));
            mine.extend(
                elements
                    .into_iter()
                    .map(|item| gather(*container, vec![item])),
            );
        }
        Schema::KeyedMap { fields, defaults } => {
            mine.extend(record_edges(fields, defaults, out));
        }
        Schema::Union(members) | Schema::Intersection(members) => {
            // Round-robin rather than concatenated, for the reason
            // `boundary_values` reads its own sources that way: a cap taken off
            // a concatenation is spent on whichever branch came first. A union
            // of a sequence beside a record would contribute sixty-four lists
            // and no map, and the map is the only value that tells the union
            // from a fixpoint over lists -- so the refutation would have no
            // witness and the branch that holds one would not be asked.
            let branches: Vec<Vec<Obj>> =
                members.iter().map(|member| edges_of(member, out)).collect();
            mine.extend(interleaved(&branches));
        }
        // A complement is separated from its inner set by the inner set's own
        // values: one of them is in exactly one of the two.
        Schema::Complement(inner) => mine.extend(edges_of(inner, out)),
        _ => {}
    }
    mine.truncate(CAP_PER_NODE);
    out.extend(mine.iter().cloned());
    mine
}

/// Round-robin over the groups, so a cap cuts each of them equally.
///
/// A record's second field and a sequence's second position are where a pair is
/// separated as often as the first, and a cap read over a concatenation spends
/// itself on whichever came first.
fn interleaved(groups: &[Vec<Obj>]) -> Vec<Obj> {
    let longest = groups.iter().map(Vec::len).max().unwrap_or(0);
    (0..longest)
        .flat_map(|index| {
            groups
                .iter()
                .filter_map(move |group| group.get(index).cloned())
        })
        .collect()
}

/// The values a position is probed with: the schema's own, then one per kind.
///
/// The schema's own come first because they are what separates it from the
/// schema beside it -- a set where the other admits `None` -- and a cap that cut
/// them in favor of the fixed probes would leave the pair undecided by the
/// universe. The probes follow for the schema whose own values are thin: the top
/// builds one member and is separated from a complement by any of the others.
fn candidates(schema: &Schema, out: &mut Vec<Obj>) -> Vec<Obj> {
    let before = out.len();
    // A quarter of a node's budget, so the two sources that follow are inside
    // every cap a caller of this applies: a position probed with the schema's
    // own values alone is one no `bool` reaches where the schema is an `int`.
    let mine = deduplicated(edges_of(schema, out), CAP_PER_NODE / 4);
    // What the rest of the comparison contributed, most recent first.
    //
    // This is the half a fixed probe list cannot supply. A position is
    // separated from the *other* schema's position by a value of the shape
    // that one names, and no list written here holds it: `tuple[Any, Float]`
    // is refuted by a two-element tuple whose second item is a float, and the
    // next pair asks for a different shape again. The values are already built
    // -- the other schema contributed them when its own edges were read -- so
    // a position is let see them rather than the list guessing wider.
    let wanted = CAP_PER_NODE / 4;
    // Strided rather than taken from either end: the pool is ordered by the
    // node that contributed, so its tail is one schema's outermost values and
    // its head is the fixed kind edges. What separates a position sits in the
    // middle, where another schema's *inner* nodes put theirs.
    let step = (before / wanted).max(1);
    let inherited: Vec<Obj> = out[..before]
        .iter()
        .rev()
        .step_by(step)
        .take(wanted)
        .cloned()
        .collect();
    // Round-robin rather than concatenated, for the reason `interleaved` gives:
    // a cap read over a concatenation spends itself on whichever came first,
    // and the three sources separate a pair about equally often. Deduplicated
    // because the three overlap -- the pool the inherited values are strided
    // from already holds this node's own -- and a caller caps what comes back.
    deduplicated(interleaved(&[mine, probes(), inherited]), usize::MAX)
}

/// The sequences one shape puts a boundary at: its own member with each
/// position probed in turn, and a container at each side of its width.
///
/// Probing a position inside the shape's own member is what a flat corpus
/// cannot do. `[Any, X]` against `[Any, int]` is separated only by a two-element
/// list whose *second* element is an `X` outside `int`, and a corpus of
/// single-element containers holds no such value whatever it holds at depth one.
/// Sequences of `base`'s own items at `len` and at its two neighbors.
///
/// `containers_of` puts an integer at every position, which is a value of a
/// refinement only where its base admits one. `list[float]` under `MinLen(2)`
/// is separated from `list[Any, Any]` by three floats, and a universe whose
/// lists of three hold integers holds no member of the refinement that long:
/// at a position of a fixed shape, where the cap leaves a node a quarter of its
/// values, the refutation then has no witness. So a tailed sequence is filled
/// past its prefix with a member of its tail, ahead of the base's own edges,
/// since the bound is what the refinement adds to them. A base that refines a
/// sequence in turn is read as the sequence ([`unrefined`]).
fn sequences_around(base: &Schema, len: usize) -> Vec<Obj> {
    let Schema::Seq { container, shape } = unrefined(base) else {
        return Vec::new();
    };
    let prefix: Option<Vec<Obj>> = shape
        .prefix
        .iter()
        .map(|element| a_member(element, MEMBER_FUEL))
        .collect();
    let tail = shape
        .tail
        .as_deref()
        .and_then(|tail| a_member(tail, MEMBER_FUEL));
    let (Some(prefix), Some(tail)) = (prefix, tail) else {
        return Vec::new();
    };
    (len.saturating_sub(EDGE_SPAN)..=len + EDGE_SPAN)
        .filter(|width| *width >= prefix.len())
        .map(|width| {
            let mut items = prefix.clone();
            items.resize(width, tail.clone());
            hold(*container, items)
        })
        .collect()
}

fn sequence_edges(container: SeqKind, shape: &SeqShape, out: &mut Vec<Obj>) -> Vec<Obj> {
    let mut mine = Vec::new();
    let base: Option<Vec<Obj>> = shape
        .prefix
        .iter()
        .map(|element| a_member(element, MEMBER_FUEL))
        .collect();
    let mut elements: Vec<Obj> = shape
        .elements()
        .flat_map(|element| candidates(element, out))
        .collect();
    elements.truncate(CAP_PER_NODE);
    let mut groups: Vec<Vec<Obj>> = Vec::new();
    for (position, element) in shape.prefix.iter().enumerate() {
        let Some(base) = base.clone() else {
            break; // a position with no member of its own builds no sequence
        };
        groups.push(
            candidates(element, out)
                .into_iter()
                .map(|value| {
                    let mut items = base.clone();
                    items[position] = value;
                    hold(container, items)
                })
                .collect(),
        );
    }
    mine.extend(interleaved(&groups));
    if let (Some(base), Some(tail)) = (base.clone(), shape.tail.as_deref()) {
        // The prefix, and one and two elements past it. That is where a tail
        // and a fixed width are told apart, and where a length bound over the
        // shape is decided.
        //
        // Two, not one. A tailed shape is separated from a *fixed* one of
        // width n by a value of width n whose elements are the tail's, and one
        // element past the prefix reaches n = 1 only: `list[float, ...]`
        // against the complement of `list[Any, Any]` is refuted by a
        // two-element list of floats, and the universe held every one-element
        // list and no two-element one.
        mine.push(hold(container, base.clone()));
        for value in candidates(tail, out) {
            let mut items = base.clone();
            items.push(value.clone());
            mine.push(hold(container, items.clone()));
            items.push(value);
            mine.push(hold(container, items));
        }
    }
    mine.extend(
        elements
            .into_iter()
            .map(|element| hold(container, vec![element])),
    );
    let width = shape.prefix.len();
    for len in width.saturating_sub(EDGE_SPAN)..=(width + EDGE_SPAN) {
        containers_of(len, &mut mine);
    }
    mine
}

/// The mappings one record puts a boundary at: the three widths its own clauses
/// separate, and each field and default clause probed under a key it governs.
fn record_edges(fields: &Fields, defaults: &Clauses, out: &mut Vec<Obj>) -> Vec<Obj> {
    let base = required_entries(fields);
    let with = |key: Key, value: Obj| probed(&base, key, value);
    let mut mine = Vec::new();
    let mut groups: Vec<Vec<Obj>> = Vec::new();
    // Each field is probed under its name spelled both ways. The field reads
    // either, and a literal clause of another map reads the exact `str` alone,
    // so a refutation of this record against a map keyed by literals stands on
    // a `str` subclass's instance equal to the name.
    for field in fields.iter() {
        let Some(name) = static_name(&field.name) else {
            continue;
        };
        let values = candidates(&field.schema, out);
        for key in [Key::Exact(name), Key::Subclass(name)] {
            groups.push(
                values
                    .iter()
                    .cloned()
                    .map(|value| with(key, value))
                    .collect(),
            );
        }
    }
    let undeclared = undeclared_names(fields);
    for clause in defaults.iter() {
        // Built once and laid under each name: the values are the clause's,
        // and the names are only where they are read.
        let values = candidates(&clause.value, out);
        for key in &undeclared {
            groups.push(
                values
                    .iter()
                    .cloned()
                    .map(|value| with(Key::Exact(key), value))
                    .collect(),
            );
        }
    }
    mine.extend(interleaved(&groups));
    // The three widths a record's own clauses separate: exactly the declared
    // names, one short of them, and one past them.
    let declared: Vec<(Key, Obj)> = fields
        .iter()
        .filter_map(|field| Some((Key::Exact(static_name(&field.name)?), Obj::Int(1))))
        .collect();
    let mut short = declared.clone();
    short.pop();
    let mut wide = declared.clone();
    wide.push((Key::Exact("z"), Obj::Int(1)));
    mine.push(Obj::Map(declared));
    mine.push(Obj::Map(short));
    mine.push(Obj::Map(wide));
    mine
}

/// The record's required fields, each with a member: every probe sits in a
/// mapping that carries them, because a mapping missing one is refused before
/// the probed entry is read.
fn required_entries(fields: &Fields) -> Vec<(Key, Obj)> {
    fields
        .iter()
        .filter(|field| field.required)
        .filter_map(|field| {
            Some((
                Key::Exact(static_name(&field.name)?),
                a_member(&field.schema, MEMBER_FUEL)?,
            ))
        })
        .collect()
}

/// The mapping `base` with `value` under `key`, in place of the entry `base`
/// holds under that name.
fn probed(base: &[(Key, Obj)], key: Key, value: Obj) -> Obj {
    let mut entries: Vec<(Key, Obj)> = base
        .iter()
        .filter(|(held, _)| held.name() != key.name())
        .cloned()
        .collect();
    entries.push((key, value));
    Obj::Map(entries)
}

/// The names a record's default clauses are probed under.
///
/// A default clause governs the keys no field declares, so its probes go under
/// names this record does not declare: under a declared one the field decides
/// and the clause is never read. Three names, for two different separations.
/// The first two this record leaves free are the names another drawn record is
/// likeliest to declare, which is where a clause is told from a field over the
/// same key. The last is one no drawn record declares, because the key that
/// separates a catch-all from a closed record is one *neither* declares: a
/// record of no fields probing under its own first two free names reaches
/// exactly the two the other record declares, and every value it builds is
/// admitted by both.
fn undeclared_names(fields: &Fields) -> Vec<&'static str> {
    NAMES
        .into_iter()
        .filter(|name| !fields.iter().any(|field| &*field.name == *name))
        .take(2)
        .chain(["z"])
        .collect()
}

/// The schema a record reads a name's value with: its field's where it
/// declares the name, and otherwise any of the values of the default clauses
/// whose key holds the name. `None` where nothing reads it, which leaves the
/// name outside the record at every value.
fn schema_at(fields: &Fields, defaults: &Clauses, name: &'static str) -> Option<Schema> {
    if let Some(field) = fields.iter().find(|field| &*field.name == name) {
        return Some(field.schema.clone());
    }
    let pool = const_pool();
    let values: Vec<Schema> = defaults
        .iter()
        .filter(|clause| member_full(&clause.key, &Key::Exact(name).value(), &pool))
        .map(|clause| clause.value.clone())
        .collect();
    match values.len() {
        0 => None,
        1 => values.into_iter().next(),
        _ => Some(Schema::Union(values.into())),
    }
}

/// The definitions the soundness laws draw against.
///
/// Two fixpoints: one with a word branch, whose unfolding has to keep the two
/// word kinds apart, and one whose reference sits **under a complement**, which
/// is where the polarity of an unfolding decides whether a difference is sound.
fn fixpoint_defs() -> Vec<Schema> {
    let list_of = |element: Schema| Schema::Seq {
        container: SeqKind::List,
        shape: SeqShape::homogeneous(element),
    };
    vec![
        union(Schema::Str, list_of(Schema::Ref(DefIx::new(0)))),
        union(Schema::Int, list_of(not(Schema::Ref(DefIx::new(1))))),
    ]
}

/// How far a reference is unfolded before the value oracle reads it.
///
/// Every value of the universe is shallower than this, so a membership answer
/// is exact whatever sits at the cut: the walk reaches the cut only where the
/// value is deeper than the unfolding, and no value here is.
const ORACLE_UNFOLDS: usize = 6;

/// A schema with its references resolved, for the oracle to read.
///
/// The decision procedure is asked about the schema *with* its definitions;
/// the oracle is a transcription of the denotation and has no rule for a
/// cycle, so it reads an unfolding deep enough that the corpus cannot tell the
/// two apart.
fn unfold_for_oracle(schema: &Schema, defs: &[Schema], fuel: usize) -> Schema {
    match schema {
        Schema::Ref(index) => match defs.get(index.get()) {
            Some(body) if fuel > 0 => unfold_for_oracle(body, defs, fuel - 1),
            // Past the fuel, and an unresolved reference: no value of the
            // corpus reaches either, so the empty set is the exact answer.
            _ => Schema::Nothing,
        },
        Schema::Seq { container, shape } => Schema::Seq {
            container: *container,
            shape: SeqShape {
                prefix: shape
                    .prefix
                    .iter()
                    .map(|element| unfold_for_oracle(element, defs, fuel))
                    .collect(),
                tail: shape
                    .tail
                    .as_deref()
                    .map(|tail| Arc::new(unfold_for_oracle(tail, defs, fuel))),
            },
        },
        Schema::Coll { container, element } => Schema::Coll {
            container: *container,
            element: Arc::new(unfold_for_oracle(element, defs, fuel)),
        },
        Schema::KeyedMap { fields, defaults } => Schema::KeyedMap {
            fields: fields
                .iter()
                .map(|field| Field {
                    name: Arc::clone(&field.name),
                    schema: unfold_for_oracle(&field.schema, defs, fuel),
                    required: field.required,
                })
                .collect(),
            defaults: defaults
                .iter()
                .map(|clause| MapClause {
                    key: unfold_for_oracle(&clause.key, defs, fuel),
                    value: unfold_for_oracle(&clause.value, defs, fuel),
                })
                .collect(),
        },
        Schema::Refine { base, constraints } => Schema::Refine {
            base: Arc::new(unfold_for_oracle(base, defs, fuel)),
            constraints: constraints.clone(),
        },
        Schema::Union(members) => Schema::Union(
            members
                .iter()
                .map(|member| unfold_for_oracle(member, defs, fuel))
                .collect(),
        ),
        Schema::Intersection(members) => Schema::Intersection(
            members
                .iter()
                .map(|member| unfold_for_oracle(member, defs, fuel))
                .collect(),
        ),
        Schema::Complement(inner) => {
            Schema::Complement(Arc::new(unfold_for_oracle(inner, defs, fuel)))
        }
        other => other.clone(),
    }
}

/// A bound or length constraint over the pool: comparisons point at the
/// numeric entries, `MultipleOf` at a nonzero one, lengths at small counts.
fn constraint_strategy() -> impl Strategy<Value = Constraint> {
    prop_oneof![
        (0usize..3).prop_map(|i| Constraint::Ge(OperandIx::new(i))),
        (0usize..3).prop_map(|i| Constraint::Gt(OperandIx::new(i))),
        (0usize..3).prop_map(|i| Constraint::Le(OperandIx::new(i))),
        (0usize..3).prop_map(|i| Constraint::Lt(OperandIx::new(i))),
        (0usize..4usize).prop_map(Constraint::MinLen),
        (0usize..4usize).prop_map(Constraint::MaxLen),
        (1usize..3).prop_map(|i| Constraint::MultipleOf(OperandIx::new(i))),
    ]
}

/// A generator over the non-opaque fragment the value oracle decides: scalars,
/// pool literals, sets, linear list sequences, refinements, closed records,
/// and their Boolean combinations.
/// Keep the first field of each name, as the frontend's uniqueness check
/// leaves. A record with two fields of one name is an IR the frontend
/// refuses to build, and the decision procedure reads its field index on
/// that invariant, so generating one measures the assertion rather than the
/// rule.
fn unique_by_name(fields: Vec<Field>) -> Vec<Field> {
    let mut seen: Vec<std::sync::Arc<str>> = Vec::new();
    fields
        .into_iter()
        .filter(|field| {
            let fresh = !seen.contains(&field.name);
            if fresh {
                seen.push(std::sync::Arc::clone(&field.name));
            }
            fresh
        })
        .collect()
}

/// Every decidable shape, a negated one among them.
pub(crate) fn decidable_schema() -> impl Strategy<Value = Schema> {
    schema_fragment(Producer::Any)
}

/// The fragment a caller can write: every refinement it draws is one the
/// frontend builds.
///
/// [`decidable_schema`] draws a bound over any base, which the fuzz target
/// reaches and the decision must be sound over, and which the frontend
/// refuses at build. A law about what the pages promise a caller -- an
/// equivalence decided, a split placed -- is stated over this fragment, since
/// a set the frontend refuses to name is not one the pages promise to decide.
fn buildable_schema() -> impl Strategy<Value = Schema> {
    schema_fragment(Producer::Frontend)
}

/// Who a drawn refinement is held to.
#[derive(Clone, Copy)]
enum Producer {
    /// Any producer of the IR: a bound over any base, as the fuzz target draws.
    Any,
    /// The frontend: a bound only over a base it accepts the bound on.
    Frontend,
}

/// Whether the frontend builds `constraint` over `base`.
///
/// The rule `build/refine.rs` applies at build is the core's own
/// [`crate::carries`] module, asked here with the group the pool's operands
/// belong to, which is the numbers. A base the frontend refuses is one this
/// generator never draws, and a base it accepts outright -- every value can
/// answer -- is one it may; a base that does not say, a class or a literal,
/// is left undrawn, since the fragment is what the completeness laws claim
/// and a refinement the walk cannot ask is not in it.
///
/// A pattern and a predicate are excluded on the generator's side rather
/// than the frontend's: the frontend builds a pattern over text, and the
/// completeness laws do not claim the language a pattern names.
fn frontend_builds(base: &Schema, constraint: &Constraint) -> bool {
    let answer = match constraint {
        Constraint::Ge(_) | Constraint::Gt(_) | Constraint::Le(_) | Constraint::Lt(_) => {
            carries_order(base, Some(OrderGroup::Number))
        }
        Constraint::MultipleOf(_) => carries_division(base, StepGroup::Number),
        Constraint::MinLen(_) | Constraint::MaxLen(_) => carries_length(base),
        Constraint::Predicate(_) | Constraint::Regex(_) => return false,
    };
    answer == Carries::Yes
}

/// `base` narrowed by the constraints the producer builds over it.
///
/// Under the frontend a constraint it refuses over this base is dropped, and
/// a refinement left with none is its base: the constructors fold that
/// wrapper away and the frontend never builds it.
fn refined(base: Schema, constraints: Vec<Constraint>, producer: Producer) -> Schema {
    let constraints: Vec<Constraint> = match producer {
        Producer::Any => constraints,
        Producer::Frontend => constraints
            .into_iter()
            .filter(|constraint| frontend_builds(&base, constraint))
            .collect(),
    };
    if constraints.is_empty() {
        base
    } else {
        Schema::Refine {
            base: Arc::new(base),
            constraints: constraints.into(),
        }
    }
}

fn schema_fragment(producer: Producer) -> impl Strategy<Value = Schema> {
    // `Copy`, and moved rather than borrowed: `prop_recursive` takes a closure
    // that outlives this frame.
    let leaf = prop_oneof![
        Just(Schema::ANYTHING),
        Just(Schema::Nothing),
        Just(Schema::ANY),
        Just(Schema::NoneType),
        Just(Schema::Bool),
        Just(Schema::Int),
        Just(Schema::Float),
        Just(Schema::Str),
        Just(Schema::Bytes),
        (0usize..POOL_LEN).prop_map(|i| Schema::Literal(ConstIx::new(i))),
    ];
    leaf.prop_recursive(3, 48, 4, move |inner| {
        let field =
            (0usize..2, inner.clone(), proptest::bool::ANY).prop_map(|(n, schema, req)| Field {
                name: ["a", "b"][n].into(),
                schema,
                required: req,
            });
        // An open record: 0..2 declared fields plus a `Str -> value` default
        // arm, so `member_full`'s `defaults` branch is actually reached.
        let open_record = (
            proptest::collection::vec(field.clone(), 0..2),
            inner.clone(),
        )
            .prop_map(|(fields, value)| Schema::KeyedMap {
                fields: unique_by_name(fields).into(),
                defaults: vec![MapClause {
                    key: Schema::Str,
                    value,
                }]
                .into(),
            });
        // Two clauses claiming one key: a literal-keyed clause over the `"a"`
        // constant beside the `Str` clause, which the walk reads as the
        // disjunction of the two and the oracle transcribes the same way.
        let two_clauses =
            (inner.clone(), inner.clone()).prop_map(|(named, rest)| Schema::KeyedMap {
                fields: Vec::new().into(),
                defaults: vec![
                    MapClause {
                        key: Schema::Literal(ConstIx::new(3)),
                        value: named,
                    },
                    MapClause {
                        key: Schema::Str,
                        value: rest,
                    },
                ]
                .into(),
            });
        let positive = prop_oneof![
            inner.clone().prop_map(Schema::set),
            inner.clone().prop_map(Schema::frozen_set),
            inner.clone().prop_map(|s| Schema::Seq {
                container: SeqKind::List,
                shape: SeqShape::homogeneous(s),
            }),
            inner.clone().prop_map(|s| Schema::Seq {
                container: SeqKind::Tuple,
                shape: SeqShape::homogeneous(s),
            }),
            (inner.clone(), inner.clone()).prop_map(|(a, b)| Schema::Seq {
                container: SeqKind::Tuple,
                shape: SeqShape::fixed([a, b]),
            }),
            (inner.clone(), inner.clone()).prop_map(|(a, b)| Schema::Seq {
                container: SeqKind::List,
                shape: SeqShape::fixed([a, b]),
            }),
            (
                inner.clone(),
                proptest::collection::vec(constraint_strategy(), 1..3)
            )
                .prop_map(move |(base, constraints)| refined(
                    base,
                    constraints,
                    producer
                )),
            // A closed record. The names are deduplicated: a record with two
            // fields of one name is an IR the frontend refuses to build, and
            // the decision procedure reads the field index on the invariant
            // that it does.
            proptest::collection::vec(field, 0..3).prop_map(|fields| Schema::KeyedMap {
                fields: unique_by_name(fields).into(),
                defaults: vec![].into(),
            }),
            open_record,
            two_clauses,
            proptest::collection::vec(inner.clone(), 1..3).prop_map(|m| Schema::Union(m.into())),
            proptest::collection::vec(inner.clone(), 1..3)
                .prop_map(|m| Schema::Intersection(m.into())),
        ];
        // One arm in thirteen, which is the weight it carries where the
        // thirteen are spelled out as alternatives of one another.
        prop_oneof![
            12 => positive,
            1 => inner.prop_map(|s| Schema::Complement(Arc::new(s))),
        ]
    })
}

/// The oracle's own sequence matcher (independent of `SeqShape::linear`) and
/// the container arms decide the shapes the generator emits: a homogeneous
/// `Star` sequence, a fixed `Cat` pair, and the open-record `defaults` branch.
#[test]
fn the_value_oracle_matches_sequences_and_open_records_independently() {
    let pool = const_pool();
    // `[int, ...]`: empty and homogeneous lists match; a wrong element does not.
    let int_list = Schema::Seq {
        container: SeqKind::List,
        shape: SeqShape::homogeneous(Schema::Int),
    };
    assert!(member_full(&int_list, &Obj::List(vec![]), &pool));
    assert!(member_full(
        &int_list,
        &Obj::List(vec![Obj::Int(1), Obj::Int(5)]),
        &pool
    ));
    assert!(!member_full(
        &int_list,
        &Obj::List(vec![Obj::Str("a")]),
        &pool
    ));
    // A tuple shape is not a list and vice versa.
    let int_pair = Schema::Seq {
        container: SeqKind::Tuple,
        shape: SeqShape::fixed([Schema::Int, Schema::Str]),
    };
    assert!(member_full(
        &int_pair,
        &Obj::Tuple(vec![Obj::Int(1), Obj::Str("a")]),
        &pool
    ));
    assert!(!member_full(
        &int_pair,
        &Obj::Tuple(vec![Obj::Int(1)]),
        &pool
    )); // wrong arity
    assert!(!member_full(
        &int_pair,
        &Obj::List(vec![Obj::Int(1), Obj::Str("a")]),
        &pool
    ));
    // A frozenset is distinct from a set.
    let frozen_int = Schema::frozen_set(Schema::Int);
    assert!(member_full(
        &frozen_int,
        &Obj::FrozenSet(vec![Obj::Int(1)]),
        &pool
    ));
    assert!(!member_full(
        &frozen_int,
        &Obj::Set(vec![Obj::Int(1)]),
        &pool
    ));
    // Open record `{str: int}` with no declared fields: the `defaults` arm
    // accepts a matching extra entry and rejects a mistyped one.
    let open = Schema::KeyedMap {
        fields: vec![].into(),
        defaults: vec![MapClause {
            key: Schema::Str,
            value: Schema::Int,
        }]
        .into(),
    };
    assert!(member_full(
        &open,
        &Obj::Map(vec![(Key::Exact("c"), Obj::Int(1))]),
        &pool
    ));
    assert!(!member_full(
        &open,
        &Obj::Map(vec![(Key::Exact("c"), Obj::Str("a"))]),
        &pool
    ));
}

proptest! {
    // THEORY: property-testing, the-normal-form-is-not-canonical
    /// Construction preserves membership over the whole non-opaque fragment,
    /// judged by an independent value-aware oracle. This is the strong form of
    /// the scalar-only check above: it distinguishes literal values and bound
    /// thresholds, so a fold that quietly changes which values a literal,
    /// refinement, sequence, set, or record admits is caught.
    #[test]
    fn construction_preserves_membership_over_values(schema in decidable_schema()) {
        let pool = const_pool();
        let constructed = built(&schema);
        for value in &boundary_values(&[&schema]) {
            prop_assert_eq!(
                member_full(&constructed, value, &pool),
                member_full(&schema, value, &pool),
                "construction changed membership of {:?}", value
            );
        }
    }

    // THEORY: subtyping-is-inclusion, semantic-subtyping
    /// A claimed subtype never admits a value its supertype rejects, over the
    /// same value-aware oracle.
    ///
    /// The scalar-and-set property elsewhere in this crate checks the same
    /// statement over a fragment with no sequence, record, refinement or
    /// literal in it, so without this every structural rule the decision
    /// procedure has would be held only by hand-written examples. Soundness is
    /// the one property this library promises without qualification, and it is
    /// the direction a generator can attack: an accept is a claim about every
    /// value, and a counterexample is a single one.
    #[test]
    fn subtyping_is_sound_over_the_structural_fragment(
        a in decidable_schema(),
        b in decidable_schema(),
    ) {
        let pool = const_pool();
        let universe = boundary_values(&[&a, &b]);
        prop_assert!(a.is_subtype_of(&a), "reflexivity");
        if a.is_subtype_of(&b) {
            for value in &universe {
                prop_assert!(
                    !member_full(&a, value, &pool) || member_full(&b, value, &pool),
                    "{:?} is in the subtype and not in the supertype", value
                );
            }
        }
        if a.is_empty() {
            for value in &universe {
                prop_assert!(
                    !member_full(&a, value, &pool),
                    "{:?} is a member of a schema decided empty", value
                );
            }
        }
    }

    // THEORY: recursive-subtyping, subtyping-is-inclusion, two-fixpoints-one-procedure
    /// A proof over a fixpoint has no witness against it either.
    ///
    /// The property above draws from a fragment with no reference in it, so
    /// without this every recursive pair the procedure accepts would be held by
    /// hand-written examples. That is the fragment where an accept is *hardest*
    /// to earn: the rules assume the goal, unfold, and discharge it
    /// coinductively, so a proof rests on an assumption rather than on a
    /// finished derivation. An assumption discharged wrongly is an accept over a
    /// set that does not contain the other, which is unsoundness a caller reads
    /// as `subset`.
    ///
    /// The bodies are drawn rather than fixed, and the definitions table
    /// carries a **negative** occurrence -- a reference under a complement --
    /// because that is the shape where a fixpoint's polarity decides which cut
    /// an unfolding takes, and the shape a positive-only table never reaches.
    ///
    /// The oracle reads the schema unfolded past every value's depth, so a
    /// membership answer is exact whatever sits at the cut.
    #[test]
    fn a_proof_over_a_fixpoint_has_no_witness_against_it(
        a in recursive_schema(),
        b in recursive_schema(),
    ) {
        let pool = const_pool();
        let defs = fixpoint_defs();
        prop_assert!(
            a.is_subtype_of_under(&a, &NoLeafRelations, &defs),
            "reflexivity over {a:?}"
        );
        if a.is_subtype_of_under(&b, &NoLeafRelations, &defs) {
            let subject = unfold_for_oracle(&a, &defs, ORACLE_UNFOLDS);
            let other = unfold_for_oracle(&b, &defs, ORACLE_UNFOLDS);
            for value in &boundary_values(&[&subject, &other]) {
                prop_assert!(
                    !member_full(&subject, value, &pool)
                        || member_full(&other, value, &pool),
                    "{value:?} is in {a:?} and not in {b:?}, which is accepted"
                );
            }
        }
    }
}

/// A key a drawn clause may carry: every hashable kind whole, the shapes and
/// constants the clause rules must not read as a kind, and the connectives
/// over them, a complement above all -- which is how a display frees the keys
/// its other clauses leave over.
fn drawn_key() -> impl Strategy<Value = Schema> {
    let atom = prop_oneof![
        Just(Schema::Str),
        Just(Schema::Int),
        Just(Schema::Bool),
        Just(Schema::NoneType),
        Just(Schema::Float),
        Just(Schema::Bytes),
        Just(Schema::ANYTHING),
        Just(Schema::tuple(SeqShape::homogeneous(Schema::ANYTHING))),
        Just(Schema::frozen_set(Schema::ANYTHING)),
        // A tuple of a list is a key where the list's class hashes, and no plain one is.
        Just(Schema::tuple(SeqShape::fixed([Schema::list(
            SeqShape::homogeneous(Schema::Int)
        )]))),
        Just(Schema::list(SeqShape::homogeneous(Schema::Int))),
        // Every listed kind and no class, which a complement of kinds is not.
        Just(Schema::union([
            Schema::NoneType,
            Schema::Int,
            Schema::Float,
            Schema::Str,
            Schema::Bytes,
            Schema::tuple(SeqShape::homogeneous(Schema::ANYTHING)),
            Schema::frozen_set(Schema::ANYTHING),
        ])),
        // `"a"`, a name a drawn map may declare, and `0`.
        Just(Schema::Literal(ConstIx::new(3))),
        Just(Schema::Literal(ConstIx::new(0))),
    ];
    atom.prop_recursive(2, 6, 2, |inner| {
        prop_oneof![
            inner
                .clone()
                .prop_map(|key| Schema::Complement(Arc::new(key))),
            proptest::collection::vec(inner.clone(), 1..3)
                .prop_map(|members| Schema::Union(members.into())),
            proptest::collection::vec(inner, 1..3)
                .prop_map(|members| Schema::Intersection(members.into())),
        ]
    })
}

/// A value a drawn field or clause may hold: a few scalar kinds, both bounds,
/// a union and a complement, and the constant `0`.
fn drawn_entry_value() -> impl Strategy<Value = Schema> {
    prop_oneof![
        Just(Schema::Int),
        Just(Schema::Str),
        Just(Schema::Bytes),
        Just(Schema::NoneType),
        Just(Schema::ANYTHING),
        Just(Schema::Nothing),
        Just(Schema::union([Schema::Int, Schema::Str])),
        Just(Schema::Complement(Arc::new(Schema::Int))),
        Just(Schema::Literal(ConstIx::new(0))),
    ]
}

/// A map over [`drawn_key`]: up to two fields named `a` and `b`, and up to
/// three clauses.
fn drawn_map() -> impl Strategy<Value = Schema> {
    let field = (0usize..2, drawn_entry_value(), proptest::bool::ANY).prop_map(
        |(name, schema, required)| Field {
            name: ["a", "b"][name].into(),
            schema,
            required,
        },
    );
    let clause =
        (drawn_key(), drawn_entry_value()).prop_map(|(key, value)| MapClause { key, value });
    (
        proptest::collection::vec(field, 0..3),
        proptest::collection::vec(clause, 0..4),
    )
        .prop_map(|(mut fields, defaults)| {
            fields.sort_by(|one, two| one.name.cmp(&two.name));
            fields.dedup_by(|one, two| one.name == two.name);
            Schema::KeyedMap {
                fields: fields.into(),
                defaults: defaults.into(),
            }
        })
}

/// The keys a dict of [`dicts_of`] carries: a plain value of every hashable
/// kind, the two names a drawn map may declare, `"z"`, which none does, a
/// value of no listed kind, and a list of one integer, alone and in a tuple, as
/// an instance of a `list` subclass that hashes, which `list[int]` holds.
fn universe_keys() -> [Obj; 13] {
    let hashed = Obj::List(vec![Obj::Int(7)]);
    [
        Obj::None,
        Obj::Bool(true),
        Obj::Int(7),
        Obj::Float(0.5),
        Obj::Str("a"),
        Obj::Str("b"),
        Obj::Str("z"),
        Obj::Bytes(0),
        Obj::Tuple(Vec::new()),
        Obj::FrozenSet(Vec::new()),
        Obj::Object,
        Obj::Tuple(vec![hashed.clone()]),
        hashed,
    ]
}

/// The values a dict of [`dicts_of`] maps a key to: one of every kind a drawn
/// value type tells apart, and a list, which none of the scalars holds.
fn universe_values() -> [Obj; 9] {
    [
        Obj::None,
        Obj::Bool(true),
        Obj::Int(0),
        Obj::Int(7),
        Obj::Float(0.5),
        Obj::Str("a"),
        Obj::Str(""),
        Obj::Bytes(0),
        Obj::List(Vec::new()),
    ]
}

/// Whether a dict of any keys belongs to a map, read off the map's denotation.
///
/// [`member_full`]'s reading of a map with the key generalized from a name to
/// a value: a key is a field's when it is a string equal to the name, the
/// exact `str` or a subclass's instance, since a dict's lookup finds either,
/// and is otherwise read by the clauses, one of which must hold both it and
/// its value.
fn dict_member(map: &Schema, dict: &[(Obj, Obj)], pool: &[Obj]) -> bool {
    let Schema::KeyedMap { fields, defaults } = map else {
        return false;
    };
    let named =
        |key: &Obj, name: &str| matches!(key, Obj::Str(text) | Obj::SubStr(text) if *text == name);
    fields.iter().all(
        |field| match dict.iter().find(|(key, _)| named(key, &field.name)) {
            Some((_, value)) => member_full(&field.schema, value, pool),
            None => !field.required,
        },
    ) && dict.iter().all(|(key, value)| {
        fields.iter().any(|field| named(key, &field.name))
            || defaults.iter().any(|clause| {
                member_full(&clause.key, key, pool) && member_full(&clause.value, value, pool)
            })
    })
}

/// The dicts a refutation of `map` as a subject may stand on.
///
/// Each carries the map's required fields, each with the first value of the
/// universe the field holds, and then one change: nothing, one field set to
/// another value it holds under its name spelled as the exact `str` or as a
/// `str` subclass's instance, or one entry more under a key no field takes. A
/// subject with a required field the universe cannot fill gives none, and a
/// refutation about it then fails here, which is the reading its emptiness
/// asks for.
fn dicts_of(map: &Schema, pool: &[Obj]) -> Vec<Vec<(Obj, Obj)>> {
    let Schema::KeyedMap { fields, .. } = map else {
        return Vec::new();
    };
    let values = universe_values();
    let member_of = |schema: &Schema| {
        values
            .iter()
            .filter(|value| member_full(schema, value, pool))
            .cloned()
            .collect::<Vec<_>>()
    };
    let mut base = Vec::new();
    for field in fields.iter().filter(|field| field.required) {
        let Some(value) = member_of(&field.schema).into_iter().next() else {
            return Vec::new();
        };
        base.push((Obj::Str(static_name(&field.name).unwrap_or("a")), value));
    }
    let mut dicts = vec![base.clone()];
    for field in fields.iter() {
        let name = static_name(&field.name).unwrap_or("a");
        let spellings = [Obj::Str(name), Obj::SubStr(name)];
        for value in member_of(&field.schema) {
            for key in &spellings {
                let mut dict: Vec<(Obj, Obj)> = base
                    .iter()
                    .filter(|(held, _)| !spellings.contains(held))
                    .cloned()
                    .collect();
                dict.push((key.clone(), value.clone()));
                dicts.push(dict);
            }
        }
    }
    for key in universe_keys() {
        if fields
            .iter()
            .any(|field| matches!(&key, Obj::Str(text) if *text == &*field.name))
        {
            continue;
        }
        for value in &values {
            let mut dict = base.clone();
            dict.push((key.clone(), value.clone()));
            dicts.push(dict);
        }
    }
    dicts
}

/// The structural fragment with a reference into [`fixpoint_defs`] among its
/// leaves, so a drawn schema reaches a fixpoint with a word branch and one
/// whose reference sits under a complement.
pub(crate) fn recursive_schema() -> impl Strategy<Value = Schema> {
    prop_oneof![
        8 => decidable_schema(),
        1 => Just(Schema::Ref(DefIx::new(0))),
        1 => Just(Schema::Ref(DefIx::new(1))),
        2 => decidable_schema().prop_map(|schema| union(schema, Schema::Ref(DefIx::new(0)))),
        2 => decidable_schema().prop_map(|schema| Schema::Seq {
            container: SeqKind::List,
            shape: SeqShape::fixed([schema, Schema::Ref(DefIx::new(1))]),
        }),
    ]
}

/// A record refuted against a map keyed by literals has its witness in both
/// universes, on a `str` subclass's key equal to the field's name.
///
/// The field reads that key, since a dict's lookup finds it under the name,
/// and a literal clause, which pins the type, does not; a clause keyed by the
/// kind does. So `{"a"?: int}` is outside `{Literal["a"]: int | str}`, and
/// `{"a"?: bytes}` outside `{Literal["a"]: bytes, str: set[Any]}`, on
/// `{MyStr("a"): ...}` and on no dict keyed by the exact `str`. The two pairs
/// are the ones the laws below drew with no such key in their universes.
#[test]
fn a_refutation_on_a_str_subclass_key_has_its_witness() {
    let pool = const_pool();
    let optional_a = |schema: Schema| Schema::KeyedMap {
        fields: vec![Field {
            name: "a".into(),
            schema,
            required: false,
        }]
        .into(),
        defaults: Vec::new().into(),
    };
    let keyed = |clauses: Vec<(Schema, Schema)>| Schema::KeyedMap {
        fields: Vec::new().into(),
        defaults: clauses
            .into_iter()
            .map(|(key, value)| MapClause { key, value })
            .collect::<Vec<_>>()
            .into(),
    };
    let literal_a = Schema::Literal(ConstIx::new(3));
    let pairs = [
        (
            optional_a(Schema::Int),
            keyed(vec![(
                literal_a.clone(),
                Schema::union([Schema::Int, Schema::Str]),
            )]),
        ),
        (
            optional_a(Schema::Bytes),
            keyed(vec![
                (literal_a, Schema::Bytes),
                (Schema::Str, Schema::set(Schema::ANYTHING)),
            ]),
        ),
    ];
    for (a, b) in &pairs {
        assert_eq!(
            a.subtype_relation_under(b, &NoLeafRelations, &[]),
            Relation::Fails,
            "{a:?} <= {b:?}"
        );
        let escaping =
            |dict: &[(Obj, Obj)]| dict_member(a, dict, &pool) && !dict_member(b, dict, &pool);
        let witness = dicts_of(a, &pool)
            .into_iter()
            .find(|dict| escaping(dict))
            .expect("a dict of the universe refutes the pair");
        assert!(
            witness
                .iter()
                .any(|(key, _)| matches!(key, Obj::SubStr("a"))),
            "{witness:?}"
        );
        assert!(
            dicts_of(a, &pool)
                .into_iter()
                .filter(|dict| dict.iter().all(|(key, _)| !matches!(key, Obj::SubStr(_))))
                .all(|dict| !escaping(&dict)),
            "no dict keyed by the exact `str` refutes {a:?} <= {b:?}"
        );
        assert!(
            boundary_values(&[a, b])
                .iter()
                .any(|value| member_full(a, value, &pool) && !member_full(b, value, &pool)),
            "a value of the universe refutes {a:?} <= {b:?}"
        );
    }
}

/// A meet's record reads a name by the clause of a member that declares none.
///
/// The deep lane's draw: a list of `{str: bool} & {"a": int, str: Any}` and a
/// reference is refuted below `None`. The first record reads `"a"` by its
/// clause, so `{"a": 0}`, the second's own, is no value of the meet, and
/// `{"a": True}`, the record both read the name in, is.
#[test]
fn a_meet_of_records_reads_a_name_by_the_clause_of_a_member_declaring_none() {
    let bools = Schema::KeyedMap {
        fields: Vec::new().into(),
        defaults: vec![MapClause {
            key: Schema::Str,
            value: Schema::Bool,
        }]
        .into(),
    };
    let int_a = Schema::KeyedMap {
        fields: vec![Field {
            name: "a".into(),
            schema: Schema::Int,
            required: true,
        }]
        .into(),
        defaults: vec![MapClause {
            key: Schema::Str,
            value: Schema::ANYTHING,
        }]
        .into(),
    };
    let meet = Schema::Intersection(vec![bools, int_a].into());
    let pool = const_pool();
    let member = a_member(&meet, MEMBER_FUEL).expect("the meet holds the record");
    assert!(member_full(&meet, &member, &pool), "{member:?}");
    let list = Schema::Seq {
        container: SeqKind::List,
        shape: SeqShape {
            prefix: vec![meet, Schema::Ref(DefIx::new(1))].into(),
            tail: None,
        },
    };
    let defs = fixpoint_defs();
    assert_eq!(
        list.subtype_relation_under(&Schema::NoneType, &NoLeafRelations, &defs),
        Relation::Fails
    );
    let subject = unfold_for_oracle(&list, &defs, ORACLE_UNFOLDS);
    assert!(
        boundary_values(&[&subject, &Schema::NoneType])
            .iter()
            .any(|value| member_full(&subject, value, &pool) && !matches!(value, Obj::None)),
        "a value of the universe refutes the pair"
    );
}

/// The deep lane's draw: a list of a meet of two records and a reference is
/// refuted below `None`, and the universe holds the list that refutes it. The
/// records `{"b?": None}` and `{"b": Any, str: Any}` each hold a record the
/// other refuses, so neither member's own record is in the meet; the record
/// their fields meet in, `{"b": None}`, is.
#[test]
fn a_meet_of_records_has_the_member_its_fields_meet_in() {
    let optional_none = Schema::KeyedMap {
        fields: vec![Field {
            name: "b".into(),
            schema: Schema::NoneType,
            required: false,
        }]
        .into(),
        defaults: Vec::new().into(),
    };
    let any_b = Schema::KeyedMap {
        fields: vec![Field {
            name: "b".into(),
            schema: Schema::ANY,
            required: true,
        }]
        .into(),
        defaults: vec![MapClause {
            key: Schema::Str,
            value: Schema::ANYTHING,
        }]
        .into(),
    };
    let meet = Schema::Intersection(vec![optional_none, any_b].into());
    assert_eq!(
        a_member(&meet, MEMBER_FUEL),
        Some(Obj::Map(vec![(Key::Exact("b"), Obj::None)]))
    );
    let list = Schema::Seq {
        container: SeqKind::List,
        shape: SeqShape {
            prefix: vec![meet, Schema::Ref(DefIx::new(1))].into(),
            tail: None,
        },
    };
    let defs = fixpoint_defs();
    assert_eq!(
        list.subtype_relation_under(&Schema::NoneType, &NoLeafRelations, &defs),
        Relation::Fails
    );
    let subject = unfold_for_oracle(&list, &defs, ORACLE_UNFOLDS);
    let pool = const_pool();
    assert!(
        boundary_values(&[&subject, &Schema::NoneType])
            .iter()
            .any(|value| member_full(&subject, value, &pool) && !matches!(value, Obj::None)),
        "a value of the universe refutes the pair"
    );
}

/// A value is built where two shapes differ positions deep. A list holding a
/// frozenset of a word beside bytes is parted from one holding the constant `"a"`
/// there by a word other than `"a"`, three levels down. Nothing parts a schema
/// from itself or from a schema it is below. Two records can differ at a key
/// neither declares, and a list holding a complement of a complement holds a
/// member of the set inside it. A record is parted from a union of records by a
/// value differing from each member at once.
#[test]
fn a_value_is_built_where_two_shapes_differ_deep_inside() {
    let holding = |word: Schema| Schema::Seq {
        container: SeqKind::List,
        shape: SeqShape {
            prefix: vec![
                Schema::Coll {
                    container: CollKind::FrozenSet,
                    element: Arc::new(Schema::tuple(SeqShape {
                        prefix: vec![word, Schema::Bytes].into(),
                        tail: None,
                    })),
                },
                Schema::Ref(DefIx::new(1)),
            ]
            .into(),
            tail: None,
        },
    };
    let defs = fixpoint_defs();
    let unfolded = |schema: &Schema| unfold_for_oracle(schema, &defs, ORACLE_UNFOLDS);
    let words = unfolded(&holding(Schema::Str));
    let constant = unfolded(&holding(Schema::Literal(ConstIx::new(3))));
    let walked =
        |subject: &Schema, other: &Schema| parted(subject, other, &mut PARTED_PAIRS.clone());
    assert_ne!(walked(&words, &constant), Vec::new());
    assert!(a_value_parts(&words, &constant));
    assert_eq!(walked(&words, &words), Vec::new());
    assert_eq!(walked(&constant, &words), Vec::new());

    let every_value = Schema::KeyedMap {
        fields: vec![Field {
            name: "a".into(),
            schema: Schema::Int,
            required: true,
        }]
        .into(),
        defaults: vec![MapClause {
            key: Schema::Str,
            value: Schema::ANYTHING,
        }]
        .into(),
    };
    let no_bytes = Schema::KeyedMap {
        fields: Vec::new().into(),
        defaults: vec![MapClause {
            key: Schema::Str,
            value: not(Schema::Bytes),
        }]
        .into(),
    };
    assert_ne!(walked(&every_value, &no_bytes), Vec::new());
    assert_eq!(walked(&no_bytes, &no_bytes), Vec::new());

    let pair = Schema::tuple(SeqShape {
        prefix: vec![Schema::Bool, Schema::NoneType].into(),
        tail: None,
    });
    let twice = not(not(pair));
    assert_eq!(
        a_member(&twice, MEMBER_FUEL),
        Some(Obj::Tuple(vec![Obj::Bool(true), Obj::None]))
    );
    let held = unfolded(&Schema::Seq {
        container: SeqKind::List,
        shape: SeqShape {
            prefix: vec![twice, Schema::Ref(DefIx::new(1))].into(),
            tail: None,
        },
    });
    assert!(a_value_parts(&held, &Schema::Bytes));

    let optional = |name: &str, schema: Schema| Field {
        name: name.into(),
        schema,
        required: false,
    };
    let either = Schema::KeyedMap {
        fields: vec![
            optional("a", Schema::ANY),
            optional("b", Schema::Intersection(vec![Schema::Bool].into())),
        ]
        .into(),
        defaults: Vec::new().into(),
    };
    let one_or_flags = Schema::Union(
        vec![
            Schema::KeyedMap {
                fields: vec![optional("a", Schema::ANY)].into(),
                defaults: Vec::new().into(),
            },
            Schema::KeyedMap {
                fields: Vec::new().into(),
                defaults: vec![MapClause {
                    key: Schema::Str,
                    value: Schema::Bool,
                }]
                .into(),
            },
        ]
        .into(),
    );
    assert!(a_value_parts(&either, &one_or_flags));
    assert_eq!(walked(&one_or_flags, &one_or_flags), Vec::new());
}

/// A value that parts two containers is filled with members of the subject's to the length a
/// bound on it asks, and a set with none Python's `==` makes one of its own.
#[test]
fn a_value_that_parts_two_containers_is_as_long_as_a_bound_asks() {
    let walked =
        |subject: &Schema, other: &Schema| parted(subject, other, &mut PARTED_PAIRS.clone());
    let of_a_length = |base: &Schema, least: usize| Schema::Refine {
        base: Arc::new(base.clone()),
        constraints: vec![Constraint::MinLen(least)].into(),
    };
    let every_container = |element: &Schema| {
        let shape = || SeqShape {
            prefix: Vec::new().into(),
            tail: Some(Arc::new(element.clone())),
        };
        let [set, frozen] = [CollKind::Set, CollKind::FrozenSet].map(|container| Schema::Coll {
            container,
            element: Arc::new(element.clone()),
        });
        let list = Schema::Seq {
            container: SeqKind::List,
            shape: shape(),
        };
        let map = Schema::KeyedMap {
            fields: Vec::new().into(),
            defaults: vec![MapClause {
                key: Schema::Str,
                value: element.clone(),
            }]
            .into(),
        };
        [set, frozen, list, Schema::tuple(shape()), map]
    };
    for (any, but) in every_container(&Schema::ANYTHING)
        .iter()
        .zip(&every_container(&not(Schema::Bytes)))
    {
        for least in [2, 3] {
            assert!(
                a_value_parts(&of_a_length(any, least), but),
                "{any:?} of {least}"
            );
            assert_eq!(walked(&of_a_length(but, least), any), Vec::new());
        }
    }
    // The set of `True` and `1` is a set of one.
    let numbers = Schema::Coll {
        container: CollKind::Set,
        element: Arc::new(Schema::Union(vec![Schema::Bool, Schema::Int].into())),
    };
    for value in filled(&Obj::Set(vec![Obj::Bool(true)]), &numbers, 3) {
        let Obj::Set(items) = value else {
            panic!("a set is filled with a set's members");
        };
        assert!(!items.contains(&Obj::Int(1)), "{items:?}");
    }
}

/// A meet of sequences has the member its positions meet in, and a sequence
/// holding that meet is built around it. `tuple[bool, Any]` and
/// `tuple[bool, ...]` each hold a tuple the other refuses, so neither member's
/// own tuple is in the meet; the tuple their positions meet in, `(True, True)`,
/// is. A list holding the meet is refuted below a record by a value of that
/// shape, which the universe holds. Members of two lengths or of two containers
/// meet in no such sequence.
#[test]
fn a_meet_of_sequences_has_the_member_its_positions_meet_in() {
    let tuple = |prefix: Vec<Schema>, tail: Option<Schema>| {
        Schema::tuple(SeqShape {
            prefix: prefix.into(),
            tail: tail.map(Arc::new),
        })
    };
    let pair = tuple(vec![Schema::Bool, Schema::ANYTHING], None);
    let meet = Schema::Intersection(vec![pair, tuple(Vec::new(), Some(Schema::Bool))].into());
    assert_eq!(
        a_member(&meet, MEMBER_FUEL),
        Some(Obj::Tuple(vec![Obj::Bool(true), Obj::Bool(true)]))
    );
    let list = Schema::Seq {
        container: SeqKind::List,
        shape: SeqShape {
            prefix: vec![meet, Schema::Ref(DefIx::new(1))].into(),
            tail: None,
        },
    };
    let record = Schema::KeyedMap {
        fields: Vec::new().into(),
        defaults: vec![MapClause {
            key: Schema::Str,
            value: Schema::ANYTHING,
        }]
        .into(),
    };
    let defs = fixpoint_defs();
    assert_eq!(
        list.subtype_relation_under(&record, &NoLeafRelations, &defs),
        Relation::Fails
    );
    let subject = unfold_for_oracle(&list, &defs, ORACLE_UNFOLDS);
    let pool = const_pool();
    assert!(
        boundary_values(&[&subject, &record]).iter().any(|value| {
            member_full(&subject, value, &pool) && !member_full(&record, value, &pool)
        }),
        "a value of the universe refutes the pair"
    );
    let two_lengths = Schema::Intersection(
        vec![
            tuple(vec![Schema::Bool], None),
            tuple(vec![Schema::Bool, Schema::Bool], None),
        ]
        .into(),
    );
    assert_eq!(a_member(&two_lengths, MEMBER_FUEL), None);
    let two_containers = Schema::Intersection(
        vec![
            tuple(Vec::new(), Some(Schema::Bool)),
            Schema::list(SeqShape::homogeneous(Schema::Bool)),
        ]
        .into(),
    );
    assert_eq!(a_member(&two_containers, MEMBER_FUEL), None);
}

// THEORY: subtyping-is-inclusion
/// A length bound at a position of a fixed shape is probed one past it with the
/// refinement's own items.
///
/// `[list[float] & MinLen(2), D1] <= [list[Any, Top], D1]`, with `D1` the
/// fixpoint `int | list[~D1]`, is refuted on `[[0.0, 0.0, 0.0], 0]`: a list of
/// three floats is no list of exactly two. The law drew it and found no value,
/// the universe holding lists of floats of no length past two. Read through
/// the law's own pipeline, since a simpler pair holds fewer values and misses
/// the cap that thinned this one.
#[test]
fn a_length_bound_at_a_position_is_probed_one_past_it() {
    let defs = fixpoint_defs();
    let list = |shape| Schema::Seq {
        container: SeqKind::List,
        shape,
    };
    let floats = Schema::refine(
        list(SeqShape::homogeneous(Schema::Float)),
        vec![Constraint::MinLen(2)],
    );
    let pair = Schema::Union(
        vec![list(SeqShape::fixed([
            Schema::Anything(Spelling::Any),
            Schema::ANYTHING,
        ]))]
        .into(),
    );
    let a = list(SeqShape::fixed([floats, Schema::Ref(DefIx::new(1))]));
    let b = list(SeqShape::fixed([pair, Schema::Ref(DefIx::new(1))]));
    assert_eq!(
        a.subtype_relation_under(&b, &NoLeafRelations, &defs),
        Relation::Fails
    );
    let subject = unfold_for_oracle(&a, &defs, ORACLE_UNFOLDS);
    let other = unfold_for_oracle(&b, &defs, ORACLE_UNFOLDS);
    assert!(a_value_parts(&subject, &other));
}

// THEORY: subtyping-is-inclusion
/// A length bound on a set's element is probed one past it, a level in.
///
/// `list[frozenset[set[float]], D1]` below `list[frozenset[Any of at most one],
/// D1]`, with `D1` the fixpoint `int | list[not D1]`, is refuted: a set whose
/// class hashes is a member of a frozenset, and one holding two floats lies
/// outside the bound. The universe builds the bound's widths inside the
/// frozenset as well as at it ([`sized_past`]); built at the frozenset alone,
/// the refutation reads as one with no value under it.
#[test]
fn a_length_bound_on_a_set_s_element_is_probed_one_past_it() {
    let defs = fixpoint_defs();
    let list = |head: Schema| {
        Schema::list(SeqShape::fixed([
            Schema::frozen_set(head),
            Schema::Ref(DefIx::new(1)),
        ]))
    };
    let a = list(Schema::set(Schema::Float));
    let b = list(Schema::refine(
        Schema::ANYTHING,
        vec![Constraint::MaxLen(1)],
    ));
    assert_eq!(
        a.subtype_relation_under(&b, &NoLeafRelations, &defs),
        Relation::Fails
    );
    let subject = unfold_for_oracle(&a, &defs, ORACLE_UNFOLDS);
    let other = unfold_for_oracle(&b, &defs, ORACLE_UNFOLDS);
    assert!(a_value_parts(&subject, &other));
}

// THEORY: subtyping-is-inclusion
/// A length bound on a record's field is probed one past it.
///
/// `{"a?": tuple[float, ...]}` below `{"a?": Annotated[Any, MaxLen(2)], str:
/// Any}` is refuted on `{"a": (0.0, 0.0, 0.0)}`: the field the other record
/// reads `a` with admits nothing of three items. The universe builds the bound's
/// widths at the field ([`sized_past_a_field`]) as well as at the records, which
/// count their keys.
#[test]
fn a_length_bound_on_a_record_s_field_is_probed_one_past_it() {
    let record = |schema: Schema, defaults: Vec<MapClause>| Schema::KeyedMap {
        fields: vec![Field {
            name: "a".into(),
            schema,
            required: false,
        }]
        .into(),
        defaults: defaults.into(),
    };
    let a = record(
        Schema::tuple(SeqShape::homogeneous(Schema::Float)),
        Vec::new(),
    );
    let b = record(
        Schema::refine(Schema::ANYTHING, vec![Constraint::MaxLen(2)]),
        vec![MapClause {
            key: Schema::Str,
            value: Schema::Anything(Spelling::Any),
        }],
    );
    assert_eq!(
        a.subtype_relation_under(&b, &NoLeafRelations, &[]),
        Relation::Fails
    );
    assert!(a_value_parts(&a, &b));
}

// THEORY: subtyping-is-inclusion
/// A length bound over a mapping is probed one past it.
///
/// `dict[str, Any] <= (dict[str, Any] & MaxLen(2)) | D0`, with `D0` the fixpoint
/// `str | list[D0]`, is refuted on a dict of three entries, which the
/// mapping's own edges, read ahead of the bound's, left out of the universe.
#[test]
fn a_length_bound_over_a_map_is_probed_one_past_it() {
    let defs = fixpoint_defs();
    let words = || Schema::KeyedMap {
        fields: Vec::new().into(),
        defaults: vec![MapClause {
            key: Schema::Str,
            value: Schema::Anything(Spelling::Any),
        }]
        .into(),
    };
    let a = words();
    let b = Schema::Union(
        vec![
            Schema::refine(words(), vec![Constraint::MaxLen(2)]),
            Schema::Ref(DefIx::new(0)),
        ]
        .into(),
    );
    assert_eq!(
        a.subtype_relation_under(&b, &NoLeafRelations, &defs),
        Relation::Fails
    );
    let subject = unfold_for_oracle(&a, &defs, ORACLE_UNFOLDS);
    let other = unfold_for_oracle(&b, &defs, ORACLE_UNFOLDS);
    assert!(a_value_parts(&subject, &other));
}

// THEORY: subtyping-is-inclusion
/// A length bound met with a kind has a member of that kind at the length.
///
/// `list[bytes & MinLen(2), D1] <= None`, with `D1` the fixpoint
/// `int | list[~D1]`, is refuted on `[b"ab", 1]`. The meet's members offer
/// `b"a"` and a two-character `str`, each refused by the other, and a position
/// with no member of its own builds no sequence, so the universe held no list
/// of that shape until the meet was grown to the length its bound asks for.
#[test]
fn a_length_bound_met_with_a_kind_is_grown_in_that_kind() {
    let defs = fixpoint_defs();
    let a = Schema::Seq {
        container: SeqKind::List,
        shape: SeqShape {
            prefix: vec![
                Schema::Intersection(
                    vec![
                        Schema::refine(Schema::ANYTHING, vec![Constraint::MinLen(2)]),
                        Schema::Bytes,
                    ]
                    .into(),
                ),
                Schema::Ref(DefIx::new(1)),
            ]
            .into(),
            tail: None,
        },
    };
    let b = Schema::NoneType;
    assert_eq!(
        a.subtype_relation_under(&b, &NoLeafRelations, &defs),
        Relation::Fails
    );
    let subject = unfold_for_oracle(&a, &defs, ORACLE_UNFOLDS);
    let other = unfold_for_oracle(&b, &defs, ORACLE_UNFOLDS);
    assert!(a_value_parts(&subject, &other));
}

// THEORY: a-set-is-a-powerset
/// A set of a length its element's plain values do not fill has a member of copies.
///
/// `frozenset[set] & MinLen(3) <= None` is refuted on three instances of a `set` subclass
/// that equals by identity. A set of three `None` is no value, and neither is one of three
/// texts a literal names.
#[test]
fn a_set_past_the_values_that_differ_is_filled_with_copies() {
    let defs = fixpoint_defs();
    let of_three = |element: Schema| {
        let set = Schema::Coll {
            container: CollKind::FrozenSet,
            element: element.into(),
        };
        Schema::refine(set, vec![Constraint::MinLen(3)])
    };
    let sets = of_three(Schema::Coll {
        container: CollKind::Set,
        element: Schema::ANYTHING.into(),
    });
    assert_eq!(
        sets.subtype_relation_under(&Schema::NoneType, &NoLeafRelations, &defs),
        Relation::Fails
    );
    assert!(a_value_parts(&sets, &Schema::NoneType));
    for counted in [
        Schema::NoneType,
        Schema::Bool,
        Schema::Literal(ConstIx::new(3)),
    ] {
        assert!(
            sized_like(&of_three(counted), 3, 4)
                .iter()
                .all(|value| !matches!(value, Obj::Set(_) | Obj::FrozenSet(_)))
        );
    }
}

proptest! {
    // THEORY: subtyping-is-inclusion
    /// A refutation stands on a value, and the universe names it.
    ///
    /// `Fails` is the strongest answer either decider gives: it asserts that a
    /// value of the subject lies outside the other schema, and a caller reads
    /// it as `"not_subset"`. Every other property here checks a *proof* -- that
    /// an accepted inclusion admits no counterexample -- and a wrong refutation
    /// passes all of them, because nothing asks the refutation for its witness.
    ///
    /// The universe is the schemas' own: each subterm contributes a member of
    /// itself and each bound its two neighbors, so a shape no fixed corpus
    /// spells still has a value here, and [`parted`] builds one where the two
    /// differ too deep for it. A failure is either a refutation with nothing
    /// under it or a search too thin to find the witness, and the message
    /// carries the pair so the two are told apart by reading it.
    #[test]
    fn a_refutation_is_a_value(a in recursive_schema(), b in recursive_schema()) {
        let defs = fixpoint_defs();
        if a.subtype_relation_under(&b, &NoLeafRelations, &defs) == Relation::Fails {
            let subject = unfold_for_oracle(&a, &defs, ORACLE_UNFOLDS);
            let other = unfold_for_oracle(&b, &defs, ORACLE_UNFOLDS);
            prop_assert!(
                a_value_parts(&subject, &other),
                "{:?} <= {:?} is refuted and no value refutes it",
                a, b
            );
        }
    }

    // THEORY: a-cut-reference-proves
    /// A refutation by the difference cut the other way stands on a value.
    ///
    /// Asked of the reading itself rather than through the relation, whose rules
    /// and widened reading answer most of the pairs a wrong cut would refute: a
    /// pair that holds is what such a cut parts, and the rules prove it first.
    #[test]
    fn a_refutation_by_the_narrowed_reading_is_a_value(
        a in recursive_schema(),
        b in recursive_schema(),
    ) {
        let defs = fixpoint_defs();
        let (read, side) = b.read_as_a_supertype();
        if a.refuted_narrowed(read, side, &defs, &NoLeafRelations) == Relation::Fails {
            let subject = unfold_for_oracle(&a, &defs, ORACLE_UNFOLDS);
            let other = unfold_for_oracle(&b, &defs, ORACLE_UNFOLDS);
            prop_assert!(
                a_value_parts(&subject, &other),
                "{:?} <= {:?} is refuted cut the other way and no value refutes it",
                a, b
            );
        }
    }

    // THEORY: a-cut-reference-proves
    /// A refutation beneath an attribute record stands on a value of the field.
    ///
    /// An attribute record holds values of every kind, and `attr{x: a}` is
    /// below `attr{x: b}` exactly where `a` is below `b`, a value of `a` outside
    /// `b` being what an object carries to part them. So the question of
    /// [`a_refutation_is_a_value`] is asked of the fields, the record holding no
    /// value this universe builds, and a cut beneath the field is one the record
    /// spreads to every kind.
    #[test]
    fn a_refutation_beneath_an_attribute_record_is_a_value_of_its_field(
        a in recursive_schema(),
        b in recursive_schema(),
    ) {
        let defs = fixpoint_defs();
        let carrying = |schema: &Schema| Schema::attr_record(vec![Attribute {
            name: "x".into(),
            schema: schema.clone(),
        }]);
        if carrying(&a).subtype_relation_under(&carrying(&b), &NoLeafRelations, &defs)
            == Relation::Fails
        {
            let subject = unfold_for_oracle(&a, &defs, ORACLE_UNFOLDS);
            let other = unfold_for_oracle(&b, &defs, ORACLE_UNFOLDS);
            prop_assert!(
                a_value_parts(&subject, &other),
                "the record over {:?} is refuted below the record over {:?} and no value parts them",
                a, b
            );
        }
    }

    // THEORY: subtyping-is-inclusion, the-domain-is-one-model-per-interpreter
    /// A refutation stands on a length every interpreter builds.
    ///
    /// [`a_refutation_is_a_value`] builds its witness, which a length of
    /// `2**56` is not, so the readings naming a witness by its length are held
    /// here to [`REACHED`](crate::ir::REACHED), over every sized kind, at bounds
    /// drawn about it and about [`LONGEST`]. A kind, bare or under `MinLen(0)`,
    /// below its refinement by `MaxLen(n)` is refuted, by a value of `n + 1`
    /// items, exactly where that length is at most `REACHED`; the refinement by
    /// `MinLen(n)` is held inhabited exactly where `n` is, and is never read
    /// empty. Past it both decline: some interpreter's containers stop short of
    /// such a length, and a schema does not say whose.
    #[test]
    fn a_refutation_stands_on_a_length_every_interpreter_builds(
        kind in 0usize..6,
        near in prop_oneof![Just(crate::ir::REACHED), Just(LONGEST)],
        offset in -2isize..=2,
        bare in any::<bool>(),
    ) {
        let reached = crate::ir::REACHED;
        let n = near.saturating_add_signed(offset).min(LONGEST);
        let base = match kind {
            0 => Schema::Str,
            1 => Schema::Bytes,
            2 => Schema::list(SeqShape::homogeneous(Schema::Int)),
            3 => Schema::tuple(SeqShape::homogeneous(Schema::Int)),
            4 => Schema::set(Schema::Int),
            _ => Schema::mapping(MapClause {
                key: Schema::Str,
                value: Schema::Int,
            }),
        };
        let subject = if bare {
            base.clone()
        } else {
            Schema::refine(base.clone(), vec![Constraint::MinLen(0)])
        };
        let at_most = Schema::refine(base.clone(), vec![Constraint::MaxLen(n)]);
        let refuted = subject.subtype_relation_under(&at_most, &NoLeafRelations, &[])
            == Relation::Fails;
        prop_assert_eq!(refuted, n < reached, "{:?} <= {:?}", subject, at_most);
        let at_least = Schema::refine(base, vec![Constraint::MinLen(n)]);
        let verdict = at_least.verdict();
        prop_assert_ne!(verdict, Verdict::Empty, "{:?}", at_least);
        prop_assert_eq!(verdict == Verdict::Inhabited, n <= reached, "{:?}", at_least);
    }

    // THEORY: subtyping-is-inclusion
    /// A relation between two maps stands on a dict, whatever kinds key it.
    ///
    /// [`a_refutation_is_a_value`] draws maps keyed by strings, because its
    /// value model names a key by a string; a refutation the clause rules make
    /// about a key of another kind -- `{7: "x"}` against `{str: int}`, `{(): 1}`
    /// against a map keyed by no tuple -- names a value that model has no way
    /// to write. This draws the keys the clause rules read and the ones they
    /// must leave alone (every hashable kind, the complements that free a map,
    /// unions and meets of them, a tuple holding a list, a list, a literal) and
    /// holds both answers to a universe of dicts keyed by plain values of every
    /// hashable kind, by a list whose class hashes, by a name no drawn map
    /// declares, and by each declared name spelled as a `str` subclass's
    /// instance, which a field reads and a literal does not: a refutation has a dict in the subject and outside
    /// the supertype, and a proof has none.
    #[test]
    fn a_map_relation_stands_on_a_dict(a in drawn_map(), b in drawn_map()) {
        let pool = const_pool();
        let answer = a.subtype_relation_under(&b, &NoLeafRelations, &[]);
        let escaping = dicts_of(&a, &pool)
            .into_iter()
            .find(|dict| dict_member(&a, dict, &pool) && !dict_member(&b, dict, &pool));
        match answer {
            Relation::Fails => prop_assert!(
                escaping.is_some(),
                "{:?} <= {:?} is refuted and no dict of the universe refutes it",
                a, b
            ),
            Relation::Holds => prop_assert!(
                escaping.is_none(),
                "{:?} <= {:?} is proved and {:?} is in the one and not the other",
                a, b, escaping
            ),
            Relation::Unknown => {}
        }
    }

    // THEORY: each-kind-is-closed, two-fixpoints-one-procedure
    /// An emptiness is refused by every value of the universe.
    ///
    /// The companion claim, on the same universe: `is_empty` asserts that *no*
    /// value belongs, which a single member refutes. Held over the recursive
    /// fragment too, where a fixpoint unfolded with the wrong polarity is the
    /// way an inhabited schema reads empty.
    #[test]
    fn an_emptiness_is_refused_by_every_boundary_value(a in recursive_schema()) {
        let pool = const_pool();
        let defs = fixpoint_defs();
        if a.is_empty_under(&defs) {
            let schema = unfold_for_oracle(&a, &defs, ORACLE_UNFOLDS);
            for value in &boundary_values(&[&schema]) {
                prop_assert!(
                    !member_full(&schema, value, &pool),
                    "{:?} is a member of {:?}, which is decided empty",
                    value, a
                );
            }
        }
    }
}

/// Two chains, spelled the two ways a reader writes one: the reference around
/// the union (`chain = None | {"a": chain}`) and inside it, the `TypedDict`
/// spelling (`Node = {"a": Node | None}`). The key is one the universe names
/// (`NAMES`), since a value's keys are static.
fn chain_defs() -> Vec<Schema> {
    let link = |schema: Schema| Schema::KeyedMap {
        fields: vec![Field {
            name: "a".into(),
            schema,
            required: true,
        }]
        .into(),
        defaults: Vec::new().into(),
    };
    vec![
        union(Schema::NoneType, link(Schema::Ref(DefIx::new(0)))),
        link(union(Schema::Ref(DefIx::new(1)), Schema::NoneType)),
    ]
}

/// A record a chain is met with: `None`, a scalar, a chain, a closed record of
/// the chain's key and one optional key, or a union of two of them.
fn chain_record() -> impl Strategy<Value = Schema> {
    let leaf = prop_oneof![
        Just(Schema::NoneType),
        Just(Schema::Int),
        Just(Schema::Str),
        Just(Schema::Ref(DefIx::new(0))),
        Just(Schema::Ref(DefIx::new(1))),
    ];
    leaf.prop_recursive(3, 12, 2, |inner| {
        prop_oneof![
            (inner.clone(), proptest::option::of(inner.clone())).prop_map(|(next, extra)| {
                let mut fields = vec![Field {
                    name: "a".into(),
                    schema: next,
                    required: true,
                }];
                fields.extend(extra.map(|schema| Field {
                    name: "b".into(),
                    schema,
                    required: false,
                }));
                Schema::KeyedMap {
                    fields: fields.into(),
                    defaults: Vec::new().into(),
                }
            }),
            (inner.clone(), inner).prop_map(|(a, b)| union(a, b)),
        ]
    })
}

proptest! {
    // THEORY: two-fixpoints-one-procedure
    /// A meet with a reference answers as the values of the universe do.
    ///
    /// The rules unfold a reference into the meet it is a member of, under a
    /// goal of their own, and read the goal met again as empty. Both answers
    /// are claims about values: an empty meet holds none of them, and an
    /// inhabited one holds one the universe names, since every value of a
    /// chain this deep is in it.
    #[test]
    fn a_meet_with_a_reference_answers_as_its_values_do(
        reference in 0..2usize,
        other in chain_record(),
    ) {
        let pool = const_pool();
        let defs = chain_defs();
        let meet = Schema::Intersection(vec![Schema::Ref(DefIx::new(reference)), other].into());
        let verdict = meet.verdict_under_defs(&defs);
        let schema = unfold_for_oracle(&meet, &defs, ORACLE_UNFOLDS);
        let mut members = boundary_values(&[&schema])
            .into_iter()
            .filter(|value| member_full(&schema, value, &pool));
        match verdict {
            Verdict::Empty => prop_assert!(
                members.next().is_none(),
                "{:?} is decided empty and holds {:?}",
                meet, members.next()
            ),
            Verdict::Inhabited => prop_assert!(
                members.next().is_some(),
                "{:?} is decided inhabited and the universe holds none of it",
                meet
            ),
            Verdict::Unknown => {}
        }
    }
}

/// Operand `i` is the integer `i - 2`, ordered as the integers are.
struct SmallIntegers;

impl SmallIntegers {
    const POOL: [Obj; 6] = [
        Obj::Int(-2),
        Obj::Int(-1),
        Obj::Int(0),
        Obj::Int(1),
        Obj::Int(2),
        Obj::Int(3),
    ];

    fn value(index: OperandIx) -> Option<i64> {
        match Self::POOL.get(index.get()) {
            Some(Obj::Int(value)) => Some(*value),
            _ => None,
        }
    }
}

impl Constants for SmallIntegers {
    fn operand(&self, index: OperandIx) -> Option<Operand> {
        Self::value(index).map(Operand::Integer)
    }
}

impl LeafRelations for SmallIntegers {
    fn leaf_subtype(&self, _: &Schema, _: &Schema) -> Option<bool> {
        None
    }
    fn operand_kind(&self, index: OperandIx) -> Option<Kind> {
        Self::value(index).map(|_| Kind::Int)
    }
    fn compare(&self, a: OperandIx, b: OperandIx) -> Option<core::cmp::Ordering> {
        Some(Self::value(a)?.cmp(&Self::value(b)?))
    }
    fn no_int_between(
        &self,
        lo: OperandIx,
        lo_strict: bool,
        hi: OperandIx,
        hi_strict: bool,
    ) -> Option<bool> {
        let least = Self::value(lo)? + i64::from(lo_strict);
        Some(least > Self::value(hi)? - i64::from(hi_strict))
    }
}

/// A union of the scalar kinds, each left out, held whole or held under bounds, or the
/// complement of one that holds each kind whole: at most one refinement of a kind.
fn a_union_of_scalar_kinds() -> impl Strategy<Value = Schema> {
    let at = || (0..SmallIntegers::POOL.len()).prop_map(OperandIx::new);
    let order = prop_oneof![
        at().prop_map(Constraint::Ge),
        at().prop_map(Constraint::Gt),
        at().prop_map(Constraint::Le),
        at().prop_map(Constraint::Lt),
    ];
    let bounds = |of: BoxedStrategy<Constraint>| proptest::collection::vec(of, 1..3);
    let part = move |atom: Schema, of: BoxedStrategy<Constraint>| {
        let whole = atom.clone();
        prop_oneof![
            2 => Just(None),
            1 => Just(Some(whole)),
            3 => bounds(of).prop_map(move |of| Some(Schema::refine(atom.clone(), of))),
        ]
    };
    let numbers = order.boxed();
    let lengths = a_length_bound().boxed();
    let held = (
        prop_oneof![Just(None), Just(Some(Schema::NoneType))],
        part(Schema::Bool, numbers.clone()),
        part(Schema::Int, numbers.clone()),
        part(Schema::Float, numbers),
        part(Schema::Str, lengths.clone()),
        part(Schema::Bytes, lengths),
    )
        .prop_map(|(none, bools, integers, floats, texts, bytes)| {
            let held = [none, bools, integers, floats, texts, bytes];
            Schema::Union(held.into_iter().flatten().collect())
        });
    let left_out = proptest::sample::subsequence(
        vec![
            Schema::NoneType,
            Schema::Bool,
            Schema::Int,
            Schema::Float,
            Schema::Str,
            Schema::Bytes,
        ],
        0..3,
    )
    .prop_map(|kinds| not(Schema::Union(kinds.into())));
    prop_oneof![3 => held, 1 => left_out]
}

/// The values a meet of [`a_union_of_scalar_kinds`] is told from another at: the numbers
/// past every bound by a period of any step, the halves between them, a text and bytes of
/// each length past every bound, and one value of no scalar kind.
fn a_value_of_each_scalar_part() -> Vec<Obj> {
    [
        Obj::List(vec![]),
        Obj::None,
        Obj::Bool(false),
        Obj::Bool(true),
    ]
    .into_iter()
    .chain((-9..=9).map(Obj::Int))
    .chain((-18..=18).map(|halves| Obj::Float(f64::from(halves) / 2.0)))
    .chain(SIZED.into_iter().map(Obj::Str))
    .chain((0..SIZED.len()).map(Obj::Bytes))
    .collect()
}

proptest! {
    // THEORY: kinds-decompose-emptiness, a-refinement-narrows-its-base
    /// A meet of unions of scalar kinds is read inhabited only where a plain value is in
    /// it and empty only where none is, and one a plain integer is in is read inhabited,
    /// however many unions the meet holds. One member steps, as two steps on one base are
    /// left to the sets.
    #[test]
    fn a_meet_of_unions_of_scalars_answers_as_its_plain_values_do(
        members in proptest::collection::vec(a_union_of_scalar_kinds(), 1..6),
        step in proptest::option::of(3..SmallIntegers::POOL.len()),
    ) {
        let stepped = step.map(|step| {
            let by = vec![Constraint::MultipleOf(OperandIx::new(step))];
            let each = [Schema::Int, Schema::Float].map(|kind| Schema::refine(kind, by.clone()));
            Schema::Union(each.into_iter().collect())
        });
        let meet = Schema::Intersection(members.into_iter().chain(stepped).collect());
        let mut held = a_value_of_each_scalar_part();
        held.retain(|value| member_full(&meet, value, &SmallIntegers::POOL));
        let verdict = meet.verdict_under(&SmallIntegers);
        match verdict {
            Verdict::Empty => prop_assert!(held.is_empty(), "{meet:?} holds {held:?}"),
            Verdict::Inhabited => prop_assert!(!held.is_empty(), "{meet:?} holds no value"),
            Verdict::Unknown => prop_assert!(
                !held.iter().any(|value| matches!(value, Obj::Int(_))),
                "{meet:?} is left open and holds {held:?}"
            ),
        }
    }
}

proptest! {
    /// A schema read as inhabited without a descent has a value, and the
    /// corpus holds it.
    ///
    /// Every refutation is read against the subject's own emptiness, at every
    /// level of one, so the shapes whose inhabitance is their own form answer
    /// without the descent the general fold takes: a scalar atom, a container
    /// that admits an empty one, a union with such a member. A record whose
    /// required fields each show one shows its own
    /// ([`Schema::shows_a_value`]). That reading is a
    /// *claim about values*, and the claim is checked against values rather
    /// than against the other reading -- the fold is conservative where this is
    /// exact (an empty closed record holds the empty mapping and the fold
    /// declines to say so), so agreement between the two would be the weaker
    /// property and would fail for the wrong reason.
    ///
    /// Over the generator the value corpus can decide, since the claim is
    /// checked by finding a value: an `Instance` is a class the corpus does not
    /// model, and a property that cannot look for a witness cannot make this
    /// claim.
    #[test]
    fn a_shallow_reading_of_a_value_names_one(a in decidable_schema()) {
        prop_assert!(a.shows_a_value() || !a.holds_a_value_shallowly());
        if a.shows_a_value() {
            let pool = const_pool();
            prop_assert!(
                boundary_values(&[&a])
                    .iter()
                    .any(|value| member_full(&a, value, &pool)),
                "no value of the corpus is in a schema read as inhabited: {:?}", a
            );
            prop_assert_ne!(
                a.verdict(),
                Verdict::Empty,
                "the fold proves empty a schema read as inhabited: {:?}", a
            );
        }
    }

    /// A refutation about a part with no value is not one, whatever the part
    /// is compared against.
    ///
    /// The laws below draw their two schemas independently, so the shape this
    /// one is about -- a part with no value, inside a container, against the
    /// same container over something that part is not below -- is a
    /// coincidence they wait for, and waited many reports for. It is named
    /// here instead: whatever the other schema is, the subject denotes the
    /// *empty* container and nothing else, the supertype holds that container
    /// too, and the inclusion holds. A rule may decline it; no rule may refute
    /// it.
    #[test]
    fn a_refutation_about_a_part_with_no_value_is_not_one(
        part in without_a_value(),
        other in shaped_schema(),
        carrier in 0usize..4,
    ) {
        let wrap = carriers();
        let Some(wrap) = wrap.get(carrier) else {
            return Err(TestCaseError::reject("the carrier table is shorter than the draw"));
        };
        let (sub, sup) = (wrap(part.clone()), wrap(other.clone()));
        let budget = crate::decision::Budget::new(DECISION_BUDGET);
        prop_assert_ne!(
            sub.subtype_relation(&sup, &CorpusOracle, &[], &budget),
            Relation::Fails,
            "a container of a part with no value is the empty container, which {:?} holds: {:?}",
            other,
            part
        );
    }

    /// A refuted relation is a claim, and the sets are the second opinion.
    ///
    /// The three-valued answer distinguishes a rule that *refutes* the
    /// inclusion from one that declines to decide it, which is only worth
    /// anything if the refutations are true. The descriptor decides the same
    /// question a different way, so where it says the inclusion holds, no rule
    /// may say it fails: one of the two would be wrong, and the rules are the
    /// half that just gained a way to be.
    #[test]
    fn a_refuted_inclusion_is_not_one_the_sets_decide(a in schema(), b in schema()) {
        let budget = crate::decision::Budget::new(DECISION_BUDGET);
        if a.subtype_relation(&b, &NoLeafRelations, &[], &budget) == Relation::Fails {
            prop_assert!(
                a.descriptor_contained_in(&b, &NoLeafRelations, &[]) != Relation::Holds,
                "the rules refuted {a:?} <= {b:?} and the sets decide it holds"
            );
        }
    }

    // THEORY: the-descriptor
    /// Two spellings of one difference never give two different answers.
    ///
    /// `a ∧ ¬(b ∨ c)` and `a ∧ ¬b ∧ ¬c` are one set, by De Morgan. Every law
    /// above that touches the pair reads them against *values*, where the two
    /// are indistinguishable by construction; this reads the verdict, which is
    /// what a caller asking whether the difference is empty receives.
    ///
    /// **Equality of the two verdicts is not the law, and the reason is worth
    /// stating.** `Unknown` is a refusal, the two spellings reach the width
    /// bound through different intermediates, and the constructors fold one of
    /// them further -- `a ∧ ¬a ∧ ¬c` is `nothing` where `a ∧ ¬(a ∨ c)` is a
    /// term the sets have to decide. So one spelling deciding where the other
    /// declines is the bound and the folds, not a disagreement. What no
    /// spelling may do is *contradict* another: one proving the difference
    /// empty while another proves it inhabited would make at least one of them
    /// a wrong answer, and both are answers a caller acts on.
    ///
    /// The shapes where one spelling is the harder one by construction are rows
    /// of `tests/test_completeness_ledger.py` rather than draws, because a
    /// decided relation is a claim about a named pair.
    #[test]
    fn the_verdict_is_stable_under_de_morgan(
        a in decidable_schema(),
        b in decidable_schema(),
        c in decidable_schema(),
    ) {
        let joined = Schema::meet([
            a.clone(),
            Schema::union([b.clone(), c.clone()]).complement(),
        ]);
        let spelled = Schema::meet([a, b.complement(), c.complement()]);
        prop_assert!(
            !matches!(
                (joined.verdict(), spelled.verdict()),
                (Verdict::Empty, Verdict::Inhabited) | (Verdict::Inhabited, Verdict::Empty)
            ),
            "one set, two spellings, two answers: {:?} says {:?} and {:?} says {:?}",
            joined,
            joined.verdict(),
            spelled,
            spelled.verdict()
        );
    }

    /// Inclusion is transitive wherever the rules decide it.
    ///
    /// Inclusion is a preorder in the model -- it is set containment -- so two
    /// proofs must never meet a refutation. That is a property of *three*
    /// schemas, and a law drawing two cannot state it: the folds that carry a
    /// refutation up are exactly where a wrong one would enter, and each of
    /// them is antisymmetric and agrees with equality while still admitting a
    /// cycle. The order over the integer sets is one such fold, and a cycle
    /// there shows in a sort of guards and in no pair.
    ///
    /// Only the decided corners are asserted. A decline says nothing, so a
    /// pair the rules leave unknown constrains nothing here.
    #[test]
    fn inclusion_is_transitive_where_the_rules_decide_it(
        a in shaped_schema(),
        b in shaped_schema(),
        c in shaped_schema(),
    ) {
        let oracle = CorpusOracle;
        let relation = |x: &Schema, y: &Schema| {
            let budget = crate::decision::Budget::new(DECISION_BUDGET);
            x.subtype_relation(y, &oracle, &[], &budget)
        };
        if relation(&a, &b) == Relation::Holds && relation(&b, &c) == Relation::Holds {
            prop_assert_ne!(
                relation(&a, &c),
                Relation::Fails,
                "{:?} <= {:?} <= {:?} and the pair at the ends is refuted",
                a, b, c
            );
        }
        // And the same of the two proofs an equivalence is made of.
        if a.is_equivalent_under(&b, &oracle, &[]) && b.is_equivalent_under(&c, &oracle, &[]) {
            prop_assert_ne!(
                relation(&a, &c),
                Relation::Fails,
                "{:?} and {:?} are each equivalent to {:?} and the pair is refuted",
                a, c, b
            );
        }
    }

    // THEORY: semantic-subtyping, an-exhaustible-procedure-is-searched
    /// The same claim where the two deciders can look something up.
    ///
    /// An oracle is the only place the core learns about Python -- a class's
    /// derivation and kind, a constant's value -- and both deciders read it.
    /// Two readings of one oracle that contradict each other is the defect this
    /// pair of properties exists for, and it is unreachable while neither
    /// decider can look anything up.
    #[test]
    fn the_two_deciders_agree_under_an_oracle(a in shaped_schema(), b in shaped_schema()) {
        let oracle = CorpusOracle;
        let budget = crate::decision::Budget::new(DECISION_BUDGET);
        let rules = a.subtype_relation(&b, &oracle, &[], &budget);
        let sets = a.descriptor_contained_in(&b, &oracle, &[]);
        if rules == Relation::Fails {
            prop_assert!(
                sets != Relation::Holds,
                "the rules refuted {a:?} <= {b:?} and the sets decide it holds"
            );
        }
        if sets == Relation::Fails {
            prop_assert!(
                rules != Relation::Holds,
                "the sets refuted {a:?} <= {b:?} and the rules prove it holds"
            );
        }
    }

    /// The claim the other decider makes, held the same way.
    ///
    /// The descriptor refutes an inclusion by proving the difference holds a
    /// value, and that value is in the subject and outside the other schema.
    /// No rule may prove the inclusion over it: as above, one of the two would
    /// be wrong, and this is the direction that opened when the descriptor
    /// started answering in three values rather than two.
    #[test]
    fn an_inclusion_the_sets_refute_is_not_one_the_rules_prove(
        a in shaped_schema(),
        b in shaped_schema(),
    ) {
        if a.descriptor_contained_in(&b, &NoLeafRelations, &[]) == Relation::Fails {
            let budget = crate::decision::Budget::new(DECISION_BUDGET);
            prop_assert!(
                a.subtype_relation(&b, &NoLeafRelations, &[], &budget) != Relation::Holds,
                "the sets refuted {a:?} <= {b:?} and the rules prove it holds"
            );
        }
    }

    // THEORY: a-class-is-what-can-be-read
    /// A refutation about a class met with a record stands on a direct
    /// instance the class permits.
    ///
    /// Every supertype here is one a direct instance of the class is outside
    /// of -- a kind, another class, a union of kinds -- so a refutation is a
    /// claim that the meet holds a direct instance, which is the value the class
    /// assumption licenses. The instance has to carry the record: each
    /// attribute holding a value, where the attribute admits one and the class
    /// lets the instance hold any. Both deciders are asked, because both read
    /// what the class carries and either could stop reading it.
    #[test]
    fn a_refutation_about_a_class_and_its_record_stands_on_an_instance_it_permits(
        (class, fields) in class_with_record(),
        other in prop_oneof![
            Just(Schema::Int),
            Just(Schema::Str),
            Just(Schema::union([Schema::Int, Schema::Str])),
            (0usize..5).prop_map(|i| Schema::Instance(ClassIx::new(i))),
        ],
    ) {
        let subject = Schema::meet([
            Schema::Instance(ClassIx::new(class)),
            Schema::attr_record(fields.clone()),
        ]);
        let budget = crate::decision::Budget::new(DECISION_BUDGET);
        let answers = [
            ("rules", subject.subtype_relation(&other, &CorpusOracle, &[], &budget)),
            ("sets", subject.descriptor_contained_in(&other, &CorpusOracle, &[])),
        ];
        let permitted = fields.iter().all(|field| {
            corpus_carries(class, &field.name) && !matches!(field.schema, Schema::Nothing)
        });
        for (decider, answer) in answers {
            prop_assert!(
                answer != Relation::Fails || permitted,
                "the {decider} refuted {subject:?} <= {other:?}, and no direct instance of \
                 class {class} carries that record"
            );
        }
    }

    /// And the other direction of the same claim: a proof stays a proof.
    ///
    /// Every relation the rules prove must still be one the public relation
    /// reports, so the three values cannot have quietly narrowed what is
    /// decided.
    #[test]
    fn a_proven_inclusion_is_the_relation_the_boundary_reports(
        a in schema(),
        b in schema(),
    ) {
        let budget = crate::decision::Budget::new(DECISION_BUDGET);
        if a.subtype_relation(&b, &NoLeafRelations, &[], &budget) == Relation::Holds {
            prop_assert!(a.is_subtype_of(&b));
        }
    }
}

/// Every way of assigning each branch to one of `arity` positions, as a
/// digit string: the `2^|N|` subsets [FCB08, Lem. 6.5] states over the negative
/// atoms of a clause, generalized to `k^|N|` at arity `k`.
fn assignments(count: usize, arity: usize) -> impl Iterator<Item = Vec<usize>> {
    (0..arity.pow(u32::try_from(count).unwrap_or(0))).map(move |mut code| {
        (0..count)
            .map(|_| {
                let digit = code % arity;
                code /= arity;
                digit
            })
            .collect()
    })
}

/// A meet of the subject's component at `position` with the negation of that
/// component of every branch the assignment sends there: the clause the lemma
/// reads for emptiness on one side of the product.
fn side_clause(
    component: &Schema,
    branches: &[Vec<Schema>],
    assignment: &[usize],
    position: usize,
) -> Schema {
    let mut members = vec![component.clone()];
    for (branch, &sent_to) in branches.iter().zip(assignment) {
        if sent_to == position {
            members.push(not(branch[position].clone()));
        }
    }
    intersection_of(members)
}

/// A meet written as one node, so the emptiness asked of it is the scalar
/// fragment's exact reading and not a fold over pairs.
fn intersection_of(members: Vec<Schema>) -> Schema {
    Schema::Intersection(members.into())
}

/// The product lemma [FCB08, Lem. 6.5], as the paper states it for pairs:
///
/// ```text
/// t1 × t2 <= ⋁_{i∈N} (s1ᵢ × s2ᵢ)
///   iff  ∀ N' ⊆ N.  t1 ∧ ⋀_{i∈N'} ¬s1ᵢ = ∅   or   t2 ∧ ⋀_{i∈N∖N'} ¬s2ᵢ = ∅
/// ```
///
/// and applied at any fixed arity the way the proof of [Cas23, Lem. 4.7]
/// generalizes [Cas23, (2)] to arity `n` [Cas23, App. C.1], over every mapping
/// of the branches to positions [Cas23, App. D], each of which has some
/// position whose clause is empty. Each clause's emptiness is asked of the scalar fragment,
/// where it is exact, so the value this returns is the relation itself and
/// not an approximation of it.
fn lemma_6_5(components: &[Schema], branches: &[Vec<Schema>]) -> bool {
    assignments(branches.len(), components.len()).all(|assignment| {
        (0..components.len()).any(|position| {
            side_clause(&components[position], branches, &assignment, position).is_empty()
        })
    })
}

/// A branch of the same arity as the subject, over the scalar fragment.
fn scalar_pair() -> impl Strategy<Value = Vec<Schema>> {
    (scalar_schema(), scalar_schema()).prop_map(|(a, b)| vec![a, b])
}

/// Branches that cover `subject` only taken together: one per member of the
/// union at `position`, with the other components as they are.
///
/// A random union of products rarely covers a random product, so a property
/// drawn from both alone asks the rule about refutations and declines and
/// seldom about the split it exists for. These are the splits: the lemma
/// holds of every one, and a rule that stopped narrowing declines them.
fn covering_split(subject: &[Schema], position: usize) -> Vec<Vec<Schema>> {
    let members: Vec<Schema> = match &subject[position] {
        Schema::Union(members) => members.iter().cloned().collect(),
        other => vec![other.clone()],
    };
    members
        .into_iter()
        .map(|member| {
            let mut branch = subject.to_vec();
            branch[position] = member;
            branch
        })
        .collect()
}

/// A product whose components are unions of scalar atoms, so a split has
/// branches to be made of.
fn union_product(arity: usize) -> impl Strategy<Value = Vec<Schema>> {
    proptest::collection::vec(
        proptest::collection::vec(scalar_schema(), 1..4).prop_map(union_of),
        arity,
    )
}

/// A union written as one node over the members, which is what a split reads.
fn union_of(members: Vec<Schema>) -> Schema {
    Schema::Union(members.into())
}

/// The same at three positions, which is the fixed component count the rule
/// generalizes to and the pair cannot show.
fn scalar_triple() -> impl Strategy<Value = Vec<Schema>> {
    (scalar_schema(), scalar_schema(), scalar_schema()).prop_map(|(a, b, c)| vec![a, b, c])
}

/// Two definitions drawn from the structural fragment, each with a reference
/// under a container so the body is guarded. A reference names either
/// definition, so a pair draws self-recursion, mutual recursion -- each
/// reaching the other -- or one of each.
///
/// The fixed pair in [`fixpoint_defs`] is two shapes; the fixpoint laws are
/// about every recursive definition a caller can write, so the bodies are
/// drawn: a leaf beside a list, a tuple or an optional field over a
/// reference, with the reference optionally under a complement, which is the
/// shape the polarity cut is for. The leaf is drawn from the buildable
/// fragment -- what a caller writes -- since the equivalence below is a
/// promise the pages make to a caller, and a body holding a refinement the
/// frontend refuses is one no caller can observe the promise on.
pub(crate) fn drawn_defs() -> impl Strategy<Value = Vec<Schema>> {
    let guarded = || {
        (buildable_schema(), 0usize..4, 0usize..2).prop_map(|(leaf, shape, target)| {
            let reference = Schema::Ref(DefIx::new(target));
            let guard = match shape {
                0 => Schema::list(SeqShape::homogeneous(reference)),
                1 => Schema::tuple(SeqShape::fixed([Schema::Int, reference])),
                2 => Schema::record(
                    vec![Field {
                        name: "n".into(),
                        schema: reference,
                        required: false,
                    }],
                    Openness::Closed,
                ),
                _ => Schema::list(SeqShape::homogeneous(not(reference))),
            };
            union(leaf, guard)
        })
    };
    (guarded(), guarded()).prop_map(|(a, b)| vec![a, b])
}

/// The universe a pair over drawn definitions is read over, and the two
/// schemas that read it.
///
/// The values are drawn from each side's unfolding at [`ORACLE_UNFOLDS`] and
/// read at one unfolding more than the deepest of them nests. The depth the
/// values were drawn at does not bound them: a reference cut under a
/// complement reads as the top, whose edges are any value of the pool, and the
/// second pass of [`boundary_values`] wraps the deep ones again. What bounds
/// the cut is the value: a reference at the top of a schema costs an unfolding
/// and no container, and every reference a drawn body holds sits under one, so
/// the reference a reading cuts at `n` unfoldings is under `n` containers, and
/// a value nested fewer deep never reaches it. Both sides then read every
/// value of the universe exactly, however many unfoldings one of them spends
/// before the other.
fn drawn_reading(a: &Schema, b: &Schema, defs: &[Schema]) -> (Vec<Obj>, Schema, Schema) {
    let values = boundary_values(&[
        &unfold_for_oracle(a, defs, ORACLE_UNFOLDS),
        &unfold_for_oracle(b, defs, ORACLE_UNFOLDS),
    ]);
    let unfolds = 1 + values.iter().map(nesting).max().unwrap_or(0);
    let read = |schema: &Schema| unfold_for_oracle(schema, defs, unfolds);
    (values, read(a), read(b))
}

/// How many containers a value nests: none for a scalar, and a mapping's keys
/// are names rather than values.
fn nesting(value: &Obj) -> usize {
    match value {
        Obj::List(items) | Obj::Tuple(items) | Obj::Set(items) | Obj::FrozenSet(items) => {
            1 + items.iter().map(nesting).max().unwrap_or(0)
        }
        Obj::Map(entries) => {
            1 + entries
                .iter()
                .map(|(_, item)| nesting(item))
                .max()
                .unwrap_or(0)
        }
        Obj::Copy(_, storage) => nesting(storage),
        _ => 0,
    }
}

/// A value one side's unfolding reaches is read by the other side's.
///
/// `list[bool, D1]` against `D0`, where `D0 = {"b": ¬bytes} | list[D1]` and
/// `D1 = list[None] | bytes | bool | list[D1]`, is an inclusion: both elements
/// are values of `D1`, so the list is one of `list[D1]`. The reference `D0`
/// costs the oracle an unfolding the subject's `D1` does not, so read at one
/// depth a list of `D1` nested as deep as the subject's unfolding reaches is
/// one the other side's unfolding has cut to nothing -- a counterexample of
/// the oracle's making.
#[test]
fn a_value_one_unfolding_reaches_is_read_by_the_other() {
    let d1 = Schema::Ref(DefIx::new(1));
    let defs = vec![
        union(
            Schema::record(
                vec![Field {
                    name: "b".into(),
                    schema: not(Schema::Bytes),
                    required: true,
                }],
                Openness::Closed,
            ),
            Schema::list(SeqShape::homogeneous(d1.clone())),
        ),
        union(
            union(
                Schema::list(SeqShape::homogeneous(Schema::NoneType)),
                union(Schema::Bytes, Schema::Bool),
            ),
            Schema::list(SeqShape::homogeneous(d1.clone())),
        ),
    ];
    let a = Schema::list(SeqShape::fixed([Schema::Bool, d1]));
    let b = Schema::Ref(DefIx::new(0));
    // The premise the law carries: a pair that is not proved asserts nothing.
    assert!(
        a.is_subtype_of_under(&b, &NoLeafRelations, &defs),
        "the pair is not proved"
    );
    let pool = const_pool();
    let (values, subject, other) = drawn_reading(&a, &b, &defs);
    let counterexample = values
        .iter()
        .find(|value| member_full(&subject, value, &pool) && !member_full(&other, value, &pool));
    assert!(
        counterexample.is_none(),
        "{counterexample:?} is in the subject and outside the other side"
    );
}

/// A value nested deeper than the unfolding it was drawn from is read at its
/// own depth.
///
/// `list[list[None, tuple[bool, str]], D1]` against `D0`, where
/// `D0 = set[Any] | list[D1]` and `D1 = list[float >= 1] | list[¬D1]`, is an
/// inclusion: the first element is a list of two values that are not lists,
/// so one of `list[¬D1]`, and the second is a `D1`. The complement in `D1`
/// reads the reference it cuts as the top, whose edges are the pool's deepest
/// lists, so the universe holds a list of `D1` nested seven deep. Read at the
/// depth the values were drawn at, `D0` spends an unfolding before it reaches
/// `D1` and so cuts at a different list from the subject, and the two readings
/// part on a value of both.
#[test]
fn a_value_deeper_than_its_unfolding_is_read_at_its_depth() {
    let d1 = Schema::Ref(DefIx::new(1));
    let defs = vec![
        union(
            Schema::set(Schema::Anything(Spelling::Any)),
            Schema::list(SeqShape::homogeneous(d1.clone())),
        ),
        union(
            Schema::list(SeqShape::homogeneous(Schema::Refine {
                base: Arc::new(Schema::Float),
                constraints: vec![Constraint::Ge(OperandIx::new(1))].into(),
            })),
            Schema::list(SeqShape::homogeneous(not(d1.clone()))),
        ),
    ];
    let pair = Schema::tuple(SeqShape::fixed([Schema::Bool, Schema::Str]));
    let a = Schema::list(SeqShape::fixed([
        Schema::list(SeqShape::fixed([Schema::NoneType, pair])),
        d1,
    ]));
    let b = Schema::Ref(DefIx::new(0));
    // The premise the law carries: a pair that is not proved asserts nothing.
    assert!(
        a.is_subtype_of_under(&b, &NoLeafRelations, &defs),
        "the pair is not proved"
    );
    let pool = const_pool();
    let (values, subject, other) = drawn_reading(&a, &b, &defs);
    let counterexample = values
        .iter()
        .find(|value| member_full(&subject, value, &pool) && !member_full(&other, value, &pool));
    assert!(
        counterexample.is_none(),
        "{counterexample:?} is in the subject and outside the other side"
    );
}

proptest! {
    #![proptest_config(ProptestConfig {
        max_shrink_time: 2_000,
        ..ProptestConfig::default()
    })]

    // THEORY: a-cut-reference-proves
    /// The polarity cut widens a difference and never narrows it.
    ///
    /// A reference read positively is cut to the top and one read under a
    /// complement to the bottom, so the schema a lowering reads on the
    /// subject's side contains the real one and the schema it reads on the
    /// other side is contained by it: `self⁺ ⊇ self` and `other⁻ ⊆ other`,
    /// which together give `self⁺ ∧ ¬other⁻ ⊇ self ∧ ¬other`. That containment
    /// is what makes an empty cut difference a proof of the inclusion, and it
    /// is held here on values rather than on the one pair that showed it: the
    /// oracle reads the real set six unfoldings deep, which is deeper than any
    /// value of the universe, and the cut set one unfolding deep, as the
    /// descriptor does.
    #[test]
    fn a_cut_reference_widens_the_subject_and_narrows_the_other(
        a in recursive_schema(),
        b in recursive_schema(),
    ) {
        let pool = const_pool();
        let defs = fixpoint_defs();
        let real_a = unfold_for_oracle(&a, &defs, ORACLE_UNFOLDS);
        let real_b = unfold_for_oracle(&b, &defs, ORACLE_UNFOLDS);
        let wide = a.unfolded(&defs, crate::descr::lower::UNFOLDS, Polarity::Widen);
        let narrow = b.unfolded(&defs, crate::descr::lower::UNFOLDS, Polarity::Narrow);
        prop_assert!(!wide.has_reference() && !narrow.has_reference(), "the cut leaves a reference");
        for value in &boundary_values(&[&real_a, &real_b]) {
            if member_full(&real_a, value, &pool) {
                prop_assert!(
                    member_full(&wide, value, &pool),
                    "{value:?} is in {a:?} and outside its widening"
                );
            }
            if member_full(&narrow, value, &pool) {
                prop_assert!(
                    member_full(&real_b, value, &pool),
                    "{value:?} is in the narrowing of {b:?} and outside it"
                );
            }
        }
    }

    /// The order on schemas is total and agrees with their equality: what a
    /// union or a meet sorts its members by, and what its dedup reads as one
    /// member, are the same relation, nested payloads included.
    #[test]
    fn the_order_on_schemas_is_total_and_agrees_with_equality(
        a in recursive_schema(),
        b in recursive_schema(),
        c in recursive_schema(),
    ) {
        use core::cmp::Ordering;
        prop_assert_eq!(a.cmp(&b) == Ordering::Equal, a == b);
        prop_assert_eq!(a.cmp(&b), b.cmp(&a).reverse());
        prop_assert_eq!(a.cmp(&a.clone()), Ordering::Equal);
        if a <= b && b <= c {
            prop_assert!(a <= c, "{a:?} <= {b:?} <= {c:?}");
        }
    }

    // THEORY: a-cut-reference-proves
    /// An unfolding that shares one copy of a body a level is the unfolding
    /// that copies it at every reference.
    ///
    /// What a reference unfolds to depends on its definition, the unfoldings
    /// left and the polarity alone, so building it once for each and handing
    /// every reference that one handle changes the tree's sharing and not the
    /// tree: the two are equal as schemas, at the depths the readings unfold
    /// to and on both sides of the cut. The schema is `a | ~b`, so one
    /// definition is met at both polarities with the same unfoldings left,
    /// which a body shared across polarities would confuse.
    #[test]
    fn an_unfolding_that_shares_its_bodies_is_the_one_that_copies_them(
        a in recursive_schema(),
        b in recursive_schema(),
        unfolds in 0..=crate::descr::lower::UNFOLDS + 1,
        narrow in any::<bool>(),
    ) {
        fn copying(schema: &Schema, defs: &[Schema], unfolds: u32, polarity: Polarity) -> Schema {
            let cut = || match polarity {
                Polarity::Widen => Schema::ANYTHING,
                Polarity::Narrow => Schema::Nothing,
            };
            match schema {
                Schema::Ref(index) => match defs.get(index.get()) {
                    Some(body) if unfolds > 0 => copying(body, defs, unfolds - 1, polarity),
                    _ => cut(),
                },
                Schema::SelfRef(_) => cut(),
                Schema::Complement(inner) => Schema::Complement(Arc::new(copying(
                    inner,
                    defs,
                    unfolds,
                    polarity.flipped(),
                ))),
                other => other.map_children(&|child| copying(child, defs, unfolds, polarity)),
            }
        }
        let defs = fixpoint_defs();
        let polarity = if narrow { Polarity::Narrow } else { Polarity::Widen };
        let both = union(a, not(b));
        prop_assert_eq!(
            both.unfolded(&defs, unfolds, polarity),
            copying(&both, &defs, unfolds, polarity)
        );
    }

    // THEORY: a-cut-reference-proves
    /// The difference cut the other way lies inside the real one.
    ///
    /// The subject narrowed is below the subject and the supertype widened is
    /// above the supertype, so a value of the one outside the other is a value of
    /// the real difference, which is what lets the reading refute at a kind a
    /// cut reaches. Held on values for the reason the law above is.
    #[test]
    fn a_narrowed_difference_lies_inside_the_real_one(
        a in recursive_schema(),
        b in recursive_schema(),
    ) {
        let pool = const_pool();
        let defs = fixpoint_defs();
        let real_a = unfold_for_oracle(&a, &defs, ORACLE_UNFOLDS);
        let real_b = unfold_for_oracle(&b, &defs, ORACLE_UNFOLDS);
        let narrow = a.unfolded(&defs, crate::descr::lower::UNFOLDS, Polarity::Narrow);
        let wide = b.unfolded(&defs, crate::descr::lower::UNFOLDS, Polarity::Widen);
        for value in &boundary_values(&[&real_a, &real_b, &narrow]) {
            if member_full(&narrow, value, &pool) && !member_full(&wide, value, &pool) {
                prop_assert!(
                    member_full(&real_a, value, &pool) && !member_full(&real_b, value, &pool),
                    "{value:?} is in the difference of {a:?} and {b:?} cut the other way and outside the real one"
                );
            }
        }
    }

    // THEORY: a-sequence-splits-across-a-union
    /// The product rule decides exactly what [FCB08, Lem. 6.5] says it decides.
    ///
    /// `Φ` is the backtrack-free form of the lemma's `2^|N|` enumeration, and
    /// the two are held to one answer over drawn products: a fixed pair
    /// against a union of fixed pairs, every component a Boolean combination
    /// of scalar atoms, where emptiness is exact and so the lemma's right-hand
    /// side is the relation itself. Asked of the rules alone, since the public
    /// relation asks the descriptor after them and would decide the pair for
    /// the other reason.
    #[test]
    fn the_product_rule_is_lemma_6_5(
        subject in scalar_pair(),
        branches in proptest::collection::vec(scalar_pair(), 1..4),
    ) {
        let pair = |components: &[Schema]| Schema::tuple(SeqShape::fixed(components.to_vec()));
        let tuple = pair(&subject);
        let split = Schema::union(branches.iter().map(|branch| pair(branch)));
        let budget = crate::decision::Budget::new(DECISION_BUDGET);
        let rules = tuple.subtype_relation(&split, &NoLeafRelations, &[], &budget);
        let lemma = lemma_6_5(&subject, &branches);
        prop_assert_eq!(
            rules.holds(),
            lemma,
            "the rules answer {:?} and the lemma {} for {:?} <= {:?}",
            rules, lemma, tuple, split
        );
    }

    // THEORY: a-sequence-splits-across-a-union
    /// The same at three positions, where the lemma's subsets are the `3^|N|`
    /// assignments of the branches and the rule's narrowing runs per position.
    #[test]
    fn the_product_rule_is_lemma_6_5_at_three_positions(
        subject in scalar_triple(),
        branches in proptest::collection::vec(scalar_triple(), 1..4),
    ) {
        let triple = |components: &[Schema]| Schema::tuple(SeqShape::fixed(components.to_vec()));
        let tuple = triple(&subject);
        let split = Schema::union(branches.iter().map(|branch| triple(branch)));
        let budget = crate::decision::Budget::new(DECISION_BUDGET);
        let rules = tuple.subtype_relation(&split, &NoLeafRelations, &[], &budget);
        let lemma = lemma_6_5(&subject, &branches);
        prop_assert_eq!(rules.holds(), lemma, "{:?} <= {:?}", tuple, split);
    }

    // THEORY: a-sequence-splits-across-a-union
    /// The rule decides every covering split, at two and three positions.
    ///
    /// A subject whose component at some position is a union is covered by
    /// the branches that take one member each, and by no branch alone: the
    /// lemma says the inclusion holds, and the rule must find it through
    /// the narrowing. Held apart from the random rows above because those
    /// draw a split by accident, and a property that catches a dropped
    /// narrowing by accident is one that misses it by accident too.
    #[test]
    fn the_product_rule_decides_every_covering_split(
        arity in 2usize..4,
        subject in union_product(3),
        position in 0usize..3,
    ) {
        let subject: Vec<Schema> = subject.into_iter().take(arity).collect();
        let position = position % arity;
        let branches = covering_split(&subject, position);
        let product = |components: &[Schema]| Schema::tuple(SeqShape::fixed(components.to_vec()));
        let tuple = product(&subject);
        let split = Schema::union(branches.iter().map(|branch| product(branch)));
        prop_assert!(lemma_6_5(&subject, &branches), "the lemma refutes a covering split");
        let budget = crate::decision::Budget::new(DECISION_BUDGET);
        let rules = tuple.subtype_relation(&split, &NoLeafRelations, &[], &budget);
        prop_assert!(rules.holds(), "the rules answer {:?} for {:?} <= {:?}", rules, tuple, split);
    }

    // THEORY: two-fixpoints-one-procedure
    /// The fixpoint laws over definitions the test draws rather than lists.
    ///
    /// The proof direction of both fixpoints at once: an inclusion proved
    /// between two schemas over drawn definitions admits no counterexample
    /// the oracle finds, and an emptiness proved of one is refused by every
    /// boundary value. The definitions are the variable here; the schemas
    /// are the recursive fragment already drawn over the fixed pair.
    #[test]
    fn the_fixpoint_laws_hold_over_drawn_definitions(
        a in recursive_schema(),
        b in recursive_schema(),
        defs in drawn_defs(),
    ) {
        let pool = const_pool();
        let (values, subject, other) = drawn_reading(&a, &b, &defs);
        if a.is_subtype_of_under(&b, &NoLeafRelations, &defs) {
            for value in &values {
                prop_assert!(
                    !member_full(&subject, value, &pool) || member_full(&other, value, &pool),
                    "{value:?} is in {a:?} and not in {b:?} under {defs:?}"
                );
            }
        }
        if a.is_empty_under(&defs) {
            for value in &values {
                prop_assert!(
                    !member_full(&subject, value, &pool),
                    "{value:?} is a member of {a:?}, decided empty under {defs:?}"
                );
            }
        }
    }

    // THEORY: two-fixpoints-one-procedure
    /// A meet holding a union twice -- bare, and inside another member -- beside
    /// a reference is proved empty only where no value is in it.
    ///
    /// The reference opens the meet and its definition's branch `leaf` is one of
    /// the union's, so distributing the union inside the other member brings the
    /// bare copy back beside `leaf`: left in the branch, the copy makes the
    /// branch the meet already open, reached again with no constructor between,
    /// which the reading of a cycle must not take for empty.
    #[test]
    fn a_meet_holding_a_union_twice_is_proved_empty_only_where_it_is(
        leaf in prop_oneof![
            Just(Schema::Int),
            Just(Schema::Str),
            Just(Schema::Float),
            Just(Schema::Bool),
            Just(Schema::Literal(ConstIx::new(0))),
        ],
        other in recursive_schema(),
        beside in recursive_schema(),
    ) {
        let defs = vec![union(leaf.clone(), Schema::list(SeqShape::homogeneous(Schema::Ref(DefIx::new(0)))))];
        let twice = union(leaf, other);
        let meet = Schema::Intersection(
            vec![
                union(Schema::NoneType, intersection(twice.clone(), beside.clone())),
                twice,
                beside,
                Schema::Ref(DefIx::new(0)),
            ]
            .into(),
        );
        if meet.is_empty_under(&defs) {
            let pool = const_pool();
            let (values, subject, _) = drawn_reading(&meet, &meet, &defs);
            for value in &values {
                prop_assert!(
                    !member_full(&subject, value, &pool),
                    "{value:?} is a member of {meet:?}, decided empty under {defs:?}"
                );
            }
        }
    }

    // THEORY: a-reference-denotes-its-definition
    /// A reference and the definition it names are one set, over drawn
    /// definitions, by the deciders and by the values.
    ///
    /// The equirecursive reading: `Ref(i)` denotes what `defs[i]` denotes,
    /// so the two are equivalent in both directions -- which is the
    /// coinductive rule deciding a pair whose one side is the other's
    /// unfolding -- and the oracle, reading both past every value's depth,
    /// admits the same values through either.
    #[test]
    fn a_reference_and_its_definition_are_one_set_over_drawn_definitions(
        defs in drawn_defs(),
        which in 0usize..2,
    ) {
        let pool = const_pool();
        let reference = Schema::Ref(DefIx::new(which));
        let body = defs[which].clone();
        // The corpus oracle, which reads the literals: an oracle that declines
        // every literal question leaves a body holding one undecided, which is
        // a decline of the oracle and not of the reading.
        //
        // A reference and its body are one set in both directions: the
        // reference below its body by the reference arm's unfolding, and the
        // body below the reference member by member -- a plain member through
        // the same arm, a meet member through the meet rule where a member of
        // it is below, and through the unfolding where none is, since the
        // meet is a branch of the definition. Neither direction is ever
        // refuted, of the whole or of any member.
        let forward = reference.subtype_relation_under(&body, &CorpusOracle, &defs);
        let backward = body.subtype_relation_under(&reference, &CorpusOracle, &defs);
        prop_assert!(forward.holds(), "{reference:?} is not decided below its body");
        prop_assert!(
            backward.holds(),
            "the body is not decided below {reference:?} under {defs:?}: {backward:?}"
        );
        let members: Vec<Schema> = match &body {
            Schema::Union(members) => members.iter().cloned().collect(),
            other => vec![other.clone()],
        };
        for member in &members {
            let relation = member.subtype_relation_under(&reference, &CorpusOracle, &defs);
            prop_assert!(relation != Relation::Fails, "{member:?} is refuted below {reference:?}");
        }
        let through_reference = unfold_for_oracle(&reference, &defs, ORACLE_UNFOLDS + 1);
        let through_body = unfold_for_oracle(&body, &defs, ORACLE_UNFOLDS);
        for value in &boundary_values(&[&through_reference, &through_body]) {
            prop_assert_eq!(
                member_full(&through_reference, value, &pool),
                member_full(&through_body, value, &pool),
                "{:?} separates the reference from its body", value
            );
        }
    }
}

/// A record over the three names a split reads, open or closed, its fields
/// drawn over kinds, a union of two, and literals -- constant 3 among them,
/// which is constant 0's value at another index.
fn split_record() -> impl Strategy<Value = Schema> {
    let literal = |index: usize| Schema::Literal(ConstIx::new(index));
    let leaf = prop_oneof![
        Just(Schema::Int),
        Just(Schema::Str),
        Just(Schema::Bool),
        Just(Schema::NoneType),
        Just(Schema::union([Schema::Int, Schema::Str])),
        prop::sample::select(vec![0usize, 1, 3]).prop_map(literal),
        Just(Schema::union([literal(0), literal(1)])),
    ];
    let fields = prop::collection::btree_map(
        prop::sample::select(vec!["a", "b", "c"]),
        (leaf, any::<bool>()),
        0..3,
    );
    (fields, any::<bool>()).prop_map(|(fields, open)| {
        Schema::record(
            fields
                .into_iter()
                .map(|(name, (schema, required))| Field {
                    name: name.into(),
                    schema,
                    required,
                })
                .collect(),
            if open {
                Openness::Open
            } else {
                Openness::Closed
            },
        )
    })
}

/// A record over the names `a`, `b` and `c`, each field required or not, and a
/// clause over `str` keys of a drawn type or none: the spelling a meet's labels
/// are read through, a name's type its field's or its clause's.
type RecordSpelling = (
    std::collections::BTreeMap<&'static str, (Schema, bool)>,
    Option<Schema>,
);

fn record_spelling() -> impl Strategy<Value = RecordSpelling> {
    let literal = |index: usize| Schema::Literal(ConstIx::new(index));
    let leaf = prop_oneof![
        Just(Schema::Int),
        Just(Schema::Str),
        Just(Schema::Bool),
        Just(Schema::NoneType),
        Just(Schema::union([Schema::Int, Schema::Str])),
        // The two constants the oracle and the value pool read alike.
        prop::sample::select(vec![0usize, 1]).prop_map(literal),
    ];
    let fields = prop::collection::btree_map(
        prop::sample::select(vec!["a", "b", "c"]),
        (leaf.clone(), any::<bool>()),
        0..3,
    );
    (fields, prop::option::of(leaf))
}

fn spelled_record((fields, clause): &RecordSpelling) -> Schema {
    Schema::keyed_map(
        fields
            .iter()
            .map(|(name, (schema, required))| Field {
                name: (*name).into(),
                schema: schema.clone(),
                required: *required,
            })
            .collect(),
        clause
            .iter()
            .map(|value| MapClause {
                key: Schema::Str,
                value: value.clone(),
            })
            .collect(),
    )
}

proptest! {
    // THEORY: a-record-splits-across-a-union
    /// A meet of two records, either with a clause, is empty only where no dict
    /// is in both and inhabited only where the dict of its required names is:
    /// each name at a value both records admit under it, through the field of
    /// that name or the clause over its kind, and no other key.
    #[test]
    fn a_meet_of_records_holds_the_dict_of_its_required_names(
        first in record_spelling(),
        second in record_spelling(),
    ) {
        let (x, y) = (spelled_record(&first), spelled_record(&second));
        let meet = Schema::Intersection(vec![x.clone(), y.clone()].into());
        let pool = const_pool();
        match meet.verdict_under(&CorpusOracle) {
            Verdict::Empty => {
                for value in &boundary_values(&[&x, &y]) {
                    prop_assert!(
                        !(member_full(&x, value, &pool) && member_full(&y, value, &pool)),
                        "{:?} is in both of {:?}, decided empty", value, meet
                    );
                }
            }
            Verdict::Inhabited => {
                let admits = |(fields, clause): &RecordSpelling, name: &str, value: &Obj| {
                    match fields.get(name) {
                        Some((schema, _)) => member_full(schema, value, &pool),
                        None => clause
                            .as_ref()
                            .is_some_and(|schema| member_full(schema, value, &pool)),
                    }
                };
                let mut names: Vec<&'static str> = [&first, &second]
                    .iter()
                    .flat_map(|(fields, _)| {
                        fields
                            .iter()
                            .filter(|(_, (_, required))| *required)
                            .map(|(name, _)| *name)
                    })
                    .collect();
                names.sort_unstable();
                names.dedup();
                let candidates = kind_edges();
                let mut entries = Vec::new();
                for name in names {
                    let value = candidates
                        .iter()
                        .find(|value| admits(&first, name, value) && admits(&second, name, value));
                    prop_assert!(value.is_some(), "no value of {:?} for {}", meet, name);
                    if let Some(value) = value {
                        entries.push((Key::Exact(name), value.clone()));
                    }
                }
                let dict = Obj::Map(entries);
                prop_assert!(
                    member_full(&x, &dict, &pool) && member_full(&y, &dict, &pool),
                    "{:?} is outside {:?}, decided inhabited", dict, meet
                );
            }
            Verdict::Unknown => {}
        }
    }
}

/// Whether `schema` names the constant at `index` anywhere in it.
fn names_constant(schema: &Schema, index: usize) -> bool {
    match schema {
        Schema::Literal(at) => at.get() == index,
        Schema::Union(members) | Schema::Intersection(members) => {
            members.iter().any(|member| names_constant(member, index))
        }
        Schema::Complement(inner) => names_constant(inner, index),
        Schema::KeyedMap { fields, defaults } => {
            fields
                .iter()
                .any(|field| names_constant(&field.schema, index))
                || defaults.iter().any(|clause| {
                    names_constant(&clause.key, index) || names_constant(&clause.value, index)
                })
        }
        _ => false,
    }
}

/// The walk the bindings take, transcribed: a constant of the pool is a member
/// of a schema where [`member_full`] admits it, the schema's references read
/// through the definitions as deep as the oracle reads every value.
///
/// Every constant of the pool is the one value of its literal, an exact `int`,
/// `str` or `bool`, so a refusal speaks for the literal.
struct ConstantWalk {
    pool: Vec<Obj>,
    defs: Vec<Schema>,
}

impl Constants for ConstantWalk {}

impl LeafRelations for ConstantWalk {
    fn leaf_subtype(&self, sub: &Schema, sup: &Schema) -> Option<bool> {
        let Schema::Literal(index) = sub else {
            return None;
        };
        let read = unfold_for_oracle(sup, &self.defs, ORACLE_UNFOLDS);
        Some(member_full(&read, self.pool.get(index.get())?, &self.pool))
    }
    fn literal_kind(&self, constant: ConstIx) -> Option<Kind> {
        Some(match self.pool.get(constant.get())? {
            Obj::Int(_) => Kind::Int,
            Obj::Str(_) => Kind::Str,
            Obj::Bool(_) => Kind::Bool,
            _ => return None,
        })
    }
    fn literals_disjoint(&self, left: ConstIx, right: ConstIx) -> Option<bool> {
        Some(!typed_eq(
            self.pool.get(left.get())?,
            self.pool.get(right.get())?,
        ))
    }
    fn constant_is_alone(&self, _constant: ConstIx) -> bool {
        true
    }
}

proptest! {
    #![proptest_config(ProptestConfig {
        max_shrink_time: 2_000,
        ..ProptestConfig::default()
    })]

    // THEORY: a-constant-is-the-values-equal-to-it
    /// A meet holding a table of constants is proved empty only where no
    /// constant of the table is in it, and proved inhabited only where one is,
    /// over drawn members and drawn definitions.
    ///
    /// Every constant of the pool is the one value of its literal, so the
    /// table's constants are the only values the meet can hold and the check
    /// is exact. A member is drawn bare, or as the complement of its meet with
    /// the table: the spelling a universe met into every member builds, which
    /// nests a reference past the depth the set representation reads.
    #[test]
    fn a_meet_holding_a_table_is_decided_as_its_constants_are_walked(
        first in 0..POOL_LEN,
        second in 0..POOL_LEN,
        beside in proptest::collection::vec((recursive_schema(), any::<bool>()), 1..4),
        defs in drawn_defs(),
    ) {
        let pool = const_pool();
        let table = Schema::union([
            Schema::Literal(ConstIx::new(first)),
            Schema::Literal(ConstIx::new(second)),
        ]);
        let members: Vec<Schema> = core::iter::once(table.clone())
            .chain(beside.into_iter().map(|(member, negated)| {
                if negated {
                    not(intersection(table.clone(), member))
                } else {
                    member
                }
            }))
            .collect();
        let meet = Schema::Intersection(members.into());
        let oracle = ConstantWalk { pool: const_pool(), defs: defs.clone() };
        let read = unfold_for_oracle(&meet, &defs, ORACLE_UNFOLDS);
        let constants = if first == second { vec![first] } else { vec![first, second] };
        let admitted: Vec<&Obj> = constants
            .iter()
            .map(|index| &pool[*index])
            .filter(|constant| member_full(&read, constant, &pool))
            .collect();
        let answer = meet.subtype_relation_under(&Schema::Nothing, &oracle, &defs);
        prop_assert!(
            answer != Relation::Holds || admitted.is_empty(),
            "{meet:?} is proved empty under {defs:?}, and admits {admitted:?}"
        );
        prop_assert!(
            answer != Relation::Fails || !admitted.is_empty(),
            "{meet:?} is proved inhabited under {defs:?}, and admits no constant"
        );
        prop_assert!(
            !meet.is_empty_with(&oracle, &defs) || admitted.is_empty(),
            "{meet:?} is decided empty under {defs:?}, and admits {admitted:?}"
        );
    }
}

/// A member no lowering reads, beside two drawn ones: a predicate, a member
/// nested past the depth bound, and its complement.
fn refused_member() -> impl Strategy<Value = Schema> {
    let deep =
        |inner: Schema| (0..6).fold(inner, |inner, _| Schema::list(SeqShape::homogeneous(inner)));
    prop_oneof![
        Just(Schema::Refine {
            base: Arc::new(Schema::ANYTHING),
            constraints: vec![Constraint::Predicate(PredIx::new(0))].into(),
        }),
        Just(union(Schema::Str, deep(Schema::Int))),
        Just(not(deep(Schema::Int))),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig {
        max_shrink_time: 2_000,
        ..ProptestConfig::default()
    })]

    // THEORY: a-cut-reference-proves
    /// The set representation's emptiness is monotone in a meet's members, and
    /// a meet proved empty beside a member no lowering reads admits no value.
    ///
    /// A meet is below each member, so the reading that leaves a refused member
    /// out is a superset, and its emptiness is a proof. Held both ways over
    /// drawn members and definitions: `a & b` the set representation proves
    /// empty stays proved beside the refused member, and the meet of three
    /// proved empty is refused by every value of the pair's universe where the
    /// oracle reads the member.
    #[test]
    fn a_meet_stays_empty_beside_a_member_no_lowering_reads(
        a in recursive_schema(),
        b in recursive_schema(),
        refused in refused_member(),
        defs in drawn_defs(),
    ) {
        let pair = Schema::Intersection(vec![a.clone(), b.clone()].into());
        let three = Schema::Intersection(vec![a, b, refused.clone()].into());
        // Monotone where the set representation proves the pair: a rule that
        // reads a meet by its shape may decline the meet of three, and the
        // reading is what leaves the refused member out.
        let read = lower_widened(&pair, &defs, &NoLeafRelations, &mut None, |_| true)
            .is_some_and(|set| set.emptiness() == Verdict::Empty);

        if read && pair.is_empty_under(&defs) {
            prop_assert!(
                three.is_empty_under(&defs),
                "{pair:?} is proved empty and not beside {refused:?} under {defs:?}"
            );
        }
        // The universe is the pair's: a value refuting the proof is one of
        // `a & b` the refused member admits, and a value of neither is no
        // witness however the member reads it.
        let opaque = matches!(refused, Schema::Refine { .. });
        if !opaque && three.is_empty_under(&defs) {
            let pool = const_pool();
            let (values, _, _) = drawn_reading(&pair, &pair, &defs);
            let unfolds = 1 + values.iter().map(nesting).max().unwrap_or(0);
            let subject = unfold_for_oracle(&three, &defs, unfolds);
            for value in &values {
                prop_assert!(
                    !member_full(&subject, value, &pool),
                    "{value:?} is a member of {three:?}, decided empty under {defs:?}"
                );
            }
        }
    }
}

proptest! {
    // THEORY: a-record-splits-across-a-union
    /// A record against a union of records: the split agrees with the set
    /// reading wherever both decide, and with itself asked as the emptiness of
    /// the difference; and a proof it gives holds of every value the universe
    /// reads.
    ///
    /// The set reading is the independent decider -- it builds the difference
    /// and reads it, and the lattice laws hold it to values -- so a split that
    /// answers apart from it is a defect in one of the two. The emptiness
    /// reading is the same rule asked the other way round, and the completeness
    /// probe holds the two routes together over the survey corpus; this holds
    /// them together over drawn splits. The values are read with the pool
    /// `member_full` uses, which agrees with the oracle's on constants 0 and 1
    /// and not on 3, so a draw naming 3 is held by the deciders alone.
    #[test]
    fn a_record_split_agrees_with_the_set_reading(
        subject in split_record(),
        members in prop::collection::vec(split_record(), 2..5),
    ) {
        let union = Schema::union(members);
        let oracle = CorpusOracle;
        let budget = crate::decision::Budget::new(DECISION_BUDGET);
        let rules = subject.subtype_relation(&union, &oracle, &[], &budget);
        let sets = subject.descriptor_contained_in(&union, &oracle, &[]);
        if rules != Relation::Unknown && sets != Relation::Unknown {
            prop_assert_eq!(rules, sets, "{:?} <= {:?}", subject, union);
        }
        let difference =
            Schema::meet([subject.clone(), union.clone().complement()]).verdict_under(&oracle);
        prop_assert!(
            !matches!(
                (rules, difference),
                (Relation::Holds, Verdict::Inhabited) | (Relation::Fails, Verdict::Empty)
            ),
            "{:?} <= {:?} is {:?} and its difference {:?}", subject, union, rules, difference
        );
        if rules == Relation::Holds && !names_constant(&subject, 3) && !names_constant(&union, 3) {
            let pool = const_pool();
            for value in &boundary_values(&[&subject, &union]) {
                prop_assert!(
                    !member_full(&subject, value, &pool) || member_full(&union, value, &pool),
                    "{:?} is in {:?} and outside {:?}", value, subject, union
                );
            }
        }
    }

    // THEORY: a-record-splits-across-a-union
    /// Two records met are one record, their pointwise meet, and the split
    /// reads it as it reads one: agreeing with the set reading wherever both
    /// decide, and with the emptiness of the difference, and a proof holding
    /// of every value the universe reads.
    #[test]
    fn a_meet_of_records_splits_as_one_record(
        first in split_record(),
        second in split_record(),
        members in prop::collection::vec(split_record(), 1..4),
    ) {
        let subject = Schema::Intersection(vec![first, second].into());
        let union = Schema::union(members);
        let oracle = CorpusOracle;
        let budget = crate::decision::Budget::new(DECISION_BUDGET);
        let rules = subject.subtype_relation(&union, &oracle, &[], &budget);
        let sets = subject.descriptor_contained_in(&union, &oracle, &[]);
        if rules != Relation::Unknown && sets != Relation::Unknown {
            prop_assert_eq!(rules, sets, "{:?} <= {:?}", subject, union);
        }
        let difference = Schema::Intersection(
            vec![subject.clone(), union.clone().complement()].into(),
        )
        .verdict_under(&oracle);
        prop_assert!(
            !matches!(
                (rules, difference),
                (Relation::Holds, Verdict::Inhabited) | (Relation::Fails, Verdict::Empty)
            ),
            "{:?} <= {:?} is {:?} and its difference {:?}", subject, union, rules, difference
        );
        let named = names_constant(&subject, 3) || names_constant(&union, 3);
        if !named && (rules == Relation::Holds || difference == Verdict::Empty) {
            let pool = const_pool();
            for value in &boundary_values(&[&subject, &union]) {
                prop_assert!(
                    !member_full(&subject, value, &pool) || member_full(&union, value, &pool),
                    "{:?} is in {:?} and outside {:?}", value, subject, union
                );
            }
        }
    }
}

/// A keyed map over the names `a` and `b` and clauses keyed by literals, a
/// kind or `str` -- constant 2 is the string `"a"`, which the field `a` reads.
fn literal_keyed_map() -> impl Strategy<Value = Schema> {
    let literal = |index: usize| Schema::Literal(ConstIx::new(index));
    let value = prop_oneof![Just(Schema::Int), Just(Schema::Str), Just(Schema::ANYTHING)];
    let key = prop_oneof![
        Just(literal(2)),
        Just(literal(0)),
        Just(Schema::union([literal(0), literal(2)])),
        Just(Schema::Str),
        Just(Schema::Int),
    ];
    let fields = prop::collection::btree_map(
        prop::sample::select(vec!["a", "b"]),
        (value.clone(), any::<bool>()),
        0..2,
    );
    let clauses = prop::collection::vec(
        (key, value).prop_map(|(key, value)| MapClause { key, value }),
        0..3,
    );
    (fields, clauses).prop_map(|(fields, clauses)| {
        Schema::keyed_map(
            fields
                .into_iter()
                .map(|(name, (schema, required))| Field {
                    name: name.into(),
                    schema,
                    required,
                })
                .collect(),
            clauses,
        )
    })
}

proptest! {
    /// A clause keyed by literals is read one constant at a time, and the
    /// rules' answer about it agrees with the set reading's wherever both
    /// decide.
    ///
    /// The oracle names constant 2 as the string `"a"`, so a literal key meets
    /// the field `a` by its value and constants 0 and 3 are one integer at two
    /// indices. The set reading reads the same constants through the same
    /// partition, and a refutation or proof the two give apart is a defect in
    /// one of them.
    #[test]
    fn a_literal_keyed_clause_agrees_with_the_set_reading(
        a in literal_keyed_map(),
        b in literal_keyed_map(),
    ) {
        let budget = crate::decision::Budget::new(DECISION_BUDGET);
        let rules = a.subtype_relation(&b, &CorpusOracle, &[], &budget);
        let sets = a.descriptor_contained_in(&b, &CorpusOracle, &[]);
        if rules != Relation::Unknown && sets != Relation::Unknown {
            prop_assert_eq!(rules, sets, "{:?} <= {:?}", a, b);
        }
    }
}

/// A base whose values each have a length, every length at least zero -- a
/// word, a byte string, a list, a set or a mapping -- beside the base of its
/// whole kind.
fn a_sized_base() -> impl Strategy<Value = (Schema, Schema)> {
    let frozen = |element: Schema| Schema::Coll {
        container: CollKind::FrozenSet,
        element: Arc::new(element),
    };
    let map = |key, value| Schema::mapping(MapClause { key, value });
    let list = |element| Schema::list(SeqShape::homogeneous(element));
    prop_oneof![
        Just((Schema::Str, Schema::Str)),
        Just((Schema::Bytes, Schema::Bytes)),
        Just((list(Schema::Int), list(Schema::ANYTHING))),
        Just((Schema::set(Schema::Int), Schema::set(Schema::ANYTHING))),
        Just((Schema::set(Schema::Bool), Schema::set(Schema::ANYTHING))),
        Just((frozen(Schema::Int), frozen(Schema::ANYTHING))),
        Just((
            map(Schema::Str, Schema::Int),
            map(Schema::ANYTHING, Schema::ANYTHING)
        )),
        Just((
            map(Schema::Int, Schema::Str),
            map(Schema::ANYTHING, Schema::ANYTHING)
        )),
    ]
}

/// A supertype bounding the length of the subject's base or of its whole
/// kind, or a union of two such.
fn a_length_bounded_supertype(base: Schema, whole: Schema) -> impl Strategy<Value = Schema> {
    let bound = prop_oneof![
        (0usize..6).prop_map(Constraint::MinLen),
        (0usize..6).prop_map(Constraint::MaxLen),
    ];
    let refined = (
        prop_oneof![Just(base), Just(whole)],
        prop::collection::vec(bound, 1..3),
    )
        .prop_map(|(base, constraints)| Schema::Refine {
            base: Arc::new(base),
            constraints: constraints.into(),
        });
    prop_oneof![
        refined.clone(),
        (refined.clone(), refined).prop_map(|(a, b)| Schema::Union(vec![a, b].into())),
    ]
}

proptest! {
    // A bounded shrink, so a broken bound cannot turn a caught mutation into a
    // run that outlasts a sweep: see `budget::law`.
    #![proptest_config(ProptestConfig {
        max_shrink_time: 2_000,
        ..ProptestConfig::default()
    })]

    /// A sized base and its refinement by `MinLen(0)` are one set, every length
    /// being at least zero, and the relation reads the two spellings alike
    /// below a supertype bounding the length.
    #[test]
    fn a_sized_base_and_its_least_length_zero_are_read_alike(
        (base, supertype) in a_sized_base().prop_flat_map(|(base, whole)| {
            (Just(base.clone()), a_length_bounded_supertype(base, whole))
        }),
    ) {
        let _armed = crate::descr::budget::law();
        let spelled = Schema::Refine {
            base: Arc::new(base.clone()),
            constraints: vec![Constraint::MinLen(0)].into(),
        };
        let bare = base.subtype_relation_under(&supertype, &NoLeafRelations, &[]);
        let refined = spelled.subtype_relation_under(&supertype, &NoLeafRelations, &[]);
        prop_assert_eq!(bare, refined, "{:?} <= {:?}", base, supertype);
    }
}

/// A member of a meet the kinds reading reads: a scalar, a `str` or `bytes`
/// under a length bound, an `int` or a `float` under a step, a list of
/// integers, or a union or complement of members -- the shapes whose kinds
/// decide whether a meet may hold a value [FCB08, Def. 4.1], among them the
/// complement of a union that leaves a kind alone. A refined branch keeps a
/// union out of the readings that read scalars exactly, which is where the
/// kinds are the reading left.
fn a_kinded_member() -> impl Strategy<Value = Schema> {
    let stepped = prop_oneof![Just(Schema::Int), Just(Schema::Float)]
        .prop_map(|base| Schema::refine(base, vec![Constraint::MultipleOf(OperandIx::new(0))]));
    let bounded = (
        prop_oneof![Just(Schema::Str), Just(Schema::Bytes)],
        0usize..3,
        proptest::bool::ANY,
    )
        .prop_map(|(base, n, upper)| {
            let bound = if upper {
                Constraint::MaxLen(n)
            } else {
                Constraint::MinLen(n)
            };
            Schema::refine(base, vec![bound])
        });
    let leaf = prop_oneof![
        Just(Schema::Int),
        Just(Schema::Float),
        Just(Schema::Str),
        Just(Schema::Bool),
        Just(Schema::NoneType),
        Just(Schema::Bytes),
        Just(Schema::list(SeqShape::homogeneous(Schema::Int))),
        bounded,
        stepped,
    ];
    leaf.prop_recursive(3, 12, 3, |inner| {
        prop_oneof![
            proptest::collection::vec(inner.clone(), 2..4).prop_map(Schema::union),
            inner.prop_map(Schema::complement),
        ]
    })
}

proptest! {
    #![proptest_config(ProptestConfig {
        max_shrink_time: 2_000,
        ..ProptestConfig::default()
    })]

    /// `is_empty` and the relation below `nothing` ask one question
    /// [FCB08, §4.1] by two procedures, and answer it alike over drawn meets of
    /// scalars, length-bounded words and lists, and their unions and
    /// complements: a meet is read empty exactly where it is proved below
    /// `nothing`. The meets reach the complement of a union holding a bounded
    /// word, whose kinds one procedure read and the other did not.
    // THEORY: emptiness-and-the-relation-below-nothing-are-two-procedures
    #[test]
    fn a_meet_is_read_empty_exactly_where_it_is_below_nothing(
        members in proptest::collection::vec(a_kinded_member(), 2..4),
    ) {
        let _allowance = crate::descr::budget::law();
        let meet = Schema::meet(members);
        let empty = meet.is_empty_with(&NoLeafRelations, &[]);
        let below = meet.subtype_relation_under(&Schema::Nothing, &NoLeafRelations, &[]);
        prop_assert_eq!(below.holds(), empty, "{:?}: below nothing {:?}", meet, below);
    }
}

/// The JSON values' own shape in a few kinds: a union the definition's lists and dicts are
/// of again, which the sets read to a depth and no further.
fn nested_values() -> Vec<Schema> {
    let nested = Schema::Ref(DefIx::new(0));
    vec![Schema::union([
        Schema::NoneType,
        Schema::Int,
        Schema::Str,
        Schema::list(SeqShape::homogeneous(nested.clone())),
        texts_to(nested),
    ])]
}

/// The dicts of `str` keys to `value`.
fn texts_to(value: Schema) -> Schema {
    let key = Schema::Str;
    Schema::keyed_map(Vec::new(), vec![MapClause { key, value }])
}

/// A member of a meet over [`nested_values`]: the definition, a list or a dict of it, and a
/// record of it holding a key or not, joined and complemented.
fn a_member_over_nested_values() -> impl Strategy<Value = Schema> {
    let nested = || Schema::Ref(DefIx::new(0));
    let record = (0usize..3, proptest::bool::ANY, proptest::bool::ANY).prop_map(
        move |(tag, required, is_open)| {
            let either = Schema::union([Schema::Int, Schema::Str]);
            let tag = Field {
                name: "t".into(),
                schema: [Schema::Int, either, Schema::ANYTHING][tag].clone(),
                required,
            };
            let clause = if is_open {
                (Schema::ANYTHING, Schema::ANYTHING)
            } else {
                (Schema::Str, nested())
            };
            let (key, value) = clause;
            Schema::keyed_map(vec![tag], vec![MapClause { key, value }])
        },
    );
    let leaf = prop_oneof![
        Just(nested()),
        Just(Schema::Int),
        Just(Schema::list(SeqShape::homogeneous(nested()))),
        Just(Schema::list(SeqShape::homogeneous(Schema::Int))),
        Just(texts_to(nested())),
        record.clone(),
        record,
    ];
    leaf.prop_recursive(2, 6, 2, |inner| {
        prop_oneof![
            (inner.clone(), inner.clone()).prop_map(|(a, b)| Schema::union([a, b])),
            inner.prop_map(Schema::complement),
        ]
    })
}

proptest! {
    #![proptest_config(ProptestConfig {
        max_shrink_time: 2_000,
        ..ProptestConfig::default()
    })]

    // THEORY: semantic-subtyping, emptiness-and-the-relation-below-nothing-are-two-procedures
    /// `a ⊆ b` is `a ∧ ¬b = ∅` [FCB08, §4.1], and the relation answers it so: a set whose
    /// difference from another is read empty is proved below it, whichever of the two is a
    /// meet or a union, over a recursive definition, where the sets decide neither.
    #[test]
    fn a_set_is_below_another_where_their_difference_is_read_empty(
        members in proptest::collection::vec(a_member_over_nested_values(), 1..4),
        parts in proptest::collection::vec(a_member_over_nested_values(), 1..3),
        shape in 0usize..4,
        beside in proptest::option::of(a_member_over_nested_values()),
    ) {
        let defs = nested_values();
        let meet = Schema::meet_within(members.clone(), &defs);
        let subject = Schema::union([meet].into_iter().chain(beside));
        // The supertypes the two procedures part at are made of the subject: a branch of a
        // union of its own, a meet it is a member of, and the split of it by another set.
        let of_a_union = members.iter().find_map(|member| match member {
            Schema::Union(branches) => branches.first().cloned(),
            _ => None,
        });
        let other = match (shape, of_a_union) {
            (0, Some(branch)) => branch,
            (1, _) => Schema::meet_within([subject.clone(), Schema::union(parts)], &defs),
            (2, _) => {
                let outside = Schema::meet_within([subject.clone(), parts[0].clone().complement()], &defs);
                Schema::union([Schema::meet_within(parts, &defs), outside])
            }
            _ => Schema::union(parts),
        };
        let difference = Schema::meet_within([subject.clone(), other.clone().complement()], &defs);
        if difference.is_empty_with(&NoLeafRelations, &defs) {
            let below = subject.subtype_relation_under(&other, &NoLeafRelations, &defs);
            prop_assert_eq!(below, Relation::Holds, "{:?} below {:?}", subject, other);
        }
    }
}

/// A set and two that cover it, or that two draws make of its parts, in one container whose
/// other part is a set of the definition: a record holding a key or not, a pair, and a list
/// at least one long, plain, under a guard, or as the value of a key.
fn a_set_and_two_of_its_shape() -> impl Strategy<Value = [Schema; 3]> {
    let part = || {
        prop_oneof![
            Just(Schema::Int),
            Just(Schema::Str),
            Just(Schema::NoneType),
            Just(Schema::list(SeqShape::homogeneous(Schema::Int))),
            Just(Schema::Ref(DefIx::new(0))),
        ]
    };
    (part(), part(), part(), 0usize..6, 0usize..3).prop_map(|(one, two, other, shape, under)| {
        let holding = |schema: Schema| {
            let rest = Schema::Ref(DefIx::new(0));
            let key = |required| Field {
                name: "t".into(),
                schema: schema.clone(),
                required,
            };
            let clause = |key, value| vec![MapClause { key, value }];
            let shaped = match shape {
                0 | 1 => Schema::keyed_map(vec![key(shape == 0)], clause(Schema::Str, rest)),
                2 => Schema::list(SeqShape::fixed([schema.clone(), rest])),
                3 => Schema::tuple(SeqShape::fixed([rest, schema.clone()])),
                4 => Schema::keyed_map(Vec::new(), clause(Schema::Str, schema.clone())),
                _ => {
                    let dict =
                        Schema::keyed_map(Vec::new(), clause(Schema::ANYTHING, Schema::ANYTHING));
                    let record = Schema::keyed_map(vec![key(true)], clause(Schema::Str, rest));
                    Schema::union([record, dict.complement()])
                }
            };
            match under {
                2 => Schema::list(SeqShape::homogeneous(shaped)),
                _ => shaped,
            }
        };
        let [whole, one, two] = [Schema::union([one.clone(), two.clone()]), one, two];
        // Two parts that cover the whole, and two that need not.
        let two = if under == 1 { other } else { two };
        [holding(whole), holding(one), holding(two)]
    })
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: ProptestConfig::default().cases / 4,
        ..ProptestConfig::default()
    })]

    // THEORY: semantic-subtyping, emptiness-and-the-relation-below-nothing-are-two-procedures
    /// `s ⊆ a ∪ b` is `s ∖ a ⊆ b` and is `s ∖ a ∖ b ⊆ ∅` [FCB08, §4.1], so a proof of the
    /// first is a proof of each, and of the second as the items of a list, and none refutes
    /// what another proves, where the parts beside the ones that tell the sets apart are a fixpoint's,
    /// which the set representation cuts.
    #[test]
    fn what_lies_below_two_sets_lies_less_one_below_the_other(
        [set, one, two] in a_set_and_two_of_its_shape(),
    ) {
        let defs = nested_values();
        let asked = |sub: &Schema, sup: &Schema| sub.subtype_relation_under(sup, &NoLeafRelations, &defs);
        let less = |set: Schema, left: &Schema| Schema::meet_within([set, left.clone().complement()], &defs);
        let both = asked(&set, &Schema::union([one.clone(), two.clone()]));
        let rest = less(set.clone(), &one);
        let none = less(rest.clone(), &two);
        for (spelling, answer) in [
            ("less one below the other", asked(&rest, &two)),
            ("less both below nothing", asked(&none, &Schema::Nothing)),
        ] {
            // The core searches for no value, so a refutation may stay open in it.
            let alike = answer == both || (!both.holds() && answer == Relation::Unknown);
            prop_assert!(alike, "{}: {:?}, {:?}: {:?}, {:?}, {:?}", spelling, answer, both, set, one, two);
        }
        if both.holds() {
            let listed = |item: &Schema| Schema::list(SeqShape::homogeneous(item.clone()));
            prop_assert!(asked(&listed(&rest), &listed(&two)).holds(), "{:?} below {:?}", rest, two);
        }
        prop_assert_eq!(none.is_empty_with(&NoLeafRelations, &defs), both.holds());
    }
}

proptest! {
    /// A meet of two refinements of one base holds what the one refinement holding
    /// their constraints holds, `⟦b⟧ ∩ ⟦c1⟧ ∩ ⟦c2⟧` [JV20, §3.2], wherever that one is
    /// read, over bases whose lengths no interval alone reads.
    #[test]
    fn a_meet_of_refinements_of_one_base_reads_as_the_one_they_are(
        base in prop_oneof![
            Just(Schema::keyed_map(
                Vec::new(),
                vec![MapClause { key: Schema::Str, value: Schema::Int }],
            )),
            Just(Schema::set(Schema::Int)),
            Just(Schema::set(Schema::Bool)),
        ],
        left in proptest::collection::vec(a_length_bound(), 1..3),
        right in proptest::collection::vec(a_length_bound(), 1..3),
    ) {
        let meet = Schema::meet([
            Schema::refine(base.clone(), left.clone()),
            Schema::refine(base.clone(), right.clone()),
        ]);
        let one = Schema::refine(base, [left, right].concat());
        let read = one.verdict_under(&NoLeafRelations);
        if read != Verdict::Unknown {
            prop_assert_eq!(meet.verdict_under(&NoLeafRelations), read, "{:?}", one);
        }
    }
}

proptest! {
    // THEORY: a-sequence-splits-across-a-union
    /// A meet of sequences, a length bound over every list and a union of sequences
    /// among them, is one set with the one sequence it is read as [HSHP20, §4.2], so
    /// neither inclusion between the two is refuted, and as a list's item met with a
    /// list of anything the meet is proved below a list of the one sequence.
    #[test]
    fn a_meet_of_sequences_is_the_one_sequence_it_is_read_as(
        items in proptest::collection::vec(
            prop_oneof![
                Just(Schema::Int),
                Just(Schema::Str),
                Just(Schema::union([Schema::Int, Schema::Str])),
                Just(Schema::Anything(Spelling::Any)),
            ],
            1..3,
        ),
        bound in proptest::collection::vec(a_length_bound(), 1..3),
        branch in prop_oneof![Just(Schema::Int), Just(Schema::Str), Just(Schema::Bool)],
        spread in any::<bool>(),
    ) {
        let list_of = |item| Schema::list(SeqShape::homogeneous(item));
        let mut members: Vec<Schema> = items.into_iter().map(list_of).collect();
        members.push(Schema::refine(list_of(Schema::Anything(Spelling::Any)), bound));
        if spread {
            members.push(Schema::union([Schema::list(SeqShape::fixed([])), list_of(branch)]));
        }
        let Some(one) = crate::decision::a_meet_of_sequences_as_one(&members, &[]) else {
            return Err(TestCaseError::fail("two sequences of one container are read as one"));
        };
        let meet = Schema::meet(members);
        for (below, above) in [(&one, &meet), (&meet, &one)] {
            prop_assert_ne!(
                below.subtype_relation_under(above, &NoLeafRelations, &[]),
                Relation::Fails,
                "{:?} below {:?}", below, above
            );
        }
        // Below a meet the meet is a goal of its own, read as the one sequence there.
        let items = |item: &Schema| {
            Schema::meet([list_of(Schema::Anything(Spelling::Any)), list_of(item.clone())])
        };
        prop_assert_eq!(
            items(&meet).subtype_relation_under(&list_of(one.clone()), &NoLeafRelations, &[]),
            Relation::Holds
        );
        prop_assert_ne!(
            list_of(one).subtype_relation_under(&items(&meet), &NoLeafRelations, &[]),
            Relation::Fails
        );
    }
}

proptest! {
    // THEORY: a-set-is-a-powerset
    /// A meet of sets, or of mappings of one clause, under length bounds, one of them
    /// written over every value, is one set with the one it is read as, the powerset of
    /// the elements' meet [FCB08, Lem. 6.30] or the mapping of the pointwise meet
    /// [Cas23, (12)], and each inclusion between the two is proved.
    #[test]
    fn a_meet_of_sets_or_of_mappings_is_the_one_it_is_read_as(
        parts in proptest::collection::vec(
            prop_oneof![
                Just(Schema::Int),
                Just(Schema::Str),
                Just(Schema::union([Schema::Int, Schema::Str])),
                Just(Schema::union([Schema::Int, Schema::NoneType])),
                Just(Schema::tuple(SeqShape::fixed([Schema::Int]))),
                Just(Schema::Anything(Spelling::Any)),
            ],
            2..4,
        ),
        bound in proptest::collection::vec(a_length_bound(), 1..3),
        of_every in a_length_bound(),
        shape in 0usize..4,
    ) {
        let of = |part| match shape {
            0 => Schema::set(part),
            1 => Schema::frozen_set(part),
            2 => Schema::mapping(MapClause { key: Schema::Str, value: part }),
            _ => Schema::mapping(MapClause { key: part, value: Schema::Int }),
        };
        let one = Schema::refine(
            of(Schema::meet(parts.clone())),
            [bound.clone(), vec![of_every.clone()]].concat(),
        );
        let mut members: Vec<Schema> = parts.into_iter().map(of).collect();
        members[0] = Schema::refine(members[0].clone(), bound);
        members.push(Schema::refine(Schema::Anything(Spelling::Any), vec![of_every]));
        let meet = Schema::meet(members);
        for (below, above) in [(&one, &meet), (&meet, &one)] {
            prop_assert_eq!(
                below.subtype_relation_under(above, &NoLeafRelations, &[]),
                Relation::Holds,
                "{:?} below {:?}", below, above
            );
        }
    }
}

/// A mapping over the names `a`, `b` and `c`: two fields, each left out, optional or
/// required, and up to two clauses keyed by some of the three names or by `str`, each with
/// a type of its own.
fn a_mapping_of_three_names() -> impl Strategy<Value = Schema> {
    let part = || {
        prop_oneof![
            Just(Schema::Int),
            Just(Schema::Str),
            Just(Schema::union([Schema::Int, Schema::Str])),
            Just(Schema::Nothing),
        ]
    };
    let key = prop_oneof![
        Just(Schema::Str),
        (1usize..8).prop_map(|mask| {
            let named = (0..3).filter(move |place| mask >> place & 1 == 1);
            Schema::union(named.map(|place| Schema::Literal(ConstIx::new(place))))
        }),
    ];
    let field = || proptest::option::of((part(), any::<bool>()));
    let clause = (key, part()).prop_map(|(key, value)| MapClause { key, value });
    (field(), field(), proptest::collection::vec(clause, 0..3)).prop_map(|(a, b, clauses)| {
        let fields = [("a", a), ("b", b)]
            .into_iter()
            .filter_map(|(name, field)| {
                let (schema, required) = field?;
                Some(crate::ir::Field {
                    name: name.into(),
                    schema,
                    required,
                })
            })
            .collect();
        Schema::keyed_map(fields, clauses)
    })
}

/// Every dict over five names and two values, the three a schema names spelled as the
/// exact `str` or as a subclass, which a field reads alike and a literal key does not.
fn the_dicts_of_five_names() -> Vec<Obj> {
    let mut dicts = vec![Vec::new()];
    for (name, named) in [
        ("a", true),
        ("b", true),
        ("c", true),
        ("x", false),
        ("y", false),
    ] {
        let spelled: &[fn(&'static str) -> Key] = if named {
            &[Key::Exact, Key::Subclass]
        } else {
            &[Key::Exact]
        };
        let longer: Vec<Vec<(Key, Obj)>> = dicts
            .iter()
            .flat_map(|dict| {
                spelled.iter().flat_map(move |spell| {
                    [Obj::Int(0), Obj::Str("v")].map(|value| {
                        let mut dict = dict.clone();
                        dict.push((spell(name), value));
                        dict
                    })
                })
            })
            .collect();
        dicts.extend(longer);
    }
    dicts.into_iter().map(Obj::Map).collect()
}

proptest! {
    // THEORY: a-set-is-a-powerset
    /// A mapping under lengths, alone or met with a mapping of every name, answers below
    /// another as its dicts do, and is empty where it holds none: a refutation has a dict
    /// outside and a proof none, read by the walk over every dict of five names.
    ///
    /// The counts behind a refutation are of keys apart from the names the fields read,
    /// from the key that escapes and from the one a supertype requires, so a name in a
    /// clause's key, a name required and a length of every key are all drawn.
    #[test]
    fn a_mapping_under_lengths_answers_as_its_dicts_do(
        low in a_mapping_of_three_names(),
        high in a_mapping_of_three_names(),
        least in 0usize..4,
        most in proptest::option::of(0usize..5),
        met_with in proptest::option::of(prop_oneof![
            Just(Schema::Int),
            Just(Schema::union([Schema::Int, Schema::NoneType])),
        ]),
    ) {
        let bounds: Vec<Constraint> = core::iter::once(Constraint::MinLen(least))
            .chain(most.map(Constraint::MaxLen))
            .collect();
        let subject = match met_with {
            None => Schema::refine(low.clone(), bounds),
            Some(value) => Schema::meet([
                low.clone(),
                Schema::refine(
                    Schema::mapping(MapClause { key: Schema::Str, value }),
                    bounds,
                ),
            ]),
        };
        let pool = [Obj::Str("a"), Obj::Str("b"), Obj::Str("c")];
        let oracle = ConstantWalk { pool: pool.to_vec(), defs: Vec::new() };
        let held: Vec<Obj> = the_dicts_of_five_names()
            .into_iter()
            .filter(|dict| member_full(&subject, dict, &pool))
            .collect();
        let outside = held.iter().find(|dict| !member_full(&high, dict, &pool));
        match subject.subtype_relation_under(&high, &oracle, &[]) {
            Relation::Holds => prop_assert_eq!(outside, None, "{:?} below {:?}", subject, high),
            Relation::Fails => prop_assert!(outside.is_some(), "{:?} below {:?}", subject, high),
            Relation::Unknown => {}
        }
        match subject.verdict_under(&oracle) {
            Verdict::Empty => prop_assert!(held.is_empty(), "{:?}", subject),
            Verdict::Inhabited => prop_assert!(!held.is_empty(), "{:?}", subject),
            Verdict::Unknown => {}
        }
    }
}

fn a_length_bound() -> impl Strategy<Value = Constraint> {
    prop_oneof![
        (0usize..5).prop_map(Constraint::MinLen),
        (0usize..5).prop_map(Constraint::MaxLen),
    ]
}

proptest! {
    /// A meet of lists, one of them a length bound over every list, holds what the
    /// one list of the items' meet under that bound holds: a value of the meet holds,
    /// at each position, an item of every member, as an `allOf` of arrays is one array
    /// of the items' meet [HSHP20, §4.2].
    /// The meet is read by its positions and the one list by its own shape, and the
    /// two never decide apart.
    #[test]
    fn a_meet_of_lists_reads_as_the_list_of_the_items_meet(
        items in proptest::collection::vec(
            prop_oneof![
                Just(Schema::Int),
                Just(Schema::Str),
                Just(Schema::Bool),
                Just(Schema::union([Schema::Int, Schema::Str])),
                Just(Schema::Anything(Spelling::Any)),
            ],
            2..4,
        ),
        bound in proptest::collection::vec(a_length_bound(), 1..3),
    ) {
        let list_of = |item| Schema::list(SeqShape::homogeneous(item));
        let mut members: Vec<Schema> = items.iter().cloned().map(list_of).collect();
        members.push(Schema::refine(list_of(Schema::Anything(Spelling::Any)), bound.clone()));
        let meet = Schema::meet(members);
        let one = Schema::refine(list_of(Schema::meet(items)), bound);
        let (by_positions, as_one) =
            (meet.verdict_under(&NoLeafRelations), one.verdict_under(&NoLeafRelations));
        prop_assert!(
            by_positions == Verdict::Unknown
                || as_one == Verdict::Unknown
                || by_positions == as_one,
            "{:?}: {:?} against {:?}", meet, by_positions, as_one
        );
    }
}

// THEORY: the-domain-is-one-model-per-interpreter
/// The line itself, for a list of integers: refuted below a list of at most
/// `REACHED - 1` items on one of `REACHED`, which every interpreter builds, and
/// declined below one of at most `REACHED`, whose witness of `REACHED + 1`
/// items some interpreter does not build. A list of at least `REACHED` items is
/// read inhabited, and one of at least `REACHED + 1` neither inhabited nor
/// empty.
#[test]
fn a_witness_length_stops_where_every_interpreter_builds() {
    let reached = crate::ir::REACHED;
    let list = Schema::list(SeqShape::homogeneous(Schema::Int));
    let at_most = |n| Schema::refine(list.clone(), vec![Constraint::MaxLen(n)]);
    let at_least = |n| Schema::refine(list.clone(), vec![Constraint::MinLen(n)]);
    assert_eq!(
        list.subtype_relation_under(&at_most(reached - 1), &NoLeafRelations, &[]),
        Relation::Fails
    );
    assert_eq!(
        list.subtype_relation_under(&at_most(reached), &NoLeafRelations, &[]),
        Relation::Unknown
    );
    assert_eq!(at_least(reached).verdict(), Verdict::Inhabited);
    assert_eq!(at_least(reached + 1).verdict(), Verdict::Unknown);
}

/// Schemas built by the constructors, as every caller builds them, over a
/// predicate, a pattern, a length and a reference.
fn schema_with_rules() -> impl Strategy<Value = Schema> {
    let constraint = prop_oneof![
        (0usize..2).prop_map(|i| Constraint::Predicate(PredIx::new(i))),
        Just(Constraint::Regex("a+".to_owned())),
        Just(Constraint::MaxLen(3)),
    ];
    let leaf = prop_oneof![
        Just(Schema::ANYTHING),
        Just(Schema::Int),
        Just(Schema::Str),
        Just(Schema::Literal(ConstIx::new(0))),
        Just(Schema::Instance(ClassIx::new(0))),
        Just(Schema::Ref(DefIx::new(0))),
    ];
    leaf.prop_recursive(4, 24, 3, move |inner| {
        prop_oneof![
            prop::collection::vec(inner.clone(), 1..4).prop_map(Schema::union),
            prop::collection::vec(inner.clone(), 1..4).prop_map(Schema::meet),
            inner.clone().prop_map(Schema::complement),
            inner
                .clone()
                .prop_map(|s| Schema::list(SeqShape::homogeneous(s))),
            (inner, prop::collection::vec(constraint.clone(), 1..4))
                .prop_map(|(base, constraints)| Schema::refine(base, constraints)),
        ]
    })
}

proptest! {
    // THEORY: a-predicate-is-a-variable
    /// An answer of a pair holding predicates is its answer under every assignment of sets
    /// to them [CX11, (7)], read here with each predicate taking every value or none. No
    /// pair is proved that one assignment refutes, or refuted that one proves.
    #[test]
    fn an_answer_stands_under_every_assignment_of_the_predicates(
        left in schema_with_rules(),
        right in schema_with_rules(),
        beside in 0usize..4,
        takes_all in [any::<bool>(), any::<bool>()],
    ) {
        let supertype = match beside {
            0 => right,
            1 => Schema::union([left.clone(), right]),
            2 => Schema::meet([left.clone(), right]),
            _ => Schema::union([right.clone(), Schema::meet([left.clone(), right.complement()])]),
        };
        let defs = [Schema::union([
            Schema::Int,
            Schema::list(SeqShape::homogeneous(Schema::Ref(DefIx::new(0)))),
        ])];
        let relation = |left: &Schema, right: &Schema| {
            left.subtype_relation_under(right, &NoLeafRelations, &defs)
        };
        let assignment = |atom: Atom<'_>, _: bool| match atom {
            Atom::Constraint(Constraint::Predicate(at)) => {
                takes_all.get(at.get()).map(|&all| every_value_or_none(all))
            }
            _ => None,
        };
        let assigned =
            |schema: &Schema| schema.assigned(&assignment).unwrap_or_else(|| schema.clone());
        let open = relation(&left, &supertype);
        let closed = relation(&assigned(&left), &assigned(&supertype));
        prop_assert!(
            open == closed || [open, closed].contains(&Relation::Unknown),
            "{left:?} <= {supertype:?}: {open:?}, and {closed:?} under {takes_all:?}"
        );
    }
}

proptest! {
    // THEORY: an-opaque-part-has-two-bounds
    /// A set lies between the least and the most it holds whatever its callbacks answer
    /// [CD24, §2.2], so a pair is proved wherever the rules put the most its subject holds
    /// below the least its supertype does. A subject read empty is below every set
    /// [BBC+26, (uninhabited)], one its most alone empties among them. The subject is drawn as
    /// it is, under a refinement no constructor folded, and beside another branch.
    #[test]
    fn a_pair_holds_where_its_two_bounds_do(
        drawn in schema_with_rules(),
        right in schema_with_rules(),
        beside in schema_with_rules(),
        shape in 0usize..3,
        pattern in 0usize..3,
    ) {
        let words = Constraint::Regex(["a+", "[ab]", "b"][pattern].to_owned());
        let left = match shape {
            0 => drawn,
            1 => Schema::Refine { base: Arc::new(drawn), constraints: vec![words].into() },
            _ => Schema::union([Schema::refine(drawn, vec![words]), beside]),
        };
        let defs = [Schema::union([
            Schema::Int,
            Schema::list(SeqShape::homogeneous(Schema::Ref(DefIx::new(0)))),
        ])];
        let is_a_set = |atom: Atom<'_>| {
            !matches!(
                atom,
                Atom::Constraint(Constraint::Predicate(_)) | Atom::Node(Schema::Instance(_))
            )
        };
        let bound = |schema: &Schema, side| {
            schema.materialized(side, &is_a_set).unwrap_or_else(|| schema.clone())
        };
        let (most, least) = (bound(&left, Polarity::Widen), bound(&right, Polarity::Narrow));
        let budget = crate::decision::Budget::new(DECISION_BUDGET);
        let by_the_rules = most.subtype_relation(&least, &NoLeafRelations, &defs, &budget);
        if by_the_rules.holds() || left.is_empty_with(&NoLeafRelations, &defs) {
            let read = left.subtype_relation_under(&right, &NoLeafRelations, &defs);
            prop_assert_eq!(read, Relation::Holds, "{:?} <= {:?}", left, right);
        }
    }
}

/// The set of a predicate that takes every value, or of one that takes none.
fn every_value_or_none(all: bool) -> Schema {
    if all {
        Schema::ANYTHING
    } else {
        Schema::Nothing
    }
}

/// `schema` with the predicate `at` answering `outside` where it stands under no complement
/// and `inside` where it stands under one, a set apiece.
fn answered_apart(schema: &Schema, at: usize, outside: bool, inside: bool) -> Schema {
    let is_it = |atom: Atom<'_>| matches!(atom, Atom::Constraint(Constraint::Predicate(one)) if one.get() == at);
    let read = if outside == inside {
        schema.assigned(&|atom, _| is_it(atom).then(|| every_value_or_none(outside)))
    } else {
        let side = if outside {
            Polarity::Widen
        } else {
            Polarity::Narrow
        };
        schema.materialized(side, &|atom| !is_it(atom))
    };
    read.unwrap_or_else(|| schema.clone())
}

/// One part in a container, the shapes a split reads part by part among them.
fn holding(shape: usize, part: Schema) -> Schema {
    let field = |name: &str, required: bool, schema: Schema| Field {
        name: name.into(),
        required,
        schema,
    };
    let record = |fields: Vec<Field>| Schema::KeyedMap {
        fields: fields.into(),
        defaults: Vec::new().into(),
    };
    match shape {
        0 => part,
        1 => record(vec![field("a", true, part)]),
        2 => record(vec![field("a", false, part), field("b", true, Schema::Int)]),
        3 => Schema::tuple(SeqShape::fixed(vec![Schema::Int, part])),
        4 => Schema::list(SeqShape::homogeneous(part)),
        _ => record(vec![field("a", true, holding(3, part))]),
    }
}

proptest! {
    // THEORY: a-predicate-is-a-variable
    /// A predicate is asked once for each place it stands in, and nothing makes its answer
    /// in a set and its answer in that set's complement one answer. So an answer of a pair
    /// holding predicates stands where each takes a set outside every complement and another
    /// under one, and in every container: none is proved below its split by a predicate.
    #[test]
    fn an_answer_stands_where_a_predicate_answers_a_set_and_its_complement_apart(
        left in schema_with_rules(),
        right in schema_with_rules(),
        beside in 0usize..5,
        shape in 0usize..6,
        answers in [any::<[bool; 2]>(), any::<[bool; 2]>()],
    ) {
        let held = |part: Schema| holding(shape, part);
        let (subject, supertype) = match beside {
            0 => (held(left), held(right)),
            1 => {
                let halves = [right.clone(), right.complement()];
                (held(left.clone()), Schema::union(halves.map(|half| held(Schema::meet([left.clone(), half])))))
            }
            2 => (held(left), Schema::union([held(right.clone()), held(right.complement())])),
            3 => {
                let outside = Schema::meet([left.clone(), right.clone()]).complement();
                (Schema::meet([held(left.clone()), held(right.clone()).complement()]), held(Schema::meet([left, outside])))
            }
            _ => (Schema::meet([held(left.clone()), held(left).complement()]), held(right)),
        };
        let defs = [Schema::union([
            Schema::Int,
            Schema::list(SeqShape::homogeneous(Schema::Ref(DefIx::new(0)))),
        ])];
        let relation = |left: &Schema, right: &Schema| {
            left.subtype_relation_under(right, &NoLeafRelations, &defs)
        };
        let assigned = |schema: &Schema| {
            answers.iter().enumerate().fold(schema.clone(), |read, (at, [outside, inside])| {
                answered_apart(&read, at, *outside, *inside)
            })
        };
        let open = relation(&subject, &supertype);
        let closed = relation(&assigned(&subject), &assigned(&supertype));
        prop_assert!(
            open == closed || [open, closed].contains(&Relation::Unknown),
            "{subject:?} <= {supertype:?}: {open:?}, and {closed:?} under {answers:?}"
        );
        if subject.is_empty_with(&NoLeafRelations, &defs) {
            prop_assert_ne!(
                assigned(&subject).verdict_under_defs(&defs), Verdict::Inhabited, "{:?}", subject
            );
        }
    }
}

/// [`Schema::asks_a_predicate`] by every member and every constraint, where that
/// reads the last of each.
fn asks_by_every_member(schema: &Schema) -> bool {
    match schema {
        Schema::Refine { base, constraints } => {
            constraints
                .iter()
                .any(|constraint| matches!(constraint, Constraint::Predicate(_)))
                || asks_by_every_member(base)
        }
        Schema::Union(members) | Schema::Intersection(members) => {
            members.iter().any(asks_by_every_member)
        }
        Schema::Complement(inner) => asks_by_every_member(inner),
        _ => false,
    }
}

proptest! {
    /// The last member answers for a list the constructors built, and the order
    /// that puts it there is total: one answer both ways round, equality where
    /// the terms are equal, and no cycle among three.
    #[test]
    fn the_order_puts_what_asks_a_predicate_last(
        mut drawn in prop::collection::vec(schema_with_rules(), 3)
    ) {
        for schema in &drawn {
            prop_assert_eq!(schema.asks_a_predicate(), asks_by_every_member(schema));
        }
        for left in &drawn {
            for right in &drawn {
                prop_assert_eq!(left.cmp(right), right.cmp(left).reverse());
                prop_assert_eq!(left.cmp(right).is_eq(), left == right);
                let (asks, other_asks) = (left.asks_a_predicate(), right.asks_a_predicate());
                if asks != other_asks {
                    prop_assert_eq!(left.cmp(right), asks.cmp(&other_asks));
                } else if left.variant_rank() != right.variant_rank() {
                    prop_assert_eq!(left.cmp(right), left.variant_rank().cmp(&right.variant_rank()));
                }
            }
        }
        drawn.sort();
        prop_assert!(drawn[0] <= drawn[2], "{drawn:?}");
        let asks: Vec<bool> = drawn.iter().map(Schema::asks_a_predicate).collect();
        prop_assert!(asks.is_sorted(), "{drawn:?}");
    }
}

/// `schema` with each union and meet in it built by its constructor, which sorts the
/// members, and gives a member that stands alone in place of a join of one.
fn as_built(schema: &Schema) -> Schema {
    match schema.map_children(&as_built) {
        Schema::Union(members) => Schema::union(members.iter().cloned()),
        Schema::Intersection(members) => Schema::meet(members.iter().cloned()),
        built => built,
    }
}

proptest! {
    // THEORY: kinds-decompose-emptiness
    /// A branch of another kind than the subject's changes no answer, on a supertype and as
    /// the complement of a set asked empty: `s ⊆ t ∪ u` is `s ⊆ t` where `s` and `u` share no
    /// kind [FCB08, (5)]. Drawn over containers, whose pairs the rules leave open the most,
    /// and over sets as the constructors build them: a table of literals is searched in the
    /// order they sort it to, so one written out of order is another question.
    #[test]
    fn a_branch_of_another_kind_changes_no_answer(
        a in recursive_schema().prop_map(|drawn| as_built(&drawn)),
        b in recursive_schema().prop_map(|drawn| as_built(&drawn)),
        inside in 0usize..3,
        beside in 0usize..5,
    ) {
        let defs = fixpoint_defs();
        let holding = |schema: &Schema| match inside {
            0 => Schema::list(SeqShape::homogeneous(schema.clone())),
            1 => Schema::record(
                vec![Field { name: "a".into(), schema: schema.clone(), required: true }],
                Openness::Open,
            ),
            _ => Schema::refine(
                Schema::mapping(MapClause { key: Schema::Str, value: schema.clone() }),
                vec![Constraint::MinLen(1)],
            ),
        };
        let (sub, sup) = (holding(&a), holding(&b));
        let other = match beside {
            0 => Schema::Int,
            1 => Schema::Bytes,
            2 => Schema::tuple(SeqShape::fixed([b.clone(), Schema::Str])),
            3 => Schema::set(a.clone()),
            _ => Schema::union([Schema::Str, Schema::NoneType]),
        };
        let either = Schema::union([sup.clone(), other.clone()]);
        let below = |supertype: &Schema| sub.subtype_relation_under(supertype, &NoLeafRelations, &defs);
        prop_assert_eq!(below(&sup), below(&either), "{:?} below {:?} beside {:?}", sub, sup, other);
        prop_assert_eq!(below(&other), below(&Schema::Nothing), "{:?} below {:?}", sub, other);
        let less = Schema::meet([sub.clone(), sup.complement()]);
        let less_both = Schema::meet([less.clone(), other.clone().complement()]);
        let empty = |set: &Schema| set.is_empty_with(&NoLeafRelations, &defs);
        prop_assert_eq!(empty(&less), empty(&less_both), "{:?} less {:?}", less, other);
    }
}
