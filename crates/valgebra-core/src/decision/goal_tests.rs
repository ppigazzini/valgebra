//! The goals a query asks: how often it asks one twice, and what they are
//! drawn from.
//!
//! `DECISION_BUDGET`'s doc says a goal memo would mostly not lower it, because
//! over the decision workloads the goals a query *repeats* number zero, and
//! that termination does not rest on it, because every goal is a pair drawn
//! from a finite closure of the query's subterms. The recorder in
//! [`super::goals`] reads both, and this asks them of the shapes the claims
//! are about.
//!
//! The shapes are the workloads' own, written here rather than imported: an
//! example is a binary and a test cannot call into one. What is measured is the
//! shape, so each is spelled the way `examples/decision_repeat_workload.rs` and
//! `examples/decision_matrix_workload.rs` spell it, and a change to either
//! belongs in both.
//!
//! A repeat counted here is a goal the procedure really re-derives: the
//! recorder sits inside `is_subtype_rec`, which is past the caches that answer
//! a repeated field or position without asking again. So zero here is "the
//! caches absorb it", not "the goal was never reached".

use std::sync::Arc;

/// A test-side record of the goals one query asks.
///
/// [`DECISION_BUDGET`]'s doc rests on two readings of it: over the decision
/// workloads the goals a query *repeats* are zero, so a memo would mostly not
/// lower the ceiling, and every goal is drawn from the closure of the query's
/// subterms, so the ceiling bounds cost rather than standing in for
/// termination. This takes both. Compiled for this crate's own tests only, so
/// the procedure a caller runs carries no recorder and pays nothing for one.
///
/// A goal is the pair the recursion is asked about, and two are the same goal
/// when the pair is equal. Equality rather than the interned address: a query
/// builds goals of its own -- [`seq_splits_across_union`] meets a component
/// with a branch's complement -- and those are temporaries, so an address
/// freed and handed out again would read as a repeat that never happened.
/// Equality also counts at least as many repeats as identity can, which is the
/// safe direction for a claim that there are none.
pub(crate) mod goals {
    use std::cell::RefCell;

    use rustc_hash::FxHashMap;

    use crate::ir::Schema;

    thread_local! {
        /// The goals asked inside a [`counted`] call, and how often each was.
        static ASKED: RefCell<Option<FxHashMap<(Schema, Schema), u32>>> =
            const { RefCell::new(None) };
        /// The deepest the trail grew inside a [`counted`] call.
        static DEEPEST: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        /// How many pairs the set representation was asked on this thread.
        static READ_BY_THE_SETS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
        /// How many rests a meet was read below one of its complements, on this
        /// thread.
        static COMPLEMENTS_READ: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
        /// The rules a meet's reading asked inside a [`rules`] call, in order.
        static RULES: RefCell<Option<Vec<&'static str>>> = const { RefCell::new(None) };
        /// How many constructors stand on the path to the frame running.
        static CROSSED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        /// The goals the path holds open, each with [`CROSSED`] as it was opened.
        static OPENED: RefCell<Vec<(Schema, Schema, usize)>> = const { RefCell::new(Vec::new()) };
    }

    /// A constructor on the path for as long as this is held: what is asked below
    /// it is about a value strictly inside the one above it.
    pub(crate) struct Crossing;

    /// Enter a rule whose goals are of a position, a key, a value or an attribute.
    pub(crate) fn crossing() -> Crossing {
        CROSSED.with(|crossed| crossed.set(crossed.get() + 1));
        Crossing
    }

    /// The crossing `schema` is, where a reading of it asks of its positions.
    pub(crate) fn crossing_of(schema: &Schema) -> Option<Crossing> {
        matches!(
            schema,
            Schema::Seq { .. } | Schema::KeyedMap { .. } | Schema::AttrRecord { .. }
        )
        .then(crossing)
    }

    impl Drop for Crossing {
        fn drop(&mut self) {
            CROSSED.with(|crossed| crossed.set(crossed.get() - 1));
        }
    }

    /// A goal opened on the path: the trail's, or `(s, nothing)` for the emptiness
    /// of `s` [LN26, §5.1], which the lists beside it hold.
    pub(crate) fn opened(sub: &Schema, sup: &Schema) {
        let at = CROSSED.with(std::cell::Cell::get);
        OPENED.with_borrow_mut(|open| open.push((sub.clone(), sup.clone(), at)));
    }

    /// The goal opened last, closed.
    pub(crate) fn closed() {
        OPENED.with_borrow_mut(|open| {
            open.pop();
        });
    }

    /// A goal open on the path for as long as this is held.
    pub(crate) struct HeldOpen;

    /// Open a goal until what this gives back is dropped.
    pub(crate) fn held_open(sub: &Schema, sup: &Schema) -> HeldOpen {
        opened(sub, sup);
        HeldOpen
    }

    impl Drop for HeldOpen {
        fn drop(&mut self) {
            closed();
        }
    }

    /// A goal met again, which reads as its assumption [AC93, §1.5]. That stands
    /// only where a constructor lies between the two: a hypothesis read at a smaller
    /// value is an induction on the value, and one read at the same value proves
    /// anything. Contractive definitions are what is held to give it, and this is
    /// where every query under test is held to it. A goal the path did not open is
    /// one a test wrote on the list.
    pub(crate) fn met_again(sub: &Schema, sup: &Schema) {
        let now = CROSSED.with(std::cell::Cell::get);
        let at = OPENED.with_borrow(|open| {
            open.iter()
                .rev()
                .find(|(a, b, _)| a == sub && b == sup)
                .map(|(_, _, at)| *at)
        });
        assert!(
            at.is_none_or(|at| at < now),
            "{sub:?} below {sup:?} is met again under no constructor"
        );
    }

    /// Count a pair put to the set representation
    /// ([`Schema::descriptor_contained_in`]).
    pub(crate) fn read_by_the_sets() {
        READ_BY_THE_SETS.with(|read| read.set(read.get() + 1));
    }

    /// How many pairs the set representation was asked on this thread so far:
    /// read before and after a reading, what moved is how many it lowered.
    pub(crate) fn pairs_read_by_the_sets() -> u64 {
        READ_BY_THE_SETS.with(std::cell::Cell::get)
    }

    /// Count a meet's rest read below one of its complements
    /// ([`Schema::below_one_complement`]).
    pub(crate) fn read_a_complement_at_a_time() {
        COMPLEMENTS_READ.with(|read| read.set(read.get() + 1));
    }

    /// How many rests were read below a complement on this thread so far: read
    /// before and after a question, what moved is how many it asked.
    pub(crate) fn complements_read() -> u64 {
        COMPLEMENTS_READ.with(std::cell::Cell::get)
    }

    /// Note that a meet's reading asked `rule` of its members, where a count is running.
    pub(crate) fn asked_a_rule(rule: &'static str) {
        RULES.with_borrow_mut(|rules| rules.iter_mut().for_each(|rules| rules.push(rule)));
    }

    /// Run `query`, and give back the rules a meet's reading asked in it, in order.
    pub(crate) fn rules<T>(query: impl FnOnce() -> T) -> (T, Vec<&'static str>) {
        RULES.set(Some(Vec::new()));
        let answer = query();
        (
            answer,
            RULES
                .take()
                .expect("the list installed above is still there"),
        )
    }

    /// What one counted query asked.
    ///
    /// Both numbers, because either alone can be read wrong: `repeated` is the
    /// claim, and `asked` is what says the recorder was wired to the procedure
    /// at all. A count of zero repeats over a query that asked nothing is the
    /// shape a silent recorder gives, and it reads exactly like a good answer.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(crate) struct Counts {
        /// Goals the recursion was asked, counting a repeat once per ask.
        pub(crate) asked: usize,
        /// How many of those asks were of a pair already asked.
        pub(crate) repeated: usize,
        /// The most pairs the trail held at once.
        pub(crate) deepest: usize,
    }

    /// Run `query` with its goals counted, and give back what it asked.
    ///
    /// One count per thread: two at once would each be about part of the
    /// other's query, and a number about part of a query is not the number the
    /// argument needs.
    pub(crate) fn counted<T>(query: impl FnOnce() -> T) -> (T, Counts) {
        let (answer, table) = tabled(query);
        let counts = Counts {
            asked: table.values().map(|times| *times as usize).sum(),
            repeated: table.values().map(|times| (times - 1) as usize).sum(),
            deepest: DEEPEST.with(std::cell::Cell::get),
        };
        (answer, counts)
    }

    /// Run `query`, and give back every distinct goal it asked, each once.
    pub(crate) fn recorded<T>(query: impl FnOnce() -> T) -> (T, Vec<(Schema, Schema)>) {
        let (answer, table) = tabled(query);
        (answer, table.into_keys().collect())
    }

    /// Run `query` with the table installed, and hand the table back: every
    /// goal it asked, with how often.
    pub(crate) fn tabled<T>(query: impl FnOnce() -> T) -> (T, FxHashMap<(Schema, Schema), u32>) {
        ASKED.with(|asked| {
            let mut slot = asked.borrow_mut();
            assert!(slot.is_none(), "a count is already running on this thread");
            *slot = Some(FxHashMap::default());
        });
        DEEPEST.with(|deepest| deepest.set(0));
        let answer = query();
        let table = ASKED
            .with(|asked| asked.borrow_mut().take())
            .expect("the table installed above is still there");
        (answer, table)
    }

    /// Record the trail's depth after a push, where a count is running.
    pub(crate) fn trail(depth: usize) {
        DEEPEST.with(|deepest| deepest.set(deepest.get().max(depth)));
    }

    /// Record one goal, where a count is running.
    pub(crate) fn record(subject: &Schema, other: &Schema) {
        ASKED.with(|asked| {
            if let Some(table) = asked.borrow_mut().as_mut() {
                *table.entry((subject.clone(), other.clone())).or_insert(0) += 1;
            }
        });
    }
}

use crate::{
    Attribute, ClassIx, Constraint, DefIx, Field, Kind, LeafRelations, Openness, OperandIx,
    Relation, Schema, SeqShape,
};
use goals::Counts;

use super::held::HELD_AFTER;
use super::{Budget, DECISION_BUDGET};
use crate::ir::{MapClause, Polarity};
use crate::oracle::denotes_a_set_within;

/// Two classes that lay down no builtin layout, answered as the bindings answer
/// a plain Python class. The matrix workload's oracle, for the matrix's pairs:
/// an oracle that declines every class question leaves the class readings
/// unreachable, and a count over pairs nothing reaches is a count of nothing.
struct PlainClasses;

impl crate::descr::lower::Constants for PlainClasses {}

impl LeafRelations for PlainClasses {
    fn leaf_subtype(&self, sub: &Schema, sup: &Schema) -> Option<bool> {
        match (sub, sup) {
            (Schema::Instance(a), Schema::Instance(b)) => Some(a == b),
            _ => None,
        }
    }

    fn class_admits_kind(&self, _class: ClassIx, _kind: Kind) -> Option<bool> {
        None
    }

    fn direct_instance_of_kind(&self, _class: ClassIx, _kind: Kind) -> Option<bool> {
        Some(false)
    }

    fn kind_derives_from(&self, _kind: Kind, _class: ClassIx) -> Option<bool> {
        Some(false)
    }

    fn atom_denotes_a_set(&self, atom: &Schema) -> Option<bool> {
        Some(matches!(atom, Schema::Instance(_)))
    }

    /// A plain class's instances carry a dictionary, and it defines none of
    /// the names a record here asks about.
    fn attribute_reach(
        &self,
        _class: ClassIx,
        _name: &str,
    ) -> Option<crate::descr::classes::Reach> {
        Some(crate::descr::classes::Reach::Anything)
    }
}

/// What one query asked, with the verdict beside it.
///
/// The verdict is carried out so a test can say the query it counted was the
/// query it meant: a pair that stopped being decided would otherwise read as a
/// happy zero.
fn ask(sub: &Schema, sup: &Schema, defs: &[Schema]) -> (Relation, Counts) {
    goals::counted(|| sub.subtype_relation_under(sup, &PlainClasses, defs))
}

/// The goals one query asks twice.
fn repeated(sub: &Schema, sup: &Schema, defs: &[Schema]) -> usize {
    ask(sub, sup, defs).1.repeated
}

/// `list[T]`.
fn list_of(element: Schema) -> Schema {
    Schema::list(SeqShape::homogeneous(element))
}

/// A list nested `depth` deep over `leaf`.
fn nested_lists(depth: usize, leaf: Schema) -> Schema {
    (0..depth).fold(leaf, |inner, _| list_of(inner))
}

/// A record whose fields all carry `element`.
fn repeating_record(width: usize, element: &Schema) -> Schema {
    Schema::record(
        (0..width)
            .map(|index| Field {
                name: format!("f{index}").into(),
                schema: element.clone(),
                required: true,
            })
            .collect(),
        Openness::Closed,
    )
}

/// A tuple whose positions all carry `element`.
fn repeating_tuple(width: usize, element: &Schema) -> Schema {
    Schema::tuple(SeqShape::fixed((0..width).map(|_| element.clone())))
}

/// A refinement carrying one constraint.
fn refined(base: Schema, constraint: Constraint) -> Schema {
    Schema::Refine {
        base: Arc::new(base),
        constraints: vec![constraint].into(),
    }
}

/// A class met with the attributes its instances carry.
fn dataclass(class: ClassIx, width: usize) -> Schema {
    let fields = (0..width)
        .map(|i| Attribute {
            name: format!("f{i}").into(),
            schema: Schema::Int,
        })
        .collect::<Vec<_>>();
    Schema::meet([
        Schema::Instance(class),
        Schema::AttrRecord {
            fields: fields.into(),
        },
    ])
}

/// A recursive record, reached through the reference that names it.
fn tree_defs() -> Vec<Schema> {
    vec![Schema::KeyedMap {
        fields: vec![
            Field {
                name: "value".into(),
                schema: Schema::Int,
                required: true,
            },
            Field {
                name: "left".into(),
                schema: Schema::Ref(DefIx::new(0)),
                required: false,
            },
        ]
        .into(),
        defaults: Vec::new().into(),
    }]
}

// THEORY: repeated-goals-are-counted, regularity-bounds-the-goals
/// The counter is wired to the procedure, so a zero from it is a reading.
///
/// The control every count below needs. A recorder attached to nothing reports
/// no repeats for every query, which reads exactly like a procedure that
/// repeats nothing -- so what is asserted here is that goals arrive at all.
/// Stated as `asked` rather than as `repeated` on purpose: a shape that repeats
/// may stop under a change to the rules, and a control that went away with it
/// would leave every number below unwitnessed.
#[test]
fn the_counter_sees_the_goals_a_query_asks() {
    let narrow = list_of(list_of(Schema::Int));
    let wide = list_of(list_of(Schema::union([Schema::Int, Schema::Str])));
    let (verdict, counts) = ask(&narrow, &wide, &[]);
    assert_eq!(verdict, Relation::Holds);
    assert!(
        counts.asked >= 3,
        "the counter saw {} goal(s)",
        counts.asked
    );
    assert_eq!(counts.repeated, 0);
}

/// The shape a memo is usually proposed for: one goal, once per field.
#[test]
fn a_record_whose_fields_share_a_schema_repeats_no_goal() {
    let element = nested_lists(2, Schema::Int);
    let wider = nested_lists(2, Schema::union([Schema::Int, Schema::Str]));
    let narrow = repeating_record(8, &element);
    let wide = repeating_record(8, &wider);

    // The proof: every field's element is inside the wider one, which is one
    // goal reached once per field, and the field cache answers it after the
    // first.
    assert_eq!(ask(&narrow, &wide, &[]).0, Relation::Holds);
    assert_eq!(repeated(&narrow, &wide, &[]), 0);
    // And the refutation, which walks the same repeated goal the other way.
    let (verdict, counts) = ask(&wide, &narrow, &[]);
    assert_eq!(counts.repeated, 0);
    assert_ne!(verdict, Relation::Holds);
}

/// The same repetition in the container whose elements are reached by position.
#[test]
fn a_tuple_whose_positions_share_a_schema_repeats_no_goal() {
    let element = nested_lists(2, Schema::Int);
    let wider = nested_lists(2, Schema::union([Schema::Int, Schema::Str]));
    let narrow = repeating_tuple(8, &element);
    let wide = repeating_tuple(8, &wider);

    assert_eq!(ask(&narrow, &wide, &[]).0, Relation::Holds);
    assert_eq!(repeated(&narrow, &wide, &[]), 0);
    let (verdict, counts) = ask(&wide, &narrow, &[]);
    assert_eq!(counts.repeated, 0);
    assert_ne!(verdict, Relation::Holds);
}

// THEORY: repeated-goals-are-counted
/// The width the page names, so the number it states is the number here.
#[test]
fn a_record_of_thirty_two_fields_sharing_one_schema_repeats_no_goal() {
    let element = nested_lists(2, Schema::Int);
    let wider = nested_lists(2, Schema::union([Schema::Int, Schema::Str]));
    let narrow = repeating_record(32, &element);
    let wide = repeating_record(32, &wider);
    assert_eq!(ask(&narrow, &wide, &[]).0, Relation::Holds);
    assert_eq!(repeated(&narrow, &wide, &[]), 0);
}

// THEORY: repeated-goals-are-counted
/// The matrix's own pairs, each counted on its own.
///
/// The structural readings' slow set, which the three older workloads do not
/// carry: a refinement on both sides, two sequences read as stars, a class met
/// with its attributes, a complement, and a reference on the supertype's side.
/// Every pair is one query, so the number is per query and not a total over the
/// matrix -- a budget is per query too.
///
/// A class met with its attributes is the row that would repeat. The union
/// distribution asks the meet of each branch and the meet rule its members below
/// the whole union, with no cache between the two, so the class is read by where
/// its own instance stands before either asks a goal.
#[test]
fn no_pair_of_the_matrix_repeats_a_goal() {
    let long_list = refined(list_of(Schema::Int), Constraint::MinLen(2));
    let positive = refined(Schema::Int, Constraint::Ge(OperandIx::new(0)));
    let long_text = refined(Schema::Str, Constraint::MinLen(1));
    let longer_list = refined(list_of(Schema::Int), Constraint::MinLen(3));
    let bare_list = list_of(Schema::Int);
    let strings = list_of(Schema::Str);
    let nested = list_of(list_of(Schema::Int));
    let point = dataclass(ClassIx::new(0), 2);
    let kinds = Schema::union([Schema::Int, Schema::Str]);
    let optional = Schema::union([Schema::Int, Schema::NoneType]);
    let not_int = Schema::Complement(Arc::new(Schema::Int));
    let a_class = Schema::Instance(ClassIx::new(1));
    let own_class = Schema::Instance(ClassIx::new(0));
    let defs = tree_defs();
    let tree = Schema::Ref(DefIx::new(0));
    let none: &[Schema] = &[];

    let matrix: Vec<(&str, &Schema, &Schema, &[Schema])> = vec![
        ("a bound against a sign", &long_list, &positive, none),
        ("a sign against a bound", &positive, &long_list, none),
        ("a bound below a looser one", &longer_list, &long_list, none),
        ("two element kinds apart", &long_list, &strings, none),
        ("an element against a nesting", &long_list, &nested, none),
        (
            "a bare sequence against a bound",
            &bare_list,
            &long_list,
            none,
        ),
        (
            "a word bound against a list one",
            &long_text,
            &long_list,
            none,
        ),
        (
            "a refinement below its own base",
            &long_list,
            &bare_list,
            none,
        ),
        ("a class against a union of kinds", &point, &kinds, none),
        ("a class against an optional", &point, &optional, none),
        ("a class against one kind", &point, &Schema::Int, none),
        (
            "a class against the class it is built on",
            &point,
            &own_class,
            none,
        ),
        ("a complement against a class", &not_int, &a_class, none),
        ("a complement against a meet", &not_int, &point, none),
        ("a class against a fixpoint", &point, &tree, &defs),
        ("a sequence against a fixpoint", &bare_list, &tree, &defs),
    ];

    for (name, sub, sup, defs) in matrix {
        let (_, counts) = ask(sub, sup, defs);
        assert!(counts.asked > 0, "{name} asked no goal at all");
        assert_eq!(counts.repeated, 0, "{name}");
    }
}

/// A dataclass below a union of dataclasses asks the branch its instance may be in, and
/// one below a union it is in no branch of asks nothing: the class alone and the attributes
/// alone, each against the whole union, prove neither pair.
#[test]
fn a_dataclass_below_a_union_of_dataclasses_asks_one_branch() {
    let subject = dataclass(ClassIx::new(0), 2);
    let others = || (1..6).map(|class| dataclass(ClassIx::new(class), 2));
    let none_holds_it = Schema::union(others().chain([Schema::NoneType]));
    let one_holds_it = Schema::union(others().chain([dataclass(ClassIx::new(0), 1)]));

    let (refuted, counts) = ask(&subject, &none_holds_it, &[]);
    assert_eq!((refuted, counts.asked), (Relation::Fails, 1));
    // The pair, the branch, and its class and attributes, two goals each.
    let (proved, counts) = ask(&subject, &one_holds_it, &[]);
    assert_eq!(proved, Relation::Holds);
    assert!(counts.asked <= 8, "{} goals", counts.asked);
    assert_eq!(counts.repeated, 0);
}

/// A fixed pair of unions: the subject the product rule splits across the
/// branches of [`product_split`], where no single branch contains it.
fn product_subject() -> Schema {
    Schema::tuple(SeqShape::fixed([
        Schema::union([Schema::Int, Schema::Str, Schema::Bytes]),
        Schema::union([Schema::Int, Schema::Str]),
    ]))
}

/// The union of pairs that covers [`product_subject`] only taken together, no two of them
/// alike at a position, so none joins another.
fn product_split() -> Schema {
    let pair = |a: Schema, b: Schema| Schema::tuple(SeqShape::fixed([a, b]));
    let or = |other: Schema| Schema::union([Schema::Int, other]);
    Schema::union([
        pair(Schema::Int, or(Schema::NoneType)),
        pair(Schema::Str, or(Schema::Bytes)),
        pair(Schema::Bytes, or(Schema::Float)),
        pair(
            Schema::union([Schema::Int, Schema::Str, Schema::Bytes]),
            Schema::Str,
        ),
    ])
}

/// Every distinct subtree of `schema`, and of every definition it can reach.
///
/// The set regularity is about: a schema is a finite tree with back edges, so
/// unfolding it forever reaches only these, and a goal the procedure asks is
/// a pair of them unless a rule built a term of its own. Beside them, the record
/// each refinement of a record leaves under its length bounds, one term per
/// refinement, which the record reading asks in its place, and the widened
/// unfolding of each term naming a definition, which the set representation
/// reads ([`read_widened`](crate::descr::lower::read_widened)) and the rules
/// are asked of before it builds. Where one of them bounds a length, by a constraint or by
/// a shape of a few keys or members at most, the kinds a class derives from stand beside
/// them too, each whole
/// ([`kinds_of_copies`](super::copies::kinds_of_copies)): a member is counted by whether it
/// holds one, and there are nine whatever the query.
fn subterms(schema: &Schema, defs: &[Schema]) -> Vec<Schema> {
    fn collect(schema: &Schema, out: &mut Vec<Schema>) {
        if !out.contains(schema) {
            out.push(schema.clone());
        }
        for child in schema.children() {
            collect(child, out);
        }
    }
    let mut out = Vec::new();
    collect(schema, &mut out);
    for body in defs {
        collect(body, &mut out);
    }
    // A record under length bounds counting its names is read as the record they
    // leave, a term the record reading builds of its own: a refinement of a record
    // through `the_record_a_count_requires`, a meet of records and bounds through
    // `the_record_a_length_leaves`, one per such subterm.
    let budget = Budget::new(DECISION_BUDGET);
    let cx = super::Cx::new(&super::NoLeafRelations, defs, &budget);
    let left: Vec<Schema> = out
        .iter()
        .filter_map(|term| match term {
            Schema::Refine { .. } => super::records::the_record_a_count_requires(term, &cx),
            Schema::Intersection(members) => {
                super::records::the_record_a_length_leaves(members, &cx)
            }
            _ => None,
        })
        .collect();
    for record in &left {
        collect(record, &mut out);
    }
    let bounds_a_length = |term: &Schema| {
        matches!(term, Schema::Refine { constraints, .. }
        if constraints.iter().any(|bound| {
            matches!(bound, Constraint::MinLen(_) | Constraint::MaxLen(_))
        })) || term
            .lengths_held(&super::NoLeafRelations)
            .is_some_and(|(_, most)| most.is_some())
    };
    if out.iter().any(bounds_a_length) {
        for (_, whole) in super::copies::kinds_of_copies(super::copies::Of::AnyKind) {
            collect(&whole, &mut out);
        }
    }
    // A term naming a definition is read by the sets one unfolding deep, each
    // reference past it cut to the top, and whether that reading can be empty is
    // asked of the rules first (`the_rules_find_a_value`): a query of its own over
    // the unfolding, which holds no reference, so its goals are its subterms'.
    let unfolded: Vec<Schema> = out
        .iter()
        .filter(|term| term.has_reference())
        .map(|term| term.unfolded(defs, crate::descr::lower::UNFOLDS, Polarity::Widen))
        .collect();
    for term in &unfolded {
        collect(term, &mut out);
    }
    out
}

/// The distinct goals a query asks, against the pairs of the subterms its two
/// sides hold together.
///
/// The query is one term, the subject less the supertype, whose emptiness
/// [FCB08, §6.9] decides over "the atoms that occur in" it, both sides' at
/// once; the rules read it so too, asking a set declined against a complement
/// below the subject's complement, a subterm of one side below another of the
/// same side. So a goal pairs any two of the subterms, and a pair of one
/// subterm of each side counts fewer than a query asks:
/// `¬set ⊆ ¬None ∪ ¬ℓ` asks 40 goals over 3 x 5 of those.
fn distinct_against_subterm_pairs(sub: &Schema, sup: &Schema, defs: &[Schema]) -> (usize, usize) {
    let (_, counts) = ask(sub, sup, defs);
    let mut held = subterms(sub, defs);
    for term in subterms(sup, defs) {
        if !held.contains(&term) {
            held.push(term);
        }
    }
    (counts.asked - counts.repeated, held.len() * held.len())
}

/// Whether `term` is in the closure the goals of a query over `subterms` are
/// drawn from.
///
/// A rule asks a pair of the children of the pair it was asked, or unfolds a
/// reference into the definition `subterms` holds, except in twelve places. The
/// product rule meets a component with the complement of a branch's
/// component, one conjunct per narrowing, so what it asks is a meet of
/// subterms and of their complements. The union rule asks the subject against
/// the branches it can meet, which is a union of some members of a union among
/// the subterms, at any depth ([`members_at_every_depth`]): the rules read a
/// nested union as its members, so `X ∪ (Y ∪ ¬c)` is respelled `X ∪ Y`, which
/// names members of two subterms, and a rule may keep one whole; a member of a meet is
/// such a union too, where the meet is a difference pushed to its atoms. A pair every
/// decider declined against a complement is asked as the meet of the subject
/// and the inner set below the bottom, and as the inner set below the
/// subject's complement. A split's half is a meet of signed subterms asked as
/// any subject is, so the subject's complement there is the complement of such
/// a meet. A sequence or a mapping below a union asks its item against the
/// union of what the branches hold at one position, which are children of the
/// branches ([`readings::an_item_outside`]). A meet of sequences, of sets or of
/// mappings is asked as the one of its parts' meets
/// ([`one_container_of`]), and a meet of refinements of one base as the one
/// refinement of it ([`one_refinement_among`]). A meet's complements moved to its
/// supertype make a union of subterms. The branches of a union that agree in every part but
/// one are asked as one branch holding the union of what they hold there, beside the
/// branches that join with none ([`joined_at_a_part`](super::joined_at_a_part)), and what a split leaves of a part there
/// is the part less that union. A meet read against its complements
/// keeps of each what its other members do not settle, the complement of a meet of some of
/// a meet's members. A container cut by length is asked at one length, a set or a mapping
/// under both bounds there, for each length to a constant
/// ([`counted::LONGEST_ASKED`](super::counted::LONGEST_ASKED)).
/// And a complement or a meet folds to a bound, the top or the bottom.
/// What is left out of a joined branch, or of a part joined there, is asked as its complement.
/// Each of the twelve is a subset, a sign or a meet of the subterms, the sign of such a
/// meet, a union of those at one part or its sign, or one of them at one of those lengths,
/// so the closure is finite because they are.
fn in_closure(term: &Schema, subterms: &[Schema]) -> bool {
    let signed = |t: &Schema| {
        subterms.contains(t) || matches!(t, Schema::Complement(inner) if subterms.contains(inner))
    };
    let built = |t: &Schema| match t {
        Schema::Union(members) => members.iter().all(|m| one_container_of(m, subterms)),
        t => one_container_of(t, subterms),
    };
    let of_a_union = |members: &[Schema]| {
        subterms.iter().any(|union| match union {
            Schema::Union(theirs) => {
                let read = members_at_every_depth(theirs);
                members.iter().all(|m| read.contains(&m))
            }
            _ => false,
        })
    };
    // A branch joined at a conjunct whose union folds to the top keeps the others.
    let a_meet_of_signed =
        |t: &Schema| matches!(t, Schema::Intersection(members) if members.iter().all(signed));
    let less_a_meet = |t: &Schema| {
        matches!(t, Schema::Complement(inner)
            if matches!(&**inner, Schema::Intersection(members) if members.iter().all(signed)))
    };
    let less_a_union = |t: &Schema| {
        matches!(t, Schema::Complement(inner)
            if matches!(&**inner, Schema::Union(members) if members.iter().all(signed)))
    };
    let less_a_container =
        |t: &Schema| matches!(t, Schema::Complement(inner) if one_container_of(inner, subterms));
    match term {
        _ if signed(term) || one_refinement_among(term, subterms) => true,
        Schema::Nothing | Schema::Anything(_) => true,
        Schema::Intersection(members) => members.iter().all(|m| {
            signed(m)
                || built(m)
                || less_a_container(m)
                || less_a_meet(m)
                || less_a_union(m)
                || matches!(m, Schema::Union(theirs)
                    if of_a_union(theirs) || theirs.iter().all(signed))
        }),
        Schema::Complement(_) => less_a_meet(term) || less_a_union(term) || less_a_container(term),
        Schema::Union(members) => {
            members.iter().all(|member| {
                subterms.contains(member)
                    || a_meet_of_signed(member)
                    || one_container_of(member, subterms)
            }) || of_a_union(members)
        }
        _ => built(term),
    }
}

/// Whether `term` is the refinement a meet of refinements of one base is asked as
/// ([`emptiness::one_refinement_of`](super::emptiness::one_refinement_of)): the base
/// under constraints the subterms refine it by, in the constructor's order. A
/// subterm refining a refinement of the base refines the base, since the constructor
/// reads the two as one refinement of it. Finitely many sets of those constraints
/// exist.
fn one_refinement_among(term: &Schema, subterms: &[Schema]) -> bool {
    let Schema::Refine { base, constraints } = term else {
        return false;
    };
    let refines_by = |one: &Constraint| {
        subterms.iter().any(|t| {
            matches!(t, Schema::Refine { base: theirs, constraints }
                if innermost_of(theirs) == &**base && constraints.contains(one))
        })
    };
    constraints.iter().all(refines_by)
}

/// The schema a chain of refinements refines, `schema` itself where it refines none.
fn innermost_of(mut schema: &Schema) -> &Schema {
    while let Schema::Refine { base, .. } = schema {
        schema = base;
    }
    schema
}

/// Whether `term` is a container a meet of them among `subterms` is asked as
/// ([`readings::a_meet_of_sequences_as_one`]): at each position the meet of the
/// items the subterms hold there, under bounds the subterms carry. A set's element and
/// a mapping's fields, keys and values are read alike
/// ([`readings::a_meet_of_containers_as_one`]).
///
/// The product step of [LN26, §5.1], which pushes the intersection below the
/// constructor and argues that "only a finite number of such new types are
/// created": an item is a meet of signed subterms, a bound one a subterm
/// carries, and finitely many of each exist.
fn one_container_of(term: &Schema, subterms: &[Schema]) -> bool {
    let signed = |t: &Schema| {
        subterms.contains(t) || matches!(t, Schema::Complement(inner) if subterms.contains(inner))
    };
    let (one, bounds) = match term {
        Schema::Refine { base, constraints } => (&**base, &constraints[..]),
        one => (one, &[][..]),
    };
    let item = |item: &Schema| match item {
        Schema::Nothing | Schema::Anything(_) => true,
        Schema::Intersection(members) => members.iter().all(signed),
        item => signed(item),
    };
    // A part holds one item, or the union of what several branches hold there.
    let item = |part: &Schema| match part {
        Schema::Union(members) => item(part) || members.iter().all(item),
        part => item(part),
    };
    let parts = match one {
        Schema::Seq { shape, .. } => shape.prefix.iter().chain(shape.tail.as_deref()).all(item),
        Schema::Coll { element, .. } => item(element),
        Schema::KeyedMap { fields, defaults } => {
            fields.iter().all(|field| item(&field.schema))
                && defaults
                    .iter()
                    .all(|clause| item(&clause.key) && item(&clause.value))
        }
        _ => false,
    };
    let at_one_length = matches!(bounds, [Constraint::MinLen(least), Constraint::MaxLen(most)]
        if least == most && *most <= super::counted::LONGEST_ASKED);
    parts
        && (at_one_length
            || bounds.iter().all(|bound| {
                subterms.iter().any(
                |t| matches!(t, Schema::Refine { constraints, .. } if constraints.contains(bound)),
            )
            }))
}

/// A union's members at every depth: each nested union itself, which a rule
/// asking a union of some members keeps whole, and the members the rules read
/// through it ([`flat_members`](super::flat_members)). A finite tree holds
/// finitely many.
fn members_at_every_depth(members: &[Schema]) -> Vec<&Schema> {
    let mut found = Vec::new();
    let mut pending: Vec<&Schema> = members.iter().collect();
    while let Some(member) = pending.pop() {
        found.push(member);
        if let Schema::Union(inner) = member {
            pending.extend(inner.iter());
        }
    }
    found
}

/// `subterms`, with each mapping beside the mapping its constructor builds of
/// the same fields and clauses.
///
/// A drawn mapping may hold its clauses in an order no constructor gives, and a
/// rule that rebuilds it asks it in the constructor's: one term, which the
/// product, building every mapping through the constructor, holds in that
/// order alone.
fn in_the_constructors_spelling(mut subterms: Vec<Schema>) -> Vec<Schema> {
    let rebuilt: Vec<Schema> = subterms
        .iter()
        .filter_map(|term| match term {
            Schema::KeyedMap { fields, defaults } => {
                Some(Schema::keyed_map(fields.to_vec(), defaults.to_vec()))
            }
            _ => None,
        })
        .collect();
    for term in rebuilt {
        if !subterms.contains(&term) {
            subterms.push(term);
        }
    }
    subterms
}

/// The subterms a query over `sub` and `sup` draws its goals from: theirs, those of
/// each side with its complements read against each other, as a root pair the rules
/// decline is asked ([`Schema::complements_canceled`]), those of each side with its
/// complements pushed to its atoms ([`Schema::complements_pushed_to_atoms`]), as spelled and
/// after they are read against each other, and those of the pair's difference, read the same
/// four ways. A meet read a complement at a time pushes the ones beside it as they are
/// spelled, one another makes redundant among them (`Schema::below_one_complement`).
///
/// Beside them stand the complements of all of those pushed to their atoms, as a part's
/// meet is read by the sets it complements (`a_meet_read_by_its_complements_below`): one for
/// each subterm, and none of a pushed one, which holds no complement to push.
fn drawn_from(sub: &Schema, sup: &Schema, defs: &[Schema]) -> Vec<Schema> {
    let settled = |schema: &Schema| denotes_a_set_within(schema, &PlainClasses, defs);
    // A root pair every reading leaves open is asked as its difference read empty, a
    // conjunct of its supertype at a time (`below_by_its_difference`).
    let conjuncts = match sup {
        Schema::Intersection(conjuncts) => conjuncts.to_vec(),
        sup => vec![sup.clone()],
    };
    let differences = conjuncts
        .into_iter()
        .map(|conjunct| Schema::meet_within([sub.clone(), conjunct.complement()], defs));
    let found = [sub.clone(), sup.clone()]
        .into_iter()
        .chain(differences)
        .flat_map(|side| {
            let fewer = side.complements_canceled(&settled);
            let pushed = side.complements_pushed_to_atoms();
            let pushed_after = fewer.as_ref().and_then(Schema::complements_pushed_to_atoms);
            [Some(side), fewer, pushed, pushed_after]
        })
        .flatten()
        .flat_map(|side| subterms(&side, defs))
        .collect::<Vec<_>>();
    let outside: Vec<Schema> = found
        .iter()
        .filter_map(|term| term.clone().complement().complements_pushed_to_atoms())
        .flat_map(|pushed| subterms(&pushed, &[]))
        .collect();
    in_the_constructors_spelling([found, outside].concat())
}

/// The goals a query asks that fall outside the closure of its subterms, and
/// how many of the goals inside it are built rather than found.
fn outside_the_closure(
    sub: &Schema,
    sup: &Schema,
    defs: &[Schema],
) -> (Vec<(Schema, Schema)>, usize) {
    let (_, asked) = goals::recorded(|| sub.subtype_relation_under(sup, &PlainClasses, defs));
    let found = drawn_from(sub, sup, defs);
    let built = asked
        .iter()
        .filter(|(a, b)| !found.contains(a) || !found.contains(b))
        .count();
    let outside = asked
        .into_iter()
        .filter(|(a, b)| !in_closure(a, &found) || !in_closure(b, &found))
        .collect();
    (outside, built)
}

/// A product over `kinds` against the products of every two of them, less
/// the last `missing`: the shape the product rule narrows most.
fn corners(kinds: &[Schema], missing: usize) -> (Schema, Schema) {
    let pair = |a: &Schema, b: &Schema| Schema::tuple(SeqShape::fixed([a.clone(), b.clone()]));
    let any = Schema::union(kinds.iter().cloned());
    let mut products: Vec<Schema> = kinds
        .iter()
        .flat_map(|a| kinds.iter().map(move |b| (a, b)))
        .map(|(a, b)| pair(a, b))
        .collect();
    products.truncate(products.len() - missing);
    (pair(&any, &any), Schema::union(products))
}

/// The shapes the budget is measured over, the recursive pairs the trail is
/// for, and the product rule's split, each with the definitions it reads.
fn measured_pairs() -> Vec<(Schema, Schema, Vec<Schema>)> {
    let element = nested_lists(2, Schema::Int);
    let wider = nested_lists(2, Schema::union([Schema::Int, Schema::Str]));
    let tree = tree_defs();
    let list_tree = vec![Schema::union([
        Schema::Int,
        list_of(Schema::Ref(DefIx::new(0))),
    ])];
    vec![
        (
            repeating_record(8, &element),
            repeating_record(8, &wider),
            vec![],
        ),
        (
            repeating_tuple(6, &element),
            repeating_tuple(6, &wider),
            vec![],
        ),
        (
            nested_lists(6, Schema::Bool),
            nested_lists(6, Schema::Int),
            vec![],
        ),
        (
            Schema::Ref(DefIx::new(0)),
            Schema::union([Schema::Ref(DefIx::new(0)), Schema::Str]),
            tree.clone(),
        ),
        (Schema::Ref(DefIx::new(0)), Schema::Ref(DefIx::new(0)), tree),
        (
            Schema::Ref(DefIx::new(0)),
            Schema::union([Schema::Int, list_of(Schema::ANYTHING)]),
            list_tree.clone(),
        ),
        (
            list_of(Schema::Ref(DefIx::new(0))),
            Schema::Ref(DefIx::new(0)),
            list_tree,
        ),
        (product_subject(), product_split(), vec![]),
    ]
}

// THEORY: regularity-bounds-the-goals
/// Every goal a query asks is a pair drawn from the closure of its subterms.
///
/// The closure is finite, so the distinct goals number at most its square, and
/// a recursion whose pairs are drawn from a finite set and whose trail cuts a
/// pair that comes back terminates without a budget. That is the argument
/// [FCB08, §6.9] makes over `N(A)`, which the closure stands in for -- finite by
/// the argument of [LN26, §5.1], since a narrowing builds new atoms and finitely
/// many -- and [HVP05, Thm. 4] makes over its automaton's states. What a test can hold is the premise: no rule builds a
/// term outside the closure. The product shapes build one narrowing per branch
/// and position, and the last shape a union of the branches its subject can
/// meet, so each is also held to have built something, which keeps the row
/// from passing on a shape that never reached the rule.
#[test]
fn every_goal_a_query_asks_is_drawn_from_the_closure_of_its_subterms() {
    let kinds = [Schema::Int, Schema::Str, Schema::Bytes, Schema::NoneType];
    let (product, all) = corners(&kinds, 0);
    let (_, all_but_one) = corners(&kinds, 1);
    assert_eq!(ask(&product, &all, &[]).0, Relation::Holds);
    assert_eq!(ask(&product, &all_but_one, &[]).0, Relation::Fails);
    // A branch refutes and another shares no value with the subject, so the
    // union rule asks the subject against the two it can meet.
    let words = Schema::set(Schema::union([Schema::Int, Schema::Str]));
    let split_by_kind = Schema::union([
        Schema::set(Schema::Int),
        Schema::set(Schema::Str),
        Schema::NoneType,
    ]);
    assert_eq!(ask(&words, &split_by_kind, &[]).0, Relation::Fails);
    // A record whose field takes the four kinds, against the records fixing
    // it: the record rule narrows the field by each member's. The members are
    // apart in a second field too, so no two of them join into one.
    let record = |field: Schema, beside: Schema| {
        let named = |name: &str, schema: Schema| crate::ir::Field {
            name: name.into(),
            schema,
            required: true,
        };
        Schema::record(
            vec![named("a", field), named("b", beside)],
            crate::ir::Openness::Closed,
        )
    };
    let member = |kind: &Schema| record(kind.clone(), Schema::union([Schema::Int, kind.clone()]));
    let split = record(Schema::union(kinds.iter().cloned()), Schema::Int);
    let by_kind = Schema::union(kinds.iter().map(member));
    let by_kind_but_one = Schema::union(kinds.iter().skip(1).map(member));
    assert_eq!(ask(&split, &by_kind, &[]).0, Relation::Holds);
    assert_eq!(ask(&split, &by_kind_but_one, &[]).0, Relation::Fails);
    // The products of every two kinds join into the product, which is the subject.
    assert_eq!(outside_the_closure(&product, &all, &[]).0, []);
    let built = [
        (product, all_but_one),
        (product_subject(), product_split()),
        (words, split_by_kind),
        (split.clone(), by_kind),
        (split, by_kind_but_one),
    ];
    for (sub, sup) in &built {
        let (outside, built) = outside_the_closure(sub, sup, &[]);
        assert_eq!(outside, [], "{sub:?} <= {sup:?} asked outside the closure");
        assert!(built >= 1, "{sub:?} <= {sup:?} built no goal of its own");
    }
    for (sub, sup, defs) in measured_pairs() {
        let (outside, _) = outside_the_closure(&sub, &sup, &defs);
        assert_eq!(outside, [], "{sub:?} <= {sup:?} asked outside the closure");
    }
}

// THEORY: regularity-bounds-the-goals, a-pair-is-split-on-one-set
/// A split's halves, asked of their parts once every set's halves declined
/// before the rules and the sets, ask goals inside the closure.
///
/// `J ⊆ {ref: a} ∪ (J ∧ ¬{ref: b})` is refuted only there: the half inside
/// `{ref: b}` is a value of the set the supertype complements. A half is a meet
/// of signed subterms, and its parts are asked as any pair's are, with no split
/// below the one under way.
#[test]
fn a_split_asks_its_halves_past_the_rules_inside_the_closure() {
    let json = Schema::Ref(DefIx::new(0));
    let defs = vec![Schema::union([
        Schema::NoneType,
        Schema::Bool,
        Schema::Int,
        Schema::Float,
        Schema::Str,
        list_of(json.clone()),
        Schema::keyed_map(
            Vec::new(),
            vec![crate::ir::MapClause {
                key: Schema::Str,
                value: json.clone(),
            }],
        ),
    ])];
    let record = |word: usize| {
        Schema::record(
            vec![crate::ir::Field {
                name: "ref".into(),
                schema: Schema::Literal(crate::ir::ConstIx::new(word)),
                required: true,
            }],
            crate::ir::Openness::Closed,
        )
    };
    let renamed = Schema::union([
        record(0),
        Schema::meet([json.clone(), record(1).complement()]),
    ]);
    let (answer, asked) =
        goals::recorded(|| json.subtype_relation_under(&renamed, &super::tests::Words, &defs));
    assert_eq!(answer, Relation::Fails);
    let found = [subterms(&json, &defs), subterms(&renamed, &defs)].concat();
    let outside: Vec<_> = asked
        .into_iter()
        .filter(|(a, b)| !in_closure(a, &found) || !in_closure(b, &found))
        .collect();
    assert!(outside.is_empty(), "asked outside the closure: {outside:?}");
}

// THEORY: regularity-bounds-the-goals
/// A split's half that declines against a complement is asked as the inner
/// set below the half's complement, the complement of a meet of signed
/// subterms, inside the closure.
///
/// `¬set ⊆ ¬None ∪ ¬ℓ`, for a literal `ℓ`, splits on `ℓ`, and the half
/// `¬set ∧ ℓ`, narrowed to the branch `¬None` it meets, asks
/// `None ⊆ ¬(ℓ ∧ ¬set)`; the other half asks `ℓ` below `¬(None ∧ ¬set)`.
#[test]
fn a_half_asked_below_a_complement_asks_inside_the_closure() {
    use crate::ir::{CollKind, ConstIx, Spelling};
    let sub = Schema::Complement(Arc::new(Schema::Coll {
        container: CollKind::Set,
        element: Arc::new(Schema::Anything(Spelling::Top)),
    }));
    let sup = Schema::union([
        Schema::NoneType.complement(),
        Schema::Literal(ConstIx::new(0)).complement(),
    ]);
    let (outside, built) = outside_the_closure(&sub, &sup, &[]);
    assert_eq!(outside, [], "asked outside the closure");
    assert!(built >= 1, "built no goal of its own");
    // Measured at forty, past the fifteen pairs of one subterm of each side
    // and within the sixty-four of the eight the two sides hold.
    let (distinct, pairs) = distinct_against_subterm_pairs(&sub, &sup, &[]);
    assert!(
        distinct <= pairs,
        "{distinct} distinct goals over {pairs} pairs"
    );
}

// THEORY: regularity-bounds-the-goals
/// A root pair whose complements cancel is asked as the pair they leave, inside the closure
/// of that pair's subterms, at the root and under an item.
#[test]
fn a_pair_whose_complements_cancel_is_asked_inside_the_closure() {
    use crate::ir::{Attribute, ClassIx, Field, Openness};
    let link = Schema::Ref(DefIx::new(0));
    let next = Field {
        name: "next".into(),
        schema: link.clone(),
        required: true,
    };
    let defs = [Schema::union([
        Schema::NoneType,
        Schema::record(vec![next], Openness::Closed),
    ])];
    // Whether a scalar carries the attribute is unread, so no plain value outside the two
    // meets ends the pair before a goal is built.
    let holding = |name: &str| {
        Schema::attr_record(vec![Attribute {
            name: name.into(),
            schema: Schema::Int,
        }])
    };
    let (one, two) = (holding("k"), holding("m"));
    let class = Schema::Instance(ClassIx::new(0));
    let either = Schema::meet([link.clone().complement(), class.clone().complement()]).complement();
    let met = |members: &[&Schema]| Schema::meet(members.iter().map(|member| (*member).clone()));
    // Two branches apart in one conjunct join, the two halves of the texts among them, and
    // two apart in two do not.
    let split = Schema::union([
        met(&[&one, &link]),
        met(&[&one, &class, &Schema::Str]),
        met(&[&one, &class, &Schema::Str.complement()]),
    ]);
    let apart = Schema::union([met(&[&one, &two, &link]), met(&[&one, &class])]);
    let sub = met(&[&one, &either]);
    for (sub, sup) in [
        (sub.clone(), split.clone()),
        (list_of(sub), list_of(split)),
        (met(&[&one, &two, &either]), apart),
    ] {
        assert_eq!(ask(&sub, &sup, &defs).0, Relation::Holds);
        let (outside, built) = outside_the_closure(&sub, &sup, &defs);
        assert_eq!(outside, [], "{sub:?} <= {sup:?} asked outside the closure");
        assert!(built >= 1, "{sub:?} <= {sup:?} built no goal of its own");
    }
}

// THEORY: regularity-bounds-the-goals
/// A field's split by a set asks what each half leaves of the field, inside the closure:
/// with its complements canceled, and with them pushed to their atoms.
#[test]
fn a_field_asked_below_its_split_is_asked_inside_the_closure() {
    use crate::ir::{Constraint, Field, Openness};
    let json = Schema::Ref(DefIx::new(0));
    let defs = [Schema::union([
        Schema::NoneType,
        Schema::Int,
        list_of(json.clone()),
    ])];
    let lists = list_of(Schema::ANYTHING);
    let short = Schema::refine(lists.clone(), vec![Constraint::MaxLen(1)]);
    let guard = Schema::union([lists.complement(), short]);
    let (ints, words) = (list_of(Schema::Int), Schema::Str);
    let field = |schema: Schema| {
        let field = Field {
            name: "d".into(),
            schema,
            required: true,
        };
        Schema::record(vec![field], Openness::Closed)
    };
    for whole in [ints.clone(), Schema::union([ints, words])] {
        for beside in [None, Some(json.clone())] {
            let half =
                |by: Schema| Schema::meet([whole.clone(), by].into_iter().chain(beside.clone()));
            let split = [half(guard.clone()), half(guard.clone().complement())].map(field);
            let (sub, sup) = (field(whole.clone()), Schema::union(split));
            let (outside, built) = outside_the_closure(&sub, &sup, &defs);
            assert_eq!(outside, [], "{sub:?} <= {sup:?} asked outside the closure");
            assert!(built >= 1, "{sub:?} <= {sup:?} built no goal of its own");
        }
    }
}

// THEORY: regularity-bounds-the-goals
/// The complement of a conditional, `¬((x ∧ y) ∨ (¬x ∧ z))` for a list, a class and a
/// recursive set, is proved below the conditional of the complements once each is pushed
/// to its atoms, and every goal of the pair pushed so is of the closure.
#[test]
fn a_pair_asked_with_its_complements_pushed_in_is_asked_inside_the_closure() {
    use crate::ir::{ClassIx, Field, Openness};
    let next = Field {
        name: "next".into(),
        schema: Schema::Ref(DefIx::new(0)),
        required: true,
    };
    let link = Schema::record(vec![next], Openness::Closed);
    let defs = [Schema::union([Schema::NoneType, link])];
    let not = |schema: &Schema| schema.clone().complement();
    let when = |x: &Schema, y: &Schema, z: &Schema| {
        let (held, missed) = ([x.clone(), y.clone()], [not(x), z.clone()]);
        Schema::union([Schema::meet(held), Schema::meet(missed)])
    };
    let (x, y) = (list_of(Schema::Int), Schema::Instance(ClassIx::new(0)));
    let z = Schema::Ref(DefIx::new(0));
    let (sub, sup) = (when(&x, &y, &z).complement(), when(&x, &not(&y), &not(&z)));
    assert_eq!(ask(&sub, &sup, &defs).0, Relation::Holds);
    let (outside, built) = outside_the_closure(&sub, &sup, &defs);
    assert_eq!(outside, [], "{sub:?} <= {sup:?} asked outside the closure");
    assert!(built >= 1, "{sub:?} <= {sup:?} built no goal of its own");
}

// THEORY: regularity-bounds-the-goals
/// A mapping drawn with its clauses in an order no constructor gives is asked,
/// where a rule rebuilds it, in the constructor's order: one term, inside the
/// closure.
#[test]
fn a_mapping_a_rule_rebuilds_is_asked_inside_the_closure() {
    use crate::ir::{ConstIx, Constraint, MapClause, OperandIx, Spelling};
    let top = || Schema::Anything(Spelling::Top);
    let map = |defaults: Vec<MapClause>| Schema::KeyedMap {
        fields: Vec::new().into(),
        defaults: defaults.into(),
    };
    let clause = |key: Schema, value: Schema| MapClause { key, value };
    let sub = Schema::Refine {
        base: Arc::new(map(vec![clause(
            Schema::Str,
            Schema::Anything(Spelling::Any),
        )])),
        constraints: vec![Constraint::Ge(OperandIx::new(0))].into(),
    };
    let sup = Schema::Union(
        vec![
            Schema::Complement(Arc::new(map(vec![clause(Schema::Str, top())]))),
            Schema::Ref(DefIx::new(0)),
        ]
        .into(),
    );
    // The literal's clause first, as the drawn bodies hold it.
    let unordered = map(vec![
        clause(Schema::Literal(ConstIx::new(3)), top()),
        clause(Schema::Str, top()),
    ]);
    let defs = [
        Schema::Union(
            vec![
                map(vec![clause(Schema::Str, unordered)]),
                list_of(Schema::Ref(DefIx::new(0))),
            ]
            .into(),
        ),
        Schema::Union(
            vec![
                Schema::list(SeqShape::fixed([
                    Schema::tuple(SeqShape::fixed([
                        Schema::NoneType,
                        Schema::Anything(Spelling::Any),
                    ])),
                    Schema::Anything(Spelling::Any),
                ])),
                list_of(Schema::Ref(DefIx::new(1))),
            ]
            .into(),
        ),
    ];
    let (outside, _) = outside_the_closure(&sub, &sup, &defs);
    assert_eq!(outside, [], "asked outside the closure");
}

// THEORY: regularity-bounds-the-goals
/// The distinct goals a query asks, measured against the pairs of subterms the
/// two schemas have.
///
/// The closure bounds them by an argument, and its square is a bound on
/// nothing a caller waits for: a meet per subset of the subterms. This is the
/// number the shapes in hand reach, which is far below it. Each shape here
/// asks fewer distinct goals than there are pairs of the subterms its sides
/// hold together, the product rule's split included -- its narrowings are few
/// and each is asked once -- and the row is what says so when a rule starts
/// asking more.
#[test]
fn the_goals_a_query_asks_are_pairs_of_the_subterms() {
    assert_eq!(
        ask(&product_subject(), &product_split(), &[]).0,
        Relation::Holds
    );
    for (sub, sup, defs) in &measured_pairs() {
        let (distinct, bound) = distinct_against_subterm_pairs(sub, sup, defs);
        assert!(
            distinct >= 1,
            "the counter saw no goal for {sub:?} <= {sup:?}"
        );
        assert!(
            distinct <= bound,
            "{sub:?} <= {sup:?} asked {distinct} distinct goals over {bound} subterm pairs"
        );
    }
}

// THEORY: the-trail-holds-terms
/// The longest trail any recursive shape in hand builds is two pairs.
///
/// The deviation's cost is a scan over the trail at every recursive goal, and
/// the sentence that bounds the cost is a number the recorder reads: every
/// recursive pair the counter's shapes carry, and the pairs the fixpoint laws
/// are written over, are asked with the trail's depth recorded, and the
/// deepest is the figure the page states. Two definitions naming each other
/// through a list and its complement unfold both references, which is two,
/// and a list over one of them against a union holding it reaches two as
/// well. A shape whose trail grows past it fails here by name, which is what
/// turns the sentence into a claim the tree holds.
#[test]
fn the_longest_trail_any_recursive_shape_builds_is_two_pairs() {
    let tree = tree_defs();
    let list_tree = vec![Schema::union([
        Schema::Int,
        list_of(Schema::Ref(DefIx::new(0))),
    ])];
    let word_and_not = vec![
        Schema::union([Schema::Str, list_of(Schema::Ref(DefIx::new(0)))]),
        Schema::union([
            Schema::Int,
            list_of(Schema::Complement(Arc::new(Schema::Ref(DefIx::new(1))))),
        ]),
    ];
    let pairs: Vec<(Schema, Schema, Vec<Schema>)> = vec![
        (
            Schema::Ref(DefIx::new(0)),
            Schema::Ref(DefIx::new(0)),
            tree.clone(),
        ),
        (
            Schema::Ref(DefIx::new(0)),
            Schema::union([Schema::Ref(DefIx::new(0)), Schema::Str]),
            tree,
        ),
        (
            Schema::Ref(DefIx::new(0)),
            Schema::union([Schema::Int, list_of(Schema::ANYTHING)]),
            list_tree.clone(),
        ),
        (
            list_of(Schema::Ref(DefIx::new(0))),
            Schema::Ref(DefIx::new(0)),
            list_tree,
        ),
        (
            Schema::Ref(DefIx::new(0)),
            Schema::Ref(DefIx::new(1)),
            word_and_not.clone(),
        ),
        (
            Schema::Ref(DefIx::new(1)),
            Schema::Ref(DefIx::new(0)),
            word_and_not.clone(),
        ),
        (
            list_of(Schema::Ref(DefIx::new(1))),
            Schema::union([Schema::Int, Schema::Ref(DefIx::new(1))]),
            word_and_not,
        ),
    ];
    let mut deepest = 0;
    for (sub, sup, defs) in &pairs {
        let (_, counts) = ask(sub, sup, defs);
        assert!(
            counts.asked >= 1,
            "the counter saw no goal for {sub:?} <= {sup:?}"
        );
        assert!(
            counts.deepest <= 2,
            "{sub:?} <= {sup:?} grew the trail to {} pairs",
            counts.deepest
        );
        deepest = deepest.max(counts.deepest);
    }
    assert_eq!(deepest, 2, "no shape reached the length the page states");
}

// THEORY: the-assumption-set-is-popped
/// A goal reached by two paths is derived twice until its query holds it, so a family
/// whose every level reaches the next twice doubles its steps a level up to
/// [`HELD_AFTER`] and adds a few a level past it.
///
/// The family is the one Gapeyev, Levin & Pierce (JFP 2002) analyze for an
/// algorithm that keeps no proved pair across its calls, where the two
/// directions of an arrow reach the level below twice; the paper is not on the
/// shelf, so this describes it rather than citing a section. A second constructor does it here -- a
/// pair of `T` and `list[T]` -- and the goals stay few, two per level. Kept nowhere,
/// eighteen levels spent the whole budget.
#[test]
fn a_goal_reached_by_two_paths_is_derived_twice_until_it_is_held() {
    let level = |inner: Schema| Schema::tuple(SeqShape::fixed([inner.clone(), list_of(inner)]));
    let (mut sub, mut sup) = (Schema::Int, Schema::union([Schema::Int, Schema::Str]));
    let mut before = 1;
    for depth in 1..=40 {
        sub = level(sub);
        sup = level(sup);
        if depth <= 5 {
            let counts = ask(&sub, &sup, &[]).1;
            assert_eq!(
                counts.asked - counts.repeated,
                2 * depth + 1,
                "depth {depth}"
            );
        }
        let budget = Budget::new(DECISION_BUDGET);
        let answer = sub.subtype_relation(&sup, &PlainClasses, &[], &budget);
        let spent = DECISION_BUDGET - budget.left();
        assert_eq!(answer, Relation::Holds, "depth {depth}");
        if spent < HELD_AFTER {
            assert!(spent >= 2 * before, "depth {depth}: {before} to {spent}");
        } else if before > HELD_AFTER {
            assert!(spent <= before + 16, "depth {depth}: {before} to {spent}");
        }
        before = spent;
    }
    assert!(
        before > HELD_AFTER,
        "no depth reached the steps a goal is held after"
    );
}

/// A union subject stops asking members once one declines with the budget
/// spent. A goal asked on a spent budget answers by the terms' membership or
/// declines, and is never refuted, so the members after that decline change
/// nothing, and asked anyway each scans the supertype's branches. With steps
/// left a decline is not the end: a member after it may refute the union.
#[test]
fn a_union_stops_at_a_decline_its_budget_cannot_follow() {
    let members = Schema::union([
        Schema::Int,
        Schema::Str,
        Schema::Bytes,
        Schema::Float,
        Schema::NoneType,
    ]);
    let lists = Schema::union([list_of(Schema::Int), list_of(Schema::Str)]);
    let (verdict, counts) =
        goals::counted(|| members.subtype_relation(&lists, &PlainClasses, &[], &Budget::new(1)));
    assert_eq!(verdict, Relation::Unknown);
    // The pair, which spends the one step, and its first member, which finds
    // none left: the four members after it are not asked.
    assert_eq!(counts.asked, 2);

    // The subject over every value, since the rules read the words of a `str`'s patterns.
    let pattern = |base, words: &str| refined(base, Constraint::Regex(words.into()));
    let (a, b) = (pattern(Schema::ANYTHING, "a"), pattern(Schema::Str, "b"));
    let steps = || Budget::new(DECISION_BUDGET);
    assert_eq!(
        a.subtype_relation(&b, &PlainClasses, &[], &steps()),
        Relation::Unknown,
        "the rules decline one pattern below another"
    );
    // Written raw, so the member the rules decline is asked first.
    let declined_first = Schema::Union(vec![a, Schema::Int].into());
    assert_eq!(
        declined_first.subtype_relation(&b, &PlainClasses, &[], &steps()),
        Relation::Fails
    );
}

// THEORY: regularity-bounds-the-goals
/// A supertype union is respelled through the union nested in it, inside the
/// closure.
///
/// The pair: `{"n?": Any}` below `(¬Any ∪ {}) ∪ R`, `R` a chain of `n`. One
/// unfolding of `R` holds the subject whole, so no reading of one unfolding
/// names a value outside it and the pair reaches the respelling, which takes
/// the complement out of the supertype's members read through the
/// nested union and asks the subject below `{} ∪ R`, which names a member of
/// each of two union subterms: a union of some members of the supertype read
/// flat, and so a goal the closure holds. It is a goal built rather than
/// found, which keeps the row from passing on a pair that never reached the
/// respelling.
#[test]
fn a_supertype_union_is_respelled_through_its_nested_union_inside_the_closure() {
    let empty = Schema::KeyedMap {
        fields: Vec::new().into(),
        defaults: Vec::new().into(),
    };
    let sub = Schema::KeyedMap {
        fields: vec![crate::ir::Field {
            name: "n".into(),
            schema: Schema::ANYTHING,
            required: false,
        }]
        .into(),
        defaults: Vec::new().into(),
    };
    let sup = Schema::Union(
        vec![
            Schema::Union(vec![Schema::Complement(Arc::new(Schema::ANYTHING)), empty].into()),
            Schema::Ref(DefIx::new(0)),
        ]
        .into(),
    );
    let defs = vec![Schema::Union(
        vec![
            Schema::NoneType,
            Schema::KeyedMap {
                fields: vec![crate::ir::Field {
                    name: "n".into(),
                    schema: Schema::Ref(DefIx::new(0)),
                    required: false,
                }]
                .into(),
                defaults: Vec::new().into(),
            },
        ]
        .into(),
    )];
    let (outside, built) = outside_the_closure(&sub, &sup, &defs);
    assert!(outside.is_empty(), "asked outside the closure: {outside:?}");
    assert!(built >= 1, "the respelling built no goal");
    // A nested union kept whole beside a member of the union holding it, as
    // the union rule asks it in the constructors' order: `None` below
    // `(¬c ∪ (bool)) ∪ R` asks `None` below `(bool) ∪ ¬c`.
    let grouped = Schema::Union(
        vec![
            Schema::Union(
                vec![
                    Schema::Complement(Arc::new(Schema::Literal(crate::ir::ConstIx::new(0)))),
                    Schema::Union(vec![Schema::Bool].into()),
                ]
                .into(),
            ),
            Schema::Ref(DefIx::new(0)),
        ]
        .into(),
    );
    let bools = vec![
        Schema::Union(vec![Schema::Bool, list_of(Schema::Ref(DefIx::new(0)))].into()),
        Schema::Union(vec![Schema::ANYTHING, list_of(Schema::Ref(DefIx::new(0)))].into()),
    ];
    let (outside, built) = outside_the_closure(&Schema::NoneType, &grouped, &bools);
    assert!(outside.is_empty(), "asked outside the closure: {outside:?}");
    assert!(built >= 1, "the union rule built no goal");
}

// THEORY: regularity-bounds-the-goals
/// A meet of sequences asked as the one sequence of its items' meets asks goals
/// inside the closure, in each of the three forms the reading builds: the one
/// sequence alone, a union of them where a union of sequences is distributed,
/// and a meet of one with a member no sequence is; at the root of a query, and
/// as a list's item below it.
///
/// The subjects are the meets JSON Schema means by `items` beside `minItems`, below a list of
/// records with a required key: the pair the reading was written for, which the rules and the
/// set representation decline as written. Each row is also held to have built a goal, which
/// keeps it from passing on a pair that never reached the reading.
#[test]
fn a_meet_of_sequences_is_asked_as_one_sequence_inside_the_closure() {
    use crate::ir::{MapClause, Spelling};
    let json = Schema::Ref(DefIx::new(0));
    let a_map = || {
        Schema::keyed_map(
            Vec::new(),
            vec![MapClause {
                key: Schema::Str,
                value: json.clone(),
            }],
        )
    };
    let defs = vec![Schema::union([
        Schema::NoneType,
        Schema::Bool,
        Schema::Int,
        Schema::Float,
        Schema::Str,
        list_of(json.clone()),
        a_map(),
    ])];
    let empty = || Schema::list(SeqShape::fixed([]));
    let at_least_one = Schema::refine(
        list_of(Schema::Anything(Spelling::Any)),
        vec![Constraint::MinLen(1)],
    );
    let record = Schema::meet([
        a_map(),
        Schema::record(
            vec![Field {
                name: "t".into(),
                schema: Schema::Str,
                required: true,
            }],
            Openness::Closed,
        ),
    ]);
    let records = Schema::meet([
        list_of(json.clone()),
        Schema::union([empty(), list_of(record)]),
    ]);
    let one = Schema::meet([
        list_of(json.clone()),
        list_of(Schema::Str),
        at_least_one.clone(),
    ]);
    let a_union = Schema::meet([
        list_of(json.clone()),
        Schema::union([empty(), list_of(Schema::Str), list_of(Schema::Bytes)]),
    ]);
    let with_a_member = Schema::meet([
        list_of(json),
        Schema::union([empty(), list_of(Schema::Str)]),
        at_least_one,
        Schema::Complement(Arc::new(Schema::set(Schema::Int))),
    ]);
    // Each again as a list's item met with a list of anything, a goal below the root.
    let below = |subject: &Schema| {
        Schema::meet([
            list_of(Schema::Anything(Spelling::Any)),
            list_of(subject.clone()),
        ])
    };
    let nested = [below(&one), below(&a_union), below(&with_a_member)];
    for (subject, supertype) in [one, a_union, with_a_member]
        .into_iter()
        .map(|subject| (subject, records.clone()))
        .chain(
            nested
                .into_iter()
                .map(|subject| (subject, list_of(records.clone()))),
        )
    {
        let (outside, built) = outside_the_closure(&subject, &supertype, &defs);
        assert!(outside.is_empty(), "asked outside the closure: {outside:?}");
        assert!(built >= 1, "{subject:?} reached no reading that builds");
    }
}

// THEORY: regularity-bounds-the-goals
/// A meet of sets, or of mappings, one of them a record, is asked as the one container of
/// its parts' meets inside the closure, under a length bound and beside a reference.
#[test]
fn a_meet_of_containers_is_asked_as_one_inside_the_closure() {
    let json = Schema::Ref(DefIx::new(0));
    let map = |value| {
        Schema::mapping(MapClause {
            key: Schema::Str,
            value,
        })
    };
    let defs = [Schema::union([
        Schema::NoneType,
        Schema::Int,
        Schema::Str,
        list_of(json.clone()),
        map(json.clone()),
    ])];
    let some = |base| Schema::refine(base, vec![Constraint::MinLen(1)]);
    let numbers_or_bytes = || Schema::union([Schema::Int, Schema::Bytes]);
    for of in [&Schema::set as &dyn Fn(Schema) -> Schema, &map] {
        let subject = Schema::meet([
            of(json.clone()),
            of(numbers_or_bytes()),
            some(of(Schema::ANYTHING)),
        ]);
        let (outside, built) = outside_the_closure(&subject, &some(of(Schema::Int)), &defs);
        assert!(outside.is_empty(), "asked outside the closure: {outside:?}");
        assert!(built >= 1, "{subject:?} reached no reading that builds");
    }
    let record = |value: Schema| {
        let field = Field {
            name: "a".into(),
            schema: numbers_or_bytes(),
            required: false,
        };
        let key = Schema::Str;
        Schema::keyed_map(vec![field], vec![MapClause { key, value }])
    };
    let subject = Schema::meet([
        map(json.clone()),
        record(numbers_or_bytes()),
        some(map(Schema::ANYTHING)),
    ]);
    let supertype = some(record(Schema::Int));
    let (outside, built) = outside_the_closure(&subject, &supertype, &defs);
    assert!(outside.is_empty(), "asked outside the closure: {outside:?}");
    assert!(built >= 1, "{subject:?} reached no reading that builds");
}

// THEORY: regularity-bounds-the-goals
/// A meet of refinements of one base is asked as the one refinement it is inside the
/// closure: a pattern and a length beside `str` itself, as JSON Schema means them, and one
/// refinement whose constraints stand in an order the constructor does not give.
#[test]
fn a_meet_of_refinements_is_asked_as_one_inside_the_closure() {
    let under = |constraint| Schema::refine(Schema::Str, vec![constraint]);
    let pattern = || Constraint::Regex("^a+$".into());
    let words = Schema::meet([
        Schema::Str,
        under(pattern()),
        under(Constraint::MaxLen(4000)),
    ]);
    let (least, most) = (
        Constraint::Ge(crate::ir::OperandIx::new(0)),
        Constraint::Le(crate::ir::OperandIx::new(0)),
    );
    let against_the_order = Schema::Intersection(
        vec![Schema::Refine {
            base: Arc::new(Schema::ANYTHING),
            constraints: vec![most, least].into(),
        }]
        .into(),
    );
    for (subject, supertype) in [
        (words, under(Constraint::MaxLen(3000))),
        (against_the_order, Schema::NoneType),
    ] {
        let (outside, built) = outside_the_closure(&subject, &supertype, &[]);
        assert!(outside.is_empty(), "asked outside the closure: {outside:?}");
        assert!(built >= 1, "{subject:?} reached no reading that builds");
    }
    // Neither a base no subterm refines nor a bound none of them holds is inside it.
    let held = [Schema::Str, Schema::Int, under(pattern())];
    let refined = |base, constraint| Schema::refine(base, vec![constraint]);
    assert!(in_closure(&refined(Schema::Str, pattern()), &held));
    assert!(!in_closure(&refined(Schema::Int, pattern()), &held));
    assert!(!in_closure(
        &refined(Schema::Str, Constraint::MaxLen(1)),
        &held
    ));
}

// THEORY: regularity-bounds-the-goals
/// The complements a meet holds, moved to its supertype, ask a union of subterms: one alternative
/// of a `oneOf`, a guarded record beside the complement of another, is asked below the supertype
/// with the guarded record the complement holds.
#[test]
fn a_meets_complements_are_moved_across_inside_the_closure() {
    use crate::ir::MapClause;
    let json = Schema::Ref(DefIx::new(0));
    let map = |key, value| Schema::mapping(MapClause { key, value });
    let defs = [Schema::union([
        Schema::NoneType,
        Schema::Str,
        list_of(json.clone()),
        map(Schema::Str, json.clone()),
    ])];
    let record = |name: &str, value, required| {
        let name = name.into();
        let field = Field {
            name,
            schema: value,
            required,
        };
        let clause = MapClause {
            key: Schema::Str,
            value: json.clone(),
        };
        Schema::keyed_map(vec![field], vec![clause])
    };
    let guard = || map(Schema::ANYTHING, Schema::ANYTHING).complement();
    let guarded = |name| Schema::union([record(name, json.clone(), true), guard()]);
    let subject = Schema::meet([
        map(Schema::Str, json.clone()),
        guarded("a"),
        guarded("b").complement(),
    ]);
    let supertype = record("z", Schema::Str, false);
    let (_, asked) =
        goals::recorded(|| subject.subtype_relation_under(&supertype, &PlainClasses, &defs));
    let moved = |(_, wider): &(Schema, Schema)| {
        matches!(wider, Schema::Union(members)
            if members.contains(&supertype) && members.contains(&record("b", json.clone(), true)))
    };
    assert!(asked.iter().any(moved), "no complement was moved across");
    let (outside, _) = outside_the_closure(&subject, &supertype, &defs);
    assert!(outside.is_empty(), "asked outside the closure: {outside:?}");
}

// THEORY: regularity-bounds-the-goals
/// What a branch leaves out of the subject is a set the supertype holds under a complement,
/// so the subject met with it, below the branches beside, is a goal of subterms.
#[test]
fn a_set_a_branch_leaves_out_is_met_with_the_subject_inside_the_closure() {
    use crate::ir::MapClause;
    let json = Schema::Ref(DefIx::new(0));
    let map = |value| {
        Schema::mapping(MapClause {
            key: Schema::Str,
            value,
        })
    };
    let defs = [Schema::union([
        Schema::NoneType,
        Schema::Str,
        list_of(json.clone()),
        map(json.clone()),
    ])];
    let (counts, words) = (map(Schema::Int), map(Schema::Str));
    let other = Schema::meet([counts.clone(), words.clone(), json]);
    let less = Schema::meet([counts.clone(), words.clone().complement()]);
    let split = Schema::union([less, other.clone()]);
    let (subject, supertype) = (list_of(counts.clone()), list_of(split));
    let (answer, asked) =
        goals::recorded(|| subject.subtype_relation_under(&supertype, &PlainClasses, &defs));
    assert_eq!(answer, Relation::Holds);
    let half = (Schema::meet([counts, words]), other);
    assert!(asked.contains(&half), "the half was not asked: {asked:?}");
    let (outside, _) = outside_the_closure(&subject, &supertype, &defs);
    assert!(outside.is_empty(), "asked outside the closure: {outside:?}");
}

// THEORY: regularity-bounds-the-goals
/// A member is counted under a length bound by the kinds it may hold whole, which are goals
/// of a fixed list beside the subterms: a set of a constant that is no `str`, and one of a
/// meet no constructor builds, of a single member. A query no term of which bounds a length asks
/// none of them.
#[test]
fn a_member_counted_by_a_whole_kind_is_asked_inside_the_closure() {
    let set_of = |element: &Schema| Schema::set(element.clone());
    let at_least_one =
        |element: &Schema| Schema::refine(set_of(element), vec![Constraint::MinLen(1)]);
    let whole = Schema::meet([Schema::Int, Schema::Bool.complement()]);
    let one = Schema::Literal(crate::ir::ConstIx::new(0));
    let no_text = Schema::meet([one.clone(), Schema::Str.complement()]);
    let of_one_member = Schema::Intersection(vec![one].into());
    for element in [no_text, of_one_member] {
        let (bounded, other) = (at_least_one(&element), set_of(&Schema::NoneType));
        let ask = || bounded.subtype_relation_under(&other, &PlainClasses, &[]);
        let (_, asked) = goals::recorded(ask);
        let by_a_kind = |(narrower, _): &(Schema, Schema)| *narrower == whole;
        assert!(asked.iter().any(by_a_kind), "{element:?} asks no kind");
        let (outside, _) = outside_the_closure(&bounded, &other, &[]);
        assert!(outside.is_empty(), "asked outside the closure: {outside:?}");
    }
    let unbounded = drawn_from(&set_of(&Schema::Int), &set_of(&Schema::Str), &[]);
    assert!(!in_closure(&Schema::Bytes, &unbounded));
}

// THEORY: regularity-bounds-the-goals
/// The products of a union are joined in their place, so what is asked holds the joined one
/// beside the members that are no product, a subterm each: `tuple[bool, float | None]` below
/// `bytes`, `tuple[int, float]` and `tuple[int, None]`.
#[test]
fn a_product_joined_beside_another_member_is_asked_inside_the_closure() {
    let pair = |first, second| Schema::tuple(SeqShape::fixed([first, second]));
    let either = Schema::union([Schema::Float, Schema::NoneType]);
    let narrower = pair(Schema::Bool, either.clone());
    let split = Schema::union([
        Schema::Bytes,
        pair(Schema::Int, Schema::Float),
        pair(Schema::Int, Schema::NoneType),
    ]);
    let ask = || narrower.subtype_relation_under(&split, &PlainClasses, &[]);
    let (answer, asked) = goals::recorded(ask);
    assert_eq!(answer, Relation::Holds);
    let product = pair(Schema::Int, either);
    let joined = Schema::union([Schema::Bytes, product.clone()]);
    assert!(asked.iter().any(|(_, wider)| *wider == joined));
    assert_eq!(outside_the_closure(&narrower, &split, &[]).0, []);
    // Beside a set that is no subterm it is outside.
    let found = drawn_from(&narrower, &split, &[]);
    assert!(!in_closure(&Schema::union([Schema::Str, product]), &found));
}

// THEORY: regularity-bounds-the-goals
/// The products a union and its definition hold are joined, so a goal may hold the complement
/// of a joined product, and a part of the subject is asked beside the complement of the union
/// at the joined part: `tuple[float, ...]` and `tuple[bool, Literal[0]]` below
/// `tuple[int, float]` and `R`, for `R` the union of a constant and `tuple[int, R]`.
#[test]
fn what_is_left_of_a_joined_product_is_asked_inside_the_closure() {
    let literal = |at| Schema::Literal(crate::ir::ConstIx::new(at));
    let pair = |first, second| Schema::tuple(SeqShape::fixed([first, second]));
    let this = Schema::Ref(DefIx::new(0));
    let defs = [Schema::union([literal(4), pair(Schema::Int, this.clone())])];
    let split = Schema::union([pair(Schema::Int, Schema::Float), this.clone()]);
    let at_the_part = Schema::union([Schema::Float, this]);
    let rows = [
        (
            Schema::tuple(SeqShape::homogeneous(Schema::Float)),
            pair(Schema::Int, at_the_part.clone()),
        ),
        (pair(Schema::Bool, literal(0)), at_the_part),
    ];
    for (sub, joined) in rows {
        let ask = || sub.subtype_relation_under(&split, &PlainClasses, &defs);
        let (_, asked) = goals::recorded(ask);
        let left = joined.complement();
        let holds_it = |(narrower, wider): &(Schema, Schema)| [narrower, wider].contains(&&left);
        assert!(asked.iter().any(holds_it), "{left:?} is asked nowhere");
        assert_eq!(outside_the_closure(&sub, &split, &defs).0, [], "{sub:?}");
    }
}

// THEORY: regularity-bounds-the-goals
/// A mapping of a few keys at most bounds a length as a refinement does, so the keys of a
/// mapping asked beside it are counted by the kinds they may hold whole: `{str: int}` below
/// `R` and what `{Literal[3]: object}` leaves out, for `R` the union of `int` and `{n?: R}`.
#[test]
fn a_key_counted_by_a_whole_kind_is_asked_inside_the_closure() {
    use crate::ir::{ConstIx, Field, MapClause};
    let map = |key, value| Schema::keyed_map(Vec::new(), vec![MapClause { key, value }]);
    let this = Schema::Ref(DefIx::new(0));
    let named = Field {
        name: "n".into(),
        schema: this.clone(),
        required: false,
    };
    let defs = [Schema::union([
        Schema::Int,
        Schema::keyed_map(vec![named], Vec::new()),
    ])];
    let one_key = Schema::keyed_map(
        Vec::new(),
        vec![
            MapClause {
                key: Schema::Literal(ConstIx::new(3)),
                value: Schema::ANYTHING,
            },
            MapClause {
                key: Schema::Str,
                value: Schema::Nothing,
            },
        ],
    );
    let words = map(Schema::Str, Schema::Int);
    let split = Schema::union([one_key.complement(), this]);
    let ask = || words.subtype_relation_under(&split, &PlainClasses, &defs);
    let (_, asked) = goals::recorded(ask);
    let by_a_kind = |(narrower, _): &(Schema, Schema)| *narrower == Schema::Bytes;
    assert!(asked.iter().any(by_a_kind), "asks no kind");
    assert_eq!(outside_the_closure(&words, &split, &defs).0, []);
}

/// The same bound, asked of drawn pairs over drawn definitions.
mod drawn {
    use super::{distinct_against_subterm_pairs, outside_the_closure};
    use crate::laws::{drawn_defs, recursive_schema};
    use proptest::prelude::*;

    proptest! {
        // A bounded shrink, so a broken bound cannot turn a caught mutation
        // into a run that outlasts a sweep: see `budget::law`.
        #![proptest_config(ProptestConfig {
            max_shrink_time: 2_000,
            ..ProptestConfig::default()
        })]

        // THEORY: regularity-bounds-the-goals
        /// The goals a drawn query asks are drawn from the closure of its
        /// subterms, and number no more than the pairs of the subterms its
        /// sides hold together, over drawn definitions.
        ///
        /// The chosen pairs above hold both on the shapes the budget is
        /// measured over; this holds them on whatever the recursive fragment
        /// draws, references into drawn definitions included, so a rule that
        /// starts building goals past the closure is caught on a shape nobody
        /// chose.
        #[test]
        fn the_goals_a_drawn_query_asks_are_pairs_of_the_subterms(
            sub in recursive_schema(),
            sup in recursive_schema(),
            defs in drawn_defs(),
        ) {
            let (distinct, pairs) = distinct_against_subterm_pairs(&sub, &sup, &defs);
            prop_assert!(distinct >= 1, "the counter saw no goal for {sub:?} <= {sup:?}");
            let (outside, _) = outside_the_closure(&sub, &sup, &defs);
            prop_assert!(
                outside.is_empty(),
                "{sub:?} <= {sup:?} asked {outside:?} outside the closure"
            );
            prop_assert!(
                distinct <= pairs,
                "{distinct} distinct goals over {pairs} subterm pairs for {sub:?} <= {sup:?}"
            );
        }
    }
}

// THEORY: recursive-subtyping
/// A goal met again under no constructor is refused by the recorder, on each of
/// the three lists a goal is held open on. Each table is one the build refuses, a
/// reference standing unguarded in its own definition, since no contractive one
/// reaches this: the rows say the recorder is wired to the hit. Beside the
/// reference stands `int & ~bool`, whose region is known and not opaque, so the
/// fold reads past it to the reference: a bare atom there would answer the union
/// inhabited and read no other member.
#[should_panic(expected = "under no constructor")]
#[test]
fn a_goal_met_again_on_the_trail_stands_under_a_constructor() {
    let this = Schema::Ref(DefIx::new(0));
    let defs = [Schema::union([
        this.clone(),
        Schema::meet([Schema::Int, Schema::Bool.complement()]),
    ])];
    let budget = Budget::new(DECISION_BUDGET);
    let _ = this.subtype_relation(&Schema::Str, &super::NoLeafRelations, &defs, &budget);
}

// THEORY: recursive-subtyping
/// See [`a_goal_met_again_on_the_trail_stands_under_a_constructor`].
#[should_panic(expected = "under no constructor")]
#[test]
fn a_reference_met_again_stands_under_a_constructor() {
    let this = Schema::Ref(DefIx::new(0));
    let defs = [Schema::union([
        this.clone(),
        Schema::meet([Schema::Int, Schema::Bool.complement()]),
    ])];
    let budget = Budget::new(DECISION_BUDGET);
    let _ = this.verdict_rec(&mut super::Cx::new(&super::NoLeafRelations, &defs, &budget));
}

// THEORY: recursive-subtyping
/// See [`a_goal_met_again_on_the_trail_stands_under_a_constructor`].
#[should_panic(expected = "under no constructor")]
#[test]
fn a_meet_met_again_stands_under_a_constructor() {
    let budget = Budget::new(DECISION_BUDGET);
    let goal = vec![Schema::Int, Schema::Str];
    let _open = super::emptiness::OpenMeet::open(&budget, goal.clone());
    let _again = super::emptiness::OpenMeet::open(&budget, goal);
}

// THEORY: recursive-subtyping
/// A recursive pair meets its goal again under the constructor its definition
/// guards it with, and the recorder passes it: `μt. list[t]` below itself spelled
/// apart holds, and the emptiness of a list of itself is read through the tail.
#[test]
fn a_goal_met_again_under_a_constructor_passes() {
    let at = |index| Schema::Ref(DefIx::new(index));
    let defs = [
        Schema::list(SeqShape::homogeneous(at(0))),
        Schema::list(SeqShape::homogeneous(at(1))),
    ];
    let budget = Budget::new(DECISION_BUDGET);
    assert_eq!(
        at(0).subtype_relation(&at(1), &super::NoLeafRelations, &defs, &budget),
        Relation::Holds
    );
}

/// A record under a length bound counting its names is read as the record the bound
/// leaves, a term of the reading's own: `{a?: float}` under `MinLen(1)` is asked as
/// `{a: float}`, which the closure holds beside the subterms, one per refinement.
#[test]
fn the_record_a_length_leaves_is_in_the_closure() {
    use crate::ir::{Constraint, Field, Openness};
    let field = |name: &str, schema: Schema, required: bool| Field {
        name: name.into(),
        schema,
        required,
    };
    let optional = Schema::record(vec![field("a", Schema::Float, false)], Openness::Closed);
    let refined = Schema::refine(optional, vec![Constraint::MinLen(1)]);
    for supertype in [
        Schema::record(vec![field("n", Schema::Int, false)], Openness::Closed),
        Schema::record(vec![field("a", Schema::Float, true)], Openness::Closed),
    ] {
        let (outside, _) = outside_the_closure(&refined, &supertype, &[]);
        assert!(outside.is_empty(), "asked outside the closure: {outside:?}");
    }
}

// THEORY: regularity-bounds-the-goals
/// A container cut by length is asked at one length, a term no subterm is: a mapping of one
/// name or two, its value a constant nothing reads, below a union whose mappings of
/// two stand in a definition, is asked empty at a length of one. No length past the last one
/// asked is in the closure.
#[test]
fn a_container_at_one_length_is_in_the_closure() {
    use super::counted::LONGEST_ASKED;
    let names = Schema::mapping(crate::ir::MapClause {
        key: Schema::Str,
        value: Schema::Literal(crate::ir::ConstIx::new(0)),
    });
    let at = |length| {
        let bounds = vec![Constraint::MinLen(length), Constraint::MaxLen(length)];
        Schema::refine(names.clone(), bounds)
    };
    let one_or_two = vec![Constraint::MinLen(1), Constraint::MaxLen(2)];
    let subject = Schema::refine(names.clone(), one_or_two);
    let again = Schema::Ref(DefIx::new(0));
    let defs = [Schema::union([at(2), list_of(again.clone())])];
    let supertype = Schema::union([Schema::NoneType, again]);
    let (_, asked) =
        goals::recorded(|| subject.subtype_relation_under(&supertype, &PlainClasses, &defs));
    assert!(asked.contains(&(at(1), Schema::Nothing)), "asked {asked:?}");
    let (outside, _) = outside_the_closure(&subject, &supertype, &defs);
    assert!(outside.is_empty(), "asked outside the closure: {outside:?}");
    let held = subterms(&names, &[]);
    assert!(in_closure(&at(LONGEST_ASKED), &held));
    assert!(!in_closure(&at(LONGEST_ASKED + 1), &held));
}

// THEORY: regularity-bounds-the-goals
/// A term naming a definition is read by the sets one unfolding deep, each
/// reference past it cut to the top, and the rules are asked of that reading
/// before it builds: `μt. list[frozenset] | {n?: t}` is read as
/// `list[frozenset] | {n?: anything}`, which the closure holds beside the
/// subterms, one per term naming a definition.
#[test]
fn the_widened_unfolding_is_in_the_closure() {
    use crate::ir::{CollKind, ConstIx, MapClause};
    let at = Schema::Ref(DefIx::new(0));
    let defs = [Schema::union([
        Schema::list(SeqShape::homogeneous(Schema::Coll {
            container: CollKind::FrozenSet,
            element: Arc::new(Schema::ANYTHING),
        })),
        Schema::record(
            vec![Field {
                name: "n".into(),
                schema: at.clone(),
                required: false,
            }],
            Openness::Closed,
        ),
    ])];
    let keyed = Schema::keyed_map(
        Vec::new(),
        vec![
            MapClause {
                key: Schema::Literal(ConstIx::new(3)),
                value: Schema::ANYTHING,
            },
            MapClause {
                key: Schema::Str,
                value: Schema::ANYTHING,
            },
        ],
    );
    let subject = Schema::record(Vec::new(), Openness::Closed).complement();
    let supertype = Schema::union([keyed.complement(), at]);
    let (outside, _) = outside_the_closure(&subject, &supertype, &defs);
    assert!(outside.is_empty(), "asked outside the closure: {outside:?}");
}
