//! The oracle: what the core cannot decide alone, asked of whoever holds the
//! objects.
//!
//! A class hierarchy and a concrete value are facts of the host, and the core
//! cannot see it. Every relation that turns on one -- whether a literal is a
//! member of a class, whether two classes share an instance, what kind a
//! constant is of -- is asked through this trait, and the answer is a proof
//! or `None`: an implementor that cannot say leaves the relation undecided,
//! and the procedure stays sound by treating undecided as "not proved". The
//! default oracle decides nothing, which is the core's own reading of every
//! such question.
//!
//! Each question is a method rather than a callback so the shipped page can
//! list what the core asks and the mutation sweep can name the arms an answer
//! is allowed to take.
//!
//! The module sits **below both deciders**, beside `kind.rs` and `verdict.rs`,
//! and for the same reason: three readings ask these questions and none of them
//! owns the answer. `descr/` builds the set a schema denotes, `decision.rs`
//! decides structurally, and the constructors in `ir.rs` apply the lattice laws
//! while a schema is built -- a join carrying a member together with its
//! complement is the top, whichever of the three is looking. A law stated inside
//! one of them and imported by the others is the edge `tests/
//! test_module_direction.py` refuses.

use crate::descr::classes::Reach;
use crate::descr::lower::Constants;
use crate::ir::{ClassIx, ConstIx, Constraint, DefIx, OperandIx, Schema};
use crate::kind::Kind;

/// Resolve the leaf relations the structural subtyping decision cannot.
///
/// Those are the ones that depend on the Python class hierarchy (an `Instance`)
/// or on a concrete value (a `Literal`, and `None`'s kind, which is the
/// literal of its one value). The bindings implement it with `issubclass` and
/// membership; the core defaults to [`NoLeafRelations`].
///
/// It carries [`Constants`] because both are the same question asked twice: the
/// object table lives in the bindings, and an implementor that can answer what a
/// `Literal` is a subtype of can also say what it *names*. Requiring it here is
/// what lets a relation lower its two schemas -- a descriptor holding a constant
/// as a value decides `MultipleOf(4) ≤ MultipleOf(2)`, which no rule about
/// constraints reaches -- rather than declining every schema that names one.
pub trait LeafRelations: Constants {
    /// Whether leaf schema `sub` is a subtype of `sup`, or `None` to leave the
    /// relation conservatively undecided.
    fn leaf_subtype(&self, sub: &Schema, sup: &Schema) -> Option<bool>;

    /// Which of `texts`, each read as a `str`, are values of `schema` by the
    /// walk a validator of it runs, or `None` where the oracle cannot say.
    ///
    /// The question [`leaf_subtype`](Self::leaf_subtype) asks of a literal's
    /// constant, asked of a text the core holds rather than one the pool does:
    /// the words of a pattern whose table is past the build's limit are read
    /// this way, the walk's own matcher answering for each. Asked once for
    /// every text of one question, so the schema's patterns compile once.
    fn strings_admitted(&self, _schema: &Schema, _texts: &[&str]) -> Option<Vec<bool>> {
        None
    }

    /// Order the two pool values behind refinement bounds at indices `left` and
    /// `right`, or `None` when the core cannot or the values are not comparable.
    /// The default decides nothing, so bound satisfiability stays conservative.
    fn compare(&self, _left: OperandIx, _right: OperandIx) -> Option<core::cmp::Ordering> {
        None
    }

    /// Whether two *sets* of literal constants share no value, or `None` to
    /// leave it to the pairwise question.
    ///
    /// The same relation [`literals_disjoint`](Self::literals_disjoint) answers
    /// for one pair, asked of every pair at once. The core walks members against
    /// members, which is quadratic in the oracle for two wide literal unions --
    /// a shape a contract really writes, since an enumeration of codes is one.
    /// An implementor that can hash its constants answers in one pass; the
    /// default declines, and the walk stands.
    fn literal_sets_disjoint(&self, _left: &[ConstIx], _right: &[ConstIx]) -> Option<bool> {
        None
    }

    /// The pairs of positions, one in `left` and one in `right`, whose
    /// constants share a value, or `None` to leave it to the pairwise
    /// question: every pair not named is one
    /// [`literals_disjoint`](Self::literals_disjoint) answers disjoint.
    ///
    /// What two discriminated unions ask of their tags. Each record pins one
    /// required key to a constant, and two records pinned to constants apart
    /// share no value, so only the pairs named here are read whole: asked a
    /// pair at a time, two unions of sixteen hundred records put two and a
    /// half million questions to the bindings. An implementor that can hash
    /// its constants answers in one pass; the default declines, and the pairs
    /// stand.
    fn literals_paired(
        &self,
        _left: &[ConstIx],
        _right: &[ConstIx],
    ) -> Option<Vec<(usize, usize)>> {
        None
    }

    /// How many values, at the least, a set keeps apart among those of the literals of
    /// `constants`, with `True` and `False` beside them where `booleans` is set.
    ///
    /// A set keeps one of two values `==` joins, and it joins two kinds, `1 == True ==
    /// 1.0`, so the constants of every kind are counted in one question. A constant is
    /// passed over where it is `None`, whose set the caller counts, where it is equal to
    /// nothing or does not hash, or where its equality is not trusted. The default reads no
    /// constant.
    fn literals_counted_apart(&self, _constants: &[ConstIx], booleans: bool) -> usize {
        if booleans { 2 } else { 0 }
    }

    /// Whether no integer lies between the pool values at `lo` and `hi`, under the
    /// strictness of each bound (`lo_strict` excludes `lo`, `hi_strict` excludes
    /// `hi`). The core asks this only for an integer-discrete refinement base, and
    /// reads both answers: `Some(true)` proves the interval admits no integer and
    /// the refinement is empty, and `Some(false)` names an integer in it, which is
    /// a value of the refinement. `None` decides neither — the default, so a core
    /// with no value oracle never decides on integer adjacency.
    fn no_int_between(
        &self,
        _lo: OperandIx,
        _lo_strict: bool,
        _hi: OperandIx,
        _hi_strict: bool,
    ) -> Option<bool> {
        None
    }

    /// Whether the pool value at `step` divides the one at `multiple`, or `None`
    /// when the core cannot ask or the two do not divide.
    ///
    /// The relation between two moduli: every multiple of `m` is a multiple of
    /// `s` when `s` divides `m`, and the size of either is beside the point --
    /// which is what separates this from the residue representation, whose
    /// period is bounded and whose answer therefore is not about the schema.
    ///
    /// That holds of numbers, and `%` holds it of a value only where it reads
    /// the value and both steps as one kind of number. Python's `%` reads an
    /// `int` as a float against a float step, and an `int` step past `2**53` as
    /// the float nearest it against a float value, and a `Decimal` raises once
    /// a quotient outgrows its precision. So the answer is about the steps
    /// alone, and the rule that reads it asks [`operand_kind`](Self::operand_kind)
    /// and the base before it trusts it.
    ///
    /// Asked of the *operands* rather than computed, for the reason
    /// [`compare`](Self::compare) is: a step is whatever a caller wrote, and
    /// `int`, `float`, `Decimal` and `Fraction` each divide by their own rules.
    /// `%` is the operator the walk uses on a value, so it is the operator this
    /// uses on a step.
    ///
    /// The default decides nothing, so a core with no value oracle leaves every
    /// divisibility question conservative.
    fn divides(&self, _step: OperandIx, _multiple: OperandIx) -> Option<bool> {
        None
    }

    /// Whether an atom the core cannot read denotes a *set* -- the same values
    /// however often it is asked -- or `None` when the bindings cannot say.
    ///
    /// Asked of a class: `isinstance` against a metaclass that overrides
    /// `__instancecheck__` runs user code, so two occurrences of one class can
    /// disagree and `A ∩ ¬A` is not empty. Telling a pure class from a hooked one
    /// needs the class object, which only the bindings hold. The default decides
    /// nothing, so a core with no oracle treats every such atom as one it cannot
    /// reason about -- the conservative direction, which declines a law rather
    /// than applying it where it does not hold.
    fn atom_denotes_a_set(&self, _atom: &Schema) -> Option<bool> {
        None
    }

    /// The kind of the pooled constant behind a [`Schema::Literal`], or `None`
    /// when the bindings decline to kind it.
    ///
    /// A literal denotes `{x | type(x) is type(c) and x == c}`, so its kind is
    /// the kind of `c`'s type and the core cannot read it. Answering places the
    /// literal in the partition, which is what decides it against another kind.
    /// The default declines, so a core with no value oracle stays conservative.
    fn literal_kind(&self, _constant: ConstIx) -> Option<Kind> {
        None
    }

    /// Whether the pooled constant behind a [`Schema::Literal`] is of no kind:
    /// its exact type is none of the kinds' types, so its literal holds no
    /// plain value of any kind. `false` where the bindings decline, as
    /// [`literal_kind`](Self::literal_kind)'s `None` is: a constant declined
    /// may be of any kind, and a reading taking it for none would refute a
    /// value its literal holds.
    fn literal_of_no_kind(&self, _constant: ConstIx) -> bool {
        false
    }

    /// The kind of the pooled value behind a refinement operand, or `None` when
    /// the bindings decline to kind it.
    ///
    /// The same reading as [`literal_kind`](Self::literal_kind), asked of a
    /// bound or a step: an exact builtin type is a kind, and anything else --
    /// a subclass, a `Decimal`, a `Fraction` -- is declined. What `%` does with
    /// a step turns on its kind and not only on its value, so the rule relating
    /// two steps asks this before [`divides`](Self::divides) and reads an `int`
    /// of any size, which [`Constants::operand`] cannot carry.
    /// The default declines, so a core with no value oracle stays conservative.
    fn operand_kind(&self, _operand: OperandIx) -> Option<Kind> {
        None
    }

    /// Whether a value of `kind` can be an instance of the class behind a
    /// [`Schema::Instance`], or `None` when the bindings decline to say.
    ///
    /// A class is the one atom the core cannot read at all, and disjointness is
    /// the question it most often needs answered about one: a value of a kind
    /// the class cannot hold is a value the class's set does not contain. The
    /// question is asked this way round, rather than as "what kind is this
    /// class", because a class need not have one -- a class deriving from no
    /// builtin lays down no kind, and *that* is the answer that decides, since
    /// its instances are none of the kinds the partition names.
    ///
    /// `Some(false)` is the only answer that refutes, so an implementor may
    /// answer `Some(true)` for every kind its class could conceivably hold. It
    /// must decline for a class whose `isinstance` runs user code, where
    /// membership is not a property of the value's type at all. The default
    /// declines, so a core with no oracle keeps every class conservative.
    fn class_admits_kind(&self, _class: ClassIx, _kind: Kind) -> Option<bool> {
        None
    }

    /// Whether a value whose *type is* the pooled class has `kind`.
    ///
    /// The narrower question beside [`class_admits_kind`](Self::class_admits_kind),
    /// and the one a refutation can stand on. That one reads the whole subtree
    /// -- a subclass may derive from a builtin, so a plain class *admits* every
    /// kind -- and declines for a plain class because a claim there would be
    /// unsound. This one asks about `type(v) is C` alone, where no subclass can
    /// interfere: a direct instance of a class laying down no builtin layout is
    /// a plain object and has none of the kinds the partition names.
    ///
    /// Both answers are used, so an implementor must not widen either. It must
    /// decline for a class whose `isinstance` runs user code, and for a class
    /// it cannot read.
    fn direct_instance_of_kind(&self, _class: ClassIx, _kind: Kind) -> Option<bool> {
        None
    }

    /// Whether every value of `kind` is an instance of the pooled class.
    ///
    /// The dual of [`direct_instance_of_kind`](Self::direct_instance_of_kind),
    /// asked of the kind's own builtin: a value of `kind` built as that builtin
    /// has `type(v)` equal to it, so the order between the builtin and the
    /// class settles `isinstance`. `Some(false)` refutes -- the kind holds a
    /// value the class does not -- and it is the only answer that does.
    ///
    /// It must decline for a class whose `isinstance` runs user code. The
    /// default declines, so a core with no oracle keeps every class
    /// conservative.
    fn kind_derives_from(&self, _kind: Kind, _class: ClassIx) -> Option<bool> {
        None
    }

    /// What attribute `name` of a direct instance of the pooled class can be,
    /// or `None` when the bindings cannot read the class.
    ///
    /// The question the rules ask before a class met with a record is read as
    /// inhabited: the value that makes it so is a direct instance of the class
    /// holding a witness in each field, and the class decides whether it can.
    /// The descriptor asks the same of the snapshot [`Constants::class`] gives,
    /// which is why the default reads that snapshot: one answer for both
    /// deciders, or neither. `None` is read as [`Reach::Unread`], the
    /// conservative direction.
    fn attribute_reach(&self, class: ClassIx, name: &str) -> Option<Reach> {
        Some(self.class(class)?.reach(name))
    }

    /// Whether the two pooled constants behind a pair of [`Schema::Literal`]s
    /// denote disjoint singletons, or `None` when it cannot be settled soundly.
    ///
    /// Two literals share no value when their constants have different types --
    /// a literal pins `type(x)` exactly, so `Literal[1]` and `Literal[True]` are
    /// disjoint although `1 == True` -- or when the types are the same and the
    /// values differ under an equality the bindings trust. They must decline for
    /// a type carrying user-defined equality, where two distinct constants may
    /// still admit one value. The default declines.
    fn literals_disjoint(&self, _left: ConstIx, _right: ConstIx) -> Option<bool> {
        None
    }

    /// Whether the pooled constant behind a [`Schema::Literal`] is the only
    /// value its literal denotes; `false` where the bindings cannot say.
    ///
    /// A literal denotes the values of its constant's exact type that `==` it.
    /// Where `==` joins no other value to the constant -- an `int`, a `bool`, a
    /// `str`, `bytes`, `None`, a float or complex number with no zero part, an
    /// instance of a type that compares by identity -- that is the constant
    /// alone, and the constant's membership is the literal's. Where it joins
    /// more -- `-0.0` to `0.0`, `Decimal("1.00")` to `Decimal("1.0")`, two
    /// instances of a type whose `__eq__` is its own -- the constant speaks for
    /// the literal only before atoms that answer equal values alike. The
    /// default answers `false`, the reading that keeps a proof only where the
    /// supertype tells no two equal values apart.
    fn constant_is_alone(&self, _constant: ConstIx) -> bool {
        false
    }

    /// Whether the values the literal of the pooled constant holds -- equal
    /// to it under its type's `==` -- answer a pattern, a length, a bound and
    /// a step alike; `false` where the bindings cannot say.
    ///
    /// They do where the atoms read the value through the equality the
    /// literal is made of: an exact builtin's, a builtin subclass's that keeps
    /// the builtin's `__eq__`, a standard-library type's, or identity, under
    /// which the equal values are one. A builtin subclass whose `__eq__` is
    /// its own joins values those atoms read apart, since they read the
    /// builtin's storage: a case-insensitive `str` subclass holds `"A"` in the
    /// literal of `"a"`, which `Regex("a")` refuses. The default answers
    /// `false`, the reading that keeps a proof by the constant only where the
    /// constant is alone.
    fn equal_values_read_alike(&self, _constant: ConstIx) -> bool {
        false
    }

    /// Whether a bound or a step on the pooled `operand` answers alike for any
    /// two values the literal of a constant holds, where
    /// [`Self::equal_values_read_alike`] says so of the constant; `false` where
    /// the bindings cannot say.
    ///
    /// `x >= b` and `x % b` run the operand's reflected method too, and a class
    /// writing its own may tell `0.0` from `-0.0`, or `Decimal("1")` from
    /// `Decimal("1.0")`, each one value to `==`. A `datetime` whose zone changes
    /// its clock is read by the clock beside a value of that zone and by the
    /// instant beside any other, and an instant named in both is one value to
    /// `==`.
    fn answers_equal_values_alike(&self, _operand: OperandIx) -> bool {
        false
    }

    /// Whether `refinement`, a class under bounds, holds a value the bounds give
    /// -- an operand of one, or a value next to it -- that is outside `other`,
    /// where one is given. `false` where none is found, which says nothing of the
    /// values no bound names.
    ///
    /// A value the walk of `refinement` admits is the proof that it holds one, and
    /// the walk of `other` refusing it the refutation of the inclusion:
    /// `Annotated[date, Ge(d)]` holds `d`, which is no `str`.
    fn holds_a_value_of_its_bounds(&self, _refinement: &Schema, _other: Option<&Schema>) -> bool {
        false
    }
}

/// The trivial [`LeafRelations`] that decides nothing — the core default, under
/// which `Instance` and `Literal` relations stay conservative.
pub struct NoLeafRelations;

impl LeafRelations for NoLeafRelations {
    fn leaf_subtype(&self, _sub: &Schema, _sup: &Schema) -> Option<bool> {
        None
    }
}

/// An oracle that decides nothing reads no pool either, so a schema naming a
/// constant refuses to lower here and is decided by the rules alone.
impl Constants for NoLeafRelations {}

/// Whether the intersection contains a schema and its complement, `A ∩ ¬A` being
/// empty [FCB08, Def. 4.1].
///
/// The law is a law **about sets**, and it is applied only where both sides are
/// one. An atom that runs a callback is not: a predicate is arbitrary code
/// evaluated once per occurrence, so nothing makes the two occurrences agree.
/// A predicate that alternates puts a value in `A` and in `¬A` at once, and the
/// law would report the meet empty with that value as a witness against it.
///
/// The emptiness decision's reading of the complement law, decided
/// structurally on the member list, with `definitions` for a reference
/// to be read through. The constructors read [`has_complementary_pair_within`]
/// with the definitions they hold, and the decision asks it twice: with none,
/// which the meets holding no reference need and which walks no definition,
/// and with the query's where the meet is left open, so the two apply one
/// statement of the law and `json & ~json` meets in nothing to the decision as
/// it does to construction.
///
/// A member list here may be in any order -- a rule or a law builds a meet
/// directly -- so a member is found by a scan, and past [`SCANNED`] members by a search
/// where the list is in order, as a constructor leaves it, since a meet of `n`
/// complements scanned for each is `n²` comparisons.
#[inline]
pub(crate) fn has_complementary_pair(
    members: &[Schema],
    oracle: &dyn LeafRelations,
    definitions: &[Schema],
) -> bool {
    if is_searched(members) {
        return a_long_list_has_a_complementary_pair(members, oracle, definitions);
    }
    has_complementary_pair_within(members, Connective::Meet, oracle, definitions, |wanted| {
        members.contains(wanted)
    })
}

/// Whether a member is searched for among `members` rather than scanned for: past
/// [`SCANNED`] of them, where they are in order.
#[inline]
pub(crate) fn is_searched(members: &[Schema]) -> bool {
    members.len() > SCANNED && members.is_sorted()
}

/// [`has_complementary_pair`] of a long list in order, each member searched for. Out of
/// line, so a short list, which nearly every meet has, pays one test for it.
#[cold]
#[inline(never)]
fn a_long_list_has_a_complementary_pair(
    members: &[Schema],
    oracle: &dyn LeafRelations,
    definitions: &[Schema],
) -> bool {
    has_complementary_pair_within(members, Connective::Meet, oracle, definitions, |wanted| {
        members.binary_search(wanted).is_ok()
    })
}

/// The members a list is scanned for a complement among, whatever its order: one of more
/// is searched.
///
/// **This bound is cost.** Asking whether a list is in order compares each two neighbors, so
/// a short one is scanned for less. It moves no answer: a search is of a list in order.
pub(crate) const SCANNED: usize = 32;

/// Which connective a member list belongs to, which decides the one compound
/// shape the complement law also reads there.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Connective {
    /// A union's members: `A | ~A` is the top.
    Join,
    /// A meet's members: `A & ~A` is the bottom.
    Meet,
}

/// The same, with the definitions a reference in `members` may name, and with
/// `holds` answering whether a schema is one of `members`.
///
/// A `Ref` is not a set on its own evidence -- what it names is elsewhere -- so
/// with no definitions to read, the fold declines for every recursive schema and
/// `json & ~json` stands. Given them, the reference is resolved and the law
/// applies to a fixpoint like any other set, a set and its complement meeting
/// in nothing and joining to everything [FCB08, Def. 4.1], where the fixpoint
/// is contractive [Cas23, Def. 2.1].
///
/// **A schema of the connective's own kind is held as its members.** A
/// constructor flattens a nested join into the join, so `A | ~A` with `A = int |
/// str` is the list `int, str, ~(int | str)`, where no single member is `A`:
/// asked of one member at a time the fold would decline, and the join would
/// stand beside a page saying none does. So a complement of a union, in a
/// join, pairs with the members of that union, each in the list, and a
/// complement of a meet, in a meet, with the members of that meet. The inner
/// schema is asked whether it is a set, which is the whole of what the law
/// needs.
///
/// `holds` is the caller's because the caller knows the list's order: a
/// constructor's list is sorted, and a search there keeps a join of `n`
/// complements to `n log n` comparisons where a scan is `n^2` -- two thousand
/// complements take 22 ms and eight thousand 326 ms that way, in a debug
/// build.
pub(crate) fn has_complementary_pair_within(
    members: &[Schema],
    connective: Connective,
    oracle: &dyn LeafRelations,
    definitions: &[Schema],
    holds: impl Fn(&Schema) -> bool,
) -> bool {
    complemented_members(members, connective, holds)
        .any(|inner| denotes_a_set_within(inner, oracle, definitions))
}

/// The sets among `members` that stand beside their complement, whose join is
/// every value and whose meet is none [FCB08, Def. 4.1], as
/// [`has_complementary_pair_within`] reads the list and asked of no oracle.
pub(crate) fn complemented_members(
    members: &[Schema],
    connective: Connective,
    holds: impl Fn(&Schema) -> bool,
) -> impl Iterator<Item = &Schema> {
    members.iter().filter_map(move |member| {
        let Schema::Complement(inner) = member else {
            return None;
        };
        let paired = holds(inner)
            || match (connective, &**inner) {
                (Connective::Join, Schema::Union(parts))
                | (Connective::Meet, Schema::Intersection(parts)) => parts.iter().all(&holds),
                _ => false,
            };
        paired.then_some(&**inner)
    })
}

/// Whether a schema denotes a *set*: the same values however often it is asked.
///
/// Sound rather than complete, and conservative in the direction that declines.
/// A callback is the atom this rules out: `Predicate` runs user code, so two
/// occurrences of one schema can disagree, and a law that assumes they agree is
/// not a law about this.
///
/// An atom with no callback is a set **under the trust base**
/// (`docs/explanation/soundness.md`): an attribute is a reading of the value, and a
/// constant's `==`, a bound's comparison, a length and a step's `%` are answers
/// Python's rules make facts about the value. A value whose method answers two
/// calls differently is outside the sets a law here is about, and the five
/// known-unsound tests in `tests/test_decision_adversarial.py` pin what it is
/// answered. Python asks nothing of a predicate, and correct code answers one
/// differently on two calls, so it is declined rather than assumed.
///
/// A class is referred to the `oracle`: `isinstance` against a metaclass that
/// overrides `__instancecheck__` is a callback too, and telling a pure class from
/// a hooked one needs the class object, which only the bindings hold.
///
/// A **reference** is read where `definitions` holds what it names, and refused
/// where it does not -- a callback may hide behind a body that is not in hand.
/// Given the body, a reference met again while that body is being walked is
/// *assumed* to be a set: the greatest-fixpoint reading the rest of the
/// recursion uses, and the only one that terminates.
///
/// **That assumption is contractivity [Cas23, Def. 2.1], and this does not
/// check it.** A
/// contractive body denotes one set of finite values, by induction on the
/// value (`docs/dev/theory.md`, Recursion), which is what makes "the set the
/// reference denotes" a thing to speak of at all; a body whose reference is
/// unguarded may have many fixpoints or none, and `t = ~t` has none. Read as
/// a set anyway, such a reference lets a caller fold `t | ~t` to the top --
/// a lattice law applied to a set that does not exist.
///
/// The precondition is discharged before any `Ref` reaches here from the
/// frontend: `recursive` builds its body around a `SelfRef`, which the arm
/// below refuses outright, and `occurs_unguarded_under` runs on the resolved
/// body before the definition is handed to anything. A caller assembling a
/// definitions table by hand owes the same check.
pub(crate) fn denotes_a_set_within(
    schema: &Schema,
    oracle: &dyn LeafRelations,
    definitions: &[Schema],
) -> bool {
    every_node_within(schema, definitions, |node| asks_no_callback(node, oracle))
}

/// [`denotes_a_set_within`] definitions each of which denotes one, `named` of them, so a
/// reference to one is read without its body.
pub(crate) fn denotes_a_set_beside(
    schema: &Schema,
    oracle: &dyn LeafRelations,
    named: usize,
) -> bool {
    let mut pending: Vec<&Schema> = Vec::new();
    let mut root = Some(schema);
    while let Some(node) = root.take().or_else(|| pending.pop()) {
        match node {
            Schema::Ref(index) if index.get() < named => {}
            Schema::Ref(_) | Schema::SelfRef(_) => return false,
            node if !asks_no_callback(node, oracle) => return false,
            node => node.push_children(&mut pending),
        }
    }
    true
}

/// Whether each of `definitions` denotes a set ([`denotes_a_set_within`]), its own node
/// and its references' alike.
///
/// Each body is read once and a reference to one of them where it stands, since what it
/// names is read in its turn: a walk that followed it would read the bodies below each
/// definition again for every definition above them.
pub(crate) fn every_definition_denotes_a_set(
    definitions: &[Schema],
    oracle: &dyn LeafRelations,
) -> bool {
    let each = |body: &Schema| denotes_a_set_beside(body, oracle, definitions.len());
    definitions.iter().all(each)
}

/// Whether one node runs no user code to answer membership: no predicate, and
/// no class whose `isinstance` the bindings cannot vouch for.
///
/// Only the bindings hold the class, so only they can tell a pure one from a
/// hooked one, and no answer is the conservative answer.
pub(crate) fn asks_no_callback(node: &Schema, oracle: &dyn LeafRelations) -> bool {
    match node {
        Schema::Instance(_) => oracle.atom_denotes_a_set(node) == Some(true),
        Schema::Refine { constraints, .. } => !constraints
            .iter()
            .any(|constraint| matches!(constraint, Constraint::Predicate(_))),
        _ => true,
    }
}

/// Whether `admits` holds of every node `schema` reaches, through the
/// definitions a reference names: the walk [`denotes_a_set_within`] takes,
/// with the question asked of each node left to the caller.
///
/// A reference is read where `definitions` holds what it names and refused
/// where it does not, and a reference met again inside its own body is not
/// read twice. A `SelfRef` is refused outright: it is a build marker, and what
/// it stands for is not in hand.
pub(crate) fn every_node_within(
    schema: &Schema,
    definitions: &[Schema],
    mut admits: impl FnMut(&Schema) -> bool,
) -> bool {
    // The root is held beside the worklist rather than inside it. A one-element
    // `vec![...]` is a heap allocation, and most schemas asked this question
    // answer from the root alone -- an atom has no children to defer, and a
    // refusal returns before reaching any. Seeding the loop this way leaves the
    // worklist empty until a node actually has children, so the common call
    // allocates nothing; the order is the stack's either way, since the root is
    // the only thing the vector held.
    let mut pending: Vec<&Schema> = Vec::new();
    let mut root = Some(schema);
    let mut open: Vec<DefIx> = Vec::new();
    while let Some(node) = root.take().or_else(|| pending.pop()) {
        match node {
            Schema::Ref(index) => {
                if open.contains(index) {
                    continue;
                }
                let Some(body) = definitions.get(index.get()) else {
                    return false;
                };
                open.push(*index);
                pending.push(body);
            }
            Schema::SelfRef(_) => return false,
            // Every other node is asked, then searched through its children,
            // which the term states once. Restating the child set here is how
            // a variant added later hides a node from this walk while an
            // exhaustive `match` reports nothing.
            _ => {
                if !admits(node) {
                    return false;
                }
                node.push_children(&mut pending);
            }
        }
    }
    true
}

#[cfg(test)]
pub(crate) mod tests;
