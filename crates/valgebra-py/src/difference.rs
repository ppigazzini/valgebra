//! A refutation from a value of one schema outside another, searched for in both spellings.
//!
//! `t ⊆ s` fails exactly where a value of `t` lies outside `s` [FCB08, §4.1], so one such
//! value refutes the pair whatever the deciders can read of the two sets. Where the rules
//! and the finite reading decline, the relation searches for one, before the readings past
//! the rules. A **goal** is a schema and a side of it, and a value is asked to meet every
//! goal of a set at once, starting from `t` inside and `s` outside: the two spellings are
//! read together, so a part that stands alike on both sides is seen to leave no value and
//! the search turns to the part where they differ.
//!
//! A complement turns a goal over, a meet inside and a union outside split into goals held
//! together, and a union inside and a meet outside are a **choice**, as not-rewriting pushes
//! a negation through each operator [ABC+22, §5.2]. A choice with one way left is taken at
//! once, and a way of another that fails is given back. What is left is a set of goals over
//! scalars, sequences, sets and records of one kind, and the value is built of them: a
//! scalar from the constants, bounds, lengths and patterns the goals name; a container from
//! its parts, each part's goals those of every container it stands in, and one part outside
//! for each container the value has to miss [ABC+22, §6.2].
//!
//! **The search proves nothing.** The value it builds is a guess until the walks read it:
//! one the subject admits and the supertype refuses, each walk finishing without a stop,
//! refutes the pair ([`PoolRelations::finds_outside`]), and a search that ends with none
//! leaves it undecided. So the builder may read a constraint loosely, or a goal not at all.
//! A side holding code a second call may answer differently is read at the bound that
//! holds none of it ([`bounded_by_facts`](crate::finite::bounded_by_facts)), so no answer
//! of that code decides whether the value refutes.

use std::cell::{Cell, OnceCell, RefCell};
use std::rc::Rc;

use pyo3::PyTypeInfo as _;
use pyo3::prelude::*;
use pyo3::types::{
    PyBool, PyBytes, PyDict, PyFloat, PyFrozenSet, PyInt, PyList, PySet, PyString, PyTuple,
};
use rustc_hash::FxHashMap;
use valgebra_core::{
    CollKind, Constraint, Field, MapClause, OperandIx, Schema, SeqKind, SeqShape, a_text_apart,
    a_text_of, every_text_of,
};

use crate::check::pinned_constants;
use crate::oracle::PoolRelations;

mod numbers;

use numbers::Numbers;

/// The steps one search spends: a goal read, a way of a choice weighed, a part built.
///
/// **This bound is cost.** The search runs where the deciders gave up, so it is what an
/// undecided relation pays beside them. A text pays one for each [`LETTERS_A_STEP`], so it
/// bounds the characters a search writes too.
pub(crate) const DIFFERENCE_STEPS: usize = 1 << 13;

/// The containers a value is built through, one inside another.
///
/// **This bound is shape.** Each takes a few native frames, and it holds the search well
/// inside the least stack a thread has. A reference spends none, since a contractive
/// definition names itself only from inside a container.
pub(crate) const DIFFERENCE_DEPTH: usize = 24;

/// The characters of a text written for one step.
const LETTERS_A_STEP: usize = 64;

/// A value `subject` admits and `supertype` refuses, which is one of their difference
/// [FCB08, §4.1], or `None` where the search ends or spends [`DIFFERENCE_STEPS`] without
/// one. A value the walks refuse is no answer, so the caller asks them.
pub(crate) fn a_value_outside<'py>(
    py: Python<'py>,
    oracle: &PoolRelations<'py, '_>,
    subject: &Schema,
    supertype: &Schema,
    literals: &[Py<PyAny>],
    definitions: &[Schema],
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let search = Search::new(py, oracle, literals, definitions, DIFFERENCE_STEPS);
    let goals = vec![search.outside(supertype), search.inside(subject)];
    search.met(goals, DIFFERENCE_DEPTH)
}

/// The side of a schema a goal asks a value of.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum Side {
    Inside,
    Outside,
    /// Outside the constraint at this place of a refinement, which is asked of a container
    /// only: a length its size breaks. A scalar is read against the refinement whole.
    Breaks(usize),
}

/// A schema and the side of it a value is asked for. Two goals are one where their schemas
/// are equal, however far apart the two are written: the number a schema is given
/// ([`Search::numbered`]) says which.
#[derive(Clone, Copy)]
struct Goal<'a> {
    number: usize,
    schema: &'a Schema,
    side: Side,
}

impl PartialEq for Goal<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.key() == other.key()
    }
}

impl<'a> Goal<'a> {
    const fn key(&self) -> (usize, Side) {
        (self.number, self.side)
    }

    /// The same schema on the other side, which no value meets beside this one.
    fn turned(self) -> Option<Self> {
        let side = match self.side {
            Side::Inside => Side::Outside,
            Side::Outside => Side::Inside,
            Side::Breaks(_) => return None,
        };
        Some(Self { side, ..self })
    }

    /// The constraint of a refinement the value has to break, if that is what is asked.
    fn broken(&self) -> Option<&'a Constraint> {
        match (self.side, self.schema) {
            (Side::Breaks(at), Schema::Refine { constraints, .. }) => constraints.get(at),
            _ => None,
        }
    }

    /// The constraints the value has to meet, every one.
    fn kept(&self) -> &'a [Constraint] {
        match (self.side, self.schema) {
            (Side::Inside, Schema::Refine { constraints, .. }) => constraints,
            _ => &[],
        }
    }

    /// The constraints the value has to break one of, or fall outside their base.
    fn missed(&self) -> &'a [Constraint] {
        match (self.side, self.schema) {
            (Side::Outside, Schema::Refine { constraints, .. }) => constraints,
            _ => &[],
        }
    }
}

/// The goals a reading has read, in order, with a bit for each side of each schema, so
/// that asking for one takes no longer beside ten thousand constants than beside one.
#[derive(Clone, Default)]
struct Goals<'a> {
    listed: Vec<Goal<'a>>,
    /// Two bits a schema's number, its inside's and its outside's.
    held: Vec<u64>,
}

impl<'a> Goals<'a> {
    /// The word and the bit of `goal`, or `None` for one constraint of a refinement, of which
    /// a reading has few.
    const fn place(goal: &Goal<'_>) -> Option<(usize, u64)> {
        let side = match goal.side {
            Side::Inside => 0,
            Side::Outside => 1,
            Side::Breaks(_) => return None,
        };
        Some((goal.number / 32, 1 << (goal.number % 32 * 2 + side)))
    }

    fn contains(&self, goal: &Goal<'a>) -> bool {
        match Self::place(goal) {
            Some((word, bit)) => self.held.get(word).is_some_and(|held| held & bit != 0),
            None => self.listed.contains(goal),
        }
    }

    fn push(&mut self, goal: Goal<'a>) {
        if let Some((word, bit)) = Self::place(&goal) {
            if self.held.len() <= word {
                self.held.resize(word + 1, 0);
            }
            if let Some(held) = self.held.get_mut(word) {
                *held |= bit;
            }
        }
        self.listed.push(goal);
    }
}

/// One way to settle a choice: the goals it adds, the kinds a value of it can have, the
/// kinds holding a value outside it, and the constants it pins required keys to.
#[derive(Clone)]
struct Way<'a> {
    goals: Vec<Goal<'a>>,
    kinds: Kinds,
    missing: Kinds,
    pins: Pins<'a>,
}

/// A key every dict of a set holds, and the constants it holds it under one of: their slots
/// in the pool, sorted.
type Pin<'a> = (&'a str, Rc<[usize]>);
/// The pins of one set, in the order of their keys.
type Pins<'a> = Rc<[Pin<'a>]>;

type Choice<'a> = Rc<[Way<'a>]>;

/// The kinds a search builds a value of, as a set.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct Kinds(u16);

impl Kinds {
    const NONE: Self = Self(0);
    const NULL: Self = Self(1);
    const INT: Self = Self(1 << 1);
    const BOOL: Self = Self(1 << 2);
    const TEXT: Self = Self(1 << 3);
    const FLOAT: Self = Self(1 << 4);
    const BYTES: Self = Self(1 << 5);
    const LIST: Self = Self(1 << 6);
    const TUPLE: Self = Self(1 << 7);
    const DICT: Self = Self(1 << 8);
    const SET: Self = Self(1 << 9);
    const FROZEN: Self = Self(1 << 10);
    const EVERY: Self = Self((1 << 11) - 1);
    const CONTAINERS: Self = Self::LIST
        .or(Self::TUPLE)
        .or(Self::DICT)
        .or(Self::SET)
        .or(Self::FROZEN);
    /// Each kind alone, the cheapest to build first.
    const EACH: [Self; 11] = [
        Self::NULL,
        Self::INT,
        Self::BOOL,
        Self::TEXT,
        Self::FLOAT,
        Self::BYTES,
        Self::LIST,
        Self::TUPLE,
        Self::DICT,
        Self::SET,
        Self::FROZEN,
    ];

    const fn and(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    const fn or(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    const fn others(self) -> Self {
        Self(Self::EVERY.0 & !self.0)
    }

    const fn meets(self, other: Self) -> bool {
        self.0 & other.0 != 0
    }

    const fn sequence(container: SeqKind) -> Self {
        match container {
            SeqKind::List => Self::LIST,
            SeqKind::Tuple => Self::TUPLE,
        }
    }

    const fn collection(container: CollKind) -> Self {
        match container {
            CollKind::Set => Self::SET,
            CollKind::FrozenSet => Self::FROZEN,
        }
    }

    /// The kind of a constant.
    fn of(constant: &Bound<'_, PyAny>) -> Self {
        if constant.is_none() {
            Self::NULL
        } else if constant.is_instance_of::<PyBool>() {
            Self::BOOL
        } else if constant.is_instance_of::<PyInt>() {
            Self::INT
        } else if constant.is_instance_of::<PyFloat>() {
            Self::FLOAT
        } else if constant.is_instance_of::<PyString>() {
            Self::TEXT
        } else if constant.is_instance_of::<PyBytes>() {
            Self::BYTES
        } else {
            Self::EVERY
        }
    }
}

/// A set of goals part read: what is still to read, what has been, the choices open between
/// them, the kinds a value can still have, and the constants left to each key a dict of them
/// has to hold under one.
#[derive(Clone)]
struct Reading<'a> {
    pending: Vec<Goal<'a>>,
    read: Goals<'a>,
    choices: Vec<Choice<'a>>,
    kinds: Kinds,
    pinned: Vec<Pin<'a>>,
}

/// What a set of goals comes to once every forced step is taken.
enum Read<'a> {
    /// No value meets them, or the steps ran out.
    Empty,
    /// Every goal is read and no choice is open: a value is built of them.
    Whole,
    /// A choice is open, and these are the ways left of it.
    Open(Choice<'a>),
}

type Built<'py> = PyResult<Option<Bound<'py, PyAny>>>;
/// The sets of goals already searched, each with the depth it was searched to and the value
/// found. A set with no value at one depth may have one at a greater.
type Searched<'py> = FxHashMap<Key, (usize, Option<Bound<'py, PyAny>>)>;
/// A set of goals, whatever order they were reached in.
type Key = Vec<(usize, Side)>;

struct Search<'s, 'py, 'a> {
    py: Python<'py>,
    oracle: &'s PoolRelations<'py, 'a>,
    literals: &'s [Py<PyAny>],
    definitions: &'s [Schema],
    left: Cell<usize>,
    numbers: RefCell<FxHashMap<&'s Schema, usize>>,
    kinds_named: RefCell<FxHashMap<(usize, bool, Kinds), Kinds>>,
    /// The constants each schema pins keys to, by its number.
    pins: RefCell<FxHashMap<usize, Pins<'s>>>,
    searched: RefCell<Searched<'py>>,
    /// The sets of goals a value is being built of, outermost first.
    building: RefCell<Vec<Key>>,
    /// The place in `building` of the outermost set met again since the innermost began.
    met_above: Cell<usize>,
}

impl<'s, 'py, 'a> Search<'s, 'py, 'a> {
    fn new(
        py: Python<'py>,
        oracle: &'s PoolRelations<'py, 'a>,
        literals: &'s [Py<PyAny>],
        definitions: &'s [Schema],
        steps: usize,
    ) -> Self {
        Self {
            py,
            oracle,
            literals,
            definitions,
            left: Cell::new(steps),
            numbers: RefCell::default(),
            kinds_named: RefCell::default(),
            pins: RefCell::default(),
            searched: RefCell::default(),
            building: RefCell::default(),
            met_above: Cell::new(usize::MAX),
        }
    }

    /// Take `steps` of the bound, or the last of it: a search that cannot pay is over. Every
    /// reading and every builder pays before it builds, so a search out of steps builds
    /// nothing more and needs no test of its own for it.
    fn pays(&self, steps: usize) -> bool {
        let left = self.left.get();
        self.left.set(left.saturating_sub(steps));
        steps < left
    }

    /// The number of `schema`, one for every schema equal to it.
    fn numbered(&self, schema: &'s Schema) -> usize {
        let mut numbers = self.numbers.borrow_mut();
        let next = numbers.len();
        *numbers.entry(schema).or_insert(next)
    }

    fn goal(&self, schema: &'s Schema, side: Side) -> Goal<'s> {
        Goal {
            number: self.numbered(schema),
            schema,
            side,
        }
    }

    fn inside(&self, schema: &'s Schema) -> Goal<'s> {
        self.goal(schema, Side::Inside)
    }

    fn outside(&self, schema: &'s Schema) -> Goal<'s> {
        self.goal(schema, Side::Outside)
    }

    /// A value meeting every goal of `goals`, built through at most `depth` containers.
    ///
    /// The goals met again while a value of them is being built have none to give: a value
    /// holding another of the same goals is no smaller than the one it holds, which is
    /// found without it. A set that failed only because it met one still being built above
    /// it is not kept as a failure, since it may be met once that one is.
    fn met(&self, goals: Vec<Goal<'s>>, depth: usize) -> Built<'py> {
        let mut key: Key = goals.iter().map(Goal::key).collect();
        key.sort_unstable();
        key.dedup();
        if let Some((searched, value)) = self.searched.borrow().get(&key)
            && (value.is_some() || *searched >= depth)
        {
            return Ok(value.clone());
        }
        let building = self
            .building
            .borrow()
            .iter()
            .position(|above| *above == key);
        if let Some(at) = building {
            self.met_above.set(self.met_above.get().min(at));
            return Ok(None);
        }
        let place = self.building.borrow().len();
        self.building.borrow_mut().push(key);
        let before = self.met_above.replace(usize::MAX);
        let value = self.search(goals, &[], depth)?;
        let above = self.met_above.get();
        let is_settled = value.is_some() || above >= place;
        // Passed on whole: every caller was placed before this one, and reads a place from
        // this one on as settled, as `is_settled` reads this one's callees'.
        self.met_above.set(before.min(above));
        if let Some(key) = self.building.borrow_mut().pop()
            && is_settled
        {
            self.searched
                .borrow_mut()
                .insert(key, (depth, value.clone()));
        }
        Ok(value)
    }

    /// A value meeting every goal of `goals` and equal to none of `apart`, since a dict holds
    /// each key once and a set each element. For words it is one more of the goals' language
    /// without the ones held [ABC+22, §3.4.2]. `None` where there is none, or none the builders reach, which take a scalar
    /// apart and no container.
    fn another(
        &self,
        goals: Vec<Goal<'s>>,
        apart: &[Bound<'py, PyAny>],
        depth: usize,
    ) -> Built<'py> {
        if apart.is_empty() {
            return self.met(goals, depth);
        }
        // A step for each value to differ from, so many of them end the search.
        if !self.pays(apart.len()) {
            return Ok(None);
        }
        let value = self.search(goals, apart, depth)?;
        Ok(value.filter(|value| !apart.iter().any(|held| is_one_key(held, value))))
    }

    /// Read `goals`, taking each way of a choice in turn and giving back the ones that fail.
    /// The choices taken are kept in a list rather than on the native stack, since their
    /// number is the schema's. A scalar equal to one of `apart` is no value of them.
    fn search(
        &self,
        goals: Vec<Goal<'s>>,
        apart: &[Bound<'py, PyAny>],
        depth: usize,
    ) -> Built<'py> {
        let mut taken: Vec<(Reading<'s>, Choice<'s>, usize)> = Vec::new();
        let mut reading = Reading {
            pending: goals,
            read: Goals::default(),
            choices: Vec::new(),
            kinds: Kinds::EVERY,
            pinned: Vec::new(),
        };
        loop {
            match self.read(&mut reading) {
                Read::Empty => {}
                Read::Whole => {
                    let value = self.built(&reading, apart, depth)?;
                    if value.is_some() {
                        return Ok(value);
                    }
                }
                Read::Open(ways) => taken.push((reading, ways, 0)),
            }
            reading = loop {
                let Some((from, ways, next)) = taken.last_mut() else {
                    return Ok(None);
                };
                let Some(way) = ways.get(*next) else {
                    taken.pop();
                    continue;
                };
                *next += 1;
                if !self.pays(1 + from.read.listed.len() + from.choices.len()) {
                    return Ok(None);
                }
                let mut taking = from.clone();
                taking.pending.extend_from_slice(&way.goals);
                break taking;
            };
        }
    }

    /// Read every pending goal and take every choice with one way left.
    ///
    /// A goal every value of the kinds left meets asks nothing, since an operator of one type
    /// is met by every value of another [ABC+22, §3.3], so it is dropped with the choice it is
    /// a way of. A way holding a required key to constants none of which is left is no way,
    /// and a key every way of a choice pins is left what they pin it to between them: two
    /// unions of records told apart by a constant are read down to the records they share in
    /// a look at each way, where taken a pair at a time they cost their product.
    fn read(&self, reading: &mut Reading<'s>) -> Read<'s> {
        loop {
            while let Some(goal) = reading.pending.pop() {
                if !self.pays(1) {
                    return Read::Empty;
                }
                if !self.missing(&goal).meets(reading.kinds) || reading.read.contains(&goal) {
                    continue;
                }
                if goal
                    .turned()
                    .is_some_and(|turned| reading.read.contains(&turned))
                {
                    return Read::Empty;
                }
                reading.read.push(goal);
                reading.kinds = reading.kinds.and(self.kinds(&goal));
                if !self.split(&goal, reading) {
                    return Read::Empty;
                }
                let pins = self.pins(&goal);
                if !admits(&reading.pinned, &pins) {
                    return Read::Empty;
                }
                for (key, constants) in pins.iter() {
                    pin(&mut reading.pinned, key, constants);
                }
            }
            let mut forced = None;
            let mut at = 0;
            while let Some(choice) = reading.choices.get_mut(at) {
                if !self.pays(choice.len()) {
                    return Read::Empty;
                }
                let read = &reading.read;
                let is_settled = |way: &Way<'s>| {
                    !way.missing.meets(reading.kinds)
                        || way.goals.iter().all(|goal| read.contains(goal))
                };
                if choice.iter().any(is_settled) {
                    reading.choices.swap_remove(at);
                    continue;
                }
                let is_refused = |goal: &Goal<'s>| {
                    let turned = goal.turned();
                    turned.is_some_and(|turned| read.contains(&turned))
                };
                let is_open = |way: &&Way<'s>| {
                    way.kinds.meets(reading.kinds)
                        && !way.goals.iter().any(is_refused)
                        && admits(&reading.pinned, &way.pins)
                };
                let open = choice.iter().filter(is_open).count();
                if open != choice.len() {
                    *choice = choice.iter().filter(is_open).cloned().collect();
                }
                match &**choice {
                    [] => return Read::Empty,
                    [way] => {
                        forced = Some(way.goals.clone());
                        reading.choices.swap_remove(at);
                        break;
                    }
                    ways => {
                        for (key, constants) in pinned_by_each(ways) {
                            pin(&mut reading.pinned, key, &constants);
                        }
                        at += 1;
                    }
                }
            }
            match forced {
                Some(goals) => reading.pending.extend(goals),
                None => return reading.choices.pop().map_or(Read::Whole, Read::Open),
            }
        }
    }

    /// Push what `goal` comes to one constructor in, as not-rewriting pushes a negation
    /// [ABC+22, §5.2]. That is the goals a value has to meet together, or a choice of them,
    /// and `false` where no value the search builds meets it.
    fn split(&self, goal: &Goal<'s>, reading: &mut Reading<'s>) -> bool {
        let inside = match goal.side {
            Side::Inside => true,
            Side::Outside => false,
            Side::Breaks(_) => return true,
        };
        match goal.schema {
            Schema::Complement(inner) => {
                let side = if inside { Side::Outside } else { Side::Inside };
                reading.pending.push(self.goal(inner, side));
            }
            Schema::Ref(at) => match self.definitions.get(at.get()) {
                Some(body) => reading.pending.push(self.goal(body, goal.side)),
                None => return false,
            },
            Schema::Union(members) | Schema::Intersection(members) => {
                let goals = members.iter().map(|member| self.goal(member, goal.side));
                if matches!(goal.schema, Schema::Union(_)) == inside {
                    if !self.pays(members.len()) {
                        return false;
                    }
                    let ways: Choice<'s> = goals.map(|goal| self.way(vec![goal])).collect();
                    reading.choices.push(ways);
                } else {
                    reading.pending.extend(goals);
                }
            }
            Schema::Refine { base, constraints } => {
                let base = self.inside(base);
                if inside {
                    reading.pending.push(base);
                } else if self.kinds(&base).meets(Kinds::CONTAINERS) {
                    // A scalar is tried against the refinement whole; a container is built
                    // to break a length or to fall outside the base.
                    let mut ways = vec![self.way(vec![self.outside(base.schema)])];
                    ways.extend((0..constraints.len()).map(|at| {
                        let breaks = Goal {
                            side: Side::Breaks(at),
                            ..*goal
                        };
                        self.way(vec![base, breaks])
                    }));
                    reading.choices.push(ways.into());
                }
            }
            // An atom, a container and a class, whose inside has no kind to build.
            _ => {}
        }
        true
    }

    fn way(&self, goals: Vec<Goal<'s>>) -> Way<'s> {
        let kinds = goals
            .iter()
            .fold(Kinds::EVERY, |kinds, goal| kinds.and(self.kinds(goal)));
        let missing = goals
            .iter()
            .fold(Kinds::NONE, |kinds, goal| kinds.or(self.missing(goal)));
        let pins = match goals.as_slice() {
            [goal] => self.pins(goal),
            _ => Pins::default(),
        };
        Way {
            goals,
            kinds,
            missing,
            pins,
        }
    }

    /// The keys a dict inside `goal` has to hold under a constant.
    fn pins(&self, goal: &Goal<'s>) -> Pins<'s> {
        if goal.side != Side::Inside {
            return Pins::default();
        }
        if let Some(pins) = self.pins.borrow().get(&goal.number) {
            return Rc::clone(pins);
        }
        let mut pins = Vec::new();
        self.collect_pins(goal.schema, &mut pins);
        pins.sort_unstable_by_key(|(key, _)| *key);
        let pins: Pins<'s> = pins.into();
        self.pins.borrow_mut().insert(goal.number, Rc::clone(&pins));
        pins
    }

    fn collect_pins(&self, schema: &'s Schema, pins: &mut Vec<Pin<'s>>) {
        match schema {
            Schema::KeyedMap { fields, .. } => {
                for field in fields.iter().filter(|field| field.required) {
                    if let Some(mut constants) = pinned_constants(&field.schema) {
                        constants.sort_unstable();
                        pin(pins, &field.name, &constants.into());
                    }
                }
            }
            Schema::Refine { base, .. } => self.collect_pins(base, pins),
            Schema::Intersection(members) => {
                for member in members.iter() {
                    self.collect_pins(member, pins);
                }
            }
            Schema::Ref(at) => {
                if let Some(body) = self.definitions.get(at.get()) {
                    self.collect_pins(body, pins);
                }
            }
            _ => {}
        }
    }

    /// The kinds a value the search builds inside or outside a schema can have, as `goal`
    /// asks: every one it has, and some it has not.
    fn kinds(&self, goal: &Goal<'s>) -> Kinds {
        match goal.side {
            Side::Inside => self.kinds_of(goal.schema, true, Kinds::NONE),
            Side::Outside => self.kinds_of(goal.schema, false, Kinds::NONE),
            Side::Breaks(_) => Kinds::EVERY,
        }
    }

    /// The kinds of the values `goal` refuses: every one, and some it admits whole. A class
    /// may hold a value of any kind, though the search builds none of it.
    fn missing(&self, goal: &Goal<'s>) -> Kinds {
        match goal.side {
            Side::Inside => self.kinds_of(goal.schema, false, Kinds::EVERY),
            Side::Outside => self.kinds_of(goal.schema, true, Kinds::EVERY),
            Side::Breaks(_) => Kinds::EVERY,
        }
    }

    /// The kinds of the values inside `schema` or outside it, `classes` being the kinds read
    /// of a class and of an attribute record.
    fn kinds_of(&self, schema: &'s Schema, inside: bool, classes: Kinds) -> Kinds {
        // Outside a set holding a kind in part a value may have the kind still.
        let part = |kinds: Kinds| if inside { kinds } else { Kinds::EVERY };
        let whole = |kinds: Kinds| if inside { kinds } else { kinds.others() };
        let is_top = |schema: &Schema| matches!(schema, Schema::Anything(_));
        match schema {
            Schema::Anything(_) => whole(Kinds::EVERY),
            Schema::NoneType => whole(Kinds::NULL),
            Schema::Bool => whole(Kinds::BOOL),
            Schema::Int => whole(Kinds::INT.or(Kinds::BOOL)),
            Schema::Float => whole(Kinds::FLOAT),
            Schema::Str => whole(Kinds::TEXT),
            Schema::Bytes => whole(Kinds::BYTES),
            Schema::Complement(inner) => self.kinds_of(inner, !inside, classes),
            Schema::Union(members) | Schema::Intersection(members) => {
                let each = members
                    .iter()
                    .map(|member| self.kinds_of(member, inside, classes));
                if matches!(schema, Schema::Union(_)) == inside {
                    each.fold(Kinds::NONE, Kinds::or)
                } else {
                    each.fold(Kinds::EVERY, Kinds::and)
                }
            }
            Schema::Ref(at) => self.kinds_named(at.get(), inside, classes),
            Schema::Refine { base, .. } => part(self.kinds_of(base, true, classes)),
            Schema::Literal(at) => match self.literals.get(at.get()) {
                Some(constant) => part(Kinds::of(constant.bind(self.py))),
                None => Kinds::EVERY,
            },
            Schema::Seq { container, shape } => {
                let kind = Kinds::sequence(*container);
                if shape.prefix.is_empty() && shape.tail.as_deref().is_some_and(is_top) {
                    whole(kind)
                } else {
                    part(kind)
                }
            }
            Schema::Coll { container, element } => {
                let kind = Kinds::collection(*container);
                if is_top(element) {
                    whole(kind)
                } else {
                    part(kind)
                }
            }
            Schema::KeyedMap { fields, defaults } => {
                let holds_all = |clause: &MapClause| is_top(&clause.key) && is_top(&clause.value);
                if fields.is_empty() && defaults.iter().any(holds_all) {
                    whole(Kinds::DICT)
                } else {
                    part(Kinds::DICT)
                }
            }
            Schema::Instance(_) | Schema::AttrRecord { .. } | Schema::SelfRef(_) => part(classes),
            // No kind inside, and every kind outside.
            Schema::Nothing => part(Kinds::NONE),
        }
    }

    /// The kinds of a definition, read once. A contractive definition names itself only from
    /// inside a container, where its kinds are not asked.
    fn kinds_named(&self, at: usize, inside: bool, classes: Kinds) -> Kinds {
        let key = (at, inside, classes);
        if let Some(kinds) = self.kinds_named.borrow().get(&key) {
            return *kinds;
        }
        let Some(body) = self.definitions.get(at) else {
            return Kinds::EVERY;
        };
        let kinds = self.kinds_of(body, inside, classes);
        self.kinds_named.borrow_mut().insert(key, kinds);
        kinds
    }

    /// A value of one of the kinds left, the cheapest first.
    fn built(
        &self,
        reading: &Reading<'s>,
        apart: &[Bound<'py, PyAny>],
        depth: usize,
    ) -> Built<'py> {
        let goals = &reading.read.listed;
        for kind in Kinds::EACH {
            if !reading.kinds.meets(kind) {
                continue;
            }
            let value = match (kind.meets(Kinds::CONTAINERS), depth.checked_sub(1)) {
                (false, _) => self.scalar(goals, kind, apart)?,
                (true, None) => None,
                (true, Some(depth)) => match kind {
                    Kinds::LIST => self.sequence(goals, SeqKind::List, depth)?,
                    Kinds::TUPLE => self.sequence(goals, SeqKind::Tuple, depth)?,
                    Kinds::SET => self.collection(goals, CollKind::Set, depth)?,
                    Kinds::FROZEN => self.collection(goals, CollKind::FrozenSet, depth)?,
                    _ => self.record(goals, depth)?,
                }
                .filter(|value| {
                    let is_outside = |goal: &Goal<'s>| {
                        !matches!(goal.schema, Schema::Instance(_))
                            || self.oracle.is_member(goal.schema, value) == Some(false)
                    };
                    goals.iter().all(is_outside)
                }),
            };
            if value.is_some() {
                return Ok(value);
            }
        }
        Ok(None)
    }

    // -- Scalars ---------------------------------------------------------------------------

    /// The first candidate of `kind` equal to none of `apart` that the walk puts on the side
    /// each goal asks. A number is looked up in what the goals leave ([`Numbers`]) before it
    /// is made a value, and asked only of the goals that reading left.
    fn scalar(&self, goals: &[Goal<'s>], kind: Kinds, apart: &[Bound<'py, PyAny>]) -> Built<'py> {
        let py = self.py;
        let held = goals.iter().find_map(|goal| match goal.side {
            Side::Inside => self.constant(goal.schema),
            _ => None,
        });
        let tried: Vec<Bound<'py, PyAny>> = if let Some(constant) = held {
            vec![constant.clone()]
        } else {
            match kind {
                Kinds::NULL => vec![py.None().into_bound(py)],
                Kinds::BOOL => [false, true]
                    .map(|value| PyBool::new(py, value).to_owned().into_any())
                    .into(),
                Kinds::BYTES => (0..=apart.len().max(1))
                    .map(|length| PyBytes::new(py, &b"a".repeat(length)).into_any())
                    .collect(),
                Kinds::TEXT => return Ok(self.text(goals, apart)),
                Kinds::FLOAT => {
                    let numbers = Numbers::of(self, goals);
                    let left = self.floats(goals, apart).into_iter();
                    return Ok(left
                        .filter(|value| numbers.leave(*value))
                        .map(|value| PyFloat::new(py, value).into_any())
                        .find(|value| self.meets(&numbers.unread, apart, value)));
                }
                _ => {
                    let numbers = Numbers::of(self, goals);
                    let left = self.ints(goals, apart).into_iter();
                    let left = left.filter(|value| numbers.leave(*value));
                    for value in left {
                        let value = value.into_pyobject(py)?.into_any();
                        if self.meets(&numbers.unread, apart, &value) {
                            return Ok(Some(value));
                        }
                    }
                    return Ok(None);
                }
            }
        };
        Ok(tried
            .into_iter()
            .find(|value| self.meets(goals, apart, value)))
    }

    /// Whether a scalar is on the side each goal asks and equal to none of `apart`, a step
    /// paid for asking.
    fn meets(
        &self,
        goals: &[Goal<'s>],
        apart: &[Bound<'py, PyAny>],
        value: &Bound<'py, PyAny>,
    ) -> bool {
        self.pays(1)
            && !apart.iter().any(|held| is_one_key(held, value))
            && goals.iter().all(|goal| self.is_met(goal, value))
    }

    /// A string on the side each goal asks. Where a pattern it has to match lists its words
    /// it is one of them, and the shortest list is all there is to try; elsewhere the texts
    /// written for the goals one at a time are tried first ([`texts`](Self::texts)), then
    /// those grown to a length ([`grown`](Self::grown)), and the text read of them all at
    /// once ([`text_apart`](Self::text_apart)) where none is.
    fn text(&self, goals: &[Goal<'s>], apart: &[Bound<'py, PyAny>]) -> Option<Bound<'py, PyAny>> {
        let first = |texts: &[String]| {
            let mut each = texts
                .iter()
                .map(|text| PyString::new(self.py, text).into_any());
            each.find(|value| self.meets(goals, apart, value))
        };
        let listed = goals
            .iter()
            .flat_map(Goal::kept)
            .filter_map(|kept| match kept {
                Constraint::Regex(pattern) => every_text_of(pattern),
                _ => None,
            });
        if let Some(words) = listed.min_by_key(Vec::len) {
            return first(&words);
        }
        let texts = self.texts(goals, apart);
        first(&texts)
            .or_else(|| self.grown(goals, apart, &texts))
            .or_else(|| first(self.text_apart(goals, apart).as_slice()))
    }

    /// The first of `texts` that is on the side each goal asks once grown to a length the
    /// goals name, at either end: the shortest length first, and none a goal refuses.
    ///
    /// A length past the steps left ends the growing and spends none of them, so the search
    /// has them for another part. An empty text is not grown, since it grows into what `a`
    /// does.
    fn grown(
        &self,
        goals: &[Goal<'s>],
        apart: &[Bound<'py, PyAny>],
        texts: &[String],
    ) -> Option<Bound<'py, PyAny>> {
        for length in named_lengths(goals) {
            let steps = 1 + length / LETTERS_A_STEP;
            for text in texts {
                let Some(more) = length.checked_sub(text.chars().count()) else {
                    continue;
                };
                let (Some(first), Some(last)) = (text.chars().next(), text.chars().next_back())
                else {
                    continue;
                };
                let run = |letter: char| std::iter::repeat_n(letter, more).collect::<String>();
                for before in [false, true] {
                    if more == 0 || (before && first == last) {
                        continue;
                    }
                    if steps >= self.left.get() {
                        return None;
                    }
                    self.pays(steps);
                    let grown = if before {
                        run(first) + text
                    } else {
                        format!("{text}{}", run(last))
                    };
                    let value = PyString::new(self.py, &grown).into_any();
                    if self.meets(goals, apart, &value) {
                        return Some(value);
                    }
                }
            }
        }
        None
    }

    /// A shortest text every pattern and length of the goals leaves, read of the one
    /// language they come to ([`a_text_apart`]): a step for each constraint and constant
    /// read, and one for every unit of the tables it takes.
    fn text_apart(&self, goals: &[Goal<'s>], apart: &[Bound<'py, PyAny>]) -> Option<String> {
        let kept: Vec<&Constraint> = goals.iter().flat_map(Goal::kept).collect();
        let missed: Vec<&[Constraint]> = goals.iter().map(Goal::missed).collect();
        let excluded = self.excluded_texts(goals, apart);
        let excluded: Vec<&str> = excluded.iter().map(String::as_str).collect();
        let read = kept.len() + missed.iter().map(|each| each.len()).sum::<usize>();
        if !self.pays(read + excluded.len()) {
            return None;
        }
        let units = u64::try_from(self.left.get()).unwrap_or(u64::MAX);
        let (text, left) = a_text_apart(&kept, &missed, &excluded, units);
        self.left.set(usize::try_from(left).unwrap_or(usize::MAX));
        text
    }

    /// The texts among the constants the goals name and the values of `apart`.
    fn excluded_texts(&self, goals: &[Goal<'s>], apart: &[Bound<'py, PyAny>]) -> Vec<String> {
        let constants = goals.iter().filter_map(|goal| self.constant(goal.schema));
        constants
            .chain(apart)
            .filter_map(|constant| constant.extract::<String>().ok())
            .collect()
    }

    /// Whether a scalar is on the side `goal` asks, for the atoms its kind leaves open.
    fn is_met(&self, goal: &Goal<'s>, value: &Bound<'py, PyAny>) -> bool {
        match goal.schema {
            Schema::Literal(_) | Schema::Refine { .. } | Schema::Instance(_) => {
                self.oracle.is_member(goal.schema, value) == Some(goal.side == Side::Inside)
            }
            _ => true,
        }
    }

    fn constant(&self, schema: &Schema) -> Option<&Bound<'py, PyAny>> {
        match schema {
            Schema::Literal(at) => Some(self.literals.get(at.get())?.bind(self.py)),
            _ => None,
        }
    }

    /// The bounds and the constants the goals name, and the steps a value has to be a
    /// multiple of.
    fn marks<T>(
        &self,
        goals: &[Goal<'s>],
        read: impl Fn(&Bound<'py, PyAny>) -> Option<T>,
    ) -> (Vec<T>, Vec<T>) {
        let operand = |at: &OperandIx| read(self.literals.get(at.get())?.bind(self.py));
        let (mut marks, mut steps) = (Vec::new(), Vec::new());
        for goal in goals {
            marks.extend(self.constant(goal.schema).and_then(&read));
            for constraint in goal.kept().iter().chain(goal.missed()) {
                match constraint {
                    Constraint::Ge(at)
                    | Constraint::Gt(at)
                    | Constraint::Le(at)
                    | Constraint::Lt(at) => marks.extend(operand(at)),
                    Constraint::MultipleOf(at) if goal.side == Side::Inside => {
                        steps.extend(operand(at));
                    }
                    _ => {}
                }
            }
        }
        (marks, steps)
    }

    /// The integers at and beside each mark that are multiples of every step, each of `apart`
    /// a mark: each once, the nearest zero first.
    ///
    /// Of `n + 1` numbers one is none of `n` left out, the count [ABC+26, §5.5.2] draws its
    /// candidates by; here they are the numbers beside each one left out, so the first past
    /// a run of them is among them.
    fn ints(&self, goals: &[Goal<'s>], apart: &[Bound<'py, PyAny>]) -> Vec<i128> {
        let read = |operand: &Bound<'py, PyAny>| {
            if let Ok(whole) = operand.extract::<i128>() {
                return Some(whole);
            }
            let number = operand.extract::<f64>().ok()?.floor();
            #[expect(
                clippy::cast_possible_truncation,
                reason = "a float past the integers a candidate is written in saturates"
            )]
            number.is_finite().then_some(number as i128)
        };
        let (mut marks, steps) = self.marks(goals, read);
        marks.extend(apart.iter().filter_map(read));
        let step = steps
            .into_iter()
            .filter(|step| *step != 0)
            .try_fold(1, common_multiple)
            .unwrap_or(1);
        let mut ints = Vec::new();
        for mark in std::iter::once(0).chain(marks) {
            let below = mark - mark.rem_euclid(step);
            for steps in [0, 1, -1, 2] {
                ints.extend(below.checked_add(step.saturating_mul(steps)));
            }
        }
        ints.sort_unstable_by_key(|value| (value.unsigned_abs(), value.is_negative()));
        ints.dedup();
        ints
    }

    /// The floats at and beside each mark: half a step past it first, which with no step
    /// named is a key no integer equals, then multiples of the widest step, then the mark and
    /// the floats next to it, and the two infinities and not-a-number last.
    fn floats(&self, goals: &[Goal<'s>], apart: &[Bound<'py, PyAny>]) -> Vec<f64> {
        let read = |operand: &Bound<'py, PyAny>| operand.extract::<f64>().ok();
        let (mut marks, steps) = self.marks(goals, read);
        marks.extend(apart.iter().filter_map(read));
        let step = steps.into_iter().map(f64::abs).fold(0.0, f64::max);
        let step = if step > 0.0 { step } else { 1.0 };
        let mut floats = Vec::new();
        for mark in std::iter::once(0.0).chain(marks) {
            let below = (mark / step).floor() * step;
            floats.extend([below + step / 2.0, below, below + step, below - step]);
            floats.extend([mark, mark.next_up(), mark.next_down()]);
        }
        floats.extend([f64::INFINITY, f64::NEG_INFINITY, f64::NAN]);
        floats
    }

    /// The texts to try as they stand: one written for each pattern the value has to match
    /// ([`a_text_of`]), four short ones, and the longest constant it has to miss a letter
    /// longer at either end.
    fn texts(&self, goals: &[Goal<'s>], apart: &[Bound<'py, PyAny>]) -> Vec<String> {
        let kept = goals.iter().flat_map(Goal::kept);
        let mut texts: Vec<String> = kept
            .filter_map(|constraint| match constraint {
                Constraint::Regex(pattern) => a_text_of(pattern),
                _ => None,
            })
            .collect();
        texts.extend(["", "a", "0", "\n"].map(str::to_owned));
        if let Some(longest) = self
            .excluded_texts(goals, apart)
            .into_iter()
            .max_by_key(String::len)
        {
            texts.extend([format!("{longest}a"), format!("a{longest}")]);
        }
        texts
    }

    // -- Containers ------------------------------------------------------------------------

    /// A list or a tuple meeting the goals, the shortest first, built of its items' values
    /// [ABC+22, §6.2], with one outside each sequence it has to miss and can be the size of.
    fn sequence(&self, goals: &[Goal<'s>], kind: SeqKind, depth: usize) -> Built<'py> {
        let (least, most) = sizes(goals);
        let shapes = |side: Side| -> Vec<&'s SeqShape> {
            let of_kind = goals.iter().filter_map(|goal| match goal.schema {
                Schema::Seq { container, shape } if *container == kind && goal.side == side => {
                    Some(shape)
                }
                _ => None,
            });
            of_kind.collect()
        };
        let (held, missed) = (shapes(Side::Inside), shapes(Side::Outside));
        let least = held
            .iter()
            .fold(least, |least, shape| least.max(shape.prefix.len()));
        // The least size, the first one no missed shape has, and room for a part outside each.
        let mut sizes = vec![least, least.saturating_add(missed.len())];
        sizes.extend(missed.iter().map(|shape| shape.prefix.len() + 1));
        sizes.retain(|size| {
            (least..=most).contains(size) && held.iter().all(|shape| is_size_of(shape, *size))
        });
        sizes.sort_unstable();
        sizes.dedup();
        for size in sizes {
            if !self.pays(size.saturating_add(1)) {
                return Ok(None);
            }
            let items: Vec<Vec<Goal<'s>>> = (0..size)
                .map(|at| {
                    let items = held.iter().filter_map(|shape| item(shape, at));
                    items.map(|schema| self.inside(schema)).collect()
                })
                .collect();
            let missed: Vec<&SeqShape> = missed
                .iter()
                .copied()
                .filter(|shape| is_size_of(shape, size))
                .collect();
            let value = in_turn(
                items,
                missed.len(),
                |items, turn, at| {
                    let Some(goals) = items.get(at) else {
                        return Ok(Turn::Over);
                    };
                    if !self.pays(1) {
                        return Ok(Turn::Over);
                    }
                    let Some(schema) = missed.get(turn).and_then(|shape| item(shape, at)) else {
                        return Ok(Turn::Failed);
                    };
                    let mut goals = goals.clone();
                    goals.push(self.outside(schema));
                    if self.met(goals.clone(), depth)?.is_none() {
                        return Ok(Turn::Failed);
                    }
                    let mut items = items.clone();
                    if let Some(place) = items.get_mut(at) {
                        *place = goals;
                    }
                    Ok(Turn::Taken(items))
                },
                |items| {
                    let mut values = Vec::with_capacity(items.len());
                    for goals in items {
                        match self.met(goals.clone(), depth)? {
                            Some(value) => values.push(value),
                            None => return Ok(None),
                        }
                    }
                    Ok(Some(match kind {
                        SeqKind::List => PyList::new(self.py, values)?.into_any(),
                        SeqKind::Tuple => PyTuple::new(self.py, values)?.into_any(),
                    }))
                },
            )?;
            if value.is_some() {
                return Ok(value);
            }
        }
        Ok(None)
    }

    /// A set built of its elements' values [ABC+22, §6.2], one outside each set it has to
    /// miss, and others beside them up to the least it has to hold.
    ///
    /// A set a bound names is tried first. Sets order by inclusion, so of the sets holding
    /// `{1, 2}` the one outside those holding `b` is `{1, 2}` itself wherever one is, and it
    /// is the one of its subsets outside those of `b` as well.
    fn collection(&self, goals: &[Goal<'s>], kind: CollKind, depth: usize) -> Built<'py> {
        let (named, _) = self.marks(goals, |operand| {
            let holds = operand.is_exact_instance_of::<PySet>()
                || operand.is_exact_instance_of::<PyFrozenSet>();
            holds.then(|| operand.clone())
        });
        for named in named {
            let value = match kind {
                CollKind::Set => PySet::type_object(self.py),
                CollKind::FrozenSet => PyFrozenSet::type_object(self.py),
            }
            .call1((named,))?;
            let is_met = |goal: &Goal<'s>| {
                self.oracle.is_member(goal.schema, &value) == Some(goal.side == Side::Inside)
            };
            if self.pays(1) && goals.iter().all(is_met) {
                return Ok(Some(value));
            }
        }
        let (least, most) = sizes(goals);
        let elements = |side: Side| -> Vec<Goal<'s>> {
            let of_kind = goals.iter().filter_map(|goal| match goal.schema {
                Schema::Coll { container, element } if *container == kind && goal.side == side => {
                    Some(self.goal(element, side))
                }
                _ => None,
            });
            of_kind.collect()
        };
        let held = elements(Side::Inside);
        let wanted: Vec<Vec<Goal<'s>>> = elements(Side::Outside)
            .into_iter()
            .map(|missed| held.iter().copied().chain([missed]).collect())
            .collect();
        if !self.pays(wanted.len().saturating_add(1)) {
            return Ok(None);
        }
        let mut values: Vec<Bound<'py, PyAny>> = Vec::with_capacity(wanted.len());
        for goals in wanted {
            match self.met(goals, depth)? {
                Some(value) if value.hash().is_ok() => {
                    if !values.iter().any(|known| is_one_key(known, &value)) {
                        values.push(value);
                    }
                }
                _ => return Ok(None),
            }
        }
        while values.len() < least {
            match self.another(held.clone(), &values, depth)? {
                Some(value) if value.hash().is_ok() => values.push(value),
                _ => return Ok(None),
            }
        }
        let set = PyFrozenSet::new(self.py, values)?;
        if !(least..=most).contains(&set.len()) {
            return Ok(None);
        }
        Ok(Some(match kind {
            CollKind::Set => PySet::new(self.py, set)?.into_any(),
            CollKind::FrozenSet => set.into_any(),
        }))
    }

    /// A dict meeting the goals, built of its entries' values [ABC+22, §6.2], with a key left
    /// out or an entry refused for each record it has to miss.
    fn record(&self, goals: &[Goal<'s>], depth: usize) -> Built<'py> {
        let sizes = sizes(goals);
        let maps = |side: Side| -> Vec<Map<'s>> {
            let of_side = goals.iter().filter_map(|goal| match goal.schema {
                Schema::KeyedMap { fields, defaults } if goal.side == side => {
                    Some(Map { fields, defaults })
                }
                _ => None,
            });
            of_side.collect()
        };
        let (held, missed) = (maps(Side::Inside), maps(Side::Outside));
        let breaches: Vec<Breaches<'s, 'py>> = missed.iter().map(|_| Breaches::default()).collect();
        in_turn(
            Draft::default(),
            missed.len(),
            |draft, turn, at| {
                let (Some(map), Some(known)) = (missed.get(turn), breaches.get(turn)) else {
                    return Ok(Turn::Over);
                };
                match self.breach(known, map, &held, depth, at)? {
                    Some(breach) if self.pays(1) => self.breached(draft, breach, &held, map, depth),
                    _ => Ok(Turn::Over),
                }
            },
            |draft| self.filled(draft, &held, sizes, depth),
        )
    }

    /// The way at `at` for a dict of `held` to fall outside `map`, of the ones `known` holds
    /// once asked for: those read off the names, and past them those read off the clauses,
    /// whose keys are searched for and so are dearer.
    fn breach<'b>(
        &self,
        known: &'b Breaches<'s, 'py>,
        map: &Map<'s>,
        held: &[Map<'s>],
        depth: usize,
        at: usize,
    ) -> PyResult<Option<&'b Breach<'s, 'py>>> {
        let named = known.named.get_or_init(|| self.named_breaches(map, held));
        let Some(past) = at.checked_sub(named.len()) else {
            return Ok(named.get(at));
        };
        if known.by_clause.get().is_none() {
            let found = self.clause_breaches(map, held, depth)?;
            return Ok(known.by_clause.get_or_init(|| found).get(past));
        }
        Ok(known.by_clause.get().and_then(|found| found.get(past)))
    }

    /// A key `map` requires and `held` do not, left out; then an entry under each name
    /// either's fields have, and one under a name none has.
    fn named_breaches(&self, map: &Map<'s>, held: &[Map<'s>]) -> Vec<Breach<'s, 'py>> {
        let fields = || std::iter::once(map).chain(held).flat_map(|map| map.fields);
        if !self.pays(fields().count()) {
            return Vec::new();
        }
        let required = map.fields.iter().filter(|field| field.required);
        let mut breaches: Vec<Breach<'s, 'py>> = required
            .map(|field| &*field.name)
            .filter(|name| !held.iter().any(|map| map.requires(name)))
            .map(Breach::Without)
            .collect();
        let mut names: Vec<&'s str> = fields().map(|field| &*field.name).collect();
        names.sort_unstable();
        names.dedup();
        let other = (0..=names.len())
            .map(|at| format!("_{at}"))
            .find(|name| names.binary_search(&name.as_str()).is_err());
        for name in names.into_iter().chain(other.as_deref()) {
            let key = PyString::new(self.py, name).into_any();
            breaches.extend(self.entries(held, &key));
        }
        breaches
    }

    /// The goals of a key every map of `held` takes by a clause, one set for each way it is
    /// taken that some key has.
    fn keys_taken(&self, held: &[Map<'s>], depth: usize) -> PyResult<Vec<Vec<Goal<'s>>>> {
        // The ways for a key to be taken are the product of the maps' clauses, and few of
        // them hold a key.
        let mut taken: Vec<Vec<Goal<'s>>> = vec![Vec::new()];
        for map in held {
            let with = |goals: &Vec<Goal<'s>>| -> Vec<Vec<Goal<'s>>> {
                let clauses = || map.defaults.iter().map(|clause| self.inside(&clause.key));
                if clauses().any(|key| goals.contains(&key)) {
                    return vec![goals.clone()];
                }
                clauses()
                    .map(|key| goals.iter().copied().chain([key]).collect())
                    .collect()
            };
            let mut with_keys = Vec::new();
            for goals in taken.iter().flat_map(with) {
                if !self.pays(1) {
                    return Ok(Vec::new());
                }
                if self.met(goals.clone(), depth)?.is_some() {
                    with_keys.push(goals);
                }
            }
            taken = with_keys;
        }
        Ok(taken)
    }

    /// An entry under each key found of the keys a clause of every held map takes: one
    /// outside every clause of `map`, one outside each and one inside each.
    fn clause_breaches(
        &self,
        map: &Map<'s>,
        held: &[Map<'s>],
        depth: usize,
    ) -> PyResult<Vec<Breach<'s, 'py>>> {
        let taken = self.keys_taken(held, depth)?;
        let mut keys: Vec<Bound<'py, PyAny>> = Vec::new();
        let sides = |side: Side| map.defaults.iter().map(move |clause| (&clause.key, side));
        for held_by in &taken {
            let each = sides(Side::Outside).chain(sides(Side::Inside));
            let outside: Vec<_> = sides(Side::Outside).collect();
            for parts in std::iter::once(outside).chain(each.map(|part| vec![part])) {
                let parts = parts.into_iter().map(|(key, side)| self.goal(key, side));
                let goals = held_by.iter().copied().chain(parts).collect();
                if let Some(key) = self.met(goals, depth)?
                    && key.hash().is_ok()
                    && !keys.iter().any(|known| is_one_value(known, &key))
                {
                    keys.push(key);
                }
            }
        }
        Ok(keys
            .iter()
            .flat_map(|key| self.entries(held, key))
            .collect())
    }

    /// An entry under `key` for each place a map of `held` has for it.
    fn entries(&self, held: &[Map<'s>], key: &Bound<'py, PyAny>) -> Vec<Breach<'s, 'py>> {
        let places = held.iter().map(|map| self.schemas_at(map, key).len());
        (0..places.max().unwrap_or(1))
            .map(|place| Breach::Entry(key.clone(), place))
            .collect()
    }

    /// `draft` with `breach` taken too, so the dict falls outside `map`.
    fn breached(
        &self,
        draft: &Draft<'s, 'py>,
        breach: &Breach<'s, 'py>,
        held: &[Map<'s>],
        map: &Map<'s>,
        depth: usize,
    ) -> PyResult<Turn<Draft<'s, 'py>>> {
        let (key, place) = match breach {
            Breach::Without(name) => {
                let named = PyString::new(self.py, name).into_any();
                if draft
                    .entries
                    .iter()
                    .any(|(held, _)| is_one_key(held, &named))
                {
                    return Ok(Turn::Failed);
                }
                let mut without = draft.clone();
                without.absent.push(name);
                return Ok(Turn::Taken(without));
            }
            Breach::Entry(key, _) if draft.leaves_out(key) => return Ok(Turn::Failed),
            Breach::Entry(key, place) => (key, *place),
        };
        let known = draft
            .entries
            .iter()
            .position(|(held, _)| is_one_key(held, key));
        if known
            .and_then(|at| draft.entries.get(at))
            .is_some_and(|(held, _)| !is_one_value(held, key))
        {
            return Ok(Turn::Failed);
        }
        let mut goals = match known.and_then(|at| draft.entries.get(at)) {
            Some((_, goals)) => goals.clone(),
            None => match self.entry(held, key, place) {
                Some(goals) => goals,
                None => return Ok(Turn::Failed),
            },
        };
        let refused = self.schemas_at(map, key);
        goals.extend(refused.into_iter().map(|schema| self.outside(schema)));
        if self.met(goals.clone(), depth)?.is_none() {
            return Ok(Turn::Failed);
        }
        let mut with = draft.clone();
        match known.and_then(|at| with.entries.get_mut(at)) {
            Some((_, held)) => *held = goals,
            None => with.entries.push((key.clone(), goals)),
        }
        Ok(Turn::Taken(with))
    }

    /// The dict of `draft`, every key `held` requires filled in, and more where it has to
    /// hold more: the keys `held` names, then ones it does not, and past those another key of
    /// each way its clauses take one, as many as are missing [ABC+22, §6.3.4].
    fn filled(
        &self,
        draft: &Draft<'s, 'py>,
        held: &[Map<'s>],
        (least, most): (usize, usize),
        depth: usize,
    ) -> Built<'py> {
        let dict = PyDict::new(self.py);
        for (key, goals) in &draft.entries {
            match self.met(goals.clone(), depth)? {
                Some(value) => dict.set_item(key, value)?,
                None => return Ok(None),
            }
        }
        let fields = || held.iter().flat_map(|map| map.fields);
        let required = fields().filter(|field| field.required);
        let optional = fields().filter(|field| !field.required);
        for field in required.chain(optional) {
            if !field.required && dict.len() >= least {
                break;
            }
            let key = PyString::new(self.py, &field.name);
            if !self.pays(1) {
                return Ok(None);
            }
            if draft.leaves_out(key.as_any()) || dict.contains(&key)? {
                continue;
            }
            let value = match self.entry(held, key.as_any(), 0) {
                Some(goals) => self.met(goals, depth)?,
                None => None,
            };
            match value {
                Some(value) => dict.set_item(key, value)?,
                None if field.required => return Ok(None),
                None => {}
            }
        }
        for at in 0.. {
            if dict.len() >= least || !self.pays(1) {
                break;
            }
            let key = PyString::new(self.py, &format!("_{at}"));
            let Some(goals) = self.entry(held, key.as_any(), 0) else {
                break;
            };
            match self.met(goals, depth)? {
                Some(value) => dict.set_item(key, value)?,
                None => break,
            }
        }
        if dict.len() < least {
            for goals in self.keys_taken(held, depth)? {
                self.fill(&dict, draft, held, &goals, least, depth)?;
            }
        }
        Ok((least..=most)
            .contains(&dict.len())
            .then(|| dict.into_any()))
    }

    /// Give `dict` keys that meet `goals`, each under a value `held` admits there, until it
    /// holds `least` or no other key is found. A name a map declares is none of them: it is
    /// in `dict` already, or has no value there, or is one `draft` leaves out.
    fn fill(
        &self,
        dict: &Bound<'py, PyDict>,
        draft: &Draft<'s, 'py>,
        held: &[Map<'s>],
        goals: &[Goal<'s>],
        least: usize,
        depth: usize,
    ) -> PyResult<()> {
        let declared = held.iter().flat_map(|map| map.fields);
        let names = declared.map(|field| &*field.name);
        let names = names.chain(draft.absent.iter().copied());
        let mut tried: Vec<Bound<'py, PyAny>> = dict.keys().iter().collect();
        tried.extend(names.map(|name| PyString::new(self.py, name).into_any()));
        while dict.len() < least {
            let Some(key) = self.another(goals.to_vec(), &tried, depth)? else {
                break;
            };
            let value = match self.entry(held, &key, 0) {
                Some(goals) if key.hash().is_ok() => self.met(goals, depth)?,
                _ => None,
            };
            let Some(value) = value else { break };
            dict.set_item(&key, value)?;
            tried.push(key);
        }
        Ok(())
    }

    /// What `map` holds the value under `key` to, one schema a place it has for the key,
    /// and none where it has no place: a value outside every one is an entry it refuses.
    fn schemas_at(&self, map: &Map<'s>, key: &Bound<'py, PyAny>) -> Vec<&'s Schema> {
        if let Ok(name) = key.cast::<PyString>()
            && let Some(field) = map.field(&name.to_string_lossy())
        {
            return vec![&field.schema];
        }
        let clauses = map.defaults.iter().filter(|clause| {
            matches!(clause.key, Schema::Anything(_))
                || self.oracle.is_member(&clause.key, key) == Some(true)
        });
        clauses.map(|clause| &clause.value).collect()
    }

    /// The goals of the value under `key` in a dict of every map of `held`, each read by its
    /// place at `place` for the key or by its last, or `None` where one has no place.
    fn entry(
        &self,
        held: &[Map<'s>],
        key: &Bound<'py, PyAny>,
        place: usize,
    ) -> Option<Vec<Goal<'s>>> {
        let goals = held.iter().map(|map| {
            let schemas = self.schemas_at(map, key);
            let schema = schemas.get(place).or_else(|| schemas.last())?;
            Some(self.inside(schema))
        });
        goals.collect()
    }
}

/// A record or a mapping as the search reads it.
#[derive(Clone, Copy)]
struct Map<'s> {
    fields: &'s [Field],
    defaults: &'s [MapClause],
}

impl<'s> Map<'s> {
    /// The field `name` names. The fields stand in the order of their names.
    fn field(&self, name: &str) -> Option<&'s Field> {
        let at = self
            .fields
            .binary_search_by(|field| (*field.name).cmp(name))
            .ok()?;
        self.fields.get(at)
    }

    fn requires(&self, name: &str) -> bool {
        self.field(name).is_some_and(|field| field.required)
    }
}

/// One way for a dict to fall outside a record.
enum Breach<'s, 'py> {
    /// It leaves out a key the record requires.
    Without(&'s str),
    /// It holds this key under a value the record refuses there, any value where the record
    /// has no place for the key. Where several clauses of a held map take the key, the
    /// value is read by the one at this place.
    Entry(Bound<'py, PyAny>, usize),
}

/// The ways for a dict to fall outside one record, each list read once it is asked for.
#[derive(Default)]
struct Breaches<'s, 'py> {
    named: OnceCell<Vec<Breach<'s, 'py>>>,
    by_clause: OnceCell<Vec<Breach<'s, 'py>>>,
}

/// A dict part built: the entries chosen, each with the goals its value has to meet, and the
/// keys left out.
#[derive(Clone, Default)]
struct Draft<'s, 'py> {
    entries: Vec<(Bound<'py, PyAny>, Vec<Goal<'s>>)>,
    absent: Vec<&'s str>,
}

impl Draft<'_, '_> {
    fn leaves_out(&self, key: &Bound<'_, PyAny>) -> bool {
        let name = key.cast::<PyString>();
        name.is_ok_and(|name| self.absent.contains(&&*name.to_string_lossy()))
    }
}

/// What one way of taking a turn comes to.
enum Turn<D> {
    /// The draft with the turn taken.
    Taken(D),
    /// This way fails, and the next is tried.
    Failed,
    /// No way is left.
    Over,
}

/// The value `close` makes of a draft once each of `turns` turns is taken, trying the ways
/// of a turn in order and giving one back where the turns after it fail. The drafts are kept
/// in a list rather than on the native stack, since the turns are as many as the schema's
/// parts.
///
/// A turn no way of which fits the draft is put first and the rest taken again, once for
/// each turn: one that can never be taken then fails at once, rather than after every way of
/// the turns before it.
fn in_turn<'py, D: Clone>(
    first: D,
    turns: usize,
    mut take: impl FnMut(&D, usize, usize) -> PyResult<Turn<D>>,
    mut close: impl FnMut(&D) -> Built<'py>,
) -> Built<'py> {
    let mut order: Vec<usize> = (0..turns).collect();
    let mut is_moved = vec![false; turns];
    let mut drafts = vec![(first.clone(), 0, false)];
    loop {
        let level = drafts.len().saturating_sub(1);
        let Some((draft, way, is_taken)) = drafts.last_mut() else {
            return Ok(None);
        };
        let Some(turn) = order.get(level).copied() else {
            let value = close(draft)?;
            if value.is_some() {
                return Ok(value);
            }
            drafts.pop();
            continue;
        };
        let at = *way;
        *way += 1;
        match take(draft, turn, at)? {
            Turn::Taken(next) => {
                *is_taken = true;
                drafts.push((next, 0, false));
            }
            Turn::Failed => {}
            // A turn is moved once at most, which is what ends the search: read off
            // the flag it sets by a match rather than through a negation, so no
            // single edit to the code makes a turn move again and the search start
            // over without end, which the mutation sweep would spend its whole
            // budget on and judge nothing.
            Turn::Over if !*is_taken && level > 0 => {
                match is_moved
                    .get_mut(turn)
                    .map(|moved| std::mem::replace(moved, true))
                {
                    Some(false) => {
                        order.remove(level);
                        order.insert(0, turn);
                        drafts.clear();
                        drafts.push((first.clone(), 0, false));
                    }
                    Some(true) | None => {
                        drafts.pop();
                    }
                }
            }
            Turn::Over => {
                drafts.pop();
            }
        }
    }
}

/// Whether a dict can hold every key `pins` names under one of its constants, each being
/// held to `pinned`.
fn admits(pinned: &[Pin<'_>], pins: &[Pin<'_>]) -> bool {
    pins.iter().all(|(key, constants)| {
        let left = pinned.iter().find(|(held, _)| held == key);
        left.is_none_or(|(_, left)| constants.iter().any(|at| left.binary_search(at).is_ok()))
    })
}

/// Hold `key` to `constants` beside what `pinned` holds it to, since the value under one key
/// meets every record's schema for it [ABC+22, §6.3].
fn pin<'a>(pinned: &mut Vec<Pin<'a>>, key: &'a str, constants: &Rc<[usize]>) {
    match pinned.iter_mut().find(|(held, _)| *held == key) {
        Some((_, left)) => {
            let both = left.iter().filter(|at| constants.binary_search(at).is_ok());
            *left = both.copied().collect();
        }
        None => pinned.push((key, Rc::clone(constants))),
    }
}

/// The keys every way pins, each with the constants the ways pin it to between them.
fn pinned_by_each<'a>(ways: &[Way<'a>]) -> Vec<Pin<'a>> {
    let Some((first, others)) = ways.split_first() else {
        return Vec::new();
    };
    let of_each = |(key, constants): &Pin<'a>| {
        let mut between = constants.to_vec();
        for way in others {
            let at = way.pins.binary_search_by(|(held, _)| held.cmp(key)).ok()?;
            between.extend_from_slice(&way.pins.get(at)?.1);
        }
        between.sort_unstable();
        between.dedup();
        Some((*key, between.into()))
    };
    first.pins.iter().filter_map(of_each).collect()
}

/// The least and the most parts a container meeting the goals holds.
fn sizes(goals: &[Goal<'_>]) -> (usize, usize) {
    let (mut least, mut most) = (0, usize::MAX);
    for goal in goals {
        for constraint in goal.kept() {
            match constraint {
                Constraint::MinLen(length) => least = least.max(*length),
                Constraint::MaxLen(length) => most = most.min(*length),
                _ => {}
            }
        }
        match goal.broken() {
            Some(Constraint::MinLen(length)) => most = most.min(length.saturating_sub(1)),
            Some(Constraint::MaxLen(length)) => least = least.max(length.saturating_add(1)),
            _ => {}
        }
    }
    (least, most)
}

/// The lengths a text meeting the goals may turn on, each once and the shortest first: the
/// bounds it has to keep, and the first length past each it may break, less the ones
/// a goal it has to meet refuses.
fn named_lengths(goals: &[Goal<'_>]) -> Vec<usize> {
    let (least, most) = sizes(goals);
    let kept = goals.iter().flat_map(Goal::kept);
    let kept = kept.filter_map(|constraint| match constraint {
        Constraint::MinLen(length) | Constraint::MaxLen(length) => Some(*length),
        _ => None,
    });
    let missed = goals.iter().flat_map(Goal::missed);
    let missed = missed.filter_map(|constraint| match constraint {
        Constraint::MinLen(length) => length.checked_sub(1),
        Constraint::MaxLen(length) => length.checked_add(1),
        _ => None,
    });
    let mut lengths: Vec<usize> = kept
        .chain(missed)
        .filter(|length| (least..=most).contains(length))
        .collect();
    lengths.sort_unstable();
    lengths.dedup();
    lengths
}

/// The schema of the item at `at`.
fn item(shape: &SeqShape, at: usize) -> Option<&Schema> {
    shape.prefix.get(at).or(shape.tail.as_deref())
}

/// Whether a sequence of `size` items can have this shape.
fn is_size_of(shape: &SeqShape, size: usize) -> bool {
    match size.cmp(&shape.prefix.len()) {
        std::cmp::Ordering::Less => false,
        std::cmp::Ordering::Equal => true,
        std::cmp::Ordering::Greater => shape.tail.is_some(),
    }
}

/// Whether two keys are one key of a dict.
fn is_one_key(left: &Bound<'_, PyAny>, right: &Bound<'_, PyAny>) -> bool {
    left.eq(right).unwrap_or(false)
}

/// Whether two keys are one key of one type, which every clause reads alike: `1` and `1.0`
/// are one key of a dict, and a clause over `int` takes the first alone.
fn is_one_value(left: &Bound<'_, PyAny>, right: &Bound<'_, PyAny>) -> bool {
    left.get_type().is(right.get_type()) && is_one_key(left, right)
}

/// The least number both divide, or `None` past the integers a candidate is written in.
fn common_multiple(left: i128, right: i128) -> Option<i128> {
    let (mut divisor, mut rest) = (left, right);
    while rest != 0 {
        (divisor, rest) = (rest, divisor.checked_rem(rest)?);
    }
    left.checked_div(divisor)?.checked_mul(right)?.checked_abs()
}

// Needs a live interpreter; compiled and run only under the `interpreter-tests`
// feature, which links an embedded Python.
#[cfg(all(test, feature = "interpreter-tests"))]
mod tests;
