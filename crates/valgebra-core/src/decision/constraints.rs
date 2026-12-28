//! The algebra of a refinement's bounds: which pairs cannot hold together, and
//! which one entails another.
//!
//! A refinement is a base set narrowed by predicates, and these are the
//! questions a decision asks about the predicates -- reading the base only for
//! the kind of number it holds, and without an SMT solver. A bound is compared
//! through the oracle, because the values it orders are Python objects the core
//! cannot see, and a user predicate is opaque to all of it.
//!
//! Two of the answers are worth naming apart. **Unsatisfiable** is a proof about
//! the constraints: a lower bound above an upper one admits nothing, whatever
//! the base. **Entailed** is a proof about a pair: a tighter bound is inside a
//! looser one, which is what makes a refinement a subtype of a weaker
//! refinement of the same base.

use std::rc::Rc;

use crate::descr::lower::{Operand, WholeBound, a_pattern_keeps_to, float_multiples, whole_bound};
use crate::descr::regular::{Alphabet, Matcher, RegularSet, WordList};
use crate::ir::{Constraint, OperandIx, Schema};
use crate::kind::Kind;
use crate::verdict::{Relation, Verdict};

use super::LeafRelations;

/// Whether the values a bound cuts are countable between two points.
///
/// The whole numbers are counted here, so a pair of bounds with no integer
/// between them admits nothing; the floats are not, and the set of floats is
/// what decides a pair of float bounds.
/// Named rather than spelled as a boolean, because the reading that separates
/// them is the one this module exists for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Density {
    /// The base is the whole numbers, so the bounds count their values.
    Discrete,
    /// The base admits more than the integers, so this rule counts nothing.
    Dense,
}

/// Which end of an interval a comparison bound sets.
///
/// A two-member domain the reading turns on, named rather than spelled as a
/// boolean: a call site passing `true` says nothing about which end that is,
/// and the two ends are what the whole of this module distinguishes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum End {
    /// `Ge` and `Gt`: the bound below the values.
    Lower,
    /// `Le` and `Lt`: the bound above them.
    Upper,
}

/// One end of an order bound: the constant, and whether the end is strict.
type Bound = Option<(OperandIx, bool)>;

/// The shortest length a conjunction of bounds admits, which is the largest
/// `MinLen` among them and zero where none is written.
pub(super) fn shortest<'a>(constraints: impl Iterator<Item = &'a Constraint>) -> usize {
    constraints
        .filter_map(|c| match c {
            Constraint::MinLen(n) => Some(*n),
            _ => None,
        })
        .max()
        .unwrap_or(0)
}

/// The longest length a conjunction of bounds admits, which is the smallest
/// `MaxLen` among them, or `None` where none is written.
pub(super) fn longest<'a>(constraints: impl Iterator<Item = &'a Constraint>) -> Option<usize> {
    constraints
        .filter_map(|c| match c {
            Constraint::MaxLen(n) => Some(*n),
            _ => None,
        })
        .min()
}

/// The tightest lower and upper bound a conjunction names, and whether every
/// comparison it took was answered.
///
/// One fold, read by two questions. Emptiness ignores the flag: where the
/// oracle cannot order two bounds on one side, keeping either is sound, because
/// an interval it proves empty under the looser one is empty under the tighter.
/// Inhabitance cannot -- naming a value under the looser bound would name one
/// the tighter excludes -- so it reads the flag and declines.
pub(super) fn tightest_bounds<'a>(
    constraints: impl Iterator<Item = &'a Constraint>,
    oracle: &dyn LeafRelations,
) -> (Bound, Bound, bool) {
    let mut lower: Bound = None;
    let mut upper: Bound = None;
    let mut ordered = true;
    for constraint in constraints {
        let (bound, end) = match constraint {
            Constraint::Ge(i) => ((*i, false), End::Lower),
            Constraint::Gt(i) => ((*i, true), End::Lower),
            Constraint::Le(i) => ((*i, false), End::Upper),
            Constraint::Lt(i) => ((*i, true), End::Upper),
            _ => continue,
        };
        let slot = match end {
            End::Lower => &mut lower,
            End::Upper => &mut upper,
        };
        ordered &= slot.is_none() || oracle.compare(bound.0, slot.unwrap_or(bound).0).is_some();
        *slot = Some(tighter_bound(*slot, bound, oracle, end));
    }
    (lower, upper, ordered)
}

/// Whether a refinement's bound and length constraints cannot hold together: a
/// required minimum length above the allowed maximum, or a numeric lower bound
/// above the upper bound (or equal with a strict end).
///
/// Sound: it reports unsatisfiable only when the ordering the oracle returns
/// forces it, and stays conservative when the oracle cannot compare two bounds.
pub(super) fn bounds_unsatisfiable<'a>(
    constraints: impl Iterator<Item = &'a Constraint> + Clone,
    oracle: &dyn LeafRelations,
    density: Density,
) -> bool {
    use core::cmp::Ordering;
    let min_len = constraints
        .clone()
        .filter_map(|c| match c {
            Constraint::MinLen(n) => Some(*n),
            _ => None,
        })
        .max();
    let max_len = constraints
        .clone()
        .filter_map(|c| match c {
            Constraint::MaxLen(n) => Some(*n),
            _ => None,
        })
        .min();
    if let (Some(lo), Some(hi)) = (min_len, max_len)
        && lo > hi
    {
        return true;
    }
    let (lower, upper, _) = tightest_bounds(constraints, oracle);
    if let (Some((lo, lo_strict)), Some((hi, hi_strict))) = (lower, upper) {
        match oracle.compare(lo, hi) {
            Some(Ordering::Greater) => return true,
            Some(Ordering::Equal) => return lo_strict || hi_strict,
            _ => {}
        }
        // An integer-discrete base bounds the integers in the interval, so the
        // refinement is empty when no integer lies between the bounds even though
        // the endpoints themselves are ordered `lo < hi` — `Annotated[int, Gt(0),
        // Lt(1)]` admits no value. The oracle answers only for a real numeric
        // pair and stays `None` otherwise, so floats and incomparable bounds keep
        // the interval conservatively non-empty.
        if density == Density::Discrete
            && oracle.no_int_between(lo, lo_strict, hi, hi_strict) == Some(true)
        {
            return true;
        }
    }
    false
}

/// The values of a refinement of `int` whose constraints are integer steps and order
/// bounds: the multiples `k * step` for `k` from `first` to `last`, an end that no bound
/// closes being `None`.
///
/// Read only where every constraint is one of those and its operand one the integers are
/// read by, because then the set the refined base type denotes [JV20, §3.2] is exactly this.
/// `%` divides an `int` by an `int` without rounding, so two steps are their least common
/// multiple [Alu21, §5.6, p. 95], and Python compares an `int` with a `float`, a `Fraction`
/// or a `Decimal` exactly, so a bound at one is a bound at the integer beside it
/// ([`whole_bound`]). Any other constraint -- a fractional step, a predicate -- narrows the
/// set by what this cannot read, and the reading declines.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Multiples {
    step: i128,
    first: Option<i128>,
    last: Option<i128>,
}

impl Multiples {
    /// The integers `constraints` admit, or `None` where one of them is not read here.
    pub(super) fn of(constraints: &[Constraint], oracle: &dyn LeafRelations) -> Option<Multiples> {
        let mut step = 1;
        let mut lowest: Option<i128> = None;
        let mut highest: Option<i128> = None;
        for constraint in constraints {
            let (Constraint::Ge(index)
            | Constraint::Gt(index)
            | Constraint::Le(index)
            | Constraint::Lt(index)) = constraint
            else {
                let Constraint::MultipleOf(index) = constraint else {
                    return None;
                };
                let next = step_of_integers(*index, oracle)?;
                step = (step / gcd(step, next)).checked_mul(next)?;
                continue;
            };
            match whole_bound(constraint, &oracle.operand(*index)?)? {
                WholeBound::From(least) => {
                    let least = least.to_i128()?;
                    lowest = Some(lowest.map_or(least, |low| low.max(least)));
                }
                WholeBound::To(most) => {
                    let most = most.to_i128()?;
                    highest = Some(highest.map_or(most, |high| high.min(most)));
                }
                WholeBound::Every => {}
                // No integer meets this one, whatever the others admit.
                WholeBound::None => (lowest, highest) = (Some(1), Some(0)),
            }
        }
        Some(Multiples {
            step,
            first: lowest.map(|low| low.div_euclid(step) + i128::from(low.rem_euclid(step) > 0)),
            last: highest.map(|high| high.div_euclid(step)),
        })
    }

    /// Whether no multiple of the step lies between the bounds.
    pub(super) fn is_empty(self) -> bool {
        matches!((self.first, self.last), (Some(first), Some(last)) if first > last)
    }

    /// Whether every one of these is one of `wide`, and `None` where an end is past the
    /// arithmetic. The least and the greatest answer for the bounds, and the step for the
    /// step.
    fn keep_to(self, wide: Multiples) -> Option<bool> {
        if self.is_empty() {
            return Some(true);
        }
        let ([least, most], [from, to]) = (self.ends()?, wide.ends()?);
        let is_past = |from: i128| least.is_some_and(|least| least >= from);
        let is_short = |to: i128| most.is_some_and(|most| most <= to);
        Some(from.is_none_or(is_past) && to.is_none_or(is_short) && !self.one_outside(wide.step))
    }

    /// The least and the greatest of these, each `None` where no bound closes that end, and
    /// `None` for the two where one is past an `i128`.
    fn ends(self) -> Option<[Option<i128>; 2]> {
        let at = |k: Option<i128>| match k {
            Some(k) => k.checked_mul(self.step).map(Some),
            None => Some(None),
        };
        Some([at(self.first)?, at(self.last)?])
    }

    /// Whether one of these multiples, of which there is one, is no multiple of `other`,
    /// a positive step.
    ///
    /// `other` divides `k * step` exactly where `other / gcd(step, other)`
    /// divides `k` [Alu21, Cor. 1.11]. Of two consecutive `k`, a divisor past one
    /// divides at most one, so a range of two `k` or more holds a multiple outside,
    /// and a range of one is asked at its one `k`.
    fn one_outside(self, other: i128) -> bool {
        let period = other / gcd(self.step, other);
        period > 1
            && match (self.first, self.last) {
                (Some(first), Some(last)) => first < last || first.rem_euclid(period) != 0,
                _ => true,
            }
    }
}

/// A step the pool carries as an integer, a `bool` read as the integer it is, as the
/// positive one of the same multiples.
fn step_of_integers(index: OperandIx, oracle: &dyn LeafRelations) -> Option<i128> {
    let step = match oracle.operand(index)? {
        Operand::Integer(step) => i128::from(step).abs(),
        Operand::Boolean(step) => i128::from(step),
        _ => return None,
    };
    (step > 0).then_some(step)
}

/// The greatest common divisor of two positive integers, by Euclid.
fn gcd(a: i128, b: i128) -> i128 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// Whether this constraint is a step, which has the numbers of a refinement read together
/// ([`numbers_keep_to`]).
///
/// **This choice is cost.** The sets hold a bound whole and answer bounds alone. The rules
/// refuting one range below a branch of a union ask it beside every branch it meets, a meet
/// built for each, and 20 ranges below 20 wider ones take three times as long. A step the
/// sets hold to 4096 and no further, and past it only the numbers answer.
pub(super) fn is_a_step(constraint: &Constraint) -> bool {
    matches!(constraint, Constraint::MultipleOf(_))
}

/// Whether every number `base` holds under `narrow` meets `wide`, for a base of `int`, of
/// `float` or of both: `Holds` where each does, and `Fails` where one does not, a value of
/// the refinement outside every one `wide` narrows. Nothing is found where a constraint of
/// `narrow` is not read, a predicate or a step `%` reads its own way, and nothing is proved
/// where one of `wide` is not.
///
/// `narrow` is read as the numbers it admits [JV20, §3.2], by their ends and their step, so a constraint
/// of `wide` is asked of the least and the most of them, which are numbers of the set, and
/// not of the bounds written: `Annotated[int, Ge(-1), MultipleOf(5000)]` is below `Ge(0)`.
pub(super) fn numbers_keep_to(
    base: &Schema,
    narrow: &[Constraint],
    wide: &[Constraint],
    oracle: &dyn LeafRelations,
) -> Relation {
    let each = |keep_to: &dyn Fn(&[Constraint]) -> Option<bool>| {
        let read = |one| keep_to(one).map_or(Relation::Unknown, Relation::decided);
        Relation::all(wide.chunks(1).map(read))
    };
    match base {
        Schema::Int => Multiples::of(narrow, oracle).map_or(Relation::Unknown, |narrow| {
            each(&|one| narrow.keep_to(Multiples::of(one, oracle)?))
        }),
        Schema::Float => float_multiples(narrow, oracle).map_or(Relation::Unknown, |narrow| {
            each(&|one| Some(narrow.keep_to(float_multiples(one, oracle)?)))
        }),
        Schema::Union(members) => {
            let read = |member| numbers_keep_to(member, narrow, wide, oracle);
            Relation::all(members.iter().map(read))
        }
        _ => Relation::Unknown,
    }
}

/// Whether a single supertype refinement constraint is *entailed* by the
/// subtype's constraint set: every value satisfying all of `narrow` also
/// satisfies `wide`, the entailment Sub-Base reduces a refined subtyping to
/// [JV20, Fig. 3.4]. Order and length bounds entail by value (a tighter lower
/// bound entails a looser one, dually for upper and length), decided through
/// the ordering `oracle`; a divisor entails a divisor it divides, decided
/// through the same oracle; the remaining kinds (`Predicate`, `Regex`) have no
/// sound value entailment and require the constraint to appear verbatim,
/// handled by the caller's syntactic-containment check. A bound the oracle
/// cannot compare is not entailed (conservative).
pub(super) fn constraint_entailed(
    wide: &Constraint,
    narrow_base: &Schema,
    narrow: &[Constraint],
    oracle: &dyn LeafRelations,
) -> bool {
    use core::cmp::Ordering;
    let ge = |o: Option<Ordering>| matches!(o, Some(Ordering::Greater | Ordering::Equal));
    let gt = |o: Option<Ordering>| matches!(o, Some(Ordering::Greater));
    let le = |o: Option<Ordering>| matches!(o, Some(Ordering::Less | Ordering::Equal));
    let lt = |o: Option<Ordering>| matches!(o, Some(Ordering::Less));
    match wide {
        // x >= w holds if the subtype forces a lower bound at value >= w.
        Constraint::Ge(w) => narrow.iter().any(|c| match c {
            Constraint::Ge(n) | Constraint::Gt(n) => ge(oracle.compare(*n, *w)),
            _ => false,
        }),
        // x > w holds from Gt(n>=w), or Ge(n>w).
        Constraint::Gt(w) => narrow.iter().any(|c| match c {
            Constraint::Gt(n) => ge(oracle.compare(*n, *w)),
            Constraint::Ge(n) => gt(oracle.compare(*n, *w)),
            _ => false,
        }),
        // x <= w holds if the subtype forces an upper bound at value <= w.
        Constraint::Le(w) => narrow.iter().any(|c| match c {
            Constraint::Le(n) | Constraint::Lt(n) => le(oracle.compare(*n, *w)),
            _ => false,
        }),
        // x < w holds from Lt(n<=w), or Le(n<w).
        Constraint::Lt(w) => narrow.iter().any(|c| match c {
            Constraint::Lt(n) => le(oracle.compare(*n, *w)),
            Constraint::Le(n) => lt(oracle.compare(*n, *w)),
            _ => false,
        }),
        // Length bounds compare by their raw counts, as the array rule compares
        // its item counts [BBC+26, (array)].
        // A pattern on a `str` entails a bound its words keep to (`a_pattern_keeps_to`).
        Constraint::MinLen(w) => {
            narrow
                .iter()
                .any(|c| matches!(c, Constraint::MinLen(n) if n >= w))
                || (matches!(narrow_base, Schema::Str) && a_pattern_keeps_to(narrow, wide))
        }
        Constraint::MaxLen(w) => {
            narrow
                .iter()
                .any(|c| matches!(c, Constraint::MaxLen(n) if n <= w))
                || (matches!(narrow_base, Schema::Str) && a_pattern_keeps_to(narrow, wide))
        }
        // Every multiple of `n` is a multiple of `w` when `w` divides `n`
        // [HSHP20, Fig. 10], wherever `%` reads the value and both steps as one
        // kind of number. The question goes to the oracle because a step is a
        // value a caller wrote, and `%` is what the walk asks of a value.
        Constraint::MultipleOf(w) => narrow.iter().any(|c| match c {
            Constraint::MultipleOf(n) => {
                steps_read_alike(narrow_base, *w, *n, oracle)
                    && oracle.divides(*w, *n) == Some(true)
            }
            _ => false,
        }),
        // No sound value entailment without an exact match (handled by the caller).
        Constraint::Predicate(_) | Constraint::Regex(_) => false,
    }
}

/// The numbers a base holds, as `%` reads them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Numbers {
    /// `int` and `bool`, which `%` divides exactly by an integer.
    Integers,
    /// `float`, which `%` divides exactly by a float and by an integer that is
    /// one.
    Floats,
    /// Both, where a pair of steps has to be read alike under each.
    Both,
}

impl Numbers {
    /// The numbers `base` holds, or `None` for a base holding anything else.
    fn of(base: &Schema, oracle: &dyn LeafRelations) -> Option<Numbers> {
        if let Schema::Union(members) = base {
            return members
                .iter()
                .map(|member| Numbers::of(member, oracle))
                .reduce(|left, right| Some(left?.join(right?)))?;
        }
        match base.type_tag_with(oracle)? {
            Kind::Int | Kind::Bool => Some(Numbers::Integers),
            Kind::Float => Some(Numbers::Floats),
            _ => None,
        }
    }

    fn join(self, other: Numbers) -> Numbers {
        if self == other { self } else { Numbers::Both }
    }
}

/// A step, as `%` reads it against a value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Step {
    /// An `int` or a `bool` a float holds exactly: at most `2**53` from zero.
    Integer,
    /// An `int` past `2**53`, which `%` reads as the float nearest it against a
    /// float value.
    WideInteger,
    /// A `float`, which `%` meets every number as.
    Float,
}

impl Step {
    fn of(step: OperandIx, oracle: &dyn LeafRelations) -> Option<Step> {
        Some(match oracle.operand_kind(step)? {
            Kind::Float => Step::Float,
            Kind::Int | Kind::Bool => match oracle.operand(step) {
                Some(Operand::Boolean(_)) => Step::Integer,
                Some(Operand::Integer(value)) if value.unsigned_abs() <= 1 << 53 => Step::Integer,
                _ => Step::WideInteger,
            },
            _ => return None,
        })
    }
}

/// Whether `%` reads every value of `base` against the two steps alike, so a
/// step dividing the other carries to the values.
///
/// Dividing is a fact about numbers, and `%` asks it of a value in the kind of
/// number the two operands meet in. Where the value and both steps meet in one
/// kind, a multiple of `multiple` is a multiple of `step`. Where they do not,
/// the steps' answer is about something else:
///
/// - `2**53 + 1` is a multiple of `2.0`, because `%` reads it as the float
///   `2**53`, and not of `2`, which `2.0` divides;
/// - `2.0**53` is a multiple of `2**53 + 1`, which `%` reads as the same float,
///   and not of `3`, which divides the step;
/// - a `Decimal` raises once a quotient outgrows its precision, and the smaller
///   step's quotient does first.
///
/// So the kinds are read first: two float steps over any of the numbers, two
/// integer steps over the integers, two a float holds exactly over the floats
/// too, and one of each over the floats alone. A base holding any other value
/// declines.
fn steps_read_alike(
    base: &Schema,
    step: OperandIx,
    multiple: OperandIx,
    oracle: &dyn LeafRelations,
) -> bool {
    let (Some(numbers), Some(step), Some(multiple)) = (
        Numbers::of(base, oracle),
        Step::of(step, oracle),
        Step::of(multiple, oracle),
    ) else {
        return false;
    };
    match (step, multiple) {
        (Step::Float, Step::Float) | (Step::Integer, Step::Integer) => true,
        (Step::Float | Step::Integer, Step::Float | Step::Integer) => numbers == Numbers::Floats,
        (Step::Float, Step::WideInteger) | (Step::WideInteger, Step::Float) => false,
        (Step::Integer | Step::WideInteger, Step::Integer | Step::WideInteger) => {
            numbers == Numbers::Integers
        }
    }
}

/// Keep the tighter of two one-sided bounds: the greater value for a lower bound,
/// the lesser for an upper bound; on equal values the strict end wins, and on an
/// incomparable pair the current bound is kept (conservative).
pub(super) fn tighter_bound(
    current: Option<(OperandIx, bool)>,
    candidate: (OperandIx, bool),
    oracle: &dyn LeafRelations,
    end: End,
) -> (OperandIx, bool) {
    use core::cmp::Ordering;
    let Some(current) = current else {
        return candidate;
    };
    match oracle.compare(candidate.0, current.0) {
        Some(Ordering::Equal) => (current.0, current.1 || candidate.1),
        Some(Ordering::Greater) => {
            if end == End::Lower {
                candidate
            } else {
                current
            }
        }
        Some(Ordering::Less) => {
            if end == End::Lower {
                current
            } else {
                candidate
            }
        }
        None => current,
    }
}

/// The words of a `str` narrowed by patterns and lengths alone: the words its patterns
/// match, and the least and the most length its bounds admit.
struct Words {
    matched: RegularSet,
    least: usize,
    most: Option<usize>,
}

impl Words {
    /// The words `base` holds under `constraints`, or `None` where it is no `str`, where no
    /// pattern or another constraint narrows it, or where its patterns build no table.
    ///
    /// The shape is asked in the caller: the rules ask this of every refinement they leave
    /// open, and few hold a pattern.
    #[inline]
    fn of(base: &Schema, constraints: &[Constraint]) -> Option<Words> {
        if a_pattern_narrows(base, constraints) {
            Words::matched_by(constraints)
        } else {
            None
        }
    }

    /// [`of`](Self::of) a `str` a pattern narrows.
    #[inline(never)]
    fn matched_by(constraints: &[Constraint]) -> Option<Words> {
        let mut matched: Option<RegularSet> = None;
        for constraint in constraints {
            match constraint {
                Constraint::Regex(pattern) => {
                    let theirs = RegularSet::pattern(pattern, Alphabet::Text)?;
                    matched = Some(match matched {
                        Some(ours) => ours.intersect(&theirs)?,
                        None => theirs,
                    });
                }
                Constraint::MinLen(_) | Constraint::MaxLen(_) => {}
                _ => return None,
            }
        }
        matched.map(|matched| Words {
            matched,
            least: shortest(constraints.iter()),
            most: longest(constraints.iter()),
        })
    }

    /// The words `base` holds under length bounds alone, asked where a pattern of `wide`
    /// may leave one out: every `str`, and the lengths.
    #[inline(never)]
    fn of_lengths_alone(
        base: &Schema,
        narrow: &[Constraint],
        wide: &[Constraint],
    ) -> Option<Words> {
        (matches!(base, Schema::Str)
            && wide.iter().any(|c| matches!(c, Constraint::Regex(_)))
            && narrow
                .iter()
                .all(|c| matches!(c, Constraint::MinLen(_) | Constraint::MaxLen(_))))
        .then(|| Words {
            matched: RegularSet::all(Alphabet::Text),
            least: shortest(narrow.iter()),
            most: longest(narrow.iter()),
        })
    }

    /// Whether one of these words is of a length from `least` to `most`.
    fn of_length(&self, least: usize, most: usize) -> Verdict {
        let most = self.most.map_or(most, |ours| ours.min(most));
        self.matched
            .a_word_of_length(self.least.max(least), Some(most), Alphabet::Text)
    }

    /// Whether one of these words is outside the words `pattern` matches: `written`, the one
    /// their own pattern writes ([`a_word_written`]), or one the two tables leave.
    ///
    /// Two patterns that share no word are told apart by the first, where the second builds
    /// and minimizes a table: a record of 200 pattern keys asks it of every two of them.
    fn outside(&self, pattern: &str, written: Option<&str>) -> Verdict {
        let Some(theirs) = RegularSet::pattern(pattern, Alphabet::Text) else {
            return Verdict::Unknown;
        };
        if written.is_some_and(|word| !theirs.holds(word.as_bytes())) {
            return Verdict::Inhabited;
        }
        self.matched
            .intersect(&theirs.complement())
            .map_or(Verdict::Unknown, |outside| {
                outside.a_word_of_length(self.least, self.most, Alphabet::Text)
            })
    }
}

/// Whether the words of a `str` narrowed by patterns and lengths ([`Words`]) keep to every
/// constraint of `wide`, and `Fails` where one is longer than a `MaxLen`, shorter than a
/// `MinLen` or matched by no word of a pattern: it is the subject's and outside the
/// supertype, whose own base is the caller's to ask of where they keep to all.
///
/// Read by the patterns' tables, and where those leave it open a word at a time
/// ([`listed_words_keep_to`]).
pub(super) fn words_keep_to(
    narrow_base: &Schema,
    narrow: &[Constraint],
    wide: &[Constraint],
) -> Relation {
    match tables_keep_to(narrow_base, narrow, wide) {
        Relation::Unknown if a_pattern_narrows(narrow_base, narrow) => {
            listed_words_keep_to(narrow, wide)
        }
        read => read,
    }
}

/// [`words_keep_to`] where a pattern of `narrow` lists its words, however many states a
/// table of them takes: no word of theirs is outside `wide`, which is what an inclusion
/// asks [FCB08, §4.1], and a finite set is read for one by reading it.
#[inline(never)]
fn listed_words_keep_to(narrow: &[Constraint], wide: &[Constraint]) -> Relation {
    let pattern = |constraint: &Constraint| match constraint {
        Constraint::Regex(pattern) => RegularSet::listed(pattern),
        _ => None,
    };
    let Some(words) = narrow.iter().find_map(pattern) else {
        return Relation::Unknown;
    };
    let (narrow, wide) = (Reader::of_each(narrow), Reader::of_each(wide));
    let admits =
        |readers: &[Reader], word| each_admits(readers.iter().map(|reader| reader.admits(word)));
    let mut kept = Relation::Holds;
    for word in words.iter() {
        let is_ours = admits(&narrow, word);
        if is_ours == Some(false) {
            continue;
        }
        match admits(&wide, word) {
            Some(true) => {}
            Some(false) if is_ours == Some(true) => return Relation::Fails,
            _ => kept = Relation::Unknown,
        }
    }
    kept
}

/// What says whether a constraint admits one word.
///
/// A table is built last. It is every word's answer at once, and is refused after 50 ms for
/// `(?:\w{3,4})+`, whose automaton reads 2,900 words in 1.
enum Reader<'a> {
    /// The table of a pattern this thread has built.
    Table(RegularSet),
    /// The words a pattern lists, in order.
    Listed(WordList),
    /// The automaton of any other pattern, and the pattern.
    Automaton(Rc<Matcher>, &'a str),
    /// The least and the most characters.
    Length(usize, usize),
    /// Nothing here: another constraint, or a pattern past every bound.
    Unread,
}

impl<'a> Reader<'a> {
    fn of_each(constraints: &'a [Constraint]) -> Vec<Reader<'a>> {
        constraints.iter().map(Reader::of).collect()
    }

    fn of(constraint: &'a Constraint) -> Reader<'a> {
        match constraint {
            Constraint::MinLen(least) => Reader::Length(*least, usize::MAX),
            Constraint::MaxLen(most) => Reader::Length(0, *most),
            Constraint::Regex(pattern) => RegularSet::held(pattern)
                .map(Reader::Table)
                .or_else(|| RegularSet::listed(pattern).map(Reader::Listed))
                .or_else(|| {
                    RegularSet::matcher(pattern).map(|read| Reader::Automaton(read, pattern))
                })
                .unwrap_or(Reader::Unread),
            _ => Reader::Unread,
        }
    }

    /// Whether this reader admits `word`, `None` where that is left open.
    fn admits(&self, word: &[u8]) -> Option<bool> {
        match self {
            Reader::Table(table) => Some(table.holds(word)),
            Reader::Listed(words) => Some(
                words
                    .binary_search_by(|held| held.as_slice().cmp(word))
                    .is_ok(),
            ),
            // A word long for its automaton is read by the table, where there is one.
            Reader::Automaton(automaton, pattern) => automaton.holds(word).or_else(|| {
                let table = RegularSet::pattern(pattern, Alphabet::Text)?;
                Some(table.holds(word))
            }),
            Reader::Length(least, most) => {
                let characters = String::from_utf8_lossy(word).chars().count();
                Some((*least..=*most).contains(&characters))
            }
            Reader::Unread => None,
        }
    }
}

/// Whether each of `answers` is a yes: no where one is a no, and open where one is open
/// beside none that is.
fn each_admits(answers: impl Iterator<Item = Option<bool>>) -> Option<bool> {
    let mut admitted = Some(true);
    for answer in answers {
        match answer {
            Some(true) => {}
            Some(false) => return Some(false),
            None => admitted = None,
        }
    }
    admitted
}

/// Whether `key` holds the `str` `word`, for a key that reads a `str` by its text
/// ([`reads_a_word_by_its_text`](super::records::reads_a_word_by_its_text)): a union, a meet
/// and a complement as the sets they are [FCB08, Def. 4.1], and a refinement by its patterns
/// and by its lengths ([`Reader`]). `None` where a pattern past every bound leaves it open, as
/// does a node of no one kind.
///
/// One word is run through each pattern, so no language is met with another and no set is
/// built of the key.
pub(super) fn holds_a_word(key: &Schema, word: &str) -> Option<bool> {
    let settled = |members: &[Schema], by: bool| {
        let mut open = false;
        for member in members {
            match holds_a_word(member, word) {
                Some(held) if held == by => return Some(by),
                Some(_) => {}
                None => open = true,
            }
        }
        (!open).then_some(!by)
    };
    match key {
        Schema::Anything(_) => Some(true),
        Schema::Nothing => Some(false),
        Schema::Union(members) => settled(members, true),
        Schema::Intersection(members) => settled(members, false),
        Schema::Complement(inner) => holds_a_word(inner, word).map(|held| !held),
        Schema::Refine { base, constraints } => match holds_a_word(base, word) {
            Some(true) => {
                let admits = |constraint| Reader::of(constraint).admits(word.as_bytes());
                each_admits(constraints.iter().map(admits))
            }
            refused_or_open => refused_or_open,
        },
        node => node.type_tag().map(|kind| kind == Kind::Str),
    }
}

/// [`words_keep_to`] by the tables of the patterns.
fn tables_keep_to(narrow_base: &Schema, narrow: &[Constraint], wide: &[Constraint]) -> Relation {
    let Some(words) = Words::of(narrow_base, narrow)
        .or_else(|| Words::of_lengths_alone(narrow_base, narrow, wide))
    else {
        return Relation::Unknown;
    };
    let mut kept = Relation::Holds;
    for constraint in wide {
        let outside = match constraint {
            Constraint::MaxLen(most) => most
                .checked_add(1)
                .map_or(Verdict::Empty, |past| words.of_length(past, usize::MAX)),
            Constraint::MinLen(least) => least
                .checked_sub(1)
                .map_or(Verdict::Empty, |short| words.of_length(0, short)),
            Constraint::Regex(pattern) => words.outside(pattern, a_word_written(narrow).as_deref()),
            _ => Verdict::Unknown,
        };
        match outside {
            Verdict::Inhabited => return Relation::Fails,
            Verdict::Unknown => kept = Relation::Unknown,
            Verdict::Empty => {}
        }
    }
    kept
}

/// Whether `base` is the `str` and a pattern among `constraints` narrows it.
#[inline]
fn a_pattern_narrows(base: &Schema, constraints: &[Constraint]) -> bool {
    let a_pattern = |constraint: &Constraint| matches!(constraint, Constraint::Regex(_));
    matches!(base, Schema::Str) && constraints.iter().any(a_pattern)
}

/// Whether a `str` narrowed by patterns and lengths alone holds a word, read off the
/// patterns' table ([`RegularSet::a_word_of_length`]), and `Unknown` of any other
/// refinement. The set representation counts a length bound in states of its own, a few a
/// character, and holds none past some hundreds.
///
/// The word the pattern writes is read first ([`a_word_written`]), since the rules ask
/// this of every `str` a pattern narrows, and building its table is the dearest step of a
/// small question.
#[inline]
pub(super) fn a_word_of(base: &Schema, constraints: &[Constraint]) -> Verdict {
    if !a_pattern_narrows(base, constraints) {
        return Verdict::Unknown;
    }
    if a_word_written(constraints).is_some() {
        return Verdict::Inhabited;
    }
    Words::matched_by(constraints).map_or(Verdict::Unknown, |words| {
        words
            .matched
            .a_word_of_length(words.least, words.most, Alphabet::Text)
    })
}

/// The word the one pattern among these constraints, the others lengths, writes, where the
/// lengths admit it ([`RegularSet::word_written`]): a word of the refinement, read with no
/// table built.
#[inline(never)]
pub(super) fn a_word_written(constraints: &[Constraint]) -> Option<Rc<str>> {
    let mut written = None;
    for constraint in constraints {
        match constraint {
            Constraint::Regex(pattern) if written.is_none() => {
                written = Some(RegularSet::word_written(pattern)?);
            }
            Constraint::MinLen(_) | Constraint::MaxLen(_) => {}
            _ => return None,
        }
    }
    written.filter(|word| {
        let length = word.chars().count();
        shortest(constraints.iter()) <= length
            && longest(constraints.iter()).is_none_or(|most| length <= most)
    })
}

/// Whether `schema` is a `str` narrowed by patterns and lengths that holds a word
/// ([`a_word_of`]). A refutation standing on such a refinement
/// ([`words_keep_to`]) is witnessed by it, where asking the subject's
/// emptiness under the query's budget reads nothing once a reading before it spent the
/// budget.
pub(super) fn a_pattern_holds_a_word(schema: &Schema) -> bool {
    matches!(schema, Schema::Refine { base, constraints }
        if a_word_of(base, constraints) == Verdict::Inhabited)
}
